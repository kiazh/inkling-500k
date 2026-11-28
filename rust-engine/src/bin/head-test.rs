// head-test: full 201024-row IQ4_XS output head, chunked upload, CPU-vs-GPU
// validation of every logit, logit softcap, and the sampler.
//
// x is a deterministic 2304-float vector (the real head input is the final norm
// output of the 48-visit graph, which is not built yet). The weights are real.

use anyhow::{bail, Result};
use ash::vk;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const IQ4XS_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv.spv");
const IQ4XS_FAST_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv_fast.spv");
const IQ4XS_FAST2_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv_fast2.spv");
const IQ4XS_WARP_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv_warp.spv");
const CHUNK: usize = 8192;
const N_EMBD: usize = 2304;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush {
    n_rows: u32,
    n_blocks: u32,
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut m = man;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

const IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn iq4xs_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for s in 0..9usize {
        let b = &raw[s * 136..(s + 1) * 136];
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
        let sh = u16::from_le_bytes([b[2], b[3]]);
        for ib in 0..8usize {
            let slb = b[4 + ib / 2];
            let ls = (((slb >> (4 * (ib % 2))) & 0xf) as u32)
                | (((sh >> (2 * ib)) & 3) as u32) << 4;
            let dl = d * (ls as f64 - 32.0);
            for j in 0..16usize {
                let q = b[8 + ib * 16 + j];
                acc += dl * IQ4NL[(q & 0xf) as usize] as f64 * x[s * 256 + ib * 32 + j] as f64;
                acc += dl * IQ4NL[(q >> 4) as usize] as f64 * x[s * 256 + ib * 32 + 16 + j] as f64;
            }
        }
    }
    acc
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut s = 0.0f64;
    for &v in x { s += (v as f64) * (v as f64); }
    let inv = 1.0 / ((s / x.len() as f64) + eps as f64).sqrt();
    x.iter().zip(w).map(|(&v, &wv)| (v as f64 * inv * wv as f64) as f32).collect()
}

fn depth_mix_cpu(states: &[Vec<f32>], q: &[f32], eps: f32) -> Vec<f32> {
    let n = states[0].len();
    let ns = states.len();
    let mut inv = Vec::with_capacity(ns);
    let mut sc = Vec::with_capacity(ns);
    for s in states {
        let n2: f64 = s.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        inv.push(1.0 / ((n2 / n as f64) + eps as f64).sqrt());
    }
    for k in 0..ns {
        let d: f64 = states[k].iter().zip(q).map(|(&a, &b)| a as f64 * b as f64).sum();
        sc.push(d * inv[k] / (n as f64).sqrt());
    }
    let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let den: f64 = sc.iter().map(|s| (s - m).exp()).sum();
    (0..n)
        .map(|i| {
            (0..ns)
                .map(|k| ((sc[k] - m).exp() / den) * states[k][i] as f64 * inv[k])
                .sum::<f64>() as f32
        })
        .collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let g = Gguf::open(&model)?;
    let t = g.tensor_required("output.weight")?;
    if t.ggml_type != 23 {
        bail!("output.weight type {}", t.ggml_type);
    }
    let n_rows = t.dims[1] as usize;
    let unpadded = g
        .meta_u32("inkling2_loop.vocab_size_unpadded")
        .unwrap_or(200058) as usize;
    let softcap = g
        .meta_f32("inkling2_loop.final_logit_softcapping")
        .unwrap_or(30.0);
    let state_paths: Vec<String> = args.iter().enumerate()
        .filter(|(_, a)| a.as_str() == "--state")
        .filter_map(|(i, _)| args.get(i + 1).cloned()).collect();
    let out_x = args.iter().position(|a| a == "--out-x")
        .and_then(|i| args.get(i + 1)).cloned();
    let x: Vec<f32> = if state_paths.is_empty() {
        (0..N_EMBD)
            .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1)
            .collect()
    } else {
        let states: Vec<Vec<f32>> = state_paths.iter()
            .map(|p| Ok(bytes_to_f32(&std::fs::read(p)?)))
            .collect::<Result<Vec<_>>>()?;
        for s in &states { if s.len() != N_EMBD { bail!("state must be {N_EMBD} f32"); } }
        let q = bytes_to_f32(&g.read_tensor(g.tensor_required("output_res_query.weight")?)?);
        let eps = g.meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let mixed = depth_mix_cpu(&states, &q, eps);
        let w = bytes_to_f32(&g.read_tensor(g.tensor_required("output_norm.weight")?)?);
        let x = rms_norm(&mixed, &w, eps);
        if let Some(p) = &out_x { std::fs::write(p, f32_bytes(&x))?; }
        println!("output mix: {} states, mix[0..4]={:?} norm[0..4]={:?}",
            states.len(), &mixed[..4], &x[..4]);
        x
    };
    let fast = args.iter().any(|a| a == "--fast");
    let fast2 = args.iter().any(|a| a == "--fast2");
    let warp = args.iter().any(|a| a == "--warp");
    println!("== head-test: IQ4_XS output head rows={n_rows} vocab={unpadded} fast={fast} fast2={fast2} warp={warp} ==");

    // CPU reference over all rows.
    let t_cpu = std::time::Instant::now();
    let mut cpu_logits = vec![0.0f32; n_rows];
    let mut r = 0usize;
    while r < n_rows {
        let cnt = CHUNK.min(n_rows - r);
        let raw = g.read_rows(t, r as u64, cnt as u64)?;
        for i in 0..cnt {
            cpu_logits[r + i] =
                iq4xs_row_dot(&raw[i * 1224..(i + 1) * 1224], &x) as f32;
        }
        r += cnt;
    }
    println!("cpu head: {:.1} s", t_cpu.elapsed().as_secs_f64());

    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let dx = mk((N_EMBD * 4) as u64)?;
    let dw = mk((CHUNK * 1224) as u64)?;
    let dy = mk((CHUNK * 4) as u64)?;
    gpu.upload(&dx, &f32_bytes(&x))?;
    let dnl = mk(64)?;
    let nl: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    gpu.upload(&dnl, bytemuck::cast_slice(&nl))?;
    let p = if warp { gpu.pipe(IQ4XS_WARP_SPV, 3, 8)? } else if fast2 { gpu.pipe(IQ4XS_FAST2_SPV, 4, 8)? } else if fast { gpu.pipe(IQ4XS_FAST_SPV, 3, 8)? } else { gpu.pipe(IQ4XS_SPV, 3, 8)? };
    if fast2 { gpu.bind(&p, &[&dw, &dx, &dy, &dnl]); } else { gpu.bind(&p, &[&dw, &dx, &dy]); }

    let t_gpu = std::time::Instant::now();
    let mut gpu_logits = vec![0.0f32; n_rows];
    let mut kernel_s = 0.0f64;
    let mut r = 0usize;
    while r < n_rows {
        let cnt = CHUNK.min(n_rows - r);
        let raw = g.read_rows(t, r as u64, cnt as u64)?;
        let words = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<u32>>();
        gpu.upload(&dw, bytemuck::cast_slice(&words))?;
        let tk = std::time::Instant::now();
        gpu.run(|cmd| {
            gpu.dispatch(cmd, &p,
                bytemuck::bytes_of(&GemvPush { n_rows: cnt as u32, n_blocks: 9 }),
                if warp { ((cnt as u32 + 7) / 8, 1, 1) } else if fast2 { ((cnt as u32 + 55) / 56, 1, 1) } else if fast { ((cnt as u32 + 27) / 28, 1, 1) } else { ((cnt as u32 + 6) / 7, 1, 1) });
        })?;
        kernel_s += tk.elapsed().as_secs_f64();
        let out = bytes_to_f32(&gpu.download(&dy, (cnt * 4) as u64)?);
        gpu_logits[r..r + cnt].copy_from_slice(&out);
        r += cnt;
    }
    let gpu_s = t_gpu.elapsed().as_secs_f64();
    let mut max_abs = 0.0f64;
    let mut peak = 0.0f64;
    for (a, b) in gpu_logits.iter().zip(cpu_logits.iter()) {
        max_abs = max_abs.max((*a as f64 - *b as f64).abs());
        peak = peak.max(b.abs() as f64);
    }
    let io_bytes = (n_rows * 1224) as f64;
    println!(
        "gpu head: kernel {:.3} s ({:.1} GiB/s), wall {:.3} s with host I/O; max_abs={max_abs:.3e} rel={:.3e}",
        kernel_s,
        io_bytes / kernel_s / (1u64 << 30) as f64,
        gpu_s,
        max_abs / peak.max(1e-12)
    );

    // Softcap and sampling on the unpadded vocab.
    let mut logits = gpu_logits[..unpadded].to_vec();
    for v in &mut logits {
        *v = softcap * (*v / softcap).tanh();
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
    println!(
        "greedy={} top5={:?} logits={:?}",
        idx[0],
        &idx[..5],
        idx[..5].iter().map(|&i| logits[i]).collect::<Vec<_>>()
    );
    println!("RESULT: {}", if max_abs < 5e-2 { "PASS" } else { "FAIL" });
    if max_abs >= 5e-2 {
        bail!("head mismatch");
    }
    Ok(())
}
