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

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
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
    let x: Vec<f32> = (0..N_EMBD)
        .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1)
        .collect();
    println!("== head-test: IQ4_XS output head rows={n_rows} vocab={unpadded} ==");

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
    let p = gpu.pipe(IQ4XS_SPV, 3, 8)?;
    gpu.bind(&p, &[&dw, &dx, &dy]);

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
                ((cnt as u32 + 6) / 7, 1, 1));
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
