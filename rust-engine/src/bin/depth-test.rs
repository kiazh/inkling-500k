// depth-test: general depth mix over 5 real token states and the real 3-query
// blk.5.attn_res_query / blk.23.ffn_res_query, CPU vs GPU.

use anyhow::{bail, Result};

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const DEPTH_SPV: &[u8] = include_bytes!("../../shaders/depth_mix.spv");
const N: usize = 2304;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push {
    n: u32,
    n_states: u32,
    n_queries: u32,
    eps: f32,
    scale: f32,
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
            while m & 0x400 == 0 { m <<= 1; e -= 1; }
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut s = 0.0f64;
    for &v in x { s += (v as f64) * (v as f64); }
    let inv = 1.0 / ((s / x.len() as f64) + eps as f64).sqrt();
    x.iter().zip(w).map(|(&v, &wv)| (v as f64 * inv * wv as f64) as f32).collect()
}

fn cpu_mix(states: &[f32], n_states: usize, q: &[f32], eps: f32) -> Vec<f64> {
    let mut inv = Vec::new();
    let mut sc = Vec::new();
    for k in 0..n_states {
        let s = &states[k * N..(k + 1) * N];
        let n2: f64 = s.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let iv = 1.0 / ((n2 / N as f64) + eps as f64).sqrt();
        let d: f64 = s.iter().zip(q).map(|(&a, &b)| a as f64 * b as f64).sum();
        inv.push(iv);
        sc.push(d * iv / (N as f64).sqrt());
    }
    let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let den: f64 = sc.iter().map(|s| (s - m).exp()).sum();
    let p: Vec<f64> = sc.iter().map(|s| (s - m).exp() / den).collect();
    (0..N)
        .map(|i| {
            (0..n_states)
                .map(|k| p[k] * states[k * N + i] as f64 * inv[k])
                .sum()
        })
        .collect()
}

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let g = Gguf::open(&model)?;
    let t_emb = g.tensor_required("token_embd.weight")?;
    let tok_norm = bytes_to_f32(&g.read_tensor(g.tensor_required("token_embd_norm.weight")?)?);
    let eps = g.meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
    let mut states = Vec::new();
    for tok in 1000..1005u64 {
        let raw = g.read_rows(t_emb, tok, 1)?;
        const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
        let mut emb = vec![0.0f32; N];
        for s in 0..9 {
            let b = &raw[s * 136..(s + 1) * 136];
            let d = half_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
            let sh = u16::from_le_bytes([b[2], b[3]]);
            for ib in 0..8 {
                let sl = b[4 + ib / 2];
                let ls = (((sl >> (4 * (ib % 2))) & 0xf) as u32) | ((((sh >> (2 * ib)) & 3) as u32) << 4);
                let dl = d * (ls as f64 - 32.0);
                for j in 0..16 {
                    let q = b[8 + ib * 16 + j];
                    emb[s * 256 + ib * 32 + j] = (dl * IQ4NL[(q & 0xf) as usize] as f64) as f32;
                    emb[s * 256 + ib * 32 + 16 + j] = (dl * IQ4NL[(q >> 4) as usize] as f64) as f32;
                }
            }
        }
        states.extend_from_slice(&rms_norm(&emb, &tok_norm, eps));
    }
    let q3 = bytes_to_f32(&g.read_tensor(g.tensor_required("blk.5.attn_res_query.weight")?)?);
    let q1 = bytes_to_f32(&g.read_tensor(g.tensor_required("blk.23.ffn_res_query.weight")?)?);
    if q3.len() != 3 * N || q1.len() != N { bail!("query shape"); }

    if std::env::args().any(|a| a == "--msg") {
        let paths = [
            "../results/raw/prefix6/l5/layer_out_cpu.bin",
            "../results/raw/prefix18/l11/layer_out_cpu.bin",
            "../results/raw/prefix18/l17/layer_out_cpu.bin",
            "../results/raw/prefix18/l23/layer_out_cpu.bin",
        ];
        let mut st = Vec::new();
        for p in paths { st.extend_from_slice(&bytes_to_f32(&std::fs::read(p)?)); }
        let mq = bytes_to_f32(&g.read_tensor(g.tensor_required("blk.6.loop_msg_query.weight")?)?);
        if mq.len() != 4*N { bail!("msg_query shape"); }
        let gpu = Gpu::new()?;
        let usage = ash::vk::BufferUsageFlags::STORAGE_BUFFER
            | ash::vk::BufferUsageFlags::TRANSFER_DST
            | ash::vk::BufferUsageFlags::TRANSFER_SRC;
        let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
        let ds = mk((st.len()*4) as u64)?;
        let dq = mk((mq.len()*4) as u64)?;
        let do_ = mk((4*N*4) as u64)?;
        gpu.upload(&ds, &f32_bytes(&st))?;
        gpu.upload(&dq, &f32_bytes(&mq))?;
        let p = gpu.pipe(DEPTH_SPV, 3, 20)?;
        gpu.bind(&p, &[&ds, &dq, &do_]);
        let push = Push { n: N as u32, n_states: 4, n_queries: 4, eps, scale: 1.0/(N as f32).sqrt() };
        gpu.run(|cmd| { gpu.dispatch(cmd, &p, bytemuck::bytes_of(&push), (4,1,1)); })?;
        let got = bytes_to_f32(&gpu.download(&do_, (4*N*4) as u64)?);
        let mut m = 0.0f64; let mut pk = 0.0f64;
        for qi in 0..4 {
            let want = cpu_mix(&st, 4, &mq[qi*N..(qi+1)*N], eps);
            for i in 0..N { m = m.max((got[qi*N+i] as f64 - want[i]).abs()); pk = pk.max(want[i].abs()); }
        }
        println!("msg mix 4 states x 4 queries: max_abs={m:.3e} rel={:.3e}", m/pk.max(1e-12));
        if m > 2e-5 { bail!("msg mix mismatch"); }
        println!("RESULT: PASS");
        return Ok(());
    }
    let gpu = Gpu::new()?;
    let usage = ash::vk::BufferUsageFlags::STORAGE_BUFFER
        | ash::vk::BufferUsageFlags::TRANSFER_DST
        | ash::vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let ds = mk((states.len() * 4) as u64)?;
    let dq = mk((q3.len() * 4) as u64)?;
    let do_ = mk((3 * N * 4) as u64)?;
    gpu.upload(&ds, &f32_bytes(&states))?;
    gpu.upload(&dq, &f32_bytes(&q3))?;
    let p = gpu.pipe(DEPTH_SPV, 3, 20)?;
    gpu.bind(&p, &[&ds, &dq, &do_]);
    let push3 = Push { n: N as u32, n_states: 5, n_queries: 3, eps, scale: 1.0 / (N as f32).sqrt() };
    gpu.run(|cmd| { gpu.dispatch(cmd, &p, bytemuck::bytes_of(&push3), (3, 1, 1)); })?;
    let got = bytes_to_f32(&gpu.download(&do_, (3 * N * 4) as u64)?);
    let mut max_abs = 0.0f64;
    let mut peak = 0.0f64;
    for qi in 0..3 {
        let want = cpu_mix(&states, 5, &q3[qi * N..(qi + 1) * N], eps);
        for i in 0..N {
            max_abs = max_abs.max((got[qi * N + i] as f64 - want[i]).abs());
            peak = peak.max(want[i].abs());
        }
    }
    println!("depth 5 states x 3 queries: max_abs={max_abs:.3e} rel={:.3e}", max_abs / peak.max(1e-12));

    // One query (blk.23 ffn_res_query), same 5 states.
    gpu.upload(&dq, &f32_bytes(&q1))?;
    let push1 = Push { n: N as u32, n_states: 5, n_queries: 1, eps, scale: 1.0 / (N as f32).sqrt() };
    gpu.run(|cmd| { gpu.dispatch(cmd, &p, bytemuck::bytes_of(&push1), (1, 1, 1)); })?;
    let got1 = bytes_to_f32(&gpu.download(&do_, (N * 4) as u64)?);
    let want1 = cpu_mix(&states, 5, &q1, eps);
    let mut m1 = 0.0f64;
    let mut p1 = 0.0f64;
    for i in 0..N { m1 = m1.max((got1[i] as f64 - want1[i]).abs()); p1 = p1.max(want1[i].abs()); }
    println!("depth 5 states x 1 query: max_abs={m1:.3e} rel={:.3e}", m1 / p1.max(1e-12));
    if max_abs > 2e-5 || m1 > 2e-5 { bail!("depth mismatch"); }
    println!("RESULT: PASS");
    Ok(())
}
