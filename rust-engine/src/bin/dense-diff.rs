// dense-diff: compare old vs fast dense GEMV kernels on real GGUF rows.
use anyhow::{bail, Result};
use ash::vk;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const Q4K: &[u8] = include_bytes!("../../shaders/q4k_gemv.spv");
const Q5K: &[u8] = include_bytes!("../../shaders/q5k_gemv.spv");
const Q6K: &[u8] = include_bytes!("../../shaders/q6_k_gemv.spv");
const Q8: &[u8] = include_bytes!("../../shaders/q8_0_gemv.spv");
const Q4KF: &[u8] = include_bytes!("../../shaders/q4k_gemv_fast.spv");
const Q5KF: &[u8] = include_bytes!("../../shaders/q5k_gemv_fast.spv");
const Q6KF: &[u8] = include_bytes!("../../shaders/q6_k_gemv_fast.spv");
const Q8F: &[u8] = include_bytes!("../../shaders/q8_0_gemv_fast.spv");
const Q8F2: &[u8] = include_bytes!("../../shaders/q8_0_gemv_fast2.spv");
const Q8W: &[u8] = include_bytes!("../../shaders/q8_0_gemv_warps.spv");
const Q4KF21: &[u8] = include_bytes!("../../shaders/q4k_gemv_fast21.spv");
const Q5KF21: &[u8] = include_bytes!("../../shaders/q5k_gemv_fast21.spv");
const Q6KF21: &[u8] = include_bytes!("../../shaders/q6_k_gemv_fast21.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush { n_rows: u32, n_blocks: u32 }

fn repack_q8_0(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 34;
    let mut out = vec![0u8; blocks * 36];
    for b in 0..blocks {
        let s = &raw[b * 34..(b + 1) * 34];
        let d = &mut out[b * 36..(b + 1) * 36];
        d[0..2].copy_from_slice(&s[0..2]);
        d[4..36].copy_from_slice(&s[2..34]);
    }
    out
}

fn repack_q6k(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 210;
    let mut out = vec![0u8; blocks * 212];
    for b in 0..blocks {
        let s = &raw[b * 210..(b + 1) * 210];
        let d = &mut out[b * 212..(b + 1) * 212];
        d[0..210].copy_from_slice(s);
        d[210..212].copy_from_slice(&[0, 0]);
    }
    out
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() -> Result<()> {
    let model = std::env::args().nth(1).unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let g = Gguf::open(&model)?;
    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |b: u64| gpu.create_buffer(b, usage, false);
    let p_q4 = gpu.pipe(Q4K, 3, 8)?;
    let p_q5 = gpu.pipe(Q5K, 3, 8)?;
    let p_q6 = gpu.pipe(Q6K, 3, 8)?;
    let p_q8 = gpu.pipe(Q8, 3, 8)?;
    let p_q4f = gpu.pipe(Q4KF, 3, 8)?;
    let p_q5f = gpu.pipe(Q5KF, 3, 8)?;
    let p_q6f = gpu.pipe(Q6KF, 3, 8)?;
    let p_q8f = gpu.pipe(Q8F, 3, 8)?;
    let p_q8f2 = gpu.pipe(Q8F2, 3, 8)?;
    let p_q8w = gpu.pipe(Q8W, 3, 8)?;
    let p_q4f21 = gpu.pipe(Q4KF21, 3, 8)?;
    let p_q5f21 = gpu.pipe(Q5KF21, 3, 8)?;
    let p_q6f21 = gpu.pipe(Q6KF21, 3, 8)?;

    let tests: [(&str, u32, u32, usize, u32); 8] = [
        ("blk.0.attn_q.weight", 14, 9, 64, 2304),
        ("blk.0.attn_k.weight", 8, 72, 64, 2304),
        ("blk.0.attn_output.weight", 8, 96, 64, 3072),
        ("blk.0.attn_rel.weight", 8, 72, 64, 2304),
        ("blk.18.attn_q.weight", 12, 9, 64, 2304),
        ("blk.18.attn_k.weight", 13, 9, 64, 2304),
        ("blk.18.attn_output.weight", 14, 12, 64, 3072),
        ("blk.19.attn_output.weight", 13, 12, 64, 3072),
    ];
    for (name, kind, n_blocks, rows, xlen) in tests {
        let t = g.tensor_required(name)?;
        if t.ggml_type != kind { bail!("{name}: type {} != {kind}", t.ggml_type); }
        let raw = g.read_rows(t, 0, rows as u64)?;
        let (wbytes, row_blocks) = match kind {
            14 => (repack_q6k(&raw), 9),
            8 => (repack_q8_0(&raw), 72),
            12 | 13 => (raw.clone(), 9),
            _ => bail!("kind"),
        };
        let _ = row_blocks;
        let w = words(&wbytes);
        let dw = mk((w.len() * 4) as u64)?;
        gpu.upload(&dw, bytemuck::cast_slice(&w))?;
        let x: Vec<f32> = (0..xlen).map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1).collect();
        let dx = mk((xlen * 4) as u64)?;
        gpu.upload(&dx, &f32_bytes(&x))?;
        let dy_old = mk((rows * 4) as u64)?;
        let dy_new = mk((rows * 4) as u64)?;
        let push = GemvPush { n_rows: rows as u32, n_blocks };
        let (p_old, p_new, rows_per_wg) = match kind {
            14 => if n_blocks == 12 { (&p_q6, &p_q6f21, 21) } else { (&p_q6, &p_q6f, 28) },
            8 => (&p_q8, &p_q8w, 8),
            12 => if n_blocks == 12 { (&p_q4, &p_q4f21, 21) } else { (&p_q4, &p_q4f, 28) },
            13 => if n_blocks == 12 { (&p_q5, &p_q5f21, 21) } else { (&p_q5, &p_q5f, 28) },
            _ => bail!("kind"),
        };
        gpu.bind(p_old, &[&dw, &dx, &dy_old]);
        gpu.bind(p_new, &[&dw, &dx, &dy_new]);
        gpu.run(|cmd| {
            gpu.dispatch(cmd, p_old, bytemuck::bytes_of(&push), (rows as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, p_new, bytemuck::bytes_of(&push), (((rows as u32 + rows_per_wg - 1) / rows_per_wg), 1, 1));
        })?;
        let a = bytes_to_f32(&gpu.download(&dy_old, (rows * 4) as u64)?);
        let b = bytes_to_f32(&gpu.download(&dy_new, (rows * 4) as u64)?);
        let mut m = 0.0f64;
        let mut bad = 0;
        for i in 0..rows {
            let d = (a[i] as f64 - b[i] as f64).abs();
            m = m.max(d);
            if d > 1e-3 { bad += 1; }
        }
        let pk = a.iter().fold(0.0f64, |z, v| z.max((*v as f64).abs()));
        println!("{name}: kind={kind} blocks={n_blocks} rows={rows} max_abs={m:.3e} rel={:.3e} bad_rows={bad}", m / pk.max(1e-12));
    }
    Ok(())
}
