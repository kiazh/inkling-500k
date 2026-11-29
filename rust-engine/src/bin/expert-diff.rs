// expert-diff: compare the old and 28-row dynamic-expert down kernels on real GGUF
// expert rows. Small footprint (a few MB), no full graph needed.
use anyhow::{bail, Result};
use ash::vk;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const Q2_0_FAST: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_fast.spv");
const Q2_0_WARP: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_warps.spv");
const Q2_0_28: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_fast28.spv");
const NVFP4_FAST: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn_fast2.spv");
const NVFP4_28: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn_fast28.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DynPush {
    n_rows: u32,
    n_blocks: u32,
    rows_per_expert: u32,
    x_stride: u32,
}

fn repack_q2_0(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 18;
    let mut out = vec![0u8; blocks * 20];
    for b in 0..blocks {
        let s = &raw[b * 18..(b + 1) * 18];
        let d = &mut out[b * 20..(b + 1) * 20];
        d[0..2].copy_from_slice(&s[0..2]);
        d[2..18].copy_from_slice(&s[2..18]);
    }
    out
}

fn bench_one(
    gpu: &Gpu, g: &Gguf, layer: usize, kind: u32, block_bytes: usize, block_u32: u32,
    repack: fn(&[u8]) -> Vec<u8>, p_old: &gpu::Pipe, p_28: &gpu::Pipe,
) -> Result<()> {
    let t = g.tensor_required(&format!("blk.{layer}.ffn_down_exps.weight"))?;
    if t.ggml_type != kind { bail!("layer {layer} down type {} != {kind}", t.ggml_type); }
    let dims = &t.dims;
    let n_ff = dims[0] as usize;
    let n_embd = dims[1] as usize;
    let n_blocks = n_ff / 64;
    println!("kind={kind} blk.{layer} dims={dims:?} n_blocks={n_blocks}");
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |b: u64| gpu.create_buffer(b, usage, false);
    let x: Vec<f32> = (0..n_ff).map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.05).collect();
    let dx = mk((n_ff * 4) as u64)?;
    gpu.upload(&dx, &f32_bytes(&x))?;
    for &e in &[3usize, 77, 120] {
        let rows = 64usize;
        let raw = g.read_rows(t, (e * n_embd) as u64, rows as u64)?;
        if raw.len() != rows * n_blocks * block_bytes {
            bail!("row read {} != {}", raw.len(), rows * n_blocks * block_bytes);
        }
        let rep = repack(&raw);
        let words: Vec<u32> = rep.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let dw = mk((words.len() * 4) as u64)?;
        gpu.upload(&dw, bytemuck::cast_slice(&words))?;
        let did = mk(4)?;
        gpu.upload(&did, &0u32.to_le_bytes())?;
        let dy_old = mk((rows * 4) as u64)?;
        let dy_28 = mk((rows * 4) as u64)?;
        gpu.bind(p_old, &[&dw, &dx, &dy_old, &did]);
        gpu.bind(p_28, &[&dw, &dx, &dy_28, &did]);
        let push = DynPush { n_rows: rows as u32, n_blocks: n_blocks as u32, rows_per_expert: rows as u32, x_stride: n_ff as u32 };
        gpu.run(|cmd| {
            gpu.dispatch(cmd, p_old, bytemuck::bytes_of(&push), (((rows as u32 + 13) / 14), 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, p_28, bytemuck::bytes_of(&push), (((rows as u32 + 27) / 28), 1, 1));
        })?;
        let a = bytes_to_f32(&gpu.download(&dy_old, (rows * 4) as u64)?);
        let c = bytes_to_f32(&gpu.download(&dy_28, (rows * 4) as u64)?);
        let mut m = 0.0f64;
        let mut peak = 0.0f64;
        for i in 0..rows {
            m = m.max((a[i] as f64 - c[i] as f64).abs());
            peak = peak.max((a[i] as f64).abs());
        }
        println!("  kind={kind} expert {e}: 14row-vs-28row max_abs={m:.3e} rel={:.3e}", m / peak.max(1e-12));
        let _ = block_u32;
    }
    Ok(())
}

fn main() -> Result<()> {
    let model = std::env::args().nth(1).unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let g = Gguf::open(&model)?;
    let gpu = Gpu::new()?;

    let mut q2_layer = None;
    let mut nv_layer = None;
    for l in 0..24 {
        if let Some(t) = g.tensor(&format!("blk.{l}.ffn_down_exps.weight")) {
            if t.ggml_type == 42 && q2_layer.is_none() { q2_layer = Some(l); }
            if t.ggml_type == 40 && nv_layer.is_none() { nv_layer = Some(l); }
        }
    }
    if let Some(l) = q2_layer {
        let a = gpu.pipe(Q2_0_FAST, 4, 16)?;
        let b = gpu.pipe(Q2_0_28, 4, 16)?;
        let w = gpu.pipe(Q2_0_WARP, 4, 16)?;
        bench_one(&gpu, &g, l, 42, 18, 5, repack_q2_0, &a, &b)?;
        let _ = w; // warp variant measured separately; 2x slower, not used
    }
    if let Some(l) = nv_layer {
        let a = gpu.pipe(NVFP4_FAST, 4, 16)?;
        let b = gpu.pipe(NVFP4_28, 4, 16)?;
        bench_one(&gpu, &g, l, 40, 36, 9, |x| x.to_vec(), &a, &b)?;
    }
    Ok(())
}
