// nvfp4-bench: bandwidth of the NVFP4 down GEMV on real GGUF rows.
// 49152 rows = 30.4 MiB of weights per dispatch (row = 18 blocks * 36 B).

use anyhow::{bail, Result};
use ash::vk;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{f32_bytes, Gpu};

const NVFP4_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush {
    n_rows: u32,
    n_blocks: u32,
}

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let g = Gguf::open(&model)?;
    let t = g.tensor_required("blk.5.ffn_down_exps.weight")?;
    if t.ggml_type != 40 {
        bail!("down type {}", t.ggml_type);
    }
    let rows = 49_152u32;
    let row_bytes = 18 * 36;
    let raw = g.read_rows(t, 0, rows as u64)?;
    let words = raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect::<Vec<u32>>();
    let x = vec![0.01f32; 1152];
    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let dw = mk((words.len() * 4) as u64)?;
    let dx = mk((1152 * 4) as u64)?;
    let dy = mk((rows * 4) as u64)?;
    gpu.upload(&dw, bytemuck::cast_slice(&words))?;
    gpu.upload(&dx, &f32_bytes(&x))?;
    let p = gpu.pipe(NVFP4_SPV, 3, 8)?;
    gpu.bind(&p, &[&dw, &dx, &dy]);
    let push = GemvPush { n_rows: rows, n_blocks: 18 };
    gpu.run(|cmd| {
        gpu.dispatch(cmd, &p, bytemuck::bytes_of(&push), (rows, 1, 1));
    })?;
    let repeats = 20u32;
    let t0 = std::time::Instant::now();
    gpu.run(|cmd| {
        for _ in 0..repeats {
            gpu.dispatch(cmd, &p, bytemuck::bytes_of(&push), (rows, 1, 1));
            gpu.barrier(cmd);
        }
    })?;
    let secs = t0.elapsed().as_secs_f64();
    let bytes = repeats as f64 * rows as f64 * row_bytes as f64;
    println!("NVFP4 GEMV: rows={rows} {:.1} MiB/dispatch, {repeats} dispatches", rows as f64 * row_bytes as f64 / (1u64 << 20) as f64);
    println!(
        "{:.2} ms, {:.1} GB/s",
        secs * 1e3,
        bytes / secs / 1e9
    );
    Ok(())
}
