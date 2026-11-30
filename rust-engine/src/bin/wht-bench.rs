// wht-bench: time the KV Hadamard rotations in isolation, on the real shaders.
//
// Per decode token the engine rotates 64 head vectors per visit x 48 visits:
//   Q 24 + K 8 + V 8 inside head_norm_rot, and 24 output vectors inside
//   sigmul_wht. This bench dispatches exactly that shape, with the same
//   push constants, and reports the delta between rot=1 and rot=0 (the ALU +
//   barrier cost of the transform, not of the norm) and between the old
//   sigmoid_mul and sigmul_wht.
//
// cargo run --release --bin wht-bench
use anyhow::Result;
use ash::vk;
use std::time::Instant;

#[path = "../gpu.rs"]
mod gpu;
use gpu::{f32_bytes, Buf, Gpu};

const HEAD_ROT_SPV: &[u8] = include_bytes!("../../shaders/head_norm_rot.spv");
const SIGMUL_SPV: &[u8] = include_bytes!("../../shaders/sigmoid_mul.spv");
const SIGMUL_WHT_SPV: &[u8] = include_bytes!("../../shaders/sigmul_wht.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HeadRotPush {
    n_heads: u32,
    hd: u32,
    cap: f32,
    eps: f32,
    mode: u32,
    rot: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StorePush { n: u32 }

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    const ROWS: usize = 64;
    let n = (ROWS * 128) as u64 * 4;
    let x = gpu.create_buffer(n, vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST, false)?;
    let g = gpu.create_buffer(n, vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST, false)?;
    let o = gpu.create_buffer(n, vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST, false)?;
    let vals: Vec<f32> = (0..ROWS * 128)
        .map(|i| ((i as f32 * 0.017).sin() * 2.0 + (i % 7) as f32 * 0.13) * 0.5)
        .collect();
    gpu.upload(&x, &f32_bytes(&vals))?;
    gpu.upload(&g, &f32_bytes(&vals))?;

    let head = gpu.pipe(HEAD_ROT_SPV, 3, 24)?;
    gpu.bind(&head, &[&x, &x, &x]);
    let sig_old = gpu.pipe(SIGMUL_SPV, 3, 4)?;
    gpu.bind(&sig_old, &[&x, &g, &o]);
    let sig_wht = gpu.pipe(SIGMUL_WHT_SPV, 3, 4)?;
    gpu.bind(&sig_wht, &[&x, &g, &o]);

    let qp = |rot: u32| HeadRotPush { n_heads: 24, hd: 128, cap: 1e9, eps: 1e-6, mode: 0, rot };
    let vp = |rot: u32| HeadRotPush { n_heads: 8, hd: 128, cap: 0.0, eps: 1e-6, mode: 1, rot };

    // One token = 48 visits x (Q 24 rows + K 8 + V 8) + 48 sigmul dispatches.
    let reps = 100u32;
    let head_run = |rot: u32| -> Result<f64> {
        let (_, ms) = gpu.run_timed(|cmd| {
            for _ in 0..reps {
                for _ in 0..48 {
                    gpu.dispatch(cmd, &head, bytemuck::bytes_of(&qp(rot)), (1, 24, 1));
                    gpu.dispatch(cmd, &head, bytemuck::bytes_of(&qp(rot)), (1, 8, 1));
                    gpu.dispatch(cmd, &head, bytemuck::bytes_of(&vp(rot)), (1, 8, 1));
                }
            }
        })?;
        Ok(ms / reps as f64)
    };
    let sig_run = |p: &gpu::Pipe, wht: bool| -> Result<f64> {
        let grid = if wht { (ROWS as u32, 1, 1) } else { (((ROWS * 128 + 63) / 64) as u32, 1, 1) };
        let (_, ms) = gpu.run_timed(|cmd| {
            for _ in 0..reps {
                for _ in 0..48 {
                    gpu.dispatch(cmd, p, bytemuck::bytes_of(&StorePush { n: (ROWS * 128) as u32 }),
                        grid);
                }
            }
        })?;
        Ok(ms / reps as f64)
    };

    // Warm the pipelines (first use may JIT).
    let _ = head_run(1)?;
    let _ = sig_run(&sig_wht, true)?;
    let t_head0 = head_run(0)?;
    let t_head1 = head_run(1)?;
    let t_sig0 = sig_run(&sig_old, false)?;
    let t_sig1 = sig_run(&sig_wht, true)?;
    println!("head_norm_rot 48 visits/token: rot=0 {t_head0:.3} ms, rot=1 {t_head1:.3} ms, delta {:.3} ms/token",
        t_head1 - t_head0);
    println!("output gate 48 dispatches/token: sigmoid_mul {t_sig0:.3} ms, sigmul_wht {t_sig1:.3} ms, delta {:.3} ms/token",
        t_sig1 - t_sig0);
    println!("WHT ALU total: {:.3} ms/token (Q/K/V + output); 3072 head vectors/token",
        (t_head1 - t_head0) + (t_sig1 - t_sig0));
    Ok(())
}
