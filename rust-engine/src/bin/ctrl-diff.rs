// ctrl-diff: old gain/forget/apply chain vs the fused control_gfa kernel, same data.
// Tiny footprint (~1.5 MB), so it fits while the desktop holds VRAM.
use anyhow::Result;
use ash::vk;

#[path = "../gpu.rs"]
mod gpu;

use gpu::{bytes_to_f32, f32_bytes, Gpu};

const F32_GEMV: &[u8] = include_bytes!("../../shaders/f32_gemv.spv");
const APPLY: &[u8] = include_bytes!("../../shaders/control_apply.spv");
const GFA: &[u8] = include_bytes!("../../shaders/control_gfa.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush { n_rows: u32, n_cols: u32 }

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StorePush { n: u32 }

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |b: u64| gpu.create_buffer(b, usage, false);
    let n = 2304usize;
    let cols = 64usize;
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 };
    let wg: Vec<f32> = (0..n * cols).map(|_| rnd() * 0.05).collect();
    let wf: Vec<f32> = (0..n * cols).map(|_| rnd() * 2.0).collect();
    let down: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let cur: Vec<f32> = (0..n).map(|_| rnd()).collect();
    let msg: Vec<f32> = (0..n).map(|_| rnd()).collect();
    let dwg = mk((wg.len() * 4) as u64)?; gpu.upload(&dwg, &f32_bytes(&wg))?;
    let dwf = mk((wf.len() * 4) as u64)?; gpu.upload(&dwf, &f32_bytes(&wf))?;
    let ddown = mk((cols * 4) as u64)?; gpu.upload(&ddown, &f32_bytes(&down))?;
    let dcur = mk((n * 4) as u64)?; gpu.upload(&dcur, &f32_bytes(&cur))?;
    let dmsg = mk((n * 4) as u64)?; gpu.upload(&dmsg, &f32_bytes(&msg))?;
    let dg = mk((n * 4) as u64)?;
    let df = mk((n * 4) as u64)?;
    let dold = mk((n * 4) as u64)?;
    let dnew = mk((n * 4) as u64)?;

    let p_g = gpu.pipe(F32_GEMV, 3, 8)?; gpu.bind(&p_g, &[&dwg, &ddown, &dg]);
    let p_f = gpu.pipe(F32_GEMV, 3, 8)?; gpu.bind(&p_f, &[&dwf, &ddown, &df]);
    let p_a = gpu.pipe(APPLY, 5, 4)?; gpu.bind(&p_a, &[&dcur, &dmsg, &dg, &df, &dold]);
    let p_n = gpu.pipe(GFA, 6, 8)?; gpu.bind(&p_n, &[&dwg, &dwf, &ddown, &dcur, &dmsg, &dnew]);
    let push = GemvPush { n_rows: n as u32, n_cols: cols as u32 };
    gpu.run(|cmd| {
        gpu.dispatch(cmd, &p_g, bytemuck::bytes_of(&push), (n as u32, 1, 1));
        gpu.dispatch(cmd, &p_f, bytemuck::bytes_of(&push), (n as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &p_a, bytemuck::bytes_of(&StorePush { n: n as u32 }), ((n as u32 + 63) / 64, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &p_n, bytemuck::bytes_of(&push), (n as u32, 1, 1));
    })?;
    let reps = 200u32;
    let (_, ms_old) = gpu.run_timed(|cmd| {
        for _ in 0..reps {
            gpu.dispatch(cmd, &p_g, bytemuck::bytes_of(&push), (n as u32, 1, 1));
            gpu.dispatch(cmd, &p_f, bytemuck::bytes_of(&push), (n as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &p_a, bytemuck::bytes_of(&StorePush { n: n as u32 }), ((n as u32 + 63) / 64, 1, 1));
            gpu.barrier(cmd);
        }
    })?;
    let (_, ms_new) = gpu.run_timed(|cmd| {
        for _ in 0..reps {
            gpu.dispatch(cmd, &p_n, bytemuck::bytes_of(&push), (n as u32, 1, 1));
            gpu.barrier(cmd);
        }
    })?;
    println!("ctrl timed: old {:.4} ms/call  fused {:.4} ms/call", ms_old / reps as f64, ms_new / reps as f64);
    let a = bytes_to_f32(&gpu.download(&dold, (n * 4) as u64)?);
    let b = bytes_to_f32(&gpu.download(&dnew, (n * 4) as u64)?);
    let mut m = 0.0f64; let mut pk = 0.0f64;
    for i in 0..n { m = m.max((a[i] as f64 - b[i] as f64).abs()); pk = pk.max((a[i] as f64).abs()); }
    println!("control chain old-vs-fused: max_abs={m:.3e} rel={:.3e} (n={n})", m / pk.max(1e-12));
    Ok(())
}
