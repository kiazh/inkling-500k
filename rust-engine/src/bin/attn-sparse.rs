// attn-sparse: the gates for the pq88w + tail-vector sparse KV path, built one
// stage at a time, each stage reported with its own measured number.
//
//   cargo run --release --bin attn-sparse -- gather
//   cargo run --release --bin attn-sparse -- gather --keys 500000 --union 0.1134
//
// Stage 1 (`gather`): the deciding measurement. The sparse route reads 0.581
// GB/token instead of 5.12 GB, but it reads it as 160 B rows at an 11% density.
// The only sparse gather ever measured on this card was 34 GB/s **on one
// workgroup**, which is a latency measurement, not a bandwidth one. This bench
// runs the real shape and sweeps the three things that can move the number:
// density (how far apart consecutive selected keys are), layout (separate K/V
// planes vs interleaved per key), and order (sorted vs the raw selector output).
use anyhow::Result;
use ash::vk;
use std::time::Instant;

#[path = "../gpu.rs"]
mod gpu;
use gpu::{Buf, Gpu};

const GATHER_SPV: &[u8] = include_bytes!("../../shaders/kv_gather.spv");

const NKV: usize = 8;
const ROW_B: usize = 80; // one tensor's row for one key

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push {
    n_sel: u32,
    max_keys: u32,
    n_kv: u32,
    mode: u32,
    n_u4: u32,
    chunk: u32,
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("gather");
    let mut max_keys = 500_000usize;
    let mut union = 0.1134f64;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--keys" => { max_keys = args[i + 1].parse()?; i += 2; }
            "--union" => { union = args[i + 1].parse()?; i += 2; }
            _ => { i += 1; }
        }
    }
    match cmd {
        "gather" => gather(max_keys, union),
        other => { eprintln!("unknown stage {other} (have: gather)"); Ok(()) }
    }
}

// Deterministic RNG so every A/B in this file is fixed-seed.
struct Rng(u64);
impl Rng {
    fn new() -> Self { Rng(0x9e37_79b9_7f4a_7c15) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0
    }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

/// Selection profiles at a fixed count. `uniform` is the geometric worst case
/// for any stride argument; `clustered` follows the measured mass profile (the
/// recent window holds 19.9% of the mass in 0.8% of the keys, so the top-f set
/// concentrates at the query end); `unsorted` prices sorting itself.
fn make_indices(n: usize, k: usize, profile: &str, rng: &mut Rng) -> Vec<u32> {
    let k = k.min(n);
    let mut seen = vec![0u8; n];
    let mut v: Vec<u32> = Vec::with_capacity(k);
    match profile {
        "clustered" => {
            let hot = n - n * 8 / 100;          // last 8% of positions
            let n_hot = (k * 30 / 100).min(hot / 2);
            while v.len() < n_hot {
                let j = hot + rng.below(n - hot);
                if seen[j] == 0 { seen[j] = 1; v.push(j as u32); }
            }
        }
        _ => {}
    }
    let mut guard = 0usize;
    while v.len() < k {
        let j = rng.below(n);
        if seen[j] == 0 { seen[j] = 1; v.push(j as u32); }
        guard += 1;
        if guard > 200 * n { break; }           // never hang on an over-tight pool
    }
    v.sort_unstable();
    if profile == "unsorted" {
        for i in (1..v.len()).rev() { v.swap(i, rng.below(i + 1)); }
    }
    v
}

fn gather(max_keys: usize, union: f64) -> Result<()> {
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    let n_sel = (max_keys as f64 * union).round() as usize;
    let total_rows = n_sel * NKV;
    let src_bytes = (NKV * max_keys * ROW_B) as u64;
    let dst_bytes = (NKV * n_sel * ROW_B) as u64;
    println!("geometry: {max_keys} keys x {NKV} KV heads x {ROW_B} B = {:.1} MB per tensor; \
              {n_sel} selected/head ({:.2}%), {:.1} MB of K+V per visit",
        src_bytes as f64 / 1e6, 100.0 * n_sel as f64 / max_keys as f64,
        2.0 * total_rows as f64 * ROW_B as f64 / 1e6);

    let us = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let k = gpu.create_buffer(src_bytes, us, false)?;
    let v = gpu.create_buffer(src_bytes, us, false)?;
    let iv = gpu.create_buffer(2 * src_bytes, us, false)?;
    let dk = gpu.create_buffer(dst_bytes, us, false)?;
    let dv = gpu.create_buffer(dst_bytes, us, false)?;
    let ixb = gpu.create_buffer((max_keys * 4) as u64, us, false)?;
    let nwg_max = ((total_rows * 6 + 127) / 128) as u64;
    let ck = gpu.create_buffer((nwg_max * 4).max(4096) as u64, us, false)?;

    // a real bit pattern, so nothing is a zero page
    let mut fill = vec![0u32; (src_bytes / 4) as usize];
    let mut s: u64 = 0x1234_5678_9abc_def0;
    for x in fill.iter_mut() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *x = s as u32;
    }
    let t0 = Instant::now();
    gpu.upload(&k, bytemuck::cast_slice(&fill))?;
    gpu.upload(&v, bytemuck::cast_slice(&fill))?;
    // interleaved layout: key i is 10 uvec4 = K row then V row
    let mut il = vec![0u32; (2 * src_bytes / 4) as usize];
    for h in 0..NKV {
        for j in 0..max_keys {
            let src = (h * max_keys + j) * 20;
            let dst = (h * max_keys + j) * 40;
            il[dst..dst + 20].copy_from_slice(&fill[src..src + 20]);
            il[dst + 20..dst + 40].copy_from_slice(&fill[src..src + 20]);
        }
    }
    gpu.upload(&iv, bytemuck::cast_slice(&il))?;
    println!("upload {:.1} MB in {:.1} s", 3.0 * src_bytes as f64 / 1e6, t0.elapsed().as_secs_f64());

    let p = gpu.pipe(GATHER_SPV, 6, 24)?;
    gpu.bind(&p, &[&k, &v, &ixb, &dk, &dv, &ck]);

    let run = |mode: u32, per_row: u32, chunk: u32, n_sel: usize| -> Result<f64> {
        let nwg = ((n_sel as u64 * NKV as u64 * per_row as u64 + 127) / 128) as u32;
        let pr = Push { n_sel: n_sel as u32, max_keys: max_keys as u32, n_kv: NKV as u32,
            mode, n_u4: 0, chunk };
        let mut best = f64::INFINITY;
        for _ in 0..6 {
            let (_, ms) = gpu.run_timed(|c| gpu.dispatch(c, &p, bytemuck::bytes_of(&pr), (nwg, 1, 1)))?;
            best = best.min(ms);
        }
        Ok(best)
    };

    let mut rng = Rng::new();
    let idx = make_indices(max_keys, n_sel, "uniform", &mut rng);
    gpu.upload(&ixb, bytemuck::cast_slice(&idx))?;

    // ---- the ceiling: what a dense sequential read gets on this card ----
    let full = (NKV * max_keys * ROW_B * 2) as f64;      // K+V for one visit
    let n_u4 = (full as u64 / 16) as u32;
    let mut best = f64::INFINITY;
    for _ in 0..6 {
        let pr = Push { n_sel: 0, max_keys: 0, n_kv: 0, mode: 2, n_u4, chunk: 0 };
        let nwg = ((n_u4 as u64 + 127) / 128) as u32;
        let (_, ms) = gpu.run_timed(|c| gpu.dispatch(c, &p, bytemuck::bytes_of(&pr), (nwg, 1, 1)))?;
        best = best.min(ms);
    }
    println!("  stream    one visit dense ({:.1} MB): {:6.2} ms  {:6.1} GB/s", full / 1e6, best, full / best / 1e6);

    // ---- density sweep, both layouts ----
    println!("  {:<22} {:>9} {:>9} {:>9} {:>9}", "arm", "ms", "GB/s used", "GB/s fetch", "bytes/row");
    for &u in &[1.0f64, 0.5, 0.25, 0.1134, 0.05] {
        let ns = ((max_keys as f64 * u).round() as usize).max(1);
        let idxs = make_indices(max_keys, ns, "uniform", &mut rng);
        gpu.upload(&ixb, bytemuck::cast_slice(&idxs))?;
        let used = 2.0 * ns as f64 * NKV as f64 * ROW_B as f64;
        let ms = run(0, 6, 0, ns)?;
        let ms_i = run(3, 5, 0, ns)?;
        println!("  separate  u={:<5.2}           {:6.2}  {:7.1}  {:7.1}  {:6.0}", u, ms, used / ms / 1e6,
            used * 1.2 / ms / 1e6, 160.0);
        println!("  interleave u={:<5.2}          {:6.2}  {:7.1}  {:7.1}  {:6.0}", u, ms_i, used / ms_i / 1e6,
            used / ms_i / 1e6, 160.0);
    }

    // ---- at the operating point: order, MLP, staging, block reads ----
    let mut rng2 = Rng::new();
    for profile in ["uniform", "clustered", "unsorted"] {
        let idxs = make_indices(max_keys, n_sel, profile, &mut rng2);
        gpu.upload(&ixb, bytemuck::cast_slice(&idxs))?;
        let used = 2.0 * total_rows as f64 * ROW_B as f64;
        let sep = run(0, 6, 0, n_sel)?;
        let ilv = run(3, 5, 0, n_sel)?;
        let rowm = run(5, 1, 0, n_sel)?;
        let gat = run(1, 6, 0, n_sel)?;
        println!("  {profile:9} 11.34%: sep {:5.2} ms ({:5.1} GB/s) | interleaved {:5.2} ms ({:5.1} GB/s) | \
                  row-thread {:5.2} ms ({:5.1} GB/s) | +write {:5.2} ms ({:5.1} GB/s r+w)",
            sep, used / sep / 1e6, ilv, used / ilv / 1e6, rowm, used / rowm / 1e6, gat,
            (used + used) / gat / 1e6);
    }

    // block reads: `chunk` consecutive keys per selected index, as one unit
    for chunk in [2u32, 4, 8] {
        let idxs = make_indices(max_keys, n_sel, "uniform", &mut rng2);
        gpu.upload(&ixb, bytemuck::cast_slice(&idxs))?;
        let per = (chunk as u64 * 10 / 2) as u32;              // 32 B sectors per block
        let ms = run(4, per, chunk, n_sel)?;
        let bytes = 2.0 * total_rows as f64 * chunk as f64 * ROW_B as f64;
        println!("  block x{chunk:<2} 11.34%: {:.2} ms, {:.1} MB read ({:.1}x useful), {:.1} GB/s",
            ms, bytes / 1e6, chunk as f64, bytes / ms / 1e6);
    }
    Ok(())
}
