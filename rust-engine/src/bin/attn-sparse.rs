// attn-sparse: the gates for the pq88w + tail-vector sparse KV path, built one
// stage at a time, each stage reported with its own measured number.
//
//   cargo run --release --bin attn-sparse -- gather
//   cargo run --release --bin attn-sparse -- gather --keys 500000 --union 0.1134
//
// Stage 1 (this file, `gather`): the deciding measurement. The sparse route
// reads 0.581 GB/token instead of 5.12 GB, but it reads it as 160 B rows at an
// 11% density. The only sparse gather ever measured on this card was 34 GB/s
// **on one workgroup**, which is a latency measurement, not a bandwidth one.
// This bench runs the real shape: 8 KV heads, 500K keys, 56,700 selected rows
// per head, sorted indices, 6 sectors per row, tens of thousands of workgroups.
// Modes 0/1/2 are read-only (the indirect attention pattern), compacting
// gather, and a dense stream over the same bytes for calibration.
use anyhow::Result;
use ash::vk;
use std::time::Instant;

#[path = "../gpu.rs"]
mod gpu;
use gpu::{Buf, Gpu};

const GATHER_SPV: &[u8] = include_bytes!("../../shaders/kv_gather.spv");

const NH: usize = 24;
const NKV: usize = 8;
const ROW_U4: usize = 5; // 80 B of q4_0 (4 blocks of 18 B padded to 20)
const ROW_B: usize = 80;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push {
    n_sel: u32,
    max_keys: u32,
    n_kv: u32,
    mode: u32,
    n_u4: u32,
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
    fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

/// Three selection profiles, all at the measured 11.34% union.
///  - uniform: every key equally likely; spacing is the geometric worst case.
///  - clustered: the real profile. The recent window holds 19.9% of the mass in
///    0.8% of the keys, so the top-f set concentrates at the query end.
///  - unsorted: uniform, then shuffled, to price sorting itself.
fn make_indices(n: usize, k: usize, profile: &str, rng: &mut Rng) -> Vec<u32> {
    let mut v: Vec<u32> = Vec::with_capacity(k);
    match profile {
        "clustered" => {
            // 45% of the picks inside the last 4% of positions, 55% uniform.
            let hot = n - n * 4 / 100;
            let n_hot = k * 45 / 100;
            let mut seen = vec![0u8; n];
            while v.len() < n_hot {
                let j = hot + (rng.next() as usize) % (n - hot);
                if seen[j] == 0 { seen[j] = 1; v.push(j as u32); }
            }
            while v.len() < k {
                let j = (rng.next() as usize) % n;
                if seen[j] == 0 { seen[j] = 1; v.push(j as u32); }
            }
        }
        _ => {
            // exact-size uniform sample: stride with jitter, then sort.
            let mut seen = vec![0u8; n];
            while v.len() < k {
                let j = (rng.next() as usize) % n;
                if seen[j] == 0 { seen[j] = 1; v.push(j as u32); }
            }
        }
    }
    v.sort_unstable();
    if profile == "unsorted" {
        for i in (1..v.len()).rev() {
            let j = (rng.next() as usize) % (i + 1);
            v.swap(i, j);
        }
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
    println!("geometry: {max_keys} keys x {NKV} KV heads x {ROW_B} B = {:.1} MB per tensor, \
              {n_sel} selected/head ({:.2}%), {:.1} MB of K+V moved per visit",
        src_bytes as f64 / 1e6, 100.0 * n_sel as f64 / max_keys as f64,
        2.0 * total_rows as f64 * ROW_B as f64 / 1e6);

    let us = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let k = gpu.create_buffer(src_bytes, us, false)?;
    let v = gpu.create_buffer(src_bytes, us, false)?;
    let dk = gpu.create_buffer(dst_bytes, us, false)?;
    let dv = gpu.create_buffer(dst_bytes, us, false)?;
    let ixb = gpu.create_buffer((n_sel * 4) as u64, us, false)?;
    let nwg_max = ((total_rows * 6 + 127) / 128) as u64;
    let ck = gpu.create_buffer((nwg_max * 4) as u64, us, false)?;

    // fill K/V with a cheap pattern so the read is real work, not a zero page
    let mut fill = vec![0u32; (src_bytes / 4) as usize];
    let mut s: u64 = 0x1234_5678_9abc_def0;
    for x in fill.iter_mut() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *x = s as u32;
    }
    let t0 = Instant::now();
    gpu.upload(&k, bytemuck::cast_slice(&fill))?;
    gpu.upload(&v, bytemuck::cast_slice(&fill))?;
    println!("upload {:.1} MB in {:.1} s", 2.0 * src_bytes as f64 / 1e6, t0.elapsed().as_secs_f64());

    let p = gpu.pipe(GATHER_SPV, 6, 20)?;
    gpu.bind(&p, &[&k, &v, &ixb, &dk, &dv, &ck]);

    let mut rng = Rng::new();
    let mut results: Vec<(String, f64, f64, f64)> = Vec::new();
    for profile in ["uniform", "clustered", "unsorted"] {
        let idx = make_indices(max_keys, n_sel, profile, &mut rng);
        gpu.upload(&ixb, bytemuck::cast_slice(&idx))?;
        let nwg = ((total_rows * 6 + 127) / 128) as u32;
        let mut best = [f64::INFINITY; 2];
        for _ in 0..6 {
            for (m, mode) in [0u32, 1u32].iter().enumerate() {
                let pr = Push { n_sel: n_sel as u32, max_keys: max_keys as u32,
                    n_kv: NKV as u32, mode: *mode, n_u4: 0 };
                let (_, ms) = gpu.run_timed(|c| gpu.dispatch(c, &p, bytemuck::bytes_of(&pr), (nwg, 1, 1)))?;
                best[m] = best[m].min(ms);
            }
        }
        let moved = 2.0 * total_rows as f64 * ROW_B as f64;      // useful bytes
        let fetched = 2.0 * total_rows as f64 * 96.0;            // 3 sectors/row
        println!("  {profile:9} probe {:6.2} ms  {:6.1} GB/s useful  {:6.1} GB/s fetched  |  gather {:6.2} ms  \
                  {:.1} GB/s r+w (write {:.1} MB)",
            best[0], moved / best[0] / 1e6, fetched / best[0] / 1e6, best[1],
            (moved + 2.0 * total_rows as f64 * 80.0) / best[1] / 1e6, 2.0 * total_rows as f64 * 80.0 / 1e6);
        results.push((profile.to_string(), best[0], best[1], moved / best[0] / 1e6));
    }

    // Dense stream over the same useful bytes, for the achievable ceiling.
    let n_u4 = (n_sel * NKV * ROW_U4) as u32;
    let nwg_s = ((n_u4 as u64 + 127) / 128) as u32;
    let mut best = f64::INFINITY;
    for _ in 0..6 {
        let pr = Push { n_sel: 0, max_keys: 0, n_kv: 0, mode: 2, n_u4 };
        let (_, ms) = gpu.run_timed(|c| gpu.dispatch(c, &p, bytemuck::bytes_of(&pr), (nwg_s, 1, 1)))?;
        best = best.min(ms);
    }
    // mode 2 reads n_u4 uvec4 from K = per-visit bytes of one tensor,
    // scaled to the K+V total.
    let stream_bytes = 2.0 * total_rows as f64 * ROW_B as f64;
    println!("  stream    {:6.2} ms  {:6.1} GB/s (dense read of the same {:.1} MB)",
        best, stream_bytes / best / 1e6, stream_bytes / 1e6);

    // ... and over the whole 5.12 GB dense cache, the thing being replaced.
    let full = (NKV * max_keys * ROW_B * 2 * 8) as u64;
    let full_u4 = (full / 16) as u32;
    let nwg_f = ((full_u4 as u64 + 127) / 128) as u32;
    let mut best_f = f64::INFINITY;
    for _ in 0..3 {
        let pr = Push { n_sel: 0, max_keys: 0, n_kv: 0, mode: 2, n_u4: (full / 2 / 16) as u32 };
        let (_, ms) = gpu.run_timed(|c| {
            for _ in 0..8 {
                gpu.dispatch(c, &p, bytemuck::bytes_of(&pr), (nwg_f, 1, 1));
            }
        })?;
        best_f = best_f.min(ms);
    }
    println!("  8 dense visits over {:.2} GB: {:.2} ms  {:.1} GB/s  (the term being replaced)",
        full as f64 / 1e9, best_f, full as f64 / best_f / 1e6);
    Ok(())
}
