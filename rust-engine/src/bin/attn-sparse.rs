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
use gpu::{Gpu, Pipe};

const GATHER_SPV: &[u8] = include_bytes!("../../shaders/kv_gather.spv");
const PQ_LUT_SPV: &[u8] = include_bytes!("../../shaders/pq_lut.spv");
const PQ_THRESH_SPV: &[u8] = include_bytes!("../../shaders/pq_thresh.spv");
const PQ_SCAN_SPV: &[u8] = include_bytes!("../../shaders/pq_scan.spv");

const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const ROW_B: usize = 80; // one tensor's row for one key
const CHUNK: usize = 2048;
const STRIDE: usize = 64;         // subsample for the threshold: 129K/64 = 2018 points
const FRAC: f32 = 0.05 * 1.10;    // f=5% with 10% headroom against sample error (env FRAC overrides)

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
        "sel" => {
            let dir = args.get(2).cloned().unwrap_or_else(||
                "../results/raw/sparse-128k-final/dump".to_string());
            let pqp = args.get(3).cloned().unwrap_or_else(||
                "../results/raw/refine/refine-pq88w.bin".to_string());
            let outp = args.get(4).cloned().unwrap_or_else(||
                "../results/raw/sparse-gpu/sel-gpu.bin".to_string());
            selector(&dir, &pqp, &outp)
        }
        // scan throughput at true 500K geometry: the real pq88w codes tiled 4x,
        // a 500K-long position index, 8 layers per token. Timing only; the union
        // percentage of a tiled cache means nothing.
        "selb" => {
            let pqp = args.get(2).cloned().unwrap_or_else(||
                "../results/raw/refine/refine-pq88w.bin".to_string());
            sel_bench(&pqp, 500_000)
        }
        "seldbg" => {
            let dir = args.get(2).cloned().unwrap_or_else(||
                "../results/raw/sparse-128k-final/dump".to_string());
            let pqp = args.get(3).cloned().unwrap_or_else(||
                "../results/raw/refine/refine-pq88w.bin".to_string());
            let outp = args.get(4).cloned().unwrap_or_else(||
                "../results/raw/sparse-gpu/dbg".to_string());
            let t: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
            sel_debug(&dir, &pqp, &outp, t)
        }
        other => { eprintln!("unknown stage {other} (have: gather, sel)"); Ok(()) }
    }
}

// ---------------- dump + pq cache (same format attn-refine writes) ----------------

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_i32(path: &str) -> Vec<i32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_f16(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    b.chunks_exact(2).map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}
fn half_to_f32(h: u16) -> f32 {
    let s = (h >> 15) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            let mut e2 = 127 - 15 + 1; let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 { (s << 31) | (0xff << 23) | (m << 13) }
    else { (s << 31) | ((e + 127 - 15) << 23) | (m << 13) };
    f32::from_bits(bits)
}

struct Sel {
    q: Vec<f32>,        // [t][24][128]
    bias: Vec<f32>,     // [t][24][1025]
    idx: Vec<i32>,      // [t][nkv_t]
    valid: Vec<usize>,  // per token
    nt: usize,
    nkv_t: usize,
    nmax: usize,
    scale: f32,
}
impl Sel {
    fn load(dir: &str) -> Sel {
        let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
        let mut scale = 0.0f32;
        for tok in meta.split_whitespace() {
            if let Some(v) = tok.strip_prefix("kq_scale=") { scale = v.parse().unwrap_or(0.0); }
        }
        let q = read_f32(&format!("{dir}/q.bin"));
        let bias = read_f32(&format!("{dir}/bias.bin"));
        let idx = read_i32(&format!("{dir}/index.bin"));
        let mask = read_f16(&format!("{dir}/mask.bin"));
        let nt = q.len() / (NH * HD);
        let nkv_t = idx.len() / nt;
        let mut valid = vec![0usize; nt];
        for t in 0..nt {
            let mut n = 0;
            for j in 0..nkv_t {
                if mask[j + t * nkv_t].is_finite() { n += 1; }
            }
            valid[t] = n;
        }
        let nmax = *valid.iter().max().unwrap();
        Sel { q, bias, idx, valid, nt, nkv_t, nmax, scale }
    }
}

struct PqCache {
    whiten: Vec<f32>, // [kv][128][128]
    mean: Vec<f32>,   // [kv][128]
    cent: Vec<f32>,   // [kv][8][256][16]
    codes: Vec<u32>,  // [kv][nmax][2]
}
fn load_pq(path: &str) -> PqCache {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("pq cache {path}: {e}"));
    assert_eq!(&b[0..8], b"RFQP2\0\0\0", "bad pq cache magic");
    let nmax = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    let bits = u32::from_le_bytes(b[16..20].try_into().unwrap());
    assert_eq!(bits, 8, "this scan kernel implements the 8-bit sketch only");
    let mut o = 20usize;
    let mut whiten = vec![0.0f32; NKV * HD * HD];
    for x in whiten.iter_mut() {
        *x = f64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as f32;
        o += 8;
    }
    let mut mean = vec![0.0f32; NKV * HD];
    for x in mean.iter_mut() {
        *x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        o += 4;
    }
    let mut cent = vec![0.0f32; NKV * 8 * 256 * 16];
    for x in cent.iter_mut() {
        *x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        o += 4;
    }
    let mut codes = vec![0u32; NKV * nmax * 2];
    for kv in 0..NKV {
        let src = &b[o..o + nmax * 8];
        o += nmax * 8;
        for j in 0..nmax {
            let s = j * 8;
            codes[(kv * nmax + j) * 2] = u32::from_le_bytes(src[s..s + 4].try_into().unwrap());
            codes[(kv * nmax + j) * 2 + 1] = u32::from_le_bytes(src[s + 4..s + 8].try_into().unwrap());
        }
    }
    PqCache { whiten, mean, cent, codes }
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

// ---------------- stage 2: the pq88w selector on the GPU ----------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LutPush { n_split: u32, ksub: u32, dim: u32, hd: u32, scale: f32, qbase: u32 }
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ThrPush { n_keys: u32, nmax: u32, n_heads: u32,
                 stride: u32, t: u32, nkv_t: u32, frac: f32 }
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScanPush { n_keys: u32, nmax: u32, n_heads: u32, n_chunks: u32, t: u32, nkv_t: u32, mode: u32, mask: u32 }

fn scan_want() -> String {
    std::env::var("MODE").unwrap_or_else(|_| "auto".to_string())
}
fn selector(dir: &str, pqpath: &str, outp: &str) -> Result<()> {
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    let d = Sel::load(dir);
    let pq = load_pq(pqpath);
    println!("dump: nt={} nkv_t={} valid {}..{} nmax={} scale={}",
        d.nt, d.nkv_t, d.valid.iter().min().unwrap(), d.valid.iter().max().unwrap(), d.nmax, d.scale);
    let n_chunks = d.nmax.div_ceil(CHUNK);
    println!("selector: {n_chunks} chunks of {CHUNK}, subsample stride {STRIDE}, frac {FRAC:.3}");

    let us = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let qb = gpu.create_buffer((d.nt * NH * HD * 4) as u64, us, false)?;
    let biasb = gpu.create_buffer((d.bias.len() * 4) as u64, us, false)?;
    let idxb = gpu.create_buffer((d.idx.len() * 4) as u64, us, false)?;
    let wht = gpu.create_buffer((pq.whiten.len() * 4) as u64, us, false)?;
    let cent = gpu.create_buffer((pq.cent.len() * 4) as u64, us, false)?;
    let mub = gpu.create_buffer((pq.mean.len() * 4) as u64, us, false)?;
    let codes = gpu.create_buffer((pq.codes.len() * 4) as u64, us, false)?;
    let lut = gpu.create_buffer((NH * (8 * 256 + 1) * 4) as u64, us, false)?;
    let thr = gpu.create_buffer((NH * 4) as u64, us, false)?;
    let selb = gpu.create_buffer((NKV * n_chunks * CHUNK * 4) as u64, us, false)?;
    let cntb = gpu.create_buffer((NKV * n_chunks * 4) as u64, us, false)?;

    gpu.upload(&qb, bytemuck::cast_slice(&d.q))?;
    gpu.upload(&biasb, bytemuck::cast_slice(&d.bias))?;
    gpu.upload(&idxb, bytemuck::cast_slice(&d.idx))?;
    gpu.upload(&wht, bytemuck::cast_slice(&pq.whiten))?;
    gpu.upload(&cent, bytemuck::cast_slice(&pq.cent))?;
    gpu.upload(&mub, bytemuck::cast_slice(&pq.mean))?;
    gpu.upload(&codes, bytemuck::cast_slice(&pq.codes))?;

    let plut = gpu.pipe(PQ_LUT_SPV, 5, 24)?;
    gpu.bind(&plut, &[&qb, &wht, &cent, &mub, &lut]);
    let pthr = gpu.pipe(PQ_THRESH_SPV, 5, 36)?;
    gpu.bind(&pthr, &[&codes, &lut, &idxb, &biasb, &thr]);
    let pscn = gpu.pipe(PQ_SCAN_SPV, 7, 32)?;
    gpu.bind(&pscn, &[&codes, &lut, &idxb, &biasb, &thr, &selb, &cntb]);
    // 1 = atomicOr (default: measured fastest correct path, 3.81 vs 4.30 ms),`n    // 0 = width-dispatched ballot (correct for 32/64-wide subgroups).
    // 1 = atomicOr (default), 0 = width-dispatched ballot. Both correct; the`n    // default is chosen by the measured A/B in docs/kv-sparse-engine.md.
    let scan_mode: u32 = if scan_want() == "ballot" || scan_want() == "0" { 0 } else { 1 };

    let frac_v: f32 = std::env::var("FRAC").ok().and_then(|s| s.parse().ok()).unwrap_or(FRAC);
    // One submission for all tokens: per token the whole selection is three
    // dispatches (LUT over 24 heads, thresholds over 24 heads, scan over
    // 8 KV heads x chunks). The first version submitted and waited per token and
    // measured 4.46 ms/token, which was 135 us of dispatch latency per launch,
    // not bandwidth. Stage masks let the fixed cost (LUT + thresholds, which do
    // not scale with keys) be separated from the marginal scan cost.
    let pass_t = |t: usize, stages: u32| -> Result<()> {
        let n = d.valid[t];
        let ch = n.div_ceil(CHUNK);
        let lp = LutPush { n_split: 8, ksub: 256, dim: 16, hd: 128, scale: d.scale,
                           qbase: (t * NH * HD) as u32 };
        gpu.run(|cmd| {
            if stages & 1 != 0 {
                gpu.dispatch(cmd, &plut, bytemuck::bytes_of(&lp), (NH as u32, 1, 1));
                gpu.barrier(cmd);
            }
            if stages & 2 != 0 {
                let tp = ThrPush { n_keys: n as u32, nmax: d.nmax as u32, n_heads: NH as u32,
                    stride: STRIDE as u32, t: t as u32, nkv_t: d.nkv_t as u32, frac: frac_v };
                gpu.dispatch(cmd, &pthr, bytemuck::bytes_of(&tp), (NH as u32, 1, 1));
                gpu.barrier(cmd);
            }
            if stages & 4 != 0 {
                let sp = ScanPush { n_keys: n as u32, nmax: d.nmax as u32, n_heads: NH as u32,
                    n_chunks: ch as u32, t: t as u32, nkv_t: d.nkv_t as u32, mode: 0, mask: scan_mode };
                gpu.dispatch(cmd, &pscn, bytemuck::bytes_of(&sp), (NKV as u32, ch as u32, 1));
                gpu.barrier(cmd);
            }
        })
    };
    let pass_all = |stages: u32| -> Result<()> {
        for t in 0..d.nt { pass_t(t, stages)?; }
        Ok(())
    };
    let time_mask = |mask: u32| -> Result<f64> {
        let mut b = f64::INFINITY;
        for _ in 0..4 {
            let t0 = Instant::now();
            pass_all(mask)?;
            b = b.min(t0.elapsed().as_secs_f64() * 1e3 / d.nt as f64);
        }
        Ok(b)
    };
    let notime = std::env::var("NOTIME").is_ok();
    let t_lut = if notime { 0.0 } else { time_mask(1)? };
    let t_thr = if notime { 0.0 } else { time_mask(3)? - t_lut };
    let t_scn = if notime { 0.0 } else { time_mask(7)? - time_mask(3)? };
    let best = if notime { 0.0 } else { time_mask(7)? };
    println!("  stages: lut {t_lut:.3} ms/token, thresholds {t_thr:.3}, scan {t_scn:.3} (fixed {:.3})",
        t_lut + t_thr);
    if std::env::var("CAPTURE").map(|s| s == "0").unwrap_or(false) {
        println!("capture skipped (CAPTURE=0)");
        return Ok(());
    }

    // Capture one token at a time: sel/cnt are per-token buffers, so a batched
    // pass leaves only the last token's selection on the device. (That bug cost
    // a 21.3% vs 4.41% correctness reading at an identical 11.5% union - the
    // union size is not a check on the keys.)
    let mut cnt_all: Vec<u32> = Vec::with_capacity(d.nt * n_chunks * NKV);
    let mut sel_all: Vec<u32> = Vec::new();
    for t in 0..d.nt {
        pass_t(t, 7)?;
        let c = gpu.download(&cntb, (NKV * n_chunks * 4) as u64)?;
        cnt_all.extend(c.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())));
        let s = gpu.download(&selb, (NKV * n_chunks * CHUNK * 4) as u64)?;
        sel_all.extend(s.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())));
    }
    let cnt = &cnt_all;
    let all = &sel_all;

    let mut sel_out: Vec<Vec<u32>> = vec![Vec::new(); d.nt * NKV];
    let mut tot = 0usize;
    let mut keys = 0usize;
    for t in 0..d.nt {
        let n = d.valid[t];
        let ch = n.div_ceil(CHUNK);
        keys += n * NKV;
        for kv in 0..NKV {
            let mut v = Vec::new();
            for c in 0..ch {
                let n_c = cnt[t * NKV * n_chunks + kv * n_chunks + c] as usize;
                let base = ((t * NKV + kv) * n_chunks + c) * CHUNK;
                v.extend_from_slice(&all[base..base + n_c]);
            }
            v.sort_unstable();
            v.dedup();
            tot += v.len();
            sel_out[t * NKV + kv] = v;
        }
    }
    let union = tot as f64 / keys as f64;
    if notime {
        println!("union {:.3}% ({} keys/head/visit over {} pairs; timing skipped)",
            100.0 * union, tot / (d.nt * NKV), d.nt * NKV);
    } else {
        println!("scan: {:.3} ms/token at {}K keys (best of 4) = {:.1} GB/s of codes; union {:.3}% \
                  ({} keys/head/visit over {} pairs)", best, d.nmax / 1000,
            (NKV * d.nmax * 8) as f64 / best / 1e6, 100.0 * union, tot / (d.nt * NKV), d.nt * NKV);
        println!("  projected at 500K, 8 layers (256 MB of codes): {:.2} ms/token",
            best * (500_000.0 / d.nmax as f64) * (8.0 / 1.0));
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GPSEL1\0\0");
    buf.extend_from_slice(&(d.nt as u32).to_le_bytes());
    buf.extend_from_slice(&(NKV as u32).to_le_bytes());
    buf.extend_from_slice(&(d.nmax as u32).to_le_bytes());
    for t in 0..d.nt {
        for kv in 0..NKV {
            let v = &sel_out[t * NKV + kv];
            buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for &x in v { buf.extend_from_slice(&x.to_le_bytes()); }
        }
    }
    std::fs::write(outp, &buf)?;
    println!("wrote {outp} ({:.2} MB)", buf.len() as f64 / 1e6);
    Ok(())
}

// One token, every intermediate dumped: LUT, thresholds, per-chunk counts and
// the raw selection slots. This is the instrument the selector was missing - the
// union fraction cannot tell a right-keyed selector from a wrong-keyed one.
fn sel_debug(dir: &str, pqpath: &str, outdir: &str, t: usize) -> Result<()> {
    let gpu = Gpu::new()?;
    let d = Sel::load(dir);
    let pq = load_pq(pqpath);
    let n = d.valid[t];
    let ch = n.div_ceil(CHUNK);
    let nch_all = d.nmax.div_ceil(CHUNK);
    println!("GPU: {}", gpu.name);
    println!("token {t}: n={n} ch={ch} nmax={}", d.nmax);
    std::fs::create_dir_all(outdir)?;

    let us = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let qb = gpu.create_buffer((d.q.len() * 4) as u64, us, false)?;
    let biasb = gpu.create_buffer((d.bias.len() * 4) as u64, us, false)?;
    let idxb = gpu.create_buffer((d.idx.len() * 4) as u64, us, false)?;
    let wht = gpu.create_buffer((pq.whiten.len() * 4) as u64, us, false)?;
    let cent = gpu.create_buffer((pq.cent.len() * 4) as u64, us, false)?;
    let mub = gpu.create_buffer((pq.mean.len() * 4) as u64, us, false)?;
    let codes = gpu.create_buffer((pq.codes.len() * 4) as u64, us, false)?;
    let lut = gpu.create_buffer((NH * (8 * 256 + 1) * 4) as u64, us, false)?;
    let thr = gpu.create_buffer((NH * 4) as u64, us, false)?;
    let selb = gpu.create_buffer((NKV * nch_all * CHUNK * 4) as u64, us, false)?;
    let cntb = gpu.create_buffer((NKV * nch_all * 4) as u64, us, false)?;
    gpu.upload(&qb, bytemuck::cast_slice(&d.q))?;
    gpu.upload(&biasb, bytemuck::cast_slice(&d.bias))?;
    gpu.upload(&idxb, bytemuck::cast_slice(&d.idx))?;
    gpu.upload(&wht, bytemuck::cast_slice(&pq.whiten))?;
    gpu.upload(&cent, bytemuck::cast_slice(&pq.cent))?;
    gpu.upload(&mub, bytemuck::cast_slice(&pq.mean))?;
    gpu.upload(&codes, bytemuck::cast_slice(&pq.codes))?;

    let plut = gpu.pipe(PQ_LUT_SPV, 5, 24)?;
    gpu.bind(&plut, &[&qb, &wht, &cent, &mub, &lut]);
    let pthr = gpu.pipe(PQ_THRESH_SPV, 5, 36)?;
    gpu.bind(&pthr, &[&codes, &lut, &idxb, &biasb, &thr]);
    let pscn = gpu.pipe(PQ_SCAN_SPV, 7, 32)?;
    gpu.bind(&pscn, &[&codes, &lut, &idxb, &biasb, &thr, &selb, &cntb]);
    // 1 = atomicOr (default), 0 = width-dispatched ballot. Both correct; the`n    // default is chosen by the measured A/B in docs/kv-sparse-engine.md.
    let scan_mode: u32 = if scan_want() == "ballot" || scan_want() == "0" { 0 } else { 1 };

    let lp = LutPush { n_split: 8, ksub: 256, dim: 16, hd: 128, scale: d.scale,
                       qbase: (t * NH * HD) as u32 };
    let frac_v: f32 = std::env::var("FRAC").ok().and_then(|s| s.parse().ok()).unwrap_or(FRAC);
    let tp = ThrPush { n_keys: n as u32, nmax: d.nmax as u32, n_heads: NH as u32,
        stride: STRIDE as u32, t: t as u32, nkv_t: d.nkv_t as u32, frac: frac_v };
    let sp = ScanPush { n_keys: n as u32, nmax: d.nmax as u32, n_heads: NH as u32,
        n_chunks: ch as u32, t: t as u32, nkv_t: d.nkv_t as u32, mode: 0, mask: scan_mode };
    gpu.run(|cmd| {
        gpu.dispatch(cmd, &plut, bytemuck::bytes_of(&lp), (NH as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &pthr, bytemuck::bytes_of(&tp), (NH as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &pscn, bytemuck::bytes_of(&sp), (NKV as u32, ch as u32, 1));
        gpu.barrier(cmd);
    })?;

    let l = gpu.download(&lut, (NH * 2049 * 4) as u64)?;
    let th = gpu.download(&thr, (NH * 4) as u64)?;
    let c = gpu.download(&cntb, (NKV * nch_all * 4) as u64)?;
    let s = gpu.download(&selb, (NKV * nch_all * CHUNK * 4) as u64)?;
    std::fs::write(format!("{outdir}/lut.bin"), &l)?;
    std::fs::write(format!("{outdir}/thr.bin"), &th)?;
    std::fs::write(format!("{outdir}/cnt.bin"), &c)?;
    std::fs::write(format!("{outdir}/sel.bin"), &s)?;
    std::fs::write(format!("{outdir}/dbg-meta.txt"), format!("t={t}\nn={n}\nch={ch}\nnmax={}\nfrac={frac_v}\nn_chunks={nch_all}\n", d.nmax))?;
    let tf: Vec<f32> = th.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
    println!("thr[0..6] = {:.6?}", &tf[..6]);
    let cf: Vec<u32> = c.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
    let tot: u32 = (0..NKV).map(|kv| cf[kv * nch_all..][..ch].iter().sum::<u32>()).sum();
    println!("union {tot} / {} = {:.3}%", n * NKV, 100.0 * tot as f64 / (n as f64 * NKV as f64));
    println!("wrote {outdir}/{{lut,thr,cnt,sel}}.bin");
    Ok(())
}

fn sel_bench(pqpath: &str, n_keys: usize) -> Result<()> {    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    let pq = load_pq(pqpath);
    let nmax = pq.codes.len() / (NKV * 2);
    let reps = n_keys.div_ceil(nmax);
    let nm = nmax * reps;
    println!("codes: {nmax} real keys per head, tiled {reps}x to {nm} ({} >= {n_keys})", nm >= n_keys);

    // tile the codes
    let mut cod = Vec::with_capacity(NKV * nm * 2);
    for kv in 0..NKV {
        for _ in 0..reps {
            cod.extend_from_slice(&pq.codes[kv * nmax * 2..(kv + 1) * nmax * 2]);
        }
    }
    let us = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let codes = gpu.create_buffer((cod.len() * 4) as u64, us, false)?;
    gpu.upload(&codes, bytemuck::cast_slice(&cod))?;
    // position index: min(1024, n-1-j)
    let mut idx = vec![0i32; n_keys];
    for j in 0..n_keys { idx[j] = (n_keys - 1 - j).min(1024) as i32; }
    let idxb = gpu.create_buffer((n_keys * 4) as u64, us, false)?;
    gpu.upload(&idxb, bytemuck::cast_slice(&idx))?;
    // a LUT and thresholds with the right shape (values from one real query)
    let mut lut = vec![0.0f32; NH * 2049];
    for h in 0..NH {
        for i in 0..2048 { lut[h * 2049 + i] = ((i % 97) as f32) * 0.001 + (h as f32) * 0.01; }
        lut[h * 2049 + 2048] = 0.5;
    }
    let lutb = gpu.create_buffer((lut.len() * 4) as u64, us, false)?;
    gpu.upload(&lutb, bytemuck::cast_slice(&lut))?;
    let bias = vec![0.0f32; NH * 1025];
    let biasb = gpu.create_buffer((bias.len() * 4) as u64, us, false)?;
    gpu.upload(&biasb, bytemuck::cast_slice(&bias))?;
    let thr = gpu.create_buffer((NH * 4) as u64, us, false)?;
    let mut tv = vec![0.0f32; NH];
    for h in 0..NH { tv[h] = 0.03 + 0.01 * (h as f32); }
    gpu.upload(&thr, bytemuck::cast_slice(&tv))?;
    let n_chunks = nm.div_ceil(CHUNK);
    let selb = gpu.create_buffer((NKV * n_chunks * CHUNK * 4) as u64, us, false)?;
    let cntb = gpu.create_buffer((NKV * n_chunks * 4) as u64, us, false)?;

    let pscn = gpu.pipe(PQ_SCAN_SPV, 7, 32)?;
    gpu.bind(&pscn, &[&codes, &lutb, &idxb, &biasb, &thr, &selb, &cntb]);
    // 1 = atomicOr (default), 0 = width-dispatched ballot. Both correct; the
    // default is chosen by the measured A/B in docs/kv-sparse-engine.md.
    let scan_mode: u32 = if scan_want() == "ballot" || scan_want() == "0" { 0 } else { 1 };
    let mut sp = ScanPush { n_keys: n_keys as u32, nmax: nm as u32, n_heads: NH as u32,
        n_chunks: n_chunks as u32, t: 0, nkv_t: n_keys as u32, mode: 0, mask: scan_mode };
    if let Ok(m) = std::env::var("NOLUT") { if let Ok(v) = m.parse() { sp.mode = v; } }
    let bytes = (NKV * n_keys * 8) as f64;
    println!("one layer-visit: {:.1} MB of codes, {} workgroups of 128", bytes / 1e6,
        NKV * n_chunks);
    let mut best1 = f64::INFINITY;
    for _ in 0..6 {
        let (_, ms) = gpu.run_timed(|c| gpu.dispatch(c, &pscn, bytemuck::bytes_of(&sp),
            (NKV as u32, n_chunks as u32, 1)))?;
        best1 = best1.min(ms);
    }
    println!("  one visit: {best1:.3} ms  {:.1} GB/s", bytes / best1 / 1e6);
    let mut best8 = f64::INFINITY;
    for _ in 0..6 {
        let (_, ms) = gpu.run_timed(|c| {
            for _ in 0..8 {
                gpu.dispatch(c, &pscn, bytemuck::bytes_of(&sp), (NKV as u32, n_chunks as u32, 1));
                gpu.barrier(c);
            }
        })?;
        best8 = best8.min(ms);
    }
    println!("  8 layers (256 MB, one token): {best8:.3} ms  {:.1} GB/s", 8.0 * bytes / best8 / 1e6);

    // The same bytes with the known-good streaming pattern (kv_gather mode 2,
    // grid = one workgroup per 128 uvec4): if this is fast, the scan kernel's
    // structure is the problem; if it is not, the buffer/grid is.
    let pg = gpu.pipe(GATHER_SPV, 7, 24)?;
    let dkb = gpu.create_buffer(1024, us, false)?;
    let dvb = gpu.create_buffer(1024, us, false)?;
    let ckb = gpu.create_buffer(1 << 20, us, false)?;
    gpu.bind(&pg, &[&codes, &codes, &idxb, &dkb, &dvb, &ckb, &codes]);
    let n_u4 = (bytes as u64 / 16) as u32;
    let nwg = ((n_u4 as u64 + 127) / 128) as u32;
    let pr = Push { n_sel: 0, max_keys: 0, n_kv: 0, mode: 2, n_u4, chunk: 0 };
    let mut bests = f64::INFINITY;
    for _ in 0..6 {
        let (_, ms) = gpu.run_timed(|c| gpu.dispatch(c, &pg, bytemuck::bytes_of(&pr), (nwg, 1, 1)))?;
        bests = bests.min(ms);
    }
    println!("  same bytes, streaming pattern: {bests:.3} ms  {:.1} GB/s", bytes / bests / 1e6);
    Ok(())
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

    let p = gpu.pipe(GATHER_SPV, 7, 24)?;
    gpu.bind(&p, &[&k, &v, &ixb, &dk, &dv, &ck, &iv]);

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

    // Cold variant: rotate the selection between reps, so no rep reads the set
    // the previous rep left in the 96 MB Infinity Cache. In the token loop the
    // eight global visits are eight different 72.6 MB sets, so they cannot stay
    // resident; this is the honest rate. (Rotating by a stride keeps the sorted
    // order and the spacing distribution, and changes every address.)
    let run_cold = |mode: u32, per_row: u32, n_sel: usize, idx: &[u32]| -> Result<(f64, f64)> {
        let nwg = ((n_sel as u64 * NKV as u64 * per_row as u64 + 127) / 128) as u32;
        let pr = Push { n_sel: n_sel as u32, max_keys: max_keys as u32, n_kv: NKV as u32,
            mode, n_u4: 0, chunk: 0 };
        let mut best = f64::INFINITY;
        let mut first = f64::NAN;
        for r in 0..6usize {
            let rot: Vec<u32> = if r == 0 {
                idx.to_vec()
            } else {
                let mut v: Vec<u32> = idx.iter()
                    .map(|&x| ((x as usize + r * (max_keys / 6 + 1)) % max_keys) as u32).collect();
                v.sort_unstable();
                v
            };
            gpu.upload(&ixb, bytemuck::cast_slice(&rot))?;
            let (_, ms) = gpu.run_timed(|c| gpu.dispatch(c, &p, bytemuck::bytes_of(&pr), (nwg, 1, 1)))?;
            if r == 0 { first = ms; }
            best = best.min(ms);
        }
        Ok((first, best))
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
        let (_, sc) = run_cold(0, 6, n_sel, &idxs)?;
        let (f0, si) = run_cold(3, 5, n_sel, &idxs)?;
        gpu.upload(&ixb, bytemuck::cast_slice(&idxs))?;
        let warm = run(3, 5, 0, n_sel)?;
        let rowm = run(5, 1, 0, n_sel)?;
        let gat = run(1, 6, 0, n_sel)?;
        println!("  {profile:9} 11.34%: separate {:5.2} ms ({:5.1} GB/s) | interleaved cold {:5.2} ms ({:5.1} GB/s, \
                  first {:.2}) warm {:5.2} ms ({:5.1} GB/s) | row-thread {:5.2} ms ({:5.1} GB/s) | \
                  +staging write {:5.2} ms ({:5.1} GB/s r+w)",
            sc, used / sc / 1e6, si, used / si / 1e6, f0, warm, used / warm / 1e6,
            rowm, used / rowm / 1e6, gat, (used + used) / gat / 1e6);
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











