// prefill-attn2: old vs new global-prefill attention kernel, one GPU run.
//
// Measures attn_prefill_64.spv (the kernel that produced the 152-min 500K
// prefill) against shaders/attn_prefill2.comp variants at the two production
// shapes and checks every variant against the old kernel's output.
//
// CPU-only part runs first and needs no device:
//   --cpu-selftest   segment-boundary proof + nibble-space dot equivalence
//
// GPU part (ONE run, after the owning job releases the card):
//   prefill-attn2.exe --shapes 16k,128k [--reps 3] [--sweep]
//   prefill-attn2.exe --shapes 475k,128k --reps 1 --variants q4d1,q4d0,vk2
//
// The first GPU run found the shape bug this harness always had: a single
// 16K-query submit is 0.7 s at 16K keys but ~10 s at 128K and ~65 s at 475K,
// which trips the Windows TDR watchdog (2 s default) and loses the device.
// run_attn() now splits the grid exactly like the engine's record_attn
// (step = 64*16384/n_keys blocks, one submit each), so 128K and 475K are
// measurable and the timing includes the production submit pattern.
//
// Shapes are the last chunk of a c-chunk prefill: q0 = c*16384, n_q = 16384,
// n_keys = q0 + n_q, in the engine's q4_0 KV layout.  Synthetic data, same
// generator seed for every variant, so the only difference between runs is the
// kernel.
//
// Build: scripts/bench-prefill-attn2.ps1 (shaders + cargo) then run it.

use anyhow::{bail, Result};
use ash::vk;
use std::time::Instant;

#[path = "../gpu.rs"]
mod gpu;
use gpu::{bytes_to_f32, f32_bytes, Buf, Gpu, Pipe};

const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const EXTENT: u32 = 1024;
const TAU_FLOOR: u32 = 8192;
const TAU_ALPHA: f32 = 0.1;
const CHUNK: usize = 16384;
const N_CHUNK: usize = 31;
const LAST_CHUNK: usize = 8475;
const VISITS_GLOBAL: f64 = 8.0;
/// run69 measured wall / the share of it the fit attributes to global attention
const RUN69_WALL_MIN: f64 = 151.7;
const RUN69_ATTN_MIN: f64 = 136.5; // 0.90 * 151.7, inferred (see the analysis doc)

// ---------------------------------------------------------------- kernels
const SPV_OLD: &[u8] = include_bytes!("../../shaders/attn_prefill_64.spv");
const SPV_Q2D1: &[u8] = include_bytes!("../../shaders/attn_prefill2_q2d1.spv");
const SPV_Q2D1K2: &[u8] = include_bytes!("../../shaders/attn_prefill2_q2d1k2.spv");
const SPV_Q2D0: &[u8] = include_bytes!("../../shaders/attn_prefill2_q2d0.spv");
const SPV_Q4D1: &[u8] = include_bytes!("../../shaders/attn_prefill2_q4d1.spv");
const SPV_Q4D1K2: &[u8] = include_bytes!("../../shaders/attn_prefill2_q4d1k2.spv");
const SPV_Q4D0: &[u8] = include_bytes!("../../shaders/attn_prefill2_q4d0.spv");
const SPV_Q4D0S: &[u8] = include_bytes!("../../shaders/attn_prefill2_q4d0s.spv");
const SPV_Q2D1B128: &[u8] = include_bytes!("../../shaders/attn_prefill2_q2d1b128.spv");
const SPV_Q2D1NS: &[u8] = include_bytes!("../../shaders/attn_prefill2_q2d1ns.spv");
const SPV_Q2D1VK2: &[u8] = include_bytes!("../../shaders/attn_prefill2_q2d1vk2.spv");

struct Variant {
    name: &'static str,
    /// short SPV-style tag for --variants, e.g. q4d1 == attn_prefill2_q4d1.spv
    tag: &'static str,
    spv: &'static [u8],
    bq: usize,
    /// DEQ=0 variants must reproduce the old kernel, so they are the plumbing check
    exact: bool,
}

const VARIANTS: &[Variant] = &[
    Variant { name: "v1-old q4 BQ64", tag: "old", spv: SPV_OLD, bq: 64, exact: true },
    Variant { name: "v2 q2 bk64 deq1", tag: "q2d1", spv: SPV_Q2D1, bq: 32, exact: false },
    Variant { name: "v2 q2 bk64 deq1 k2", tag: "q2d1k2", spv: SPV_Q2D1K2, bq: 32, exact: false },
    Variant { name: "v2 q2 bk64 deq0", tag: "q2d0", spv: SPV_Q2D0, bq: 32, exact: true },
    Variant { name: "v2 q4 bk64 deq1", tag: "q4d1", spv: SPV_Q4D1, bq: 64, exact: false },
    Variant { name: "v2 q4 bk64 deq1 k2", tag: "q4d1k2", spv: SPV_Q4D1K2, bq: 64, exact: false },
    Variant { name: "v2 q4 bk64 deq0", tag: "q4d0", spv: SPV_Q4D0, bq: 64, exact: true },
    Variant { name: "v2 q4 bk64 deq0 serial-bias", tag: "q4d0s", spv: SPV_Q4D0S, bq: 64, exact: false },
    Variant { name: "v2 q2 bk128 deq1", tag: "q2d1b128", spv: SPV_Q2D1B128, bq: 32, exact: false },
    Variant { name: "v2 q2 bk64 deq1 nosplit", tag: "q2d1ns", spv: SPV_Q2D1NS, bq: 32, exact: false },
    Variant { name: "v2 q2 deq1 vfold k2", tag: "vk2", spv: SPV_Q2D1VK2, bq: 32, exact: false },
];

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push {
    n_keys: u32,
    max_keys: u32,
    n_heads: u32,
    n_kv_heads: u32,
    hd: u32,
    extent: u32,
    window: u32,
    q0: u32,
    n_q: u32,
    scale: f32,
    tau_alpha: f32,
    tau_floor: u32,
    r_stride: u32,
    sink_stride: u32,
    qblk0: u32,
}

// ---------------------------------------------------------------- rng / data
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn f01(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 16_777_216.0
    }
    fn sym(&mut self) -> f32 {
        self.f01() * 2.0 - 1.0
    }
}

fn f32_vec(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.sym() * amp).collect()
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e) as u32;
        let mut h = (m >> 13) as u16;
        let rem = m & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u16) << 10) | ((man >> 13) as u16);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h
}

/// q4_0 cache in the engine layout: [kv][key][4 blocks][d:f16, qs:16, pad:2].
fn build_kv(n_keys: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let per = NKV * n_keys * 4 * 20;
    let mut k = vec![0u8; per];
    let mut v = vec![0u8; per];
    let mut r = Rng(seed);
    for kv in 0..NKV {
        for key in 0..n_keys {
            let base = (kv * n_keys + key) * 4 * 20;
            for blk in 0..4 {
                let b = base + blk * 20;
                let dk = (0.02 + 0.10 * r.f01()) * if r.next() & 1 == 0 { 1.0 } else { -1.0 };
                let dv = (0.02 + 0.10 * r.f01()) * if r.next() & 1 == 0 { 1.0 } else { -1.0 };
                let hk = f32_to_f16_bits(dk).to_le_bytes();
                let hv = f32_to_f16_bits(dv).to_le_bytes();
                k[b] = hk[0];
                k[b + 1] = hk[1];
                v[b] = hv[0];
                v[b + 1] = hv[1];
                for w in 0..4 {
                    let x = r.next().to_le_bytes();
                    let y = r.next().to_le_bytes();
                    k[b + 2 + 4 * w..b + 6 + 4 * w].copy_from_slice(&x);
                    v[b + 2 + 4 * w..b + 6 + 4 * w].copy_from_slice(&y);
                }
            }
        }
    }
    (k, v)
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7F80_0000 | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// One key vector, exactly as the kernel's deq8 reads it: 20 words = 4 blocks
/// of [d:f16][qs:16][pad:2].
fn decode_block(word: &[u32; 20], lane: usize, out: &mut [f32; 8]) {
    let blk = lane >> 2;
    let g = lane & 3;
    let w = blk * 5;
    let d = half_to_f32((word[w] & 0xFFFF) as u16);
    let b4 = (word[w + g] >> 16) | (word[w + g + 1] << 16);
    for j in 0..8 {
        let n = ((b4 >> (4 * j as u32)) & 0xF) as i32 - 8;
        out[j] = d * n as f32;
    }
}

// ---------------------------------------------------------------- cpu selftest

/// The three key segments must never run a key without the bias in MODE 0 that
/// a query in this block can see within `extent`.
fn selftest_segments() -> Result<()> {
    let mut checked = 0u64;
    for &extent in &[1024u32, 64, 1] {
        for &bq in &[32usize, 64] {
            for &q0 in &[0usize, 1, 2000, CHUNK, 475136] {
                for &n in &[1usize, 7, bq, CHUNK] {
                    for b in 0..3usize {
                        let qbase = q0 + b * bq;
                        let nq = n.min(bq);
                        let qlast = qbase + nq - 1;
                        let nk = qlast + 1;
                        let k_a = if qbase > extent as usize {
                            (qbase - extent as usize).min(nk)
                        } else {
                            0
                        };
                        let k_b = qbase.min(nk);
                        if k_a > k_b || k_b > nk {
                            bail!("segment bounds out of order (kA={k_a} kB={k_b} nk={nk})");
                        }
                        for kk in 0..nk {
                            let mode0 = kk < k_a;
                            let mode1 = kk >= k_a && kk < k_b;
                            let mode2 = kk >= k_b;
                            // the three segments must partition [0, nk)
                            if (mode0 as u8 + mode1 as u8 + mode2 as u8) != 1 {
                                bail!("key {kk} is not in exactly one segment");
                            }
                            // segments 0 and 1 must only hold keys that are never
                            // after any query of this block, so they can skip the
                            // causal test
                            if (mode0 || mode1) && kk >= qbase {
                                bail!("no-causal segment holds kk={kk} >= qbase={qbase}");
                            }
                            for qi in qbase..=qlast {
                                let dd = qi as i64 - kk as i64;
                                // segment 0 emits no bias term at all, so no query
                                // in the block may be inside the bias extent of kk
                                if mode0 && dd >= 0 && dd < extent as i64 {
                                    bail!(
                                        "segment A emits no bias but dd={dd} < extent={extent} \
                                         (qbase={qbase} kk={kk} qi={qi})"
                                    );
                                }
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    println!("  segment proof: {checked} (query,key) pairs, A/B have no future key, A has no in-range bias  PASS");
    Ok(())
}

/// The 16-lane dim mapping must cover all 128 dims exactly once, in the order
/// the kernel's q load and nibble dot assume.
fn selftest_dim_map() -> Result<()> {
    let mut r = Rng(0x0bad_cafe_1234_5678);
    let mut worst = 0.0f64;
    for _ in 0..5000 {
        let mut word = [0u32; 20];
        for blk in 0..4 {
            let d = 0.02 + 0.10 * r.f01();
            word[blk * 5] = (f32_to_f16_bits(d) as u32) | (r.next() << 16);
            for w in 1..5 {
                word[blk * 5 + w] = r.next();
            }
        }
        // straightforward dequant of all 128 dims, and one q value per dim
        let mut kv = [0f32; 128];
        for blk in 0..4 {
            let w = blk * 5;
            let d = half_to_f32((word[w] & 0xFFFF) as u16);
            for j in 0..16usize {
                // qs byte j: j=0,1 sit above the f16 scale in word[w], the rest
                // fill words w+1..w+4
                let (wi, bo) = if j < 2 { (w, 2 + j) } else { (w + 1 + (j - 2) / 4, (j - 2) % 4) };
                let byte = (word[wi] >> (8 * bo)) & 0xFF;
                kv[32 * blk + j] = d * ((byte & 0xF) as i32 - 8) as f32;
                kv[32 * blk + 16 + j] = d * (((byte >> 4) & 0xF) as i32 - 8) as f32;
            }
        }
        let mut qd = [0f32; 128];
        for x in qd.iter_mut() {
            *x = r.sym() * 3.0;
        }
        let full: f64 = (0..128).map(|d| qd[d] as f64 * kv[d] as f64).sum();
        // the kernel's view: lane -> 8 dims, qreg order [lo+0, hi+0, lo+1, hi+1, ...]
        let mut cluster = 0f64;
        for lane in 0..16usize {
            let blk = lane >> 2;
            let g = lane & 3;
            let dim_lo = 32 * blk + 4 * g;
            let dim_hi = dim_lo + 16;
            let mut kv8 = [0f32; 8];
            decode_block(&word, lane, &mut kv8);
            let order = [dim_lo, dim_hi, dim_lo + 1, dim_hi + 1, dim_lo + 2, dim_hi + 2, dim_lo + 3, dim_hi + 3];
            for j in 0..8 {
                if kv8[j] != kv[order[j]] {
                    bail!("lane {lane} dim {j}: kernel dim {} does not hold the dequantized value", order[j]);
                }
                cluster += qd[order[j]] as f64 * kv8[j] as f64;
            }
        }
        worst = worst.max((cluster - full).abs() / full.abs().max(1e-6));
    }
    if worst > 1e-6 {
        bail!("the 16-lane cluster sum differs from the full 128-dim dot by {worst:e}");
    }
    println!("  16-lane dim map: all 128 dims covered once, cluster sum == full dot (worst {worst:.1e})  PASS");
    Ok(())
}

/// dot = d*(sum q*n - 8*sum q) must equal the per-dim d*(n-8) form.
fn selftest_nibble_dot() -> Result<()> {
    let mut r = Rng(0x1234_5678_9abc_def0);
    let mut worst = 0.0f64;
    for _ in 0..20000 {
        let mut word = [0u32; 20];
        for blk in 0..4 {
            let d = 0.02 + 0.10 * r.f01();
            word[blk * 5] = (f32_to_f16_bits(d) as u32) | (r.next() << 16);
            for w in 1..5 {
                word[blk * 5 + w] = r.next();
            }
        }
        let mut q = [0f32; 8];
        for x in q.iter_mut() {
            *x = r.sym() * 4.0;
        }
        for lane in 0..16usize {
            let mut kv = [0f32; 8];
            decode_block(&word, lane, &mut kv);
            let exact: f64 = (0..8).map(|j| q[j] as f64 * kv[j] as f64).sum();
            let blk = lane >> 2;
            let g = lane & 3;
            let w = blk * 5;
            let dl = half_to_f32((word[w] & 0xFFFF) as u16);
            let b4 = (word[w + g] >> 16) | (word[w + g + 1] << 16);
            let mut a = 0f64;
            for j in 0..8 {
                a += q[j] as f64 * ((b4 >> (4 * j as u32)) & 0xF) as f64;
            }
            let sq: f64 = q.iter().map(|&x| x as f64).sum();
            let fast = dl as f64 * (a - 8.0 * sq);
            let denom = exact.abs().max(1e-6);
            worst = worst.max((fast - exact).abs() / denom);
        }
    }
    if worst > 1e-5 {
        bail!("nibble-space dot differs from the exact form by {worst:e}");
    }
    println!("  nibble dot: 16 lanes x 20000 random q4 keys, worst rel err {worst:.2e}  PASS");
    Ok(())
}

/// The sr buffer is pre-divided by scale; the bias must be identical up to
/// fp32 rounding of the term products (the sum itself may cancel, so the test
/// bounds the error by the magnitude of the terms, not of the sum).
fn selftest_bias_scale() -> Result<()> {
    let mut r = Rng(0xdead_beef_0bad_f00d);
    let scale = 1.0f32 / (HD as f32).sqrt();
    let mut worst = 0.0f64;
    for _ in 0..20000 {
        let rv: Vec<f32> = (0..16).map(|_| r.sym()).collect();
        let sv: Vec<f32> = (0..16).map(|_| r.sym() * 0.5).collect();
        let slow: f64 = (0..16).map(|j| rv[j] as f64 * sv[j] as f64).sum::<f64>() / scale as f64;
        let fast: f64 = (0..16)
            .map(|j| rv[j] as f64 * (sv[j] / scale) as f64)
            .sum();
        let mag: f64 = (0..16).map(|j| (rv[j] as f64 * sv[j] as f64 / scale as f64).abs()).sum();
        worst = worst.max((fast - slow).abs() / mag.max(1e-12));
    }
    if worst > 4e-7 {
        bail!("pre-divided sr differs by {worst:e} of the term magnitude");
    }
    println!("  bias scale fold: worst err {worst:.2e} of the term magnitude  PASS");
    Ok(())
}

fn cpu_selftest() -> Result<()> {
    println!("== CPU selftest (no device) ==");
    selftest_segments()?;
    selftest_dim_map()?;
    selftest_nibble_dot()?;
    selftest_bias_scale()?;
    println!("  all CPU checks PASS");
    Ok(())
}

// ---------------------------------------------------------------- flops
fn pairs(q0: usize, n: usize) -> f64 {
    n as f64 * q0 as f64 + (n * (n + 1)) as f64 / 2.0
}

/// one global layer's attention: QK dot + PV, 2 * 2 * HD flop per (q,k,head)
fn layer_flops(q0: usize, n: usize) -> f64 {
    NH as f64 * (2.0 * 2.0 * HD as f64) * pairs(q0, n)
}

fn schedule_flops() -> f64 {
    let mut t = 0.0;
    for c in 0..N_CHUNK {
        let q0 = c * CHUNK;
        let n = if c == N_CHUNK - 1 { LAST_CHUNK } else { CHUNK };
        t += VISITS_GLOBAL * layer_flops(q0, n);
    }
    t
}

/// KV bytes issued from memory: one workgroup per (head, block of bq queries)
/// stages ceil(last_key/128) keys of 160 B.
fn issued_bytes(q0: usize, nq: usize, bq: usize) -> f64 {
    let mut t = 0f64;
    let mut b = 0;
    while b < nq {
        let qlast = q0 + (b + bq).min(nq) - 1;
        t += ((qlast + 1 + 127) / 128 * 128) as f64 * 160.0;
        b += bq;
    }
    NH as f64 * t
}

fn cos_max(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut mx = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
        mx = mx.max((x - y).abs());
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-30), mx)
}

// ---------------------------------------------------------------- gpu
fn mk(gpu: &Gpu, bytes: u64) -> Result<Buf> {
    gpu.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        false,
    )
}

struct Set {
    q: Buf,
    k: Buf,
    v: Buf,
    r: Buf,
    rb: Buf,
    sink: Buf,
    out: Buf,
}

/// Submit at most `step` query blocks per dispatch, exactly like the engine's
/// `record_attn`: step = (64*16384/n_keys).clamp(1,64). A single 16K-query
/// submit is ~10 s at 128K keys and ~65 s at 475K, which trips the Windows TDR
/// watchdog (2 s) and loses the device; production has always split it.
/// Each sub-dispatch is its own submit, so the measured time includes the same
/// per-submit cost the engine pays.
fn run_attn(gpu: &Gpu, pipe: &Pipe, push: &Push, total_blocks: usize) -> Result<()> {
    let step = (64 * 16384 / push.n_keys.max(1) as usize).clamp(1, 64);
    let mut b = 0usize;
    while b < total_blocks {
        let nb = (total_blocks - b).min(step);
        let mut p = *push;
        p.qblk0 = b as u32;
        gpu.run(|cmd| {
            gpu.dispatch(
                cmd,
                pipe,
                bytemuck::bytes_of(&p),
                (NH as u32, nb as u32, 1),
            )
        })?;
        b += nb;
    }
    Ok(())
}

fn best_ms(gpu: &Gpu, pipe: &Pipe, push: &Push, total_blocks: usize, reps: usize) -> Result<f64> {
    run_attn(gpu, pipe, push, total_blocks)?;
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = Instant::now();
        run_attn(gpu, pipe, push, total_blocks)?;
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(best)
}

fn shape_of(name: &str) -> Option<(usize, usize)> {
    // (chunk index, n_q) for the last chunk of an (idx+1)-chunk prefill
    match name {
        "16k" => Some((0, CHUNK)),
        "32k" => Some((1, CHUNK)),
        "128k" => Some((7, CHUNK)),
        "475k" => Some((29, CHUNK)),
        "500k" => Some((30, LAST_CHUNK)),
        _ => None,
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--cpu-selftest") {
        return cpu_selftest();
    }
    let get = |k: &str| -> Option<String> {
        args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned()
    };
    let reps: usize = get("--reps").and_then(|s| s.parse().ok()).unwrap_or(3);
    let want_sweep = args.iter().any(|a| a == "--sweep");
    let plan_only = args.iter().any(|a| a == "--plan");
    let shape_arg = get("--shapes").unwrap_or_else(|| "16k,128k".to_string());
    // --variants q4d1,q4d0,vk2 : GPU-run a subset (the old kernel is always the
    // reference). Keeps the 475K run inside a sane window after the 16K screen.
    let only = get("--variants");
    let variants: Vec<&Variant> = VARIANTS
        .iter()
        .filter(|v| {
            v.name.starts_with("v1-old")
                || only.as_deref().map_or(true, |s| {
                    s.split(',').any(|t| {
                        let t = t.trim();
                        !t.is_empty() && (v.tag == t || v.name.contains(t))
                    })
                })
        })
        .collect();

    // the CPU proof runs first, on every invocation
    cpu_selftest()?;

    let sched = schedule_flops();
    if plan_only {
        println!("\n== dispatch plan (no device) ==");
        println!(
            "500K schedule: {:.1} PFLOP of global attention over {} chunks ({} visits)",
            sched / 1e15,
            N_CHUNK,
            VISITS_GLOBAL as u32
        );
        for shape in shape_arg.split(',') {
            let shape = shape.trim().to_lowercase();
            let (ci, nq) = match shape_of(&shape) {
                Some(v) => v,
                None => continue,
            };
            let q0 = ci * CHUNK;
            println!(
                "  {:<6} q0={} n_q={} n_keys={}  layer {:.3} TFLOP",
                shape,
                q0,
                nq,
                q0 + nq,
                layer_flops(q0, nq) / 1e12
            );
            for v in VARIANTS {
                let nb = (nq + v.bq - 1) / v.bq;
                println!(
                    "      {:<26} BQ={:<3} grid=({}, {}, 1)  {} workgroups  {:.1} GB issued",
                    v.name,
                    v.bq,
                    NH,
                    nb,
                    NH * nb,
                    issued_bytes(q0, nq, v.bq) / 1e9
                );
            }
        }
        println!("\n  projection: 500K global attention = {:.1} PFLOP / rate", sched / 1e15);
        return Ok(());
    }

    let gpu = Gpu::new()?;
    println!("\nGPU: {}  reps={} shapes={}", gpu.name, reps, shape_arg);
    println!("synthetic q4 KV in the engine layout; one global layer; causal pairs counted exactly");

    println!(
        "\n500K schedule: {:.1} PFLOP of global attention over {} chunks ({} visits)",
        sched / 1e15,
        N_CHUNK,
        VISITS_GLOBAL as u32
    );
    println!(
        "run69 implies {:.1} min of global attention inside a {:.1} min prefill",
        RUN69_ATTN_MIN, RUN69_WALL_MIN
    );

    for shape in shape_arg.split(',') {
        let shape = shape.trim().to_lowercase();
        let (ci, nq) = match shape_of(&shape) {
            Some(v) => v,
            None => {
                eprintln!("unknown shape '{shape}' (16k, 32k, 128k, 475k, 500k)");
                continue;
            }
        };
        let q0 = ci * CHUNK;
        let n_keys = q0 + nq;
        println!(
            "\n== shape {} : q0={} n_q={} n_keys={} (one global layer, {:.2} TFLOP) ==",
            shape,
            q0,
            nq,
            n_keys,
            layer_flops(q0, nq) / 1e12
        );

        let gen = Instant::now();
        let (kb, vb) = build_kv(n_keys, 0x5eed_0000 + ci as u64);
        let qv = f32_vec(nq * NH * HD, 0xa11ce + ci as u64, 8.0);
        let rv = f32_vec(NH * 16, 0xb0b + ci as u64, 0.5);
        let rbv = f32_vec(16 * EXTENT as usize, 0xc0ffee + ci as u64, 0.5);
        let sv = f32_vec(NH, 0xd00d + ci as u64, 1.0);
        println!("  data generated in {:.2} s", gen.elapsed().as_secs_f64());

        let set = Set {
            q: mk(&gpu, (nq * NH * HD * 4) as u64)?,
            k: mk(&gpu, kb.len() as u64)?,
            v: mk(&gpu, vb.len() as u64)?,
            r: mk(&gpu, (NH * 16 * 4) as u64)?,
            rb: mk(&gpu, (16 * EXTENT as usize * 4) as u64)?,
            sink: mk(&gpu, (NH * 4) as u64)?,
            out: mk(&gpu, (nq * NH * HD * 4) as u64)?,
        };
        gpu.upload(&set.k, &kb)?;
        gpu.upload(&set.v, &vb)?;
        gpu.upload(&set.q, &f32_bytes(&qv))?;
        gpu.upload(&set.r, &f32_bytes(&rv))?;
        gpu.upload(&set.rb, &f32_bytes(&rbv))?;
        gpu.upload(&set.sink, &f32_bytes(&sv))?;
        drop(kb);
        drop(vb);

        let push = Push {
            n_keys: n_keys as u32,
            max_keys: n_keys as u32,
            n_heads: NH as u32,
            n_kv_heads: NKV as u32,
            hd: HD as u32,
            extent: EXTENT,
            window: 0,
            q0: q0 as u32,
            n_q: nq as u32,
            scale: 1.0 / (HD as f32).sqrt(),
            tau_alpha: TAU_ALPHA,
            tau_floor: TAU_FLOOR,
            r_stride: 0,
            sink_stride: 0,
            qblk0: 0,
        };

        // reference: the kernel that produced run69
        let mut pipes: Vec<Pipe> = Vec::new();
        for v in &variants {
            pipes.push(gpu.pipe(v.spv, 7, 60)?);
        }
        for (p, v) in pipes.iter().zip(&variants) {
            gpu.bind(p, &[&set.q, &set.k, &set.v, &set.r, &set.rb, &set.sink, &set.out]);
            let _ = v;
        }
        let nblocks_ref = (nq + variants[0].bq - 1) / variants[0].bq;
        run_attn(&gpu, &pipes[0], &push, nblocks_ref)?;
        let reference = bytes_to_f32(&gpu.download(&set.out, (nq * NH * HD * 4) as u64)?);

        let flops = layer_flops(q0, nq);

        println!(
            "  {:<26} {:>9} {:>10} {:>9} {:>9} {:>9}  {}",
            "variant", "BQ", "ms", "TFLOP/s", "GB/s", "cos", "gate"
        );
        let mut best_rate = 0.0f64;
        let mut best_name = "";
        let mut plumbing_ok = true;
        for (i, v) in variants.iter().enumerate() {
            let nb = (nq + v.bq - 1) / v.bq;
            let ms = best_ms(&gpu, &pipes[i], &push, nb, reps)?;
            let got = bytes_to_f32(&gpu.download(&set.out, (nq * NH * HD * 4) as u64)?);
            let (c, mx) = cos_max(&reference, &got);
            let rate = flops / (ms / 1e3) / 1e12;
            let gbs = issued_bytes(q0, nq, v.bq) / (ms / 1e3) / 1e9;
            let mut note = String::new();
            if v.exact {
                if c < 0.9999999 {
                    note.push_str(" PLUMBING-FAIL");
                    plumbing_ok = false;
                } else {
                    note.push_str(" exact-path");
                }
            } else if c < 0.99999 {
                note.push_str(" COS-FAIL");
            }
            if rate > best_rate {
                best_rate = rate;
                best_name = v.name;
            }
            println!(
                "  {:<26} {:>9} {:>10.1} {:>9.3} {:>9.2} {:>9.7}  max_abs={:.2e}{}",
                v.name, v.bq, ms, rate, gbs, c, mx, note
            );
            let attn_min = sched / (rate * 1e12) / 60.0;
            let wall = attn_min + (RUN69_WALL_MIN - RUN69_ATTN_MIN);
            let speed = RUN69_ATTN_MIN / attn_min;
            println!(
                "  {:<26} -> schedule projection from this shape's rate: attention {:.1} min, prefill {:.1} min",
                "", attn_min, wall
            );
            if shape == "475k" {
                // 475K is the marginal chunk, so its rate is the one that
                // reproduces run69: v1-old at ~1.47 TFLOP/s gives ~139 min of
                // attention, against the 136.5 min inferred from the 151.7-min
                // wall. The 16K schedule line is 1.5x optimistic for exactly
                // that reason and is NOT the projection basis.
                let wall_rel = (RUN69_WALL_MIN - RUN69_ATTN_MIN) + RUN69_ATTN_MIN / speed;
                println!(
                    "  {:<26} -> PROJECTION (run69-relative, 475K rate): prefill {:.1} min ({:.2}x vs 151.7)",
                    "", wall_rel, RUN69_WALL_MIN / wall_rel
                );
            }
        }
        if !plumbing_ok {
            bail!("a DEQ=0 control variant did not reproduce the old kernel");
        }
        println!("  best: {} at {:.3} TFLOP/s", best_name, best_rate);

        if want_sweep && shape == "128k" {
            // Parallelism sweep on the old kernel: same prefix, more blocks.
            // If the TFLOP/s is flat from a few blocks up, occupancy is not the
            // limiter; if it climbs, it is.
            println!("\n  parallelism sweep (old kernel, q0={}, blocks 1..256):", q0);
            let mut k = 1usize;
            while k <= 256 {
                let mut f = 0f64;
                for b in 0..k {
                    let ql = q0 + (b * 64 + 64).min(nq) - 1;
                    f += NH as f64 * 512.0 * (ql + 1) as f64 * 64.0;
                }
                let ms = best_ms(&gpu, &pipes[0], &push, k, reps)?;
                println!(
                    "    blocks={:>4}  {:>9.1} ms  {:>7.3} TFLOP/s",
                    k,
                    ms,
                    f / (ms / 1e3) / 1e12
                );
                k *= 2;
            }
        }
        // Buf has no Drop: free this shape's buffers before the next one, or a
        // 3-shape run leaks ~2.6 GB and competes with whatever else is resident.
        for b in [&set.q, &set.k, &set.v, &set.r, &set.rb, &set.sink, &set.out] {
            gpu.destroy_buffer(b);
        }
    }

    println!("\nNo end-to-end prefill and no tok/s claim: this is one layer's attention.");
    println!("The prefill projection charges the measured non-attention minutes unchanged.");
    Ok(())
}
