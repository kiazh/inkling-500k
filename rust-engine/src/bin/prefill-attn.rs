// prefill-attn: batched causal flash attention over the engine q4_0 KV cache.
//
// One workgroup owns one query head and BQ consecutive queries. Keys are staged
// q4 into shared memory 64 at a time and read once per workgroup; the key loop
// is outer and the query loop inner, so each key is dequantized once per cluster
// and reused across its QPT queries. Online softmax (m, l, 8 accs per query).
//
// Validation:
//   - 4096 keys, M=8/16, f64 CPU reference (all 24 heads)
//   - 4096 keys, M=8, per-query attn_fast decode + combine cross-check
//   - 500K keys, M=1, attn_fast cross-check (all heads) + CPU head 0
// Benchmark:
//   - 500K keys, M=64/128/256 (and a 250K-prefix M=128 linearity check)
//   - ms, TFLOP/s, issued/unique KV GB/s, one-layer and 8-layer projections
//
// Build shaders:
//   glslc --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 shaders\attn_prefill.comp -o shaders\attn_prefill_64.spv
//   glslc --target-env=vulkan1.3 -O -DWG=256 -DQPT=8 shaders\attn_prefill.comp -o shaders\attn_prefill_128.spv
//   glslc --target-env=vulkan1.3 -O -DWG=512 -DQPT=4 shaders\attn_prefill.comp -o shaders\attn_prefill_128w.spv
//
// cargo run --release --bin prefill-attn -- [gguf-path]

use anyhow::{bail, Context, Result};
use ash::vk;
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Buf, Gpu, Pipe};

const ATTN64_SPV: &[u8] = include_bytes!("../../shaders/attn_prefill_64.spv");
const ATTN128_SPV: &[u8] = include_bytes!("../../shaders/attn_prefill_128.spv");
const ATTN128W_SPV: &[u8] = include_bytes!("../../shaders/attn_prefill_128w.spv");
const FAST_SPV: &[u8] = include_bytes!("../../shaders/attn_fast.spv");
const FAST_COMBINE_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_combine.spv");

const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const NREP: usize = NH / NKV;
const EXTENT: u32 = 1024;
const TAU_FLOOR: u32 = 8192;
const TAU_ALPHA: f32 = 0.1;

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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FastPush {
    n_keys: u32,
    max_keys: u32,
    n_heads: u32,
    n_kv_heads: u32,
    hd: u32,
    window: u32,
    extent: u32,
    scale: f32,
    query_pos: u32,
    tau: f32,
    chunk_start: u32,
    chunk_keys: u32,
    n_chunks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CombinePush {
    n_chunks: u32,
    n_heads: u32,
    hd: u32,
}

// ---------- f16 ----------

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

// ---------- deterministic data ----------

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

// q4_0 cache bytes in the engine layout: [kv][key][4 blocks][d:f16, qs:16, pad:2].
// Synthetic values: q nibbles are random, scale is 0.02-0.12 with random sign.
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

fn decode_key(cache: &[u8], kv: usize, max_keys: usize, key: usize, out: &mut [f32; HD]) {
    let base = (kv * max_keys + key) * 4 * 20;
    for blk in 0..4 {
        let b = base + blk * 20;
        let d = half_to_f32(u16::from_le_bytes([cache[b], cache[b + 1]]));
        for j in 0..16 {
            let q = cache[b + 2 + j];
            out[blk * 32 + j] = d * ((q & 0xF) as i32 - 8) as f32;
            out[blk * 32 + 16 + j] = d * ((q >> 4) as i32 - 8) as f32;
        }
    }
}

fn tau_of(pos: usize) -> f64 {
    1.0 + TAU_ALPHA as f64 * (((pos + 1) as f64 / TAU_FLOOR as f64).max(1.0)).ln()
}

// f64 CPU reference. positions are absolute; q is indexed by local query row.
// Only heads [hbeg, hend) are produced.
#[allow(clippy::too_many_arguments)]
fn cpu_attention(
    kc: &[u8],
    vc: &[u8],
    max_keys: usize,
    q: &[f32],
    r: &[f32],
    rb: &[f32],
    sink: &[f32],
    positions: &[usize],
    hbeg: usize,
    hend: usize,
) -> Vec<f32> {
    let nq = positions.len();
    let mut out = vec![0.0f32; nq * NH * HD];
    let mut kvec = [0.0f32; HD];
    let mut vvec = [0.0f32; HD];
    let inv_sqrt = 1.0 / (HD as f64).sqrt();
    for (ii, &qp) in positions.iter().enumerate() {
        let tau = tau_of(qp);
        let kv_lo = hbeg / NREP;
        let kv_hi = (hend + NREP - 1) / NREP;
        for kvh in kv_lo..kv_hi.min(NKV) {
            let mut acc = [[0.0f64; HD]; NREP];
            let mut m = [0.0f64; NREP];
            let mut l = [0.0f64; NREP];
            for hh in 0..NREP {
                m[hh] = sink[kvh * NREP + hh] as f64;
                l[hh] = 1.0;
            }
            for s in 0..=qp {
                decode_key(kc, kvh, max_keys, s, &mut kvec);
                decode_key(vc, kvh, max_keys, s, &mut vvec);
                let d = qp - s;
                let dd = d.min(EXTENT as usize);
                for hh in 0..NREP {
                    let h = kvh * NREP + hh;
                    if h < hbeg || h >= hend {
                        continue;
                    }
                    let mut sc = 0.0f64;
                    for c in 0..HD {
                        sc += q[(ii * NH + h) * HD + c] as f64 * kvec[c] as f64;
                    }
                    sc *= inv_sqrt;
                    if dd < EXTENT as usize {
                        for j in 0..16 {
                            sc += rb[16 * dd + j] as f64 * r[h * 16 + j] as f64;
                        }
                    }
                    sc *= tau;
                    if sc > m[hh] {
                        let corr = (m[hh] - sc).exp();
                        l[hh] = l[hh] * corr + 1.0;
                        for c in 0..HD {
                            acc[hh][c] *= corr;
                        }
                        m[hh] = sc;
                        for c in 0..HD {
                            acc[hh][c] += vvec[c] as f64;
                        }
                    } else {
                        let p = (sc - m[hh]).exp();
                        l[hh] += p;
                        for c in 0..HD {
                            acc[hh][c] += p * vvec[c] as f64;
                        }
                    }
                }
            }
            for hh in 0..NREP {
                let h = kvh * NREP + hh;
                if h < hbeg || h >= hend {
                    continue;
                }
                let inv = 1.0 / l[hh];
                for c in 0..HD {
                    out[(ii * NH + h) * HD + c] = (acc[hh][c] * inv) as f32;
                }
            }
        }
    }
    out
}

fn diff(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    let mut max_abs = 0.0f64;
    let mut peak = 0.0f64;
    let mut cos = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in got.iter().zip(want.iter()) {
        let d = (*x as f64 - *y as f64).abs();
        if d > max_abs {
            max_abs = d;
        }
        peak = peak.max(y.abs() as f64);
        cos += *x as f64 * *y as f64;
        na += *x as f64 * *x as f64;
        nb += *y as f64 * *y as f64;
    }
    (max_abs, max_abs / peak.max(1e-30), cos / (na.sqrt() * nb.sqrt()).max(1e-30))
}

// ---------- GPU ----------

fn mk(gpu: &Gpu, bytes: u64) -> Result<Buf> {
    gpu.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        false,
    )
}

fn bench_dispatch(gpu: &Gpu, pipe: &Pipe, push: &[u8], grid: (u32, u32, u32)) -> Result<f64> {
    gpu.run(|cmd| gpu.dispatch(cmd, pipe, push, grid))?;
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        gpu.run(|cmd| gpu.dispatch(cmd, pipe, push, grid))?;
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(best)
}

struct Set {
    q: Buf,
    r: Buf,
    rb: Buf,
    sink: Buf,
    out: Buf,
}

fn make_set(gpu: &Gpu, qv: &[f32], rv: &[f32], rbv: &[f32], sv: &[f32], max_q: usize) -> Result<Set> {
    let q = mk(gpu, (max_q * NH * HD * 4) as u64)?;
    let r = mk(gpu, (NH * 16 * 4) as u64)?;
    let rb = mk(gpu, (16 * 1024 * 4) as u64)?;
    let sink = mk(gpu, (NH * 4) as u64)?;
    let out = mk(gpu, (max_q * NH * HD * 4) as u64)?;
    gpu.upload(&q, &f32_bytes(qv))?;
    gpu.upload(&r, &f32_bytes(rv))?;
    gpu.upload(&rb, &f32_bytes(rbv))?;
    gpu.upload(&sink, &f32_bytes(sv))?;
    Ok(Set { q, r, rb, sink, out })
}

fn push_for(n_keys: usize, q0: usize, n_q: usize) -> Push {
    Push {
        n_keys: n_keys as u32,
        max_keys: n_keys as u32,
        n_heads: NH as u32,
        n_kv_heads: NKV as u32,
        hd: HD as u32,
        extent: EXTENT,
        window: 0,
        q0: q0 as u32,
        n_q: n_q as u32,
        scale: 1.0 / (HD as f32).sqrt(),
        tau_alpha: TAU_ALPHA,
        tau_floor: TAU_FLOOR,
        r_stride: 0,
        sink_stride: 0,
        qblk0: 0,
    }
}

fn dispatch_and_read(
    gpu: &Gpu,
    pipe: &Pipe,
    set: &Set,
    push: &Push,
    bq: usize,
) -> Result<Vec<f32>> {
    let nblocks = (push.n_q as usize + bq - 1) / bq;
    gpu.run(|cmd| {
        gpu.dispatch(cmd, pipe, bytemuck::bytes_of(push), (NH as u32, nblocks as u32, 1))
    })?;
    let out = gpu.download(&set.out, (push.n_q as usize * NH * HD * 4) as u64)?;
    Ok(bytes_to_f32(&out))
}

// Run attn_fast + combine for one query; returns [24][128].
fn run_fast_decode(
    gpu: &Gpu,
    fast: &Pipe,
    comb: &Pipe,
    dq: &Buf,
    dr: &Buf,
    drb: &Buf,
    dsink: &Buf,
    dpart: &Buf,
    dout: &Buf,
    q_row: &[f32],
    rv: &[f32],
    sinkv: &[f32],
    n_keys: usize,
    max_keys: usize,
    query_pos: usize,
) -> Result<Vec<f32>> {
    gpu.upload(dq, &f32_bytes(q_row))?;
    gpu.upload(dr, &f32_bytes(rv))?;
    gpu.upload(dsink, &f32_bytes(sinkv))?;
    let _ = (drb, dpart);
    let chunk_keys = 512usize;
    let n_chunks = (n_keys + chunk_keys - 1) / chunk_keys;
    let tau = tau_of(query_pos) as f32;
    let fpush = FastPush {
        n_keys: n_keys as u32,
        max_keys: max_keys as u32,
        n_heads: NH as u32,
        n_kv_heads: NKV as u32,
        hd: HD as u32,
        window: 0,
        extent: EXTENT,
        scale: 1.0 / (HD as f32).sqrt(),
        query_pos: query_pos as u32,
        tau,
        chunk_start: 0,
        chunk_keys: chunk_keys as u32,
        n_chunks: n_chunks as u32,
    };
    let cpush = CombinePush {
        n_chunks: n_chunks as u32,
        n_heads: NH as u32,
        hd: HD as u32,
    };
    gpu.run(|cmd| {
        gpu.dispatch(cmd, fast, bytemuck::bytes_of(&fpush), ((NH * n_chunks) as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, comb, bytemuck::bytes_of(&cpush), (NH as u32, 1, 1));
    })?;
    Ok(bytes_to_f32(&gpu.download(dout, (NH * HD * 4) as u64)?))
}

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    println!("GGUF: {path}\n");

    let g = Gguf::open(&path).with_context(|| format!("open {path}"))?;
    let rb_raw = g.read_tensor(g.tensor_required("blk.5.attn_rel_bias.weight")?)?;
    let rbv = bytes_to_f32(&rb_raw);
    if rbv.len() != 16 * 1024 {
        bail!("rel bias length {}", rbv.len());
    }
    println!("rel bias: real blk.5.attn_rel_bias.weight ({} floats)", rbv.len());

    // Query-facing deterministic inputs.
    let max_q = 512usize;
    let qv = f32_vec(max_q * NH * HD, 0x1234_5678_9abc_def0, 1.5);
    let rv = f32_vec(NH * 16, 0x0bad_c0de_1234_5678, 1.0);
    let sinkv = f32_vec(NH, 0xfeed_face_dead_beef, 1.5);

    // ---------------------------------------------------------------- small
    let n_small = 4096usize;
    let (sk, sv) = build_kv(n_small, 0xabcd_ef01_2345_6789);
    println!("\n== validation: {} keys, synthetic q4 KV in the engine layout ==", n_small);
    let sset = make_set(&gpu, &qv[..max_q * NH * HD], &rv, &rbv, &sinkv, max_q)?;
    let dsk = mk(&gpu, sk.len() as u64)?;
    let dsv = mk(&gpu, sv.len() as u64)?;
    gpu.upload(&dsk, &sk)?;
    gpu.upload(&dsv, &sv)?;

    let p128 = gpu.pipe(ATTN128_SPV, 7, 60)?;
    gpu.bind(&p128, &[&sset.q, &dsk, &dsv, &sset.r, &sset.rb, &sset.sink, &sset.out]);
    let p64 = gpu.pipe(ATTN64_SPV, 7, 60)?;
    gpu.bind(&p64, &[&sset.q, &dsk, &dsv, &sset.r, &sset.rb, &sset.sink, &sset.out]);
    let p128w = gpu.pipe(ATTN128W_SPV, 7, 60)?;
    gpu.bind(&p128w, &[&sset.q, &dsk, &dsv, &sset.r, &sset.rb, &sset.sink, &sset.out]);

    // attn_fast path for the cross-check.
    let fast = gpu.pipe(FAST_SPV, 6, 52)?;
    let comb = gpu.pipe(FAST_COMBINE_SPV, 3, 12)?;
    let fdq = mk(&gpu, (NH * HD * 4) as u64)?;
    let fdr = mk(&gpu, (NH * 16 * 4) as u64)?;
    let fdrb = mk(&gpu, (16 * 1024 * 4) as u64)?;
    let fdsink = mk(&gpu, (NH * 4) as u64)?;
    let fchunk = 512usize;
    let fnch = (n_small + fchunk - 1) / fchunk;
    let fdpart = mk(&gpu, (NH * fnch * 4 * 130 * 4) as u64)?;
    let fdout = mk(&gpu, (NH * HD * 4) as u64)?;
    gpu.bind(&fast, &[&fdq, &dsk, &dsv, &fdr, &fdrb, &fdpart]);
    gpu.bind(&comb, &[&fdpart, &fdsink, &fdout]);
    gpu.upload(&fdrb, &f32_bytes(&rbv))?;

    let mut fail = 0usize;
    for &(m, q0) in &[(8usize, 4088usize), (16, 4080), (16, 1000), (16, 0)] {
        let push = push_for(n_small, q0, m);
        let got = dispatch_and_read(&gpu, &p128, &sset, &push, 128)?;
        let pos: Vec<usize> = (0..m).map(|i| q0 + i).collect();
        let want = cpu_attention(&sk, &sv, n_small, &qv, &rv, &rbv, &sinkv, &pos, 0, NH);
        let (a, rel, cos) = diff(&got, &want);
        let tag = if a < 5e-4 { "PASS" } else { "FAIL" };
        if a >= 5e-4 {
            fail += 1;
        }
        println!(
            "  M={:<3} q0={:<5} BQ=128  max_abs={:.3e} rel={:.3e} cos={:.9}  {tag}",
            m, q0, a, rel, cos
        );
    }

    // Same cases through the BQ=64 and BQ=128w variants.
    for &(name, pipe, bq) in &[("BQ=64", &p64, 64usize), ("BQ=128w", &p128w, 128)] {
        let push = push_for(n_small, 4088, 8);
        let got = dispatch_and_read(&gpu, pipe, &sset, &push, bq)?;
        let pos: Vec<usize> = (4088..4096).collect();
        let want = cpu_attention(&sk, &sv, n_small, &qv, &rv, &rbv, &sinkv, &pos, 0, NH);
        let (a, rel, cos) = diff(&got, &want);
        let tag = if a < 5e-4 { "PASS" } else { "FAIL" };
        if a >= 5e-4 {
            fail += 1;
        }
        println!(
            "  M=8   q0=4088  {name:<7} max_abs={:.3e} rel={:.3e} cos={:.9}  {tag}",
            a, rel, cos
        );
    }

    // Full 64-query workgroup at 4K: exercises every 16-lane cluster of the
    // production BQ=64 variant and the multi-cluster reduction.
    {
        let m = 64usize;
        let q0 = 4032usize;
        let pos: Vec<usize> = (0..m).map(|i| q0 + i).collect();
        let want = cpu_attention(&sk, &sv, n_small, &qv, &rv, &rbv, &sinkv, &pos, 0, NH);
        for &(name, pipe, bq) in &[("BQ=64", &p64, 64usize), ("BQ=128", &p128, 128)] {
            let push = push_for(n_small, q0, m);
            let got = dispatch_and_read(&gpu, pipe, &sset, &push, bq)?;
            let (a, rel, cos) = diff(&got, &want);
            let tag = if a < 5e-4 { "PASS" } else { "FAIL" };
            if a >= 5e-4 {
                fail += 1;
            }
            println!(
                "  M=64  q0=4032  {name:<7} max_abs={:.3e} rel={:.3e} cos={:.9}  {tag}",
                a, rel, cos
            );
        }
    }

    // Cross-check against the existing decode path (attn_fast + combine) at 4K.
    {
        let push = push_for(n_small, 4088, 8);
        let got = dispatch_and_read(&gpu, &p128, &sset, &push, 128)?;
        let mut worst = 0.0f64;
        let mut worst_cos = 1.0f64;
        for i in 0..8usize {
            let pos = 4088 + i;
            let qrow = &qv[(i * NH * HD)..((i + 1) * NH * HD)];
            let dec = run_fast_decode(
                &gpu, &fast, &comb, &fdq, &fdr, &fdrb, &fdsink, &fdpart, &fdout,
                qrow, &rv, &sinkv, pos + 1, n_small, pos,
            )?;
            let (a, _, cos) = diff(&got[i * NH * HD..(i + 1) * NH * HD], &dec);
            worst = worst.max(a);
            worst_cos = worst_cos.min(cos);
        }
        println!(
            "  M=8 q0=4088 vs attn_fast decode: worst max_abs={:.3e} min cos={:.9}  {}",
            worst,
            worst_cos,
            if worst < 5e-4 { "PASS" } else { "FAIL" }
        );
        if worst >= 5e-4 {
            fail += 1;
        }
    }

    if fail > 0 {
        bail!("{fail} validation case(s) failed");
    }
    if std::env::args().any(|a| a == "--small") {
        println!("\n--small: stopping after validation");
        return Ok(());
    }

    // ---------------------------------------------------------------- 500K
    let n_keys = 500_000usize;
    println!("\ngenerating {} keys x {} kv heads of q4 KV ({:.2} GiB) ...",
        n_keys, NKV, 2.0 * (NKV * n_keys * 80) as f64 / (1u64 << 30) as f64);
    let t_gen = Instant::now();
    let (bk, bv) = build_kv(n_keys, 0xdead_1234_beef_5678);
    println!("  generated in {:.2} s", t_gen.elapsed().as_secs_f64());
    let bset = make_set(&gpu, &qv[..max_q * NH * HD], &rv, &rbv, &sinkv, max_q)?;
    let dbk = mk(&gpu, bk.len() as u64)?;
    let dbv = mk(&gpu, bv.len() as u64)?;
    let t_up = Instant::now();
    gpu.upload(&dbk, &bk)?;
    gpu.upload(&dbv, &bv)?;
    println!("  uploaded in {:.2} s", t_up.elapsed().as_secs_f64());

    let b128 = gpu.pipe(ATTN128_SPV, 7, 60)?;
    gpu.bind(&b128, &[&bset.q, &dbk, &dbv, &bset.r, &bset.rb, &bset.sink, &bset.out]);
    let b64 = gpu.pipe(ATTN64_SPV, 7, 60)?;
    gpu.bind(&b64, &[&bset.q, &dbk, &dbv, &bset.r, &bset.rb, &bset.sink, &bset.out]);
    let b128w = gpu.pipe(ATTN128W_SPV, 7, 60)?;
    gpu.bind(&b128w, &[&bset.q, &dbk, &dbv, &bset.r, &bset.rb, &bset.sink, &bset.out]);

    println!("\n== benchmark: one global layer, causal, prefix = n_keys = {} ==", n_keys);
    println!("causal pairs are counted exactly; KV bytes count K+V at 160 B/key/kv-head");
    println!(
        "{:>4} {:>5} {:>7} {:>9} {:>9} {:>9} {:>9} {:>11} {:>11}",
        "M", "BQ", "nblk", "ms", "TFLOP/s", "GiB/s iss", "GiB/s uniq", "layer min", "8 layers min"
    );

    struct Case {
        m: usize,
        bq: usize,
        nblocks: usize,
        ms: f64,
        tflops: f64,
        flops: f64,
    }
    let mut cases = Vec::new();

    // (M, q0, BQ variant name)
    let jobs: Vec<(usize, usize, &str)> = vec![
        (64, n_keys - 64, "64"),
        (128, n_keys - 128, "64"),
        (128, n_keys - 128, "128"),
        (128, n_keys - 128, "128w"),
        (256, n_keys - 256, "64"),
        (256, n_keys - 256, "128"),
        (256, n_keys - 256, "128w"),
        (512, n_keys - 512, "64"),
        (128, 250_000, "64"),
        (256, n_keys - 256, "64"),
    ];
    for &(m, q0, var) in &jobs {
        let (pipe, bq) = match var {
            "64" => (&b64, 64usize),
            "128" => (&b128, 128usize),
            "128w" => (&b128w, 128usize),
            _ => unreachable!(),
        };
        let push = push_for(n_keys, q0, m);
        let nblocks = (m + bq - 1) / bq;
        let ms = bench_dispatch(&gpu, pipe, bytemuck::bytes_of(&push), (NH as u32, nblocks as u32, 1))?;
        let pairs: u64 = (0..m).map(|i| (q0 + i + 1) as u64).sum();
        let flops = 4.0 * (NH * HD) as f64 * pairs as f64;
        let tflops = flops / (ms / 1e3) / 1e12;
        let issued = (NH * nblocks * n_keys * 160) as f64 / (ms / 1e3) / 1e9;
        let unique = (NKV * nblocks * n_keys * 160) as f64 / (ms / 1e3) / 1e9;
        let layer_s = 4.0 * (NH * HD) as f64 * (n_keys as f64 * (n_keys as f64 + 1.0) / 2.0)
            / (tflops * 1e12);
        println!(
            "{:>4} {:>5} {:>7} {:>9.3} {:>9.3} {:>9.1} {:>9.1} {:>10.2}m {:>10.2}m",
            m,
            bq,
            nblocks,
            ms,
            tflops,
            issued,
            unique,
            layer_s / 60.0,
            8.0 * layer_s / 60.0
        );
        cases.push(Case { m, bq, nblocks, ms, tflops, flops });
    }

    // Projections: the measured rate for each case, then the best case.
    let layer_flops = 4.0 * (NH * HD) as f64 * (n_keys as f64 * (n_keys as f64 + 1.0) / 2.0);
    // Rate-based: full-layer FLOPs / measured FLOP rate. Works for any q0.
    let proj8 = |c: &Case| 8.0 * layer_flops * c.ms / (c.flops * 60_000.0);
    let best = cases.iter().min_by(|a, b| proj8(a).partial_cmp(&proj8(b)).unwrap()).unwrap();
    let m256 = cases.iter().find(|c| c.m == 256 && c.bq == 64).unwrap();
    println!("\nprojection:");
    println!("  best case             M={} BQ={} nblk={} {:.3} ms, {:.3} TFLOP/s",
        best.m, best.bq, best.nblocks, best.ms, best.tflops);
    println!("  one global layer      {:.2} min at the best measured rate ({:.2} PFLOP)",
        layer_flops / (best.tflops * 1e12) / 60.0, layer_flops / 1e15);
    println!("  8 global layers       {:.2} min at the best measured rate", proj8(best));
    println!("  8 layers, M=256 BQ=64 {:.2} min", proj8(m256));
    println!("  8 layers, worst case  {:.2} min (every batch at full prefix)",
        8.0 * best.ms * (n_keys as f64 / best.m as f64).ceil() / 1e3 / 60.0);
    println!("  gate                  {:.2} min vs 225 min -> {}", proj8(best),
        if proj8(best) <= 225.0 { "PASS" } else { "FAIL" });
    println!("  attention-only share of the 1800-min budget: {:.1}%",
        100.0 * proj8(best) / 1800.0);

    // ---------------------------------------------------------------- 500K checks
    // One query at the last position, cross-check against attn_fast decode.
    {
        let push = push_for(n_keys, n_keys - 1, 1);
        let got = dispatch_and_read(&gpu, &b128, &bset, &push, 128)?;
        let bfast = gpu.pipe(FAST_SPV, 6, 52)?;
        let bcomb = gpu.pipe(FAST_COMBINE_SPV, 3, 12)?;
        let bfdq = mk(&gpu, (NH * HD * 4) as u64)?;
        let bfdr = mk(&gpu, (NH * 16 * 4) as u64)?;
        let bfdrb = mk(&gpu, (16 * 1024 * 4) as u64)?;
        let bfdsink = mk(&gpu, (NH * 4) as u64)?;
        let chunk = 512usize;
        let nch = (n_keys + chunk - 1) / chunk;
        let bfdpart = mk(&gpu, (NH * nch * 4 * 130 * 4) as u64)?;
        let bfdout = mk(&gpu, (NH * HD * 4) as u64)?;
        gpu.bind(&bfast, &[&bfdq, &dbk, &dbv, &bfdr, &bfdrb, &bfdpart]);
        gpu.bind(&bcomb, &[&bfdpart, &bfdsink, &bfdout]);
        gpu.upload(&bfdrb, &f32_bytes(&rbv))?;
        let dec = run_fast_decode(
            &gpu, &bfast, &bcomb, &bfdq, &bfdr, &bfdrb, &bfdsink, &bfdpart, &bfdout,
            &qv[..NH * HD], &rv, &sinkv, n_keys, n_keys, n_keys - 1,
        )?;
        let (a, rel, cos) = diff(&got[..NH * HD], &dec);
        println!("\n500K single-query check vs attn_fast decode: max_abs={:.3e} rel={:.3e} cos={:.9}  {}",
            a, rel, cos, if a < 5e-4 { "PASS" } else { "FAIL" });

        // CPU f64 reference for heads 0-2 (one KV head) at 500K.
        let t0 = Instant::now();
        let pos = [n_keys - 1];
        let want = cpu_attention(&bk, &bv, n_keys, &qv, &rv, &rbv, &sinkv, &pos, 0, 3);
        let (a, rel, cos) = diff(&got[..3 * HD], &want[..3 * HD]);
        println!(
            "500K CPU f64 check (heads 0-2): max_abs={:.3e} rel={:.3e} cos={:.9}  {}  [{:.2} s]",
            a,
            rel,
            cos,
            if a < 5e-4 { "PASS" } else { "FAIL" },
            t0.elapsed().as_secs_f64()
        );
    }

    println!("\nNOTE: synthetic q4 KV with the engine block layout; attention math only.");
    println!("No end-to-end prefill and no tok/s claim.");
    Ok(())
}
