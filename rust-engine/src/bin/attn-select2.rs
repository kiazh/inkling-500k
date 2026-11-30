// Two-level / low-byte KV selectors on the real 128K dump (CPU only).
//
// The prior design (attn-readsel) needs a full 36 B/key q2 scan over every key:
// 1.152 GB/token at 500K = 9.05 ms, more than the KV read at 10%.
// This tool measures selectors that do NOT read every key at q2 fidelity.
//
//   A. product-quantization sketches (learned per-KV-head codebooks):
//      pq84 = 8 splits x 4 bit = 4 B/key, pq88 = 8 splits x 8 bit = 8 B/key.
//      Score = sum_s <q_s, centroid[s][code_s]> + bias. 4 B/key is 9x fewer
//      bytes than q2 and 16x less ALU (8 table adds vs 128 MACs).
//
//   B. pq coarse -> exact q4 K rerank of the per-head top-(c*f) candidates.
//      The q4 K read is needed for the final weights anyway, so the rerank is
//      not extra bytes: K on the candidate union + V on the final union.
//
//   C. block means (2/4 B/key) -> shared block candidate set -> exact rerank.
//      The cheapest possible scan; measures whether block means rank at all.
//
// Metric: union-softmax output relerr over the 3 query heads of each KV head,
// the same metric as attn-readsel. Selector bytes and the 500K projection are
// explicit columns.
//
// Usage: attn-select2 <dump-dir> [out-dir]
#![allow(non_snake_case, clippy::too_many_arguments)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;

const NF: usize = 4;
const FR: [f64; NF] = [0.10, 0.15, 0.20, 0.25];

// 500K cost model (8 global visits). Dense KV = 4.608 GB/token = K + V.
const DENSE_GB: f64 = 4.608;
const HALF_GB: f64 = 2.304;
const BW_KV: f64 = 255.0; // GB/s, measured dense q4 attention
const BW_SCAN: f64 = 127.0; // GB/s, measured q2 scan

fn read_f32(path: &str) -> Vec<f32> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert!(b.len() % 4 == 0);
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_i32(path: &str) -> Vec<i32> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert!(b.len() % 4 == 0);
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_f16(path: &str) -> Vec<f32> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert!(b.len() % 2 == 0);
    b.chunks_exact(2).map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}
fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1i32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}
#[inline]
fn deq_block(src: &[u8], out: &mut [f32]) {
    let d = half_to_f32(u16::from_le_bytes([src[0], src[1]]));
    for j in 0..16 {
        let b = src[2 + j];
        // llama.cpp q4_0 layout: byte j holds dim j (low) and dim j+16 (high)
        out[j] = d * (((b & 0xF) as i32) - 8) as f32;
        out[j + 16] = d * (((b >> 4) as i32) - 8) as f32;
    }
}
#[inline]
fn dot128(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 4];
    for i in (0..128).step_by(4) {
        s[0] += a[i] * b[i];
        s[1] += a[i + 1] * b[i + 1];
        s[2] += a[i + 2] * b[i + 2];
        s[3] += a[i + 3] * b[i + 3];
    }
    (s[0] + s[1]) + (s[2] + s[3])
}
fn quantize2(k: &[f32]) -> [f32; 128] {
    let mut amax = 0.0f32;
    for v in k.iter() {
        amax = amax.max(v.abs());
    }
    let step = if amax > 0.0 { amax / 1.5 } else { 1.0 };
    let mut out = [0.0f32; 128];
    for i in 0..128 {
        let q = ((k[i] / step + 1.5).round()).clamp(0.0, 3.0);
        out[i] = (q - 1.5) * step;
    }
    out
}
fn kf(f: f64, n: usize) -> usize {
    (((n as f64) * f).ceil() as usize).max(1).min(n)
}
fn top_order(sc: &[f32], n: usize, kmax: usize, buf: &mut Vec<u32>) {
    buf.clear();
    buf.extend(0..n as u32);
    if kmax < n {
        buf.select_nth_unstable_by(kmax - 1, |&a, &b| sc[b as usize].partial_cmp(&sc[a as usize]).unwrap());
        buf.truncate(kmax);
    }
    buf.sort_unstable_by(|&a, &b| sc[b as usize].partial_cmp(&sc[a as usize]).unwrap());
}
fn quality(sparse: &[f32; 128], stot: f64, dense: &[f32; 128]) -> f64 {
    let sinv = 1.0 / stot as f32;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for d in 0..128 {
        let a = sparse[d] * sinv;
        let b = dense[d];
        num += ((a - b) as f64).powi(2);
        den += (b as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

// ---------------- product quantization ----------------
struct Pq {
    nsplit: usize,
    bits: u32,
    dim: usize,
    cent: Vec<f32>,       // stage 1: [head][nsplit][ksub][dim]
    codes: Vec<Vec<u8>>,  // stage 1: [head][key][nsplit]
    cent2: Vec<f32>,      // stage 2 (additive), same layout; empty if unused
    codes2: Vec<Vec<u8>>,
    whiten: Vec<f64>,   // [head][128][128] Sigma^{-1/2}, applied to q; empty if unused
    mean: Vec<f32>,     // [head][128] per-head K mean, added analytically (not coded)
}
impl Pq {
    #[inline]
    fn whitened(&self) -> bool {
        !self.whiten.is_empty()
    }
    #[inline]
    fn ksub(&self) -> usize {
        1usize << self.bits
    }
    fn has2(&self) -> bool {
        !self.cent2.is_empty()
    }
    #[inline]
    fn score_lut(&self, head: usize, q: &[f32], scale: f32, lut: &mut [f32]) {
        let ksub = self.ksub();
        let per = self.nsplit * ksub;
        let hoff = head * per * self.dim;
        for s in 0..self.nsplit {
            let off = s * self.dim;
            let qs = &q[off..off + self.dim];
            let cb = &self.cent[hoff + s * ksub * self.dim..][..ksub * self.dim];
            for c in 0..ksub {
                let cv = &cb[c * self.dim..][..self.dim];
                let mut acc = 0.0f32;
                for d in 0..self.dim {
                    acc += qs[d] * cv[d];
                }
                lut[s * ksub + c] = scale * acc;
            }
        }
        if self.has2() {
            let cb2 = &self.cent2[hoff..][..per * self.dim];
            for s in 0..self.nsplit {
                let off = s * self.dim;
                let qs = &q[off..off + self.dim];
                let cb = &cb2[s * ksub * self.dim..][..ksub * self.dim];
                for c in 0..ksub {
                    let cv = &cb[c * self.dim..][..self.dim];
                    let mut acc = 0.0f32;
                    for d in 0..self.dim {
                        acc += qs[d] * cv[d];
                    }
                    lut[per + s * ksub + c] = scale * acc;
                }
            }
        }
    }
    #[inline]
    fn mean_dot(&self, head: usize, q: &[f32], scale: f32) -> f32 {
        if self.mean.is_empty() {
            return 0.0;
        }
        scale * dot128(&self.mean[head * 128..][..128], q)
    }
    #[inline]
    fn score_key(&self, lut: &[f32], codes: &[u8], codes2: &[u8], j: usize, extra: f32) -> f32 {
        let ksub = self.ksub();
        let per = self.nsplit * ksub;
        let base = j * self.nsplit;
        let mut acc = 0.0f32;
        for s in 0..self.nsplit {
            acc += lut[s * ksub + codes[base + s] as usize];
        }
        if self.has2() {
            for s in 0..self.nsplit {
                acc += lut[per + s * ksub + codes2[base + s] as usize];
            }
        }
        acc + extra
    }
}

fn train_pq(kh: &[f32], n: usize, nsplit: usize, bits: u32, stride: usize, iters: usize) -> Vec<f32> {
    let dim = 128 / nsplit;
    let ksub = 1usize << bits;
    let nsamp = (n / stride).max(ksub + 1);
    let mut pts = vec![0.0f32; nsamp * 128];
    for p in 0..nsamp {
        let j = (p * stride) % n;
        pts[p * 128..p * 128 + 128].copy_from_slice(&kh[j * 128..j * 128 + 128]);
    }
    let mut cent = vec![0.0f32; nsplit * ksub * dim];
    let mut sum = vec![0.0f32; ksub * dim];
    let mut cnt = vec![0u32; ksub];
    for s in 0..nsplit {
        let off = s * dim;
        let cb = &mut cent[s * ksub * dim..][..ksub * dim];
        for c in 0..ksub {
            let p = (c * 7919 + 13) % nsamp;
            cb[c * dim..c * dim + dim].copy_from_slice(&pts[p * 128 + off..p * 128 + off + dim]);
        }
        for _ in 0..iters {
            for v in sum.iter_mut() {
                *v = 0.0;
            }
            for c in cnt.iter_mut() {
                *c = 0;
            }
            for p in 0..nsamp {
                let pt = &pts[p * 128 + off..p * 128 + off + dim];
                let mut best = 0usize;
                let mut bd = f32::INFINITY;
                for c in 0..ksub {
                    let cv = &cb[c * dim..c * dim + dim];
                    let mut acc = 0.0f32;
                    for d in 0..dim {
                        let t = pt[d] - cv[d];
                        acc += t * t;
                    }
                    if acc < bd {
                        bd = acc;
                        best = c;
                    }
                }
                cnt[best] += 1;
                let sv = &mut sum[best * dim..best * dim + dim];
                for d in 0..dim {
                    sv[d] += pt[d];
                }
            }
            for c in 0..ksub {
                if cnt[c] > 0 {
                    let inv = 1.0 / cnt[c] as f32;
                    for d in 0..dim {
                        cb[c * dim + d] = sum[c * dim + d] * inv;
                    }
                }
            }
        }
    }
    cent
}

// ---------------- query-covariance whitening ----------------
/// Cyclic Jacobi eigendecomposition of a symmetric n x n matrix (row-major).
/// Returns (eigenvalues, V) with A = V diag(vals) V^T, V row-major.
fn jacobi_eig(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..24 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-30 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = 0.5 * (aqq - app) / apq;
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let vals: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    (vals, v)
}
/// out = M x for a dense n x n row-major matrix
fn apply_mat(m: &[f64], n: usize, x: &[f32], out: &mut [f32]) {
    for i in 0..n {
        let mut s = 0.0f64;
        let row = &m[i * n..i * n + n];
        for k in 0..n {
            s += row[k] * x[k] as f64;
        }
        out[i] = s as f32;
    }
}

fn encode_pq(kh: &[f32], n: usize, cent: &[f32], nsplit: usize, bits: u32) -> Vec<u8> {
    let dim = 128 / nsplit;
    let ksub = 1usize << bits;
    let mut out = vec![0u8; n * nsplit];
    for j in 0..n {
        let k = &kh[j * 128..j * 128 + 128];
        for s in 0..nsplit {
            let off = s * dim;
            let cb = &cent[s * ksub * dim..][..ksub * dim];
            let mut best = 0usize;
            let mut bd = f32::INFINITY;
            for c in 0..ksub {
                let cv = &cb[c * dim..c * dim + dim];
                let mut acc = 0.0f32;
                for d in 0..dim {
                    let t = k[off + d] - cv[d];
                    acc += t * t;
                }
                if acc < bd {
                    bd = acc;
                    best = c;
                }
            }
            out[j * nsplit + s] = best as u8;
        }
    }
    out
}

fn dequant_pq(n: usize, cent: &[f32], codes: &[u8], nsplit: usize, bits: u32) -> Vec<f32> {
    let dim = 128 / nsplit;
    let ksub = 1usize << bits;
    let mut out = vec![0.0f32; n * 128];
    for j in 0..n {
        for s in 0..nsplit {
            let c = codes[j * nsplit + s] as usize;
            let cv = &cent[s * ksub * dim + c * dim..][..dim];
            out[j * 128 + s * dim..][..dim].copy_from_slice(cv);
        }
    }
    out
}

/// y = D * H * D * k / sqrt(128): symmetric randomized Hadamard rotation.
fn rotate(src: &[f32], out: &mut [f32], signs: &[f32]) {
    for d in 0..128 {
        out[d] = src[d] * signs[d];
    }
    let mut h = 1;
    while h < 128 {
        let mut i = 0;
        while i < 128 {
            for j in i..i + h {
                let a = out[j];
                let b = out[j + h];
                out[j] = a + b;
                out[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
    let s = 1.0 / (128.0f32).sqrt();
    for d in 0..128 {
        out[d] *= s * signs[d];
    }
}

fn build_pq(src: &[f32], nmax: usize, nsplit: usize, bits: u32, stages: usize, tstride: usize, titers: usize, wl: &[f64]) -> Pq {
    let dim = 128 / nsplit;
    let mut pq = Pq {
        nsplit,
        bits,
        dim,
        cent: Vec::new(),
        codes: Vec::new(),
        cent2: Vec::new(),
        codes2: Vec::new(),
        whiten: wl.to_vec(),
        mean: Vec::new(),
    };
    let mut kc = vec![0.0f32; nmax * 128];
    for h in 0..NKV {
        let kh = &src[h * nmax * 128..][..nmax * 128];
        let mut mu = [0.0f32; 128];
        for j in 0..nmax {
            for d in 0..128 {
                mu[d] += kh[j * 128 + d];
            }
        }
        for d in 0..128 {
            mu[d] /= nmax as f32;
        }
        for j in 0..nmax {
            for d in 0..128 {
                kc[j * 128 + d] = kh[j * 128 + d] - mu[d];
            }
        }
        pq.mean.extend_from_slice(&mu);
        let c1 = train_pq(&kc, nmax, nsplit, bits, tstride, titers);
        let e1 = encode_pq(&kc, nmax, &c1, nsplit, bits);
        pq.cent.extend_from_slice(&c1);
        if stages > 1 {
            let rec = dequant_pq(nmax, &c1, &e1, nsplit, bits);
            let mut res = vec![0.0f32; nmax * 128];
            for i in 0..nmax * 128 {
                res[i] = kc[i] - rec[i];
            }
            let c2 = train_pq(&res, nmax, nsplit, bits, tstride, titers);
            let e2 = encode_pq(&res, nmax, &c2, nsplit, bits);
            pq.cent2.extend_from_slice(&c2);
            pq.codes2.push(e2);
        }
        pq.codes.push(e1);
        eprintln!("  kv{h} done");
    }
    pq
}

// ---------------- block means ----------------
struct Blk {
    b: usize,
    nblk: usize,
    mean: Vec<f32>, // [head][nblk][128]
}
fn build_block_means(kf: &[f32], nmax: usize, b: usize) -> Blk {
    let nblk = nmax.div_ceil(b);
    let mut mean = vec![0.0f32; NKV * nblk * 128];
    for h in 0..NKV {
        for bl in 0..nblk {
            let lo = bl * b;
            let hi = ((bl + 1) * b).min(nmax);
            let cnt = (hi - lo) as f32;
            let dst = &mut mean[(h * nblk + bl) * 128..][..128];
            for j in lo..hi {
                let src = &kf[(h * nmax + j) * 128..][..128];
                for d in 0..128 {
                    dst[d] += src[d];
                }
            }
            for d in 0..128 {
                dst[d] /= cnt;
            }
        }
    }
    Blk { b, nblk, mean }
}

// ---------------- configs ----------------
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Exact,
    Q2,
    Pq(usize),      // index into pqs: single-level sketch
    Rr(usize, u8),  // index into pqs, candidate = c_x10 * f per head, exact q4 K rerank
    Blk(usize, u8), // block size, shared candidate budget = c_x10 * f of keys
}

struct Cfg {
    name: &'static str,
    kind: Kind,
    bytes: f64,
}

struct Acc {
    name: &'static str,
    bytes: f64,
    kind: Kind,
    err: [Vec<f32>; NF],
    own: [Vec<f32>; NF],
    rec: [f64; NF],
    crev: [f64; NF],
    mass: [f64; NF],
    un: [f64; NF],
    cun: [f64; NF],
    cnf: [f64; NF],
    cn: [f64; NF],
}
impl Acc {
    fn new(c: &Cfg) -> Self {
        Self {
            name: c.name,
            bytes: c.bytes,
            kind: c.kind,
            err: std::array::from_fn(|_| Vec::with_capacity(4096)),
            own: std::array::from_fn(|_| Vec::with_capacity(4096)),
            rec: [0.0; NF],
            crev: [0.0; NF],
            mass: [0.0; NF],
            un: [0.0; NF],
            cun: [0.0; NF],
            cnf: [0.0; NF],
            cn: [0.0; NF],
        }
    }
    fn two(&self) -> bool {
        matches!(self.kind, Kind::Rr(_, _) | Kind::Blk(_, _))
    }
    fn scan_ms(&self) -> f64 {
        self.bytes * 32.0e6 / BW_SCAN / 1.0e9 * 1.0e3
    }
    fn kv_ms(&self, fi: usize) -> f64 {
        if self.two() {
            (self.cn[fi] + self.un[fi]) * HALF_GB / BW_KV * 1.0e3
        } else {
            self.un[fi] * DENSE_GB / BW_KV * 1.0e3
        }
    }
}

struct Scratch {
    s: [Vec<f32>; 3],
    w: [Vec<f32>; 3],
    dense: [[f32; 128]; 3],
    tot: [f64; 3],
    ord: [Vec<u32>; 3],
    ex: [Vec<u32>; 3],
    full: [Vec<u32>; 3],
    tmp: Vec<u32>,
    cand: Vec<u32>,
    stamp: Vec<u32>,
    rmark: Vec<u32>,
    bs: Vec<f32>,
    best: Vec<f32>,
    lut: Vec<f32>,
    sv: u32,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-select2 <dump-dir> [out-dir]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let outdir = args.get(2).cloned().unwrap_or_else(|| ".".to_string());
    let mode = env::var("MODE").unwrap_or_else(|_| "sk".to_string());
    let outname = env::var("OUTNAME").unwrap_or_else(|_| "twolevel".to_string());
    let split_odd = env::var("SPLIT").map(|v| v == "odd").unwrap_or(false);
    fs::create_dir_all(&outdir).ok();

    let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
    let mut il = -1i32;
    let mut scale = 0.0f32;
    for line in meta.lines() {
        if let Some(v) = line.strip_prefix("il=") {
            il = v.parse().unwrap();
        }
        if let Some(v) = line.strip_prefix("kq_scale=") {
            scale = v.parse().unwrap();
        }
    }

    let q = read_f32(&format!("{dir}/q.bin"));
    let bias = read_f32(&format!("{dir}/bias.bin"));
    let idx = read_i32(&format!("{dir}/index.bin"));
    let mask = read_f16(&format!("{dir}/mask.bin"));
    let kb = fs::read(format!("{dir}/k.bin")).unwrap();
    let vb = fs::read(format!("{dir}/v.bin")).unwrap();

    let nt = q.len() / (NQ * NH);
    let nkv_t = idx.len() / nt;
    assert_eq!(q.len(), NQ * NH * nt);
    assert_eq!(bias.len(), 1025 * NH * nt);
    assert_eq!(mask.len(), nkv_t * nt);
    assert_eq!(kb.len(), 72 * NKV * nkv_t);
    assert_eq!(vb.len(), 72 * NKV * nkv_t);
    assert!((scale - 0.08838835).abs() < 1e-5);

    let mut valid = vec![0usize; nt];
    for t in 0..nt {
        let mut n = 0;
        for j in 0..nkv_t {
            if mask[j + t * nkv_t].is_finite() {
                n += 1;
            }
        }
        valid[t] = n;
    }
    let nmax = *valid.iter().max().unwrap();
    eprintln!("dump: il={il} nt={nt} n_kv_tensor={nkv_t} valid_max={nmax} scale={scale} pairs={}", nt * NH);

    let mut kf32 = vec![0.0f32; NKV * nmax * 128];
    let mut vf32 = vec![0.0f32; NKV * nmax * 128];
    for h in 0..NKV {
        for j in 0..nmax {
            let src = &kb[(j * NKV + h) * 72..][..72];
            let dst = &mut kf32[(h * nmax + j) * 128..][..128];
            for b in 0..4 {
                deq_block(&src[b * 18..], &mut dst[b * 32..]);
            }
            let src = &vb[(j * NKV + h) * 72..][..72];
            let dst = &mut vf32[(h * nmax + j) * 128..][..128];
            for b in 0..4 {
                deq_block(&src[b * 18..], &mut dst[b * 32..]);
            }
        }
    }
    drop(kb);
    drop(vb);
    drop(mask);
    eprintln!("dequant K/V: {:.1} MB each", (kf32.len() * 4) as f64 / 1e6);

    let mut q2k = vec![0.0f32; NKV * nmax * 128];
    for h in 0..NKV {
        for j in 0..nmax {
            let src = &kf32[(h * nmax + j) * 128..][..128];
            let out = quantize2(src);
            q2k[(h * nmax + j) * 128..][..128].copy_from_slice(&out);
        }
    }

    eprintln!("training pq / aq sketches ...");
    let split_odd = env::var("SPLIT").map(|v| v == "odd").unwrap_or(false);
    // query covariance per KV head: only the q.k part of K matters for the score
    let mut sig = vec![0.0f64; NKV * 128 * 128];
    let mut nq_fit = 0usize;
    for t in 0..nt {
        if split_odd && t % 2 == 0 {
            continue; // fit Sigma on even queries only, evaluate on odd
        }
        nq_fit += 3;
        for kv in 0..NKV {
            for j3 in 0..3 {
                let head = kv * 3 + j3;
                let qh = &q[head * NQ + t * NQ * NH..][..NQ];
                let sp = &mut sig[kv * 128 * 128..][..128 * 128];
                for d in 0..128 {
                    let qd = qh[d] as f64;
                    if qd == 0.0 {
                        continue;
                    }
                    for e in 0..128 {
                        sp[d * 128 + e] += qd * qh[e] as f64;
                    }
                }
            }
        }
    }
    let nq_tot = nq_fit as f64;
    let mut qmat = vec![0.0f64; NKV * 128 * 128]; // Sigma^{-1/2} per KV head
    let mut kmat = vec![0.0f64; NKV * 128 * 128]; // Sigma^{1/2}:  applied to k
    for kv in 0..NKV {
        let sp = &mut sig[kv * 128 * 128..][..128 * 128];
        for e in sp.iter_mut() {
            *e /= nq_tot;
        }
        let (mut vals, v) = jacobi_eig(sp, 128);
        let lmax = vals.iter().cloned().fold(0.0f64, f64::max);
        let l0 = lmax * 1e-4;
        let mut nclip = 0;
        for val in vals.iter_mut() {
            if *val < l0 {
                *val = l0;
                nclip += 1;
            }
        }
        if kv == 0 {
            let mut s: Vec<f64> = vals.clone();
            s.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let tr: f64 = s.iter().sum();
            let top10: f64 = s.iter().take(10).sum();
            eprintln!(
                "  Sigma_q kv0: lmax {:.3e} lmin_eff {:.3e} cond {:.1} top10 {:.1}% of trace, clipped {nclip}",
                s[0], s[127], s[0] / s[127], 100.0 * top10 / tr
            );
        }
        // M = V diag(f) V^T
        let mut mq = vec![0.0f64; 128 * 128];
        let mut mk = vec![0.0f64; 128 * 128];
        for i in 0..128 {
            for j in 0..128 {
                let mut a = 0.0f64;
                let mut b = 0.0f64;
                for k in 0..128 {
                    let vik = v[i * 128 + k];
                    let vjk = v[j * 128 + k];
                    a += vik * vjk / vals[k].sqrt();
                    b += vik * vjk * vals[k].sqrt();
                }
                mq[i * 128 + j] = a;
                mk[i * 128 + j] = b;
            }
        }
        qmat[kv * 128 * 128..][..128 * 128].copy_from_slice(&mq);
        kmat[kv * 128 * 128..][..128 * 128].copy_from_slice(&mk);
    }
    // whitened K: k~ = Sigma^{1/2} k, scored with q~ = Sigma^{-1/2} q (q~.k~ == q.k)
    let mut kw = vec![0.0f32; NKV * nmax * 128];
    for h in 0..NKV {
        let lh: &[f64] = &kmat[h * 128 * 128..][..128 * 128];
        let kbase = &kf32[h * nmax * 128..][..nmax * 128];
        let wbase = &mut kw[h * nmax * 128..][..nmax * 128];
        let chunk = nmax.div_ceil(6).max(1);
        std::thread::scope(|s| {
            for (ci, part) in wbase.chunks_mut(chunk * 128).enumerate() {
                s.spawn(move || {
                    let mut tmp = [0.0f32; 128];
                    for (k, dst) in part.chunks_mut(128).enumerate() {
                        let j = ci * chunk + k;
                        if j >= nmax {
                            break;
                        }
                        apply_mat(lh, 128, &kbase[j * 128..][..128], &mut tmp);
                        dst.copy_from_slice(&tmp);
                    }
                });
            }
        });
    }
    eprintln!("whitened K built");

    let tstride = 16;
    let titers = 8;
    let mut pqs: Vec<Pq> = Vec::new();
    let mut pqnames: Vec<String> = Vec::new();
    // (name, source, nsplit, bits, stages, whiten)
    let empty: &[f64] = &[];
    let specs: Vec<(&str, &[f32], usize, u32, usize, bool)> = if mode == "w" {
        vec![
            ("pq84w", &kw, 8, 4, 1, true),
            ("pq88w", &kw, 8, 8, 1, true),
            ("pq168w", &kw, 16, 8, 1, true),
        ]
    } else {
        vec![
            ("pq84", &kf32, 8, 4, 1, false),
            ("pq88", &kf32, 8, 8, 1, false),
            ("pq84w", &kw, 8, 4, 1, true),
            ("pq88w", &kw, 8, 8, 1, true),
            ("pq168w", &kw, 16, 8, 1, true),
            ("aq44w", &kw, 8, 4, 2, true),
        ]
    };
    let idx_pq84 = if mode == "w" { 0 } else { 0 };
    let idx_pq88 = if mode == "w" { 1 } else { 1 };
    for (name, src, nsplit, bits, stages, wh) in specs.iter() {
        let wref: &[f64] = if *wh { &qmat } else { empty };
        let pq = build_pq(src, nmax, *nsplit, *bits, *stages, tstride, titers, wref);
        eprintln!("  {name} built");
        pqs.push(pq);
        pqnames.push(name.to_string());
    }
    let _ = &pqnames;

    let blk64 = build_block_means(&kf32, nmax, 64);
    let blk128 = build_block_means(&kf32, nmax, 128);
    eprintln!("block means built");

    let mode = env::var("MODE").unwrap_or_else(|_| "sk".to_string());
    let outname = env::var("OUTNAME").unwrap_or_else(|_| "twolevel".to_string());
    let mut cfgs: Vec<Cfg> = vec![
        Cfg { name: "exact", kind: Kind::Exact, bytes: 72.0 },
        Cfg { name: "q2", kind: Kind::Q2, bytes: 36.0 },
    ];
    if mode == "rr" {
        cfgs.push(Cfg { name: "pq84", kind: Kind::Pq(idx_pq84), bytes: 4.0 });
        cfgs.push(Cfg { name: "pq88", kind: Kind::Pq(idx_pq88), bytes: 8.0 });
        cfgs.push(Cfg { name: "pq84_r15", kind: Kind::Rr(idx_pq84, 15), bytes: 4.0 });
        cfgs.push(Cfg { name: "pq84_r20", kind: Kind::Rr(idx_pq84, 20), bytes: 4.0 });
        cfgs.push(Cfg { name: "pq88_r15", kind: Kind::Rr(idx_pq88, 15), bytes: 8.0 });
        cfgs.push(Cfg { name: "blk64_c25", kind: Kind::Blk(64, 25), bytes: 4.0 });
        cfgs.push(Cfg { name: "blk128_c20", kind: Kind::Blk(128, 20), bytes: 2.0 });
    } else {
        for (i, n) in pqnames.iter().enumerate() {
            let b = pqs[i].nsplit as f64 * pqs[i].bits as f64 / 8.0 * if pqs[i].has2() { 2.0 } else { 1.0 };
            let name: &'static str = Box::leak(n.clone().into_boxed_str());
            cfgs.push(Cfg { name, kind: Kind::Pq(i), bytes: b });
        }
    }

    let results: Mutex<Vec<Vec<Acc>>> = Mutex::new(Vec::with_capacity(nt));
    let next = AtomicUsize::new(0);
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    eprintln!("threads: {nthreads}");

    std::thread::scope(|scope| {
        for _ in 0..nthreads {
            scope.spawn(|| {
                let mut sc = Scratch {
                    s: std::array::from_fn(|_| vec![0.0; nmax]),
                    w: std::array::from_fn(|_| vec![0.0; nmax]),
                    dense: [[0.0; 128]; 3],
                    tot: [0.0; 3],
                    ord: std::array::from_fn(|_| Vec::with_capacity(nmax)),
                    ex: std::array::from_fn(|_| Vec::with_capacity(nmax)),
                    full: std::array::from_fn(|_| Vec::with_capacity(nmax)),
                    tmp: Vec::with_capacity(nmax),
                    cand: Vec::with_capacity(nmax),
                    stamp: vec![0; nmax],
                    rmark: vec![0; nmax],
                    bs: Vec::with_capacity(nmax / 8 + 4),
                    best: vec![0.0f32; nmax],
                    lut: vec![0.0; 8 * 256 * 2],
                    sv: 0,
                };
                let mut accs: Vec<Acc> = cfgs.iter().map(Acc::new).collect();
                loop {
                    let t = next.fetch_add(1, Ordering::Relaxed);
                    if t >= nt {
                        break;
                    }
                    if split_odd && t % 2 == 0 {
                        continue;
                    }
                    run_query(
                        t, &q, &bias, &idx, &kf32, &vf32, &q2k, &valid, nkv_t, nmax, scale, &pqs,
                        &blk64, &blk128, &cfgs, &mut accs, &mut sc,
                    );
                    results.lock().unwrap().push(std::mem::take(&mut accs));
                    accs = cfgs.iter().map(Acc::new).collect();
                }
            });
        }
    });

    let all = results.into_inner().unwrap();
    let mut merged: Vec<Acc> = cfgs.iter().map(Acc::new).collect();
    for accs in all.iter() {
        for (i, a) in accs.iter().enumerate() {
            for fi in 0..NF {
                merged[i].err[fi].extend_from_slice(&a.err[fi]);
                merged[i].own[fi].extend_from_slice(&a.own[fi]);
                merged[i].rec[fi] += a.rec[fi];
                merged[i].crev[fi] += a.crev[fi];
                merged[i].mass[fi] += a.mass[fi];
                merged[i].un[fi] += a.un[fi];
                merged[i].cun[fi] += a.cun[fi];
                merged[i].cnf[fi] += a.cnf[fi];
                merged[i].cn[fi] += a.cn[fi];
            }
        }
    }
    write_report(&outdir, &outname, il, nt, nmax, scale, &mut merged);
}

#[inline]
fn coarse_order(
    pq: &Pq, kv: usize, qh: &[f32], n: usize, bias: &[f32], idx: &[i32], t: usize, nkv_t: usize,
    scale: f32, s: &mut [f32], lut: &mut [f32], out: &mut Vec<u32>, kmax: usize, head: usize,
) {
    let mut qt = [0.0f32; 128];
    let quse: &[f32] = if pq.whitened() {
        apply_mat(&pq.whiten[kv * 128 * 128..][..128 * 128], 128, qh, &mut qt);
        &qt
    } else {
        qh
    };
    pq.score_lut(kv, quse, scale, lut);
    let mdot = pq.mean_dot(kv, quse, scale);
    let codes = &pq.codes[kv];
    let codes2: &[u8] = if pq.has2() { &pq.codes2[kv] } else { &[] };
    for j in 0..n {
        let b = bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)];
        s[j] = pq.score_key(lut, codes, codes2, j, mdot + b);
    }
    top_order(s, n, kmax, out);
}

#[allow(clippy::too_many_arguments)]
fn run_query(
    t: usize,
    q: &[f32],
    bias: &[f32],
    idx: &[i32],
    kf32: &[f32],
    vf32: &[f32],
    q2k: &[f32],
    valid: &[usize],
    nkv_t: usize,
    nmax: usize,
    scale: f32,
    pqs: &[Pq],
    blk64: &Blk,
    blk128: &Blk,
    cfgs: &[Cfg],
    accs: &mut [Acc],
    sc: &mut Scratch,
) {
    let n = valid[t];
    let mut ks = [0usize; NF];
    for fi in 0..NF {
        ks[fi] = kf(FR[fi], n);
    }
    let kmax = ks[NF - 1];

    for kv in 0..NKV {
        let kbase = &kf32[kv * nmax * 128..kv * nmax * 128 + n * 128];
        let vbase = &vf32[kv * nmax * 128..kv * nmax * 128 + n * 128];
        let cbase = &q2k[kv * nmax * 128..kv * nmax * 128 + n * 128];

        // exact scores, dense output (normalized), reference order
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            let qh = &q[head * NQ + t * NQ * NH..][..NQ];
            for j in 0..n {
                let b = bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)];
                let k = &kbase[j * 128..][..128];
                let mut s = scale * dot128(k, qh) + b;
                if !s.is_finite() {
                    s = -1e30;
                }
                sc.s[j3][j] = s;
            }
            let mut m = f32::NEG_INFINITY;
            for j in 0..n {
                m = m.max(sc.s[j3][j]);
            }
            let mut tot = 0.0f64;
            for j in 0..n {
                let e = ((sc.s[j3][j] - m) as f64).exp();
                sc.w[j3][j] = e as f32;
                tot += e;
            }
            sc.tot[j3] = tot;
            sc.dense[j3] = [0.0; 128];
            let inv = 1.0 / tot as f32;
            for j in 0..n {
                let pj = sc.w[j3][j] * inv;
                if pj == 0.0 {
                    continue;
                }
                let v = &vbase[j * 128..][..128];
                for d in 0..128 {
                    sc.dense[j3][d] += pj * v[d];
                }
            }
            top_order(&sc.s[j3], n, kmax, &mut sc.ex[j3]);
        }

        for (ci, cfg) in cfgs.iter().enumerate() {
            // coarse orders that do not depend on f
            let kmax_c = match cfg.kind {
                Kind::Rr(_, c) => (((c as f64 / 10.0) * kmax as f64).ceil() as usize).min(n).max(kmax),
                _ => kmax,
            };
            match cfg.kind {
                Kind::Exact => {
                    for j3 in 0..3 {
                        sc.full[j3].clear();
                        sc.full[j3].extend_from_slice(&sc.ex[j3][..kmax]);
                    }
                }
                Kind::Q2 => {
                    for j3 in 0..3 {
                        let head = kv * 3 + j3;
                        let qh = &q[head * NQ + t * NQ * NH..][..NQ];
                        for j in 0..n {
                            let b = bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)];
                            let c = &cbase[j * 128..][..128];
                            sc.s[j3][j] = scale * dot128(c, qh) + b;
                        }
                        top_order(&sc.s[j3], n, kmax, &mut sc.full[j3]);
                    }
                }
                Kind::Pq(i) | Kind::Rr(i, _) => {
                    let pq = &pqs[i];
                    for j3 in 0..3 {
                        let head = kv * 3 + j3;
                        let qh = &q[head * NQ + t * NQ * NH..][..NQ];
                        coarse_order(
                            pq, kv, qh, n, bias, idx, t, nkv_t, scale, &mut sc.s[j3],
                            &mut sc.lut, &mut sc.full[j3], kmax_c, head,
                        );
                    }
                }
                Kind::Blk(_, _) => {}
            }

            for fi in 0..NF {
                let k = ks[fi];
                let mut rec = 0.0f64;
                let mut crev = 0.0f64;
                let mut mass = 0.0f64;
                let mut cun = 0.0f64;
                let mut cnf = 0.0f64;
                sc.cand.clear();
                match cfg.kind {
                    Kind::Exact | Kind::Q2 | Kind::Pq(_) => {
                        for j3 in 0..3 {
                            sc.ord[j3].clear();
                            sc.ord[j3].extend_from_slice(&sc.full[j3][..k]);
                            sc.sv += 1;
                            let sv = sc.sv;
                            for &x in sc.ex[j3][..k].iter() {
                                sc.rmark[x as usize] = sv;
                            }
                            let mut hit = 0.0;
                            for &x in sc.ord[j3].iter() {
                                if sc.rmark[x as usize] == sv {
                                    hit += 1.0;
                                }
                            }
                            rec += hit / k as f64;
                        }
                        for x in 0..n {
                            sc.cand.push(x as u32);
                        }
                        cnf = 1.0;
                        cun = 1.0;
                    }
                    Kind::Rr(_, c_x10) => {
                        let ck = (((c_x10 as f64 / 10.0) * k as f64).ceil() as usize).min(n);
                        for j3 in 0..3 {
                            let head = kv * 3 + j3;
                            let qh = &q[head * NQ + t * NQ * NH..][..NQ];
                            // exact q4 K rerank of the coarse top-ck
                            let mut cand: Vec<u32> = sc.full[j3][..ck].to_vec();
                            for &j in cand.iter() {
                                let jj = j as usize;
                                let b = bias[(idx[jj + t * nkv_t] as usize) + 1025 * (head + NH * t)];
                                let kk = &kbase[jj * 128..][..128];
                                sc.s[j3][jj] = scale * dot128(kk, qh) + b;
                            }
                            cand.sort_unstable_by(|&a, &b| {
                                sc.s[j3][b as usize].partial_cmp(&sc.s[j3][a as usize]).unwrap()
                            });
                            cand.truncate(k);
                            sc.ord[j3].clear();
                            sc.ord[j3].extend_from_slice(&cand);
                            // recall vs exact top-k
                            sc.sv += 1;
                            let sv = sc.sv;
                            for &x in sc.ex[j3][..k].iter() {
                                sc.rmark[x as usize] = sv;
                            }
                            let mut hit = 0.0;
                            for &x in sc.ord[j3].iter() {
                                if sc.rmark[x as usize] == sv {
                                    hit += 1.0;
                                }
                            }
                            rec += hit / k as f64;
                            // candidate recall (ceiling)
                            let mut chit = 0.0;
                            for &x in sc.full[j3][..ck].iter() {
                                if sc.rmark[x as usize] == sv {
                                    chit += 1.0;
                                }
                            }
                            crev += chit / k as f64;
                        }
                        // candidate union over the 3 heads = the q4 K read
                        sc.sv += 1;
                        let svc = sc.sv;
                        for j3 in 0..3 {
                            for &x in sc.full[j3][..ck].iter() {
                                if sc.stamp[x as usize] != svc {
                                    sc.stamp[x as usize] = svc;
                                    cun += 1.0;
                                }
                            }
                        }
                        cnf = ck as f64 / n as f64;
                        cun /= n as f64;
                    }
                    Kind::Blk(bsz, c_x10) => {
                        let blk = if bsz == 64 { blk64 } else { blk128 };
                        let nb = blk.nblk.min(n.div_ceil(blk.b));
                        let want = (((c_x10 as f64 / 10.0) * k as f64).ceil() as usize).max(1);
                        let m = (want.div_ceil(blk.b)).max(1).min(nb);
                        sc.bs.clear();
                        sc.bs.resize(nb, f32::NEG_INFINITY);
                        for j3 in 0..3 {
                            let head = kv * 3 + j3;
                            let qh = &q[head * NQ + t * NQ * NH..][..NQ];
                            for bl in 0..nb {
                                let last = (((bl + 1) * blk.b).min(n)) - 1;
                                let b = bias[(idx[last + t * nkv_t] as usize) + 1025 * (head + NH * t)];
                                let mean = &blk.mean[(kv * blk.nblk + bl) * 128..][..128];
                                let s = scale * dot128(mean, qh) + b;
                                if s > sc.bs[bl] {
                                    sc.bs[bl] = s;
                                }
                            }
                        }
                        sc.tmp.clear();
                        sc.tmp.extend(0..nb as u32);
                        if m < nb {
                            sc.tmp.select_nth_unstable_by(m - 1, |&a, &b| {
                                sc.bs[b as usize].partial_cmp(&sc.bs[a as usize]).unwrap()
                            });
                            sc.tmp.truncate(m);
                        }
                        let mut curb = 0usize;
                        for &bl in sc.tmp.iter() {
                            let lo = bl as usize * blk.b;
                            let hi = ((bl as usize + 1) * blk.b).min(n);
                            curb += hi - lo;
                            sc.cand.extend(lo as u32..hi as u32);
                        }
                        cnf = curb as f64 / n as f64;
                        cun = cnf;
                        for j3 in 0..3 {
                            let head = kv * 3 + j3;
                            let qh = &q[head * NQ + t * NQ * NH..][..NQ];
                            sc.sv += 1;
                            let sv = sc.sv;
                            for &x in sc.ex[j3][..k].iter() {
                                sc.rmark[x as usize] = sv;
                            }
                            let mut chit = 0.0;
                            for &x in sc.cand.iter() {
                                if sc.rmark[x as usize] == sv {
                                    chit += 1.0;
                                }
                            }
                            crev += chit / k as f64;
                            for &j in sc.cand.iter() {
                                let jj = j as usize;
                                let b = bias[(idx[jj + t * nkv_t] as usize) + 1025 * (head + NH * t)];
                                let kk = &kbase[jj * 128..][..128];
                                sc.s[j3][jj] = scale * dot128(kk, qh) + b;
                            }
                            sc.tmp.clear();
                            sc.tmp.extend_from_slice(&sc.cand);
                            sc.tmp.sort_unstable_by(|&a, &b| {
                                sc.s[j3][b as usize].partial_cmp(&sc.s[j3][a as usize]).unwrap()
                            });
                            sc.tmp.truncate(k);
                            sc.ord[j3].clear();
                            sc.ord[j3].extend_from_slice(&sc.tmp);
                            let mut hit = 0.0;
                            for &x in sc.ord[j3].iter() {
                                if sc.rmark[x as usize] == sv {
                                    hit += 1.0;
                                }
                            }
                            rec += hit / k as f64;
                        }
                    }
                }

                // union-softmax eval at this f
                sc.sv += 1;
                let svu = sc.sv;
                let mut un_sparse = [[0.0f32; 128]; 3];
                let mut un_stot = [0.0f64; 3];
                let mut own_sparse = [[0.0f32; 128]; 3];
                let mut own_stot = [0.0f64; 3];
                let mut count = 0u32;
                for j3 in 0..3 {
                    for &j in sc.ord[j3].iter() {
                        let key = j as usize;
                        let pj = sc.w[j3][key];
                        let v = &vbase[key * 128..][..128];
                        own_stot[j3] += pj as f64;
                        for d in 0..128 {
                            own_sparse[j3][d] += pj * v[d];
                        }
                        if sc.stamp[key] != svu {
                            sc.stamp[key] = svu;
                            count += 1;
                            let w0 = sc.w[0][key];
                            let w1 = sc.w[1][key];
                            let w2 = sc.w[2][key];
                            for d in 0..128 {
                                let vd = v[d];
                                un_sparse[0][d] += w0 * vd;
                                un_sparse[1][d] += w1 * vd;
                                un_sparse[2][d] += w2 * vd;
                            }
                            un_stot[0] += w0 as f64;
                            un_stot[1] += w1 as f64;
                            un_stot[2] += w2 as f64;
                        }
                    }
                }
                let union = count as f64 / n as f64;
                let acc = &mut accs[ci];
                for j3 in 0..3 {
                    let e = quality(&un_sparse[j3], un_stot[j3], &sc.dense[j3]);
                    acc.err[fi].push(e as f32);
                    let eo = quality(&own_sparse[j3], own_stot[j3], &sc.dense[j3]);
                    acc.own[fi].push(eo as f32);
                    mass += un_stot[j3] / sc.tot[j3];
                }
                acc.rec[fi] += rec;
                acc.crev[fi] += crev;
                acc.mass[fi] += mass;
                acc.un[fi] += union;
                acc.cun[fi] += cun;
                acc.cnf[fi] += cnf;
                acc.cn[fi] += 1.0;
            }
        }
    }
}

fn write_report(outdir: &str, outname: &str, il: i32, nt: usize, nmax: usize, scale: f32, accs: &mut [Acc]) {
    let mut rep = String::new();
    writeln!(rep, "# two-level / low-byte KV selectors: il={il} nt={nt} valid_max={nmax} scale={scale:.8}").unwrap();
    writeln!(rep, "# pairs per config = {nt} x 24 = {}", nt * 24).unwrap();
    writeln!(rep, "# sel_ms = B/key x 8 heads x 500K keys x 8 visits at {BW_SCAN:.0} GB/s").unwrap();
    writeln!(rep, "# kv_ms: single-level = union x {DENSE_GB:.3} GB/{BW_KV:.0}; two-level = (cand_union + union) x {HALF_GB:.3} GB/{BW_KV:.0}").unwrap();
    writeln!(rep, "# cand = mean per-head candidate fraction; cand_union = union of the 3 heads' candidates (the q4 K read)").unwrap();
    writeln!(rep).unwrap();
    let mut csv = String::new();
    writeln!(csv, "config,f,cand,cand_union,recall,cand_recall,mass,own_err,out_err,p90,p99,worst,worst_t,worst_h,union,sel_B,sel_ms,kv_ms,total_ms").unwrap();

    for acc in accs.iter_mut() {
        let npair = acc.err[0].len().max(1);
        let nq = npair / 24;
        writeln!(rep, "## {} (selector {:.1} B/key) n={npair}", acc.name, acc.bytes).unwrap();
        for fi in 0..NF {
            let mean = acc.err[fi].iter().map(|&x| x as f64).sum::<f64>() / npair as f64;
            let ownm = acc.own[fi].iter().map(|&x| x as f64).sum::<f64>() / npair as f64;
            let mut tmp = acc.err[fi].clone();
            let p90 = pct(&mut tmp, 0.90);
            let mut tmp = acc.err[fi].clone();
            let p99 = pct(&mut tmp, 0.99);
            let mut worst = 0.0f64;
            let mut wi = 0usize;
            for (k, &e) in acc.err[fi].iter().enumerate() {
                if e as f64 > worst {
                    worst = e as f64;
                    wi = k;
                }
            }
            let (wt, wh) = (wi / 24, wi % 24);
            let union = acc.un[fi] / (nq * NKV) as f64;
            let cun = acc.cun[fi] / (nq * NKV) as f64;
            let cnf = acc.cnf[fi] / (nq * NKV) as f64;
            let mass = acc.mass[fi] / npair as f64;
            let rec = acc.rec[fi] / npair as f64;
            let crev = acc.crev[fi] / npair as f64;
            acc.cn[fi] = union; // stash for kv_ms
            let scan = acc.scan_ms();
            let kvms = if acc.two() {
                (cun + union) * HALF_GB / BW_KV * 1.0e3
            } else {
                union * DENSE_GB / BW_KV * 1.0e3
            };
            writeln!(
                rep,
                "f={:.2}: mass {:.3} rec {:.3} candrec {:.3} own {:.2}% out {:.2}% p90 {:.2}% p99 {:.2}% worst {:.2}% (t={},h={}) union {:.2}% candU {:.2}% cand {:.3} selB {:.1} scan {:.2}ms kv {:.2}ms total {:.2}ms",
                FR[fi], mass, rec, crev, ownm * 100.0, mean * 100.0, p90 * 100.0, p99 * 100.0, worst * 100.0,
                wt, wh, union * 100.0, cun * 100.0, cnf, acc.bytes, scan, kvms, scan + kvms
            ).unwrap();
            writeln!(
                csv,
                "{},{:.2},{:.3},{:.3},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5},{:.5},{:.5},{},{},{:.5},{:.1},{:.2},{:.2},{:.2}",
                acc.name, FR[fi], cnf, cun, rec, crev, mass, ownm, mean, p90, p99, worst, wt, wh,
                union, acc.bytes, scan, kvms, scan + kvms
            ).unwrap();
        }
        writeln!(rep).unwrap();
    }

    fs::write(format!("{outdir}/{outname}.txt"), &rep).unwrap();
    fs::write(format!("{outdir}/{outname}.csv"), &csv).unwrap();
    print!("{rep}");
}

fn pct(v: &mut [f32], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = (((v.len() - 1) as f64) * p).round() as usize;
    v[i] as f64
}
