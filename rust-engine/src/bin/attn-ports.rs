// Ported techniques, measured on the real 128K KV dump (CPU only).
//
// Three published mechanisms, ported onto our q4 KV and measured with one metric:
//
//  1. KIVI (arXiv 2402.02750): K has strong per-channel outliers -> quantise K
//     per-channel, V per-token. Our cache is q4_0: one f16 scale per 32-dim block
//     inside one token (4 scales/key). At 4 bit that is 64 B codes + 8 B scales.
//     A per-channel scale over a group of 32 tokens is 64 B + 8 B = the same 72 B.
//     So the axis can be swapped at zero byte cost -- if the axis is wrong, this is
//     a free quality win.
//
//  2. Quest (arXiv 2406.10774): select KV pages by per-page per-channel min/max,
//     score = sum_d max(q_d*min_d, q_d*max_d) (+ max bias in the page). Metadata is
//     2 values per page per channel. Measured at page 16/32/64 in f16 and int8,
//     against pq88w (8 B/key, 4.82% at 23.05% union).
//
//  3. Rotation before quantisation (QuaRot / SpinQuant / Bonsai's prism.hadamard):
//     a per-head normalized Hadamard with random signs applied to K (and V) before
//     the quantiser, folded into the query at read time (q~ = R q), so it costs one
//     128x128 matvec per query head and nothing per key.
//
// Metric, identical to attn-readsel/attn-select2: output = sum_j w_j v_j / sum_j w_j
// over the read set, compared with the exact q4 K/V dense output over all keys.
// The reference is the model's own q4 cache (the dump is already dequantised from it).
//
// Usage: attn-ports <dump-dir> [out-dir]
//   PHASE=kv|quest|combine|all   (default all)
//   OUTNAME=<prefix>
#![allow(non_snake_case, clippy::too_many_arguments)]

use std::env;
use std::fmt::Write as _;
use std::fs;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;

const NF: usize = 4;
const FR: [f64; NF] = [0.10, 0.15, 0.20, 0.25];

// 500K cost model, same constants as attn-select2.
const DENSE_GB: f64 = 4.608;
const HALF_GB: f64 = 2.304;
const BW_KV: f64 = 255.0; // GB/s, measured dense q4 attention
const BW_SCAN: f64 = 127.0; // GB/s, measured q2 scan (ALU-bound)

// ---------------- io ----------------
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
    // llama.cpp q4_0: byte j carries dim j in the low nibble and dim j+16 in the
    // high nibble (not 2j / 2j+1). attn-readsel/select2/ports used 2j/2j+1, which
    // permutes the 128 head dims inside each 32-value block.
    let d = half_to_f32(u16::from_le_bytes([src[0], src[1]]));
    for j in 0..16 {
        let b = src[2 + j];
        out[j] = d * (((b & 0xF) as i32) - 8) as f32;
        out[j + 16] = d * (((b >> 4) as i32) - 8) as f32;
    }
}

// ---------------- math kernels ----------------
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
/// three dots through one load of k
#[inline]
fn dot3(k: &[f32], q0: &[f32], q1: &[f32], q2: &[f32]) -> (f32, f32, f32) {
    let mut a0 = [0.0f32; 8];
    let mut a1 = [0.0f32; 8];
    let mut a2 = [0.0f32; 8];
    for i in (0..128).step_by(8) {
        for u in 0..8 {
            let kv = k[i + u];
            a0[u] += kv * q0[i + u];
            a1[u] += kv * q1[i + u];
            a2[u] += kv * q2[i + u];
        }
    }
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    for u in 0..8 {
        s0 += a0[u];
        s1 += a1[u];
        s2 += a2[u];
    }
    (s0, s1, s2)
}
/// out0/1/2 += w0/1/2 * v, one load of v
#[inline]
fn acc3(v: &[f32], w0: f32, w1: f32, w2: f32, o0: &mut [f32], o1: &mut [f32], o2: &mut [f32]) {
    for i in (0..128).step_by(8) {
        for u in 0..8 {
            let vv = v[i + u];
            o0[i + u] += w0 * vv;
            o1[i + u] += w1 * vv;
            o2[i + u] += w2 * vv;
        }
    }
}
/// out += w * v, one 8-wide unrolled pass (the union accumulator is the hot loop)
#[inline]
fn acc1(v: &[f32], w: f32, o: &mut [f32; 128]) {
    for i in (0..128).step_by(8) {
        for u in 0..8 {
            o[i + u] += w * v[i + u];
        }
    }
}
fn quality(sparse: &[f32; 128], stot: f64, dense: &[f32; 128]) -> (f64, f64) {
    let sinv = 1.0 / stot as f32;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    for d in 0..128 {
        let a = sparse[d] * sinv;
        let b = dense[d];
        num += ((a - b) as f64).powi(2);
        den += (b as f64).powi(2);
        dot += (a * b) as f64;
        na += (a as f64).powi(2);
    }
    ((num / den.max(1e-30)).sqrt(), dot / (na.sqrt() * den.sqrt()).max(1e-30))
}
fn kf_(f: f64, n: usize) -> usize {
    (((n as f64) * f).ceil() as usize).max(1).min(n)
}
fn top_order(sc: &[f32], n: usize, kmax: usize, buf: &mut Vec<u32>) {
    buf.clear();
    buf.extend(0..n as u32);
    if kmax < n {
        buf.select_nth_unstable_by(kmax - 1, |&a, &b| {
            sc[b as usize].partial_cmp(&sc[a as usize]).unwrap()
        });
        buf.truncate(kmax);
    }
    buf.sort_unstable_by(|&a, &b| sc[b as usize].partial_cmp(&sc[a as usize]).unwrap());
}

// ---------------- rotation (QuaRot / prism.hadamard port) ----------------
fn had_signs(seed: u64) -> [f32; 128] {    let mut s = [0.0f32; 128];
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678);
    for v in s.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *v = if x & 1 == 0 { 1.0 } else { -1.0 };
    }
    s
}
/// y = D H D x / sqrt(128): self-inverse (symmetric), so R^T = R.
fn rotate(src: &[f32], out: &mut [f32], signs: &[f32; 128]) {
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

/// Unscaled H_128 in f64: exact for f16-representable inputs (18 bits).
fn wht64(x: &mut [f64]) {
    let mut h = 1;
    while h < 128 {
        let mut i = 0;
        while i < 128 {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
}

// ---------------- quantisation axes (KIVI port) ----------------
#[derive(Clone, Copy, Debug, PartialEq)]
enum Axis {
    Blk(usize),  // per-block inside one token (our q4_0 layout at 32)
    Chan(usize), // per-channel over a group of G tokens (KIVI K)
    Tok,         // per-token (KIVI V)
    Tile(usize, usize), // per (dim block, token group): the 2-D scale family
}
#[derive(Clone, Copy, Debug)]
struct QS {
    axis: Axis,
    asym: bool,
    bits: u32,
    outl: usize, // channels kept at f16 (KVQuant-style outlier channels), per head
}
impl QS {
    fn codes_bytes(&self) -> f64 {
        let live = 128 - self.outl;
        live as f64 * self.bits as f64 / 8.0 + self.outl as f64 * 2.0
    }
    fn scale_bytes(&self) -> f64 {
        let sc = if self.asym { 4.0 } else { 2.0 }; // f16 (min,step) or f16 step
        let live = 128 - self.outl;
        match self.axis {
            Axis::Blk(b) => (128 / b) as f64 * sc,
            Axis::Chan(g) => live as f64 * sc / g as f64,
            Axis::Tok => sc,
            Axis::Tile(b, g) => (128 / b) as f64 * sc / g as f64,
        }
    }
    fn bytes(&self) -> f64 {
        self.codes_bytes() + self.scale_bytes()
    }
    fn new(axis: Axis, asym: bool, bits: u32) -> QS {
        QS { axis, asym, bits, outl: 0 }
    }
    fn with_outl(axis: Axis, asym: bool, bits: u32, outl: usize) -> QS {
        QS { axis, asym, bits, outl }
    }
    fn label(&self) -> String {
        let ax = match self.axis {
            Axis::Blk(b) => format!("blk{b}"),
            Axis::Chan(g) => format!("chan{g}"),
            Axis::Tok => "tok".to_string(),
            Axis::Tile(b, g) => format!("tile{b}x{g}"),
        };
        format!("{}{}q{}", ax, if self.asym { "a" } else { "s" }, self.bits)
    }
}
struct Par {
    step: f32,
    zero: f32,
    lo: f32,
    hi: f32,
}
#[inline]
fn params(mn: f32, mx: f32, bits: u32, asym: bool) -> Par {
    if asym {
        let qmax = ((1u32 << bits) - 1) as f32;
        let mut step = (mx - mn) / qmax;
        if !(step > 0.0) || !step.is_finite() {
            step = 1.0;
        }
        Par { step, zero: mn, lo: 0.0, hi: qmax }
    } else {
        let lev = (1u32 << (bits - 1)) as f32;
        let mut amax = mn.abs().max(mx.abs());
        if !(amax > 0.0) || !amax.is_finite() {
            amax = 1.0;
        }
        let step = amax / lev;
        Par { step, zero: 0.0, lo: -lev, hi: lev - 1.0 }
    }
}
#[inline]
fn deq(p: &Par, code: f32) -> f32 {
    p.zero + code * p.step
}
fn quantize(src: &[f32], nmax: usize, q: &QS, out: &mut [f32]) {
    assert_eq!(src.len(), NKV * nmax * 128);
    assert_eq!(out.len(), NKV * nmax * 128);
    for h in 0..NKV {
        quantize_head(&src[h * nmax * 128..][..nmax * 128], nmax, q, &mut out[h * nmax * 128..][..nmax * 128]);
    }
}
fn quantize_head(src: &[f32], nmax: usize, q: &QS, out: &mut [f32]) {
    match q.axis {
        Axis::Blk(bs) => {
            let nblk = 128 / bs;
            for j in 0..nmax {
                let s = &src[j * 128..][..128];
                let o = &mut out[j * 128..][..128];
                for b in 0..nblk {
                    let seg = &s[b * bs..][..bs];
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for &v in seg {
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                    let p = params(mn, mx, q.bits, q.asym);
                    for (i, &v) in seg.iter().enumerate() {
                        let c = ((v - p.zero) / p.step).round().clamp(p.lo, p.hi);
                        o[b * bs + i] = deq(&p, c);
                    }
                }
            }
        }
        Axis::Chan(g) => {
            // outlier channels: the `outl` channels with the largest per-head amax stay exact
            let mut amax = [0.0f32; 128];
            for d in 0..128 {
                let mut a = 0.0f32;
                for j in 0..nmax {
                    a = a.max(src[j * 128 + d].abs());
                }
                amax[d] = a;
            }
            let mut rank: Vec<usize> = (0..128).collect();
            rank.sort_unstable_by(|&a, &b| amax[b].partial_cmp(&amax[a]).unwrap());
            let mut is_out = [false; 128];
            for &d in rank.iter().take(q.outl) {
                is_out[d] = true;
            }
            for gs in (0..nmax).step_by(g) {
                let ge = (gs + g).min(nmax);
                for d in 0..128 {
                    if is_out[d] {
                        for j in gs..ge {
                            out[j * 128 + d] = src[j * 128 + d];
                        }
                        continue;
                    }
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for j in gs..ge {
                        let v = src[j * 128 + d];
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                    let p = params(mn, mx, q.bits, q.asym);
                    for j in gs..ge {
                        let v = src[j * 128 + d];
                        let c = ((v - p.zero) / p.step).round().clamp(p.lo, p.hi);
                        out[j * 128 + d] = deq(&p, c);
                    }
                }
            }
        }
        Axis::Tok => {
            for j in 0..nmax {
                let s = &src[j * 128..][..128];
                let o = &mut out[j * 128..][..128];
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                for &v in s {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                let p = params(mn, mx, q.bits, q.asym);
                for d in 0..128 {
                    let c = ((s[d] - p.zero) / p.step).round().clamp(p.lo, p.hi);
                    o[d] = deq(&p, c);
                }
            }
        }
        Axis::Tile(bs, g) => {
            let nblk = 128 / bs;
            for gs in (0..nmax).step_by(g) {
                let ge = (gs + g).min(nmax);
                for b in 0..nblk {
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for j in gs..ge {
                        for x in b * bs..(b + 1) * bs {
                            let v = src[j * 128 + x];
                            mn = mn.min(v);
                            mx = mx.max(v);
                        }
                    }
                    let p = params(mn, mx, q.bits, q.asym);
                    for j in gs..ge {
                        for x in b * bs..(b + 1) * bs {
                            let v = src[j * 128 + x];
                            let c = ((v - p.zero) / p.step).round().clamp(p.lo, p.hi);
                            out[j * 128 + x] = deq(&p, c);
                        }
                    }
                }
            }
        }
    }
}

// ---------------- dump ----------------
struct Dump {
    q: Vec<f32>,    // [t][head][128]
    bias: Vec<f32>, // [t][head][1025]
    idx: Vec<i32>,  // [t][nkv_t]
    valid: Vec<usize>,
    kf: Vec<f32>, // [kv][j][128] exact q4
    vf: Vec<f32>,
    nt: usize,
    nkv_t: usize,
    nmax: usize,
    scale: f32,
    il: i32,
}
impl Dump {
    fn load(dir: &str) -> Dump {
        let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
        let mut il = -1i32;
        let mut scale = 0.0f32;
        for tok in meta.split_whitespace() {
            if let Some(v) = tok.strip_prefix("il=") {
                il = v.parse().unwrap_or(-1);
            }
            if let Some(v) = tok.strip_prefix("kq_scale=") {
                scale = v.parse().unwrap_or(0.0);
            }
        }
        // accept both file naming schemes (k.bin / l5_k.bin) and both KV formats
        let pick = |stem: &str| -> String {
            let a = format!("{dir}/{stem}.bin");
            if std::path::Path::new(&a).exists() {
                a
            } else {
                format!("{dir}/l5_{stem}.bin")
            }
        };
        let q = read_f32(&pick("q"));
        let bias = read_f32(&pick("bias"));
        let idx = read_i32(&pick("index"));
        let mask = read_f16(&pick("mask"));
        let kb = fs::read(pick("k")).unwrap();
        let vb = fs::read(pick("v")).unwrap();
        let nt = q.len() / (NQ * NH);
        let nkv_t = idx.len() / nt;
        assert_eq!(q.len(), NQ * NH * nt);
        assert_eq!(bias.len(), 1025 * NH * nt);
        assert_eq!(mask.len(), nkv_t * nt);
        let f16kv = kb.len() == nkv_t * NKV * 256;
        assert!(
            f16kv || kb.len() == 72 * NKV * nkv_t,
            "k neither q4_0 nor f16: {} bytes, {} keys",
            kb.len(),
            nkv_t
        );
        assert_eq!(vb.len(), kb.len());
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
        let mut kf = vec![0.0f32; NKV * nmax * 128];
        let mut vf = vec![0.0f32; NKV * nmax * 128];
        for h in 0..NKV {
            for j in 0..nmax {
                let dst = &mut kf[(h * nmax + j) * 128..][..128];
                if f16kv {
                    let src = &kb[(j * NKV + h) * 256..][..256];
                    for i in 0..128 {
                        dst[i] = half_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                    }
                } else {
                    let src = &kb[(j * NKV + h) * 72..][..72];
                    for b in 0..4 {
                        deq_block(&src[b * 18..], &mut dst[b * 32..]);
                    }
                }
                let dst = &mut vf[(h * nmax + j) * 128..][..128];
                if f16kv {
                    let src = &vb[(j * NKV + h) * 256..][..256];
                    for i in 0..128 {
                        dst[i] = half_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                    }
                } else {
                    let src = &vb[(j * NKV + h) * 72..][..72];
                    for b in 0..4 {
                        deq_block(&src[b * 18..], &mut dst[b * 32..]);
                    }
                }
            }
        }
        eprintln!(
            "dump: il={il} nt={nt} n_kv_tensor={nkv_t} valid_max={nmax} scale={scale} pairs={} kv={}",
            nt * NH,
            if f16kv { "f16" } else { "q4_0" }
        );
        Dump { q, bias, idx, valid, kf, vf, nt, nkv_t, nmax, scale, il }
    }
}

// ---------------- dense pass under a quantised KV ----------------
fn attention_pass(
    d: &Dump,
    kq: &[f32],
    vq: &[f32],
    qev: &[f32],
    vrot: bool,
    signs: &[[f32; 128]; NKV],
) -> Vec<[f32; 128]> {
    let nt = d.nt;
    let mut out = vec![[0.0f32; 128]; nt * NH];
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    let per = nt.div_ceil(nthreads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * NH).enumerate() {
            let d = d;
            let kq = kq;
            let vq = vq;
            let qev = qev;
            s.spawn(move || {
                let mut s0 = vec![0.0f32; d.nmax];
                let mut s1 = vec![0.0f32; d.nmax];
                let mut s2 = vec![0.0f32; d.nmax];
                let mut w0 = vec![0.0f32; d.nmax];
                let mut w1 = vec![0.0f32; d.nmax];
                let mut w2 = vec![0.0f32; d.nmax];
                let tt = chunk.len() / NH;
                for k in 0..tt {
                    let t = ci * per + k;
                    let n = d.valid[t];
                    for kv in 0..NKV {
                        let kb = &kq[kv * d.nmax * 128..][..d.nmax * 128];
                        let vb = &vq[kv * d.nmax * 128..][..d.nmax * 128];
                        let h0 = kv * 3;
                        let q0 = &qev[(t * NH + h0) * 128..][..128];
                        let q1 = &qev[(t * NH + h0 + 1) * 128..][..128];
                        let q2 = &qev[(t * NH + h0 + 2) * 128..][..128];
                        let ib = &d.idx[t * d.nkv_t..][..d.nkv_t];
                        let bb = &d.bias[t * NH * 1025..][..NH * 1025];
                        let sc = d.scale;
                        let mut m0 = f32::NEG_INFINITY;
                        let mut m1 = f32::NEG_INFINITY;
                        let mut m2 = f32::NEG_INFINITY;
                        for j in 0..n {
                            let kk = &kb[j * 128..][..128];
                            let (a0, a1, a2) = dot3(kk, q0, q1, q2);
                            let ii = ib[j] as usize;
                            let v0 = sc * a0 + bb[ii + 1025 * h0];
                            let v1 = sc * a1 + bb[ii + 1025 * (h0 + 1)];
                            let v2 = sc * a2 + bb[ii + 1025 * (h0 + 2)];
                            s0[j] = if v0.is_finite() { v0 } else { -1e30 };
                            s1[j] = if v1.is_finite() { v1 } else { -1e30 };
                            s2[j] = if v2.is_finite() { v2 } else { -1e30 };
                            m0 = m0.max(s0[j]);
                            m1 = m1.max(s1[j]);
                            m2 = m2.max(s2[j]);
                        }
                        let mut t0 = 0.0f64;
                        let mut t1 = 0.0f64;
                        let mut t2 = 0.0f64;
                        for j in 0..n {
                            let e0 = ((s0[j] - m0) as f64).exp();
                            let e1 = ((s1[j] - m1) as f64).exp();
                            let e2 = ((s2[j] - m2) as f64).exp();
                            w0[j] = e0 as f32;
                            w1[j] = e1 as f32;
                            w2[j] = e2 as f32;
                            t0 += e0;
                            t1 += e1;
                            t2 += e2;
                        }
                        let mut o0 = [0.0f32; 128];
                        let mut o1 = [0.0f32; 128];
                        let mut o2 = [0.0f32; 128];
                        for j in 0..n {
                            let vv = &vb[j * 128..][..128];
                            acc3(vv, w0[j], w1[j], w2[j], &mut o0, &mut o1, &mut o2);
                        }
                        let inv0 = 1.0 / t0 as f32;
                        let inv1 = 1.0 / t1 as f32;
                        let inv2 = 1.0 / t2 as f32;
                        for x in 0..128 {
                            o0[x] *= inv0;
                            o1[x] *= inv1;
                            o2[x] *= inv2;
                        }
                        if vrot {
                            for (o, h) in [(o0, h0), (o1, h0 + 1), (o2, h0 + 2)] {
                                let mut tmp = [0.0f32; 128];
                                rotate(&o, &mut tmp, &signs[kv]);
                                chunk[k * NH + h] = tmp;
                            }
                        } else {
                            chunk[k * NH + h0] = o0;
                            chunk[k * NH + h0 + 1] = o1;
                            chunk[k * NH + h0 + 2] = o2;
                        }
                    }
                }
            });
        }
    });
    out
}

fn stats(out: &[[f32; 128]], dense: &[[f32; 128]]) -> Vec<(f64, f64)> {
    out.iter()
        .zip(dense.iter())
        .map(|(a, b)| {
            let (mut num, mut den, mut dot, mut na) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for x in 0..128 {
                let av = a[x] as f64;
                let bv = b[x] as f64;
                num += (av - bv).powi(2);
                den += bv * bv;
                dot += av * bv;
                na += av * av;
            }
            ((num / den.max(1e-300)).sqrt(), dot / (na.sqrt() * den.sqrt()).max(1e-300))
        })
        .collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}
fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((s.len() - 1) as f64 * p).round() as usize;
    s[i]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-ports <dump-dir> [out-dir]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let outdir = args.get(2).cloned().unwrap_or_else(|| ".".to_string());
    let phase = env::var("PHASE").unwrap_or_else(|_| "all".to_string());
    let outname = env::var("OUTNAME").unwrap_or_else(|_| "ports".to_string());
    fs::create_dir_all(&outdir).ok();
    let d = Dump::load(dir);

    let mut signs = [[0.0f32; 128]; NKV];
    for kv in 0..NKV {
        signs[kv] = had_signs(kv as u64 + 1);
    }
    let mut krot = vec![0.0f32; d.kf.len()];
    let mut vrot = vec![0.0f32; d.vf.len()];
    {
        let ksrc = &d.kf;
        let vsrc = &d.vf;
        let mut kparts: Vec<&mut [f32]> =
            krot.chunks_mut(d.nmax * 128).collect();
        let mut vparts: Vec<&mut [f32]> =
            vrot.chunks_mut(d.nmax * 128).collect();
        std::thread::scope(|s| {
            for (kv, (dst, dstv)) in kparts.iter_mut().zip(vparts.iter_mut()).enumerate() {
                let sgn = &signs[kv];
                let src = &ksrc[kv * d.nmax * 128..][..d.nmax * 128];
                let srcv = &vsrc[kv * d.nmax * 128..][..d.nmax * 128];
                s.spawn(move || {
                    let mut tmp = [0.0f32; 128];
                    for j in 0..src.len() / 128 {
                        rotate(&src[j * 128..][..128], &mut tmp, sgn);
                        dst[j * 128..][..128].copy_from_slice(&tmp);
                        rotate(&srcv[j * 128..][..128], &mut tmp, sgn);
                        dstv[j * 128..][..128].copy_from_slice(&tmp);
                    }
                });
            }
        });
    }
    eprintln!("rotation applied to exact K/V");
    let mut qrot = vec![0.0f32; d.q.len()];
    for t in 0..d.nt {
        for h in 0..NH {
            let kv = h / 3;
            let mut tmp = [0.0f32; 128];
            rotate(&d.q[(t * NH + h) * 128..][..128], &mut tmp, &signs[kv]);
            qrot[(t * NH + h) * 128..][..128].copy_from_slice(&tmp);
        }
    }

    let dense = attention_pass(&d, &d.kf, &d.vf, &d.q, false, &signs);
    let selfchk = stats(&dense, &dense);
    assert!(selfchk.iter().all(|(e, _)| *e < 1e-12), "reference pass is not self-consistent");
    eprintln!("reference dense pass done");


    let pq = if phase == "quest" || phase == "combine" || phase == "all" {
        build_pq88w(&d)
    } else {
        build_pq88w_stub()
    };
    let pages: Vec<usize> = env_pages();

    if phase == "kv" || phase == "all" {
        run_kv(&d, &signs, &krot, &vrot, &qrot, &dense, &outdir, &outname);
    }
    if phase == "tile" {
        run_tile(&d, &signs, &dense, &outdir, &outname);
    }
    if phase == "quest" || phase == "all" {
        let mut cfgs = vec![
            SelCfg { name: "exact".into(), kind: SelKind::Exact, bytes: 0.0, i8mm: false },
            SelCfg { name: "pq88w".into(), kind: SelKind::Pq, bytes: 8.0, i8mm: false },
        ];
        for &p in pages.iter() {
            for &(b, tag) in [(16u32, "f16"), (8u32, "i8")].iter() {
                let by = 2.0 * (b as f64 / 8.0) * 128.0 / p as f64;
                cfgs.push(SelCfg {
                    name: format!("quest{p}_{tag}"),
                    kind: SelKind::QuestAll(p),
                    bytes: by,
                    i8mm: b == 8,
                });
                cfgs.push(SelCfg {
                    name: format!("quest{p}_{tag}_topf"),
                    kind: SelKind::QuestPage(p),
                    bytes: by,
                    i8mm: b == 8,
                });
            }
        }
        run_select(
            &d,
            &dense,
            &pq,
            &cfgs,
            &d.kf,
            &d.vf,
            &outdir,
            &format!("{outname}-sel"),
            "selector on exact q4 K/V; output = union-softmax of exact weights",
        );
    }
    if phase == "combine" || phase == "all" {
        // KV read variants x the selectors that matter. Error includes quantisation.
        let variants: Vec<(&str, QS, QS)> = vec![
            ("q4blk32blk32", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Blk(32), false, 4)),
            ("q4blk32", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Tok, false, 4)),
            ("q4chan32", QS::new(Axis::Chan(32), false, 4), QS::new(Axis::Tok, false, 4)),
            ("k4blk32_v3tok", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Tok, false, 3)),
            ("k4blk32_v2tok", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Tok, false, 2)),
            ("q3chan32", QS::new(Axis::Chan(32), false, 3), QS::new(Axis::Tok, false, 3)),
            ("q2chan32", QS::new(Axis::Chan(32), false, 2), QS::new(Axis::Tok, false, 2)),
        ];
        let mut cfgs = vec![
            SelCfg { name: "exact".into(), kind: SelKind::Exact, bytes: 0.0, i8mm: false },
            SelCfg { name: "pq88w".into(), kind: SelKind::Pq, bytes: 8.0, i8mm: false },
        ];
        for &p in pages.iter() {
            let by = 2.0 * 128.0 / p as f64;
            cfgs.push(SelCfg {
                name: format!("quest{p}_f16"),
                kind: SelKind::QuestAll(p),
                bytes: by,
                i8mm: false,
            });
        }
        let mut kbuf = vec![0.0f32; d.kf.len()];
        let mut vbuf = vec![0.0f32; d.vf.len()];
        for (vname, kq, vq) in variants.iter() {
            quantize(&d.kf, d.nmax, kq, &mut kbuf);
            quantize(&d.vf, d.nmax, vq, &mut vbuf);
            let kb = kq.bytes();
            let vb = vq.bytes();
            run_select(
                &d,
                &dense,
                &pq,
                &cfgs,
                &kbuf,
                &vbuf,
                &outdir,
                &format!("{outname}-comb-{vname}"),
                &format!("KV read = {vname} (K {kb:.1} B, V {vb:.1} B per key); selector on exact K"),
            );
            eprintln!("  combine {vname}: K {kb:.1} B V {vb:.1} B done");
        }
    }
    if phase == "heads" {
        run_heads(&d, &outdir);
    }
    if phase == "check" {
        check_layout(dir, &outdir);
    }
    if phase == "f16" {
        run_f16(&d, &outdir, &outname);
    }
    if phase == "var" {
        run_var(&d, &outdir);
    }
    if phase == "refine" {
        run_refine(&d, &dense, &pq, &outdir, &outname);
    }
    let _ = &pq;
}

// ---------------- f16 dump: WHT storage path, end to end ----------------
fn q4_encode_block(v: &[f32; 32], out: &mut [u8; 18]) -> f32 {
    // llama.cpp q4_0: d = signed_max / -8, offset-binary nibbles, dim j and j+16
    let mut smax = 0.0f32;
    for &x in v.iter() {
        if x.abs() > smax.abs() {
            smax = x;
        }
    }
    let d = smax / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[0..2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
    for j in 0..16 {
        let c = |x: f32| -> u8 {
            if id == 0.0 {
                8
            } else {
                (((x * id) + 8.5) as i32).clamp(0, 15) as u8
            }
        };
        out[2 + j] = c(v[j]) | (c(v[j + 16]) << 4);
    }
    d
}
fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32;
    let m = b & 0x7F_FFFF;
    if e == 0xFF {
        return s | 0x7C00;
    }
    let ee = e - 127 + 15;
    if ee >= 0x1F {
        return s | 0x7C00;
    }
    if ee <= 0 {
        return s;
    }
    let mm = ((m + 0x1000) >> 13) as u16;
    (s | ((ee as u16) << 10)) + mm
}
fn run_f16(d: &Dump, outdir: &str, outname: &str) {
    let mut out = String::new();
    // --- round-trip proofs ---
    let mut hsign = [[1.0f32; 128]; NKV];
    let mut ssign = [[0.0f32; 128]; NKV];
    for kv in 0..NKV {
        ssign[kv] = had_signs(kv as u64 + 11);
    }
    {
        let x: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37).sin() * 3.0 + 0.1).collect();
        let mut a = vec![0.0f32; 128];
        let mut b = vec![0.0f32; 128];
        rotate(&x, &mut a, &hsign[0]);
        rotate(&a, &mut b, &hsign[0]);
        let e = x.iter().zip(b.iter()).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        writeln!(out, "WHT self-inverse on f32: max |H(H(x)) - x| = {e:.3e}").unwrap();
    }
    {
        // quantise f16 -> q4 codes -> dequant -> quantise again: must reproduce the codes
        let mut mism = 0usize;
        let mut n = 0usize;
        let mut src = [0.0f32; 32];
        let mut re = [0.0f32; 32];
        let mut c1 = [0u8; 18];
        let mut c2 = [0u8; 18];
        for j in 0..d.nmax.min(4096) {
            for b in 0..4 {
                src.copy_from_slice(&d.kf[(0 * d.nmax + j) * 128 + b * 32..][..32]);
                q4_encode_block(&src, &mut c1);
                deq_block(&c1, &mut re);
                q4_encode_block(&re, &mut c2);
                if c1 != c2 {
                    mism += 1;
                }
                n += 1;
            }
        }
        writeln!(
            out,
            "q4_0 round-trip (encode -> dequant -> encode) on f16 K: {}/{} blocks differ",
            mism, n
        )
        .unwrap();
    }
    // --- rotation bases ---
    let build = |sg: &[[f32; 128]; NKV]| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut kr = vec![0.0f32; d.kf.len()];
        let mut vr = vec![0.0f32; d.vf.len()];
        let mut qr = vec![0.0f32; d.q.len()];
        for kv in 0..NKV {
            let mut tmp = [0.0f32; 128];
            let kb = &d.kf[kv * d.nmax * 128..][..d.nmax * 128];
            let vb = &d.vf[kv * d.nmax * 128..][..d.nmax * 128];
            for j in 0..d.nmax {
                rotate(&kb[j * 128..][..128], &mut tmp, &sg[kv]);
                kr[(kv * d.nmax + j) * 128..][..128].copy_from_slice(&tmp);
                rotate(&vb[j * 128..][..128], &mut tmp, &sg[kv]);
                vr[(kv * d.nmax + j) * 128..][..128].copy_from_slice(&tmp);
            }
        }
        for t in 0..d.nt {
            for h in 0..NH {
                let kv = h / 3;
                let mut tmp = [0.0f32; 128];
                rotate(&d.q[(t * NH + h) * 128..][..128], &mut tmp, &sg[kv]);
                qr[(t * NH + h) * 128..][..128].copy_from_slice(&tmp);
            }
        }
        (kr, vr, qr)
    };
    let (kp, vp, qp) = build(&hsign);
    let (ks, vs, _qs) = build(&ssign);
    let dense = attention_pass(d, &d.kf, &d.vf, &d.q, false, &hsign);
    let selfchk = stats(&dense, &dense);
    assert!(selfchk.iter().all(|(e, _)| *e < 1e-9));

    // --- f16 round-trip gates for the rotation itself ---
    // The dump's K/V are f16 values. H sums 128 of them exactly in f32 (an
    // 11-bit significand needs 7 more bits to sum 128), and the 1/sqrt(128)
    // scale is the same on both passes, so R(R(x)) must return the same f16
    // bits. This is the bit-identity proof for the orthonormal transform.
    {
        let mut mism = 0usize;
        let mut n = 0usize;
        let mut maxe = 0.0f32;
        let mut a = [0.0f32; 128];
        let mut b = [0.0f32; 128];
        for src in [&d.kf, &d.vf] {
            for row in src.chunks_exact(128) {
                rotate(row, &mut a, &hsign[0]);
                rotate(&a, &mut b, &hsign[0]);
                for i in 0..128 {
                    maxe = maxe.max((b[i] - row[i]).abs());
                    if f32_to_f16_bits(b[i]) != f32_to_f16_bits(row[i]) { mism += 1; }
                    n += 1;
                }
            }
        }
        writeln!(out, "WHT round-trip on every f16 K/V value, f32 butterflies: f16 bits differ {mism}/{n}, max_abs {maxe:.3e}")
            .unwrap();
    }
    // Exact-arithmetic gate: unscaled H in f64 twice then /128 is bit-identical
    // on the f16 grid (H(H(x)) = 128x; the power-of-two scale is exact).
    {
        let mut mism = 0usize;
        let mut n = 0usize;
        let mut maxe = 0.0f64;
        let mut a = [0.0f64; 128];
        for src in [&d.kf, &d.vf] {
            for row in src.chunks_exact(128) {
                for i in 0..128 { a[i] = row[i] as f64; }
                wht64(&mut a);
                wht64(&mut a);
                for i in 0..128 {
                    let z = a[i] / 128.0;
                    maxe = maxe.max((z - row[i] as f64).abs());
                    if f32_to_f16_bits(z as f32) != f32_to_f16_bits(row[i]) { mism += 1; }
                    n += 1;
                }
            }
        }
        writeln!(out, "WHT round-trip on every f16 K/V value, f64 exact: f16 bits differ {mism}/{n}, max_abs {maxe:.3e}")
            .unwrap();
    }
    // Full attention with f16 storage and no quantiser: unrotated vs rotated.
    // The rotated pass reads R k, R v and R q in f32 and applies R to the
    // weighted sum. Exact arithmetic gives the same output; report the f32 gap.
    {
        let fro = attention_pass(d, &kp, &vp, &qp, true, &hsign);
        let mut max_abs = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut bitdiff = 0usize;
        let mut nval = 0usize;
        for (a, b) in fro.iter().zip(dense.iter()) {
            for i in 0..128 {
                let x = a[i];
                let y = b[i];
                max_abs = max_abs.max((x as f64 - y as f64).abs());
                dot += x as f64 * y as f64;
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
                if x.to_bits() != y.to_bits() { bitdiff += 1; }
                nval += 1;
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        writeln!(out, "f16 attention, rot vs unrot: max_abs {max_abs:.3e}, cos {cos:.9}, bit-different {bitdiff}/{nval}")
            .unwrap();
    }

    let mut rev = vec![0.0f32; d.kf.len()];
    let mut revv = vec![0.0f32; d.vf.len()];
    // variants: (name, K scheme, V scheme, rotation set: 0 none 1 plainH 2 signed, rotate K, rotate V)
    let variants: Vec<(&str, QS, QS, u8, bool, bool)> = vec![
        ("q4_0 blk32 direct", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Blk(32), false, 4), 0, false, false),
        ("WHT + q4_0 blk32", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Blk(32), false, 4), 1, true, true),
        ("WHT + q4_0 per-head", QS::new(Axis::Tok, false, 4), QS::new(Axis::Tok, false, 4), 1, true, true),
        ("WHT V only + q4_0 blk32", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Blk(32), false, 4), 1, false, true),
        ("WHT K only + q4_0 blk32", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Blk(32), false, 4), 1, true, false),
        ("signed DHD + q4_0 blk32", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Blk(32), false, 4), 2, true, true),
        ("WHT + q3 blk32", QS::new(Axis::Blk(32), false, 3), QS::new(Axis::Blk(32), false, 3), 1, true, true),
        ("WHT + q4 K, q2 V", QS::new(Axis::Blk(32), false, 4), QS::new(Axis::Tok, false, 2), 1, true, true),
    ];
    let mut csv = String::from("format,k_bytes,v_bytes,total,err,cos,p90,p99,worst,worst_t,worst_h\n");
    // Mechanism: reference attention distribution and its per-key K/V errors.
    let (ent_ref, top_ref, max_ref, marg_ref) = score_stats(d, &d.kf, &d.q);
    let mut mech = String::from(
        "format,entropy,top10,maxp,margin,delta_ent_vs_ref,delta_top10_vs_ref,delta_margin_vs_ref,kv_err_cos,k_err_norm,v_err_norm,bias,abs_bias,orth\n");
    let mut mech_txt = String::new();
    writeln!(mech_txt, "reference f32: entropy {:.4} top10 {:.4} maxp {:.4} margin {:.4}",
        mean(&ent_ref), mean(&top_ref), mean(&max_ref), mean(&marg_ref)).unwrap();
    let mut kq = vec![0.0f32; d.kf.len()];
    let mut vq = vec![0.0f32; d.vf.len()];
    for (name, kqs, vqs, rot, rk, rv) in variants.iter() {
        let (ksrc, vsrc, sg): (&[f32], &[f32], &[[f32; 128]; NKV]) = match rot {
            0 => (&d.kf, &d.vf, &hsign),
            1 => (&kp, &vp, &hsign),
            _ => (&ks, &vs, &ssign),
        };
        // quantise in the storage basis
        if *rk {
            quantize(ksrc, d.nmax, kqs, &mut kq);
        } else {
            quantize(&d.kf, d.nmax, kqs, &mut kq);
        }
        if *rv {
            quantize(vsrc, d.nmax, vqs, &mut vq);
        } else {
            quantize(&d.vf, d.nmax, vqs, &mut vq);
        }
        // un-rotate back to the q basis for the metric (mathematically identical to
        // folding R into Q at read time, which is what the kernel does)
        let mut tmp = [0.0f32; 128];
        let mut katt = vec![0.0f32; d.kf.len()];
        let mut vatt = vec![0.0f32; d.vf.len()];
        for kv in 0..NKV {
            for j in 0..d.nmax {
                if *rk {
                    rotate(&kq[(kv * d.nmax + j) * 128..][..128], &mut tmp, &sg[kv]);
                } else {
                    tmp.copy_from_slice(&kq[(kv * d.nmax + j) * 128..][..128]);
                }
                katt[(kv * d.nmax + j) * 128..][..128].copy_from_slice(&tmp);
                if *rv {
                    rotate(&vq[(kv * d.nmax + j) * 128..][..128], &mut tmp, &sg[kv]);
                } else {
                    tmp.copy_from_slice(&vq[(kv * d.nmax + j) * 128..][..128]);
                }
                vatt[(kv * d.nmax + j) * 128..][..128].copy_from_slice(&tmp);
            }
        }
        let (err, cos, bias, abs_bias, orth) = eval_rows3(d, &katt, &vatt, &d.q, &dense);
        let mut wi = 0usize;
        for (i, e) in err.iter().enumerate() {
            if *e > err[wi] {
                wi = i;
            }
        }
        writeln!(
            csv,
            "{},{:.0},{:.0},{:.0},{:.5},{:.7},{:.5},{:.5},{:.5},{},{}",
            name,
            kqs.bytes(),
            vqs.bytes(),
            kqs.bytes() + vqs.bytes(),
            mean(&err),
            mean(&cos),
            100.0 * pct(&err, 0.90),
            100.0 * pct(&err, 0.99),
            100.0 * err[wi],
            wi / NH,
            wi % NH
        )
        .unwrap();
        eprintln!(
            "  {name}: err {:.3}% cos {:.6}  {:.0}+{:.0} B",
            100.0 * mean(&err),
            mean(&cos),
            kqs.bytes(),
            vqs.bytes()
        );
        if *name == "q4_0 blk32 direct" || *name == "WHT + q4_0 blk32" {
            let (ent, top10, maxp, margin) = score_stats(d, &katt, &d.q);
            let (kvc, ek, ev) = kv_err_corr(d, &katt, &vatt);
            writeln!(
                mech,
                "{},{:.4},{:.4},{:.4},{:.4},{:+.4},{:+.4},{:+.4},{:+.4},{:.4},{:.4},{:+.4},{:.4},{:.4}",
                name, mean(&ent), mean(&top10), mean(&maxp), mean(&margin),
                mean(&ent) - mean(&ent_ref), mean(&top10) - mean(&top_ref),
                mean(&margin) - mean(&marg_ref),
                kvc, ek, ev, bias, abs_bias, orth
            )
            .unwrap();
            let hm = |v: &[f64], h: usize| v.iter().skip(h).step_by(NH).sum::<f64>() / d.nt as f64;
            let hd: Vec<String> = (0..NH).map(|h| format!("{:.4}", hm(&ent, h))).collect();
            let ht: Vec<String> = (0..NH).map(|h| format!("{:.4}", hm(&top10, h))).collect();
            writeln!(
                mech_txt,
                "{name}: entropy {:.4} ({:+.4} vs ref)  top10 {:.4} ({:+.4})  maxp {:.4}  \
                 margin {:.4} ({:+.4})  kv_err_cos {:+.4}  |eK| {:.4} |eV| {:.4}  \
                 bias {:+.4} |bias| {:.4} orth {:.4}",
                mean(&ent), mean(&ent) - mean(&ent_ref), mean(&top10),
                mean(&top10) - mean(&top_ref), mean(&maxp), mean(&margin),
                mean(&margin) - mean(&marg_ref), kvc, ek, ev, bias, abs_bias, orth
            )
            .unwrap();
            writeln!(mech_txt, "  per-head entropy: {}", hd.join(" ")).unwrap();
            writeln!(mech_txt, "  per-head top10:   {}", ht.join(" ")).unwrap();
        }
        let _ = (&rev, &revv);
        // end-to-end at the union for the two 4-bit candidates
        if (*name == "q4_0 blk32 direct" || *name == "WHT + q4_0 blk32" || *name == "WHT + q4_0 per-head") && d.nt >= 8 {
            let pq = build_pq88w(d);
            let cfgs = vec![SelCfg { name: "pq88w".into(), kind: SelKind::Pq, bytes: 8.0, i8mm: false }];
            let tag = format!("{outname}-union-{}", name.replace([' ', '+'], "_"));
            run_select(d, &dense, &pq, &cfgs, &katt, &vatt, outdir, &tag, name);
        }
    }
    fs::write(format!("{outdir}/{outname}-f16.csv"), &csv).unwrap();
    fs::write(format!("{outdir}/{outname}-f16.txt"), &out).unwrap();
    fs::write(format!("{outdir}/{outname}-mechanism.csv"), &mech).unwrap();
    fs::write(format!("{outdir}/{outname}-mechanism.txt"), &mech_txt).unwrap();
    println!("{mech}\n{mech_txt}");
    println!("{out}\n{csv}");
}

// ---------------- page-statistic information content ----------------
/// How much of the score variance lives between pages, and how well the page mean /
/// page max ranks the true top-f keys. This is the mechanism check for Quest.
fn run_var(d: &Dump, outdir: &str) {
    const PS: [usize; 4] = [16, 32, 64, 128];
    let mut ssb = [0.0f64; 4];
    let mut sst = [0.0f64; 4];
    let mut rec_mean = [0.0f64; 4];
    let mut rec_max = [0.0f64; 4];
    let mut pairs = 0.0f64;
    let kmax = kf_(0.25, d.nmax);
    let mut ord: Vec<u32> = Vec::with_capacity(kmax);
    let mut s = vec![0.0f32; d.nmax];
    let mut pm = vec![0.0f32; 8192];
    let mut px = vec![0.0f32; 8192];
    let mut idx: Vec<u32> = Vec::with_capacity(8192);
    let mut mark = vec![0u32; d.nmax];
    let mut sv = 0u32;
    for t in 0..d.nt {
        let n = d.valid[t];
        let ib = &d.idx[t * d.nkv_t..][..d.nkv_t];
        let bb = &d.bias[t * NH * 1025..][..NH * 1025];
        for kv in 0..NKV {
            let kb = &d.kf[kv * d.nmax * 128..][..d.nmax * 128];
            for j3 in 0..3 {
                let head = kv * 3 + j3;
                let qh = &d.q[(t * NH + head) * 128..][..128];
                let mut mu = 0.0f64;
                for j in 0..n {
                    let v = d.scale * dot128(&kb[j * 128..][..128], qh)
                        + bb[ib[j] as usize + 1025 * head];
                    s[j] = v;
                    mu += v as f64;
                }
                mu /= n as f64;
                let mut tot = 0.0f64;
                for j in 0..n {
                    tot += (s[j] as f64 - mu).powi(2);
                }
                top_order(&s, n, kmax, &mut ord);
                let want = kf_(0.10, n);
                sv += 1;
                let msv = sv;
                for &x in ord[..want].iter() {
                    mark[x as usize] = msv;
                }
                for (pi, &p) in PS.iter().enumerate() {
                    let nb = n.div_ceil(p);
                    for bl in 0..nb {
                        let lo = bl * p;
                        let hi = (lo + p).min(n);
                        let mut sm = 0.0f64;
                        let mut mx = f32::NEG_INFINITY;
                        for j in lo..hi {
                            sm += s[j] as f64;
                            mx = mx.max(s[j]);
                        }
                        let c = (hi - lo) as f64;
                        pm[bl] = (sm / c) as f32;
                        px[bl] = mx;
                        ssb[pi] += c * (sm / c - mu).powi(2);
                    }
                    sst[pi] += tot;
                    // top-m pages by mean / by max, count how many true top-want keys land inside
                    let m = want.div_ceil(p).max(1).min(nb);
                    for (arr, acc) in [(&pm, &mut rec_mean), (&px, &mut rec_max)] {
                        idx.clear();
                        idx.extend(0..nb as u32);
                        if m < nb {
                            idx.select_nth_unstable_by(m - 1, |&a, &b| {
                                arr[b as usize].partial_cmp(&arr[a as usize]).unwrap()
                            });
                            idx.truncate(m);
                        }
                        let mut hit = 0usize;
                        for &b in idx.iter() {
                            let lo = b as usize * p;
                            let hi = (lo + p).min(n);
                            for j in lo..hi {
                                if mark[j] == msv {
                                    hit += 1;
                                }
                            }
                        }
                        acc[pi] += hit as f64 / want as f64;
                    }
                }
                pairs += 1.0;
            }
        }
    }
    let mut csv = String::from("page_size,r2_between,recall_top10pct_pages_by_mean,recall_by_max\n");
    for pi in 0..PS.len() {
        writeln!(
            csv,
            "{},{:.4},{:.4},{:.4}",
            PS[pi],
            ssb[pi] / sst[pi].max(1e-9),
            rec_mean[pi] / pairs,
            rec_max[pi] / pairs
        )
        .unwrap();
    }
    fs::write(format!("{outdir}/pagevar.csv"), &csv).unwrap();
    println!("{csv}");
}

// ---------------- q4_0 layout / round-trip check ----------------
/// Re-encode the dump's own q4_0 blocks with llama.cpp's rule under both candidate
/// nibble layouts and count byte-exact reproductions. A clean 100% under one layout
/// and ~0% under the other is the proof of the layout; the same test gives the
/// bit-identical dequant round-trip the WHT path needs.
fn check_layout(dir: &str, outdir: &str) {
    let kb = fs::read(format!("{dir}/k.bin")).unwrap();
    let nblk = kb.len() / 18;
    let mut std_ok = 0usize;
    let mut alt_ok = 0usize;
    let mut d_ok = 0usize;
    let mut n = 0usize;
    let step = (nblk / 20000).max(1);
    for bi in (0..nblk).step_by(step) {
        let src = &kb[bi * 18..][..18];
        let d = half_to_f32(u16::from_le_bytes([src[0], src[1]]));
        if d == 0.0 || !d.is_finite() {
            continue;
        }
        let id = 1.0f32 / d;
        let mut v = [0.0f32; 32];
        for j in 0..16 {
            let b = src[2 + j];
            v[j] = d * (((b & 0xF) as i32) - 8) as f32;
            v[j + 16] = d * (((b >> 4) as i32) - 8) as f32;
        }
        // llama.cpp's scale rule: d = max_signed / -8
        let mut smax = 0.0f32;
        for &x in v.iter() {
            if x.abs() > smax.abs() {
                smax = x;
            }
        }
        if (smax / -8.0 - d).abs() < 1e-6 {
            d_ok += 1;
        }
        let mut re_std = [0u8; 18];
        let mut re_alt = [0u8; 18];
        re_std[0..2].copy_from_slice(&src[0..2]);
        re_alt[0..2].copy_from_slice(&src[0..2]);
        for j in 0..16 {
            let c = |x: f32| -> u8 { (((x * id) + 8.5) as i32).clamp(0, 15) as u8 };
            re_std[2 + j] = c(v[j]) | (c(v[j + 16]) << 4);
            re_alt[2 + j] = c(v[2 * j]) | (c(v[2 * j + 1]) << 4);
        }
        if re_std == src {
            std_ok += 1;
        }
        if re_alt == src {
            alt_ok += 1;
        }
        n += 1;
    }
    let mut out = String::new();
    writeln!(
        out,
        "q4_0 block re-encode, {n} sampled blocks of k.bin:\n\
         \x20 standard layout (dim j, dim j+16): {:.4}% byte-identical\n\
         \x20 old layout (dim 2j, dim 2j+1)     : {:.4}% byte-identical\n\
         \x20 stored scale equals max_signed/-8 : {:.4}%",
        100.0 * std_ok as f64 / n as f64,
        100.0 * alt_ok as f64 / n as f64,
        100.0 * d_ok as f64 / n as f64
    )
    .unwrap();
    fs::write(format!("{outdir}/layout-check.txt"), &out).unwrap();
    println!("{out}");
}

// ---------------- DuoAttention head split: mass outside the recent window ----------------
fn run_heads(d: &Dump, outdir: &str) {
    const WIN: [usize; 4] = [512, 1024, 2048, 4096];
    // per head: mass outside the window, summed over queries
    let mut out = vec![[0.0f64; 4]; NH];
    let mut tot = vec![0.0f64; NH];
    for t in 0..d.nt {
        let n = d.valid[t];
        let ib = &d.idx[t * d.nkv_t..][..d.nkv_t];
        let bb = &d.bias[t * NH * 1025..][..NH * 1025];
        let mut s = vec![0.0f32; n];
        for kv in 0..NKV {
            let kb = &d.kf[kv * d.nmax * 128..][..d.nmax * 128];
            for j3 in 0..3 {
                let head = kv * 3 + j3;
                let qh = &d.q[(t * NH + head) * 128..][..128];
                let mut m = f32::NEG_INFINITY;
                for j in 0..n {
                    let v = d.scale * dot128(&kb[j * 128..][..128], qh)
                        + bb[ib[j] as usize + 1025 * head];
                    s[j] = if v.is_finite() { v } else { -1e30 };
                    m = m.max(s[j]);
                }
                let mut e = vec![0.0f64; n];
                let mut z = 0.0f64;
                for j in 0..n {
                    e[j] = ((s[j] - m) as f64).exp();
                    z += e[j];
                }
                for (wi, &w) in WIN.iter().enumerate() {
                    let cut = n.saturating_sub(w);
                    let mut inside = 0.0f64;
                    for j in cut..n {
                        inside += e[j];
                    }
                    out[head][wi] += 1.0 - inside / z;
                }
                tot[head] += 1.0;
            }
        }
    }
    let mut csv = String::from("head,kv,outs_512,outs_1024,outs_2048,outs_4096\n");
    for h in 0..NH {
        for wi in 0..4 {
            out[h][wi] /= tot[h].max(1.0);
        }
        writeln!(
            csv,
            "h{},{},{:.4},{:.4},{:.4},{:.4}",
            h,
            h / 3,
            out[h][0],
            out[h][1],
            out[h][2],
            out[h][3]
        )
        .unwrap();
    }
    let frac1024 = (0..NH).filter(|&h| out[h][1] < 0.05).count() as f64 / NH as f64;
    let mean1024 = (0..NH).map(|h| out[h][1]).sum::<f64>() / NH as f64;
    writeln!(
        csv,
        "# heads with <5% mass outside 1024: {:.3} ({}/{}), mean outside 1024 {:.4}",
        frac1024,
        (0..NH).filter(|&h| out[h][1] < 0.05).count(),
        NH,
        mean1024
    )
    .unwrap();
    fs::write(format!("{outdir}/heads.csv"), &csv).unwrap();
    println!("{csv}");
}

// ---------------- RefineKV-style tail: top-f exact + 32-token centroids for the rest -------
fn run_refine(d: &Dump, dense: &[[f32; 128]], pq: &Pq, outdir: &str, outname: &str) {
    const B: usize = 32;
    let nblk = d.nmax.div_ceil(B);
    let mut kbar = vec![0.0f32; NKV * nblk * 128];
    let mut vbar = vec![0.0f32; NKV * nblk * 128];
    for kv in 0..NKV {
        for bl in 0..nblk {
            let lo = bl * B;
            let hi = ((bl + 1) * B).min(d.nmax);
            let c = (hi - lo) as f32;
            let dk = &mut kbar[(kv * nblk + bl) * 128..][..128];
            let dv = &mut vbar[(kv * nblk + bl) * 128..][..128];
            for j in lo..hi {
                let kk = &d.kf[(kv * d.nmax + j) * 128..][..128];
                let vv = &d.vf[(kv * d.nmax + j) * 128..][..128];
                for x in 0..128 {
                    dk[x] += kk[x];
                    dv[x] += vv[x];
                }
            }
            for x in 0..128 {
                dk[x] /= c;
                dv[x] /= c;
            }
        }
    }
    // 2-bit store of the fixed centroids: 32 B K + 32 B V per 32-key block = 2 B/key.
    let mut kbarq = kbar.clone();
    let mut vbarq = vbar.clone();
    {
        let q = QS::new(Axis::Blk(32), false, 2);
        let mut tmp = vec![0.0f32; NKV * nblk * 128];
        quantize(&kbar, d.nmax, &q, &mut tmp);
        kbarq.copy_from_slice(&tmp);
        quantize(&vbar, d.nmax, &q, &mut tmp);
        vbarq.copy_from_slice(&tmp);
    }
    let fr: [f64; 2] = [0.10, 0.15];    let selnames = ["exact", "pq88w"];
    let varnames = ["fixed", "tailmean"];
    let mut csv = String::from(
        "selector,f,tail,mean_err,p90,p99,worst,worst_t,worst_h,sel_union,bytes_key\n",
    );
    let mut acc: Vec<Vec<f64>> = (0..8).map(|_| Vec::new()).collect();
    let mut worst = vec![0.0f64; 8];
    let mut wth = vec![(0usize, 0usize); 8];
    let mut bytes = vec![0.0f64; 8];
    let mut idx_of = |si: usize, fi: usize, vi: usize| si * 4 + fi * 2 + vi;
    let mut sc = SelScratch::new(d.nmax, nblk);
    let kmax = kf_(0.25, d.nmax);
    for t in 0..d.nt {
        let n = d.valid[t];
        let ib = &d.idx[t * d.nkv_t..][..d.nkv_t];
        let bb = &d.bias[t * NH * 1025..][..NH * 1025];
        for kv in 0..NKV {
            let kb = &d.kf[kv * d.nmax * 128..][..d.nmax * 128];
            let vb = &d.vf[kv * d.nmax * 128..][..d.nmax * 128];
            for j3 in 0..3 {
                let head = kv * 3 + j3;
                let qh = &d.q[(t * NH + head) * 128..][..128];
                let mut m = f32::NEG_INFINITY;
                for j in 0..n {
                    let v = d.scale * dot128(&kb[j * 128..][..128], qh)
                        + bb[ib[j] as usize + 1025 * head];
                    sc.se[j3][j] = v;
                    m = m.max(v);
                }
                let mut z = 0.0f64;
                for j in 0..n {
                    let e = ((sc.se[j3][j] - m) as f64).exp();
                    sc.s[j3][j] = e as f32;
                    z += e;
                }
                top_order(&sc.se[j3], n, kmax, &mut sc.ord[j3]);
                pq_scores(
                    pq,
                    &d.q[(t * NH + head) * 128..][..128],
                    kv,
                    n,
                    bb,
                    ib,
                    d.scale,
                    head,
                    &mut sc.lut,
                    &mut sc.pqs[j3],
                );
                top_order(&sc.pqs[j3], n, kmax, &mut sc.pqo[j3]);
                for si in 0..2 {
                    for fi in 0..2 {
                        let want = kf_(fr[fi], n);
                        let ord: &[u32] = if si == 0 { &sc.ord[j3] } else { &sc.pqo[j3] };
                        sc.sv += 1;
                        let sv = sc.sv;
                        for &x in ord[..want].iter() {
                            sc.mark[x as usize] = sv;
                        }
                        for vi in 0..2 {
                            let mut o = [0.0f32; 128];
                            let mut zz = 0.0f64;
                            for &x in ord[..want].iter() {
                                let j = x as usize;
                                let w = sc.s[j3][j] as f64;
                                zz += w;
                                for c in 0..128 {
                                    o[c] += (w as f32) * vb[j * 128 + c];
                                }
                            }
                            let nbl = n.div_ceil(B);
                            let mut dk = [0.0f32; 128];
                            let mut dv = [0.0f32; 128];
                            for bl in 0..nbl {
                                let lo = bl * B;
                                let hi = ((bl + 1) * B).min(n);
                                // number of tail keys in this block
                                let mut cnt = 0usize;
                                for j in lo..hi {
                                    if sc.mark[j] != sv {
                                        cnt += 1;
                                    }
                                }
                                if cnt == 0 {
                                    continue;
                                }
                                let (kuse, vuse): (&[f32], &[f32]) = if vi == 0 {
                                    (
                                        &kbarq[(kv * nblk + bl) * 128..][..128],
                                        &vbarq[(kv * nblk + bl) * 128..][..128],
                                    )
                                } else {
                                    // mean of K and V over the non-selected keys of the block
                                    dk.fill(0.0);
                                    dv.fill(0.0);
                                    for j in lo..hi {
                                        if sc.mark[j] != sv {
                                            for c in 0..128 {
                                                dk[c] += kb[j * 128 + c];
                                                dv[c] += vb[j * 128 + c];
                                            }
                                        }
                                    }
                                    let inv = 1.0 / cnt as f32;
                                    for c in 0..128 {
                                        dk[c] *= inv;
                                        dv[c] *= inv;
                                    }
                                    (&dk[..], &dv[..])
                                };
                                let base = d.scale * dot128(kuse, qh);
                                let mut wb = 0.0f64;
                                for j in lo..hi {
                                    if sc.mark[j] != sv {
                                        wb += ((base + bb[ib[j] as usize + 1025 * head]) as f64 - m as f64).exp();
                                    }
                                }
                                zz += wb;
                                for c in 0..128 {
                                    o[c] += (wb as f32) * vuse[c];
                                }
                            }
                            let (e, _c) = quality(&o, zz, &dense[t * NH + head]);
                            let id = idx_of(si, fi, vi);
                            acc[id].push(e);
                            if e > worst[id] {
                                worst[id] = e;
                                wth[id] = (t, head);
                            }
                            let exact_key = 144.0 * (want as f64 / n as f64) + 2.0;
                            bytes[id] = exact_key + if si == 1 { 8.0 } else { 0.0 };
                        }
                    }
                }
            }
        }
    }
    for si in 0..2 {
        for fi in 0..2 {
            for vi in 0..2 {
                let id = idx_of(si, fi, vi);
                let e = &acc[id];
                writeln!(
                    csv,
                    "{},{:.2},{},{:.5},{:.5},{:.5},{:.5},{},{},{:.4},{:.1}",
                    selnames[si],
                    fr[fi],
                    varnames[vi],
                    mean(e),
                    100.0 * pct(e, 0.90),
                    100.0 * pct(e, 0.99),
                    worst[id],
                    wth[id].0,
                    wth[id].1,
                    fr[fi],
                    bytes[id]
                )
                .unwrap();
            }
        }
    }
    fs::write(format!("{outdir}/{outname}-refine.csv"), &csv).unwrap();
    println!("{csv}");
}
// ---------------- phase 2/3: selector evaluation (exact / pq88w / Quest pages) ----------------
#[derive(Clone, Copy, PartialEq, Debug)]
enum SelKind {
    Exact,
    Pq,
    QuestPage(usize), // page size; compute = top-f exact keys inside the selected pages
    QuestAll(usize),  // page size; compute = every key in the selected pages (Quest proper)
}
#[derive(Clone, Debug)]
struct SelCfg {
    name: String,
    kind: SelKind,
    bytes: f64, // selector metadata B/key (exact = 0)
    i8mm: bool, // Quest metadata quantised to int8 (2 B per page per channel)
}

struct SelScratch {
    s: [Vec<f32>; 3],  // scores from the read KV (weights)
    se: [Vec<f32>; 3], // exact scores (ordering / page bounds)
    w: [Vec<f32>; 3],
    tot: [f64; 3],
    ord: [Vec<u32>; 3],
    pqo: [Vec<u32>; 3],
    pqs: [Vec<f32>; 3],
    page: [Vec<f32>; 3],
    ptmp: [Vec<u32>; 3],
    sel: [Vec<u32>; 3],
    read: [Vec<u32>; 3],
    gathered: Vec<u32>,
    ulist: Vec<u32>,
    stamp: Vec<u32>,
    mark: Vec<u32>,
    lut: Vec<f32>,
    qt: [f32; 128],
    sv: u32,
}
impl SelScratch {
    fn new(nmax: usize, np: usize) -> Self {
        SelScratch {
            s: std::array::from_fn(|_| vec![0.0; nmax]),
            se: std::array::from_fn(|_| vec![0.0; nmax]),
            w: std::array::from_fn(|_| vec![0.0; nmax]),
            tot: [0.0; 3],
            ord: std::array::from_fn(|_| Vec::with_capacity(nmax / 3)),
            pqo: std::array::from_fn(|_| Vec::with_capacity(nmax / 3)),
            pqs: std::array::from_fn(|_| vec![0.0; nmax]),
            page: std::array::from_fn(|_| vec![f32::NEG_INFINITY; np + 1]),
            ptmp: std::array::from_fn(|_| Vec::with_capacity(np + 1)),
            sel: std::array::from_fn(|_| Vec::with_capacity(nmax)),
            read: std::array::from_fn(|_| Vec::with_capacity(nmax)),
            gathered: Vec::with_capacity(nmax),
            ulist: Vec::with_capacity(nmax),
            stamp: vec![0; nmax],
            mark: vec![0; nmax],
            lut: vec![0.0; 8 * 256],
            qt: [0.0; 128],
            sv: 0,
        }
    }
}

struct SelAcc {
    err: [Vec<f64>; NF],
    rec: [f64; NF],
    mass: [f64; NF],
    ku: [f64; NF],
    pu: [f64; NF],
    worst: [f64; NF],
    th: [(usize, usize); NF],
    n: usize,
}
impl SelAcc {
    fn new() -> Self {
        SelAcc {
            err: std::array::from_fn(|_| Vec::with_capacity(1 << 14)),
            rec: [0.0; NF],
            mass: [0.0; NF],
            ku: [0.0; NF],
            pu: [0.0; NF],
            worst: [0.0; NF],
            th: [(0, 0); NF],
            n: 0,
        }
    }
}

struct PageMM {
    p: usize,
    np: usize,
    mn: Vec<f32>,
    mx: Vec<f32>,
    qmn: Vec<i8>,
    qmx: Vec<i8>,
    qsc: Vec<f32>,
}
fn build_pagemm(d: &Dump, p: usize) -> PageMM {
    let np = d.nmax.div_ceil(p);
    let mut mn = vec![f32::INFINITY; NKV * np * 128];
    let mut mx = vec![f32::NEG_INFINITY; NKV * np * 128];
    for kv in 0..NKV {
        for bl in 0..np {
            let lo = bl * p;
            let hi = ((bl + 1) * p).min(d.nmax);
            let dstn = &mut mn[(kv * np + bl) * 128..][..128];
            let dstx = &mut mx[(kv * np + bl) * 128..][..128];
            for j in lo..hi {
                let k = &d.kf[(kv * d.nmax + j) * 128..][..128];
                for x in 0..128 {
                    dstn[x] = dstn[x].min(k[x]);
                    dstx[x] = dstx[x].max(k[x]);
                }
            }
        }
    }
    let mut qmn = vec![0i8; NKV * np * 128];
    let mut qmx = vec![0i8; NKV * np * 128];
    let mut qsc = vec![0.0f32; NKV * 128];
    for kv in 0..NKV {
        for x in 0..128 {
            let mut amax = 0.0f32;
            for bl in 0..np {
                amax = amax.max(mn[(kv * np + bl) * 128 + x].abs());
                amax = amax.max(mx[(kv * np + bl) * 128 + x].abs());
            }
            qsc[kv * 128 + x] = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        }
        for bl in 0..np {
            for x in 0..128 {
                let sc = qsc[kv * 128 + x];
                qmn[(kv * np + bl) * 128 + x] =
                    (mn[(kv * np + bl) * 128 + x] / sc).floor().clamp(-128.0, 127.0) as i8;
                qmx[(kv * np + bl) * 128 + x] =
                    (mx[(kv * np + bl) * 128 + x] / sc).ceil().clamp(-128.0, 127.0) as i8;
            }
        }
    }
    PageMM { p, np, mn, mx, qmn, qmx, qsc }
}

/// Upper bound on the attention score inside each page for one (query, head).
fn page_bounds(
    d: &Dump,
    pm: &PageMM,
    use_i8: bool,
    kv: usize,
    t: usize,
    head: usize,
    n: usize,
    out: &mut [f32],
) {
    let qh = &d.q[(t * NH + head) * 128..][..128];
    let ib = &d.idx[t * d.nkv_t..][..d.nkv_t];
    let bb = &d.bias[t * NH * 1025..][..NH * 1025];
    for bl in 0..n.div_ceil(pm.p) {
        let lo = bl * pm.p;
        let hi = (lo + pm.p).min(n);
        let mut acc = 0.0f32;
        for x in 0..128 {
            let (amn, amx) = if use_i8 {
                let s = pm.qsc[kv * 128 + x];
                (
                    pm.qmn[(kv * pm.np + bl) * 128 + x] as f32 * s,
                    pm.qmx[(kv * pm.np + bl) * 128 + x] as f32 * s,
                )
            } else {
                (pm.mn[(kv * pm.np + bl) * 128 + x], pm.mx[(kv * pm.np + bl) * 128 + x])
            };
            acc += (qh[x] * amn).max(qh[x] * amx);
        }
        let mut bmax = f32::NEG_INFINITY;
        for j in lo..hi {
            bmax = bmax.max(bb[ib[j] as usize + 1025 * head]);
        }
        out[bl] = d.scale * acc + bmax;
    }
}

fn pq_scores(
    pq: &Pq,
    q: &[f32],
    kv: usize,
    n: usize,
    bias: &[f32],
    idx: &[i32],
    scale: f32,
    head: usize,
    lut: &mut [f32],
    out: &mut [f32],
) {
    let mut qt = [0.0f32; 128];
    apply_mat(&pq.whiten[kv * 128 * 128..][..128 * 128], 128, q, &mut qt);
    let dim = 16usize;
    let ksub = 256usize;
    for s in 0..8 {
        let qs = &qt[s * dim..][..dim];
        let cb = &pq.cent[(kv * 8 * ksub + s * ksub) * dim..][..ksub * dim];
        for c in 0..ksub {
            let cv = &cb[c * dim..][..dim];
            let mut acc = 0.0f32;
            for d in 0..dim {
                acc += qs[d] * cv[d];
            }
            lut[s * ksub + c] = scale * acc;
        }
    }
    let mut mdot = 0.0f32;
    let mu = &pq.mean[kv * 128..][..128];
    for d in 0..128 {
        mdot += qt[d] * mu[d];
    }
    mdot *= scale;
    let codes = &pq.codes[kv];
    for j in 0..n {
        let mut acc = mdot + bias[idx[j] as usize + 1025 * head];
        let base = j * 8;
        for s in 0..8 {
            acc += lut[s * ksub + codes[base + s] as usize];
        }
        out[j] = acc;
    }
}

/// Evaluate a list of selectors over the dump. katt/vatt are the KV the kernel reads.
#[allow(clippy::too_many_arguments)]
fn run_select(
    d: &Dump,
    dense: &[[f32; 128]],
    pq: &Pq,
    cfgs: &[SelCfg],
    katt: &[f32],
    vatt: &[f32],
    outdir: &str,
    name: &str,
    note: &str,
) {
    let mut pages: Vec<usize> = cfgs.iter().filter_map(|c| match c.kind {
        SelKind::QuestPage(p) | SelKind::QuestAll(p) => Some(p),
        _ => None,
    }).collect();
    pages.sort_unstable();
    pages.dedup();
    let pmms: Vec<(usize, PageMM)> = pages.iter().map(|&p| (p, build_pagemm(d, p))).collect();
    let npmax = pmms.iter().map(|(_, m)| m.np).max().unwrap_or(16);
    let has_pq = cfgs.iter().any(|c| c.kind == SelKind::Pq);
    let kmax = kf_(FR[NF - 1], d.nmax);
    let fsel: Vec<usize> = env::var("FRACS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|x| x.trim().parse::<f64>().ok())
                .filter_map(|f| (0..NF).find(|&i| (FR[i] - f).abs() < 1e-9))
                .collect()
        })
        .unwrap_or_else(|| (0..NF).collect());
    let mut accs: Vec<SelAcc> = (0..cfgs.len()).map(|_| SelAcc::new()).collect();
    let mut sc = SelScratch::new(d.nmax, npmax);
    let same_kv = std::ptr::eq(katt.as_ptr(), d.kf.as_ptr());
    let t_all = std::time::Instant::now();
    for t in 0..d.nt {
        let n = d.valid[t];
        let ib = &d.idx[t * d.nkv_t..][..d.nkv_t];
        let bb = &d.bias[t * NH * 1025..][..NH * 1025];
        for kv in 0..NKV {
            let kb = &d.kf[kv * d.nmax * 128..][..d.nmax * 128];
            let ka = &katt[kv * d.nmax * 128..][..d.nmax * 128];
            let va = &vatt[kv * d.nmax * 128..][..d.nmax * 128];
            for j3 in 0..3 {
                let head = kv * 3 + j3;
                let qh = &d.q[(t * NH + head) * 128..][..128];
                let mut m = f32::NEG_INFINITY;
                for j in 0..n {
                    let s = d.scale * dot128(&ka[j * 128..][..128], qh)
                        + bb[ib[j] as usize + 1025 * head];
                    sc.s[j3][j] = s;
                    m = m.max(s);
                }
                let mut tot = 0.0f64;
                for j in 0..n {
                    let e = ((sc.s[j3][j] - m) as f64).exp();
                    sc.w[j3][j] = e as f32;
                    tot += e;
                }
                sc.tot[j3] = tot;
                if same_kv {
                    sc.se[j3][..n].copy_from_slice(&sc.s[j3][..n]);
                } else {
                    for j in 0..n {
                        sc.se[j3][j] = d.scale * dot128(&kb[j * 128..][..128], qh)
                            + bb[ib[j] as usize + 1025 * head];
                    }
                }
                top_order(&sc.se[j3], n, kmax, &mut sc.ord[j3]);
            }
            if has_pq {
                for j3 in 0..3 {
                    let head = kv * 3 + j3;
                    pq_scores(
                        pq,
                        &d.q[(t * NH + head) * 128..][..128],
                        kv,
                        n,
                        bb,
                        ib,
                        d.scale,
                        head,
                        &mut sc.lut,
                        &mut sc.pqs[j3],
                    );
                    top_order(&sc.pqs[j3], n, kmax, &mut sc.pqo[j3]);
                }
            }
            for (ci, cfg) in cfgs.iter().enumerate() {
                if let SelKind::QuestPage(p) | SelKind::QuestAll(p) = cfg.kind {
                    let pm = &pmms.iter().find(|(q, _)| *q == p).unwrap().1;
                    for j3 in 0..3 {
                        page_bounds(d, pm, cfg.i8mm, kv, t, kv * 3 + j3, n, &mut sc.page[j3]);
                    }
                }
                for &fi in fsel.iter() {
                    let want = kf_(FR[fi], n);
                    match cfg.kind {
                        SelKind::Exact => {
                            for j3 in 0..3 {
                                sc.sel[j3].clear();
                                sc.sel[j3].extend_from_slice(&sc.ord[j3][..want]);
                                sc.read[j3].clear();
                                sc.read[j3].extend_from_slice(&sc.ord[j3][..want]);
                            }
                        }
                        SelKind::Pq => {
                            for j3 in 0..3 {
                                sc.sel[j3].clear();
                                sc.sel[j3].extend_from_slice(&sc.pqo[j3][..want]);
                                sc.read[j3].clear();
                                sc.read[j3].extend_from_slice(&sc.pqo[j3][..want]);
                            }
                        }
                        SelKind::QuestPage(p) | SelKind::QuestAll(p) => {
                            let npv = n.div_ceil(p);
                            let mp = want.div_ceil(p).max(1).min(npv);
                            for j3 in 0..3 {
                                sc.ptmp[j3].clear();
                                sc.ptmp[j3].extend(0..npv as u32);
                                if mp < npv {
                                    let pg = &sc.page[j3];
                                    sc.ptmp[j3].select_nth_unstable_by(mp - 1, |&a, &b| {
                                        pg[b as usize].partial_cmp(&pg[a as usize]).unwrap()
                                    });
                                    sc.ptmp[j3].truncate(mp);
                                }
                                sc.gathered.clear();
                                for &bl in sc.ptmp[j3].iter() {
                                    let lo = bl as usize * p;
                                    let hi = ((bl as usize + 1) * p).min(n);
                                    for j in lo..hi {
                                        sc.gathered.push(j as u32);
                                    }
                                }
                                sc.read[j3].clear();
                                sc.read[j3].extend_from_slice(&sc.gathered);
                                if cfg.kind == SelKind::QuestPage(p) {
                                    sc.gathered.sort_unstable_by(|&a, &b| {
                                        sc.se[j3][b as usize]
                                            .partial_cmp(&sc.se[j3][a as usize])
                                            .unwrap()
                                    });
                                    sc.gathered.truncate(want);
                                }
                                sc.sel[j3].clear();
                                sc.sel[j3].extend_from_slice(&sc.gathered);
                            }
                        }
                    }
                    // recall of the true top-want, per head
                    let mut rec = 0.0;
                    for j3 in 0..3 {
                        sc.sv += 1;
                        let sv = sc.sv;
                        for &x in sc.ord[j3][..want].iter() {
                            sc.mark[x as usize] = sv;
                        }
                        let mut hit = 0.0;
                        for &x in sc.sel[j3].iter() {
                            if sc.mark[x as usize] == sv {
                                hit += 1.0;
                            }
                        }
                        rec += hit / want as f64;
                    }
                    // union of read sets (bytes), union of compute sets (final output)
                    let mut pu = 0.0f64;
                    let mut ku = 0.0f64;
                    sc.sv += 1;
                    let sv = sc.sv;
                    for j3 in 0..3 {
                        for &x in sc.read[j3].iter() {
                            if sc.stamp[x as usize] != sv {
                                sc.stamp[x as usize] = sv;
                                pu += 1.0;
                            }
                        }
                    }
                    sc.sv += 1;
                    let sv2 = sc.sv;
                    sc.ulist.clear();
                    for j3 in 0..3 {
                        for &x in sc.sel[j3].iter() {
                            if sc.stamp[x as usize] != sv2 {
                                sc.stamp[x as usize] = sv2;
                                sc.ulist.push(x);
                                ku += 1.0;
                            }
                        }
                    }
                    let mut mass_sum = 0.0f64;
                    for j3 in 0..3 {
                        let mut o = [0.0f32; 128];
                        let mut st = 0.0f64;
                        for &j in sc.ulist.iter() {
                            let j = j as usize;
                            let pj = sc.w[j3][j];
                            st += pj as f64;
                            let vv = &va[j * 128..][..128];
                            acc1(vv, pj, &mut o);
                        }
                        let (e, _c) = quality(&o, st, &dense[t * NH + kv * 3 + j3]);
                        let a = &mut accs[ci];
                        a.err[fi].push(e);
                        mass_sum += st / sc.tot[j3];
                        if e > a.worst[fi] {
                            a.worst[fi] = e;
                            a.th[fi] = (t, kv * 3 + j3);
                        }
                    }
                    let a = &mut accs[ci];
                    a.mass[fi] += mass_sum / 3.0;
                    a.ku[fi] += ku / n as f64;
                    a.pu[fi] += pu / n as f64;
                    a.rec[fi] += rec / 3.0;
                }
                accs[ci].n += 1;
            }
        }
    }
    // csv
    let mut csv = String::from(
        "selector,mm_bytes_key,f,recall,mass,key_union,page_union,out_err,p90,p99,worst,worst_t,worst_h,ms\n",
    );
    let mut txt = String::new();
    writeln!(
        txt,
        "# {name}: selector vs exact q4 K/V union-softmax. note: {note}\n\
         # recall = true top-f keys inside the computed set; page_union = bytes read / n\n\
         selector,mm_B/key,f,recall,mass,key_union,page_union,out_err%,p90,p99,worst,worst(t,h),ms"
    )
    .unwrap();
    for (ci, cfg) in cfgs.iter().enumerate() {
        let a = &accs[ci];
        let rows = a.n.max(1) as f64;
        for fi in fsel.iter().copied() {
            if a.err[fi].is_empty() { continue; }
            let e = &a.err[fi];
            writeln!(
                csv,
                "{},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5},{:.5},{},{},{:.1}",
                cfg.name,
                cfg.bytes,
                FR[fi],
                a.rec[fi] / rows,
                a.mass[fi] / rows,
                a.ku[fi] / rows,
                a.pu[fi] / rows,
                100.0 * mean(e),
                100.0 * pct(e, 0.90),
                100.0 * pct(e, 0.99),
                100.0 * a.worst[fi],
                a.th[fi].0,
                a.th[fi].1,
                t_all.elapsed().as_secs_f64() * 1000.0
            )
            .unwrap();
            writeln!(
                txt,
                "{},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},({},{}),{:.0}",
                cfg.name,
                cfg.bytes,
                FR[fi],
                a.rec[fi] / rows,
                a.mass[fi] / rows,
                a.ku[fi] / rows,
                a.pu[fi] / rows,
                100.0 * mean(e),
                100.0 * pct(e, 0.90),
                100.0 * pct(e, 0.99),
                100.0 * a.worst[fi],
                a.th[fi].0,
                a.th[fi].1,
                t_all.elapsed().as_secs_f64() * 1000.0
            )
            .unwrap();
        }
    }
    fs::write(format!("{outdir}/{name}.csv"), csv).unwrap();
    fs::write(format!("{outdir}/{name}.txt"), txt.clone()).unwrap();
    println!("{txt}");
}
/// pq88w: ported from attn-select2 (query-whitened 8 split x 8 bit PQ, 8 B/key).
struct Pq {
    nsplit: usize,
    bits: u32,
    dim: usize,
    cent: Vec<f32>,
    codes: Vec<Vec<u8>>,
    whiten: Vec<f64>,
    mean: Vec<f32>,
}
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
fn build_pq88w(d: &Dump) -> Pq {
    // Sigma_q per KV head from the 128 queries (3 per head)
    let mut sig = vec![0.0f64; NKV * 128 * 128];
    for t in 0..d.nt {
        for kv in 0..NKV {
            for j3 in 0..3 {
                let qh = &d.q[(t * NH + kv * 3 + j3) * 128..][..128];
                let sp = &mut sig[kv * 128 * 128..][..128 * 128];
                for a in 0..128 {
                    let qa = qh[a] as f64;
                    if qa == 0.0 {
                        continue;
                    }
                    for b in 0..128 {
                        sp[a * 128 + b] += qa * qh[b] as f64;
                    }
                }
            }
        }
    }
    let nq_tot = (d.nt * 3) as f64;
    let mut qmat = vec![0.0f64; NKV * 128 * 128];
    let mut kmat = vec![0.0f64; NKV * 128 * 128];
    for kv in 0..NKV {
        let sp = &mut sig[kv * 128 * 128..][..128 * 128];
        for e in sp.iter_mut() {
            *e /= nq_tot;
        }
        let (mut vals, v) = jacobi_eig(sp, 128);
        let lmax = vals.iter().cloned().fold(0.0f64, f64::max);
        let l0 = lmax * 1e-4;
        for val in vals.iter_mut() {
            if *val < l0 {
                *val = l0;
            }
        }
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
    let mut kw = vec![0.0f32; NKV * d.nmax * 128];
    for h in 0..NKV {
        let lh: &[f64] = &kmat[h * 128 * 128..][..128 * 128];
        let kbase = &d.kf[h * d.nmax * 128..][..d.nmax * 128];
        let chunk = d.nmax.div_ceil(6).max(1);
        let wbase = &mut kw[h * d.nmax * 128..][..d.nmax * 128];
        std::thread::scope(|s| {
            for (ci, part) in wbase.chunks_mut(chunk * 128).enumerate() {
                s.spawn(move || {
                    let mut tmp = [0.0f32; 128];
                    for (k, dst) in part.chunks_mut(128).enumerate() {
                        let j = ci * chunk + k;
                        if j >= kbase.len() / 128 {
                            break;
                        }
                        apply_mat(lh, 128, &kbase[j * 128..][..128], &mut tmp);
                        dst.copy_from_slice(&tmp);
                    }
                });
            }
        });
    }
    let mut pq = Pq { nsplit: 8, bits: 8, dim: 16, cent: Vec::new(), codes: Vec::new(), whiten: qmat, mean: Vec::new() };
    for h in 0..NKV {
        let kh = &kw[h * d.nmax * 128..][..d.nmax * 128];
        let mut mu = [0.0f32; 128];
        for j in 0..d.nmax {
            for x in 0..128 {
                mu[x] += kh[j * 128 + x];
            }
        }
        for x in 0..128 {
            mu[x] /= d.nmax as f32;
        }
        let mut kc = vec![0.0f32; d.nmax * 128];
        for j in 0..d.nmax {
            for x in 0..128 {
                kc[j * 128 + x] = kh[j * 128 + x] - mu[x];
            }
        }
        pq.mean.extend_from_slice(&mu);
        let c1 = train_pq(&kc, d.nmax, 8, 8, 16, 8);
        let e1 = encode_pq(&kc, d.nmax, &c1, 8, 8);
        pq.cent.extend_from_slice(&c1);
        pq.codes.push(e1);
        eprintln!("  pq88w kv{h} built");
    }
    pq
}

fn build_pq88w_stub() -> Pq {
    Pq { nsplit: 8, bits: 8, dim: 16, cent: Vec::new(), codes: Vec::new(), whiten: Vec::new(), mean: Vec::new() }
}

// ---------------- phase 1: quantisation axes + rotation ----------------
struct KvRes {
    name: String,
    kbytes: f64,
    vbytes: f64,
    err: Vec<f64>,
    cos: Vec<f64>,
}
fn write_kv_csv(res: &[KvRes], outdir: &str, path: &str) {
    let mut csv = String::from(
        "config,k_bytes,v_bytes,total_bytes,mean_err,cos,p90,p99,worst,worst_t,worst_h\n",
    );
    for r in res {
        let mut wi = 0usize;
        for (i, e) in r.err.iter().enumerate() {
            if *e > r.err[wi] {
                wi = i;
            }
        }
        writeln!(
            csv,
            "{},{:.2},{:.2},{:.2},{:.5},{:.7},{:.5},{:.5},{:.5},{},{}",
            r.name,
            r.kbytes,
            r.vbytes,
            r.kbytes + r.vbytes,
            mean(&r.err),
            mean(&r.cos),
            100.0 * pct(&r.err, 0.90),
            100.0 * pct(&r.err, 0.99),
            100.0 * r.err[wi],
            wi / NH,
            wi % NH
        )
        .unwrap();
    }
    fs::write(format!("{outdir}/{path}"), csv).unwrap();
}

fn eval_rows(
    d: &Dump,
    kq: &[f32],
    vq: &[f32],
    qev: &[f32],
    vrot: bool,
    signs: &[[f32; 128]; NKV],
    dense: &[[f32; 128]],
) -> (Vec<f64>, Vec<f64>) {
    let out = attention_pass(d, kq, vq, qev, vrot, signs);
    let st = stats(&out, dense);
    (st.iter().map(|x| x.0).collect(), st.iter().map(|x| x.1).collect())
}

/// eval_rows plus the signed output-error decomposition. For each pair,
/// out = ref + e; beta = (e . ref)/|ref|^2 is the relative along-reference
/// bias and orth = |e - beta ref|/|ref| is the part orthogonal to the answer.
/// A correlated K/V error is allowed to move the output even when its norm is
/// small; this separates "shrunk towards zero" from "rotated away".
fn eval_rows3(
    d: &Dump,
    kq: &[f32],
    vq: &[f32],
    qev: &[f32],
    dense: &[[f32; 128]],
) -> (Vec<f64>, Vec<f64>, f64, f64, f64) {
    let out = attention_pass(d, kq, vq, qev, false, &[[1.0f32; 128]; NKV]);
    let st = stats(&out, dense);
    let mut bs = 0.0f64;
    let mut ab = 0.0f64;
    let mut orth = 0.0f64;
    let mut n = 0usize;
    for (a, b) in out.iter().zip(dense.iter()) {
        let mut dot = 0.0f64;
        let mut bb = 0.0f64;
        for i in 0..128 {
            let e = a[i] as f64 - b[i] as f64;
            dot += e * b[i] as f64;
            bb += b[i] as f64 * b[i] as f64;
        }
        let beta = dot / bb.max(1e-30);
        let mut e2 = 0.0f64;
        for i in 0..128 {
            let e = a[i] as f64 - b[i] as f64;
            let along = beta * b[i] as f64;
            e2 += (e - along) * (e - along);
        }
        bs += beta;
        ab += beta.abs();
        orth += (e2 / bb.max(1e-30)).sqrt();
        n += 1;
    }
    let n = n.max(1) as f64;
    (st.iter().map(|x| x.0).collect(), st.iter().map(|x| x.1).collect(),
     bs / n, ab / n, orth / n)
}

/// Softmax entropy, top-10 mass and max probability over the same pairs that
/// eval_rows scores. kq is in the same basis as qev (both rotated or both not).
/// The sink is omitted because it is identical for direct and WHT and the
/// comparison is the difference; the key scores are exactly attention_pass's.
fn score_stats(d: &Dump, kq: &[f32], qev: &[f32]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let nt = d.nt;
    let mut out: Vec<(f64, f64, f64, f64)> = vec![(0.0, 0.0, 0.0, 0.0); nt * NH];
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    let per = nt.div_ceil(nthreads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * NH).enumerate() {
            let d = d;
            let kq = kq;
            let qev = qev;
            s.spawn(move || {
                let tt = chunk.len() / NH;
                for k in 0..tt {
                    let t = ci * per + k;
                    let n = d.valid[t];
                    for kv in 0..NKV {
                        let kb = &kq[kv * d.nmax * 128..][..d.nmax * 128];
                        let h0 = kv * 3;
                        for j3 in 0..3usize {
                            let head = h0 + j3;
                            let qh = &qev[(t * NH + head) * 128..][..128];
                            let ib = &d.idx[t * d.nkv_t..][..d.nkv_t];
                            let bb = &d.bias[t * NH * 1025..][..NH * 1025];
                            let mut s = vec![0.0f32; n];
                            let mut mx = f32::NEG_INFINITY;
                            for j in 0..n {
                                let v = d.scale * dot128(&kb[j * 128..][..128], qh)
                                    + bb[ib[j] as usize + 1025 * head];
                                let v = if v.is_finite() { v } else { -1e30 };
                                s[j] = v;
                                mx = mx.max(v);
                            }
                            let mut e = vec![0.0f64; n];
                            let mut sum = 0.0f64;
                            for j in 0..n {
                                let x = ((s[j] - mx) as f64).exp();
                                e[j] = x;
                                sum += x;
                            }
                            let mut ent = 0.0f64;
                            let mut maxp = 0.0f64;
                            for x in e.iter_mut() {
                                let p = *x / sum.max(1e-300);
                                *x = p;
                                ent -= p * p.max(1e-300).ln();
                                maxp = maxp.max(p);
                            }
                            e.sort_by(|a, b| b.partial_cmp(a).unwrap());
                            let top10: f64 = e.iter().take(10).sum();
                            let margin = if e.len() > 1 { e[0] - e[1] } else { e[0] };
                            chunk[k * NH + head] = (ent, top10, maxp, margin);
                        }
                    }
                }
            });
        }
    });
    (out.iter().map(|x| x.0).collect(),
     out.iter().map(|x| x.1).collect(),
     out.iter().map(|x| x.2).collect(),
     out.iter().map(|x| x.3).collect())
}

/// Mean cosine between the per-key K error and V error in the model basis, and
/// the mean error norms. A high positive cosine means the quantiser made K and
/// V wrong in the same direction, which can move sum(p v) more than the
/// per-vector norms suggest.
fn kv_err_corr(d: &Dump, kq: &[f32], vq: &[f32]) -> (f64, f64, f64) {
    let mut sum_cos = 0.0f64;
    let mut n = 0usize;
    let mut ek_sum = 0.0f64;
    let mut ev_sum = 0.0f64;
    let mut keys = 0usize;
    for kv in 0..NKV {
        for j in 0..d.nmax {
            let ke = &kq[(kv * d.nmax + j) * 128..][..128];
            let kr = &d.kf[(kv * d.nmax + j) * 128..][..128];
            let ve = &vq[(kv * d.nmax + j) * 128..][..128];
            let vr = &d.vf[(kv * d.nmax + j) * 128..][..128];
            let mut dot = 0.0f64;
            let mut nk = 0.0f64;
            let mut nv = 0.0f64;
            for i in 0..128 {
                let a = ke[i] as f64 - kr[i] as f64;
                let b = ve[i] as f64 - vr[i] as f64;
                dot += a * b;
                nk += a * a;
                nv += b * b;
            }
            if nk > 1e-24 && nv > 1e-24 {
                sum_cos += dot / (nk.sqrt() * nv.sqrt());
                n += 1;
            }
            ek_sum += nk.sqrt();
            ev_sum += nv.sqrt();
            keys += 1;
        }
    }
    (sum_cos / n.max(1) as f64, ek_sum / keys.max(1) as f64, ev_sum / keys.max(1) as f64)
}

fn run_tile(
    d: &Dump,
    signs: &[[f32; 128]; NKV],
    dense: &[[f32; 128]],
    outdir: &str,
    outname: &str,
) {
    // 2-D scale family (per dim-block x per token-group) + asymmetric per-block, V exact.
    let mut tres: Vec<KvRes> = Vec::new();
    let mut kbuf = vec![0.0f32; d.kf.len()];
    let mut ts: Vec<(String, QS)> = Vec::new();
    for bits in [4u32, 3u32, 2u32] {
        for (bs, g) in [(8usize, 32usize), (16, 32), (32, 32), (8, 8), (4, 32), (32, 8)] {
            ts.push((format!("K tile{bs}x{g} q{bits}"), QS::new(Axis::Tile(bs, g), false, bits)));
        }
        ts.push((format!("K blk32a  q{bits}"), QS::new(Axis::Blk(32), true, bits)));
        ts.push((format!("K tok a   q{bits}"), QS::new(Axis::Tok, true, bits)));
    }
    for (name, qs) in ts.iter() {
        let t0 = std::time::Instant::now();
        quantize(&d.kf, d.nmax, qs, &mut kbuf);
        let (err, cos) = eval_rows(d, &kbuf, &d.vf, &d.q, false, signs, dense);
        eprintln!(
            "  {name}: err {:.3}% cos {:.6}  K {:.2} B  [{:.0}s]",
            100.0 * mean(&err),
            mean(&cos),
            qs.bytes(),
            t0.elapsed().as_secs_f64()
        );
        tres.push(KvRes {
            name: format!("{name} | V exact"),
            kbytes: qs.bytes(),
            vbytes: 0.0,
            err,
            cos,
        });
    }
    write_kv_csv(&tres, outdir, &format!("{outname}-t.csv"));
}

fn run_kv(    d: &Dump,
    signs: &[[f32; 128]; NKV],
    krot: &[f32],
    vrot: &[f32],
    qrot: &[f32],
    dense: &[[f32; 128]],
    outdir: &str,
    outname: &str,
) {
    // A. K only: V stays exact, so the row isolates the K quantiser / axis / rotation.
    let mut ks: Vec<(String, QS, bool)> = Vec::new();
    for bits in [8u32, 4u32, 3u32, 2u32] {
        ks.push((format!("K blk32   q{bits}"), QS::new(Axis::Blk(32), false, bits), false));
        ks.push((format!("K blk32H  q{bits}"), QS::new(Axis::Blk(32), false, bits), true));
        ks.push((format!("K chan32  q{bits}"), QS::new(Axis::Chan(32), false, bits), false));
        ks.push((format!("K chan32H q{bits}"), QS::new(Axis::Chan(32), false, bits), true));
        ks.push((format!("K chan128 q{bits}"), QS::new(Axis::Chan(128), false, bits), false));
        ks.push((format!("K tok     q{bits}"), QS::new(Axis::Tok, false, bits), false));
        if bits == 2 {
            ks.push((format!("K chan32a q{bits}"), QS::new(Axis::Chan(32), true, bits), false));
            ks.push((format!("K chan32o2 q{bits}"), QS::with_outl(Axis::Chan(32), false, bits, 2), false));
            ks.push((format!("K chan32o2a q{bits}"), QS::with_outl(Axis::Chan(32), true, bits, 2), false));
            ks.push((format!("K tokH    q{bits}"), QS::new(Axis::Tok, false, bits), true));
        }
    }
    let mut res: Vec<KvRes> = Vec::new();
    let mut kbuf = vec![0.0f32; d.kf.len()];
    for (name, qs, rot) in ks.iter() {
        let t0 = std::time::Instant::now();
        let src: &[f32] = if *rot { krot } else { &d.kf };
        quantize(src, d.nmax, qs, &mut kbuf);
        let qev: &[f32] = if *rot { qrot } else { &d.q };
        let (err, cos) = eval_rows(d, &kbuf, &d.vf, qev, false, signs, dense);
        eprintln!(
            "  {name}: err {:.3}% cos {:.6}  K {:.1} B  [{:.0}s]",
            100.0 * mean(&err),
            mean(&cos),
            qs.bytes(),
            t0.elapsed().as_secs_f64()
        );
        res.push(KvRes {
            name: format!("{name} | V exact"),
            kbytes: qs.bytes(),
            vbytes: 0.0,
            err,
            cos,
        });
    }
    write_kv_csv(&res, outdir, &format!("{outname}-k.csv"));
    if env::var("KVSUB").map(|v| v == "k").unwrap_or(false) {
        return;
    }
    drop(kbuf);

    // B. V only: K stays exact.
    let mut vres: Vec<KvRes> = Vec::new();
    let mut vbuf = vec![0.0f32; d.vf.len()];
    let vspecs: Vec<(String, QS, bool)> = {
        let mut v = Vec::new();
        for bits in [8u32, 4u32, 3u32, 2u32] {
            v.push((format!("V tok     q{bits}"), QS::new(Axis::Tok, false, bits), false));
            v.push((format!("V blk32   q{bits}"), QS::new(Axis::Blk(32), false, bits), false));
        }
        for bits in [4u32, 2u32] {
            v.push((format!("V chan32  q{bits}"), QS::new(Axis::Chan(32), false, bits), false));
            v.push((format!("V tokH    q{bits}"), QS::new(Axis::Tok, false, bits), true));
            v.push((format!("V blk32H  q{bits}"), QS::new(Axis::Blk(32), false, bits), true));
        }
        v
    };
    for (name, qs, rot) in vspecs.iter() {
        let t0 = std::time::Instant::now();
        let src: &[f32] = if *rot { vrot } else { &d.vf };
        quantize(src, d.nmax, qs, &mut vbuf);
        let (err, cos) = eval_rows(d, &d.kf, &vbuf, &d.q, *rot, signs, dense);
        eprintln!(
            "  {name}: err {:.3}% cos {:.6}  V {:.1} B  [{:.0}s]",
            100.0 * mean(&err),
            mean(&cos),
            qs.bytes(),
            t0.elapsed().as_secs_f64()
        );
        vres.push(KvRes {
            name: format!("{name} | K exact"),
            kbytes: 0.0,
            vbytes: qs.bytes(),
            err,
            cos,
        });
    }
    write_kv_csv(&vres, outdir, &format!("{outname}-v.csv"));
    if env::var("KVSUB").map(|v| v == "kv").unwrap_or(false) {
        return;
    }
    drop(vbuf);

    // C. joint: both sides quantised, at the axis pairs that matter for the decision.
    let mut jres: Vec<KvRes> = Vec::new();
    let mut kbuf = vec![0.0f32; d.kf.len()];
    let mut vbuf = vec![0.0f32; d.vf.len()];
    for bits in [4u32, 3u32, 2u32] {
        for (kax, vox, tag) in [
            (Axis::Blk(32), Axis::Blk(32), "blk32/blk32"),
            (Axis::Blk(32), Axis::Tok, "blk32/tok"),
            (Axis::Chan(32), Axis::Blk(32), "chan32/blk32"),
            (Axis::Chan(32), Axis::Tok, "chan32/tok"),
        ] {
            let kq = QS::new(kax, false, bits);
            let vq = QS::new(vox, false, bits);
            let t0 = std::time::Instant::now();
            quantize(&d.kf, d.nmax, &kq, &mut kbuf);
            quantize(&d.vf, d.nmax, &vq, &mut vbuf);
            let (err, cos) = eval_rows(d, &kbuf, &vbuf, &d.q, false, signs, dense);
            eprintln!(
                "  joint {tag} q{bits}: err {:.3}% cos {:.6}  K {:.1} + V {:.1} = {:.1} B  [{:.0}s]",
                100.0 * mean(&err),
                mean(&cos),
                kq.bytes(),
                vq.bytes(),
                kq.bytes() + vq.bytes(),
                t0.elapsed().as_secs_f64()
            );
            jres.push(KvRes {
                name: format!("{tag} q{bits}"),
                kbytes: kq.bytes(),
                vbytes: vq.bytes(),
                err,
                cos,
            });
        }
    }
    // KVQuant-style K point: per-channel q2 + 2 exact outlier channels +
    // asymmetric scale, with the V side at per-token q4.
    {
        let kq = QS::with_outl(Axis::Chan(32), true, 2, 2);
        let vq = QS::new(Axis::Tok, false, 4);
        let t0 = std::time::Instant::now();
        quantize(&d.kf, d.nmax, &kq, &mut kbuf);
        quantize(&d.vf, d.nmax, &vq, &mut vbuf);
        let (err, cos) = eval_rows(d, &kbuf, &vbuf, &d.q, false, signs, dense);
        eprintln!(
            "  joint o2a/tok q2+q4: err {:.3}% cos {:.6}  K {:.1} + V {:.1} = {:.1} B  [{:.0}s]",
            100.0 * mean(&err),
            mean(&cos),
            kq.bytes(),
            vq.bytes(),
            kq.bytes() + vq.bytes(),
            t0.elapsed().as_secs_f64()
        );
        jres.push(KvRes {
            name: "o2a/tok q2+q4".to_string(),
            kbytes: kq.bytes(),
            vbytes: vq.bytes(),
            err,
            cos,
        });
    }
    write_kv_csv(&jres, outdir, &format!("{outname}-j.csv"));
}

fn env_pages() -> Vec<usize> {
    env::var("PAGES")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![16, 32, 64])
}
