// WHT-rotated 4-bit KV, measured on a real Inkling-2-Mini KV dump (CPU only).
//
// Port of Flint's WHT-K4V4 (src/kernels/inkling2_wht.cu):
//   * 128-point orthonormal Walsh-Hadamard (plain H, H^T = H, H^2 = I) along the
//     head dimension, one transform per (token, KV head) for both K and V.
//   * one BF16 absmax/7 scale per (token, KV head); symmetric nibbles -7..7.
//   * Q is rotated once per (query, head) with the same H; the attention output
//     is inverse-rotated once, so the score q.k and the PV sum are unchanged.
//   64 B codes + 2 B scale per head/Token = 4.125 bpw, versus q4_0's 4.5.
//
// The dump must hold the pre-quantisation K/V for a truthful baseline. The
// existing 128K dumps are q4_0; reading one of those makes the q4_0 baseline
// exactly on-grid (0 error), so pass --ref q4 only as a plumbing check.
//
// Usage:
//   attn-wht <dump-dir> <out-dir> [--ref f16|q4] [--layout std|interleaved]
//     std         = llama.cpp q4_0 dequant (low nibble -> j, high -> j+16)
//     interleaved = the layout used by attn-readsel/select2/kvrep/ports
//
// Output: <out-dir>/wht-<ref>.csv, one row per configuration, plus a summary
// on stderr. Every config reports its own bytes/key; no projection.
#![allow(non_snake_case, clippy::too_many_arguments)]

use std::env;
use std::fmt::Write as _;
use std::fs;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;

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
fn read_f16(path: &str) -> Vec<f32> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert!(b.len() % 2 == 0);
    b.chunks_exact(2).map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}
fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let round = 0x7fff + ((bits >> 16) & 1);
    f32::from_bits((bits.wrapping_add(round)) & 0xFFFF_0000)
}

// ---------------- math ----------------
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

/// H / sqrt(128), plain 128-point Hadamard, applied in place.
/// H is symmetric and orthogonal, so this function is its own inverse.
fn wht128(x: &mut [f32; 128], signs: Option<&[f32; 128]>) {
    if let Some(s) = signs {
        for i in 0..128 {
            x[i] *= s[i];
        }
    }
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
    let inv = 1.0 / (128.0f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
    if let Some(s) = signs {
        for i in 0..128 {
            x[i] *= s[i];
        }
    }
}

fn had_signs(seed: u64) -> [f32; 128] {
    let mut s = [0.0f32; 128];
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678);
    for v in s.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *v = if x & 1 == 0 { 1.0 } else { -1.0 };
    }
    s
}

// ---------------- quantisers ----------------
#[derive(Clone, Copy, PartialEq)]
enum Axis {
    Head,  // one scale per row of 128
    Blk32, // one scale per 32-dim block (q4_0-sized metadata)
}
#[derive(Clone, Copy, PartialEq)]
enum Grid {
    Q40,   // llama.cpp q4_0: 16 levels -8..7, fp16 scale = signed max / -8
    Sym(u32), // symmetric -m..m with m = 2^(bits-1)-1, bf16 scale = amax/m
}

/// Quantise one 128-vector in place (minimal output: the dequantised value).
fn quant128(x: &mut [f32; 128], axis: Axis, grid: Grid) {
    let src = *x;
    match axis {
        Axis::Head => {
            let mut amax = 0.0f32;
            let mut smax = 0.0f32;
            for &v in src.iter() {
                if v.abs() > amax {
                    amax = v.abs();
                    smax = v;
                }
            }
            match grid {
                Grid::Q40 => {
                    let d = half_round(smax / -8.0);
                    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
                    for i in 0..128 {
                        let q = (src[i] * inv).round().clamp(-8.0, 7.0);
                        x[i] = q * d;
                    }
                }
                Grid::Sym(m) => {
                    let sc = bf16(amax / m as f32);
                    let inv = if sc != 0.0 { 1.0 / sc } else { 0.0 };
                    for i in 0..128 {
                        let q = (src[i] * inv).round().clamp(-(m as f32), m as f32);
                        x[i] = q * sc;
                    }
                }
            }
        }
        Axis::Blk32 => {
            for b in 0..4 {
                let seg = &src[b * 32..b * 32 + 32];
                let mut amax = 0.0f32;
                let mut smax = 0.0f32;
                for &v in seg {
                    if v.abs() > amax {
                        amax = v.abs();
                        smax = v;
                    }
                }
                match grid {
                    Grid::Q40 => {
                        let d = half_round(smax / -8.0);
                        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
                        for i in 0..32 {
                            let q = (seg[i] * inv).round().clamp(-8.0, 7.0);
                            x[b * 32 + i] = q * d;
                        }
                    }
                    Grid::Sym(m) => {
                        let sc = bf16(amax / m as f32);
                        let inv = if sc != 0.0 { 1.0 / sc } else { 0.0 };
                        for i in 0..32 {
                            let q = (seg[i] * inv).round().clamp(-(m as f32), m as f32);
                            x[b * 32 + i] = q * sc;
                        }
                    }
                }
            }
        }
    }
}

fn half_round(x: f32) -> f32 {
    // f32 -> f16 -> f32, round to nearest even (the scale is stored fp16).
    let bits = x.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let mut exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let man = bits & 0x7F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return f32::from_bits((sign as u32) << 16);
        }
        let m = (man | 0x80_0000) >> (1 - exp);
        let h = m >> 13;
        let rem = m & 0x1FFF;
        let r = h + u32::from(rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0));
        return half_to_f32(((sign | r as u32) & 0xFFFF) as u16);
    }
    if exp >= 31 {
        let h = if man == 0 { 0x7C00 } else { 0x7E00 };
        return half_to_f32((sign | h) as u16);
    }
    let h = ((man + 0x1000) >> 13) as u32;
    let h = if h == 0x400 {
        exp += 1;
        0
    } else {
        h
    };
    if exp >= 31 {
        return half_to_f32((sign | 0x7C00) as u16);
    }
    half_to_f32((sign | ((exp as u32) << 10) | h) as u16)
}

// ---------------- dump ----------------
struct Dump {
    q: Vec<f32>,    // [t][head][128]
    bias: Vec<f32>, // [t][head][1025]
    idx: Vec<i32>,  // [t][nkv_t]
    valid: Vec<usize>,
    kf: Vec<f32>, // [kv][j][128]
    vf: Vec<f32>,
    nt: usize,
    nkv_t: usize,
    nmax: usize,
    scale: f32,
    il: i32,
}

fn deq_block(src: &[u8], out: &mut [f32], std_layout: bool) {
    let d = half_to_f32(u16::from_le_bytes([src[0], src[1]]));
    for j in 0..16 {
        let b = src[2 + j];
        let lo = d * (((b & 0xF) as i32) - 8) as f32;
        let hi = d * (((b >> 4) as i32) - 8) as f32;
        if std_layout {
            out[j] = lo;
            out[j + 16] = hi;
        } else {
            out[2 * j] = lo;
            out[2 * j + 1] = hi;
        }
    }
}

impl Dump {
    fn load(dir: &str, std_layout: bool) -> Dump {
        let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
        let mut il = -1i32;
        let mut scale = 0.0f32;
        let mut meta_nkv = 0usize;
        for tok in meta.split_whitespace() {
            if let Some(v) = tok.strip_prefix("il=") {
                il = v.parse().unwrap();
            }
            if let Some(v) = tok.strip_prefix("kq_scale=") {
                scale = v.parse().unwrap();
            }
            if let Some(v) = tok.strip_prefix("n_kv=") {
                meta_nkv = v.parse().unwrap();
            }
        }
        let pick = |name: &str| -> String {
            let a = format!("{dir}/{name}.bin");
            if std::path::Path::new(&a).exists() {
                a
            } else {
                format!("{dir}/l{il}_{name}.bin")
            }
        };
        let q = read_f32(&pick("q"));
        let bias = read_f32(&pick("bias"));
        let idx = read_i32(&pick("index"));
        let mask = read_f16(&pick("mask"));
        let kb = fs::read(pick("k")).unwrap();
        let vb = fs::read(pick("v")).unwrap();
        let nt = q.len() / (NH * 128);
        let nkv_t = idx.len() / nt;
        assert_eq!(q.len(), nt * NH * 128, "q size");
        assert_eq!(bias.len(), nt * NH * 1025, "bias size");
        assert_eq!(mask.len(), nt * nkv_t, "mask size");
        let per_key_q4 = 8 * 72; // [kv_head][72 B]
        let per_key_f16 = 8 * 256;
        let f16 = kb.len() == nkv_t * per_key_f16;
        assert!(
            f16 || kb.len() == nkv_t * per_key_q4,
            "k.bin neither q4_0 nor f16: {} bytes for {} keys",
            kb.len(),
            nkv_t
        );
        assert_eq!(vb.len(), kb.len(), "v size");
        if meta_nkv != 0 {
            assert_eq!(meta_nkv, nkv_t, "meta n_kv");
        }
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
                if f16 {
                    let src = &kb[(j * NKV + h) * 256..][..256];
                    for i in 0..128 {
                        dst[i] = half_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                    }
                } else {
                    let src = &kb[(j * NKV + h) * 72..][..72];
                    for b in 0..4 {
                        deq_block(&src[b * 18..], &mut dst[b * 32..], std_layout);
                    }
                }
                let dst = &mut vf[(h * nmax + j) * 128..][..128];
                if f16 {
                    let src = &vb[(j * NKV + h) * 256..][..256];
                    for i in 0..128 {
                        dst[i] = half_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                    }
                } else {
                    let src = &vb[(j * NKV + h) * 72..][..72];
                    for b in 0..4 {
                        deq_block(&src[b * 18..], &mut dst[b * 32..], std_layout);
                    }
                }
            }
        }
        eprintln!(
            "dump: il={il} nt={nt} n_kv={nkv_t} valid_max={nmax} scale={scale} kv={} pairs={}",
            if f16 { "f16" } else { "q4_0" },
            nt * NH
        );
        Dump { q, bias, idx, valid, kf, vf, nt, nkv_t, nmax, scale, il }
    }
}

// ---------------- dense pass ----------------
fn attention_pass(
    d: &Dump,
    kq: &[f32],
    vq: &[f32],
    qev: &[f32],
    vrot: bool,
    signs: Option<&[[f32; 128]; NKV]>,
) -> Vec<[f32; 128]> {
    let nt = d.nt;
    let mut out = vec![[0.0f32; 128]; nt * NH];
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(NKV);
    let heads_per = NKV.div_ceil(nthreads).max(1);
    let out_ptr = SendPtr(out.as_mut_ptr());
    std::thread::scope(|s| {
        for (ci, kv0) in (0..NKV).step_by(heads_per).enumerate() {
            let kv1 = (kv0 + heads_per).min(NKV);
            let d = d;
            let kq = kq;
            let vq = vq;
            let qev = qev;
            let op = out_ptr;
            s.spawn(move || {
                let _ = ci;
                let mut s0 = vec![0.0f32; d.nmax];
                let mut s1 = vec![0.0f32; d.nmax];
                let mut s2 = vec![0.0f32; d.nmax];
                let mut w0 = vec![0.0f32; d.nmax];
                let mut w1 = vec![0.0f32; d.nmax];
                let mut w2 = vec![0.0f32; d.nmax];
                for kv in kv0..kv1 {
                    let kb = &kq[kv * d.nmax * 128..][..d.nmax * 128];
                    let vb = &vq[kv * d.nmax * 128..][..d.nmax * 128];
                    for t in 0..nt {
                        let n = d.valid[t];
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
                        let idx = [
                            t * NH + h0,
                            t * NH + h0 + 1,
                            t * NH + h0 + 2,
                        ];
                        if vrot {
                            let mut outs = [o0, o1, o2];
                            for (o, &h) in outs.iter_mut().zip(idx.iter()) {
                                wht128(o, signs.map(|s| &s[kv]));
                                unsafe { op.write(h, *o); }
                            }
                        } else {
                            unsafe {
                                op.write(idx[0], o0);
                                op.write(idx[1], o1);
                                op.write(idx[2], o2);
                            }
                        }                    }
                }
            });
        }
    });
    out
}

#[repr(transparent)]
#[derive(Clone, Copy)]
struct SendPtr(*mut [f32; 128]);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    unsafe fn write(&self, i: usize, v: [f32; 128]) {
        *self.0.add(i) = v;
    }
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
#[inline]
fn acc3(v: &[f32], w0: f32, w1: f32, w2: f32, o0: &mut [f32; 128], o1: &mut [f32; 128], o2: &mut [f32; 128]) {
    for i in (0..128).step_by(8) {
        for u in 0..8 {
            let vv = v[i + u];
            o0[i + u] += w0 * vv;
            o1[i + u] += w1 * vv;
            o2[i + u] += w2 * vv;
        }
    }
}

fn stats(a: &[[f32; 128]], b: &[[f32; 128]]) -> (Vec<f64>, Vec<f64>) {
    let mut err = Vec::with_capacity(a.len());
    let mut cos = Vec::with_capacity(a.len());
    for (x, y) in a.iter().zip(b.iter()) {
        let (mut num, mut den, mut dot, mut na) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for d in 0..128 {
            let av = x[d] as f64;
            let bv = y[d] as f64;
            num += (av - bv).powi(2);
            den += bv * bv;
            dot += av * bv;
            na += av * av;
        }
        err.push((num / den.max(1e-300)).sqrt());
        cos.push(dot / (na.sqrt() * den.sqrt()).max(1e-300));
    }
    (err, cos)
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

// ---------------- configs ----------------
#[derive(Clone, Copy)]
struct Cfg {
    name: &'static str,
    kbits: u32,
    vbits: u32,
    krot: bool,
    vrot: bool,
    kaxis: Axis,
    vaxis: Axis,
    signed: bool,
    kq40: bool,
    vq40: bool,
}

fn bytes_per_key(c: &Cfg) -> (f64, f64) {
    fn one(bits: u32, axis: Axis, q40: bool) -> f64 {
        let codes = 128.0 * bits as f64 / 8.0;
        if q40 {
            match axis {
                Axis::Head => codes + 2.0,
                Axis::Blk32 => codes + 4.0 * 2.0,
            }
        } else {
            match axis {
                Axis::Head => codes + 2.0,
                Axis::Blk32 => codes + 4.0 * 2.0,
            }
        }
    }
    let k = one(c.kbits, c.kaxis, c.kq40);
    let v = one(c.vbits, c.vaxis, c.vq40);
    (k, v)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: attn-wht <dump-dir> <out-dir> [--ref f16|q4] [--layout std|interleaved]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let outdir = &args[2];
    let mut ref_kind = String::from("f16");
    let mut std_layout = true;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--ref" => {
                ref_kind = args[i + 1].clone();
                i += 2;
            }
            "--layout" => {
                std_layout = args[i + 1] == "std";
                i += 2;
            }
            _ => panic!("unknown arg {}", args[i]),
        }
    }
    fs::create_dir_all(outdir).ok();
    let d = Dump::load(dir, std_layout);

    let mut signs = [[0.0f32; 128]; NKV];
    for kv in 0..NKV {
        signs[kv] = had_signs(kv as u64 + 1);
    }

    // Two rotations: Flint's plain H, and QuaRot/Bonsai's D H D (per-head signs).
    // Each set must be used consistently by K, V, Q and the inverse epilogue.
    let rot_set = |src: &[f32], sgn: Option<&[[f32; 128]; NKV]>| {
        let mut out = vec![0.0f32; src.len()];
        let mut tmp = [0.0f32; 128];
        for kv in 0..NKV {
            for j in 0..d.nmax {
                tmp.copy_from_slice(&src[(kv * d.nmax + j) * 128..][..128]);
                wht128(&mut tmp, sgn.map(|s| &s[kv]));
                out[(kv * d.nmax + j) * 128..][..128].copy_from_slice(&tmp);
            }
        }
        out
    };
    let krot = rot_set(&d.kf, None);
    let vrot = rot_set(&d.vf, None);
    let krot_s = rot_set(&d.kf, Some(&signs));
    let vrot_s = rot_set(&d.vf, Some(&signs));
    let qrot_set = |sgn: Option<&[[f32; 128]; NKV]>| {
        let mut out = vec![0.0f32; d.q.len()];
        for t in 0..d.nt {
            for h in 0..NH {
                let kv = h / 3;
                let mut tmp = [0.0f32; 128];
                tmp.copy_from_slice(&d.q[(t * NH + h) * 128..][..128]);
                wht128(&mut tmp, sgn.map(|s| &s[kv]));
                out[(t * NH + h) * 128..][..128].copy_from_slice(&tmp);
            }
        }
        out
    };
    let qrot = qrot_set(None);
    let qrot_s = qrot_set(Some(&signs));

    eprintln!("reference pass ({} K/V) ...", ref_kind);
    let dense = attention_pass(&d, &d.kf, &d.vf, &d.q, false, None);
    eprintln!("reference done");

    let cfgs = [
        Cfg { name: "q4_0 direct", kbits: 4, vbits: 4, krot: false, vrot: false, kaxis: Axis::Blk32, vaxis: Axis::Blk32, signed: false, kq40: true, vq40: true },
        Cfg { name: "q4 WHT head (Flint K4V4)", kbits: 4, vbits: 4, krot: true, vrot: true, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: false, vq40: false },
        Cfg { name: "q4 WHT blk32 (same bytes as q4_0)", kbits: 4, vbits: 4, krot: true, vrot: true, kaxis: Axis::Blk32, vaxis: Axis::Blk32, signed: false, kq40: false, vq40: false },
        Cfg { name: "q4 direct head", kbits: 4, vbits: 4, krot: false, vrot: false, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: false, vq40: false },
        Cfg { name: "q4 WHT K only (V q4_0)", kbits: 4, vbits: 4, krot: true, vrot: false, kaxis: Axis::Head, vaxis: Axis::Blk32, signed: false, kq40: false, vq40: true },
        Cfg { name: "q4 WHT V only (K q4_0)", kbits: 4, vbits: 4, krot: false, vrot: true, kaxis: Axis::Blk32, vaxis: Axis::Head, signed: false, kq40: true, vq40: false },
        Cfg { name: "q4 WHT blk32 q4_0 grid", kbits: 4, vbits: 4, krot: true, vrot: true, kaxis: Axis::Blk32, vaxis: Axis::Blk32, signed: false, kq40: true, vq40: true },
        Cfg { name: "q4 WHT head q4_0 grid", kbits: 4, vbits: 4, krot: true, vrot: true, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: true, vq40: true },
        Cfg { name: "q4 WHT blk32 signed", kbits: 4, vbits: 4, krot: true, vrot: true, kaxis: Axis::Blk32, vaxis: Axis::Blk32, signed: true, kq40: false, vq40: false },
        Cfg { name: "q4 WHT head signed", kbits: 4, vbits: 4, krot: true, vrot: true, kaxis: Axis::Head, vaxis: Axis::Head, signed: true, kq40: false, vq40: false },
        Cfg { name: "q3 WHT blk32", kbits: 3, vbits: 3, krot: true, vrot: true, kaxis: Axis::Blk32, vaxis: Axis::Blk32, signed: false, kq40: false, vq40: false },
        Cfg { name: "K4 WHT blk32 + V3 WHT blk32", kbits: 4, vbits: 3, krot: true, vrot: true, kaxis: Axis::Blk32, vaxis: Axis::Blk32, signed: false, kq40: false, vq40: false },
        Cfg { name: "K4 WHT head + V3 WHT head", kbits: 4, vbits: 3, krot: true, vrot: true, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: false, vq40: false },
        Cfg { name: "q3 WHT head", kbits: 3, vbits: 3, krot: true, vrot: true, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: false, vq40: false },
        Cfg { name: "q3 direct head", kbits: 3, vbits: 3, krot: false, vrot: false, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: false, vq40: false },
        Cfg { name: "q2 WHT head", kbits: 2, vbits: 2, krot: true, vrot: true, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: false, vq40: false },
        Cfg { name: "q2 direct head", kbits: 2, vbits: 2, krot: false, vrot: false, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: false, vq40: false },
        Cfg { name: "K8 WHT + V4 WHT (Flint K8V4)", kbits: 8, vbits: 4, krot: true, vrot: true, kaxis: Axis::Head, vaxis: Axis::Head, signed: false, kq40: false, vq40: false },
    ];

    let mut csv = String::from(
        "config,k_bpw,v_bpw,total_bpw,mean_err,cos,p90,p99,worst,worst_t,worst_h\n",
    );
    let mut kib = vec![0.0f32; NKV * d.nmax * 128];
    let mut vib = vec![0.0f32; NKV * d.nmax * 128];
    for c in cfgs.iter() {
        let t0 = std::time::Instant::now();
        let ksrc: &[f32] = if c.krot { if c.signed { &krot_s } else { &krot } } else { &d.kf };
        let vsrc: &[f32] = if c.vrot { if c.signed { &vrot_s } else { &vrot } } else { &d.vf };
        for kv in 0..NKV {
            let kbb = &mut kib[kv * d.nmax * 128..][..d.nmax * 128];
            let vbb = &mut vib[kv * d.nmax * 128..][..d.nmax * 128];
            let ks = &ksrc[kv * d.nmax * 128..][..d.nmax * 128];
            let vs = &vsrc[kv * d.nmax * 128..][..d.nmax * 128];
            for j in 0..d.nmax {
                let mut tmp = [0.0f32; 128];
                tmp.copy_from_slice(&ks[j * 128..][..128]);
                match c.kbits {
                    4 if c.kq40 => quant128(&mut tmp, c.kaxis, Grid::Q40),
                    4 => quant128(&mut tmp, c.kaxis, Grid::Sym(7)),
                    3 => quant128(&mut tmp, c.kaxis, Grid::Sym(3)),
                    2 => quant128(&mut tmp, c.kaxis, Grid::Sym(1)),
                    8 => quant128(&mut tmp, c.kaxis, Grid::Sym(127)),
                    _ => panic!("bits"),
                }
                kbb[j * 128..][..128].copy_from_slice(&tmp);
                tmp.copy_from_slice(&vs[j * 128..][..128]);
                match c.vbits {
                    4 if c.vq40 => quant128(&mut tmp, c.vaxis, Grid::Q40),
                    4 => quant128(&mut tmp, c.vaxis, Grid::Sym(7)),
                    3 => quant128(&mut tmp, c.vaxis, Grid::Sym(3)),
                    2 => quant128(&mut tmp, c.vaxis, Grid::Sym(1)),
                    8 => quant128(&mut tmp, c.vaxis, Grid::Sym(127)),
                    _ => panic!("bits"),
                }
                vbb[j * 128..][..128].copy_from_slice(&tmp);
            }
        }
        // q4_0 needs the block quantiser over the whole row; the loop above did
        // it per 128-vector, which is exactly 4 blocks.
        let qev: &[f32] = if c.krot { if c.signed { &qrot_s } else { &qrot } } else { &d.q };
        let out = attention_pass(&d, &kib, &vib, qev, c.vrot, if c.signed { Some(&signs) } else { None });
        let (err, cos) = stats(&out, &dense);
        let mut wi = 0usize;
        for (i, e) in err.iter().enumerate() {
            if *e > err[wi] {
                wi = i;
            }
        }
        let (kb, vb) = bytes_per_key(c);
        writeln!(
            csv,
            "{},{:.3},{:.3},{:.3},{:.5},{:.7},{:.5},{:.5},{:.5},{},{}",
            c.name,
            kb,
            vb,
            kb + vb,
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
            "  {:<38} err {:6.3}%  cos {:.6}  K {:.3} B  V {:.3} B  [{:.0}s]",
            c.name,
            100.0 * mean(&err),
            mean(&cos),
            kb,
            vb,
            t0.elapsed().as_secs_f64()
        );
    }
    let path = format!("{outdir}/wht-{ref_kind}.csv");
    fs::write(&path, csv).unwrap();
    eprintln!("wrote {path}");
}
