// Novel KV representation tests on the real 128K attention dump.
//
// Hypothesis A (bias-first KV): rank keys for a GQA-shared set by
//   score = scale * q . K_sketch + bias
// where K_sketch is a 4/8/16/32/64-dim PCA sketch of K (and a 4-bit variant),
// bias is the exact learned relative-position table (zero per-key bytes; at 128K
// 99.2% of keys clamp to tap 1024), then read exact q4 K/V only for the selected
// keys. Reports captured mass and attention-output relerr for shared selection.
//
// Hypothesis B (low-rank KV): per KV head, centered PCA of K and V to rank r.
//   score = scale * q . (mu_k + U_k c_k) + bias, softmax, output
//   = mu_v + U_v (sum_j w_j c_v[j]).
// Tests separate ranks, a joint total rank (r/2 K + r/2 V), 8/4-bit per-key
// coefficient quantization, and random orthonormal projections.
//
// Diagnostics: K-only low rank with exact V (score error) and exact K with
// V-only low rank (value-subspace error). Per-head worst case, not just mean.
//
// Usage: attn-kvrep <dump-dir> [all|a|b|brand]
//
// The dense reference is exact attention over all valid keys using the q4 K/V
// dequantized exactly as the other attn-* tools do. All numbers are real dump.

use std::env;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const GQA: usize = 3;
const RMAX: usize = 64;
const BUDGETS: [usize; 5] = [256, 1024, 4096, 16384, 32768];

fn read_f32(path: &str) -> Vec<f32> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_i32(path: &str) -> Vec<i32> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_f16(path: &str) -> Vec<f32> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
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
fn dot_n(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}
fn quantize2(k: &[f32]) -> [f32; 128] {
    let mut amax = 0.0f32;
    for i in 0..128 {
        amax = amax.max(k[i].abs());
    }
    let step = if amax > 0.0 { amax / 1.5 } else { 1.0 };
    let mut out = [0.0f32; 128];
    for i in 0..128 {
        let q = ((k[i] / step + 1.5).round()).clamp(0.0, 3.0);
        out[i] = (q - 1.5) * step;
    }
    out
}

fn relerr(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    for d in 0..128 {
        num += ((a[d] - b[d]) as f64).powi(2);
        den += (b[d] as f64).powi(2);
        dot += (a[d] * b[d]) as f64;
        na += (a[d] as f64).powi(2);
    }
    ((num / den.max(1e-30)).sqrt(), dot / (na.sqrt() * den.sqrt()).max(1e-30))
}

fn dot_m(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

// ---------- PCA / random basis ----------

struct Basis {
    uk: Vec<f32>,   // [RMAX][128], row k
    uv: Vec<f32>,   // [RMAX][128]
    muk: Vec<f32>,  // 128
    muv: Vec<f32>,  // 128
}

fn jacobi_eigen(a: &mut [f64], n: usize) -> Vec<f64> {
    // a is n*n symmetric; returns eigenvectors as columns of a new n*n.
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..40 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-26 {
            break;
        }
        for p in 0..n - 1 {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = 0.5 * (aqq - app) / apq;
                let t = if theta >= 0.0 {
                    1.0 / (theta + (1.0 + theta * theta).sqrt())
                } else {
                    -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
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
    v
}

fn mean_and_cov(x: &[f32], nrows: usize, n: usize) -> (Vec<f32>, Vec<f64>) {
    let mut mu = vec![0.0f64; n];
    for j in 0..nrows {
        let row = &x[j * n..][..n];
        for d in 0..n {
            mu[d] += row[d] as f64;
        }
    }
    for d in 0..n {
        mu[d] /= nrows as f64;
    }
    let mut cov = vec![0.0f64; n * n];
    for j in 0..nrows {
        let row = &x[j * n..][..n];
        for p in 0..n {
            let xp = row[p] as f64 - mu[p];
            for q in p..n {
                cov[p * n + q] += xp * (row[q] as f64 - mu[q]);
            }
        }
    }
    let inv = 1.0 / nrows as f64;
    for p in 0..n {
        for q in p..n {
            let z = cov[p * n + q] * inv;
            cov[p * n + q] = z;
            cov[q * n + p] = z;
        }
    }
    (mu.iter().map(|&z| z as f32).collect(), cov)
}

fn build_basis(k: &[f32], v: &[f32], nmax: usize, random: bool, seed: u64) -> Basis {
    let n = 128;
    let (muk, mut ck) = mean_and_cov(k, nmax, n);
    let (muv, mut cv) = mean_and_cov(v, nmax, n);
    let (ek, ev) = if random {
        (random_ortho(n, RMAX, seed * 2 + 1), random_ortho(n, RMAX, seed * 2 + 2))
    } else {
        let vk = jacobi_eigen(&mut ck, n);
        let vv = jacobi_eigen(&mut cv, n);
        let mut ak: Vec<f64> = (0..n).map(|i| ck[i * n + i]).collect();
        let mut av: Vec<f64> = (0..n).map(|i| cv[i * n + i]).collect();
        let mut ok: Vec<usize> = (0..n).collect();
        let mut ov: Vec<usize> = (0..n).collect();
        ok.sort_by(|&i, &j| ak[j].partial_cmp(&ak[i]).unwrap());
        ov.sort_by(|&i, &j| av[j].partial_cmp(&av[i]).unwrap());
        let mut bk = vec![0.0f32; RMAX * n];
        let mut bv = vec![0.0f32; RMAX * n];
        for r in 0..RMAX {
            for d in 0..n {
                bk[r * n + d] = vk[d * n + ok[r]] as f32;
                bv[r * n + d] = vv[d * n + ov[r]] as f32;
            }
        }
        ak.clear();
        av.clear();
        (bk, bv)
    };
    Basis { uk: ek, uv: ev, muk, muv }
}

fn random_ortho(n: usize, r: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(12345);
    let mut next = || {
        state = state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    };
    let mut basis = vec![0.0f32; r * n];
    for k in 0..r {
        for d in 0..n {
            let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
            basis[k * n + d] = (u * 2.0 - 1.0) as f32;
        }
        // Modified Gram-Schmidt against earlier rows.
        for prev in 0..k {
            let mut dot = 0.0f64;
            for d in 0..n {
                dot += basis[prev * n + d] as f64 * basis[k * n + d] as f64;
            }
            for d in 0..n {
                basis[k * n + d] -= (dot as f32) * basis[prev * n + d];
            }
        }
        let mut nr = 0.0f64;
        for d in 0..n {
            nr += (basis[k * n + d] as f64).powi(2);
        }
        let inv = 1.0 / nr.sqrt().max(1e-30);
        for d in 0..n {
            basis[k * n + d] = (basis[k * n + d] as f64 * inv) as f32;
        }
    }
    basis
}

// Per-key coefficient quantization at RMAX, then truncated for smaller ranks.
// (Truncation reuses the RMAX scale; this is slightly conservative for rank<64.)
fn quantize_coeffs(src: &[f32], dst: &mut [f32], bits: u32) {
    let mut amax = 0.0f32;
    for i in 0..RMAX {
        amax = amax.max(src[i].abs());
    }
    let qmax = if bits == 8 { 127.0f32 } else { 7.0f32 };
    let step = if amax > 0.0 { amax / qmax } else { 1.0 };
    for i in 0..RMAX {
        let q = ((src[i] / step).round()).clamp(-qmax, qmax);
        dst[i] = q * step;
    }
}

// ---------- metrics ----------

#[derive(Clone, Copy, Default)]
struct AMetric {
    mass: f32,
    err: f32,
    err_sw: f32,
    cos: f32,
}

#[derive(Clone, Copy, Default)]
struct BMetric {
    err: f32,
    cos: f32,
}

#[derive(Clone, Copy, Default)]
struct HMetric {
    err_ex: f32,
    err_b: f32,
    mass_b: f32,
}

struct PairOut {
    t: usize,
    head: usize,
    a: Vec<AMetric>,
    b: Vec<BMetric>,
    h: Vec<HMetric>,
    dense: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
enum Method {
    Bias,
    Sketch { r: usize, bits: u8 },
    Exact,
    ExactPerHead,
    Q2,
}

const METHODS: [Method; 12] = [
    Method::Bias,
    Method::Sketch { r: 4, bits: 8 },
    Method::Sketch { r: 8, bits: 8 },
    Method::Sketch { r: 16, bits: 8 },
    Method::Sketch { r: 32, bits: 8 },
    Method::Sketch { r: 64, bits: 8 },
    Method::Sketch { r: 8, bits: 4 },
    Method::Sketch { r: 16, bits: 4 },
    Method::Sketch { r: 32, bits: 4 },
    Method::Exact,
    Method::ExactPerHead,
    Method::Q2,
];

const NMETH: usize = METHODS.len();
const NBUD: usize = BUDGETS.len();
const HBUD: [usize; 3] = [4096, 16384, 32768];
const HW: [usize; 4] = [0, 16, 32, 64];
const HV: [usize; 5] = [0, 8, 16, 32, 64];
const NHY: usize = 3 * 4 * 5;

#[derive(Clone, Copy)]
struct Combo {
    name: &'static str,
    rk: usize,
    rv: usize,
    bits: u8,
    kind: u8, // 0 sep, 1 joint, 2 diag_k (V exact), 3 diag_v (K exact)
}

const COMBOS: [Combo; 16] = [
    Combo { name: "pca_sep_r8_8b", rk: 8, rv: 8, bits: 8, kind: 0 },
    Combo { name: "pca_sep_r16_8b", rk: 16, rv: 16, bits: 8, kind: 0 },
    Combo { name: "pca_sep_r32_8b", rk: 32, rv: 32, bits: 8, kind: 0 },
    Combo { name: "pca_sep_r64_8b", rk: 64, rv: 64, bits: 8, kind: 0 },
    Combo { name: "pca_sep_r8_4b", rk: 8, rv: 8, bits: 4, kind: 0 },
    Combo { name: "pca_sep_r16_4b", rk: 16, rv: 16, bits: 4, kind: 0 },
    Combo { name: "pca_sep_r32_4b", rk: 32, rv: 32, bits: 4, kind: 0 },
    Combo { name: "pca_sep_r64_4b", rk: 64, rv: 64, bits: 4, kind: 0 },
    Combo { name: "pca_joint_r16_8b", rk: 8, rv: 8, bits: 8, kind: 1 },
    Combo { name: "pca_joint_r32_8b", rk: 16, rv: 16, bits: 8, kind: 1 },
    Combo { name: "pca_joint_r64_8b", rk: 32, rv: 32, bits: 8, kind: 1 },
    Combo { name: "pca_joint_r16_4b", rk: 8, rv: 8, bits: 4, kind: 1 },
    Combo { name: "pca_joint_r32_4b", rk: 16, rv: 16, bits: 4, kind: 1 },
    Combo { name: "pca_joint_r64_4b", rk: 32, rv: 32, bits: 4, kind: 1 },
    Combo { name: "diag_k32_v_exact", rk: 32, rv: 0, bits: 8, kind: 2 },
    Combo { name: "diag_v32_k_exact", rk: 0, rv: 32, bits: 8, kind: 3 },
];
const NCOMBO: usize = COMBOS.len();

fn combo_bytes(c: &Combo, nmax: usize) -> f64 {
    if c.kind == 2 {
        // diagnostic: K coefficients only, V still dense q4
        return (c.rk * c.bits as usize / 8) as f64 + 2.0 + 72.0;
    }
    if c.kind == 3 {
        // diagnostic: V coefficients only, K still dense q4
        return (c.rv * c.bits as usize / 8) as f64 + 2.0 + 72.0;
    }
    let coeff = if c.kind == 1 {
        (c.rk + c.rv) * c.bits as usize / 8
    } else {
        2 * c.rk * c.bits as usize / 8
    };
    let scales = 4.0;
    let basis = ((c.rk + c.rv) * 128 * 4) as f64 / nmax as f64;
    coeff as f64 + scales + basis
}

fn method_bytes(m: Method, n: usize, budget: usize) -> f64 {
    let sel = (budget.min(n) as f64) * 144.0 / n as f64; // exact q4 K + V for selected
    match m {
        Method::Bias => sel,
        Method::Sketch { r, bits } => r as f64 * bits as f64 / 8.0 + sel,
        Method::Exact => 72.0 + 72.0 * (budget.min(n) as f64) / n as f64,
        Method::ExactPerHead => 3.0 * 144.0 * (budget.min(n) as f64) / n as f64,
        Method::Q2 => 36.0 + sel,
    }
}
fn method_bytes_nok(m: Method, n: usize, budget: usize) -> f64 {
    let sel = (budget.min(n) as f64) * 72.0 / n as f64; // V only
    match m {
        Method::Bias => sel,
        Method::Sketch { r, bits } => r as f64 * bits as f64 / 8.0 + sel,
        Method::Q2 => 36.0 + sel,
        Method::Exact => 72.0,
        Method::ExactPerHead => 3.0 * 72.0 * (budget.min(n) as f64) / n as f64,
    }
}

// ---------- context ----------

struct Ctx {
    q: Vec<f32>,
    bias: Vec<f32>,
    idx: Vec<i32>,
    valid: Vec<usize>,
    nkv_t: usize,
    nmax: usize,
    scale: f32,
    kf: Vec<f32>,
    vf: Vec<f32>,
    q2k: Vec<f32>,
    bases: Vec<Basis>,
    ck: Vec<f32>,
    cv: Vec<f32>,
    ck8: Vec<f32>,
    cv8: Vec<f32>,
    ck4: Vec<f32>,
    cv4: Vec<f32>,
    nt: usize,
}

fn analyze_t(ctx: &Ctx, t: usize, do_a: bool, do_b: bool, do_h: bool, do_o: bool, delta: &[f32]) -> Vec<PairOut> {
    let mut out = Vec::with_capacity(NH);
    for kv in 0..NKV {
        out.extend(analyze_kv(ctx, t, kv, do_a, do_b, do_h, do_o, delta));
    }
    out
}

fn analyze_kv(ctx: &Ctx, t: usize, kv: usize, do_a: bool, do_b: bool, do_h: bool, do_o: bool, delta: &[f32]) -> Vec<PairOut> {
    let n = ctx.valid[t];
    let nmax = ctx.nmax;
    let scale = ctx.scale;
    let base_k = &ctx.kf[kv * nmax * 128..][..nmax * 128];
    let base_v = &ctx.vf[kv * nmax * 128..][..nmax * 128];
    let base_c8 = &ctx.ck8[kv * nmax * RMAX..][..nmax * RMAX];
    let base_c4 = &ctx.ck4[kv * nmax * RMAX..][..nmax * RMAX];
    let base_v8 = &ctx.cv8[kv * nmax * RMAX..][..nmax * RMAX];
    let base_v4 = &ctx.cv4[kv * nmax * RMAX..][..nmax * RMAX];
    let basis = &ctx.bases[kv];

    // Bias per head and key.
    let mut bv: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for j3 in 0..3 {
        let h = kv * 3 + j3;
        let bias_base = 1025 * (h + NH * t);
        for j in 0..n {
            bv[j3][j] = ctx.bias[(ctx.idx[j + t * ctx.nkv_t] as usize) + bias_base];
        }
    }

    // q vectors.
    let mut qh: [&[f32]; 3] = [&[], &[], &[]];
    for j3 in 0..3 {
        let h = kv * 3 + j3;
        qh[j3] = &ctx.q[h * NQ + t * NQ * NH..][..NQ];
    }

    // PCA query projections (constant score offset q.mu dropped: cancels in softmax).
    let mut qproj = vec![0.0f32; 3 * RMAX];
    for j3 in 0..3 {
        for k in 0..RMAX {
            qproj[j3 * RMAX + k] = dot_m(&basis.uk[k * 128..][..128], qh[j3]);
        }
    }

    // Exact scores + q2 scores (one K-row read for 3 heads).
    let mut s: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut q2s: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for j in 0..n {
        let krow = &base_k[j * 128..][..128];
        let q2row = &ctx.q2k[(kv * nmax + j) * 128..][..128];
        for j3 in 0..3 {
            let q = qh[j3];
            s[j3][j] = scale * dot_n(krow, q, 128) + bv[j3][j];
            q2s[j3][j] = scale * dot_n(q2row, q, 128) + bv[j3][j];
        }
    }

    // Dense weights, output, totals.
    let mut w: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut dense: [Vec<f32>; 3] = [vec![0.0; 128], vec![0.0; 128], vec![0.0; 128]];
    let mut tot = [0.0f64; 3];
    let mut m_exact = [0.0f32; 3];
    for j3 in 0..3 {
        let m = s[j3][..n].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        m_exact[j3] = m;
        let mut tt = 0.0f64;
        for j in 0..n {
            let e = ((s[j3][j] - m) as f64).exp();
            w[j3][j] = e as f32;
            tt += e;
        }
        tot[j3] = tt;
        let inv = 1.0 / tt as f32;
        let mut acc = [0.0f32; 128];
        for j in 0..n {
            let pj = w[j3][j];
            let vrow = &base_v[j * 128..][..128];
            for d in 0..128 {
                acc[d] += pj * vrow[d];
            }
        }
        for d in 0..128 {
            dense[j3][d] = acc[d] * inv;
        }
    }

    let mut pairs: Vec<PairOut> = Vec::with_capacity(3);
    let mut a_metrics: [Vec<AMetric>; 3] = [
        vec![AMetric::default(); NMETH * NBUD],
        vec![AMetric::default(); NMETH * NBUD],
        vec![AMetric::default(); NMETH * NBUD],
    ];
    let mut b_metrics: [Vec<BMetric>; 3] = [
        vec![BMetric::default(); NCOMBO],
        vec![BMetric::default(); NCOMBO],
        vec![BMetric::default(); NCOMBO],
    ];
    let mut h_metrics = vec![HMetric::default(); NHY];

    if do_h {
        let mut max_b = [f32::NEG_INFINITY; 3];
        for j3 in 0..3 {
            for j in 0..n {
                max_b[j3] = max_b[j3].max(bv[j3][j]);
            }
        }
        for (bi, &budget) in HBUD.iter().enumerate() {
            let f = budget.min(n);
            let mut mask = vec![0u8; n];
            let mut ord: Vec<u32> = (0..n as u32).collect();
            ord.select_nth_unstable_by(f - 1, |&a, &b| {
                let sa = s[0][a as usize].max(s[1][a as usize]).max(s[2][a as usize]);
                let sb = s[0][b as usize].max(s[1][b as usize]).max(s[2][b as usize]);
                sb.partial_cmp(&sa).unwrap()
            });
            for &j in &ord[..f] {
                mask[j as usize] = 1;
            }

            // One common shift for every tail-weight variant (softmax shift invariance).
            let mut m_common = m_exact;
            for j3 in 0..3 {
                m_common[j3] = m_common[j3].max(max_b[j3]);
            }
            for &rk in HW.iter() {
                if rk == 0 {
                    continue;
                }
                for j in 0..n {
                    let c = &base_c8[j * RMAX..][..rk];
                    for j3 in 0..3 {
                        let v = scale * dot_m(&qproj[j3 * RMAX..][..rk], c) + bv[j3][j];
                        m_common[j3] = m_common[j3].max(v);
                    }
                }
            }
            let mut scale_m = [0.0f32; 3];
            for j3 in 0..3 {
                scale_m[j3] = (m_exact[j3] - m_common[j3]).exp();
            }

            let mut sum_we = [0.0f64; 3];
            let mut sum_wb = [[0.0f64; 3]; HW.len()];
            let mut sum_v = [[0.0f32; 128]; 3];
            let mut acc_e = [[0.0f32; RMAX]; 3];
            let mut acc_b = [[[0.0f32; RMAX]; 3]; HW.len()];
            for j in 0..n {
                if mask[j] != 0 {
                    continue;
                }
                let vrow = &base_v[j * 128..][..128];
                let c = &base_v8[j * RMAX..][..RMAX];
                for j3 in 0..3 {
                    let we = w[j3][j] as f64 * scale_m[j3] as f64;
                    sum_we[j3] += we;
                    for d in 0..128 {
                        sum_v[j3][d] += we as f32 * vrow[d];
                    }
                    for k in 0..RMAX {
                        acc_e[j3][k] += we as f32 * c[k];
                    }
                }
                for (wi, &rk) in HW.iter().enumerate() {
                    for j3 in 0..3 {
                        let di = (bi * HW.len() + wi) * NH + (kv * 3 + j3);
                        let dv = if delta.is_empty() { 0.0f32 } else { delta[di] };
                        let wb = if rk == 0 {
                            ((bv[j3][j] - m_common[j3] - dv) as f64).exp()
                        } else {
                            let v = scale * dot_m(&qproj[j3 * RMAX..][..rk], &base_c8[j * RMAX..][..rk]) + bv[j3][j];
                            ((v - m_common[j3] - dv) as f64).exp()
                        };
                        sum_wb[wi][j3] += wb;
                        for k in 0..RMAX {
                            acc_b[wi][j3][k] += wb as f32 * c[k];
                        }
                    }
                }
            }

            for (wi, &rk) in HW.iter().enumerate() {
                let _ = rk;
                for (vi, &rv) in HV.iter().enumerate() {
                    for j3 in 0..3 {
                        let mut proj_e = [0.0f32; 128];
                        let mut proj_b = [0.0f32; 128];
                        for d in 0..128 {
                            proj_e[d] = basis.muv[d] * sum_we[j3] as f32;
                            proj_b[d] = basis.muv[d] * sum_wb[wi][j3] as f32;
                        }
                        for k in 0..rv {
                            let ce = acc_e[j3][k];
                            let cb = acc_b[wi][j3][k];
                            for d in 0..128 {
                                proj_e[d] += ce * basis.uv[k * 128 + d];
                                proj_b[d] += cb * basis.uv[k * 128 + d];
                            }
                        }
                        let inv = 1.0 / tot[j3];
                        let mut o = [0.0f32; 128];
                        for d in 0..128 {
                            o[d] = dense[j3][d] - ((sum_v[j3][d] - proj_e[d]) as f64 * inv) as f32;
                        }
                        let (err_ex, _) = relerr(&o, &dense[j3]);

                        let num_scale = (tot[j3] * scale_m[j3] as f64) as f32;
                        let den = (tot[j3] * scale_m[j3] as f64 - sum_we[j3] + sum_wb[wi][j3]) as f32;
                        let invb = 1.0 / den.max(1e-30);
                        let mut o2 = [0.0f32; 128];
                        for d in 0..128 {
                            o2[d] = (dense[j3][d] * num_scale - sum_v[j3][d] + proj_b[d]) * invb;
                        }
                        let (err_b, _) = relerr(&o2, &dense[j3]);
                        h_metrics[((bi * HW.len() + wi) * HV.len()) + vi] = HMetric {
                            err_ex: err_ex as f32,
                            err_b: err_b as f32,
                            mass_b: (den / num_scale.max(1e-30)) as f32,
                        };
                    }
                }
            }
        }
    }

    if do_a {
        let mut hs: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let mut set: Vec<f32> = vec![0.0; n];
        let mut idxs: Vec<u32> = vec![0; n];
        let maxb = 32768.min(n);
        for (mi, method) in METHODS.iter().enumerate() {
            if let Method::ExactPerHead = *method {
                for (bi, &budget) in BUDGETS.iter().enumerate() {
                    let f = budget.min(n);
                    for j3 in 0..3 {
                        let mut ord: Vec<u32> = (0..n as u32).collect();
                        ord.select_nth_unstable_by(f - 1, |&a, &b| {
                            s[j3][b as usize].partial_cmp(&s[j3][a as usize]).unwrap()
                        });
                        ord.truncate(f);
                        let mut sw = 0.0f64;
                        let mut acc = [0.0f32; 128];
                        for &jj in &ord {
                            let j = jj as usize;
                            sw += w[j3][j] as f64;
                            let vrow = &base_v[j * 128..][..128];
                            for d in 0..128 {
                                acc[d] += w[j3][j] * vrow[d];
                            }
                        }
                        let inv = 1.0 / sw.max(1e-30) as f32;
                        let mut o = [0.0f32; 128];
                        for d in 0..128 {
                            o[d] = acc[d] * inv;
                        }
                        let (err, cos) = relerr(&o, &dense[j3]);
                        a_metrics[j3][mi * NBUD + bi] = AMetric {
                            mass: (sw / tot[j3]) as f32,
                            err: err as f32,
                            err_sw: err as f32,
                            cos: cos as f32,
                        };
                    }
                }
                continue;
            }
            match *method {
                Method::Bias => {
                    for j3 in 0..3 {
                        hs[j3][..n].copy_from_slice(&bv[j3][..n]);
                    }
                }
                Method::Exact => {
                    for j3 in 0..3 {
                        hs[j3][..n].copy_from_slice(&s[j3][..n]);
                    }
                }
                Method::Q2 => {
                    for j3 in 0..3 {
                        hs[j3][..n].copy_from_slice(&q2s[j3][..n]);
                    }
                }
                Method::Sketch { r, bits } => {
                    let cbase = if bits == 8 { base_c8 } else { base_c4 };
                    for j in 0..n {
                        let c = &cbase[j * RMAX..][..r];
                        for j3 in 0..3 {
                            let qp = &qproj[j3 * RMAX..][..r];
                            hs[j3][j] = scale * dot_m(qp, c) + bv[j3][j];
                        }
                    }
                }
                Method::ExactPerHead => unreachable!(),
            }
            for j in 0..n {
                set[j] = hs[0][j].max(hs[1][j]).max(hs[2][j]);
            }
            for j in 0..n {
                idxs[j] = j as u32;
            }
            idxs[..n].select_nth_unstable_by(maxb - 1, |&a, &b| {
                set[b as usize].partial_cmp(&set[a as usize]).unwrap()
            });
            idxs[..maxb].sort_unstable_by(|&a, &b| {
                set[b as usize].partial_cmp(&set[a as usize]).unwrap()
            });

            // Evaluate nested prefixes in one pass.
            let mut sumw = [0.0f64; 3];
            let mut sumw2 = [0.0f64; 3];
            let mut acc = [[0.0f32; 128]; 3];
            let mut acc2 = [[0.0f32; 128]; 3];
            let mut bi = 0usize;
            for pos in 0..maxb {
                let j = idxs[pos] as usize;
                let vrow = &base_v[j * 128..][..128];
                for j3 in 0..3 {
                    let pj = w[j3][j] as f64;
                    sumw[j3] += pj;
                    let e2 = ((hs[j3][j] - hs[j3][idxs[0] as usize]) as f64).exp();
                    sumw2[j3] += e2;
                    for d in 0..128 {
                        acc[j3][d] += w[j3][j] * vrow[d];
                        acc2[j3][d] += e2 as f32 * vrow[d];
                    }
                }
                while bi < NBUD && pos + 1 == BUDGETS[bi].min(n) {
                    let f = BUDGETS[bi].min(n);
                    for j3 in 0..3 {
                        let mass = (sumw[j3] / tot[j3]) as f32;
                        let inv = 1.0 / sumw[j3].max(1e-30) as f32;
                        let mut o = [0.0f32; 128];
                        for d in 0..128 {
                            o[d] = acc[j3][d] * inv;
                        }
                        let (err, cos) = relerr(&o, &dense[j3]);
                        let inv2 = 1.0 / sumw2[j3].max(1e-30) as f32;
                        let mut o2 = [0.0f32; 128];
                        for d in 0..128 {
                            o2[d] = acc2[j3][d] * inv2;
                        }
                        let (err2, _) = relerr(&o2, &dense[j3]);
                        a_metrics[j3][mi * NBUD + bi] = AMetric {
                            mass,
                            err: err as f32,
                            err_sw: err2 as f32,
                            cos: cos as f32,
                        };
                    }
                    bi += 1;
                }
                if bi >= NBUD {
                    break;
                }
            }
            // If n < a budget, the whole set is selected: fill remaining.
            while bi < NBUD {
                let f = BUDGETS[bi].min(n);
                if f > maxb {
                    for j3 in 0..3 {
                        let inv = 1.0 / sumw[j3].max(1e-30) as f32;
                        let mut o = [0.0f32; 128];
                        for d in 0..128 {
                            o[d] = acc[j3][d] * inv;
                        }
                        let (err, cos) = relerr(&o, &dense[j3]);
                        a_metrics[j3][mi * NBUD + bi] = AMetric {
                            mass: (sumw[j3] / tot[j3]) as f32,
                            err: err as f32,
                            err_sw: err as f32,
                            cos: cos as f32,
                        };
                    }
                }
                bi += 1;
            }
        }
    }

    if do_b {
        // Score/weight scratch reused per combo.
        let mut sr: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        let mut wr: [Vec<f32>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for (ci, combo) in COMBOS.iter().enumerate() {
            if combo.kind == 3 {
                // V-only low rank: exact weights, project the dense output.
                let rv = combo.rv;
                for j3 in 0..3 {
                    let mut dev = [0.0f32; 128];
                    for d in 0..128 {
                        dev[d] = dense[j3][d] - basis.muv[d];
                    }
                    let mut coef = [0.0f32; RMAX];
                    for k in 0..rv {
                        coef[k] = dot_m(&basis.uv[k * 128..][..128], &dev);
                    }
                    let mut o = [0.0f32; 128];
                    for d in 0..128 {
                        o[d] = basis.muv[d];
                    }
                    for k in 0..rv {
                        let c = coef[k];
                        for d in 0..128 {
                            o[d] += c * basis.uv[k * 128 + d];
                        }
                    }
                    let (err, cos) = relerr(&o, &dense[j3]);
                    b_metrics[j3][ci] = BMetric { err: err as f32, cos: cos as f32 };
                }
                continue;
            }

            let rk = combo.rk;
            let rv = combo.rv;
            let cbase = if combo.bits == 8 { base_c8 } else { base_c4 };
            for j in 0..n {
                let c = &cbase[j * RMAX..][..rk];
                for j3 in 0..3 {
                    let qp = &qproj[j3 * RMAX..][..rk];
                    sr[j3][j] = scale * dot_m(qp, c) + bv[j3][j];
                }
            }
            for j3 in 0..3 {
                let m = sr[j3][..n].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut tt = 0.0f64;
                for j in 0..n {
                    let e = ((sr[j3][j] - m) as f64).exp();
                    wr[j3][j] = e as f32;
                    tt += e;
                }
                tot[j3] = tt;
            }

            if combo.kind == 2 {
                // K-only low rank, exact V for the output.
                for j3 in 0..3 {
                    let inv = 1.0 / tot[j3].max(1e-30) as f32;
                    let mut acc = [0.0f32; 128];
                    for j in 0..n {
                        let pj = wr[j3][j];
                        let vrow = &base_v[j * 128..][..128];
                        for d in 0..128 {
                            acc[d] += pj * vrow[d];
                        }
                    }
                    for d in 0..128 {
                        acc[d] *= inv;
                    }
                    let (err, cos) = relerr(&acc, &dense[j3]);
                    b_metrics[j3][ci] = BMetric { err: err as f32, cos: cos as f32 };
                }
                continue;
            }

            let vbase = if combo.bits == 8 { base_v8 } else { base_v4 };
            for j3 in 0..3 {
                let inv = 1.0 / tot[j3].max(1e-30) as f32;
                let mut acc = [0.0f32; RMAX];
                for j in 0..n {
                    let pj = wr[j3][j] * inv;
                    let c = &vbase[j * RMAX..][..rv];
                    for k in 0..rv {
                        acc[k] += pj * c[k];
                    }
                }
                let mut o = [0.0f32; 128];
                for d in 0..128 {
                    o[d] = basis.muv[d];
                }
                for k in 0..rv {
                    let c = acc[k];
                    for d in 0..128 {
                        o[d] += c * basis.uv[k * 128 + d];
                    }
                }
                let (err, cos) = relerr(&o, &dense[j3]);
                b_metrics[j3][ci] = BMetric { err: err as f32, cos: cos as f32 };
            }
        }
    }

    for j3 in 0..3 {
        let mut hm = Vec::with_capacity(NHY);
        for q in 0..NHY {
            hm.push(h_metrics[q]);
        }
        pairs.push(PairOut {
            t,
            head: kv * 3 + j3,
            a: a_metrics[j3].clone(),
            b: b_metrics[j3].clone(),
            h: hm,
            dense: dense[j3].clone(),
        });
    }
    pairs
}

fn stat(vals: &[f32]) -> (f64, f64, f64, f64, f64, usize) {
    let mut v: Vec<f32> = vals.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
    let q = |p: f64| v[((n as f64 - 1.0) * p) as usize] as f64;
    (mean, q(0.5), q(0.9), q(0.99), v[n - 1] as f64, 0)
}

fn run_pass(
    ctx: &Ctx,
    do_a: bool,
    do_b: bool,
    do_h: bool,
    do_o: bool,
    delta: &[f32],
    nthreads: usize,
) -> Vec<PairOut> {
    let results: Mutex<Vec<PairOut>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..nthreads {
            let results = &results;
            let next = &next;
            s.spawn(move || loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= ctx.nt {
                    break;
                }
                let local = analyze_t(ctx, t, do_a, do_b, do_h, do_o, delta);
                results.lock().unwrap().extend(local);
            });
        }
    });
    let mut all = results.into_inner().unwrap();
    all.sort_by_key(|p| (p.t, p.head));
    all
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-kvrep <dump-dir> [all|a|b|h|hc|o|brand]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let mode = args.get(2).map(|s| s.as_str()).unwrap_or("all");
    let do_a = mode == "all" || mode == "a";
    let do_b = mode == "all" || mode == "b" || mode == "brand";
    let do_h = mode == "all" || mode == "h" || mode == "hc";
    let do_o = mode == "o";
    let random = mode == "brand";

    let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
    let mut scale = 0.0f32;
    for line in meta.lines() {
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
    eprintln!(
        "nt={nt} nkv_t={nkv_t} valid={nmax} mode={mode} scale={scale} free_start_elapsed={:?}",
        t0.elapsed()
    );

    // Dequantize K/V and build the q2 search copy (A needs it).
    let mut kf = vec![0.0f32; NKV * nmax * 128];
    let mut vf = vec![0.0f32; NKV * nmax * 128];
    let mut q2k = vec![0.0f32; NKV * nmax * 128];
    let chunk = nmax * 128;
    let kb_ref: &[u8] = &kb;
    let vb_ref: &[u8] = &vb;
    std::thread::scope(|s| {
        for (kv, ((kc, vc), qc)) in kf
            .chunks_mut(chunk)
            .zip(vf.chunks_mut(chunk))
            .zip(q2k.chunks_mut(chunk))
            .enumerate()
        {
            s.spawn(move || {
                for j in 0..nmax {
                    let src = &kb_ref[(j * NKV + kv) * 72..][..72];
                    let dst = &mut kc[j * 128..][..128];
                    for b in 0..4 {
                        deq_block(&src[b * 18..], &mut dst[b * 32..]);
                    }
                    let src = &vb_ref[(j * NKV + kv) * 72..][..72];
                    let dst = &mut vc[j * 128..][..128];
                    for b in 0..4 {
                        deq_block(&src[b * 18..], &mut dst[b * 32..]);
                    }
                    let q2 = quantize2(&kc[j * 128..][..128]);
                    qc[j * 128..][..128].copy_from_slice(&q2);
                }
            });
        }
    });
    eprintln!("dequantized + q2 in {:?}", t0.elapsed());

    // Per-KV-head bases (PCA or random).
    let bases_m: Mutex<Vec<(usize, Basis)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for kv in 0..NKV {
            let bm = &bases_m;
            let kk = &kf[kv * chunk..][..chunk];
            let vv = &vf[kv * chunk..][..chunk];
            s.spawn(move || {
                let b = build_basis(kk, vv, nmax, random, kv as u64 + 1);
                bm.lock().unwrap().push((kv, b));
            });
        }
    });
    let mut bases = bases_m.into_inner().unwrap();
    bases.sort_by_key(|x| x.0);
    let bases: Vec<Basis> = bases.into_iter().map(|x| x.1).collect();
    eprintln!("bases in {:?}", t0.elapsed());

    // Coefficients.
    let csz = nmax * RMAX;
    let mut ck = vec![0.0f32; NKV * csz];
    let mut cv = vec![0.0f32; NKV * csz];
    let mut ck8 = vec![0.0f32; NKV * csz];
    let mut cv8 = vec![0.0f32; NKV * csz];
    let mut ck4 = vec![0.0f32; NKV * csz];
    let mut cv4 = vec![0.0f32; NKV * csz];
    std::thread::scope(|s| {
        for (kv, (((((ckc, ckc8), ckc4), cvc), cvc8), cvc4)) in ck
            .chunks_mut(csz)
            .zip(ck8.chunks_mut(csz))
            .zip(ck4.chunks_mut(csz))
            .zip(cv.chunks_mut(csz))
            .zip(cv8.chunks_mut(csz))
            .zip(cv4.chunks_mut(csz))
            .enumerate()
        {
            let b = &bases[kv];
            let kk = &kf[kv * chunk..][..chunk];
            let vv = &vf[kv * chunk..][..chunk];
            s.spawn(move || {
                for j in 0..nmax {
                    let krow = &kk[j * 128..][..128];
                    let vrow = &vv[j * 128..][..128];
                    for r in 0..RMAX {
                        let mut sk = 0.0f32;
                        let mut sv = 0.0f32;
                        for d in 0..128 {
                            sk += b.uk[r * 128 + d] * (krow[d] - b.muk[d]);
                            sv += b.uv[r * 128 + d] * (vrow[d] - b.muv[d]);
                        }
                        ckc[j * RMAX + r] = sk;
                        cvc[j * RMAX + r] = sv;
                    }
                    quantize_coeffs(&ckc[j * RMAX..][..RMAX], &mut ckc8[j * RMAX..][..RMAX], 8);
                    quantize_coeffs(&ckc[j * RMAX..][..RMAX], &mut ckc4[j * RMAX..][..RMAX], 4);
                    quantize_coeffs(&cvc[j * RMAX..][..RMAX], &mut cvc8[j * RMAX..][..RMAX], 8);
                    quantize_coeffs(&cvc[j * RMAX..][..RMAX], &mut cvc4[j * RMAX..][..RMAX], 4);
                }
            });
        }
    });
    eprintln!("coefficients in {:?}", t0.elapsed());

    // Direct PCA reconstruction check (kv head 0) so a bad basis cannot hide
    // behind the attention metrics.
    for &r in &[8usize, 16, 32, 64] {
        let mut nk = 0.0f64;
        let mut dk = 0.0f64;
        let mut nv = 0.0f64;
        let mut dv = 0.0f64;
        for j in 0..nmax {
            let krow = &kf[j * 128..][..128];
            let vrow = &vf[j * 128..][..128];
            let mut rk = [0.0f32; 128];
            let mut rv = [0.0f32; 128];
            for d in 0..128 {
                rk[d] = bases[0].muk[d];
                rv[d] = bases[0].muv[d];
            }
            for kk in 0..r {
                let c = ck[j * RMAX + kk];
                let c2 = cv[j * RMAX + kk];
                for d in 0..128 {
                    rk[d] += c * bases[0].uk[kk * 128 + d];
                    rv[d] += c2 * bases[0].uv[kk * 128 + d];
                }
            }
            for d in 0..128 {
                nk += ((rk[d] - krow[d]) as f64).powi(2);
                dk += (krow[d] as f64).powi(2);
                nv += ((rv[d] - vrow[d]) as f64).powi(2);
                dv += (vrow[d] as f64).powi(2);
            }
        }
        println!(
            "# pca_recon kv=0 rank={} K_resid={:.4} V_resid={:.4}",
            r,
            (nk / dk).sqrt(),
            (nv / dv).sqrt()
        );
    }

    let ctx = Ctx {
        q,
        bias,
        idx,
        valid,
        nkv_t,
        nmax,
        scale,
        kf,
        vf,
        q2k,
        bases,
        ck,
        cv,
        ck8,
        cv8,
        ck4,
        cv4,
        nt,
    };

    let nthreads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(6);
    let mut all = run_pass(&ctx, do_a, do_b, do_h, do_o, &[], nthreads);
    if mode == "hc" {
        // Per-head, per-(budget,K-rank) tail log-normalizer fitted on even t only.
        let mut delta = vec![0.0f32; NHY * NH];
        let mut sum = vec![0.0f64; NHY * NH];
        let mut cnt = vec![0usize; NHY * NH];
        for p in &all {
            if p.t % 2 != 0 {
                continue;
            }
            for bi in 0..HBUD.len() {
                for wi in 0..HW.len() {
                    let idx = (bi * HW.len() + wi) * HV.len();
                    let m = p.h[idx].mass_b as f64;
                    if m > 1e-6 && m.is_finite() {
                        let di = (bi * HW.len() + wi) * NH + p.head;
                        sum[di] += m.ln();
                        cnt[di] += 1;
                    }
                }
            }
        }
        for i in 0..delta.len() {
            if cnt[i] > 0 {
                delta[i] = (sum[i] / cnt[i] as f64).clamp(-2.0, 2.0) as f32;
            }
        }
        eprintln!("hc: fitted {} tail normalizers on even t; rerunning", delta.len());
        all = run_pass(&ctx, do_a, do_b, do_h, do_o, &delta, nthreads);
    }
    eprintln!("analysis done in {:?}; pairs={}", t0.elapsed(), all.len());

    // ---------- report ----------
    let tag = if random { "random" } else { "pca" };
    println!("# novel KV representation, real 128K dump dir={dir} mode={mode} basis={tag}");
    println!(
        "# nt={} nmax={} scale={} pairs={} threads={}",
        all.len() / NH,
        ctx.nmax,
        ctx.scale,
        all.len(),
        nthreads
    );
    println!("# bias: 1025-tap learned relative position; at 128K 128001/129025 keys clamp to tap 1024 (t=0)");
    println!("# bytes/key baseline = q4 K + q4 V = 144 B; gate is <=2% pair relerr at <=72 B/key");

    if do_a {
        println!("# ---- Hypothesis A: shared key selection per KV head (byte-feasible), exact q4 K/V for selected ----");
        println!("# method budget frac bytes bytes_nok mean_mass mean_err p90_err p99_err max_err worst_t worst_h mean_err_sw max_err_sw");
        for (mi, method) in METHODS.iter().enumerate() {
            for (bi, &budget) in BUDGETS.iter().enumerate() {
                let mut errs = Vec::new();
                let mut errs_sw = Vec::new();
                let mut masses = Vec::new();
                let mut worst = (0usize, 0usize, -1.0f32);
                let mut worst_sw = (0usize, 0usize, -1.0f32);
                for p in &all {
                    let m = p.a[mi * NBUD + bi];
                    errs.push(m.err);
                    errs_sw.push(m.err_sw);
                    masses.push(m.mass);
                    if m.err > worst.2 {
                        worst = (p.t, p.head, m.err);
                    }
                    if m.err_sw > worst_sw.2 {
                        worst_sw = (p.t, p.head, m.err_sw);
                    }
                }
                let (mean, med, p90, p99, max, _) = stat(&errs);
                let (_, _, _, _, max_sw, _) = stat(&errs_sw);
                let mean_mass = masses.iter().map(|&x| x as f64).sum::<f64>() / masses.len() as f64;
                let f = budget.min(ctx.nmax);
                println!(
                    "{} {} {:.5} {:.2} {:.2} {:.4} {:.5} {:.5} {:.5} {:.5} {} {} {:.5} {:.5}",
                    format!("{:?}", method).replace(' ', ""),
                    budget,
                    f as f64 / ctx.nmax as f64,
                    method_bytes(*method, ctx.nmax, budget),
                    method_bytes_nok(*method, ctx.nmax, budget),
                    mean_mass,
                    mean,
                    p90,
                    p99,
                    max,
                    worst.0,
                    worst.1,
                    errs_sw.iter().map(|&x| x as f64).sum::<f64>() / errs_sw.len() as f64,
                    max_sw
                );
                let _ = (med, worst_sw);
            }
        }
        println!("# note: *_err_sw uses bias/sketch/q2 logits as attention weights (no exact K read); bytes_nok reflects that.");
    }

    if do_b {
        println!("# ---- Hypothesis B: low-rank K/V per KV head, shared by 3 query heads ----");
        println!("# combo rank_k rank_v bits bytes/key mean_err p50_err p90_err p99_err max_err worst_t worst_h mean_cos");
        for (ci, combo) in COMBOS.iter().enumerate() {
            let mut errs = Vec::new();
            let mut coss = Vec::new();
            let mut worst = (0usize, 0usize, -1.0f32);
            for p in &all {
                let m = p.b[ci];
                errs.push(m.err);
                coss.push(m.cos);
                if m.err > worst.2 {
                    worst = (p.t, p.head, m.err);
                }
            }
            let (mean, med, p90, p99, max, _) = stat(&errs);
            let mean_cos = coss.iter().map(|&x| x as f64).sum::<f64>() / coss.len() as f64;
            println!(
                "{} {} {} {} {:.2} {:.5} {:.5} {:.5} {:.5} {:.5} {} {} {:.6}",
                combo.name,
                combo.rk,
                combo.rv,
                combo.bits,
                combo_bytes(combo, ctx.nmax),
                mean,
                med,
                p90,
                p99,
                max,
                worst.0,
                worst.1,
                mean_cos
            );
        }
        println!("# diag_k32: K rank 32 for scores, full V; diag_v32: exact K scores, V rank 32.");
        println!("# joint combos have total rank rk+rv = the label number; sep combos store 2*r coefficients.");
    }

    if do_h {
        println!("# ---- Hybrid attention-output codec: exact q4 K/V for a shared top-B set, ----");
        println!("# ---- rank-rk K sketch for the tail weights and rank-rv V for the tail ----");
        println!("# budget frac bytes_oracle rk rv half err_b_mean p90 p99 max worst_t worst_h mass_b err_ex_mean err_ex_max");
        let halves: &[i32] = if mode == "hc" { &[0, 1] } else { &[-1] };
        for &half in halves {
            for (bi, &budget) in HBUD.iter().enumerate() {
                let f = budget.min(ctx.nmax);
                for (wi, &rk) in HW.iter().enumerate() {
                    for (vi, &rv) in HV.iter().enumerate() {
                        let idx = (bi * HW.len() + wi) * HV.len() + vi;
                        let mut eb = Vec::new();
                        let mut ee = Vec::new();
                        let mut mb = Vec::new();
                        let mut worst_b = (0usize, 0usize, -1.0f32);
                        let mut worst_e = (0usize, 0usize, -1.0f32);
                        for p in &all {
                            if half >= 0 && (p.t % 2) as i32 != half {
                                continue;
                            }
                            let m = p.h[idx];
                            eb.push(m.err_b);
                            ee.push(m.err_ex);
                            mb.push(m.mass_b);
                            if m.err_b > worst_b.2 {
                                worst_b = (p.t, p.head, m.err_b);
                            }
                            if m.err_ex > worst_e.2 {
                                worst_e = (p.t, p.head, m.err_ex);
                            }
                        }
                        let (mean_b, _, p90, p99, max_b, _) = stat(&eb);
                        let (mean_e, _, _, _, max_e, _) = stat(&ee);
                        let mean_mass = mb.iter().map(|&x| x as f64).sum::<f64>() / mb.len() as f64;
                        let bytes = 144.0 * f as f64 / ctx.nmax as f64
                            + (rk * 8 / 8) as f64
                            + (rv * 8 / 8) as f64;
                        let htag = if half < 0 { "all" } else if half == 0 { "fit" } else { "held" };
                        println!(
                            "{} {:.5} {:.2} {} {} {} {:.5} {:.5} {:.5} {:.5} {} {} {:.4} {:.5} {:.5}",
                            budget,
                            f as f64 / ctx.nmax as f64,
                            bytes,
                            rk,
                            rv,
                            htag,
                            mean_b,
                            p90,
                            p99,
                            max_b,
                            worst_b.0,
                            worst_b.1,
                            mean_mass,
                            mean_e,
                            max_e
                        );
                    }
                }
            }
        }
        println!("# bytes_oracle = f*144 + rk (8-bit K sketch) + rv (8-bit V coeffs), free/oracle top-set selection.");
        println!("# err_ex is the V-tail compressibility ceiling with exact tail weights; err_b is the K-sketch tail decode.");
        println!("# hc: fit = even t used for the per-head log-normalizer; held = odd t.");
    }

    if do_o {
        println!("# ---- Output-aware V basis: PCA of the dense attention output, fit on even t, held out odd t ----");
        println!("# group rank bytes_v mean p90 p99 max worst_t worst_h");
        for &(label, ngroups, use_kv) in &[("kv", 8usize, true), ("head", 24usize, false)] {
            let mut rows: Vec<Vec<f32>> = vec![Vec::new(); ngroups];
            for p in &all {
                if p.t % 2 == 0 {
                    let g = if use_kv { p.head / 3 } else { p.head };
                    rows[g].extend_from_slice(&p.dense);
                }
            }
            for &rank in &[8usize, 16, 32, 64] {
                if !use_kv && rank > 32 {
                    continue;
                }
                let mut errs = Vec::new();
                let mut worst = (0usize, 0usize, -1.0f32);
                for g in 0..ngroups {
                    let nrows = rows[g].len() / 128;
                    if nrows < 2 {
                        continue;
                    }
                    let (mu, mut cov) = mean_and_cov(&rows[g], nrows, 128);
                    let vecs = jacobi_eigen(&mut cov, 128);
                    let vecs32: Vec<f32> = vecs.iter().map(|&x| x as f32).collect();
                    let vals: Vec<f64> = (0..128).map(|i| cov[i * 128 + i]).collect();
                    let mut order: Vec<usize> = (0..128).collect();
                    order.sort_by(|&i, &j| vals[j].partial_cmp(&vals[i]).unwrap());
                    for p in &all {
                        if p.t % 2 == 0 {
                            continue;
                        }
                        let pg = if use_kv { p.head / 3 } else { p.head };
                        if pg != g {
                            continue;
                        }
                        let mut rec = mu.clone();
                        for k in 0..rank {
                            let col = order[k];
                            let mut c = 0.0f32;
                            for d in 0..128 {
                                c += vecs32[d * 128 + col] * (p.dense[d] - mu[d]);
                            }
                            for d in 0..128 {
                                rec[d] += c * vecs32[d * 128 + col];
                            }
                        }
                        let (err, _) = relerr(&rec, &p.dense);
                        errs.push(err as f32);
                        if err as f32 > worst.2 {
                            worst = (p.t, p.head, err as f32);
                        }
                    }
                }
                let (mean, _, p90, p99, max, _) = stat(&errs);
                println!(
                    "{} {} {} {:.5} {:.5} {:.5} {:.5} {} {}",
                    label, rank, rank, mean, p90, p99, max, worst.0, worst.1
                );
            }
        }
        println!("# bytes_v = rank 8-bit coefficients per key (shared basis per group); this is the V ceiling only.");
        println!("# fit uses 64 even-t queries; held uses 64 odd-t queries. A per-head basis is not GQA-byte-feasible.");
    }

    eprintln!("total {:?}", t0.elapsed());
}
