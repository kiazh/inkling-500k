// v3 container core: a 48 B V cache row + a 32 B sparse per-key plane.
//
// This is a CPU reference of the exact container measured in
// results/raw/v3-joint/report.md §6 and scripts/v3_lm.py:
//
//   R_h   128x128 f16, eigenvectors of Cov(v) per KV head (row d = eigvec d)
//   base  per coordinate, 4 f16 levels {-b,-a,+a,+b}*rms + mu (8 B/coord)
//   plane top-64 residual coords, per-coordinate 4-level Lloyd-Max (8 B/coord)
//   key   top-5% of keys by residual norm, a 128-coordinate 4-level
//         Lloyd-Max codebook (8 B/coord), selected keys listed explicitly
//
// Row = 32 B base codes + 16 B coord-plane codes.  Key-plane codes are 32 B
// only for selected keys and live in a sparse buffer.  Tables, mask, R and the
// key list are per (layer or slot, KV head).
//
// Byte accounting (codes only, side data amortised at 500,114 keys):
//   32 + 16 + 0.05*32 = 49.60 B + 0.1 B/500K side ≈ 49.8 B.
//
// The Python reference fits on every 8th key (the dump's convention).  f16
// rounding is round-to-nearest-even, matching np.float16.

#![allow(dead_code)]

pub const D: usize = 128;
pub const NKV: usize = 8;
pub const NH: usize = 24;
pub const V3_ROW: usize = 48; // 32 B base + 16 B plane
pub const V3_PLANE_M: usize = 64;
pub const KEY_PLANE_BYTES: usize = 32;
pub const SIDE_HEAD_BYTES: usize = 32768 + 1024 + 16 + 512 + 1024 + 16; // R, base, mask, plane, key, hdr
pub const SIDE_U32: usize = 8 * 8840;
pub fn keycap(keys: usize) -> usize { keys / 16 + 64 }
pub fn noff(keys: usize) -> usize { (keys + 2047) / 2048 + 2 }
pub fn blob_bytes(keys: usize) -> usize {
    (SIDE_U32 + 8 * keycap(keys) + 8 * noff(keys) + 64 * keycap(keys)) * 4
}

pub const GA: [f64; 8] = [0.20, 0.28, 0.34, 0.40, 0.4528, 0.50, 0.58, 0.68];
pub const GB: [f64; 8] = [0.90, 1.10, 1.30, 1.510, 1.70, 1.95, 2.30, 2.80];

// --------------------------------------------------------------------- f16

/// f32 -> f16 bits, round to nearest even (np.float16 / q4_append f16_rne).
pub fn f16_bits(v: f32) -> u16 {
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
        let h = (m >> 13) as u16;
        let rem = m & 0x1FFF;
        return sign | if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h + 1 } else { h };
    }
    let h = ((e as u32) << 10) as u16 | (man >> 13) as u16;
    let rem = man & 0x1FFF;
    sign | if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h + 1 } else { h }
}

/// f16 bits -> f32.  This is exact; used for the LUTs and R.
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let mut e2: i32 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | (0xff << 23) | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Round a f64 through f16 and back, the container's table quantisation.
pub fn f16q(x: f64) -> f64 {
    f16_to_f32(f16_bits(x as f32)) as f64
}

// --------------------------------------------------------------------- PCA

/// Cyclic Jacobi eigendecomposition of a symmetric 128x128 f64 matrix.
/// Returns (eigenvalues ascending, eigenvectors as columns in `v` row-major).
pub fn jacobi(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..32 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-26 {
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
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].partial_cmp(&a[j * n + j]).unwrap_or(std::cmp::Ordering::Equal));
    let vals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    // R[d][c] = V[c][d]: row d is eigenvector d (ascending).
    let mut r = vec![0.0f64; n * n];
    for (d, &col) in order.iter().enumerate() {
        for c in 0..n {
            r[d * n + c] = v[c * n + col];
        }
    }
    (vals, r)
}

pub fn pca_r(x: &[f32], n: usize) -> Vec<f64> {
    let mut mu = vec![0.0f64; D];
    for j in 0..n {
        for d in 0..D {
            mu[d] += x[j * D + d] as f64;
        }
    }
    for d in 0..D {
        mu[d] /= n as f64;
    }
    let mut cov = vec![0.0f64; D * D];
    let mut row = vec![0.0f64; D];
    for j in 0..n {
        for d in 0..D {
            row[d] = x[j * D + d] as f64 - mu[d];
        }
        for a in 0..D {
            let xa = row[a];
            if xa == 0.0 {
                continue;
            }
            for b in a..D {
                cov[a * D + b] += xa * row[b];
            }
        }
    }
    for a in 0..D {
        for b in a..D {
            let v = cov[a * D + b] / n as f64;
            cov[a * D + b] = v;
            cov[b * D + a] = v;
        }
    }
    let (_vals, r) = jacobi(&mut cov, D);
    r
}

// ------------------------------------------------------------------ base fit

#[derive(Clone)]
pub struct BaseFit {
    pub mu: [f64; D],
    pub rms: [f64; D],
    pub a: [f64; D],
    pub b: [f64; D],
}

pub fn q_coord_fit(x: &[f64], n: usize) -> BaseFit {
    let mut mu = [0.0f64; D];
    for j in 0..n {
        for d in 0..D {
            mu[d] += x[j * D + d] as f64;
        }
    }
    for d in 0..D {
        mu[d] /= n as f64;
    }
    let mut rms = [0.0f64; D];
    for j in 0..n {
        for d in 0..D {
            let t = x[j * D + d] as f64 - mu[d];
            rms[d] += t * t;
        }
    }
    for d in 0..D {
        rms[d] = (rms[d] / n as f64).sqrt();
        if rms[d] <= 0.0 {
            rms[d] = 1.0;
        }
    }
    let mut a = [0.0f64; D];
    let mut b = [1.0f64; D];
    let mut best = [f64::INFINITY; D];
    for &aa in GA.iter() {
        for &bb in GB.iter() {
            if aa >= bb {
                continue;
            }
            let mut e = [0.0f64; D];
            for j in 0..n {
                for d in 0..D {
                    let z = (x[j * D + d] as f64 - mu[d]).abs() / rms[d];
                    let lev = if z > 0.5 * (aa + bb) { bb } else { aa } * rms[d];
                    let t = (x[j * D + d] as f64 - mu[d]).abs() - lev;
                    e[d] += t * t;
                }
            }
            for d in 0..D {
                if e[d] < best[d] {
                    best[d] = e[d];
                    a[d] = aa;
                    b[d] = bb;
                }
            }
        }
    }
    BaseFit { mu, rms, a, b }
}

/// The probe's fit_base: q_coord_fit then f16-round all four parameters.
pub fn base_fit_f16(x: &[f64], n: usize) -> BaseFit {
    let mut p = q_coord_fit(x, n);
    for d in 0..D {
        p.mu[d] = f16q(p.mu[d]);
        p.rms[d] = f16q(p.rms[d]);
        p.a[d] = f16q(p.a[d]);
        p.b[d] = f16q(p.b[d]);
    }
    p
}

/// Float LUT in code order: 0=-a, 1=-b, 2=+a, 3=+b (bit1 = sign, bit0 = outer).
pub fn base_lut(p: &BaseFit, f16_levels: bool) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; D];
    for d in 0..D {
        let lv = [
            p.mu[d] - p.a[d] * p.rms[d],
            p.mu[d] - p.b[d] * p.rms[d],
            p.mu[d] + p.a[d] * p.rms[d],
            p.mu[d] + p.b[d] * p.rms[d],
        ];
        for k in 0..4 {
            out[d][k] = if f16_levels { f16q(lv[k]) } else { lv[k] } as f32;
        }
    }
    out
}

pub fn encode_base(y: &[f64], p: &BaseFit) -> [u8; D] {
    let mut c = [0u8; D];
    for d in 0..D {
        let z = (y[d] - p.mu[d]) / p.rms[d];
        let big = (z.abs() > 0.5 * (p.a[d] + p.b[d])) as u8;
        let pos = (z > 0.0) as u8;
        c[d] = (pos << 1) | big;
    }
    c
}

// --------------------------------------------------------------- Lloyd-Max

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        return sorted[lo];
    }
    let f = pos - lo as f64;
    sorted[lo] * (1.0 - f) + sorted[hi] * f
}

/// Per-coordinate 4-level Lloyd-Max, the oscar_probe.lloyds_4 port (4 inits,
/// 15 iterations, keep the best SSE; ties go to the earlier init).
pub fn lloyds4(x: &[f64], n: usize, d: usize) -> Vec<[f64; 4]> {
    let mut out = vec![[0.0f64; 4]; d];
    for c in 0..d {
        let mut vals: Vec<f64> = (0..n).map(|j| x[j * d + c]).collect();
        let mu = vals.iter().sum::<f64>() / n as f64;
        let sd = {
            let s = vals.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / n as f64;
            s.sqrt().max(1e-300)
        };
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let qs: [[f64; 4]; 3] = [
            [0.125, 0.375, 0.625, 0.875],
            [0.05, 0.30, 0.70, 0.95],
            [0.02, 0.25, 0.75, 0.98],
        ];
        let mut best = f64::INFINITY;
        let mut lbest = [0.0f64; 4];
        for init in 0..4 {
            let mut l = [0.0f64; 4];
            if init == 0 {
                for k in 0..4 {
                    let r = [-1.510, -0.4528, 0.4528, 1.510][k];
                    l[k] = r * sd + mu;
                }
            } else {
                for k in 0..4 {
                    l[k] = quantile(&vals, qs[init - 1][k]);
                }
            }
            for _ in 0..15 {
                let mut sum = [0.0f64; 4];
                let mut cnt = [0usize; 4];
                for j in 0..n {
                    let v = vals[j];
                    let mut bi = 0usize;
                    let mut bd = (v - l[0]) * (v - l[0]);
                    for k in 1..4 {
                        let dd = (v - l[k]) * (v - l[k]);
                        if dd < bd {
                            bd = dd;
                            bi = k;
                        }
                    }
                    sum[bi] += v;
                    cnt[bi] += 1;
                }
                for k in 0..4 {
                    if cnt[k] > 0 {
                        l[k] = sum[k] / cnt[k] as f64;
                    }
                }
            }
            let mut o = 0.0f64;
            for j in 0..n {
                let v = vals[j];
                let mut bd = (v - l[0]) * (v - l[0]);
                for k in 1..4 {
                    bd = bd.min((v - l[k]) * (v - l[k]));
                }
                o += bd;
            }
            if o < best {
                best = o;
                lbest = l;
            }
        }
        out[c] = lbest;
    }
    out
}

/// Per-coordinate nearest level (first wins ties), matching op.q_lut.
pub fn q_lut(x: &[f64], n: usize, lev: &[[f64; 4]]) -> Vec<[f64; 4]> {
    let d = lev.len();
    let mut out = vec![[0.0f64; 4]; n];
    for j in 0..n {
        for c in 0..d {
            let v = x[j * d + c];
            let mut bi = 0usize;
            let mut bd = (v - lev[c][0]) * (v - lev[c][0]);
            for k in 1..4 {
                let dd = (v - lev[c][k]) * (v - lev[c][k]);
                if dd < bd {
                    bd = dd;
                    bi = k;
                }
            }
            out[j][c] = lev[c][bi];
        }
    }
    out
}

// ------------------------------------------------------------------- codes

pub fn pack2(code: &[u8], d: usize) -> Vec<u8> {
    assert_eq!(d % 4, 0);
    let mut b = vec![0u8; d / 4];
    for i in 0..d / 4 {
        b[i] = code[4 * i] | (code[4 * i + 1] << 2) | (code[4 * i + 2] << 4) | (code[4 * i + 3] << 6);
    }
    b
}

pub fn unpack2(buf: &[u8], d: usize) -> Vec<u8> {
    let mut c = vec![0u8; d];
    for i in 0..d / 4 {
        c[4 * i] = buf[i] & 3;
        c[4 * i + 1] = (buf[i] >> 2) & 3;
        c[4 * i + 2] = (buf[i] >> 4) & 3;
        c[4 * i + 3] = (buf[i] >> 6) & 3;
    }
    c
}

pub fn popcount(x: u32) -> u32 {
    x.count_ones()
}

/// index of coordinate d inside the ascending plane mask (rank of set bits below d)
pub fn plane_rank(mask: &[u32; 4], d: usize) -> usize {
    let w = d / 32;
    let b = d % 32;
    let mut r = 0usize;
    for k in 0..w {
        r += popcount(mask[k]) as usize;
    }
    if b > 0 {
        r += popcount(mask[w] & ((1u32 << b) - 1)) as usize;
    }
    r
}

// -------------------------------------------------------------------- head

#[derive(Clone)]
pub struct HeadFit {
    /// f16-rounded R, row-major: y[d] = sum_c v[c] R[d][c]
    pub r: Vec<f32>,
    pub base: Vec<[f32; 4]>,
    pub mask: [u32; 4],
    pub cols: Vec<usize>,
    pub plane: Vec<[f32; 4]>,
    pub key: Vec<[f32; 4]>,
    pub sel: Vec<u32>,
    pub thr: f64,
    pub n_conv: u32,
    /// diagnostics
    pub sse_base: f64,
    pub sse_after: f64,
    pub sse_key: f64,
}

pub fn rotate(x: &[f32], n: usize, r: &[f32]) -> Vec<f64> {
    let mut y = vec![0.0f64; n * D];
    for j in 0..n {
        for d in 0..D {
            let mut s = 0.0f64;
            for c in 0..D {
                s += x[j * D + c] as f64 * r[d * D + c] as f64;
            }
            y[j * D + d] = s;
        }
    }
    y
}

pub fn unrotate(y: &[f64], n: usize, r: &[f32]) -> Vec<f32> {
    let mut x = vec![0.0f32; n * D];
    for j in 0..n {
        for c in 0..D {
            let mut s = 0.0f64;
            for d in 0..D {
                s += y[j * D + d] * r[d * D + c] as f64;
            }
            x[j * D + c] = s as f32;
        }
    }
    x
}

#[derive(Clone, Copy, PartialEq)]
pub enum TableFmt {
    /// v3_lm.py arithmetic: f16 params / f16 R, f64 Lloyd levels.
    Exact,
    /// what the engine stores: every table entry is f16.
    F16,
}

fn f16tab(x: f64, fmt: TableFmt) -> f32 {
    if fmt == TableFmt::F16 {
        f16q(x) as f32
    } else {
        x as f32
    }
}

/// Fit + encode one head.
/// `src` is n x 128 unrotated rows.  `fit_idx` is the every-8th-key list.
pub fn fit_head(src: &[f32], n: usize, fit_idx: &[usize], p_key: f64, fmt: TableFmt)
    -> (HeadFit, Vec<u8>, Vec<u8>, Vec<u8>) {
    // R from the source
    let r64 = pca_r(src, n);
    let r: Vec<f32> = r64.iter().map(|&x| f16_to_f32(f16_bits(x as f32))).collect();
    let y = rotate(src, n, &r);

    // base fit on every 8th row
    let mut yfit = Vec::with_capacity(fit_idx.len() * D);
    for &j in fit_idx {
        yfit.extend_from_slice(&y[j * D..j * D + D]);
    }
    let mut p = base_fit_f16(&yfit, fit_idx.len());
    if fmt == TableFmt::Exact {
        // base_fit_f16 already f16s the params, exactly as v3_joint.fit_base.
        p.mu.iter_mut().for_each(|x| *x = *x);
    }
    let base = base_lut(&p, fmt == TableFmt::F16);

    // base codes over all keys
    let mut codes = vec![0u8; n * D];
    let mut base_rec = vec![0.0f64; n * D];
    for j in 0..n {
        let c = encode_base(&y[j * D..j * D + D], &p);
        for d in 0..D {
            codes[j * D + d] = c[d];
            base_rec[j * D + d] = base[d][c[d] as usize] as f64;
        }
    }

    // residual after base, plane columns by mean squared residual
    let mut imp = [0.0f64; D];
    for j in 0..n {
        for d in 0..D {
            let t = y[j * D + d] - base_rec[j * D + d];
            imp[d] += t * t;
        }
    }
    let mut cols: Vec<usize> = (0..D).collect();
    cols.sort_by(|&a, &b| imp[b].partial_cmp(&imp[a]).unwrap_or(std::cmp::Ordering::Equal));
    cols.truncate(V3_PLANE_M);
    cols.sort_unstable();

    // plane Lloyd fit on fit rows, residual columns
    let mut resfit = Vec::with_capacity(fit_idx.len() * V3_PLANE_M);
    for &j in fit_idx {
        for &c in &cols {
            resfit.push(y[j * D + c] - base_rec[j * D + c]);
        }
    }
    let lev = lloyds4(&resfit, fit_idx.len(), V3_PLANE_M);
    let lev32: Vec<[f32; 4]> = lev
        .iter()
        .map(|l| {
            let mut o = [0.0f32; 4];
            for k in 0..4 {
                o[k] = f16tab(l[k], fmt);
            }
            o
        })
        .collect();

    // plane codes + reconstruction
    let mut mask = [0u32; 4];
    for &c in &cols {
        mask[c / 32] |= 1u32 << (c % 32);
    }
    let mut pcode = vec![0u8; n * V3_PLANE_M];
    let mut rec = base_rec.clone();
    for j in 0..n {
        for (i, &c) in cols.iter().enumerate() {
            let v = y[j * D + c] - base_rec[j * D + c];
            let mut bi = 0usize;
            let mut bd = (v - lev32[i][0] as f64) * (v - lev32[i][0] as f64);
            for k in 1..4 {
                let dd = (v - lev32[i][k] as f64) * (v - lev32[i][k] as f64);
                if dd < bd {
                    bd = dd;
                    bi = k;
                }
            }
            pcode[j * V3_PLANE_M + i] = bi as u8;
            rec[j * D + c] += lev32[i][bi] as f64;
        }
    }

    // sparse key plane: top p_key by residual norm after base+plane
    let nsel = ((p_key * n as f64).round() as usize).max(1);
    let mut energy: Vec<(f64, u32)> = (0..n)
        .map(|j| {
            let s: f64 = (0..D).map(|d| {
                let t = y[j * D + d] - rec[j * D + d];
                t * t
            }).sum();
            (s, j as u32)
        })
        .collect();
    energy.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut sel: Vec<u32> = energy.iter().take(nsel).map(|x| x.1).collect();
    sel.sort_unstable();
    let thr = energy[nsel - 1].0;

    // key LUT from the selected residual rows
    let mut ressel = Vec::with_capacity(nsel * D);
    for &j in &sel {
        for d in 0..D {
            ressel.push(y[j as usize * D + d] - rec[j as usize * D + d]);
        }
    }
    let klev = lloyds4(&ressel, nsel, D);
    let key32: Vec<[f32; 4]> = klev
        .iter()
        .map(|l| {
            let mut o = [0.0f32; 4];
            for k in 0..4 {
                o[k] = f16tab(l[k], fmt);
            }
            o
        })
        .collect();
    let mut kcode = vec![0u8; nsel * D];
    for (ii, &j) in sel.iter().enumerate() {
        for d in 0..D {
            let v = y[j as usize * D + d] - rec[j as usize * D + d];
            let mut bi = 0usize;
            let mut bd = (v - key32[d][0] as f64) * (v - key32[d][0] as f64);
            for k in 1..4 {
                let dd = (v - key32[d][k] as f64) * (v - key32[d][k] as f64);
                if dd < bd {
                    bd = dd;
                    bi = k;
                }
            }
            kcode[ii * D + d] = bi as u8;
        }
    }

    let sse_base: f64 = (0..n * D).map(|i| {
        let t = y[i] - base_rec[i];
        t * t
    }).sum();
    let sse_after: f64 = (0..n * D).map(|i| {
        let t = y[i] - rec[i];
        t * t
    }).sum();
    let mut sse_key = 0.0f64;
    for (ii, &j) in sel.iter().enumerate() {
        for d in 0..D {
            let v = y[j as usize * D + d] - rec[j as usize * D + d];
            let t = v - key32[d][kcode[ii * D + d] as usize] as f64;
            sse_key += t * t;
        }
    }
    let fit = HeadFit {
        r,
        base,
        mask,
        cols,
        plane: lev32,
        key: key32,
        sel,
        thr,
        n_conv: n as u32,
        sse_base,
        sse_after,
        sse_key,
    };
    (fit, codes, pcode, kcode)
}

/// Encode a set of rows with an already-fitted head (base LUT + plane LUT).
/// Used for q4-calibrated / exact-source experiments and by the converter.
pub fn encode_with_fit(fit: &HeadFit, src: &[f32], n: usize) -> (Vec<u8>, Vec<u8>, Vec<u32>, Vec<u8>) {
    let y = rotate(src, n, &fit.r);
    let mut codes = vec![0u8; n * D];
    let mut pcode = vec![0u8; n * V3_PLANE_M];
    let mut rec = vec![0.0f64; n * D];
    for j in 0..n {
        for d in 0..D {
            let v = y[j * D + d];
            let mut bi = 0usize;
            let mut bd = (v - fit.base[d][0] as f64).powi(2);
            for k in 1..4 {
                let dd = (v - fit.base[d][k] as f64).powi(2);
                if dd < bd {
                    bd = dd;
                    bi = k;
                }
            }
            codes[j * D + d] = bi as u8;
            rec[j * D + d] = fit.base[d][bi] as f64;
        }
        for (i, &c) in fit.cols.iter().enumerate() {
            let v = y[j * D + c] - rec[j * D + c];
            let mut bi = 0usize;
            let mut bd = (v - fit.plane[i][0] as f64).powi(2);
            for k in 1..4 {
                let dd = (v - fit.plane[i][k] as f64).powi(2);
                if dd < bd {
                    bd = dd;
                    bi = k;
                }
            }
            pcode[j * V3_PLANE_M + i] = bi as u8;
            rec[j * D + c] += fit.plane[i][bi] as f64;
        }
    }
    // key plane selection by the calibrated residual norm threshold
    let mut sel = Vec::new();
    let mut kcode = Vec::new();
    for j in 0..n {
        let e: f64 = (0..D).map(|d| {
            let t = y[j * D + d] - rec[j * D + d];
            t * t
        }).sum();
        if e >= fit.thr {
            sel.push(j as u32);
            for d in 0..D {
                let v = y[j * D + d] - rec[j * D + d];
                let mut bi = 0usize;
                let mut bd = (v - fit.key[d][0] as f64).powi(2);
                for k in 1..4 {
                    let dd = (v - fit.key[d][k] as f64).powi(2);
                    if dd < bd {
                        bd = dd;
                        bi = k;
                    }
                }
                kcode.push(bi as u8);
            }
        }
    }
    (codes, pcode, sel, kcode)
}

/// Decode rows (base + plane) to the rotated basis.
pub fn decode_rows(fit: &HeadFit, n: usize, codes: &[u8], pcode: &[u8]) -> Vec<f64> {
    let mut y = vec![0.0f64; n * D];
    for j in 0..n {
        for d in 0..D {
            y[j * D + d] = fit.base[d][codes[j * D + d] as usize] as f64;
        }
        for (i, &c) in fit.cols.iter().enumerate() {
            y[j * D + c] += fit.plane[i][pcode[j * V3_PLANE_M + i] as usize] as f64;
        }
    }
    y
}

/// Add the sparse key plane for the selected keys (in place, rotated basis).
pub fn add_key_plane(fit: &HeadFit, y: &mut [f64], sel: &[u32], kcode: &[u8]) {
    for (ii, &j) in sel.iter().enumerate() {
        let j = j as usize;
        for d in 0..D {
            y[j * D + d] += fit.key[d][kcode[ii * D + d] as usize] as f64;
        }
    }
}

// ------------------------------------------------------------- side serialisation

/// f16 bytes of one head's fixed side block (SIDE_HEAD_BYTES = 35360).
pub fn side_head_bytes(fit: &HeadFit) -> Vec<u8> {
    let mut b = Vec::with_capacity(SIDE_HEAD_BYTES);
    for &v in &fit.r {
        b.extend_from_slice(&f16_bits(v).to_le_bytes());
    }
    for d in 0..D {
        for k in 0..4 {
            b.extend_from_slice(&f16_bits(fit.base[d][k]).to_le_bytes());
        }
    }
    for w in fit.mask.iter() {
        b.extend_from_slice(&w.to_le_bytes());
    }
    for i in 0..V3_PLANE_M {
        for k in 0..4 {
            b.extend_from_slice(&f16_bits(fit.plane[i][k]).to_le_bytes());
        }
    }
    for d in 0..D {
        for k in 0..4 {
            b.extend_from_slice(&f16_bits(fit.key[d][k]).to_le_bytes());
        }
    }
    b.extend_from_slice(&(fit.n_conv as u32).to_le_bytes());
    b.extend_from_slice(&(fit.sel.len() as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes()); // key base within the layer's key buffer, filled by the caller
    b.extend_from_slice(&0u32.to_le_bytes()); // offset-table base, filled by the caller
    assert_eq!(b.len(), SIDE_HEAD_BYTES);
    b
}

pub const V3_MAGIC: &[u8; 8] = b"V3KV0001";

/// Offsets (per 2048-key sub-chunk) of the selected-key list.
pub fn chunk_offsets(sel: &[u32], n_conv: usize, chunk: usize) -> Vec<u32> {
    let nch = (n_conv + chunk - 1) / chunk + 1;
    let mut off = vec![0u32; nch + 1];
    let mut p = 0usize;
    for c in 0..=nch {
        while p < sel.len() && (sel[p] as usize) < c * chunk {
            p += 1;
        }
        off[c] = p as u32;
    }
    off
}
