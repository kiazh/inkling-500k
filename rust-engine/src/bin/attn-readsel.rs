// Read-side KV selector analysis on the real 128K dump.
//
// Measures the GQA-byte-feasible design: each of the 3 query heads in a KV group
// selects its own top-f keys, the *union* of those 3 sets is read, and each query
// head computes exact weights over the union. Two error views are recorded:
//   sel_err : output from the head's own top-f set only (selector ceiling)
//   out_err : output from the union set (what the kernel actually computes)
// plus the union fraction (= KV bytes read / dense KV bytes).
//
// Also measures the shared-set design (one set per KV head, ranked by the max of
// the 3 heads' scores) for exact and 2-bit selection, and a per-KV-head budget
// allocation (greedy + prune, and an exact DP) minimizing union bytes at a fixed
// mean error target.
//
// Usage: attn-readsel <dump-dir> [out-dir]
//
// CPU only; no GPU. Assumes results/raw/sparse-128k-final/dump.

#![allow(non_snake_case)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const GQA: usize = NH / NKV;

const NF: usize = 10;
const FR: [f64; NF] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50];
// Union-overlap scaling probe: union fraction at f=0.25 over the last N keys.
const WIN: [usize; 4] = [8192, 16384, 32768, 65536];

// 500K dense read model (8 global visits, q4 K+V, 500,010 keys, 8 KV heads).
const DENSE_GB_PER_TOKEN: f64 = 4.608;
const BW_DENSE: f64 = 255.0; // GB/s, measured dense q4 attention rate
const BW_SCAN: f64 = 127.0; // GB/s, measured q2 search-scan rate
const Q2_SCAN_GB: f64 = 1.152; // 8 visits * 144 MB
const Q1_SCAN_GB: f64 = 0.576; // 8 visits * 72 MB (projected copy size, not built)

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
fn quantize1(k: &[f32]) -> [f32; 128] {
    let mut amax = 0.0f32;
    for i in 0..128 {
        amax = amax.max(k[i].abs());
    }
    let step = if amax > 0.0 { amax } else { 1.0 };
    let mut out = [0.0f32; 128];
    for i in 0..128 {
        out[i] = if k[i] >= 0.0 { step } else { -step };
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
        buf.select_nth_unstable_by(kmax - 1, |&a, &b| {
            sc[b as usize].partial_cmp(&sc[a as usize]).unwrap()
        });
        buf.truncate(kmax);
    }
    buf.sort_unstable_by(|&a, &b| sc[b as usize].partial_cmp(&sc[a as usize]).unwrap());
}

fn quality(sparse: &[f32; 128], stot: f64, dense: &[f32; 128], _nb: f64) -> (f64, f64) {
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

/// Evaluate a fixed set (shared budget): one order, one weight vector.
#[allow(clippy::too_many_arguments)]
fn set_eval(
    ord: &[u32],
    w: &[f32],
    vbase: &[f32],
    dense: &[f32; 128],
    nb: f64,
    tot: f64,
    ks: &[usize],
    mass: &mut [f64],
    err: &mut [f64],
    cos: &mut [f64],
) {
    let mut sparse = [0.0f32; 128];
    let mut stot = 0.0f64;
    let mut ci = 0usize;
    for (pos, &j) in ord.iter().enumerate() {
        let j = j as usize;
        let pj = w[j];
        stot += pj as f64;
        let v = &vbase[j * 128..][..128];
        for d in 0..128 {
            sparse[d] += pj * v[d];
        }
        while ci < ks.len() && pos + 1 == ks[ci] {
            mass[ci] = stot / tot;
            let (e, c) = quality(&sparse, stot, dense, nb);
            err[ci] = e;
            cos[ci] = c;
            ci += 1;
        }
        if ci == ks.len() {
            break;
        }
    }
}

/// Union of the 3 per-query-head sets. Tracks both the head's own-set output
/// (selector ceiling) and the union-set output (actual kernel output).
#[allow(clippy::too_many_arguments)]
fn union_scan(
    ords: [&[u32]; 3],
    ws: [&[f32]; 3],
    vbase: &[f32],
    dense: [&[f32; 128]; 3],
    nbs: [f64; 3],
    tots: [f64; 3],
    ks: &[usize],
    want_own: bool,
    stamp: &mut [u32],
    sv: u32,
    counts: &mut [u32; NF],
    sel_err: &mut [[f64; NF]; 3],
    sel_cos: &mut [[f64; NF]; 3],
    out_mass: &mut [[f64; NF]; 3],
    out_err: &mut [[f64; NF]; 3],
    out_cos: &mut [[f64; NF]; 3],
) {
    let mut own_sparse = [[0.0f32; 128]; 3];
    let mut own_stot = [0.0f64; 3];
    let mut un_sparse = [[0.0f32; 128]; 3];
    let mut un_stot = [0.0f64; 3];
    let mut ptr = [0usize; 3];
    let mut count = 0u32;
    for fi in 0..ks.len() {
        let k = ks[fi];
        for j3 in 0..3 {
            while ptr[j3] < k {
                let key = ords[j3][ptr[j3]] as usize;
                let pj = ws[j3][key];
                let v = &vbase[key * 128..][..128];
                if want_own {
                    own_stot[j3] += pj as f64;
                    for d in 0..128 {
                        own_sparse[j3][d] += pj * v[d];
                    }
                }
                if stamp[key] != sv {
                    stamp[key] = sv;
                    count += 1;
                    let w0 = ws[0][key];
                    let w1 = ws[1][key];
                    let w2 = ws[2][key];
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
                ptr[j3] += 1;
            }
        }
        counts[fi] = count;
        for j3 in 0..3 {
            if want_own {
                let (e, c) = quality(&own_sparse[j3], own_stot[j3], dense[j3], nbs[j3]);
                sel_err[j3][fi] = e;
                sel_cos[j3][fi] = c;
            }
            let (e, c) = quality(&un_sparse[j3], un_stot[j3], dense[j3], nbs[j3]);
            out_err[j3][fi] = e;
            out_cos[j3][fi] = c;
            out_mass[j3][fi] = un_stot[j3] / tots[j3];
        }
    }
}

fn union_window(ords: [&[u32]; 3], n: usize, nwin: usize, stamp: &mut [u32], sv: u32) -> u32 {
    let lo = n - nwin;
    let k = (((nwin as f64) * 0.25).ceil() as usize).max(1);
    let mut count = 0u32;
    for j3 in 0..3 {
        let mut taken = 0usize;
        for &key in ords[j3].iter() {
            let key = key as usize;
            if key < lo {
                continue;
            }
            if stamp[key] != sv {
                stamp[key] = sv;
                count += 1;
            }
            taken += 1;
            if taken == k {
                break;
            }
        }
    }
    count
}

#[derive(Clone, Copy, Default)]
struct SelOut {
    err: [f64; NF],
    cos: [f64; NF],
}
#[derive(Clone, Copy, Default)]
struct SetOut {
    mass: [f64; NF],
    err: [f64; NF],
    cos: [f64; NF],
}

struct TRec {
    n: usize,
    sel: Vec<SelOut>,   // 24, per-head own top-f output (selector ceiling)
    set: Vec<SetOut>,   // 24, per-head union output (actual, exact selection)
    q2: Vec<SetOut>,    // 24, per-head q2-selected union output
    q1: Vec<SetOut>,    // 24, per-head 1-bit-selected union output
    shr: Vec<SetOut>,   // 24, shared exact output
    shrq: Vec<SetOut>,  // 24, shared q2 output
    union_exact: Vec<[u32; NF]>, // 8
    union_q2: Vec<[u32; NF]>,    // 8
    union_q1: Vec<[u32; NF]>,    // 8
    win_exact: Vec<[u32; 4]>,    // 8, union count at f=0.25 over last WIN[i]
    win_q2: Vec<[u32; 4]>,       // 8
}
impl TRec {
    fn new(n: usize) -> Self {
        Self {
            n,
            sel: vec![SelOut::default(); NH],
            set: vec![SetOut::default(); NH],
            q2: vec![SetOut::default(); NH],
            q1: vec![SetOut::default(); NH],
            shr: vec![SetOut::default(); NH],
            shrq: vec![SetOut::default(); NH],
            union_exact: vec![[0u32; NF]; NKV],
            union_q2: vec![[0u32; NF]; NKV],
            union_q1: vec![[0u32; NF]; NKV],
            win_exact: vec![[0u32; 4]; NKV],
            win_q2: vec![[0u32; 4]; NKV],
        }
    }
}

struct Scratch {
    s: [Vec<f32>; 3],
    c: [Vec<f32>; 3],
    c1: [Vec<f32>; 3],
    w: [Vec<f32>; 3],
    dense: [[f32; 128]; 3],
    nb: [f64; 3],
    tot: [f64; 3],
    ord: [Vec<u32>; 3],
    ordq: [Vec<u32>; 3],
    ord1: [Vec<u32>; 3],
    sh: Vec<f32>,
    ordsh: Vec<u32>,
    ordshq: Vec<u32>,
    stamp: Vec<u32>,
    ks_e: Vec<usize>,
    ks_q: Vec<usize>,
    sv: u32,
}
impl Scratch {
    fn new(nmax: usize) -> Self {
        Self {
            s: std::array::from_fn(|_| vec![0.0; nmax]),
            c: std::array::from_fn(|_| vec![0.0; nmax]),
            c1: std::array::from_fn(|_| vec![0.0; nmax]),
            w: std::array::from_fn(|_| vec![0.0; nmax]),
            dense: [[0.0; 128]; 3],
            nb: [0.0; 3],
            tot: [0.0; 3],
            ord: std::array::from_fn(|_| Vec::with_capacity(nmax)),
            ordq: std::array::from_fn(|_| Vec::with_capacity(nmax)),
            ord1: std::array::from_fn(|_| Vec::with_capacity(nmax)),
            sh: vec![0.0; nmax],
            ordsh: Vec::with_capacity(nmax),
            ordshq: Vec::with_capacity(nmax),
            stamp: vec![0u32; nmax],
            ks_e: Vec::with_capacity(NF),
            ks_q: Vec::with_capacity(NF),
            sv: 0,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn process_t(
    t: usize,
    q: &[f32],
    bias: &[f32],
    idx: &[i32],
    kf32: &[f32],
    vf32: &[f32],
    q2k: &[f32],
    q1k: &[f32],
    valid: &[usize],
    nkv_t: usize,
    nmax: usize,
    scale: f32,
    sc: &mut Scratch,
) -> TRec {
    let n = valid[t];
    let mut rec = TRec::new(n);
    sc.ks_e.clear();
    sc.ks_q.clear();
    for &f in FR.iter() {
        sc.ks_e.push(kf(f, n));
        sc.ks_q.push(kf(f, n));
    }
    let ke_last = *sc.ks_e.last().unwrap();
    let kq_last = *sc.ks_q.last().unwrap();
    // Sort a little past 50% so the 65,536-key window probe's top-25% is covered.
    let ksort = (((n as f64) * 0.55).ceil() as usize).min(n);

    for kv in 0..NKV {
        let kbase = &kf32[kv * nmax * 128..kv * nmax * 128 + n * 128];
        let vbase = &vf32[kv * nmax * 128..kv * nmax * 128 + n * 128];
        let cbase = &q2k[kv * nmax * 128..kv * nmax * 128 + n * 128];
        let obase = &q1k[kv * nmax * 128..kv * nmax * 128 + n * 128];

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
                let c = &cbase[j * 128..][..128];
                let mut csc = scale * dot128(c, qh) + b;
                if !csc.is_finite() {
                    csc = -1e30;
                }
                sc.c[j3][j] = csc;
                let o = &obase[j * 128..][..128];
                let mut osc = scale * dot128(o, qh) + b;
                if !osc.is_finite() {
                    osc = -1e30;
                }
                sc.c1[j3][j] = osc;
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
            let dense = &mut sc.dense[j3];
            *dense = [0.0; 128];
            for j in 0..n {
                let pj = sc.w[j3][j];
                if pj == 0.0 {
                    continue;
                }
                let v = &vbase[j * 128..][..128];
                for d in 0..128 {
                    dense[d] += pj * v[d];
                }
            }
            let inv = 1.0 / tot as f32;
            for d in 0..128 {
                dense[d] *= inv;
            }
            sc.nb[j3] = dense.iter().map(|x| (*x as f64).powi(2)).sum();
        }

        // Per-head own top-f and exact per-head orders.
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            top_order(&sc.s[j3], n, ksort, &mut sc.ord[j3]);
            let mut so = SelOut::default();
            let mut mass = [0.0f64; NF];
            let mut cos = [0.0f64; NF];
            set_eval(
                &sc.ord[j3],
                &sc.w[j3],
                vbase,
                &sc.dense[j3],
                sc.nb[j3],
                sc.tot[j3],
                &sc.ks_e,
                &mut mass,
                &mut so.err,
                &mut cos,
            );
            so.cos = cos;
            rec.sel[head] = so;
            top_order(&sc.c[j3], n, ksort, &mut sc.ordq[j3]);
            top_order(&sc.c1[j3], n, ksort, &mut sc.ord1[j3]);
        }

        // Exact per-head sets: union bytes + union output (actual design).
        sc.sv = sc.sv.wrapping_add(1);
        if sc.sv == 0 {
            sc.sv = 1;
            sc.stamp.iter_mut().for_each(|x| *x = 0);
        }
        let mut counts = [0u32; NF];
        let mut sel_err = [[0.0f64; NF]; 3];
        let mut sel_cos = [[0.0f64; NF]; 3];
        let mut out_mass = [[0.0f64; NF]; 3];
        let mut out_err = [[0.0f64; NF]; 3];
        let mut out_cos = [[0.0f64; NF]; 3];
        union_scan(
            [&sc.ord[0], &sc.ord[1], &sc.ord[2]],
            [&sc.w[0], &sc.w[1], &sc.w[2]],
            vbase,
            [&sc.dense[0], &sc.dense[1], &sc.dense[2]],
            sc.nb,
            sc.tot,
            &sc.ks_e,
            true,
            &mut sc.stamp,
            sc.sv,
            &mut counts,
            &mut sel_err,
            &mut sel_cos,
            &mut out_mass,
            &mut out_err,
            &mut out_cos,
        );
        rec.union_exact[kv] = counts;
        if t == 0 && kv == 0 {
            let k25 = sc.ks_e[4];
            let mut hs = std::collections::HashSet::new();
            for j3 in 0..3 {
                for &key in sc.ord[j3][..k25].iter() {
                    hs.insert(key);
                }
            }
            eprintln!(
                "union check t=0 kv=0 f=0.25: stamp={} hashset={} expected_frac={:.5}",
                counts[4],
                hs.len(),
                hs.len() as f64 / n as f64
            );
        }
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            rec.sel[head].err = sel_err[j3];
            rec.sel[head].cos = sel_cos[j3];
            rec.set[head].mass = out_mass[j3];
            rec.set[head].err = out_err[j3];
            rec.set[head].cos = out_cos[j3];
        }
        for wi in 0..WIN.len() {
            if WIN[wi] < n {
                sc.sv = sc.sv.wrapping_add(1);
                if sc.sv == 0 {
                    sc.sv = 1;
                    sc.stamp.iter_mut().for_each(|x| *x = 0);
                }
                rec.win_exact[kv][wi] = union_window(
                    [&sc.ord[0], &sc.ord[1], &sc.ord[2]],
                    n,
                    WIN[wi],
                    &mut sc.stamp,
                    sc.sv,
                );
            }
        }

        // 2-bit per-head sets: union bytes + union output.
        sc.sv = sc.sv.wrapping_add(1);
        if sc.sv == 0 {
            sc.sv = 1;
            sc.stamp.iter_mut().for_each(|x| *x = 0);
        }
        let mut qcounts = [0u32; NF];
        let mut dummy_e = [[0.0f64; NF]; 3];
        let mut dummy_c = [[0.0f64; NF]; 3];
        let mut qmass = [[0.0f64; NF]; 3];
        let mut qerr = [[0.0f64; NF]; 3];
        let mut qcos = [[0.0f64; NF]; 3];
        union_scan(
            [&sc.ordq[0], &sc.ordq[1], &sc.ordq[2]],
            [&sc.w[0], &sc.w[1], &sc.w[2]],
            vbase,
            [&sc.dense[0], &sc.dense[1], &sc.dense[2]],
            sc.nb,
            sc.tot,
            &sc.ks_q,
            false,
            &mut sc.stamp,
            sc.sv,
            &mut qcounts,
            &mut dummy_e,
            &mut dummy_c,
            &mut qmass,
            &mut qerr,
            &mut qcos,
        );
        rec.union_q2[kv] = qcounts;
        for j3 in 0..3 {
            rec.q2[kv * 3 + j3] = SetOut {
                mass: qmass[j3],
                err: qerr[j3],
                cos: qcos[j3],
            };
        }
        for wi in 0..WIN.len() {
            if WIN[wi] < n {
                sc.sv = sc.sv.wrapping_add(1);
                if sc.sv == 0 {
                    sc.sv = 1;
                    sc.stamp.iter_mut().for_each(|x| *x = 0);
                }
                rec.win_q2[kv][wi] = union_window(
                    [&sc.ordq[0], &sc.ordq[1], &sc.ordq[2]],
                    n,
                    WIN[wi],
                    &mut sc.stamp,
                    sc.sv,
                );
            }
        }

        // 1-bit per-head sets: union bytes + union output.
        sc.sv = sc.sv.wrapping_add(1);
        if sc.sv == 0 {
            sc.sv = 1;
            sc.stamp.iter_mut().for_each(|x| *x = 0);
        }
        let mut ocounts = [0u32; NF];
        let mut omass = [[0.0f64; NF]; 3];
        let mut oerr = [[0.0f64; NF]; 3];
        let mut ocos = [[0.0f64; NF]; 3];
        union_scan(
            [&sc.ord1[0], &sc.ord1[1], &sc.ord1[2]],
            [&sc.w[0], &sc.w[1], &sc.w[2]],
            vbase,
            [&sc.dense[0], &sc.dense[1], &sc.dense[2]],
            sc.nb,
            sc.tot,
            &sc.ks_q,
            false,
            &mut sc.stamp,
            sc.sv,
            &mut ocounts,
            &mut dummy_e,
            &mut dummy_c,
            &mut omass,
            &mut oerr,
            &mut ocos,
        );
        rec.union_q1[kv] = ocounts;
        for j3 in 0..3 {
            rec.q1[kv * 3 + j3] = SetOut {
                mass: omass[j3],
                err: oerr[j3],
                cos: ocos[j3],
            };
        }

        // Shared exact set = top-f of max over the 3 heads' exact scores.
        for j in 0..n {
            sc.sh[j] = sc.s[0][j].max(sc.s[1][j]).max(sc.s[2][j]);
        }
        top_order(&sc.sh, n, ke_last, &mut sc.ordsh);
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            let mut so = SetOut::default();
            set_eval(
                &sc.ordsh,
                &sc.w[j3],
                vbase,
                &sc.dense[j3],
                sc.nb[j3],
                sc.tot[j3],
                &sc.ks_e,
                &mut so.mass,
                &mut so.err,
                &mut so.cos,
            );
            rec.shr[head] = so;
        }

        // Shared q2 set = top-f of max over the 3 heads' q2 scores.
        for j in 0..n {
            sc.sh[j] = sc.c[0][j].max(sc.c[1][j]).max(sc.c[2][j]);
        }
        top_order(&sc.sh, n, kq_last, &mut sc.ordshq);
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            let mut so = SetOut::default();
            set_eval(
                &sc.ordshq,
                &sc.w[j3],
                vbase,
                &sc.dense[j3],
                sc.nb[j3],
                sc.tot[j3],
                &sc.ks_q,
                &mut so.mass,
                &mut so.err,
                &mut so.cos,
            );
            rec.shrq[head] = so;
        }
    }
    rec
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len().max(1) as f64
}
fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() as f64 * p) as usize).min(sorted.len() - 1);
    sorted[i]
}

struct FrStat {
    frac: f64,
    mass: f64,
    sel_err: f64,
    sel_worst: f64,
    err: f64,
    p90: f64,
    p99: f64,
    worst: f64,
    worst_t: usize,
    worst_h: usize,
    union_frac: f64,
    union_frac_last: f64,
}

fn frac_stats(recs: &[TRec], fi: usize, kind: u8) -> FrStat {
    let mut errs = Vec::with_capacity(recs.len() * NH);
    let mut sel_errs = Vec::with_capacity(recs.len() * NH);
    let mut masses = Vec::with_capacity(recs.len() * NH);
    let mut uf = Vec::with_capacity(recs.len());
    let mut worst = -1.0f64;
    let mut worst_t = 0usize;
    let mut worst_h = 0usize;
    for (t, r) in recs.iter().enumerate() {
        for h in 0..NH {
            let (e, m, se) = match kind {
                0 => (r.set[h].err[fi], r.set[h].mass[fi], r.sel[h].err[fi]),
                1 => (r.q2[h].err[fi], r.q2[h].mass[fi], r.q2[h].err[fi]),
                2 => (r.shr[h].err[fi], r.shr[h].mass[fi], r.shr[h].err[fi]),
                3 => (r.shrq[h].err[fi], r.shrq[h].mass[fi], r.shrq[h].err[fi]),
                _ => (r.q1[h].err[fi], r.q1[h].mass[fi], r.q1[h].err[fi]),
            };
            errs.push(e);
            masses.push(m);
            sel_errs.push(se);
            if e > worst {
                worst = e;
                worst_t = t;
                worst_h = h;
            }
        }
        let cnt: f64 = match kind {
            0 => r.union_exact.iter().map(|c| c[fi] as f64).sum(),
            1 => r.union_q2.iter().map(|c| c[fi] as f64).sum(),
            2 | 3 => {
                // shared: the set has exactly ceil(f*n) keys per KV head
                kf(FR[fi], r.n) as f64 * NKV as f64
            }
            _ => r.union_q1.iter().map(|c| c[fi] as f64).sum(),
        };
        uf.push(cnt / (NKV as f64 * r.n as f64));
    }
    let mut sorted = errs.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    FrStat {
        frac: FR[fi],
        mass: mean(&masses),
        sel_err: mean(&sel_errs),
        sel_worst: sel_errs.iter().cloned().fold(0.0f64, f64::max),
        err: mean(&errs),
        p90: pct(&sorted, 0.90),
        p99: pct(&sorted, 0.99),
        worst,
        worst_t,
        worst_h,
        union_frac: mean(&uf),
        union_frac_last: uf[uf.len() - 1],
    }
}

fn proj(u: f64) -> (f64, f64, f64, f64) {
    let gb = DENSE_GB_PER_TOKEN * u;
    let kv_ms = gb / BW_DENSE * 1000.0;
    (gb, kv_ms, kv_ms + Q2_SCAN_GB / BW_SCAN * 1000.0, kv_ms + Q1_SCAN_GB / BW_SCAN * 1000.0)
}

fn greedy_alloc(e: &[[f64; NF]; NKV], u: &[[f64; NF]; NKV], target: f64) -> [usize; NKV] {
    let target_sum = target * 3072.0;
    let mut fi = [0usize; NKV];
    let mut err: f64 = (0..NKV).map(|k| e[k][0]).sum();
    while err > target_sum {
        let mut best: Option<(usize, f64)> = None;
        for k in 0..NKV {
            if fi[k] + 1 >= NF {
                continue;
            }
            let de = e[k][fi[k] + 1] - e[k][fi[k]];
            let du = u[k][fi[k] + 1] - u[k][fi[k]];
            if de >= 0.0 || du <= 0.0 {
                continue;
            }
            let score = -de / du;
            if best.map(|(_, s)| score > s).unwrap_or(true) {
                best = Some((k, score));
            }
        }
        match best {
            Some((k, _)) => {
                err += e[k][fi[k] + 1] - e[k][fi[k]];
                fi[k] += 1;
            }
            None => break,
        }
    }
    fi
}

fn prune_alloc(e: &[[f64; NF]; NKV], fi: &mut [usize; NKV], target: f64) {
    let target_sum = target * 3072.0;
    loop {
        let mut changed = false;
        for k in 0..NKV {
            if fi[k] == 0 {
                continue;
            }
            let mut err: f64 = (0..NKV).map(|j| e[j][fi[j]]).sum();
            let cand = fi[k] - 1;
            err += e[k][cand] - e[k][fi[k]];
            if err <= target_sum {
                fi[k] = cand;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Exact DP over the additive per-KV-head error/union curves. Errors are rounded
/// up to 1e-5 of the 3072-pair sum, so any returned allocation meets the target.
fn dp_alloc(e: &[[f64; NF]; NKV], u: &[[f64; NF]; NKV], target: f64) -> [usize; NKV] {
    let eq = 1e-5f64;
    let maxbin = ((target * 3072.0) / eq).ceil() as usize;
    let mut dp = vec![f64::INFINITY; maxbin + 1];
    dp[0] = 0.0;
    let mut parents: Vec<Vec<(u32, u8)>> = Vec::with_capacity(NKV);
    for k in 0..NKV {
        let mut ndp = vec![f64::INFINITY; maxbin + 1];
        let mut par = vec![(0u32, 0u8); maxbin + 1];
        for b in 0..=maxbin {
            if !dp[b].is_finite() {
                continue;
            }
            for o in 0..NF {
                let add = (e[k][o] / eq).ceil() as usize;
                if b + add > maxbin {
                    continue;
                }
                let c = dp[b] + u[k][o];
                if c < ndp[b + add] {
                    ndp[b + add] = c;
                    par[b + add] = (b as u32, o as u8);
                }
            }
        }
        parents.push(par);
        dp = ndp;
    }
    let mut best_bin = 0usize;
    let mut best_c = f64::INFINITY;
    for b in 0..=maxbin {
        if dp[b] < best_c {
            best_c = dp[b];
            best_bin = b;
        }
    }
    let mut fi = [0usize; NKV];
    let mut b = best_bin;
    for k in (0..NKV).rev() {
        let (pb, o) = parents[k][b];
        fi[k] = o as usize;
        b = pb as usize;
    }
    fi
}

fn alloc_metrics(
    recs: &[TRec],
    e: &[[f64; NF]; NKV],
    u: &[[f64; NF]; NKV],
    fi: &[usize; NKV],
    kind: u8,
) -> (f64, f64, usize, usize, f64) {
    let mean_err = (0..NKV).map(|k| e[k][fi[k]]).sum::<f64>() / 3072.0;
    let union = (0..NKV).map(|k| u[k][fi[k]]).sum::<f64>() / NKV as f64;
    let mut worst = -1.0f64;
    let mut wt = 0usize;
    let mut wh = 0usize;
    for (t, r) in recs.iter().enumerate() {
        for h in 0..NH {
            let e = match kind {
                0 => r.set[h].err[fi[h / GQA]],
                1 => r.q2[h].err[fi[h / GQA]],
                _ => r.q1[h].err[fi[h / GQA]],
            };
            if e > worst {
                worst = e;
                wt = t;
                wh = h;
            }
        }
    }
    (mean_err, worst, wt, wh, union)
}

#[allow(clippy::too_many_arguments)]
fn add_allocs(
    recs: &[TRec],
    e: &[[f64; NF]; NKV],
    u: &[[f64; NF]; NKV],
    kind: u8,
    label: &str,
    allocations: &mut Vec<(f64, String, [usize; NKV], f64, f64, usize, usize, f64, f64, f64, f64, f64)>,
) {
    for &target in &[0.02f64, 0.03, 0.04, 0.05, 0.06] {
        if let Some(fi) = (0..NF).find(|&fi| (0..NKV).map(|k| e[k][fi]).sum::<f64>() / 3072.0 <= target) {
            let fi_arr = [fi; NKV];
            let (me, we, wt, wh, uc) = alloc_metrics(recs, e, u, &fi_arr, kind);
            let (gb, kvms, tq2, tq1) = proj(uc);
            allocations.push((target, format!("uniform-{label}"), fi_arr, me, we, wt, wh, uc, gb, kvms, tq2, tq1));
        }
        let mut g = greedy_alloc(e, u, target);
        let (me, we, wt, wh, uc) = alloc_metrics(recs, e, u, &g, kind);
        let (gb, kvms, tq2, tq1) = proj(uc);
        allocations.push((target, format!("greedy-{label}"), g, me, we, wt, wh, uc, gb, kvms, tq2, tq1));
        prune_alloc(e, &mut g, target);
        let (me, we, wt, wh, uc) = alloc_metrics(recs, e, u, &g, kind);
        let (gb, kvms, tq2, tq1) = proj(uc);
        allocations.push((target, format!("greedy+prune-{label}"), g, me, we, wt, wh, uc, gb, kvms, tq2, tq1));
        let d = dp_alloc(e, u, target);
        let (me, we, wt, wh, uc) = alloc_metrics(recs, e, u, &d, kind);
        let (gb, kvms, tq2, tq1) = proj(uc);
        allocations.push((target, format!("dp-{label}"), d, me, we, wt, wh, uc, gb, kvms, tq2, tq1));
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-readsel <dump-dir> [out-dir]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let outdir = args.get(2).cloned().unwrap_or_else(|| ".".to_string());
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
        let mut n = 0usize;
        for j in 0..nkv_t {
            if mask[j + t * nkv_t].is_finite() {
                n += 1;
            }
        }
        valid[t] = n;
    }
    let nmax = *valid.iter().max().unwrap();
    eprintln!(
        "dump: il={il} nt={nt} n_kv_tensor={nkv_t} valid_max={nmax} scale={scale} pairs={}",
        nt * NH
    );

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
    eprintln!("dequantized K/V: {:.1} MB each", (kf32.len() * 4) as f64 / 1e6);
    drop(kb);
    drop(vb);
    drop(mask);

    let mut q2k = vec![0.0f32; NKV * nmax * 128];
    let mut q1k = vec![0.0f32; NKV * nmax * 128];
    for h in 0..NKV {
        for j in 0..nmax {
            let src = &kf32[(h * nmax + j) * 128..][..128];
            let out = quantize2(src);
            q2k[(h * nmax + j) * 128..][..128].copy_from_slice(&out);
            let out1 = quantize1(src);
            q1k[(h * nmax + j) * 128..][..128].copy_from_slice(&out1);
        }
    }
    eprintln!(
        "search copies built: q2 {:.1} MB, q1 {:.1} MB",
        (q2k.len() * 4) as f64 / 1e6,
        (q1k.len() * 4) as f64 / 1e6
    );

    let results: Mutex<Vec<(usize, TRec)>> = Mutex::new(Vec::with_capacity(nt));
    let next = AtomicUsize::new(0);
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    eprintln!("threads: {nthreads}");

    std::thread::scope(|scope| {
        for _ in 0..nthreads {
            scope.spawn(|| {
                let mut sc = Scratch::new(nmax);
                loop {
                    let t = next.fetch_add(1, Ordering::Relaxed);
                    if t >= nt {
                        break;
                    }
                    let rec = process_t(
                        t, &q, &bias, &idx, &kf32, &vf32, &q2k, &q1k, &valid, nkv_t, nmax, scale,
                        &mut sc,
                    );
                    results.lock().unwrap().push((t, rec));
                }
            });
        }
    });

    let mut all = results.into_inner().unwrap();
    all.sort_by_key(|r| r.0);
    let recs: Vec<TRec> = all.into_iter().map(|r| r.1).collect();
    let nt = recs.len();
    eprintln!("analysis done: {nt} queries");

    let dense_visit_mb_128k = (NKV * nmax * 72 * 2) as f64 / 1e6;
    let mut report = String::new();
    writeln!(report, "# read-side selector: il={il} nt={nt} valid_max={nmax} pairs={} scale={scale:.8}", nt * NH).unwrap();
    writeln!(report, "# 128K dense KV/visit {dense_visit_mb_128k:.2} MB; 500K dense KV {DENSE_GB_PER_TOKEN:.3} GB/token (8 visits)").unwrap();
    writeln!(report, "# projected 500K: KV at {BW_DENSE:.0} GB/s, q2 scan at {BW_SCAN:.0} GB/s ({Q2_SCAN_GB:.3} GB/token); 1-bit scan {Q1_SCAN_GB:.3} GB/token (not built)").unwrap();
    writeln!(report).unwrap();

    let mut exact_stats: Vec<FrStat> = Vec::new();
    let mut q2_stats: Vec<FrStat> = Vec::new();
    let mut q1_stats: Vec<FrStat> = Vec::new();
    let mut shr_stats: Vec<FrStat> = Vec::new();
    let mut shrq_stats: Vec<FrStat> = Vec::new();
    for fi in 0..NF {
        exact_stats.push(frac_stats(&recs, fi, 0));
        q2_stats.push(frac_stats(&recs, fi, 1));
        shr_stats.push(frac_stats(&recs, fi, 2));
        shrq_stats.push(frac_stats(&recs, fi, 3));
        q1_stats.push(frac_stats(&recs, fi, 4));
    }

    writeln!(report, "## per-head exact top-f, GQA union read").unwrap();
    writeln!(report, "# f  mass  sel_err sel_worst  out_err  p90  p99  worst(t,h)  union  union_last  KV128MB  KV500GB  KVms  +q2ms  +q1ms").unwrap();
    for s in &exact_stats {
        let (gb, kvms, tq2, tq1) = proj(s.union_frac);
        let kv128 = s.union_frac * dense_visit_mb_128k;
        writeln!(
            report,
            "{:.2} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}({}, {}) {:.4} {:.4} {:.1} {:.3} {:.2} {:.2} {:.2}",
            s.frac, s.mass, s.sel_err, s.sel_worst, s.err, s.p90, s.p99, s.worst, s.worst_t, s.worst_h,
            s.union_frac, s.union_frac_last, kv128, gb, kvms, tq2, tq1
        )
        .unwrap();
    }
    writeln!(report).unwrap();

    writeln!(report, "## per-head 2-bit top-f, GQA union read").unwrap();
    writeln!(report, "# f  mass  out_err  p90  p99  worst(t,h)  union  union_last  KV128MB  KV500GB  KVms  +q2ms  +q1ms").unwrap();
    for s in &q2_stats {
        let (gb, kvms, tq2, tq1) = proj(s.union_frac);
        let kv128 = s.union_frac * dense_visit_mb_128k;
        writeln!(
            report,
            "{:.2} {:.4} {:.4} {:.4} {:.4} {:.4}({}, {}) {:.4} {:.4} {:.1} {:.3} {:.2} {:.2} {:.2}",
            s.frac, s.mass, s.err, s.p90, s.p99, s.worst, s.worst_t, s.worst_h,
            s.union_frac, s.union_frac_last, kv128, gb, kvms, tq2, tq1
        )
        .unwrap();
    }
    writeln!(report).unwrap();

    writeln!(report, "## per-head 1-bit top-f, GQA union read").unwrap();
    writeln!(report, "# f  mass  out_err  p90  p99  worst(t,h)  union  union_last  KV128MB  KV500GB  KVms  +q1ms").unwrap();
    for s in &q1_stats {
        let (gb, kvms, _, tq1) = proj(s.union_frac);
        let kv128 = s.union_frac * dense_visit_mb_128k;
        writeln!(
            report,
            "{:.2} {:.4} {:.4} {:.4} {:.4} {:.4}({}, {}) {:.4} {:.4} {:.1} {:.3} {:.2} {:.2}",
            s.frac, s.mass, s.err, s.p90, s.p99, s.worst, s.worst_t, s.worst_h,
            s.union_frac, s.union_frac_last, kv128, gb, kvms, tq1
        )
        .unwrap();
    }
    writeln!(report).unwrap();

    writeln!(report, "## shared top-f (one set per KV head)").unwrap();
    writeln!(report, "# f  kind mass  out_err  p90  p99  worst(t,h)  bytes  KV500GB  KVms  +q2ms").unwrap();
    for (s, kind) in shr_stats.iter().zip(std::iter::repeat("exact")).chain(shrq_stats.iter().zip(std::iter::repeat("q2"))) {
        let (gb, kvms, tq2, _) = proj(s.union_frac);
        writeln!(
            report,
            "{:.2} {} {:.4} {:.4} {:.4} {:.4} {:.4}({}, {}) {:.4} {:.3} {:.2} {:.2}",
            s.frac, kind, s.mass, s.err, s.p90, s.p99, s.worst, s.worst_t, s.worst_h,
            s.union_frac, gb, kvms, tq2
        )
        .unwrap();
    }
    writeln!(report).unwrap();

    // Per-KV-head curves and allocation. E/U for exact, q2, and q1 selectors.
    let mut E = [[0.0f64; NF]; NKV];
    let mut U = [[0.0f64; NF]; NKV];
    let mut E2 = [[0.0f64; NF]; NKV];
    let mut U2 = [[0.0f64; NF]; NKV];
    let mut E1 = [[0.0f64; NF]; NKV];
    let mut U1 = [[0.0f64; NF]; NKV];
    for kv in 0..NKV {
        for fi in 0..NF {
            let mut es = 0.0f64;
            let mut us = 0.0f64;
            let mut es2 = 0.0f64;
            let mut us2 = 0.0f64;
            let mut es1 = 0.0f64;
            let mut us1 = 0.0f64;
            for r in recs.iter() {
                for j3 in 0..3 {
                    es += r.set[kv * 3 + j3].err[fi];
                    es2 += r.q2[kv * 3 + j3].err[fi];
                    es1 += r.q1[kv * 3 + j3].err[fi];
                }
                us += r.union_exact[kv][fi] as f64 / r.n as f64;
                us2 += r.union_q2[kv][fi] as f64 / r.n as f64;
                us1 += r.union_q1[kv][fi] as f64 / r.n as f64;
            }
            E[kv][fi] = es;
            U[kv][fi] = us / nt as f64;
            E2[kv][fi] = es2;
            U2[kv][fi] = us2 / nt as f64;
            E1[kv][fi] = es1;
            U1[kv][fi] = us1 / nt as f64;
        }
    }
    writeln!(report, "## per-KV-head curves (union of its 3 query heads)").unwrap();
    writeln!(report, "# kv  f  mean_err  union  KV500GB").unwrap();
    for kv in 0..NKV {
        for fi in 0..NF {
            let (gb, _, _, _) = proj(U[kv][fi]);
            writeln!(report, "{kv} {:.2} {:.4} {:.4} {:.3}", FR[fi], E[kv][fi] / 384.0, U[kv][fi], gb).unwrap();
        }
    }
    writeln!(report).unwrap();

    writeln!(report, "## per-KV-head q2 mean error (union of its 3 query heads)").unwrap();
    writeln!(report, "# kv  f5  f10  f15  f20  f25  union@25").unwrap();
    let mut csvq = String::from("kv,f,mean_err,union_frac,kv500_gb,kv_ms\n");
    for kv in 0..NKV {
        let vals: Vec<String> = (0..5).map(|fi| format!("{:.4}", E2[kv][fi] / 384.0)).collect();
        writeln!(report, "{} {} {:.4}", kv, vals.join(" "), U2[kv][4]).unwrap();
        for fi in 0..NF {
            let (gb, kvms, _, _) = proj(U2[kv][fi]);
            writeln!(csvq, "{kv},{:.2},{:.6},{:.6},{:.4},{:.3}", FR[fi], E2[kv][fi] / 384.0, U2[kv][fi], gb, kvms).unwrap();
        }
    }
    writeln!(report).unwrap();
    fs::write(format!("{outdir}/kv-curve-q2.csv"), csvq).unwrap();

    writeln!(report, "## union scaling probe at f=0.25 (per-head top-25% within the last N keys)").unwrap();
    writeln!(report, "# N  exact_union  q2_union  independent(1-0.75^3)").unwrap();
    let mut scale_csv = String::from("N,exact_union,q2_union,independent\n");
    for wi in 0..WIN.len() {
        let mut ex = 0.0f64;
        let mut q = 0.0f64;
        let mut used = 0usize;
        for r in recs.iter() {
            if r.n > WIN[wi] {
                let se: f64 = r.win_exact.iter().map(|c| c[wi] as f64).sum();
                let sq: f64 = r.win_q2.iter().map(|c| c[wi] as f64).sum();
                ex += se / (NKV as f64 * WIN[wi] as f64);
                q += sq / (NKV as f64 * WIN[wi] as f64);
                used += 1;
            }
        }
        if used > 0 {
            ex /= used as f64;
            q /= used as f64;
            writeln!(report, "{} {:.4} {:.4} {:.4}", WIN[wi], ex, q, 0.578125).unwrap();
            writeln!(scale_csv, "{},{:.5},{:.5},{:.5}", WIN[wi], ex, q, 0.578125).unwrap();
        }
    }
    writeln!(report).unwrap();
    fs::write(format!("{outdir}/union-scaling.csv"), scale_csv).unwrap();

    let mut allocations: Vec<(f64, String, [usize; NKV], f64, f64, usize, usize, f64, f64, f64, f64, f64)> = Vec::new();
    add_allocs(&recs, &E, &U, 0, "exact", &mut allocations);
    add_allocs(&recs, &E2, &U2, 1, "q2", &mut allocations);
    add_allocs(&recs, &E1, &U1, 4, "q1", &mut allocations);

    writeln!(report, "## per-KV-head budget allocation (target mean union-output error)").unwrap();
    writeln!(report, "# target method fracs[8]  mean_err  worst(t,h)  union  KV500GB  KVms  +q2ms  +q1ms  gate60  gate50").unwrap();
    for a in &allocations {
        let (target, method, fi, me, we, wt, wh, uc, gb, kvms, tq2, tq1) = a;
        let frs: Vec<String> = fi.iter().map(|&x| format!("{:.0}", FR[x] * 100.0)).collect();
        writeln!(
            report,
            "{:.2} {} [{}] {:.4} {:.4}({}, {}) {:.4} {:.3} {:.2} {:.2} {:.2} {} {}",
            target, method, frs.join(","), me, we, wt, wh, uc, gb, kvms, tq2, tq1,
            if *uc <= 0.60 { "pass" } else { "fail" },
            if *uc <= 0.50 { "pass" } else { "fail" }
        )
        .unwrap();
    }
    writeln!(report).unwrap();

    // Gate verdict at the requested 5% mean error, 60%/50% union.
    // The byte-feasible selector is q2; q1 is the cheap-scan option. Exact is an oracle.
    let best5 = allocations
        .iter()
        .filter(|a| a.0 <= 0.0501 && a.3 <= 0.0501 && a.1.ends_with("-q2"))
        .min_by(|a, b| a.7.partial_cmp(&b.7).unwrap());
    writeln!(report, "## gate").unwrap();
    match best5 {
        Some(a) => {
            let (target, method, fi, me, we, wt, wh, uc, gb, kvms, tq2, tq1) = a;
            let frs: Vec<String> = fi.iter().map(|&x| format!("{:.0}", FR[x] * 100.0)).collect();
            writeln!(report, "best <=5% allocation: target {target:.2} {method} fracs [{}]", frs.join(",")).unwrap();
            writeln!(report, "mean {me:.4} worst {we:.4} (t={wt}, h={wh}) union {uc:.4} = {gb:.3} GB/token; KV {kvms:.2} ms; +q2 {tq2:.2} ms; +q1 {tq1:.2} ms").unwrap();
            writeln!(report, "60% gate (<=2.8 GB): {}; 50% ideal (<=2.3 GB): {}", if *uc <= 0.60 { "PASS" } else { "FAIL" }, if *uc <= 0.50 { "PASS" } else { "FAIL" }).unwrap();
        }
        None => {
            writeln!(report, "no allocation reaches <=5% mean error").unwrap();
        }
    }
    writeln!(report).unwrap();

    // CSV + JSON artifacts.
    let mut csv = String::from("f,mass,sel_err,sel_worst,out_err,p90,p99,worst,worst_t,worst_h,union_frac,union_frac_last,kv128_mb,kv500_gb,kv_ms,plus_q2_ms,plus_q1_ms\n");
    for s in &exact_stats {
        let (gb, kvms, tq2, tq1) = proj(s.union_frac);
        writeln!(csv, "{:.2},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{:.6},{:.6},{:.3},{:.4},{:.3},{:.3},{:.3}",
            s.frac, s.mass, s.sel_err, s.sel_worst, s.err, s.p90, s.p99, s.worst, s.worst_t, s.worst_h,
            s.union_frac, s.union_frac_last, s.union_frac * dense_visit_mb_128k, gb, kvms, tq2, tq1).unwrap();
    }
    fs::write(format!("{outdir}/perhead-exact.csv"), csv).unwrap();

    let mut csv = String::from("f,mass,out_err,p90,p99,worst,worst_t,worst_h,union_frac,union_frac_last,kv128_mb,kv500_gb,kv_ms,plus_q2_ms,plus_q1_ms\n");
    for s in &q2_stats {
        let (gb, kvms, tq2, tq1) = proj(s.union_frac);
        writeln!(csv, "{:.2},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{:.6},{:.6},{:.3},{:.4},{:.3},{:.3},{:.3}",
            s.frac, s.mass, s.err, s.p90, s.p99, s.worst, s.worst_t, s.worst_h,
            s.union_frac, s.union_frac_last, s.union_frac * dense_visit_mb_128k, gb, kvms, tq2, tq1).unwrap();
    }
    fs::write(format!("{outdir}/perhead-q2.csv"), csv).unwrap();

    let mut csv = String::from("f,mass,out_err,p90,p99,worst,worst_t,worst_h,union_frac,union_frac_last,kv128_mb,kv500_gb,kv_ms,plus_q1_ms\n");
    for s in &q1_stats {
        let (gb, kvms, _, tq1) = proj(s.union_frac);
        writeln!(csv, "{:.2},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{:.6},{:.6},{:.3},{:.4},{:.3},{:.3}",
            s.frac, s.mass, s.err, s.p90, s.p99, s.worst, s.worst_t, s.worst_h,
            s.union_frac, s.union_frac_last, s.union_frac * dense_visit_mb_128k, gb, kvms, tq1).unwrap();
    }
    fs::write(format!("{outdir}/perhead-q1.csv"), csv).unwrap();

    let mut csv = String::from("f,kind,mass,out_err,p90,p99,worst,worst_t,worst_h,frac_bytes,kv500_gb,kv_ms,plus_q2_ms\n");
    for (s, kind) in shr_stats.iter().zip(std::iter::repeat("exact")).chain(shrq_stats.iter().zip(std::iter::repeat("q2"))) {
        let (gb, kvms, tq2, _) = proj(s.union_frac);
        writeln!(csv, "{:.2},{},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{:.6},{:.4},{:.3},{:.3}",
            s.frac, kind, s.mass, s.err, s.p90, s.p99, s.worst, s.worst_t, s.worst_h, s.union_frac, gb, kvms, tq2).unwrap();
    }
    fs::write(format!("{outdir}/shared.csv"), csv).unwrap();

    let mut csv = String::from("kv,f,mean_err,union_frac,kv500_gb,kv_ms\n");
    for kv in 0..NKV {
        for fi in 0..NF {
            let (gb, kvms, _, _) = proj(U[kv][fi]);
            writeln!(csv, "{kv},{:.2},{:.6},{:.6},{:.4},{:.3}", FR[fi], E[kv][fi] / 384.0, U[kv][fi], gb, kvms).unwrap();
        }
    }
    fs::write(format!("{outdir}/kv-curve.csv"), csv).unwrap();

    let mut csv = String::from("target,method,f0,f1,f2,f3,f4,f5,f6,f7,mean_err,worst,worst_t,worst_h,union_frac,kv500_gb,kv_ms,plus_q2_ms,plus_q1_ms,gate60,gate50\n");
    for a in &allocations {
        let (target, method, fi, me, we, wt, wh, uc, gb, kvms, tq2, tq1) = a;
        writeln!(csv, "{:.2},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.6},{:.6},{},{},{:.6},{:.4},{:.3},{:.3},{:.3},{},{}",
            target, method, FR[fi[0]], FR[fi[1]], FR[fi[2]], FR[fi[3]], FR[fi[4]], FR[fi[5]], FR[fi[6]], FR[fi[7]],
            me, we, wt, wh, uc, gb, kvms, tq2, tq1,
            if *uc <= 0.60 { "pass" } else { "fail" }, if *uc <= 0.50 { "pass" } else { "fail" }).unwrap();
    }
    fs::write(format!("{outdir}/allocation.csv"), csv).unwrap();

    // Compact JSON.
    let mut js = String::new();
    writeln!(js, "{{").unwrap();
    let dir_json = dir.replace('\\', "\\\\");
    writeln!(js, "  \"dump\": \"{dir_json}\", \"layer\": {il}, \"nt\": {nt}, \"valid_max\": {nmax}, \"pairs\": {},", nt * NH).unwrap();
    writeln!(js, "  \"dense_kv_500k_gb\": {DENSE_GB_PER_TOKEN}, \"bw_dense_gbs\": {BW_DENSE}, \"bw_scan_gbs\": {BW_SCAN}, \"q2_scan_gb\": {Q2_SCAN_GB}, \"q1_scan_gb\": {Q1_SCAN_GB},").unwrap();
    let arr = |st: &Vec<FrStat>| -> String {
        let mut s = String::from("[");
        for (i, x) in st.iter().enumerate() {
            if i > 0 { s.push(','); }
            let (gb, kvms, tq2, tq1) = proj(x.union_frac);
            write!(s, "{{\"f\":{:.2},\"mass\":{:.5},\"err\":{:.5},\"p90\":{:.5},\"p99\":{:.5},\"worst\":{:.5},\"worst_t\":{},\"worst_h\":{},\"union\":{:.5},\"union_last\":{:.5},\"kv500_gb\":{:.4},\"kv_ms\":{:.2},\"plus_q2_ms\":{:.2},\"plus_q1_ms\":{:.2}}}",
                x.frac, x.mass, x.err, x.p90, x.p99, x.worst, x.worst_t, x.worst_h, x.union_frac, x.union_frac_last, gb, kvms, tq2, tq1).unwrap();
        }
        s.push(']');
        s
    };
    writeln!(js, "  \"perhead_exact\": {},", arr(&exact_stats)).unwrap();
    writeln!(js, "  \"perhead_q2\": {},", arr(&q2_stats)).unwrap();
    writeln!(js, "  \"perhead_q1\": {},", arr(&q1_stats)).unwrap();
    writeln!(js, "  \"shared_exact\": {},", arr(&shr_stats)).unwrap();
    writeln!(js, "  \"shared_q2\": {},", arr(&shrq_stats)).unwrap();
    write!(js, "  \"allocations\": [").unwrap();
    for (i, a) in allocations.iter().enumerate() {
        if i > 0 { js.push(','); }
        let (target, method, fi, me, we, wt, wh, uc, gb, kvms, tq2, tq1) = a;
        let frs: Vec<String> = fi.iter().map(|&x| format!("{:.3}", FR[x])).collect();
        write!(js, "{{\"target\":{:.3},\"method\":\"{}\",\"fracs\":[{}],\"mean_err\":{:.5},\"worst\":{:.5},\"worst_t\":{},\"worst_h\":{},\"union\":{:.5},\"kv500_gb\":{:.4},\"kv_ms\":{:.2},\"plus_q2_ms\":{:.2},\"plus_q1_ms\":{:.2},\"gate60\":{},\"gate50\":{}}}",
            target, method, frs.join(","), me, we, wt, wh, uc, gb, kvms, tq2, tq1,
            uc <= &0.60, uc <= &0.50).unwrap();
    }
    writeln!(js, "]").unwrap();
    writeln!(js, "}}").unwrap();
    fs::write(format!("{outdir}/read-sparse.json"), js).unwrap();

    print!("{report}");
    eprintln!("wrote {outdir}/{{perhead-exact.csv,perhead-q2.csv,shared.csv,kv-curve.csv,allocation.csv,read-sparse.json}}");
}
