// v3-test: CPU dequant / attention test for the 48 B V container.
//
// Reproduces the Python probe (results/raw/v3-joint/lm.log) on the same dump:
//   q4 joint                     8.1395 / p99 21.374 / worst 42.990
//   exact V container           7.0420 / p99 21.363 / worst 45.619
// and measures the two ways the engine can obtain the container:
//   q4-fit (post-hoc converter) 9.9564 / 23.035 / 43.964
//   q4-calibrated, exact write  7.1992 / 21.107 / 46.034
//
// No GPU.  Usage:
//   cargo run --release --bin v3-test -- [--dump DIR] [--out DIR]

#[path = "../v3_core.rs"]
mod v3;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use v3::*;

const NQ: usize = 128;

struct Dump {
    nt: usize,
    nmax: usize,
    nkv_t: usize,
    q: Vec<f32>,     // nt*NH*D
    bias: Vec<f32>,  // nt*NH*1025
    idx: Vec<i32>,   // nt*nmax
    mask: Vec<bool>, // nt*nmax
    k: Vec<f32>,     // NKV*nmax*D
    v: Vec<f32>,     // NKV*nmax*D
    scale: f32,
    il: i32,
}

fn rd_u16(p: &Path) -> Vec<u16> {
    let b = fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    assert_eq!(b.len() % 2, 0, "{}: odd f16 file", p.display());
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn rd_f32(p: &Path) -> Vec<f32> {
    let b = fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    assert_eq!(b.len() % 4, 0, "{}: not f32", p.display());
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn rd_i32(p: &Path) -> Vec<i32> {
    let b = fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn load_dump(root: &Path) -> Dump {
    let meta = fs::read_to_string(root.join("meta.txt")).unwrap();
    let mut il = -1i32;
    let mut scale = 0f32;
    for tok in meta.split_whitespace() {
        if let Some(v) = tok.strip_prefix("il=") { il = v.parse().unwrap(); }
        if let Some(v) = tok.strip_prefix("kq_scale=") { scale = v.parse().unwrap(); }
    }
    let pick = |stem: &str| -> PathBuf {
        let a = root.join(format!("{stem}.bin"));
        if a.exists() { a } else { root.join(format!("l5_{stem}.bin")) }
    };
    let q = rd_f32(&pick("q"));
    let bias = rd_f32(&pick("bias"));
    let idx_all = rd_i32(&pick("index"));
    let mask16 = rd_u16(&pick("mask"));
    let k16 = rd_u16(&pick("k"));
    let v16 = rd_u16(&pick("v"));
    let nt = q.len() / (NQ * NH);
    let nkv_t = idx_all.len() / nt;
    assert_eq!(q.len(), NQ * NH * nt, "q size");
    assert_eq!(bias.len(), 1025 * NH * nt, "bias size");
    assert_eq!(mask16.len(), nkv_t * nt, "mask size");
    assert_eq!(k16.len(), nkv_t * NKV * NQ, "k size");
    assert_eq!(v16.len(), nkv_t * NKV * NQ, "v size");

    let mut fin = vec![false; nt * nkv_t];
    let mut valid = vec![0usize; nt];
    for t in 0..nt {
        for j in 0..nkv_t {
            let f = f16_to_f32(mask16[t * nkv_t + j]);
            fin[t * nkv_t + j] = f.is_finite();
            if f.is_finite() { valid[t] += 1; }
        }
    }
    let nmax = *valid.iter().max().unwrap();
    for t in 0..nt {
        for j in 0..nmax {
            assert_eq!(fin[t * nkv_t + j], j < valid[t], "mask not a prefix at t={t} j={j}");
        }
    }
    let mut k = vec![0.0f32; NKV * nmax * D];
    let mut v = vec![0.0f32; NKV * nmax * D];
    let mut idx = vec![0i32; nt * nmax];
    let mut mask = vec![false; nt * nmax];
    for t in 0..nt {
        for j in 0..nmax {
            idx[t * nmax + j] = idx_all[t * nkv_t + j];
            mask[t * nmax + j] = fin[t * nkv_t + j];
            for h in 0..NKV {
                let s = (j * NKV + h) * NQ;
                let d = (h * nmax + j) * D;
                for c in 0..D {
                    k[d + c] = f16_to_f32(k16[s + c]);
                    v[d + c] = f16_to_f32(v16[s + c]);
                }
            }
        }
    }
    Dump { nt, nmax, nkv_t, q, bias, idx, mask, k, v, scale, il }
}

// ------------------------------------------------------------------ reference

/// q4_0 per 32-block RTN, the attn-ports quantize() / q_blk32 numeric.
fn q_blk32(x: &[f32], _n: usize, bits: u32) -> Vec<f32> {
    let rows = x.len() / D;
    let mut out = vec![0.0f32; rows * D];
    let lev = (1i32 << (bits - 1)) as f32;
    for j in 0..rows {
        for b in 0..D / 32 {
            let mut amax = 0.0f32;
            for c in 0..32 {
                amax = amax.max(x[j * D + b * 32 + c].abs());
            }
            let step = if amax > 0.0 { amax / lev } else { 1.0 };
            for c in 0..32 {
                let v = x[j * D + b * 32 + c] / step;
                let mut r = if v >= 0.0 { (v + 0.5) as i32 } else { (v - 0.5) as i32 };
                r = r.clamp(-(lev as i32), lev as i32 - 1);
                out[j * D + b * 32 + c] = r as f32 * step;
            }
        }
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= a.len() {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < a.len() {
        s0 += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

/// The probe's attn_pass: out = sum_j w_j v_j, optional o_rot @ R.
fn attn_pass(d: &Dump, k: &[f32], v: &[f32], rot: Option<&[Vec<f32>]>) -> Vec<f32> {
    let nt = d.nt;
    let nmax = d.nmax;
    let mut out = vec![0.0f32; nt * NH * D];
    let mut w = vec![0.0f32; nmax];
    let mut orot = vec![0.0f32; D];
    for kv in 0..NKV {
        let base = kv * nmax * D;
        for j3 in 0..3 {
            let h = kv * 3 + j3;
            for t in 0..nt {
                let q = &d.q[(t * NH + h) * D..(t * NH + h) * D + D];
                let bias_base = (t * NH + h) * 1025;
                let idx_base = t * nmax;
                let mut mx = f32::NEG_INFINITY;
                for j in 0..nmax {
                    let mut s = d.scale * dot(q, &k[base + j * D..base + j * D + D]);
                    s += d.bias[bias_base + d.idx[idx_base + j] as usize];
                    if !d.mask[idx_base + j] { s = f32::NEG_INFINITY; }
                    w[j] = s;
                    if s > mx { mx = s; }
                }
                let mut sum = 0.0f32;
                for j in 0..nmax {
                    let e = (w[j] - mx).exp();
                    w[j] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                orot.iter_mut().for_each(|x| *x = 0.0);
                for j in 0..nmax {
                    let wj = w[j] * inv;
                    if wj == 0.0 { continue; }
                    let row = &v[base + j * D..base + j * D + D];
                    for c in 0..D {
                        orot[c] += wj * row[c];
                    }
                }
                let od = (t * NH + h) * D;
                if let Some(r) = rot {
                    for c in 0..D {
                        let mut s = 0.0f32;
                        for dd in 0..D {
                            s += orot[dd] * r[kv][dd * D + c];
                        }
                        out[od + c] = s;
                    }
                } else {
                    out[od..od + D].copy_from_slice(&orot);
                }
            }
        }
    }
    out
}

fn metrics(out: &[f32], dense: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = out.len() / D;
    let mut err = vec![0.0f32; n];
    let mut cos = vec![0.0f32; n];
    for i in 0..n {
        let a = &out[i * D..i * D + D];
        let b = &dense[i * D..i * D + D];
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut dotp = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for c in 0..D {
            let da = a[c] as f64 - b[c] as f64;
            num += da * da;
            den += (b[c] as f64) * (b[c] as f64);
            dotp += a[c] as f64 * b[c] as f64;
            na += (a[c] as f64) * (a[c] as f64);
            nb += (b[c] as f64) * (b[c] as f64);
        }
        err[i] = (num / den.max(1e-300)).sqrt() as f32;
        cos[i] = (dotp / (na * nb).sqrt().max(1e-300)) as f32;
    }
    (err, cos)
}

#[derive(Clone, Copy, Default)]
struct Summ {
    mean: f64,
    cos: f64,
    p90: f64,
    p99: f64,
    worst: f64,
    worst_t: usize,
    worst_h: usize,
}

fn summ(err: &[f32], cos: &[f32]) -> Summ {
    let mut e: Vec<f32> = err.to_vec();
    let n = e.len();
    let wi = (0..n).max_by(|&a, &b| e[a].partial_cmp(&e[b]).unwrap()).unwrap();
    e.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i90 = ((n - 1) as f64 * 0.90).round() as usize;
    let i99 = ((n - 1) as f64 * 0.99).round() as usize;
    Summ {
        mean: err.iter().map(|&x| x as f64).sum::<f64>() / n as f64,
        cos: cos.iter().map(|&x| x as f64).sum::<f64>() / n as f64,
        p90: 100.0 * e[i90] as f64,
        p99: 100.0 * e[i99] as f64,
        worst: 100.0 * e[n - 1] as f64,
        worst_t: wi / NH,
        worst_h: wi % NH,
    }
}

fn mse_rel(a: &[f32], b: &[f32], n: usize) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n * D {
        let t = a[i] as f64 - b[i] as f64;
        num += t * t;
        den += (b[i] as f64) * (b[i] as f64);
    }
    (num / den.max(1e-300)).sqrt()
}

fn unrot_all(vrot: &[f32], rot: &[Vec<f32>], nmax: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; NKV * nmax * D];
    for h in 0..NKV {
        let y: Vec<f64> = vrot[h * nmax * D..(h + 1) * nmax * D]
            .iter().map(|&x| x as f64).collect();
        let x = unrotate(&y, nmax, &rot[h]);
        out[h * nmax * D..(h + 1) * nmax * D].copy_from_slice(&x);
    }
    out
}

// Append this before fn main in v3-test.rs
fn check_v3(path: &Path, f32_path: Option<&Path>, dump_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let b = std::fs::read(path)?;
    if b.len() < 32 || &b[0..8] != b"V3KV0001" { panic!("{}: not a v3 file", path.display()); }
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    let n_keys = u(16);
    let keycap = u(20);
    let noff = u(24);
    let blob_bytes = u(28);
    let blob = &b[32..32 + blob_bytes];
    let vrows = &b[32 + blob_bytes..];
    assert_eq!(vrows.len(), NKV * n_keys * V3_ROW);
    let r16 = |o: usize| f16_to_f32(u16::from_le_bytes([blob[o], blob[o + 1]]));
    let mut fits = Vec::new();
    let mut vrot = vec![0.0f32; NKV * n_keys * D];
    for h in 0..NKV {
        let so = h * SIDE_HEAD_BYTES;
        let mut r = vec![0.0f32; D * D];
        for i in 0..D * D { r[i] = r16(so + i * 2); }
        let mut base = vec![[0.0f32; 4]; D];
        for d in 0..D { for k in 0..4 { base[d][k] = r16(so + 32768 + d * 8 + k * 2); } }
        let mut mask = [0u32; 4];
        for w in 0..4 {
            mask[w] = u32::from_le_bytes(blob[so + 33792 + w * 4..so + 33792 + w * 4 + 4].try_into().unwrap());
        }
        let mut plane = vec![[0.0f32; 4]; V3_PLANE_M];
        for i in 0..V3_PLANE_M { for k in 0..4 { plane[i][k] = r16(so + 33808 + i * 8 + k * 2); } }
        let mut key = vec![[0.0f32; 4]; D];
        for d in 0..D { for k in 0..4 { key[d][k] = r16(so + 34320 + d * 8 + k * 2); } }
        let hdr = so + 35344;
        let n_sel = u32::from_le_bytes(blob[hdr + 4..hdr + 8].try_into().unwrap()) as usize;
        let keybase = u32::from_le_bytes(blob[hdr + 8..hdr + 12].try_into().unwrap()) as usize;
        let offbase = u32::from_le_bytes(blob[hdr + 12..hdr + 16].try_into().unwrap()) as usize;
        // rows
        for j in 0..n_keys {
            let row = &vrows[(h * n_keys + j) * V3_ROW..(h * n_keys + j) * V3_ROW + V3_ROW];
            let y = &mut vrot[(h * n_keys + j) * D..(h * n_keys + j) * D + D];
            for d in 0..D {
                let byte = row[d / 4];
                y[d] = base[d][((byte >> (2 * (d % 4))) & 3) as usize];
                if ((mask[d / 32] >> (d % 32)) & 1) != 0 {
                    let idx = plane_rank(&mask, d);
                    let pb = row[32 + idx / 4];
                    y[d] += plane[idx][((pb >> (2 * (idx % 4))) & 3) as usize];
                }
            }
        }
        // sparse key plane
        let koff = SIDE_U32 * 4 + keybase * 4;
        let poff = (SIDE_U32 + 8 * keycap + 8 * noff) * 4 + keybase * 32;
        for i in 0..n_sel {
            let k = u32::from_le_bytes(blob[koff + i * 4..koff + i * 4 + 4].try_into().unwrap()) as usize;
            if k >= n_keys { continue; }
            let prow = &blob[poff + i * 32..poff + i * 32 + 32];
            let y = &mut vrot[(h * n_keys + k) * D..(h * n_keys + k) * D + D];
            for d in 0..D {
                let pb = prow[d / 4];
                y[d] += key[d][((pb >> (2 * (d % 4))) & 3) as usize];
            }
        }
        fits.push(r);
        eprintln!("head {h}: n_keys {n_keys} n_sel {n_sel} keycap {keycap} noff {noff}");
    }
    if let Some(fp) = f32_path {
        let f = std::fs::read(fp)?;
        assert_eq!(&f[0..8], b"V3F32001");
        let g = |o: usize| u32::from_le_bytes(f[o..o + 4].try_into().unwrap()) as usize;
        let nf = g(16);
        
        let n = nf.min(n_keys);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for h in 0..NKV {
            let y: Vec<f64> = vrot[h * n_keys * D..h * n_keys * D + n * D]
                .iter().map(|&x| x as f64).collect();
            let x = unrotate(&y, n, &fits[h]);
            for j in 0..n {
                for d in 0..D {
                    let o = 40 + (h * nf + j) * 128 * 4 + d * 4;
                    let src = f32::from_le_bytes(f[o..o + 4].try_into().unwrap()) as f64;
                    let d0 = x[j * D + d] as f64 - src;
                    num += d0 * d0;
                    den += src * src;
                }
            }
        }
        eprintln!("V3 vs f32 capture: relative Frobenius {:.5} (n={n})", (num / den).sqrt());
    }
    // attention on the layer-5 dump
    let d = load_dump(dump_dir);
    let n = d.nmax.min(n_keys);
    let mut vd = vec![0.0f32; NKV * n * D];
    for h in 0..NKV { vd[h * n * D..(h + 1) * n * D].copy_from_slice(&vrot[h * n_keys * D..h * n_keys * D + n * D]); }
    let dense = attn_pass(&d, &d.k, &d.v, None);
    let kq4 = q_blk32(&d.k, d.nmax, 4);
    let outv = attn_pass(&d, &d.k, &vd, Some(&fits));
    let (ev, cv) = metrics(&outv, &dense);
    let sv = summ(&ev, &cv);
    let outj = attn_pass(&d, &kq4, &vd, Some(&fits));
    let (ej, cj) = metrics(&outj, &dense);
    let sj = summ(&ej, &cj);
    eprintln!("V3 file {}: {} keys", path.display(), n_keys);
    eprintln!("  V only : mean {:.3}%  p99 {:.3}  worst {:.3} (t{},h{})",
        100.0 * sv.mean, sv.p99, sv.worst, sv.worst_t, sv.worst_h);
    eprintln!("  JOINT  : mean {:.4}%  cos {:.7}  p90 {:.3}  p99 {:.3}  worst {:.3} (t{},h{})",
        100.0 * sj.mean, sj.cos, sj.p90, sj.p99, sj.worst, sj.worst_t, sj.worst_h);
    Ok(())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut dump_dir = PathBuf::from("../results/raw/kv16-16k/dump");
    let mut out_dir = PathBuf::from("../results/raw/v3-build");
    let mut check = None;
    let mut f32p = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dump" => dump_dir = PathBuf::from(args.next().unwrap()),
            "--out" => out_dir = PathBuf::from(args.next().unwrap()),
            "--check-v3" => check = Some(PathBuf::from(args.next().unwrap())),
            "--f32" => f32p = Some(PathBuf::from(args.next().unwrap())),
            _ => panic!("unknown arg {a}"),
        }
    }
    if let Some(c) = check {
        check_v3(&c, f32p.as_deref(), &dump_dir).unwrap();
        return;
    }
    fs::create_dir_all(&out_dir).unwrap();
    let mut log = String::new();
    macro_rules! say { ($($t:tt)*) => {{ let s = format!($($t)*); println!("{s}"); log.push_str(&s); log.push('\n'); }} }

    let t0 = Instant::now();
    let d = load_dump(&dump_dir);
    say!("dump il={} nt={} n_kv_tensor={} nmax={} scale={:.10}",
        d.il, d.nt, d.nkv_t, d.nmax, d.scale);
    say!("mask contiguous prefix: yes   idx range {}..{}",
        d.idx.iter().min().unwrap(), d.idx.iter().max().unwrap());

    let dense = attn_pass(&d, &d.k, &d.v, None);
    let dense_rms = (dense.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / dense.len() as f64).sqrt();
    say!("dense reference: rms|out| {:.4}  [{:.1}s]", dense_rms, t0.elapsed().as_secs_f64());
    if (dense_rms - 0.6487).abs() > 5e-4 {
        say!("  WARN: dense rms {:.4} != probe 0.6487; the harness is not reproducing the dump",
            dense_rms);
    }

    let kq4 = q_blk32(&d.k, d.nmax, 4);
    let vq4 = q_blk32(&d.v, d.nmax, 4);
    let out_q4 = attn_pass(&d, &kq4, &vq4, None);
    let (e_q4, c_q4) = metrics(&out_q4, &dense);
    let s0 = summ(&e_q4, &c_q4);
    say!("q4 joint: mean {:.4}%  cos {:.7}  p90 {:.3}  p99 {:.3}  worst {:.3} (t{},h{})",
        100.0 * s0.mean, s0.cos, s0.p90, s0.p99, s0.worst, s0.worst_t, s0.worst_h);
    say!("  (published 8.1395 / 0.9966217 / 13.291 / 21.374 / 42.990 (62,11))");
    if (100.0 * s0.mean - 8.1395).abs() > 0.02
        || (s0.worst - 42.990).abs() > 0.02
        || (s0.worst_t, s0.worst_h) != (62, 11)
    {
        say!("  WARN: q4 control does not reproduce the probe; stop and fix the harness");
    }

    let fit_idx: Vec<usize> = (0..d.nmax).step_by(8).collect();
    let mut v3 = Vec::new(); // (label, rotated basis rows, rotation)
    let mut v3_exact = vec![0.0f32; NKV * d.nmax * D];
    let mut v3_q4 = vec![0.0f32; NKV * d.nmax * D];
    let mut v3_cal = vec![0.0f32; NKV * d.nmax * D];
    let mut v3_f16 = vec![0.0f32; NKV * d.nmax * D];
    let mut rot_exact = Vec::new();
    let mut rot_q4 = Vec::new();
    let mut rot_f16 = Vec::new();
    let mut nsel_exact = 0usize;
    let mut nsel_cal = 0usize;
    let mut roundtrip_max = 0.0f32;

    for h in 0..NKV {
        let src = &d.v[h * d.nmax * D..(h + 1) * d.nmax * D];
        let (fit, codes, pcode, kcode) = fit_head(src, d.nmax, &fit_idx, 0.05, TableFmt::Exact);
        // Container round-trip: pack/unpack, decode from the bytes alone.
        let mut rec = decode_rows(&fit, d.nmax, &codes, &pcode);
        for j in 0..d.nmax {
            let cb = pack2(&codes[j * D..j * D + D], D);
            let pb = pack2(&pcode[j * V3_PLANE_M..j * V3_PLANE_M + V3_PLANE_M], V3_PLANE_M);
            let cu = unpack2(&cb, D);
            let pu = unpack2(&pb, V3_PLANE_M);
            for c in 0..D {
                assert_eq!(cu[c], codes[j * D + c]);
            }
            for c in 0..V3_PLANE_M {
                assert_eq!(pu[c], pcode[j * V3_PLANE_M + c]);
            }
            // decode from the packed bytes and compare to the base+plane only
            let mut y = vec![0.0f64; D];
            for c in 0..D { y[c] = fit.base[c][cu[c] as usize] as f64; }
            for (i, &c) in fit.cols.iter().enumerate() {
                y[c] += fit.plane[i][pu[i] as usize] as f64;
            }
            for c in 0..D {
                let t = (y[c] - rec[j * D + c]).abs() as f32;
                roundtrip_max = roundtrip_max.max(t);
            }
        }
        add_key_plane(&fit, &mut rec, &fit.sel, &kcode);
        for i in 0..d.nmax * D { v3_exact[h * d.nmax * D + i] = rec[i] as f32; }
        nsel_exact += fit.sel.len();
        rot_exact.push(fit.r.clone());

        // post-hoc q4 converter: fit and encode the q4-dequant V
        let srcq = &vq4[h * d.nmax * D..(h + 1) * d.nmax * D];
        let (fitq, cq, pq, kq) = fit_head(srcq, d.nmax, &fit_idx, 0.05, TableFmt::Exact);
        let mut recq = decode_rows(&fitq, d.nmax, &cq, &pq);
        add_key_plane(&fitq, &mut recq, &fitq.sel, &kq);
        for i in 0..d.nmax * D { v3_q4[h * d.nmax * D + i] = recq[i] as f32; }
        rot_q4.push(fitq.r.clone());

        // q4-calibrated tables, exact V rows written at prefill time
        let (cc, pc, sel, kc) = encode_with_fit(&fitq, src, d.nmax);
        let mut reccal = decode_rows(&fitq, d.nmax, &cc, &pc);
        add_key_plane(&fitq, &mut reccal, &sel, &kc);
        for i in 0..d.nmax * D { v3_cal[h * d.nmax * D + i] = reccal[i] as f32; }
        nsel_cal += sel.len();

        // every table entry f16 (the engine's storage)
        let (fitf, cf, pf, kf) = fit_head(src, d.nmax, &fit_idx, 0.05, TableFmt::F16);
        let mut recf = decode_rows(&fitf, d.nmax, &cf, &pf);
        add_key_plane(&fitf, &mut recf, &fitf.sel, &kf);
        for i in 0..d.nmax * D { v3_f16[h * d.nmax * D + i] = recf[i] as f32; }
        rot_f16.push(fitf.r.clone());
        let _ = fit;
    }
    v3.push(("exact-fit / exact (probe arm)", v3_exact.clone(), rot_exact.clone()));
    v3.push(("q4-fit / q4 (post-hoc converter)", v3_q4.clone(), rot_q4.clone()));
    v3.push(("q4-calibrated / exact write", v3_cal.clone(), rot_q4.clone()));
    v3.push(("exact-fit / f16 tables (engine)", v3_f16.clone(), rot_f16.clone()));

    say!("container: 48 B codes/row (32 base + 16 plane), {} B side/head; key planes {} keys/head (exact), {} (q4-cal)",
        SIDE_HEAD_BYTES, nsel_exact / NKV, nsel_cal / NKV);
    say!("  pack/unpack round-trip decode max|d| = {:.2e}", roundtrip_max);
    say!("  bytes/key/head at {} keys: {:.3} (codes+list), {:.3} incl side",
        500_114, 48.0 + 0.05 * 32.0 + 0.05 * 4.0,
        48.0 + 0.05 * 32.0 + 0.05 * 4.0 + SIDE_HEAD_BYTES as f64 / 500_114.0);
    say!("  bytes/key/head at {} keys: {:.3} (codes+list), {:.3} incl side",
        d.nmax, 48.0 + 0.05 * 32.0 + 0.05 * 4.0,
        48.0 + 0.05 * 32.0 + 0.05 * 4.0 + SIDE_HEAD_BYTES as f64 / d.nmax as f64);

    for (name, vrot, rot) in &v3 {
        let outv = attn_pass(&d, &d.k, vrot, Some(rot));
        let (ev, cv) = metrics(&outv, &dense);
        let sv = summ(&ev, &cv);
        let outj = attn_pass(&d, &kq4, vrot, Some(rot));
        let (ej, cj) = metrics(&outj, &dense);
        let sj = summ(&ej, &cj);
        say!("\n{}", name);
        say!("  V only : mean {:.3}%  p99 {:.3}  worst {:.3} (t{},h{})",
            100.0 * sv.mean, sv.p99, sv.worst, sv.worst_t, sv.worst_h);
        say!("  JOINT  : mean {:.4}%  cos {:.7}  p90 {:.3}  p99 {:.3}  worst {:.3} (t{},h{})",
            100.0 * sj.mean, sj.cos, sj.p90, sj.p99, sj.worst, sj.worst_t, sj.worst_h);
        let pass = |v: f64, r: f64| if v <= r { "PASS" } else { "FAIL" };
        say!("  gate vs q4: mean {}  p99 {}  worst {}",
            pass(sj.mean, s0.mean), pass(sj.p99, s0.p99), pass(sj.worst, s0.worst));
        say!("  (t62,h11): V-only {:.3}%  joint {:.3}%",
            100.0 * ev[62 * NH + 11], 100.0 * ej[62 * NH + 11]);
    }

    // Dequant accuracy vs the exact V, unrotated.
    let u_exact = unrot_all(&v3_exact, &rot_exact, d.nmax);
    let u_q4 = unrot_all(&v3_q4, &rot_q4, d.nmax);
    let u_cal = unrot_all(&v3_cal, &rot_q4, d.nmax);
    say!("\nV dequant relative Frobenius error vs exact V (unrotated):");
    say!("  q4 (72 B)          {:.4}", mse_rel(&vq4, &d.v, NKV * d.nmax));
    say!("  v3 exact-fit       {:.4}", mse_rel(&u_exact, &d.v, NKV * d.nmax));
    say!("  v3 q4-fit          {:.4}", mse_rel(&u_q4, &d.v, NKV * d.nmax));
    say!("  v3 q4-cal/exact    {:.4}", mse_rel(&u_cal, &d.v, NKV * d.nmax));

    say!("\nper-key V dequant rel error (unrotated, ||vhat-v|| / ||v||):");
    say!("  key       q4      v3exact   q4fit");
    for &j in &[0usize, 1, 2, 3, 11, 4907, 9979, 14504, 16000, 16107] {
        if j >= d.nmax { continue; }
        let mut eq = 0.0f64;
        let mut ee = 0.0f64;
        let mut ef = 0.0f64;
        let mut den = 0.0f64;
        for h in 0..NKV {
            for c in 0..D {
                let i = (h * d.nmax + j) * D + c;
                let v = d.v[i] as f64;
                eq += (vq4[i] as f64 - v).powi(2);
                ee += (u_exact[i] as f64 - v).powi(2);
                ef += (u_q4[i] as f64 - v).powi(2);
                den += v * v;
            }
        }
        say!("  {j:5}  {:7.4}   {:7.4}   {:7.4}", (eq / den).sqrt(), (ee / den).sqrt(), (ef / den).sqrt());
    }
    let mut per_key = vec![(0.0f64, 0usize); d.nmax];
    for j in 0..d.nmax {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for h in 0..NKV {
            for c in 0..D {
                let i = (h * d.nmax + j) * D + c;
                num += (u_exact[i] as f64 - d.v[i] as f64).powi(2);
                den += (d.v[i] as f64).powi(2);
            }
        }
        per_key[j] = ((num / den.max(1e-300)).sqrt(), j);
    }
    per_key.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    say!("  worst v3 keys: {:?}", &per_key[..5]);

    // Fold gate: the unrotated reconstruction path must equal rotate-on-output.
    let out_rot = attn_pass(&d, &kq4, &v3_exact, Some(&rot_exact));
    let out_flat = attn_pass(&d, &kq4, &u_exact, None);
    let (_, cf) = metrics(&out_flat, &out_rot);
    let maxd = out_flat.iter().zip(&out_rot).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    say!("\nfold gate: cos {:.12}  max|d| {:.2e}",
        cf.iter().map(|&x| x as f64).sum::<f64>() / cf.len() as f64, maxd);

    say!("\nwall {:.1} s", t0.elapsed().as_secs_f64());
    let mut f = fs::File::create(out_dir.join("v3-test.log")).unwrap();
    f.write_all(log.as_bytes()).unwrap();
    say!("wrote {}", out_dir.join("v3-test.log").display());
}
