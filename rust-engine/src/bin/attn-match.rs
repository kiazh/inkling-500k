// Attention Matching (arXiv 2602.16284) on a real 128K KV dump, CPU only.
//
// Two closed forms, ported onto our selection + store:
//   1. per-retained-key bias beta, ridge least squares against attention mass:
//        sum_{j in S} exp(s_ij + beta_j) = sum_{all j} exp(s_ij)
//   2. refit C_v by ridge least squares against the attention output:
//        min || A_S diag(x) C - Y_chunk ||^2 + lam || C - V_S ||^2,   x = exp(beta)
//
// The mass system is block separable over any partition of the key range, so it is
// fitted exactly per chunk. That is what makes t = 14k retained keys tractable: each
// chunk solve is ~30 x 30 with 10^4 equations behind it.
//
// Reference queries come from a continuation pass: the same 128K document plus ~58K
// tokens after it. Every continuation token sees all 128K keys, and every key is at
// distance >= 1024, so the distance-bucket bias is one constant and cancels inside the
// target softmax.
//
// usage: attn-match <dump-dir> [out-dir]
use std::env;
use std::fs;
use std::io::{Read, Seek, SeekFrom};

const NKV: usize = 8;
const NH: usize = 24;
const DIM: usize = 128;
const B_KEY: f64 = 160.0;

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        let v = (m as f32) * 2.0f32.powi(-24);
        return if sign == 1 { -v } else { v };
    }
    if e == 0x1f {
        return f32::NAN;
    }
    let v = (1.0 + (m as f32) / 1024.0) * 2.0f32.powi(e as i32 - 15);
    if sign == 1 { -v } else { v }
}
fn deq_block(src: &[u8], out: &mut [f32]) {
    let d = half_to_f32(u16::from_le_bytes([src[0], src[1]]));
    for j in 0..16 {
        let b = src[2 + j];
        out[j] = ((b & 0x0F) as i32 - 8) as f32 * d;
        out[j + 16] = ((b >> 4) as i32 - 8) as f32 * d;
    }
}

#[inline]
fn dot128(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    for i in (0..128).step_by(8) {
        for u in 0..8 {
            s[u] += a[i + u] * b[i + u];
        }
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}
#[inline]
fn acc1(v: &[f32], w: f32, o: &mut [f32; DIM]) {
    for i in (0..DIM).step_by(8) {
        for u in 0..8 {
            o[i + u] += w * v[i + u];
        }
    }
}
#[inline]
fn exp2_poly(f: f32) -> f32 {
    1.0 + f * (6.931_471_8e-1
        + f * (2.402_265_1e-1
            + f * (5.550_363_6e-2 + f * (9.618_129e-3 + f * (1.333_355_8e-3 + f * 1.540_353e-4)))))
}
#[inline]
fn fexp(x: f32) -> f32 {
    if x < -60.0 {
        return 0.0;
    }
    let t = x * 1.442_695_040_888_963_4;
    let n = t.floor();
    let f = t - n;
    f32::from_bits((n as i32 + 127) as u32 * 0x0080_0000) * exp2_poly(f)
}
fn quality(sparse: &[f32; DIM], stot: f64, dense: &[f32; DIM]) -> f64 {
    let sinv = 1.0 / stot as f32;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for d in 0..DIM {
        let a = sparse[d] * sinv;
        let b = dense[d];
        num += ((a - b) as f64).powi(2);
        den += (b as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}
fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[(((s.len() - 1) as f64) * p).round() as usize]
}
fn solve_spd(a: &mut [f64], n: usize, b: &mut [f64], nrhs: usize) -> bool {
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if s <= 1e-10 {
                    return false;
                }
                a[i * n + j] = s.sqrt();
            } else {
                a[i * n + j] = s / a[j * n + j];
            }
        }
    }
    for r in 0..nrhs {
        let col = &mut b[r * n..(r + 1) * n];
        for i in 0..n {
            let mut s = col[i];
            for k in 0..i {
                s -= a[i * n + k] * col[k];
            }
            col[i] = s / a[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = col[i];
            for k in (i + 1)..n {
                s -= a[k * n + i] * col[k];
            }
            col[i] = s / a[i * n + i];
        }
    }
    true
}

struct Kv {
    scale: f32,
    a: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    bias: Vec<f32>, // [head][bucket 0..=1024]
}
#[inline]
fn bucket_bias(bias: &[f32], head: usize, pos: i64, j: usize) -> f32 {
    let d = pos - j as i64;
    let b = if d > 1024 { 1024 } else if d < 0 { 0 } else { d as usize };
    bias[head * 1025 + b]
}
fn load_kv(dir: &str, a: usize) -> Kv {
    let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
    let scale = meta
        .split_whitespace()
        .find_map(|t| t.strip_prefix("kq_scale="))
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let pick = |stem: &str| {
        let a = format!("{dir}/l5_{stem}.bin");
        if std::path::Path::new(&a).exists() { a } else { format!("{dir}/{stem}.bin") }
    };
    let kb = fs::read(pick("k")).expect("k");
    let vb = fs::read(pick("v")).expect("v");
    assert!(kb.len() >= a * NKV * 72, "k too short: {} {}", kb.len(), a * NKV * 72);
    assert_eq!(kb.len(), vb.len());
    let mut k = vec![0.0f32; NKV * a * DIM];
    let mut v = vec![0.0f32; NKV * a * DIM];
    for h in 0..NKV {
        for j in 0..a {
            let src = &kb[(j * NKV + h) * 72..][..72];
            let dst = &mut k[(h * a + j) * DIM..][..DIM];
            for b in 0..4 {
                deq_block(&src[b * 18..], &mut dst[b * 32..]);
            }
            let src = &vb[(j * NKV + h) * 72..][..72];
            let dst = &mut v[(h * a + j) * DIM..][..DIM];
            for b in 0..4 {
                deq_block(&src[b * 18..], &mut dst[b * 32..]);
            }
        }
    }
    let bias = {
        let b = fs::read(format!("{dir}/l5_bias.bin")).or_else(|_| fs::read(format!("{dir}/bias.bin")));
        match b {
            Ok(b) => {
                let mut v = vec![0.0f32; b.len() / 4];
                for i in 0..v.len() {
                    v[i] = f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                }
                v
            }
            Err(_) => vec![0.0f32; NKV * 3 * 1025],
        }
    };
    eprintln!("kv: a={a} scale={scale} {:.0} MB/tensor", (k.len() * 4) as f64 / 1e6);
    Kv { scale, a, k, v, bias }
}

fn load_qrows(dir: &str, a: usize, nrows: usize) -> (Vec<f32>, Vec<i64>, usize, i64) {
    let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
    let end_pos: i64 = meta
        .split_whitespace()
        .find_map(|t| t.strip_prefix("end_pos="))
        .and_then(|v| v.parse().ok())
        .unwrap_or(-1);
    let qidx = format!("{dir}/l5_qrows.txt");
    if !std::path::Path::new(&qidx).exists() {
        // single-shot dump (one ubatch): 128 rows at the end of the prompt
        let qb = {
            let b = fs::read(format!("{dir}/q.bin")).expect("q.bin");
            let mut v = vec![0.0f32; b.len() / 4];
            for i in 0..v.len() {
                v[i] = f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
            }
            v
        };
        let nt = qb.len() / (NH * DIM);
        let nkv = meta
            .split_whitespace()
            .find_map(|t| t.strip_prefix("n_kv="))
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(nt as i64);
        let pos: Vec<i64> = (0..nt).map(|i| nkv - nt as i64 + i as i64).collect();
        eprintln!("qrows: single-shot dump, {nt} rows, positions {}..{}", pos[0], pos[nt - 1]);
        return (qb, pos, nt, nkv - 1);
    }
    let txt = fs::read_to_string(&qidx).expect("qrows index");
    let mut all: Vec<i64> = Vec::new();
    for line in txt.lines() {
        let f: Vec<i64> = line.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        if f.len() != 3 {
            continue;
        }
        for r in 0..f[0] {
            all.push(f[2] + r);
        }
    }
    let gtotal = all.len();
    let lo = a as i64 + 1024;
    let cand: Vec<(usize, i64)> = all
        .iter()
        .enumerate()
        .filter(|(_, &p)| p >= lo)
        .map(|(i, &p)| (i, p))
        .collect();
    assert!(!cand.is_empty(), "no continuation rows at pos >= {lo}");
    let stride = (cand.len() / nrows).max(1);
    let sel: Vec<(usize, i64)> = cand.iter().step_by(stride).take(nrows).copied().collect();
    let mut f = fs::File::open(format!("{dir}/l5_qrows.bin")).expect("qrows bin");
    let mut q = vec![0.0f32; sel.len() * NH * DIM];
    let mut buf = vec![0u8; NH * DIM * 4];
    for (i, &(gi, _)) in sel.iter().enumerate() {
        f.seek(SeekFrom::Start((gi * NH * DIM * 4) as u64)).unwrap();
        f.read_exact(&mut buf).unwrap();
        for k in 0..NH * DIM {
            q[i * NH * DIM + k] =
                f32::from_le_bytes([buf[4 * k], buf[4 * k + 1], buf[4 * k + 2], buf[4 * k + 3]]);
        }
    }
    eprintln!(
        "qrows: {gtotal} dumped, {} at pos>={lo}, {} sampled (stride {stride}), last pos {}",
        cand.len(),
        sel.len(),
        sel.last().map(|x| x.1).unwrap_or(-1)
    );
    (q, sel.iter().map(|x| x.1).collect(), gtotal, end_pos)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-match <dump-dir> [out-dir]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let outdir = args.get(2).cloned().unwrap_or_else(|| ".".into());
    fs::create_dir_all(&outdir).ok();
    let geti = |k: &str, d: usize| env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let getf = |k: &str, d: f64| env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);

    let a_keys = geti("TARGET_KEYS", 0);
    assert!(a_keys > 0, "TARGET_KEYS required");
    let nrows = geti("NROWS", 24000);
    let chunk = geti("CHUNK", 256);
    let lam_b = getf("LAMBDA_B", 1e-2);
    let lam_v = getf("LAMBDA_V", 1e-2);
    let unions: Vec<f64> = env::var("UNIONS")
        .unwrap_or_else(|_| "0.12,0.10,0.08,0.06,0.05,0.04".into())
        .split(',')
        .filter_map(|s| s.parse().ok())
        .collect();
    let perq_f: Vec<f64> = env::var("PERQ_F")
        .unwrap_or_else(|_| "0.03,0.04,0.05,0.06".into())
        .split(',')
        .filter_map(|s| s.parse().ok())
        .collect();
    let tail_lam = getf("TAIL_LAMBDA", 1.4);
    let perq_rows = geti("PERQ_ROWS", 2000);
    let fit_mod = geti("FIT_MOD", 5);
    let fit_rem = geti("FIT_REM", 3);
    let fitcap = geti("FITCAP", usize::MAX);

    let (qq, pos, gtotal, end_pos) = load_qrows(dir, a_keys, nrows);
    let kv = load_kv(dir, a_keys);
    let n = pos.len();
    assert!(n >= 32, "need at least 32 reference queries, got {n}");

    let mut is_fit = vec![false; n];
    for i in 0..n {
        is_fit[i] = i % fit_mod < fit_rem;
    }
    let mut wfit = is_fit.clone();
    {
        let mut seen = 0usize;
        for i in 0..n {
            if wfit[i] {
                seen += 1;
                if seen > fitcap {
                    wfit[i] = false;
                }
            }
        }
    }
    let nfit = wfit.iter().filter(|&&x| x).count();
    let nhold = is_fit.iter().filter(|&&x| x).count();
    eprintln!(
        "rows: {n} (of {gtotal} dumped, end_pos {end_pos}), fit rows used {nfit} of {nhold} held-out-split rows, test {}",
        n - nhold
    );

    let nch = a_keys.div_ceil(chunk);

    let umax = unions.iter().cloned().fold(0.0f64, f64::max);
    let tmax = ((umax * a_keys as f64).round() as usize).max(8).min(a_keys);
    let selmode = env::var("SEL").unwrap_or_else(|_| "mass".into());

    // ---------------- selection: aggregated attention mass over a fit-row sample
    // selection always uses the full held-out-split row set, never FITCAP, so the
    // learning curve changes only the fit and not the retained set
    let nsel = (nhold / 8).max(64).min(nhold);
    let sel_rows: Vec<usize> = (0..n)
        .filter(|&i| is_fit[i])
        .step_by((nhold / nsel).max(1))
        .take(nsel)
        .collect();
    let mut mass = vec![0.0f64; NKV * 3 * a_keys];
    let mut freq = vec![0.0f64; NKV * 3 * a_keys];
    let topk = tmax;
    {
        let mut parts: Vec<(&mut [f64], &mut [f64])> =
            mass.chunks_mut(3 * a_keys).zip(freq.chunks_mut(3 * a_keys)).collect();
        std::thread::scope(|s| {
            for (h, (mh, fh)) in parts.iter_mut().enumerate() {
                let sel_rows = &sel_rows;
                let qq = &qq;
                let kvk = &kv.k;
                let kvb = &kv.bias;
                let posr = &pos;
                let scale = kv.scale;
                s.spawn(move || {
                    let mut sbuf = vec![0.0f32; a_keys];
                    for &ri in sel_rows.iter() {
                        for j3 in 0..3 {
                            let qh = &qq[(ri * NH + h * 3 + j3) * DIM..][..DIM];
                            let kb = &kvk[h * a_keys * DIM..][..a_keys * DIM];
                            let mut mx = f32::NEG_INFINITY;
                            let p = posr[ri];
                            let head = h * 3 + j3;
                            for j in 0..a_keys {
                                let x = scale * dot128(&kb[j * DIM..][..DIM], qh)
                                    + bucket_bias(kvb, head, p, j);
                                sbuf[j] = x;
                                if x > mx {
                                    mx = x;
                                }
                            }
                            let off = j3 * a_keys;
                            // normalise per query: summing raw exp(s-max) is dominated by
                            // diffuse queries, and then the set is tuned to the wrong ones
                            let mut z = 0.0f64;
                            for j in 0..a_keys {
                                z += fexp(sbuf[j] - mx) as f64;
                            }
                            let iz = 1.0 / z.max(1e-30);
                            for j in 0..a_keys {
                                mh[off + j] += fexp(sbuf[j] - mx) as f64 * iz;
                            }
                            // frequency of being in this query's top-t
                            let mut ord: Vec<u32> = (0..a_keys as u32).collect();
                            ord.select_nth_unstable_by(topk - 1, |&a, &b| {
                                sbuf[b as usize].partial_cmp(&sbuf[a as usize]).unwrap()
                            });
                            ord.truncate(topk);
                            for &j in ord.iter() {
                                fh[off + j as usize] += 1.0;
                            }
                        }
                    }
                });
            }
        });
    }
    // union score per kv head = sum of the 3 query heads' masses
    let mut urank: Vec<Vec<u32>> = Vec::with_capacity(NKV);
    for h in 0..NKV {
        let mut sc = vec![0.0f64; a_keys];
        for j3 in 0..3 {
            for j in 0..a_keys {
                let m = mass[(h * 3 + j3) * a_keys + j];
                let f = freq[(h * 3 + j3) * a_keys + j];
                sc[j] += if selmode == "freq" { f * 1e6 + m } else { m };
            }
        }
        // mass is the primary key; the tie-break is the value itself, so nothing to do
        let mut idx: Vec<u32> = (0..a_keys as u32).collect();
        idx.sort_unstable_by(|&x, &y| sc[y as usize].partial_cmp(&sc[x as usize]).unwrap());
        urank.push(idx);
    }
    eprintln!("selection: {tmax} keys/head at union {umax} mode={selmode}");

    // retained union list per head in rank order, with chunk and local key
    let mut rk: Vec<Vec<u32>> = Vec::new();
    let mut rl: Vec<Vec<u32>> = Vec::new();
    let mut cids: Vec<Vec<Vec<u32>>> = Vec::new(); // [head][chunk] -> rank positions
    for h in 0..NKV {
        let r = &urank[h];
        let cv: Vec<u32> = r.iter().take(tmax).map(|&k| (k as usize / chunk) as u32).collect();
        let lv: Vec<u32> = r.iter().take(tmax).map(|&k| (k as usize % chunk) as u32).collect();
        let mut cc = vec![Vec::<u32>::new(); nch];
        for (g, &c) in cv.iter().enumerate() {
            cc[c as usize].push(g as u32);
        }
        rk.push(cv);
        rl.push(lv);
        cids.push(cc);
    }
    // chunk means of K and V for the per-query tail arms
    let mut ksum = vec![0.0f32; NKV * nch * DIM];
    let mut vsum = vec![0.0f32; NKV * nch * DIM];
    let mut ccnt = vec![0.0f32; NKV * nch];
    for h in 0..NKV {
        for c in 0..nch {
            let lo = c * chunk;
            let hi = ((c + 1) * chunk).min(a_keys);
            let base = (h * nch + c) * DIM;
            for j in lo..hi {
                for d in 0..DIM {
                    ksum[base + d] += kv.k[h * a_keys * DIM + j * DIM + d];
                    vsum[base + d] += kv.v[h * a_keys * DIM + j * DIM + d];
                }
            }
            ccnt[h * nch + c] = (hi - lo) as f32;
        }
    }

    // ---------------- streaming pass over reference queries
    let mut dense: Vec<Vec<f32>> = (0..NKV).map(|_| vec![0.0f32; n * 3 * DIM]).collect();
    let mut zsum: Vec<Vec<f64>> = (0..NKV).map(|_| vec![0.0f64; n * 3]).collect();
    let mut gram: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut xty: Vec<Vec<Vec<f64>>> = Vec::new();
    let mut atm: Vec<Vec<Vec<f64>>> = Vec::new();
    for h in 0..NKV {
        let mut g = Vec::new();
        let mut xy = Vec::new();
        let mut at = Vec::new();
        for c in 0..nch {
            let t = cids[h][c].len();
            g.push(vec![0.0f64; t * t]);
            xy.push(vec![0.0f64; t * DIM]);
            at.push(vec![0.0f64; t]);
        }
        gram.push(g);
        xty.push(xy);
        atm.push(at);
    }

    let t0 = std::time::Instant::now();
    {
        let mut parts: Vec<(&mut Vec<f32>, &mut Vec<f64>, &mut Vec<Vec<f64>>, &mut Vec<Vec<f64>>, &mut Vec<Vec<f64>>)> =
            dense
                .iter_mut()
                .zip(zsum.iter_mut())
                .zip(gram.iter_mut())
                .zip(xty.iter_mut())
                .zip(atm.iter_mut())
                .map(|((((a, b), c), d), e)| (a, b, c, d, e))
                .collect();
        std::thread::scope(|s| {
            for (h, (dense_h, zsum_h, gram_h, xty_h, atm_h)) in parts.iter_mut().enumerate() {
                let qq = &qq;
                let is_fit = &wfit;
                let rl_h = &rl[h];
                let cids_h = &cids[h];
                let kvk = &kv.k[h * a_keys * DIM..][..a_keys * DIM];
                let kvv = &kv.v[h * a_keys * DIM..][..a_keys * DIM];
                let kvb = &kv.bias;
                let posr = &pos;
                let scale = kv.scale;
                s.spawn(move || {
                    let mut sbuf = vec![0.0f32; a_keys];
                    let mut ebuf = vec![0.0f32; a_keys];
                    let mut ybuf = [0.0f32; DIM];
                    let mut ev = vec![0.0f64; chunk];
                    for ri in 0..n {
                        for j3 in 0..3 {
                            let qh = &qq[(ri * NH + h * 3 + j3) * DIM..][..DIM];
                            let mut mx = f32::NEG_INFINITY;
                            let p = posr[ri];
                            let head = h * 3 + j3;
                            for j in 0..a_keys {
                                let x = scale * dot128(&kvk[j * DIM..][..DIM], qh)
                                    + bucket_bias(kvb, head, p, j);
                                sbuf[j] = x;
                                if x > mx {
                                    mx = x;
                                }
                            }
                            let mut z = 0.0f64;
                            for j in 0..a_keys {
                                let e = fexp(sbuf[j] - mx);
                                ebuf[j] = e;
                                z += e as f64;
                            }
                            let mut o = [0.0f32; DIM];
                            let fit = is_fit[ri];
                            for c in 0..nch {
                                let lo = c * chunk;
                                let hi = ((c + 1) * chunk).min(a_keys);
                                for x in ybuf.iter_mut() {
                                    *x = 0.0;
                                }
                                for j in lo..hi {
                                    acc1(&kvv[j * DIM..][..DIM], ebuf[j], &mut ybuf);
                                }
                                for x in 0..DIM {
                                    o[x] += ybuf[x];
                                }
                                if !fit {
                                    continue;
                                }
                                let cr = &cids_h[c];
                                let t = cr.len();
                                if t == 0 {
                                    continue;
                                }
                                let mut mc = 0.0f64;
                                for j in lo..hi {
                                    mc += ebuf[j] as f64;
                                }
                                for p in 0..t {
                                    ev[p] = ebuf[lo + rl_h[cr[p] as usize] as usize] as f64;
                                }
                                let g = &mut gram_h[c];
                                let xy = &mut xty_h[c];
                                let at = &mut atm_h[c];
                                for p in 0..t {
                                    at[p] += ev[p] * mc;
                                    for q in 0..t {
                                        g[p * t + q] += ev[p] * ev[q];
                                    }
                                    for x in 0..DIM {
                                        xy[p * DIM + x] += ev[p] * ybuf[x] as f64;
                                    }
                                }
                            }
                            let base = (ri * 3 + j3) * DIM;
                            for x in 0..DIM {
                                dense_h[base + x] = o[x] / z as f32;
                            }
                            zsum_h[ri * 3 + j3] = z;
                        }
                    }
                });
            }
        });
    }
    eprintln!("streaming pass: {:.1} s", t0.elapsed().as_secs_f64());

    // ---------------- fits, per union
    struct Fit {
        u: f64,
        t: usize,
        beta: Vec<Vec<f32>>, // [head][rank]
        cv: Vec<Vec<f32>>,   // [head][rank*DIM]
        babs: f64,
    }
    let mut fits: Vec<Fit> = Vec::new();
    for &u in &unions {
        let t_req = ((u * a_keys as f64).round() as usize).max(8).min(tmax);
        let mut beta: Vec<Vec<f32>> = Vec::with_capacity(NKV);
        let mut cvv: Vec<Vec<f32>> = Vec::with_capacity(NKV);
        let mut babs = 0.0f64;
        let mut bcnt = 0usize;
        for h in 0..NKV {
            let mut bh = vec![0.0f32; tmax];
            let _ = &bh;
            let mut chv = vec![0.0f32; tmax * DIM];
            let nf = nfit as f64;
            for c in 0..nch {
                let cr = &cids[h][c];
                let keep: Vec<usize> = (0..cr.len()).filter(|&p| (cr[p] as usize) < t_req).collect();
                let m = keep.len();
                if m == 0 {
                    continue;
                }
                let mat0 = &gram[h][c];
                let xy0 = &xty[h][c];
                let at0 = &atm[h][c];
                let tt = cr.len();
                let mut mat = vec![0.0f64; m * m];
                let mut x = vec![1.0f64; m];
                let mut rhs = vec![0.0f64; m];
                for (i, &p) in keep.iter().enumerate() {
                    for (j, &q) in keep.iter().enumerate() {
                        mat[i * m + j] = mat0[p * tt + q];
                    }
                    rhs[i] = at0[p];
                }
                // ridge relative to the Gram trace: an absolute ridge either freezes the
                // fit (lambda >> trace) or lets it run wild (lambda << trace)
                let mut tr = 0.0f64;
                for i in 0..m {
                    tr += mat[i * m + i];
                }
                let lam_b_eff = lam_b * tr / m as f64 + 1e-12;
                for i in 0..m {
                    mat[i * m + i] += lam_b_eff;
                    rhs[i] += lam_b_eff;
                }
                if solve_spd(&mut mat, m, &mut rhs, 1) {
                    for i in 0..m {
                        x[i] = rhs[i].clamp(1e-8, 1e6);
                    }
                }
                let mut mat2 = vec![0.0f64; m * m];
                let mut rhs2 = vec![0.0f64; m * DIM];
                for (i, &p) in keep.iter().enumerate() {
                    for (j, &q) in keep.iter().enumerate() {
                        mat2[i * m + j] = x[i] * mat0[p * tt + q] * x[j];
                    }
                    let key = c * chunk + rl[h][cr[p] as usize] as usize;
                    for d in 0..DIM {
                        rhs2[d * m + i] = x[i] * xy0[p * DIM + d];
                    }
                }
                let mut tr2 = 0.0f64;
                for i in 0..m {
                    tr2 += mat2[i * m + i];
                }
                let lam_v_eff = lam_v * tr2 / m as f64 + 1e-12;
                for i in 0..m {
                    mat2[i * m + i] += lam_v_eff;
                    for d in 0..DIM {
                        let key = c * chunk + rl[h][cr[keep[i]] as usize] as usize;
                        rhs2[d * m + i] += lam_v_eff * kv.v[h * a_keys * DIM + key * DIM + d] as f64;
                    }
                }
                if solve_spd(&mut mat2, m, &mut rhs2, DIM) {
                    for (i, &p) in keep.iter().enumerate() {
                        let g = cr[p] as usize;
                        let b = (x[i].ln()) as f32;
                        bh[g] = b;
                        babs += b.abs() as f64;
                        bcnt += 1;
                        for d in 0..DIM {
                            chv[g * DIM + d] = rhs2[d * m + i] as f32;
                        }
                    }
                }
            }
            beta.push(bh);
            cvv.push(chv);
        }
        fits.push(Fit { u, t: t_req, beta, cv: cvv, babs: babs / bcnt.max(1) as f64 });
    }


    // ---------------- evaluation on held-out rows
    let mut rows: Vec<String> = vec![
        "arm,union_target_pct,union_meas_pct,chunk,bytes_per_key,err_mean,err_p50,err_p90,err_p99,err_max,worst_head,n,mass_kept,beta_abs_mean".into(),
    ];
    let eval_rows: Vec<usize> = (0..n).filter(|&i| !is_fit[i]).collect();
    let mut errs: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); 3]; fits.len()];
    let mut worst_h = vec![vec![0usize; 3]; fits.len()];
    let mut worst_v = vec![vec![0.0f64; 3]; fits.len()];
    let mut mass_kept = vec![0.0f64; fits.len()];

    for &ri in eval_rows.iter() {
        for h in 0..NKV {
            let nret = rk[h].len();
            for j3 in 0..3 {
                let qh = &qq[(ri * NH + h * 3 + j3) * DIM..][..DIM];
                let mut sr = vec![0.0f32; nret];
                let mut mx = f32::NEG_INFINITY;
                for g in 0..nret {
                    let key = rk[h][g] as usize * chunk + rl[h][g] as usize;
                    let s = kv.scale * dot128(&kv.k[h * a_keys * DIM + key * DIM..][..DIM], qh)
                        + bucket_bias(&kv.bias, h * 3 + j3, pos[ri], key);
                    sr[g] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let dref: &[f32; DIM] =
                    (&dense[h][(ri * 3 + j3) * DIM..][..DIM]).try_into().unwrap();
                let zt = zsum[h][ri * 3 + j3].max(1e-30);
                for (fi, f) in fits.iter().enumerate() {
                    let mut o_fix = [0.0f32; DIM];
                    let mut o_beta = [0.0f32; DIM];
                    let mut o_am = [0.0f32; DIM];
                    let (mut sf, mut sb) = (0.0f64, 0.0f64);
                    for g in 0..f.t.min(nret) {
                        let key = rk[h][g] as usize * chunk + rl[h][g] as usize;
                        let e = fexp(sr[g] - mx) as f64;
                        let vs = &kv.v[h * a_keys * DIM + key * DIM..][..DIM];
                        sf += e;
                        acc1(vs, e as f32, &mut o_fix);
                        let eb = e * (f.beta[h][g] as f64).exp();
                        sb += eb;
                        acc1(vs, eb as f32, &mut o_beta);
                        acc1(&f.cv[h][g * DIM..][..DIM], eb as f32, &mut o_am);
                    }
                    let e1 = quality(&o_fix, sf.max(1e-30), dref);
                    let e2 = quality(&o_beta, sb.max(1e-30), dref);
                    let e3 = quality(&o_am, sb.max(1e-30), dref);
                    for (ai, e) in [e1, e2, e3].into_iter().enumerate() {
                        errs[fi][ai].push(e);
                        if e > worst_v[fi][ai] {
                            worst_v[fi][ai] = e;
                            worst_h[fi][ai] = h * 3 + j3;
                        }
                    }
                    if j3 == 0 {
                        mass_kept[fi] += sf / zt;
                    }
                }
            }
        }
    }
    let nq = errs.first().map(|x| x[0].len()).unwrap_or(0);
    for (fi, f) in fits.iter().enumerate() {
        let um = f.t as f64 / a_keys as f64;
        mass_kept[fi] /= (nq as f64 / 3.0).max(1.0);
        let names = ["fix", "beta", "am"];
        for ai in 0..3 {
            let mut v = errs[fi][ai].clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let bkey = if ai == 0 { um * B_KEY } else { um * (B_KEY + 6.0) };
            let babs = if ai == 0 { 0.0 } else { f.babs };
            rows.push(format!(
                "{},{:.2},{:.2},{chunk},{bkey:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{},{nq},{:.3},{babs:.4}",
                names[ai],
                100.0 * f.u,
                100.0 * um,
                mean(&v) * 100.0,
                pct(&v, 0.5) * 100.0,
                pct(&v, 0.9) * 100.0,
                pct(&v, 0.99) * 100.0,
                v.last().copied().unwrap_or(0.0) * 100.0,
                worst_h[fi][ai],
                mass_kept[fi],
            ));
            eprintln!(
                "{:<5} target={:5.2}% union={:5.2}% err={:6.3}% p90={:6.3}% p99={:6.3}% max={:6.3}% bkey={:6.2} mass={:.3}",
                names[ai],
                100.0 * f.u,
                100.0 * um,
                mean(&v) * 100.0,
                pct(&v, 0.9) * 100.0,
                pct(&v, 0.99) * 100.0,
                v.last().copied().unwrap_or(0.0) * 100.0,
                bkey,
                mass_kept[fi]
            );
        }
    }

    // ---------------- per-query control: exact top-f per query head, union over the
    // three heads, plus the single global tail vector with shrinkage lambda
    if perq_rows > 0 {
        let step = (eval_rows.len() / perq_rows).max(1);
        let sub: Vec<usize> = eval_rows.iter().step_by(step).copied().collect();
        let mut sc3 = vec![0.0f32; 3 * a_keys];
        let mut picked = vec![false; a_keys];
        for &ff in &perq_f {
            let kk = ((ff * a_keys as f64).ceil() as usize).max(1).min(a_keys);
            for tail in [false, true] {
                let mut v: Vec<f64> = Vec::new();
                let mut un_sum = 0.0f64;
                let mut un_cnt = 0usize;
                for &ri in sub.iter() {
                    for h in 0..NKV {
                        let mut mx = [f32::NEG_INFINITY; 3];
                        for j3 in 0..3 {
                            let qh = &qq[(ri * NH + h * 3 + j3) * DIM..][..DIM];
                            let off = j3 * a_keys;
                            for j in 0..a_keys {
                                let s =
                                    kv.scale * dot128(&kv.k[h * a_keys * DIM + j * DIM..][..DIM], qh)
                                        + bucket_bias(&kv.bias, h * 3 + j3, pos[ri], j);
                                sc3[off + j] = s;
                                if s > mx[j3] {
                                    mx[j3] = s;
                                }
                            }
                        }
                        let mut nsel = 0usize;
                        for j3 in 0..3 {
                            let off = j3 * a_keys;
                            let mut ord: Vec<u32> = (0..a_keys as u32).collect();
                            ord.select_nth_unstable_by(kk - 1, |&a, &b| {
                                sc3[off + b as usize].partial_cmp(&sc3[off + a as usize]).unwrap()
                            });
                            ord.truncate(kk);
                            for &j in ord.iter() {
                                if !picked[j as usize] {
                                    picked[j as usize] = true;
                                    nsel += 1;
                                }
                            }
                        }
                        un_sum += nsel as f64 / a_keys as f64;
                        un_cnt += 1;
                        for j3 in 0..3 {
                            let qh = &qq[(ri * NH + h * 3 + j3) * DIM..][..DIM];
                            let off = j3 * a_keys;
                            let mut o = [0.0f32; DIM];
                            let mut den = 0.0f64;
                            for j in 0..a_keys {
                                if picked[j] {
                                    let e = fexp(sc3[off + j] - mx[j3]) as f64;
                                    den += e;
                                    acc1(&kv.v[h * a_keys * DIM + j * DIM..][..DIM], e as f32, &mut o);
                                }
                            }
                            if tail {
                                for c in 0..nch {
                                    let lo = c * chunk;
                                    let hi = ((c + 1) * chunk).min(a_keys);
                                    let mut r = ccnt[h * nch + c];
                                    for j in lo..hi {
                                        if picked[j] {
                                            r -= 1.0;
                                        }
                                    }
                                    if r <= 0.0 {
                                        continue;
                                    }
                                    let kb = &ksum[(h * nch + c) * DIM..][..DIM];
                                    let ec = fexp(kv.scale * dot128(kb, qh) / ccnt[h * nch + c]
                                        + bucket_bias(&kv.bias, h * 3 + j3, pos[ri], c * chunk)
                                        - mx[j3])
                                        as f64
                                        * tail_lam;
                                    // residual = chunk V sum minus the picked part
                                    let mut res = [0.0f32; DIM];
                                    for d in 0..DIM {
                                        res[d] = vsum[(h * nch + c) * DIM + d];
                                    }
                                    for j in lo..hi {
                                        if picked[j] {
                                            for d in 0..DIM {
                                                res[d] -= kv.v[h * a_keys * DIM + j * DIM + d];
                                            }
                                        }
                                    }
                                    den += ec * r as f64;
                                    for d in 0..DIM {
                                        o[d] += ec as f32 * res[d];
                                    }
                                }
                            }
                            let dref: &[f32; DIM] =
                                (&dense[h][(ri * 3 + j3) * DIM..][..DIM]).try_into().unwrap();
                            v.push(quality(&o, den.max(1e-30), dref));
                        }
                        for j in 0..a_keys {
                            picked[j] = false;
                        }
                    }
                }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let um = un_sum / un_cnt.max(1) as f64;
                let bkey = um * B_KEY;
                rows.push(format!(
                    "perq{},,{:.2},{chunk},{bkey:.3},{:.4},{:.4},{:.4},{:.4},{:.4},0,{},0,0",
                    if tail { "+tail" } else { "" },
                    100.0 * um,
                    mean(&v) * 100.0,
                    pct(&v, 0.5) * 100.0,
                    pct(&v, 0.9) * 100.0,
                    pct(&v, 0.99) * 100.0,
                    v.last().copied().unwrap_or(0.0) * 100.0,
                    v.len()
                ));
                eprintln!(
                    "perq{:<5} f={:.3} union={:5.2}% err={:6.3}% p90={:6.3}% p99={:6.3}% max={:6.3}% bkey={:6.2} n={}",
                    if tail { "+tail" } else { "" },
                    ff,
                    100.0 * um,
                    mean(&v) * 100.0,
                    pct(&v, 0.9) * 100.0,
                    pct(&v, 0.99) * 100.0,
                    v.last().copied().unwrap_or(0.0) * 100.0,
                    bkey,
                    v.len()
                );
            }
        }
    }

    fs::write(format!("{outdir}/attn-match.csv"), rows.join("\n") + "\n").unwrap();
    eprintln!("wrote {outdir}/attn-match.csv");
}
