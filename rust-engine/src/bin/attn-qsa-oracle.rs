// Oracle-budget probe: how many keys does THIS model's attention actually need?
//
// Qwen3.8-Flash-Next's QSA reads 512 micro-blocks = 2,048 tokens per layer per
// query, chosen by a trained indexer. Our model (Inkling-2-Mini, 8 global layers
// of 48) was never trained for that. This binary measures the ceiling of any
// post-hoc selector: it ranks keys by the TRUE softmax mass (an oracle no learned
// scorer can beat) and reports the exact-softmax output error per head at a range
// of budgets.
//
// Arms:
//   shared   one key set for the whole layer (QSA's structure: one top-k per query)
//   blocks   same, but whole blocks of 4 cells (QSA's granularity)
//   perkv    one independent set per KV head (8x the bytes)
//   perhead  one independent set per query head (absolute ceiling)
//
// Error is ||sparse - dense|| / ||dense|| on the 128-dim attention output,
// renormalized over the read set: the same metric as docs/read-sparse.md.
//
// Usage: attn-qsa-oracle <dump-dir> [out-dir]
// CPU only.

#![allow(non_snake_case)]

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const QSA_BLOCK: usize = 4;
const BUDGETS: [usize; 8] = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];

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
        out[2 * j] = d * (((b & 0xF) as i32) - 8) as f32;
        out[2 * j + 1] = d * (((b >> 4) as i32) - 8) as f32;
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

/// Relative L2 error of the renormalized output over `set` against the dense output.
fn eval_set(set: &[u32], w: &[f32], vbase: &[f32], dense: &[f32; 128], nb: f64, tot: f64) -> (f64, f64) {
    let mut acc = [0.0f32; 128];
    let mut stot = 0.0f64;
    for &k in set {
        let k = k as usize;
        let p = w[k];
        stot += p as f64;
        let v = &vbase[k * 128..][..128];
        for d in 0..128 {
            acc[d] += p * v[d];
        }
    }
    if stot <= 0.0 {
        return (1.0, 0.0);
    }
    let inv = 1.0 / stot as f32;
    let mut num = 0.0f64;
    for d in 0..128 {
        let e = acc[d] as f64 * inv as f64 - dense[d] as f64;
        num += e * e;
    }
    ((num / nb).sqrt(), stot / tot)
}

struct Rec {
    /// [arm][budget][head] -> (err, captured)
    err: Vec<Vec<Vec<f64>>>,
    cap: Vec<Vec<Vec<f64>>>,
    n: usize,
}

const ARMS: usize = 5;
const A_SHARED: usize = 0;
const A_BLOCKS: usize = 1;
const A_PERKV: usize = 2;
const A_PERHEAD: usize = 3;
const A_PERKV_BLK: usize = 4;

fn process(
    t: usize,
    q: &[f32],
    bias: &[f32],
    idx: &[i32],
    kf32: &[f32],
    vf32: &[f32],
    valid: &[usize],
    nkv_t: usize,
    nmax: usize,
    scale: f32,
) -> Rec {
    let n = valid[t];
    let mut rec = Rec {
        err: vec![vec![vec![0.0; NH]; BUDGETS.len()]; ARMS],
        cap: vec![vec![vec![0.0; NH]; BUDGETS.len()]; ARMS],
        n,
    };
    let mut w = vec![vec![0.0f32; n]; NH];
    let mut tot = vec![0.0f64; NH];
    let mut dense = vec![[0.0f32; 128]; NH];
    let mut nb = vec![0.0f64; NH];
    let mut mass = vec![0.0f64; n];
    let mut masskv = vec![vec![0.0f64; n]; NKV];

    for kv in 0..NKV {
        let kbase = &kf32[kv * nmax * 128..kv * nmax * 128 + n * 128];
        let vbase = &vf32[kv * nmax * 128..kv * nmax * 128 + n * 128];
        for j3 in 0..3 {
            let h = kv * 3 + j3;
            let qh = &q[h * NQ + t * NQ * NH..][..NQ];
            let wh = &mut w[h];
            let mut m = f32::NEG_INFINITY;
            for j in 0..n {
                let b = bias[(idx[j + t * nkv_t] as usize) + 1025 * (h + NH * t)];
                let k = &kbase[j * 128..][..128];
                let mut s = scale * dot128(k, qh) + b;
                if !s.is_finite() {
                    s = -1e30;
                }
                wh[j] = s;
                m = m.max(s);
            }
            let mut tt = 0.0f64;
            for j in 0..n {
                let e = ((wh[j] - m) as f64).exp();
                wh[j] = e as f32;
                tt += e;
            }
            tot[h] = tt;
            let d = &mut dense[h];
            *d = [0.0; 128];
            for j in 0..n {
                let p = wh[j];
                if p == 0.0 {
                    continue;
                }
                let v = &vbase[j * 128..][..128];
                for dd in 0..128 {
                    d[dd] += p * v[dd];
                }
            }
            let inv = 1.0 / tt as f32;
            for dd in 0..128 {
                d[dd] *= inv;
            }
            nb[h] = d.iter().map(|x| (*x as f64).powi(2)).sum();
            for j in 0..n {
                let p = wh[j] as f64 / tt;
                mass[j] += p;
                masskv[kv][j] += p;
            }
        }
    }

    // layer-wide order by summed mass
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by(|&a, &b| mass[b as usize].total_cmp(&mass[a as usize]));
    // block order: 512 blocks of 4 cells
    let nb_blocks = n / QSA_BLOCK;
    let mut bscore = vec![0.0f64; nb_blocks];
    for b in 0..nb_blocks {
        let mut s = 0.0;
        for j in 0..QSA_BLOCK {
            s += mass[b * QSA_BLOCK + j];
        }
        bscore[b] = s;
    }
    let mut border: Vec<u32> = (0..nb_blocks as u32).collect();
    border.sort_unstable_by(|&a, &b| bscore[b as usize].total_cmp(&bscore[a as usize]));
    // per-KV orders
    let mut korder: Vec<Vec<u32>> = Vec::with_capacity(NKV);
    for kv in 0..NKV {
        let mut o: Vec<u32> = (0..n as u32).collect();
        o.sort_unstable_by(|&a, &b| masskv[kv][b as usize].total_cmp(&masskv[kv][a as usize]));
        korder.push(o);
    }
    // per-head orders
    let mut horder: Vec<Vec<u32>> = Vec::with_capacity(NH);
    for h in 0..NH {
        let mut o: Vec<u32> = (0..n as u32).collect();
        let wh = &w[h];
        o.sort_unstable_by(|&a, &b| wh[b as usize].total_cmp(&wh[a as usize]));
        horder.push(o);
    }
    // per-KV-head BLOCK orders (the shape we would ship: one set per KV group, whole blocks)
    let mut kborder: Vec<Vec<u32>> = Vec::with_capacity(NKV);
    for kv in 0..NKV {
        let mut bs = vec![0.0f64; nb_blocks];
        for b in 0..nb_blocks {
            let mut s = 0.0;
            for j in 0..QSA_BLOCK {
                s += masskv[kv][b * QSA_BLOCK + j];
            }
            bs[b] = s;
        }
        let mut o: Vec<u32> = (0..nb_blocks as u32).collect();
        o.sort_unstable_by(|&a, &b| bs[b as usize].total_cmp(&bs[a as usize]));
        kborder.push(o);
    }

    for (bi, &budget) in BUDGETS.iter().enumerate() {
        let k = budget.min(n);
        let kb = (budget / QSA_BLOCK).min(nb_blocks);
        let mut bset: Vec<u32> = Vec::with_capacity(kb * QSA_BLOCK);
        for &b in &border[..kb] {
            for j in 0..QSA_BLOCK {
                bset.push(b * QSA_BLOCK as u32 + j as u32);
            }
        }
        // per-KV-head block sets, expanded once per KV group
        let mut kvbset: Vec<Vec<u32>> = Vec::with_capacity(NKV);
        for kv in 0..NKV {
            let mut v: Vec<u32> = Vec::with_capacity(kb * QSA_BLOCK);
            for &b in &kborder[kv][..kb] {
                for j in 0..QSA_BLOCK {
                    v.push(b * QSA_BLOCK as u32 + j as u32);
                }
            }
            kvbset.push(v);
        }
        for h in 0..NH {
            let kv = h / 3;
            let vbase = &vf32[kv * nmax * 128..kv * nmax * 128 + n * 128];
            let sets: [(usize, &[u32]); 5] = [
                (A_SHARED, &order[..k]),
                (A_BLOCKS, &bset),
                (A_PERKV, &korder[kv][..k]),
                (A_PERHEAD, &horder[h][..k]),
                (A_PERKV_BLK, &kvbset[kv]),
            ];
            for (arm, set) in sets {
                let (e, c) = eval_set(set, &w[h], vbase, &dense[h], nb[h], tot[h]);
                rec.err[arm][bi][h] = e;
                rec.cap[arm][bi][h] = c;
            }
        }
    }
    rec
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let i = (((v.len() - 1) as f64) * p).round() as usize;
    v[i]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-qsa-oracle <dump-dir> [out-dir]");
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
    eprintln!("dump: il={il} nt={nt} n_kv_tensor={nkv_t} valid_max={nmax} scale={scale}");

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
    eprintln!("dequantized K/V: {:.1} MB each", (kf32.len() * 4) as f64 / 1e6);

    let results: Mutex<Vec<(usize, Rec)>> = Mutex::new(Vec::with_capacity(nt));
    let next = AtomicUsize::new(0);
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    eprintln!("threads: {nthreads}");
    std::thread::scope(|scope| {
        for _ in 0..nthreads {
            scope.spawn(|| loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= nt {
                    break;
                }
                let rec = process(t, &q, &bias, &idx, &kf32, &vf32, &valid, nkv_t, nmax, scale);
                results.lock().unwrap().push((t, rec));
            });
        }
    });
    let mut all = results.into_inner().unwrap();
    all.sort_by_key(|r| r.0);
    let recs: Vec<Rec> = all.into_iter().map(|r| r.1).collect();
    eprintln!("analysis done: {} queries", recs.len());

    let mut report = String::new();
    writeln!(
        report,
        "# Oracle-budget probe (QSA port question): il={il} queries={} keys={} scale={scale}",
        recs.len(),
        nmax
    )
    .unwrap();
    writeln!(
        report,
        "# An ORACLE ranks keys by the TRUE softmax mass, so these are lower bounds on any"
    )
    .unwrap();
    writeln!(
        report,
        "# post-hoc selector's error at the same budget. Metric = ||sparse-dense||/||dense||"
    )
    .unwrap();
    writeln!(report).unwrap();
    writeln!(
        report,
        "budget   read%   arm       mean_err   median    p90       p99       worst(t,h)     mass_captured"
    )
    .unwrap();
    for (bi, &budget) in BUDGETS.iter().enumerate() {
        for arm in 0..ARMS {
            let mut errs: Vec<f64> = Vec::new();
            let mut caps: Vec<f64> = Vec::new();
            let mut worst = 0.0f64;
            let mut at = (0usize, 0usize);
            for (t, r) in recs.iter().enumerate() {
                for h in 0..NH {
                    let e = r.err[arm][bi][h];
                    errs.push(e);
                    caps.push(r.cap[arm][bi][h]);
                    if e > worst {
                        worst = e;
                        at = (t, h);
                    }
                }
            }
            let mean = errs.iter().sum::<f64>() / errs.len() as f64;
            let med = pct(&mut errs.clone(), 0.5);
            let p90 = pct(&mut errs.clone(), 0.9);
            let p99 = pct(&mut errs.clone(), 0.99);
            let mass = caps.iter().sum::<f64>() / caps.len() as f64;
            let name = ["shared", "blocks4", "per-kv", "per-head", "kv-blk4"][arm];
            let readpct = match arm {
                0 | 1 => budget as f64 / nmax as f64 * 100.0,
                2 | 4 => (NKV * budget) as f64 / (NKV * nmax) as f64 * 100.0,
                _ => budget as f64 / nmax as f64 * 100.0,
            };
            writeln!(
                report,
                "{budget:>6}  {readpct:>5.2}%  {name:<9} {mean_pct:>8.2}% {med_pct:>8.2}% {p90_pct:>8.2}% {p99_pct:>8.2}% {worst_pct:>8.2}% ({},{})  {mass_pct:>7.1}%",
                at.0,
                at.1,
                mean_pct = mean * 100.0,
                med_pct = med * 100.0,
                p90_pct = p90 * 100.0,
                p99_pct = p99 * 100.0,
                worst_pct = worst * 100.0,
                mass_pct = mass * 100.0
            )
            .unwrap();
        }
        writeln!(report).unwrap();
    }

    let bi = 2;
    writeln!(report, "## 2,048-token budget, per head (shared arm, mean over {} queries)", recs.len()).unwrap();
    writeln!(report, "head  mean_err  worst_err").unwrap();
    for h in 0..NH {
        let v: Vec<f64> = recs.iter().map(|r| r.err[A_SHARED][bi][h]).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let worst = v.iter().cloned().fold(0.0, f64::max);
        writeln!(report, "{h:>4}  {:>7.2}%  {:>8.2}%", mean * 100.0, worst * 100.0).unwrap();
    }

    let path = format!("{outdir}/qsa-oracle-128k.txt");
    fs::write(&path, &report).unwrap();
    println!("{report}");
    eprintln!("wrote {path}");
}
