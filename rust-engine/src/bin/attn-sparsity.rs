// Offline attention-sparsity analyzer for the llama.cpp b12810 dump produced by
// INKLING_ATTN_DUMP (see build/llama-b12810 patch). Reads the last prefill ubatch's
// Q/K/V q4_0 cache, the per-(query,key) relative-bias index and table, and the mask.
//
// The model's attention is sharply peaked: a handful of arbitrary keys carry almost all
// mass. This tool measures two families:
//   1. Quest min/max page bounds at a page budget (the plan's first method)
//   2. coarse-key top-k: rank keys by a truncated (32/64 dim) q4 dot + exact bias,
//      then take the exact q4 keys/V for the selected set (two-level retrieval)
//
// For (2) it reports exact-mass capture, recall of the true top keys, and the real
// attention-output error (using V) versus dense attention.
//
// Usage: attn-sparsity <dump-dir> [page=64] [kmax=256]

use std::env;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const GQA: usize = NH / NKV;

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
    b.chunks_exact(2)
        .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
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
fn dot_n(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

const KMAX: usize = 32768;
const CHECKPOINTS: [usize; 10] = [8, 16, 32, 64, 128, 256, 1024, 4096, 16384, 32768];

struct HeadStat {
    keys90: f64,
    win: [f64; 3],
    mass_oracle: [f64; CHECKPOINTS.len()],
    mass_c32: [f64; CHECKPOINTS.len()],
    mass_c64: [f64; CHECKPOINTS.len()],
    recall10_c32: f64,
    recall10_c64: f64,
    recall_all_c32: f64,
    recall_all_c64: f64,
    relerr_oracle: [f64; CHECKPOINTS.len()],
    relerr_c32: [f64; CHECKPOINTS.len()],
    relerr_c64: [f64; CHECKPOINTS.len()],
    cos_c32: [f64; CHECKPOINTS.len()],
    cos_c64: [f64; CHECKPOINTS.len()],
    quest25: f64,
    quest25_nobias: f64,
    page_oracle25: f64,
    npages: usize,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-sparsity <dump-dir> [page=64] [kmax=256]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let page: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(64);
    let use_bias = args.get(3).map(|s| s != "nobias").unwrap_or(true);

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
    let n_valid_max = *valid.iter().max().unwrap();
    eprintln!("dump: il={il} nt={nt} n_kv_tensor={nkv_t} valid_max={n_valid_max} page={page} scale={scale}");

    let mut kf = vec![0.0f32; NKV * n_valid_max * 128];
    let mut vf = vec![0.0f32; NKV * n_valid_max * 128];
    for h in 0..NKV {
        for j in 0..n_valid_max {
            let src = &kb[(j * NKV + h) * 72..][..72];
            let dst = &mut kf[(h * n_valid_max + j) * 128..][..128];
            for b in 0..4 {
                deq_block(&src[b * 18..], &mut dst[b * 32..]);
            }
            let src = &vb[(j * NKV + h) * 72..][..72];
            let dst = &mut vf[(h * n_valid_max + j) * 128..][..128];
            for b in 0..4 {
                deq_block(&src[b * 18..], &mut dst[b * 32..]);
            }
        }
    }
    eprintln!("dequantized K/V: {:.1} MB each", (kf.len() * 4) as f64 / 1e6);

    let npages_max = (n_valid_max + page - 1) / page;
    let mut pmin = vec![0.0f32; NKV * npages_max * 128];
    let mut pmax = vec![0.0f32; NKV * npages_max * 128];
    for kv in 0..NKV {
        for p in 0..npages_max {
            let j0 = p * page;
            let j1 = (j0 + page).min(n_valid_max);
            for d in 0..128 {
                let mut lo = f32::INFINITY;
                let mut hi = f32::NEG_INFINITY;
                for j in j0..j1 {
                    let x = kf[(kv * n_valid_max + j) * 128 + d];
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
                pmin[(kv * npages_max + p) * 128 + d] = lo;
                pmax[(kv * npages_max + p) * 128 + d] = hi;
            }
        }
    }
    eprintln!("page metadata: {} pages/head, {:.1} MB", npages_max,
        (pmin.len() + pmax.len()) as f64 * 4.0 / 1e6);

    let results: Mutex<Vec<(usize, usize, HeadStat)>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);

    std::thread::scope(|scope| {
        for _ in 0..nthreads {
            scope.spawn(|| loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= nt {
                    break;
                }
                let mut local = Vec::new();
                for head in 0..NH {
                    let st = analyze(t, head, page, use_bias, &q, &bias, &idx, &kf, &vf, &valid, nkv_t, n_valid_max, scale, &pmin, &pmax, npages_max);
                    local.push((t, head, st));
                }
                results.lock().unwrap().extend(local);
            });
        }
    });

    let mut all = results.into_inner().unwrap();
    all.sort_by_key(|r| (r.0, r.1));
    let n = all.len() as f64;

    let mean = |f: &dyn Fn(&HeadStat) -> f64| all.iter().map(|r| f(&r.2)).sum::<f64>() / n;

    println!("# attn sparsity: il={il} nt={nt} valid_max={n_valid_max} page={page} scale={scale:.8}");
    println!("# {n} query-head pairs. mass = captured fraction of total key mass (sink excluded).");
    println!("# coarse selection: score = scale * dot(q[0..D], K[0..D]) + exact relative bias; exact q4 K/V used after selection.");
    println!("keys90_mean {:.1}", mean(&|s| s.keys90));
    println!("win256_mean {:.4} win1024_mean {:.4} win4096_mean {:.4}",
        mean(&|s| s.win[0]), mean(&|s| s.win[1]), mean(&|s| s.win[2]));
    let mut wq: Vec<&HeadStat> = all.iter().map(|r| &r.2).collect();
    wq.sort_by(|a, b| a.win[1].partial_cmp(&b.win[1]).unwrap());
    println!("# win1024 p10 {:.4} median {:.4} p90 {:.4} min {:.4} max {:.4}",
        wq[(wq.len() as f64 * 0.1) as usize].win[1],
        wq[wq.len() / 2].win[1],
        wq[(wq.len() as f64 * 0.9) as usize].win[1],
        wq[0].win[1], wq[wq.len() - 1].win[1]);

    println!("# K exact_mass c32_mass c64_mass c32_recall10 c64_recall10 c32_recallK c64_recallK c32_relerr c64_relerr oracle_relerr c32_cos c64_cos");
    for (i, &k) in CHECKPOINTS.iter().enumerate() {
        let m_o = mean(&|s| s.mass_oracle[i]);
        let m32 = mean(&|s| s.mass_c32[i]);
        let m64 = mean(&|s| s.mass_c64[i]);
        let r32 = mean(&|s| s.recall10_c32);
        let r64 = mean(&|s| s.recall10_c64);
        let rk32 = mean(&|s| s.recall_all_c32);
        let rk64 = mean(&|s| s.recall_all_c64);
        let e32 = mean(&|s| s.relerr_c32[i]);
        let e64 = mean(&|s| s.relerr_c64[i]);
        let eo = mean(&|s| s.relerr_oracle[i]);
        let c32 = mean(&|s| s.cos_c32[i]);
        let c64 = mean(&|s| s.cos_c64[i]);
        println!("{k} {m_o:.5} {m32:.5} {m64:.5} {r32:.4} {r64:.4} {rk32:.4} {rk64:.4} {e32:.6} {e64:.6} {eo:.6} {c32:.6} {c64:.6}");
    }

    // tail at the recommended K (256): how bad is the worst head?
    println!("# K=256 worst-case over query-head pairs");
    let mut worst: Vec<&(usize, usize, HeadStat)> = all.iter().collect();
    worst.sort_by(|a, b| a.2.relerr_c64[CHECKPOINTS.len() - 1].partial_cmp(&b.2.relerr_c64[CHECKPOINTS.len() - 1]).unwrap());
    for r in worst.iter().rev().take(5) {
        let k = CHECKPOINTS.len() - 1;
        println!("#  t={:3} h={:2} c64_mass={:.4} c64_relerr={:.5} cos={:.5} c32_mass={:.4} c32_relerr={:.5}",
            r.0, r.1, r.2.mass_c64[k], r.2.relerr_c64[k], r.2.cos_c64[k], r.2.mass_c32[k], r.2.relerr_c32[k]);
    }

    println!("# Quest page bound at 25% pages: captured_mass quest_nobias oracle recall");
    let qm = mean(&|s| s.quest25);
    let qn = mean(&|s| s.quest25_nobias);
    let qo = mean(&|s| s.page_oracle25);
    println!("quest25_mean {qm:.4} nobias {qn:.4} oracle {qo:.4}");
    let mut worstq: Vec<&HeadStat> = all.iter().map(|r| &r.2).collect();
    worstq.sort_by(|a, b| a.quest25.partial_cmp(&b.quest25).unwrap());
    println!("# worst quest25: {}", worstq.iter().take(5).map(|s| format!("{:.4}", s.quest25)).collect::<Vec<_>>().join(" "));
    println!("# best  quest25: {}", worstq.iter().rev().take(3).map(|s| format!("{:.4}", s.quest25)).collect::<Vec<_>>().join(" "));
}

#[allow(clippy::too_many_arguments)]
fn analyze(
    t: usize,
    head: usize,
    page: usize,
    use_bias: bool,
    q: &[f32],
    bias: &[f32],
    idx: &[i32],
    kf: &[f32],
    vf: &[f32],
    valid: &[usize],
    nkv_t: usize,
    n_valid_max: usize,
    scale: f32,
    pmin: &[f32],
    pmax: &[f32],
    npages_max: usize,
) -> HeadStat {
    let n = valid[t];
    let kv = head / GQA;
    let qh = &q[head * NQ + t * NQ * NH..][..NQ];
    let kbase = &kf[kv * n_valid_max * 128..][..n_valid_max * 128];
    let vbase = &vf[kv * n_valid_max * 128..][..n_valid_max * 128];
    let bias_col = |j: usize| if use_bias {
        bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)]
    } else {
        0.0
    };

    // exact and coarse scores
    let mut s = vec![0.0f32; n];
    let mut c32 = vec![0.0f32; n];
    let mut c64 = vec![0.0f32; n];
    for j in 0..n {
        let k = &kbase[j * 128..][..128];
        let b = bias_col(j);
        s[j] = scale * dot_n(k, qh, 128) + b;
        if !s[j].is_finite() { s[j] = -1e30; }
        c32[j] = scale * dot_n(k, qh, 32) + b;
        c64[j] = scale * dot_n(k, qh, 64) + b;
    }
    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut w = vec![0.0f32; n];
    let mut tot = 0.0f64;
    for j in 0..n {
        let e = ((s[j] - m) as f64).exp();
        w[j] = e as f32;
        tot += e;
    }

    let mut sw = w.clone();
    sw.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let mut win = [0.0f64; 3];
    for (i, &wlen) in [256usize, 1024, 4096].iter().enumerate() {
        let st = n.saturating_sub(wlen);
        win[i] = w[st..].iter().map(|x| *x as f64).sum::<f64>() / tot;
    }
    let mut acc = 0.0f64;
    let mut keys90 = n;
    for (i, x) in sw.iter().enumerate() {
        acc += *x as f64;
        if acc / tot >= 0.90 {
            keys90 = i + 1;
            break;
        }
    }

    // top-KMAX key indices by each ranking
    let top_by = |sc: &[f32]| -> Vec<u32> {
        let mut ord: Vec<u32> = (0..n as u32).collect();
        let kk = KMAX.min(n);
        ord.select_nth_unstable_by(kk - 1, |&a, &b| {
            sc[b as usize].partial_cmp(&sc[a as usize]).unwrap()
        });
        ord.truncate(kk);
        ord.sort_by(|&a, &b| sc[b as usize].partial_cmp(&sc[a as usize]).unwrap());
        ord
    };
    let ord_s = top_by(&s);
    let ord32 = top_by(&c32);
    let ord64 = top_by(&c64);

    // recall of the true top-10 and true top-KMAX
    let top10: std::collections::HashSet<u32> = ord_s.iter().take(10).copied().collect();
    let topall: std::collections::HashSet<u32> = ord_s.iter().copied().collect();
    let rec10 = |ord: &[u32]| ord.iter().take(KMAX).filter(|k| top10.contains(k)).count() as f64 / top10.len() as f64;
    let recall_all = |ord: &[u32]| ord.iter().take(KMAX).filter(|k| topall.contains(k)).count() as f64 / topall.len() as f64;

    // dense output
    let mut dense = vec![0.0f32; 128];
    for j in 0..n {
        let pj = w[j];
        let v = &vbase[j * 128..][..128];
        for d in 0..128 {
            dense[d] += pj * v[d];
        }
    }
    let inv = 1.0 / tot as f32;
    for d in 0..128 {
        dense[d] *= inv;
    }
    let nb = dense.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();

    let eval_ranking = |ord: &[u32]| -> ([f64; CHECKPOINTS.len()], [f64; CHECKPOINTS.len()], [f64; CHECKPOINTS.len()]) {
        let mut mass = [0.0f64; CHECKPOINTS.len()];
        let mut relerr = [0.0f64; CHECKPOINTS.len()];
        let mut cos = [0.0f64; CHECKPOINTS.len()];
        let mut sparse = vec![0.0f32; 128];
        let mut stot = 0.0f64;
        let mut ci = 0usize;
        for (pos, &j) in ord.iter().enumerate() {
            let j = j as usize;
            let pj = w[j] as f64;
            stot += pj;
            let v = &vbase[j * 128..][..128];
            for d in 0..128 {
                sparse[d] += pj as f32 * v[d];
            }
            mass[ci] = stot / tot;
            if pos + 1 == CHECKPOINTS[ci] {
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
                relerr[ci] = (num / den.max(1e-30)).sqrt();
                cos[ci] = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
                ci += 1;
                if ci == CHECKPOINTS.len() {
                    break;
                }
            }
        }
        (mass, relerr, cos)
    };

    let (mo, eo, _co) = eval_ranking(&ord_s);
    let (m32, e32, co32) = eval_ranking(&ord32);
    let (m64, e64, co64) = eval_ranking(&ord64);

    // Quest page bound at 25% pages
    let npages = (n + page - 1) / page;
    let mut page_mass = vec![0.0f64; npages];
    for j in 0..n {
        page_mass[j / page] += w[j] as f64;
    }
    let mut order_ps: Vec<usize> = (0..npages).collect();
    order_ps.sort_by(|&a, &b| page_mass[b].partial_cmp(&page_mass[a]).unwrap());
    let mut bounds = vec![(0.0f32, 0u32); npages];
    let mut bounds_nb = vec![(0.0f32, 0u32); npages];
    for p in 0..npages {
        let j0 = p * page;
        let j1 = (j0 + page).min(n);
        let mut ub = 0.0f32;
        for d in 0..128 {
            let qd = qh[d];
            let lo = pmin[(kv * npages_max + p) * 128 + d];
            let hi = pmax[(kv * npages_max + p) * 128 + d];
            ub += (qd * lo).max(qd * hi);
        }
        let mut bmax = f32::NEG_INFINITY;
        for j in j0..j1 {
            bmax = bmax.max(bias_col(j));
        }
        bounds[p] = (scale * ub + bmax, p as u32);
        bounds_nb[p] = (scale * ub, p as u32);
    }
    bounds.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    bounds_nb.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let budget = ((npages as f64 * 0.25).ceil() as usize).max(1);
    let quest25 = bounds.iter().take(budget).map(|&(_, p)| page_mass[p as usize]).sum::<f64>() / tot;
    let quest25_nobias = bounds_nb.iter().take(budget).map(|&(_, p)| page_mass[p as usize]).sum::<f64>() / tot;
    let page_oracle25 = order_ps.iter().take(budget).map(|&p| page_mass[p]).sum::<f64>() / tot;

    HeadStat {
        keys90: keys90 as f64,
        win,
        mass_oracle: mo,
        mass_c32: m32,
        mass_c64: m64,
        recall10_c32: rec10(&ord32),
        recall10_c64: rec10(&ord64),
        recall_all_c32: recall_all(&ord32),
        recall_all_c64: recall_all(&ord64),
        relerr_oracle: eo,
        relerr_c32: e32,
        relerr_c64: e64,
        cos_c32: co32,
        cos_c64: co64,
        quest25,
        quest25_nobias,
        page_oracle25,
        npages,
    }
}
