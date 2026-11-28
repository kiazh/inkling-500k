// Shared-page selection under GQA: one page set per KV head, used by its 3 query
// heads. Measures the real quality/byte trade-off for a Quest-style page budget
// on the 128K dump. Per-head selection reads up to 3x the pages; shared selection
// reads exactly the budget.
//
// Usage: attn-shared <dump-dir> [page=64] [frac=0.25]

use std::env;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;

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
        if man == 0 { sign << 31 } else {
            let mut e = 127 - 15 + 1i32;
            let mut m = man;
            while m & 0x400 == 0 { m <<= 1; e -= 1; }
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
    for i in 0..n { s += a[i] * b[i]; }
    s
}
fn quantize2(k: &[f32]) -> [f32; 128] {
    let mut amax = 0.0f32;
    for i in 0..128 { amax = amax.max(k[i].abs()); }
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
    for i in 0..128 { amax = amax.max(k[i].abs()); }
    let step = if amax > 0.0 { amax } else { 1.0 };
    let mut out = [0.0f32; 128];
    for i in 0..128 {
        out[i] = if k[i] >= 0.0 { step } else { -step };
    }
    out
}
fn quality(sparse: &[f32], stot: f64, dense: &[f32], nb: f64) -> (f64, f64) {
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

struct Row {
    mass_exact: f64, err_exact: f64, cos_exact: f64,
    mass_shared: f64, err_shared: f64, cos_shared: f64,
    mass_shared_q2: f64, err_shared_q2: f64, cos_shared_q2: f64,
    mass_shared_q1: f64, err_shared_q1: f64, cos_shared_q1: f64,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 { eprintln!("usage: attn-shared <dump-dir> [page=64] [frac=0.25]"); std::process::exit(2); }
    let dir = &args[1];
    let page: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(64);
    let fr: f64 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(0.25);

    let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
    let mut scale = 0.0f32;
    for line in meta.lines() {
        if let Some(v) = line.strip_prefix("kq_scale=") { scale = v.parse().unwrap(); }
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
        for j in 0..nkv_t { if mask[j + t * nkv_t].is_finite() { n += 1; } }
        valid[t] = n;
    }
    let nmax = *valid.iter().max().unwrap();
    eprintln!("nt={nt} valid={nmax} page={page} frac={fr}");

    let mut kf = vec![0.0f32; NKV * nmax * 128];
    let mut vf = vec![0.0f32; NKV * nmax * 128];
    let mut q2k = vec![0.0f32; NKV * nmax * 128];
    let mut q1k = vec![0.0f32; NKV * nmax * 128];
    for h in 0..NKV {
        for j in 0..nmax {
            let src = &kb[(j * NKV + h) * 72..][..72];
            let dst = &mut kf[(h * nmax + j) * 128..][..128];
            for b in 0..4 { deq_block(&src[b * 18..], &mut dst[b * 32..]); }
            let src = &vb[(j * NKV + h) * 72..][..72];
            let dst = &mut vf[(h * nmax + j) * 128..][..128];
            for b in 0..4 { deq_block(&src[b * 18..], &mut dst[b * 32..]); }
            let src = &kf[(h * nmax + j) * 128..][..128];
            let out = quantize2(src);
            q2k[(h * nmax + j) * 128..][..128].copy_from_slice(&out);
            let out1 = quantize1(&kf[(h * nmax + j) * 128..][..128]);
            q1k[(h * nmax + j) * 128..][..128].copy_from_slice(&out1);
        }
    }
    eprintln!("dequantized + q2");

    let results: Mutex<Vec<Row>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    std::thread::scope(|s| {
        for _ in 0..nthreads {
            s.spawn(|| loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= nt { break; }
                let mut local = Vec::new();
                for kv in 0..NKV {
                    local.push(analyze(t, kv, page, fr, &q, &bias, &idx, &kf, &vf, &q2k, &q1k, &valid, nkv_t, nmax, scale));
                }
                results.lock().unwrap().extend(local);
            });
        }
    });
    let all = results.into_inner().unwrap();
    let mean = |f: &dyn Fn(&Row) -> f64| all.iter().map(|r| f(r)).sum::<f64>() / all.len() as f64;
    println!("# shared pages at 128K: nt={nt} valid={nmax} page={page} frac={fr}");
    println!("# exact(per-head keys) mass {:.4} err {:.4} cos {:.5}", mean(&|r| r.mass_exact), mean(&|r| r.err_exact), mean(&|r| r.cos_exact));
    println!("# shared exact pages    mass {:.4} err {:.4} cos {:.5}", mean(&|r| r.mass_shared), mean(&|r| r.err_shared), mean(&|r| r.cos_shared));
    println!("# shared q2 pages       mass {:.4} err {:.4} cos {:.5}", mean(&|r| r.mass_shared_q2), mean(&|r| r.err_shared_q2), mean(&|r| r.cos_shared_q2));
    println!("# shared q1 pages       mass {:.4} err {:.4} cos {:.5}", mean(&|r| r.mass_shared_q1), mean(&|r| r.err_shared_q1), mean(&|r| r.cos_shared_q1));
    let mut w = all.iter().collect::<Vec<_>>();
    w.sort_by(|a, b| b.err_shared_q2.partial_cmp(&a.err_shared_q2).unwrap());
    println!("# worst shared q2 err {:.4} {:.4} {:.4}", w[0].err_shared_q2, w[1].err_shared_q2, w[2].err_shared_q2);
}

#[allow(clippy::too_many_arguments)]
fn analyze(
    t: usize, kv: usize, page: usize, fr: f64, q: &[f32], bias: &[f32], idx: &[i32],
    kf: &[f32], vf: &[f32], q2k: &[f32], q1k: &[f32], valid: &[usize], nkv_t: usize, nmax: usize, scale: f32,
) -> Row {
    let n = valid[t];
    let kbase = &kf[kv * nmax * 128..][..nmax * 128];
    let vbase = &vf[kv * nmax * 128..][..nmax * 128];
    let cbase = &q2k[kv * nmax * 128..][..nmax * 128];
    let obase = &q1k[kv * nmax * 128..][..nmax * 128];
    let npages = (n + page - 1) / page;
    let nsel = ((npages as f64 * fr).ceil() as usize).max(1).min(npages);

    let mut mass_exact = 0.0;
    let mut err_exact = 0.0;
    let mut cos_exact = 0.0;
    let mut mass_shared = 0.0;
    let mut err_shared = 0.0;
    let mut cos_shared = 0.0;
    let mut mass_q2 = 0.0;
    let mut err_q2 = 0.0;
    let mut cos_q2 = 0.0;

    // per query head: exact scores, dense output
    let mut s_all = Vec::with_capacity(3);
    let mut w_all = Vec::with_capacity(3);
    let mut dense_all = Vec::with_capacity(3);
    let mut nb_all = Vec::with_capacity(3);
    let mut tot_all = Vec::with_capacity(3);
    let mut c_all = Vec::with_capacity(3);
    let mut o_all = Vec::with_capacity(3);
    for j3 in 0..3 {
        let head = kv * 3 + j3;
        let qh = &q[head * NQ + t * NQ * NH..][..NQ];
        let bias_col = |j: usize| bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)];
        let mut s = vec![0.0f32; n];
        let mut c = vec![0.0f32; n];
        let mut o = vec![0.0f32; n];
        for j in 0..n {
            let b = bias_col(j);
            s[j] = scale * dot_n(&kbase[j * 128..][..128], qh, 128) + b;
            c[j] = scale * dot_n(&cbase[j * 128..][..128], qh, 128) + b;
            o[j] = scale * dot_n(&obase[j * 128..][..128], qh, 128) + b;
        }
        let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut w = vec![0.0f32; n];
        let mut tot = 0.0f64;
        for j in 0..n {
            let e = ((s[j] - m) as f64).exp();
            w[j] = e as f32;
            tot += e;
        }
        let mut dense = vec![0.0f32; 128];
        for j in 0..n {
            let pj = w[j];
            let v = &vbase[j * 128..][..128];
            for d in 0..128 { dense[d] += pj * v[d]; }
        }
        for d in 0..128 { dense[d] /= tot as f32; }
        let nb = dense.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
        s_all.push(s);
        w_all.push(w);
        dense_all.push(dense);
        nb_all.push(nb);
        tot_all.push(tot);
        c_all.push(c);
        o_all.push(o);
    }

    // per-head exact top-nsel pages by exact page mass (oracle for that head)
    for j3 in 0..3 {
        let s = &s_all[j3];
        let w = &w_all[j3];
        let mut pm = vec![0.0f64; npages];
        for j in 0..n { pm[j / page] += w[j] as f64; }
        let mut ord: Vec<usize> = (0..npages).collect();
        ord.sort_by(|&a, &b| pm[b].partial_cmp(&pm[a]).unwrap());
        let sel: Vec<usize> = ord.into_iter().take(nsel).collect();
        let (mass, err, cos) = eval_pages(&sel, w, vbase, tot_all[j3], &dense_all[j3], nb_all[j3], n, page);
        mass_exact += mass; err_exact += err; cos_exact += cos;
    }

    // shared exact page score: max over the 3 heads of the page's max exact score
    let mut pscore = vec![f32::NEG_INFINITY; npages];
    for j3 in 0..3 {
        let s = &s_all[j3];
        for p in 0..npages {
            let j0 = p * page;
            let j1 = (j0 + page).min(n);
            let mut mx = f32::NEG_INFINITY;
            for j in j0..j1 { mx = mx.max(s[j]); }
            pscore[p] = pscore[p].max(mx);
        }
    }
    let mut ord: Vec<usize> = (0..npages).collect();
    ord.sort_by(|&a, &b| pscore[b].partial_cmp(&pscore[a]).unwrap());
    let sel_exact: Vec<usize> = ord.into_iter().take(nsel).collect();
    for j3 in 0..3 {
        let (mass, err, cos) = eval_pages(&sel_exact, &w_all[j3], vbase, tot_all[j3], &dense_all[j3], nb_all[j3], n, page);
        mass_shared += mass; err_shared += err; cos_shared += cos;
    }

    // shared q2 page score
    let mut pscore2 = vec![f32::NEG_INFINITY; npages];
    for j3 in 0..3 {
        let c = &c_all[j3];
        for p in 0..npages {
            let j0 = p * page;
            let j1 = (j0 + page).min(n);
            let mut mx = f32::NEG_INFINITY;
            for j in j0..j1 { mx = mx.max(c[j]); }
            pscore2[p] = pscore2[p].max(mx);
        }
    }
    let mut ord: Vec<usize> = (0..npages).collect();
    ord.sort_by(|&a, &b| pscore2[b].partial_cmp(&pscore2[a]).unwrap());
    let sel_q2: Vec<usize> = ord.into_iter().take(nsel).collect();
    for j3 in 0..3 {
        let (mass, err, cos) = eval_pages(&sel_q2, &w_all[j3], vbase, tot_all[j3], &dense_all[j3], nb_all[j3], n, page);
        mass_q2 += mass; err_q2 += err; cos_q2 += cos;
    }

    // shared q1 page score
    let mut pscore1 = vec![f32::NEG_INFINITY; npages];
    for j3 in 0..3 {
        let o = &o_all[j3];
        for p in 0..npages {
            let j0 = p * page;
            let j1 = (j0 + page).min(n);
            let mut mx = f32::NEG_INFINITY;
            for j in j0..j1 { mx = mx.max(o[j]); }
            pscore1[p] = pscore1[p].max(mx);
        }
    }
    let mut ord: Vec<usize> = (0..npages).collect();
    ord.sort_by(|&a, &b| pscore1[b].partial_cmp(&pscore1[a]).unwrap());
    let sel_q1: Vec<usize> = ord.into_iter().take(nsel).collect();
    let mut mass_q1 = 0.0;
    let mut err_q1 = 0.0;
    let mut cos_q1 = 0.0;
    for j3 in 0..3 {
        let (mass, err, cos) = eval_pages(&sel_q1, &w_all[j3], vbase, tot_all[j3], &dense_all[j3], nb_all[j3], n, page);
        mass_q1 += mass; err_q1 += err; cos_q1 += cos;
    }

    Row {
        mass_exact: mass_exact / 3.0, err_exact: err_exact / 3.0, cos_exact: cos_exact / 3.0,
        mass_shared: mass_shared / 3.0, err_shared: err_shared / 3.0, cos_shared: cos_shared / 3.0,
        mass_shared_q2: mass_q2 / 3.0, err_shared_q2: err_q2 / 3.0, cos_shared_q2: cos_q2 / 3.0,
        mass_shared_q1: mass_q1 / 3.0, err_shared_q1: err_q1 / 3.0, cos_shared_q1: cos_q1 / 3.0,
    }
}

fn eval_pages(sel: &[usize], w: &[f32], vbase: &[f32], tot: f64, dense: &[f32], nb: f64, n: usize, page: usize) -> (f64, f64, f64) {
    let mut sparse = vec![0.0f32; 128];
    let mut stot = 0.0f64;
    for &p in sel {
        let j0 = p * page;
        let j1 = (j0 + page).min(n);
        for j in j0..j1 {
            let pj = w[j] as f64;
            stot += pj;
            let v = &vbase[j * 128..][..128];
            for d in 0..128 { sparse[d] += pj as f32 * v[d]; }
        }
    }
    let mass = stot / tot;
    let (err, cos) = quality(&sparse, stot, dense, nb);
    (mass, err, cos)
}
