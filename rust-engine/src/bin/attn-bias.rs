// Bias-vs-qk selection test on the real 128K dump.
//
// The model's score is qk*scale + bias, where bias is a learned function of the
// relative distance (clamped at 1024) and the query. At 128K the qk-only mass is
// diffuse, so this tool asks whether selecting keys by bias alone (no K scan)
// preserves the exact attention output at a 10/18.7/25/50% key budget.
//
// Usage: attn-bias <dump-dir> [fracs]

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
    t: usize,
    frac: f64,
    exact_mass: f64,
    exact_err: f64,
    exact_cos: f64,
    bias_mass: f64,
    bias_err: f64,
    bias_cos: f64,
    win_mass: f64,
    win_err: f64,
    win_cos: f64,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-bias <dump-dir> [frac=0.1,0.187,0.25,0.5]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let fracs: Vec<f64> = args.get(2).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![0.10, 0.187, 0.25, 0.50]);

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
    eprintln!("nt={nt} nkv_t={nkv_t} valid={nmax} fracs={fracs:?} scale={scale}");

    let mut kf = vec![0.0f32; NKV * nmax * 128];
    let mut vf = vec![0.0f32; NKV * nmax * 128];
    for h in 0..NKV {
        for j in 0..nmax {
            let src = &kb[(j * NKV + h) * 72..][..72];
            let dst = &mut kf[(h * nmax + j) * 128..][..128];
            for b in 0..4 { deq_block(&src[b * 18..], &mut dst[b * 32..]); }
            let src = &vb[(j * NKV + h) * 72..][..72];
            let dst = &mut vf[(h * nmax + j) * 128..][..128];
            for b in 0..4 { deq_block(&src[b * 18..], &mut dst[b * 32..]); }
        }
    }
    eprintln!("dequantized");

    let results: Mutex<Vec<Row>> = Mutex::new(Vec::new());
    let next = AtomicUsize::new(0);
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    std::thread::scope(|s| {
        for _ in 0..nthreads {
            s.spawn(|| loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= nt { break; }
                let mut local = Vec::new();
                for head in 0..NH {
                    local.extend(analyze(t, head, &fracs, &q, &bias, &idx, &kf, &vf, &valid, nkv_t, nmax, scale));
                }
                results.lock().unwrap().extend(local);
            });
        }
    });
    let all = results.into_inner().unwrap();

    println!("# bias vs qk selection at 128K: nt={nt} valid={nmax} heads={NH}");
    println!("# frac exact_mass exact_err exact_cos bias_mass bias_err bias_cos win_mass win_err win_cos");
    for &frac in &fracs {
        let rows: Vec<&Row> = all.iter().filter(|r| (r.frac - frac).abs() < 1e-9).collect();
        let mean = |f: &dyn Fn(&Row) -> f64| rows.iter().map(|r| f(r)).sum::<f64>() / rows.len() as f64;
        let em = mean(&|r| r.exact_mass);
        let ee = mean(&|r| r.exact_err);
        let ec = mean(&|r| r.exact_cos);
        let bm = mean(&|r| r.bias_mass);
        let be = mean(&|r| r.bias_err);
        let bc = mean(&|r| r.bias_cos);
        let wm = mean(&|r| r.win_mass);
        let we = mean(&|r| r.win_err);
        let wc = mean(&|r| r.win_cos);
        println!("{frac:.4} {em:.4} {ee:.4} {ec:.4} {bm:.4} {be:.4} {bc:.4} {wm:.4} {we:.4} {wc:.4}");
    }
    // per-query aggregate at 25%
    if let Some(fi) = fracs.iter().position(|f| (*f - 0.25).abs() < 1e-9) {
        let frac = fracs[fi];
        println!("# per-query at {frac}: t bias_mass bias_err bias_cos");
        for t in 0..nt {
            let v: Vec<&Row> = all.iter().filter(|r| (r.frac - frac).abs() < 1e-9 && r.t == t).collect();
            if v.is_empty() { continue; }
            let bm = v.iter().map(|r| r.bias_mass).sum::<f64>() / v.len() as f64;
            let be = v.iter().map(|r| r.bias_err).sum::<f64>() / v.len() as f64;
            let bc = v.iter().map(|r| r.bias_cos).sum::<f64>() / v.len() as f64;
            println!("{t} {bm:.4} {be:.4} {bc:.4}");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze(
    t: usize, head: usize, fracs: &[f64], q: &[f32], bias: &[f32], idx: &[i32],
    kf: &[f32], vf: &[f32], valid: &[usize], nkv_t: usize, nmax: usize, scale: f32,
) -> Vec<Row> {
    let n = valid[t];
    let kv = head / GQA;
    let qh = &q[head * NQ + t * NQ * NH..][..NQ];
    let kbase = &kf[kv * nmax * 128..][..nmax * 128];
    let vbase = &vf[kv * nmax * 128..][..nmax * 128];
    let bias_col = |j: usize| bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)];

    let mut s = vec![0.0f32; n];
    let mut bvals = vec![0.0f32; n];
    for j in 0..n {
        let b = bias_col(j);
        bvals[j] = b;
        s[j] = scale * dot_n(&kbase[j * 128..][..128], qh, 128) + b;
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

    let mut rows = Vec::with_capacity(fracs.len());
    for &frac in fracs {
        let f = ((n as f64 * frac) as usize).max(1).min(n);
        // exact top-f
        let mut ord: Vec<u32> = (0..n as u32).collect();
        ord.select_nth_unstable_by(f - 1, |&a, &b| s[b as usize].partial_cmp(&s[a as usize]).unwrap());
        ord.truncate(f);
        let (em, ee, ec) = eval_set(&ord, &w, vbase, tot, &dense, nb);
        // bias-only top-f
        let mut bo: Vec<u32> = (0..n as u32).collect();
        bo.select_nth_unstable_by(f - 1, |&a, &b| bvals[b as usize].partial_cmp(&bvals[a as usize]).unwrap());
        bo.truncate(f);
        let (bm, be, bc) = eval_set(&bo, &w, vbase, tot, &dense, nb);
        // last-f window (by position)
        let wo: Vec<u32> = (n - f..n).map(|j| j as u32).collect();
        let (wm, we, wc) = eval_set(&wo, &w, vbase, tot, &dense, nb);
        rows.push(Row {
            t, frac,
            exact_mass: em, exact_err: ee, exact_cos: ec,
            bias_mass: bm, bias_err: be, bias_cos: bc,
            win_mass: wm, win_err: we, win_cos: wc,
        });
    }
    rows
}

fn eval_set(keys: &[u32], w: &[f32], vbase: &[f32], tot: f64, dense: &[f32], nb: f64) -> (f64, f64, f64) {
    let mut sparse = vec![0.0f32; 128];
    let mut stot = 0.0f64;
    for &j in keys {
        let pj = w[j as usize] as f64;
        stot += pj;
        let v = &vbase[j as usize * 128..][..128];
        for d in 0..128 { sparse[d] += pj as f32 * v[d]; }
    }
    let mass = stot / tot;
    let (err, cos) = quality(&sparse, stot, dense, nb);
    (mass, err, cos)
}
