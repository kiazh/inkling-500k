// Can a 2-bit K search copy both select the 25% key budget and provide the
// attention weights, without reading the q4 K? Real 128K dump.
//
// Reports, for the top-25% set chosen by the q2 score:
//   - exact mass captured
//   - output error using exact weights (selection quality)
//   - output error using q2 weights (full approximate attention over that set)
//   - full q2 attention over all keys (quantization-only error)
//
// Usage: attn-q2 <dump-dir> [frac=0.25]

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
    frac: f64,
    mass: f64,
    sel_err: f64,
    sel_cos: f64,
    q2_err: f64,
    q2_cos: f64,
    full_err: f64,
    full_cos: f64,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 { eprintln!("usage: attn-q2 <dump-dir> [frac=0.25]"); std::process::exit(2); }
    let dir = &args[1];
    let fr: f64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(0.25);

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
    eprintln!("nt={nt} nkv_t={nkv_t} valid={nmax} frac={fr}");

    let mut kf = vec![0.0f32; NKV * nmax * 128];
    let mut vf = vec![0.0f32; NKV * nmax * 128];
    let mut q2k = vec![0.0f32; NKV * nmax * 128];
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
                for head in 0..NH {
                    local.push(analyze(t, head, fr, &q, &bias, &idx, &kf, &vf, &q2k, &valid, nkv_t, nmax, scale));
                }
                results.lock().unwrap().extend(local);
            });
        }
    });
    let all = results.into_inner().unwrap();
    let mean = |f: &dyn Fn(&Row) -> f64| all.iter().map(|r| f(r)).sum::<f64>() / all.len() as f64;
    println!("# q2 select+weights at 128K: nt={nt} valid={nmax} frac={fr}");
    println!("# mass {:.4} sel_err {:.4} sel_cos {:.5} q2_err {:.4} q2_cos {:.5} full_q2_err {:.4} full_q2_cos {:.5}",
        mean(&|r| r.mass), mean(&|r| r.sel_err), mean(&|r| r.sel_cos),
        mean(&|r| r.q2_err), mean(&|r| r.q2_cos), mean(&|r| r.full_err), mean(&|r| r.full_cos));
    let mut worst = all.iter().collect::<Vec<_>>();
    worst.sort_by(|a, b| b.q2_err.partial_cmp(&a.q2_err).unwrap());
    println!("# worst q2_err: {:.4} {:.4} {:.4}", worst[0].q2_err, worst[1].q2_err, worst[2].q2_err);
    let mut p10 = all.iter().map(|r| r.q2_cos).collect::<Vec<_>>();
    p10.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("# q2_cos p10 {:.5} median {:.5} min {:.5}", p10[p10.len() / 10], p10[p10.len() / 2], p10[0]);
}

#[allow(clippy::too_many_arguments)]
fn analyze(
    t: usize, head: usize, fr: f64, q: &[f32], bias: &[f32], idx: &[i32],
    kf: &[f32], vf: &[f32], q2k: &[f32], valid: &[usize], nkv_t: usize, nmax: usize, scale: f32,
) -> Row {
    let n = valid[t];
    let kv = head / GQA;
    let qh = &q[head * NQ + t * NQ * NH..][..NQ];
    let kbase = &kf[kv * nmax * 128..][..nmax * 128];
    let vbase = &vf[kv * nmax * 128..][..nmax * 128];
    let cbase = &q2k[kv * nmax * 128..][..nmax * 128];
    let bias_col = |j: usize| bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)];

    let mut s = vec![0.0f32; n];
    let mut c = vec![0.0f32; n];
    for j in 0..n {
        let b = bias_col(j);
        s[j] = scale * dot_n(&kbase[j * 128..][..128], qh, 128) + b;
        c[j] = scale * dot_n(&cbase[j * 128..][..128], qh, 128) + b;
    }
    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let m2 = c.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut w = vec![0.0f32; n];
    let mut w2 = vec![0.0f32; n];
    let mut tot = 0.0f64;
    let mut tot2 = 0.0f64;
    for j in 0..n {
        let e = ((s[j] - m) as f64).exp();
        let e2 = ((c[j] - m2) as f64).exp();
        w[j] = e as f32;
        w2[j] = e2 as f32;
        tot += e;
        tot2 += e2;
    }
    let mut dense = vec![0.0f32; 128];
    for j in 0..n {
        let pj = w[j];
        let v = &vbase[j * 128..][..128];
        for d in 0..128 { dense[d] += pj * v[d]; }
    }
    for d in 0..128 { dense[d] /= tot as f32; }
    let nb = dense.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();

    // full q2 attention (no sparsity)
    let mut full = vec![0.0f32; 128];
    for j in 0..n {
        let pj = w2[j];
        let v = &vbase[j * 128..][..128];
        for d in 0..128 { full[d] += pj * v[d]; }
    }
    let (full_err, full_cos) = quality(&full, tot2, &dense, nb);

    // top-f by q2 score
    let f = ((n as f64 * fr) as usize).max(1).min(n);
    let mut ord: Vec<u32> = (0..n as u32).collect();
    ord.select_nth_unstable_by(f - 1, |&a, &b| c[b as usize].partial_cmp(&c[a as usize]).unwrap());
    ord.truncate(f);
    let mut se = vec![0.0f32; 128];
    let mut q2o = vec![0.0f32; 128];
    let mut stot = 0.0f64;
    let mut stot2 = 0.0f64;
    for &j in &ord {
        let j = j as usize;
        stot += w[j] as f64;
        stot2 += w2[j] as f64;
        let v = &vbase[j * 128..][..128];
        for d in 0..128 {
            se[d] += w[j] * v[d];
            q2o[d] += w2[j] * v[d];
        }
    }
    let mass = stot / tot;
    let (sel_err, sel_cos) = quality(&se, stot, &dense, nb);
    let (q2_err, q2_cos) = quality(&q2o, stot2, &dense, nb);
    Row { frac: fr, mass, sel_err, sel_cos, q2_err, q2_cos, full_err, full_cos }
}
