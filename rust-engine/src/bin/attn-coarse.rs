// Two-stage KV retrieval test on the real 128K attention dump.
//
// Stage 1 scans a coarse key representation (q2/q3/full or random-projection int4/int8)
// and keeps the top-C candidates per query head. Stage 2 reranks only those candidates
// with the exact q4 key. This tool measures:
//   - recall of the true top-256 keys in the candidate set
//   - mass and real attention-output error after exact rerank
//   - bytes per key of each coarse representation
//
// Usage: attn-coarse <dump-dir> [cand=1024]

use std::collections::HashSet;
use std::env;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const GQA: usize = NH / NKV;
const TOP: usize = 256;      // keys kept for the exact attention
const KEEP: usize = 2048;    // exact top keys stored for evaluation/rerank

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

// Rademacher projection matrix, D x 128
fn projection(d: usize) -> Vec<f32> {
    let mut r = vec![0.0f32; d * 128];
    let mut s = 0x1234_5678u32;
    let inv = 1.0 / (d as f32).sqrt();
    for v in r.iter_mut() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        *v = if s & 1 == 0 { inv } else { -inv };
    }
    r
}

#[derive(Clone)]
struct Exact {
    idx: Vec<u32>,   // top KEEP by exact score, desc
    w: Vec<f32>,     // e^(s - max)
    tot: f64,
}

struct Method {
    name: String,
    bytes: f64,
    data: Vec<f32>,  // dequantized coarse keys [kv][n][D]
    dim: usize,
    proj: Option<Vec<f32>>, // D x 128 for random projections
}

fn quantize(k: &[f32], bits: u32, dim: usize, out: &mut [f32]) {
    let levels = ((1u32 << bits) - 1) as f32;
    let half = levels / 2.0;
    let mut amax = 0.0f32;
    for i in 0..dim { amax = amax.max(k[i].abs()); }
    let d = if amax > 0.0 { amax / half } else { 0.0 };
    if d == 0.0 { for i in 0..dim { out[i] = 0.0; } return; }
    for i in 0..dim {
        let q = ((k[i] / d + half).round()).clamp(0.0, levels);
        out[i] = (q - half) * d;
    }
}

fn project(k: &[f32], p: &[f32], dim: usize, out: &mut [f32]) {
    for d in 0..dim {
        let row = &p[d * 128..][..128];
        out[d] = dot_n(k, row, 128);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 { eprintln!("usage: attn-coarse <dump-dir> [cand=1024]"); std::process::exit(2); }
    let dir = &args[1];
    let cand: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1024);

    let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
    let mut scale = 0.0f32;
    let mut il = -1;
    for line in meta.lines() {
        if let Some(v) = line.strip_prefix("kq_scale=") { scale = v.parse().unwrap(); }
        if let Some(v) = line.strip_prefix("il=") { il = v.parse().unwrap(); }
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
    eprintln!("il={il} nt={nt} nkv_t={nkv_t} valid={nmax} cand={cand}");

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

    // pass 1: exact scores/scores' top-KEEP per (t,h), dense output error reference
    let exacts: Mutex<Vec<Option<Exact>>> = Mutex::new((0..nt * NH).map(|_| None).collect());
    let next = AtomicUsize::new(0);
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(6);
    eprintln!("pass 1: exact top-{KEEP} per query-head");
    std::thread::scope(|s| {
        for _ in 0..nthreads {
            s.spawn(|| loop {
                let t = next.fetch_add(1, Ordering::Relaxed);
                if t >= nt { break; }
                let mut local = Vec::new();
                for head in 0..NH {
                    local.push((t * NH + head, exact_top(t, head, &q, &bias, &idx, &kf, &valid, nkv_t, nmax, scale)));
                }
                let mut e = exacts.lock().unwrap();
                for (i, v) in local { e[i] = Some(v); }
            });
        }
    });
    let exacts = exacts.into_inner().unwrap();
    let exacts: Vec<Exact> = exacts.into_iter().map(|x| x.unwrap()).collect();

    let mut methods: Vec<Method> = Vec::new();
    methods.push(Method { name: "q2".into(), bytes: 34.0, data: Vec::new(), dim: 128, proj: None });
    methods.push(Method { name: "q3".into(), bytes: 50.0, data: Vec::new(), dim: 128, proj: None });
    methods.push(Method { name: "rp32i4".into(), bytes: 18.0, data: Vec::new(), dim: 32, proj: Some(projection(32)) });
    methods.push(Method { name: "rp64i4".into(), bytes: 34.0, data: Vec::new(), dim: 64, proj: Some(projection(64)) });
    methods.push(Method { name: "rp32i8".into(), bytes: 34.0, data: Vec::new(), dim: 32, proj: Some(projection(32)) });

    for m in methods.iter_mut() {
        eprintln!("building {} ({} B/key)", m.name, m.bytes);
        m.data = vec![0.0f32; NKV * nmax * m.dim];
        for h in 0..NKV {
            let mut tmp = vec![0.0f32; m.dim];
            for j in 0..nmax {
                let k = &kf[(h * nmax + j) * 128..][..128];
                let out = &mut m.data[(h * nmax + j) * m.dim..][..m.dim];
                match &m.proj {
                    None => {
                        let bits = if m.name == "q2" { 2 } else { 3 };
                        quantize(k, bits, 128, out);
                    }
                    Some(p) => {
                        project(k, p, m.dim, &mut tmp);
                        let bits = if m.name.ends_with("i8") { 8 } else { 4 };
                        quantize(&tmp, bits, m.dim, out);
                    }
                }
            }
        }

        let stats: Mutex<Vec<(f64, f64, f64, f64, f64)>> = Mutex::new(Vec::new());
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| loop {
                    let t = next.fetch_add(1, Ordering::Relaxed);
                    if t >= nt { break; }
                    let mut local = Vec::new();
                    for head in 0..NH {
                        local.push(eval_method(t, head, m, cand, &q, &bias, &idx, &kf, &vf, &valid, nkv_t, nmax, scale, &exacts[t * NH + head]));
                    }
                    stats.lock().unwrap().extend(local);
                });
            }
        });
        let st = stats.into_inner().unwrap();
        let n = st.len() as f64;
        let (rec, rec_all, mass, relerr, cos) = st.iter().fold((0.0, 0.0, 0.0, 0.0, 0.0), |a, x| {
            (a.0 + x.0, a.1 + x.1, a.2 + x.2, a.3 + x.3, a.4 + x.4)
        });
        // worst case
        let mut sorted = st.clone();
        sorted.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap());
        println!("# method={} bytes/key={:.0} cand={} recall_top256={:.4} recall_cand_exact={:.4} mass256={:.5} relerr256={:.6} cos256={:.6}",
            m.name, m.bytes, cand, rec / n, rec_all / n, mass / n, relerr / n, cos / n);
        println!("#   worst mass {:.4} relerr {:.4} cos {:.4} | p10 mass {:.4}", sorted[0].2, sorted[0].3, sorted[0].4,
            sorted[(sorted.len() as f64 * 0.1) as usize].2);
        println!("#   mean bytes/key incl scale: {:.1}", m.bytes);
    }
}

#[allow(clippy::too_many_arguments)]
fn exact_top(
    t: usize, head: usize, q: &[f32], bias: &[f32], idx: &[i32],
    kf: &[f32], valid: &[usize], nkv_t: usize, nmax: usize, scale: f32,
) -> Exact {
    let n = valid[t];
    let kv = head / GQA;
    let qh = &q[head * NQ + t * NQ * NH..][..NQ];
    let kbase = &kf[kv * nmax * 128..][..nmax * 128];
    let mut s = vec![0.0f32; n];
    for j in 0..n {
        s[j] = scale * dot_n(&kbase[j * 128..][..128], qh, 128)
            + bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)];
    }
    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut tot = 0.0f64;
    for x in s.iter() { tot += ((x - m) as f64).exp(); }
    let mut ord: Vec<u32> = (0..n as u32).collect();
    let kk = KEEP.min(n);
    ord.select_nth_unstable_by(kk - 1, |&a, &b| s[b as usize].partial_cmp(&s[a as usize]).unwrap());
    ord.truncate(kk);
    ord.sort_by(|&a, &b| s[b as usize].partial_cmp(&s[a as usize]).unwrap());
    let w = ord.iter().map(|&j| ((s[j as usize] - m) as f64).exp() as f32).collect();
    Exact { idx: ord, w, tot }
}

#[allow(clippy::too_many_arguments)]
fn eval_method(
    t: usize, head: usize, m: &Method, cand: usize, q: &[f32], bias: &[f32], idx: &[i32],
    kf: &[f32], vf: &[f32], valid: &[usize], nkv_t: usize, nmax: usize, scale: f32, ex: &Exact,
) -> (f64, f64, f64, f64, f64) {
    let n = valid[t];
    let kv = head / GQA;
    let qh = &q[head * NQ + t * NQ * NH..][..NQ];
    let cbase = &m.data[kv * nmax * m.dim..][..nmax * m.dim];
    // projected query
    let mut qc = vec![0.0f32; m.dim];
    match &m.proj {
        None => { qc.copy_from_slice(&qh[..m.dim]); }
        Some(p) => { project(qh, p, m.dim, &mut qc); }
    }
    let mut c = vec![0.0f32; n];
    for j in 0..n {
        c[j] = scale * dot_n(&cbase[j * m.dim..][..m.dim], &qc, m.dim)
            + bias[(idx[j + t * nkv_t] as usize) + 1025 * (head + NH * t)];
    }
    let kk = cand.min(n);
    let mut cord: Vec<u32> = (0..n as u32).collect();
    cord.select_nth_unstable_by(kk - 1, |&a, &b| c[b as usize].partial_cmp(&c[a as usize]).unwrap());
    cord.truncate(kk);
    let cset: HashSet<u32> = cord.iter().copied().collect();

    let top: HashSet<u32> = ex.idx.iter().take(TOP).copied().collect();
    let hit = top.iter().filter(|k| cset.contains(k)).count() as f64 / TOP as f64;
    let kept = ex.idx.iter().take(KEEP).filter(|k| cset.contains(k)).count() as f64 / KEEP as f64;

    // exact rerank inside the candidate set, take TOP
    let sel: Vec<u32> = ex.idx.iter().copied().filter(|k| cset.contains(k)).take(TOP).collect();
    // if the candidate set misses exact keys, fill from the candidate-only list by exact score
    // (the true exact scores of candidates outside the stored KEEP are below its cutoff)
    let mut sel = sel;
    if sel.len() < TOP {
        // candidates not in the exact top-KEEP can still fill, but their exact scores are lower;
        // use them in arbitrary order for mass accounting only (rare, measured by recall)
        for &j in cord.iter() {
            if sel.len() >= TOP { break; }
            if !ex.idx.iter().take(KEEP).any(|&x| x == j) { sel.push(j); }
        }
    }
    // mass and output
    let exset: HashSet<u32> = ex.idx.iter().copied().collect();
    let rank: std::collections::HashMap<u32, usize> =
        ex.idx.iter().enumerate().map(|(i, &j)| (j, i)).collect();
    let mut sel: Vec<u32> = ex.idx.iter().copied().filter(|k| cset.contains(k)).take(TOP).collect();
    if sel.len() < TOP {
        for &j in cord.iter() {
            if sel.len() >= TOP { break; }
            if !exset.contains(&j) { sel.push(j); }
        }
    }
    let mut stot = 0.0f64;
    let mut sparse = vec![0.0f32; 128];
    for &j in &sel {
        if let Some(&pos) = rank.get(&j) {
            let w = ex.w[pos] as f64;
            stot += w;
            let v = &vf[(kv * nmax + j as usize) * 128..][..128];
            for d in 0..128 { sparse[d] += w as f32 * v[d]; }
        }
    }
    let inv = 1.0 / stot as f32;
    // dense reference over the exact top-KEEP (captures essentially all mass)
    let mut dense = vec![0.0f32; 128];
    for (pos, &j) in ex.idx.iter().enumerate() {
        let w = ex.w[pos];
        let v = &vf[(kv * nmax + j as usize) * 128..][..128];
        for d in 0..128 { dense[d] += w * v[d]; }
    }
    for d in 0..128 { dense[d] /= ex.tot as f32; }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut dotp = 0.0f64;
    let mut na = 0.0f64;
    for d in 0..128 {
        let a = sparse[d] * inv;
        let b = dense[d];
        num += ((a - b) as f64).powi(2);
        den += (b as f64).powi(2);
        dotp += (a * b) as f64;
        na += (a as f64).powi(2);
    }
    let relerr = (num / den.max(1e-30)).sqrt();
    let cos = dotp / (na.sqrt() * den.sqrt()).max(1e-30);
    let mass = stot / ex.tot;
    (hit, kept, mass, relerr, cos)
}
