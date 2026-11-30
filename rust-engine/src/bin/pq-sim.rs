// pq-sim: the CPU emulator of the GPU pq88w selector, and its comparison
// against the analyzer (ground truth). GPU-free on purpose: the selector's
// correctness question is "does this pipeline rank like the analyzer", and that
// can be answered exactly, key by key, before touching the card.
//
//   pq-sim score  <dump> <pq> [t] [kv] [head]
//       analyzer scores vs the kernel's score, Spearman + top-64 overlap +
//       a chunk histogram of the picks that disagree.
//
//   pq-sim select <dump> <pq> <out-gpsel> [variant]
//       emulate LUT -> threshold -> scan on the CPU and write a GPSEL file that
//       attn-refine consumes with GPU_SEL. Variants: h1 (q[t], the fix),
//       h2 (q[0], the bug), h3 (reversed PQ split order), h4 (codebook indexed
//       by query head instead of KV head). Whichever variant reproduces a real
//       GPU selection exactly is the bug that kernel has.
//
//   pq-sim verify <dump> <pq> <sel-gpsel> [variant]
//       per (token, KV head) set difference between a real GPU selection and
//       the emulation, with the score/threshold delta at each disagreement.
use anyhow::Result;

#[path = "../pqref.rs"]
mod pqref;
use pqref::{DIM, KSUB, NKV, NSPLIT, SDIM};

const NH: usize = 24;
const CHUNK: usize = 2048;
const MAXS: usize = 4096;

// ---------------- io (same dump + cache formats as the analyzer) ----------------
fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_i32(path: &str) -> Vec<i32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_f16(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    b.chunks_exact(2).map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}
fn half_to_f32(h: u16) -> f32 {
    let s = (h >> 15) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            let mut e2 = 127 - 15 + 1; let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 { (s << 31) | (0xff << 23) | (m << 13) }
    else { (s << 31) | ((e + 127 - 15) << 23) | (m << 13) };
    f32::from_bits(bits)
}

struct Sel {
    q: Vec<f32>,        // [t][24][128]
    bias: Vec<f32>,     // [t][24][1025]
    idx: Vec<i32>,      // [t][nkv_t]
    valid: Vec<usize>,
    nt: usize,
    nkv_t: usize,
    nmax: usize,
    scale: f32,
}
impl Sel {
    fn load(dir: &str) -> Sel {
        let meta = std::fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
        let mut scale = 0.0f32;
        for tok in meta.split_whitespace() {
            if let Some(v) = tok.strip_prefix("kq_scale=") { scale = v.parse().unwrap_or(0.0); }
        }
        let q = read_f32(&format!("{dir}/q.bin"));
        let bias = read_f32(&format!("{dir}/bias.bin"));
        let idx = read_i32(&format!("{dir}/index.bin"));
        let mask = read_f16(&format!("{dir}/mask.bin"));
        let nt = q.len() / (NH * DIM);
        let nkv_t = idx.len() / nt;
        let mut valid = vec![0usize; nt];
        for t in 0..nt {
            let mut n = 0;
            for j in 0..nkv_t { if mask[j + t * nkv_t].is_finite() { n += 1; } }
            valid[t] = n;
        }
        let nmax = *valid.iter().max().unwrap();
        Sel { q, bias, idx, valid, nt, nkv_t, nmax, scale }
    }
}

struct Pq {
    whiten: Vec<f64>, // [kv][128][128]
    mean: Vec<f32>,   // [kv][128]
    cent: Vec<f32>,   // [kv][8][256][16]
    codes: Vec<Vec<u8>>, // [kv][nmax*8]
    nmax: usize,
}
fn load_pq(path: &str) -> Pq {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("pq cache {path}: {e}"));
    assert_eq!(&b[0..8], b"RFQP2\0\0\0", "bad pq cache magic");
    let nmax = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
    let bits = u32::from_le_bytes(b[16..20].try_into().unwrap());
    assert_eq!(bits, 8, "8-bit sketch only");
    let mut o = 20usize;
    let mut whiten = vec![0.0f64; NKV * DIM * DIM];
    for x in whiten.iter_mut() {
        *x = f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        o += 8;
    }
    let mut mean = vec![0.0f32; NKV * DIM];
    for x in mean.iter_mut() { *x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; }
    let mut cent = vec![0.0f32; NKV * NSPLIT * KSUB * SDIM];
    for x in cent.iter_mut() { *x = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; }
    let mut codes = Vec::with_capacity(NKV);
    for _ in 0..NKV {
        codes.push(b[o..o + nmax * 8].to_vec());
        o += nmax * 8;
    }
    Pq { whiten, mean, cent, codes, nmax }
}

// ---------------- the kernel's arithmetic, mirrored ----------------
// A hypothesis is one way the shader could have been wired. The defect is
// identified by asking which wiring reproduces the GPU's actual selection.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Hyp {
    /// true: every token reads q[0] (the defect). false: q[t].
    qt0: bool,
    /// which query head feeds the table: 0 = head, 1 = kv, 2 = head%3, 3 = 0.
    qh: u8,
    /// which KV head's codebook/whitening: 0 = head/3, 1 = head%8.
    code: u8,
    /// true: PQ split order reversed between the table and the code stream.
    rev: bool,
}
const H1H: Hyp = Hyp { qt0: false, qh: 0, code: 0, rev: false };
const H2H: Hyp = Hyp { qt0: true, qh: 0, code: 0, rev: false };
const H3H: Hyp = Hyp { qt0: false, qh: 0, code: 0, rev: true };
const H4H: Hyp = Hyp { qt0: false, qh: 0, code: 1, rev: false };

fn wq_of(pq: &Pq, kv: usize, qh: &[f32]) -> [f32; DIM] {
    let mut wq = [0.0f32; DIM];
    let w = &pq.whiten[kv * DIM * DIM..][..DIM * DIM];
    for i in 0..DIM {
        // f64 storage -> f32 mult, f32 accumulate: exactly the shader's loop.
        let mut acc = 0.0f32;
        for c in 0..DIM { acc += (w[i * DIM + c] as f32) * qh[c]; }
        wq[i] = acc;
    }
    wq
}

fn split_map(v: Hyp) -> [usize; NSPLIT] {
    let mut m = [0usize, 1, 2, 3, 4, 5, 6, 7];
    if v.rev { m.reverse(); }
    m
}

fn head_kv(head: usize, v: Hyp) -> usize {
    if v.code == 1 { head % NKV } else { head / 3 }
}

fn qhead(head: usize, v: Hyp) -> usize {
    match v.qh {
        1 => head / 3,
        2 => head % 3,
        3 => 0,
        _ => head,
    }
}

/// The 2049-entry table for one query head, built the way pq_lut.comp builds it.
fn kernel_lut(pq: &Pq, d: &Sel, t: usize, head: usize, v: Hyp, lut: &mut [f32]) -> f32 {
    let qsrc = if v.qt0 { 0 } else { t };
    let kv = head_kv(head, v);
    let qh = &d.q[(qsrc * NH + qhead(head, v)) * DIM..][..DIM];
    let wq = wq_of(pq, kv, qh);
    let cb = &pq.cent[(kv * NSPLIT * KSUB) * SDIM..][..NSPLIT * KSUB * SDIM];
    let m = split_map(v);
    for s in 0..NSPLIT {
        let qs = &wq[s * SDIM..][..SDIM];
        let src = &cb[m[s] * KSUB * SDIM..][..KSUB * SDIM];
        for c in 0..KSUB {
            let cv = &src[c * SDIM..][..SDIM];
            let mut acc = 0.0f32;
            for x in 0..SDIM { acc += qs[x] * cv[x]; }
            lut[s * KSUB + c] = d.scale * acc;
        }
    }
    let mut md = 0.0f32;
    for x in 0..DIM { md += wq[x] * pq.mean[kv * DIM + x]; }
    d.scale * md
}

/// score without bias, exactly the scan's accumulator (mdot + 8 LDS adds).
fn kernel_score(lut: &[f32], mdot: f32, code: &[u8], v: Hyp) -> f32 {
    let m = split_map(v);
    let mut s = mdot;
    for q in 0..NSPLIT { s += lut[q * KSUB + code[m[q]] as usize]; }
    s
}

/// The analyzer's score for the same key, from pqref (f64 whitening, bias added
/// to the score rather than to the threshold).
fn ref_score(pq: &Pq, d: &Sel, t: usize, head: usize, j: usize) -> f32 {
    let kv = head / 3;
    let qh = &d.q[(t * NH + head) * DIM..][..DIM];
    let mut wq = [0.0f32; DIM];
    pqref::apply_mat(&pq.whiten[kv * DIM * DIM..][..DIM * DIM], DIM, qh, &mut wq);
    let cb = &pq.cent[(kv * NSPLIT * KSUB) * SDIM..][..NSPLIT * KSUB * SDIM];
    let mut acc = pqref::mean_dot(&wq, &pq.mean[kv * DIM..][..DIM], d.scale);
    let code = &pq.codes[kv][j * NSPLIT..][..NSPLIT];
    for s in 0..NSPLIT {
        let qs = &wq[s * SDIM..][..SDIM];
        let c = &cb[s * KSUB * SDIM + code[s] as usize * SDIM..][..SDIM];
        let mut a = 0.0f32;
        for x in 0..SDIM { a += qs[x] * c[x]; }
        acc += d.scale * a;
    }
    let ib = &d.idx[t * d.nkv_t..];
    acc + d.bias[t * NH * 1025 + head * 1025 + ib[j] as usize]
}

/// pq_thresh.comp's bisection, on the emulated scores of the stride subsample.
fn threshold(pq: &Pq, d: &Sel, t: usize, head: usize, stride: usize, frac: f32, v: Hyp) -> f32 {
    let n = d.valid[t];
    let mut lut = vec![0.0f32; NSPLIT * KSUB + 1];
    let mdot = kernel_lut(pq, d, t, head, v, &mut lut);
    let ib = &d.idx[t * d.nkv_t..][..n];
    let bb = &d.bias[t * NH * 1025..][..NH * 1025];
    let n_samp = ((n + stride - 1) / stride).min(MAXS);
    let mut sc = Vec::with_capacity(n_samp);
    for ord in 0..n_samp {
        let j = ord * stride;
        if j >= n { break; }
        let code = &pq.codes[head_kv(head, v)][j * NSPLIT..][..NSPLIT];
        sc.push(kernel_score(&lut, mdot, code, v) + bb[ib[j] as usize + 1025 * head]);
    }
    let lo = sc.iter().cloned().fold(f32::INFINITY, f32::min);
    let hi = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let want = ((sc.len() as f32 * frac).ceil() as usize).clamp(1, sc.len().max(2) - 1);
    let (mut a, mut b) = (lo, hi);
    for _ in 0..26 {
        let mid = 0.5 * (a + b);
        let mut c = 0usize;
        for &x in sc.iter() { if x > mid { c += 1; } }
        if c >= want { a = mid; } else { b = mid; }
    }
    b
}

/// Emulate pq_scan.comp for one token and one KV head; returns ascending keys.
fn emulate_kv(pq: &Pq, d: &Sel, t: usize, kv: usize, stride: usize, frac: f32, v: Hyp) -> Vec<u32> {
    let n = d.valid[t];
    // SCAN_TO_NMAX reproduces a scan that was given the tiled length instead of
    // the token's valid length. It exists to identify a GPU that does that.
    let n_scan = if std::env::var("SCAN_TO_NMAX").is_ok() { d.nmax } else { n };
    let nch = n_scan.div_ceil(CHUNK);
    let mut luts = vec![0.0f32; 3 * (NSPLIT * KSUB + 1)];
    let mut mds = [0.0f32; 3];
    let mut thr = [0.0f32; 3];
    for j3 in 0..3 {
        let head = kv * 3 + j3;
        thr[j3] = threshold(pq, d, t, head, stride, frac, v);
        mds[j3] = kernel_lut(pq, d, t, head, v, &mut luts[j3 * 2049..][..2048]);
    }
    let mut out = Vec::new();
    let ib = &d.idx[t * d.nkv_t..];
    let bb = &d.bias[t * NH * 1025..][..NH * 1025];
    let deep_end = n_scan.saturating_sub(1024);
    // EXACT=1 replaces the sampled threshold with the exact per-head top-k
    // (k = ceil(f*n)). It separates "the sample's quantile is a bad threshold"
    // from "the union-of-thresholds is a bad set".
    if std::env::var("EXACT").is_ok() {
        let k = ((frac as f64 * n as f64).ceil() as usize).max(1);
        let mut keep = vec![0u8; n];
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            let mut sc = vec![0.0f32; n];
            let codes = &pq.codes[head_kv(head, v)];
            for j in 0..n {
                let code = &codes[j * NSPLIT..][..NSPLIT];
                sc[j] = kernel_score(&luts[j3 * 2049..][..2048], mds[j3], code, v)
                    + if j < deep_end { bb[1025 * head + 1024] } else { bb[1025 * head + ib[j] as usize] };
            }
            let mut idx: Vec<u32> = (0..n as u32).collect();
            idx.sort_unstable_by(|&a, &b| sc[b as usize].partial_cmp(&sc[a as usize]).unwrap());
            for &x in idx.iter().take(k) { keep[x as usize] = 1; }
        }
        return (0..n as u32).filter(|&x| keep[x as usize] == 1).collect();
    }
    let cd: [&[u8]; 3] = [0, 1, 2].map(|j3| &pq.codes[head_kv(kv * 3 + j3, v)][..]);
    for c in 0..nch {
        let start = c * CHUNK;
        let end = (start + CHUNK).min(n_scan);
        for j in start..end {
            let mut hit = false;
            for j3 in 0..3 {
                let head = kv * 3 + j3;
                let code = &cd[j3][j * NSPLIT..][..NSPLIT];
                let s = kernel_score(&luts[j3 * 2049..][..2048], mds[j3], code, v);
                hit |= if j < deep_end {
                    s > thr[j3] - bb[1025 * head + 1024]
                } else {
                    s + bb[1025 * head + ib[j] as usize] > thr[j3]
                };
            }
            if hit { out.push(j as u32); }
        }
    }
    out.dedup();
    out
}

// ---------------- stats ----------------
fn ranks(x: &[f32]) -> Vec<f64> {
    let mut idx: Vec<u32> = (0..x.len() as u32).collect();
    idx.sort_unstable_by(|&a, &b| x[a as usize].partial_cmp(&x[b as usize]).unwrap());
    let mut r = vec![0.0f64; x.len()];
    for (k, &i) in idx.iter().enumerate() { r[i as usize] = k as f64; }
    r
}
fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut sa, mut sb) = (0.0, 0.0);
    for i in 0..a.len() {
        let (x, y) = (a[i] - ma, b[i] - mb);
        sa += x * x; sb += y * y;
    }
    if sa == 0.0 || sb == 0.0 { return 1.0; }
    let mut sab = 0.0;
    for i in 0..a.len() { sab += (a[i] - ma) * (b[i] - mb); }
    sab / (sa.sqrt() * sb.sqrt())
}
fn topk(x: &[f32], k: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..x.len() as u32).collect();
    idx.sort_unstable_by(|&a, &b| x[b as usize].partial_cmp(&x[a as usize]).unwrap());
    idx.truncate(k);
    idx
}

fn parse_var(s: &str) -> Hyp {
    match s {
        "h1" | "" => H1H,
        "h2" => H2H,
        "h3" => H3H,
        "h4" => H4H,
        other => panic!("variant {other}: have h1..h4"),
    }
}

fn var_name(v: Hyp) -> String {
    if v == H1H { return "h1 q[t]".into(); }
    if v == H2H { return "h2 q[0]".into(); }
    format!("{{qt0:{} qh:{} code:{} rev:{}}}", v.qt0 as u8, v.qh, v.code, v.rev as u8)
}

// ---------------- commands ----------------
fn score_cmd(dir: &str, pqp: &str, t: usize, kv: usize, head: usize) -> Result<()> {
    let d = Sel::load(dir);
    let pq = load_pq(pqp);
    let n = d.valid[t];
    let h0 = head.max(kv * 3);
    println!("dump: nt={} n={} nmax={} scale={}", d.nt, n, d.nmax, d.scale);
    println!("query: t={t} kv={kv} head={h0} keys={n}");
    let mut out = Vec::new();
    for (name, v) in [("h1 (q[t], fixed)", H1H), ("h2 (q[0], bug)", H2H)] {        let mut lut = vec![0.0f32; 2048];
        let md = kernel_lut(&pq, &d, t, h0, v, &mut lut);
        let mut kern = vec![0.0f32; n];
        let ib = &d.idx[t * d.nkv_t..];
        let bb = &d.bias[t * NH * 1025..][..NH * 1025];
        let codes = &pq.codes[head_kv(h0, v)];
        for j in 0..n {
            let code = &codes[j * NSPLIT..][..NSPLIT];
            kern[j] = kernel_score(&lut, md, code, v) + bb[1025 * h0 + ib[j] as usize];
        }
        let mut r = vec![0.0f32; n];
        for j in 0..n { r[j] = ref_score(&pq, &d, t, h0, j); }
        let mut maxd = 0.0f32;
        for j in 0..n { maxd = maxd.max((r[j] - kern[j]).abs()); }
        let sp = pearson(&ranks(&r), &ranks(&kern));
        let tr = topk(&r, 64);
        let tk = topk(&kern, 64);
        let mut inter = 0usize;
        let mut srt = tk.clone(); srt.sort_unstable();
        for &x in &tr { if srt.binary_search(&x).is_ok() { inter += 1; } }
        let mut hist = vec![0usize; (n + CHUNK - 1) / CHUNK];
        let mut srr = tr.clone(); srr.sort_unstable();
        for &x in &tk { if srr.binary_search(&x).is_err() { hist[(x as usize) / CHUNK] += 1; } }
        let nz: Vec<(usize, usize)> = hist.iter().cloned().enumerate().filter(|x| x.1 > 0).collect();
        let am = |x: &[f32]| -> usize {
            let mut b = (f32::NEG_INFINITY, 0usize);
            for (i, &v) in x.iter().enumerate() { if v > b.0 { b = (v, i); } }
            b.1
        };
        println!("{name:20} spearman {sp:.6}  top64-overlap {inter}/64  max|score diff| {maxd:.3e}  \
                  argmax {}  mismatched picks in {} chunks {:?}",
            if am(&r) == am(&kern) { "same" } else { "DIFF" }, nz.len(),
            nz.iter().take(8).collect::<Vec<_>>());
        out.push((sp, inter));
    }
    Ok(())
}

fn select_cmd(dir: &str, pqp: &str, outp: &str, v: Hyp, stride: usize, frac: f32, threads: usize) -> Result<()> {
    let d = Sel::load(dir);
    let pq = load_pq(pqp);
    println!("dump: nt={} nkv_t={} valid {}..{} nmax={} scale={}",
        d.nt, d.nkv_t, d.valid.iter().min().unwrap(), d.valid.iter().max().unwrap(), d.nmax, d.scale);
    println!("variant {v:?}, stride {stride}, frac {frac:.3}, {threads} threads");
    let t0 = std::time::Instant::now();
    // per token: 8 KV heads
    let nch_all = d.nmax.div_ceil(CHUNK);
    let mut sel_out: Vec<Vec<u32>> = vec![Vec::new(); d.nt * NKV];
    let mut tot = 0usize;
    let mut keys = 0usize;
    for t in 0..d.nt {
        let n = d.valid[t];
        keys += n * NKV;
        let got: Vec<Vec<(usize, Vec<u32>)>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for w in 0..threads.min(NKV) {
                let d = &d;
                let pq = &pq;
                hs.push(s.spawn(move || {
                    let mut r = Vec::new();
                    for kv in (w..NKV).step_by(threads.min(NKV)) {
                        r.push((kv, emulate_kv(pq, d, t, kv, stride, frac, v)));
                    }
                    r
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for w in got { for (kv, vv) in w { sel_out[t * NKV + kv] = vv; } }
        let _ = nch_all;
    }
    let elapsed = t0.elapsed().as_secs_f64();
    for t in 0..d.nt {
        for kv in 0..NKV { tot += sel_out[t * NKV + kv].len(); }
    }
    let union = tot as f64 / keys as f64;
    println!("emulated selection in {elapsed:.1} s; union {:.3}% ({} keys/head)", 100.0 * union, tot / (d.nt * NKV));
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GPSEL1\0\0");
    buf.extend_from_slice(&(d.nt as u32).to_le_bytes());
    buf.extend_from_slice(&(NKV as u32).to_le_bytes());
    buf.extend_from_slice(&(d.nmax as u32).to_le_bytes());
    for t in 0..d.nt {
        for kv in 0..NKV {
            let vv = &sel_out[t * NKV + kv];
            buf.extend_from_slice(&(vv.len() as u32).to_le_bytes());
            for &x in vv { buf.extend_from_slice(&x.to_le_bytes()); }
        }
    }
    std::fs::write(outp, &buf)?;
    println!("wrote {outp} ({:.2} MB)", buf.len() as f64 / 1e6);
    Ok(())
}

fn load_gpsel(path: &str) -> (usize, Vec<Vec<u32>>) {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("gpsel {path}: {e}"));
    assert_eq!(&b[0..6], b"GPSEL1", "bad gpsel magic");
    let nt = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    let nkv = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    assert_eq!(nkv, NKV);
    let mut o = 20usize;
    let mut out = vec![Vec::new(); nt * nkv];
    for i in 0..nt * nkv {
        let c = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        out[i] = b[o..o + 4 * c].chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
        o += 4 * c;
    }
    (nt, out)
}

fn verify_cmd(dir: &str, pqp: &str, selp: &str, v: Hyp, stride: usize, frac: f32) -> Result<()> {
    let d = Sel::load(dir);
    let pq = load_pq(pqp);
    let (nt, g) = load_gpsel(selp);
    assert_eq!(nt, d.nt);
    println!("dump nt={} ; gpsel nt={} ; variant {v:?}", d.nt, nt);
    let mut tot_gpu = 0usize;
    let mut tot_emu = 0usize;
    let mut tot_inter = 0usize;
    let mut worst: Vec<(usize, usize, usize, usize, usize)> = Vec::new(); // t,kv,gpu,inter,emu-exclusive
    for t in 0..d.nt {
        for kv in 0..NKV {
            let e = emulate_kv(&pq, &d, t, kv, stride, frac, v);
            let gk = &g[t * NKV + kv];
            let mut a = e.clone(); a.sort_unstable();
            let mut b = gk.clone(); b.sort_unstable();
            let mut inter = 0usize;
            let mut i = 0usize; let mut j = 0usize;
            while i < a.len() && j < b.len() {
                if a[i] == b[j] { inter += 1; i += 1; j += 1; }
                else if a[i] < b[j] { i += 1; } else { j += 1; }
            }
            tot_gpu += b.len();
            tot_emu += a.len();
            tot_inter += inter;
            worst.push((t, kv, b.len(), inter, a.len() - inter));
        }
    }
    worst.sort_unstable_by_key(|x| std::cmp::Reverse(x.2 + x.3 + x.4));
    let sym = tot_gpu + tot_emu - 2 * tot_inter;
    println!("gpu keys {tot_gpu}, emulated keys {tot_emu}, intersection {tot_inter}, \
              symmetric difference {sym} ({:.4}% of gpu)", 100.0 * sym as f64 / tot_gpu.max(1) as f64);
    for (t, kv, ng, inter, ne) in worst.iter().take(6) {
        println!("  t={t:3} kv={kv}  gpu {ng:5}  emu-exclusive {ne:5}  intersection {inter:5}");
    }
    Ok(())
}

/// Diagnostics for one (token, KV head): per-head threshold, the population
/// count above it, and where a real GPU set sits relative to it.
fn dbg_cmd(dir: &str, pqp: &str, t: usize, kv: usize, v: Hyp, stride: usize, frac: f32) -> Result<()> {
    let d = Sel::load(dir);
    let pq = load_pq(pqp);
    let n = d.valid[t];
    let ib = &d.idx[t * d.nkv_t..][..n];
    let bb = &d.bias[t * NH * 1025..][..NH * 1025];
    let deep_end = n.saturating_sub(1024);
    let mut luts = vec![0.0f32; 3 * 2049];
    let mut mds = [0.0f32; 3];
    let mut thr = [0.0f32; 3];
    for j3 in 0..3 {
        let head = kv * 3 + j3;
        thr[j3] = threshold(&pq, &d, t, head, stride, frac, v);
        mds[j3] = kernel_lut(&pq, &d, t, head, v, &mut luts[j3 * 2049..][..2048]);
        let mut cnt = 0usize;
        for j in 0..n {
            let code = &pq.codes[head_kv(head, v)][j * NSPLIT..][..NSPLIT];
            let s = kernel_score(&luts[j3 * 2049..][..2048], mds[j3], code, v);
            let hit = if j < deep_end { s > thr[j3] - bb[1025 * head + 1024] }
                      else { s + bb[1025 * head + ib[j] as usize] > thr[j3] };
            if hit { cnt += 1; }
        }
        println!("  h{} thr {:.6}  pop-above {} ({:.3}%)", kv * 3 + j3, thr[j3], cnt, 100.0 * cnt as f64 / n as f64);
    }
    for j3 in 0..3 {
        let head = kv * 3 + j3;
        let mut below = 0usize;
        let mut minmargin = f32::INFINITY;
        for j in 0..n {
            let code = &pq.codes[head_kv(head, v)][j * NSPLIT..][..NSPLIT];
            let s = kernel_score(&luts[j3 * 2049..][..2048], mds[j3], code, v);
            let hit = if j < deep_end { s > thr[j3] - bb[1025 * head + 1024] }
                      else { s + bb[1025 * head + ib[j] as usize] > thr[j3] };
            let _ = hit;
            if !hit {
                let sc = if j < deep_end { s + bb[1025 * head + 1024] } else { s + bb[1025 * head + ib[j] as usize] };
                minmargin = minmargin.min(thr[j3] - sc);
                below += 1;
            }
        }
        println!("  h{} below-threshold keys {}, closest miss {:.6}", head, below, minmargin);
    }
    Ok(())
}

/// Compare one token's dumped GPU internals (lut, thr, cnt, sel) with the
/// emulator, stage by stage. The first stage that diverges is the bug.
fn gpucheck_cmd(dir: &str, pqp: &str, dbg: &str, t: usize, v: Hyp, stride: usize, frac: f32) -> Result<()> {
    let d = Sel::load(dir);
    let pq = load_pq(pqp);
    let n = d.valid[t];
    let meta = std::fs::read_to_string(format!("{dbg}/dbg-meta.txt")).unwrap_or_default();
    let mut gpu_n = 0usize;
    let mut gpu_ch = 0usize;
    let mut n_chunks = 0usize;
    let mut gpu_frac = frac;
    for line in meta.lines() {
        if let Some(x) = line.strip_prefix("n=") { gpu_n = x.parse()?; }
        if let Some(x) = line.strip_prefix("ch=") { gpu_ch = x.parse()?; }
        if let Some(x) = line.strip_prefix("n_chunks=") { n_chunks = x.parse()?; }
        if let Some(x) = line.strip_prefix("frac=") { gpu_frac = x.parse()?; }
    }
    println!("dump n={n} ; gpu n={gpu_n} ch={gpu_ch} n_chunks={n_chunks} frac={gpu_frac} ; emulator frac={frac} stride={stride}");
    let lutb = read_f32(&format!("{dbg}/lut.bin"));
    let thrb = read_f32(&format!("{dbg}/thr.bin"));
    let cntraw = std::fs::read(format!("{dbg}/cnt.bin"))?;
    let cnt: Vec<u32> = cntraw.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
    let selraw = std::fs::read(format!("{dbg}/sel.bin"))?;
    let sel: Vec<u32> = selraw.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();

    // stage 1: LUT + mdot, head by head
    let mut worst_lut = (0.0f32, 0usize);
    let mut worst_md = (0.0f32, 0usize);
    let mut worst_thr = (0.0f32, 0usize);
    let mut luts = vec![0.0f32; 3 * 2049];
    let mut mds = [0.0f32; 3];
    let mut thr = [0.0f32; 3];
    for head in 0..NH {
        let mut e = vec![0.0f32; 2048];
        let md = kernel_lut(&pq, &d, t, head, v, &mut e);
        for i in 0..2048 {
            let dd = (e[i] - lutb[head * 2049 + i]).abs();
            if dd > worst_lut.0 { worst_lut = (dd, head); }
        }
        let dm = (md - lutb[head * 2049 + 2048]).abs();
        if dm > worst_md.0 { worst_md = (dm, head); }
        let ethr = threshold(&pq, &d, t, head, stride, frac, v);
        let dt = (ethr - thrb[head]).abs();
        if dt > worst_thr.0 { worst_thr = (dt, head); }
        if head < 24 { println!("  head {head:2}  max|lut diff| {:.3e}  |mdot diff| {:.3e}  thr gpu {:.6} emu {:.6} (d {:.3e})",
            (0..2048).map(|i| (e[i]-lutb[head*2049+i]).abs()).fold(0.0f32,f32::max), dm, thrb[head], ethr, dt); }
    }
    println!("stage 1 LUT: worst |diff| {:.3e} at head {}; mdot worst {:.3e} at head {}; thr worst {:.3e} at head {}",
        worst_lut.0, worst_lut.1, worst_md.0, worst_md.1, worst_thr.0, worst_thr.1);

    // stage 2: per-chunk counts, KV head by KV head (thresholds are per head,
    // so they must be rebuilt for each KV head, not reused from kv 0)
    let mut cnt_bad = 0usize;
    let mut cnt_show = 0usize;
    for kv in 0..NKV {
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            mds[j3] = kernel_lut(&pq, &d, t, head, v, &mut luts[j3 * 2049..][..2048]);
            thr[j3] = threshold(&pq, &d, t, head, stride, frac, v);
        }
        for c in 0..gpu_ch {
            let start = c * CHUNK;
            let end = (start + CHUNK).min(n);
            let mut e = 0u32;
            for j in start..end {
                let mut hit = false;
                for j3 in 0..3 {
                    let head = kv * 3 + j3;
                    let code = &pq.codes[head_kv(head, v)][j * NSPLIT..][..NSPLIT];
                    let s = kernel_score(&luts[j3 * 2049..][..2048], mds[j3], code, v);
                    hit |= if j < n.saturating_sub(1024) { s > thr[j3] - d.bias[t * NH * 1025 + 1025 * head + 1024] }
                           else { s + d.bias[t * NH * 1025 + 1025 * head + d.idx[t * d.nkv_t + j] as usize] > thr[j3] };
                }
                if hit { e += 1; }
            }
            let g = cnt[kv * n_chunks + c];
            if g != e {
                cnt_bad += 1;
                if cnt_show < 8 { println!("  cnt mismatch kv {kv} chunk {c}: gpu {g} emu {e}"); cnt_show += 1; }
            }
        }
    }
    println!("stage 2 counts: {cnt_bad} of {} (kv,chunk) cells differ", NKV * gpu_ch);

    // stage 3: the extracted set itself
    let mut g = Vec::new();
    for kv in 0..NKV {
        let mut vv = Vec::new();
        for c in 0..gpu_ch {
            let n_c = cnt[kv * n_chunks + c] as usize;
            let base = (kv * n_chunks + c) * CHUNK;
            vv.extend_from_slice(&sel[base..base + n_c]);
        }
        vv.sort_unstable(); vv.dedup();
        g.push(vv);
    }
    for kv in 0..NKV.min(2) {
        let e = emulate_kv(&pq, &d, t, kv, stride, frac, v);
        let mut a = e.clone(); a.sort_unstable();
        let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
        while i < a.len() && j < g[kv].len() {
            if a[i] == g[kv][j] { inter += 1; i += 1; j += 1; }
            else if a[i] < g[kv][j] { i += 1; } else { j += 1; }
        }
        println!("stage 3 kv {kv}: gpu {} emu {} inter {inter}", g[kv].len(), a.len());
        let over: Vec<u32> = g[kv].iter().cloned().filter(|&x| x as usize >= n).take(8).collect();
        if !over.is_empty() { println!("  gpu keys above valid n: {over:?} (n={n})"); }
    }
    Ok(())
}

/// Is a thresholded set the same set as its own top-k? For one (token, KV
/// head), per query head: the threshold, the population count above it, the
/// exact top-count set's overlap with it, and the score at the boundary.
fn tops_cmd(dir: &str, pqp: &str, t: usize, kv: usize, v: Hyp, stride: usize, frac: f32) -> Result<()> {
    let d = Sel::load(dir);
    let pq = load_pq(pqp);
    let n = d.valid[t];
    let ib = &d.idx[t * d.nkv_t..];
    let bb = &d.bias[t * NH * 1025..][..NH * 1025];
    let deep_end = n.saturating_sub(1024);
    for j3 in 0..3 {
        let head = kv * 3 + j3;
        let mut lut = vec![0.0f32; 2048];
        let md = kernel_lut(&pq, &d, t, head, v, &mut lut);
        let thr = threshold(&pq, &d, t, head, stride, frac, v);
        let codes = &pq.codes[head_kv(head, v)];
        let mut sc = vec![0.0f32; n];
        for j in 0..n {
            let code = &codes[j * NSPLIT..][..NSPLIT];
            let s = kernel_score(&lut, md, code, v);
            sc[j] = s + if j < deep_end { bb[1025 * head + 1024] } else { bb[1025 * head + ib[j] as usize] };
        }
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.sort_unstable_by(|&a, &b| sc[b as usize].partial_cmp(&sc[a as usize]).unwrap());
        let cnt = sc.iter().filter(|&&x| x > thr).count();
        let thrset: Vec<u32> = (0..n as u32).filter(|&x| sc[x as usize] > thr).collect();
        let mut a = thrset.clone(); a.sort_unstable();
        let mut b = idx[..cnt].to_vec(); b.sort_unstable();
        let mut inter = 0usize;
        let mut i = 0usize; let mut j = 0usize;
        while i < a.len() && j < b.len() {
            if a[i] == b[j] { inter += 1; i += 1; j += 1; }
            else if a[i] < b[j] { i += 1; } else { j += 1; }
        }
        println!("head {head:2}: n {n}  thr {thr:.6}  above {cnt} ({:.3}%)  top-{cnt} overlap {inter} ({:.4}%)  \
                  kth score {:.6}  min selected {:.6}  max not-selected {:.6}",
            100.0 * cnt as f64 / n as f64, 100.0 * inter as f64 / cnt.max(1) as f64,
            sc[idx[cnt.min(n - 1)] as usize],
            thrset.iter().map(|&x| sc[x as usize]).fold(f32::INFINITY, f32::min),
            (0..n as u32).filter(|&x| sc[x as usize] <= thr).map(|x| sc[x as usize]).fold(f32::NEG_INFINITY, f32::max));
        
    }
    Ok(())
}

/// How far do the GPU's selected keys sit from the emulated thresholds? If the
/// GPU ran this score, every selected key has a positive best-head margin. A
/// narrow band below zero means a scale/shift; a wide spread means another LUT.
fn band_cmd(dir: &str, pqp: &str, selp: &str, t: usize, kv: usize, v: Hyp, stride: usize, frac: f32) -> Result<()> {
    let d = Sel::load(dir);
    let pq = load_pq(pqp);
    let (_, g) = load_gpsel(selp);
    let n = d.valid[t];
    let ib = &d.idx[t * d.nkv_t..];
    let bb = &d.bias[t * NH * 1025..][..NH * 1025];
    let deep_end = n.saturating_sub(1024);
    let mut luts = vec![0.0f32; 3 * 2049];
    let mut mds = [0.0f32; 3];
    let mut thr = [0.0f32; 3];
    for j3 in 0..3 {
        let head = kv * 3 + j3;
        thr[j3] = threshold(&pq, &d, t, head, stride, frac, v);
        mds[j3] = kernel_lut(&pq, &d, t, head, v, &mut luts[j3 * 2049..][..2048]);
    }
    let band = |j: usize| -> f32 {
        let mut best = f32::NEG_INFINITY;
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            let code = &pq.codes[head_kv(head, v)][j * NSPLIT..][..NSPLIT];
            let s = kernel_score(&luts[j3 * 2049..][..2048], mds[j3], code, v)
                + if j < deep_end { bb[1025 * head + 1024] } else { bb[1025 * head + ib[j] as usize] };
            best = best.max(s - thr[j3]);
        }
        best
    };
    let mut m: Vec<(f32, u32)> = g[t * NKV + kv].iter().map(|&x| (band(x as usize), x)).collect();
    m.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    println!("variant {v:?}  t={t} kv={kv}  n={n}  gpu keys {}", m.len());
    let q = |p: f64| m[((m.len() as f64 - 1.0) * p) as usize].0;
    println!("gpu margin percentiles: min {:.4} p1 {:.4} p10 {:.4} p50 {:.4} p90 {:.4} max {:.4}",
        m[0].0, q(0.01), q(0.10), q(0.50), q(0.90), m[m.len() - 1].0);
    let neg = m.iter().filter(|x| x.0 <= 0.0).count();
    println!("gpu keys at or below the best emulated threshold: {neg} ({:.2}%)", 100.0 * neg as f64 / m.len() as f64);
    print!("  worst 6:");
    for (dd, k) in m.iter().take(6) { print!(" {k}:{dd:.4}"); }
    println!();
    let mut mx = (f32::NEG_INFINITY, 0u32);
    let gset: std::collections::HashSet<u32> = g[t * NKV + kv].iter().cloned().collect();
    for j in 0..n as u32 {
        if !gset.contains(&j) { let b = band(j as usize); if b > mx.0 { mx = (b, j); } }
    }
    println!("best non-selected key {k} margin {dd:.4}", k = mx.1, dd = mx.0);
    Ok(())
}

/// Search the wiring space for the hypothesis that reproduces a real GPU
/// selection. The bug is whichever entry matches; everything else is a decoy.
fn search_cmd(dir: &str, pqp: &str, selp: &str, stride: usize, frac: f32) -> Result<()> {
    let d = Sel::load(dir);
    let pq = load_pq(pqp);
    let (nt, g) = load_gpsel(selp);
    let toks: Vec<usize> = [0usize, 1, 2, 3, 5, 8, 13, 21, 58, 127].iter().cloned().filter(|&t| t < nt).collect();
    let mut hyps = Vec::new();
    for qt0 in [false, true] {
        for qh in 0..4u8 {
            for code in 0..2u8 {
                for rev in [false, true] {
                    hyps.push(Hyp { qt0, qh, code, rev });
                }
            }
        }
    }
    let mut res: Vec<(f64, f64, Hyp)> = Vec::new();
    for h in hyps {
        let (mut inter, mut tot, mut emu) = (0usize, 0usize, 0usize);
        for &t in &toks {
            for kv in 0..NKV {
                let mut a = emulate_kv(&pq, &d, t, kv, stride, frac, h);
                a.sort_unstable();
                let mut b = g[t * NKV + kv].clone();
                b.sort_unstable();
                let mut i = 0usize; let mut j = 0usize; let mut k = 0usize;
                while i < a.len() && j < b.len() {
                    if a[i] == b[j] { k += 1; i += 1; j += 1; }
                    else if a[i] < b[j] { i += 1; } else { j += 1; }
                }
                inter += k; tot += b.len(); emu += a.len();
            }
        }
        res.push((inter as f64 / tot.max(1) as f64, emu as f64 / tot.max(1) as f64, h));
    }
    res.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("{} tokens x 8 KV heads; ranked by fraction of GPU keys reproduced", toks.len());
    for (f, e, h) in res.iter().take(8) {
        println!("  {f:6.2}% reproduced  (emulated/gpu size {e:.3})  {}", var_name(*h).to_string());
    }
    // per-head detail for the winner
    let best = res[0].2;
    println!("winner per (token, kv): {}", var_name(best));
    for &t in toks.iter().take(4) {
        let mut row = String::new();
        for kv in 0..NKV {
            let mut a = emulate_kv(&pq, &d, t, kv, stride, frac, best);
            a.sort_unstable();
            let mut b = g[t * NKV + kv].clone(); b.sort_unstable();
            let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
            while i < a.len() && j < b.len() {
                if a[i] == b[j] { k += 1; i += 1; j += 1; }
                else if a[i] < b[j] { i += 1; } else { j += 1; }
            }
            row.push_str(&format!(" {:.2}", k as f64 / b.len().max(1) as f64));
        }
        println!("  t={t:3}:{row}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let cmd = a.get(1).map(|s| s.as_str()).unwrap_or("score");
    let dir = a.get(2).cloned().unwrap_or_else(|| "../results/raw/sparse-128k-final/dump".into());
    let pqp = a.get(3).cloned().unwrap_or_else(|| "../results/raw/refine/refine-pq88w.bin".into());
    let threads: usize = std::env::var("THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let stride: usize = std::env::var("STRIDE").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let frac: f32 = std::env::var("FRAC").ok().and_then(|s| s.parse().ok()).unwrap_or(0.055);
    match cmd {
        "score" => {
            let t: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            let kv: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
            let head: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(kv * 3);
            score_cmd(&dir, &pqp, t, kv, head)
        }
        "select" => {
            let outp = a.get(4).cloned().unwrap_or_else(|| "../results/raw/sparse-gpu/sel-cpu-gpsel.bin".into());
            let v = parse_var(a.get(5).map(|s| s.as_str()).unwrap_or("h1"));
            select_cmd(&dir, &pqp, &outp, v, stride, frac, threads)
        }
        "verify" => {
            let selp = a.get(4).cloned().unwrap_or_else(|| "../results/raw/sparse-gpu/sel-gpu.bin".into());
            let v = parse_var(a.get(5).map(|s| s.as_str()).unwrap_or("h1"));
            verify_cmd(&dir, &pqp, &selp, v, stride, frac)
        }
        "dbg" => {
            let t: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            let kv: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
            let v = parse_var(a.get(6).map(|s| s.as_str()).unwrap_or("h1"));
            dbg_cmd(&dir, &pqp, t, kv, v, stride, frac)
        }
        "gpucheck" => {
            let dbg = a.get(4).cloned().unwrap_or_else(|| "../results/raw/sparse-gpu/dbg".into());
            let t: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
            let v = parse_var(a.get(6).map(|s| s.as_str()).unwrap_or("h1"));
            gpucheck_cmd(&dir, &pqp, &dbg, t, v, stride, frac)
        }
        "tops" => {
            let t: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
            let kv: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
            let v = parse_var(a.get(6).map(|s| s.as_str()).unwrap_or("h1"));
            tops_cmd(&dir, &pqp, t, kv, v, stride, frac)
        }
        "band" => {
            let selp = a.get(4).cloned().unwrap_or_else(|| "../results/raw/sparse-gpu/sel-gpu.bin".into());
            let t: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
            let kv: usize = a.get(6).and_then(|s| s.parse().ok()).unwrap_or(0);
            let v = parse_var(a.get(7).map(|s| s.as_str()).unwrap_or("h1"));
            band_cmd(&dir, &pqp, &selp, t, kv, v, stride, frac)
        }
        "search" => {
            let selp = a.get(4).cloned().unwrap_or_else(|| "../results/raw/sparse-gpu/sel-gpu.bin".into());
            search_cmd(&dir, &pqp, &selp, stride, frac)
        }
        other => { eprintln!("unknown command {other} (score|select|verify)"); Ok(()) }
    }
}
