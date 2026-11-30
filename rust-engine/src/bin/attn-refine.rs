// RefineKV / Multipole tail approximation on the real 128K KV dump (CPU only).
//
// The published pipeline keeps the selector's top-f keys and DROPS the rest. This
// analyzer replaces "drop" with one centroid term per 32-key chunk:
//
//   per chunk c (32 consecutive positions) store  kbar[c] (f16, 256 B),
//   vbar[c] (f16, 256 B), mean bias per query head (f16 x3, 6 B), count (1 B)
//   -> 520 B / 32 keys = 16.25 B/key, 10.2% of the 160 B/key exact gather.
//
// Read path (what the kernel would do):
//   U = union of the three query heads' top-f sets (+ optional forced sink/recent)
//   out = [ sum_{j in U} w_j v_j  +  sum_c e_c ( sum_v[c] - sum_{j in U cap c} v_j ) ]
//       / [ sum_{j in U} w_j      +  sum_c e_c ( cnt[c] - |U cap c| ) ]
//   e_c = exp( scale * q . kbar_c + bias_c - m )
// The chunk sums are stored as f16 means, so the residual centroid is
// (cnt*kbar - removed)/r exactly as a kernel would recover it.
//
// Metric: || approx - dense || / || dense || over the 128-dim output and cos,
// against exact dense attention on the same q4 K/V (no re-prefill).
//
// Usage: attn-refine <dump-dir> [out-dir]
//   PHASE=cache   build/reuse the pq88w cache only
//   PHASE=eval    evaluate (default: cache+eval)
//   FGRID=a,b,c   selection fractions (default grid below)
//   THREADS=n

#![allow(non_snake_case, clippy::too_many_arguments)]

use std::env;
use std::fmt::Write as _;
use std::fs;

const NQ: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const DIM: usize = 128;

// ---- cost model: the project's official 500K accounting ----
// dense q4 KV = 4.608 GB/token = 8 visits x 500K keys x 8 heads x 144 B.
// the official figure carries 160 B/key/visit (two 80 B planes incl. padding).
const KEYS_500K: f64 = 500_000.0;
const HEAD_VISITS: f64 = 64.0; // 8 KV heads x 8 global-attention visits
const B_KEY: f64 = 160.0;
const BW_GBS: f64 = 233.0;
const SCAN_MS: f64 = 2.02;
const NONKV_MS: f64 = 39.6;

// chunk record: 256 + 256 + 6 + 1 = 519 -> 520 B
const CHUNK_BYTES: f64 = 520.0;

// ---------------- io ----------------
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
        (sign << 31) | 0x7F80_0000 | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}
/// f32 -> nearest f16 -> f32: what the stored centroid actually is.
fn f16r(x: f32) -> f32 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 255 {
        return half_to_f32(sign | 0x7C00 | if man != 0 { 0x200 } else { 0 });
    }
    let mut e = exp - 127 + 15;
    if e >= 31 {
        return half_to_f32(sign | 0x7C00);
    }
    if e <= 0 {
        if e < -10 {
            return half_to_f32(sign);
        }
        let m = (man | 0x80_0000) >> (1 - e + 13);
        return half_to_f32(sign | m as u16);
    }
    let mut m = (man >> 13) as u16;
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            e += 1;
            if e >= 31 {
                return half_to_f32(sign | 0x7C00);
            }
        }
    }
    half_to_f32(sign | ((e as u16) << 10) | m)
}

// ---------------- math ----------------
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
#[inline]
fn acc1(v: &[f32], w: f32, o: &mut [f32; 128]) {
    for i in (0..128).step_by(8) {
        for u in 0..8 {
            o[i + u] += w * v[i + u];
        }
    }
}
fn quality(sparse: &[f32; 128], stot: f64, dense: &[f32; 128]) -> (f64, f64) {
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
fn kf_(f: f64, n: usize) -> usize {
    (((n as f64) * f).ceil() as usize).max(1).min(n)
}
fn top_order_pool(sc: &[f32], pool: &[u32], kmax: usize, buf: &mut Vec<u32>) {
    buf.clear();
    buf.extend_from_slice(pool);
    if kmax < buf.len() {
        buf.select_nth_unstable_by(kmax - 1, |&a, &b| {
            sc[b as usize].partial_cmp(&sc[a as usize]).unwrap()
        });
        buf.truncate(kmax);
    }
    buf.sort_unstable_by(|&a, &b| sc[b as usize].partial_cmp(&sc[a as usize]).unwrap());
}
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}
fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((s.len() - 1) as f64 * p).round() as usize;
    s[i]
}

// ---------------- dump ----------------
struct Dump {
    q: Vec<f32>,
    bias: Vec<f32>,
    idx: Vec<i32>,
    valid: Vec<usize>,
    kf: Vec<f32>,
    vf: Vec<f32>,
    nt: usize,
    nkv_t: usize,
    nmax: usize,
    scale: f32,
}
fn deq_block(src: &[u8], out: &mut [f32]) {
    // llama.cpp q4_0: [d:f16][16 B]; byte j carries dim j (low) and dim j+16 (high)
    let d = half_to_f32(u16::from_le_bytes([src[0], src[1]]));
    for j in 0..16 {
        let b = src[2 + j];
        let lo = (b & 0x0F) as i32 - 8;
        let hi = (b >> 4) as i32 - 8;
        out[j] = lo as f32 * d;
        out[j + 16] = hi as f32 * d;
    }
}
impl Dump {
    fn load(dir: &str) -> Dump {
        let meta = fs::read_to_string(format!("{dir}/meta.txt")).unwrap_or_default();
        let mut scale = 0.0f32;
        for tok in meta.split_whitespace() {
            if let Some(v) = tok.strip_prefix("kq_scale=") {
                scale = v.parse().unwrap_or(0.0);
            }
        }
        let pick = |stem: &str| -> String {
            let a = format!("{dir}/{stem}.bin");
            if std::path::Path::new(&a).exists() {
                a
            } else {
                format!("{dir}/l5_{stem}.bin")
            }
        };
        let q = read_f32(&pick("q"));
        let bias = read_f32(&pick("bias"));
        let idx = read_i32(&pick("index"));
        let mask = read_f16(&pick("mask"));
        let kb = fs::read(pick("k")).unwrap();
        let vb = fs::read(pick("v")).unwrap();
        let nt = q.len() / (NQ * NH);
        let nkv_t = idx.len() / nt;
        assert_eq!(q.len(), NQ * NH * nt);
        assert_eq!(mask.len(), nkv_t * nt);
        let f16kv = kb.len() == nkv_t * NKV * DIM * 2;
        assert!(f16kv || kb.len() == 72 * NKV * nkv_t, "k size {}", kb.len());
        assert_eq!(vb.len(), kb.len());
        let mut valid = vec![0usize; nt];
        for t in 0..nt {
            let mut n = 0;
            for j in 0..nkv_t {
                if mask[j + t * nkv_t].is_finite() {
                    n += 1;
                }
            }
            valid[t] = n;
        }
        let nmax = *valid.iter().max().unwrap();
        let mut kf = vec![0.0f32; NKV * nmax * DIM];
        let mut vf = vec![0.0f32; NKV * nmax * DIM];
        for h in 0..NKV {
            for j in 0..nmax {
                let dst = &mut kf[(h * nmax + j) * DIM..][..DIM];
                if f16kv {
                    let src = &kb[(j * NKV + h) * 256..][..256];
                    for i in 0..DIM {
                        dst[i] = half_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                    }
                } else {
                    let src = &kb[(j * NKV + h) * 72..][..72];
                    for b in 0..4 {
                        deq_block(&src[b * 18..], &mut dst[b * 32..]);
                    }
                }
                let dst = &mut vf[(h * nmax + j) * DIM..][..DIM];
                if f16kv {
                    let src = &vb[(j * NKV + h) * 256..][..256];
                    for i in 0..DIM {
                        dst[i] = half_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
                    }
                } else {
                    let src = &vb[(j * NKV + h) * 72..][..72];
                    for b in 0..4 {
                        deq_block(&src[b * 18..], &mut dst[b * 32..]);
                    }
                }
            }
        }
        eprintln!(
            "dump: nt={nt} nkv_t={nkv_t} valid={}..{nmax} scale={scale} kv={}",
            valid.iter().min().unwrap(),
            if f16kv { "f16" } else { "q4_0" }
        );
        Dump { q, bias, idx, valid, kf, vf, nt, nkv_t, nmax, scale }
    }
}

// ---------------- pq88w selector (ported verbatim from attn-ports / attn-select2) ----------------
struct Pq {
    bits: u32,
    cent: Vec<f32>,
    codes: Vec<Vec<u8>>,
    whiten: Vec<f64>,
    mean: Vec<f32>,
}
impl Pq {
    #[inline]
    fn ksub(&self) -> usize { 1usize << self.bits }
}
fn jacobi_eig(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..24 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-30 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = 0.5 * (aqq - app) / apq;
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let vals: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    (vals, v)
}
fn apply_mat(m: &[f64], n: usize, x: &[f32], out: &mut [f32]) {
    for i in 0..n {
        let mut s = 0.0f64;
        let row = &m[i * n..i * n + n];
        for k in 0..n {
            s += row[k] * x[k] as f64;
        }
        out[i] = s as f32;
    }
}
fn train_pq(kh: &[f32], n: usize, nsplit: usize, bits: u32, stride: usize, iters: usize) -> Vec<f32> {
    let dim = DIM / nsplit;
    let ksub = 1usize << bits;
    let nsamp = (n / stride).max(ksub + 1);
    let mut pts = vec![0.0f32; nsamp * DIM];
    for p in 0..nsamp {
        let j = (p * stride) % n;
        pts[p * DIM..p * DIM + DIM].copy_from_slice(&kh[j * DIM..j * DIM + DIM]);
    }
    let mut cent = vec![0.0f32; nsplit * ksub * dim];
    let mut sum = vec![0.0f32; ksub * dim];
    let mut cnt = vec![0u32; ksub];
    for s in 0..nsplit {
        let off = s * dim;
        let cb = &mut cent[s * ksub * dim..][..ksub * dim];
        for c in 0..ksub {
            let p = (c * 7919 + 13) % nsamp;
            cb[c * dim..c * dim + dim].copy_from_slice(&pts[p * DIM + off..p * DIM + off + dim]);
        }
        for _ in 0..iters {
            for v in sum.iter_mut() {
                *v = 0.0;
            }
            for c in cnt.iter_mut() {
                *c = 0;
            }
            for p in 0..nsamp {
                let pt = &pts[p * DIM + off..p * DIM + off + dim];
                let mut best = 0usize;
                let mut bd = f32::INFINITY;
                for c in 0..ksub {
                    let cv = &cb[c * dim..c * dim + dim];
                    let mut acc = 0.0f32;
                    for d in 0..dim {
                        let t = pt[d] - cv[d];
                        acc += t * t;
                    }
                    if acc < bd {
                        bd = acc;
                        best = c;
                    }
                }
                cnt[best] += 1;
                let sv = &mut sum[best * dim..best * dim + dim];
                for d in 0..dim {
                    sv[d] += pt[d];
                }
            }
            for c in 0..ksub {
                if cnt[c] > 0 {
                    let inv = 1.0 / cnt[c] as f32;
                    for d in 0..dim {
                        cb[c * dim + d] = sum[c * dim + d] * inv;
                    }
                }
            }
        }
    }
    cent
}
fn encode_pq(kh: &[f32], n: usize, cent: &[f32], nsplit: usize, bits: u32) -> Vec<u8> {
    let dim = DIM / nsplit;
    let ksub = 1usize << bits;
    let mut out = vec![0u8; n * nsplit];
    for j in 0..n {
        let k = &kh[j * DIM..j * DIM + DIM];
        for s in 0..nsplit {
            let off = s * dim;
            let cb = &cent[s * ksub * dim..][..ksub * dim];
            let mut best = 0usize;
            let mut bd = f32::INFINITY;
            for c in 0..ksub {
                let cv = &cb[c * dim..c * dim + dim];
                let mut acc = 0.0f32;
                for d in 0..dim {
                    let t = k[off + d] - cv[d];
                    acc += t * t;
                }
                if acc < bd {
                    bd = acc;
                    best = c;
                }
            }
            out[j * nsplit + s] = best as u8;
        }
    }
    out
}
fn build_pq88w(d: &Dump) -> Pq {
    let mut sig = vec![0.0f64; NKV * DIM * DIM];
    for t in 0..d.nt {
        for kv in 0..NKV {
            for j3 in 0..3 {
                let qh = &d.q[(t * NH + kv * 3 + j3) * DIM..][..DIM];
                let sp = &mut sig[kv * DIM * DIM..][..DIM * DIM];
                for a in 0..DIM {
                    let qa = qh[a] as f64;
                    if qa == 0.0 {
                        continue;
                    }
                    for b in 0..DIM {
                        sp[a * DIM + b] += qa * qh[b] as f64;
                    }
                }
            }
        }
    }
    let nq_tot = (d.nt * 3) as f64;
    let mut qmat = vec![0.0f64; NKV * DIM * DIM];
    let mut kmat = vec![0.0f64; NKV * DIM * DIM];
    for kv in 0..NKV {
        let sp = &mut sig[kv * DIM * DIM..][..DIM * DIM];
        for e in sp.iter_mut() {
            *e /= nq_tot;
        }
        let (mut vals, v) = jacobi_eig(sp, DIM);
        let lmax = vals.iter().cloned().fold(0.0f64, f64::max);
        let l0 = lmax * 1e-4;
        for val in vals.iter_mut() {
            if *val < l0 {
                *val = l0;
            }
        }
        let mut mq = vec![0.0f64; DIM * DIM];
        let mut mk = vec![0.0f64; DIM * DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                let mut a = 0.0f64;
                let mut b = 0.0f64;
                for k in 0..DIM {
                    let vik = v[i * DIM + k];
                    let vjk = v[j * DIM + k];
                    a += vik * vjk / vals[k].sqrt();
                    b += vik * vjk * vals[k].sqrt();
                }
                mq[i * DIM + j] = a;
                mk[i * DIM + j] = b;
            }
        }
        qmat[kv * DIM * DIM..][..DIM * DIM].copy_from_slice(&mq);
        kmat[kv * DIM * DIM..][..DIM * DIM].copy_from_slice(&mk);
    }
    let mut kw = vec![0.0f32; NKV * d.nmax * DIM];
    for h in 0..NKV {
        let lh: &[f64] = &kmat[h * DIM * DIM..][..DIM * DIM];
        let kbase = &d.kf[h * d.nmax * DIM..][..d.nmax * DIM];
        let chunk = d.nmax.div_ceil(8).max(1);
        let wbase = &mut kw[h * d.nmax * DIM..][..d.nmax * DIM];
        std::thread::scope(|s| {
            for (ci, part) in wbase.chunks_mut(chunk * DIM).enumerate() {
                s.spawn(move || {
                    let mut tmp = [0.0f32; DIM];
                    for (k, dst) in part.chunks_mut(DIM).enumerate() {
                        let j = ci * chunk + k;
                        if j >= kbase.len() / DIM {
                            break;
                        }
                        apply_mat(lh, DIM, &kbase[j * DIM..][..DIM], &mut tmp);
                        dst.copy_from_slice(&tmp);
                    }
                });
            }
        });
    }
    let bits = env::var("PQ_BITS").ok().and_then(|s| s.parse().ok()).unwrap_or(8u32);
    let mut pq = Pq { bits, cent: Vec::new(), codes: Vec::new(), whiten: qmat, mean: Vec::new() };
    for h in 0..NKV {
        let kh = &kw[h * d.nmax * DIM..][..d.nmax * DIM];
        let mut mu = [0.0f32; DIM];
        for j in 0..d.nmax {
            for x in 0..DIM {
                mu[x] += kh[j * DIM + x];
            }
        }
        for x in 0..DIM {
            mu[x] /= d.nmax as f32;
        }
        let mut kc = vec![0.0f32; d.nmax * DIM];
        for j in 0..d.nmax {
            for x in 0..DIM {
                kc[j * DIM + x] = kh[j * DIM + x] - mu[x];
            }
        }
        pq.mean.extend_from_slice(&mu);
        let c1 = train_pq(&kc, d.nmax, 8, bits, 16, 8);
        let e1 = encode_pq(&kc, d.nmax, &c1, 8, bits);
        pq.cent.extend_from_slice(&c1);
        pq.codes.push(e1);
        eprintln!("  pq{bits}{bits}w kv{h} built");
    }
    pq
}
fn push_f32(v: &mut Vec<u8>, x: &[f32]) {
    for &a in x {
        v.extend_from_slice(&a.to_le_bytes());
    }
}
fn push_f64(v: &mut Vec<u8>, x: &[f64]) {
    for &a in x {
        v.extend_from_slice(&a.to_le_bytes());
    }
}
fn cache_path(outdir: &str) -> String {
    let bits: u32 = env::var("PQ_BITS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    format!("{outdir}/refine-pq{bits}{bits}w.bin")
}
fn save_pq(pq: &Pq, nmax: usize, dir: &str) {
    let mut b = Vec::new();
    b.extend_from_slice(b"RFQP2\0\0\0");
    b.extend_from_slice(&(nmax as u64).to_le_bytes());
    b.extend_from_slice(&pq.bits.to_le_bytes());
    push_f64(&mut b, &pq.whiten);
    push_f32(&mut b, &pq.mean);
    push_f32(&mut b, &pq.cent);
    for c in pq.codes.iter() {
        b.extend_from_slice(c);
    }
    fs::write(cache_path(dir), b).unwrap();
    eprintln!("pq cache written ({:.1} MB)", fs::metadata(cache_path(dir)).unwrap().len() as f64 / 1e6);
}
fn load_pq(nmax: usize, dir: &str) -> Option<Pq> {
    let b = fs::read(cache_path(dir)).ok()?;
    if b.len() < 20 || &b[0..8] != b"RFQP2\0\0\0" {
        return None;
    }
    if u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize != nmax {
        return None;
    }
    let bits = u32::from_le_bytes(b[16..20].try_into().unwrap());
    let mut o = 20usize;
    let take_f64 = |b: &Vec<u8>, o: &mut usize, n: usize| -> Vec<f64> {
        let r = b[*o..*o + n * 8].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        *o += n * 8;
        r
    };
    let take_f32 = |b: &Vec<u8>, o: &mut usize, n: usize| -> Vec<f32> {
        let r = b[*o..*o + n * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        *o += n * 4;
        r
    };
    let whiten = take_f64(&b, &mut o, NKV * DIM * DIM);
    let mean = take_f32(&b, &mut o, NKV * DIM);
    let ksub = 1usize << bits;
    let cent = take_f32(&b, &mut o, NKV * 8 * ksub * 16);
    let mut codes = Vec::new();
    for _ in 0..NKV {
        codes.push(b[o..o + nmax * 8].to_vec());
        o += nmax * 8;
    }
    eprintln!("pq cache loaded");
    Some(Pq { bits, cent, codes, whiten, mean })
}
fn pq_scores(
    pq: &Pq,
    q: &[f32],
    kv: usize,
    n: usize,
    bias: &[f32],
    idx: &[i32],
    scale: f32,
    head: usize,
    lut: &mut [f32],
    out: &mut [f32],
) {
    let mut qt = [0.0f32; DIM];
    apply_mat(&pq.whiten[kv * DIM * DIM..][..DIM * DIM], DIM, q, &mut qt);
    let dim = 16usize;
    let ksub = pq.ksub();
    for s in 0..8 {
        let qs = &qt[s * dim..][..dim];
        let cb = &pq.cent[(kv * 8 * ksub + s * ksub) * dim..][..ksub * dim];
        for c in 0..ksub {
            let cv = &cb[c * dim..][..dim];
            let mut acc = 0.0f32;
            for d in 0..dim {
                acc += qs[d] * cv[d];
            }
            lut[s * ksub + c] = scale * acc;
        }
    }
    let mut mdot = 0.0f32;
    let mu = &pq.mean[kv * DIM..][..DIM];
    for d in 0..DIM {
        mdot += qt[d] * mu[d];
    }
    mdot *= scale;
    let codes = &pq.codes[kv];
    for j in 0..n {
        let mut acc = mdot + bias[idx[j] as usize + 1025 * head];
        let base = j * 8;
        for s in 0..8 {
            acc += lut[s * ksub + codes[base + s] as usize];
        }
        out[j] = acc;
    }
}

// ---------------- evaluation ----------------
#[derive(Clone, Copy, PartialEq, Debug)]
enum Tail {
    None,
    Cov(u32),  // percent of chunks (by pq mass) whose centroid is read
    Gain(u32), // same, but the chunk mass is scaled by a stored per-chunk gain
    Oracle,    // exact residual mass, centroid value: isolates V smearing
}
fn tail_name(t: Tail) -> String {
    match t {
        Tail::None => "none".into(),
        Tail::Cov(p) => format!("chunk-{p}"),
        Tail::Gain(p) => format!("chunk-{p}+mass"),
        Tail::Oracle => "oracle-mass".into(),
    }
}
fn tail_frac(t: Tail) -> f64 {
    match t {
        Tail::None => 0.0,
        Tail::Cov(p) | Tail::Gain(p) => p as f64 / 100.0,
        Tail::Oracle => 1.0,
    }
}

struct Arm {
    name: &'static str,
    exact_sel: bool,
    sink: bool,
    tails: Vec<Tail>,
}

#[derive(Clone)]
struct Ser {
    err: Vec<f64>,
    cos: Vec<f64>,
    union: f64,
    mass: f64,
    tailcap: f64,
    worst: f64,
    th: (usize, usize),
    n: usize,
    // decision-margin instrument (2026-11-30). Ratios are against the dense row
    // for the same query, so 1.0 = the selector changed nothing.
    m_keep: Vec<f64>,
    mt_keep: Vec<f64>,
    mp_keep: Vec<f64>,
    t10_keep: Vec<f64>,
    ent: Vec<f64>,
    maxp: Vec<f64>,
    ptail: Vec<f64>,
}
impl Ser {
    fn new() -> Self {
        Ser { err: Vec::new(), cos: Vec::new(), union: 0.0, mass: 0.0, tailcap: 0.0, worst: 0.0,
              th: (0, 0), n: 0, m_keep: Vec::new(), mt_keep: Vec::new(), mp_keep: Vec::new(),
              t10_keep: Vec::new(), ent: Vec::new(), maxp: Vec::new(), ptail: Vec::new() }
    }
}

struct Scratch {
    chunk: usize,
    gstride: usize,
    fit: bool,
    gsum: Vec<f32>,
    gcnt: Vec<u32>,
    gg: Vec<f32>,
    lam: f32,
    se: [Vec<f32>; 3],
    w: [Vec<f32>; 3],
    mx: [f32; 3],
    ord: [Vec<u32>; 3],
    pqs: [Vec<f32>; 3],
    pqmx: [f32; 3],
    pool: Vec<u32>,
    stamp: Vec<u32>,
    sv: u32,
    csk: Vec<f32>,
    csv_: Vec<f32>,
    ccnt: Vec<u32>,
    cbias: [Vec<f32>; 3],
    ctw: [Vec<f32>; 3],
    rk: Vec<f32>,
    rv: Vec<f32>,
    rc: Vec<u32>,
    rw: [Vec<f32>; 3],
    touched: Vec<u32>,
    o: [[f32; DIM]; 3],
    st: [f64; 3],
    tcap: [f64; 3],
    acc: [[f32; DIM]; 3],
    stot: [f64; 3],
    cmass: Vec<f32>,
    order: Vec<u32>,
    allc: Vec<u32>,
    lut: Vec<f32>,
    kvb: Vec<usize>,
    nsel: usize,
    tot_dense: [f64; 3],
    usel: Vec<u32>,          // union members, in the order they entered
    dm: [[f64; 5]; 3],       // dense row: ent, top10, maxp, margin, sum
}
impl Scratch {
    fn new(nmax: usize, chunk: usize) -> Self {
        let nch = nmax.div_ceil(chunk) + 1;
        let gstride = nch;
        Scratch {
            chunk,
            gstride,
            fit: false,
            gsum: vec![0.0; NKV * 3 * gstride],
            gcnt: vec![0; NKV * 3 * gstride],
            gg: vec![1.0; NKV * 3 * gstride],
            lam: 1.0,
            se: std::array::from_fn(|_| vec![0.0; nmax]),
            w: std::array::from_fn(|_| vec![0.0; nmax]),
            mx: [0.0; 3],
            ord: std::array::from_fn(|_| Vec::with_capacity(nmax / 4)),
            pqs: std::array::from_fn(|_| vec![0.0; nmax]),
            pqmx: [0.0; 3],
            pool: Vec::with_capacity(nmax),
            stamp: vec![0; nmax],
            sv: 0,
            csk: vec![0.0; nch * DIM],
            csv_: vec![0.0; nch * DIM],
            ccnt: vec![0; nch],
            cbias: std::array::from_fn(|_| vec![0.0; nch]),
            ctw: std::array::from_fn(|_| vec![0.0; nch]),
            rk: vec![0.0; nch * DIM],
            rv: vec![0.0; nch * DIM],
            rc: vec![0; nch],
            rw: std::array::from_fn(|_| vec![0.0; nch]),
            touched: Vec::with_capacity(nch),
            o: [[0.0; DIM]; 3],
            st: [0.0; 3],
            tcap: [0.0; 3],
            acc: [[0.0; DIM]; 3],
            stot: [0.0; 3],
            cmass: Vec::with_capacity(nch),
            order: Vec::with_capacity(nch),
            allc: (0..nch as u32).collect(),
            lut: vec![0.0; 8 * 256],  // resized on first use for 4-bit sketches
            kvb: vec![0; 3],
            nsel: 0,
            tot_dense: [0.0; 3],
            usel: Vec::with_capacity(nmax / 4),
            dm: [[0.0; 5]; 3],
        }
    }
}

/// Decision-margin instrument (2026-11-30). This is the statistic that caught
/// the WHT regression: a change can lower reconstruction error and still make
/// the model hedge, because the winning key stops being decisive. Reported for
/// every configuration next to error and bytes:
///
///   ent   - mean attention entropy of the row
///   t10   - top-10 mass
///   maxp  - largest probability
///   mrg   - top1 - top2 probability ("decision margin")
///
/// `sel` is the retained key list, `w` the dense weights exp(s - m) (the same
/// scale the dense row used), `et` the tail term's unnormalised mass (0 when the
/// tail is dropped). Two readings: normalised over retained keys only (mrg,
/// comparable to the dense row) and with the tail item folded in (mrgT, the
/// distribution the model actually multiplies). Returns
/// [ent, t10, maxp, mrg, p_tail, entT, t10T, maxpT, mrgT].
fn row_stats(w: &[f32], sel: &[u32], et: f64) -> [f64; 9] {
    let mut sum = 0.0f64;
    for &j in sel {
        sum += w[j as usize] as f64;
    }
    let sum = sum.max(1e-30);
    let den = sum + et;
    let mut top = [0.0f64; 10];
    let mut ent = 0.0f64;
    let mut ent_t = 0.0f64;
    for &j in sel {
        let x = w[j as usize] as f64;
        if x <= 0.0 {
            continue;
        }
        let p = x / sum;
        ent -= p * p.ln();
        let pt = x / den;
        ent_t -= pt * pt.ln();
        if x > top[9] {
            let mut i = 9usize;
            while i > 0 && top[i - 1] < x {
                top[i] = top[i - 1];
                i -= 1;
            }
            top[i] = x;
        }
    }
    let t10 = top.iter().sum::<f64>() / sum;
    let maxp = top[0] / sum;
    let mrg = (top[0] - top[1]) / sum;
    let pt = et / den;
    let t10_t = top.iter().sum::<f64>() / den;
    let maxp_t = top[0] / den;
    let mrg_t = (top[0] - top[1]) / den;
    if pt > 0.0 {
        ent_t -= pt * pt.ln();
    }
    [ent, t10, maxp, mrg, pt, ent_t, t10_t, maxp_t, mrg_t]
}

/// Dense reference row for the same instrument: [ent, t10, maxp, mrg, sum].
fn dense_stats(w: &[f32], sum: f64) -> [f64; 5] {
    let mut top = [0.0f32; 10];
    let mut ent = 0.0f64;
    for &x in w.iter() {
        let x = x as f64;
        if x <= 0.0 {
            continue;
        }
        let p = x / sum;
        ent -= p * p.ln();
        let xf = x as f32;
        if xf > top[9] {
            let mut i = 9usize;
            while i > 0 && top[i - 1] < xf {
                top[i] = top[i - 1];
                i -= 1;
            }
            top[i] = xf;
        }
    }
    let t10 = top.iter().map(|&x| x as f64).sum::<f64>() / sum;
    let maxp = top[0] as f64 / sum;
    let mrg = (top[0] - top[1]) as f64 / sum;
    [ent, t10, maxp, mrg, sum]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: attn-refine <dump-dir> [out-dir]");
        std::process::exit(2);
    }
    let dir = &args[1];
    let outdir = args.get(2).cloned().unwrap_or_else(|| ".".to_string());
    fs::create_dir_all(&outdir).ok();
    let phase = env::var("PHASE").unwrap_or_else(|_| "all".to_string());
    let chunk: usize = env::var("CHUNKSZ").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let outname = env::var("OUTNAME").unwrap_or_else(|_| format!("refine-c{chunk}"));
    let d = Dump::load(dir);

    {
        let ib = &d.idx[..d.valid[0].min(24)];
        eprintln!("probe: idx[0..{}] = {:?}", ib.len(), ib);
        eprintln!(
            "probe: idx range {}..{}, valid {}..{} (keys are position ordered, newest last)",
            d.idx[..d.valid[0]].iter().min().unwrap(),
            d.idx[..d.valid[0]].iter().max().unwrap(),
            d.valid.iter().min().unwrap(),
            d.nmax
        );
    }

    let pq = match load_pq(d.nmax, &outdir) {
        Some(p) => p,
        None => {
            let p = build_pq88w(&d);
            save_pq(&p, d.nmax, &outdir);
            p
        }
    };
    if phase == "cache" {
        return;
    }

    let mut fgrid: Vec<f64> = env::var("FGRID")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| {
            vec![0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100, 0.120, 0.150, 0.200, 0.250]
        });
    if fgrid.is_empty() {
        fgrid = vec![0.030, 0.040, 0.050, 0.060, 0.070, 0.080, 0.090, 0.100, 0.120, 0.150, 0.200, 0.250];
    }
    fgrid.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // GPU_SEL: use the GPU selector's union instead of the in-process top-f.
    // The file is GPSEL1: nt, nkv, nmax, then per (t,kv) count + ascending keys.
    let gpu_sel: Option<Vec<Vec<u32>>> = env::var("GPU_SEL").ok().map(|p| {
        let b = fs::read(&p).unwrap_or_else(|e| panic!("gpu sel {p}: {e}"));
        assert_eq!(&b[0..6], b"GPSEL1", "bad gpu sel magic");
        let nt = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let nkv = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        let mut o = 20usize;
        let mut out = vec![Vec::new(); nt * nkv];
        for i in 0..nt * nkv {
            let c = u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
            o += 4;
            out[i] = b[o..o + 4 * c].chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
            o += 4 * c;
        }
        eprintln!("gpu selection loaded: {nt} tokens x {nkv} kv heads");
        out
    });
    let fgrid = if gpu_sel.is_some() { vec![0.0] } else { fgrid };
    let lam: f32 = env::var("LAMBDA").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let only_pq = env::var("ARMS").map(|s| s == "pq").unwrap_or(false);
    let gain_mode = env::var("GAIN").unwrap_or_else(|_| "off".to_string());
    let split = env::var("SPLIT").unwrap_or_else(|_| "all".to_string()); let do_even = split != "odd"; let do_odd = split != "even";
    let gfile = format!("{outdir}/refine-gain-c{chunk}.bin");
    let is_fit_main = gain_mode == "fit";
    let gain_table: Option<Vec<f32>> = if gain_mode == "use" {
        let b = fs::read(&gfile).unwrap_or_else(|e| panic!("gain table {gfile}: {e} (run GAIN=fit first)"));
        assert_eq!(&b[0..8], b"RFGN1\0\0\0", "bad gain file");
        let gs = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        let want = d.nmax.div_ceil(chunk) + 1;
        assert_eq!(gs, want, "gain table stride {gs} != {want}");
        Some(b[16..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    } else {
        None
    };

    let mut arms = vec![
        Arm {
            name: "pq88w",
            exact_sel: false,
            sink: false,
            tails: if gain_mode == "use" {
                vec![Tail::None, Tail::Cov(100), Tail::Cov(75), Tail::Cov(50), Tail::Cov(25), Tail::Cov(10), Tail::Gain(100), Tail::Gain(50), Tail::Oracle]
            } else {
                vec![Tail::None, Tail::Cov(100), Tail::Cov(75), Tail::Cov(50), Tail::Cov(25), Tail::Cov(10), Tail::Oracle]
            },
        },
        Arm { name: "exact", exact_sel: true, sink: false, tails: vec![Tail::None] },
        Arm { name: "pq88w+sink", exact_sel: false, sink: true, tails: vec![Tail::None, Tail::Cov(100), Tail::Cov(50)] },
        Arm { name: "exact+sink", exact_sel: true, sink: true, tails: vec![Tail::None] },
    ];
    if only_pq {
        arms.truncate(1);
        arms[0].tails = vec![Tail::None, Tail::Cov(100), Tail::Cov(50), Tail::Gain(100)];
    }
    let nthreads = env::var("THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    let nt = d.nt;
    let per = nt.div_ceil(nthreads);
    let t_all = std::time::Instant::now();
    let mut results: Vec<Vec<Vec<Ser>>> = Vec::new();
    let gfile = format!("{outdir}/refine-gain-c{chunk}.bin");
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for ci in 0..nthreads {
            let lo = ci * per;
            let hi = ((ci + 1) * per).min(nt);
            if lo >= hi {
                continue;
            }
            let arms = &arms;
            let fgrid = &fgrid;
            let d = &d;
            let pq = &pq;
            let gain0 = gain_table.clone();
            let is_fit = gain_mode == "fit";
            let gsel = gpu_sel.clone();
            handles.push(s.spawn(move || {
                let mut sc = Scratch::new(d.nmax, chunk);
                sc.fit = is_fit;
                sc.lam = lam;
                if let Some(g) = &gain0 {
                    sc.gg.copy_from_slice(g);
                }
                let mut local: Vec<Vec<Vec<Ser>>> = arms
                    .iter()
                    .map(|a| (0..fgrid.len()).map(|_| a.tails.iter().map(|_| Ser::new()).collect()).collect())
                    .collect();
                for t in lo..hi {
                    if (t % 2 == 0 && !do_even) || (t % 2 == 1 && !do_odd) {
                        continue;
                    }
                    eval_token(d, gsel.as_deref(), pq, t, arms, fgrid, &mut local, &mut sc);
                }
                (ci, local, sc.gsum, sc.gcnt)
            }));
        }
        let mut merged: Vec<Vec<Vec<Ser>>> = arms
            .iter()
            .map(|a| (0..fgrid.len()).map(|_| a.tails.iter().map(|_| Ser::new()).collect()).collect())
            .collect();
        let gstride = d.nmax.div_ceil(chunk) + 1;
        let mut gsum = vec![0.0f64; NKV * 3 * gstride];
        let mut gcnt = vec![0u32; NKV * 3 * gstride];
        for h in handles {
            let (_, local, gs, gc) = h.join().unwrap();
            for (ai, av) in local.into_iter().enumerate() {
                for (fi, fv) in av.into_iter().enumerate() {
                    for (ti, sv) in fv.into_iter().enumerate() {
                        let dst = &mut merged[ai][fi][ti];
                        dst.err.extend_from_slice(&sv.err);
                        dst.cos.extend_from_slice(&sv.cos);
                        dst.m_keep.extend_from_slice(&sv.m_keep);
                        dst.mt_keep.extend_from_slice(&sv.mt_keep);
                        dst.mp_keep.extend_from_slice(&sv.mp_keep);
                        dst.t10_keep.extend_from_slice(&sv.t10_keep);
                        dst.ent.extend_from_slice(&sv.ent);
                        dst.maxp.extend_from_slice(&sv.maxp);
                        dst.ptail.extend_from_slice(&sv.ptail);
                        dst.union += sv.union;
                        dst.mass += sv.mass;
                        dst.tailcap += sv.tailcap;
                        dst.n += sv.n;
                        if sv.worst > dst.worst {
                            dst.worst = sv.worst;
                            dst.th = sv.th;
                        }
                    }
                }
            }
            for i in 0..gsum.len().min(gs.len()) {
                gsum[i] += gs[i] as f64;
                gcnt[i] += gc[i];
            }
        }
        if is_fit_main {
            let mut b = Vec::with_capacity(gsum.len() * 4 + 16);
            b.extend_from_slice(b"RFGN1\0\0\0");
            b.extend_from_slice(&(gstride as u64).to_le_bytes());
            let mut nz = 0;
            for i in 0..gsum.len() {
                let g = if gcnt[i] > 0 { (gsum[i] / gcnt[i] as f64) as f32 } else { 1.0 };
                if gcnt[i] > 0 {
                    nz += 1;
                }
                b.extend_from_slice(&g.to_le_bytes());
            }
            fs::write(&gfile, b).unwrap();
            eprintln!("gain fit: {nz}/{} chunks calibrated -> {gfile}", gsum.len());
        }
        results = merged;
    });
    let el = t_all.elapsed().as_secs_f64();
    let pairs = results[0][0][0].n;
    let cent_bkey = CHUNK_BYTES / chunk as f64;
    eprintln!("eval: {pairs} pairs, chunk {chunk}, {el:.1} s");

    let mut csv = String::from(
        "arm,tail,chunk,f,union,eff_union,mass,tail_mass_captured,exact_Bkey,cent_Bkey,gb_token,attn_ms,token_ms,toks,out_err,cos,p90,p99,worst,worst_t,worst_h,margin_keep,margin_keep_tail,maxp_keep,top10_keep,entropy,maxp,p_tail\n",
    );
    let mut json = String::from("{\n  \"dump\": \"");
    json.push_str(&dir.replace('\\', "/"));
    let _ = writeln!(json, "\",\n  \"pairs\": {pairs},\n  \"chunk\": {chunk},\n  \"cent_B_key\": {cent_bkey:.4},\n  \"cost_model\": {{\"keys\": {KEYS_500K}, \"head_visits\": {HEAD_VISITS}, \"B_key_exact\": {B_KEY}, \"BW_GBs\": {BW_GBS}, \"scan_ms\": {SCAN_MS}, \"nonkv_ms\": {NONKV_MS}}},");
    json.push_str("\n  \"rows\": [\n");
    let mut first = true;
    let mut txt = String::new();
    let _ = writeln!(
        txt,
        "# RefineKV tail centroids, real 128K dump, {pairs} pairs, chunk {chunk} ({cent_bkey:.2} B/key), {el:.0} s.\n\
         # exact B/key = union*160; GB/token = (exact+cent)*500000*64/1e9;\n\
         # attn_ms = GB/233*1000 + 2.02; token_ms = attn + 39.6\n"
    );
    let _ = writeln!(
        txt,
        "{:<12} {:<12} {:>6} {:>7} {:>7} {:>7} {:>8} {:>6} {:>6} {:>7} {:>6} {:>6}",
        "arm", "tail", "f", "union", "eff_un", "out_err", "cos", "GB/tok", "attn", "tok_ms", "tok/s", "tcap"
    );
    for (ai, arm) in arms.iter().enumerate() {
        for (fi, f) in fgrid.iter().enumerate() {
            for (ti, tail) in arm.tails.iter().enumerate() {
                let s = &results[ai][fi][ti];
                if s.n == 0 {
                    continue;
                }
                let rows = s.n as f64;
                let union = s.union / rows;
                let mass = s.mass / rows;
                let tcap = s.tailcap / rows;
                let exact_b = union * B_KEY;
                let cent_b = tail_frac(*tail)
                    * match tail {
                        Tail::Gain(_) => (CHUNK_BYTES + 6.0) / chunk as f64,
                        _ => cent_bkey,
                    };
                let gb = (exact_b + cent_b) * KEYS_500K * HEAD_VISITS / 1e9;
                let attn = gb * 1000.0 / BW_GBS + SCAN_MS;
                let tok = attn + NONKV_MS;
                let tn = tail_name(*tail);
                let _ = writeln!(
                    csv,
                    "{},{},{},{:.3},{:.5},{:.5},{:.4},{:.4},{:.2},{:.2},{:.4},{:.3},{:.2},{:.2},{:.3},{:.6},{:.3},{:.3},{:.3},{},{},{:.5},{:.5},{:.5},{:.5},{:.4},{:.5},{:.5}",
                    arm.name, tn, chunk, f, union, (exact_b + cent_b) / B_KEY, mass, tcap, exact_b, cent_b, gb, attn, tok,
                    1000.0 / tok, 100.0 * mean(&s.err), mean(&s.cos), 100.0 * pct(&s.err, 0.90),
                    100.0 * pct(&s.err, 0.99), 100.0 * s.worst, s.th.0, s.th.1,
                    mean(&s.m_keep), mean(&s.mt_keep), mean(&s.mp_keep), mean(&s.t10_keep),
                    mean(&s.ent), mean(&s.maxp), mean(&s.ptail)
                );
                let _ = writeln!(
                    json,
                    "    {}{{\"arm\": \"{}\", \"tail\": \"{}\", \"chunk\": {}, \"f\": {:.3}, \"union\": {:.5}, \"eff_union\": {:.5}, \"mass\": {:.5}, \"tail_cap\": {:.5}, \"exact_Bkey\": {:.2}, \"cent_Bkey\": {:.2}, \"gb_token\": {:.4}, \"attn_ms\": {:.3}, \"token_ms\": {:.2}, \"toks\": {:.2}, \"out_err\": {:.4}, \"cos\": {:.6}, \"p90\": {:.3}, \"p99\": {:.3}, \"worst\": {:.3}, \"margin_keep\": {:.5}, \"margin_keep_tail\": {:.5}, \"maxp_keep\": {:.5}, \"top10_keep\": {:.5}, \"entropy\": {:.4}, \"maxp\": {:.5}, \"p_tail\": {:.5}}}",
                    if first { "" } else { ",\n" },
                    arm.name, tn, chunk, f, union, (exact_b + cent_b) / B_KEY, mass, tcap, exact_b, cent_b, gb, attn, tok,
                    1000.0 / tok, 100.0 * mean(&s.err), mean(&s.cos), 100.0 * pct(&s.err, 0.90),
                    100.0 * pct(&s.err, 0.99), 100.0 * s.worst,
                    mean(&s.m_keep), mean(&s.mt_keep), mean(&s.mp_keep), mean(&s.t10_keep),
                    mean(&s.ent), mean(&s.maxp), mean(&s.ptail)
                );
                first = false;
                let _ = writeln!(
                    txt,
                    "{:<12} {:<12} {:>6.3} {:>6.2}% {:>6.2}% {:>6.3}% {:>8.5} {:>6.3} {:>6.2} {:>6.2} {:>6.2} {:>6.3}  mrg {:>6.3} tail {:>6.3} maxp {:>6.3} t10 {:>6.3} ptail {:>5.3}",
                    arm.name, tn, f, 100.0 * union, 100.0 * (exact_b + cent_b) / B_KEY,
                    100.0 * mean(&s.err), mean(&s.cos), gb, attn, tok, 1000.0 / tok, tcap,
                    mean(&s.m_keep), mean(&s.mt_keep), mean(&s.mp_keep), mean(&s.t10_keep), mean(&s.ptail)
                );
            }
        }
        let _ = writeln!(txt);
    }
    print!("{txt}");
    fs::write(format!("{outdir}/{outname}.csv"), csv).unwrap();
    fs::write(format!("{outdir}/{outname}.json"), json).unwrap();
    fs::write(format!("{outdir}/{outname}.txt"), txt).unwrap();
}

// ---------------- per-token evaluation ----------------
fn eval_token(
    d: &Dump,
    gpu_sel: Option<&[Vec<u32>]>,
    pq: &Pq,
    t: usize,
    arms: &[Arm],
    fgrid: &[f64],
    out: &mut [Vec<Vec<Ser>>],
    sc: &mut Scratch,
) {
    let n = d.valid[t];
    let chunk = sc.chunk;
    let nch = n.div_ceil(chunk);
    let ib = &d.idx[t * d.nkv_t..][..n];
    let bb = &d.bias[t * NH * 1025..][..NH * 1025];
    let scale = d.scale;
    sc.allc.clear();
    sc.allc.extend(0..nch as u32);
    let kmax = kf_(*fgrid.last().unwrap(), n);
    let mut dense = [[0.0f32; DIM]; 3];
    let gsel = gpu_sel.map(|g| &g[t * NKV..t * NKV + NKV]);

    for kv in 0..NKV {
        let kb = &d.kf[kv * d.nmax * DIM..][..n * DIM];
        let vb = &d.vf[kv * d.nmax * DIM..][..n * DIM];

        // ---- exact scores, weights, dense reference ----
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            let qh = &d.q[(t * NH + head) * DIM..][..DIM];
            let mut m = f32::NEG_INFINITY;
            for j in 0..n {
                let s = scale * dot128(&kb[j * DIM..][..DIM], qh) + bb[ib[j] as usize + 1025 * head];
                sc.se[j3][j] = s;
                m = m.max(s);
            }
            sc.mx[j3] = m;
            let mut tot = 0.0f64;
            for j in 0..n {
                let e = ((sc.se[j3][j] - m) as f64).exp();
                sc.w[j3][j] = e as f32;
                tot += e;
            }
            sc.tot_dense[j3] = tot;
            sc.dm[j3] = dense_stats(&sc.w[j3][..n], tot);
            let mut o = [0.0f32; DIM];
            for j in 0..n {
                acc1(&vb[j * DIM..][..DIM], sc.w[j3][j], &mut o);
            }
            let inv = 1.0 / tot as f32;
            for x in 0..DIM {
                o[x] *= inv;
            }
            dense[j3] = o;
        }

        // ---- chunk store: f16 means, exactly what a writer would emit ----
        for c in 0..nch {
            sc.ccnt[c] = 0;
            for x in 0..DIM {
                sc.csk[c * DIM + x] = 0.0;
                sc.csv_[c * DIM + x] = 0.0;
            }
        }
        for j3 in 0..3 {
            for c in 0..nch {
                sc.cbias[j3][c] = 0.0;
                sc.ctw[j3][c] = 0.0;
            }
        }
        for j in 0..n {
            let c = j / chunk;
            sc.ccnt[c] += 1;
            let kd = &mut sc.csk[c * DIM..][..DIM];
            let vd = &mut sc.csv_[c * DIM..][..DIM];
            for x in 0..DIM {
                kd[x] += kb[j * DIM + x];
                vd[x] += vb[j * DIM + x];
            }
            for j3 in 0..3 {
                let head = kv * 3 + j3;
                sc.cbias[j3][c] += bb[ib[j] as usize + 1025 * head];
                sc.ctw[j3][c] += sc.w[j3][j];
            }
        }
        for c in 0..nch {
            let inv = 1.0 / sc.ccnt[c] as f32;
            for x in 0..DIM {
                sc.csk[c * DIM + x] = f16r(sc.csk[c * DIM + x] * inv) * sc.ccnt[c] as f32;
                sc.csv_[c * DIM + x] = f16r(sc.csv_[c * DIM + x] * inv) * sc.ccnt[c] as f32;
            }
            for j3 in 0..3 {
                sc.cbias[j3][c] = f16r(sc.cbias[j3][c] * inv);
            }
        }

        // ---- selector scores + pq mass per chunk (the read-budget ranking) ----
        for j3 in 0..3 {
            let head = kv * 3 + j3;
            pq_scores(
                pq,
                &d.q[(t * NH + head) * DIM..][..DIM],
                kv,
                n,
                bb,
                ib,
                scale,
                head,
                &mut sc.lut,
                &mut sc.pqs[j3],
            );
            let mut m = f32::NEG_INFINITY;
            for j in 0..n {
                m = m.max(sc.pqs[j3][j]);
            }
            sc.pqmx[j3] = m;
        }
        sc.cmass.clear();
        sc.order.clear();
        for c in 0..nch {
            let lo = c * chunk;
            let hi = ((c + 1) * chunk).min(n);
            let mut acc = 0.0f32;
            for j3 in 0..3 {
                let m = sc.pqmx[j3];
                for j in lo..hi {
                    acc += ((sc.pqs[j3][j] - m) as f64).exp() as f32;
                }
            }
            sc.cmass.push(acc);
            sc.order.push(c as u32);
        }
        let cmass = &sc.cmass;
        sc.order.sort_unstable_by(|&a, &b| cmass[b as usize].partial_cmp(&cmass[a as usize]).unwrap());

        // ---- optional calibration pass: store the chunk's softmax mass. ----
        // gain_c = (sum_j w_j) / (n_c * exp(score of the mean key)) : the Jensen gap
        // that a super-key cannot see. Fitted on even tokens, evaluated on odd.
        if sc.fit {
            let mut kb2 = [0.0f32; DIM];
            for c in 0..nch {
                let nc = sc.ccnt[c] as f32;
                for x in 0..DIM {
                    kb2[x] = sc.csk[c * DIM + x] / nc;
                }
                for j3 in 0..3 {
                    let qh = &d.q[(t * NH + kv * 3 + j3) * DIM..][..DIM];
                    let e = (scale * dot128(&kb2, qh) + sc.cbias[j3][c] - sc.mx[j3]).exp();
                    let g = sc.ctw[j3][c] / (nc * e).max(1e-20);
                    let idx = (kv * 3 + j3) * sc.gstride + c;
                    sc.gsum[idx] += g.clamp(0.05, 40.0);
                    sc.gcnt[idx] += 1;
                }
            }
            continue;
        }

        for (ai, arm) in arms.iter().enumerate() {
            sc.pool.clear();
            sc.pool.extend(0..n as u32);
            sc.kvb.iter_mut().for_each(|x| *x = 0);
            if arm.sink {
                let s0 = 4.min(n);
                let r0 = n.saturating_sub(1024);
                sc.pool.retain(|&x| (x as usize) >= s0 && (x as usize) < r0);
            }
            for j3 in 0..3 {
                let src = if arm.exact_sel { &sc.se[j3] } else { &sc.pqs[j3] };
                top_order_pool(src, &sc.pool, kmax, &mut sc.ord[j3]);
            }
            for j3 in 0..3 {
                sc.acc[j3] = [0.0; DIM];
                sc.stot[j3] = 0.0;
            }
            for &c in sc.touched.iter() {
                let c = c as usize;
                sc.rc[c] = 0;
                for j3 in 0..3 {
                    sc.rw[j3][c] = 0.0;
                }
                for x in 0..DIM {
                    sc.rk[c * DIM + x] = 0.0;
                    sc.rv[c * DIM + x] = 0.0;
                }
            }
            sc.touched.clear();
            sc.usel.clear();
            sc.nsel = 0;
            sc.sv += 1;
            let sv = sc.sv;
            if let Some(g) = gsel {
                for &j in g[kv].iter() {
                    let j = j as usize;
                    if j >= n || sc.stamp[j] == sv { continue; }
                    sc.stamp[j] = sv;
                    sc.nsel += 1;
                    add_key(d, sc, kv, j);
                }
            }

            if arm.sink {
                let s0 = 4.min(n);
                let r0 = n.saturating_sub(1024);
                for j in (0..s0).chain(r0..n) {
                    if sc.stamp[j] == sv {
                        continue;
                    }
                    sc.stamp[j] = sv;
                    sc.nsel += 1;
                    add_key(d, sc, kv, j);
                }
            }

            for (fi, &f) in fgrid.iter().enumerate() {
                let want = kf_(f, n).min(sc.pool.len());
                for j3 in 0..3 {
                    let prev = sc.kvb[j3];
                    if want <= prev {
                        continue;
                    }
                    for k in prev..want {
                        let j = sc.ord[j3][k] as usize;
                        if sc.stamp[j] == sv {
                            continue;
                        }
                        sc.stamp[j] = sv;
                        sc.nsel += 1;
                        add_key(d, sc, kv, j);
                    }
                    sc.kvb[j3] = want;
                }
                let u = sc.nsel as f64 / n as f64;
                let mut mf = 0.0f64;
                for j3 in 0..3 {
                    mf += sc.stot[j3] / sc.tot_dense[j3];
                }
                mf /= 3.0;

                for (ti, tail) in arm.tails.iter().enumerate() {
                    let nread = match tail {
                        Tail::None => 0usize,
                        Tail::Oracle => nch,
                        Tail::Cov(p) | Tail::Gain(p) => (((*p as f64) / 100.0) * nch as f64).ceil() as usize,
                    };
                    for j3 in 0..3 {
                        sc.o[j3] = sc.acc[j3];
                        sc.st[j3] = sc.stot[j3];
                        sc.tcap[j3] = 0.0;
                    }
                    if nread > 0 {
                        for j3 in 0..3 {
                            let qh = &d.q[(t * NH + kv * 3 + j3) * DIM..][..DIM];
                            let m = sc.mx[j3];
                            let oracle = *tail == Tail::Oracle;
                            for &cc in sc.order[..nread.min(nch)].iter() {
                                let c = cc as usize;
                                let r = sc.ccnt[c] as usize - sc.rc[c] as usize;
                                if r == 0 {
                                    continue;
                                }
                                let dv = &sc.rv[c * DIM..][..DIM];
                                if oracle {
                                    let wres = sc.ctw[j3][c] - sc.rw[j3][c];
                                    if wres <= 0.0 {
                                        continue;
                                    }
                                    let g = wres / r as f32;
                                    for x in 0..DIM {
                                        sc.o[j3][x] += g * (sc.csv_[c * DIM + x] - dv[x]);
                                    }
                                    sc.st[j3] += wres as f64;
                                    sc.tcap[j3] += wres as f64;
                                    continue;
                                }
                                let mut kb2 = [0.0f32; DIM];
                                let rin = 1.0 / r as f32;
                                for x in 0..DIM {
                                    kb2[x] = (sc.csk[c * DIM + x] - sc.rk[c * DIM + x]) * rin;
                                }
                                let mut e = (scale * dot128(&kb2, qh) + sc.cbias[j3][c] - m).exp();
                                if !e.is_finite() {
                                    continue;
                                }
                                if let Tail::Gain(_) = tail {
                                    e *= sc.gg[(kv * 3 + j3) * sc.gstride + c];
                                }
                                e *= sc.lam;
                                for x in 0..DIM {
                                    sc.o[j3][x] += e * (sc.csv_[c * DIM + x] - dv[x]);
                                }
                                sc.st[j3] += e as f64 * r as f64;
                                sc.tcap[j3] += e as f64 * r as f64;
                            }
                        }
                    }
                    for j3 in 0..3 {
                        let (er, co) = quality(&sc.o[j3], sc.st[j3], &dense[j3]);
                        let s = &mut out[ai][fi][ti];
                        s.err.push(er);
                        s.cos.push(co);
                        s.union += u;
                        s.mass += mf;
                        s.tailcap += sc.tcap[j3] / sc.tot_dense[j3];
                        s.n += 1;
                        if er > s.worst {
                            s.worst = er;
                            s.th = (t, kv * 3 + j3);
                        }
                        // decision margin, against the dense row of the same query
                        let rs = row_stats(&sc.w[j3], &sc.usel, sc.tcap[j3]);
                        let dm = &sc.dm[j3];
                        s.m_keep.push(rs[3] / dm[3].max(1e-30));
                        s.mt_keep.push(rs[8] / dm[3].max(1e-30));
                        s.mp_keep.push(rs[2] / dm[2].max(1e-30));
                        s.t10_keep.push(rs[1] / dm[1].max(1e-30));
                        s.ent.push(rs[0]);
                        s.maxp.push(rs[2]);
                        s.ptail.push(rs[4]);
                    }
                }
            }
        }
    }
}

/// Add one key to the union: exact weight for all three heads, and into the
/// chunk-residual bookkeeping (so the read path can recover the tail centroid).
fn add_key(d: &Dump, sc: &mut Scratch, kv: usize, j: usize) {
    let kb = &d.kf[kv * d.nmax * DIM + j * DIM..][..DIM];
    let vb = &d.vf[kv * d.nmax * DIM + j * DIM..][..DIM];
    sc.usel.push(j as u32);
    for j3 in 0..3 {
        let w = sc.w[j3][j];
        acc1(vb, w, &mut sc.acc[j3]);
        sc.stot[j3] += w as f64;
    }
    let c = j / sc.chunk;
    if sc.rc[c] == 0 {
        sc.touched.push(c as u32);
    }
    sc.rc[c] += 1;
    let rkd = &mut sc.rk[c * DIM..][..DIM];
    let rvd = &mut sc.rv[c * DIM..][..DIM];
    for x in 0..DIM {
        rkd[x] += kb[x];
        rvd[x] += vb[x];
    }
    for j3 in 0..3 {
        sc.rw[j3][c] += sc.w[j3][j];
    }
}







