// One implementation of the pq88w selector's score function.
//
// It is shared by the analyzer (attn-refine, ground truth), and by the CPU
// emulator of the GPU pipeline (pq-sim). The defect this file exists to catch
// was a divergence between two copies of this math: the GPU's LUT kernel built
// every token's table from token 0's query, so the ranking was right-shaped and
// wrong-keyed. Two implementations of the same formula must not exist.
#![allow(clippy::too_many_arguments)]

pub const NKV: usize = 8;
pub const DIM: usize = 128;
pub const NSPLIT: usize = 8;
pub const KSUB: usize = 256;
pub const SDIM: usize = DIM / NSPLIT; // 16

pub fn apply_mat(m: &[f64], n: usize, x: &[f32], out: &mut [f32]) {
    for i in 0..n {
        let mut s = 0.0f64;
        let row = &m[i * n..i * n + n];
        for k in 0..n {
            s += row[k] * x[k] as f64;
        }
        out[i] = s as f32;
    }
}

/// The 2048 code entries for one (whitened) query, plus the uncoded mean term in
/// slot `NSPLIT*KSUB`. `wq` = W_q(q) is the whitened query of the *KV head* the
/// codebook belongs to.
pub fn build_lut(wq: &[f32], cent: &[f32], ksub: usize, scale: f32, lut: &mut [f32]) {
    let dim = SDIM;
    for s in 0..NSPLIT {
        let qs = &wq[s * dim..][..dim];
        let cb = &cent[s * ksub * dim..][..ksub * dim];
        for c in 0..ksub {
            let cv = &cb[c * dim..][..dim];
            let mut acc = 0.0f32;
            for d in 0..dim {
                acc += qs[d] * cv[d];
            }
            lut[s * ksub + c] = scale * acc;
        }
    }
}

/// The uncoded-mean scalar: scale * (W_q(q) . mean_kv).
pub fn mean_dot(wq: &[f32], mean: &[f32], scale: f32) -> f32 {
    let mut mdot = 0.0f32;
    for d in 0..DIM {
        mdot += wq[d] * mean[d];
    }
    mdot * scale
}

/// score_j = mdot + sum_s lut[s][code_s[j]] + bias[idx[j] + 1025*head]
pub fn score_from_lut(
    lut: &[f32],
    mdot: f32,
    codes: &[u8],
    kv: usize,
    n: usize,
    bias: &[f32],
    idx: &[i32],
    head: usize,
    ksub: usize,
    out: &mut [f32],
) {
    let _ = kv;
    for j in 0..n {
        let mut acc = mdot + bias[idx[j] as usize + 1025 * head];
        let base = j * NSPLIT;
        for s in 0..NSPLIT {
            acc += lut[s * ksub + codes[base + s] as usize];
        }
        out[j] = acc;
    }
}

/// The analyzer's entry point: whiten the query with the KV head's Sigma^-1/2,
/// build that head's LUT, score every key.
pub fn pq_scores(
    cent: &[f32],
    codes: &[u8],
    whiten: &[f64],
    mean: &[f32],
    ksub: usize,
    q: &[f32],
    n: usize,
    bias: &[f32],
    idx: &[i32],
    scale: f32,
    head: usize,
    lut: &mut [f32],
    out: &mut [f32],
) {
    let kv = head / 3;
    let mut wq = [0.0f32; DIM];
    apply_mat(&whiten[kv * DIM * DIM..][..DIM * DIM], DIM, q, &mut wq);
    let cb = &cent[(kv * NSPLIT * ksub) * SDIM..][..NSPLIT * ksub * SDIM];
    build_lut(&wq, cb, ksub, scale, lut);
    let mdot = mean_dot(&wq, &mean[kv * DIM..][..DIM], scale);
    score_from_lut(lut, mdot, codes, kv, n, bias, idx, head, ksub, out);
}
