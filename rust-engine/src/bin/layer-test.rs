// layer-test: one real physical layer path (blk.0 MoE) from the real GGUF.
//
// Chain:
//   token_embd row (IQ4_XS, CPU) -> tok_norm (RMS, CPU) -> x0
//   GPU: ffn_norm RMS -> router F32 GEMV -> top-8 (host) ->
//        IQ1_S gate_up GEMV x8 -> SiTU -> Q2_0 down GEMV x8 -> weighted sum
// CPU reference: same bytes, f64 dot products.
//
// Also validates the new Q8_0 and Q6_K GEMV kernels on blk.0.attn_k / blk.0.attn_q.
//
// Documented M1 gaps: the attention sublayer and the depth-mix (ffn_res_query) are
// not run, so the MoE input is norm(x0), not the model's exact blk.0 FFN input.

use anyhow::{bail, Result};
use ash::vk;
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;
#[path = "iq1s_table.rs"]
mod iq1s_table;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};
use iq1s_table::IQ1S_GRID;

const RMSNORM_SPV: &[u8] = include_bytes!("../../shaders/rmsnorm_f32.spv");
const F32_GEMV_SPV: &[u8] = include_bytes!("../../shaders/f32_gemv.spv");
const IQ1S_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv.spv");
const Q2_0_GEMV_OFF_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_off.spv");
const Q8_0_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv.spv");
const Q6_K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv.spv");
const SITU_SPV: &[u8] = include_bytes!("../../shaders/situ.spv");
const WEIGHTED_SUM_SPV: &[u8] = include_bytes!("../../shaders/weighted_sum.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush {
    n_rows: u32,
    n_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NormPush {
    n: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Q2OffPush {
    n_rows: u32,
    n_blocks: u32,
    w_row: u32,
    y_row: u32,
    x_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SituPush {
    n_ff: u32,
    n_total: u32,
    n_experts: u32,
    beta: f32,
    lb: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SumPush {
    n_experts: u32,
    n_embd: u32,
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut m = man;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            ((sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)) as u32
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len());
    let mut s = 0.0f64;
    for &v in x {
        s += (v as f64) * (v as f64);
    }
    let inv = 1.0 / ((s / x.len() as f64) + eps as f64).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&v, &wv)| (v as f64 * inv * wv as f64) as f32)
        .collect()
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += a[i] as f64 * b[i] as f64;
    }
    s
}

const IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn dequant_iq4xs_row(raw: &[u8], n: usize) -> Vec<f32> {
    assert!(n % 256 == 0);
    assert_eq!(raw.len(), n / 256 * 136);
    let mut y = vec![0.0f32; n];
    for s in 0..n / 256 {
        let b = &raw[s * 136..(s + 1) * 136];
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
        let sh = u16::from_le_bytes([b[2], b[3]]);
        for ib in 0..8 {
            let sl = b[4 + ib / 2];
            let ls = (((sl >> (4 * (ib % 2))) & 0xf) as u32)
                | ((((sh >> (2 * ib)) & 3) as u32) << 4);
            let dl = d * (ls as f64 - 32.0);
            for j in 0..16 {
                let q = b[8 + ib * 16 + j];
                y[s * 256 + ib * 32 + j] = (dl * IQ4NL[(q & 0xf) as usize] as f64) as f32;
                y[s * 256 + ib * 32 + 16 + j] =
                    (dl * IQ4NL[(q >> 4) as usize] as f64) as f32;
            }
        }
    }
    y
}

fn iq1s_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len() / 256;
    assert_eq!(raw.len(), nb * 50);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 50..(b + 1) * 50];
        let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let qs = &blk[2..34];
        for ib in 0..8 {
            let qh = u16::from_le_bytes([blk[34 + 2 * ib], blk[35 + 2 * ib]]);
            let dl = d * (2.0 * ((qh >> 12) & 7) as f64 + 1.0);
            let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
            let mut s = 0.0f64;
            for l in 0..4 {
                let idx = (qs[ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let g = IQ1S_GRID[idx];
                for j in 0..8 {
                    let v = ((g >> (8 * j)) & 0xff) as u8 as i8;
                    s += (v as f64 + delta) * x[b * 256 + ib * 32 + l * 8 + j] as f64;
                }
            }
            acc += dl * s;
        }
    }
    acc
}

fn q2_0_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len() / 64;
    assert_eq!(raw.len(), nb * 18);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 18..(b + 1) * 18];
        let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        for j in 0..64 {
            let q = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
            acc += ((q as i32 - 1) as f64) * d * x[b * 64 + j] as f64;
        }
    }
    acc
}

fn q8_0_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len() / 32;
    assert_eq!(raw.len(), nb * 34);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 34..(b + 1) * 34];
        let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        for j in 0..32 {
            acc += d * (blk[2 + j] as i8 as f64) * x[b * 32 + j] as f64;
        }
    }
    acc
}

fn q6k_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len() / 256;
    assert_eq!(raw.len(), nb * 210);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = half_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
        for n in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[n * 64 + l] & 0xf) | ((qh[n * 32 + l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[n * 64 + l + 32] & 0xf)
                    | (((qh[n * 32 + l] >> 2) & 3) << 4)) as i32
                    - 32;
                let q3 = ((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[n * 64 + l + 32] >> 4)
                    | (((qh[n * 32 + l] >> 6) & 3) << 4)) as i32
                    - 32;
                let xo = b * 256 + n * 128 + l;
                acc += d * (sc[n * 8 + is] as i8 as f64) * q1 as f64 * x[xo] as f64;
                acc += d * (sc[n * 8 + is + 2] as i8 as f64) * q2 as f64 * x[xo + 32] as f64;
                acc += d * (sc[n * 8 + is + 4] as i8 as f64) * q3 as f64 * x[xo + 64] as f64;
                acc += d * (sc[n * 8 + is + 6] as i8 as f64) * q4 as f64 * x[xo + 96] as f64;
            }
        }
    }
    acc
}

fn repack_iq1s(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 50;
    let mut out = vec![0u8; blocks * 52];
    for b in 0..blocks {
        let s = &raw[b * 50..(b + 1) * 50];
        let d = &mut out[b * 52..(b + 1) * 52];
        d[0..2].copy_from_slice(&s[0..2]);
        d[4..36].copy_from_slice(&s[2..34]);
        d[36..52].copy_from_slice(&s[34..50]);
    }
    out
}

fn repack_q2_0(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 18;
    let mut out = vec![0u8; blocks * 20];
    for b in 0..blocks {
        let s = &raw[b * 18..(b + 1) * 18];
        let d = &mut out[b * 20..(b + 1) * 20];
        d[0..2].copy_from_slice(&s[0..2]);
        d[2..18].copy_from_slice(&s[2..18]);
    }
    out
}

fn repack_q8_0(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 34;
    let mut out = vec![0u8; blocks * 36];
    for b in 0..blocks {
        let s = &raw[b * 34..(b + 1) * 34];
        let d = &mut out[b * 36..(b + 1) * 36];
        d[0..2].copy_from_slice(&s[0..2]);
        d[4..36].copy_from_slice(&s[2..34]);
    }
    out
}

fn repack_q6k(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 210;
    let mut out = vec![0u8; blocks * 212];
    for b in 0..blocks {
        let s = &raw[b * 210..(b + 1) * 210];
        let d = &mut out[b * 212..(b + 1) * 212];
        d[0..208].copy_from_slice(&s[0..208]);
        d[208..210].copy_from_slice(&s[208..210]);
    }
    out
}

fn to_words(bytes: Vec<u8>) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor_required(name)?;
    if t.ggml_type != 0 {
        bail!("{name}: expected F32, got type {}", t.ggml_type);
    }
    let bytes = g.read_tensor(t)?;
    Ok(bytes_to_f32(&bytes))
}

fn check(name: &str, got: &[f32], want: &[f64], tol_abs: f64, tol_rel: f64) -> bool {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f64;
    let mut peak = 0.0f64;
    let mut nonfinite = 0usize;
    for (g, w) in got.iter().zip(want.iter()) {
        if !g.is_finite() || !w.is_finite() {
            nonfinite += 1;
            continue;
        }
        let d = (*g as f64 - *w).abs();
        if d > max_abs {
            max_abs = d;
        }
        if w.abs() > peak {
            peak = w.abs();
        }
    }
    if nonfinite > 0 {
        max_abs = f64::INFINITY;
    }
    let rel = max_abs / peak.max(1e-12);
    let ok = nonfinite == 0 && max_abs <= tol_abs.max(tol_rel * peak);
    println!(
        "{:<34} n={:<6} max_abs={:.3e} rel_peak={:.3e} tol={:.1e}/{:.1e}  {}{}",
        name,
        got.len(),
        max_abs,
        rel,
        tol_abs,
        tol_rel,
        if ok { "PASS" } else { "FAIL" },
        if nonfinite > 0 {
            format!("  nonfinite={nonfinite}")
        } else {
            String::new()
        }
    );
    ok
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let token: u64 = args
        .iter()
        .position(|a| a == "--token")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    let dump = args
        .iter()
        .position(|a| a == "--dump")
        .and_then(|i| args.get(i + 1))
        .cloned();

    let start = Instant::now();
    let gguf = Gguf::open(&model)?;
    println!("open: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    println!("== layer-test: blk.0 MoE from real GGUF ==");
    println!(
        "model: {}  version={}  tensors={}  data_offset={}",
        model,
        gguf.version,
        gguf.tensors.len(),
        gguf.data_offset
    );
    let arch = gguf
        .meta("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let n_embd = gguf.meta_u32("inkling2_loop.embedding_length").unwrap_or(2304) as usize;
    let n_ff = gguf
        .meta_u32("inkling2_loop.expert_feed_forward_length")
        .unwrap_or(1152) as usize;
    let n_expert = gguf.meta_u32("inkling2_loop.expert_count").unwrap_or(128) as usize;
    let n_used = gguf.meta_u32("inkling2_loop.expert_used_count").unwrap_or(8) as usize;
    let eps = gguf
        .meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6);
    let situ_beta = gguf
        .meta_f32("inkling2_loop.activation.situ_beta")
        .unwrap_or(4.0) as f64;
    let situ_lb = gguf
        .meta_f32("inkling2_loop.activation.situ_linear_beta")
        .unwrap_or(25.0) as f64;
    let w_scale = gguf
        .meta_f32("inkling2_loop.expert_weights_scale")
        .unwrap_or(0.0) as f64;
    println!(
        "arch={arch} n_embd={n_embd} n_ff={n_ff} experts={n_expert}/{n_used} eps={eps:.2e} situ=({situ_beta:.1},{situ_lb:.1}) w_scale={w_scale:.1} token={token}"
    );

    // ---- real layer-0 input: token_embd row (IQ4_XS) -> tok_norm (RMS) ----
    let t_embd = gguf.tensor_required("token_embd.weight")?;
    if t_embd.ggml_type != 23 {
        bail!("token_embd: expected IQ4_XS (23), got {}", t_embd.ggml_type);
    }
    let emb_raw = gguf.read_rows(t_embd, token, 1)?;
    let emb = dequant_iq4xs_row(&emb_raw, n_embd);
    let tok_norm = read_f32(&gguf, "token_embd_norm.weight")?;
    let emb_rms = (emb.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / n_embd as f64).sqrt();
    let x0 = rms_norm(&emb, &tok_norm, eps);
    let x0_rms = (x0.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / n_embd as f64).sqrt();
    println!(
        "x0: emb_row bytes={} emb_rms={:.6} x0_rms={:.6} x0[0..4]={:?}",
        emb_raw.len(),
        emb_rms,
        x0_rms,
        &x0[..4]
    );

    // ---- tensor sanity ----
    let t_gu = gguf.tensor_required("blk.0.ffn_gate_up_exps.weight")?;
    let t_down = gguf.tensor_required("blk.0.ffn_down_exps.weight")?;
    let t_router = gguf.tensor_required("blk.0.ffn_gate_inp.weight")?;
    let t_q8 = gguf.tensor_required("blk.0.attn_k.weight")?;
    let t_q6 = gguf.tensor_required("blk.0.attn_q.weight")?;
    println!(
        "blk.0: ffn_gate_up type={} dims={:?} | down type={} dims={:?} | router type={} dims={:?} | attn_k type={} dims={:?} | attn_q type={} dims={:?}",
        t_gu.ggml_type, t_gu.dims, t_down.ggml_type, t_down.dims,
        t_router.ggml_type, t_router.dims, t_q8.ggml_type, t_q8.dims,
        t_q6.ggml_type, t_q6.dims
    );
    if t_gu.ggml_type != 19 || t_down.ggml_type != 42 || t_router.ggml_type != 0 {
        bail!("unexpected blk.0 expert/router types");
    }
    if t_q8.ggml_type != 8 || t_q6.ggml_type != 14 {
        bail!("unexpected blk.0 attention dense types");
    }
    let gu_rows = 2 * n_ff;
    let gu_row_bytes = n_embd / 256 * 50;
    let down_row_bytes = n_ff / 64 * 18;
    let q8_row_bytes = n_embd / 32 * 34;
    let q6_row_bytes = n_embd / 256 * 210;

    // ---- CPU reference: ffn norm + router + top-8 ----
    let ffn_norm_w = read_f32(&gguf, "blk.0.ffn_norm.weight")?;
    let router_w = read_f32(&gguf, "blk.0.ffn_gate_inp.weight")?;
    let exp_bias = read_f32(&gguf, "blk.0.exp_probs_b.bias")?;
    // llama.cpp build_lora_mm_id applies these after the expert matmul, not to the weights.
    // ggml-org-format models (Unbound v3) omit the per-expert scale tensors; the
    // upcast BF16 model absorbed them, so the identity is the correct default.
    let gu_scale_all = match gguf.tensor("blk.0.ffn_gate_up_exps.scale") {
        Some(_) => read_f32(&gguf, "blk.0.ffn_gate_up_exps.scale")?,
        None => vec![1.0f32; n_expert],
    };
    let down_scale_all = match gguf.tensor("blk.0.ffn_down_exps.scale") {
        Some(_) => read_f32(&gguf, "blk.0.ffn_down_exps.scale")?,
        None => vec![1.0f32; n_expert],
    };
    if gu_scale_all.len() != n_expert || down_scale_all.len() != n_expert {
        bail!("per-expert scale tensors have the wrong length");
    }
    if router_w.len() != n_expert * n_embd {
        bail!("router size {} != {}", router_w.len(), n_expert * n_embd);
    }
    let cpu_xn = rms_norm(&x0, &ffn_norm_w, eps);
    let cpu_logits: Vec<f64> = (0..n_expert)
        .map(|r| dot_f64(&router_w[r * n_embd..(r + 1) * n_embd], &cpu_xn))
        .collect();
    let sel_probs: Vec<f64> = cpu_logits
        .iter()
        .zip(exp_bias.iter())
        .map(|(&l, &b)| sigmoid(l) + b as f64)
        .collect();
    let mut order: Vec<usize> = (0..n_expert).collect();
    order.sort_by(|&a, &b| {
        sel_probs[b]
            .partial_cmp(&sel_probs[a])
            .unwrap()
            .then(a.cmp(&b))
    });
    let ids: Vec<usize> = order[..n_used].to_vec();
    let margin = sel_probs[order[n_used - 1]] - sel_probs[order[n_used]];
    let raw_w: Vec<f64> = ids.iter().map(|&i| sigmoid(cpu_logits[i])).collect();
    let sum_w: f64 = raw_w.iter().sum();
    let weights: Vec<f32> = raw_w
        .iter()
        .map(|v| (v / sum_w * w_scale) as f32)
        .collect();
    println!(
        "router: top8 ids={:?} weights={:?} margin8-9={:.3e} sum(weights)={:.4}",
        ids,
        weights,
        margin,
        weights.iter().sum::<f32>()
    );
    let gu_scale: Vec<f32> = ids.iter().map(|&id| gu_scale_all[id]).collect();
    let down_scale: Vec<f32> = ids.iter().map(|&id| down_scale_all[id]).collect();
    println!("router: gate_up_scale={:?}", gu_scale);
    println!("router: down_scale={:?}", down_scale);

    // ---- CPU reference: selected expert slabs ----
    let t_ref = Instant::now();
    let mut gu_raw = Vec::with_capacity(n_used * gu_rows * gu_row_bytes);
    let mut gateup_cpu = vec![0f64; n_used * gu_rows];
    let mut max_d = 0.0f32;
    for (e, &id) in ids.iter().enumerate() {
        let raw = gguf.read_rows(t_gu, id as u64 * gu_rows as u64, gu_rows as u64)?;
        for b in 0..raw.len() / 50 {
            let d = half_to_f32(u16::from_le_bytes([raw[b * 50], raw[b * 50 + 1]]));
            if d.abs() > max_d {
                max_d = d.abs();
            }
        }
        for r in 0..gu_rows {
            let row = &raw[r * gu_row_bytes..(r + 1) * gu_row_bytes];
            gateup_cpu[e * gu_rows + r] = iq1s_row_dot(row, &cpu_xn);
        }
        gu_raw.extend_from_slice(&raw);
    }
    let mut gmin = f64::INFINITY;
    let mut gmax = f64::NEG_INFINITY;
    let mut gsum = 0.0f64;
    let mut gsq = 0.0f64;
    let mut gidx = 0usize;
    let mut gbig = 0usize;
    for (i, &v) in gateup_cpu.iter().enumerate() {
        gmin = gmin.min(v);
        gmax = gmax.max(v);
        gsum += v;
        gsq += v * v;
        if v.abs() > 1e4 {
            gbig += 1;
        }
        if v.abs() > gateup_cpu[gidx].abs() {
            gidx = i;
        }
    }
    let gmean = gsum / gateup_cpu.len() as f64;
    let gstd = (gsq / gateup_cpu.len() as f64 - gmean * gmean).sqrt();
    println!(
        "gate_up raw stats: mean={gmean:.3e} std={gstd:.3e} min={gmin:.3e} max={gmax:.3e} |v|>1e4={gbig}/{} max_d={max_d:.3e} argmax(e={},row={})",
        gateup_cpu.len(),
        gidx / gu_rows,
        gidx % gu_rows
    );
    let xmax = x0.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    let xnmax = cpu_xn.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    println!("input: max|x0|={xmax:.4} max|xn|={xnmax:.4}");
    let mut act_cpu = vec![0f64; n_used * n_ff];
    for e in 0..n_used {
        let sc = gu_scale[e] as f64;
        for j in 0..n_ff {
            let g = gateup_cpu[e * gu_rows + j] * sc;
            let u = gateup_cpu[e * gu_rows + n_ff + j] * sc;
            let act = situ_beta * (g / situ_beta).tanh() * sigmoid(g);
            let lin = situ_lb * (u / situ_lb).tanh();
            act_cpu[e * n_ff + j] = act * lin;
        }
    }
    let mut down_raw = Vec::with_capacity(n_used * n_embd * down_row_bytes);
    let mut down_cpu = vec![0f64; n_used * n_embd];
    for (e, &id) in ids.iter().enumerate() {
        let raw = gguf.read_rows(t_down, id as u64 * n_embd as u64, n_embd as u64)?;
        let xact: Vec<f32> = act_cpu[e * n_ff..(e + 1) * n_ff]
            .iter()
            .map(|v| *v as f32)
            .collect();
        for r in 0..n_embd {
            let row = &raw[r * down_row_bytes..(r + 1) * down_row_bytes];
            down_cpu[e * n_embd + r] = q2_0_row_dot(row, &xact);
        }
        down_raw.extend_from_slice(&raw);
    }
    let dmax = down_cpu.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    let dmean = down_cpu.iter().sum::<f64>() / down_cpu.len() as f64;
    println!("down raw stats: mean={dmean:.3e} max|v|={dmax:.3e}");
    // The down result is scaled per expert, then weighted by the router. Folding the
    // fixed per-expert scale into the router weight is exact.
    let eff_w: Vec<f32> = weights
        .iter()
        .zip(down_scale.iter())
        .map(|(&w, &s)| w * s)
        .collect();
    let mut out_cpu = vec![0f64; n_embd];
    for c in 0..n_embd {
        let mut s = 0.0f64;
        for e in 0..n_used {
            s += eff_w[e] as f64 * down_cpu[e * n_embd + c];
        }
        out_cpu[c] = s;
    }
    println!(
        "cpu reference: {} expert slabs, {:.2} s, effective down weights={:?}",
        n_used,
        t_ref.elapsed().as_secs_f64(),
        eff_w
    );
    if let Some(dir) = &dump {
        std::fs::create_dir_all(dir)?;
        std::fs::write(format!("{dir}/x0.bin"), f32_bytes(&x0))?;
        std::fs::write(format!("{dir}/xn_cpu.bin"), f32_bytes(&cpu_xn))?;
        std::fs::write(
            format!("{dir}/act0.bin"),
            f32_bytes(
                &act_cpu[..n_ff]
                    .iter()
                    .map(|v| *v as f32)
                    .collect::<Vec<_>>(),
            ),
        )?;
        println!("dumped x0/xn_cpu/act0 to {dir}");
    }

    // ---- Q8_0 / Q6_K kernel test data ----
    let q8_raw = gguf.read_tensor(t_q8)?;
    let q6_raw = gguf.read_tensor(t_q6)?;
    let q8_rows = (q8_raw.len() / q8_row_bytes) as u32;
    let q6_rows = (q6_raw.len() / q6_row_bytes) as u32;

    // Cross-check values for the independent llama.cpp dequant reference (--dump dir).
    // Dot products use the CPU reference vectors; the sum uses an all-ones vector.
    let ones_xn = vec![1.0f32; n_embd];
    let ones_ff = vec![1.0f32; n_ff];
    println!(
        "layout-ref iq1_s e0r0: dot={:.9e} sum={:.9e}",
        gateup_cpu[0],
        iq1s_row_dot(&gu_raw[..gu_row_bytes], &ones_xn)
    );
    println!(
        "layout-ref q2_0 e0r0: dot={:.9e} sum={:.9e}",
        down_cpu[0],
        q2_0_row_dot(&down_raw[..down_row_bytes], &ones_ff)
    );
    println!(
        "layout-ref q8_0 r0: dot={:.9e} sum={:.9e}",
        q8_0_row_dot(&q8_raw[..q8_row_bytes], &cpu_xn),
        q8_0_row_dot(&q8_raw[..q8_row_bytes], &ones_xn)
    );
    println!(
        "layout-ref q6_k r0: dot={:.9e} sum={:.9e}",
        q6k_row_dot(&q6_raw[..q6_row_bytes], &cpu_xn),
        q6k_row_dot(&q6_raw[..q6_row_bytes], &ones_xn)
    );
    println!(
        "layout-ref iq4_xs token row: sum={:.9e} rms={:.9e}",
        emb.iter().map(|v| *v as f64).sum::<f64>(),
        emb_rms
    );

    // ---- GPU ----
    let gpu = Gpu::new()?;
    println!("gpu: {} (init {:.1} ms)", gpu.name, start.elapsed().as_secs_f64() * 1e3);
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);

    let dx = mk((n_embd * 4) as u64)?;
    let d_norm_w = mk((n_embd * 4) as u64)?;
    let dxn = mk((n_embd * 4) as u64)?;
    let d_router = mk((router_w.len() * 4) as u64)?;
    let d_logits = mk((n_expert * 4) as u64)?;
    let d_grid = mk((IQ1S_GRID.len() * 8) as u64)?;
    let gu_words = to_words(repack_iq1s(&gu_raw));
    let d_gu_w = mk((gu_words.len() * 4) as u64)?;
    let d_gu_y = mk((n_used * gu_rows * 4) as u64)?;
    let d_act = mk((n_used * n_ff * 4) as u64)?;
    let down_words = to_words(repack_q2_0(&down_raw));
    let d_down_w = mk((down_words.len() * 4) as u64)?;
    let d_down_y = mk((n_used * n_embd * 4) as u64)?;
    let d_weights = mk((n_used * 4) as u64)?;
    let d_gu_scale = mk((n_used * 4) as u64)?;
    let d_out = mk((n_embd * 4) as u64)?;

    let q8_words = to_words(repack_q8_0(&q8_raw));
    let d_q8_w = mk((q8_words.len() * 4) as u64)?;
    let d_q8_y = mk((q8_rows as usize * 4) as u64)?;
    let q6_words = to_words(repack_q6k(&q6_raw));
    let d_q6_w = mk((q6_words.len() * 4) as u64)?;
    let d_q6_y = mk((q6_rows as usize * 4) as u64)?;

    let grid_bytes: Vec<u8> = IQ1S_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.upload(&dx, &f32_bytes(&x0))?;
    gpu.upload(&d_norm_w, &f32_bytes(&ffn_norm_w))?;
    gpu.upload(&d_router, &f32_bytes(&router_w))?;
    gpu.upload(&d_grid, &grid_bytes)?;
    gpu.upload(&d_gu_w, bytemuck::cast_slice(&gu_words))?;
    gpu.upload(&d_down_w, bytemuck::cast_slice(&down_words))?;
    gpu.upload(&d_weights, &f32_bytes(&eff_w))?;
    gpu.upload(&d_gu_scale, &f32_bytes(&gu_scale))?;
    gpu.upload(&d_q8_w, bytemuck::cast_slice(&q8_words))?;
    gpu.upload(&d_q6_w, bytemuck::cast_slice(&q6_words))?;

    let p_norm = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    let p_router = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
    let p_iq1s = gpu.pipe(IQ1S_GEMV_SPV, 4, 8)?;
    let p_q2 = gpu.pipe(Q2_0_GEMV_OFF_SPV, 3, 20)?;
    let p_q8 = gpu.pipe(Q8_0_GEMV_SPV, 3, 8)?;
    let p_q6 = gpu.pipe(Q6_K_GEMV_SPV, 3, 8)?;
    let p_situ = gpu.pipe(SITU_SPV, 3, 20)?;
    let p_sum = gpu.pipe(WEIGHTED_SUM_SPV, 3, 8)?;

    gpu.bind(&p_norm, &[&dx, &d_norm_w, &dxn]);
    gpu.bind(&p_router, &[&d_router, &dxn, &d_logits]);
    gpu.bind(&p_iq1s, &[&d_gu_w, &d_grid, &dxn, &d_gu_y]);
    gpu.bind(&p_q2, &[&d_down_w, &d_act, &d_down_y]);
    gpu.bind(&p_situ, &[&d_gu_y, &d_act, &d_gu_scale]);
    gpu.bind(&p_sum, &[&d_weights, &d_down_y, &d_out]);
    gpu.bind(&p_q8, &[&d_q8_w, &dxn, &d_q8_y]);
    gpu.bind(&p_q6, &[&d_q6_w, &dxn, &d_q6_y]);
    println!("pipelines: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);

    let t_gpu = Instant::now();
    gpu.run(|cmd| {
        gpu.dispatch(
            cmd,
            &p_norm,
            bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }),
            (1, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_router,
            bytemuck::bytes_of(&GemvPush { n_rows: n_expert as u32, n_blocks: n_embd as u32 }),
            (n_expert as u32, 1, 1),
        );
        gpu.barrier(cmd);
        let gu_total = (n_used * gu_rows) as u32;
        gpu.dispatch(
            cmd,
            &p_iq1s,
            bytemuck::bytes_of(&GemvPush { n_rows: gu_total, n_blocks: 9 }),
            ((gu_total + 6) / 7, 1, 1),
        );
        gpu.barrier(cmd);
        let act_total = (n_used * n_ff) as u32;
        gpu.dispatch(
            cmd,
            &p_situ,
            bytemuck::bytes_of(&SituPush {
                n_ff: n_ff as u32,
                n_total: act_total,
                n_experts: n_used as u32,
                beta: situ_beta as f32,
                lb: situ_lb as f32,
            }),
            ((act_total + 63) / 64, 1, 1),
        );
        gpu.barrier(cmd);
        for e in 0..n_used {
            let push = Q2OffPush {
                n_rows: n_embd as u32,
                n_blocks: 18,
                w_row: (e * n_embd) as u32,
                y_row: (e * n_embd) as u32,
                x_off: (e * n_ff) as u32,
            };
            gpu.dispatch(
                cmd,
                &p_q2,
                bytemuck::bytes_of(&push),
                ((n_embd as u32 + 2) / 3, 1, 1),
            );
            gpu.barrier(cmd);
        }
        gpu.dispatch(
            cmd,
            &p_sum,
            bytemuck::bytes_of(&SumPush {
                n_experts: n_used as u32,
                n_embd: n_embd as u32,
            }),
            ((n_embd as u32 + 255) / 256, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_q8,
            bytemuck::bytes_of(&GemvPush { n_rows: q8_rows, n_blocks: (n_embd / 32) as u32 }),
            (q8_rows, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_q6,
            bytemuck::bytes_of(&GemvPush { n_rows: q6_rows, n_blocks: (n_embd / 256) as u32 }),
            (q6_rows, 1, 1),
        );
    })?;
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

    let xn_gpu = bytes_to_f32(&gpu.download(&dxn, (n_embd * 4) as u64)?);
    let logits_gpu = bytes_to_f32(&gpu.download(&d_logits, (n_expert * 4) as u64)?);
    let gateup_gpu = bytes_to_f32(&gpu.download(&d_gu_y, (n_used * gu_rows * 4) as u64)?);
    let act_gpu = bytes_to_f32(&gpu.download(&d_act, (n_used * n_ff * 4) as u64)?);
    let down_gpu = bytes_to_f32(&gpu.download(&d_down_y, (n_used * n_embd * 4) as u64)?);
    let out_gpu = bytes_to_f32(&gpu.download(&d_out, (n_embd * 4) as u64)?);
    let q8_gpu = bytes_to_f32(&gpu.download(&d_q8_y, (q8_rows as usize * 4) as u64)?);
    let q6_gpu = bytes_to_f32(&gpu.download(&d_q6_y, (q6_rows as usize * 4) as u64)?);

    println!("gpu chain: {:.2} ms (one submit, barriered)", gpu_ms);

    // ---- CPU reference for the Q8_0 / Q6_K kernel tests, using the GPU norm output ----
    let q8_cpu: Vec<f64> = (0..q8_rows as usize)
        .map(|r| q8_0_row_dot(&q8_raw[r * q8_row_bytes..(r + 1) * q8_row_bytes], &xn_gpu))
        .collect();
    let q6_cpu: Vec<f64> = (0..q6_rows as usize)
        .map(|r| q6k_row_dot(&q6_raw[r * q6_row_bytes..(r + 1) * q6_row_bytes], &xn_gpu))
        .collect();

    println!("\n-- checks (GPU vs CPU, f64 reference from the same GGUF bytes) --");
    let mut ok = true;
    ok &= check("ffn_norm (GPU vs CPU)", &xn_gpu, &cpu_xn.iter().map(|v| *v as f64).collect::<Vec<_>>(), 3e-6, 3e-6);
    ok &= check("router logits", &logits_gpu, &cpu_logits, 5e-3, 1e-4);
    ok &= check("gate_up raw gemv (8 experts)", &gateup_gpu, &gateup_cpu, 3e-2, 3e-4);
    ok &= check("situ + gate_up scale", &act_gpu, &act_cpu, 2e-2, 3e-4);
    ok &= check("down raw gemv (8 experts)", &down_gpu, &down_cpu, 5e-2, 3e-4);
    ok &= check("moe weighted sum + scales", &out_gpu, &out_cpu, 5e-2, 3e-4);
    let gateup_gpu_s: Vec<f32> = gateup_gpu
        .iter()
        .enumerate()
        .map(|(i, v)| v * gu_scale[i / gu_rows])
        .collect();
    let gateup_cpu_s: Vec<f64> = gateup_cpu
        .iter()
        .enumerate()
        .map(|(i, v)| v * gu_scale[i / gu_rows] as f64)
        .collect();
    ok &= check("gate_up in weight space", &gateup_gpu_s, &gateup_cpu_s, 2e-5, 1e-6);
    let down_gpu_s: Vec<f32> = down_gpu
        .iter()
        .enumerate()
        .map(|(i, v)| v * down_scale[i / n_embd])
        .collect();
    let down_cpu_s: Vec<f64> = down_cpu
        .iter()
        .enumerate()
        .map(|(i, v)| v * down_scale[i / n_embd] as f64)
        .collect();
    ok &= check("down in weight space", &down_gpu_s, &down_cpu_s, 1e-5, 1e-6);
    ok &= check("q8_0 gemv blk.0.attn_k", &q8_gpu, &q8_cpu, 1e-2, 3e-4);
    ok &= check("q6_k gemv blk.0.attn_q", &q6_gpu, &q6_cpu, 3e-2, 3e-4);

    let checksum = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>();
    println!(
        "\nchecksums: xn={:.6} logits={:.6} gateup={:.6} act={:.6} down={:.6} out={:.6}",
        checksum(&xn_gpu),
        checksum(&logits_gpu),
        checksum(&gateup_gpu),
        checksum(&act_gpu),
        checksum(&down_gpu),
        checksum(&out_gpu)
    );
    println!(
        "moe out[0..8] gpu={:?}",
        &out_gpu[..8.min(out_gpu.len())]
    );
    println!(
        "moe out[0..8] cpu={:?}",
        &out_cpu[..8.min(out_cpu.len())].iter().map(|v| *v as f32).collect::<Vec<_>>()
    );
    println!("elapsed {:.2} s", start.elapsed().as_secs_f64());

    if !ok {
        bail!("one or more GPU-vs-CPU checks failed");
    }
    println!("RESULT: PASS");
    Ok(())
}
