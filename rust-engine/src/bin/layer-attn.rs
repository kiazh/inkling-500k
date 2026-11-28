// layer-attn: the full blk.0 attention sublayer for token 0, from the real GGUF.
//
//   tok_norm(embd) -> attn_norm RMS -> Q/K/V/R/sink projections
//   -> Q/K/R clip, K/V conv (token 0: tap 3 only), V RMS
//   -> relative bias row 0 minus sink
//   -> q4_0 KV cache (one key) -> attention (one key + zero sink = sigmoid)
//   -> attn gate sigmoid mul -> O projection -> attn_post_conv
//
// CPU reference: same bytes, f64 dots. The q4 cache is built on the GPU and the CPU
// attention reference dequantizes those exact cache bytes; cache bytes are also
// compared to a CPU q4_0 build from the downloaded pre-cache K/V.
//
// Deferred to the multi-token milestone: the general 4-tap conv (history buffer),
// the general softmax over many keys, RoPE (none in this model), the depth mix, and
// the MoE/FFN connection.

use anyhow::{bail, Result};
use ash::vk;
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;
use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const RMSNORM_SPV: &[u8] = include_bytes!("../../shaders/rmsnorm_f32.spv");
const Q6_K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv.spv");
const Q8_0_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv.spv");
const BF16_GEMV_SPV: &[u8] = include_bytes!("../../shaders/bf16_gemv.spv");
const HEAD_NORM_SPV: &[u8] = include_bytes!("../../shaders/head_norm.spv");
const CONV_T0_SPV: &[u8] = include_bytes!("../../shaders/conv_t0.spv");
const Q4_BUILD_SPV: &[u8] = include_bytes!("../../shaders/q4_build.spv");
const ATTN_T0_SPV: &[u8] = include_bytes!("../../shaders/attn_t0_q4.spv");
const REL_BIAS_SPV: &[u8] = include_bytes!("../../shaders/rel_bias_t0.spv");
const SIGMOID_MUL_SPV: &[u8] = include_bytes!("../../shaders/sigmoid_mul.spv");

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
struct HeadPush {
    n_heads: u32,
    hd: u32,
    cap: f32,
    eps: f32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ConvPush {
    n: u32,
    inv_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Q4Push {
    n_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnPush {
    n_heads: u32,
    hd: u32,
    scale: f32,
    n_rep: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BiasPush {
    n_rel: u32,
    n_heads: u32,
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
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e);
        let mut h = (m >> 13) as u16;
        let rem = m & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u32) << 10) as u16 | (man >> 13) as u16;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h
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
        .zip(w)
        .map(|(&v, &wv)| (v as f64 * inv * wv as f64) as f32)
        .collect()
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

fn bf16_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    assert_eq!(raw.len(), x.len() * 2);
    let mut acc = 0.0f64;
    for (i, &v) in x.iter().enumerate() {
        let h = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        let f = f32::from_bits((h as u32) << 16);
        acc += f as f64 * v as f64;
    }
    acc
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
    Ok(bytes_to_f32(&g.read_tensor(t)?))
}

fn head_clip(x: &[f32], scale: Option<&[f32]>, n_heads: usize, hd: usize, cap: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for h in 0..n_heads {
        let base = h * hd;
        let mut s = 0.0f64;
        let mut v = vec![0.0f64; hd];
        for c in 0..hd {
            let mut t = x[base + c] as f64;
            if let Some(sc) = scale {
                t *= sc[base + c] as f64;
            }
            v[c] = t;
            s += t * t;
        }
        let norm = s.sqrt();
        let f = (1.0f64).min(cap as f64 / norm.max(cap as f64));
        for c in 0..hd {
            out[base + c] = (v[c] * f) as f32;
        }
    }
    out
}

fn rms_head(x: &[f32], n_heads: usize, hd: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for h in 0..n_heads {
        let base = h * hd;
        let mut s = 0.0f64;
        for c in 0..hd {
            s += (x[base + c] as f64) * (x[base + c] as f64);
        }
        let inv = 1.0 / ((s / hd as f64) + eps as f64).sqrt();
        for c in 0..hd {
            out[base + c] = (x[base + c] as f64 * inv) as f32;
        }
    }
    out
}

fn conv_t0(x: &[f32], w: &[f32], inv_scale: f32) -> Vec<f32> {
    x.iter()
        .enumerate()
        .map(|(i, &v)| ((v as f64 + (w[3 + 4 * i] as f64) * (v as f64)) * inv_scale as f64) as f32)
        .collect()
}

fn q4_quantize(x: &[f32]) -> Vec<u8> {
    assert!(x.len() % 32 == 0);
    let mut out = vec![0u8; x.len() / 32 * 20];
    for b in 0..x.len() / 32 {
        let mut amax = 0.0f32;
        let mut mx = 0.0f32;
        for j in 0..32 {
            let v = x[b * 32 + j];
            let a = v.abs();
            if amax < a {
                amax = a;
                mx = v;
            }
        }
        let d = mx / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dh = f32_to_half(d).to_le_bytes();
        let dst = &mut out[b * 20..(b + 1) * 20];
        dst[0] = dh[0];
        dst[1] = dh[1];
        for j in 0..16 {
            let q0 = (x[b * 32 + j] * id + 8.5) as i32;
            let q1 = (x[b * 32 + j + 16] * id + 8.5) as i32;
            let q0 = q0.clamp(0, 15) as u8;
            let q1 = q1.clamp(0, 15) as u8;
            dst[2 + j] = q0 | (q1 << 4);
        }
    }
    out
}

fn q4_dequant(raw: &[u8]) -> Vec<f32> {
    assert!(raw.len() % 20 == 0);
    let mut out = vec![0.0f32; raw.len() / 20 * 32];
    for b in 0..raw.len() / 20 {
        let blk = &raw[b * 20..(b + 1) * 20];
        let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..16 {
            let q = blk[2 + j];
            out[b * 32 + j] = d * ((q & 0xf) as i32 - 8) as f32;
            out[b * 32 + j + 16] = d * ((q >> 4) as i32 - 8) as f32;
        }
    }
    out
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
        "{:<32} n={:<5} max_abs={:.3e} rel_peak={:.3e}  {}",
        name,
        got.len(),
        max_abs,
        rel,
        if ok { "PASS" } else { "FAIL" }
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
    println!("== layer-attn: blk.0 attention sublayer, one token ==");
    println!(
        "model: {model}  open {:.1} ms  tensors={}",
        start.elapsed().as_secs_f64() * 1e3,
        gguf.tensors.len()
    );
    let n_embd = gguf.meta_u32("inkling2_loop.embedding_length").unwrap_or(2304) as usize;
    let n_head = gguf.meta_u32("inkling2_loop.attention.head_count").unwrap_or(24) as usize;
    let n_head_kv = gguf.meta_u32("inkling2_loop.attention.head_count_kv").unwrap_or(8) as usize;
    let hd = 128usize;
    let eps = gguf
        .meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6);
    let cap_q = gguf
        .meta_f32("inkling2_loop.attention.qk_clip")
        .unwrap_or(22.627417);
    let cap_r = gguf
        .meta_f32("inkling2_loop.attention.relative_clip")
        .unwrap_or(8.0);
    let n_rel = gguf
        .meta_u32("inkling2_loop.attention.relative_length")
        .unwrap_or(16) as usize;
    println!(
        "n_embd={n_embd} heads={n_head}/{n_head_kv} hd={hd} eps={eps:.2e} caps=({cap_q:.4},{cap_r:.1}) n_rel={n_rel} token={token}"
    );

    // ---- real layer input (same as layer-test) ----
    let t_embd = gguf.tensor_required("token_embd.weight")?;
    if t_embd.ggml_type != 23 {
        bail!("token_embd type {}", t_embd.ggml_type);
    }
    let emb_raw = gguf.read_rows(t_embd, token, 1)?;
    let emb = {
        const IQ4NL: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let mut y = vec![0.0f32; n_embd];
        for s in 0..n_embd / 256 {
            let b = &emb_raw[s * 136..(s + 1) * 136];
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
    };
    let tok_norm = read_f32(&gguf, "token_embd_norm.weight")?;
    let x0 = rms_norm(&emb, &tok_norm, eps);

    // ---- tensor load / type checks ----
    let t_q = gguf.tensor_required("blk.0.attn_q.weight")?;
    let t_k = gguf.tensor_required("blk.0.attn_k.weight")?;
    let t_v = gguf.tensor_required("blk.0.attn_v.weight")?;
    let t_o = gguf.tensor_required("blk.0.attn_output.weight")?;
    let t_gate = gguf.tensor_required("blk.0.attn_gate.weight")?;
    let t_rel = gguf.tensor_required("blk.0.attn_rel.weight")?;
    let t_sink = gguf.tensor_required("blk.0.attn_sink_proj.weight")?;
    if t_q.ggml_type != 14 || t_gate.ggml_type != 14 {
        bail!("attn_q/gate must be Q6_K");
    }
    if t_k.ggml_type != 8 || t_v.ggml_type != 8 || t_o.ggml_type != 8 || t_rel.ggml_type != 8 {
        bail!("attn_k/v/o/rel must be Q8_0");
    }
    if t_sink.ggml_type != 30 {
        bail!("attn_sink_proj must be BF16");
    }
    let q_raw = gguf.read_tensor(t_q)?;
    let k_raw = gguf.read_tensor(t_k)?;
    let v_raw = gguf.read_tensor(t_v)?;
    let o_raw = gguf.read_tensor(t_o)?;
    let gate_raw = gguf.read_tensor(t_gate)?;
    let rel_raw = gguf.read_tensor(t_rel)?;
    let sink_raw = gguf.read_tensor(t_sink)?;
    let attn_norm = read_f32(&gguf, "blk.0.attn_norm.weight")?;
    let q_clip_w = read_f32(&gguf, "blk.0.attn_q_clip.weight")?;
    let rel_clip_w = read_f32(&gguf, "blk.0.attn_rel_clip.weight")?;
    let k_conv_w = read_f32(&gguf, "blk.0.attn_k_conv.weight")?;
    let v_conv_w = read_f32(&gguf, "blk.0.attn_v_conv.weight")?;
    let post_conv_w = read_f32(&gguf, "blk.0.attn_post_conv.weight")?;
    let rel_bias = read_f32(&gguf, "blk.0.attn_rel_bias.weight")?;
    assert_eq!(rel_bias.len(), n_rel * 1024);
    println!(
        "tensors: q {} B, k {} B, v {} B, o {} B, gate {} B, rel {} B, sink {} B, rel_bias {} floats",
        q_raw.len(), k_raw.len(), v_raw.len(), o_raw.len(),
        gate_raw.len(), rel_raw.len(), sink_raw.len(), rel_bias.len()
    );

    // ---- CPU reference ----
    let t_ref = Instant::now();
    let xin = rms_norm(&x0, &attn_norm, eps);
    let q_rows = 3072usize;
    let qrow_bytes = n_embd / 256 * 210;
    let qraw_dot: Vec<f64> = (0..q_rows)
        .map(|r| q6k_row_dot(&q_raw[r * qrow_bytes..(r + 1) * qrow_bytes], &xin))
        .collect();
    let qraw32: Vec<f32> = qraw_dot.iter().map(|v| *v as f32).collect();
    let qc = head_clip(&qraw32, Some(&q_clip_w), n_head, hd, cap_q);

    let kv_rows = 1024usize;
    let q8row_kv = n_embd / 32 * 34;
    let kraw64: Vec<f64> = (0..kv_rows)
        .map(|r| q8_0_row_dot(&k_raw[r * q8row_kv..(r + 1) * q8row_kv], &xin))
        .collect();
    let vraw64: Vec<f64> = (0..kv_rows)
        .map(|r| q8_0_row_dot(&v_raw[r * q8row_kv..(r + 1) * q8row_kv], &xin))
        .collect();
    let kraw32: Vec<f32> = kraw64.iter().map(|v| *v as f32).collect();
    let vraw32: Vec<f32> = vraw64.iter().map(|v| *v as f32).collect();
    let kconv = conv_t0(&kraw32, &k_conv_w, 1.0 / 5.0f32.sqrt());
    let vconv = conv_t0(&vraw32, &v_conv_w, 1.0 / 5.0f32.sqrt());
    let kc = head_clip(&kconv, None, n_head_kv, hd, cap_q);
    let vr = rms_head(&vconv, n_head_kv, hd, eps);

    let rel_rows = 384usize;
    let q8row_rel = n_embd / 32 * 34;
    let rraw64: Vec<f64> = (0..rel_rows)
        .map(|r| q8_0_row_dot(&rel_raw[r * q8row_rel..(r + 1) * q8row_rel], &xin))
        .collect();
    let rraw32: Vec<f32> = rraw64.iter().map(|v| *v as f32).collect();
    let rc = head_clip(&rraw32, Some(&rel_clip_w), n_head, n_rel, cap_r);

    let sink_row_bytes = n_embd * 2;
    let sink64: Vec<f64> = (0..n_head)
        .map(|h| bf16_row_dot(&sink_raw[h * sink_row_bytes..(h + 1) * sink_row_bytes], &xin))
        .collect();
    let bias: Vec<f64> = (0..n_head)
        .map(|h| {
            let mut s = 0.0f64;
            for j in 0..n_rel {
                s += rel_bias[j] as f64 * rc[j + n_rel * h] as f64;
            }
            s - sink64[h]
        })
        .collect();

    let kq_cpu = q4_quantize(&kc);
    let vq_cpu = q4_quantize(&vr);
    let kdq = q4_dequant(&kq_cpu);
    let vdq = q4_dequant(&vq_cpu);
    let mut attn_cpu = vec![0.0f64; n_head * hd];
    let n_rep = n_head / n_head_kv;
    for h in 0..n_head {
        let kv = h / n_rep;
        let mut s = 0.0f64;
        for c in 0..hd {
            s += qc[h * hd + c] as f64 * kdq[kv * hd + c] as f64;
        }
        s *= 1.0 / (hd as f64).sqrt();
        s += bias[h];
        let p = sigmoid(s);
        for c in 0..hd {
            attn_cpu[h * hd + c] = p * vdq[kv * hd + c] as f64;
        }
    }
    let gate64: Vec<f64> = (0..q_rows)
        .map(|r| q6k_row_dot(&gate_raw[r * qrow_bytes..(r + 1) * qrow_bytes], &xin))
        .collect();
    let gated_cpu: Vec<f64> = attn_cpu
        .iter()
        .zip(gate64.iter())
        .map(|(&a, &g)| a * sigmoid(g))
        .collect();
    let o_rows = n_embd;
    let q8row_o = 3072 / 32 * 34;
    let gated32: Vec<f32> = gated_cpu.iter().map(|v| *v as f32).collect();
    let o64: Vec<f64> = (0..o_rows)
        .map(|r| q8_0_row_dot(&o_raw[r * q8row_o..(r + 1) * q8row_o], &gated32))
        .collect();
    let o32: Vec<f32> = o64.iter().map(|v| *v as f32).collect();
    let out_cpu = conv_t0(&o32, &post_conv_w, 1.0 / 5.0f32.sqrt());
    println!(
        "cpu reference: {:.2} s  qrange=[{:.3},{:.3}] krange=[{:.3},{:.3}] out[0..4]={:?}",
        t_ref.elapsed().as_secs_f64(),
        qc.iter().fold(f32::INFINITY, |a, v| a.min(*v)),
        qc.iter().fold(f32::NEG_INFINITY, |a, v| a.max(*v)),
        kc.iter().fold(f32::INFINITY, |a, v| a.min(*v)),
        kc.iter().fold(f32::NEG_INFINITY, |a, v| a.max(*v)),
        &out_cpu[..4]
    );

    // ---- GPU ----
    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let nwords = |n: usize| (n * 4) as u64;

    let dx0 = mk(nwords(n_embd))?;
    let d_normw = mk(nwords(n_embd))?;
    let dxin = mk(nwords(n_embd))?;
    let dq_w = mk((to_words(repack_q6k(&q_raw)).len() * 4) as u64)?;
    let dk_w = mk((to_words(repack_q8_0(&k_raw)).len() * 4) as u64)?;
    let dv_w = mk((to_words(repack_q8_0(&v_raw)).len() * 4) as u64)?;
    let dgate_w = mk((to_words(repack_q6k(&gate_raw)).len() * 4) as u64)?;
    let drel_w = mk((to_words(repack_q8_0(&rel_raw)).len() * 4) as u64)?;
    let do_w = mk((to_words(repack_q8_0(&o_raw)).len() * 4) as u64)?;
    let dsink_w = mk((sink_raw.len()) as u64)?;
    let d_qclip = mk(nwords(q_clip_w.len()))?;
    let d_ones = mk(nwords(kv_rows))?;
    let d_rclip = mk(nwords(rel_clip_w.len()))?;
    let d_kconv_w = mk(nwords(k_conv_w.len()))?;
    let d_vconv_w = mk(nwords(v_conv_w.len()))?;
    let d_post_w = mk(nwords(post_conv_w.len()))?;
    let d_relbias = mk(nwords(n_rel))?;
    let dq = mk(nwords(q_rows))?;
    let dk = mk(nwords(kv_rows))?;
    let dv = mk(nwords(kv_rows))?;
    let dr = mk(nwords(rel_rows))?;
    let dsink = mk(nwords(n_head))?;
    let dbias = mk(nwords(n_head))?;
    let dqc = mk(nwords(q_rows))?;
    let dkconv = mk(nwords(kv_rows))?;
    let dkc = mk(nwords(kv_rows))?;
    let dvconv = mk(nwords(kv_rows))?;
    let dvr = mk(nwords(kv_rows))?;
    let drc = mk(nwords(rel_rows))?;
    let dkcache = mk(640)?;
    let dvcache = mk(640)?;
    let dattn = mk(nwords(q_rows))?;
    let dgate = mk(nwords(q_rows))?;
    let dgated = mk(nwords(q_rows))?;
    let d_o = mk(nwords(n_embd))?;
    let dout = mk(nwords(n_embd))?;

    gpu.upload(&dx0, &f32_bytes(&x0))?;
    gpu.upload(&d_normw, &f32_bytes(&attn_norm))?;
    gpu.upload(&dq_w, bytemuck::cast_slice(&to_words(repack_q6k(&q_raw))))?;
    gpu.upload(&dk_w, bytemuck::cast_slice(&to_words(repack_q8_0(&k_raw))))?;
    gpu.upload(&dv_w, bytemuck::cast_slice(&to_words(repack_q8_0(&v_raw))))?;
    gpu.upload(&dgate_w, bytemuck::cast_slice(&to_words(repack_q6k(&gate_raw))))?;
    gpu.upload(&drel_w, bytemuck::cast_slice(&to_words(repack_q8_0(&rel_raw))))?;
    gpu.upload(&do_w, bytemuck::cast_slice(&to_words(repack_q8_0(&o_raw))))?;
    gpu.upload(&dsink_w, &sink_raw)?;
    gpu.upload(&d_qclip, &f32_bytes(&q_clip_w))?;
    gpu.upload(&d_ones, &f32_bytes(&vec![1.0f32; kv_rows]))?;
    gpu.upload(&d_rclip, &f32_bytes(&rel_clip_w))?;
    gpu.upload(&d_kconv_w, &f32_bytes(&k_conv_w))?;
    gpu.upload(&d_vconv_w, &f32_bytes(&v_conv_w))?;
    gpu.upload(&d_post_w, &f32_bytes(&post_conv_w))?;
    gpu.upload(&d_relbias, &f32_bytes(&rel_bias[..n_rel]))?;

    let p_norm = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    let p_q6q = gpu.pipe(Q6_K_GEMV_SPV, 3, 8)?;
    let p_k = gpu.pipe(Q8_0_GEMV_SPV, 3, 8)?;
    let p_v = gpu.pipe(Q8_0_GEMV_SPV, 3, 8)?;
    let p_r = gpu.pipe(Q8_0_GEMV_SPV, 3, 8)?;
    let p_o = gpu.pipe(Q8_0_GEMV_SPV, 3, 8)?;
    let p_gate = gpu.pipe(Q6_K_GEMV_SPV, 3, 8)?;
    let p_bf16 = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    let p_qclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    let p_kclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    let p_vrms = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    let p_rclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    let p_kconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    let p_vconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    let p_postconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    let p_q4k = gpu.pipe(Q4_BUILD_SPV, 2, 4)?;
    let p_q4v = gpu.pipe(Q4_BUILD_SPV, 2, 4)?;
    let p_relbias = gpu.pipe(REL_BIAS_SPV, 4, 8)?;
    let p_attn = gpu.pipe(ATTN_T0_SPV, 5, 16)?;
    let p_sigmul = gpu.pipe(SIGMOID_MUL_SPV, 3, 4)?;

    gpu.bind(&p_norm, &[&dx0, &d_normw, &dxin]);
    gpu.bind(&p_q6q, &[&dq_w, &dxin, &dq]);
    gpu.bind(&p_k, &[&dk_w, &dxin, &dk]);
    gpu.bind(&p_v, &[&dv_w, &dxin, &dv]);
    gpu.bind(&p_r, &[&drel_w, &dxin, &dr]);
    gpu.bind(&p_o, &[&do_w, &dgated, &d_o]);
    gpu.bind(&p_gate, &[&dgate_w, &dxin, &dgate]);
    gpu.bind(&p_bf16, &[&dsink_w, &dxin, &dsink]);
    gpu.bind(&p_qclip, &[&dq, &d_qclip, &dqc]);
    gpu.bind(&p_kclip, &[&dkconv, &d_ones, &dkc]);
    gpu.bind(&p_vrms, &[&dvconv, &d_ones, &dvr]);
    gpu.bind(&p_rclip, &[&dr, &d_rclip, &drc]);
    gpu.bind(&p_kconv, &[&dk, &d_kconv_w, &dkconv]);
    gpu.bind(&p_vconv, &[&dv, &d_vconv_w, &dvconv]);
    gpu.bind(&p_postconv, &[&d_o, &d_post_w, &dout]);
    gpu.bind(&p_q4k, &[&dkc, &dkcache]);
    gpu.bind(&p_q4v, &[&dvr, &dvcache]);
    gpu.bind(&p_relbias, &[&d_relbias, &drc, &dsink, &dbias]);
    gpu.bind(&p_attn, &[&dqc, &dkcache, &dvcache, &dbias, &dattn]);
    gpu.bind(&p_sigmul, &[&dattn, &dgate, &dgated]);
    println!("pipelines: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);

    let t_gpu = Instant::now();
    gpu.run(|cmd| {
        let one = (1, 1, 1);
        gpu.dispatch(
            cmd,
            &p_norm,
            bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }),
            one,
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_q6q,
            bytemuck::bytes_of(&GemvPush { n_rows: q_rows as u32, n_blocks: 9 }),
            (q_rows as u32, 1, 1),
        );
        gpu.barrier(cmd);
        for (p, rows) in [(&p_k, 1024u32), (&p_v, 1024u32), (&p_r, 384u32)] {
            gpu.dispatch(
                cmd,
                p,
                bytemuck::bytes_of(&GemvPush { n_rows: rows, n_blocks: 72 }),
                (rows, 1, 1),
            );
            gpu.barrier(cmd);
        }
        gpu.dispatch(
            cmd,
            &p_bf16,
            bytemuck::bytes_of(&GemvPush { n_rows: n_head as u32, n_blocks: n_embd as u32 }),
            (n_head as u32, 1, 1),
        );
        gpu.barrier(cmd);

        let qpush = HeadPush {
            n_heads: n_head as u32,
            hd: hd as u32,
            cap: cap_q,
            eps,
            mode: 0,
        };
        gpu.dispatch(cmd, &p_qclip, bytemuck::bytes_of(&qpush), (n_head as u32, 1, 1));
        gpu.barrier(cmd);
        let inv5 = 1.0 / 5.0f32.sqrt();
        gpu.dispatch(
            cmd,
            &p_kconv,
            bytemuck::bytes_of(&ConvPush { n: kv_rows as u32, inv_scale: inv5 }),
            ((kv_rows as u32 + 63) / 64, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_vconv,
            bytemuck::bytes_of(&ConvPush { n: kv_rows as u32, inv_scale: inv5 }),
            ((kv_rows as u32 + 63) / 64, 1, 1),
        );
        gpu.barrier(cmd);
        let kpush = HeadPush {
            n_heads: n_head_kv as u32,
            hd: hd as u32,
            cap: cap_q,
            eps,
            mode: 0,
        };
        gpu.dispatch(cmd, &p_kclip, bytemuck::bytes_of(&kpush), (n_head_kv as u32, 1, 1));
        gpu.barrier(cmd);
        let vpush = HeadPush {
            n_heads: n_head_kv as u32,
            hd: hd as u32,
            cap: 0.0,
            eps,
            mode: 1,
        };
        gpu.dispatch(cmd, &p_vrms, bytemuck::bytes_of(&vpush), (n_head_kv as u32, 1, 1));
        gpu.barrier(cmd);
        let rpush = HeadPush {
            n_heads: n_head as u32,
            hd: n_rel as u32,
            cap: cap_r,
            eps,
            mode: 0,
        };
        gpu.dispatch(cmd, &p_rclip, bytemuck::bytes_of(&rpush), (n_head as u32, 1, 1));
        gpu.barrier(cmd);

        gpu.dispatch(
            cmd,
            &p_q4k,
            bytemuck::bytes_of(&Q4Push { n_blocks: (kv_rows / 32) as u32 }),
            (((kv_rows / 32) as u32 + 63) / 64, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_q4v,
            bytemuck::bytes_of(&Q4Push { n_blocks: (kv_rows / 32) as u32 }),
            (((kv_rows / 32) as u32 + 63) / 64, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_relbias,
            bytemuck::bytes_of(&BiasPush { n_rel: n_rel as u32, n_heads: n_head as u32 }),
            (1, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_attn,
            bytemuck::bytes_of(&AttnPush {
                n_heads: n_head as u32,
                hd: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                n_rep: n_rep as u32,
            }),
            (n_head as u32, 1, 1),
        );
        gpu.barrier(cmd);

        gpu.dispatch(
            cmd,
            &p_gate,
            bytemuck::bytes_of(&GemvPush { n_rows: q_rows as u32, n_blocks: 9 }),
            (q_rows as u32, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_sigmul,
            bytemuck::bytes_of(&StorePush { n: q_rows as u32 }),
            ((q_rows as u32 + 63) / 64, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_o,
            bytemuck::bytes_of(&GemvPush { n_rows: n_embd as u32, n_blocks: 96 }),
            (n_embd as u32, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_postconv,
            bytemuck::bytes_of(&ConvPush { n: n_embd as u32, inv_scale: inv5 }),
            ((n_embd as u32 + 63) / 64, 1, 1),
        );
    })?;
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

    let xin_g = bytes_to_f32(&gpu.download(&dxin, nwords(n_embd))?);
    let qg = bytes_to_f32(&gpu.download(&dq, nwords(q_rows))?);
    let kg = bytes_to_f32(&gpu.download(&dk, nwords(kv_rows))?);
    let vg = bytes_to_f32(&gpu.download(&dv, nwords(kv_rows))?);
    let rg = bytes_to_f32(&gpu.download(&dr, nwords(rel_rows))?);
    let sinkg = bytes_to_f32(&gpu.download(&dsink, nwords(n_head))?);
    let qcg = bytes_to_f32(&gpu.download(&dqc, nwords(q_rows))?);
    let kcg = bytes_to_f32(&gpu.download(&dkc, nwords(kv_rows))?);
    let kconvg = bytes_to_f32(&gpu.download(&dkconv, nwords(kv_rows))?);
    let vconvg = bytes_to_f32(&gpu.download(&dvconv, nwords(kv_rows))?);
    let vrg = bytes_to_f32(&gpu.download(&dvr, nwords(kv_rows))?);
    let rcg = bytes_to_f32(&gpu.download(&drc, nwords(rel_rows))?);
    let biasg = bytes_to_f32(&gpu.download(&dbias, nwords(n_head))?);
    let kcache_g = gpu.download(&dkcache, 640)?;
    let vcache_g = gpu.download(&dvcache, 640)?;
    let attng = bytes_to_f32(&gpu.download(&dattn, nwords(q_rows))?);
    let gateg = bytes_to_f32(&gpu.download(&dgate, nwords(q_rows))?);
    let gatedg = bytes_to_f32(&gpu.download(&dgated, nwords(q_rows))?);
    let og = bytes_to_f32(&gpu.download(&d_o, nwords(n_embd))?);
    let outg = bytes_to_f32(&gpu.download(&dout, nwords(n_embd))?);
    println!("gpu chain: {gpu_ms:.2} ms (one submit, barriered)");

    // q4 cache: build from the downloaded GPU pre-cache vectors and compare exactly.
    let kq_ref = q4_quantize(&kcg);
    let vq_ref = q4_quantize(&vrg);
    let cache_diff = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    let kdiff = cache_diff(&kcache_g, &kq_ref);
    let vdiff = cache_diff(&vcache_g, &vq_ref);
    println!("q4 cache: K differing bytes {kdiff}/640, V {vdiff}/640");
    // Attention reference uses the actual GPU cache bytes, so this isolates the kernel.
    let kdq_g = q4_dequant(&kcache_g);
    let vdq_g = q4_dequant(&vcache_g);
    let mut attn_ref = vec![0.0f64; n_head * hd];
    for h in 0..n_head {
        let kv = h / n_rep;
        let mut s = 0.0f64;
        for c in 0..hd {
            s += qcg[h * hd + c] as f64 * kdq_g[kv * hd + c] as f64;
        }
        s *= 1.0 / (hd as f64).sqrt();
        s += biasg[h] as f64;
        let p = sigmoid(s);
        for c in 0..hd {
            attn_ref[h * hd + c] = p * vdq_g[kv * hd + c] as f64;
        }
    }

    println!("\n-- checks --");
    let mut ok = true;
    ok &= check("attn_norm RMS", &xin_g, &xin.iter().map(|v| *v as f64).collect::<Vec<_>>(), 3e-6, 3e-6);
    ok &= check("Q raw Q6_K", &qg, &qraw_dot, 2e-3, 1e-5);
    ok &= check("Q clip", &qcg, &qc.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("K raw Q8_0", &kg, &kraw64, 5e-4, 1e-5);
    ok &= check("K conv tap3", &kconvg, &kconv.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("V conv tap3", &vconvg, &vconv.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("K clip", &kcg, &kc.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("V raw Q8_0", &vg, &vraw64, 5e-4, 1e-5);
    ok &= check("V rms head", &vrg, &vr.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-5);
    ok &= check("R clip", &rcg, &rc.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("sink BF16", &sinkg, &sink64, 2e-3, 1e-5);
    ok &= check("rel bias row0 - sink", &biasg, &bias, 2e-3, 1e-4);
    ok &= check("attention (one key)", &attng, &attn_ref, 2e-3, 1e-4);
    ok &= check("gate Q6_K", &gateg, &gate64, 2e-3, 1e-5);
    ok &= check("gated attention", &gatedg, &gated_cpu, 2e-3, 1e-4);
    ok &= check("O proj Q8_0 (3072)", &og, &o64, 2e-3, 1e-5);
    ok &= check("attn_post_conv tap3", &outg, &out_cpu.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    println!("q4 cache exact: {}", kdiff == 0 && vdiff == 0);
    if kdiff != 0 || vdiff != 0 {
        ok = false;
    }

    let sum = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>();
    println!(
        "checksums: xin={:.6} Q={:.6} K={:.6} V={:.6} R={:.6} attn={:.6} gated={:.6} O={:.6} out={:.6}",
        sum(&xin_g), sum(&qg), sum(&kg), sum(&vg), sum(&rg),
        sum(&attng), sum(&gatedg), sum(&og), sum(&outg)
    );
    println!("attn out[0..8] gpu={:?}", &outg[..8]);
    println!("attn out[0..8] cpu={:?}", &out_cpu[..8]);
    if let Some(dir) = &dump {
        std::fs::create_dir_all(dir)?;
        std::fs::write(format!("{dir}/xin.bin"), f32_bytes(&xin_g))?;
        std::fs::write(format!("{dir}/qc.bin"), f32_bytes(&qcg))?;
        std::fs::write(format!("{dir}/kc.bin"), f32_bytes(&kcg))?;
        std::fs::write(format!("{dir}/vr.bin"), f32_bytes(&vrg))?;
        std::fs::write(format!("{dir}/kcache.bin"), &kcache_g)?;
        std::fs::write(format!("{dir}/vcache.bin"), &vcache_g)?;
        std::fs::write(format!("{dir}/attn_out.bin"), f32_bytes(&outg))?;
        println!("dumped attention vectors and q4 caches to {dir}");
    }
    println!("elapsed {:.2} s", start.elapsed().as_secs_f64());
    if !ok {
        bail!("one or more attention checks failed");
    }
    println!("RESULT: PASS");
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StorePush {
    n: u32,
}
