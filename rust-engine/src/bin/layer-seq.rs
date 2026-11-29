// layer-seq: multi-token attention for one real layer, token by token, with a
// recurrent conv state and a growing q4_0 KV cache. This is the decode path.
//
//   for t in 0..N:
//     x_t = tok_norm(embd[token_t])
//     attn_norm (SWA) or q/k/v input norms (global)
//     Q/K/V/R/sink/gate projections -> clips -> K/V conv with history -> V RMS
//     append K/V to the q4 cache at key t
//     attention over keys 0..t with causal mask, SWA window, rel bias, sink
//     gate sigmoid mul -> O -> attn_post_conv with history
//
// Validated for N=8 on blk.0 (SWA) and blk.5 (global, separate input norms and
// dynamic conv taps). The attention-input depth mix of layers 1+ is not used here;
// it is the next bin's job. Tau is computed per position but is exactly 1.0 below
// the 8192 log-scale floor.

use anyhow::{bail, Result};
use ash::vk;
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::{Gguf, MetaValue};
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const RMSNORM_SPV: &[u8] = include_bytes!("../../shaders/rmsnorm_f32.spv");
const Q6_K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv.spv");
const Q8_0_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv.spv");
const BF16_GEMV_SPV: &[u8] = include_bytes!("../../shaders/bf16_gemv.spv");
const HEAD_NORM_SPV: &[u8] = include_bytes!("../../shaders/head_norm.spv");
const CONV_STATE_SPV: &[u8] = include_bytes!("../../shaders/conv_state.spv");
const Q4_APPEND_SPV: &[u8] = include_bytes!("../../shaders/q4_append.spv");
const ATTN_SPV: &[u8] = include_bytes!("../../shaders/attn_multikey.spv");
const ATTN_ONLINE_SPV: &[u8] = include_bytes!("../../shaders/attn_online.spv");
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
    n_ch: u32,
    n_heads: u32,
    inv_scale: f32,
    has_dyn: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AppendPush {
    n_heads: u32,
    max_keys: u32,
    key: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnPush {
    n_keys: u32,
    max_keys: u32,
    n_heads: u32,
    n_kv_heads: u32,
    hd: u32,
    window: u32,
    extent: u32,
    scale: f32,
    query_pos: u32,
    tau: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StorePush {
    n: u32,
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

fn conv_step(
    x: &[f32],
    w: &[f32],
    hist: &mut [f32],
    n_ch: usize,
    n_heads: usize,
    inv_scale: f32,
    dyn_taps: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_ch];
    for c in 0..n_ch {
        let cur = x[c] as f64;
        let h0 = hist[c] as f64;
        let h1 = hist[n_ch + c] as f64;
        let h2 = hist[2 * n_ch + c] as f64;
        let mut s = cur + (w[3 + 4 * c] as f64) * cur
            + (w[2 + 4 * c] as f64) * h0
            + (w[1 + 4 * c] as f64) * h1
            + (w[0 + 4 * c] as f64) * h2;
        if let Some(dt) = dyn_taps {
            let head = c / (n_ch / n_heads);
            s += (dt[head] as f64) * cur;
            s += (dt[n_heads + head] as f64) * h0;
            s += (dt[2 * n_heads + head] as f64) * h1;
            s += (dt[3 * n_heads + head] as f64) * h2;
        }
        out[c] = (s * inv_scale as f64) as f32;
    }
    for c in 0..n_ch {
        hist[2 * n_ch + c] = hist[n_ch + c];
        hist[n_ch + c] = hist[c];
        hist[c] = x[c];
    }
    out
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

fn cache_tensor(cache: &[u8], kv: usize, max_keys: usize, key: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 128];
    for blk in 0..4 {
        let b = &cache[((kv * max_keys + key) * 4 + blk) * 20..((kv * max_keys + key) * 4 + blk + 1) * 20];
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..16 {
            let q = b[2 + j];
            out[blk * 32 + j] = d * ((q & 0xf) as i32 - 8) as f32;
            out[blk * 32 + 16 + j] = d * ((q >> 4) as i32 - 8) as f32;
        }
    }
    out
}

#[derive(Default)]
struct Stat {
    name: &'static str,
    n: usize,
    max_abs: f64,
    peak: f64,
    nonfinite: usize,
}

impl Stat {
    fn add(&mut self, got: &[f32], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        self.n += got.len();
        for (g, w) in got.iter().zip(want.iter()) {
            if !g.is_finite() || !w.is_finite() {
                self.nonfinite += 1;
                continue;
            }
            let d = (*g as f64 - *w).abs();
            if d > self.max_abs {
                self.max_abs = d;
            }
            let a = w.abs();
            if a > self.peak {
                self.peak = a;
            }
        }
    }
}

fn add_stat(stats: &mut Vec<Stat>, name: &'static str, got: &[f32], want: &[f64]) {
    let i = match stats.iter().position(|s| s.name == name) {
        Some(i) => i,
        None => {
            stats.push(Stat { name, ..Default::default() });
            stats.len() - 1
        }
    };
    stats[i].add(got, want);
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let layer: usize = args
        .iter()
        .position(|a| a == "--layer")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let token0: u64 = args
        .iter()
        .position(|a| a == "--token")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    let n_tok: usize = args
        .iter()
        .position(|a| a == "--n")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let window_override: Option<u32> = args
        .iter()
        .position(|a| a == "--window")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok());

    let use_online = args.iter().any(|a| a == "--online");
    if n_tok == 0 || (!use_online && n_tok > 1024) || n_tok > 8192 {
        bail!("n_tok must be 1..=1024 for attn_multikey (use --online for up to 8192)");
    }
    let start = Instant::now();
    let gguf = Gguf::open(&model)?;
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
    let extent = gguf
        .meta_u32("inkling2_loop.attention.relative_extent")
        .unwrap_or(1024) as usize;
    let swa_meta = gguf
        .meta_u32("inkling2_loop.attention.sliding_window")
        .unwrap_or(1024);
    let is_swa = match gguf.meta("inkling2_loop.attention.sliding_window_pattern") {
        Some(MetaValue::Array { values, .. }) => {
            values.get(layer).and_then(|v| v.as_bool()).unwrap_or(true)
        }
        _ => layer % 6 != 5,
    };
    let window = window_override.unwrap_or(if is_swa { swa_meta } else { 0 });
    let n_rep = n_head / n_head_kv;
    let tau_floor = gguf
        .meta_u32("inkling2_loop.attention.log_scale_floor")
        .unwrap_or(8192) as f64;
    let tau_alpha = gguf
        .meta_f32("inkling2_loop.attention.log_scale_alpha")
        .unwrap_or(0.1) as f64;
    println!(
        "== layer-seq: layer {layer} {} window={window} tokens={n_tok} attn={} ==",
        if is_swa { "SWA" } else { "global" },
        if use_online { "online" } else { "shared" }
    );
    if !is_swa && window_override.is_some() {
        println!("note: window override on a global layer is a test-only mode");
    }

    let p = format!("blk.{layer}.");
    let t_q = gguf.tensor_required(&format!("{p}attn_q.weight"))?;
    let t_k = gguf.tensor_required(&format!("{p}attn_k.weight"))?;
    let t_v = gguf.tensor_required(&format!("{p}attn_v.weight"))?;
    let t_o = gguf.tensor_required(&format!("{p}attn_output.weight"))?;
    let t_gate = gguf.tensor_required(&format!("{p}attn_gate.weight"))?;
    let t_rel = gguf.tensor_required(&format!("{p}attn_rel.weight"))?;
    let t_sink = gguf.tensor_required(&format!("{p}attn_sink_proj.weight"))?;
    if t_k.ggml_type != 8 || t_v.ggml_type != 8 || t_o.ggml_type != 8 {
        bail!("attn_k/v/o must be Q8_0");
    }
    if t_sink.ggml_type != 30 {
        bail!("attn_sink_proj must be BF16 (got type {})", t_sink.ggml_type);
    }
    let q_kind = t_q.ggml_type;
    let gate_kind = t_gate.ggml_type;
    let rel_kind = t_rel.ggml_type;
    if q_kind != 14 && q_kind != 8 {
        bail!("unsupported Q type {q_kind}");
    }
    if gate_kind != 14 && gate_kind != 8 {
        bail!("unsupported gate type {gate_kind}");
    }
    if rel_kind != 14 && rel_kind != 8 {
        bail!("unsupported rel type {rel_kind}");
    }
    let q_raw = gguf.read_tensor(t_q)?;
    let k_raw = gguf.read_tensor(t_k)?;
    let v_raw = gguf.read_tensor(t_v)?;
    let o_raw = gguf.read_tensor(t_o)?;
    let gate_raw = gguf.read_tensor(t_gate)?;
    let rel_raw = gguf.read_tensor(t_rel)?;
    let sink_raw = gguf.read_tensor(t_sink)?;
    let q_clip_w = read_f32(&gguf, &format!("{p}attn_q_clip.weight"))?;
    let rel_clip_w = read_f32(&gguf, &format!("{p}attn_rel_clip.weight"))?;
    let k_conv_w = read_f32(&gguf, &format!("{p}attn_k_conv.weight"))?;
    let v_conv_w = read_f32(&gguf, &format!("{p}attn_v_conv.weight"))?;
    let post_conv_w = read_f32(&gguf, &format!("{p}attn_post_conv.weight"))?;
    let rel_bias = read_f32(&gguf, &format!("{p}attn_rel_bias.weight"))?;
    let (norm_names, dyn_k_raw, dyn_v_raw): (Vec<String>, Option<Vec<u8>>, Option<Vec<u8>>) =
        if is_swa {
            (vec![format!("{p}attn_norm.weight")], None, None)
        } else {
            let t_kd = gguf.tensor_required(&format!("{p}attn_k_conv_proj.weight"))?;
            let t_vd = gguf.tensor_required(&format!("{p}attn_v_conv_proj.weight"))?;
            if t_kd.ggml_type != 30 || t_vd.ggml_type != 30 {
                bail!("attn_k/v_conv_proj must be BF16, got {}/{}; bf16_row_dot reads them as BF16 rows",
                    t_kd.ggml_type, t_vd.ggml_type);
            }
            (
                vec![
                    format!("{p}attn_q_inp_norm.weight"),
                    format!("{p}attn_k_inp_norm.weight"),
                    format!("{p}attn_v_inp_norm.weight"),
                ],
                Some(gguf.read_tensor(t_kd)?),
                Some(gguf.read_tensor(t_vd)?),
            )
        };
    let norm_w: Vec<Vec<f32>> = norm_names
        .iter()
        .map(|n| read_f32(&gguf, n))
        .collect::<Result<_>>()?;
    println!(
        "types: q={q_kind} gate={gate_kind} rel={rel_kind} k/v/o=8 sink=30 | tensors {} {} {} {}",
        q_raw.len(), k_raw.len(), v_raw.len(), o_raw.len()
    );

    // token embeddings and normalized layer inputs, precomputed on the CPU
    let t_embd = gguf.tensor_required("token_embd.weight")?;
    let tok_norm = read_f32(&gguf, "token_embd_norm.weight")?;
    let mut xs: Vec<Vec<f32>> = Vec::new();
    for t in 0..n_tok {
        let emb_raw = gguf.read_rows(t_embd, token0 + t as u64, 1)?;
        const IQ4NL: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let mut emb = vec![0.0f32; n_embd];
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
                    emb[s * 256 + ib * 32 + j] = (dl * IQ4NL[(q & 0xf) as usize] as f64) as f32;
                    emb[s * 256 + ib * 32 + 16 + j] =
                        (dl * IQ4NL[(q >> 4) as usize] as f64) as f32;
                }
            }
        }
        xs.push(rms_norm(&emb, &tok_norm, eps));
    }

    // ---- CPU reference ----
    let t_cpu = Instant::now();
    let q_rows = 3072usize;
    let kv_rows = 1024usize;
    let rel_rows = 384usize;
    let o_rows = n_embd;
    let q_row_bytes = if q_kind == 14 { n_embd / 256 * 210 } else { n_embd / 32 * 34 };
    let q8_row_bytes = n_embd / 32 * 34;
    let rel_row_bytes = if rel_kind == 14 { n_embd / 256 * 210 } else { n_embd / 32 * 34 };
    let gate_row_bytes = if gate_kind == 14 { n_embd / 256 * 210 } else { n_embd / 32 * 34 };
    let o_row_bytes = 3072 / 32 * 34;

    let mut cache_k_cpu = vec![0u8; n_head_kv * n_tok * 4 * 20];
    let mut cache_v_cpu = vec![0u8; n_head_kv * n_tok * 4 * 20];
    let mut hist_k = vec![0.0f32; 3 * kv_rows];
    let mut hist_v = vec![0.0f32; 3 * kv_rows];
    let mut hist_post = vec![0.0f32; 3 * n_embd];

    struct TokCpu {
        norm: Vec<Vec<f32>>,
        q: Vec<f64>,
        k: Vec<f64>,
        v: Vec<f64>,
        r: Vec<f64>,
        sink: Vec<f64>,
        qc: Vec<f32>,
        rc: Vec<f32>,
        kconv: Vec<f32>,
        vconv: Vec<f32>,
        kc: Vec<f32>,
        vr: Vec<f32>,
        dyn_k: Option<Vec<f64>>,
        dyn_v: Option<Vec<f64>>,
        attn: Vec<f64>,
        gate: Vec<f64>,
        o: Vec<f64>,
        out: Vec<f32>,
    }
    let mut cpu_tokens: Vec<TokCpu> = Vec::new();
    let mut k_prev: Vec<Vec<f32>> = Vec::new();
    let mut v_prev: Vec<Vec<f32>> = Vec::new();
    let mut o_prev: Vec<Vec<f32>> = Vec::new();
    let mut state_check = 0.0f64;
    let mut state_dbg = 0usize;
    for t in 0..n_tok {
        let x = &xs[t];
        let norm: Vec<Vec<f32>> = norm_w.iter().map(|w| rms_norm(x, w, eps)).collect();
        let (nq, nk, nv) = if is_swa {
            (norm[0].clone(), norm[0].clone(), norm[0].clone())
        } else {
            (norm[0].clone(), norm[1].clone(), norm[2].clone())
        };
        let q: Vec<f64> = (0..q_rows)
            .map(|r| {
                if q_kind == 14 {
                    q6k_row_dot(&q_raw[r * q_row_bytes..(r + 1) * q_row_bytes], &nq)
                } else {
                    q8_0_row_dot(&q_raw[r * q_row_bytes..(r + 1) * q_row_bytes], &nq)
                }
            })
            .collect();
        let k: Vec<f64> = (0..kv_rows)
            .map(|r| q8_0_row_dot(&k_raw[r * q8_row_bytes..(r + 1) * q8_row_bytes], &nk))
            .collect();
        let v: Vec<f64> = (0..kv_rows)
            .map(|r| q8_0_row_dot(&v_raw[r * q8_row_bytes..(r + 1) * q8_row_bytes], &nv))
            .collect();
        let rvec: Vec<f64> = (0..rel_rows)
            .map(|r| {
                if rel_kind == 14 {
                    q6k_row_dot(&rel_raw[r * rel_row_bytes..(r + 1) * rel_row_bytes], &nq)
                } else {
                    q8_0_row_dot(&rel_raw[r * rel_row_bytes..(r + 1) * rel_row_bytes], &nq)
                }
            })
            .collect();
        let sink: Vec<f64> = (0..n_head)
            .map(|h| bf16_row_dot(&sink_raw[h * n_embd * 2..(h + 1) * n_embd * 2], &nq))
            .collect();
        let gate: Vec<f64> = (0..q_rows)
            .map(|r| {
                if gate_kind == 14 {
                    q6k_row_dot(&gate_raw[r * gate_row_bytes..(r + 1) * gate_row_bytes], &nq)
                } else {
                    q8_0_row_dot(&gate_raw[r * gate_row_bytes..(r + 1) * gate_row_bytes], &nq)
                }
            })
            .collect();
        let dyn_k = dyn_k_raw.as_ref().map(|raw| {
            (0..n_head_kv * 4)
                .map(|r| bf16_row_dot(&raw[r * n_embd * 2..(r + 1) * n_embd * 2], &nk))
                .collect::<Vec<f64>>()
        });
        let dyn_v = dyn_v_raw.as_ref().map(|raw| {
            (0..n_head_kv * 4)
                .map(|r| bf16_row_dot(&raw[r * n_embd * 2..(r + 1) * n_embd * 2], &nv))
                .collect::<Vec<f64>>()
        });
        let q32: Vec<f32> = q.iter().map(|v| *v as f32).collect();
        let r32: Vec<f32> = rvec.iter().map(|v| *v as f32).collect();
        let k32: Vec<f32> = k.iter().map(|v| *v as f32).collect();
        let v32: Vec<f32> = v.iter().map(|v| *v as f32).collect();
        let qc = head_clip(&q32, Some(&q_clip_w), n_head, hd, cap_q);
        let rc = head_clip(&r32, Some(&rel_clip_w), n_head, n_rel, cap_r);
        let inv5 = 1.0f32 / 5.0f32.sqrt();
        let dk32: Option<Vec<f32>> = dyn_k.as_ref().map(|d| d.iter().map(|v| *v as f32).collect());
        let dv32: Option<Vec<f32>> = dyn_v.as_ref().map(|d| d.iter().map(|v| *v as f32).collect());
        let kconv = conv_step(&k32, &k_conv_w, &mut hist_k, kv_rows, n_head_kv, inv5, dk32.as_deref());
        let vconv = conv_step(&v32, &v_conv_w, &mut hist_v, kv_rows, n_head_kv, inv5, dv32.as_deref());
        // independent direct-window conv check (does not use the state array)
        for (name, xcur, prev, conv, dynv) in [
            ("K", &k32, &k_prev, &kconv, dk32.as_deref()),
            ("V", &v32, &v_prev, &vconv, dv32.as_deref()),
        ] {
            let w = if name == "K" { &k_conv_w } else { &v_conv_w };
            for c in 0..kv_rows {
                let mut sv = xcur[c] as f64 + (w[3 + 4 * c] as f64) * xcur[c] as f64;
                if t >= 1 { sv += (w[2 + 4 * c] as f64) * prev[t - 1][c] as f64; }
                if t >= 2 { sv += (w[1 + 4 * c] as f64) * prev[t - 2][c] as f64; }
                if t >= 3 { sv += (w[0 + 4 * c] as f64) * prev[t - 3][c] as f64; }
                if let Some(dt) = dynv {
                    let head = c / (kv_rows / n_head_kv);
                    sv += (dt[head] as f64) * xcur[c] as f64;
                    if t >= 1 { sv += (dt[n_head_kv + head] as f64) * prev[t - 1][c] as f64; }
                    if t >= 2 { sv += (dt[2 * n_head_kv + head] as f64) * prev[t - 2][c] as f64; }
                    if t >= 3 { sv += (dt[3 * n_head_kv + head] as f64) * prev[t - 3][c] as f64; }
                }
                let want = (sv * inv5 as f64) as f32;
                let d = (conv[c] as f64 - want as f64).abs();
                if d > 1e-4 && state_dbg < 6 {
                    println!("convdbg t={t} {name} c={c} conv={} want={} x={} p1={} p2={} p3={} w3={} w2={} w1={} w0={}",
                        conv[c], want, xcur[c],
                        if t>=1 { prev[t-1][c] } else { 0.0 },
                        if t>=2 { prev[t-2][c] } else { 0.0 },
                        if t>=3 { prev[t-3][c] } else { 0.0 },
                        w[3+4*c], w[2+4*c], w[1+4*c], w[0+4*c]);
                    state_dbg += 1;
                }
                state_check = state_check.max(d);
            }
        }
        k_prev.push(k32.clone());
        v_prev.push(v32.clone());
        let kc = head_clip(&kconv, None, n_head_kv, hd, cap_q);
        let vr = rms_head(&vconv, n_head_kv, hd, eps);
        let kq = q4_quantize(&kc);
        let vq = q4_quantize(&vr);
        for kv in 0..n_head_kv {
            for blk in 0..4 {
                let src = (kv * 4 + blk) * 20;
                let dst = ((kv * n_tok + t) * 4 + blk) * 20;
                cache_k_cpu[dst..dst + 20].copy_from_slice(&kq[src..src + 20]);
                cache_v_cpu[dst..dst + 20].copy_from_slice(&vq[src..src + 20]);
            }
        }
        let tau = if is_swa { 1.0 } else { 1.0 + tau_alpha * (((t + 1) as f64 / tau_floor).max(1.0)).ln() };
        let mut attn = vec![0.0f64; q_rows];
        for h in 0..n_head {
            let kv = h / n_rep;
            let mut scores: Vec<f64> = Vec::new();
            let mut keys: Vec<usize> = Vec::new();
            for s in 0..=t {
                let d = t - s;
                if window > 0 && d >= window as usize {
                    continue;
                }
                let kvec = cache_tensor(&cache_k_cpu, kv, n_tok, s);
                let mut sc = 0.0f64;
                for c in 0..hd {
                    sc += qc[h * hd + c] as f64 * kvec[c] as f64;
                }
                sc *= 1.0 / (hd as f64).sqrt();
                let dd = d.min(extent);
                if dd < extent {
                    for j in 0..n_rel {
                        sc += rel_bias[j + n_rel * dd] as f64 * rc[h * n_rel + j] as f64;
                    }
                }
                scores.push(sc * tau);
                keys.push(s);
            }
            let m = scores.iter().fold(sink[h], |a, b| a.max(*b));
            let mut den = (sink[h] - m).exp();
            for s in &scores {
                den += (s - m).exp();
            }
            for (i, s) in scores.iter().enumerate() {
                let p = (s - m).exp() / den;
                let vvec = cache_tensor(&cache_v_cpu, kv, n_tok, keys[i]);
                for c in 0..hd {
                    attn[h * hd + c] += p * vvec[c] as f64;
                }
            }
        }
        let gated: Vec<f64> = attn
            .iter()
            .zip(gate.iter())
            .map(|(&a, &g)| a * sigmoid(g))
            .collect();
        let gated32: Vec<f32> = gated.iter().map(|v| *v as f32).collect();
        let o: Vec<f64> = (0..o_rows)
            .map(|r| q8_0_row_dot(&o_raw[r * o_row_bytes..(r + 1) * o_row_bytes], &gated32))
            .collect();
        let o32: Vec<f32> = o.iter().map(|v| *v as f32).collect();
        let out = conv_step(&o32, &post_conv_w, &mut hist_post, n_embd, 0, inv5, None);
        for c in 0..n_embd {
            let mut sv = o32[c] as f64 + (post_conv_w[3 + 4 * c] as f64) * o32[c] as f64;
            if t >= 1 { sv += (post_conv_w[2 + 4 * c] as f64) * o_prev[t - 1][c] as f64; }
            if t >= 2 { sv += (post_conv_w[1 + 4 * c] as f64) * o_prev[t - 2][c] as f64; }
            if t >= 3 { sv += (post_conv_w[0 + 4 * c] as f64) * o_prev[t - 3][c] as f64; }
            let want = (sv * inv5 as f64) as f32;
            state_check = state_check.max((out[c] as f64 - want as f64).abs());
        }
        o_prev.push(o32.clone());
        cpu_tokens.push(TokCpu {
            norm, q, k, v, r: rvec, sink, qc, rc, kconv: kconv.clone(), vconv: vconv.clone(), kc, vr, dyn_k, dyn_v, attn, gate, o, out,
        });
    }
    println!("cpu reference for {n_tok} tokens: {:.2} s  conv-state direct-window max_abs={:.3e}", t_cpu.elapsed().as_secs_f64(), state_check);
    if state_check > 1e-6 {
        bail!("conv state disagrees with the direct token window");
    }
    if args.iter().any(|a| a == "--cpu-only") {
        for (t, c) in cpu_tokens.iter().enumerate() {
            let ssum = c.out.iter().map(|v| *v as f64).sum::<f64>();
            println!("cpu t={t} out_sum={ssum:.9e} out[0..4]={:?}", &c.out[..4]);
        }
        return Ok(());
    }

    // ---- GPU ----
    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let nwords = |n: usize| (n * 4) as u64;

    let dx = mk(nwords(n_embd))?;
    let dqin = mk(nwords(n_embd))?;
    let dkin = mk(nwords(n_embd))?;
    let dvin = mk(nwords(n_embd))?;
    let d_normw_q = mk(nwords(n_embd))?;
    let d_normw_k = mk(nwords(n_embd))?;
    let d_normw_v = mk(nwords(n_embd))?;
    let dq_w = mk((to_words(if q_kind == 14 { repack_q6k(&q_raw) } else { repack_q8_0(&q_raw) }).len() * 4) as u64)?;
    let dk_w = mk((to_words(repack_q8_0(&k_raw)).len() * 4) as u64)?;
    let dv_w = mk((to_words(repack_q8_0(&v_raw)).len() * 4) as u64)?;
    let drel_w = mk((to_words(if rel_kind == 14 { repack_q6k(&rel_raw) } else { repack_q8_0(&rel_raw) }).len() * 4) as u64)?;
    let dgate_w = mk((to_words(if gate_kind == 14 { repack_q6k(&gate_raw) } else { repack_q8_0(&gate_raw) }).len() * 4) as u64)?;
    let do_w = mk((to_words(repack_q8_0(&o_raw)).len() * 4) as u64)?;
    let dsink_w = mk(sink_raw.len() as u64)?;
    let d_dynk_w = mk(dyn_k_raw.as_ref().map(|r| r.len() as u64).unwrap_or(64))?;
    let d_dynv_w = mk(dyn_v_raw.as_ref().map(|r| r.len() as u64).unwrap_or(64))?;
    let d_qclip = mk(nwords(q_clip_w.len()))?;
    let d_rclip = mk(nwords(rel_clip_w.len()))?;
    let d_kconv_w = mk(nwords(k_conv_w.len()))?;
    let d_vconv_w = mk(nwords(v_conv_w.len()))?;
    let d_post_w = mk(nwords(post_conv_w.len()))?;
    let d_relbias = mk(nwords(rel_bias.len()))?;
    let d_ones = mk(nwords(kv_rows))?;
    let dq = mk(nwords(q_rows))?;
    let dk = mk(nwords(kv_rows))?;
    let dv = mk(nwords(kv_rows))?;
    let dr = mk(nwords(rel_rows))?;
    let dsink = mk(nwords(n_head))?;
    let dgate = mk(nwords(q_rows))?;
    let dqc = mk(nwords(q_rows))?;
    let drc = mk(nwords(rel_rows))?;
    let dkconv = mk(nwords(kv_rows))?;
    let dkc = mk(nwords(kv_rows))?;
    let dvconv = mk(nwords(kv_rows))?;
    let dvr = mk(nwords(kv_rows))?;
    let ddyk = mk(nwords(n_head_kv * 4))?;
    let ddyv = mk(nwords(n_head_kv * 4))?;
    let dummy = mk(64)?;
    let dkcache = mk((n_head_kv * n_tok * 4 * 20) as u64)?;
    let dvcache = mk((n_head_kv * n_tok * 4 * 20) as u64)?;
    let dhk = mk(nwords(3 * kv_rows))?;
    let dhv = mk(nwords(3 * kv_rows))?;
    let dhpost = mk(nwords(3 * n_embd))?;
    let dattn = mk(nwords(q_rows))?;
    let dgated = mk(nwords(q_rows))?;
    let d_o = mk(nwords(n_embd))?;
    let dout = mk(nwords(n_embd))?;

    gpu.upload(&d_normw_q, &f32_bytes(&norm_w[0]))?;
    gpu.upload(&d_normw_k, &f32_bytes(if is_swa { &norm_w[0] } else { &norm_w[1] }))?;
    gpu.upload(&d_normw_v, &f32_bytes(if is_swa { &norm_w[0] } else { &norm_w[2] }))?;
    gpu.upload(&dq_w, bytemuck::cast_slice(&to_words(if q_kind == 14 { repack_q6k(&q_raw) } else { repack_q8_0(&q_raw) })))?;
    gpu.upload(&dk_w, bytemuck::cast_slice(&to_words(repack_q8_0(&k_raw))))?;
    gpu.upload(&dv_w, bytemuck::cast_slice(&to_words(repack_q8_0(&v_raw))))?;
    gpu.upload(&drel_w, bytemuck::cast_slice(&to_words(if rel_kind == 14 { repack_q6k(&rel_raw) } else { repack_q8_0(&rel_raw) })))?;
    gpu.upload(&dgate_w, bytemuck::cast_slice(&to_words(if gate_kind == 14 { repack_q6k(&gate_raw) } else { repack_q8_0(&gate_raw) })))?;
    gpu.upload(&do_w, bytemuck::cast_slice(&to_words(repack_q8_0(&o_raw))))?;
    gpu.upload(&dsink_w, &sink_raw)?;
    if let Some(r) = &dyn_k_raw { gpu.upload(&d_dynk_w, r)?; }
    if let Some(r) = &dyn_v_raw { gpu.upload(&d_dynv_w, r)?; }
    gpu.upload(&d_qclip, &f32_bytes(&q_clip_w))?;
    gpu.upload(&d_rclip, &f32_bytes(&rel_clip_w))?;
    gpu.upload(&d_kconv_w, &f32_bytes(&k_conv_w))?;
    gpu.upload(&d_vconv_w, &f32_bytes(&v_conv_w))?;
    gpu.upload(&d_post_w, &f32_bytes(&post_conv_w))?;
    gpu.upload(&d_relbias, &f32_bytes(&rel_bias))?;
    gpu.upload(&d_ones, &f32_bytes(&vec![1.0f32; kv_rows]))?;
    gpu.upload(&dummy, &vec![0u8; 64])?;
    gpu.upload(&dhk, &vec![0u8; 3 * kv_rows * 4])?;
    gpu.upload(&dhv, &vec![0u8; 3 * kv_rows * 4])?;
    gpu.upload(&dhpost, &vec![0u8; 3 * n_embd * 4])?;

    println!("pipe norm_q");
    let p_norm_q = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    println!("pipe norm_k");
    let p_norm_k = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    println!("pipe norm_v");
    let p_norm_v = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    println!("pipe q");
    let p_q = gpu.pipe(if q_kind == 14 { Q6_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, 3, 8)?;
    println!("pipe k");
    let p_k = gpu.pipe(Q8_0_GEMV_SPV, 3, 8)?;
    println!("pipe v");
    let p_v = gpu.pipe(Q8_0_GEMV_SPV, 3, 8)?;
    println!("pipe r");
    let p_r = gpu.pipe(if rel_kind == 14 { Q6_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, 3, 8)?;
    println!("pipe gate");
    let p_gate = gpu.pipe(if gate_kind == 14 { Q6_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, 3, 8)?;
    println!("pipe o");
    let p_o = gpu.pipe(Q8_0_GEMV_SPV, 3, 8)?;
    println!("pipe sink");
    let p_sink = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    println!("pipe dynk");
    let p_dynk = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    println!("pipe dynv");
    let p_dynv = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    println!("pipe qclip");
    let p_qclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    println!("pipe rclip");
    let p_rclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    println!("pipe kclip");
    let p_kclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    println!("pipe vrms");
    let p_vrms = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    println!("pipe kconv");
    let p_kconv = gpu.pipe(CONV_STATE_SPV, 5, 16)?;
    println!("pipe vconv");
    let p_vconv = gpu.pipe(CONV_STATE_SPV, 5, 16)?;
    println!("pipe post");
    let p_post = gpu.pipe(CONV_STATE_SPV, 5, 16)?;
    println!("pipe q4k");
    let p_q4k = gpu.pipe(Q4_APPEND_SPV, 2, 12)?;
    println!("pipe q4v");
    let p_q4v = gpu.pipe(Q4_APPEND_SPV, 2, 12)?;
    println!("pipe attn");
    let p_attn = gpu.pipe(if use_online { ATTN_ONLINE_SPV } else { ATTN_SPV }, 7, 40)?;
    println!("pipe sigmul");
    let p_sigmul = gpu.pipe(SIGMOID_MUL_SPV, 3, 4)?;

    gpu.bind(&p_norm_q, &[&dx, &d_normw_q, &dqin]);
    gpu.bind(&p_norm_k, &[&dx, &d_normw_k, &dkin]);
    gpu.bind(&p_norm_v, &[&dx, &d_normw_v, &dvin]);
    gpu.bind(&p_q, &[&dq_w, &dqin, &dq]);
    if is_swa {
        gpu.bind(&p_k, &[&dk_w, &dqin, &dk]);
        gpu.bind(&p_v, &[&dv_w, &dqin, &dv]);
    } else {
        gpu.bind(&p_k, &[&dk_w, &dkin, &dk]);
        gpu.bind(&p_v, &[&dv_w, &dvin, &dv]);
    }
    gpu.bind(&p_r, &[&drel_w, &dqin, &dr]);
    gpu.bind(&p_gate, &[&dgate_w, &dqin, &dgate]);
    gpu.bind(&p_o, &[&do_w, &dgated, &d_o]);
    gpu.bind(&p_sink, &[&dsink_w, &dqin, &dsink]);
    gpu.bind(&p_qclip, &[&dq, &d_qclip, &dqc]);
    gpu.bind(&p_rclip, &[&dr, &d_rclip, &drc]);
    gpu.bind(&p_kclip, &[&dkconv, &d_ones, &dkc]);
    gpu.bind(&p_vrms, &[&dvconv, &d_ones, &dvr]);
    gpu.bind(&p_kconv, &[&dk, &d_kconv_w, &ddyk, &dhk, &dkconv]);
    gpu.bind(&p_vconv, &[&dv, &d_vconv_w, &ddyv, &dhv, &dvconv]);
    gpu.bind(&p_post, &[&d_o, &d_post_w, &dummy, &dhpost, &dout]);
    gpu.bind(&p_q4k, &[&dkc, &dkcache]);
    gpu.bind(&p_q4v, &[&dvr, &dvcache]);
    gpu.bind(&p_attn, &[&dqc, &dkcache, &dvcache, &drc, &d_relbias, &dsink, &dattn]);
    gpu.bind(&p_sigmul, &[&dattn, &dgate, &dgated]);
    if !is_swa {
        gpu.bind(&p_dynk, &[&d_dynk_w, &dkin, &ddyk]);
        gpu.bind(&p_dynv, &[&d_dynv_w, &dvin, &ddyv]);
    }
    println!("pipelines: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);

    let mut stats: Vec<Stat> = Vec::new();

    let mut q4_k_bad = 0usize;
    let mut q4_v_bad = 0usize;
    let mut last_out = vec![0.0f32; n_embd];

    for t in 0..n_tok {
        gpu.upload(&dx, &f32_bytes(&xs[t]))?;
        let tau = 1.0 + tau_alpha * (((t + 1) as f64 / tau_floor).max(1.0)).ln();
        let t_gpu = Instant::now();
        gpu.run(|cmd| {
            let one = (1, 1, 1);
            gpu.dispatch(cmd, &p_norm_q, bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }), one);
            gpu.barrier(cmd);
            if !is_swa {
                gpu.dispatch(cmd, &p_norm_k, bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }), one);
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p_norm_v, bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }), one);
                gpu.barrier(cmd);
            }
            let qb = if q_kind == 14 { 9u32 } else { 72u32 };
            gpu.dispatch(cmd, &p_q, bytemuck::bytes_of(&GemvPush { n_rows: q_rows as u32, n_blocks: qb }), (q_rows as u32, 1, 1));
            gpu.dispatch(cmd, &p_k, bytemuck::bytes_of(&GemvPush { n_rows: kv_rows as u32, n_blocks: 72 }), (kv_rows as u32, 1, 1));
            gpu.dispatch(cmd, &p_v, bytemuck::bytes_of(&GemvPush { n_rows: kv_rows as u32, n_blocks: 72 }), (kv_rows as u32, 1, 1));
            gpu.dispatch(cmd, &p_r, bytemuck::bytes_of(&GemvPush { n_rows: rel_rows as u32, n_blocks: if rel_kind == 14 { 9 } else { 72 } }), (rel_rows as u32, 1, 1));
            gpu.dispatch(cmd, &p_sink, bytemuck::bytes_of(&GemvPush { n_rows: n_head as u32, n_blocks: n_embd as u32 }), (n_head as u32, 1, 1));
            gpu.dispatch(cmd, &p_gate, bytemuck::bytes_of(&GemvPush { n_rows: q_rows as u32, n_blocks: if gate_kind == 14 { 9 } else { 72 } }), (q_rows as u32, 1, 1));
            if !is_swa {
                gpu.dispatch(cmd, &p_dynk, bytemuck::bytes_of(&GemvPush { n_rows: (n_head_kv * 4) as u32, n_blocks: n_embd as u32 }), ((n_head_kv * 4) as u32, 1, 1));
                gpu.dispatch(cmd, &p_dynv, bytemuck::bytes_of(&GemvPush { n_rows: (n_head_kv * 4) as u32, n_blocks: n_embd as u32 }), ((n_head_kv * 4) as u32, 1, 1));
            }
            gpu.barrier(cmd);
            let qp = HeadPush { n_heads: n_head as u32, hd: hd as u32, cap: cap_q, eps, mode: 0 };
            let rp = HeadPush { n_heads: n_head as u32, hd: n_rel as u32, cap: cap_r, eps, mode: 0 };
            let kp = HeadPush { n_heads: n_head_kv as u32, hd: hd as u32, cap: cap_q, eps, mode: 0 };
            let vp = HeadPush { n_heads: n_head_kv as u32, hd: hd as u32, cap: 0.0, eps, mode: 1 };
            gpu.dispatch(cmd, &p_qclip, bytemuck::bytes_of(&qp), (n_head as u32, 1, 1));
            gpu.dispatch(cmd, &p_rclip, bytemuck::bytes_of(&rp), (n_head as u32, 1, 1));
            gpu.barrier(cmd);
            let inv5 = 1.0 / 5.0f32.sqrt();
            gpu.dispatch(cmd, &p_kconv, bytemuck::bytes_of(&ConvPush { n_ch: kv_rows as u32, n_heads: n_head_kv as u32, inv_scale: inv5, has_dyn: if is_swa { 0 } else { 1 } }), ((kv_rows as u32 + 63) / 64, 1, 1));
            gpu.dispatch(cmd, &p_vconv, bytemuck::bytes_of(&ConvPush { n_ch: kv_rows as u32, n_heads: n_head_kv as u32, inv_scale: inv5, has_dyn: if is_swa { 0 } else { 1 } }), ((kv_rows as u32 + 63) / 64, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &p_kclip, bytemuck::bytes_of(&kp), (n_head_kv as u32, 1, 1));
            gpu.dispatch(cmd, &p_vrms, bytemuck::bytes_of(&vp), (n_head_kv as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &p_q4k, bytemuck::bytes_of(&AppendPush { n_heads: n_head_kv as u32, max_keys: n_tok as u32, key: t as u32 }), (1, 1, 1));
            gpu.dispatch(cmd, &p_q4v, bytemuck::bytes_of(&AppendPush { n_heads: n_head_kv as u32, max_keys: n_tok as u32, key: t as u32 }), (1, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &p_attn, bytemuck::bytes_of(&AttnPush {
                n_keys: (t + 1) as u32,
                max_keys: n_tok as u32,
                n_heads: n_head as u32,
                n_kv_heads: n_head_kv as u32,
                hd: hd as u32,
                window,
                extent: extent as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                query_pos: t as u32,
                tau: tau as f32,
            }), (n_head as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &p_sigmul, bytemuck::bytes_of(&StorePush { n: q_rows as u32 }), ((q_rows as u32 + 63) / 64, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &p_o, bytemuck::bytes_of(&GemvPush { n_rows: n_embd as u32, n_blocks: 96 }), (n_embd as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &p_post, bytemuck::bytes_of(&ConvPush { n_ch: n_embd as u32, n_heads: 0, inv_scale: inv5, has_dyn: 0 }), ((n_embd as u32 + 63) / 64, 1, 1));
        })?;
        let ms = t_gpu.elapsed().as_secs_f64() * 1e3;

        let qg = bytes_to_f32(&gpu.download(&dq, nwords(q_rows))?);
        let kg = bytes_to_f32(&gpu.download(&dk, nwords(kv_rows))?);
        let vg = bytes_to_f32(&gpu.download(&dv, nwords(kv_rows))?);
        let rg = bytes_to_f32(&gpu.download(&dr, nwords(rel_rows))?);
        let sinkg = bytes_to_f32(&gpu.download(&dsink, nwords(n_head))?);
        let qcg = bytes_to_f32(&gpu.download(&dqc, nwords(q_rows))?);
        let rcg = bytes_to_f32(&gpu.download(&drc, nwords(rel_rows))?);
        let kcg = bytes_to_f32(&gpu.download(&dkc, nwords(kv_rows))?);
        let vrg = bytes_to_f32(&gpu.download(&dvr, nwords(kv_rows))?);
        let kconvg = bytes_to_f32(&gpu.download(&dkconv, nwords(kv_rows))?);
        let vconvg = bytes_to_f32(&gpu.download(&dvconv, nwords(kv_rows))?);
        let dyk = bytes_to_f32(&gpu.download(&ddyk, nwords(n_head_kv * 4))?);
        let dyv = bytes_to_f32(&gpu.download(&ddyv, nwords(n_head_kv * 4))?);
        let attng = bytes_to_f32(&gpu.download(&dattn, nwords(q_rows))?);
        let gateg = bytes_to_f32(&gpu.download(&dgate, nwords(q_rows))?);
        let gatedg = bytes_to_f32(&gpu.download(&dgated, nwords(q_rows))?);
        let og = bytes_to_f32(&gpu.download(&d_o, nwords(n_embd))?);
        let outg = bytes_to_f32(&gpu.download(&dout, nwords(n_embd))?);
        let ck = gpu.download(&dkcache, (n_head_kv * n_tok * 4 * 20) as u64)?;
        let cv = gpu.download(&dvcache, (n_head_kv * n_tok * 4 * 20) as u64)?;
        let c = &cpu_tokens[t];

        // stage stats
        let qing = bytes_to_f32(&gpu.download(&dqin, nwords(n_embd))?);
        let qn32: Vec<f64> = c.norm[0].iter().map(|v| *v as f64).collect();
        if is_swa {
            add_stat(&mut stats, "attn_norm", &qing, &qn32);
        } else {
            let king = bytes_to_f32(&gpu.download(&dkin, nwords(n_embd))?);
            let ving = bytes_to_f32(&gpu.download(&dvin, nwords(n_embd))?);
            add_stat(&mut stats, "q inp norm", &qing, &qn32);
            add_stat(&mut stats, "k inp norm", &king, &c.norm[1].iter().map(|v| *v as f64).collect::<Vec<_>>());
            add_stat(&mut stats, "v inp norm", &ving, &c.norm[2].iter().map(|v| *v as f64).collect::<Vec<_>>());
        }
        add_stat(&mut stats, "Q raw", &qg, &c.q);
        add_stat(&mut stats, "K raw", &kg, &c.k);
        add_stat(&mut stats, "V raw", &vg, &c.v);
        add_stat(&mut stats, "R raw", &rg, &c.r);
        add_stat(&mut stats, "sink", &sinkg, &c.sink);
        add_stat(&mut stats, "Q clip", &qcg, &c.qc.iter().map(|v| *v as f64).collect::<Vec<_>>());
        add_stat(&mut stats, "R clip", &rcg, &c.rc.iter().map(|v| *v as f64).collect::<Vec<_>>());
        add_stat(&mut stats, "K conv", &kconvg, &c.kconv.iter().map(|v| *v as f64).collect::<Vec<_>>());
        add_stat(&mut stats, "K clip", &kcg, &c.kc.iter().map(|v| *v as f64).collect::<Vec<_>>());
        add_stat(&mut stats, "V conv", &vconvg, &c.vconv.iter().map(|v| *v as f64).collect::<Vec<_>>());
        add_stat(&mut stats, "V rms", &vrg, &c.vr.iter().map(|v| *v as f64).collect::<Vec<_>>());
        if !is_swa {
            add_stat(&mut stats, "dyn K", &dyk, &c.dyn_k.as_ref().unwrap());
            add_stat(&mut stats, "dyn V", &dyv, &c.dyn_v.as_ref().unwrap());
        }
        // q4 cache for this key, from the GPU pre-cache vectors
        let kq = q4_quantize(&kcg);
        let vq = q4_quantize(&vrg);
        for kvh in 0..n_head_kv {
            for blk in 0..4 {
                let src = (kvh * 4 + blk) * 20;
                let dst = ((kvh * n_tok + t) * 4 + blk) * 20;
                if ck[dst..dst + 20] != kq[src..src + 20] {
                    q4_k_bad += 1;
                }
                if cv[dst..dst + 20] != vq[src..src + 20] {
                    q4_v_bad += 1;
                }
            }
        }
        // attention kernel reference: GPU q/clip/sink + actual GPU cache
        let mut attn_ref = vec![0.0f64; q_rows];
        for h in 0..n_head {
            let kv = h / n_rep;
            let mut scores: Vec<f64> = Vec::new();
            for s in 0..=t {
                let d = t - s;
                if window > 0 && d >= window as usize { continue; }
                let kvec = cache_tensor(&ck, kv, n_tok, s);
                let mut sc = 0.0f64;
                for cc in 0..hd { sc += qcg[h * hd + cc] as f64 * kvec[cc] as f64; }
                sc *= 1.0 / (hd as f64).sqrt();
                let dd = d.min(extent);
                if dd < extent {
                    for j in 0..n_rel {
                        sc += rel_bias[j + n_rel * dd] as f64 * rcg[h * n_rel + j] as f64;
                    }
                }
                scores.push(sc * tau);
            }
            let m = scores.iter().fold(sinkg[h] as f64, |a, b| a.max(*b));
            let mut den = (sinkg[h] as f64 - m).exp();
            for s in &scores { den += (s - m).exp(); }
            let mut si = 0usize;
            for s in 0..=t {
                let d = t - s;
                if window > 0 && d >= window as usize { continue; }
                let p_s = (scores[si] - m).exp() / den;
                let vvec = cache_tensor(&cv, kv, n_tok, s);
                for cc in 0..hd { attn_ref[h * hd + cc] += p_s * vvec[cc] as f64; }
                si += 1;
            }
        }
        add_stat(&mut stats, "attention kernel", &attng, &attn_ref);
        add_stat(&mut stats, "gate", &gateg, &c.gate);
        add_stat(&mut stats, "gated", &gatedg, &c.attn.iter().zip(c.gate.iter()).map(|(&a, &g)| a * sigmoid(g)).collect::<Vec<_>>());
        add_stat(&mut stats, "O", &og, &c.o);
        add_stat(&mut stats, "attn out", &outg, &c.out.iter().map(|v| *v as f64).collect::<Vec<_>>());
        last_out = outg;
        println!(
            "t={t} keys={} attn_out_sum={:.6} gpu={:.2} ms",
            t + 1,
            last_out.iter().map(|v| *v as f64).sum::<f64>(),
            ms
        );
        let _ = qing;
    }

    println!("\n-- checks across {n_tok} tokens --");
    let mut ok = true;
    for s in &stats {
        let rel = s.max_abs / s.peak.max(1e-12);
        let pass = s.nonfinite == 0 && (s.max_abs < 2e-2 || rel < 3e-4);
        println!(
            "{:<20} n={:<7} max_abs={:.3e} rel_peak={:.3e} {}",
            s.name, s.n, s.max_abs, rel, if pass { "PASS" } else { "FAIL" }
        );
        ok &= pass;
    }
    println!("q4 current-key byte mismatches: K {q4_k_bad}, V {q4_v_bad}");
    ok &= q4_k_bad == 0 && q4_v_bad == 0;
    println!("last token out[0..8]={:?}", &last_out[..8]);
    println!("elapsed {:.2} s", start.elapsed().as_secs_f64());
    if !ok {
        bail!("one or more layer-seq checks failed");
    }
    println!("RESULT: PASS");
    Ok(())
}

