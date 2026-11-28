// prefill-chunk: 16K-token chunked prefill prototype on one real global layer.
//
// Layer: blk.5 of Inkling 2 Mini (global attention, window 0), real GGUF weights.
// Per 16K-token chunk, one submit runs:
//   q/k/v input RMS -> Q6_K Q, Q8_0 K/V, Q6_K R, BF16 sink, BF16 dyn conv proj,
//   Q8/Q6 gate via the prefill GEMM (64-token weight-tile reuse)
//   -> Q/R clip, K/V 4-tap conv with history, K clip, V RMS
//   -> batched q4_0 KV append -> attn_prefill (BQ=64) -> gate sigmoid
//   -> Q8_0 O projection -> attn_post_conv with history.
//
// Validation: first 16 tokens of the chunk against an f64 CPU reference that
// implements the layer-seq contract, plus a byte check of the q4 KV cache.
// Checkpoint: after chunk 0 the K/V cache is written compactly to host
// ([kv][n_keys][80] per tensor), reloaded into fresh device buffers, and chunk 1
// (positions 16K..32K) continues from it. An 8-query f64 check at the chunk-1
// boundary proves the reloaded KV is what attention consumed.
//
// cargo run --release --bin prefill-chunk -- [gguf] [--small]

use anyhow::{bail, Context, Result};
use ash::vk;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Buf, Gpu, Pipe};

const ATTN64_SPV: &[u8] = include_bytes!("../../shaders/attn_prefill_64.spv");
const GEMM_Q8_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q8.spv");
const GEMM_Q6K_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q6k.spv");
const GEMM_F32_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_f32.spv");
const RMS_W_SPV: &[u8] = include_bytes!("../../shaders/rms_rows_w.spv");
const HEAD_ROWS_SPV: &[u8] = include_bytes!("../../shaders/head_norm_rows.spv");
const CONV_ROWS_SPV: &[u8] = include_bytes!("../../shaders/conv_rows.spv");
const Q4_ROWS_SPV: &[u8] = include_bytes!("../../shaders/q4_append_rows.spv");
const SIGMUL_SPV: &[u8] = include_bytes!("../../shaders/sigmoid_mul.spv");

const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const NQ_ROWS: usize = 3072;
const NKV_ROWS: usize = 1024;
const NREL: usize = 16;
const NREL_ROWS: usize = 384;
const EXTENT: u32 = 1024;
const TAU_FLOOR: u32 = 8192;
const TAU_ALPHA: f32 = 0.1;
const BQ: usize = 64;

const TYPE_F32: u32 = 0;
const TYPE_Q8: u32 = 8;
const TYPE_Q6K: u32 = 14;

// per-chunk checkpoint delta: magic, q0, n_tokens, max_keys, n_kv,
// payload_len (u64), payload hash (u64), reserved to 64 bytes.
const DELTA_MAGIC: &[u8; 8] = b"INKPD01\0";
const DELTA_HEADER: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmPush {
    n_rows: u32,
    n_groups: u32,
    n_tokens: u32,
    x_stride: u32,
    y_stride: u32,
    w_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsPush {
    n: u32,
    eps: f32,
    row0: u32,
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
    n_tokens: u32,
    inv_scale: f32,
    has_dyn: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AppendPush {
    n_heads: u32,
    max_keys: u32,
    key0: u32,
    n_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StorePush {
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnPush {
    n_keys: u32,
    max_keys: u32,
    n_heads: u32,
    n_kv_heads: u32,
    hd: u32,
    extent: u32,
    window: u32,
    q0: u32,
    n_q: u32,
    scale: f32,
    tau_alpha: f32,
    tau_floor: u32,
    r_stride: u32,
    sink_stride: u32,
    qblk0: u32,
}

// ---------------------------------------------------------------- scalar helpers

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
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
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e);
        let mut h = (m >> 13) as u16;
        let rem = m & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u32) << 10) as u16 | (man >> 13) as u16;
    let rem = man & 0x1FFF;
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
            // true model layout [lag][head]: dynamic = reshape(4, n_heads, tokens)
            s += (dt[head * 4] as f64) * cur;
            s += (dt[head * 4 + 1] as f64) * h0;
            s += (dt[head * 4 + 2] as f64) * h1;
            s += (dt[head * 4 + 3] as f64) * h2;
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
            dst[2 + j] = q0.clamp(0, 15) as u8 | ((q1.clamp(0, 15) as u8) << 4);
        }
    }
    out
}

fn decode_key(cache: &[u8], kv: usize, max_keys: usize, key: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; HD];
    for blk in 0..4 {
        let b = &cache[((kv * max_keys + key) * 4 + blk) * 20..((kv * max_keys + key) * 4 + blk + 1) * 20];
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..16 {
            let q = b[2 + j];
            out[blk * 32 + j] = d * ((q & 0xF) as i32 - 8) as f32;
            out[blk * 32 + 16 + j] = d * ((q >> 4) as i32 - 8) as f32;
        }
    }
    out
}

fn tau_of(pos: usize) -> f64 {
    1.0 + TAU_ALPHA as f64 * (((pos + 1) as f64 / TAU_FLOOR as f64).max(1.0)).ln()
}

// ---------------------------------------------------------------- quant formats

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

struct Mat {
    ty: u32,
    n_rows: usize,
    k: usize,
    raw: Vec<u8>,
    raw_row_bytes: usize,
    packed: Vec<u8>,
}

impl Mat {
    fn cpu_dot(&self, row: usize, x: &[f32]) -> f64 {
        let raw = &self.raw[row * self.raw_row_bytes..(row + 1) * self.raw_row_bytes];
        match self.ty {
            TYPE_Q8 => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 32 {
                    let blk = &raw[b * 34..(b + 1) * 34];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    for j in 0..32 {
                        acc += d * (blk[2 + j] as i8 as f64) * x[b * 32 + j] as f64;
                    }
                }
                acc
            }
            TYPE_Q6K => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 256 {
                    let blk = &raw[b * 210..(b + 1) * 210];
                    let ql = &blk[0..128];
                    let qh = &blk[128..192];
                    let sc = &blk[192..208];
                    let d = half_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
                    for n in 0..2 {
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = ((ql[n * 64 + l] & 0xF) | ((qh[n * 32 + l] & 3) << 4)) as i32 - 32;
                            let q2 = ((ql[n * 64 + l + 32] & 0xF)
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
            TYPE_F32 => {
                let mut acc = 0.0f64;
                for j in 0..self.k {
                    acc += f32::from_le_bytes(raw[4 * j..4 * j + 4].try_into().unwrap()) as f64
                        * x[j] as f64;
                }
                acc
            }
            _ => unreachable!(),
        }
    }
}

fn read_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor_required(name)?;
    if t.ggml_type != 0 {
        bail!("{name}: expected F32, got type {}", t.ggml_type);
    }
    Ok(bytes_to_f32(&g.read_tensor(t)?))
}

fn load_quant_mat(g: &Gguf, name: &'static str) -> Result<Mat> {
    let t = g.tensor_required(name)?;
    let ty = t.ggml_type;
    if ty != TYPE_Q8 && ty != TYPE_Q6K {
        bail!("{name}: expected Q8_0/Q6_K, got {ty}");
    }
    let k = t.ne(0) as usize;
    let n_rows = t.ne(1) as usize;
    let raw = g.read_tensor(t)?;
    let raw_row_bytes = if ty == TYPE_Q6K { k / 256 * 210 } else { k / 32 * 34 };
    let packed = if ty == TYPE_Q6K { repack_q6k(&raw) } else { repack_q8_0(&raw) };
    Ok(Mat { ty, n_rows, k, raw, raw_row_bytes, packed })
}

// BF16 [k, n_rows] -> f32 rows for the small sink / conv-projection GEMV.
fn load_bf16_as_f32(g: &Gguf, name: &'static str) -> Result<Mat> {
    let t = g.tensor_required(name)?;
    if t.ggml_type != 30 {
        bail!("{name}: expected BF16, got {}", t.ggml_type);
    }
    let k = t.ne(0) as usize;
    let n_rows = t.ne(1) as usize;
    let raw = g.read_tensor(t)?;
    if raw.len() != k * n_rows * 2 {
        bail!("{name}: BF16 size {} != {}*{}*2", raw.len(), k, n_rows);
    }
    let mut f = Vec::with_capacity(k * n_rows);
    for i in 0..k * n_rows {
        let h = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
        f.push(f32::from_bits((h as u32) << 16));
    }
    let bytes = f32_bytes(&f);
    Ok(Mat {
        ty: TYPE_F32,
        n_rows,
        k,
        raw: bytes.clone(),
        raw_row_bytes: k * 4,
        packed: bytes,
    })
}

// IQ4_XS token-embedding row gather + token_embd_norm. The engine has no GPU
// gather yet, so this is CPU work outside the layer timer (same contract as the
// original 16K demo). `ids` are real token ids; the demo path passes 1000...
fn load_embeddings(
    g: &Gguf,
    t_embd: &gguf::TensorInfo,
    tok_norm: &[f32],
    ids: &[u32],
    n_embd: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    const IQ4NL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let emb_row_bytes = t_embd.ne(0) as usize / 256 * 136;
    let mut xs = Vec::with_capacity(ids.len() * n_embd);
    let mut at = 0usize;
    while at < ids.len() {
        // Batch contiguous token ids (the demo path is one run; a real prompt
        // may have arbitrary ids). Embedding rows are read through the GGUF
        // row reader, one contiguous run at a time.
        let start = at;
        while at + 1 < ids.len() && ids[at + 1] == ids[at].wrapping_add(1) {
            at += 1;
        }
        let run = at - start + 1;
        let raw = g.read_rows(t_embd, ids[start] as u64, run as u64)?;
        if raw.len() < run * emb_row_bytes {
            bail!(
                "token {}: short embedding run {} < {}",
                ids[start],
                raw.len(),
                run * emb_row_bytes
            );
        }
        for t in 0..run {
            let base = t * emb_row_bytes;
            let mut emb = vec![0.0f32; n_embd];
            for s in 0..n_embd / 256 {
                let b = &raw[base + s * 136..base + (s + 1) * 136];
                let d = half_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
                let sh = u16::from_le_bytes([b[2], b[3]]);
                for ib in 0..8 {
                    let sl = b[4 + ib / 2];
                    let ls = (((sl >> (4 * (ib % 2))) & 0xF) as u32)
                        | ((((sh >> (2 * ib)) & 3) as u32) << 4);
                    let dl = d * (ls as f64 - 32.0);
                    for j in 0..16 {
                        let qq = b[8 + ib * 16 + j];
                        emb[s * 256 + ib * 32 + j] =
                            (dl * IQ4NL[(qq & 0xF) as usize] as f64) as f32;
                        emb[s * 256 + ib * 32 + 16 + j] =
                            (dl * IQ4NL[(qq >> 4) as usize] as f64) as f32;
                    }
                }
            }
            xs.extend(rms_norm(&emb, tok_norm, eps));
        }
        at += 1;
    }
    Ok(xs)
}

fn load_x_range(
    g: &Gguf,
    t_embd: &gguf::TensorInfo,
    tok_norm: &[f32],
    token0: usize,
    n: usize,
    n_embd: usize,
    eps: f32,
) -> Result<Vec<f32>> {
    let ids: Vec<u32> = (token0..token0 + n).map(|t| t as u32).collect();
    load_embeddings(g, t_embd, tok_norm, &ids, n_embd, eps)
}

fn read_token_ids(path: &Path, pos: usize, n: usize) -> Result<Vec<u32>> {
    let all = std::fs::read(path).with_context(|| format!("read token ids {}", path.display()))?;
    if all.len() % 4 != 0 {
        bail!("token id file {} is not a multiple of 4 bytes", path.display());
    }
    let total = all.len() / 4;
    if pos + n > total {
        bail!("token id file has {total} ids, need {}..{}", pos, pos + n);
    }
    Ok((0..n)
        .map(|i| u32::from_le_bytes(all[(pos + i) * 4..(pos + i) * 4 + 4].try_into().unwrap()))
        .collect())
}

// ---------------------------------------------------------------- GPU layout

fn buf(gpu: &Gpu, bytes: u64) -> Result<Buf> {
    gpu.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        false,
    )
}

struct MatGpu {
    w: Buf,
    y: Buf,
    dummy: Buf,
    gemm: Pipe,
    n_rows: u32,
    k: u32,
}

impl MatGpu {
    fn new(gpu: &Gpu, mat: &Mat, x: &Buf, m: usize) -> Result<Self> {
        let w = buf(gpu, mat.packed.len() as u64)?;
        gpu.upload(&w, &mat.packed)?;
        let y = buf(gpu, (m * mat.n_rows * 4) as u64)?;
        let dummy = buf(gpu, 16)?;
        let spv = match mat.ty {
            TYPE_Q8 => GEMM_Q8_SPV,
            TYPE_Q6K => GEMM_Q6K_SPV,
            TYPE_F32 => GEMM_F32_SPV,
            _ => unreachable!(),
        };
        let gemm = gpu.pipe(spv, 4, 24)?;
        gpu.bind(&gemm, &[&w, x, &y, &dummy]);
        Ok(Self {
            w,
            y,
            dummy,
            gemm,
            n_rows: mat.n_rows as u32,
            k: mat.k as u32,
        })
    }

    fn dispatch(&self, gpu: &Gpu, cmd: vk::CommandBuffer, m: usize) {
        let push = GemmPush {
            n_rows: self.n_rows,
            n_groups: self.k / 32,
            n_tokens: m as u32,
            x_stride: self.k,
            y_stride: self.n_rows,
            w_base: 0,
        };
        let grid = ((self.n_rows + 127) / 128, ((m as u32) + 63) / 64, 1);
        gpu.dispatch(cmd, &self.gemm, bytemuck::bytes_of(&push), grid);
    }
}

struct Layer {
    q: MatGpu,
    k: MatGpu,
    v: MatGpu,
    r: MatGpu,
    sink: MatGpu,
    dynk: MatGpu,
    dynv: MatGpu,
    gate: MatGpu,
    o: MatGpu,

    dx: Buf,
    dnq: Buf,
    dnk: Buf,
    dnv: Buf,
    dqc: Buf,
    drc: Buf,
    dkc: Buf,
    dvr: Buf,
    dattn: Buf,
    dgated: Buf,
    dpost: Buf,
    dkcache: Buf,
    dvcache: Buf,
    hist_k: Buf,
    hist_v: Buf,
    hist_post: Buf,
    rel_bias: Buf,

    p_norm_q: Pipe,
    p_norm_k: Pipe,
    p_norm_v: Pipe,
    p_head_q: Pipe,
    p_head_r: Pipe,
    p_head_k: Pipe,
    p_head_v: Pipe,
    p_conv_k: Pipe,
    p_conv_v: Pipe,
    p_conv_post: Pipe,
    p_append_k: Pipe,
    p_append_v: Pipe,
    p_attn: Pipe,
    p_sigmul: Pipe,

    m: usize,
    max_keys: usize,
    eps: f32,
    cap_q: f32,
    cap_r: f32,
}

impl Layer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        gpu: &Gpu,
        mats: &Mats,
        q_clip: &[f32],
        r_clip: &[f32],
        k_conv: &[f32],
        v_conv: &[f32],
        post_conv: &[f32],
        rel_bias: &[f32],
        m: usize,
        max_keys: usize,
        eps: f32,
        cap_q: f32,
        cap_r: f32,
    ) -> Result<Self> {
        let ne = mats.q_inp_norm.len();
        let dx = buf(gpu, (m * ne * 4) as u64)?;
        let dnq = buf(gpu, (m * ne * 4) as u64)?;
        let dnk = buf(gpu, (m * ne * 4) as u64)?;
        let dnv = buf(gpu, (m * ne * 4) as u64)?;
        let dqc = buf(gpu, (m * NQ_ROWS * 4) as u64)?;
        let drc = buf(gpu, (m * NREL_ROWS * 4) as u64)?;
        let dkc = buf(gpu, (m * NKV_ROWS * 4) as u64)?;
        let dvr = buf(gpu, (m * NKV_ROWS * 4) as u64)?;
        let dattn = buf(gpu, (m * NQ_ROWS * 4) as u64)?;
        let dgated = buf(gpu, (m * NQ_ROWS * 4) as u64)?;
        let dpost = buf(gpu, (m * ne * 4) as u64)?;
        let dkcache = buf(gpu, (NKV * max_keys * 80) as u64)?;
        let dvcache = buf(gpu, (NKV * max_keys * 80) as u64)?;
        let hist_k = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
        let hist_v = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
        let hist_post = buf(gpu, (3 * ne * 4) as u64)?;

        let k_conv_w = buf(gpu, (k_conv.len() * 4) as u64)?;
        let v_conv_w = buf(gpu, (v_conv.len() * 4) as u64)?;
        let post_conv_w = buf(gpu, (post_conv.len() * 4) as u64)?;
        let q_clip_b = buf(gpu, (q_clip.len() * 4) as u64)?;
        let r_clip_b = buf(gpu, (r_clip.len() * 4) as u64)?;
        let rel_bias_b = buf(gpu, (rel_bias.len() * 4) as u64)?;
        let ones = buf(gpu, (NKV_ROWS * 4) as u64)?;
        gpu.upload(&k_conv_w, &f32_bytes(k_conv))?;
        gpu.upload(&v_conv_w, &f32_bytes(v_conv))?;
        gpu.upload(&post_conv_w, &f32_bytes(post_conv))?;
        gpu.upload(&q_clip_b, &f32_bytes(q_clip))?;
        gpu.upload(&r_clip_b, &f32_bytes(r_clip))?;
        gpu.upload(&rel_bias_b, &f32_bytes(rel_bias))?;
        gpu.upload(&ones, &f32_bytes(&vec![1.0f32; NKV_ROWS]))?;
        gpu.upload(&hist_k, &vec![0u8; 3 * NKV_ROWS * 4])?;
        gpu.upload(&hist_v, &vec![0u8; 3 * NKV_ROWS * 4])?;
        gpu.upload(&hist_post, &vec![0u8; 3 * ne * 4])?;

        let q = MatGpu::new(gpu, &mats.q, &dnq, m)?;
        let k = MatGpu::new(gpu, &mats.k, &dnk, m)?;
        let v = MatGpu::new(gpu, &mats.v, &dnv, m)?;
        let r = MatGpu::new(gpu, &mats.r, &dnq, m)?;
        let sink = MatGpu::new(gpu, &mats.sink, &dnq, m)?;
        let dynk = MatGpu::new(gpu, &mats.dynk, &dnk, m)?;
        let dynv = MatGpu::new(gpu, &mats.dynv, &dnv, m)?;
        let gate = MatGpu::new(gpu, &mats.gate, &dnq, m)?;
        let o = MatGpu::new(gpu, &mats.o, &dgated, m)?;

        let p_norm_q = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm_q, &[&dx, &mats.q_inp_norm_buf, &dnq]);
        let p_norm_k = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm_k, &[&dx, &mats.k_inp_norm_buf, &dnk]);
        let p_norm_v = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm_v, &[&dx, &mats.v_inp_norm_buf, &dnv]);

        let p_head_q = gpu.pipe(HEAD_ROWS_SPV, 3, 20)?;
        gpu.bind(&p_head_q, &[&q.y, &q_clip_b, &dqc]);
        let p_head_r = gpu.pipe(HEAD_ROWS_SPV, 3, 20)?;
        gpu.bind(&p_head_r, &[&r.y, &r_clip_b, &drc]);
        let p_head_k = gpu.pipe(HEAD_ROWS_SPV, 3, 20)?;
        gpu.bind(&p_head_k, &[&dkc, &ones, &dkc]);
        let p_head_v = gpu.pipe(HEAD_ROWS_SPV, 3, 20)?;
        gpu.bind(&p_head_v, &[&dvr, &ones, &dvr]);

        let p_conv_k = gpu.pipe(CONV_ROWS_SPV, 5, 20)?;
        gpu.bind(&p_conv_k, &[&k.y, &k_conv_w, &dynk.y, &hist_k, &dkc]);
        let p_conv_v = gpu.pipe(CONV_ROWS_SPV, 5, 20)?;
        gpu.bind(&p_conv_v, &[&v.y, &v_conv_w, &dynv.y, &hist_v, &dvr]);
        let p_conv_post = gpu.pipe(CONV_ROWS_SPV, 5, 20)?;
        gpu.bind(&p_conv_post, &[&o.y, &post_conv_w, &dynk.y, &hist_post, &dpost]);

        let p_append_k = gpu.pipe(Q4_ROWS_SPV, 2, 16)?;
        gpu.bind(&p_append_k, &[&dkc, &dkcache]);
        let p_append_v = gpu.pipe(Q4_ROWS_SPV, 2, 16)?;
        gpu.bind(&p_append_v, &[&dvr, &dvcache]);

        let p_attn = gpu.pipe(ATTN64_SPV, 7, 60)?;
        gpu.bind(&p_attn, &[&dqc, &dkcache, &dvcache, &drc, &rel_bias_b, &sink.y, &dattn]);

        let p_sigmul = gpu.pipe(SIGMUL_SPV, 3, 4)?;
        gpu.bind(&p_sigmul, &[&dattn, &gate.y, &dgated]);

        Ok(Self {
            q, k, v, r, sink, dynk, dynv, gate, o,
            dx, dnq, dnk, dnv, dqc, drc, dkc, dvr, dattn, dgated, dpost,
            dkcache, dvcache, hist_k, hist_v, hist_post, rel_bias: rel_bias_b,
            p_norm_q, p_norm_k, p_norm_v,
            p_head_q, p_head_r, p_head_k, p_head_v,
            p_conv_k, p_conv_v, p_conv_post,
            p_append_k, p_append_v, p_attn, p_sigmul,
            m, max_keys, eps, cap_q, cap_r,
        })
    }

    // One submit: norms, projections, clips, conv, q4 append.
    fn run_pre(&self, gpu: &Gpu, cmd: vk::CommandBuffer, m: usize, q0: usize, ts: bool) {
        if ts {
            gpu.ts_reset(cmd);
            gpu.ts_write(cmd, 0);
        }
        let rp = RmsPush { n: 2304, eps: self.eps, row0: 0 };
        gpu.dispatch(cmd, &self.p_norm_q, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
        gpu.dispatch(cmd, &self.p_norm_k, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
        gpu.dispatch(cmd, &self.p_norm_v, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
        gpu.barrier(cmd);
        if ts { gpu.ts_write(cmd, 1); }

        self.q.dispatch(gpu, cmd, m);
        self.k.dispatch(gpu, cmd, m);
        self.v.dispatch(gpu, cmd, m);
        self.r.dispatch(gpu, cmd, m);
        self.sink.dispatch(gpu, cmd, m);
        self.dynk.dispatch(gpu, cmd, m);
        self.dynv.dispatch(gpu, cmd, m);
        self.gate.dispatch(gpu, cmd, m);
        gpu.barrier(cmd);
        if ts { gpu.ts_write(cmd, 2); }

        let qp = HeadPush { n_heads: NH as u32, hd: HD as u32, cap: self.cap_q, eps: self.eps, mode: 0 };
        let rp2 = HeadPush { n_heads: NH as u32, hd: NREL as u32, cap: self.cap_r, eps: self.eps, mode: 0 };
        gpu.dispatch(cmd, &self.p_head_q, bytemuck::bytes_of(&qp), (m as u32, NH as u32, 1));
        gpu.dispatch(cmd, &self.p_head_r, bytemuck::bytes_of(&rp2), (m as u32, NH as u32, 1));
        let inv5 = 1.0f32 / 5.0f32.sqrt();
        let cp = ConvPush { n_ch: NKV_ROWS as u32, n_heads: NKV as u32, n_tokens: m as u32, inv_scale: inv5, has_dyn: 1 };
        gpu.dispatch(cmd, &self.p_conv_k, bytemuck::bytes_of(&cp), conv_grid(m * NKV_ROWS));
        gpu.dispatch(cmd, &self.p_conv_v, bytemuck::bytes_of(&cp), conv_grid(m * NKV_ROWS));
        gpu.barrier(cmd);
        if ts { gpu.ts_write(cmd, 3); }

        let kp = HeadPush { n_heads: NKV as u32, hd: HD as u32, cap: self.cap_q, eps: self.eps, mode: 0 };
        let vp = HeadPush { n_heads: NKV as u32, hd: HD as u32, cap: 0.0, eps: self.eps, mode: 1 };
        gpu.dispatch(cmd, &self.p_head_k, bytemuck::bytes_of(&kp), (m as u32, NKV as u32, 1));
        gpu.dispatch(cmd, &self.p_head_v, bytemuck::bytes_of(&vp), (m as u32, NKV as u32, 1));
        gpu.barrier(cmd);
        if ts { gpu.ts_write(cmd, 4); }

        let ap = AppendPush { n_heads: NKV as u32, max_keys: self.max_keys as u32, key0: q0 as u32, n_tokens: m as u32 };
        gpu.dispatch(cmd, &self.p_append_k, bytemuck::bytes_of(&ap), grid64(m * NKV * 4));
        gpu.dispatch(cmd, &self.p_append_v, bytemuck::bytes_of(&ap), grid64(m * NKV * 4));
        gpu.barrier(cmd);
        if ts { gpu.ts_write(cmd, 5); }
    }

    // One submit per query-block range. Chunk 1 at 32K keys is ~3.5 s of
    // attention; one dispatch that long trips the Windows TDR (device lost), so
    // the production shape is <=~1 s per submit. 64 blocks = 4096 queries.
    fn run_attn(
        &self,
        gpu: &Gpu,
        cmd: vk::CommandBuffer,
        m: usize,
        q0: usize,
        n_keys: usize,
        qblk0: usize,
        nblk: usize,
        ts: bool,
        last: bool,
        per_query: bool,
    ) {
        let at = AttnPush {
            n_keys: n_keys as u32,
            max_keys: self.max_keys as u32,
            n_heads: NH as u32,
            n_kv_heads: NKV as u32,
            hd: HD as u32,
            extent: EXTENT,
            window: 0,
            q0: q0 as u32,
            n_q: m as u32,
            scale: 1.0 / (HD as f32).sqrt(),
            tau_alpha: TAU_ALPHA,
            tau_floor: TAU_FLOOR,
            r_stride: if per_query { (NH * NREL) as u32 } else { 0 },
            sink_stride: if per_query { NH as u32 } else { 0 },
            qblk0: qblk0 as u32,
        };
        gpu.dispatch(cmd, &self.p_attn, bytemuck::bytes_of(&at), (NH as u32, nblk as u32, 1));
        gpu.barrier(cmd);
        if ts && last { gpu.ts_write(cmd, 6); }
    }

    // One submit: gate, O projection, post conv, chunk-end history.
    fn run_post(&self, gpu: &Gpu, cmd: vk::CommandBuffer, m: usize, ts: bool) {
        let inv5 = 1.0f32 / 5.0f32.sqrt();
        let sp = StorePush { n: (m * NQ_ROWS) as u32 };
        gpu.dispatch(cmd, &self.p_sigmul, bytemuck::bytes_of(&sp), grid64(m * NQ_ROWS));
        gpu.barrier(cmd);
        if ts { gpu.ts_write(cmd, 7); }

        self.o.dispatch(gpu, cmd, m);
        gpu.barrier(cmd);
        if ts { gpu.ts_write(cmd, 8); }

        let cpp = ConvPush { n_ch: 2304, n_heads: 0, n_tokens: m as u32, inv_scale: inv5, has_dyn: 0 };
        gpu.dispatch(cmd, &self.p_conv_post, bytemuck::bytes_of(&cpp), conv_grid(m * 2304));
        gpu.barrier(cmd);
        if ts { gpu.ts_write(cmd, 9); }

        // Chunk-end history: three most recent raw K/V/O rows.
        if m >= 3 {
            for (src, dst, row_bytes) in [(&self.k.y, &self.hist_k, NKV_ROWS), (&self.v.y, &self.hist_v, NKV_ROWS), (&self.o.y, &self.hist_post, 2304)] {
                for lag in 0..3u64 {
                    gpu.cmd_copy(
                        cmd,
                        src,
                        ((m as u64 - 1 - lag) * row_bytes as u64) * 4,
                        dst,
                        lag * row_bytes as u64 * 4,
                        row_bytes as u64 * 4,
                    );
                }
            }
        }
    }

    // Point append/attention at freshly reloaded KV buffers (device-loss path).
    fn rebind_kv(&self, gpu: &Gpu, kc: &Buf, vc: &Buf) {
        gpu.bind(&self.p_append_k, &[&self.dkc, kc]);
        gpu.bind(&self.p_append_v, &[&self.dvr, vc]);
        gpu.bind(&self.p_attn, &[&self.dqc, kc, vc, &self.drc, &self.rel_bias, &self.sink.y, &self.dattn]);
    }

    fn run_single(&self, gpu: &Gpu, cmd: vk::CommandBuffer, m: usize, q0: usize, n_keys: usize, ts: bool) {
        self.run_pre(gpu, cmd, m, q0, ts);
        let nblk = (m + BQ - 1) / BQ;
        self.run_attn(gpu, cmd, m, q0, n_keys, 0, nblk, ts, true, true);
        self.run_post(gpu, cmd, m, ts);
    }
}

// Split attention into bounded submits so no single queue submission runs
// long enough to trip the Windows TDR. The safe submit length shrinks as the
// prefix grows: at 32K keys 64 query blocks is ~0.9 s, but the same 64 blocks
// at 500K keys is ~14 s. Target ~1.6 TFLOP per submit (<=1.2 s at the measured
// 1.77 TFLOP/s 500K rate); that gives 64 blocks at 32K, 31 at 64K, 4 at 500K.
fn attn_blocks_per_submit(n_keys: usize) -> usize {
    // Keep the measured 32K shape exactly as it was (64 blocks, ~0.9 s).
    if n_keys <= 32_768 {
        return 64;
    }
    let flops_per_block = 64.0 * n_keys as f64 * (4.0 * (NH * HD) as f64);
    let target = 1.6e12f64;
    ((target / flops_per_block.max(1.0)).floor() as usize).clamp(4, 64)
}

fn run_layer_split(layer: &Layer, gpu: &Gpu, m: usize, q0: usize, n_keys: usize, timed: bool) -> Result<f64> {
    let mut total = 0.0f64;
    if timed {
        let (_, ms) = gpu.run_timed(|cmd| layer.run_pre(gpu, cmd, m, q0, true))?;
        total += ms;
    } else {
        gpu.run(|cmd| layer.run_pre(gpu, cmd, m, q0, false))?;
    }
    let nblk = (m + BQ - 1) / BQ;
    let step = attn_blocks_per_submit(n_keys);
    let mut b = 0usize;
    while b < nblk {
        let nb = (nblk - b).min(step);
        let last = b + nb == nblk;
        if timed {
            let (_, ms) = gpu.run_timed(|cmd| layer.run_attn(gpu, cmd, m, q0, n_keys, b, nb, true, last, true))?;
            total += ms;
        } else {
            gpu.run(|cmd| layer.run_attn(gpu, cmd, m, q0, n_keys, b, nb, false, last, true))?;
        }
        b += nb;
    }
    if timed {
        let (_, ms) = gpu.run_timed(|cmd| layer.run_post(gpu, cmd, m, true))?;
        total += ms;
    } else {
        gpu.run(|cmd| layer.run_post(gpu, cmd, m, false))?;
    }
    Ok(total)
}

fn bench_attn(layer: &Layer, gpu: &Gpu, m: usize, q0: usize, nk: usize, per_query: bool) -> Result<f64> {
    let nblk = (m + BQ - 1) / BQ;
    gpu.run(|cmd| layer.run_attn(gpu, cmd, m, q0, nk, 0, nblk, false, true, per_query))?;
    let mut best = f64::MAX;
    for _ in 0..4 {
        let (_, ms) = gpu.run_timed(|cmd| layer.run_attn(gpu, cmd, m, q0, nk, 0, nblk, false, true, per_query))?;
        best = best.min(ms);
    }
    Ok(best)
}

fn conv_grid(total: usize) -> (u32, u32, u32) {
    let wg = ((total + 255) / 256) as u32;
    let x = wg.min(65535).max(1);
    let y = ((wg + 65534) / 65535).max(1);
    (x, y, 1)
}

fn grid64(total: usize) -> (u32, u32, u32) {
    let wg = ((total + 63) / 64) as u32;
    let x = wg.min(65535).max(1);
    let y = ((wg + 65534) / 65535).max(1);
    (x, y, 1)
}

struct Mats {
    q: Mat,
    k: Mat,
    v: Mat,
    r: Mat,
    sink: Mat,
    dynk: Mat,
    dynv: Mat,
    gate: Mat,
    o: Mat,
    q_inp_norm: Vec<f32>,
    k_inp_norm: Vec<f32>,
    v_inp_norm: Vec<f32>,
    q_inp_norm_buf: Buf,
    k_inp_norm_buf: Buf,
    v_inp_norm_buf: Buf,
}

fn print_usage() {
    println!("prefill-chunk: 16K-token chunks through real blk.5 weights");
    println!();
    println!("  prefill-chunk.exe <gguf> [--small]");
    println!("      original demo: validation + chunk 0 + checkpoint + chunk 1");
    println!();
    println!("  prefill-chunk.exe <gguf> --pos N --n-tokens M [options]");
    println!("      one chunk in a checkpoint/resume run (used by scripts/chunked-prefill.ps1)");
    println!("      --pos N          first token position (default 0)");
    println!("      --n-tokens M     tokens in this chunk (<=16384)");
    println!("      --max-keys K     KV capacity (default max(32768, pos+n))");
    println!("      --tokens FILE    binary little-endian u32 token ids");
    println!("      --load DIR       load chunk-*-slot0.bin deltas covering 0..pos");
    println!("      --save DIR       write this chunk's delta + slot copies");
    println!("      --slots S        checkpoint copies (default 4; 24 for the 504 MB test)");
    println!("      --json FILE      write engine metrics JSON");
    println!("      --skip-validation  accepted for scheduler symmetry (chunk mode skips it)");
    println!();
    println!("  chunk-mode checkpoint delta: magic INKPD01, q0, n_tokens, max_keys,");
    println!("  payload K+V for the new keys + K/V/O conv history. Slot 0 is canonical.");
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(());
    }
    let path = args.get(1).cloned().unwrap_or_else(|| {
        r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string()
    });
    let small = args.iter().any(|a| a == "--small");
    let chunk_pos: usize = arg_value(&args, "--pos")
        .map(|s| s.parse().context("--pos"))
        .transpose()?
        .unwrap_or(0);
    let chunk_n: Option<usize> = arg_value(&args, "--n-tokens")
        .map(|s| s.parse().context("--n-tokens"))
        .transpose()?;
    let max_keys_opt: Option<usize> = arg_value(&args, "--max-keys")
        .map(|s| s.parse().context("--max-keys"))
        .transpose()?;
    let tokens_path = arg_value(&args, "--tokens").map(PathBuf::from);
    let load_dir = arg_value(&args, "--load").map(PathBuf::from);
    let save_dir = arg_value(&args, "--save").map(PathBuf::from);
    let json_path = arg_value(&args, "--json").map(PathBuf::from);
    let slots: usize = arg_value(&args, "--slots")
        .map(|s| s.parse().context("--slots"))
        .transpose()?
        .unwrap_or(4);
    let chunk_mode = chunk_pos != 0
        || chunk_n.is_some()
        || load_dir.is_some()
        || save_dir.is_some()
        || tokens_path.is_some()
        || json_path.is_some();
    if chunk_mode {
        let n = chunk_n.unwrap_or(16_384);
        if n == 0 || n > 16_384 {
            bail!("--n-tokens must be 1..16384");
        }
        if slots == 0 || slots > 24 {
            bail!("--slots must be 1..24");
        }
        if load_dir.is_none() && chunk_pos != 0 {
            bail!("--pos {chunk_pos} needs --load (resume from a checkpoint)");
        }
    }

    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    println!("GGUF: {path}");
    let g = Gguf::open(&path).with_context(|| format!("open {path}"))?;
    let n_embd = g.meta_u32("inkling2_loop.embedding_length").unwrap_or(2304) as usize;
    let eps = g
        .meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6);
    let cap_q = g
        .meta_f32("inkling2_loop.attention.qk_clip")
        .unwrap_or(22.627417);
    let cap_r = g
        .meta_f32("inkling2_loop.attention.relative_clip")
        .unwrap_or(8.0);
    if n_embd != 2304 {
        bail!("n_embd {n_embd} unsupported");
    }

    println!("loading blk.5 real weight tensors ...");
    let t0 = Instant::now();
    let q = load_quant_mat(&g, "blk.5.attn_q.weight")?;
    let k = load_quant_mat(&g, "blk.5.attn_k.weight")?;
    let v = load_quant_mat(&g, "blk.5.attn_v.weight")?;
    let r = load_quant_mat(&g, "blk.5.attn_rel.weight")?;
    let gate = load_quant_mat(&g, "blk.5.attn_gate.weight")?;
    let o = load_quant_mat(&g, "blk.5.attn_output.weight")?;
    let sink = load_bf16_as_f32(&g, "blk.5.attn_sink_proj.weight")?;
    let dynk = load_bf16_as_f32(&g, "blk.5.attn_k_conv_proj.weight")?;
    let dynv = load_bf16_as_f32(&g, "blk.5.attn_v_conv_proj.weight")?;
    let q_inp_norm = read_f32(&g, "blk.5.attn_q_inp_norm.weight")?;
    let k_inp_norm = read_f32(&g, "blk.5.attn_k_inp_norm.weight")?;
    let v_inp_norm = read_f32(&g, "blk.5.attn_v_inp_norm.weight")?;
    let q_clip = read_f32(&g, "blk.5.attn_q_clip.weight")?;
    let r_clip = read_f32(&g, "blk.5.attn_rel_clip.weight")?;
    let k_conv = read_f32(&g, "blk.5.attn_k_conv.weight")?;
    let v_conv = read_f32(&g, "blk.5.attn_v_conv.weight")?;
    let post_conv = read_f32(&g, "blk.5.attn_post_conv.weight")?;
    let rel_bias = read_f32(&g, "blk.5.attn_rel_bias.weight")?;
    let tok_norm = read_f32(&g, "token_embd_norm.weight")?;
    let t_embd = g.tensor_required("token_embd.weight")?;
    println!(
        "  q={} k={} v={} r={} gate={} o={} in {:.2} s",
        q.ty, k.ty, v.ty, r.ty, gate.ty, o.ty, t0.elapsed().as_secs_f64()
    );
    if rel_bias.len() != NREL * 1024 || q_clip.len() != NH * HD || r_clip.len() != NH * NREL {
        bail!("tensor shape mismatch");
    }
    if k.n_rows != NKV_ROWS || v.n_rows != NKV_ROWS || q.n_rows != NQ_ROWS || gate.n_rows != NQ_ROWS {
        bail!("projection row mismatch");
    }

    let q_inp_norm_buf = buf(&gpu, (n_embd * 4) as u64)?;
    let k_inp_norm_buf = buf(&gpu, (n_embd * 4) as u64)?;
    let v_inp_norm_buf = buf(&gpu, (n_embd * 4) as u64)?;
    gpu.upload(&q_inp_norm_buf, &f32_bytes(&q_inp_norm))?;
    gpu.upload(&k_inp_norm_buf, &f32_bytes(&k_inp_norm))?;
    gpu.upload(&v_inp_norm_buf, &f32_bytes(&v_inp_norm))?;

    let mats = Mats {
        q, k, v, r, sink, dynk, dynv, gate, o,
        q_inp_norm, k_inp_norm, v_inp_norm,
        q_inp_norm_buf, k_inp_norm_buf, v_inp_norm_buf,
    };

    // ------------------------------------------------------------ single-chunk mode
    // The scheduler invokes this once per 16K chunk. `--load` restores the
    // append-only KV + conv-history deltas from every earlier chunk, `--save`
    // writes this chunk's delta. A device loss costs at most one chunk.
    if chunk_mode {
        let n = chunk_n.unwrap_or(16_384);
        let max_keys = max_keys_opt.unwrap_or_else(|| 32_768usize.max(chunk_pos + n));
        if max_keys < chunk_pos + n {
            bail!("--max-keys {max_keys} < pos+n {}", chunk_pos + n);
        }
        let layer = Layer::new(
            &gpu, &mats, &q_clip, &r_clip, &k_conv, &v_conv, &post_conv, &rel_bias,
            16_384, max_keys, eps, cap_q, cap_r,
        )?;
        println!(
            "chunk mode: pos={chunk_pos} n={n} max_keys={max_keys} slots={slots} load={} save={}",
            load_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "-".into()),
            save_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "-".into()),
        );

        let t_load = Instant::now();
        let mut loaded_keys = 0usize;
        let mut load_ms = 0.0f64;
        let mut hist_k = vec![0u8; 3 * NKV_ROWS * 4];
        let mut hist_v = vec![0u8; 3 * NKV_ROWS * 4];
        let mut hist_post = vec![0u8; 3 * n_embd * 4];
        if let Some(dir) = &load_dir {
            let loaded = load_delta_checkpoints(dir, max_keys, chunk_pos)?;
            if loaded.n_keys != chunk_pos {
                bail!(
                    "checkpoint deltas cover {} keys, but --pos is {chunk_pos}",
                    loaded.n_keys
                );
            }
            if loaded.n_keys == 0 {
                bail!("--load {} contains no chunk deltas", dir.display());
            }
            gpu.upload(&layer.dkcache, &loaded.k)?;
            gpu.upload(&layer.dvcache, &loaded.v)?;
            hist_k = loaded.hist_k;
            hist_v = loaded.hist_v;
            hist_post = loaded.hist_post;
            loaded_keys = loaded.n_keys;
            load_ms = t_load.elapsed().as_secs_f64() * 1e3;
            println!(
                "  loaded {loaded_keys} keys from {} deltas in {:.1} ms",
                loaded.deltas, load_ms
            );
        } else {
            gpu.upload(&layer.dkcache, &vec![0u8; NKV * max_keys * 80])?;
            gpu.upload(&layer.dvcache, &vec![0u8; NKV * max_keys * 80])?;
        }
        gpu.upload(&layer.hist_k, &hist_k)?;
        gpu.upload(&layer.hist_v, &hist_v)?;
        gpu.upload(&layer.hist_post, &hist_post)?;

        let ids: Vec<u32> = if let Some(p) = &tokens_path {
            read_token_ids(p, chunk_pos, n)?
        } else {
            (1000 + chunk_pos..1000 + chunk_pos + n).map(|t| t as u32).collect()
        };
        let t_emb = Instant::now();
        let xs = load_embeddings(&g, t_embd, &tok_norm, &ids, n_embd, eps)?;
        let emb_s = t_emb.elapsed().as_secs_f64();
        gpu.upload(&layer.dx, &f32_bytes(&xs))?;

        let t_chunk = Instant::now();
        let gpu_ms = run_layer_split(&layer, &gpu, n, chunk_pos, chunk_pos + n, true)?;
        let wall_ms = t_chunk.elapsed().as_secs_f64() * 1e3;
        println!(
            "  chunk {chunk_pos}..{}: wall {:.1} ms ({:.0} tok/s), GPU sum {:.1} ms, embeddings {:.2} s",
            chunk_pos + n,
            wall_ms,
            n as f64 / (wall_ms / 1e3),
            gpu_ms,
            emb_s
        );

        let mut ckpt = CheckpointWrite {
            slot_bytes: 0,
            total_bytes: 0,
            write_ms: 0.0,
            files: 0,
        };
        if let Some(dir) = &save_dir {
            ckpt = save_delta_checkpoint(&gpu, &layer, dir, chunk_pos, n, max_keys, slots, n_embd)?;
            println!(
                "  checkpoint: {:.2} MB/slot, {:.2} MB for {slots} slots, {:.1} ms ({:.2} GB/s)",
                ckpt.slot_bytes as f64 / 1e6,
                ckpt.total_bytes as f64 / 1e6,
                ckpt.write_ms,
                ckpt.total_bytes as f64 / 1e9 / (ckpt.write_ms / 1e3).max(1e-9),
            );
        }

        if let Some(p) = &json_path {
            write_chunk_json(
                p,
                &gpu.name,
                &path,
                chunk_pos,
                n,
                max_keys,
                slots,
                loaded_keys,
                load_ms,
                wall_ms,
                gpu_ms,
                emb_s,
                &ckpt,
            )?;
        }
        println!("NOTE: one real global layer (blk.5), attention sublayer only; no 40/50 claim.");
        return Ok(());
    }

    let chunk = 16_384usize;
    let max_keys = 32_768usize;
    let layer = Layer::new(
        &gpu, &mats, &q_clip, &r_clip, &k_conv, &v_conv, &post_conv, &rel_bias,
        chunk, max_keys, eps, cap_q, cap_r,
    )?;
    println!("layer buffers ready");

    // ------------------------------------------------------------ real embeddings
    let load_x = |token0: usize, n: usize| -> Result<Vec<f32>> {
        load_x_range(&g, t_embd, &tok_norm, token0, n, n_embd, eps)
    };

    // ------------------------------------------------------------ validation M=16
    let val_m = 16usize;
    let xs_val = load_x(1000, val_m)?;
    gpu.upload(&layer.dx, &f32_bytes(&xs_val))?;
    gpu.upload(&layer.hist_k, &vec![0u8; 3 * NKV_ROWS * 4])?;
    gpu.upload(&layer.hist_v, &vec![0u8; 3 * NKV_ROWS * 4])?;
    gpu.upload(&layer.hist_post, &vec![0u8; 3 * n_embd * 4])?;
    gpu.run(|cmd| layer.run_single(&gpu, cmd, val_m, 0, val_m, false))?;

    println!("\n== validation: {val_m} real tokens, zero history, GPU batched vs f64 CPU ==");
    let cq = bytes_to_f32(&gpu.download(&layer.q.y, (val_m * NQ_ROWS * 4) as u64)?);
    let ck = bytes_to_f32(&gpu.download(&layer.k.y, (val_m * NKV_ROWS * 4) as u64)?);
    let cv = bytes_to_f32(&gpu.download(&layer.v.y, (val_m * NKV_ROWS * 4) as u64)?);
    let cr = bytes_to_f32(&gpu.download(&layer.r.y, (val_m * NREL_ROWS * 4) as u64)?);
    let csink = bytes_to_f32(&gpu.download(&layer.sink.y, (val_m * NH * 4) as u64)?);
    let cgate = bytes_to_f32(&gpu.download(&layer.gate.y, (val_m * NQ_ROWS * 4) as u64)?);
    let cqc = bytes_to_f32(&gpu.download(&layer.dqc, (val_m * NQ_ROWS * 4) as u64)?);
    let crc = bytes_to_f32(&gpu.download(&layer.drc, (val_m * NREL_ROWS * 4) as u64)?);
    let ckc = bytes_to_f32(&gpu.download(&layer.dkc, (val_m * NKV_ROWS * 4) as u64)?);
    let cvr = bytes_to_f32(&gpu.download(&layer.dvr, (val_m * NKV_ROWS * 4) as u64)?);
    let cdynk = bytes_to_f32(&gpu.download(&layer.dynk.y, (val_m * 4 * NKV * 4) as u64)?);
    let cdynv = bytes_to_f32(&gpu.download(&layer.dynv.y, (val_m * 4 * NKV * 4) as u64)?);
    let cattn = bytes_to_f32(&gpu.download(&layer.dattn, (val_m * NQ_ROWS * 4) as u64)?);
    let cgated = bytes_to_f32(&gpu.download(&layer.dgated, (val_m * NQ_ROWS * 4) as u64)?);
    let co = bytes_to_f32(&gpu.download(&layer.o.y, (val_m * n_embd * 4) as u64)?);
    let cpost = bytes_to_f32(&gpu.download(&layer.dpost, (val_m * n_embd * 4) as u64)?);
    let kv_bytes = (NKV * max_keys * 80) as u64;
    let ckcache = gpu.download(&layer.dkcache, kv_bytes)?;
    let cvcache = gpu.download(&layer.dvcache, kv_bytes)?;

    // CPU reference for the same 16 tokens.
    let t_cpu = Instant::now();
    let mut hist_k = vec![0.0f32; 3 * NKV_ROWS];
    let mut hist_v = vec![0.0f32; 3 * NKV_ROWS];
    let mut hist_post = vec![0.0f32; 3 * n_embd];
    let mut cpu_q = vec![0.0f32; val_m * NQ_ROWS];
    let mut cpu_k = vec![0.0f32; val_m * NKV_ROWS];
    let mut cpu_v = vec![0.0f32; val_m * NKV_ROWS];
    let mut cpu_r = vec![0.0f32; val_m * NREL_ROWS];
    let mut cpu_sink = vec![0.0f32; val_m * NH];
    let mut cpu_gate = vec![0.0f32; val_m * NQ_ROWS];
    let mut cpu_qc = vec![0.0f32; val_m * NQ_ROWS];
    let mut cpu_rc = vec![0.0f32; val_m * NREL_ROWS];
    let mut cpu_kc = vec![0.0f32; val_m * NKV_ROWS];
    let mut cpu_vr = vec![0.0f32; val_m * NKV_ROWS];
    let mut cpu_attn = vec![0.0f32; val_m * NQ_ROWS];
    let mut cpu_gated = vec![0.0f32; val_m * NQ_ROWS];
    let mut cpu_o = vec![0.0f32; val_m * n_embd];
    let mut cpu_post = vec![0.0f32; val_m * n_embd];
    let mut cpu_kcache = vec![0u8; NKV * val_m * 80];
    let mut cpu_vcache = vec![0u8; NKV * val_m * 80];

    for t in 0..val_m {
        let x = &xs_val[t * n_embd..(t + 1) * n_embd];
        let nq = rms_norm(x, &mats.q_inp_norm, eps);
        let nk = rms_norm(x, &mats.k_inp_norm, eps);
        let nv = rms_norm(x, &mats.v_inp_norm, eps);
        let qv: Vec<f32> = (0..NQ_ROWS).map(|row| mats.q.cpu_dot(row, &nq) as f32).collect();
        let kv: Vec<f32> = (0..NKV_ROWS).map(|row| mats.k.cpu_dot(row, &nk) as f32).collect();
        let vv: Vec<f32> = (0..NKV_ROWS).map(|row| mats.v.cpu_dot(row, &nv) as f32).collect();
        let rv: Vec<f32> = (0..NREL_ROWS).map(|row| mats.r.cpu_dot(row, &nq) as f32).collect();
        let sv: Vec<f32> = (0..NH).map(|row| mats.sink.cpu_dot(row, &nq) as f32).collect();
        let gv: Vec<f32> = (0..NQ_ROWS).map(|row| mats.gate.cpu_dot(row, &nq) as f32).collect();
        let dk: Vec<f32> = (0..4 * NKV).map(|row| mats.dynk.cpu_dot(row, &nk) as f32).collect();
        let dv: Vec<f32> = (0..4 * NKV).map(|row| mats.dynv.cpu_dot(row, &nv) as f32).collect();
        let qcv = head_clip(&qv, Some(&q_clip), NH, HD, cap_q);
        let rcv = head_clip(&rv, Some(&r_clip), NH, NREL, cap_r);
        let inv5 = 1.0f32 / 5.0f32.sqrt();
        let kconv = conv_step(&kv, &k_conv, &mut hist_k, NKV_ROWS, NKV, inv5, Some(&dk));
        let vconv = conv_step(&vv, &v_conv, &mut hist_v, NKV_ROWS, NKV, inv5, Some(&dv));
        let kcv = head_clip(&kconv, None, NKV, HD, cap_q);
        let vrv = rms_head(&vconv, NKV, HD, eps);
        let kq = q4_quantize(&kcv);
        let vq = q4_quantize(&vrv);
        for kvh in 0..NKV {
            for blk in 0..4 {
                let src = (kvh * 4 + blk) * 20;
                let dst = ((kvh * val_m + t) * 4 + blk) * 20;
                cpu_kcache[dst..dst + 20].copy_from_slice(&kq[src..src + 20]);
                cpu_vcache[dst..dst + 20].copy_from_slice(&vq[src..src + 20]);
            }
        }
        let tau = tau_of(t);
        let mut attn = vec![0.0f64; NQ_ROWS];
        for h in 0..NH {
            let kvh = h / (NH / NKV);
            let mut scores = Vec::with_capacity(t + 1);
            for s in 0..=t {
                let kvec = decode_key(&cpu_kcache, kvh, val_m, s);
                let mut sc = 0.0f64;
                for c in 0..HD {
                    sc += qcv[h * HD + c] as f64 * kvec[c] as f64;
                }
                sc *= 1.0 / (HD as f64).sqrt();
                let dd = (t - s).min(EXTENT as usize);
                if dd < EXTENT as usize {
                    for j in 0..NREL {
                        sc += rel_bias[j + NREL * dd] as f64 * rcv[h * NREL + j] as f64;
                    }
                }
                scores.push(sc * tau);
            }
            let m = scores.iter().fold(sv[h] as f64, |a, b| a.max(*b));
            let mut den = (sv[h] as f64 - m).exp();
            for s in &scores {
                den += (s - m).exp();
            }
            for (s, sc) in scores.iter().enumerate() {
                let p = (sc - m).exp() / den;
                let vvec = decode_key(&cpu_vcache, kvh, val_m, s);
                for c in 0..HD {
                    attn[h * HD + c] += p * vvec[c] as f64;
                }
            }
        }
        let attn32: Vec<f32> = attn.iter().map(|v| *v as f32).collect();
        let gated: Vec<f32> = attn32.iter().zip(gv.iter()).map(|(&a, &gg)| (a as f64 * sigmoid(gg as f64)) as f32).collect();
        let ov: Vec<f32> = (0..n_embd).map(|row| mats.o.cpu_dot(row, &gated) as f32).collect();
        let post = conv_step(&ov, &post_conv, &mut hist_post, n_embd, 0, inv5, None);

        cpu_q[t * NQ_ROWS..(t + 1) * NQ_ROWS].copy_from_slice(&qv);
        cpu_k[t * NKV_ROWS..(t + 1) * NKV_ROWS].copy_from_slice(&kv);
        cpu_v[t * NKV_ROWS..(t + 1) * NKV_ROWS].copy_from_slice(&vv);
        cpu_r[t * NREL_ROWS..(t + 1) * NREL_ROWS].copy_from_slice(&rv);
        cpu_sink[t * NH..(t + 1) * NH].copy_from_slice(&sv);
        cpu_gate[t * NQ_ROWS..(t + 1) * NQ_ROWS].copy_from_slice(&gv);
        cpu_qc[t * NQ_ROWS..(t + 1) * NQ_ROWS].copy_from_slice(&qcv);
        cpu_rc[t * NREL_ROWS..(t + 1) * NREL_ROWS].copy_from_slice(&rcv);
        cpu_kc[t * NKV_ROWS..(t + 1) * NKV_ROWS].copy_from_slice(&kcv);
        cpu_vr[t * NKV_ROWS..(t + 1) * NKV_ROWS].copy_from_slice(&vrv);
        cpu_attn[t * NQ_ROWS..(t + 1) * NQ_ROWS].copy_from_slice(&attn32);
        cpu_gated[t * NQ_ROWS..(t + 1) * NQ_ROWS].copy_from_slice(&gated);
        cpu_o[t * n_embd..(t + 1) * n_embd].copy_from_slice(&ov);
        cpu_post[t * n_embd..(t + 1) * n_embd].copy_from_slice(&post);
    }
    println!("  CPU reference {:.2} s", t_cpu.elapsed().as_secs_f64());

    let d64 = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<f64>>();
    let mut fail = 0usize;
    let mut stage = |name: &str, got: &[f32], want: &[f32], tol: f64, fail: &mut usize| {
        let (a, rel, cos) = diff(got, &d64(want));
        let tag = if a <= tol && cos > 0.99999 { "PASS" } else { "FAIL" };
        if tag == "FAIL" {
            *fail += 1;
        }
        println!("  {name:<12} n={:<6} max_abs={:.3e} rel={:.3e} cos={:.9}  {tag}", got.len(), a, rel, cos);
    };
    stage("Q raw", &cq, &cpu_q, 2e-4, &mut fail);
    stage("K raw", &ck, &cpu_k, 2e-4, &mut fail);
    stage("V raw", &cv, &cpu_v, 2e-4, &mut fail);
    stage("R raw", &cr, &cpu_r, 2e-4, &mut fail);
    stage("sink", &csink, &cpu_sink, 2e-4, &mut fail);
    stage("gate raw", &cgate, &cpu_gate, 2e-4, &mut fail);
    stage("Q clip", &cqc, &cpu_qc, 2e-4, &mut fail);
    stage("R clip", &crc, &cpu_rc, 2e-4, &mut fail);
    stage("K conv", &ckc, &cpu_kc, 2e-4, &mut fail);
    stage("V rms", &cvr, &cpu_vr, 2e-4, &mut fail);
    stage("attention", &cattn, &cpu_attn, 5e-4, &mut fail);
    stage("gated", &cgated, &cpu_gated, 5e-4, &mut fail);
    stage("O raw", &co, &cpu_o, 2e-4, &mut fail);
    stage("post conv", &cpost, &cpu_post, 2e-4, &mut fail);

    // dyn K/V are checked against the same f64 dots on the normed inputs.
    let mut dynk_cpu = vec![0.0f32; val_m * 4 * NKV];
    let mut dynv_cpu = vec![0.0f32; val_m * 4 * NKV];
    for t in 0..val_m {
        let x = &xs_val[t * n_embd..(t + 1) * n_embd];
        let nk = rms_norm(x, &mats.k_inp_norm, eps);
        let nv = rms_norm(x, &mats.v_inp_norm, eps);
        for row in 0..4 * NKV {
            dynk_cpu[t * 4 * NKV + row] = mats.dynk.cpu_dot(row, &nk) as f32;
            dynv_cpu[t * 4 * NKV + row] = mats.dynv.cpu_dot(row, &nv) as f32;
        }
    }
    stage("dyn K", &cdynk, &dynk_cpu, 5e-4, &mut fail);
    stage("dyn V", &cdynv, &dynv_cpu, 5e-4, &mut fail);

    // q4 cache bytes: GPU quantizer vs CPU q4 of the GPU pre-cache vectors.
    let mut q4_bad_gpu = 0usize;
    let mut q4_bad_cpu = 0usize;
    for kvh in 0..NKV {
        for t in 0..val_m {
            let off = ((kvh * max_keys + t) * 4 * 20) as usize;
            let coff = ((kvh * val_m + t) * 4 * 20) as usize;
            let kq = q4_quantize(&ckc[t * NKV_ROWS + kvh * HD..t * NKV_ROWS + (kvh + 1) * HD]);
            let vq = q4_quantize(&cvr[t * NKV_ROWS + kvh * HD..t * NKV_ROWS + (kvh + 1) * HD]);
            for i in 0..80 {
                if ckcache[off + i] != kq[i] { q4_bad_gpu += 1; }
                if cvcache[off + i] != vq[i] { q4_bad_gpu += 1; }
                if ckcache[off + i] != cpu_kcache[coff + i] { q4_bad_cpu += 1; }
                if cvcache[off + i] != cpu_vcache[coff + i] { q4_bad_cpu += 1; }
            }
        }
    }
    println!("  q4 KV bytes   GPU-vs-CPU-quantizer mismatches={q4_bad_gpu}  GPU-vs-CPU-pipeline={q4_bad_cpu}");
    if q4_bad_gpu != 0 {
        fail += 1;
    }

    if fail > 0 {
        bail!("{fail} validation stage(s) failed");
    }
    if small {
        println!("\n  CPU-ref final out (post conv), compare with layer-seq --layer 5 --n 8 --cpu-only:");
        for t in 0..val_m.min(8) {
            let s: f64 = cpu_post[t * n_embd..(t + 1) * n_embd].iter().map(|v| *v as f64).sum();
            println!("    t={t} out_sum={s:.9e} out[0..4]={:?}", &cpu_post[t * n_embd..t * n_embd + 4]);
        }
        println!("\n--small: validation passed; stopping before the 16K run");
        return Ok(());
    }

    // ------------------------------------------------------------ chunk 0: 16K
    println!("\n== prefill chunk 0: {chunk} tokens through real blk.5 ==");
    let t_load = Instant::now();
    let xs0 = load_x(1000, chunk)?;
    println!("  real token embeddings+tok_norm: {:.2} s (CPU, outside the layer timer)", t_load.elapsed().as_secs_f64());
    gpu.upload(&layer.dx, &f32_bytes(&xs0))?;
    gpu.upload(&layer.hist_k, &vec![0u8; 3 * NKV_ROWS * 4])?;
    gpu.upload(&layer.hist_v, &vec![0u8; 3 * NKV_ROWS * 4])?;
    gpu.upload(&layer.hist_post, &vec![0u8; 3 * n_embd * 4])?;
    run_layer_split(&layer, &gpu, chunk, 0, chunk, false)?;
    gpu.upload(&layer.hist_k, &vec![0u8; 3 * NKV_ROWS * 4])?;
    gpu.upload(&layer.hist_v, &vec![0u8; 3 * NKV_ROWS * 4])?;
    gpu.upload(&layer.hist_post, &vec![0u8; 3 * n_embd * 4])?;
    let gpu_ms = run_layer_split(&layer, &gpu, chunk, 0, chunk, true)?;
    let ticks = gpu.ts_read(10)?;
    println!("  layer wall {:.1} ms  ({:.0} tok/s)", gpu_ms, chunk as f64 / (gpu_ms / 1e3));
    let names = ["start", "norms", "gemms", "q/r clip+k/v conv", "k/v clip", "q4 append", "attention", "gate", "O", "post conv"];
    for i in 0..9 {
        println!("    {:>18} {:8.2} ms", names[i + 1], gpu.ts_ms(ticks[i + 1]) - gpu.ts_ms(ticks[i]));
    }

    // ------------------------------------------------------------ checkpoint
    println!("\n== checkpoint: append-only 16K KV chunk ==");
    let t_chk = Instant::now();
    let kv_bytes = (NKV * max_keys * 80) as u64;
    let kfull = gpu.download(&layer.dkcache, kv_bytes)?;
    let vfull = gpu.download(&layer.dvcache, kv_bytes)?;
    let kcomp = compact_kv(&kfull, chunk, max_keys);
    let vcomp = compact_kv(&vfull, chunk, max_keys);
    let hk = gpu.download(&layer.hist_k, (3 * NKV_ROWS * 4) as u64)?;
    let hv = gpu.download(&layer.hist_v, (3 * NKV_ROWS * 4) as u64)?;
    let hp = gpu.download(&layer.hist_post, (3 * n_embd * 4) as u64)?;
    let payload = checkpoint_payload(&kcomp, &vcomp, &hk, &hv, &hp);
    let dir = std::path::Path::new(r"..\results\raw\prefill-chunk");
    std::fs::create_dir_all(dir)?;
    let t_write = Instant::now();
    for slot in 0..4 {
        let f = File::create(dir.join(format!("kv-chunk0-slot{slot}.bin")))?;
        let mut w = BufWriter::new(f);
        let header = checkpoint_header(slot, chunk, max_keys, &payload);
        w.write_all(&header)?;
        w.write_all(&payload)?;
        w.flush()?;
    }
    let write_s = t_write.elapsed().as_secs_f64();
    let slot_mb = payload.len() as f64 / 1e6;
    println!("  one slot {:.2} MiB ({:.2} MB); 4 shared global slots {:.2} MB written in {:.1} ms ({:.2} GB/s)",
        payload.len() as f64 / (1u64 << 20) as f64, slot_mb, 4.0 * slot_mb,
        write_s * 1e3, 4.0 * slot_mb / 1e3 / write_s);
    println!("  slots 1-3 are byte-identical copies of the blk.5 KV (I/O capacity test; only slot 0 is real)");
    println!("  checkpoint total {:.1} ms (download+compact+write)", t_chk.elapsed().as_secs_f64() * 1e3);

    // Reload all 4 slots into fresh device buffers.
    let t_reload = Instant::now();
    let mut reloaded: Vec<(Buf, Buf)> = Vec::new();
    let mut loaded_payload = Vec::new();
    for slot in 0..4 {
        let mut f = File::open(dir.join(format!("kv-chunk0-slot{slot}.bin")))?;
        let mut all = Vec::new();
        f.read_to_end(&mut all)?;
        if all.len() < 64 || &all[0..8] != b"INKPC01\0" {
            bail!("bad checkpoint header slot {slot}");
        }
        let (n_keys, _mk, payload_len, hash) = parse_checkpoint_header(&all[..64]);
        if n_keys as usize != chunk || all.len() != 64 + payload_len as usize {
            bail!("bad checkpoint size slot {slot}");
        }
        let p = &all[64..];
        if fnv1a(p) != hash {
            bail!("checkpoint hash mismatch slot {slot}");
        }
        let kk = expand_kv(&p[..n_keys as usize * NKV * 80], n_keys as usize, max_keys);
        let vv = expand_kv(&p[n_keys as usize * NKV * 80..2 * n_keys as usize * NKV * 80], n_keys as usize, max_keys);
        let kb = buf(&gpu, kv_bytes)?;
        let vb = buf(&gpu, kv_bytes)?;
        gpu.upload(&kb, &kk)?;
        gpu.upload(&vb, &vv)?;
        if slot == 0 {
            loaded_payload = p.to_vec();
        }
        reloaded.push((kb, vb));
    }
    let reload_s = t_reload.elapsed().as_secs_f64();
    println!("  4 slots reloaded: read+expand+upload {:.1} ms ({:.2} GB/s)",
        reload_s * 1e3, 4.0 * slot_mb / 1e3 / reload_s);
    if loaded_payload != payload {
        bail!("reloaded slot 0 payload differs");
    }
    let back = gpu.download(&reloaded[0].0, kv_bytes)?;
    if compact_kv(&back, chunk, max_keys) != kcomp {
        bail!("reloaded K differs from checkpoint");
    }
    println!("  slot 0 K round-trip byte check PASS");

    // ------------------------------------------------------------ chunk 1: continue
    println!("\n== prefill chunk 1: positions {chunk}..{}, continuing from the checkpoint ==", 2 * chunk);
    let xs1 = load_x(1000 + chunk, chunk)?;
    // Run chunk 1 directly on the reloaded device buffers: this is the
    // device-loss path, not a copy back into the old cache.
    layer.rebind_kv(&gpu, &reloaded[0].0, &reloaded[0].1);
    let hk_hist = &loaded_payload[2 * chunk * NKV * 80..2 * chunk * NKV * 80 + 3 * NKV_ROWS * 4];
    let hv_hist = &loaded_payload[2 * chunk * NKV * 80 + 3 * NKV_ROWS * 4..2 * chunk * NKV * 80 + 6 * NKV_ROWS * 4];
    let hp_hist = &loaded_payload[2 * chunk * NKV * 80 + 6 * NKV_ROWS * 4..];
    gpu.upload(&layer.dx, &f32_bytes(&xs1))?;
    gpu.upload(&layer.hist_k, hk_hist)?;
    gpu.upload(&layer.hist_v, hv_hist)?;
    gpu.upload(&layer.hist_post, hp_hist)?;
    run_layer_split(&layer, &gpu, chunk, chunk, 2 * chunk, false)?;
    gpu.upload(&layer.dx, &f32_bytes(&xs1))?;
    gpu.upload(&layer.hist_k, hk_hist)?;
    gpu.upload(&layer.hist_v, hv_hist)?;
    gpu.upload(&layer.hist_post, hp_hist)?;
    let gpu_ms1 = run_layer_split(&layer, &gpu, chunk, chunk, 2 * chunk, true)?;
    let ticks1 = gpu.ts_read(10)?;
    println!("  chunk 1 wall {:.1} ms ({:.0} tok/s for the second 16K chunk)", gpu_ms1, chunk as f64 / (gpu_ms1 / 1e3));
    for i in 0..9 {
        println!("    {:>18} {:8.2} ms", names[i + 1], gpu.ts_ms(ticks1[i + 1]) - gpu.ts_ms(ticks1[i]));
    }

    // Boundary check: first 8 chunk-1 queries against f64 attention over the
    // reloaded+appended q4 cache bytes.
    println!("\n== chunk-1 boundary: 8 queries vs f64 attention on the real q4 cache ==");
    let q8b = gpu.download_range(&layer.dqc, 0, (8 * NQ_ROWS * 4) as u64)?;
    let r8b = gpu.download_range(&layer.drc, 0, (8 * NREL_ROWS * 4) as u64)?;
    let s8b = gpu.download_range(&layer.sink.y, 0, (8 * NH * 4) as u64)?;
    let a8b = gpu.download_range(&layer.dattn, 0, (8 * NQ_ROWS * 4) as u64)?;
    let q8 = bytes_to_f32(&q8b);
    let r8 = bytes_to_f32(&r8b);
    let s8 = bytes_to_f32(&s8b);
    let a8 = bytes_to_f32(&a8b);
    let ck_all = gpu.download(&reloaded[0].0, kv_bytes)?;
    let cv_all = gpu.download(&reloaded[0].1, kv_bytes)?;
    let t_b = Instant::now();
    let want = cpu_attention_rows(&q8, &r8, &s8, &ck_all, &cv_all, max_keys, chunk, 8, &rel_bias);
    let want64: Vec<f64> = want.iter().map(|v| *v as f64).collect();
    let (ba, brel, bcos) = diff(&a8, &want64);
    println!("  8 queries at pos {chunk}..{}: max_abs={:.3e} rel={:.3e} cos={:.9}  {}  [{:.2} s]",
        chunk + 7, ba, brel, bcos, if ba < 5e-4 && bcos > 0.99999 { "PASS" } else { "FAIL" }, t_b.elapsed().as_secs_f64());
    if ba >= 5e-4 || bcos <= 0.99999 {
        bail!("chunk-1 boundary attention check failed");
    }
    println!("  KV growth: one slot {:.2} MiB at 16K -> {:.2} MiB at 32K (+{:.2} MiB)",
        (NKV * chunk * 160) as f64 / (1u64 << 20) as f64,
        (NKV * 2 * chunk * 160) as f64 / (1u64 << 20) as f64,
        (NKV * chunk * 160) as f64 / (1u64 << 20) as f64);

    // ------------------------------------------------------------ shape diagnostic
    // The 500K measurement timed a 256-query tail block in one dispatch
    // (1.795 TFLOP/s). Repeat that exact shape here at 16K/32K prefixes, with
    // per-query R/sink and with the single-R/sink fast path, to separate the
    // per-query data cost from the short-prefix/block-overhead cost.
    println!("\n== attention shape diagnostic: M=256, 4 blocks, one submit ==");
    for &(label, q0, nk) in &[("16K prefix", chunk - 256, chunk), ("32K prefix", 2 * chunk - 256, 2 * chunk)] {
        for &(mode, per_query) in &[("per-query R/sink", true), ("constant R/sink", false)] {
            let ms = bench_attn(&layer, &gpu, 256, q0, nk, per_query)?;
            let pairs: f64 = (0..256).map(|i| (q0 + i + 1) as f64).sum();
            let tflops = 4.0 * (NH * HD) as f64 * pairs / (ms / 1e3) / 1e12;
            println!("  {label:<12} {mode:<18} {:7.2} ms  {:.3} TFLOP/s", ms, tflops);
        }
    }

    // ------------------------------------------------------------ projections
    println!("\n== projections (one measured blk.5 layer; FFN not included) ==");
    let attn_ms = gpu.ts_ms(ticks[6]) - gpu.ts_ms(ticks[5]);
    let prep_ms = gpu_ms - attn_ms;
    let layer_s = gpu_ms / 1e3;
    println!("  one global layer, 16K prefill   {:8.1} ms   {:8.0} tok/s", gpu_ms, chunk as f64 / layer_s);
    println!("  8 global layers (same shape)    {:8.1} ms   {:8.0} tok/s", 8.0 * gpu_ms, chunk as f64 / (8.0 * layer_s));
    println!("  24 physical layers (same prep)  {:8.1} ms   {:8.0} tok/s", 24.0 * gpu_ms, chunk as f64 / (24.0 * layer_s));
    let pairs = chunk as f64 * (chunk as f64 + 1.0) / 2.0;
    let attn_flops = 4.0 * (NH * HD) as f64 * pairs;
    let attn_tflops = attn_flops / (attn_ms / 1e3) / 1e12;
    println!("  measured attention (16K, KV cache-resident) {:.3} TFLOP/s ({:.3} TFLOP for this layer)", attn_tflops, attn_flops / 1e12);

    // 500K projection must use the 500K-prefix rate, not the cache-resident 16K
    // rate: 500K KV (2.56 GB with 4 shared global slots) does not fit the 96 MiB
    // Infinity Cache. The same kernel measured 1.774-1.770 TFLOP/s at M=256
    // q0=499744 after the shared-R change (run8-shared-r.txt); the pre-change
    // kernel was 1.818-1.823. Use the conservative 1.77.
    const ATTN_500K_TFLOPS: f64 = 1.77;
    let budget_min = 131.0;
    let global_attn_500k = 8.0 * 4.0 * (NH * HD) as f64 * (500_000.0 * 500_001.0 / 2.0)
        / (ATTN_500K_TFLOPS * 1e12) / 60.0;
    let prep_500k = 8.0 * prep_ms / 1000.0 * (500_000.0 / chunk as f64) / 60.0;
    let matmul_500k = 15.3;
    let swa_500k = 2.3;
    let kv_500k = 0.3;
    let full_500k = global_attn_500k + matmul_500k + swa_500k + kv_500k;
    println!("  500K projection at the 500K-prefix rate ({:.2} TFLOP/s): 8 global attention {:.1} min; global-layer QKV/O prep {:.1} min",
        ATTN_500K_TFLOPS, global_attn_500k, prep_500k);
    println!("  vs the 113-114 min attention component: {:+.1} to {:+.1} min; 131-min budget becomes {:.1} min",
        global_attn_500k - 114.0, global_attn_500k - 113.0, 131.0 + (global_attn_500k - 113.5));
    println!("  full component sum: attention {:.1} + matmul {:.1} + SWA {:.1} + KV {:.1} = {:.1} min ({:.2}x the 131-min budget)",
        global_attn_500k, matmul_500k, swa_500k, kv_500k, full_500k, full_500k / budget_min);
    println!("  (global-layer prep is part of the 15.3-min dense+expert matmul line, not added twice)");
    let lower_bound = 8.0 * 4.0 * (NH * HD) as f64 * (500_000.0 * 500_001.0 / 2.0)
        / (attn_tflops * 1e12) / 60.0;
    println!("  cache-resident lower bound at the 16K rate: {:.1} min (NOT valid at 500K; KV exceeds Infinity Cache)", lower_bound);
    println!("  (131 min = 15.0-15.6 matmul + 113-114 global attention + 2.3 SWA + 0.3 KV)");
    let prep_24_at_16k = 48.0 * prep_ms;
    let swa_flops = 40.0 * 4.0 * (NH * HD) as f64 * chunk as f64 * 1024.0;
    let swa_ms = swa_flops / (attn_tflops * 1e12) * 1e3;
    let full16 = prep_24_at_16k + 8.0 * attn_ms + swa_ms;
    println!("  16K full visit order estimate (FFN excluded): 48 x prep {:.1} ms + 8 global {:.1} ms + 40 SWA {:.1} ms = {:.1} s -> {:.0} tok/s",
        prep_24_at_16k, 8.0 * attn_ms, swa_ms, full16 / 1e3, chunk as f64 / (full16 / 1e3));
    println!("\nNOTE: one real global layer (blk.5), attention sublayer only (FFN/MoE stubbed).");
    println!("Real GGUF weights, real token embeddings. No end-to-end or 40/50 claim.");
    Ok(())
}

// ---------------------------------------------------------------- chunk delta checkpoint

struct LoadedDeltas {
    k: Vec<u8>,
    v: Vec<u8>,
    hist_k: Vec<u8>,
    hist_v: Vec<u8>,
    hist_post: Vec<u8>,
    n_keys: usize,
    deltas: usize,
}

struct CheckpointWrite {
    slot_bytes: usize,
    total_bytes: usize,
    write_ms: f64,
    files: usize,
}

fn delta_payload_len(n: usize, n_embd: usize) -> usize {
    2 * NKV * n * 80 + 2 * 3 * NKV_ROWS * 4 + 3 * n_embd * 4
}

fn delta_header(q0: usize, n: usize, max_keys: usize, payload_len: usize, hash: u64) -> [u8; DELTA_HEADER] {
    let mut h = [0u8; DELTA_HEADER];
    h[0..8].copy_from_slice(DELTA_MAGIC);
    h[8..12].copy_from_slice(&(q0 as u32).to_le_bytes());
    h[12..16].copy_from_slice(&(n as u32).to_le_bytes());
    h[16..20].copy_from_slice(&(max_keys as u32).to_le_bytes());
    h[20..24].copy_from_slice(&(NKV as u32).to_le_bytes());
    h[24..32].copy_from_slice(&(payload_len as u64).to_le_bytes());
    h[32..40].copy_from_slice(&hash.to_le_bytes());
    h
}

fn parse_delta_header(h: &[u8]) -> Result<(usize, usize, usize, usize, u64)> {
    if h.len() < DELTA_HEADER || &h[0..8] != DELTA_MAGIC {
        bail!("bad chunk delta header");
    }
    let q0 = u32::from_le_bytes(h[8..12].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(h[12..16].try_into().unwrap()) as usize;
    let max_keys = u32::from_le_bytes(h[16..20].try_into().unwrap()) as usize;
    let payload_len = u64::from_le_bytes(h[24..32].try_into().unwrap()) as usize;
    let hash = u64::from_le_bytes(h[32..40].try_into().unwrap());
    Ok((q0, n, max_keys, payload_len, hash))
}

// Read every `chunk-*-slot0.bin` in `dir`, require them to cover 0..N with no
// gap, and rebuild the full [kv][max_keys][80] K/V caches. Only slot 0 is read;
// the other slots are I/O replicas.
fn load_delta_checkpoints(dir: &Path, max_keys: usize, stop_at: usize) -> Result<LoadedDeltas> {
    let mut files: Vec<(usize, PathBuf)> = Vec::new();
    for e in std::fs::read_dir(dir).with_context(|| format!("read checkpoint dir {}", dir.display()))? {
        let p = e?.path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with("chunk-") && name.ends_with("-slot0.bin") {
            let mut f = File::open(&p)?;
            let mut h = [0u8; DELTA_HEADER];
            f.read_exact(&mut h)?;
            let (q0, _n, _mk, _plen, _hash) = parse_delta_header(&h)?;
            if q0 < stop_at {
                files.push((q0, p));
            }
        }
    }
    files.sort_by_key(|(q0, _)| *q0);
    let mut k = vec![0u8; NKV * max_keys * 80];
    let mut v = vec![0u8; NKV * max_keys * 80];
    let mut hist_k = vec![0u8; 3 * NKV_ROWS * 4];
    let mut hist_v = vec![0u8; 3 * NKV_ROWS * 4];
    let mut hist_post = vec![0u8; 3 * 2304 * 4];
    let mut expect = 0usize;
    let mut deltas = 0usize;
    for (q0, p) in files {
        if q0 != expect {
            bail!(
                "checkpoint gap: {} starts at {q0}, expected {expect}",
                p.display()
            );
        }
        let mut f = File::open(&p)?;
        let mut h = [0u8; DELTA_HEADER];
        f.read_exact(&mut h)?;
        let (hq0, n, hmax, plen, hash) = parse_delta_header(&h)?;
        if hq0 != q0 || n == 0 {
            bail!("bad delta header in {}", p.display());
        }
        if q0 + n > max_keys {
            bail!("delta {} ends at {} > max_keys {max_keys}", q0 + n, p.display());
        }
        if hmax < q0 + n {
            bail!("delta {} header max_keys {hmax} < end {}", p.display(), q0 + n);
        }
        let want = delta_payload_len(n, 2304);
        if plen != want {
            bail!("delta {} payload {plen} != expected {want}", p.display());
        }
        let mut payload = vec![0u8; plen];
        f.read_exact(&mut payload)?;
        if fnv1a(&payload) != hash {
            bail!("delta {} hash mismatch", p.display());
        }
        let kv_bytes = NKV * n * 80;
        for kv in 0..NKV {
            let src = &payload[kv * n * 80..(kv + 1) * n * 80];
            let dst = (kv * max_keys + q0) * 80;
            k[dst..dst + n * 80].copy_from_slice(src);
            let srcv = &payload[kv_bytes + kv * n * 80..kv_bytes + (kv + 1) * n * 80];
            let dstv = (kv * max_keys + q0) * 80;
            v[dstv..dstv + n * 80].copy_from_slice(srcv);
        }
        let off = 2 * kv_bytes;
        hist_k.copy_from_slice(&payload[off..off + 3 * NKV_ROWS * 4]);
        hist_v.copy_from_slice(&payload[off + 3 * NKV_ROWS * 4..off + 6 * NKV_ROWS * 4]);
        hist_post.copy_from_slice(&payload[off + 6 * NKV_ROWS * 4..off + 6 * NKV_ROWS * 4 + 3 * 2304 * 4]);
        expect += n;
        deltas += 1;
    }
    Ok(LoadedDeltas { k, v, hist_k, hist_v, hist_post, n_keys: expect, deltas })
}

fn download_new_kv(gpu: &Gpu, cache: &Buf, q0: usize, n: usize, max_keys: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; NKV * n * 80];
    for kv in 0..NKV {
        let off = ((kv * max_keys + q0) * 80) as u64;
        let b = gpu.download_range(cache, off, (n * 80) as u64)?;
        out[kv * n * 80..(kv + 1) * n * 80].copy_from_slice(&b);
    }
    Ok(out)
}

fn save_delta_checkpoint(
    gpu: &Gpu,
    layer: &Layer,
    dir: &Path,
    q0: usize,
    n: usize,
    max_keys: usize,
    slots: usize,
    n_embd: usize,
) -> Result<CheckpointWrite> {
    std::fs::create_dir_all(dir)?;
    let t0 = Instant::now();
    let knew = download_new_kv(gpu, &layer.dkcache, q0, n, max_keys)?;
    let vnew = download_new_kv(gpu, &layer.dvcache, q0, n, max_keys)?;
    let hk = gpu.download(&layer.hist_k, (3 * NKV_ROWS * 4) as u64)?;
    let hv = gpu.download(&layer.hist_v, (3 * NKV_ROWS * 4) as u64)?;
    let hp = gpu.download(&layer.hist_post, (3 * n_embd * 4) as u64)?;
    let mut payload = Vec::with_capacity(delta_payload_len(n, n_embd));
    payload.extend_from_slice(&knew);
    payload.extend_from_slice(&vnew);
    payload.extend_from_slice(&hk);
    payload.extend_from_slice(&hv);
    payload.extend_from_slice(&hp);
    let header = delta_header(q0, n, max_keys, payload.len(), fnv1a(&payload));
    let slot_bytes = DELTA_HEADER + payload.len();
    for slot in 0..slots {
        let name = format!("chunk-{q0:08}-slot{slot}.bin");
        let path = dir.join(&name);
        let tmp = dir.join(format!("{name}.tmp"));
        {
            let f = File::create(&tmp)?;
            let mut w = BufWriter::new(f);
            w.write_all(&header)?;
            w.write_all(&payload)?;
            w.flush()?;
            if slot == 0 {
                w.into_inner()?.sync_all()?;
            }
        }
        if path.exists() {
            std::fs::remove_file(&path)?;
        }
        std::fs::rename(&tmp, &path)?;
    }
    Ok(CheckpointWrite {
        slot_bytes,
        total_bytes: slot_bytes * slots,
        write_ms: t0.elapsed().as_secs_f64() * 1e3,
        files: slots,
    })
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[allow(clippy::too_many_arguments)]
fn write_chunk_json(
    path: &Path,
    gpu_name: &str,
    gguf: &str,
    pos: usize,
    n: usize,
    max_keys: usize,
    slots: usize,
    loaded_keys: usize,
    load_ms: f64,
    wall_ms: f64,
    gpu_ms: f64,
    emb_s: f64,
    ckpt: &CheckpointWrite,
) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = File::create(path)?;
    writeln!(f, "{{")?;
    writeln!(f, "  \"engine\": \"prefill-chunk\",")?;
    writeln!(f, "  \"ok\": true,")?;
    writeln!(f, "  \"gpu\": \"{}\",", json_escape(gpu_name))?;
    writeln!(f, "  \"gguf\": \"{}\",", json_escape(gguf))?;
    writeln!(f, "  \"pos\": {pos},")?;
    writeln!(f, "  \"n_tokens\": {n},")?;
    writeln!(f, "  \"end_pos\": {},", pos + n)?;
    writeln!(f, "  \"max_keys\": {max_keys},")?;
    writeln!(f, "  \"slots\": {slots},")?;
    writeln!(f, "  \"loaded_keys\": {loaded_keys},")?;
    writeln!(f, "  \"load_ms\": {load_ms:.3},")?;
    writeln!(f, "  \"layer_wall_ms\": {wall_ms:.3},")?;
    writeln!(f, "  \"layer_gpu_ms\": {gpu_ms:.3},")?;
    writeln!(f, "  \"embeddings_s\": {emb_s:.6},")?;
    writeln!(f, "  \"tokens_per_s\": {:.3},", n as f64 / (wall_ms / 1e3).max(1e-9))?;
    writeln!(f, "  \"checkpoint_slot_bytes\": {},", ckpt.slot_bytes)?;
    writeln!(f, "  \"checkpoint_total_bytes\": {},", ckpt.total_bytes)?;
    writeln!(f, "  \"checkpoint_files\": {},", ckpt.files)?;
    writeln!(f, "  \"checkpoint_write_ms\": {:.3}", ckpt.write_ms)?;
    writeln!(f, "}}")?;
    Ok(())
}

// ---------------------------------------------------------------- checkpoint helpers

fn compact_kv(cache: &[u8], n_keys: usize, max_keys: usize) -> Vec<u8> {
    let mut out = vec![0u8; NKV * n_keys * 80];
    for kv in 0..NKV {
        let src = &cache[(kv * max_keys) * 80..(kv * max_keys + n_keys) * 80];
        out[kv * n_keys * 80..(kv + 1) * n_keys * 80].copy_from_slice(src);
    }
    out
}

fn expand_kv(compact: &[u8], n_keys: usize, max_keys: usize) -> Vec<u8> {
    let mut out = vec![0u8; NKV * max_keys * 80];
    for kv in 0..NKV {
        let src = &compact[kv * n_keys * 80..(kv + 1) * n_keys * 80];
        out[(kv * max_keys) * 80..(kv * max_keys + n_keys) * 80].copy_from_slice(src);
    }
    out
}

fn checkpoint_payload(k: &[u8], v: &[u8], hk: &[u8], hv: &[u8], hp: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(k.len() + v.len() + hk.len() + hv.len() + hp.len());
    p.extend_from_slice(k);
    p.extend_from_slice(v);
    p.extend_from_slice(hk);
    p.extend_from_slice(hv);
    p.extend_from_slice(hp);
    p
}

fn checkpoint_header(slot: u32, n_keys: usize, max_keys: usize, payload: &[u8]) -> Vec<u8> {
    let mut h = vec![0u8; 64];
    h[0..8].copy_from_slice(b"INKPC01\0");
    h[8..12].copy_from_slice(&slot.to_le_bytes());
    h[12..16].copy_from_slice(&(n_keys as u32).to_le_bytes());
    h[16..20].copy_from_slice(&(max_keys as u32).to_le_bytes());
    h[20..24].copy_from_slice(&(NKV as u32).to_le_bytes());
    h[24..32].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    h[32..40].copy_from_slice(&fnv1a(payload).to_le_bytes());
    h
}

fn parse_checkpoint_header(h: &[u8]) -> (u32, u32, u64, u64) {
    let n_keys = u32::from_le_bytes(h[12..16].try_into().unwrap());
    let max_keys = u32::from_le_bytes(h[16..20].try_into().unwrap());
    let payload_len = u64::from_le_bytes(h[24..32].try_into().unwrap());
    let hash = u64::from_le_bytes(h[32..40].try_into().unwrap());
    (n_keys, max_keys, payload_len, hash)
}

fn fnv1a(b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &v in b {
        h ^= v as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn diff(got: &[f32], want: &[f64]) -> (f64, f64, f64) {
    let mut max_abs = 0.0f64;
    let mut peak = 0.0f64;
    let mut cos = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in got.iter().zip(want.iter()) {
        let d = (*x as f64 - *y).abs();
        if d > max_abs {
            max_abs = d;
        }
        peak = peak.max(y.abs());
        cos += *x as f64 * *y;
        na += *x as f64 * *x as f64;
        nb += *y * *y;
    }
    (max_abs, max_abs / peak.max(1e-30), cos / (na.sqrt() * nb.sqrt()).max(1e-30))
}

#[allow(clippy::too_many_arguments)]
fn cpu_attention_rows(
    q: &[f32],
    r: &[f32],
    sink: &[f32],
    kcache: &[u8],
    vcache: &[u8],
    max_keys: usize,
    q0: usize,
    nq: usize,
    rel_bias: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; nq * NH * HD];
    for qi in 0..nq {
        let pos = q0 + qi;
        let tau = tau_of(pos);
        for h in 0..NH {
            let kvh = h / (NH / NKV);
            let mut scores = Vec::with_capacity(pos + 1);
            for s in 0..=pos {
                let kvec = decode_key(kcache, kvh, max_keys, s);
                let mut sc = 0.0f64;
                for c in 0..HD {
                    sc += q[(qi * NH + h) * HD + c] as f64 * kvec[c] as f64;
                }
                sc *= 1.0 / (HD as f64).sqrt();
                let dd = (pos - s).min(EXTENT as usize);
                if dd < EXTENT as usize {
                    for j in 0..NREL {
                        sc += rel_bias[j + NREL * dd] as f64 * r[(qi * NH + h) * NREL + j] as f64;
                    }
                }
                scores.push(sc * tau);
            }
            let m = scores.iter().fold(sink[qi * NH + h] as f64, |a, b| a.max(*b));
            let mut den = (sink[qi * NH + h] as f64 - m).exp();
            for s in &scores {
                den += (s - m).exp();
            }
            for (s, sc) in scores.iter().enumerate() {
                let p = (sc - m).exp() / den;
                let vvec = decode_key(vcache, kvh, max_keys, s);
                for c in 0..HD {
                    out[(qi * NH + h) * HD + c] += (p * vvec[c] as f64) as f32;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_header_roundtrip() {
        let h = delta_header(16384, 8480, 500000, 12_345, 0xdead_beef_cafe_1234);
        let (q0, n, max_keys, plen, hash) = parse_delta_header(&h).unwrap();
        assert_eq!((q0, n, max_keys, plen, hash), (16384, 8480, 500000, 12_345, 0xdead_beef_cafe_1234));
    }

    #[test]
    fn delta_sizes_match_the_runner() {
        assert_eq!(delta_payload_len(16384, 2304), 21_023_744);
        assert_eq!(DELTA_HEADER + delta_payload_len(16384, 2304), 21_023_808);
        assert_eq!(delta_payload_len(8480, 2304), 10_906_624);
        assert_eq!(4 * (DELTA_HEADER + delta_payload_len(16384, 2304)), 84_095_232);
        assert_eq!(24 * (DELTA_HEADER + delta_payload_len(16384, 2304)), 504_571_392);
    }

    #[test]
    fn attention_submit_shrinks_with_prefix() {
        assert_eq!(attn_blocks_per_submit(32_768), 64);
        assert_eq!(attn_blocks_per_submit(500_000), 4);
        assert_eq!(attn_blocks_per_submit(16_384), 64);
    }
}
