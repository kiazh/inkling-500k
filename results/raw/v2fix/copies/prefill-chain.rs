// prefill-chain: chunked prefill through a chain of real physical layers.
//
// Attention-sublayer chain (FFN/MoE is the next edge, not included):
//   for each layer in order:
//     depth mix (attn_res_query) -> SWA/global input norms -> Q/K/V/R/sink/gate
//     -> clips -> K/V conv (dynamic on global) -> q4 append -> attn_prefill
//     -> gate sigmoid -> O -> post conv -> residual / block-start reset.
//
// Layers 0-3 are fully wired (SWA, Q6_K/Q5_K/Q8_0, static conv, 2-state depth
// mix). Layers 4-23 add Q4_K/IQ3_XXS, global 3-query depth mix, dynamic conv,
// and the pass-0 block states (x0, l5, l11, l17).
//
// cargo run --release --bin prefill-chain -- [gguf] --layers 4 [--small]
//   --layers 4   : layers 0-3
//   --layers 24  : pass-0 order 0..23
//   --small      : 16-token validation only
//   --chunk N    : chunk size (default 16384)
//   --no-reload  : skip the checkpoint reload/continuation

use anyhow::{bail, Context, Result};
use ash::vk;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;
#[path = "../chat.rs"]
mod chat;
#[path = "iq3_table.rs"]
mod iq3_table;
#[path = "iq2_tables.rs"]
mod iq2_tables;
#[path = "iq1s_table.rs"]
mod iq1s_table;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Buf, Gpu, Pipe};

// ---------------------------------------------------------------- m=1 matmul audit
//
// The bug class: a matmul kernel tiled for the 64-row prefill tile dispatched with
// m=1, so it runs in one workgroup at ~16 GB/s (312-404 us) instead of the
// one-WG-per-row GEMV (140-220 GB/s). Four occurrences were each found by accident
// and cost ~17 ms of a 60 ms token. `MatGpu::dispatch` / `ExpGemm::dispatch` count
// every row-tiled GEMM dispatched with m < 8; serve-500k prints the count after the
// first decode token and alarms once if it is ever non-zero.
//
// INKLING_M1_LOG=1   print one `m1-audit` line per distinct matmul (name, grid, m)
// INKLING_M1_LOG=all print every matmul dispatch
const M1_KIND_GEMV: u8 = 1;
const M1_KIND_GEMM: u8 = 2;

static M1_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static M1_GEMM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static M1_ALARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static M1_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static M1_SEEN: std::sync::Mutex<Vec<(&'static str, u8, u32, u32, u32, u32)>> =
    std::sync::Mutex::new(Vec::new());

fn m1_init() {
    let v = std::env::var("INKLING_M1_LOG").unwrap_or_default();
    let on = if v == "all" { 2 } else if !v.is_empty() && v != "0" { 1 } else { 0 };
    M1_ON.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn m1_note(kind: u8, name: &'static str, grid: (u32, u32, u32), m: u32) {
    if kind == M1_KIND_GEMM && m < 8 {
        M1_GEMM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let on = M1_ON.load(std::sync::atomic::Ordering::Relaxed);
    if on == 0 { return; }
    let key = (name, kind, grid.0, grid.1, grid.2, m);
    if on == 1 {
        let mut seen = M1_SEEN.lock().unwrap();
        if seen.contains(&key) { return; }
        seen.push(key);
    }
    eprintln!("m1-audit {} {:<18} grid ({},{},{}) m {}{}",
        if kind == M1_KIND_GEMM { "gemm" } else { "gemv" },
        name, grid.0, grid.1, grid.2, m,
        if kind == M1_KIND_GEMM && m < 8 { "  <-- ROW-TILED GEMM AT m<8" } else { "" });
}

/// Drain the row-tiled-GEMM counter. Returns the number dispatched since the last call.
fn m1_take_gemm() -> u32 {
    M1_GEMM.swap(0, std::sync::atomic::Ordering::Relaxed)
}

const ATTN64_SPV: &[u8] = include_bytes!("../../shaders/attn_prefill_64.spv");
// v2 global-prefill attention: QPT=4 x 16-lane clusters (BQ=64, same grid),
// BK=64 staging, nibble-space q4 dot, split key segments, cross-lane bias.
// Same 7 bindings, push constant and math contract as attn_prefill_64.
// Measured 45,051.6 vs 59,269.1 ms at 475K (1.316x), cos 1.0000000.
const ATTN2_SPV: &[u8] = include_bytes!("../../shaders/attn_prefill2_q4d1.spv");
// v2 with v1's exact arithmetic (DEQ=0 + serial lane-0 bias): same numbers as
// ATTN64, same BK=64/QPT=2/SPLIT schedule. Selected by INKLING_ATTN_V2=2.
const ATTN2X_SPV: &[u8] = include_bytes!("../../shaders/attn_prefill2_q4d0s.spv");
const ATTN1_SPV: &[u8] = include_bytes!("../../shaders/attn_prefill_1.spv");
const ATTN_WINDOW_SPV: &[u8] = include_bytes!("../../shaders/attn_window.spv");
const WCOPY_SPV: &[u8] = include_bytes!("../../shaders/window_copy.spv");
const WINDOW_CAP: usize = 1088;

// KV Hadamard rotation. DEFAULT OFF after the 2026-11-30 QA gate: it improves
// the storage error (engine probe 5.26% -> 4.23%, p99 18.6 -> 14.5, every head)
// but scored 6/10 vs 9/10 at budget 32 with a fixed seed, so it does not land
// on the main path. --wht enables it for experiments; --no-wht is accepted and
// is now the default. See docs/kv-wht.md.
static WHT_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn wht_on() -> bool { WHT_ON.load(std::sync::atomic::Ordering::Relaxed) }
fn set_wht(on: bool) { WHT_ON.store(on, std::sync::atomic::Ordering::Relaxed); }

// ---- v3 48 B V container (serve only; the q4 path stays the default) ----
// A serve process calls v3_set_serve(true) before Chain::new.  Prefill-chain's
// own binary never sets it, so a v3 build still prefills with q4 V and the K,
// score, softmax and bias arithmetic is untouched.
const V3_APPEND_SPV: &[u8] = include_bytes!("../../shaders/v3_append.spv");
const V3_VSUM_SPV: &[u8] = include_bytes!("../../shaders/attn_vsum_v3.spv");
const V3_VSUM_RED_SPV: &[u8] = include_bytes!("../../shaders/attn_vsum_reduce_v3.spv");
const V3_PLANE_SPV: &[u8] = include_bytes!("../../shaders/v3_plane.spv");
const V3_FUSED_SPV: &[u8] = include_bytes!("../../shaders/attn_fused4_v3.spv");
const V3_FUSED_RED_SPV: &[u8] = include_bytes!("../../shaders/attn_fused_reduce_v3.spv");
const V3_WCOPY_SPV: &[u8] = include_bytes!("../../shaders/window_copy_v3.spv");
const V3_ROW: usize = 48;
const V3_SIDE_U32: usize = 70720; // 8 heads x 8840 u32
const V3_CAPTURE_SPV: &[u8] = include_bytes!("../../shaders/v3_capture.spv");
// 0 = off, 1 = prefill store (q4 attention + f32 V capture), 2 = serve read
static V3_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub fn v3_serve() -> bool { V3_MODE.load(std::sync::atomic::Ordering::Relaxed) == 2 }
pub fn v3_store() -> bool { V3_MODE.load(std::sync::atomic::Ordering::Relaxed) == 1 }
pub fn v3_set_serve(on: bool) { V3_MODE.store(if on { 2 } else { 0 }, std::sync::atomic::Ordering::Relaxed); }
pub fn v3_set_store(on: bool) { V3_MODE.store(if on { 1 } else { 0 }, std::sync::atomic::Ordering::Relaxed); }
fn v3_keycap(keys: usize) -> usize { keys / 16 + 64 }
fn v3_noff(keys: usize) -> usize { (keys + 2047) / 2048 + 2 }
/// side + key list + chunk offsets + sparse plane codes, one buffer per layer.
fn v3_blob_bytes(keys: usize) -> usize {
    (V3_SIDE_U32 + 8 * v3_keycap(keys) + 8 * v3_noff(keys) + 64 * v3_keycap(keys)) * 4
}


const GEMM_Q8_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q8.spv");
const GEMM_Q6K_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q6k.spv");
const GEMM_Q5K_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q5k.spv");
const GEMM_Q4K_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q4k.spv");
const GEMM_IQ3_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_iq3xxs.spv");
const GEMM_F32_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_f32.spv");
const GEMM_F16_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_f16.spv");
const GEMM_IQ1S_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_iq1s.spv");
const GEMM_Q2_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q2_0.spv");
const GEMM_IQ2XXS_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_iq2xxs.spv");
const GEMM_IQ2XS_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_iq2xs.spv");
const GEMM_IQ2S_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_iq2s.spv");
const GEMM_NVFP4_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_nvfp4.spv");
const ROUTER_ROWS_SPV: &[u8] = include_bytes!("../../shaders/router_top8_rows.spv");
const GATHER_SPV: &[u8] = include_bytes!("../../shaders/gather_rows.spv");
const SCATTER_SPV: &[u8] = include_bytes!("../../shaders/scatter_add_rows.spv");
const SITU_ROWS_SPV: &[u8] = include_bytes!("../../shaders/situ_rows.spv");
const FILL_ZERO_SPV: &[u8] = include_bytes!("../../shaders/fill_zero.spv");
const RMS_W_SPV: &[u8] = include_bytes!("../../shaders/rms_rows_w.spv");
const HEAD_ROWS_SPV: &[u8] = include_bytes!("../../shaders/head_norm_rows.spv");
const HEAD_ROT_SPV: &[u8] = include_bytes!("../../shaders/head_norm_rot.spv");
const CONV_ROWS_SPV: &[u8] = include_bytes!("../../shaders/conv_rows.spv");
const Q4_ROWS_SPV: &[u8] = include_bytes!("../../shaders/q4_append_rows.spv");
const SIGMUL_SPV: &[u8] = include_bytes!("../../shaders/sigmoid_mul.spv");
const SIGMUL_WHT_SPV: &[u8] = include_bytes!("../../shaders/sigmul_wht.spv");
const MIX_ROWS_SPV: &[u8] = include_bytes!("../../shaders/depth_mix_rows.spv");
const ADD_SPV: &[u8] = include_bytes!("../../shaders/add.spv");
const PAIR_INV_SPV: &[u8] = include_bytes!("../../shaders/pair_inv_rows.spv");
const ADD_ROWS_SPV: &[u8] = include_bytes!("../../shaders/add_rows.spv");
const CONTROL_INV_SPV: &[u8] = include_bytes!("../../shaders/control_apply_inv.spv");
const HEAD_IQ4_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv_warp.spv");
const SOFTCAP_SPV: &[u8] = include_bytes!("../../shaders/softcap.spv");
const ARGMAX_SPV: &[u8] = include_bytes!("../../shaders/argmax.spv");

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
const SWA: u32 = 1024;

const TYPE_F32: u32 = 0;
const TYPE_F16: u32 = 1;
const TYPE_Q8: u32 = 8;
const TYPE_Q4K: u32 = 12;
const TYPE_Q5K: u32 = 13;
const TYPE_Q6K: u32 = 14;
const TYPE_IQ3: u32 = 18;
const TYPE_IQ1S: u32 = 19;
const TYPE_IQ2XXS: u32 = 16;
const TYPE_IQ2XS: u32 = 17;
const TYPE_IQ2S: u32 = 22;
const TYPE_NVFP4: u32 = 40;
const TYPE_Q2: u32 = 42;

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

// head_norm_rot.comp: the same norm/clip push plus the Hadamard switch.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HeadRotPush {
    n_heads: u32,
    hd: u32,
    cap: f32,
    eps: f32,
    mode: u32,
    rot: u32,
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
    tok0: u32,
    ring: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StorePush {
    n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PairInvPush {
    n: u32,
    n_tokens: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CtrlApplyPush {
    n: u32,
    n_tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HeadPush2 {
    n_rows: u32,
    n_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SoftPush {
    n: u32,
    cap: f32,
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RouterPush {
    n_expert: u32,
    n_used: u32,
    w_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct IndexPush {
    n: u32,
    count: u32,
    base: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SituPush {
    n_ff: u32,
    n_total: u32,
    n_experts: u32,
    beta: f32,
    lb: f32,
    e: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WindowPush {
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
    cache_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WCopyPush {
    n_q: u32,
    n_kv_heads: u32,
    window_cap: u32,
    max_keys: u32,
    q0: u32,
    ring: u32,
    b0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MixPush {
    n: u32,
    n_states: u32,
    n_queries: u32,
    n_tokens: u32,
    eps: f32,
    scale: f32,
}

// ---------------------------------------------------------------- scalar helpers

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 { sign << 31 } else {
            let mut m = man;
            let mut e: i32 = -14;
            while m & 0x400 == 0 { m <<= 1; e -= 1; }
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
    if exp == 0xFF { return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 }; }
    let e = exp - 127 + 15;
    if e >= 31 { return sign | 0x7C00; }
    if e <= 0 {
        if e < -10 { return sign; }
        let m = (man | 0x80_0000) >> (1 - e);
        let mut h = (m >> 13) as u16;
        let rem = m & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h += 1; }
        return sign | h;
    }
    let mut h = ((e as u32) << 10) as u16 | (man >> 13) as u16;
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h += 1; }
    sign | h
}

fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }

fn ue4m3(b: u8) -> f64 {
    if b == 0 || b == 0x7F { return 0.0; }
    let e = ((b >> 3) & 0xF) as i32;
    let man = (b & 0x7) as f64;
    let raw = if e == 0 { man * (2.0f64).powi(-9) } else { (1.0 + man / 8.0) * (2.0f64).powi(e - 7) };
    raw * 0.5
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len());
    let mut s = 0.0f64;
    for &v in x { s += (v as f64) * (v as f64); }
    let inv = 1.0 / ((s / x.len() as f64) + eps as f64).sqrt();
    x.iter().zip(w).map(|(&v, &wv)| (v as f64 * inv * wv as f64) as f32).collect()
}

fn head_clip(x: &[f32], scale: Option<&[f32]>, n_heads: usize, hd: usize, cap: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for h in 0..n_heads {
        let base = h * hd;
        let mut s = 0.0f64;
        let mut v = vec![0.0f64; hd];
        for c in 0..hd {
            let mut t = x[base + c] as f64;
            if let Some(sc) = scale { t *= sc[base + c] as f64; }
            v[c] = t;
            s += t * t;
        }
        let norm = s.sqrt();
        let f = (1.0f64).min(cap as f64 / norm.max(cap as f64));
        for c in 0..hd { out[base + c] = (v[c] * f) as f32; }
    }
    out
}

fn rms_head(x: &[f32], n_heads: usize, hd: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for h in 0..n_heads {
        let base = h * hd;
        let mut s = 0.0f64;
        for c in 0..hd { s += (x[base + c] as f64) * (x[base + c] as f64); }
        let inv = 1.0 / ((s / hd as f64) + eps as f64).sqrt();
        for c in 0..hd { out[base + c] = (x[base + c] as f64 * inv) as f32; }
    }
    out
}

fn conv_step(
    x: &[f32], w: &[f32], hist: &mut [f32], n_ch: usize, n_heads: usize,
    inv_scale: f32, dyn_taps: Option<&[f32]>,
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
            // model layout [lag][head]: dynamic = reshape(4, n_heads, tokens)
            s += (dt[head * 4 + 0] as f64) * cur;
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
            if amax < v.abs() { amax = v.abs(); mx = v; }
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

fn tau_of(pos: usize, alpha: f32) -> f64 {
    if alpha == 0.0 { 1.0 } else { 1.0 + alpha as f64 * (((pos + 1) as f64 / TAU_FLOOR as f64).max(1.0)).ln() }
}

fn depth_mix2_cpu(s0: &[f32], s1: &[f32], q: &[f32], eps: f32) -> Vec<f32> {
    let n = s0.len();
    let mut r0 = 0.0f64; let mut r1 = 0.0f64; let mut d0 = 0.0f64; let mut d1 = 0.0f64;
    for i in 0..n {
        r0 += (s0[i] as f64) * (s0[i] as f64);
        r1 += (s1[i] as f64) * (s1[i] as f64);
        d0 += (s0[i] as f64) * (q[i] as f64);
        d1 += (s1[i] as f64) * (q[i] as f64);
    }
    let inv0 = 1.0 / ((r0 / n as f64) + eps as f64).sqrt();
    let inv1 = 1.0 / ((r1 / n as f64) + eps as f64).sqrt();
    let sc0 = d0 * inv0 / (n as f64).sqrt();
    let sc1 = d1 * inv1 / (n as f64).sqrt();
    let m = sc0.max(sc1);
    let e0 = (sc0 - m).exp();
    let e1 = (sc1 - m).exp();
    let p0 = e0 / (e0 + e1);
    let p1 = e1 / (e0 + e1);
    (0..n).map(|i| (s0[i] as f64 * inv0 * p0 + s1[i] as f64 * inv1 * p1) as f32).collect()
}

fn depth_mix_cpu(states: &[Vec<f32>], q: &[f32], eps: f32) -> Vec<f32> {
    let n = states[0].len();
    let mut inv = Vec::new();
    for s in states {
        let n2: f64 = s.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        inv.push(1.0 / ((n2 / n as f64) + eps as f64).sqrt());
    }
    let mut sc = Vec::new();
    for (k, s) in states.iter().enumerate() {
        let d: f64 = s.iter().zip(q).map(|(&a, &b)| a as f64 * b as f64).sum();
        sc.push(d * inv[k] / (n as f64).sqrt());
    }
    let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let den: f64 = sc.iter().map(|s| (s - m).exp()).sum();
    let p: Vec<f64> = sc.iter().map(|s| (s - m).exp() / den).collect();
    (0..n).map(|i| (0..states.len()).map(|k| p[k] * states[k][i] as f64 * inv[k]).sum::<f64>() as f32).collect()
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

fn repack_iq2(raw: &[u8], bb: usize, bu: usize) -> Vec<u8> {
    let blocks = raw.len() / bb;
    let mut out = vec![0u8; blocks * bu * 4];
    for b in 0..blocks {
        let s = &raw[b * bb..(b + 1) * bb];
        let d = &mut out[b * bu * 4..(b + 1) * bu * 4];
        d[..2].copy_from_slice(&s[..2]);
        d[4..4 + bb - 2].copy_from_slice(&s[2..]);
    }
    out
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

fn repack_q2(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 18;
    let mut out = vec![0u8; blocks * 20];
    for b in 0..blocks {
        let s = &raw[b * 18..(b + 1) * 18];
        let d = &mut out[b * 20..(b + 1) * 20];
        d[0..2].copy_from_slice(&s[0..2]);
        d[4..20].copy_from_slice(&s[2..18]);
    }
    out
}

fn repack_iq3(raw: &[u8]) -> Vec<u8> {
    let blocks = raw.len() / 98;
    let mut out = vec![0u8; blocks * 100];
    for b in 0..blocks {
        let s = &raw[b * 98..(b + 1) * 98];
        let d = &mut out[b * 100..(b + 1) * 100];
        d[0..2].copy_from_slice(&s[0..2]);
        d[4..68].copy_from_slice(&s[2..66]);
        d[68..100].copy_from_slice(&s[66..98]);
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
        self.cpu_dot_at(0, row, x)
    }

    fn cpu_dot_at(&self, base_byte: usize, row: usize, x: &[f32]) -> f64 {
        let raw = &self.raw[base_byte + row * self.raw_row_bytes..base_byte + (row + 1) * self.raw_row_bytes];
        match self.ty {
            TYPE_Q8 => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 32 {
                    let blk = &raw[b * 34..(b + 1) * 34];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    for j in 0..32 { acc += d * (blk[2 + j] as i8 as f64) * x[b * 32 + j] as f64; }
                }
                acc
            }
            TYPE_Q6K => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 256 {
                    let blk = &raw[b * 210..(b + 1) * 210];
                    let ql = &blk[0..128]; let qh = &blk[128..192]; let sc = &blk[192..208];
                    let d = half_to_f32(u16::from_le_bytes([blk[208], blk[209]])) as f64;
                    for n in 0..2 { for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[n*64+l] & 0xF) | ((qh[n*32+l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[n*64+l+32] & 0xF) | (((qh[n*32+l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[n*64+l] >> 4) | (((qh[n*32+l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[n*64+l+32] >> 4) | (((qh[n*32+l] >> 6) & 3) << 4)) as i32 - 32;
                        let xo = b*256 + n*128 + l;
                        acc += d * (sc[n*8+is] as i8 as f64) * q1 as f64 * x[xo] as f64;
                        acc += d * (sc[n*8+is+2] as i8 as f64) * q2 as f64 * x[xo+32] as f64;
                        acc += d * (sc[n*8+is+4] as i8 as f64) * q3 as f64 * x[xo+64] as f64;
                        acc += d * (sc[n*8+is+6] as i8 as f64) * q4 as f64 * x[xo+96] as f64;
                    }}
                }
                acc
            }
            TYPE_Q4K | TYPE_Q5K => {
                let (bb, is5) = if self.ty == TYPE_Q5K { (176usize, true) } else { (144usize, false) };
                let mut acc = 0.0f64;
                for b in 0..self.k / 256 {
                    let blk = &raw[b * bb..(b + 1) * bb];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    let dmin = half_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
                    let sc = &blk[4..16];
                    let (qh, ql) = if is5 { (&blk[16..48], &blk[48..176]) } else { (&blk[16..16], &blk[16..144]) };
                    let smin = |j: usize| -> (u32, u32) {
                        if j < 4 { ((sc[j] & 63) as u32, (sc[j+4] & 63) as u32) }
                        else {
                            (((sc[j+4] & 0xF) as u32) | (((sc[j-4] >> 6) as u32) << 4),
                             ((sc[j+4] >> 4) as u32) | (((sc[j] >> 6) as u32) << 4))
                        }
                    };
                    for j in 0..4usize {
                        for hh in 0..2usize {
                            let (s, m) = smin(2*j + hh);
                            let dl = d * s as f64;
                            let ml = dmin * m as f64;
                            for l in 0..32usize {
                                let qbyte = ql[j*32+l];
                                let mut q = if hh == 0 { qbyte & 0xF } else { qbyte >> 4 } as u32;
                                if is5 && (qh[l] & (1u8 << (2*j+hh))) != 0 { q += 16; }
                                acc += (dl * q as f64 - ml) * x[b*256 + j*64 + hh*32 + l] as f64;
                            }
                        }
                    }
                }
                acc
            }
            TYPE_IQ3 => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 256 {
                    let blk = &raw[b * 98..(b + 1) * 98];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    let qs = &blk[2..66]; let ss = &blk[66..98];
                    for ib in 0..8 {
                        let aux = u32::from_le_bytes([ss[4*ib], ss[4*ib+1], ss[4*ib+2], ss[4*ib+3]]);
                        let db = d * (0.5 + (aux >> 28) as f64) * 0.5;
                        for l in 0..4 {
                            let signs = iq2_tables::KSIGNS_IQ2XS[((aux >> (7*l)) & 127) as usize];
                            let g0 = iq3_table::IQ3XXS_GRID[qs[ib*8+2*l] as usize];
                            let g1 = iq3_table::IQ3XXS_GRID[qs[ib*8+2*l+1] as usize];
                            for j in 0..4 {
                                let v0 = ((g0 >> (8*j)) & 0xFF) as f64;
                                let v1 = ((g1 >> (8*j)) & 0xFF) as f64;
                                let s0 = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                                let s1 = if signs & (1 << (j+4)) != 0 { -1.0 } else { 1.0 };
                                acc += db * v0 * s0 * x[b*256 + ib*32 + l*8 + j] as f64;
                                acc += db * v1 * s1 * x[b*256 + ib*32 + l*8 + 4 + j] as f64;
                            }
                        }
                    }
                }
                acc
            }
            TYPE_IQ1S => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 256 {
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
                            let g = iq1s_table::IQ1S_GRID[idx];
                            for j in 0..8 {
                                let v = ((g >> (8 * j)) & 0xFF) as u8 as i8;
                                s += (v as f64 + delta) * x[b * 256 + ib * 32 + l * 8 + j] as f64;
                            }
                        }
                        acc += dl * s;
                    }
                }
                acc
            }
            TYPE_IQ2XXS => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 256 {
                    let blk = &raw[b * 66..(b + 1) * 66];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    for ib in 0..8 {
                        let q0 = u32::from_le_bytes([blk[2+8*ib],blk[3+8*ib],blk[4+8*ib],blk[5+8*ib]]);
                        let q1 = u32::from_le_bytes([blk[6+8*ib],blk[7+8*ib],blk[8+8*ib],blk[9+8*ib]]);
                        let db = d * (0.5 + (q1 >> 28) as f64) * 0.25;
                        let mut a = 0.0f64;
                        for l in 0..4 {
                            let idx = ((q0 >> (8*l)) & 0xFF) as usize;
                            let signs = iq2_tables::KSIGNS_IQ2XS[((q1 >> (7*l)) & 127) as usize];
                            let gv = iq2_tables::IQ2XXS_GRID[idx];
                            for j in 0..8 {
                                let g = ((gv >> (8*j)) & 0xFF) as f64;
                                let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                                a += g * s * x[b*256 + ib*32 + l*8 + j] as f64;
                            }
                        }
                        acc += db * a;
                    }
                }
                acc
            }
            TYPE_IQ2XS => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 256 {
                    let blk = &raw[b * 74..(b + 1) * 74];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    for ib in 0..8 {
                        let sc = blk[66 + ib];
                        let db0 = d * (0.5 + (sc & 0xF) as f64) * 0.25;
                        let db1 = d * (0.5 + (sc >> 4) as f64) * 0.25;
                        let mut a0 = 0.0f64; let mut a1 = 0.0f64;
                        for l in 0..4 {
                            let off = 2 + 8*ib + 2*l;
                            let q = u16::from_le_bytes([blk[off], blk[off+1]]);
                            let idx = (q & 511) as usize;
                            let signs = iq2_tables::KSIGNS_IQ2XS[(q >> 9) as usize];
                            let gv = iq2_tables::IQ2XS_GRID[idx];
                            let mut v = 0.0f64;
                            for j in 0..8 {
                                let g = ((gv >> (8*j)) & 0xFF) as f64;
                                let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                                v += g * s * x[b*256 + ib*32 + l*8 + j] as f64;
                            }
                            if l < 2 { a0 += v; } else { a1 += v; }
                        }
                        acc += db0*a0 + db1*a1;
                    }
                }
                acc
            }
            TYPE_IQ2S => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 256 {
                    let blk = &raw[b * 82..(b + 1) * 82];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    for ib in 0..8 {
                        let sc = blk[74 + ib];
                        let db0 = d * (0.5 + (sc & 0xF) as f64) * 0.25;
                        let db1 = d * (0.5 + (sc >> 4) as f64) * 0.25;
                        let qh = blk[66 + ib] as u32;
                        let mut a0 = 0.0f64; let mut a1 = 0.0f64;
                        for l in 0..4 {
                            let idx = (blk[2 + 4*ib + l] as u32 | ((qh << (8 - 2*l)) & 0x300)) as usize;
                            let signs = blk[34 + 4*ib + l];
                            let gv = iq2_tables::IQ2S_GRID[idx];
                            let mut v = 0.0f64;
                            for j in 0..8 {
                                let g = ((gv >> (8*j)) & 0xFF) as f64;
                                let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                                v += g * s * x[b*256 + ib*32 + l*8 + j] as f64;
                            }
                            if l < 2 { a0 += v; } else { a1 += v; }
                        }
                        acc += db0*a0 + db1*a1;
                    }
                }
                acc
            }
            TYPE_NVFP4 => {
                const KV: [i8; 16] = [0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12];
                let mut acc = 0.0f64;
                for b in 0..self.k / 64 {
                    let blk = &raw[b * 36..(b + 1) * 36];
                    for s in 0..4 {
                        let ds = ue4m3(blk[s]);
                        for j in 0..8 {
                            let q = blk[4 + s*8 + j];
                            acc += ds * KV[(q & 0xF) as usize] as f64 * x[b*64 + s*16 + j] as f64;
                            acc += ds * KV[(q >> 4) as usize] as f64 * x[b*64 + s*16 + 8 + j] as f64;
                        }
                    }
                }
                acc
            }
            TYPE_Q2 => {
                let mut acc = 0.0f64;
                for b in 0..self.k / 64 {
                    let blk = &raw[b * 18..(b + 1) * 18];
                    let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
                    for j in 0..64 {
                        let q = (blk[2 + j / 4] >> (2 * (j % 4))) & 3;
                        acc += (q as i32 - 1) as f64 * d * x[b * 64 + j] as f64;
                    }
                }
                acc
            }
            TYPE_F32 => {
                let mut acc = 0.0f64;
                for j in 0..self.k {
                    acc += f32::from_le_bytes(raw[4*j..4*j+4].try_into().unwrap()) as f64 * x[j] as f64;
                }
                acc
            }
            TYPE_F16 => {
                let mut acc = 0.0f64;
                for j in 0..self.k {
                    let h = u16::from_le_bytes([raw[2*j], raw[2*j+1]]);
                    acc += half_to_f32(h) as f64 * x[j] as f64;
                }
                acc
            }
            _ => unreachable!(),
        }
    }
}

fn read_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor_required(name)?;
    if t.ggml_type != 0 { bail!("{name}: expected F32, got type {}", t.ggml_type); }
    Ok(bytes_to_f32(&g.read_tensor(t)?))
}

fn repack_bytes(raw: &[u8], ty: u32) -> Vec<u8> {
    match ty {
        19 => repack_iq1s(raw),
        16 => repack_iq2(raw, 66, 17),
        17 => repack_iq2(raw, 74, 19),
        22 => repack_iq2(raw, 82, 21),
        42 => repack_q2(raw),
        _ => raw.to_vec(),
    }
}

fn upload_expert_sliced(gpu: &Gpu, g: &Gguf, name: &str, dst: &Buf, ty: u32, k: usize, n_rows: usize, keep: bool) -> Result<Option<Vec<u8>>> {
    let (ab, bb, pb) = match ty {
        19 => (256usize, 50usize, 52usize),
        16 => (256, 66, 68),
        17 => (256, 74, 76),
        22 => (256, 82, 84),
        42 => (64, 18, 20),
        40 => (64, 36, 36),
        _ => anyhow::bail!("expert type {ty}"),
    };
    let t = g.tensor(name).ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
    let raw_row = k / ab * bb;
    let pk_row = k / ab * pb;
    let mut raw_acc = if keep { Some(Vec::with_capacity(n_rows * raw_row)) } else { None };
    let per = (8usize << 20) / raw_row.max(1);
    let per = per.max(1);
    let mut r0 = 0usize;
    while r0 < n_rows {
        let nr = per.min(n_rows - r0);
        let raw = g.read_rows(t, r0 as u64, nr as u64).with_context(|| format!("{name} slice r0={r0} nr={nr} n_rows={n_rows}"))?;
        let packed: Vec<u8> = match ty {
            19 => repack_iq1s(&raw),
            16 => repack_iq2(&raw, 66, 17),
            17 => repack_iq2(&raw, 74, 19),
            22 => repack_iq2(&raw, 82, 21),
            42 => repack_q2(&raw),
            _ => raw.clone(),
        };
        gpu.upload_range(dst, (r0 * pk_row) as u64, &packed)?;
        if let Some(acc) = &mut raw_acc { acc.extend_from_slice(&raw); }
        r0 += nr;
    }
    Ok(raw_acc)
}

fn load_quant_mat(g: &Gguf, name: &str) -> Result<Mat> {
    let t = g.tensor_required(name)?;
    let ty = t.ggml_type;
    let k = t.ne(0) as usize;
    let n_rows = t.ne(1) as usize;
    let raw = g.read_tensor(t)?;
    let (raw_row_bytes, packed) = match ty {
        TYPE_Q8 => (k / 32 * 34, repack_q8_0(&raw)),
        TYPE_F16 => (k * 2, raw.clone()),
        TYPE_Q6K => (k / 256 * 210, repack_q6k(&raw)),
        TYPE_Q5K => (k / 256 * 176, raw.clone()),
        TYPE_Q4K => (k / 256 * 144, raw.clone()),
        TYPE_IQ3 => (k / 256 * 98, repack_iq3(&raw)),
        TYPE_IQ1S => (k / 256 * 50, repack_iq1s(&raw)),
        TYPE_IQ2XXS => (k / 256 * 66, repack_iq2(&raw, 66, 17)),
        TYPE_IQ2XS => (k / 256 * 74, repack_iq2(&raw, 74, 19)),
        TYPE_IQ2S => (k / 256 * 82, repack_iq2(&raw, 82, 21)),
        TYPE_NVFP4 => (k / 64 * 36, raw.clone()),
        TYPE_Q2 => (k / 64 * 18, repack_q2(&raw)),
        _ => bail!("{name}: unsupported quant type {ty}"),
    };
    Ok(Mat { ty, n_rows, k, raw, raw_row_bytes, packed })
}

fn load_bf16_as_f32(g: &Gguf, name: &str) -> Result<Mat> {
    let t = g.tensor_required(name)?;
    if t.ggml_type != 30 { bail!("{name}: expected BF16, got {}", t.ggml_type); }
    let k = t.ne(0) as usize;
    let n_rows = t.ne(1) as usize;
    let raw = g.read_tensor(t)?;
    if raw.len() != k * n_rows * 2 { bail!("{name}: bf16 size"); }
    let mut f = Vec::with_capacity(k * n_rows);
    for i in 0..k * n_rows {
        let h = u16::from_le_bytes([raw[2*i], raw[2*i+1]]);
        f.push(f32::from_bits((h as u32) << 16));
    }
    let bytes = f32_bytes(&f);
    Ok(Mat { ty: TYPE_F32, n_rows, k, raw: bytes.clone(), raw_row_bytes: k * 4, packed: bytes })
}

// ---------------------------------------------------------------- GPU layout

fn buf(gpu: &Gpu, bytes: u64) -> Result<Buf> {
    gpu.create_buffer(
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
        false,
    )
}

struct MatGpu {
    _w: Buf,
    _grid: Option<Buf>,
    _signs: Option<Buf>,
    gemm: Pipe,
    n_rows: u32,
    k: u32,
    name: &'static str,
}

impl MatGpu {
    fn new(gpu: &Gpu, mat: &Mat, x: &Buf, y: &Buf, dummy: &Buf, name: &'static str) -> Result<Self> {
        let w = buf(gpu, mat.packed.len() as u64)?;
        gpu.upload(&w, &mat.packed)?;
        if std::env::var("INKLING_MAT_LOG").is_ok() {
            eprintln!("mat {:<14} {}x{:<5} {:8.3} MB  memtype {} device_local {}",
                name, mat.n_rows, mat.k, mat.packed.len() as f64 / 1e6,
                w.memtype, w.device_local);
        }
        let spv = match mat.ty {
            TYPE_Q8 => GEMM_Q8_SPV,
            TYPE_Q6K => GEMM_Q6K_SPV,
            TYPE_Q5K => GEMM_Q5K_SPV,
            TYPE_Q4K => GEMM_Q4K_SPV,
            TYPE_IQ3 => GEMM_IQ3_SPV,
            TYPE_F32 => GEMM_F32_SPV,
            TYPE_F16 => GEMM_F16_SPV,
            _ => unreachable!(),
        };
        let mut grid_buf = None;
        let mut sign_buf = None;
        let gemm = if mat.ty == TYPE_IQ3 {
            let gb = buf(gpu, (iq3_table::IQ3XXS_GRID.len() * 4) as u64)?;
            gpu.upload(&gb, bytemuck::cast_slice(&iq3_table::IQ3XXS_GRID))?;
            let mut signs = [0u32; 128];
            for i in 0..128 { signs[i] = iq2_tables::KSIGNS_IQ2XS[i] as u32; }
            let sb = buf(gpu, (signs.len() * 4) as u64)?;
            gpu.upload(&sb, bytemuck::cast_slice(&signs))?;
            let p = gpu.pipe(spv, 5, 24)?;
            gpu.bind(&p, &[&w, x, y, &gb, &sb]);
            grid_buf = Some(gb);
            sign_buf = Some(sb);
            p
        } else {
            let p = gpu.pipe(spv, 4, 24)?;
            gpu.bind(&p, &[&w, x, y, dummy]);
            p
        };
        Ok(Self { _w: w, _grid: grid_buf, _signs: sign_buf, gemm, n_rows: mat.n_rows as u32, k: mat.k as u32, name })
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
        m1_note(M1_KIND_GEMM, self.name, grid, m as u32);
        gpu.dispatch(cmd, &self.gemm, bytemuck::bytes_of(&push), grid);
    }
}

fn conv_grid(total: usize) -> (u32, u32, u32) {
    let wg = ((total + 255) / 256) as u32;
    (wg.min(65535).max(1), ((wg + 65534) / 65535).max(1), 1)
}

fn grid64(total: usize) -> (u32, u32, u32) {
    let wg = ((total + 63) / 64) as u32;
    (wg.min(65535).max(1), ((wg + 65534) / 65535).max(1), 1)
}

/// v3_append is one 128-thread workgroup per (token, head); the q4 append is a
/// flat 64-thread grid over (token, head, block). Dispatching the v3 kernel with
/// the q4 grid sends gl_WorkGroupID.x past the token range and reads dvr out of
/// bounds (observed as VK_ERROR_DEVICE_LOST on the first question token).
fn append_grid(v3: bool, n: usize) -> (u32, u32, u32) {
    if v3 { ((n as u32).max(1), NKV as u32, 1) } else { grid64(n * NKV * 4) }
}

// 128-thread workgroups, one per head vector (head_norm_rot / sigmul_wht).
fn grid_rows(n_rows: usize) -> (u32, u32, u32) {
    let wg = n_rows as u32;
    (wg.min(65535).max(1), ((wg + 65534) / 65535).max(1), 1)
}

// ---------------------------------------------------------------- layer spec

struct CtrlSpec {
    down_cur: Mat,
    down_msg: Mat,
    gain: Mat,
    forget: Mat,
}

struct LoopSpec {
    msg_query: Mat,
    ctrl: [CtrlSpec; 4], // q, k, v, ffn
}

struct FfnSpec {    gu: Mat,
    down: Mat,
    router: Mat,
    gu_scale: Vec<f32>,
    down_scale: Vec<f32>,
    bias: Vec<f32>,
    norm: Vec<f32>,
    resq: Vec<f32>,
    post: Vec<f32>,
    gu_expert_bytes: usize,
    down_expert_bytes: usize,
    gu_raw_expert_bytes: usize,
    down_raw_expert_bytes: usize,
}

struct Spec {
    il: usize,
    is_swa: bool,
    nq: usize,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    rel: Mat,
    sink: Mat,
    dynk: Option<Mat>,
    dynv: Option<Mat>,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    norm_v: Vec<f32>,
    q_clip: Vec<f32>,
    r_clip: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    post_conv: Vec<f32>,
    rel_bias: Vec<f32>,
    resq: Option<Vec<f32>>,
    ffn: Option<FfnSpec>,
    loop_: Option<LoopSpec>,
}

fn load_ffn(g: &Gguf, il: usize, load_weights: bool) -> Result<Option<FfnSpec>> {
    let p = format!("blk.{il}.");
    let t_gu = match g.tensor(&format!("{p}ffn_gate_up_exps.weight")) { Some(t) => t, None => return Ok(None) };
    let t_dn = match g.tensor(&format!("{p}ffn_down_exps.weight")) { Some(t) => t, None => return Ok(None) };
    let gu_ty = t_gu.ggml_type;
    let dn_ty = t_dn.ggml_type;
    if !matches!(gu_ty, 19 | 16 | 17 | 22) || !matches!(dn_ty, 42 | 40) {
        return Ok(None);
    }
    let (gu, down) = if load_weights {
        (
            load_quant_mat(g, &format!("{p}ffn_gate_up_exps.weight"))?,
            load_quant_mat(g, &format!("{p}ffn_down_exps.weight"))?,
        )
    } else {
        let gu_rb = t_gu.ne(0) as usize / 256 * 66; // overwritten below for type
        let dn_rb = t_dn.ne(0) as usize / 64 * 36;
        (
            Mat { ty: gu_ty, n_rows: t_gu.ne(1) as usize, k: t_gu.ne(0) as usize, raw: Vec::new(), raw_row_bytes: gu_rb, packed: Vec::new() },
            Mat { ty: dn_ty, n_rows: t_dn.ne(1) as usize, k: t_dn.ne(0) as usize, raw: Vec::new(), raw_row_bytes: dn_rb, packed: Vec::new() },
        )
    };
    let router = {
        let w = read_f32(g, &format!("{p}ffn_gate_inp.weight"))?;
        let bytes = f32_bytes(&w);
        Mat { ty: TYPE_F32, n_rows: 128, k: 2304, raw: bytes.clone(), raw_row_bytes: 2304 * 4, packed: bytes }
    };
    let n_exp = 128usize;
    let gu_scale = match g.tensor(&format!("{p}ffn_gate_up_exps.scale")) {
        Some(_) => read_f32(g, &format!("{p}ffn_gate_up_exps.scale"))?,
        None => vec![1.0; n_exp],
    };
    let down_scale = match g.tensor(&format!("{p}ffn_down_exps.scale")) {
        Some(_) => read_f32(g, &format!("{p}ffn_down_exps.scale"))?,
        None => vec![1.0; n_exp],
    };
    let (gu_packed_block, gu_raw_block) = match gu_ty {
        19 => (52usize, 50usize),
        16 => (68, 66),
        17 => (76, 74),
        _ => (84, 82),
    };
    let (dn_packed_block, dn_raw_block) = if dn_ty == 42 { (20usize, 18usize) } else { (36, 36) };
    let gu_expert_bytes = 2304 * 9 * gu_packed_block;
    let down_expert_bytes = 2304 * (1152 / 64) * dn_packed_block;
    Ok(Some(FfnSpec {
        gu, down, router,
        gu_scale, down_scale,
        bias: read_f32(g, &format!("{p}exp_probs_b.bias"))?,
        norm: read_f32(g, &format!("{p}ffn_norm.weight"))?,
        resq: read_f32(g, &format!("{p}ffn_res_query.weight"))?,
        post: read_f32(g, &format!("{p}ffn_post_conv.weight"))?,
        gu_expert_bytes,
        down_expert_bytes,
        gu_raw_expert_bytes: 2304 * 9 * gu_raw_block,
        down_raw_expert_bytes: 2304 * (1152 / 64) * dn_raw_block,
    }))
}

fn f32_mat(v: &[f32], n_rows: usize, k: usize) -> Mat {
    let bytes = f32_bytes(v);
    Mat { ty: TYPE_F32, n_rows, k, raw: bytes.clone(), raw_row_bytes: k * 4, packed: bytes }
}

fn f16_mat(raw: &[u8], n_rows: usize, k: usize) -> Mat {
    Mat { ty: TYPE_F16, n_rows, k, raw: raw.to_vec(), raw_row_bytes: k * 2, packed: raw.to_vec() }
}

/// Load a loop-control tensor as F32 or F16 and take columns [col_off, col_off+n_cols).
///
/// `loop_*_ctrl_down` is one 64x4608 tensor that holds `down_cur` and `down_msg`
/// side by side, so splitting it is a column slice; `gain`/`forget` are used
/// whole. Accepting both types here is what makes the F16-control build opt-in:
/// the shipped model is all-F32 and takes the identical path it took before,
/// while `scripts/gguf_splice.py splice --f16-set ctrl` gives the 0.170 GB arm.
fn load_ctrl_mat(g: &Gguf, name: &str, col_off: usize, n_cols: usize) -> Result<Mat> {
    let t = g.tensor_required(name)?;
    let k = t.ne(0) as usize;
    let n_rows = t.ne(1) as usize;
    if col_off + n_cols > k {
        bail!("{name}: columns {col_off}..{} exceed K {k}", col_off + n_cols);
    }
    let raw = g.read_tensor(t)?;
    match t.ggml_type {
        TYPE_F32 => {
            let v = bytes_to_f32(&raw);
            let mut out = Vec::with_capacity(n_rows * n_cols);
            for r in 0..n_rows {
                out.extend_from_slice(&v[r * k + col_off..r * k + col_off + n_cols]);
            }
            Ok(f32_mat(&out, n_rows, n_cols))
        }
        TYPE_F16 => {
            let mut out = Vec::with_capacity(n_rows * n_cols * 2);
            for r in 0..n_rows {
                let b = r * k * 2 + col_off * 2;
                out.extend_from_slice(&raw[b..b + n_cols * 2]);
            }
            Ok(f16_mat(&out, n_rows, n_cols))
        }
        ty => bail!("{name}: expected F32 or F16 control, got type {ty}"),
    }
}

fn load_loop(g: &Gguf, il: usize) -> Result<Option<LoopSpec>> {
    let p = format!("blk.{il}.");
    if g.tensor(&format!("{p}loop_msg_query.weight")).is_none() {
        return Ok(None);
    }
    let mq = read_f32(g, &format!("{p}loop_msg_query.weight"))?;
    let msg_query = f32_mat(&mq, 4, 2304);
    let mut ctrl = Vec::new();
    for c in ["q", "k", "v", "ffn"] {
        let wd = &format!("{p}loop_{c}_ctrl_down.weight");
        ctrl.push(CtrlSpec {
            down_cur: load_ctrl_mat(g, wd, 0, 2304)?,
            down_msg: load_ctrl_mat(g, wd, 2304, 2304)?,
            gain: load_ctrl_mat(g, &format!("{p}loop_{c}_ctrl_gain.weight"), 0, 64)?,
            forget: load_ctrl_mat(g, &format!("{p}loop_{c}_ctrl_forget.weight"), 0, 64)?,
        });
    }
    let ctrl: [CtrlSpec; 4] = ctrl.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?;
    Ok(Some(LoopSpec { msg_query, ctrl }))
}

fn load_spec(g: &Gguf, il: usize, with_ffn: bool, ffn_weights: bool, with_loop: bool) -> Result<Spec> {
    let p = format!("blk.{il}.");
    let is_swa = il % 6 != 5;
    let nq = if is_swa { 1 } else { 3 };
    let q = load_quant_mat(g, &format!("{p}attn_q.weight"))?;
    let k = load_quant_mat(g, &format!("{p}attn_k.weight"))?;
    let v = load_quant_mat(g, &format!("{p}attn_v.weight"))?;
    let o = load_quant_mat(g, &format!("{p}attn_output.weight"))?;
    let gate = load_quant_mat(g, &format!("{p}attn_gate.weight"))?;
    let rel = load_quant_mat(g, &format!("{p}attn_rel.weight"))?;
    let sink = load_bf16_as_f32(g, &format!("{p}attn_sink_proj.weight"))?;
    let (norm_q, norm_k, norm_v) = if is_swa {
        let n = read_f32(g, &format!("{p}attn_norm.weight"))?;
        (n.clone(), n.clone(), n)
    } else {
        (
            read_f32(g, &format!("{p}attn_q_inp_norm.weight"))?,
            read_f32(g, &format!("{p}attn_k_inp_norm.weight"))?,
            read_f32(g, &format!("{p}attn_v_inp_norm.weight"))?,
        )
    };
    let (dynk, dynv) = if is_swa {
        (None, None)
    } else {
        (
            Some(load_bf16_as_f32(g, &format!("{p}attn_k_conv_proj.weight"))?),
            Some(load_bf16_as_f32(g, &format!("{p}attn_v_conv_proj.weight"))?),
        )
    };
    let resq = if il == 0 { None } else {
        Some(read_f32(g, &format!("{p}attn_res_query.weight"))?)
    };
    Ok(Spec {
        il, is_swa, nq, q, k, v, o, gate, rel, sink, dynk, dynv,
        norm_q, norm_k, norm_v,
        q_clip: read_f32(g, &format!("{p}attn_q_clip.weight"))?,
        r_clip: read_f32(g, &format!("{p}attn_rel_clip.weight"))?,
        k_conv: read_f32(g, &format!("{p}attn_k_conv.weight"))?,
        v_conv: read_f32(g, &format!("{p}attn_v_conv.weight"))?,
        post_conv: read_f32(g, &format!("{p}attn_post_conv.weight"))?,
        rel_bias: read_f32(g, &format!("{p}attn_rel_bias.weight"))?,
        resq,
        ffn: if with_ffn { load_ffn(g, il, ffn_weights)? } else { None },
        loop_: if with_ffn && with_loop { load_loop(g, il)? } else { None },
    })
}

// ---------------------------------------------------------------- shared acts

struct ExpGemm {
    pipe: Pipe,
    n_rows: u32,
    k: u32,
    name: &'static str,
}

impl ExpGemm {
    fn new(gpu: &Gpu, spv: &[u8], w: &Buf, x: &Buf, y: &Buf, aux: &Buf, n_rows: u32, k: u32, name: &'static str) -> Result<Self> {
        let pipe = gpu.pipe(spv, 4, 24)?;
        gpu.bind(&pipe, &[w, x, y, aux]);
        Ok(Self { pipe, n_rows, k, name })
    }
    fn new5(gpu: &Gpu, spv: &[u8], w: &Buf, x: &Buf, y: &Buf, grid: &Buf, signs: &Buf, n_rows: u32, k: u32, name: &'static str) -> Result<Self> {
        let pipe = gpu.pipe(spv, 5, 24)?;
        gpu.bind(&pipe, &[w, x, y, grid, signs]);
        Ok(Self { pipe, n_rows, k, name })
    }
    fn dispatch(&self, gpu: &Gpu, cmd: vk::CommandBuffer, m: usize, w_base: u32) {
        let push = GemmPush {
            n_rows: self.n_rows,
            n_groups: self.k / 32,
            n_tokens: m as u32,
            x_stride: self.k,
            y_stride: self.n_rows,
            w_base,
        };
        let grid = ((self.n_rows + 127) / 128, ((m as u32) + 63) / 64, 1);
        m1_note(M1_KIND_GEMM, self.name, grid, m as u32);
        gpu.dispatch(cmd, &self.pipe, bytemuck::bytes_of(&push), grid);
    }
}

fn make_gu_exp(gpu: &Gpu, ty: u32, gu_w: &Buf, x: &Buf, y: &Buf) -> Result<(ExpGemm, Buf, Buf)> {
    let mut signs_u32 = [0u32; 128];
    for i in 0..128 { signs_u32[i] = iq2_tables::KSIGNS_IQ2XS[i] as u32; }
    let sbuf = buf(gpu, (128 * 4) as u64)?;
    gpu.upload(&sbuf, bytemuck::cast_slice(&signs_u32))?;
    let dummy = buf(gpu, 16)?;
    let (e, gb) = match ty {
        19 => {
            let gb = buf(gpu, (2048 * 8) as u64)?;
            let gbytes: Vec<u8> = iq1s_table::IQ1S_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.upload(&gb, &gbytes)?;
            (ExpGemm::new(gpu, GEMM_IQ1S_SPV, gu_w, x, y, &gb, 2304, 2304, "exp_gu")?, gb)
        }
        16 => {
            let gb = buf(gpu, (256 * 8) as u64)?;
            let gbytes: Vec<u8> = iq2_tables::IQ2XXS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.upload(&gb, &gbytes)?;
            (ExpGemm::new5(gpu, GEMM_IQ2XXS_SPV, gu_w, x, y, &gb, &sbuf, 2304, 2304, "exp_gu")?, gb)
        }
        17 => {
            let gb = buf(gpu, (512 * 8) as u64)?;
            let gbytes: Vec<u8> = iq2_tables::IQ2XS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.upload(&gb, &gbytes)?;
            (ExpGemm::new5(gpu, GEMM_IQ2XS_SPV, gu_w, x, y, &gb, &sbuf, 2304, 2304, "exp_gu")?, gb)
        }
        _ => {
            let gb = buf(gpu, (1024 * 8) as u64)?;
            let gbytes: Vec<u8> = iq2_tables::IQ2S_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
            gpu.upload(&gb, &gbytes)?;
            (ExpGemm::new5(gpu, GEMM_IQ2S_SPV, gu_w, x, y, &gb, &sbuf, 2304, 2304, "exp_gu")?, gb)
        }
    };
    Ok((e, gb, sbuf))
}

fn make_dn_exp(gpu: &Gpu, ty: u32, dn_w: &Buf, x: &Buf, y: &Buf) -> Result<ExpGemm> {
    let dummy = buf(gpu, 16)?;
    let spv = if ty == 42 { GEMM_Q2_SPV } else { GEMM_NVFP4_SPV };
    ExpGemm::new(gpu, spv, dn_w, x, y, &dummy, 2304, 1152, "exp_dn")
}

// One pair of expert-weight buffers shared by every streamed layer. The
// per-layer weights are uploaded into these before the layer's FFN runs; one
// ExpGemm per (type) is bound to them once, so no per-layer pipeline rebuild.
struct StreamFfn {
    gu_w: Buf,
    dn_w: Buf,
    gu_pipes: Vec<(u32, ExpGemm, Buf, Buf)>,
    dn_pipes: Vec<(u32, ExpGemm)>,
    loaded: Option<usize>,
}

impl StreamFfn {
    fn new(gpu: &Gpu, acts: &Acts, max_gu: u64, max_dn: u64, gu_types: &[u32], dn_types: &[u32]) -> Result<Self> {
        let gu_w = buf(gpu, max_gu)?;
        let dn_w = buf(gpu, max_dn)?;
        let mut gu_pipes = Vec::new();
        for &ty in gu_types {
            let (e, gb, sb) = make_gu_exp(gpu, ty, &gu_w, &acts.dxg, &acts.dgu)?;
            gu_pipes.push((ty, e, gb, sb));
        }
        let mut dn_pipes = Vec::new();
        for &ty in dn_types {
            dn_pipes.push((ty, make_dn_exp(gpu, ty, &dn_w, &acts.dact, &acts.ddn)?));
        }
        Ok(Self { gu_w, dn_w, gu_pipes, dn_pipes, loaded: None })
    }
    fn gu(&self, ty: u32) -> &ExpGemm {
        &self.gu_pipes.iter().find(|p| p.0 == ty).expect("gu type pipe").1
    }
    fn dn(&self, ty: u32) -> &ExpGemm {
        &self.dn_pipes.iter().find(|p| p.0 == ty).expect("dn type pipe").1
    }
}

struct Acts {
    x0: Buf,
    prev: Buf,
    res: Buf,
    dmix: Buf,
    dnorm: Buf,
    dnq: Buf,
    dnk: Buf,
    dnv: Buf,
    dq: Buf,
    dk: Buf,
    dv: Buf,
    dr: Buf,
    dsink: Buf,
    dgate: Buf,
    dqc: Buf,
    drc: Buf,
    dkc: Buf,
    dvr: Buf,
    dattn: Buf,
    dgated: Buf,
    do_: Buf,
    dpost: Buf,
    ddynk: Buf,
    ddynv: Buf,
    blocks: [Buf; 3],
    wck: Buf,
    wcv: Buf,
    wnk: Buf,
    wkb: Buf,
    wblocks: u32,
    dfin: Buf,
    dfn: Buf,
    dlogits: Buf,
    dids: Buf,
    deffw: Buf,
    dguw: Buf,
    dxg: Buf,
    dgu: Buf,
    dact: Buf,
    ddn: Buf,
    dmoe: Buf,
    dmoe2: Buf,
    dffnout: Buf,
    didx: Buf,
    dewg: Buf,
    dguwg: Buf,
    doffs: Buf,
    dummy: Buf,
    gcap: usize,
    state4: Option<Buf>,
    state5: Option<Buf>,
    dctrld: Option<Buf>,
    dctrld2: Option<Buf>,
    dinv: Option<Buf>,
}

impl Acts {
    fn new(gpu: &Gpu, m: usize, n_embd: usize, with_loop: bool, alias: bool) -> Result<Self> {
        let n = (m * n_embd * 4) as u64;
        let q = (m * NQ_ROWS * 4) as u64;
        let kv = (m * NKV_ROWS * 4) as u64;
        let rel = (m * NREL_ROWS * 4) as u64;
        // Grouped-expert workspaces only ever hold one expert's tile. Average
        // tile is m*8/128 = m/16; cap at m/8 and split any larger tile.
        let gcap = (m / 8).max(1024);
        let gn = (gcap * 2304 * 4) as u64;
        let ga = (gcap * 1152 * 4) as u64;
        let dnq = buf(gpu, n)?;
        let dq = buf(gpu, q)?;
        let dr = buf(gpu, rel)?;
        let dattn = buf(gpu, q)?;
        let dqc = if alias { dq } else { buf(gpu, q)? };
        let drc = if alias { dr } else { buf(gpu, rel)? };
        let dmoe = buf(gpu, n)?;
        let dfin = if alias { dmoe } else { buf(gpu, n)? };
        Ok(Self {
            x0: buf(gpu, n)?,
            prev: buf(gpu, n)?,
            res: buf(gpu, n)?,
            dmix: buf(gpu, n * 3)?,
            dnorm: dnq,
            dnq,
            dnk: buf(gpu, n)?,
            dnv: buf(gpu, n)?,
            dq,
            dk: buf(gpu, kv)?,
            dv: buf(gpu, kv)?,
            dr,
            dsink: buf(gpu, (m * NH * 4) as u64)?,
            dgate: buf(gpu, q)?,
            dqc,
            drc,
            dkc: buf(gpu, kv)?,
            dvr: buf(gpu, kv)?,
            dattn,
            dgated: buf(gpu, q)?,
            do_: buf(gpu, n)?,
            dpost: buf(gpu, n)?,
            ddynk: buf(gpu, (m * 4 * NKV * 4) as u64)?,
            ddynv: buf(gpu, (m * 4 * NKV * 4) as u64)?,
            blocks: [buf(gpu, n)?, buf(gpu, n)?, buf(gpu, n)?],
            wck: buf(gpu, ((m + BQ - 1) / BQ * NKV * WINDOW_CAP * 80) as u64)?,
            wcv: buf(gpu, ((m + BQ - 1) / BQ * NKV * WINDOW_CAP * if v3_serve() { V3_ROW } else { 80 }) as u64)?,
            wnk: buf(gpu, ((m + BQ - 1) / BQ * 4) as u64)?,
            wkb: buf(gpu, ((m + BQ - 1) / BQ * 4) as u64)?,
            wblocks: ((m + BQ - 1) / BQ) as u32,
            dfin,
            dfn: buf(gpu, n)?,
            dlogits: buf(gpu, (m * 128 * 4) as u64)?,
            dids: buf(gpu, (m * 8 * 4) as u64)?,
            deffw: buf(gpu, (m * 8 * 4) as u64)?,
            dguw: buf(gpu, (m * 8 * 4) as u64)?,
            dxg: buf(gpu, gn)?,
            dgu: buf(gpu, gn)?,
            dact: buf(gpu, ga)?,
            ddn: buf(gpu, gn)?,
            dmoe,
            dmoe2: buf(gpu, n)?,
            dffnout: buf(gpu, n)?,
            didx: buf(gpu, (m * 8 * 4) as u64)?,
            dewg: buf(gpu, (m * 8 * 4) as u64)?,
            dguwg: buf(gpu, (m * 8 * 4) as u64)?,
            doffs: buf(gpu, (129 * 4) as u64)?,
            dummy: buf(gpu, 256)?,
            gcap,
            state4: if with_loop { Some(buf(gpu, n)?) } else { None },
            state5: if with_loop { Some(buf(gpu, n)?) } else { None },
            dctrld: if with_loop { Some(buf(gpu, (m * 64 * 4) as u64)?) } else { None },
            dctrld2: if with_loop { Some(buf(gpu, (m * 64 * 4) as u64)?) } else { None },
            dinv: if with_loop { Some(buf(gpu, (m * 4) as u64)?) } else { None },
        })
    }
}

// ---------------------------------------------------------------- layer GPU

struct CtrlGpu {
    down_cur: [MatGpu; 4],
    down_msg: [MatGpu; 4],
    add: Pipe,
    gain: [MatGpu; 4],
    forget: [MatGpu; 4],
    pair: Pipe,
    apply: [Pipe; 4],
    msg_p1: [Pipe; 4],
    msg_p2: [Pipe; 4],
    /// The per-j message-query rows. Kept so a caller can rebuild the msg pipe
    /// against different `dpost` buffers (the per-j scratch path).
    msg_q: [Buf; 4],
}

struct HeadGpu {
    resq: Buf,
    outmix: Buf,
    finaln: Buf,
    head_w: Buf,
    logits: Buf,
    capped: Buf,
    idx: Buf,
    p_mix: Pipe,
    p_norm: Pipe,
    p_head: Pipe,
    p_soft: Pipe,
    p_arg: Pipe,
    n_vocab: u32,
    n_unpadded: u32,
    softcap: f32,
}

impl HeadGpu {
    fn new(gpu: &Gpu, g: &Gguf, acts: &Acts) -> Result<Self> {
        let t = g.tensor_required("output.weight")?;
        if t.ggml_type != 23 { bail!("output.weight type {}", t.ggml_type); }
        let raw = g.read_tensor(t)?;
        let head_w = buf(gpu, raw.len() as u64)?;
        gpu.upload(&head_w, &raw)?;
        drop(raw);
        let norm_v = read_f32(g, "output_norm.weight")?;
        let resq_v = read_f32(g, "output_res_query.weight")?;
        let norm_b = buf(gpu, (2304 * 4) as u64)?;
        gpu.upload(&norm_b, &f32_bytes(&norm_v))?;
        let resq_b = buf(gpu, (2304 * 4) as u64)?;
        gpu.upload(&resq_b, &f32_bytes(&resq_v[..2304]))?;
        let n_vocab = g.meta_u32("inkling2_loop.vocab_size").unwrap_or(201024) as usize;
        let n_unpadded = g.meta_u32("inkling2_loop.vocab_size_unpadded").unwrap_or(200058) as usize;
        let softcap = g.meta_f32("inkling2_loop.final_logit_softcapping").unwrap_or(30.0);
        let outmix = buf(gpu, (2304 * 4) as u64)?;
        let finaln = buf(gpu, (2304 * 4) as u64)?;
        let logits = buf(gpu, (n_vocab * 4) as u64)?;
        let capped = buf(gpu, (n_vocab * 4) as u64)?;
        let idx = buf(gpu, 4)?;
        let p_mix = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
        gpu.bind(&p_mix, &[&acts.x0, &acts.blocks[0], &acts.blocks[1], &acts.blocks[2], &acts.prev, &resq_b, &outmix]);
        let p_norm = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm, &[&outmix, &norm_b, &finaln]);
        let p_head = gpu.pipe(HEAD_IQ4_SPV, 3, 8)?;
        gpu.bind(&p_head, &[&head_w, &finaln, &logits]);
        let p_soft = gpu.pipe(SOFTCAP_SPV, 2, 8)?;
        gpu.bind(&p_soft, &[&logits, &capped]);
        let p_arg = gpu.pipe(ARGMAX_SPV, 2, 4)?;
        gpu.bind(&p_arg, &[&capped, &idx]);
        Ok(Self { resq: resq_b, outmix, finaln, head_w, logits, capped, idx, p_mix, p_norm, p_head, p_soft, p_arg,
            n_vocab: n_vocab as u32, n_unpadded: n_unpadded as u32, softcap })
    }

    fn step(&self, gpu: &Gpu, eps: f32) -> Result<u32> {
        gpu.run(|cmd| {
            let mp = MixPush { n: 2304, n_states: 5, n_queries: 1, n_tokens: 1, eps, scale: 1.0 / (2304.0f32).sqrt() };
            gpu.dispatch(cmd, &self.p_mix, bytemuck::bytes_of(&mp), (1, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_norm, bytemuck::bytes_of(&RmsPush { n: 2304, eps, row0: 0 }), (1, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_head, bytemuck::bytes_of(&HeadPush2 { n_rows: self.n_vocab, n_blocks: 9 }), ((self.n_vocab + 7) / 8, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_soft, bytemuck::bytes_of(&SoftPush { n: self.n_unpadded, cap: self.softcap }), ((self.n_unpadded + 255) / 256, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_arg, bytemuck::bytes_of(&StorePush { n: self.n_unpadded }), (1, 1, 1));
        })?;
        let b = gpu.download(&self.idx, 4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn logits(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        Ok(bytes_to_f32(&gpu.download(&self.capped, (self.n_unpadded * 4) as u64)?))
    }

    fn raw_logits(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        Ok(bytes_to_f32(&gpu.download(&self.logits, (self.n_unpadded * 4) as u64)?))
    }

    fn finaln_dump(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        Ok(bytes_to_f32(&gpu.download(&self.finaln, (2304 * 4) as u64)?))
    }

    fn probe(&self, gpu: &Gpu, states: [&Buf; 5], row: usize, eps: f32) -> Result<Vec<f32>> {
        let mut bufs = Vec::new();
        for _ in 0..5 { bufs.push(buf(gpu, (2304 * 4) as u64)?); }
        gpu.run(|cmd| {
            for (i, s) in states.iter().enumerate() {
                gpu.cmd_copy(cmd, s, (row * 2304 * 4) as u64, &bufs[i], 0, (2304 * 4) as u64);
            }
            gpu.barrier(cmd);
        })?;
        let pm = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
        gpu.bind(&pm, &[&bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4], &self.resq, &self.outmix]);
        gpu.run(|cmd| {
            let mp = MixPush { n: 2304, n_states: 5, n_queries: 1, n_tokens: 1, eps, scale: 1.0 / (2304.0f32).sqrt() };
            gpu.dispatch(cmd, &pm, bytemuck::bytes_of(&mp), (1, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_norm, bytemuck::bytes_of(&RmsPush { n: 2304, eps, row0: 0 }), (1, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_head, bytemuck::bytes_of(&HeadPush2 { n_rows: self.n_vocab, n_blocks: 9 }), ((self.n_vocab + 7) / 8, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_soft, bytemuck::bytes_of(&SoftPush { n: self.n_unpadded, cap: self.softcap }), ((self.n_unpadded + 255) / 256, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_arg, bytemuck::bytes_of(&StorePush { n: self.n_unpadded }), (1, 1, 1));
        })?;
        self.logits(gpu)
    }
}

fn sample_logits(lg: &[f32], rng: &mut u64, recent: &mut Vec<u32>, temp: f32, top_p: f32) -> u32 {
    let mut v = lg.to_vec();
    for &id in recent.iter().rev().take(64) {
        let i = id as usize;
        if i < v.len() {
            v[i] = if v[i] > 0.0 { v[i] / 1.1 } else { v[i] * 1.1 };
        }
    }
    let mx = v.iter().cloned().fold(-1e30f32, f32::max);
    let mut p: Vec<(f32, u32)> = v.iter().enumerate()
        .map(|(i, &x)| (((x - mx) / temp).exp(), i as u32)).collect();
    let sum: f32 = p.iter().map(|x| x.0).sum();
    p.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut acc = 0.0f32;
    let mut cut = p.len();
    for (i, &(q, _)) in p.iter().enumerate() {
        acc += q / sum;
        if acc >= top_p { cut = i + 1; break; }
    }
    *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
    let r = ((*rng >> 40) as f32 / (1u64 << 24) as f32) * acc;
    let mut a = 0.0f32;
    let mut pick = p[0].1;
    for &(q, id) in &p[..cut] {
        a += q / sum;
        if r <= a { pick = id; break; }
    }
    recent.push(pick);
    if recent.len() > 64 { recent.remove(0); }
    pick
}

fn ensure_top8(gpu: &Gpu, sf: &mut StreamFfn, g: &Gguf, f: &FfnSpec, li: usize, used: &[u32]) -> Result<()> {
    if used.is_empty() { return Ok(()); }
    for (name, ty, dst) in [
        ("ffn_gate_up_exps.weight", f.gu.ty, &sf.gu_w),
        ("ffn_down_exps.weight", f.down.ty, &sf.dn_w),
    ] {
        let t = g.tensor(&format!("blk.{li}.{name}"))
            .ok_or_else(|| anyhow::anyhow!("blk.{li}.{name}"))?;
        let mut raw = Vec::new();
        for &e in used {
            raw.extend_from_slice(&g.read_rows(t, (e as usize * 2304) as u64, 2304)?);
        }
        let packed = repack_bytes(&raw, ty);
        gpu.upload_range(dst, 0, &packed)?;
    }
    Ok(())
}

struct LayerGpu {
    il: usize,
    is_swa: bool,
    window: u32,
    q: MatGpu,
    k: MatGpu,
    v: MatGpu,
    o: MatGpu,
    gate: MatGpu,
    rel: MatGpu,
    sink: MatGpu,
    dynk: Option<MatGpu>,
    dynv: Option<MatGpu>,
    p_norm_q: Pipe,
    p_norm_k: Pipe,
    p_norm_v: Pipe,
    p_norm_qc: Pipe,
    p_norm_kc: Pipe,
    p_norm_vc: Pipe,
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
    p_attn1: Option<Pipe>,
    p_wcopy: Option<Pipe>,
    p_sigmul: Pipe,
    p_sigmul_wht: Pipe,
    p_mix: Option<Pipe>,
    p_ffnmix: Option<Pipe>,
    p_ffnnorm: Option<Pipe>,
    p_top8: Option<Pipe>,
    p_gather: Option<Pipe>,
    p_scatter: Option<Pipe>,
    p_situ: Option<Pipe>,
    p_ffnconv: Option<Pipe>,
    p_ffnadd: Option<Pipe>,
    p_zero: Option<Pipe>,
    router: Option<MatGpu>,
    ex_gu: Option<ExpGemm>,
    ex_dn: Option<ExpGemm>,
    _gu_w: Option<Buf>,
    _dn_w: Option<Buf>,
    loop_gpu: Option<CtrlGpu>,
    gu_words: u32,
    dn_words: u32,
    hist_ffn: Buf,
    kcache: Buf,
    vcache: Buf,
    v3data: Option<Buf>,
    v3cap: Option<Buf>,
    p_capture: Option<Pipe>,
    v3_keycap: u32,
    v3_noff: u32,
    v3: bool,
    hist_k: Buf,
    hist_v: Buf,
    hist_post: Buf,
    rel_bias: Buf,
    mix_q: Buf,
    ffn_q: Buf,
    cap_q: f32,
    cap_r: f32,
    eps: f32,
    nq: usize,
}

impl LayerGpu {
    fn new(gpu: &Gpu, spec: &Spec, acts: &Acts, m: usize, max_keys: usize, cache_keys: usize, eps: f32, cap_q: f32, cap_r: f32, resident_ffn: bool) -> Result<Self> {
        // Q, K and V each read their own control output (llama inkling2.cpp:330-340).
        // dnorm aliases dnq, so the Q plane is the same buffer as before.
        let q = MatGpu::new(gpu, &spec.q, &acts.dnorm, &acts.dq, &acts.dummy, "q")?;
        let k = MatGpu::new(gpu, &spec.k, &acts.dnk, &acts.dk, &acts.dummy, "k")?;
        let v = MatGpu::new(gpu, &spec.v, &acts.dnv, &acts.dv, &acts.dummy, "v")?;
        let o = MatGpu::new(gpu, &spec.o, &acts.dgated, &acts.do_, &acts.dummy, "o")?;
        let gate = MatGpu::new(gpu, &spec.gate, &acts.dnorm, &acts.dgate, &acts.dummy, "gate")?;
        let rel = MatGpu::new(gpu, &spec.rel, &acts.dnorm, &acts.dr, &acts.dummy, "rel")?;
        let sink = MatGpu::new(gpu, &spec.sink, &acts.dnorm, &acts.dsink, &acts.dummy, "sink")?;
        let dynk = match &spec.dynk {
            Some(mm) => Some(MatGpu::new(gpu, mm, &acts.dnk, &acts.ddynk, &acts.dummy, "dynk")?),
            None => None,
        };
        let dynv = match &spec.dynv {
            Some(mm) => Some(MatGpu::new(gpu, mm, &acts.dnv, &acts.ddynv, &acts.dummy, "dynv")?),
            None => None,
        };

        let norm_w_q = buf(gpu, (spec.norm_q.len() * 4) as u64)?;
        let norm_w_k = buf(gpu, (spec.norm_k.len() * 4) as u64)?;
        let norm_w_v = buf(gpu, (spec.norm_v.len() * 4) as u64)?;
        gpu.upload(&norm_w_q, &f32_bytes(&spec.norm_q))?;
        gpu.upload(&norm_w_k, &f32_bytes(&spec.norm_k))?;
        gpu.upload(&norm_w_v, &f32_bytes(&spec.norm_v))?;
        let q_clip = buf(gpu, (spec.q_clip.len() * 4) as u64)?;
        let r_clip = buf(gpu, (spec.r_clip.len() * 4) as u64)?;
        gpu.upload(&q_clip, &f32_bytes(&spec.q_clip))?;
        gpu.upload(&r_clip, &f32_bytes(&spec.r_clip))?;
        let k_conv = buf(gpu, (spec.k_conv.len() * 4) as u64)?;
        let v_conv = buf(gpu, (spec.v_conv.len() * 4) as u64)?;
        let post_conv = buf(gpu, (spec.post_conv.len() * 4) as u64)?;
        gpu.upload(&k_conv, &f32_bytes(&spec.k_conv))?;
        gpu.upload(&v_conv, &f32_bytes(&spec.v_conv))?;
        gpu.upload(&post_conv, &f32_bytes(&spec.post_conv))?;
        let rel_bias = buf(gpu, (spec.rel_bias.len() * 4) as u64)?;
        gpu.upload(&rel_bias, &f32_bytes(&spec.rel_bias))?;
        let ones = buf(gpu, (NKV_ROWS * 4) as u64)?;
        gpu.upload(&ones, &f32_bytes(&vec![1.0f32; NKV_ROWS]))?;

        let p_norm_q = gpu.pipe(RMS_W_SPV, 3, 12)?;
        let mix_src = if spec.il == 0 { &acts.x0 } else { &acts.dmix };
        gpu.bind(&p_norm_q, &[mix_src, &norm_w_q, &acts.dnq]);
        let p_norm_k = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm_k, &[mix_src, &norm_w_k, &acts.dnk]);
        let p_norm_v = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm_v, &[mix_src, &norm_w_v, &acts.dnv]);
        // The three control outputs land in dnq/dnk/dnv (CtrlGpu::apply 0..3), so
        // the controlled norm is in-place on the same three planes for SWA and
        // global layers alike (llama inkling2.cpp:330-340).
        let p_norm_qc = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm_qc, &[&acts.dnq, &norm_w_q, &acts.dnq]);
        let p_norm_kc = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm_kc, &[&acts.dnk, &norm_w_k, &acts.dnk]);
        let p_norm_vc = gpu.pipe(RMS_W_SPV, 3, 12)?;
        gpu.bind(&p_norm_vc, &[&acts.dnv, &norm_w_v, &acts.dnv]);

        let p_head_q = gpu.pipe(HEAD_ROT_SPV, 3, 24)?;
        gpu.bind(&p_head_q, &[&acts.dq, &q_clip, &acts.dqc]);
        let p_head_r = gpu.pipe(HEAD_ROWS_SPV, 3, 20)?;
        gpu.bind(&p_head_r, &[&acts.dr, &r_clip, &acts.drc]);
        let p_head_k = gpu.pipe(HEAD_ROT_SPV, 3, 24)?;
        gpu.bind(&p_head_k, &[&acts.dkc, &ones, &acts.dkc]);
        let p_head_v = gpu.pipe(HEAD_ROT_SPV, 3, 24)?;
        gpu.bind(&p_head_v, &[&acts.dvr, &ones, &acts.dvr]);

        let kcache = buf(gpu, (NKV * cache_keys * 80) as u64)?;
        let v3 = v3_serve();
        let store = v3_store();
        let vstride = if v3 { V3_ROW } else { 80 };
        let vcache = buf(gpu, (NKV * cache_keys * vstride) as u64)?;
        let v3data = if v3 { Some(buf(gpu, v3_blob_bytes(cache_keys) as u64)?) } else { None };
        // --v3 prefill: keep the q4 cache for the prefill attention exactly as
        // it is today, and capture the same f32 V rows for the container fit.
        let v3cap = if store { Some(buf(gpu, (NKV * cache_keys * 128 * 4) as u64)?) } else { None };
        let p_capture = if store {
            let p = gpu.pipe(V3_CAPTURE_SPV, 2, 24)?;
            gpu.bind(&p, &[&acts.dvr, v3cap.as_ref().unwrap()]);
            Some(p)
        } else { None };
        let (v3_keycap, v3_noff) = (v3_keycap(cache_keys) as u32, v3_noff(cache_keys) as u32);
        let hist_k = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
        let hist_v = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
        let hist_post = buf(gpu, (3 * 2304 * 4) as u64)?;
        gpu.upload(&hist_k, &vec![0u8; 3 * NKV_ROWS * 4])?;
        gpu.upload(&hist_v, &vec![0u8; 3 * NKV_ROWS * 4])?;
        gpu.upload(&hist_post, &vec![0u8; 3 * 2304 * 4])?;

        let p_conv_k = gpu.pipe(CONV_ROWS_SPV, 5, 20)?;
        gpu.bind(&p_conv_k, &[&acts.dk, &k_conv, spec.dynk.as_ref().map(|_| &acts.ddynk).unwrap_or(&acts.dummy), &hist_k, &acts.dkc]);
        let p_conv_v = gpu.pipe(CONV_ROWS_SPV, 5, 20)?;
        gpu.bind(&p_conv_v, &[&acts.dv, &v_conv, spec.dynv.as_ref().map(|_| &acts.ddynv).unwrap_or(&acts.dummy), &hist_v, &acts.dvr]);
        let p_conv_post = gpu.pipe(CONV_ROWS_SPV, 5, 20)?;
        gpu.bind(&p_conv_post, &[&acts.do_, &post_conv, &acts.dummy, &hist_post, &acts.dpost]);
        // The dummy dyn buffer must be a float buffer; acts.dummy is fine.

        let p_append_k = gpu.pipe(Q4_ROWS_SPV, 2, 24)?;
        gpu.bind(&p_append_k, &[&acts.dkc, &kcache]);
        let p_append_v = if v3 {
            let p = gpu.pipe(V3_APPEND_SPV, 3, 24)?;
            gpu.bind(&p, &[&acts.dvr, &vcache, v3data.as_ref().unwrap()]);
            p
        } else {
            let p = gpu.pipe(Q4_ROWS_SPV, 2, 24)?;
            gpu.bind(&p, &[&acts.dvr, &vcache]);
            p
        };

        let hist_ffn = buf(gpu, (3 * 2304 * 4) as u64)?;
        gpu.upload(&hist_ffn, &vec![0u8; 3 * 2304 * 4])?;
        let mut ffn_pipes: (Option<Pipe>, Option<Pipe>, Option<Pipe>, Option<Pipe>, Option<Pipe>, Option<Pipe>, Option<Pipe>, Option<Pipe>, Option<MatGpu>, Option<ExpGemm>, Option<ExpGemm>, Option<Buf>, Option<Buf>) = (None, None, None, None, None, None, None, None, None, None, None, None, None);
        let mut p_zero = None;
        let mut ffn_q = acts.dummy;
        if let Some(f) = &spec.ffn {
            let norm_b = buf(gpu, (f.norm.len() * 4) as u64)?;
            let resq_b = buf(gpu, (f.resq.len() * 4) as u64)?;
            ffn_q = resq_b;
            let post_b = buf(gpu, (f.post.len() * 4) as u64)?;
            let gus_b = buf(gpu, (f.gu_scale.len() * 4) as u64)?;
            let dns_b = buf(gpu, (f.down_scale.len() * 4) as u64)?;
            let bias_b = buf(gpu, (f.bias.len() * 4) as u64)?;
            gpu.upload(&norm_b, &f32_bytes(&f.norm))?;
            gpu.upload(&resq_b, &f32_bytes(&f.resq))?;
            gpu.upload(&post_b, &f32_bytes(&f.post))?;
            gpu.upload(&gus_b, &f32_bytes(&f.gu_scale))?;
            gpu.upload(&dns_b, &f32_bytes(&f.down_scale))?;
            gpu.upload(&bias_b, &f32_bytes(&f.bias))?;

            let pmix = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
            let count = if spec.il == 0 { 1 } else { 1 + (spec.il - 1) / 6 };
            let b1 = if spec.il > 0 && count >= 2 { &acts.blocks[0] } else { &acts.dummy };
            let b2 = if spec.il > 0 && count >= 3 { &acts.blocks[1] } else { &acts.dummy };
            let b3 = if spec.il > 0 && count >= 4 { &acts.blocks[2] } else { &acts.dummy };
            gpu.bind(&pmix, &[&acts.x0, &acts.res, b1, b2, b3, &resq_b, &acts.dfin]);
            let pnorm = gpu.pipe(RMS_W_SPV, 3, 12)?;
            gpu.bind(&pnorm, &[&acts.dfin, &norm_b, &acts.dfn]);
            let router = MatGpu::new(gpu, &f.router, &acts.dfn, &acts.dlogits, &acts.dummy, "router")?;
            let ptop = gpu.pipe(ROUTER_ROWS_SPV, 7, 12)?;
            gpu.bind(&ptop, &[&acts.dlogits, &bias_b, &gus_b, &dns_b, &acts.dids, &acts.deffw, &acts.dguw]);
            let pg = gpu.pipe(GATHER_SPV, 3, 12)?;
            gpu.bind(&pg, &[&acts.dfn, &acts.didx, &acts.dxg]);
            let ps = gpu.pipe(SCATTER_SPV, 4, 12)?;
            gpu.bind(&ps, &[&acts.ddn, &acts.didx, &acts.dewg, &acts.dmoe]);
            let psitu = gpu.pipe(SITU_ROWS_SPV, 3, 24)?;
            gpu.bind(&psitu, &[&acts.dgu, &acts.dact, &gus_b]);
            let pconv = gpu.pipe(CONV_ROWS_SPV, 5, 20)?;
            gpu.bind(&pconv, &[&acts.dmoe, &post_b, &acts.dummy, &hist_ffn, &acts.dmoe2]);
            let padd = gpu.pipe(ADD_SPV, 3, 4)?;
            gpu.bind(&padd, &[&acts.res, &acts.dmoe2, &acts.dffnout]);
            let gu_w = if resident_ffn {
                let b = buf(gpu, f.gu.packed.len() as u64)?;
                gpu.upload(&b, &f.gu.packed)?;
                Some(b)
            } else { None };
            let dn_w = if resident_ffn {
                let b = buf(gpu, f.down.packed.len() as u64)?;
                gpu.upload(&b, &f.down.packed)?;
                Some(b)
            } else { None };
            let (ex_gu, ex_dn, gbuf, sbuf) = if let (true, Some(gw), Some(dw)) = (resident_ffn, &gu_w, &dn_w) {
                let (e, gb, sb) = make_gu_exp(gpu, f.gu.ty, gw, &acts.dxg, &acts.dgu)?;
                (Some(e), Some(make_dn_exp(gpu, f.down.ty, dw, &acts.dact, &acts.ddn)?), Some(gb), Some(sb))
            } else { (None, None, None, None) };
            let pz = gpu.pipe(FILL_ZERO_SPV, 1, 4)?;
            gpu.bind(&pz, &[&acts.dmoe]);
            p_zero = Some(pz);
            // keep the type tables alive; descriptor sets hold the handles
            if let Some(b) = gbuf { std::mem::forget(b); }
            if let Some(b) = sbuf { std::mem::forget(b); }
            ffn_pipes = (Some(pmix), Some(pnorm), Some(ptop), Some(pg), Some(ps), Some(psitu), Some(pconv), Some(padd), Some(router), ex_gu, ex_dn, gu_w, dn_w);
        }
        let loop_gpu = if let (Some(lp), Some(dctrld), Some(dctrld2), Some(dinv)) =
            (&spec.loop_, &acts.dctrld, &acts.dctrld2, &acts.dinv)
        {
            let mut down_cur = Vec::new();
            let mut down_msg = Vec::new();
            let mut gain = Vec::new();
            let mut forget = Vec::new();
            for j in 0..4 {
                down_cur.push(MatGpu::new(gpu, &lp.ctrl[j].down_cur, &acts.dfin, dctrld, &acts.dummy, "ctrl_down_cur")?);
                down_msg.push(MatGpu::new(gpu, &lp.ctrl[j].down_msg, &acts.dpost, dctrld2, &acts.dummy, "ctrl_down_msg")?);
                gain.push(MatGpu::new(gpu, &lp.ctrl[j].gain, dctrld, &acts.dfn, &acts.dummy, "ctrl_gain")?);
                forget.push(MatGpu::new(gpu, &lp.ctrl[j].forget, dctrld, &acts.dffnout, &acts.dummy, "ctrl_forget")?);
            }
            let add = gpu.pipe(ADD_ROWS_SPV, 3, 4)?;
            gpu.bind(&add, &[dctrld, dctrld2, dctrld]);
            let pair = gpu.pipe(PAIR_INV_SPV, 3, 12)?;
            gpu.bind(&pair, &[&acts.dfin, &acts.dpost, dinv]);
            let mut apply = Vec::new();
            for out in [&acts.dnq, &acts.dnk, &acts.dnv, &acts.dfin] {
                let p = gpu.pipe(CONTROL_INV_SPV, 6, 8)?;
                gpu.bind(&p, &[&acts.dfin, &acts.dpost, &acts.dfn, &acts.dffnout, dinv, out]);
                apply.push(p);
            }
            let mut msg_rows = Vec::new();
            for j in 0..4 {
                let b = buf(gpu, (2304 * 4) as u64)?;
                gpu.upload(&b, &lp.msg_query.raw[j * 2304 * 4..(j + 1) * 2304 * 4])?;
                msg_rows.push(b);
            }
            let mk_msg = |a: &Buf, b: &Buf, q: &Buf| -> Result<Pipe> {
                let p = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
                gpu.bind(&p, &[a, b, &acts.dummy, &acts.dummy, &acts.dummy, q, &acts.dpost]);
                Ok(p)
            };
            let s2 = &acts.blocks[1];
            let s3 = &acts.blocks[2];
            let s4 = acts.state4.as_ref().unwrap();
            let s5 = acts.state5.as_ref().unwrap();
            let mut msg_p1 = Vec::new();
            let mut msg_p2 = Vec::new();
            for j in 0..4 {
                msg_p1.push(mk_msg(s3, s2, &msg_rows[j])?);
                msg_p2.push(mk_msg(s5, s4, &msg_rows[j])?);
            }
            Some(CtrlGpu {
                down_cur: down_cur.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?,
                down_msg: down_msg.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?,
                add,
                gain: gain.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?,
                forget: forget.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?,
                pair,
                apply: apply.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?,
                msg_p1: msg_p1.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?,
                msg_p2: msg_p2.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?,
                msg_q: msg_rows.try_into().map_err(|_| anyhow::anyhow!("ctrl"))?,
            })
        } else { None };
        // The m==1 branch below keeps attn_prefill_1; this is the m>1 global
        // kernel. Default: the old kernel (16K QA 10/10). =1: v2 q4d1, the
        // 16K QA 5/10 trajectory (the 500K c30 checkpoint was built with it).
        // =2: v2 q4d0s, bit-identical arithmetic to the old kernel with the v2
        // schedule; gate 16K >=9/10 and dattn max_abs 0.
        let attn_sel = std::env::var("INKLING_ATTN_V2").unwrap_or_else(|_| "0".into());
        let attn_sel = attn_sel.as_str();
        let (p_attn, p_attn1, p_wcopy) = if spec.is_swa {
            let pw = gpu.pipe(ATTN_WINDOW_SPV, 9, 64)?;
            gpu.bind(&pw, &[&acts.dqc, &acts.wck, &acts.wcv, &acts.drc, &rel_bias, &acts.dsink, &acts.dattn, &acts.wnk, &acts.wkb]);
            let pc = gpu.pipe(if v3 { V3_WCOPY_SPV } else { WCOPY_SPV }, 6, 32)?;
            gpu.bind(&pc, &[&kcache, &vcache, &acts.wck, &acts.wcv, &acts.wnk, &acts.wkb]);
            (pw, None, Some(pc))
        } else {
            let spv = match attn_sel {
                "2" => ATTN2X_SPV,   // bit-exact v1 arithmetic, v2 schedule
                "1" => ATTN2_SPV,    // the shipped v2 (16K QA 5/10)
                _ => ATTN64_SPV,     // the old kernel (16K QA 10/10)
            };
            let p = gpu.pipe(spv, 7, 60)?;
            gpu.bind(&p, &[&acts.dqc, &kcache, &vcache, &acts.drc, &rel_bias, &acts.dsink, &acts.dattn]);
            let p1 = gpu.pipe(ATTN1_SPV, 7, 60)?;
            gpu.bind(&p1, &[&acts.dqc, &kcache, &vcache, &acts.drc, &rel_bias, &acts.dsink, &acts.dattn]);
            (p, Some(p1), None)
        };
        let p_sigmul = gpu.pipe(SIGMUL_SPV, 3, 4)?;
        gpu.bind(&p_sigmul, &[&acts.dattn, &acts.dgate, &acts.dgated]);
        let p_sigmul_wht = gpu.pipe(SIGMUL_WHT_SPV, 3, 4)?;
        gpu.bind(&p_sigmul_wht, &[&acts.dattn, &acts.dgate, &acts.dgated]);

        let mut mix_q = acts.dummy;
        let p_mix = if spec.il == 0 {
            None
        } else {
            let p = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
            let count = if spec.il == 0 { 1 } else { 1 + (spec.il - 1) / 6 };
            let b1 = if count >= 2 { &acts.blocks[0] } else { &acts.dummy };
            let b2 = if count >= 3 { &acts.blocks[1] } else { &acts.dummy };
            let b3 = if count >= 4 { &acts.blocks[2] } else { &acts.dummy };
            let qbuf = buf(gpu, (spec.resq.as_ref().unwrap().len() * 4) as u64)?;
            gpu.upload(&qbuf, &f32_bytes(spec.resq.as_ref().unwrap()))?;
            mix_q = qbuf;
            gpu.bind(&p, &[&acts.x0, &acts.prev, b1, b2, b3, &qbuf, &acts.dmix]);
            Some(p)
        };
        let _ = m;
        Ok(Self {
            il: spec.il, is_swa: spec.is_swa,
            window: if spec.is_swa { SWA } else { 0 },
            q, k, v, o, gate, rel, sink, dynk, dynv,
            p_norm_q, p_norm_k, p_norm_v,
            p_norm_qc, p_norm_kc, p_norm_vc,
            p_head_q, p_head_r, p_head_k, p_head_v,
            p_conv_k, p_conv_v, p_conv_post,
            p_append_k, p_append_v, p_attn, p_attn1, p_wcopy, p_sigmul, p_sigmul_wht, p_mix,
            p_ffnmix: ffn_pipes.0,
            p_ffnnorm: ffn_pipes.1,
            p_top8: ffn_pipes.2,
            p_gather: ffn_pipes.3,
            p_scatter: ffn_pipes.4,
            p_situ: ffn_pipes.5,
            p_ffnconv: ffn_pipes.6,
            p_ffnadd: ffn_pipes.7,
            p_zero,
            router: ffn_pipes.8,
            ex_gu: ffn_pipes.9,
            ex_dn: ffn_pipes.10,
            _gu_w: ffn_pipes.11,
            _dn_w: ffn_pipes.12,
            loop_gpu,
            gu_words: spec.ffn.as_ref().map(|f| (f.gu_expert_bytes / 4) as u32).unwrap_or(0),
            dn_words: spec.ffn.as_ref().map(|f| (f.down_expert_bytes / 4) as u32).unwrap_or(0),
            hist_ffn,
            kcache, vcache, hist_k, hist_v, hist_post, rel_bias,
            v3data, v3cap, p_capture, v3_keycap, v3_noff, v3,
            mix_q, ffn_q,
            cap_q, cap_r, eps, nq: spec.nq,
        })
    }

    fn rebind_kv(&self, gpu: &Gpu, acts: &Acts, kc: &Buf, vc: &Buf) {
        gpu.bind(&self.p_append_k, &[&acts.dkc, kc]);
        if self.v3 {
            gpu.bind(&self.p_append_v, &[&acts.dvr, vc, self.v3data.as_ref().unwrap()]);
        } else {
            gpu.bind(&self.p_append_v, &[&acts.dvr, vc]);
        }
        if let Some(pc) = &self.p_wcopy {
            gpu.bind(pc, &[kc, vc, &acts.wck, &acts.wcv, &acts.wnk, &acts.wkb]);
            gpu.bind(&self.p_attn, &[&acts.dqc, &acts.wck, &acts.wcv, &acts.drc, &self.rel_bias, &acts.dsink, &acts.dattn, &acts.wnk, &acts.wkb]);
        } else {
            gpu.bind(&self.p_attn, &[&acts.dqc, kc, vc, &acts.drc, &self.rel_bias, &acts.dsink, &acts.dattn]);
            if let Some(p1) = &self.p_attn1 {
                gpu.bind(p1, &[&acts.dqc, kc, vc, &acts.drc, &self.rel_bias, &acts.dsink, &acts.dattn]);
            }
        }
    }
}

impl LayerGpu {
    fn record_mix(&self, gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, m: usize, n_states: u32) {
        if self.il > 0 {
            let mp = MixPush {
                n: 2304,
                n_states,
                n_queries: self.nq as u32,
                n_tokens: m as u32,
                eps: self.eps,
                scale: 1.0 / (2304.0f32).sqrt(),
            };
            gpu.dispatch(cmd, self.p_mix.as_ref().unwrap(), bytemuck::bytes_of(&mp), (m as u32, self.nq as u32, 1));
            gpu.barrier(cmd);
        }
    }

    fn rebind_mix(&self, gpu: &Gpu, acts: &Acts, extras: &[usize], prev: &Buf) -> Result<()> {
        let p = self.p_mix.as_ref().expect("mix");
        let e0 = extras.first().map(|&i| self.state_buf(acts, i)).unwrap_or(&acts.dummy);
        let e1 = extras.get(1).map(|&i| self.state_buf(acts, i)).unwrap_or(&acts.dummy);
        let e2 = extras.get(2).map(|&i| self.state_buf(acts, i)).unwrap_or(&acts.dummy);
        gpu.bind(p, &[&acts.x0, prev, e0, e1, e2, &self.mix_q, &acts.dmix]);
        Ok(())
    }

    fn state_buf<'b>(&self, acts: &'b Acts, i: usize) -> &'b Buf {
        match i {
            0 => &acts.x0,
            1 => &acts.blocks[0],
            2 => &acts.blocks[1],
            3 => &acts.blocks[2],
            4 => acts.state4.as_ref().unwrap(),
            5 => acts.state5.as_ref().unwrap(),
            6 => &acts.blocks[1],
            7 => &acts.blocks[2],
            _ => &acts.prev,
        }
    }

    fn rebind_ffnmix(&self, gpu: &Gpu, acts: &Acts, extras: &[usize], prev: Option<usize>) -> Result<u32> {
        let p = self.p_ffnmix.as_ref().expect("ffn mix");
        let mut b: Vec<&Buf> = vec![&acts.x0];
        for &i in extras { b.push(self.state_buf(acts, i)); }
        if let Some(i) = prev { b.push(self.state_buf(acts, i)); }
        b.push(&acts.res);
        let n_states = b.len() as u32;
        while b.len() < 5 { b.push(&acts.dummy); }
        gpu.bind(p, &[b[0], b[1], b[2], b[3], b[4], &self.ffn_q, &acts.dfin]);
        Ok(n_states)
    }

    fn record_pre_rest(&self, gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, m: usize, q0: usize, max_keys: usize, ctl: bool, ring: bool, kv_ro: bool) {
        if ctl {
            // record_ctrl(0..3) already wrote the three control outputs to dnq,
            // dnk and dnv, one per query/key/value controller. Normalise each in
            // place with the attention norm: llama inkling2.cpp:330-340 gives a
            // SWA layer three different normed inputs in a looped pass.
            let rp = RmsPush { n: 2304, eps: self.eps, row0: 0 };
            gpu.dispatch(cmd, &self.p_norm_qc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            if !kv_ro {
                gpu.dispatch(cmd, &self.p_norm_kc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
                gpu.dispatch(cmd, &self.p_norm_vc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            }
        } else {
            // SWA mixes a single plane; Q, K and V all normalise it (llama
            // inkling2.cpp:326,341-343), so their row offsets are all zero.
            let rows = if self.is_swa { [0u32; 3] } else { [0, m as u32, 2 * m as u32] };
            for (p, row0) in [(&self.p_norm_q, rows[0]), (&self.p_norm_k, rows[1]), (&self.p_norm_v, rows[2])] {
                if kv_ro && row0 != 0 { continue; }
                let rp = RmsPush { n: 2304, eps: self.eps, row0 };
                gpu.dispatch(cmd, p, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            }
        }
        gpu.barrier(cmd);

        self.q.dispatch(gpu, cmd, m);
        if !kv_ro {
            self.k.dispatch(gpu, cmd, m);
            self.v.dispatch(gpu, cmd, m);
        }
        self.rel.dispatch(gpu, cmd, m);
        self.sink.dispatch(gpu, cmd, m);
        self.gate.dispatch(gpu, cmd, m);
        if !kv_ro {
            if let Some(d) = &self.dynk { d.dispatch(gpu, cmd, m); }
            if let Some(d) = &self.dynv { d.dispatch(gpu, cmd, m); }
        }
        gpu.barrier(cmd);

        let qp = HeadRotPush { n_heads: NH as u32, hd: HD as u32, cap: self.cap_q, eps: self.eps, mode: 0, rot: wht_on() as u32 };
        let rp2 = HeadPush { n_heads: NH as u32, hd: NREL as u32, cap: self.cap_r, eps: self.eps, mode: 0 };
        gpu.dispatch(cmd, &self.p_head_q, bytemuck::bytes_of(&qp), (m as u32, NH as u32, 1));
        gpu.dispatch(cmd, &self.p_head_r, bytemuck::bytes_of(&rp2), (m as u32, NH as u32, 1));
        if kv_ro {
            gpu.barrier(cmd);
            return;
        }
        let cp = ConvPush {
            n_ch: NKV_ROWS as u32,
            n_heads: NKV as u32,
            n_tokens: m as u32,
            inv_scale: if self.is_swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 },
            has_dyn: if self.is_swa { 0 } else { 1 },
        };
        gpu.dispatch(cmd, &self.p_conv_k, bytemuck::bytes_of(&cp), conv_grid(m * NKV_ROWS));
        gpu.dispatch(cmd, &self.p_conv_v, bytemuck::bytes_of(&cp), conv_grid(m * NKV_ROWS));
        gpu.barrier(cmd);

        let kp = HeadRotPush { n_heads: NKV as u32, hd: HD as u32, cap: self.cap_q, eps: self.eps, mode: 0, rot: wht_on() as u32 };
        let vp = HeadRotPush { n_heads: NKV as u32, hd: HD as u32, cap: 0.0, eps: self.eps, mode: 1, rot: wht_on() as u32 };
        gpu.dispatch(cmd, &self.p_head_k, bytemuck::bytes_of(&kp), (m as u32, NKV as u32, 1));
        gpu.dispatch(cmd, &self.p_head_v, bytemuck::bytes_of(&vp), (m as u32, NKV as u32, 1));
        gpu.barrier(cmd);

        if ring {
            let nblocks = (m + BQ - 1) / BQ;
            let z = ((WINDOW_CAP * 20) as u32 + 255) / 256;
            for b in 0..nblocks {
                let nb = (m - b * BQ).min(BQ);
                let ap = AppendPush {
                    n_heads: NKV as u32,
                    max_keys: max_keys as u32,
                    key0: (q0 + b * BQ) as u32,
                    n_tokens: nb as u32,
                    tok0: (b * BQ) as u32,
                    ring: 1,
                };
                gpu.dispatch(cmd, &self.p_append_k, bytemuck::bytes_of(&ap), grid64(nb * NKV * 4));
                gpu.dispatch(cmd, &self.p_append_v, bytemuck::bytes_of(&ap), append_grid(self.v3, nb));
                if let Some(pc) = &self.p_capture {
                    gpu.dispatch(cmd, pc, bytemuck::bytes_of(&ap), (nb as u32, NKV as u32, 1));
                }
                gpu.barrier(cmd);
                if let Some(pc) = &self.p_wcopy {
                    let wp = WCopyPush {
                        n_q: nb as u32, n_kv_heads: NKV as u32, window_cap: WINDOW_CAP as u32,
                        max_keys: max_keys as u32, q0: (q0 + b * BQ) as u32, ring: 1, b0: b as u32,
                    };
                    gpu.dispatch(cmd, pc, bytemuck::bytes_of(&wp), (1, NKV as u32, z));
                    gpu.barrier(cmd);
                }
            }
            return;
        }
        let ap = AppendPush {
            n_heads: NKV as u32,
            max_keys: max_keys as u32,
            key0: q0 as u32,
            n_tokens: m as u32,
            tok0: 0,
            ring: 0,
        };
        gpu.dispatch(cmd, &self.p_append_k, bytemuck::bytes_of(&ap), grid64(m * NKV * 4));
        gpu.dispatch(cmd, &self.p_append_v, bytemuck::bytes_of(&ap), append_grid(self.v3, m));
        if let Some(pc) = &self.p_capture {
            gpu.dispatch(cmd, pc, bytemuck::bytes_of(&ap), (m as u32, NKV as u32, 1));
        }
        gpu.barrier(cmd);
        if let Some(pc) = &self.p_wcopy {
            let wp = WCopyPush { n_q: m as u32, n_kv_heads: NKV as u32, window_cap: WINDOW_CAP as u32, max_keys: max_keys as u32, q0: q0 as u32, ring: 0, b0: 0 };
            let nblocks = ((m + BQ - 1) / BQ) as u32;
            let z = ((WINDOW_CAP * 20) as u32 + 255) / 256;
            gpu.dispatch(cmd, pc, bytemuck::bytes_of(&wp), (nblocks, NKV as u32, z));
            gpu.barrier(cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_attn(
        &self, gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, m: usize, q0: usize,
        n_keys: usize, qblk0: usize, nblk: usize, last: bool,
    ) {
        if self.is_swa {
            let at = WindowPush {
                n_keys: n_keys as u32,
                max_keys: WINDOW_CAP as u32,
                n_heads: NH as u32,
                n_kv_heads: NKV as u32,
                hd: HD as u32,
                extent: EXTENT,
                window: 0,
                q0: q0 as u32,
                n_q: m as u32,
                scale: 1.0 / (HD as f32).sqrt(),
                tau_alpha: 0.0,
                tau_floor: TAU_FLOOR,
                r_stride: (NH * NREL) as u32,
                sink_stride: NH as u32,
                qblk0: 0,
                cache_stride: (NKV * WINDOW_CAP) as u32,
            };
            let nblocks = ((m + BQ - 1) / BQ) as u32;
            gpu.dispatch(cmd, &self.p_attn, bytemuck::bytes_of(&at), (NH as u32, nblocks, 1));
        } else {
            let at = AttnPush {
                n_keys: n_keys as u32,
                max_keys: (self.kcache.size / (NKV as u64 * 80)) as u32,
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
                r_stride: (NH * NREL) as u32,
                sink_stride: NH as u32,
                qblk0: qblk0 as u32,
            };
            let (pipe, grid) = if m == 1 {
                (self.p_attn1.as_ref().unwrap_or(&self.p_attn), (NH as u32, 1, 1))
            } else {
                (&self.p_attn, (NH as u32, nblk as u32, 1))
            };
            gpu.dispatch(cmd, pipe, bytemuck::bytes_of(&at), grid);
        }
        gpu.barrier(cmd);
        let _ = (acts, last);
    }

    fn record_post(&self, gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, m: usize, p_add: &Pipe) {
        let sp = StorePush { n: (m * NQ_ROWS) as u32 };
        if wht_on() {
            gpu.dispatch(cmd, &self.p_sigmul_wht, bytemuck::bytes_of(&sp), grid_rows(m * NH));
        } else {
            gpu.dispatch(cmd, &self.p_sigmul, bytemuck::bytes_of(&sp), grid64(m * NQ_ROWS));
        }
        gpu.barrier(cmd);
        self.o.dispatch(gpu, cmd, m);
        gpu.barrier(cmd);

        let cp = ConvPush {
            n_ch: 2304,
            n_heads: 0,
            n_tokens: m as u32,
            inv_scale: 1.0 / 5.0f32.sqrt(),
            has_dyn: 0,
        };
        gpu.dispatch(cmd, &self.p_conv_post, bytemuck::bytes_of(&cp), conv_grid(m * 2304));
        gpu.barrier(cmd);

        let n = (m * 2304 * 4) as u64;
        if self.il % 6 == 0 {
            gpu.cmd_copy(cmd, &acts.dpost, 0, &acts.res, 0, n);
        } else {
            let ap = StorePush { n: (m * 2304) as u32 };
            gpu.dispatch(cmd, p_add, bytemuck::bytes_of(&ap), grid64(m * 2304));
            let _ = ap;
        }
        gpu.barrier(cmd);

        // K/V/O chunk-end history for the next chunk.
        if m >= 3 {
            for (src, dst, row_bytes) in [(&acts.dk, &self.hist_k, NKV_ROWS), (&acts.dv, &self.hist_v, NKV_ROWS), (&acts.do_, &self.hist_post, 2304)] {
                for lag in 0..3u64 {
                    gpu.cmd_copy(
                        cmd, src, ((m as u64 - 1 - lag) * row_bytes as u64) * 4,
                        dst, lag * row_bytes as u64 * 4, row_bytes as u64 * 4,
                    );
                }
            }
        }
    }

    fn record_ctrl(&self, gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, m: usize, j: usize, pass: i32) {
        let cg = self.loop_gpu.as_ref().expect("loop control");
        let mp = MixPush {
            n: 2304,
            n_states: 2,
            n_queries: 1,
            n_tokens: m as u32,
            eps: self.eps,
            scale: 1.0 / (2304.0f32).sqrt(),
        };
        let msg_pipe = if pass == 1 { &cg.msg_p1[j] } else { &cg.msg_p2[j] };
        gpu.dispatch(cmd, msg_pipe, bytemuck::bytes_of(&mp), (m as u32, 1, 1));
        gpu.barrier(cmd);
        if j < 3 {
            // SWA mixes one plane and every control starts from it (llama
            // inkling2.cpp:326); the global layers mix one plane per control.
            let row = if self.is_swa { 0 } else { j };
            gpu.cmd_copy(cmd, &acts.dmix, (row * m * 2304 * 4) as u64, &acts.dfin, 0, (m * 2304 * 4) as u64);
            gpu.barrier(cmd);
        }
        let pp = PairInvPush { n: 2304, n_tokens: m as u32, eps: self.eps };
        gpu.dispatch(cmd, &cg.pair, bytemuck::bytes_of(&pp), (m as u32, 1, 1));
        gpu.barrier(cmd);
        cg.down_cur[j].dispatch(gpu, cmd, m);
        cg.down_msg[j].dispatch(gpu, cmd, m);
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &cg.add, bytemuck::bytes_of(&StorePush { n: (m * 64) as u32 }), grid64(m * 64));
        gpu.barrier(cmd);
        cg.gain[j].dispatch(gpu, cmd, m);
        cg.forget[j].dispatch(gpu, cmd, m);
        gpu.barrier(cmd);
        let ap = CtrlApplyPush { n: 2304, n_tokens: m as u32 };
        gpu.dispatch(cmd, &cg.apply[j], bytemuck::bytes_of(&ap), grid64(m * 2304));
        gpu.barrier(cmd);
    }

    fn record_ffnmix(&self, gpu: &Gpu, cmd: vk::CommandBuffer, m: usize, n_states: u32) {
        if self.p_ffnmix.is_none() { return; }
        let mp = MixPush {
            n: 2304,
            n_states,
            n_queries: 1,
            n_tokens: m as u32,
            eps: self.eps,
            scale: 1.0 / (2304.0f32).sqrt(),
        };
        gpu.dispatch(cmd, self.p_ffnmix.as_ref().unwrap(), bytemuck::bytes_of(&mp), (m as u32, 1, 1));
        gpu.barrier(cmd);
    }

    fn record_ffn_after(&self, gpu: &Gpu, cmd: vk::CommandBuffer, m: usize) {
        if self.p_ffnmix.is_none() { return; }
        gpu.dispatch(cmd, self.p_ffnnorm.as_ref().unwrap(), bytemuck::bytes_of(&RmsPush { n: 2304, eps: self.eps, row0: 0 }), (m as u32, 1, 1));
        gpu.barrier(cmd);
        self.router.as_ref().unwrap().dispatch(gpu, cmd, m);
        gpu.barrier(cmd);
        let tp = RouterPush { n_expert: 128, n_used: 8, w_scale: 8.0 };
        gpu.dispatch(cmd, self.p_top8.as_ref().unwrap(), bytemuck::bytes_of(&tp), (m as u32, 1, 1));
        gpu.barrier(cmd);
    }

    fn record_ffn_pre(&self, gpu: &Gpu, cmd: vk::CommandBuffer, m: usize) {
        if self.p_ffnmix.is_none() { return; }
        let count = if self.il == 0 { 1 } else { 1 + (self.il - 1) / 6 };
        self.record_ffnmix(gpu, cmd, m, (count + 1) as u32);
        self.record_ffn_after(gpu, cmd, m);
    }

    fn record_hist_step(&self, gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, kv_ro: bool) {
        let nk = (NKV_ROWS * 4) as u64;
        let np = (2304 * 4) as u64;
        for (h, rb) in [(&self.hist_k, nk), (&self.hist_v, nk), (&self.hist_post, np), (&self.hist_ffn, np)] {
            gpu.cmd_copy(cmd, h, rb, h, 2 * rb, rb);
            gpu.cmd_copy(cmd, h, 0, h, rb, rb);
        }
        if !kv_ro {
            gpu.cmd_copy(cmd, &acts.dk, 0, &self.hist_k, 0, nk);
            gpu.cmd_copy(cmd, &acts.dv, 0, &self.hist_v, 0, nk);
        }
        gpu.cmd_copy(cmd, &acts.do_, 0, &self.hist_post, 0, np);
        gpu.cmd_copy(cmd, &acts.dmoe, 0, &self.hist_ffn, 0, np);
        gpu.barrier(cmd);
    }

    fn record_ffn_experts(&self, gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, m: usize, offsets: &[u32], ex_gu: &ExpGemm, ex_dn: &ExpGemm, top8: bool) {
        let zp = StorePush { n: (m * 2304) as u32 };
        gpu.dispatch(cmd, self.p_zero.as_ref().unwrap(), bytemuck::bytes_of(&zp), grid64(m * 2304));
        gpu.barrier(cmd);
        let mut local = 0u32;
        for e in 0..128usize {
            let base = offsets[e];
            let total = offsets[e + 1] - base;
            let wl = if top8 { local } else { e as u32 };
            let mut done = 0u32;
            while done < total {
                let n = (total - done).min(acts.gcap as u32);
                let b = base + done;
                let gp = IndexPush { n: 2304, count: n, base: b };
                gpu.dispatch(cmd, self.p_gather.as_ref().unwrap(), bytemuck::bytes_of(&gp), grid64(n as usize * 2304));
                gpu.barrier(cmd);
                ex_gu.dispatch(gpu, cmd, n as usize, wl * self.gu_words);
                gpu.barrier(cmd);
                let sp = SituPush { n_ff: 1152, n_total: n * 1152, n_experts: 128, beta: 4.0, lb: 25.0, e: e as u32 };
                gpu.dispatch(cmd, self.p_situ.as_ref().unwrap(), bytemuck::bytes_of(&sp), grid64(n as usize * 1152));
                gpu.barrier(cmd);
                ex_dn.dispatch(gpu, cmd, n as usize, wl * self.dn_words);
                gpu.barrier(cmd);
                let xp = IndexPush { n: 2304, count: n, base: b };
                gpu.dispatch(cmd, self.p_scatter.as_ref().unwrap(), bytemuck::bytes_of(&xp), grid64(n as usize * 2304));
                gpu.barrier(cmd);
                done += n;
            }
            if total > 0 { local += 1; }
        }
        let cp = ConvPush { n_ch: 2304, n_heads: 0, n_tokens: m as u32, inv_scale: 1.0 / 5.0f32.sqrt(), has_dyn: 0 };
        gpu.dispatch(cmd, self.p_ffnconv.as_ref().unwrap(), bytemuck::bytes_of(&cp), conv_grid(m * 2304));
        gpu.barrier(cmd);
        let ap = StorePush { n: (m * 2304) as u32 };
        gpu.dispatch(cmd, self.p_ffnadd.as_ref().unwrap(), bytemuck::bytes_of(&ap), grid64(m * 2304));
        gpu.barrier(cmd);
        gpu.cmd_copy(cmd, &acts.dffnout, 0, &acts.prev, 0, (m * 2304 * 4) as u64);
        if m >= 3 {
            for lag in 0..3u64 {
                gpu.cmd_copy(cmd, &acts.dmoe, ((m as u64 - 1 - lag) * 2304) * 4, &self.hist_ffn, lag * 2304 * 4, 2304 * 4);
            }
        }
    }
}

#[derive(Clone)]
struct Visit {
    slot: usize,
    phys: usize,
    pass: i32,
    extras: Vec<usize>,
    bank: Option<(usize, usize)>,
    reset_prev: Option<usize>,
    block_out: Option<usize>,
    shared: bool,
}

struct SlotState {
    kc: Buf,
    vc: Buf,
    hk: Buf,
    hv: Buf,
    hp: Buf,
    hf: Buf,
}

/// The pass-0 shortconv history of a loop layer. Passes 1 and 2 stage their own
/// history into `LayerGpu::hist_*` and write it back to their slot, so at a
/// chunk or token boundary the layer's own buffers hold pass 2's values. Pass 0
/// of the next chunk/token must continue from pass 0's values (`llama
/// inkling2-loop.cpp` keeps one recurrent state per (pass, layer)), so each
/// pass-0 visit snapshots its history here and the boundary restores it.
struct Pass0Hist {
    hk: Buf,
    hv: Buf,
    hp: Buf,
    hf: Buf,
}

fn make_visits() -> Vec<Visit> {
    let mut v = Vec::new();
    for il in 0..6 {
        v.push(Visit { slot: il, phys: il, pass: 0, extras: vec![], bank: None, reset_prev: None,
            block_out: if il == 5 { Some(1) } else { None }, shared: false });
    }
    for pass in 0..3i32 {
        for il in 6..18usize {
            let extras = if il >= 13 {
                vec![1, if pass == 0 { 2 } else if pass == 1 { 4 } else { 6 }]
            } else if il >= 7 { vec![1] } else { vec![] };
            let bank = if pass == 1 { Some((3, 2)) } else if pass == 2 { Some((5, 4)) } else { None };
            let block_out = match (il, pass) {
                (11, 0) => Some(2), (17, 0) => Some(3),
                (11, 1) => Some(4), (17, 1) => Some(5),
                (11, 2) => Some(6), (17, 2) => Some(7),
                _ => None,
            };
            let shared = pass > 0 && (il == 11 || il == 17);
            let slot = if pass == 0 || shared { il } else { 24 + (pass as usize - 1) * 12 + (il - 6) };
            v.push(Visit {
                slot, phys: il, pass, extras, bank,
                reset_prev: if il == 6 { Some(1) } else { None },
                block_out, shared,
            });
        }
    }
    for il in 18..24 {
        let extras = if il == 18 { vec![1, 6] } else { vec![1, 6, 7] };
        v.push(Visit { slot: il, phys: il, pass: 0, extras, bank: None,
            reset_prev: if il == 18 { Some(7) } else { None }, block_out: None, shared: false });
    }
    v
}

/// Pass-slot indices (0..24, i.e. slot 24+i) that the visit list actually
/// reads. A shared pass-1/2 visit (11/17) reads the pass-0 layer cache, so its
/// `slots` entry is None by design. Any `Some` entry not in this set is never
/// read and must not be required from a checkpoint. Both the save and the load
/// side use this set, so they cannot disagree with each other.
fn required_slots(visits: &[Visit]) -> Vec<usize> {
    let mut v: Vec<usize> = visits.iter()
        .filter(|x| !x.shared && x.slot >= 24)
        .map(|x| x.slot - 24)
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

struct Chain<'a> {
    g: &'a Gguf,
    specs: Vec<Spec>,
    layers: Vec<LayerGpu>,
    acts: Acts,
    m: usize,
    max_keys: usize,
    p_add: Pipe,
    stream: Option<StreamFfn>,
    visits48: bool,
    visits: Vec<Visit>,
    slots: Vec<Option<SlotState>>,
    shared_hist: Vec<Option<(Buf, Buf, Buf, Buf)>>,
    pass0: Vec<Option<Pass0Hist>>,
    pass0_on: bool,
    keep_raw: bool,
    top8: bool,
    head: Option<HeadGpu>,
}

impl<'a> Chain<'a> {
    /// Pass-slot indices the visit list reads (see the free function).
    fn required_slots(&self) -> Vec<usize> { required_slots(&self.visits) }

    fn new(gpu: &Gpu, g: &'a Gguf, n_layers: usize, m: usize, max_keys: usize, eps: f32, cap_q: f32, cap_r: f32, visits48: bool, alias: bool, keep_raw: bool, decode: bool) -> Result<Self> {
        let mut specs = Vec::new();
        for il in 0..n_layers {
            specs.push(load_spec(g, il, true, false, visits48).with_context(|| format!("blk.{il}"))?);
        }
        let total_ffn: usize = specs.iter().filter_map(|s| s.ffn.as_ref())
            .map(|f| 128 * (f.gu_expert_bytes + f.down_expert_bytes)).sum();
        let resident = total_ffn <= 2_000_000_000;
        if resident {
            for (il, s) in specs.iter_mut().enumerate() {
                if s.ffn.is_some() { s.ffn = load_ffn(g, il, true)?; }
            }
        }
        let acts = Acts::new(gpu, m, 2304, visits48, alias)?;
        let top8 = decode && m == 1 && std::env::var("INKLING_NO_TOP8").is_err();
        let head = if decode { Some(HeadGpu::new(gpu, g, &acts)?) } else { None };
        let mut layers = Vec::new();
        for s in &specs {
            let ck = if visits48 && s.is_swa { WINDOW_CAP } else { max_keys };
            layers.push(LayerGpu::new(gpu, s, &acts, m, max_keys, ck, eps, cap_q, cap_r, resident)?);
        }
        let mut slots = Vec::new();
        if visits48 {
            for idx in 0..24 {
                let il = 6 + idx % 12;
                // Global core layers 11/17 share the pass-0 slot.
                if il == 11 || il == 17 {
                    slots.push(None);
                    continue;
                }
                let ck = if il % 6 != 5 { WINDOW_CAP } else { max_keys };
                let kc = buf(gpu, (NKV * ck * 80) as u64)?;
                let vc = buf(gpu, (NKV * ck * 80) as u64)?;
                let hk = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
                let hv = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
                let hp = buf(gpu, (3 * 2304 * 4) as u64)?;
                let hf = buf(gpu, (3 * 2304 * 4) as u64)?;
                gpu.upload(&hk, &vec![0u8; 3 * NKV_ROWS * 4])?;
                gpu.upload(&hv, &vec![0u8; 3 * NKV_ROWS * 4])?;
                gpu.upload(&hp, &vec![0u8; 3 * 2304 * 4])?;
                gpu.upload(&hf, &vec![0u8; 3 * 2304 * 4])?;
                slots.push(Some(SlotState { kc, vc, hk, hv, hp, hf }));
            }
        }
        let mut shared_hist = Vec::new();
        if visits48 {
            for _ in 0..2 {
                let hk = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
                let hv = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
                let hp = buf(gpu, (3 * 2304 * 4) as u64)?;
                let hf = buf(gpu, (3 * 2304 * 4) as u64)?;
                gpu.upload(&hk, &vec![0u8; 3 * NKV_ROWS * 4])?;
                gpu.upload(&hv, &vec![0u8; 3 * NKV_ROWS * 4])?;
                gpu.upload(&hp, &vec![0u8; 3 * 2304 * 4])?;
                gpu.upload(&hf, &vec![0u8; 3 * 2304 * 4])?;
                shared_hist.push(Some((hk, hv, hp, hf)));
            }
        }
        let visits = if visits48 { make_visits() } else { Vec::new() };
        let pass0_on = std::env::var("INKLING_PASS0_HIST").is_ok();
        let mut pass0 = Vec::new();
        for s in &specs {
            if pass0_on && (6..18).contains(&s.il) {
                let hk = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
                let hv = buf(gpu, (3 * NKV_ROWS * 4) as u64)?;
                let hp = buf(gpu, (3 * 2304 * 4) as u64)?;
                let hf = buf(gpu, (3 * 2304 * 4) as u64)?;
                gpu.upload(&hk, &vec![0u8; 3 * NKV_ROWS * 4])?;
                gpu.upload(&hv, &vec![0u8; 3 * NKV_ROWS * 4])?;
                gpu.upload(&hp, &vec![0u8; 3 * 2304 * 4])?;
                gpu.upload(&hf, &vec![0u8; 3 * 2304 * 4])?;
                pass0.push(Some(Pass0Hist { hk, hv, hp, hf }));
            } else {
                pass0.push(None);
            }
        }
        let stream = if resident { None } else {
            let mut gu_types: Vec<u32> = Vec::new();
            let mut dn_types: Vec<u32> = Vec::new();
            let mut max_gu = 4u64;
            let mut max_dn = 4u64;
            for s in &specs {
                let Some(f) = &s.ffn else { continue };
                if !gu_types.contains(&f.gu.ty) { gu_types.push(f.gu.ty); }
                if !dn_types.contains(&f.down.ty) { dn_types.push(f.down.ty); }
                let n_exp = if top8 { 8 } else { 128 };
                max_gu = max_gu.max((n_exp * f.gu_expert_bytes) as u64);
                max_dn = max_dn.max((n_exp * f.down_expert_bytes) as u64);
            }
            if gu_types.is_empty() { None } else { Some(StreamFfn::new(gpu, &acts, max_gu, max_dn, &gu_types, &dn_types)?) }
        };
        println!("  FFN weights: {:.2} GB, {} mode", total_ffn as f64 / 1e9,
            if resident { "resident" } else { "streamed per layer" });
        let p_add = gpu.pipe(ADD_SPV, 3, 4)?;
        gpu.bind(&p_add, &[&acts.prev, &acts.dpost, &acts.res]);
        Ok(Self { g, specs, layers, acts, m, max_keys, p_add, stream, visits48, visits, slots, shared_hist, pass0, pass0_on, keep_raw, top8, head })
    }

    fn ensure_ffn(&mut self, gpu: &Gpu, li: usize) -> Result<()> {
        let Some(sf) = &mut self.stream else { return Ok(()) };
        if sf.loaded == Some(li) { return Ok(()); }
        if let Some(prev) = sf.loaded {
            if prev != li {
                if let Some(f) = self.specs[prev].ffn.as_mut() {
                    f.gu.raw = Vec::new();
                    f.down.raw = Vec::new();
                }
            }
        }
        let f = self.specs[li].ffn.as_ref().unwrap();
        let (gu_ty, gu_k, dn_ty, dn_k) = { let f = self.specs[li].ffn.as_ref().unwrap(); (f.gu.ty, f.gu.k, f.down.ty, f.down.k) };
        let gu_n = 128 * 2304usize;
        let gu_raw = upload_expert_sliced(gpu, self.g, &format!("blk.{li}.ffn_gate_up_exps.weight"),
            &sf.gu_w, gu_ty, gu_k, gu_n, self.keep_raw)?;
        let dn_raw = upload_expert_sliced(gpu, self.g, &format!("blk.{li}.ffn_down_exps.weight"),
            &sf.dn_w, dn_ty, dn_k, gu_n, self.keep_raw)?;
        // Keep the raw rows only for the 16-token CPU check.
        if self.keep_raw {
            let s = self.specs[li].ffn.as_mut().unwrap();
            s.gu.raw = gu_raw.unwrap();
            s.gu.raw_row_bytes = gu_k / 256 * match gu_ty { 19 => 50, 16 => 66, 17 => 74, _ => 82 };
            s.down.raw = dn_raw.unwrap();
            s.down.raw_row_bytes = dn_k / 64 * if dn_ty == 42 { 18 } else { 36 };
        }
        sf.loaded = Some(li);
        Ok(())
    }

    fn run_layer(&mut self, gpu: &Gpu, li: usize, m: usize, q0: usize, n_keys: usize, timed: bool) -> Result<f64> {
        self.ensure_ffn(gpu, li)?;
        let l = &self.layers[li];
        // SWA layers are allocated at WINDOW_CAP in the 48-visit schedule and
        // append with the ring wrap; the old call passed the global stride and
        // wrote past the window buffer on the validation path.
        let mkeys = (l.kcache.size / (NKV as u64 * 80)) as usize;
        let ring = l.is_swa && mkeys == WINDOW_CAP;
        let mut total = 0.0f64;
        if timed {
            let (_, ms) = gpu.run_timed(|cmd| {
                let count = if li == 0 { 1 } else { 1 + (li - 1) / 6 };
                l.record_mix(gpu, cmd, &self.acts, m, (count + 1) as u32);
                l.record_pre_rest(gpu, cmd, &self.acts, m, q0, mkeys, false, ring, false);
            })?;
            total += ms;
        } else {
            let count = if li == 0 { 1 } else { 1 + (li - 1) / 6 };
            gpu.run(|cmd| {
                l.record_mix(gpu, cmd, &self.acts, m, (count + 1) as u32);
                l.record_pre_rest(gpu, cmd, &self.acts, m, q0, mkeys, false, ring, false);
            })?;
        }
        let nblk = (m + BQ - 1) / BQ;
        if l.is_swa {
            if timed {
                let (_, ms) = gpu.run_timed(|cmd| l.record_attn(gpu, cmd, &self.acts, m, q0, n_keys, 0, nblk, true))?;
                total += ms;
            } else {
                gpu.run(|cmd| l.record_attn(gpu, cmd, &self.acts, m, q0, n_keys, 0, nblk, true))?;
            }
        } else {
            let step = (64 * 16384 / n_keys.max(1)).clamp(1, 64);
            let mut b = 0usize;
            while b < nblk {
                let nb = (nblk - b).min(step);
                let last = b + nb == nblk;
                if timed {
                    let (_, ms) = gpu.run_timed(|cmd| l.record_attn(gpu, cmd, &self.acts, m, q0, n_keys, b, nb, last))?;
                    total += ms;
                } else {
                    gpu.run(|cmd| l.record_attn(gpu, cmd, &self.acts, m, q0, n_keys, b, nb, last))?;
                }
                b += nb;
            }
        }
        if timed {
            let (_, ms) = gpu.run_timed(|cmd| l.record_post(gpu, cmd, &self.acts, m, &self.p_add))?;
            total += ms;
        } else {
            gpu.run(|cmd| l.record_post(gpu, cmd, &self.acts, m, &self.p_add))?;
        }
        let has_ffn = l.p_ffnmix.is_some();
        if has_ffn {
            if timed {
                let (_, ms) = gpu.run_timed(|cmd| l.record_ffn_pre(gpu, cmd, m))?;
                total += ms;
            } else {
                gpu.run(|cmd| l.record_ffn_pre(gpu, cmd, m))?;
            }
            let offs = self.build_groups(gpu, m)?;
            let (eg, ed) = if let Some(sf) = &self.stream {
                let f = self.specs[li].ffn.as_ref().unwrap();
                (sf.gu(f.gu.ty), sf.dn(f.down.ty))
            } else {
                (l.ex_gu.as_ref().unwrap(), l.ex_dn.as_ref().unwrap())
            };
            if timed {
                let (_, ms) = gpu.run_timed(|cmd| l.record_ffn_experts(gpu, cmd, &self.acts, m, &offs, eg, ed, false))?;
                total += ms;
            } else {
                gpu.run(|cmd| l.record_ffn_experts(gpu, cmd, &self.acts, m, &offs, eg, ed, false))?;
            }
        } else {
            let n = (m * 2304 * 4) as u64;
            gpu.run(|cmd| gpu.cmd_copy(cmd, &self.acts.res, 0, &self.acts.prev, 0, n))?;
        }
        if li == 5 || li == 11 || li == 17 {
            let n = (m * 2304 * 4) as u64;
            let bi = (li - 5) / 6;
            let src = if has_ffn { &self.acts.dffnout } else { &self.acts.res };
            gpu.run(|cmd| gpu.cmd_copy(cmd, src, 0, &self.acts.blocks[bi], 0, n))?;
        }
        Ok(total)
    }

    fn run_visit(&mut self, gpu: &Gpu, vi: usize, m: usize, q0: usize, n_keys: usize, timed: bool) -> Result<f64> {
        let li = self.visits[vi].phys;
        if !self.top8 { self.ensure_ffn(gpu, li)?; }
        let v = &self.visits[vi];
        let l = &self.layers[li];
        let is_sg = li == 11 || li == 17;
        let extra = if !v.shared && v.slot != li { self.slots[v.slot - 24].as_ref() } else { None };
        let sh = if v.shared || (is_sg && v.pass == 0) { self.shared_hist[if li == 11 { 0 } else { 1 }].as_ref() } else { None };
        if let Some((hk, hv, hp, hf)) = sh {
            gpu.run(|cmd| {
                gpu.cmd_copy(cmd, hk, 0, &l.hist_k, 0, (3 * NKV_ROWS * 4) as u64);
                gpu.cmd_copy(cmd, hv, 0, &l.hist_v, 0, (3 * NKV_ROWS * 4) as u64);
                gpu.cmd_copy(cmd, hp, 0, &l.hist_post, 0, (3 * 2304 * 4) as u64);
                gpu.cmd_copy(cmd, hf, 0, &l.hist_ffn, 0, (3 * 2304 * 4) as u64);
                gpu.barrier(cmd);
            })?;
        } else if let Some(s) = extra {
            gpu.run(|cmd| {
                gpu.cmd_copy(cmd, &s.hk, 0, &l.hist_k, 0, (3 * NKV_ROWS * 4) as u64);
                gpu.cmd_copy(cmd, &s.hv, 0, &l.hist_v, 0, (3 * NKV_ROWS * 4) as u64);
                gpu.cmd_copy(cmd, &s.hp, 0, &l.hist_post, 0, (3 * 2304 * 4) as u64);
                gpu.cmd_copy(cmd, &s.hf, 0, &l.hist_ffn, 0, (3 * 2304 * 4) as u64);
                gpu.barrier(cmd);
            })?;
            l.rebind_kv(gpu, &self.acts, &s.kc, &s.vc);
        }
        let n = (m * 2304 * 4) as u64;
        if let Some(src) = v.reset_prev {
            let sb = l.state_buf(&self.acts, src);
            gpu.run(|cmd| {
                gpu.cmd_copy(cmd, sb, 0, &self.acts.prev, 0, n);
                gpu.barrier(cmd);
            })?;
        }
        if li > 0 {
            l.rebind_mix(gpu, &self.acts, &v.extras, &self.acts.prev)?;
        }
        let mix_states = (1 + v.extras.len() + 1) as u32;
        let mut total = 0.0f64;
        let stage = |timed: bool, total: &mut f64, f: &dyn Fn(&Gpu, vk::CommandBuffer)| -> Result<()> {
            if timed {
                let (_, ms) = gpu.run_timed(|cmd| f(gpu, cmd))?;
                *total += ms;
            } else {
                gpu.run(|cmd| f(gpu, cmd))?;
            }
            Ok(())
        };
        stage(timed, &mut total, &|g, cmd| {
            l.record_mix(g, cmd, &self.acts, m, mix_states);
        })?;
        if v.pass > 0 {
            let js: &[usize] = &[0, 1, 2];
            for &j in js {
                stage(timed, &mut total, &|g, cmd| l.record_ctrl(g, cmd, &self.acts, m, j, v.pass))?;
            }
        }
        let mkeys = extra.map(|s| (s.kc.size / (NKV as u64 * 80)) as usize)
            .unwrap_or((l.kcache.size / (NKV as u64 * 80)) as usize);
        stage(timed, &mut total, &|g, cmd| {
            l.record_pre_rest(g, cmd, &self.acts, m, q0, mkeys,
                v.pass > 0, l.is_swa && mkeys == WINDOW_CAP, v.shared);
        })?;
        // attention
        let nblk = (m + BQ - 1) / BQ;
        if l.is_swa {
            stage(timed, &mut total, &|g, cmd| l.record_attn(g, cmd, &self.acts, m, q0, n_keys, 0, nblk, true))?;
        } else {
            let step = (64 * 16384 / n_keys.max(1)).clamp(1, 64);
            let mut b = 0usize;
            while b < nblk {
                let nb = (nblk - b).min(step);
                let last = b + nb == nblk;
                stage(timed, &mut total, &|g, cmd| l.record_attn(g, cmd, &self.acts, m, q0, n_keys, b, nb, last))?;
                b += nb;
            }
        }
        stage(timed, &mut total, &|g, cmd| l.record_post(g, cmd, &self.acts, m, &self.p_add))?;
        let has_ffn = l.p_ffnmix.is_some();
        if has_ffn {
            let block_start = li % 6 == 0;
            let prev = if block_start && li > 0 { Some(8usize) } else { None };
            let ns = l.rebind_ffnmix(gpu, &self.acts, &v.extras, prev)?;
            stage(timed, &mut total, &|g, cmd| l.record_ffnmix(g, cmd, m, ns))?;
            if v.pass > 0 {
                stage(timed, &mut total, &|g, cmd| l.record_ctrl(g, cmd, &self.acts, m, 3, v.pass))?;
            }
            stage(timed, &mut total, &|g, cmd| l.record_ffn_after(g, cmd, m))?;
            let offs = self.build_groups(gpu, m)?;
            if self.top8 {
                let mut used = Vec::new();
                for e in 0..128usize { if offs[e + 1] > offs[e] { used.push(e as u32); } }
                if let Some(sf) = &mut self.stream {
                    let f = self.specs[li].ffn.as_ref().unwrap();
                    ensure_top8(gpu, sf, self.g, f, li, &used)?;
                }
            }
            let (eg, ed) = if let Some(sf) = &self.stream {
                let f = self.specs[li].ffn.as_ref().unwrap();
                (sf.gu(f.gu.ty), sf.dn(f.down.ty))
            } else {
                (l.ex_gu.as_ref().unwrap(), l.ex_dn.as_ref().unwrap())
            };
            stage(timed, &mut total, &|g, cmd| l.record_ffn_experts(g, cmd, &self.acts, m, &offs, eg, ed, self.top8))?;
        } else {
            gpu.run(|cmd| gpu.cmd_copy(cmd, &self.acts.res, 0, &self.acts.prev, 0, n))?;
        }
        if m == 1 {
            gpu.run(|cmd| l.record_hist_step(gpu, cmd, &self.acts, v.shared))?;
        }
        if let Some(bo) = v.block_out {
            let src = if has_ffn { &self.acts.dffnout } else { &self.acts.res };
            let dst = l.state_buf(&self.acts, bo);
            gpu.run(|cmd| {
                gpu.cmd_copy(cmd, src, 0, dst, 0, n);
                gpu.barrier(cmd);
            })?;
        }
        if let Some((hk, hv, hp, hf)) = sh {
            if v.shared {
                if v.pass == 2 {
                    gpu.run(|cmd| {
                        gpu.cmd_copy(cmd, &l.hist_post, 0, hp, 0, (3 * 2304 * 4) as u64);
                        gpu.cmd_copy(cmd, &l.hist_ffn, 0, hf, 0, (3 * 2304 * 4) as u64);
                        gpu.barrier(cmd);
                    })?;
                }
            } else if is_sg && v.pass == 0 {
                gpu.run(|cmd| {
                    gpu.cmd_copy(cmd, &l.hist_k, 0, hk, 0, (3 * NKV_ROWS * 4) as u64);
                    gpu.cmd_copy(cmd, &l.hist_v, 0, hv, 0, (3 * NKV_ROWS * 4) as u64);
                    gpu.barrier(cmd);
                })?;
            }
        } else if let Some(s) = extra {
            gpu.run(|cmd| {
                gpu.cmd_copy(cmd, &l.hist_k, 0, &s.hk, 0, (3 * NKV_ROWS * 4) as u64);
                gpu.cmd_copy(cmd, &l.hist_v, 0, &s.hv, 0, (3 * NKV_ROWS * 4) as u64);
                gpu.cmd_copy(cmd, &l.hist_post, 0, &s.hp, 0, (3 * 2304 * 4) as u64);
                gpu.cmd_copy(cmd, &l.hist_ffn, 0, &s.hf, 0, (3 * 2304 * 4) as u64);
                gpu.barrier(cmd);
            })?;
        }
        // Pass 0 owns its own shortconv state. Passes 1/2 overwrite the layer's
        // hist_* scratch, so snapshot pass 0's end-of-chunk history here; the
        // boundary restore (run_chunk / serve record_token) puts it back before
        // the next chunk or token runs pass 0 again.
        if v.pass == 0 && self.pass0_on {
            if let Some(p) = &self.pass0[li] {
                gpu.run(|cmd| {
                    gpu.cmd_copy(cmd, &l.hist_k, 0, &p.hk, 0, (3 * NKV_ROWS * 4) as u64);
                    gpu.cmd_copy(cmd, &l.hist_v, 0, &p.hv, 0, (3 * NKV_ROWS * 4) as u64);
                    gpu.cmd_copy(cmd, &l.hist_post, 0, &p.hp, 0, (3 * 2304 * 4) as u64);
                    gpu.cmd_copy(cmd, &l.hist_ffn, 0, &p.hf, 0, (3 * 2304 * 4) as u64);
                    gpu.barrier(cmd);
                })?;
            }
        }
        // TEMP: per-visit last-rows dump for cross-length consistency checks.
        if let Ok(pref) = std::env::var("INKLING_VISDUMP") {
            let r = match std::env::var("INKLING_VISROW").ok().as_deref() {
                Some("last") => m - 1,
                Some(v) => v.parse::<usize>().unwrap_or(m.saturating_sub(2)).min(m - 1),
                None => m.saturating_sub(2),
            };
            let d = dl_f32(gpu, &self.acts.dattn, m * NQ_ROWS)?;
            std::fs::write(format!("{pref}.v{vi:02}.attn.f32"),
                f32_bytes(&d[r * NQ_ROWS..]))?;
            let pv = dl_f32(gpu, &self.acts.prev, m * 2304)?;
            std::fs::write(format!("{pref}.v{vi:02}.prev.f32"),
                f32_bytes(&pv[r * 2304..]))?;
            let dm = dl_f32(gpu, &self.acts.dmix, m * 3 * 2304)?;
            let mut mb = Vec::new();
            let take = if r + 1 < m { 2 * 2304 } else { 2304 };
            for q in 0..3usize {
                let off = (q * m + r) * 2304;
                mb.extend_from_slice(&dm[off..off + take]);
            }
            std::fs::write(format!("{pref}.v{vi:02}.mix.f32"), f32_bytes(&mb))?;
            let mut dk = dl_f32(gpu, &self.acts.dkc, m * NKV_ROWS)?;
            if wht_on() { wht_rows(&mut dk); }
            std::fs::write(format!("{pref}.v{vi:02}.dkc.f32"),
                f32_bytes(&dk[r * NKV_ROWS..]))?;
            let kb = gpu.download(&l.kcache, l.kcache.size)?;
            let kcap = (l.kcache.size / (NKV as u64 * 80)) as usize;
            let mut slots = Vec::new();
            for key in [r, r + 1] {
                let slot = key % kcap;
                for kv in 0..NKV {
                    slots.extend_from_slice(&kb[(kv * kcap + slot) * 80..(kv * kcap + slot + 1) * 80]);
                }
            }
            std::fs::write(format!("{pref}.v{vi:02}.kv.bin"), &slots)?;
            if vi == 11 {
                let vb = gpu.download(&l.vcache, l.vcache.size)?;                let mut full = Vec::with_capacity(2 * m * NKV * 80);
                for key in 0..m {
                    let slot = key % kcap;
                    for kv in 0..NKV {
                        full.extend_from_slice(&kb[(kv * kcap + slot) * 80..(kv * kcap + slot + 1) * 80]);
                    }
                }
                for key in 0..m {
                    let slot = key % kcap;
                    for kv in 0..NKV {
                        full.extend_from_slice(&vb[(kv * kcap + slot) * 80..(kv * kcap + slot + 1) * 80]);
                    }
                }
                std::fs::write(format!("{pref}.v{vi:02}.kvfull.bin"), &full)?;
                let mut dv = dl_f32(gpu, &self.acts.dvr, m * NKV_ROWS)?;
                if wht_on() { wht_rows(&mut dv); }
                std::fs::write(format!("{pref}.v{vi:02}.dk_first.f32"),
                    f32_bytes(&dk[0..4 * NKV_ROWS]))?;
                std::fs::write(format!("{pref}.v{vi:02}.dv_first.f32"),
                    f32_bytes(&dv[0..4 * NKV_ROWS]))?;
                let dkraw = dl_f32(gpu, &self.acts.dk, m * NKV_ROWS)?;
                std::fs::write(format!("{pref}.v{vi:02}.dkraw_first.f32"),
                    f32_bytes(&dkraw[0..4 * NKV_ROWS]))?;
                let nk = dl_f32(gpu, &self.acts.dnk, m * 2304)?;
                std::fs::write(format!("{pref}.v{vi:02}.dnk_first.f32"),
                    f32_bytes(&nk[0..4 * 2304]))?;
                let dynk = dl_f32(gpu, &self.acts.ddynk, m * 4 * NKV)?;
                std::fs::write(format!("{pref}.v{vi:02}.dynk_first.f32"),
                    f32_bytes(&dynk[0..4 * 4 * NKV]))?;
                let pm = dl_f32(gpu, &self.acts.dmix, m * 3 * 2304)?;
                let mut mf = Vec::new();
                for q in 0..3usize {
                    let off = q * m * 2304;
                    mf.extend_from_slice(&pm[off..off + 4 * 2304]);
                }
                std::fs::write(format!("{pref}.v{vi:02}.mix_first.f32"), f32_bytes(&mf))?;
                let mut q = dl_f32(gpu, &self.acts.dqc, m * NQ_ROWS)?;
                if wht_on() { wht_rows(&mut q); }
                let rr = dl_f32(gpu, &self.acts.drc, m * NREL_ROWS)?;
                let ss = dl_f32(gpu, &self.acts.dsink, m * NH)?;
                std::fs::write(format!("{pref}.v{vi:02}.q.f32"), f32_bytes(&q[r * NQ_ROWS..]))?;
                std::fs::write(format!("{pref}.v{vi:02}.r.f32"), f32_bytes(&rr[r * NREL_ROWS..]))?;
                std::fs::write(format!("{pref}.v{vi:02}.sink.f32"), f32_bytes(&ss[r * NH..]))?;
            }
        }
        Ok(total)
    }

    fn build_groups(&self, gpu: &Gpu, m: usize) -> Result<Vec<u32>> {
        let ids = bytes_to_u32(&gpu.download(&self.acts.dids, (m * 8 * 4) as u64)?);
        let ew = bytes_to_f32(&gpu.download(&self.acts.deffw, (m * 8 * 4) as u64)?);
        let gw = bytes_to_f32(&gpu.download(&self.acts.dguw, (m * 8 * 4) as u64)?);
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); 128];
        for t in 0..m {
            for r in 0..8usize {
                lists[ids[t * 8 + r] as usize].push((t * 8 + r) as u32);
            }
        }
        let mut idx = Vec::with_capacity(m * 8);
        let mut ewg = Vec::with_capacity(m * 8);
        let mut gwg = Vec::with_capacity(m * 8);
        let mut offs = vec![0u32; 129];
        for e in 0..128usize {
            offs[e + 1] = offs[e] + lists[e].len() as u32;
            for slot in &lists[e] {
                idx.push(slot / 8);
                ewg.push(ew[*slot as usize]);
                gwg.push(gw[*slot as usize]);
            }
        }
        gpu.upload(&self.acts.didx, bytemuck::cast_slice(&idx))?;
        gpu.upload(&self.acts.dewg, bytemuck::cast_slice(&ewg))?;
        gpu.upload(&self.acts.dguwg, bytemuck::cast_slice(&gwg))?;
        gpu.upload(&self.acts.doffs, bytemuck::cast_slice(&offs))?;
        Ok(offs)
    }

    fn run_chunk(&mut self, gpu: &Gpu, m: usize, q0: usize, n_keys: usize, timed: bool) -> Result<f64> {
        let mut total = 0.0;
        if self.visits48 {
            for vi in 0..self.visits.len() {
                total += self.run_visit(gpu, vi, m, q0, n_keys, timed)?;
            }
            // Passes 1/2 leave their own history in the layer scratch. The next
            // chunk (or serve token) must start pass 0 from pass 0's end state.
            for li in 6..18usize {
                if !self.pass0_on || li == 11 || li == 17 { continue; }
                if let Some(p) = &self.pass0[li] {
                    let l = &self.layers[li];
                    gpu.run(|cmd| {
                        gpu.cmd_copy(cmd, &p.hk, 0, &l.hist_k, 0, (3 * NKV_ROWS * 4) as u64);
                        gpu.cmd_copy(cmd, &p.hv, 0, &l.hist_v, 0, (3 * NKV_ROWS * 4) as u64);
                        gpu.cmd_copy(cmd, &p.hp, 0, &l.hist_post, 0, (3 * 2304 * 4) as u64);
                        gpu.cmd_copy(cmd, &p.hf, 0, &l.hist_ffn, 0, (3 * 2304 * 4) as u64);
                        gpu.barrier(cmd);
                    })?;
                }
            }
        } else {
            for li in 0..self.layers.len() {
                total += self.run_layer(gpu, li, m, q0, n_keys, timed)?;
            }
        }
        Ok(total)
    }

    fn zero_state(&self, gpu: &Gpu, m: usize) -> Result<()> {
        let n = (m * 2304 * 4) as u64;
        gpu.upload(&self.acts.prev, &vec![0u8; n as usize])?;
        for b in &self.acts.blocks {
            gpu.upload(b, &vec![0u8; n as usize])?;
        }
        Ok(())
    }

    fn clear_hist(&self, gpu: &Gpu) -> Result<()> {
        for l in &self.layers {
            gpu.upload(&l.hist_k, &vec![0u8; 3 * NKV_ROWS * 4])?;
            gpu.upload(&l.hist_v, &vec![0u8; 3 * NKV_ROWS * 4])?;
            gpu.upload(&l.hist_post, &vec![0u8; 3 * 2304 * 4])?;
            gpu.upload(&l.hist_ffn, &vec![0u8; 3 * 2304 * 4])?;
        }
        for s in self.slots.iter().flatten() {
            gpu.upload(&s.hk, &vec![0u8; 3 * NKV_ROWS * 4])?;
            gpu.upload(&s.hv, &vec![0u8; 3 * NKV_ROWS * 4])?;
            gpu.upload(&s.hp, &vec![0u8; 3 * 2304 * 4])?;
            gpu.upload(&s.hf, &vec![0u8; 3 * 2304 * 4])?;
        }
        for (hk, hv, hp, hf) in self.shared_hist.iter().flatten() {
            gpu.upload(hk, &vec![0u8; 3 * NKV_ROWS * 4])?;
            gpu.upload(hv, &vec![0u8; 3 * NKV_ROWS * 4])?;
            gpu.upload(hp, &vec![0u8; 3 * 2304 * 4])?;
            gpu.upload(hf, &vec![0u8; 3 * 2304 * 4])?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- CPU reference chain

#[derive(Default)]
struct CpuStages {
    mix: Vec<f32>,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    norm_v: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    r: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
    qc: Vec<f32>,
    rc: Vec<f32>,
    kc: Vec<f32>,
    vr: Vec<f32>,
    attn: Vec<f32>,
    gated: Vec<f32>,
    o: Vec<f32>,
    post: Vec<f32>,
    out: Vec<f32>,
    ffin: Vec<f32>,
    ffn_norm: Vec<f32>,
    flogits: Vec<f32>,
    fids: Vec<u32>,
    fw: Vec<f32>,
    fmoe: Vec<f32>,
    fmoe2: Vec<f32>,
    kcache: Vec<u8>,
    vcache: Vec<u8>,
}

struct CpuCtrl<'a> {
    pass: i32,
    bank_a: Vec<f32>,
    bank_b: Vec<f32>,
    msg_query: &'a Mat,
    ctrl: &'a [CtrlSpec; 4],
}

struct CpuVisit<'a> {
    extras: &'a [Vec<f32>],
    prev: &'a [f32],
    ffn_prev: Option<&'a [f32]>,
    ctrl: Option<&'a CpuCtrl<'a>>,
    shared_kv: Option<(&'a [u8], &'a [u8])>,
}

fn cpu_apply_ctrl(cur: &[f32], msg: &[f32], cs: &CtrlSpec, eps: f32) -> Vec<f32> {
    let n = cur.len();
    let mut n2 = 0.0f64;
    for i in 0..n {
        n2 += (cur[i] as f64) * (cur[i] as f64) + (msg[i] as f64) * (msg[i] as f64);
    }
    let inv = 1.0 / (n2 / (2.0 * n as f64) + eps as f64).sqrt();
    let mut d = vec![0.0f32; 64];
    for r in 0..64 {
        d[r] = (cs.down_cur.cpu_dot(r, cur) + cs.down_msg.cpu_dot(r, msg)) as f32;
    }
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let g = (inv * cs.gain.cpu_dot(i, &d)).tanh();
        let f = (inv * cs.forget.cpu_dot(i, &d)).tanh();
        out[i] = (cur[i] as f64 - f * cur[i] as f64 + g * msg[i] as f64) as f32;
    }
    out
}

fn cpu_chain(
    specs: &[Spec], xs: &[Vec<f32>], m: usize, eps: f32, cap_q: f32, cap_r: f32,
    prevs: &[Vec<f32>], blocks: &[Vec<Vec<f32>>], off: usize, true_block_mix: bool,
    visit: Option<&CpuVisit>,
) -> Vec<CpuStages> {
    let mut out = Vec::new();
    for (i, sp) in specs.iter().enumerate() {
        let li = off + i;
        let mut st = CpuStages::default();
        let mut hk = vec![0.0f32; 3 * NKV_ROWS];
        let mut hv = vec![0.0f32; 3 * NKV_ROWS];
        let mut hp = vec![0.0f32; 3 * 2304];
        let mut hpf = vec![0.0f32; 3 * 2304];
        let shared_kv = visit.and_then(|v| v.shared_kv);
        let mut cache_k = match shared_kv { Some((k, _)) => k.to_vec(), None => vec![0u8; NKV * m * 80] };
        let mut cache_v = match shared_kv { Some((_, v)) => v.to_vec(), None => vec![0u8; NKV * m * 80] };
        let mut mix_planes: Vec<Vec<f32>> = vec![Vec::new(); sp.nq];
        for t in 0..m {
            let mut planes: Vec<Vec<f32>> = if let Some(vs) = visit {
                if li == 0 {
                    vec![xs[t].clone()]
                } else {
                    let mut states = vec![xs[t].clone()];
                    states.push(vs.prev[t * 2304..(t + 1) * 2304].to_vec());
                    for e in vs.extras {
                        states.push(e[t * 2304..(t + 1) * 2304].to_vec());
                    }
                    (0..sp.nq).map(|q| {
                        let qv = &sp.resq.as_ref().unwrap()[q * 2304..(q + 1) * 2304];
                        depth_mix_cpu(&states, qv, eps)
                    }).collect()
                }
            } else if li == 0 {
                vec![xs[t].clone()]
            } else {
                let count = if li == 0 { 1 } else { 1 + (li - 1) / 6 };
                // blocks[0] is x0; the GPU mix binds x0 + b1..b3 + prev.
                let mut states: Vec<Vec<f32>> = blocks.iter().take(count).map(|b| b[t].clone()).collect();
                states.push(prevs[i][t * 2304..(t + 1) * 2304].to_vec());
                (0..sp.nq).map(|q| {
                    let qv = &sp.resq.as_ref().unwrap()[q * 2304..(q + 1) * 2304];
                    depth_mix_cpu(&states, qv, eps)
                }).collect()
            };
            // SWA mixes one plane and every control starts from it, so Q, K and
            // V each carry their own controlled copy (llama inkling2.cpp:326,333).
            if sp.is_swa {
                let p0 = planes[0].clone();
                planes = vec![p0.clone(), p0.clone(), p0];
            }
            if let Some(vs) = visit {
                if let Some(cs) = vs.ctrl {
                    if cs.pass > 0 && li > 0 {
                        let js = planes.len();
                        let ba = &cs.bank_a[t * 2304..(t + 1) * 2304];
                        let bb = &cs.bank_b[t * 2304..(t + 1) * 2304];
                        for j in 0..js {
                            let qv: Vec<f32> = cs.msg_query.raw[j * 2304 * 4..(j + 1) * 2304 * 4]
                                .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                            let msg = depth_mix_cpu(&[ba.to_vec(), bb.to_vec()], &qv, eps);
                            planes[j] = cpu_apply_ctrl(&planes[j], &msg, &cs.ctrl[j], eps);
                        }
                    }
                }
            }
            let nq = rms_norm(&planes[0], &sp.norm_q, eps);
            let shared = shared_kv.is_some();
            let nk = if shared { Vec::new() } else { rms_norm(&planes[1], &sp.norm_k, eps) };
            let nv = if shared { Vec::new() } else { rms_norm(&planes[2], &sp.norm_v, eps) };
            let q: Vec<f32> = (0..NQ_ROWS).map(|r| sp.q.cpu_dot(r, &nq) as f32).collect();
            let rv: Vec<f32> = (0..NREL_ROWS).map(|r| sp.rel.cpu_dot(r, &nq) as f32).collect();
            let sv: Vec<f32> = (0..NH).map(|r| sp.sink.cpu_dot(r, &nq) as f32).collect();
            let gv: Vec<f32> = (0..NQ_ROWS).map(|r| sp.gate.cpu_dot(r, &nq) as f32).collect();
            let mut qc = head_clip(&q, Some(&sp.q_clip), NH, HD, cap_q);
            if wht_on() { wht_rows(&mut qc); }
            let rc = head_clip(&rv, Some(&sp.r_clip), NH, NREL, cap_r);
            let (k, v, dk, dv, kconv, vconv, kclip, vr, kq, vq) = if shared {
                (Vec::new(), Vec::new(), None, None, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            } else {
                let k: Vec<f32> = (0..NKV_ROWS).map(|r| sp.k.cpu_dot(r, &nk) as f32).collect();
                let v: Vec<f32> = (0..NKV_ROWS).map(|r| sp.v.cpu_dot(r, &nv) as f32).collect();
                let dk: Option<Vec<f32>> = sp.dynk.as_ref().map(|mm| (0..4 * NKV).map(|r| mm.cpu_dot(r, &nk) as f32).collect());
                let dv: Option<Vec<f32>> = sp.dynv.as_ref().map(|mm| (0..4 * NKV).map(|r| mm.cpu_dot(r, &nv) as f32).collect());
                let inv = if sp.is_swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 };
                let kconv = conv_step(&k, &sp.k_conv, &mut hk, NKV_ROWS, NKV, inv, dk.as_deref());
                let vconv = conv_step(&v, &sp.v_conv, &mut hv, NKV_ROWS, NKV, inv, dv.as_deref());
                let mut kclip = head_clip(&kconv, None, NKV, HD, cap_q);
                let mut vr = rms_head(&vconv, NKV, HD, eps);
                if wht_on() {
                    wht_rows(&mut kclip);
                    wht_rows(&mut vr);
                }
                let kq = q4_quantize(&kclip);
                let vq = q4_quantize(&vr);
                (k, v, dk, dv, kconv, vconv, kclip, vr, kq, vq)
            };
            if !shared {
                for kvh in 0..NKV {
                    for blk in 0..4 {
                        let src = (kvh * 4 + blk) * 20;
                        let dst = ((kvh * m + t) * 4 + blk) * 20;
                        cache_k[dst..dst + 20].copy_from_slice(&kq[src..src + 20]);
                        cache_v[dst..dst + 20].copy_from_slice(&vq[src..src + 20]);
                    }
                }
            }
            let tau = tau_of(t, if sp.is_swa { 0.0 } else { TAU_ALPHA });
            let mut attn = vec![0.0f64; NQ_ROWS];
            for h in 0..NH {
                let kvh = h / (NH / NKV);
                let mut scores = Vec::new();
                let mut keys = Vec::new();
                for s in 0..=t {
                    let d = t - s;
                    if sp.window() > 0 && d >= sp.window() as usize { continue; }
                    let kvec = decode_key(&cache_k, kvh, m, s);
                    let mut sc = 0.0f64;
                    for c in 0..HD { sc += qc[h * HD + c] as f64 * kvec[c] as f64; }
                    sc *= 1.0 / (HD as f64).sqrt();
                    let dd = d.min(EXTENT as usize);
                    if dd < EXTENT as usize {
                        for j in 0..NREL { sc += sp.rel_bias[j + NREL * dd] as f64 * rc[h * NREL + j] as f64; }
                    }
                    scores.push(sc * tau);
                    keys.push(s);
                }
                let mx = scores.iter().fold(sv[h] as f64, |a, b| a.max(*b));
                let mut den = (sv[h] as f64 - mx).exp();
                for s in &scores { den += (s - mx).exp(); }
                for (i, s) in scores.iter().enumerate() {
                    let p = (s - mx).exp() / den;
                    let vvec = decode_key(&cache_v, kvh, m, keys[i]);
                    for c in 0..HD { attn[h * HD + c] += p * vvec[c] as f64; }
                }
            }
            let attn32: Vec<f32> = attn.iter().map(|v| *v as f32).collect();
            let mut attn_out = attn32.clone();
            if wht_on() { wht_rows(&mut attn_out); }
            let gated: Vec<f32> = attn_out.iter().zip(gv.iter()).map(|(&a, &g)| (a as f64 * sigmoid(g as f64)) as f32).collect();
            let o: Vec<f32> = (0..2304).map(|r| sp.o.cpu_dot(r, &gated) as f32).collect();
            let post = conv_step(&o, &sp.post_conv, &mut hp, 2304, 0, 1.0 / 5.0f32.sqrt(), None);
            let pin = &prevs[i][t * 2304..(t + 1) * 2304];
            let res: Vec<f32> = if li % 6 == 0 { post.clone() } else { post.iter().zip(pin.iter()).map(|(&a, &b)| a + b).collect() };
            let mut layerout = res.clone();
            if let Some(f) = &sp.ffn {
                let count = if li == 0 { 1 } else { 1 + (li - 1) / 6 };
                let mut states: Vec<Vec<f32>> = if let Some(vs) = visit {
                    let mut s = vec![xs[t].clone()];
                    for e in vs.extras { s.push(e[t * 2304..(t + 1) * 2304].to_vec()); }
                    if let Some(fp) = vs.ffn_prev { s.push(fp[t * 2304..(t + 1) * 2304].to_vec()); }
                    s
                } else {
                    let mut s: Vec<Vec<f32>> = blocks.iter().take(count).map(|b| b[t].clone()).collect();
                    if true_block_mix && li % 6 == 0 && li > 0 {
                        s.push(prevs[i][t * 2304..(t + 1) * 2304].to_vec());
                    }
                    s
                };
                states.push(res.clone());
                let mut dfin = depth_mix_cpu(&states, &f.resq, eps);
                if let Some(vs) = visit {
                    if let Some(cs) = vs.ctrl {
                        if cs.pass > 0 {
                            let ba = &cs.bank_a[t * 2304..(t + 1) * 2304];
                            let bb = &cs.bank_b[t * 2304..(t + 1) * 2304];
                            let qv: Vec<f32> = cs.msg_query.raw[3 * 2304 * 4..4 * 2304 * 4]
                                .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                            let msg = depth_mix_cpu(&[ba.to_vec(), bb.to_vec()], &qv, eps);
                            dfin = cpu_apply_ctrl(&dfin, &msg, &cs.ctrl[3], eps);
                        }
                    }
                }
                let dfn = rms_norm(&dfin, &f.norm, eps);
                let mut logits = vec![0.0f64; 128];
                for r in 0..128 {
                    logits[r] = f.router.cpu_dot(r, &dfn);
                }
                let selv: Vec<f64> = logits.iter().zip(f.bias.iter()).map(|(&l, &b)| sigmoid(l) + b as f64).collect();
                let mut order: Vec<usize> = (0..128).collect();
                order.sort_by(|&a, &b| selv[b].partial_cmp(&selv[a]).unwrap().then(a.cmp(&b)));
                let ids = &order[..8];
                let raw: Vec<f64> = ids.iter().map(|&e| sigmoid(logits[e])).collect();
                let sum: f64 = raw.iter().sum();
                let wts: Vec<f32> = raw.iter().map(|v| (v / sum * 8.0) as f32).collect();
                let mut moe = vec![0.0f64; 2304];
                for (ei, &e) in ids.iter().enumerate() {
                    let eff = wts[ei] as f64 * f.down_scale[e] as f64;
                    let gs = f.gu_scale[e] as f64;
                    let mut act = vec![0.0f32; 1152];
                    for r in 0..1152 {
                        let g = f.gu.cpu_dot_at(e * f.gu_raw_expert_bytes, r, &dfn) * gs;
                        let u = f.gu.cpu_dot_at(e * f.gu_raw_expert_bytes, r + 1152, &dfn) * gs;
                        let a = 4.0 * (g / 4.0).tanh() * sigmoid(g);
                        let b = 25.0 * (u / 25.0).tanh();
                        act[r] = (a * b) as f32;
                    }
                    for r in 0..2304 {
                        moe[r] += eff * f.down.cpu_dot_at(e * f.down_raw_expert_bytes, r, &act);
                    }
                }
                let moe32: Vec<f32> = moe.iter().map(|v| *v as f32).collect();
                let moe2 = conv_step(&moe32, &f.post, &mut hpf, 2304, 0, 1.0 / 5.0f32.sqrt(), None);
                layerout = res.iter().zip(moe2.iter()).map(|(&a, &b)| a + b).collect();
                st.ffin.extend_from_slice(&dfin);
                st.ffn_norm.extend_from_slice(&dfn);
                st.flogits.extend_from_slice(&logits.iter().map(|v| *v as f32).collect::<Vec<_>>());
                st.fids.extend_from_slice(ids.iter().map(|&v| v as u32).collect::<Vec<_>>().as_slice());
                let effw: Vec<f32> = ids.iter().enumerate().map(|(ei, &e)| wts[ei] * f.down_scale[e]).collect();
                st.fw.extend_from_slice(&effw);
                st.fmoe.extend_from_slice(&moe32);
                st.fmoe2.extend_from_slice(&moe2);
            }

            for q in 0..sp.nq {
                mix_planes[q].extend_from_slice(&planes[q]);
            }
            st.norm_q.extend_from_slice(&nq);
            st.norm_k.extend_from_slice(&nk);
            st.norm_v.extend_from_slice(&nv);
            st.q.extend_from_slice(&q);
            st.k.extend_from_slice(&k);
            st.v.extend_from_slice(&v);
            st.r.extend_from_slice(&rv);
            st.sink.extend_from_slice(&sv);
            st.gate.extend_from_slice(&gv);
            st.qc.extend_from_slice(&qc);
            st.rc.extend_from_slice(&rc);
            st.kc.extend_from_slice(&kclip);
            st.vr.extend_from_slice(&vr);
            st.attn.extend_from_slice(&attn32);
            st.gated.extend_from_slice(&gated);
            st.o.extend_from_slice(&o);
            st.post.extend_from_slice(&post);
            st.out.extend_from_slice(&layerout);
        }
        st.mix = mix_planes.concat();
        st.kcache = cache_k;
        st.vcache = cache_v;
        out.push(st);
    }
    out
}

impl Spec {
    fn window(&self) -> u32 { if self.is_swa { SWA } else { 0 } }
}

// ---------------------------------------------------------------- GPU capture

#[derive(Default)]
struct GpuStages {
    prev: Vec<f32>,
    ffin: Vec<f32>,
    ffn_norm: Vec<f32>,
    flogits: Vec<f32>,
    fids: Vec<u32>,
    fw: Vec<f32>,
    fmoe: Vec<f32>,
    fmoe2: Vec<f32>,
    mix: Vec<f32>,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    norm_v: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    r: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
    qc: Vec<f32>,
    rc: Vec<f32>,
    kc: Vec<f32>,
    vr: Vec<f32>,
    attn: Vec<f32>,
    gated: Vec<f32>,
    o: Vec<f32>,
    post: Vec<f32>,
    out: Vec<f32>,
    kcache: Vec<u8>,
    vcache: Vec<u8>,
}

fn dl_f32(gpu: &Gpu, b: &Buf, n: usize) -> Result<Vec<f32>> {
    Ok(bytes_to_f32(&gpu.download_range(b, 0, (n * 4) as u64)?))
}

fn capture_layer(gpu: &Gpu, chain: &Chain, li: usize, m: usize) -> Result<GpuStages> {
    let a = &chain.acts;
    let l = &chain.layers[li];
    let nq = if l.is_swa { 1 } else { 3 };
    let mut s = GpuStages::default();
    s.prev = dl_f32(gpu, &a.prev, m * 2304)?;
    if li > 0 {
        s.mix = dl_f32(gpu, &a.dmix, nq * m * 2304)?;
    }
    s.norm_q = dl_f32(gpu, &a.dnq, m * 2304)?;
    s.norm_k = dl_f32(gpu, &a.dnk, m * 2304)?;
    s.norm_v = dl_f32(gpu, &a.dnv, m * 2304)?;
    s.q = dl_f32(gpu, &a.dq, m * NQ_ROWS)?;
    s.k = dl_f32(gpu, &a.dk, m * NKV_ROWS)?;
    s.v = dl_f32(gpu, &a.dv, m * NKV_ROWS)?;
    s.r = dl_f32(gpu, &a.dr, m * NREL_ROWS)?;
    s.sink = dl_f32(gpu, &a.dsink, m * NH)?;
    s.gate = dl_f32(gpu, &a.dgate, m * NQ_ROWS)?;
    s.qc = dl_f32(gpu, &a.dqc, m * NQ_ROWS)?;
    s.rc = dl_f32(gpu, &a.drc, m * NREL_ROWS)?;
    s.kc = dl_f32(gpu, &a.dkc, m * NKV_ROWS)?;
    s.vr = dl_f32(gpu, &a.dvr, m * NKV_ROWS)?;
    s.attn = dl_f32(gpu, &a.dattn, m * NQ_ROWS)?;
    s.gated = dl_f32(gpu, &a.dgated, m * NQ_ROWS)?;
    s.o = dl_f32(gpu, &a.do_, m * 2304)?;
    s.post = dl_f32(gpu, &a.dpost, m * 2304)?;
    if l.p_ffnmix.is_some() {
        s.ffin = dl_f32(gpu, &a.dfin, m * 2304)?;
        s.ffn_norm = dl_f32(gpu, &a.dfn, m * 2304)?;
        s.flogits = dl_f32(gpu, &a.dlogits, m * 128)?;
        s.fids = bytes_to_u32(&gpu.download(&a.dids, (m * 8 * 4) as u64)?);
        s.fw = dl_f32(gpu, &a.deffw, m * 8)?;
        s.fmoe = dl_f32(gpu, &a.dmoe, m * 2304)?;
        s.fmoe2 = dl_f32(gpu, &a.dmoe2, m * 2304)?;
        s.out = dl_f32(gpu, &a.dffnout, m * 2304)?;
    } else {
        s.out = dl_f32(gpu, &a.res, m * 2304)?;
    }
    let kb = gpu.download(&l.kcache, l.kcache.size)?;
    let vb = gpu.download(&l.vcache, l.vcache.size)?;
    s.kcache = compact_kv(&kb, m, (l.kcache.size / (NKV as u64 * 80)) as usize);
    s.vcache = compact_kv(&vb, m, (l.kcache.size / (NKV as u64 * 80)) as usize);
    Ok(s)
}

fn chain_diff(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    let w64: Vec<f64> = want.iter().map(|v| *v as f64).collect();
    diff(got, &w64)
}

fn src_k(cache: &[u8], kv: usize, t: usize, i: usize) -> u8 {
    cache[(kv * 16 + t) * 80 + i]
}

fn compare_chains(gpu_st: &[GpuStages], cpu_st: &[CpuStages], specs: &[Spec]) -> usize {
    let mut fail = 0usize;
    for (li, (g, c)) in gpu_st.iter().zip(cpu_st.iter()).enumerate() {
        let mut worst = 0.0f64;
        let mut worst_name = "";
        let mut rows: Vec<(&str, &[f32], &[f32])> = vec![
            ("Q", &g.q, &c.q), ("K", &g.k, &c.k), ("V", &g.v, &c.v),
            ("R", &g.r, &c.r), ("sink", &g.sink, &c.sink), ("gate", &g.gate, &c.gate),
            ("Qclip", &g.qc, &c.qc), ("Rclip", &g.rc, &c.rc),
            ("Kconv", &g.kc, &c.kc), ("Vrms", &g.vr, &c.vr),
            ("attn", &g.attn, &c.attn), ("gated", &g.gated, &c.gated),
            ("O", &g.o, &c.o), ("post", &g.post, &c.post), ("out", &g.out, &c.out),
        ];
        if li > 0 { rows.push(("mix", &g.mix, &c.mix)); }
        if !g.ffin.is_empty() {
            rows.push(("ffin", &g.ffin, &c.ffin));
            rows.push(("ffn_norm", &g.ffn_norm, &c.ffn_norm));
            rows.push(("flogits", &g.flogits, &c.flogits));
            rows.push(("fmoe", &g.fmoe, &c.fmoe));
            rows.push(("fmoe2", &g.fmoe2, &c.fmoe2));
        }
        for (name, a, b) in rows {
            let (ma, rel, cos) = chain_diff(a, b);
            if ma > worst { worst = ma; worst_name = name; }
            let tol = if name == "attn" || name == "gated" { 2e-3 } else { 1e-3 };
            if ma > tol || cos < 0.9995 {
                println!("  blk.{li} {name:<6} n={:<6} max_abs={:.3e} rel={:.3e} cos={:.9}  FAIL", a.len(), ma, rel, cos);
                fail += 1;
            }
        }
        // Attention kernel vs f64 over the GPU's own q4 cache.
        let want_attn = cpu_attention_rows(
            &g.qc, &g.rc, &g.sink, &g.kcache, &g.vcache, 16, 0, 16,
            if li % 6 == 5 { 0 } else { SWA }, if li % 6 == 5 { TAU_ALPHA } else { 0.0 },
            &specs[li].rel_bias,
        );
        let (aa, arel, acos) = chain_diff(&g.attn, &want_attn);
        println!("  blk.{li:<2} attn self-check max_abs={:.3e} rel={:.3e} cos={:.9}", aa, arel, acos);
        if aa > 5e-4 { fail += 1; }

        // q4 bytes for the first m keys
        let mut bad = 0usize;
        let mut quant_bad = 0usize;
        for kv in 0..NKV {
            let src = &g.kcache[kv * 16 * 80..(kv + 1) * 16 * 80];
            let dst = &c.kcache[kv * 16 * 80..(kv + 1) * 16 * 80];
            for i in 0..16 * 80 { if src[i] != dst[i] { bad += 1; } }
            let src = &g.vcache[kv * 16 * 80..(kv + 1) * 16 * 80];
            let dst = &c.vcache[kv * 16 * 80..(kv + 1) * 16 * 80];
            for i in 0..16 * 80 { if src[i] != dst[i] { bad += 1; } }
            // quantizer: GPU cache vs q4 of the GPU pre-cache vectors
            for t in 0..16 {
                let gk = q4_quantize(&g.kc[t * NKV_ROWS + kv * HD..t * NKV_ROWS + (kv + 1) * HD]);
                let gv = q4_quantize(&g.vr[t * NKV_ROWS + kv * HD..t * NKV_ROWS + (kv + 1) * HD]);
                for i in 0..80 {
                    if src_k(&g.kcache, kv, t, i) != gk[i] { quant_bad += 1; }
                    if src_k(&g.vcache, kv, t, i) != gv[i] { quant_bad += 1; }
                }
            }
        }
        if bad != 0 { println!("  blk.{li} q4 bytes vs CPU pipeline mismatches={bad}", ); }
        if !g.fids.is_empty() {
            let mut idbad = 0usize;
            for i in 0..g.fids.len() { if g.fids[i] != c.fids[i] { idbad += 1; } }
            let (wa,_,wc) = chain_diff(&g.fw, &c.fw);
            println!("  blk.{li} MoE ids mismatches={idbad} weight_max={:.3e} cos={:.9}", wa, wc);
            if idbad != 0 || wa > 1e-3 { fail += 1; }
        }
        if quant_bad != 0 { println!("  blk.{li} q4 quantizer mismatches={quant_bad}  FAIL"); fail += 1; }
        println!("  blk.{li:<2} worst {:<6} max_abs={:.3e}", worst_name, worst);
    }
    fail
}

fn emb_row(b: &[u8]) -> Vec<f32> {
    const IQ4NL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let mut emb = vec![0.0f32; 2304];
    for s in 0..2304 / 256 {
        let b = &b[s * 136..(s + 1) * 136];
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
        let sh = u16::from_le_bytes([b[2], b[3]]);
        for ib in 0..8 {
            let sl = b[4 + ib / 2];
            let ls = (((sl >> (4 * (ib % 2))) & 0xF) as u32) | ((((sh >> (2 * ib)) & 3) as u32) << 4);
            let dl = d * (ls as f64 - 32.0);
            for j in 0..16 {
                let qq = b[8 + ib * 16 + j];
                emb[s * 256 + ib * 32 + j] = (dl * IQ4NL[(qq & 0xF) as usize] as f64) as f32;
                emb[s * 256 + ib * 32 + 16 + j] = (dl * IQ4NL[(qq >> 4) as usize] as f64) as f32;
            }
        }
    }
    emb
}

fn load_x(g: &Gguf, t_embd: &gguf::TensorInfo, tok_norm: &[f32], token0: usize, n: usize, eps: f32) -> Result<Vec<f32>> {
    let row_bytes = t_embd.ne(0) as usize / 256 * 136;
    let vocab = (t_embd.n_elements() / t_embd.ne(0)) as usize;
    let mut raw = Vec::with_capacity(n * row_bytes);
    let mut got = 0usize;
    while got < n {
        let row = (token0 + got) % vocab;
        let take = (n - got).min(vocab - row);
        let seg = g.read_rows(t_embd, row as u64, take as u64)
            .with_context(|| format!("token_embd rows {row}+{take} of {vocab}"))?;
        raw.extend_from_slice(&seg);
        got += take;
    }
    let mut xs = Vec::with_capacity(n * 2304);
    for t in 0..n {
        let base = t * row_bytes;
        xs.extend(rms_norm(&emb_row(&raw[base..base + row_bytes]), tok_norm, eps));
    }
    Ok(xs)
}

fn load_x_ids(g: &Gguf, t_embd: &gguf::TensorInfo, tok_norm: &[f32], ids: &[u32], eps: f32) -> Result<Vec<f32>> {
    let row_bytes = t_embd.ne(0) as usize / 256 * 136;
    let mut xs = Vec::with_capacity(ids.len() * 2304);
    for &id in ids {
        let raw = g.read_rows(t_embd, id as u64, 1)
            .with_context(|| format!("token_embd id {id}"))?;
        xs.extend(rms_norm(&emb_row(&raw[..row_bytes]), tok_norm, eps));
    }
    Ok(xs)
}

// ---------------------------------------------------------------- checkpoint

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

fn bytes_to_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn fnv1a(b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &v in b { h ^= v as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}

fn save_parts(gpu: &Gpu, dir: &std::path::Path, name: &str, parts: &[&Buf]) -> Result<usize> {
    let mut payload = Vec::new();
    for b in parts {
        payload.extend_from_slice(&gpu.download(b, b.size)?);
    }
    let mut h = vec![0u8; 32];
    h[0..8].copy_from_slice(b"INKP48\0\0");
    h[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    h[16..24].copy_from_slice(&fnv1a(&payload).to_le_bytes());
    // bytes 24..28: KV basis. 1 = K/V were written through the 128-point
    // Hadamard rotation (head_norm_rot) and MUST be read that way; 0 = legacy.
    h[24..28].copy_from_slice(&(wht_on() as u32).to_le_bytes());
    let f = File::create(dir.join(name))?;
    let mut w = BufWriter::new(f);
    w.write_all(&h)?;
    w.write_all(&payload)?;
    w.flush()?;
    Ok(payload.len())
}

fn load_parts(gpu: &Gpu, dir: &std::path::Path, name: &str, parts: &[&Buf]) -> Result<usize> {
    let mut all = Vec::new();
    File::open(dir.join(name))?.read_to_end(&mut all)?;
    if all.len() < 32 || &all[0..8] != b"INKP48\0\0" { bail!("bad part header {name}"); }
    let wht = u32::from_le_bytes(all[24..28].try_into().unwrap());
    if wht != wht_on() as u32 { bail!("checkpoint {name} has KV basis {wht}, engine is at {}; pass --no-wht or re-prefill", wht_on() as u32); }
    let total = u64::from_le_bytes(all[8..16].try_into().unwrap()) as usize;
    let hash = u64::from_le_bytes(all[16..24].try_into().unwrap());
    let p = &all[32..];
    if p.len() != total || fnv1a(p) != hash { bail!("bad part payload {name}"); }
    let mut off = 0usize;
    for b in parts {
        let n = b.size as usize;
        gpu.upload(b, &p[off..off + n])?;
        off += n;
    }
    Ok(total)
}

/// The pass-slot set is part of the checkpoint contract: the prefill writes
/// this manifest and the serve refuses a checkpoint whose manifest does not
/// match its own visit set. Legacy checkpoints have no manifest; the load side
/// then falls back to the visit-derived set.
fn save_slot_manifest(dir: &std::path::Path, tag: &str, slots: &[usize]) -> Result<()> {
    let mut t = String::from("INKSLOT1\n");
    for &i in slots { t.push_str(&format!("s{:02}\n", 24 + i)); }
    std::fs::write(dir.join(format!("kv48-{tag}-slots.txt")), t)?;
    Ok(())
}

fn check_slot_manifest(dir: &std::path::Path, tag: &str, want: &[usize]) -> Result<()> {
    let p = dir.join(format!("kv48-{tag}-slots.txt"));
    if !p.exists() { return Ok(()); }
    let txt = std::fs::read_to_string(&p)?;
    let have: Vec<usize> = txt.lines()
        .filter_map(|l| l.strip_prefix('s').and_then(|n| n.parse::<usize>().ok()).map(|n| n - 24))
        .collect();
    if have != want {
        bail!("checkpoint {tag}: slot manifest {have:?} != chain visit set {want:?}; \
               prefill and serve binaries disagree - re-prefill or use the matching binary");
    }
    Ok(())
}

fn checkpoint_header(slot: u32, n_keys: usize, max_keys: usize, payload: &[u8]) -> Vec<u8> {
    let mut h = vec![0u8; 64];
    h[0..8].copy_from_slice(b"INKCH02\0");
    h[8..12].copy_from_slice(&slot.to_le_bytes());
    h[12..16].copy_from_slice(&(n_keys as u32).to_le_bytes());
    h[16..20].copy_from_slice(&(max_keys as u32).to_le_bytes());
    h[20..24].copy_from_slice(&(NKV as u32).to_le_bytes());
    h[24..32].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    h[32..40].copy_from_slice(&fnv1a(payload).to_le_bytes());
    h[40..44].copy_from_slice(&(wht_on() as u32).to_le_bytes()); // KV basis
    h
}

fn parse_header(h: &[u8]) -> (u32, u32, u64, u64) {
    let n_keys = u32::from_le_bytes(h[12..16].try_into().unwrap());
    let max_keys = u32::from_le_bytes(h[16..20].try_into().unwrap());
    let payload_len = u64::from_le_bytes(h[24..32].try_into().unwrap());
    let hash = u64::from_le_bytes(h[32..40].try_into().unwrap());
    (n_keys, max_keys, payload_len, hash)
}

fn diff(got: &[f32], want: &[f64]) -> (f64, f64, f64) {
    let mut max_abs = 0.0f64; let mut peak = 0.0f64; let mut cos = 0.0f64;
    let mut na = 0.0f64; let mut nb = 0.0f64;
    for (x, y) in got.iter().zip(want.iter()) {
        let d = (*x as f64 - *y).abs();
        if d > max_abs { max_abs = d; }
        peak = peak.max(y.abs());
        cos += *x as f64 * *y;
        na += *x as f64 * *x as f64;
        nb += *y * *y;
    }
    (max_abs, max_abs / peak.max(1e-30), cos / (na.sqrt() * nb.sqrt()).max(1e-30))
}

/// R = H_128 / sqrt(128), the rotation applied to every K/Q head vector on the
/// write/read path. R is symmetric and R^2 = I, so this is also the inverse.
/// Same order of operations as shaders/head_norm_rot.comp and sigmul_wht.comp.
fn wht128(x: &mut [f32]) {
    let mut h = 1usize;
    while h < 128 {
        let mut i = 0usize;
        while i < 128 {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
    let s = 1.0 / (128.0f32).sqrt();
    for v in x.iter_mut() { *v *= s; }
}

fn wht_rows(x: &mut [f32]) {
    for row in x.chunks_exact_mut(128) { wht128(row); }
}

fn cpu_attention_rows(
    q: &[f32], r: &[f32], sink: &[f32], kcache: &[u8], vcache: &[u8],
    max_keys: usize, q0: usize, nq: usize, window: u32, alpha: f32, rel_bias: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; nq * NH * HD];
    for qi in 0..nq {
        let pos = q0 + qi;
        let tau = tau_of(pos, alpha);
        for h in 0..NH {
            let kvh = h / (NH / NKV);
            let mut scores = Vec::new();
            let mut keys = Vec::new();
            for s in 0..=pos {
                if window > 0 && pos - s >= window as usize { continue; }
                let kvec = decode_key(kcache, kvh, max_keys, s);
                let mut sc = 0.0f64;
                for c in 0..HD { sc += q[(qi * NH + h) * HD + c] as f64 * kvec[c] as f64; }
                sc *= 1.0 / (HD as f64).sqrt();
                let dd = (pos - s).min(EXTENT as usize);
                if dd < EXTENT as usize {
                    for j in 0..NREL { sc += rel_bias[j + NREL * dd] as f64 * r[(qi * NH + h) * NREL + j] as f64; }
                }
                scores.push(sc * tau);
                keys.push(s);
            }
            if window == 1024 && q0 == 1024 && nq == 1 && qi == 0 && h == 0 {
                println!("  cpu window keys for pos {}: {}", pos, scores.len());
            }
            let m = scores.iter().fold(sink[qi * NH + h] as f64, |a, b| a.max(*b));
            let mut den = (sink[qi * NH + h] as f64 - m).exp();
            for s in &scores { den += (s - m).exp(); }
            for (i, sc) in scores.iter().enumerate() {
                let p = (sc - m).exp() / den;
                let vvec = decode_key(vcache, kvh, max_keys, keys[i]);
                for c in 0..HD { out[(qi * NH + h) * HD + c] += (p * vvec[c] as f64) as f32; }
            }
        }
    }
    // Cache V is R v, so this reference is in the rotated basis. The engine's
    // dattn is also in that basis; sigmul_wht performs the single inverse
    // rotation on the way to the output projection.
    out
}

/// The same attention arithmetic with K/V read from f32 rows instead of the q4
/// cache. This is the "infinite precision storage" reference for the probe:
/// kf/vf are [token][kv head][128], the layout of dkc/dvr, and may be in either
/// the rotated or the model basis. Output stays in the input basis.
fn cpu_attention_rows_f32(
    q: &[f32], r: &[f32], sink: &[f32], kf: &[f32], vf: &[f32],
    kv_rows: usize, q0: usize, nq: usize, window: u32, alpha: f32, rel_bias: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; nq * NH * HD];
    for qi in 0..nq {
        let pos = q0 + qi;
        let tau = tau_of(pos, alpha);
        for h in 0..NH {
            let kvh = h / (NH / NKV);
            let mut scores = Vec::new();
            let mut keys = Vec::new();
            for s in 0..=pos {
                if window > 0 && pos - s >= window as usize { continue; }
                let kvec = &kf[s * kv_rows + kvh * HD..][..HD];
                let mut sc = 0.0f64;
                for c in 0..HD { sc += q[(qi * NH + h) * HD + c] as f64 * kvec[c] as f64; }
                sc *= 1.0 / (HD as f64).sqrt();
                let dd = (pos - s).min(EXTENT as usize);
                if dd < EXTENT as usize {
                    for j in 0..NREL { sc += rel_bias[j + NREL * dd] as f64 * r[(qi * NH + h) * NREL + j] as f64; }
                }
                scores.push(sc * tau);
                keys.push(s);
            }
            let m = scores.iter().fold(sink[qi * NH + h] as f64, |a, b| a.max(*b));
            let mut den = (sink[qi * NH + h] as f64 - m).exp();
            for s in &scores { den += (s - m).exp(); }
            for (i, sc) in scores.iter().enumerate() {
                let p = (sc - m).exp() / den;
                let vvec = &vf[keys[i] * kv_rows + kvh * HD..][..HD];
                for c in 0..HD { out[(qi * NH + h) * HD + c] += (p * vvec[c] as f64) as f32; }
            }
        }
    }
    out
}

fn rel_pair(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = *x as f64 - *y as f64;
        num += d * d;
        den += (*y as f64) * (*y as f64);
    }
    (num / den.max(1e-300)).sqrt()
}

fn pctl(mut v: Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() { return 0.0; }
    let i = ((v.len() - 1) as f64 * p).round() as usize;
    v[i]
}

fn test_ffn_layer(gpu: &Gpu, g: &Gguf, il: usize) -> Result<()> {    let f = load_ffn(g, il, true)?.ok_or_else(|| anyhow::anyhow!("blk.{il}: no supported FFN"))?;
    println!("blk.{il} FFN gu_type={} down_type={}", f.gu.ty, f.down.ty);
    let m = 16usize;
    let mut dfn = vec![0.0f32; m * 2304];
    let mut s: u64 = 0x1234_5678_9abc_def0;
    for v in dfn.iter_mut() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *v = (((s >> 40) & 0xFFFF) as f32 / 32768.0 - 1.0) * 2.0;
    }
    let x = buf(gpu, (m * 2304 * 4) as u64)?;
    let gu = buf(gpu, (m * 2304 * 4) as u64)?;
    let act = buf(gpu, (m * 1152 * 4) as u64)?;
    let dn = buf(gpu, (m * 2304 * 4) as u64)?;
    let gu_w = buf(gpu, f.gu.packed.len() as u64)?;
    let dn_w = buf(gpu, f.down.packed.len() as u64)?;
    gpu.upload(&x, &f32_bytes(&dfn))?;
    gpu.upload(&gu_w, &f.gu.packed)?;
    gpu.upload(&dn_w, &f.down.packed)?;
    let (eg, gb, sb) = make_gu_exp(gpu, f.gu.ty, &gu_w, &x, &gu)?;
    let ed = make_dn_exp(gpu, f.down.ty, &dn_w, &act, &dn)?;
    let gus = buf(gpu, 512)?;
    gpu.upload(&gus, &f32_bytes(&f.gu_scale))?;
    let ps = gpu.pipe(SITU_ROWS_SPV, 3, 24)?;
    gpu.bind(&ps, &[&gu, &act, &gus]);
    gpu.run(|cmd| {
        eg.dispatch(gpu, cmd, m, 0);
        gpu.barrier(cmd);
        let sp = SituPush { n_ff: 1152, n_total: (m * 1152) as u32, n_experts: 128, beta: 4.0, lb: 25.0, e: 0 };
        gpu.dispatch(cmd, &ps, bytemuck::bytes_of(&sp), grid64(m * 1152));
        gpu.barrier(cmd);
        ed.dispatch(gpu, cmd, m, 0);
    })?;
    let gpu_gu = dl_f32(gpu, &gu, m * 2304)?;
    let gpu_act = dl_f32(gpu, &act, m * 1152)?;
    let gpu_dn = dl_f32(gpu, &dn, m * 2304)?;
    let mut cpu_gu = vec![0.0f32; m * 2304];
    for t in 0..m { for r in 0..2304 { cpu_gu[t*2304+r] = f.gu.cpu_dot_at(0, r, &dfn[t*2304..(t+1)*2304]) as f32; } }
    let gs = f.gu_scale[0] as f64;
    let mut cpu_act = vec![0.0f32; m * 1152];
    for t in 0..m { for j in 0..1152 {
        let g = cpu_gu[t*2304+j] as f64 * gs;
        let u = cpu_gu[t*2304+1152+j] as f64 * gs;
        let a = 4.0 * (g/4.0).tanh() * (1.0/(1.0+(-g).exp()));
        let b = 25.0 * (u/25.0).tanh();
        cpu_act[t*1152+j] = (a*b) as f32;
    }}
    let mut cpu_dn = vec![0.0f32; m * 2304];
    for t in 0..m { for r in 0..2304 {
        cpu_dn[t*2304+r] = f.down.cpu_dot_at(0, r, &cpu_act[t*1152..(t+1)*1152]) as f32;
    }}
    let (ga,_,gc) = chain_diff(&gpu_gu, &cpu_gu);
    let (aa,_,ac) = chain_diff(&gpu_act, &cpu_act);
    let (da,_,dc) = chain_diff(&gpu_dn, &cpu_dn);
    println!("  gu   max_abs={:.3e} cos={:.9}", ga, gc);
    println!("  situ max_abs={:.3e} cos={:.9}", aa, ac);
    println!("  down max_abs={:.3e} cos={:.9}", da, dc);
    if gc < 0.99999 || ac < 0.99999 || dc < 0.99999 {
        anyhow::bail!("FFN type test failed");
    }
    Ok(())
}

fn test_attn1(gpu: &Gpu, g: &Gguf) -> Result<()> {
    let maxk = 128usize;
    let q0 = maxk - 1;
    let spec = load_spec(g, 0, false, false, false)?;
    let mut s: u64 = 0x1234_5678_9abc_def0;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (((s >> 40) & 0xFFFF) as f32 / 32768.0 - 1.0) * 2.0 }).collect()
    };
    let qv = rnd(NQ_ROWS);
    let rv = rnd(NREL_ROWS);
    let sv = rnd(NH);
    let mut kbytes = vec![0u8; NKV * maxk * 80];
    let mut vbytes = vec![0u8; NKV * maxk * 80];
    for kvh in 0..NKV {
        for t in 0..maxk {
            let kk = q4_quantize(&rnd(HD));
            let vv = q4_quantize(&rnd(HD));
            let off = (kvh * maxk + t) * 80;
            kbytes[off..off + 80].copy_from_slice(&kk);
            vbytes[off..off + 80].copy_from_slice(&vv);
        }
    }
    let qb = buf(gpu, (NQ_ROWS * 4) as u64)?;
    let rb = buf(gpu, (NREL_ROWS * 4) as u64)?;
    let sb = buf(gpu, (NH * 4) as u64)?;
    let kb = buf(gpu, kbytes.len() as u64)?;
    let vb = buf(gpu, vbytes.len() as u64)?;
    let ob = buf(gpu, (NQ_ROWS * 4) as u64)?;
    let rbb = buf(gpu, (spec.rel_bias.len() * 4) as u64)?;
    gpu.upload(&qb, &f32_bytes(&qv))?;
    gpu.upload(&rb, &f32_bytes(&rv))?;
    gpu.upload(&sb, &f32_bytes(&sv))?;
    gpu.upload(&kb, &kbytes)?;
    gpu.upload(&vb, &vbytes)?;
    gpu.upload(&rbb, &f32_bytes(&spec.rel_bias))?;
    let p = gpu.pipe(ATTN1_SPV, 7, 60)?;
    gpu.bind(&p, &[&qb, &kb, &vb, &rb, &rbb, &sb, &ob]);
    let at = AttnPush {
        n_keys: maxk as u32, max_keys: maxk as u32, n_heads: NH as u32, n_kv_heads: NKV as u32,
        hd: HD as u32, extent: EXTENT, window: 0, q0: q0 as u32, n_q: 1,
        scale: 1.0 / (HD as f32).sqrt(), tau_alpha: TAU_ALPHA, tau_floor: TAU_FLOOR,
        r_stride: (NH * NREL) as u32, sink_stride: NH as u32, qblk0: 0,
    };
    gpu.run(|cmd| gpu.dispatch(cmd, &p, bytemuck::bytes_of(&at), (NH as u32, 1, 1)))?;
    let got = bytes_to_f32(&gpu.download(&ob, (NQ_ROWS * 4) as u64)?);
    let want = cpu_attention_rows(&qv, &rv, &sv, &kbytes, &vbytes, maxk, q0, 1, 0, TAU_ALPHA, &spec.rel_bias);
    let (ma, rel, cos) = chain_diff(&got, &want);
    println!("attn1 max_abs={ma:.3e} rel={rel:.3e} cos={cos:.9}");
    if cos < 0.9999 { anyhow::bail!("attn1 failed"); }
    Ok(())
}

fn cpu_moe_token(f: &FfnSpec, dfn: &[f32], ids: &[u32], effw: &[f32]) -> Vec<f32> {
    let mut moe = vec![0.0f64; 2304];
    for i in 0..8usize {
        let e = ids[i] as usize;
        let eff = effw[i] as f64;
        let gs = f.gu_scale[e] as f64;
        let mut act = vec![0.0f32; 1152];
        for r in 0..1152 {
            let g = f.gu.cpu_dot_at(e * f.gu_raw_expert_bytes, r, dfn) * gs;
            let u = f.gu.cpu_dot_at(e * f.gu_raw_expert_bytes, r + 1152, dfn) * gs;
            let a = 4.0 * (g / 4.0).tanh() * sigmoid(g);
            let b = 25.0 * (u / 25.0).tanh();
            act[r] = (a * b) as f32;
        }
        for r in 0..2304 {
            moe[r] += eff * f.down.cpu_dot_at(e * f.down_raw_expert_bytes, r, &act);
        }
    }
    moe.iter().map(|v| *v as f32).collect()
}

fn test_ctrl(gpu: &Gpu, g: &Gguf, il: usize) -> Result<()> {
    let m = 16usize;
    let eps = 1e-6f32;
    let acts = Acts::new(gpu, m, 2304, true, false)?;
    let spec = load_spec(g, il, true, false, true)?;
    let layer = LayerGpu::new(gpu, &spec, &acts, m, 64, 64, eps, 22.627417, 8.0, false)?;
    let lp = spec.loop_.as_ref().ok_or_else(|| anyhow::anyhow!("blk.{il}: no loop weights"))?;
    let mut s: u64 = 0x243f_6a88_85a3_08d3;
    let mut rnd = |n: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            v.push((((s >> 40) & 0xFFFF) as f32 / 32768.0 - 1.0) * 1.5);
        }
        v
    };
    let cur0 = rnd(m * 2304);
    let msgin = rnd(m * 2304);
    let st2 = rnd(m * 2304);
    let st3 = rnd(m * 2304);
    gpu.upload(&acts.blocks[1], &f32_bytes(&st2))?;
    gpu.upload(&acts.blocks[2], &f32_bytes(&st3))?;
    let qraw = &lp.msg_query.raw;
    let query = |j: usize| -> Vec<f32> {
        qraw[j * 2304 * 4..(j + 1) * 2304 * 4].chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    };
    for j in [0usize, 3] {
        if j < 3 {
            gpu.upload_range(&acts.dmix, (j * m * 2304 * 4) as u64, &f32_bytes(&cur0))?;
        } else {
            gpu.upload(&acts.dfin, &f32_bytes(&cur0))?;
        }
        gpu.upload(&acts.dpost, &f32_bytes(&msgin))?;
        gpu.run(|cmd| layer.record_ctrl(gpu, cmd, &acts, m, j, 1))?;
        let out_buf = if j == 3 { &acts.dfin } else { &acts.dnq };
        let got = dl_f32(gpu, out_buf, m * 2304)?;
        let q = query(j);
        let mut want = vec![0.0f32; m * 2304];
        for t in 0..m {
            let sts = vec![st3[t * 2304..(t + 1) * 2304].to_vec(), st2[t * 2304..(t + 1) * 2304].to_vec()];
            let msg = depth_mix_cpu(&sts, &q, eps);
            let c = &cur0[t * 2304..(t + 1) * 2304];
            let mut n2 = 0.0f64;
            for i in 0..2304 { n2 += (c[i] as f64) * (c[i] as f64) + (msg[i] as f64) * (msg[i] as f64); }
            let inv = 1.0 / (n2 / (2.0 * 2304.0) + eps as f64).sqrt();
            let mut d = vec![0.0f32; 64];
            for r in 0..64 {
                d[r] = (lp.ctrl[j].down_cur.cpu_dot(r, c) + lp.ctrl[j].down_msg.cpu_dot(r, &msg)) as f32;
            }
            for i in 0..2304 {
                let gg = lp.ctrl[j].gain.cpu_dot(i, &d);
                let ff = lp.ctrl[j].forget.cpu_dot(i, &d);
                let g = (inv * gg).tanh();
                let f = (inv * ff).tanh();
                want[t * 2304 + i] = (c[i] as f64 - f * c[i] as f64 + g * msg[i] as f64) as f32;
            }
        }
        let (ma, rel, cos) = chain_diff(&got, &want);
        println!("  ctrl j={j} max_abs={:.3e} rel={:.3e} cos={:.9}", ma, rel, cos);
        if cos < 0.99999 { anyhow::bail!("control test failed j={j}"); }
    }
    Ok(())
}

fn test_mat(gpu: &Gpu, g: &Gguf, il: usize, which: &str) -> Result<()> {
    let sp = load_spec(g, il, false, false, false)?;
    let mat = match which {
        "q" => &sp.q, "k" => &sp.k, "v" => &sp.v, "o" => &sp.o,
        "gate" => &sp.gate, "rel" => &sp.rel,
        _ => anyhow::bail!("which must be q/k/v/o/gate/rel"),
    };
    println!("blk.{il} {which}: ty={} rows={} k={}", mat.ty, mat.n_rows, mat.k);
    println!("  raw[0..8]={:02x?} packed[0..8]={:02x?}", &mat.raw[..8], &mat.packed[..8]);
    let m = 8usize;
    let mut x = vec![0.0f32; m * mat.k];
    let mut s: u64 = 0x9e37_79b9_7f4a_7c15;
    for v in x.iter_mut() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *v = (((s >> 40) & 0xFFFF) as f32 / 32768.0 - 1.0) * 1.5;
    }
    let xb = buf(gpu, (m * mat.k * 4) as u64)?;
    let yb = buf(gpu, (m * mat.n_rows * 4) as u64)?;
    let dummy = buf(gpu, 256)?;
    gpu.upload(&xb, &f32_bytes(&x))?;
    let mg = MatGpu::new(gpu, mat, &xb, &yb, &dummy, "test_mat")?;
    gpu.run(|cmd| { mg.dispatch(gpu, cmd, m); })?;
    let got = dl_f32(gpu, &yb, m * mat.n_rows)?;
    let mut want = vec![0.0f32; m * mat.n_rows];
    for t in 0..m {
        for r in 0..mat.n_rows {
            want[t * mat.n_rows + r] = mat.cpu_dot(r, &x[t * mat.k..(t + 1) * mat.k]) as f32;
        }
    }
    let (ma, rel, cos) = chain_diff(&got, &want);
    println!("  max_abs={:.3e} rel={:.3e} cos={:.9}", ma, rel, cos);
    for i in 0..4 { println!("  row {i}: gpu={:.6} cpu={:.6}", got[i], want[i]); }
    Ok(())
}

fn main() -> Result<()> {
    m1_init();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--wht") { set_wht(true); }
    if args.iter().any(|a| a == "--no-wht") { set_wht(false); }
    if args.iter().any(|a| a == "--v3") {
        v3_set_store(true);
        println!("V capture: --v3 writes the f32 pre-quant V rows for the 48 B container; q4 attention is unchanged");
    }
    println!("KV basis: {} ({})", wht_on() as u32, if wht_on() { "WHT-128, opt-in" } else { "none, default q4" });
    let path = args.get(1).cloned().unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let n_layers: usize = args.iter().position(|a| a == "--layers")
        .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(4);
    let chunk: usize = args.iter().position(|a| a == "--chunk")
        .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(16_384);
    let small = args.iter().any(|a| a == "--small");
    let visits48 = args.iter().any(|a| a == "--visits48");
    let no_reload = args.iter().any(|a| a == "--no-reload");
    if n_layers == 0 || n_layers > 24 { bail!("--layers 1..24"); }
    // CPU-only contract check: the pass-slot set the visit list requires.
    if args.iter().any(|a| a == "--print-slots") {
        let v = make_visits();
        let req = required_slots(&v);
        let names: Vec<String> = req.iter().map(|i| format!("s{:02}", 24 + i)).collect();
        println!("required pass slots ({}): {}", names.len(), names.join(" "));
        return Ok(());
    }

    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    println!("GGUF: {path}");
    let g = Gguf::open(&path).with_context(|| format!("open {path}"))?;
    if let Some(pos) = args.iter().position(|a| a == "--test-ffn") {
        let il: usize = args.get(pos + 1).and_then(|s| s.parse().ok()).unwrap_or(4);
        test_ffn_layer(&gpu, &g, il)?;
        return Ok(());
    }
    if args.iter().any(|a| a == "--types") {
        for il in 0..24 {
            let s = load_spec(&g, il, false, false, false)?;
            println!("blk.{il:2} q={} k={} v={} o={} gate={} rel={}", s.q.ty, s.k.ty, s.v.ty, s.o.ty, s.gate.ty, s.rel.ty);
        }
        return Ok(());
    }
    if let Some(pos) = args.iter().position(|a| a == "--test-mat") {
        let il: usize = args.get(pos + 1).and_then(|s| s.parse().ok()).unwrap_or(20);
        let which = args.get(pos + 2).cloned().unwrap_or_else(|| "q".to_string());
        test_mat(&gpu, &g, il, &which)?;
        return Ok(());
    }
    if let Some(pos) = args.iter().position(|a| a == "--test-ctrl") {
        let il: usize = args.get(pos + 1).and_then(|s| s.parse().ok()).unwrap_or(6);
        test_ctrl(&gpu, &g, il)?;
        return Ok(());
    }
    if args.iter().any(|a| a == "--test-attn1") {
        test_attn1(&gpu, &g)?;
        return Ok(());
    }
    let eps = g.meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
    let cap_q = g.meta_f32("inkling2_loop.attention.qk_clip").unwrap_or(22.627417);
    let cap_r = g.meta_f32("inkling2_loop.attention.relative_clip").unwrap_or(8.0);
    let tok_norm = read_f32(&g, "token_embd_norm.weight")?;
    let t_embd = g.tensor_required("token_embd.weight")?;
    let ctx: usize = args.iter().position(|a| a == "--ctx")
        .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(2 * chunk);
    let ids: Option<Vec<u32>> = if let Some(p) = args.iter().position(|a| a == "--ids") {
        let path = args.get(p + 1).ok_or_else(|| anyhow::anyhow!("--ids needs a path"))?;
        let b = std::fs::read(path).with_context(|| format!("read {path}"))?;
        if b.len() % 4 != 0 { bail!("ids file not u32"); }
        Some(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    } else { None };
    if let Some(v) = &ids {
        println!("  real token ids: {} (first {} last {})", v.len(), v.first().unwrap_or(&0), v.last().unwrap_or(&0));
        if v.len() < ctx { bail!("ids {} < ctx {}", v.len(), ctx); }
    }

    let t0 = Instant::now();
    println!("loading {n_layers} layer specs ...");
    let max_keys = if visits48 {
        args.iter().position(|a| a == "--max-keys")
            .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok())
            .unwrap_or(ctx.max(2 * chunk))
    } else { 2 * chunk };
    let decode_n: usize = if let Some(p) = args.iter().position(|a| a == "--decode") {
        args.get(p + 1).and_then(|s| s.parse().ok()).unwrap_or(256)
    } else { 0 };
    if decode_n > 0 && !visits48 { bail!("--decode needs --visits48"); }
    // Native multi-token verification: K draft tokens + 1 base token per pass.
    let verify_k: usize = if args.iter().any(|a| a == "--verify") || args.iter().any(|a| a == "--verify-bench") {
        args.iter().position(|a| a == "--draft").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(3usize)
    } else { 0 };
    let probe_last = args.iter().any(|a| a == "--probe-last");
    let decode_any = decode_n > 0 || probe_last || verify_k > 0;
    let chain_m = if verify_k > 0 { verify_k + 1 } else if decode_n > 0 { 1 } else { chunk };
    let mut chain = Chain::new(&gpu, &g, n_layers, chain_m, max_keys, eps, cap_q, cap_r, visits48, args.iter().any(|a| a == "--no-validate"), (!args.iter().any(|a| a == "--no-validate") || args.iter().any(|a| a == "--keep-raw")), decode_any)?;
    println!("  weights+layer buffers ready in {:.2} s", t0.elapsed().as_secs_f64());
    println!("  device memory in use: {:.2} GB", gpu::ALLOCATED.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9);

    if args.iter().any(|a| a == "--probe-global") {
        let xs0 = if let Some(ids) = &ids { load_x_ids(&g, t_embd, &tok_norm, &ids[..chunk], eps)? } else { load_x(&g, t_embd, &tok_norm, 1000, chunk, eps)? };
        gpu.upload(&chain.acts.x0, &f32_bytes(&xs0))?;
        chain.zero_state(&gpu, chunk)?;
        chain.clear_hist(&gpu)?;
        for vi in 0..6 { chain.run_visit(&gpu, vi, chunk, 0, chunk, false)?; }
        let l = &chain.layers[5];
        let maxk = (l.kcache.size / (NKV as u64 * 80)) as usize;
        let kb = gpu.download(&l.kcache, l.kcache.size)?;
        let vb = gpu.download(&l.vcache, l.vcache.size)?;
        let q0 = chunk - 8;
        let q8 = bytes_to_f32(&gpu.download_range(&chain.acts.dqc, (q0 * NQ_ROWS * 4) as u64, (8 * NQ_ROWS * 4) as u64)?);
        let r8 = bytes_to_f32(&gpu.download_range(&chain.acts.drc, (q0 * NREL_ROWS * 4) as u64, (8 * NREL_ROWS * 4) as u64)?);
        let s8 = bytes_to_f32(&gpu.download_range(&chain.acts.dsink, (q0 * NH * 4) as u64, (8 * NH * 4) as u64)?);
        let a8 = bytes_to_f32(&gpu.download_range(&chain.acts.dattn, (q0 * NQ_ROWS * 4) as u64, (8 * NQ_ROWS * 4) as u64)?);
        let want = cpu_attention_rows(&q8, &r8, &s8, &kb, &vb, maxk, q0, 8, 0, TAU_ALPHA, &chain.specs[5].rel_bias);
        let w64: Vec<f64> = want.iter().map(|v| *v as f64).collect();
        let (ba, _, bcos) = diff(&a8, &w64);
        println!("global l5 boundary 8 queries @ {q0}: max_abs={ba:.3e} cos={bcos:.9}  {}", if ba < 5e-3 && bcos > 0.999 { "PASS" } else { "FAIL" });
        return Ok(());
    }

    if let Some(pos) = args.iter().position(|a| a == "--probe-q4") {
        // Engine-side storage-error probe: compare the engine's q4 cache
        // against an f32 attention over the same post-norm K/V, with the same
        // queries. Also builds the direct (unrotated) q4 cache from the same
        // data, so the WHT and direct errors are measured on one instrument.
        let li: usize = args.get(pos + 1).and_then(|s| s.parse().ok()).unwrap_or(5);
        let nq: usize = args.iter().position(|a| a == "--probe-nq")
            .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(32);
        let xs0 = if let Some(ids) = &ids { load_x_ids(&g, t_embd, &tok_norm, &ids[..chunk], eps)? } else { load_x(&g, t_embd, &tok_norm, 1000, chunk, eps)? };
        gpu.upload(&chain.acts.x0, &f32_bytes(&xs0))?;
        chain.zero_state(&gpu, chunk)?;
        chain.clear_hist(&gpu)?;
        for l in 0..=li { chain.run_layer(&gpu, l, chunk, 0, chunk, false)?; }
        let l = &chain.layers[li];
        let cap = (l.kcache.size / (NKV as u64 * 80)) as usize;
        let kb = gpu.download(&l.kcache, l.kcache.size)?;
        let vb = gpu.download(&l.vcache, l.vcache.size)?;
        let kf = dl_f32(&gpu, &chain.acts.dkc, chunk * NKV_ROWS)?;
        let vf = dl_f32(&gpu, &chain.acts.dvr, chunk * NKV_ROWS)?;
        let q0 = chunk - nq;
        let q = bytes_to_f32(&gpu.download_range(&chain.acts.dqc, (q0 * NQ_ROWS * 4) as u64, (nq * NQ_ROWS * 4) as u64)?);
        let r = bytes_to_f32(&gpu.download_range(&chain.acts.drc, (q0 * NREL_ROWS * 4) as u64, (nq * NREL_ROWS * 4) as u64)?);
        let s = bytes_to_f32(&gpu.download_range(&chain.acts.dsink, (q0 * NH * 4) as u64, (nq * NH * 4) as u64)?);
        let a = bytes_to_f32(&gpu.download_range(&chain.acts.dattn, (q0 * NQ_ROWS * 4) as u64, (nq * NQ_ROWS * 4) as u64)?);
        let rel_bias = &chain.specs[li].rel_bias;
        let ref_wht = cpu_attention_rows_f32(&q, &r, &s, &kf, &vf, NKV_ROWS, q0, nq, 0, TAU_ALPHA, rel_bias);
        let out_wht = cpu_attention_rows(&q, &r, &s, &kb, &vb, cap, q0, nq, 0, TAU_ALPHA, rel_bias);
        // Direct path: undo the rotation on the same post-norm f32 rows.
        let mut qu = q.clone(); if wht_on() { wht_rows(&mut qu); }
        let mut ku = kf.clone(); if wht_on() { wht_rows(&mut ku); }
        let mut vu = vf.clone(); if wht_on() { wht_rows(&mut vu); }
        let ref_dir = cpu_attention_rows_f32(&qu, &r, &s, &ku, &vu, NKV_ROWS, q0, nq, 0, TAU_ALPHA, rel_bias);
        let kq = q4_quantize(&ku);
        let vq = q4_quantize(&vu);
        let mut kc = vec![0u8; NKV * chunk * 80];
        let mut vc = vec![0u8; NKV * chunk * 80];
        for t in 0..chunk {
            for kv in 0..NKV {
                let src = (t * NKV + kv) * 80;
                let dst = (kv * chunk + t) * 80;
                kc[dst..dst + 80].copy_from_slice(&kq[src..src + 80]);
                vc[dst..dst + 80].copy_from_slice(&vq[src..src + 80]);
            }
        }
        let out_dir = cpu_attention_rows(&qu, &r, &s, &kc, &vc, chunk, q0, nq, 0, TAU_ALPHA, rel_bias);
        // The engine cache must be q4 of the dumped f32 rows (0 mismatches
        // means the write path is the quantiser + rotation, not something else).
        let kcheck = q4_quantize(&kf);
        let vcheck = q4_quantize(&vf);
        let mut mism = 0usize;
        for t in 0..chunk {
            for kv in 0..NKV {
                let src = (t * NKV + kv) * 80;
                let dst = (kv * cap + t) * 80;
                mism += (0..80).filter(|&i| kb[dst + i] != kcheck[src + i]).count();
                mism += (0..80).filter(|&i| vb[dst + i] != vcheck[src + i]).count();
            }
        }
        let mut ew = Vec::with_capacity(nq * NH);
        let mut ed = Vec::with_capacity(nq * NH);
        let mut ew_h = vec![0.0f64; NH];
        let mut ed_h = vec![0.0f64; NH];
        let mut cos_w = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for qi in 0..nq {
            for h in 0..NH {
                let o = (qi * NH + h) * HD;
                let e_w = rel_pair(&out_wht[o..o + HD], &ref_wht[o..o + HD]);
                let e_d = rel_pair(&out_dir[o..o + HD], &ref_dir[o..o + HD]);
                ew.push(e_w);
                ed.push(e_d);
                ew_h[h] += e_w;
                ed_h[h] += e_d;
                for c in 0..HD {
                    cos_w += out_wht[o + c] as f64 * ref_wht[o + c] as f64;
                    na += (out_wht[o + c] as f64).powi(2);
                    nb += (ref_wht[o + c] as f64).powi(2);
                }
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let (amax, _arel, acos) = diff(&a, &out_wht.iter().map(|v| *v as f64).collect::<Vec<_>>());
        println!("== probe-q4 layer {li}, {nq} queries @ {chunk}, {} pairs ==", nq * NH);
        println!("  cache vs q4(f32 post-norm): {mism} bytes differ");
        println!("  WHT q4 vs f32: mean {:.2}%  p50 {:.2}%  p90 {:.2}%  p99 {:.2}%  worst {:.2}%  cos {:.9}",
            100.0 * mean(&ew), 100.0 * pctl(ew.clone(), 0.50), 100.0 * pctl(ew.clone(), 0.90),
            100.0 * pctl(ew.clone(), 0.99), 100.0 * ew.iter().cloned().fold(0.0, f64::max),
            cos_w / (na.sqrt() * nb.sqrt()).max(1e-30));
        println!("  direct q4 vs f32: mean {:.2}%  p50 {:.2}%  p90 {:.2}%  p99 {:.2}%  worst {:.2}%",
            100.0 * mean(&ed), 100.0 * pctl(ed.clone(), 0.50), 100.0 * pctl(ed.clone(), 0.90),
            100.0 * pctl(ed.clone(), 0.99), 100.0 * ed.iter().cloned().fold(0.0, f64::max));
        let hw: Vec<String> = ew_h.iter().map(|v| format!("{:.2}", 100.0 * v / nq as f64)).collect();
        let hd: Vec<String> = ed_h.iter().map(|v| format!("{:.2}", 100.0 * v / nq as f64)).collect();
        println!("  per-head WHT mean %: {}", hw.join(" "));
        println!("  per-head direct mean %: {}", hd.join(" "));
        println!("  dattn vs inverse(WHT q4): max_abs {amax:.3e} cos {acos:.9}");
        return Ok(());
    }

    if let Some(pos) = args.iter().position(|a| a == "--probe-ffn") {
        let li: usize = args.get(pos + 1).and_then(|s| s.parse().ok()).unwrap_or(3);
        let xs0 = if let Some(ids) = &ids { load_x_ids(&g, t_embd, &tok_norm, &ids[..chunk], eps)? } else { load_x(&g, t_embd, &tok_norm, 1000, chunk, eps)? };
        gpu.upload(&chain.acts.x0, &f32_bytes(&xs0))?;
        chain.zero_state(&gpu, chunk)?;
        chain.clear_hist(&gpu)?;
        for vi in 0..=li { chain.run_visit(&gpu, vi, chunk, 0, chunk, false)?; }
        let f = chain.specs[li].ffn.as_ref().unwrap();
        let dfn = dl_f32(&gpu, &chain.acts.dfn, chunk * 2304)?;
        let dmoe = dl_f32(&gpu, &chain.acts.dmoe, chunk * 2304)?;
        let ids_g = bytes_to_u32(&gpu.download(&chain.acts.dids, (chunk * 8 * 4) as u64)?);
        let ew = dl_f32(&gpu, &chain.acts.deffw, chunk * 8)?;
        for t in [0usize, 1, 2, 7, 64, 1000, chunk - 1].into_iter().filter(|&t| t < chunk) {
            let want = cpu_moe_token(f, &dfn[t * 2304..(t + 1) * 2304], &ids_g[t * 8..t * 8 + 8], &ew[t * 8..t * 8 + 8]);
            let got = &dmoe[t * 2304..(t + 1) * 2304];
            let (ma, rel, cos) = chain_diff(got, &want);
            let dmax = dfn[t * 2304..(t + 1) * 2304].iter().fold(0.0f32, |a, b| a.max(b.abs()));
            println!("probe-ffn l{li} t{t}: max_abs={ma:.3e} rel={rel:.3e} cos={cos:.9} dfn_max={dmax:.3e} ids={:?}", &ids_g[t * 8..t * 8 + 8]);
        }
        return Ok(());
    }

    if args.iter().any(|a| a == "--verify-bench") {
        let ids = ids.as_ref().ok_or_else(|| anyhow::anyhow!("--verify-bench needs --ids"))?;
        if !visits48 { bail!("--verify-bench needs --visits48"); }
        let dir48 = std::path::Path::new(r"..\results\raw\prefill-chain");
        let tag = args.iter().position(|a| a == "--ckpt-tag")
            .and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "c30".to_string());
        for slot in 0..24usize {
            let l = &chain.layers[slot];
            let name = format!("kv48-{tag}-s{slot:02}.bin");
            if slot == 11 || slot == 17 {
                load_parts(&gpu, dir48, &name, &[&l.kcache, &l.vcache])?;
            } else {
                load_parts(&gpu, dir48, &name,
                    &[&l.kcache, &l.vcache, &l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn])?;
            }
        }
        let want = chain.required_slots();
        check_slot_manifest(dir48, &tag, &want)?;
        for &i in &want {
            let s = chain.slots[i].as_ref().ok_or_else(|| anyhow::anyhow!(
                "pass slot s{:02} is required by the visit list but was not allocated", 24 + i))?;
            let name = format!("kv48-{tag}-s{:02}.bin", 24 + i);
            load_parts(&gpu, dir48, &name, &[&s.kc, &s.vc, &s.hk, &s.hv, &s.hp, &s.hf])
                .with_context(|| format!("checkpoint {tag} pass slot s{:02}", 24 + i))?;
        }
        for (k, il) in [11usize, 17].iter().enumerate() {
            let (hk, hv, hp, hf) = chain.shared_hist[k].as_ref().unwrap();
            load_parts(&gpu, dir48, &format!("kv48-{tag}-sh{il}.bin"), &[hk, hv, hp, hf])?;
        }
        println!("== verify-bench ctx {ctx} chain_m {chain_m} tag {tag} ==");
        let mut ms_list: Vec<usize> = vec![1, chain_m / 2, chain_m];
        ms_list.sort_unstable(); ms_list.dedup();
        let mut base = 0.0f64;
        for &m in &ms_list {
            if m == 0 { continue; }
            if ctx + m > max_keys {
                println!("verify-bench m={m}: ctx+m={} > max_keys {max_keys}", ctx + m);
                continue;
            }
            let xs = load_x_ids(&g, t_embd, &tok_norm, &ids[ctx - m..ctx], eps)?;
            gpu.upload(&chain.acts.x0, &f32_bytes(&xs))?;
            chain.zero_state(&gpu, m)?;
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let gms = chain.run_chunk(&gpu, m, ctx, ctx + m, true)?;
                best = best.min(gms);
            }
            if m == 1 { base = best; }
            println!("verify-bench m={m}: {best:.2} ms  {:.2} ms/query  ratio {:.3}x",
                best / m as f64, if base > 0.0 { best / base } else { 1.0 });
        }
        return Ok(());
    }

    if decode_n > 0 {
        let ids = ids.as_ref().ok_or_else(|| anyhow::anyhow!("--decode needs --ids"))?;
        let dir48 = std::path::Path::new(r"..\results\raw\prefill-chain");
        let tag = args.iter().position(|a| a == "--ckpt-tag")
            .and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "c30".to_string());
        println!("== decode {decode_n} tokens at ctx {ctx} from {tag} ==");
        for slot in 0..24usize {
            let l = &chain.layers[slot];
            let name = format!("kv48-{tag}-s{slot:02}.bin");
            if slot == 11 || slot == 17 {
                load_parts(&gpu, dir48, &name, &[&l.kcache, &l.vcache])?;
            } else {
                load_parts(&gpu, dir48, &name,
                    &[&l.kcache, &l.vcache, &l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn])?;
            }
        }
        let want = chain.required_slots();
        check_slot_manifest(dir48, &tag, &want)?;
        for &i in &want {
            let s = chain.slots[i].as_ref().ok_or_else(|| anyhow::anyhow!(
                "pass slot s{:02} is required by the visit list but was not allocated", 24 + i))?;
            let name = format!("kv48-{tag}-s{:02}.bin", 24 + i);
            load_parts(&gpu, dir48, &name, &[&s.kc, &s.vc, &s.hk, &s.hv, &s.hp, &s.hf])
                .with_context(|| format!("checkpoint {tag} pass slot s{:02}", 24 + i))?;
        }
        for (k, il) in [11usize, 17].iter().enumerate() {
            let (hk, hv, hp, hf) = chain.shared_hist[k].as_ref().unwrap();
            load_parts(&gpu, dir48, &format!("kv48-{tag}-sh{il}.bin"), &[hk, hv, hp, hf])?;
        }
        let mut tok = ids[ctx - 1];
        let mut q0 = ctx;
        let mut gen: Vec<u32> = Vec::new();
        // Recommended settings for this model family. Greedy decoding (temp 0)
        // makes it loop inside its thinking; it stays available as an escape
        // hatch for deterministic debugging only.
        let temp: f32 = args.iter().position(|a| a == "--temp")
            .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok())
            .unwrap_or(chat::DEFAULT_TEMP);
        let top_p: f32 = args.iter().position(|a| a == "--top-p")
            .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok())
            .unwrap_or(chat::DEFAULT_TOP_P);
        if let Some(w) = chat::Sampler::greedy_warning(temp) {
            println!("{w}");
        }
        // Optional chat turn control: the prompt ids must end with
        // <|message_model|><|content_thinking|> (chat-plan writes exactly that).
        let think_budget: Option<usize> = args.iter().position(|a| a == "--think-budget")
            .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok());
        let chat_log = args.iter().any(|a| a == "--chat-log");
        let mut chat_vocab: Option<(chat::Vocab, chat::SpecialTokens)> = None;
        if think_budget.is_some() || chat_log {
            let v = chat::Vocab::load(&g.path).context("load tokenizer vocab for chat decode")?;
            let st = chat::SpecialTokens::from_vocab(&v).map_err(|e| anyhow::anyhow!(e))?;
            println!("  chat tokens: think {} end {} text {} model_end {}",
                st.content_thinking, st.end_message, st.content_text, st.model_end_sampling);
            chat_vocab = Some((v, st));
        }
        let mut pending: std::collections::VecDeque<u32> = Default::default();
        let mut budget = think_budget.map(|n| chat::ThinkBudget::new(Some(n)));
        let mut in_thinking = budget.is_some();
        if let (Some(b), Some((_, st))) = (budget.as_mut(), chat_vocab.as_ref()) {
            b.enter_turn();
            if b.budget == Some(0) {
                pending.extend(st.force_end_of_thinking());
                in_thinking = false;
                println!("  thinking budget 0: forcing end-of-thinking before the first sample");
            }
        }
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut recent: Vec<u32> = Vec::new();
        let mut stop_tok: Option<u32> = None;
        let t_all = Instant::now();
        for step in 0..decode_n {
            let xs = load_x_ids(&g, t_embd, &tok_norm, &[tok], eps)?;
            gpu.upload(&chain.acts.x0, &f32_bytes(&xs))?;
            chain.zero_state(&gpu, 1)?;
            let tw = Instant::now();
            let gms = chain.run_chunk(&gpu, 1, q0, q0 + 1, true)?;
            chain.head.as_ref().unwrap().step(&gpu, eps)?;
            let lg = chain.head.as_ref().unwrap().logits(&gpu)?;
            let rawl = match chain.head.as_ref().unwrap().raw_logits(&gpu) {
                Ok(v) => Some(v),
                Err(e) => {
                    eprintln!("  raw dump error: {e}");
                    None
                }
            };
            let forced = pending.pop_front();
            let nt = match forced {
                Some(q) => q,
                None => {
                    let t = sample_logits(&lg, &mut rng, &mut recent, temp, top_p);
                    if in_thinking {
                        if let (Some(b), Some((_, st))) = (budget.as_mut(), chat_vocab.as_ref()) {
                            if b.observe_thinking_token(st).is_some() {
                                pending.extend(st.force_end_of_thinking());
                                in_thinking = false;
                                println!("  thinking budget {think_budget:?} reached at step {step}: forcing end-of-thinking");
                            }
                        }
                    } else if let Some((_, st)) = chat_vocab.as_ref() {
                        if t == st.end_message {
                            in_thinking = false;
                        }
                    }
                    t
                }
            };
            let wall = tw.elapsed().as_secs_f64() * 1e3;
            println!("  decode {step:3}: tok {nt:6}{} GPU {gms:8.1} ms wall {wall:8.1} ms ({:.2} tok/s)",
                if forced.is_some() { " (forced)" } else { "" },
                1e3 / wall.max(0.001));
            if forced.is_none() && (step == 0 || step % 32 == 0) {
                let mut top: Vec<usize> = (0..lg.len()).collect();
                top.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
                let s: Vec<String> = top[..5].iter().map(|&i| format!("{i}:{:.4}", lg[i])).collect();
                println!("  logits top5: {}", s.join(" "));
                if let Some(r) = rawl.as_ref() {
                    let n_nan = r.iter().filter(|v| v.is_nan()).count();
                    let n_inf = r.iter().filter(|v| v.is_infinite()).count();
                    let mut fin: Vec<f32> = r.iter().cloned().filter(|v| v.is_finite()).collect();
                    fin.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let (mn, mx, med) = if fin.is_empty() {
                        (0.0f32, 0.0f32, 0.0f32)
                    } else {
                        (fin[0], *fin.last().unwrap(), fin[fin.len() / 2])
                    };
                    let mut ti: Vec<usize> = (0..r.len()).filter(|&i| r[i].is_finite()).collect();
                    ti.sort_by(|&a, &b| r[b].partial_cmp(&r[a]).unwrap());
                    let s2: Vec<String> = ti[..8.min(ti.len())]
                        .iter()
                        .map(|&i| format!("{i}:{:.3}/{:.3}", r[i], lg[i]))
                        .collect();
                    println!(
                        "  raw nan {n_nan} inf {n_inf} min {mn:.3} max {mx:.3} med {med:.3} | top8 finite id:raw/capped {}",
                        s2.join(" ")
                    );
                    let nan_ids: Vec<usize> =
                        (0..r.len()).filter(|&i| r[i].is_nan()).take(12).collect();
                    println!("  first nan ids: {:?}", nan_ids);
                    if let Ok(f) = chain.head.as_ref().unwrap().finaln_dump(&gpu) {
                        let f_nan = f.iter().filter(|v| v.is_nan()).count();
                        let mut ff: Vec<f32> = f.iter().cloned().filter(|v| v.is_finite()).collect();
                        ff.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let (fmn, fmx) = if ff.is_empty() {
                            (0.0f32, 0.0f32)
                        } else {
                            (ff[0], *ff.last().unwrap())
                        };
                        println!("  finaln nan {f_nan}/2304 min {fmn:.4} max {fmx:.4}");
                    }
                }
            }
            if let Some((_, st)) = chat_vocab.as_ref() {
                if forced.is_none() && nt == st.model_end_sampling {
                    gen.push(nt);
                    stop_tok = Some(nt);
                    println!("  stop token <|content_model_end_sampling|> at step {step}");
                    break;
                }
            }
            gen.push(nt);
            tok = nt;
            q0 += 1;
        }
        let wall = t_all.elapsed().as_secs_f64();
        std::fs::write(dir48.join("decode500-ids.txt"),
            gen.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n"))?;
        println!("== decode {} tokens: {wall:.1} s = {:.2} tok/s ==",
            gen.len(), gen.len() as f64 / wall.max(1e-9));
        if let Some((v, st)) = chat_vocab.as_ref() {
            let (thinking, answer, control) = chat::split_thinking(v, st, &gen);
            println!("----- thinking ({} tokens) -----\n{}", control.len(), thinking);
            println!("----- answer -----\n{answer}");
            println!("----- raw detok -----\n{}", chat::detokenize(v, &gen));
            let _ = stop_tok;
        }
        return Ok(());
    }

    // ------------------------------------------------------------ validation
    let skip_val = args.iter().any(|a| a == "--no-validate");
    if !skip_val {
    let val_m = 16usize;
    let xs_val = if let Some(ids) = &ids { load_x_ids(&g, t_embd, &tok_norm, &ids[..val_m], eps)? } else { load_x(&g, t_embd, &tok_norm, 1000, val_m, eps)? };
    let xrows: Vec<Vec<f32>> = (0..val_m).map(|t| xs_val[t * 2304..(t + 1) * 2304].to_vec()).collect();
    gpu.upload(&chain.acts.x0, &f32_bytes(&xs_val))?;
    chain.zero_state(&gpu, val_m)?;
    chain.clear_hist(&gpu)?;
    println!("\n== validation: {val_m} tokens through {n_layers} layer(s), GPU vs f64 CPU ==");
    let mut gpu_st = Vec::new();
    let mut prevs: Vec<Vec<f32>> = Vec::new();
    let mut cpu_st = Vec::new();
    let mut blocks_host: Vec<Vec<Vec<f32>>> = vec![xrows.clone()];
    for li in 0..n_layers {
        let t = Instant::now();
        prevs.push(dl_f32(&gpu, &chain.acts.prev, val_m * 2304)?);
        chain.run_layer(&gpu, li, val_m, 0, val_m, false)?;
        gpu_st.push(capture_layer(&gpu, &chain, li, val_m)?);
        println!("  blk.{li} GPU {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
        // CPU reference for this layer while its raw expert rows are resident.
        let mut c = cpu_chain(&chain.specs[li..li + 1], &xrows, val_m, eps, cap_q, cap_r,
            &[prevs[li].clone()], &blocks_host, li, false, None);
        cpu_st.append(&mut c);
        if let Some(f) = chain.specs[li].ffn.as_mut() {
            f.gu.raw = Vec::new();
            f.down.raw = Vec::new();
        }
        if [5usize, 11, 17].contains(&li) {
            let flat = &gpu_st[li].out;
            blocks_host.push((0..val_m).map(|t| flat[t * 2304..(t + 1) * 2304].to_vec()).collect());
        }
    }
    let fail = compare_chains(&gpu_st, &cpu_st, &chain.specs);
    if fail > 0 { println!("WARNING: {fail} chain stage(s) above the strict tolerance (see above)"); }
    if visits48 {
        gpu.upload(&chain.acts.x0, &f32_bytes(&xs_val))?;
        chain.zero_state(&gpu, val_m)?;
        chain.clear_hist(&gpu)?;
        let mut hstate: Vec<Option<Vec<f32>>> = vec![None; 9];
        hstate[0] = Some(xrows.iter().flat_map(|r| r.iter().copied()).collect());
        let mut tblocks: Vec<Vec<Vec<f32>>> = vec![xrows.clone()];
        let mut cpu_kv: Vec<Option<(Vec<u8>, Vec<u8>)>> = vec![None; 48];
        let mut worst = 0.0f64;
        let mut id_total = 0usize;
        for vi in 0..chain.visits.len() {
            let v = chain.visits[vi].clone();
            let phys = v.phys;
            let pass = v.pass;
            let mut prev = dl_f32(&gpu, &chain.acts.prev, val_m * 2304)?;
            if let Some(src) = v.reset_prev { prev = hstate[src].clone().unwrap(); }
            hstate[8] = Some(prev.clone());
            let extras: Vec<Vec<f32>> = v.extras.iter().map(|&i| hstate[i].clone().unwrap()).collect();
            let ffn_prev = if phys % 6 == 0 && phys > 0 { hstate[8].clone() } else { None };
            chain.run_visit(&gpu, vi, val_m, 0, val_m, false)?;
            let got = dl_f32(&gpu, &chain.acts.prev, val_m * 2304)?;
            if let Some(bo) = v.block_out { hstate[bo] = Some(got.clone()); }
            let lp = chain.specs[phys].loop_.as_ref();
            let ctrl = if pass > 0 {
                let (a, b) = v.bank.unwrap();
                Some(CpuCtrl {
                    pass,
                    bank_a: hstate[a].clone().unwrap(),
                    bank_b: hstate[b].clone().unwrap(),
                    msg_query: &lp.unwrap().msg_query,
                    ctrl: &lp.unwrap().ctrl,
                })
            } else { None };
            let sk = if v.shared { cpu_kv[v.slot].as_ref() } else { None };
            let shared_kv = sk.map(|(k, vv)| (k.as_slice(), vv.as_slice()));
            let cv = CpuVisit {
                extras: &extras,
                prev: &prev,
                ffn_prev: ffn_prev.as_deref(),
                ctrl: ctrl.as_ref(),
                shared_kv,
            };
            let c = cpu_chain(&chain.specs[phys..phys + 1], &xrows, val_m, eps, cap_q, cap_r,
                &[prev.clone()], &tblocks, phys, false, Some(&cv));
            if !v.shared {
                cpu_kv[v.slot] = Some((c[0].kcache.clone(), c[0].vcache.clone()));
            }
            let (ma, rel, cos) = chain_diff(&got, &c[0].out);
            if ma > worst { worst = ma; }
            let gids = bytes_to_u32(&gpu.download(&chain.acts.dids, (val_m * 8 * 4) as u64)?);
            let mut idbad = 0usize;
            for i in 0..gids.len() { if gids[i] != c[0].fids[i] { idbad += 1; } }
            id_total += idbad;
            println!("  visit {vi:2} blk.{phys:<2} p{pass} CPU: max_abs={ma:.3e} rel={rel:.3e} cos={cos:.9} ids_bad={idbad}");
            if [5usize, 11, 17].contains(&phys) && pass == 0 {
                tblocks.push((0..val_m).map(|t| got[t * 2304..(t + 1) * 2304].to_vec()).collect());
            }
        }
        println!("  48-visit CPU check: worst max_abs={worst:.3e}, id mismatches={id_total}");

        let out = dl_f32(&gpu, &chain.acts.prev, val_m * 2304)?;
        let bad = out.iter().filter(|v| !v.is_finite()).count();
        println!("  48-visit smoke: {} visits, nonfinite={}", chain.visits.len(), bad);
        if bad != 0 { anyhow::bail!("48-visit smoke produced non-finite values"); }
    }
    if small {
        println!("\n--small: validation passed");
        return Ok(());
    }

    }

    // ------------------------------------------------------------ chunk 0
    println!("\n== chunk 0: {chunk} tokens through {n_layers} layer(s) ==");
    let xs0 = if let Some(ids) = &ids { load_x_ids(&g, t_embd, &tok_norm, &ids[..chunk], eps)? } else { load_x(&g, t_embd, &tok_norm, 1000, chunk, eps)? };
    gpu.upload(&chain.acts.x0, &f32_bytes(&xs0))?;
    chain.zero_state(&gpu, chunk)?;
    chain.clear_hist(&gpu)?;
    chain.run_chunk(&gpu, chunk, 0, chunk, false)?;
    gpu.upload(&chain.acts.x0, &f32_bytes(&xs0))?;
    chain.zero_state(&gpu, chunk)?;
    chain.clear_hist(&gpu)?;
    let t_wall0 = Instant::now();
    let chunk_ms = chain.run_chunk(&gpu, chunk, 0, chunk, true)?;
    // NOTE: no extra head step here. `--probe-last` already runs mix->norm->head on the
    // finished chunk and prints "prefill last-token logits". An extra step() re-consumes
    // the state and prints different (wrong) numbers.
    let chunk_wall = t_wall0.elapsed().as_secs_f64() * 1e3;
    println!("  GPU sum {:.1} ms, wall {:.1} ms ({:.0} tok/s wall for this chain)", chunk_ms, chunk_wall, chunk as f64 / (chunk_wall / 1e3));

    if probe_last {
        let h = chain.head.as_ref().unwrap();
        let lg = h.probe(&gpu,
            [&chain.acts.x0, &chain.acts.blocks[0], &chain.acts.blocks[1], &chain.acts.blocks[2], &chain.acts.prev],
            chunk - 1, eps)?;
        // TEMP measurement hook: full capped logits + the last hidden row.
        if let Ok(p) = std::env::var("INKLING_DUMP") {
            std::fs::write(format!("{p}.logits.f32"), f32_bytes(&lg))?;
            let hd = dl_f32(&gpu, &chain.acts.prev, chunk * 2304)?;
            std::fs::write(format!("{p}.hidden.f32"), f32_bytes(&hd[(chunk - 1) * 2304..]))?;
            // TEMP: last 64 rows, to compare a row across chunk lengths.
            std::fs::write(format!("{p}.last64.f32"), f32_bytes(&hd[(chunk.saturating_sub(64)) * 2304..]))?;
            // The five rows the head mix consumes at the last position, in the
            // order serve copies them (x0, blocks[0..2], prev), plus the
            // post-norm vector. Makes a serve-vs-live state diff exact.
            let mut st: Vec<f32> = Vec::with_capacity(5 * 2304);
            for src in [&chain.acts.x0, &chain.acts.blocks[0], &chain.acts.blocks[1],
                        &chain.acts.blocks[2], &chain.acts.prev] {
                let b = gpu.download_range(src, ((chunk - 1) * 2304 * 4) as u64, (2304 * 4) as u64)?;
                st.extend_from_slice(&bytes_to_f32(&b));
            }
            std::fs::write(format!("{p}.states.f32"), f32_bytes(&st))?;
            let fin = dl_f32(&gpu, &h.finaln, 2304)?;
            std::fs::write(format!("{p}.finaln.f32"), f32_bytes(&fin))?;
            println!("  dumped {} logits, 5x2304 states, 2304 finaln to {p}.*", lg.len());
        }
        let mut top: Vec<usize> = (0..lg.len()).collect();
        top.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
        let s: Vec<String> = top[..10].iter().map(|&i| format!("{i}:{:.4}", lg[i])).collect();
        println!("  prefill last-token logits top10: {}", s.join(" "));
        return Ok(());
    }

    // Chunk-0 boundary: re-run layer 0 (idempotent append at keys 0..16K) and
    // compare its last 8 queries to f64 over the 16K q4 cache. This is the first
    // test of the SWA 1024 window at a 16K position.
    if !visits48 {
        chain.clear_hist(&gpu)?;
        gpu.upload(&chain.acts.x0, &f32_bytes(&xs0))?;
        chain.zero_state(&gpu, chunk)?;
        chain.run_layer(&gpu, 0, chunk, 0, chunk, false)?;
        let kb = gpu.download(&chain.layers[0].kcache, chain.layers[0].kcache.size)?;
        let vb = gpu.download(&chain.layers[0].vcache, chain.layers[0].vcache.size)?;
        let maxk = (chain.layers[0].kcache.size / (NKV as u64 * 80)) as usize;
        let mut last_ok = false;
        for q0 in [0usize, 512, 1024, 8192, 16376] {
            let off = (q0 * NQ_ROWS * 4) as u64;
            let roff = (q0 * NREL_ROWS * 4) as u64;
            let soff = (q0 * NH * 4) as u64;
            let q8 = bytes_to_f32(&gpu.download_range(&chain.acts.dqc, off, (8 * NQ_ROWS * 4) as u64)?);
            let r8 = bytes_to_f32(&gpu.download_range(&chain.acts.drc, roff, (8 * NREL_ROWS * 4) as u64)?);
            let s8 = bytes_to_f32(&gpu.download_range(&chain.acts.dsink, soff, (8 * NH * 4) as u64)?);
            let a8 = bytes_to_f32(&gpu.download_range(&chain.acts.dattn, off, (8 * NQ_ROWS * 4) as u64)?);
            let want = cpu_attention_rows(&q8, &r8, &s8, &kb, &vb, maxk, q0, 8, SWA, 0.0, &chain.specs[0].rel_bias);
            let w64: Vec<f64> = want.iter().map(|v| *v as f64).collect();
            let (ba, _, bcos) = diff(&a8, &w64);
            let ok = ba < 2e-3 && bcos > 0.9999;
            println!("  chunk0 blk.0 q0={:<5} max_abs={:.3e} cos={:.9}  {}", q0, ba, bcos, if ok { "PASS" } else { "FAIL" });
            if q0 == 16376 { last_ok = ok; }
        }
        if !last_ok { bail!("chunk-0 SWA boundary failed"); }
    }

    if visits48 {
        let dir48 = std::path::Path::new(r"..\results\raw\prefill-chain");
        std::fs::create_dir_all(dir48)?;
        let tag = args.iter().position(|a| a == "--ckpt-tag")
            .and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "c0".to_string());
        let t_ck = Instant::now();
        let mut ck_bytes = 0usize;
        let mut ck_slots = 0usize;
        for slot in 0..24usize {
            let l = &chain.layers[slot];
            let name = format!("kv48-{tag}-s{slot:02}.bin");
            if slot == 11 || slot == 17 {
                ck_bytes += save_parts(&gpu, dir48, &name, &[&l.kcache, &l.vcache])?;
            } else {
                ck_bytes += save_parts(&gpu, dir48, &name,
                    &[&l.kcache, &l.vcache, &l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn])?;
            }
            if let Some(cap) = &l.v3cap {
                let maxk = (l.kcache.size / (NKV as u64 * 80)) as usize;
                let nk = if l.is_swa { maxk } else { chunk.min(maxk) };
                let raw = gpu.download(cap, cap.size)?;
                let mut out = Vec::with_capacity(40 + NKV * nk * 128 * 4);
                out.extend_from_slice(b"V3F32001");
                for x in [1u32, NKV as u32, nk as u32, maxk as u32, 0, 0, 0, 0] {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                for h in 0..NKV {
                    let o = h * maxk * 128 * 4;
                    out.extend_from_slice(&raw[o..o + nk * 128 * 4]);
                }
                let cap_name = format!("v3-{tag}-s{slot:02}.f32");
                std::fs::write(dir48.join(&cap_name), &out)?;
                println!("  {cap_name}: {} keys x {NKV} heads, {:.1} MB",
                    nk, out.len() as f64 / 1e6);
            }
            ck_slots += 1;
        }
        let want = chain.required_slots();
        for &i in &want {
            let s = chain.slots[i].as_ref().ok_or_else(|| anyhow::anyhow!(
                "pass slot s{:02} is required by the visit list but was not allocated", 24 + i))?;
            let name = format!("kv48-{tag}-s{:02}.bin", 24 + i);
            ck_bytes += save_parts(&gpu, dir48, &name,
                &[&s.kc, &s.vc, &s.hk, &s.hv, &s.hp, &s.hf])?;
            ck_slots += 1;
        }
        save_slot_manifest(dir48, &tag, &want)?;
        for (k, il) in [11usize, 17].iter().enumerate() {
            let (hk, hv, hp, hf) = chain.shared_hist[k].as_ref().unwrap();
            let name = format!("kv48-{tag}-sh{il}.bin");
            ck_bytes += save_parts(&gpu, dir48, &name, &[hk, hv, hp, hf])?;
        }
        println!("  48-slot checkpoint: {ck_slots} slots, {:.2} MB in {:.1} ms",
            ck_bytes as f64 / 1e6, t_ck.elapsed().as_secs_f64() * 1e3);

        // Ring boundary: re-run prelude visit 0 and check its last 8 queries
        // against f64 over a linear cache reconstructed from the 1,088-key ring.
        chain.zero_state(&gpu, chunk)?;
        gpu.upload(&chain.acts.x0, &f32_bytes(&xs0))?;
        let l0 = &chain.layers[0];
        gpu.upload(&l0.hist_k, &vec![0u8; 3 * NKV_ROWS * 4])?;
        gpu.upload(&l0.hist_v, &vec![0u8; 3 * NKV_ROWS * 4])?;
        gpu.upload(&l0.hist_post, &vec![0u8; 3 * 2304 * 4])?;
        gpu.upload(&l0.hist_ffn, &vec![0u8; 3 * 2304 * 4])?;
        chain.run_visit(&gpu, 0, chunk, 0, chunk, false)?;
        let l0 = &chain.layers[0];
        let rk = gpu.download(&l0.kcache, l0.kcache.size)?;
        let rv = gpu.download(&l0.vcache, l0.vcache.size)?;
        let cap = (l0.kcache.size / (NKV as u64 * 80)) as usize;
        // TEMP: verify the ring slots and the last compact window plane against
        // the K/V projections that produced them (INKLING_RINGCHECK=1).
        if std::env::var("INKLING_RINGCHECK").is_ok() {
            let dkc = dl_f32(&gpu, &chain.acts.dkc, chunk * NKV_ROWS)?;
            let dvr = dl_f32(&gpu, &chain.acts.dvr, chunk * NKV_ROWS)?;
            for &key in &[chunk - 1, chunk.saturating_sub(2), 0usize] {
                let slot = key % cap;
                let (mut bk, mut bv) = (0usize, 0usize);
                for kv in 0..NKV {
                    let x = &dkc[key * NKV_ROWS + kv * HD..key * NKV_ROWS + (kv + 1) * HD];
                    let w = q4_quantize(x);
                    if rk[(kv * cap + slot) * 80..(kv * cap + slot + 1) * 80] != w[..] { bk += 1; }
                    let x = &dvr[key * NKV_ROWS + kv * HD..key * NKV_ROWS + (kv + 1) * HD];
                    let w = q4_quantize(x);
                    if rv[(kv * cap + slot) * 80..(kv * cap + slot + 1) * 80] != w[..] { bv += 1; }
                }
                println!("  ring content key {key} slot {slot}: k_bad {bk} v_bad {bv}");
            }
            let wck = gpu.download(&chain.acts.wck, chain.acts.wck.size)?;
            let nb = (chunk + BQ - 1) / BQ;
            let b = nb - 1;
            let qbase = b * BQ;
            let start = if qbase + 1 > 1024 { qbase + 1 - 1024 } else { 0 };
            let len = chunk - start;
            let mut bad = 0usize;
            for kv in 0..NKV {
                for j in 0..len {
                    let src = (kv * cap + (start + j) % cap) * 80;
                    let dst = ((b * NKV + kv) * WINDOW_CAP + j) * 80;
                    if rk[src..src + 80] != wck[dst..dst + 80] { bad += 1; }
                }
            }
            println!("  wcopy plane {b} start {start} len {len}: {bad} mismatched keys");
        }
        let mut lin_k = vec![0u8; NKV * chunk * 80];
        let mut lin_v = vec![0u8; NKV * chunk * 80];
        for kv in 0..NKV {
            let n = cap.min(chunk);
            for j in 0..n {
                let abs = chunk - n + j;
                let ri = abs % cap;
                let src = (kv * cap + ri) * 80;
                let dst = (kv * chunk + abs) * 80;
                lin_k[dst..dst + 80].copy_from_slice(&rk[src..src + 80]);
                lin_v[dst..dst + 80].copy_from_slice(&rv[src..src + 80]);
            }
        }
        let q0 = chunk - 8;
        let q8 = bytes_to_f32(&gpu.download_range(&chain.acts.dqc, (q0 * NQ_ROWS * 4) as u64, (8 * NQ_ROWS * 4) as u64)?);
        let r8 = bytes_to_f32(&gpu.download_range(&chain.acts.drc, (q0 * NREL_ROWS * 4) as u64, (8 * NREL_ROWS * 4) as u64)?);
        let s8 = bytes_to_f32(&gpu.download_range(&chain.acts.dsink, (q0 * NH * 4) as u64, (8 * NH * 4) as u64)?);
        let a8 = bytes_to_f32(&gpu.download_range(&chain.acts.dattn, (q0 * NQ_ROWS * 4) as u64, (8 * NQ_ROWS * 4) as u64)?);
        let want = cpu_attention_rows(&q8, &r8, &s8, &lin_k, &lin_v, chunk, q0, 8, SWA, 0.0, &chain.specs[0].rel_bias);
        let w64: Vec<f64> = want.iter().map(|v| *v as f64).collect();
        let (ba, _, bcos) = diff(&a8, &w64);
        println!("  ring boundary blk.0 8 queries @ {q0}: max_abs={ba:.3e} cos={bcos:.9}  {}",
            if ba < 2e-3 && bcos > 0.9999 { "PASS" } else { "FAIL" });
        if ba >= 2e-3 || bcos <= 0.9999 { bail!("48-visit ring boundary failed"); }

        // Reload the append-only checkpoint and continue.
        let t_re = Instant::now();
        for slot in 0..24usize {
            let l = &chain.layers[slot];
            let name = format!("kv48-{tag}-s{slot:02}.bin");
            if slot == 11 || slot == 17 {
                load_parts(&gpu, dir48, &name, &[&l.kcache, &l.vcache])?;
            } else {
                load_parts(&gpu, dir48, &name,
                    &[&l.kcache, &l.vcache, &l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn])?;
            }
        }
        let want = chain.required_slots();
        check_slot_manifest(dir48, &tag, &want)?;
        for &i in &want {
            let s = chain.slots[i].as_ref().ok_or_else(|| anyhow::anyhow!(
                "pass slot s{:02} is required by the visit list but was not allocated", 24 + i))?;
            let name = format!("kv48-{tag}-s{:02}.bin", 24 + i);
            load_parts(&gpu, dir48, &name, &[&s.kc, &s.vc, &s.hk, &s.hv, &s.hp, &s.hf])
                .with_context(|| format!("checkpoint {tag} pass slot s{:02}", 24 + i))?;
        }
        for (k, il) in [11usize, 17].iter().enumerate() {
            let (hk, hv, hp, hf) = chain.shared_hist[k].as_ref().unwrap();
            let name = format!("kv48-{tag}-sh{il}.bin");
            load_parts(&gpu, dir48, &name, &[hk, hv, hp, hf])?;
        }
        println!("  48-slot checkpoint reloaded in {:.1} ms", t_re.elapsed().as_secs_f64() * 1e3);

        let ckpt_every: usize = args.iter().position(|a| a == "--ckpt-every")
            .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(1);
        let n_chunks = (ctx + chunk - 1) / chunk;
        let mut total_wall = chunk_wall;
        let mut total_gpu = chunk_ms;
        for c in 1..n_chunks {
            let mc = (ctx - c * chunk).min(chunk);
            let xs = if let Some(ids) = &ids { load_x_ids(&g, t_embd, &tok_norm, &ids[c * chunk..c * chunk + mc], eps)? } else { load_x(&g, t_embd, &tok_norm, 1000 + c * chunk, mc, eps)? };
            gpu.upload(&chain.acts.x0, &f32_bytes(&xs))?;
            chain.zero_state(&gpu, mc)?;
            let q0 = c * chunk;
            let nk = q0 + mc;
            let tw = Instant::now();
            let gms = chain.run_chunk(&gpu, mc, q0, nk, true)?;
            let wall = tw.elapsed().as_secs_f64() * 1e3;
            total_wall += wall;
            total_gpu += gms;
            println!("  chunk {c}: {mc} tokens, GPU {gms:.1} ms, wall {wall:.1} ms ({:.0} tok/s)",
                mc as f64 / (wall / 1e3));
            if (c + 1) % ckpt_every == 0 || c + 1 == n_chunks {
                let tag = format!("c{c}");
                let t = Instant::now();
                let mut by = 0usize;
                for slot in 0..24usize {
                    let l = &chain.layers[slot];
                    let name = format!("kv48-{tag}-s{slot:02}.bin");
                    if slot == 11 || slot == 17 {
                        by += save_parts(&gpu, dir48, &name, &[&l.kcache, &l.vcache])?;
                    } else {
                        by += save_parts(&gpu, dir48, &name,
                            &[&l.kcache, &l.vcache, &l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn])?;
                    }
                }
                let want = chain.required_slots();
                for &i in &want {
                    let s = chain.slots[i].as_ref().ok_or_else(|| anyhow::anyhow!(
                        "pass slot s{:02} is required by the visit list but was not allocated", 24 + i))?;
                    let name = format!("kv48-{tag}-s{:02}.bin", 24 + i);
                    by += save_parts(&gpu, dir48, &name, &[&s.kc, &s.vc, &s.hk, &s.hv, &s.hp, &s.hf])?;
                }
                save_slot_manifest(dir48, &tag, &want)?;
                for (k, il) in [11usize, 17].iter().enumerate() {
                    let (hk, hv, hp, hf) = chain.shared_hist[k].as_ref().unwrap();
                    save_parts(&gpu, dir48, &format!("kv48-{tag}-sh{il}.bin"), &[hk, hv, hp, hf])?;
                }
                println!("  checkpoint {tag}: {:.2} MB in {:.1} ms", by as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3);
            }
        }
        let toks = ctx;
        println!("\n== {n_chunks} chunks, {toks} tokens: wall {:.1} ms = {:.1} tok/s (GPU sum {:.1} ms) ==",
            total_wall, toks as f64 / (total_wall / 1e3), total_gpu);
        return Ok(());
    }

    // ------------------------------------------------------------ checkpoint
    println!("\n== checkpoint: {n_layers} KV slots ==");
    let dir = std::path::Path::new(r"..\results\raw\prefill-chain");
    std::fs::create_dir_all(dir)?;
    let t_chk = Instant::now();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    for (li, l) in chain.layers.iter().enumerate() {
        let kb = gpu.download(&l.kcache, l.kcache.size)?;
        let vb = gpu.download(&l.vcache, l.vcache.size)?;
        let kc = compact_kv(&kb, chunk, max_keys);
        let vc = compact_kv(&vb, chunk, max_keys);
        let hk = gpu.download(&l.hist_k, (3 * NKV_ROWS * 4) as u64)?;
        let hv = gpu.download(&l.hist_v, (3 * NKV_ROWS * 4) as u64)?;
        let hp = gpu.download(&l.hist_post, (3 * 2304 * 4) as u64)?;
        let hf = gpu.download(&l.hist_ffn, (3 * 2304 * 4) as u64)?;
        let mut p = Vec::new();
        p.extend_from_slice(&kc); p.extend_from_slice(&vc);
        p.extend_from_slice(&hk); p.extend_from_slice(&hv); p.extend_from_slice(&hp); p.extend_from_slice(&hf);
        let f = File::create(dir.join(format!("kv-chunk0-l{li}.bin")))?;
        let mut w = BufWriter::new(f);
        let hdr = checkpoint_header(li as u32, chunk, max_keys, &p);
        w.write_all(&hdr)?; w.write_all(&p)?; w.flush()?;
        payloads.push(p);
    }
    let slot_mb = payloads[0].len() as f64 / 1e6;
    println!("  one layer slot {:.2} MB; {n_layers} slots {:.2} MB written in {:.1} ms ({:.2} GB/s)",
        slot_mb, slot_mb * n_layers as f64, t_chk.elapsed().as_secs_f64() * 1e3,
        slot_mb * n_layers as f64 / 1e3 / t_chk.elapsed().as_secs_f64());

    if no_reload {
        println!("\nNOTE: attention-sublayer chain; FFN/MoE excluded.");
        return Ok(());
    }

    let t_reload = Instant::now();
    for li in 0..n_layers {
        let mut f = File::open(dir.join(format!("kv-chunk0-l{li}.bin")))?;
        let mut all = Vec::new(); f.read_to_end(&mut all)?;
        if all.len() < 64 || &all[0..8] != b"INKCH02\0" { bail!("bad header blk.{li}"); }
        let wht = u32::from_le_bytes(all[40..44].try_into().unwrap());
        if wht != wht_on() as u32 { bail!("checkpoint blk.{li} has KV basis {wht}, engine is at {}; pass --no-wht or re-prefill", wht_on() as u32); }
        let (nk, _mk, plen, hash) = parse_header(&all[..64]);
        if nk as usize != chunk || all.len() != 64 + plen as usize { bail!("bad size blk.{li}"); }
        let p = &all[64..];
        if fnv1a(p) != hash { bail!("hash mismatch blk.{li}"); }
        let kc = expand_kv(&p[..nk as usize * NKV * 80], nk as usize, max_keys);
        let vc = expand_kv(&p[nk as usize * NKV * 80..2 * nk as usize * NKV * 80], nk as usize, max_keys);
        gpu.upload(&chain.layers[li].kcache, &kc)?;
        gpu.upload(&chain.layers[li].vcache, &vc)?;
    }
    let reload_ms = t_reload.elapsed().as_secs_f64() * 1e3;
    println!("  {n_layers} slots reloaded in {:.1} ms", reload_ms);

    // ------------------------------------------------------------ chunk 1
    println!("\n== chunk 1: positions {chunk}..{}, continuing from the checkpoint ==", 2 * chunk);
    let xs1 = if let Some(ids) = &ids { load_x_ids(&g, t_embd, &tok_norm, &ids[chunk..2 * chunk], eps)? } else { load_x(&g, t_embd, &tok_norm, 1000 + chunk, chunk, eps)? };
    for li in 0..n_layers {
        let p = &payloads[li];
        let off = 2 * chunk * NKV * 80;
        gpu.upload(&chain.layers[li].hist_k, &p[off..off + 3 * NKV_ROWS * 4])?;
        gpu.upload(&chain.layers[li].hist_v, &p[off + 3 * NKV_ROWS * 4..off + 6 * NKV_ROWS * 4])?;
        gpu.upload(&chain.layers[li].hist_post, &p[off + 6 * NKV_ROWS * 4..off + 6 * NKV_ROWS * 4 + 3 * 2304 * 4])?;
        gpu.upload(&chain.layers[li].hist_ffn, &p[off + 6 * NKV_ROWS * 4 + 3 * 2304 * 4..])?;
    }
    gpu.upload(&chain.acts.x0, &f32_bytes(&xs1))?;
    chain.zero_state(&gpu, chunk)?;
    let warm = chain.run_chunk(&gpu, chunk, chunk, 2 * chunk, false)?;
    let _ = warm;
    // reset transient state + history, keep the reloaded KV
    gpu.upload(&chain.acts.x0, &f32_bytes(&xs1))?;
    chain.zero_state(&gpu, chunk)?;
    for li in 0..n_layers {
        let p = &payloads[li];
        let off = 2 * chunk * NKV * 80;
        gpu.upload(&chain.layers[li].hist_k, &p[off..off + 3 * NKV_ROWS * 4])?;
        gpu.upload(&chain.layers[li].hist_v, &p[off + 3 * NKV_ROWS * 4..off + 6 * NKV_ROWS * 4])?;
        gpu.upload(&chain.layers[li].hist_post, &p[off + 6 * NKV_ROWS * 4..off + 6 * NKV_ROWS * 4 + 3 * 2304 * 4])?;
        gpu.upload(&chain.layers[li].hist_ffn, &p[off + 6 * NKV_ROWS * 4 + 3 * 2304 * 4..])?;
    }
    let t_wall1 = Instant::now();
    let chunk1_ms = chain.run_chunk(&gpu, chunk, chunk, 2 * chunk, true)?;
    let chunk1_wall = t_wall1.elapsed().as_secs_f64() * 1e3;
    println!("  GPU sum {:.1} ms, wall {:.1} ms ({:.0} tok/s wall for the second chunk)", chunk1_ms, chunk1_wall, chunk as f64 / (chunk1_wall / 1e3));

    // Boundary: re-run layer 0 on chunk 1 (idempotent append), then f64 attention
    // over the reloaded+appended q4 cache for its first 8 queries. Restore the
    // chunk-0-end conv history first so the re-run reproduces the timed output.
    {
        let p = &payloads[0];
        let off = 2 * chunk * NKV * 80;
        gpu.upload(&chain.layers[0].hist_k, &p[off..off + 3 * NKV_ROWS * 4])?;
        gpu.upload(&chain.layers[0].hist_v, &p[off + 3 * NKV_ROWS * 4..off + 6 * NKV_ROWS * 4])?;
        gpu.upload(&chain.layers[0].hist_post, &p[off + 6 * NKV_ROWS * 4..off + 6 * NKV_ROWS * 4 + 3 * 2304 * 4])?;
        gpu.upload(&chain.acts.x0, &f32_bytes(&xs1))?;
        chain.zero_state(&gpu, chunk)?;
    }
    chain.run_layer(&gpu, 0, chunk, chunk, 2 * chunk, false)?;
    let q8 = dl_f32(&gpu, &chain.acts.dqc, 8 * NQ_ROWS)?;
    let r8 = dl_f32(&gpu, &chain.acts.drc, 8 * NREL_ROWS)?;
    let s8 = dl_f32(&gpu, &chain.acts.dsink, 8 * NH)?;
    let a8 = dl_f32(&gpu, &chain.acts.dattn, 8 * NQ_ROWS)?;
    let kb = gpu.download(&chain.layers[0].kcache, (NKV * max_keys * 80) as u64)?;
    let vb = gpu.download(&chain.layers[0].vcache, (NKV * max_keys * 80) as u64)?;
    let want = cpu_attention_rows(&q8, &r8, &s8, &kb, &vb, max_keys, chunk, 8, SWA, 0.0, &chain.specs[0].rel_bias);
    let w64: Vec<f64> = want.iter().map(|v| *v as f64).collect();
    let (ba, brel, bcos) = diff(&a8, &w64);
    println!("  boundary blk.0 8 queries @ {chunk}: max_abs={:.3e} rel={:.3e} cos={:.9}  {}",
        ba, brel, bcos, if ba < 2e-3 && bcos > 0.9999 { "PASS" } else { "FAIL" });
    if ba >= 2e-3 || bcos <= 0.9999 { bail!("chunk-1 boundary failed"); }

    println!("\n== projection ==");
    println!("  {n_layers} layers, 16K chunk: wall {:.1} ms = {:.0} tok/s (GPU sum {:.1} ms)", chunk_wall, chunk as f64 / (chunk_wall / 1e3), chunk_ms);
    if n_layers == 24 {
        println!("  vs the 716 tok/s attention-only extrapolation: {:.2}x", 716.0 / (chunk as f64 / (chunk_ms / 1e3)));
    }
    println!("  checkpoint: one layer {:.2} MB; {n_layers} slots {:.2} MB; reload {:.1} ms", slot_mb, slot_mb * n_layers as f64, reload_ms);
    println!("\nNOTE: attention-sublayer chain only. FFN/MoE, output mix/head and the 48-visit");
    println!("loop are excluded. No end-to-end or 40/50 claim.");
    Ok(())
}



























