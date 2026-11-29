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
#[path = "iq1s_table.rs"]
mod iq1s_table;
#[path = "iq2_tables.rs"]
mod iq2_tables;
#[path = "iq3_table.rs"]
mod iq3_table;
use gguf::{Gguf, MetaValue};
use gpu::{bytes_to_f32, f32_bytes, Gpu};
use iq1s_table::IQ1S_GRID;

const RMSNORM_SPV: &[u8] = include_bytes!("../../shaders/rmsnorm_f32.spv");
const Q6_K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv.spv");
const Q8_0_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv.spv");
const Q5_K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv.spv");
const Q4_K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv.spv");
const IQ3XXS_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq3xxs_gemv.spv");
const IQ2XXS_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv.spv");
const IQ2XS_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv.spv");
const IQ2S_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq2s_gemv.spv");
const NVFP4_OFF_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_off.spv");
const BF16_GEMV_SPV: &[u8] = include_bytes!("../../shaders/bf16_gemv.spv");
const HEAD_NORM_SPV: &[u8] = include_bytes!("../../shaders/head_norm.spv");
const CONV_T0_SPV: &[u8] = include_bytes!("../../shaders/conv_t0.spv");
const CONV_T0_DYN_SPV: &[u8] = include_bytes!("../../shaders/conv_t0_dyn.spv");
const Q4_BUILD_SPV: &[u8] = include_bytes!("../../shaders/q4_build.spv");
const ATTN_T0_SPV: &[u8] = include_bytes!("../../shaders/attn_t0_q4.spv");
const ATTN_FAST_B_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_b.spv");
const ATTN_FAST_SPV: &[u8] = include_bytes!("../../shaders/attn_fast.spv");
const ATTN_FAST_COMBINE_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_combine.spv");
const REL_BIAS_TABLE_SPV: &[u8] = include_bytes!("../../shaders/rel_bias_table.spv");
const REL_BIAS_SPV: &[u8] = include_bytes!("../../shaders/rel_bias_t0.spv");
const SIGMOID_MUL_SPV: &[u8] = include_bytes!("../../shaders/sigmoid_mul.spv");
const F32_GEMV_SPV: &[u8] = include_bytes!("../../shaders/f32_gemv.spv");
const IQ1S_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv.spv");
const Q2_0_GEMV_OFF_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_off.spv");
const SITU_SPV: &[u8] = include_bytes!("../../shaders/situ.spv");
const WEIGHTED_SUM_SPV: &[u8] = include_bytes!("../../shaders/weighted_sum.spv");
const WEIGHTED_SUM_POST_SPV: &[u8] = include_bytes!("../../shaders/weighted_sum_post.spv");
const DEPTH_MIX_SPV: &[u8] = include_bytes!("../../shaders/depth_mix2.spv");
const GENERAL_MIX_SPV: &[u8] = include_bytes!("../../shaders/depth_mix.spv");
const DEPTH_MIX3_SPV: &[u8] = include_bytes!("../../shaders/depth_mix3.spv");
const ADD_SPV: &[u8] = include_bytes!("../../shaders/add.spv");
const RMS_ROWS_SPV: &[u8] = include_bytes!("../../shaders/rms_rows.spv");
const ROUTER_SPV: &[u8] = include_bytes!("../../shaders/router_top8.spv");
const ROUTER_PAR_SPV: &[u8] = include_bytes!("../../shaders/router_top8_par.spv");
const IQ1S_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv_dyn.spv");
const Q2_0_DYN_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn.spv");
const IQ2XXS_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn.spv");
const NVFP4_DYN_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn.spv");
const IQ2XS_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv_dyn.spv");
const IQ2S_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2s_gemv_dyn.spv");
const CONTROL_APPLY_SPV: &[u8] = include_bytes!("../../shaders/control_apply.spv");
const CONTROL_GFA_SPV: &[u8] = include_bytes!("../../shaders/control_gfa.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush {
    n_rows: u32,
    n_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPostPush {
    n_rows: u32,
    n_blocks: u32,
    block_start: u32,
    inv_scale: f32,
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
struct ConvDynPush {
    n: u32,
    n_heads: u32,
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FastPush {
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
    chunk_start: u32,
    chunk_keys: u32,
    n_chunks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CombinePush {
    n_chunks: u32,
    n_heads: u32,
    hd: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BiasTablePush {
    n_heads: u32,
    extent: u32,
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SumPostPush {
    n_experts: u32,
    n_embd: u32,
    inv_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DepthPush {
    n: u32,
    eps: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GeneralMixPush {
    n: u32,
    n_states: u32,
    n_queries: u32,
    eps: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PushQ2 {
    n_rows: u32,
    n_blocks: u32,
    w_row: u32,
    y_row: u32,
    x_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RoutePush {
    n_expert: u32,
    n_used: u32,
    w_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DynPush {
    n_rows: u32,
    n_blocks: u32,
    rows_per_expert: u32,
    x_stride: u32,
}

struct FullRef {
    ffn_norm_w: Vec<f32>,
    resq: Vec<f32>,
    router_w: Vec<f32>,
    exp_bias: Vec<f32>,
    ffn_post_w: Vec<f32>,
    gu_scale: Vec<f32>,
    down_scale: Vec<f32>,
    gu_scale_all: Vec<f32>,
    down_scale_all: Vec<f32>,
    eff_w: Vec<f32>,
    gu_raw: Vec<u8>,
    down_raw: Vec<u8>,
    gu_kind: u32,
    down_kind: u32,
    ids: Vec<usize>,
    dfin: Vec<f32>,
    dfn: Vec<f32>,
    ffn_ctrl: Option<Vec<f32>>,
    logits: Vec<f64>,
    gateup: Vec<f64>,
    act: Vec<f64>,
    down: Vec<f64>,
    moe: Vec<f64>,
    moe2: Vec<f32>,
    layer: Vec<f32>,
}

struct FullGpu {
    dfin: gpu::Buf,
    dfn: gpu::Buf,
    dlogits: gpu::Buf,
    dgu_y: gpu::Buf,
    dact: gpu::Buf,
    ddown_y: gpu::Buf,
    dmoe: gpu::Buf,
    dmoe2: gpu::Buf,
    dlayer: gpu::Buf,
    dffn_states: gpu::Buf,
    n_ffn_states: usize,
    dids: gpu::Buf,
    deff_w: gpu::Buf,
    dgu_w_sel: gpu::Buf,
    p_route: gpu::Pipe,
    gpu_route: bool,
    p_iq1s_dyn: Option<gpu::Pipe>,
    p_q2_dyn: Option<gpu::Pipe>,
    p_iq2xxs_dyn: Option<gpu::Pipe>,
    p_iq2xs_dyn: Option<gpu::Pipe>,
    p_iq2s_dyn: Option<gpu::Pipe>,
    p_nvfp4_dyn: Option<gpu::Pipe>,
    p_depth: gpu::Pipe,
    p_ffnmix: gpu::Pipe,
    p_ffnnorm: gpu::Pipe,
    p_router: gpu::Pipe,
    p_iq1s: gpu::Pipe,
    p_iq2xxs: gpu::Pipe,
    p_iq2xs: gpu::Pipe,
    p_iq2s: gpu::Pipe,
    p_situ: gpu::Pipe,
    p_q2: gpu::Pipe,
    p_nvfp4: gpu::Pipe,
    gu_kind: u32,
    down_kind: u32,
    p_wsum: gpu::Pipe,
    p_ffnpost: gpu::Pipe,
    p_add: gpu::Pipe,
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += a[i] as f64 * b[i] as f64;
    }
    s
}

fn ue4m3(b: u8) -> f64 {
    if b == 0 || b == 0x7f { return 0.0; }
    let e = (b >> 3) & 0xf;
    let man = b & 7;
    let raw = if e == 0 { (man as f64) * 2f64.powi(-9) } else { (1.0 + man as f64 / 8.0) * 2f64.powi(e as i32 - 7) };
    raw * 0.5
}

fn nvfp4_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    const KV: [i8; 16] = [0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12];
    let nb = x.len() / 64;
    assert_eq!(raw.len(), nb * 36);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b*36..(b+1)*36];
        for s in 0..4usize {
            let ds = ue4m3(blk[s]);
            for j in 0..8usize {
                let q = blk[4 + s*8 + j];
                acc += ds * KV[(q & 0xf) as usize] as f64 * x[b*64 + s*16 + j] as f64;
                acc += ds * KV[(q >> 4) as usize] as f64 * x[b*64 + s*16 + 8 + j] as f64;
            }
        }
    }
    acc
}

fn iq2xxs_row_ref(w: &[u8], x: &[f32]) -> f64 {
    const STRIDE: usize = 68;
    let mut acc = 0.0f64;
    for b in 0..9usize {
        let base = b * STRIDE;
        let d = half_to_f32(u16::from_le_bytes([w[base], w[base+1]])) as f64;
        for ib in 0..8usize {
            let q0 = u32::from_le_bytes([w[base+4+8*ib],w[base+5+8*ib],w[base+6+8*ib],w[base+7+8*ib]]);
            let q1 = u32::from_le_bytes([w[base+8+8*ib],w[base+9+8*ib],w[base+10+8*ib],w[base+11+8*ib]]);
            let db = d * (0.5 + (q1 >> 28) as f64) * 0.25;
            let mut a = 0.0f64;
            for l in 0..4usize {
                let idx = ((q0 >> (8*l)) & 0xFF) as usize;
                let signs = iq2_tables::KSIGNS_IQ2XS[((q1 >> (7*l)) & 127) as usize];
                let gv = iq2_tables::IQ2XXS_GRID[idx];
                for j in 0..8usize {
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

fn iq2xs_row_ref(w: &[u8], x: &[f32]) -> f64 {
    const STRIDE: usize = 76;
    let mut acc = 0.0f64;
    for b in 0..9usize {
        let base = b*STRIDE;
        let d = half_to_f32(u16::from_le_bytes([w[base],w[base+1]])) as f64;
        for ib in 0..8usize {
            let sc = w[base+68+ib];
            let db0 = d * (0.5 + (sc & 0xF) as f64) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f64) * 0.25;
            let mut a0 = 0.0f64; let mut a1 = 0.0f64;
            for l in 0..4usize {
                let off = base+4+8*ib+2*l;
                let q = u16::from_le_bytes([w[off],w[off+1]]);
                let idx = (q & 511) as usize;
                let signs = iq2_tables::KSIGNS_IQ2XS[(q >> 9) as usize];
                let gv = iq2_tables::IQ2XS_GRID[idx];
                let mut v = 0.0f64;
                for j in 0..8usize {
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

fn iq2s_row_ref(w: &[u8], x: &[f32]) -> f64 {
    const STRIDE: usize = 84;
    let mut acc = 0.0f64;
    for b in 0..9usize {
        let base = b*STRIDE;
        let d = half_to_f32(u16::from_le_bytes([w[base],w[base+1]])) as f64;
        for ib in 0..8usize {
            let sc = w[base+76+ib];
            let db0 = d * (0.5 + (sc & 0xF) as f64) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f64) * 0.25;
            let qh = w[base+68+ib] as u32;
            let mut a0 = 0.0f64; let mut a1 = 0.0f64;
            for l in 0..4usize {
                let idx = (w[base+4+4*ib+l] as u32 | ((qh << (8-2*l)) & 0x300)) as usize;
                let signs = w[base+36+4*ib+l];
                let gv = iq2_tables::IQ2S_GRID[idx];
                let mut v = 0.0f64;
                for j in 0..8usize {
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

fn iq2_row_ref(kind: u32, raw: &[u8], x: &[f32]) -> f64 {
    let bb = match kind { 16 => 66, 17 => 74, _ => 82 };
    let bu = match kind { 16 => 17, 17 => 19, _ => 21 };
    let stride = bu * 4;
    let mut packed = vec![0u8; 9 * stride];
    for b in 0..9 {
        let src = &raw[b*bb..(b+1)*bb];
        let dst = &mut packed[b*stride..(b+1)*stride];
        dst[..2].copy_from_slice(&src[..2]);
        dst[4..4+bb-2].copy_from_slice(&src[2..]);
    }
    match kind { 16 => iq2xxs_row_ref(&packed, x), 17 => iq2xs_row_ref(&packed, x), _ => iq2s_row_ref(&packed, x) }
}

fn repack_iq2(raw: &[u8], bb: usize, bu: usize) -> Vec<u32> {
    let blocks = raw.len() / bb;
    let stride = bu * 4;
    let mut out = vec![0u8; blocks * stride];
    for b in 0..blocks {
        let src = &raw[b*bb..(b+1)*bb];
        let dst = &mut out[b*stride..(b+1)*stride];
        dst[..2].copy_from_slice(&src[..2]);
        dst[4..4+bb-2].copy_from_slice(&src[2..]);
    }
    out.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn iq3_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len()/256;
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b*98..(b+1)*98];
        let d = half_to_f32(u16::from_le_bytes([blk[0],blk[1]])) as f64;
        let qs = &blk[2..66]; let ss=&blk[66..98];
        for ib in 0..8usize {
            let aux = u32::from_le_bytes([ss[4*ib],ss[4*ib+1],ss[4*ib+2],ss[4*ib+3]]);
            let db = d*(0.5 + (aux>>28) as f64)*0.5;
            for l in 0..4usize {
                let signs = iq2_tables::KSIGNS_IQ2XS[((aux>>(7*l))&127) as usize];
                let g0 = iq3_table::IQ3XXS_GRID[qs[ib*8+2*l] as usize];
                let g1 = iq3_table::IQ3XXS_GRID[qs[ib*8+2*l+1] as usize];
                for j in 0..4usize {
                    let v0 = ((g0>>(8*j))&0xff) as f64;
                    let v1 = ((g1>>(8*j))&0xff) as f64;
                    let s0 = if signs&(1<<j)!=0 {-1.0} else {1.0};
                    let s1 = if signs&(1<<(j+4))!=0 {-1.0} else {1.0};
                    acc += db*v0*s0*x[b*256+ib*32+l*8+j] as f64;
                    acc += db*v1*s1*x[b*256+ib*32+l*8+4+j] as f64;
                }
            }
        }
    }
    acc
}

fn repack_iq3(raw: &[u8]) -> Vec<u32> {
    let blocks = raw.len()/98;
    let mut out = vec![0u8; blocks*100];
    for b in 0..blocks {
        let s=&raw[b*98..(b+1)*98]; let d=&mut out[b*100..(b+1)*100];
        d[0..2].copy_from_slice(&s[0..2]);
        d[4..68].copy_from_slice(&s[2..66]);
        d[68..100].copy_from_slice(&s[66..98]);
    }
    out.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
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

fn depth_mix_cpu(states: &[Vec<f32>], queries: &[f32], nq: usize, eps: f32) -> Vec<Vec<f32>> {
    let n = states[0].len();
    let ns = states.len();
    let mut inv = Vec::new();
    let mut sc = Vec::new();
    for k in 0..ns {
        let n2: f64 = states[k].iter().map(|v| (*v as f64)*(*v as f64)).sum();
        inv.push(1.0 / ((n2/n as f64)+eps as f64).sqrt());
    }
    let mut out = Vec::new();
    for q in 0..nq {
        sc.clear();
        for k in 0..ns {
            let d: f64 = states[k].iter().zip(&queries[q*n..(q+1)*n]).map(|(&a,&b)| a as f64*b as f64).sum();
            sc.push(d*inv[k]/(n as f64).sqrt());
        }
        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let den: f64 = sc.iter().map(|s| (s-m).exp()).sum();
        let p: Vec<f64> = sc.iter().map(|s| (s-m).exp()/den).collect();
        out.push((0..n).map(|i| (0..ns).map(|k| p[k]*states[k][i] as f64*inv[k]).sum::<f64>() as f32).collect());
    }
    out
}

fn depth_mix2_cpu(s0: &[f32], s1: &[f32], q: &[f32], eps: f32, scale: f64) -> Vec<f32> {
    let n = s0.len();
    let mut r0 = 0.0f64;
    let mut r1 = 0.0f64;
    let mut d0 = 0.0f64;
    let mut d1 = 0.0f64;
    for i in 0..n {
        r0 += (s0[i] as f64) * (s0[i] as f64);
        r1 += (s1[i] as f64) * (s1[i] as f64);
        d0 += (s0[i] as f64) * (q[i] as f64);
        d1 += (s1[i] as f64) * (q[i] as f64);
    }
    let inv0 = 1.0 / ((r0 / n as f64) + eps as f64).sqrt();
    let inv1 = 1.0 / ((r1 / n as f64) + eps as f64).sqrt();
    let sc0 = d0 * inv0 * scale;
    let sc1 = d1 * inv1 * scale;
    let m = sc0.max(sc1);
    let e0 = (sc0 - m).exp();
    let e1 = (sc1 - m).exp();
    let p0 = e0 / (e0 + e1);
    let p1 = e1 / (e0 + e1);
    (0..n)
        .map(|i| (s0[i] as f64 * inv0 * p0 + s1[i] as f64 * inv1 * p1) as f32)
        .collect()
}

fn control_cpu(
    cur: &[f32],
    msg: &[f32],
    wd: &[f32],
    wg: &[f32],
    wf: &[f32],
    rank: usize,
) -> Vec<f32> {
    let n = cur.len();
    let mut cat = Vec::with_capacity(2 * n);
    cat.extend_from_slice(cur);
    cat.extend_from_slice(msg);
    let mut gate = vec![0.0f32; 2 * n];
    for row in 0..2 {
        let s = &cat[row * n..(row + 1) * n];
        let n2: f64 = s.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let inv = 1.0 / ((n2 / n as f64) + 1e-6).sqrt();
        for i in 0..n {
            gate[row * n + i] = (s[i] as f64 * inv) as f32;
        }
    }
    let mut down = vec![0.0f64; rank];
    for r in 0..rank {
        down[r] = dot_f64(&wd[r * 2 * n..(r + 1) * 2 * n], &gate);
    }
    let down32: Vec<f32> = down.iter().map(|v| *v as f32).collect();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let mut g = 0.0f64;
        let mut f = 0.0f64;
        for r in 0..rank {
            g += wg[i * rank + r] as f64 * down32[r] as f64;
            f += wf[i * rank + r] as f64 * down32[r] as f64;
        }
        let gain = g.tanh();
        let forget = f.tanh();
        out[i] = (cur[i] as f64 - forget * cur[i] as f64 + gain * msg[i] as f64) as f32;
    }
    out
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

fn q4k_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    fn smin(q: &[u8], j: usize) -> (u32, u32) {
        if j < 4 { ((q[j] & 63) as u32, (q[j+4] & 63) as u32) }
        else { (((q[j+4] & 0xf) as u32) | (((q[j-4] >> 6) as u32) << 4),
              ((q[j+4] >> 4) as u32) | (((q[j] >> 6) as u32) << 4)) }
    }
    let nb = x.len()/256;
    assert_eq!(raw.len(), nb*144);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b*144..(b+1)*144];
        let d = half_to_f32(u16::from_le_bytes([blk[0],blk[1]])) as f64;
        let dmin = half_to_f32(u16::from_le_bytes([blk[2],blk[3]])) as f64;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for j in 0..4usize {
            let (sc0,m0) = smin(scales, 2*j);
            let (sc1,m1) = smin(scales, 2*j+1);
            let d1 = d*sc0 as f64; let mm1 = dmin*m0 as f64;
            let d2 = d*sc1 as f64; let mm2 = dmin*m1 as f64;
            for l in 0..32usize {
                let q = qs[j*32+l];
                acc += (d1*(q & 0xf) as f64 - mm1)*x[b*256+j*64+l] as f64;
                acc += (d2*(q >> 4) as f64 - mm2)*x[b*256+j*64+32+l] as f64;
            }
        }
    }
    acc
}

fn q5k_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len() / 256;
    assert_eq!(raw.len(), nb * 176);
    fn smin(q: &[u8], j: usize) -> (u32, u32) {
        if j < 4 {
            ((q[j] & 63) as u32, (q[j + 4] & 63) as u32)
        } else {
            (((q[j + 4] & 0xf) as u32) | (((q[j - 4] >> 6) as u32) << 4),
             ((q[j + 4] >> 4) as u32) | (((q[j] >> 6) as u32) << 4))
        }
    }
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 176..(b + 1) * 176];
        let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]])) as f64;
        let dmin = half_to_f32(u16::from_le_bytes([blk[2], blk[3]])) as f64;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let ql = &blk[48..176];
        for j in 0..4usize {
            let (sc0, m0) = smin(scales, 2 * j);
            let (sc1, m1) = smin(scales, 2 * j + 1);
            let d1 = d * sc0 as f64;
            let mm1 = dmin * m0 as f64;
            let d2 = d * sc1 as f64;
            let mm2 = dmin * m1 as f64;
            let u1 = 1u8 << (2 * j);
            let u2 = 2u8 << (2 * j);
            for l in 0..32usize {
                let q = ql[j * 32 + l];
                let lo = (q & 0xf) as u32 + if qh[l] & u1 != 0 { 16 } else { 0 };
                let hi = (q >> 4) as u32 + if qh[l] & u2 != 0 { 16 } else { 0 };
                acc += (d1 * lo as f64 - mm1) * x[b * 256 + j * 64 + l] as f64;
                acc += (d2 * hi as f64 - mm2) * x[b * 256 + j * 64 + 32 + l] as f64;
            }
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


const SOFTCAP_SPV: &[u8] = include_bytes!("../../shaders/softcap.spv");
const IQ4XS_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv.spv");
const IQ4XS_FAST_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv_fast.spv");
const IQ4XS_WARP_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv_warp.spv");
const IQ4XS_WARP2_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv_warp2.spv");
const IQ4XS_WARP4_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv_warp4.spv");
const IQ1S_DYN_FAST_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv_dyn_fast.spv");
const Q2_0_DYN_FAST_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_fast.spv");
const Q2_0_DYN_WARPS_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_warps.spv");
const Q2_0_DYN_28_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_fast28.spv");
const Q2_0_DYN_ILP2_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_ilp2.spv");
const Q2_0_DYN_LUT_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_lut.spv");
const Q2_0_DYN_T128_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_t128.spv");
const NVFP4_DYN_ILP2_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn_ilp2.spv");
const Q2_0_DYN_ILP4_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_ilp4.spv");
const NVFP4_DYN_28_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn_fast28.spv");
const Q4K_FAST_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv_fast.spv");
const Q5K_FAST_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv_fast.spv");
const Q6K_FAST_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv_fast.spv");
const Q8_FAST_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv_fast.spv");
const Q8_FAST2_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv_fast2.spv");
const Q4K_FAST21_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv_fast21.spv");
const Q5K_FAST21_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv_fast21.spv");
const Q6K_FAST21_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv_fast21.spv");
const Q4K_FAST21_GATED_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv_fast21_gated.spv");
const Q5K_FAST21_GATED_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv_fast21_gated.spv");
const Q6K_FAST21_GATED_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv_fast21_gated.spv");
const Q8_FAST2_GATED_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv_fast2_gated.spv");
const Q8_WARPS_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv_warps.spv");
const Q8_WARPS_GATED_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv_warps_gated.spv");
const NVFP4_DYN_FAST_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn_fast.spv");
const NVFP4_DYN_FAST2_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn_fast2.spv");
const IQ2XXS_DYN_FAST_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_fast.spv");
const IQ2XS_DYN_FAST_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv_dyn_fast.spv");
const IQ2XS_DYN_56_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv_dyn_fast56.spv");
const IQ2XS_DYN_SG_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv_dyn_fast_sg.spv");
const IQ2S_DYN_FAST_SPV: &[u8] = include_bytes!("../../shaders/iq2s_gemv_dyn_fast.spv");
const ARGMAX_SPV: &[u8] = include_bytes!("../../shaders/argmax.spv");

struct Cfg {
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    hd: usize,
    eps: f32,
    cap_q: f32,
    cap_r: f32,
    n_rel: usize,
    n_ff: usize,
    n_expert: usize,
    n_used: usize,
    situ_beta: f64,
    situ_lb: f64,
    w_scale: f64,
    swa: Vec<bool>,
    n_vocab: usize,
    n_unpadded: usize,
    softcap: f32,
    ctx: usize,
    rel_extent: usize,
}

struct LayerW {
    layer: usize,
    is_swa: bool,
    nq: usize,
    q_kind: u32,
    k_kind: u32,
    v_kind: u32,
    o_kind: u32,
    gate_kind: u32,
    rel_kind: u32,
    gu_kind: u32,
    down_kind: u32,
    q_w: gpu::Buf,
    k_w: gpu::Buf,
    v_w: gpu::Buf,
    o_w: gpu::Buf,
    gate_w: gpu::Buf,
    rel_w: gpu::Buf,
    sink_w: gpu::Buf,
    norm_q: gpu::Buf,
    norm_k: gpu::Buf,
    norm_v: gpu::Buf,
    q_clip: gpu::Buf,
    rel_clip: gpu::Buf,
    k_conv: gpu::Buf,
    v_conv: gpu::Buf,
    k_dyn_w: gpu::Buf,
    v_dyn_w: gpu::Buf,
    post_conv: gpu::Buf,
    rel_bias: gpu::Buf,
    attn_resq: Option<gpu::Buf>,
    ffn_norm: gpu::Buf,
    ffn_resq: gpu::Buf,
    ffn_post: gpu::Buf,
    router: gpu::Buf,
    gu_w: gpu::Buf,
    gu_grid: gpu::Buf,
    gu_signs: Option<gpu::Buf>,
    down_w: gpu::Buf,
    gu_scale_all: gpu::Buf,
    down_scale_all: gpu::Buf,
    exp_bias: gpu::Buf,
    msg_query: Option<gpu::Buf>,
    ctrl_wd: Vec<gpu::Buf>,
    ctrl_wg: Vec<gpu::Buf>,
    ctrl_wf: Vec<gpu::Buf>,
    p_q: gpu::Pipe,
    p_k: gpu::Pipe,
    p_v: gpu::Pipe,
    p_r: gpu::Pipe,
    p_o: gpu::Pipe,
    p_gate: gpu::Pipe,
    p_bf16: gpu::Pipe,
    p_norm_q0: gpu::Pipe,
    p_norm_k0: gpu::Pipe,
    p_norm_v0: gpu::Pipe,
    p_norm_qc: gpu::Pipe,
    p_norm_kc: gpu::Pipe,
    p_norm_vc: gpu::Pipe,
    p_qclip: gpu::Pipe,
    p_kconv: gpu::Pipe,
    p_vconv: gpu::Pipe,
    p_rclip: gpu::Pipe,
    p_dynk: gpu::Pipe,
    p_dynv: gpu::Pipe,
    p_kconvg: gpu::Pipe,
    p_vconvg: gpu::Pipe,
    p_postconv: gpu::Pipe,
    p_relbias: gpu::Pipe,
    p_attn_mix: Option<gpu::Pipe>,
    p_ffnmix: gpu::Pipe,
    p_ffnnorm0: gpu::Pipe,
    p_ffnnorm_ctrl: Option<gpu::Pipe>,
    p_router: gpu::Pipe,
    p_route: gpu::Pipe,
    p_gu: gpu::Pipe,
    p_down: gpu::Pipe,
    p_ffnpost: gpu::Pipe,
    p_wsum: gpu::Pipe,
    p_msgmix: Option<gpu::Pipe>,
    p_ctrl: Option<Vec<CtrlPipes>>,
    p_attn_b: Option<gpu::Pipe>,
    p_bt: Option<gpu::Pipe>,
    kcache_full: Option<(gpu::Buf, gpu::Buf)>,
}

struct Act {
    attn_in: gpu::Buf,
    k_in: gpu::Buf,
    v_in: gpu::Buf,
    prev: gpu::Buf,
    states: gpu::Buf,
    mix3: gpu::Buf,
    qin: gpu::Buf,
    kin: gpu::Buf,
    vin: gpu::Buf,
    q: gpu::Buf,
    k: gpu::Buf,
    v: gpu::Buf,
    r: gpu::Buf,
    sink: gpu::Buf,
    bias: gpu::Buf,
    qc: gpu::Buf,
    kconv: gpu::Buf,
    vconv: gpu::Buf,
    dynk: gpu::Buf,
    dynv: gpu::Buf,
    kc: gpu::Buf,
    vr: gpu::Buf,
    rc: gpu::Buf,
    kcache: gpu::Buf,
    vcache: gpu::Buf,
    attn_part: gpu::Buf,
    bias_tab: gpu::Buf,
    attn: gpu::Buf,
    gate: gpu::Buf,
    gated: gpu::Buf,
    o: gpu::Buf,
    out: gpu::Buf,
    ffn_in: gpu::Buf,
    fin: gpu::Buf,
    fnn: gpu::Buf,
    logits: gpu::Buf,
    ids: gpu::Buf,
    eff_w: gpu::Buf,
    gu_w_sel: gpu::Buf,
    gu_y: gpu::Buf,
    actv: gpu::Buf,
    down_y: gpu::Buf,
    moe: gpu::Buf,
    moe2: gpu::Buf,
    layer: gpu::Buf,
    ones: gpu::Buf,
    cat: Vec<gpu::Buf>,
    ctrl_gate: Vec<gpu::Buf>,
    ctrl_down: Vec<gpu::Buf>,
    ctrl_gain: Vec<gpu::Buf>,
    ctrl_forget: Vec<gpu::Buf>,
    ctrl_out: Vec<gpu::Buf>,
    msg_states: gpu::Buf,
    msg: gpu::Buf,
    msg_rows: Vec<gpu::Buf>,
    p_q4k: gpu::Pipe,
    p_q4v: gpu::Pipe,
    p_attn: gpu::Pipe,
    p_sigmul: gpu::Pipe,
    p_kclip: gpu::Pipe,
    p_vrms: gpu::Pipe,
    p_situ: gpu::Pipe,
    p_wsum: gpu::Pipe,
    p_add: gpu::Pipe,
    p_ffnadd: gpu::Pipe,
    p_comb: gpu::Pipe,
}

struct HeadW {
    head_w: gpu::Buf,
    outmix: gpu::Buf,
    finaln: gpu::Buf,
    logits: gpu::Buf,
    capped: gpu::Buf,
    idx: gpu::Buf,
    p_mix: gpu::Pipe,
    p_norm: gpu::Pipe,
    p_head: gpu::Pipe,
    p_soft: gpu::Pipe,
    p_arg: gpu::Pipe,
}

struct CtrlPipes {
    p_rms: gpu::Pipe,
    p_down: gpu::Pipe,
    p_gfa: gpu::Pipe,
}

fn build_act(gpu: &Gpu, cfg: &Cfg) -> Result<Act> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let n = |k: usize| (k * 4) as u64;
    let ne = cfg.n_embd;
    let nkv = cfg.n_head_kv * cfg.hd;
    let nq = cfg.n_head * cfg.hd;
    let mut cat = Vec::new();
    let mut ctrl_gate = Vec::new();
    let mut ctrl_down = Vec::new();
    let mut ctrl_gain = Vec::new();
    let mut ctrl_forget = Vec::new();
    let mut ctrl_out = Vec::new();
    let mut msg_rows = Vec::new();
    for _ in 0..4 {
        cat.push(mk(n(2 * ne))?);
        ctrl_gate.push(mk(n(2 * ne))?);
        ctrl_down.push(mk(n(64))?);
        ctrl_gain.push(mk(n(ne))?);
        ctrl_forget.push(mk(n(ne))?);
        ctrl_out.push(mk(n(ne))?);
        msg_rows.push(mk(n(ne))?);
    }
    let attn_in = mk(n(ne))?;
    let k_in = mk(n(ne))?;
    let v_in = mk(n(ne))?;
    let prev = mk(n(ne))?;
    let states = mk(n(8 * ne))?;
    let mix3 = mk(n(3 * ne))?;
    let qin = mk(n(ne))?;
    let kin = mk(n(ne))?;
    let vin = mk(n(ne))?;
    let q = mk(n(nq))?;
    let k = mk(n(nkv))?;
    let v = mk(n(nkv))?;
    let r = mk(n(384))?;
    let sink = mk(n(cfg.n_head))?;
    let bias = mk(n(cfg.n_head))?;
    let qc = mk(n(nq))?;
    let kconv = mk(n(nkv))?;
    let vconv = mk(n(nkv))?;
    let dynk = mk(n(cfg.n_head_kv * 4))?;
    let dynv = mk(n(cfg.n_head_kv * 4))?;
    let kc = mk(n(nkv))?;
    let vr = mk(n(nkv))?;
    let rc = mk(n(384))?;
    let kcache = mk(640)?;
    let vcache = mk(640)?;
    let n_chunks_max = if cfg.ctx > 1 { (cfg.ctx + 127) / 128 } else { 1 };
    let attn_part = mk((cfg.n_head * n_chunks_max * 4 * 130 * 4) as u64)?;
    let bias_tab = mk(((cfg.n_head * (cfg.rel_extent + 1)) * 4) as u64)?;
    let attn = mk(n(nq))?;
    let gate = mk(n(nq))?;
    let gated = mk(n(nq))?;
    let o = mk(n(ne))?;
    let out = mk(n(ne))?;
    let ffn_in = mk(n(ne))?;
    let fin = mk(n(ne))?;
    let fnn = mk(n(ne))?;
    let logits = mk(n(cfg.n_expert))?;
    let ids = mk((cfg.n_used * 4) as u64)?;
    let eff_w = mk(n(cfg.n_used))?;
    let gu_w_sel = mk(n(cfg.n_used))?;
    let gu_y = mk(n(cfg.n_used * 2 * cfg.n_ff))?;
    let actv = mk(n(cfg.n_used * cfg.n_ff))?;
    let down_y = mk(n(cfg.n_used * ne))?;
    let moe = mk(n(ne))?;
    let moe2 = mk(n(ne))?;
    let layer = mk(n(ne))?;
    let ones = mk(n(nkv))?;
    gpu.upload(&ones, &f32_bytes(&vec![1.0f32; nkv]))?;
    let msg_states = mk(n(2 * ne))?;
    let msg = mk(n(4 * ne))?;

    let p_q4k = gpu.pipe(Q4_BUILD_SPV, 2, 4)?;
    let p_q4v = gpu.pipe(Q4_BUILD_SPV, 2, 4)?;
    gpu.bind(&p_q4k, &[&kc, &kcache]);
    gpu.bind(&p_q4v, &[&vr, &vcache]);
    let p_attn = gpu.pipe(ATTN_T0_SPV, 5, 16)?;
    gpu.bind(&p_attn, &[&qc, &kcache, &vcache, &bias, &attn]);
    let p_sigmul = gpu.pipe(SIGMOID_MUL_SPV, 3, 4)?;
    gpu.bind(&p_sigmul, &[&attn, &gate, &gated]);
    let p_kclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    gpu.bind(&p_kclip, &[&kconv, &ones, &kc]);
    let p_vrms = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    gpu.bind(&p_vrms, &[&vconv, &ones, &vr]);
    let p_situ = gpu.pipe(SITU_SPV, 3, 20)?;
    gpu.bind(&p_situ, &[&gu_y, &actv, &gu_w_sel]);
    let p_wsum = gpu.pipe(WEIGHTED_SUM_SPV, 3, 8)?;
    gpu.bind(&p_wsum, &[&eff_w, &down_y, &moe]);
    let p_add = gpu.pipe(ADD_SPV, 3, 4)?;
    gpu.bind(&p_add, &[&ffn_in, &moe2, &layer]);
    let p_ffnadd = gpu.pipe(ADD_SPV, 3, 4)?;
    gpu.bind(&p_ffnadd, &[&prev, &out, &ffn_in]);
    let p_comb = gpu.pipe(ATTN_FAST_COMBINE_SPV, 3, 12)?;
    gpu.bind(&p_comb, &[&attn_part, &sink, &attn]);

    Ok(Act {
        attn_in, k_in, v_in, prev, states, mix3, qin, kin, vin,
        q, k, v, r, sink, bias, qc, kconv, vconv, dynk, dynv, kc, vr, rc,
        kcache, vcache, attn_part, bias_tab, attn, gate, gated, o, out, ffn_in, fin, fnn,
        logits, ids, eff_w, gu_w_sel, gu_y, actv, down_y, moe, moe2, layer, ones,
        cat, ctrl_gate, ctrl_down, ctrl_gain, ctrl_forget, ctrl_out,
        msg_states, msg, msg_rows,
        p_q4k, p_q4v, p_attn, p_sigmul, p_kclip, p_vrms, p_situ, p_wsum, p_add, p_ffnadd, p_comb,
    })
}

fn build_layer_w(gpu: &Gpu, gguf: &Gguf, cfg: &Cfg, act: &Act, layer: usize, host_weights: bool) -> Result<LayerW> {
    let tn = |s: &str| format!("blk.{layer}.{s}");
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, host_weights);
    let nwords = |k: usize| (k * 4) as u64;
    let is_swa = cfg.swa[layer];
    let nq = if is_swa { 1 } else { 3 };
    let ne = cfg.n_embd;
    let nkv = cfg.n_head_kv * cfg.hd;
    let nqrow = cfg.n_head * cfg.hd;

    let t_q = gguf.tensor_required(&tn("attn_q.weight"))?;
    let t_k = gguf.tensor_required(&tn("attn_k.weight"))?;
    let t_v = gguf.tensor_required(&tn("attn_v.weight"))?;
    let t_o = gguf.tensor_required(&tn("attn_output.weight"))?;
    let t_gate = gguf.tensor_required(&tn("attn_gate.weight"))?;
    let t_rel = gguf.tensor_required(&tn("attn_rel.weight"))?;
    let t_sink = gguf.tensor_required(&tn("attn_sink_proj.weight"))?;
    let q_kind = t_q.ggml_type;
    let k_kind = t_k.ggml_type;
    let v_kind = t_v.ggml_type;
    let o_kind = t_o.ggml_type;
    let gate_kind = t_gate.ggml_type;
    let rel_kind = t_rel.ggml_type;
    if t_sink.ggml_type != 30 { bail!("sink not BF16 (got type {})", t_sink.ggml_type); }
    // The repack chains below silently treat an unknown dense type as Q8_0.
    // Reject anything the chains do not actually implement instead of reading
    // a different block layout as if it were Q8_0.
    if !matches!(q_kind, 18 | 14 | 13 | 12 | 8) {
        bail!("unsupported attn_q type {q_kind}");
    }
    for (name, kind) in [
        ("attn_k", k_kind), ("attn_v", v_kind), ("attn_output", o_kind),
        ("attn_gate", gate_kind), ("attn_rel", rel_kind),
    ] {
        if !matches!(kind, 14 | 13 | 12 | 8) {
            bail!("unsupported {name} type {kind}");
        }
    }
    let q_raw = gguf.read_tensor(t_q)?;
    let k_raw = gguf.read_tensor(t_k)?;
    let v_raw = gguf.read_tensor(t_v)?;
    let o_raw = gguf.read_tensor(t_o)?;
    let gate_raw = gguf.read_tensor(t_gate)?;
    let rel_raw = gguf.read_tensor(t_rel)?;
    let sink_raw = gguf.read_tensor(t_sink)?;
    let q_words: Vec<u32> = if q_kind == 18 { repack_iq3(&q_raw) } else if q_kind == 14 { to_words(repack_q6k(&q_raw)) } else if q_kind == 13 || q_kind == 12 { q_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&q_raw)) };
    let k_words: Vec<u32> = if k_kind == 14 { to_words(repack_q6k(&k_raw)) } else if k_kind == 13 || k_kind == 12 { k_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&k_raw)) };
    let v_words: Vec<u32> = if v_kind == 14 { to_words(repack_q6k(&v_raw)) } else if v_kind == 13 || v_kind == 12 { v_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&v_raw)) };
    let gate_words: Vec<u32> = if gate_kind == 14 { to_words(repack_q6k(&gate_raw)) } else if gate_kind == 13 || gate_kind == 12 { gate_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&gate_raw)) };
    let rel_words: Vec<u32> = if rel_kind == 14 { to_words(repack_q6k(&rel_raw)) } else if rel_kind == 13 || rel_kind == 12 { rel_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&rel_raw)) };
    let o_words: Vec<u32> = if o_kind == 14 { to_words(repack_q6k(&o_raw)) } else if o_kind == 13 || o_kind == 12 { o_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&o_raw)) };
    let q_w = mk((q_words.len() * 4) as u64)?;
    let k_w = mk((k_words.len() * 4) as u64)?;
    let v_w = mk((v_words.len() * 4) as u64)?;
    let gate_w = mk((gate_words.len() * 4) as u64)?;
    let rel_w = mk((rel_words.len() * 4) as u64)?;
    let o_w = mk((o_words.len() * 4) as u64)?;
    let sink_w = mk(sink_raw.len() as u64)?;
    gpu.upload(&q_w, bytemuck::cast_slice(&q_words))?;
    gpu.upload(&k_w, bytemuck::cast_slice(&k_words))?;
    gpu.upload(&v_w, bytemuck::cast_slice(&v_words))?;
    gpu.upload(&gate_w, bytemuck::cast_slice(&gate_words))?;
    gpu.upload(&rel_w, bytemuck::cast_slice(&rel_words))?;
    gpu.upload(&o_w, bytemuck::cast_slice(&o_words))?;
    gpu.upload(&sink_w, &sink_raw)?;

    let norm_q_v = if is_swa { read_f32(gguf, &tn("attn_norm.weight"))? } else { read_f32(gguf, &tn("attn_q_inp_norm.weight"))? };
    let norm_k_v = if is_swa { norm_q_v.clone() } else { read_f32(gguf, &tn("attn_k_inp_norm.weight"))? };
    let norm_v_v = if is_swa { norm_q_v.clone() } else { read_f32(gguf, &tn("attn_v_inp_norm.weight"))? };
    let q_clip_v = read_f32(gguf, &tn("attn_q_clip.weight"))?;
    let rel_clip_v = read_f32(gguf, &tn("attn_rel_clip.weight"))?;
    let k_conv_v = read_f32(gguf, &tn("attn_k_conv.weight"))?;
    let v_conv_v = read_f32(gguf, &tn("attn_v_conv.weight"))?;
    let post_conv_v = read_f32(gguf, &tn("attn_post_conv.weight"))?;
    let rel_bias_v = read_f32(gguf, &tn("attn_rel_bias.weight"))?;
    let ffn_norm_v = read_f32(gguf, &tn("ffn_norm.weight"))?;
    let ffn_resq_v = read_f32(gguf, &tn("ffn_res_query.weight"))?;
    let ffn_post_v = read_f32(gguf, &tn("ffn_post_conv.weight"))?;
    let router_v = read_f32(gguf, &tn("ffn_gate_inp.weight"))?;
    let exp_bias_v = read_f32(gguf, &tn("exp_probs_b.bias"))?;
    let gu_scale_all_v = if gguf.tensor(&tn("ffn_gate_up_exps.scale")).is_some() { read_f32(gguf, &tn("ffn_gate_up_exps.scale"))? } else { vec![1.0f32; cfg.n_expert] };
    let down_scale_all_v = if gguf.tensor(&tn("ffn_down_exps.scale")).is_some() { read_f32(gguf, &tn("ffn_down_exps.scale"))? } else { vec![1.0f32; cfg.n_expert] };
    let norm_q = mk(nwords(ne))?; let norm_k = mk(nwords(ne))?; let norm_v = mk(nwords(ne))?;
    let q_clip = mk(nwords(q_clip_v.len()))?; let rel_clip = mk(nwords(rel_clip_v.len()))?;
    let k_conv = mk(nwords(k_conv_v.len()))?; let v_conv = mk(nwords(v_conv_v.len()))?;
    let post_conv = mk(nwords(post_conv_v.len()))?; let rel_bias = mk(nwords(rel_bias_v.len()))?;
    let ffn_norm = mk(nwords(ne))?; let ffn_resq = mk(nwords(ne))?; let ffn_post = mk(nwords(ffn_post_v.len()))?;
    let router = mk(nwords(cfg.n_expert * ne))?;
    let exp_bias = mk(nwords(cfg.n_expert))?;
    let gu_scale_all = mk(nwords(cfg.n_expert))?;
    let down_scale_all = mk(nwords(cfg.n_expert))?;
    gpu.upload(&norm_q, &f32_bytes(&norm_q_v))?;
    gpu.upload(&norm_k, &f32_bytes(&norm_k_v))?;
    gpu.upload(&norm_v, &f32_bytes(&norm_v_v))?;
    gpu.upload(&q_clip, &f32_bytes(&q_clip_v))?;
    gpu.upload(&rel_clip, &f32_bytes(&rel_clip_v))?;
    gpu.upload(&k_conv, &f32_bytes(&k_conv_v))?;
    gpu.upload(&v_conv, &f32_bytes(&v_conv_v))?;
    gpu.upload(&post_conv, &f32_bytes(&post_conv_v))?;
    gpu.upload(&rel_bias, &f32_bytes(&rel_bias_v))?;
    gpu.upload(&ffn_norm, &f32_bytes(&ffn_norm_v))?;
    gpu.upload(&ffn_resq, &f32_bytes(&ffn_resq_v))?;
    gpu.upload(&ffn_post, &f32_bytes(&ffn_post_v))?;
    gpu.upload(&router, &f32_bytes(&router_v))?;
    gpu.upload(&exp_bias, &f32_bytes(&exp_bias_v))?;
    gpu.upload(&gu_scale_all, &f32_bytes(&gu_scale_all_v))?;
    gpu.upload(&down_scale_all, &f32_bytes(&down_scale_all_v))?;

    let (k_dyn_w, v_dyn_w) = if is_swa { (None, None) } else {
        let t_kd = gguf.tensor_required(&tn("attn_k_conv_proj.weight"))?;
        let t_vd = gguf.tensor_required(&tn("attn_v_conv_proj.weight"))?;
        if t_kd.ggml_type != 30 || t_vd.ggml_type != 30 {
            bail!("attn_k/v_conv_proj must be BF16, got {}/{}; the kernels read them as BF16 rows",
                t_kd.ggml_type, t_vd.ggml_type);
        }
        (Some(gguf.read_tensor(t_kd)?), Some(gguf.read_tensor(t_vd)?))
    };
    let k_dyn_buf = mk(k_dyn_w.as_ref().map(|r| r.len() as u64).unwrap_or(64))?;
    let v_dyn_buf = mk(v_dyn_w.as_ref().map(|r| r.len() as u64).unwrap_or(64))?;
    if let Some(r) = &k_dyn_w { gpu.upload(&k_dyn_buf, r)?; }
    if let Some(r) = &v_dyn_w { gpu.upload(&v_dyn_buf, r)?; }

    let attn_resq_v = if layer > 0 { Some(read_f32(gguf, &tn("attn_res_query.weight"))?) } else { None };
    let attn_resq = if let Some(v) = &attn_resq_v { let b = mk(nwords(v.len()))?; gpu.upload(&b, &f32_bytes(v))?; Some(b) } else { None };

    let t_gu = gguf.tensor_required(&tn("ffn_gate_up_exps.weight"))?;
    let t_down = gguf.tensor_required(&tn("ffn_down_exps.weight"))?;
    let gu_kind = t_gu.ggml_type;
    let down_kind = t_down.ggml_type;
    // `gu_words`/`down_words` below have type-specific fallbacks (IQ2_S,
    // NVFP4). An unknown type would be silently decoded with the wrong block
    // layout, so reject it here.
    if !matches!(gu_kind, 19 | 16 | 17 | 22) {
        bail!("unsupported ffn_gate_up_exps type {gu_kind}");
    }
    if !matches!(down_kind, 42 | 40) {
        bail!("unsupported ffn_down_exps type {down_kind}");
    }
    let gu_raw = gguf.read_tensor(t_gu)?;
    let down_raw = gguf.read_tensor(t_down)?;
    let gu_words: Vec<u32> = match gu_kind { 19 => to_words(repack_iq1s(&gu_raw)), 16 => repack_iq2(&gu_raw, 66, 17), 17 => repack_iq2(&gu_raw, 74, 19), _ => repack_iq2(&gu_raw, 82, 21) };
    let down_words: Vec<u32> = match down_kind { 42 => to_words(repack_q2_0(&down_raw)), _ => down_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
    let gu_w = mk((gu_words.len() * 4) as u64)?;
    let down_w = mk((down_words.len() * 4) as u64)?;
    gpu.upload(&gu_w, bytemuck::cast_slice(&gu_words))?;
    gpu.upload(&down_w, bytemuck::cast_slice(&down_words))?;

    let (msg_query, ctrl_wd, ctrl_wg, ctrl_wf) = if (6..=17).contains(&layer) {
        let mq = read_f32(gguf, &tn("loop_msg_query.weight"))?;
        let mut wd = Vec::new(); let mut wg = Vec::new(); let mut wf = Vec::new();
        for c in ["q", "k", "v", "ffn"] {
            wd.push(read_f32(gguf, &tn(&format!("loop_{c}_ctrl_down.weight")))?);
            wg.push(read_f32(gguf, &tn(&format!("loop_{c}_ctrl_gain.weight")))?);
            wf.push(read_f32(gguf, &tn(&format!("loop_{c}_ctrl_forget.weight")))?);
        }
        let mq_b = mk(nwords(mq.len()))?; gpu.upload(&mq_b, &f32_bytes(&mq))?;
        let mut wd_b = Vec::new(); let mut wg_b = Vec::new(); let mut wf_b = Vec::new();
        for j in 0..4 {
            let a = mk(nwords(wd[j].len()))?; gpu.upload(&a, &f32_bytes(&wd[j]))?; wd_b.push(a);
            let b = mk(nwords(wg[j].len()))?; gpu.upload(&b, &f32_bytes(&wg[j]))?; wg_b.push(b);
            let c = mk(nwords(wf[j].len()))?; gpu.upload(&c, &f32_bytes(&wf[j]))?; wf_b.push(c);
        }
        (Some(mq_b), wd_b, wg_b, wf_b)
    } else { (None, Vec::new(), Vec::new(), Vec::new()) };

    let p_q = if q_kind == 18 {
        let grid = mk(1024)?; let signs = mk(128)?;
        gpu.upload(&grid, bytemuck::cast_slice(&iq3_table::IQ3XXS_GRID))?;
        gpu.upload(&signs, &iq2_tables::KSIGNS_IQ2XS)?;
        let p = gpu.pipe(IQ3XXS_GEMV_SPV, 5, 8)?;
        gpu.bind(&p, &[&q_w, &grid, &signs, &act.qin, &act.q]);
        p
    } else {
        let spv = if q_kind == 14 { Q6K_FAST_SPV } else if q_kind == 13 { Q5K_FAST_SPV } else if q_kind == 12 { Q4K_FAST_SPV } else { Q8_WARPS_SPV };
        let p = gpu.pipe(spv, 3, 8)?;
        gpu.bind(&p, &[&q_w, &act.qin, &act.q]);
        p
    };
    let p_k = { let spv = if k_kind == 14 { Q6K_FAST_SPV } else if k_kind == 13 { Q5K_FAST_SPV } else if k_kind == 12 { Q4K_FAST_SPV } else { Q8_WARPS_SPV }; let p = gpu.pipe(spv, 3, 8)?; gpu.bind(&p, &[&k_w, &act.kin, &act.k]); p };
    let p_v = { let spv = if v_kind == 14 { Q6K_FAST_SPV } else if v_kind == 13 { Q5K_FAST_SPV } else if v_kind == 12 { Q4K_FAST_SPV } else { Q8_WARPS_SPV }; let p = gpu.pipe(spv, 3, 8)?; gpu.bind(&p, &[&v_w, &act.vin, &act.v]); p };
    let p_r = { let spv = if rel_kind == 14 { Q6K_FAST_SPV } else if rel_kind == 13 { Q5K_FAST_SPV } else if rel_kind == 12 { Q4K_FAST_SPV } else { Q8_WARPS_SPV }; let p = gpu.pipe(spv, 3, 8)?; gpu.bind(&p, &[&rel_w, &act.qin, &act.r]); p };
    let p_o = { let spv = if o_kind == 14 { Q6K_FAST21_GATED_SPV } else if o_kind == 13 { Q5K_FAST21_GATED_SPV } else if o_kind == 12 { Q4K_FAST21_GATED_SPV } else { Q8_WARPS_GATED_SPV }; let p = gpu.pipe(spv, 6, 16)?; gpu.bind(&p, &[&o_w, &act.attn, &act.ffn_in, &act.gate, &act.prev, &post_conv]); p };
    let p_gate = { let spv = if gate_kind == 14 { Q6K_FAST_SPV } else if gate_kind == 13 { Q5K_FAST_SPV } else if gate_kind == 12 { Q4K_FAST_SPV } else { Q8_WARPS_SPV }; let p = gpu.pipe(spv, 3, 8)?; gpu.bind(&p, &[&gate_w, &act.qin, &act.gate]); p };
    let p_bf16 = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    gpu.bind(&p_bf16, &[&sink_w, &act.qin, &act.sink]);
    let p_norm_q0 = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    gpu.bind(&p_norm_q0, &[&act.attn_in, &norm_q, &act.qin]);
    let p_norm_k0 = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    gpu.bind(&p_norm_k0, &[if is_swa { &act.attn_in } else { &act.k_in }, &norm_k, &act.kin]);
    let p_norm_v0 = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    gpu.bind(&p_norm_v0, &[if is_swa { &act.attn_in } else { &act.v_in }, &norm_v, &act.vin]);
    let p_norm_qc = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    gpu.bind(&p_norm_qc, &[&act.ctrl_out[0], &norm_q, &act.qin]);
    let p_norm_kc = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    gpu.bind(&p_norm_kc, &[&act.ctrl_out[1], &norm_k, &act.kin]);
    let p_norm_vc = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    gpu.bind(&p_norm_vc, &[&act.ctrl_out[2], &norm_v, &act.vin]);
    let p_qclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    gpu.bind(&p_qclip, &[&act.q, &q_clip, &act.qc]);
    let p_rclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    gpu.bind(&p_rclip, &[&act.r, &rel_clip, &act.rc]);
    let p_kconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    gpu.bind(&p_kconv, &[&act.k, &k_conv, &act.kconv]);
    let p_vconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    gpu.bind(&p_vconv, &[&act.v, &v_conv, &act.vconv]);
    let p_dynk = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    gpu.bind(&p_dynk, &[&k_dyn_buf, &act.kin, &act.dynk]);
    let p_dynv = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    gpu.bind(&p_dynv, &[&v_dyn_buf, &act.vin, &act.dynv]);
    let p_kconvg = gpu.pipe(CONV_T0_DYN_SPV, 4, 12)?;
    gpu.bind(&p_kconvg, &[&act.k, &k_conv, &act.dynk, &act.kconv]);
    let p_vconvg = gpu.pipe(CONV_T0_DYN_SPV, 4, 12)?;
    gpu.bind(&p_vconvg, &[&act.v, &v_conv, &act.dynv, &act.vconv]);
    let p_postconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    gpu.bind(&p_postconv, &[&act.o, &post_conv, &act.out]);
    let p_relbias = gpu.pipe(REL_BIAS_SPV, 4, 8)?;
    gpu.bind(&p_relbias, &[&rel_bias, &act.rc, &act.sink, &act.bias]);
    let p_attn_mix = if let Some(rq) = &attn_resq { let p = gpu.pipe(DEPTH_MIX3_SPV, 5, 20)?; gpu.bind(&p, &[&act.states, rq, &act.attn_in, &act.k_in, &act.v_in]); Some(p) } else { None };
    let p_ffnmix = gpu.pipe(GENERAL_MIX_SPV, 3, 20)?;
    gpu.bind(&p_ffnmix, &[&act.states, &ffn_resq, &act.fin]);
    let p_ffnnorm0 = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    gpu.bind(&p_ffnnorm0, &[&act.fin, &ffn_norm, &act.fnn]);
    let p_router = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
    gpu.bind(&p_router, &[&router, &act.fnn, &act.logits]);
    let p_route = gpu.pipe(ROUTER_PAR_SPV, 7, 12)?;
    gpu.bind(&p_route, &[&act.logits, &exp_bias, &gu_scale_all, &down_scale_all, &act.ids, &act.eff_w, &act.gu_w_sel]);
    let (p_gu, p_down, gu_grid_b, gu_signs_b) = match gu_kind {
        19 => {
            let g = mk((IQ1S_GRID.len() * 8) as u64)?;
            gpu.upload(&g, bytemuck::cast_slice(&IQ1S_GRID))?;
            let p = gpu.pipe(IQ1S_DYN_FAST_SPV, 5, 16)?;
            gpu.bind(&p, &[&gu_w, &g, &act.fnn, &act.gu_y, &act.ids]);
            let d = match down_kind {
                42 => { let q = gpu.pipe(Q2_0_DYN_ILP4_SPV, 4, 16)?; gpu.bind(&q, &[&down_w, &act.actv, &act.down_y, &act.ids]); q }
                _ => bail!("unsupported down kind {down_kind}"),
            };
            (p, d, g, None)
        }
        16 => {
            let g = mk((256 * 8) as u64)?; let sg = mk(128)?;
            gpu.upload(&g, bytemuck::cast_slice(&iq2_tables::IQ2XXS_GRID))?;
            gpu.upload(&sg, &iq2_tables::KSIGNS_IQ2XS)?;
            let p = gpu.pipe(IQ2XXS_DYN_FAST_SPV, 6, 16)?;
            gpu.bind(&p, &[&gu_w, &g, &sg, &act.fnn, &act.gu_y, &act.ids]);
            let d = match down_kind {
                42 => { let q = gpu.pipe(Q2_0_DYN_ILP4_SPV, 4, 16)?; gpu.bind(&q, &[&down_w, &act.actv, &act.down_y, &act.ids]); q }
                _ => { let q = gpu.pipe(NVFP4_DYN_FAST2_SPV, 4, 16)?; gpu.bind(&q, &[&down_w, &act.actv, &act.down_y, &act.ids]); q }
            };
            (p, d, g, Some(sg))
        }
        17 => {
            let g = mk((512 * 8) as u64)?; let sg = mk(128)?;
            gpu.upload(&g, bytemuck::cast_slice(&iq2_tables::IQ2XS_GRID))?;
            gpu.upload(&sg, &iq2_tables::KSIGNS_IQ2XS)?;
            let p = gpu.pipe(IQ2XS_DYN_FAST_SPV, 6, 16)?;
            gpu.bind(&p, &[&gu_w, &g, &sg, &act.fnn, &act.gu_y, &act.ids]);
            let d = match down_kind {
                42 => { let q = gpu.pipe(Q2_0_DYN_ILP4_SPV, 4, 16)?; gpu.bind(&q, &[&down_w, &act.actv, &act.down_y, &act.ids]); q }
                _ => { let q = gpu.pipe(NVFP4_DYN_FAST2_SPV, 4, 16)?; gpu.bind(&q, &[&down_w, &act.actv, &act.down_y, &act.ids]); q }
            };
            (p, d, g, Some(sg))
        }
        _ => {
            let g = mk((1024 * 8) as u64)?; let sg = mk(128)?;
            gpu.upload(&g, bytemuck::cast_slice(&iq2_tables::IQ2S_GRID))?;
            gpu.upload(&sg, &iq2_tables::KSIGNS_IQ2XS)?;
            let p = gpu.pipe(IQ2S_DYN_FAST_SPV, 6, 16)?;
            gpu.bind(&p, &[&gu_w, &g, &sg, &act.fnn, &act.gu_y, &act.ids]);
            let d = match down_kind {
                42 => { let q = gpu.pipe(Q2_0_DYN_ILP4_SPV, 4, 16)?; gpu.bind(&q, &[&down_w, &act.actv, &act.down_y, &act.ids]); q }
                _ => { let q = gpu.pipe(NVFP4_DYN_FAST2_SPV, 4, 16)?; gpu.bind(&q, &[&down_w, &act.actv, &act.down_y, &act.ids]); q }
            };
            (p, d, g, Some(sg))
        }
    };
    let p_ffnpost = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    gpu.bind(&p_ffnpost, &[&act.moe, &ffn_post, &act.moe2]);
    let p_wsum = gpu.pipe(WEIGHTED_SUM_POST_SPV, 5, 12)?;
    gpu.bind(&p_wsum, &[&act.eff_w, &act.down_y, &act.layer, &act.ffn_in, &ffn_post]);
    // Full-context decode attention (timing graph): per-layer q4 KV caches and a
    // precomputed bias table. The caches are zero-filled; this path measures the
    // real 4K attention cost, it is not a quality-validated token.
    let (kcache_full, p_attn_b, p_bt) = if cfg.ctx > 1 {
        let max_keys = if is_swa { 1024 } else { cfg.ctx };
        let cache_bytes = (cfg.n_head_kv * max_keys * 4 * 5 * 4) as u64;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let kb = gpu.create_buffer(cache_bytes, usage, false)?;
        let vb = gpu.create_buffer(cache_bytes, usage, false)?;
        let zeros = vec![0u8; cache_bytes as usize];
        gpu.upload(&kb, &zeros)?;
        gpu.upload(&vb, &zeros)?;
        // attn_fast with the full relative-bias table (the precomputed bias-table
        // variant was measured slower: 0.671 vs 0.440 ms at 4096, so it is not used).
        let p = gpu.pipe(ATTN_FAST_SPV, 6, 52)?;
        gpu.bind(&p, &[&act.qc, &kb, &vb, &act.rc, &rel_bias, &act.attn_part]);
        (Some((kb, vb)), Some(p), None)
    } else { (None, None, None) };
    let p_ffnnorm_ctrl = if (6..=17).contains(&layer) {
        let p = gpu.pipe(RMSNORM_SPV, 3, 8)?;
        gpu.bind(&p, &[&act.ctrl_out[3], &ffn_norm, &act.fnn]);
        Some(p)
    } else { None };
    let p_msgmix = if let Some(mq) = &msg_query {
        let p = gpu.pipe(GENERAL_MIX_SPV, 3, 20)?;
        gpu.bind(&p, &[&act.msg_states, mq, &act.msg]);
        Some(p)
    } else { None };
    let p_ctrl = if (6..=17).contains(&layer) {
        let mut v = Vec::new();
        for j in 0..4 {
            let p_rms = gpu.pipe(RMS_ROWS_SPV, 2, 8)?;
            gpu.bind(&p_rms, &[&act.cat[j], &act.ctrl_gate[j]]);
            let p_down = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
            gpu.bind(&p_down, &[&ctrl_wd[j], &act.ctrl_gate[j], &act.ctrl_down[j]]);
            let p_gfa = gpu.pipe(CONTROL_GFA_SPV, 6, 8)?;
            let cur = if j == 3 { &act.fin } else if is_swa || j == 0 { &act.attn_in } else if j == 1 { &act.k_in } else { &act.v_in };
            gpu.bind(&p_gfa, &[&ctrl_wg[j], &ctrl_wf[j], &act.ctrl_down[j], cur, &act.msg_rows[j], &act.ctrl_out[j]]);
            v.push(CtrlPipes { p_rms, p_down, p_gfa });
        }
        Some(v)
    } else { None };

    Ok(LayerW {
        layer, is_swa, nq, q_kind, k_kind, v_kind, o_kind, gate_kind, rel_kind, gu_kind, down_kind,
        q_w, k_w, v_w, o_w, gate_w, rel_w, sink_w,
        norm_q, norm_k, norm_v, q_clip, rel_clip, k_conv, v_conv, k_dyn_w: k_dyn_buf, v_dyn_w: v_dyn_buf,
        post_conv, rel_bias, attn_resq, ffn_norm, ffn_resq, ffn_post, router,
        gu_w, down_w, gu_scale_all, down_scale_all, exp_bias,
        gu_grid: gu_grid_b, gu_signs: gu_signs_b,
        msg_query, ctrl_wd, ctrl_wg, ctrl_wf,
        p_q, p_k, p_v, p_r, p_o, p_gate, p_bf16,
        p_norm_q0, p_norm_k0, p_norm_v0, p_norm_qc, p_norm_kc, p_norm_vc,
        p_qclip, p_kconv, p_vconv, p_rclip,
        p_dynk, p_dynv, p_kconvg, p_vconvg, p_postconv, p_relbias,
        p_attn_mix, p_ffnmix, p_ffnnorm0, p_ffnnorm_ctrl, p_router, p_route, p_gu, p_down,
        p_ffnpost, p_wsum, p_msgmix, p_ctrl,
        p_attn_b, p_bt, kcache_full,
    })

}

fn build_head(gpu: &Gpu, gguf: &Gguf, cfg: &Cfg, act: &Act) -> Result<HeadW> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let nwords = |k: usize| (k * 4) as u64;
    let t = gguf.tensor_required("output.weight")?;
    if t.ggml_type != 23 { bail!("output type {}", t.ggml_type); }
    let raw = gguf.read_tensor(t)?;
    let w: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let head_w = mk((w.len() * 4) as u64)?;
    gpu.upload(&head_w, bytemuck::cast_slice(&w))?;
    let norm_v = read_f32(gguf, "output_norm.weight")?;
    let resq_v = read_f32(gguf, "output_res_query.weight")?;
    let norm = mk(nwords(cfg.n_embd))?;
    let resq = mk(nwords(cfg.n_embd))?;
    gpu.upload(&norm, &f32_bytes(&norm_v))?;
    gpu.upload(&resq, &f32_bytes(&resq_v))?;
    let outmix = mk(nwords(cfg.n_embd))?;
    let finaln = mk(nwords(cfg.n_embd))?;
    let logits = mk(nwords(cfg.n_vocab))?;
    let capped = mk(nwords(cfg.n_vocab))?;
    let idx = mk(4)?;
    let p_mix = gpu.pipe(GENERAL_MIX_SPV, 3, 20)?;
    gpu.bind(&p_mix, &[&act.states, &resq, &outmix]);
    let p_norm = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    gpu.bind(&p_norm, &[&outmix, &norm, &finaln]);
    let p_head = gpu.pipe(IQ4XS_WARP_SPV, 3, 8)?;
    gpu.bind(&p_head, &[&head_w, &finaln, &logits]);
    let p_soft = gpu.pipe(SOFTCAP_SPV, 2, 8)?;
    gpu.bind(&p_soft, &[&logits, &capped]);
    let p_arg = gpu.pipe(ARGMAX_SPV, 2, 4)?;
    gpu.bind(&p_arg, &[&capped, &idx]);
    Ok(HeadW { head_w, outmix, finaln, logits, capped, idx, p_mix, p_norm, p_head, p_soft, p_arg })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SoftPush { n: u32, cap: f32 }

fn gemv_grid(kind: u32, rows: u32) -> u32 {
    match kind { 8 => (rows + 7) / 8, 12 | 13 | 14 => (rows + 27) / 28, _ => rows }
}

fn gemv_grid_o(kind: u32, rows: u32) -> u32 {
    match kind { 8 => (rows + 7) / 8, 12 | 13 | 14 => (rows + 20) / 21, _ => rows }
}

struct Prof { enabled: bool, skip: u32 }

const SKIP_DENSE: u32 = 1;
const SKIP_ATTN: u32 = 2;
const SKIP_MOE: u32 = 4;
const SKIP_CTRL: u32 = 8;
const SKIP_HEAD: u32 = 16;

impl Prof {
    fn mark(&self, gpu: &Gpu, cmd: vk::CommandBuffer, idx: u32) {
        if self.enabled { gpu.ts_write(cmd, idx); }
    }
    fn skip(&self, bit: u32) -> bool { self.skip & bit != 0 }
}

struct Visit {
    layer: usize,
    pass: u8,
    prev: usize,
    extras: Vec<usize>,
    bank: Option<(usize, usize)>,
    block_out: Option<usize>,
    reset_prev: Option<usize>,
}

fn record_visit(gpu: &Gpu, cmd: vk::CommandBuffer, cfg: &Cfg, act: &Act, lw: &LayerW, v: &Visit, states: &[gpu::Buf], prof: &Prof, vindex: u32) {
    let ne = cfg.n_embd;
    let nbytes = (ne * 4) as u64;
    let nqrow = cfg.n_head * cfg.hd;
    let kv = cfg.n_head_kv * cfg.hd;
    let inv5 = 1.0 / 5.0f32.sqrt();
    let block_start = lw.layer % 6 == 0;
    let tb = vindex * 16;
    prof.mark(gpu, cmd, tb);
    if let Some(src) = v.reset_prev {
        gpu.cmd_copy(cmd, &states[src], 0, &states[8], 0, nbytes);
        gpu.barrier(cmd);
    }
    gpu.cmd_copy(cmd, &states[v.prev], 0, &act.prev, 0, nbytes);
    if lw.layer == 0 {
        gpu.cmd_copy(cmd, &states[0], 0, &act.attn_in, 0, nbytes);
        gpu.barrier(cmd);
    } else {
        let mut off = 0u64;
        gpu.cmd_copy(cmd, &states[0], 0, &act.states, off, nbytes);
        off += nbytes;
        for e in &v.extras {
            gpu.cmd_copy(cmd, &states[*e], 0, &act.states, off, nbytes);
            off += nbytes;
        }
        gpu.cmd_copy(cmd, &states[v.prev], 0, &act.states, off, nbytes);
        let n_states = 1 + v.extras.len() + 1;
        gpu.barrier(cmd);
        gpu.dispatch(cmd, lw.p_attn_mix.as_ref().unwrap(),
            bytemuck::bytes_of(&GeneralMixPush { n: ne as u32, n_states: n_states as u32, n_queries: lw.nq as u32, eps: 1e-6, scale: 1.0 / (ne as f32).sqrt() }),
            (lw.nq as u32, 1, 1));
        gpu.barrier(cmd);
    }

    if v.pass > 0 && !prof.skip(SKIP_CTRL) {
        let (bo, ba) = v.bank.unwrap();
        gpu.cmd_copy(cmd, &states[bo], 0, &act.msg_states, 0, nbytes);
        gpu.cmd_copy(cmd, &states[ba], 0, &act.msg_states, nbytes, nbytes);
        gpu.barrier(cmd);
        gpu.dispatch(cmd, lw.p_msgmix.as_ref().unwrap(),
            bytemuck::bytes_of(&GeneralMixPush { n: ne as u32, n_states: 2, n_queries: 4, eps: 1e-6, scale: 1.0 / (ne as f32).sqrt() }),
            (4, 1, 1));
        gpu.barrier(cmd);
        let ctrl = lw.p_ctrl.as_ref().unwrap();
        // msg_rows and the cat second halves both come from act.msg, and the cat
        // first halves are the stable attention inputs: one copy group, one barrier.
        for j in 0..4 {
            gpu.cmd_copy(cmd, &act.msg, (j * ne * 4) as u64, &act.msg_rows[j], 0, nbytes);
        }
        for j in 0..3 {
            let cur = if lw.is_swa || j == 0 { &act.attn_in } else if j == 1 { &act.k_in } else { &act.v_in };
            gpu.cmd_copy(cmd, cur, 0, &act.cat[j], 0, nbytes);
            gpu.cmd_copy(cmd, &act.msg, (j * ne * 4) as u64, &act.cat[j], nbytes, nbytes);
        }
        gpu.barrier(cmd);
        // The three attention-input control chains are independent. Interleave the
        // stages instead of running each chain to completion: 4 barriers, not 12.
        for j in 0..3 {
            gpu.dispatch(cmd, &ctrl[j].p_rms, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: 1e-6 }), (2, 1, 1));
        }
        gpu.barrier(cmd);
        for j in 0..3 {
            gpu.dispatch(cmd, &ctrl[j].p_down, bytemuck::bytes_of(&GemvPush { n_rows: 64, n_blocks: (2 * ne) as u32 }), (64, 1, 1));
        }
        gpu.barrier(cmd);
        for j in 0..3 {
            gpu.dispatch(cmd, &ctrl[j].p_gfa, bytemuck::bytes_of(&GemvPush { n_rows: ne as u32, n_blocks: 64 }), (ne as u32, 1, 1));
        }
        gpu.barrier(cmd);
    }

    let (pq, pk, pv) = if v.pass > 0 { (&lw.p_norm_qc, &lw.p_norm_kc, &lw.p_norm_vc) } else { (&lw.p_norm_q0, &lw.p_norm_k0, &lw.p_norm_v0) };
    if !prof.skip(SKIP_DENSE) {
        // The three input norms are independent: one barrier, not three.
        gpu.dispatch(cmd, pq, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: cfg.eps }), (1, 1, 1));
        gpu.dispatch(cmd, pk, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: cfg.eps }), (1, 1, 1));
        gpu.dispatch(cmd, pv, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: cfg.eps }), (1, 1, 1));
        gpu.barrier(cmd);
    }
    prof.mark(gpu, cmd, tb + 1);

    if !prof.skip(SKIP_DENSE) {
        // Q/K/V/R/sink read only normed inputs: one barrier after all five.
        gpu.dispatch(cmd, &lw.p_q, bytemuck::bytes_of(&GemvPush { n_rows: nqrow as u32, n_blocks: if lw.q_kind == 8 { 72 } else { 9 } }), (gemv_grid(lw.q_kind, nqrow as u32), 1, 1));
        gpu.dispatch(cmd, &lw.p_k, bytemuck::bytes_of(&GemvPush { n_rows: kv as u32, n_blocks: if lw.k_kind == 8 { 72 } else { 9 } }), (gemv_grid(lw.k_kind, kv as u32), 1, 1));
        gpu.dispatch(cmd, &lw.p_v, bytemuck::bytes_of(&GemvPush { n_rows: kv as u32, n_blocks: if lw.v_kind == 8 { 72 } else { 9 } }), (gemv_grid(lw.v_kind, kv as u32), 1, 1));
        gpu.dispatch(cmd, &lw.p_r, bytemuck::bytes_of(&GemvPush { n_rows: 384u32, n_blocks: if lw.rel_kind == 8 { 72 } else { 9 } }), (gemv_grid(lw.rel_kind, 384), 1, 1));
        gpu.dispatch(cmd, &lw.p_bf16, bytemuck::bytes_of(&GemvPush { n_rows: cfg.n_head as u32, n_blocks: ne as u32 }), (cfg.n_head as u32, 1, 1));
        gpu.barrier(cmd);
    }
    prof.mark(gpu, cmd, tb + 2);

    if !prof.skip(SKIP_ATTN) {
        // clip / conv / q4 build / rel bias: independent per tensor, three barriers total.
        gpu.dispatch(cmd, &lw.p_qclip, bytemuck::bytes_of(&HeadPush { n_heads: cfg.n_head as u32, hd: cfg.hd as u32, cap: cfg.cap_q, eps: cfg.eps, mode: 0 }), (cfg.n_head as u32, 1, 1));
        if lw.is_swa {
            gpu.dispatch(cmd, &lw.p_kconv, bytemuck::bytes_of(&ConvPush { n: kv as u32, inv_scale: inv5 }), ((kv as u32 + 63) / 64, 1, 1));
            gpu.dispatch(cmd, &lw.p_vconv, bytemuck::bytes_of(&ConvPush { n: kv as u32, inv_scale: inv5 }), ((kv as u32 + 63) / 64, 1, 1));
        } else {
            gpu.dispatch(cmd, &lw.p_dynk, bytemuck::bytes_of(&GemvPush { n_rows: (cfg.n_head_kv * 4) as u32, n_blocks: ne as u32 }), ((cfg.n_head_kv * 4) as u32, 1, 1));
            gpu.dispatch(cmd, &lw.p_dynv, bytemuck::bytes_of(&GemvPush { n_rows: (cfg.n_head_kv * 4) as u32, n_blocks: ne as u32 }), ((cfg.n_head_kv * 4) as u32, 1, 1));
        }
        gpu.dispatch(cmd, &lw.p_rclip, bytemuck::bytes_of(&HeadPush { n_heads: cfg.n_head as u32, hd: cfg.n_rel as u32, cap: cfg.cap_r, eps: cfg.eps, mode: 0 }), (cfg.n_head as u32, 1, 1));
        gpu.barrier(cmd);
        if !lw.is_swa {
            gpu.dispatch(cmd, &lw.p_kconvg, bytemuck::bytes_of(&ConvDynPush { n: kv as u32, n_heads: cfg.n_head_kv as u32, inv_scale: 1.0 / 3.0 }), ((kv as u32 + 63) / 64, 1, 1));
            gpu.dispatch(cmd, &lw.p_vconvg, bytemuck::bytes_of(&ConvDynPush { n: kv as u32, n_heads: cfg.n_head_kv as u32, inv_scale: 1.0 / 3.0 }), ((kv as u32 + 63) / 64, 1, 1));
            gpu.barrier(cmd);
        }
        gpu.dispatch(cmd, &act.p_kclip, bytemuck::bytes_of(&HeadPush { n_heads: cfg.n_head_kv as u32, hd: cfg.hd as u32, cap: cfg.cap_q, eps: cfg.eps, mode: 0 }), (cfg.n_head_kv as u32, 1, 1));
        gpu.dispatch(cmd, &act.p_vrms, bytemuck::bytes_of(&HeadPush { n_heads: cfg.n_head_kv as u32, hd: cfg.hd as u32, cap: 0.0, eps: cfg.eps, mode: 1 }), (cfg.n_head_kv as u32, 1, 1));
        gpu.barrier(cmd);
        if let Some(pb) = &lw.p_attn_b {
            let ext = cfg.rel_extent as u32;
            let (n_keys, max_keys, window, qpos) = if lw.is_swa {
                (1024usize, 1024usize, 1024u32, 1023u32)
            } else {
                (cfg.ctx, cfg.ctx, 0u32, (cfg.ctx - 1) as u32)
            };
            let chunk = if lw.is_swa { 128usize } else { 512usize };
            let n_chunks = (n_keys + chunk - 1) / chunk;
            gpu.dispatch(cmd, pb, bytemuck::bytes_of(&FastPush {
                n_keys: n_keys as u32, max_keys: max_keys as u32,
                n_heads: cfg.n_head as u32, n_kv_heads: cfg.n_head_kv as u32, hd: cfg.hd as u32,
                window, extent: ext, scale: 1.0 / (cfg.hd as f32).sqrt(), query_pos: qpos, tau: 1.0,
                chunk_start: 0, chunk_keys: chunk as u32, n_chunks: n_chunks as u32,
            }), ((cfg.n_head * n_chunks) as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &act.p_comb, bytemuck::bytes_of(&CombinePush {
                n_chunks: n_chunks as u32, n_heads: cfg.n_head as u32, hd: cfg.hd as u32,
            }), (cfg.n_head as u32, 1, 1));
            gpu.barrier(cmd);
        } else {
            gpu.dispatch(cmd, &act.p_q4k, bytemuck::bytes_of(&Q4Push { n_blocks: (kv / 32) as u32 }), (((kv / 32) as u32 + 63) / 64, 1, 1));
            gpu.dispatch(cmd, &act.p_q4v, bytemuck::bytes_of(&Q4Push { n_blocks: (kv / 32) as u32 }), (((kv / 32) as u32 + 63) / 64, 1, 1));
            gpu.dispatch(cmd, &lw.p_relbias, bytemuck::bytes_of(&BiasPush { n_rel: cfg.n_rel as u32, n_heads: cfg.n_head as u32 }), (1, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &act.p_attn, bytemuck::bytes_of(&AttnPush { n_heads: cfg.n_head as u32, hd: cfg.hd as u32, scale: 1.0 / (cfg.hd as f32).sqrt(), n_rep: (cfg.n_head / cfg.n_head_kv) as u32 }), (cfg.n_head as u32, 1, 1));
            gpu.barrier(cmd);
        }
        gpu.dispatch(cmd, &lw.p_gate, bytemuck::bytes_of(&GemvPush { n_rows: nqrow as u32, n_blocks: if lw.gate_kind == 8 { 72 } else { 9 } }), (gemv_grid(lw.gate_kind, nqrow as u32), 1, 1));
        gpu.barrier(cmd);
    }
    if !prof.skip(SKIP_DENSE) {
        gpu.dispatch(cmd, &lw.p_o, bytemuck::bytes_of(&GemvPostPush { n_rows: ne as u32, n_blocks: if lw.o_kind == 8 { 96 } else { 12 }, block_start: block_start as u32, inv_scale: inv5 }), (gemv_grid_o(lw.o_kind, ne as u32), 1, 1));
        gpu.barrier(cmd);
    }
    prof.mark(gpu, cmd, tb + 3);
    prof.mark(gpu, cmd, tb + 4);

    let block_start_dummy = lw.layer % 6 == 0;
    let _ = block_start_dummy;
    if !prof.skip(SKIP_MOE) {
        // ffn_in was written by the fused O kernel (attn*sigmoid(gate) -> O -> postconv -> +prev).
        let mut off = 0u64;
        gpu.cmd_copy(cmd, &states[0], 0, &act.states, off, nbytes); off += nbytes;
        for e in &v.extras { gpu.cmd_copy(cmd, &states[*e], 0, &act.states, off, nbytes); off += nbytes; }
        if block_start && lw.layer > 0 { gpu.cmd_copy(cmd, &states[v.prev], 0, &act.states, off, nbytes); off += nbytes; }
        gpu.cmd_copy(cmd, &act.ffn_in, 0, &act.states, off, nbytes);
        let n_states = (off / nbytes + 1) as u32;
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &lw.p_ffnmix, bytemuck::bytes_of(&GeneralMixPush { n: ne as u32, n_states, n_queries: 1, eps: 1e-6, scale: 1.0 / (ne as f32).sqrt() }), (1, 1, 1));
        gpu.barrier(cmd);
        if v.pass > 0 && !prof.skip(SKIP_CTRL) {
            let ctrl = lw.p_ctrl.as_ref().unwrap();
            gpu.cmd_copy(cmd, &act.fin, 0, &act.cat[3], 0, nbytes);
            gpu.cmd_copy(cmd, &act.msg_rows[3], 0, &act.cat[3], nbytes, nbytes);
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &ctrl[3].p_rms, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: 1e-6 }), (2, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &ctrl[3].p_down, bytemuck::bytes_of(&GemvPush { n_rows: 64, n_blocks: (2 * ne) as u32 }), (64, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &ctrl[3].p_gfa, bytemuck::bytes_of(&GemvPush { n_rows: ne as u32, n_blocks: 64 }), (ne as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, lw.p_ffnnorm_ctrl.as_ref().unwrap(), bytemuck::bytes_of(&NormPush { n: ne as u32, eps: cfg.eps }), (1, 1, 1));
        } else {
            gpu.dispatch(cmd, &lw.p_ffnnorm0, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: cfg.eps }), (1, 1, 1));
        }
        gpu.barrier(cmd);
        prof.mark(gpu, cmd, tb + 5);
        prof.mark(gpu, cmd, tb + 6);
        gpu.dispatch(cmd, &lw.p_router, bytemuck::bytes_of(&GemvPush { n_rows: cfg.n_expert as u32, n_blocks: ne as u32 }), (cfg.n_expert as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &lw.p_route, bytemuck::bytes_of(&RoutePush { n_expert: cfg.n_expert as u32, n_used: cfg.n_used as u32, w_scale: cfg.w_scale as f32 }), (1, 1, 1));
        gpu.barrier(cmd);
        let gu_rows = (2 * cfg.n_ff) as u32;
        let gu_grid = if lw.gu_kind == 19 { (gu_rows + 27) / 28 } else { (gu_rows + 111) / 112 };
        gpu.dispatch(cmd, &lw.p_gu, bytemuck::bytes_of(&DynPush { n_rows: gu_rows, n_blocks: 9, rows_per_expert: gu_rows, x_stride: 0 }), (gu_grid, cfg.n_used as u32, 1));
        gpu.barrier(cmd);
        let n_total = (cfg.n_used * cfg.n_ff) as u32;
        gpu.dispatch(cmd, &act.p_situ, bytemuck::bytes_of(&SituPush { n_ff: cfg.n_ff as u32, n_total, n_experts: cfg.n_used as u32, beta: cfg.situ_beta as f32, lb: cfg.situ_lb as f32 }), ((n_total + 63) / 64, 1, 1));
        gpu.barrier(cmd);
        let down_rpw: u32 = if lw.down_kind == 42 { 56 } else { 14 };
        let down_grid = ((ne as u32 + down_rpw - 1) / down_rpw, cfg.n_used as u32, 1);
        gpu.dispatch(cmd, &lw.p_down, bytemuck::bytes_of(&DynPush { n_rows: ne as u32, n_blocks: 18, rows_per_expert: ne as u32, x_stride: cfg.n_ff as u32 }), down_grid);
        gpu.barrier(cmd);
        prof.mark(gpu, cmd, tb + 9);
        prof.mark(gpu, cmd, tb + 10);
        gpu.dispatch(cmd, &lw.p_wsum, bytemuck::bytes_of(&SumPostPush { n_experts: cfg.n_used as u32, n_embd: ne as u32, inv_scale: inv5 }), ((ne as u32 + 255) / 256, 1, 1));
        gpu.barrier(cmd);
    }
    gpu.cmd_copy(cmd, &act.layer, 0, &states[8], 0, nbytes);
    if let Some(bo) = v.block_out {
        gpu.cmd_copy(cmd, &act.layer, 0, &states[bo], 0, nbytes);
    }
    gpu.barrier(cmd);
    prof.mark(gpu, cmd, tb + 11);
}

fn record_output(gpu: &Gpu, cmd: vk::CommandBuffer, cfg: &Cfg, act: &Act, head: &HeadW, states: &[gpu::Buf], prof: &Prof) {
    let ne = cfg.n_embd;
    let nbytes = (ne * 4) as u64;
    prof.mark(gpu, cmd, 768);
    for (i, s) in [0usize, 1, 6, 7, 8].iter().enumerate() {
        gpu.cmd_copy(cmd, &states[*s], 0, &act.states, (i * ne * 4) as u64, nbytes);
    }
    gpu.barrier(cmd);
    gpu.dispatch(cmd, &head.p_mix, bytemuck::bytes_of(&GeneralMixPush { n: ne as u32, n_states: 5, n_queries: 1, eps: 1e-6, scale: 1.0 / (ne as f32).sqrt() }), (1, 1, 1));
    gpu.barrier(cmd);
    gpu.dispatch(cmd, &head.p_norm, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: cfg.eps }), (1, 1, 1));
    gpu.barrier(cmd);
    prof.mark(gpu, cmd, 769);
    prof.mark(gpu, cmd, 770);
    if prof.skip(SKIP_HEAD) { return; }
    gpu.dispatch(cmd, &head.p_head, bytemuck::bytes_of(&GemvPush { n_rows: cfg.n_vocab as u32, n_blocks: 9 }), (((cfg.n_vocab as u32) + 7) / 8, 1, 1));
    gpu.barrier(cmd);
    gpu.dispatch(cmd, &head.p_soft, bytemuck::bytes_of(&SoftPush { n: cfg.n_unpadded as u32, cap: cfg.softcap }), (((cfg.n_unpadded as u32) + 255) / 256, 1, 1));
    gpu.barrier(cmd);
    gpu.dispatch(cmd, &head.p_arg, bytemuck::bytes_of(&StorePush { n: cfg.n_unpadded as u32 }), (1, 1, 1));
    prof.mark(gpu, cmd, 771);
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StorePush { n: u32 }

fn bench_pipe(gpu: &Gpu, pipe: &gpu::Pipe, push: &[u8], grid: (u32, u32, u32), n: u32, with_barrier: bool) -> f64 {
    let (_, ms) = gpu.run_timed(|cmd| {
        for _ in 0..n {
            gpu.dispatch(cmd, pipe, push, grid);
            if with_barrier { gpu.barrier(cmd); }
        }
    }).unwrap();
    ms / n as f64
}

// Raw GGUF bytes per row for one 256-value block (or 32 for Q8_0).
fn kind_block_bytes(kind: u32) -> u64 {
    match kind {
        8 => 34,   // Q8_0 (32 values)
        12 => 144, // Q4_K (256)
        13 => 176, // Q5_K (256)
        14 => 210, // Q6_K (256)
        19 => 50,  // IQ1_S (256)
        16 => 66,  // IQ2_XXS (256)
        17 => 74,  // IQ2_XS (256)
        22 => 82,  // IQ2_S (256)
        42 => 21,  // Q2_0 (64 values per block)
        40 => 36,  // NVFP4 (64 values per block)
        23 => 136, // IQ4_XS (32 values)
        _ => 0,
    }
}

fn bench_layer(gpu: &Gpu, cfg: &Cfg, act: &Act, lw: &LayerW, visits: u32, ctrl_visits: u32, n: u32) {
    let ne = cfg.n_embd;
    let nqrow = cfg.n_head * cfg.hd;
    let kv = cfg.n_head_kv * cfg.hd;
    let inv5 = 1.0 / 5.0f32.sqrt();
    let mut items: Vec<(&str, &gpu::Pipe, Vec<u8>, (u32, u32, u32), u64, u32)> = Vec::new();
    let gu56: Option<gpu::Pipe> = if lw.gu_kind == 17 {        let p = gpu.pipe(IQ2XS_DYN_56_SPV, 6, 16).unwrap();
        gpu.bind(&p, &[&lw.gu_w, &lw.gu_grid, lw.gu_signs.as_ref().unwrap(), &act.fnn, &act.gu_y, &act.ids]);
        Some(p)
    } else { None };
    let gusg: Option<(gpu::Pipe, gpu::Buf)> = if lw.gu_kind == 17 {
        let usage2 = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let ys = gpu.create_buffer((cfg.n_used * 2 * cfg.n_ff * 4) as u64, usage2, false).unwrap();
        let p = gpu.pipe(IQ2XS_DYN_SG_SPV, 6, 16).unwrap();
        gpu.bind(&p, &[&lw.gu_w, &lw.gu_grid, lw.gu_signs.as_ref().unwrap(), &act.fnn, &ys, &act.ids]);
        Some((p, ys))
    } else { None };
    if let Some((psg, ys)) = &gusg {
        let gu_rows = (2 * cfg.n_ff) as u32;
        let push = DynPush { n_rows: gu_rows, n_blocks: 9, rows_per_expert: gu_rows, x_stride: 0 };
        gpu.run(|cmd| {
            gpu.dispatch(cmd, &lw.p_gu, bytemuck::bytes_of(&push), ((gu_rows + 111) / 112, cfg.n_used as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, psg, bytemuck::bytes_of(&push), ((gu_rows + 111) / 112, cfg.n_used as u32, 1));
        }).unwrap();
        let a = bytes_to_f32(&gpu.download(&act.gu_y, (cfg.n_used * 2 * cfg.n_ff * 4) as u64).unwrap());
        let b = bytes_to_f32(&gpu.download(ys, (cfg.n_used * 2 * cfg.n_ff * 4) as u64).unwrap());
        let mut m = 0.0f64; let mut pk = 0.0f64;
        for i in 0..a.len() { m = m.max((a[i] as f64 - b[i] as f64).abs()); pk = pk.max((a[i] as f64).abs()); }
        println!("gate/up shared-codebook vs buffer: max_abs={m:.3e} rel={:.3e}", m / pk.max(1e-12));
    }

    // M18: Q2_0 down ILP4 probe against the shipped ILP2 kernel.
    let q2ilp4: Option<(gpu::Pipe, gpu::Buf)> = if lw.down_kind == 42 {
        let usage2 = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let y2 = gpu.create_buffer((cfg.n_used * ne * 4) as u64, usage2, false).unwrap();
        let p = gpu.pipe(Q2_0_DYN_ILP4_SPV, 4, 16).unwrap();
        gpu.bind(&p, &[&lw.down_w, &act.actv, &y2, &act.ids]);
        Some((p, y2))
    } else { None };
    if let Some((p, y2)) = &q2ilp4 {
        let push = DynPush { n_rows: ne as u32, n_blocks: 18, rows_per_expert: ne as u32, x_stride: cfg.n_ff as u32 };
        gpu.run(|cmd| {
            gpu.dispatch(cmd, &lw.p_down, bytemuck::bytes_of(&push), (((ne as u32) + 27) / 28, cfg.n_used as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, p, bytemuck::bytes_of(&push), (((ne as u32) + 55) / 56, cfg.n_used as u32, 1));
        }).unwrap();
        let a = bytes_to_f32(&gpu.download(&act.down_y, (cfg.n_used * ne * 4) as u64).unwrap());
        let b = bytes_to_f32(&gpu.download(y2, (cfg.n_used * ne * 4) as u64).unwrap());
        let mut m = 0.0f64; let mut pk = 0.0f64;
        for i in 0..a.len() { m = m.max((a[i] as f64 - b[i] as f64).abs()); pk = pk.max((a[i] as f64).abs()); }
        println!("q2_0 down ilp4 vs ilp2: max_abs={m:.3e} rel={:.3e}", m / pk.max(1e-12));
    }

    // M18: NVFP4 down ILP2 variant.
    let nvvar: Option<(gpu::Pipe, gpu::Buf)> = if lw.down_kind == 40 {
        let usage2 = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let y2 = gpu.create_buffer((cfg.n_used * ne * 4) as u64, usage2, false).unwrap();
        let p = gpu.pipe(NVFP4_DYN_ILP2_SPV, 4, 16).unwrap();
        gpu.bind(&p, &[&lw.down_w, &act.actv, &y2, &act.ids]);
        Some((p, y2))
    } else { None };
    if let Some((p, y2)) = &nvvar {
        let push = DynPush { n_rows: ne as u32, n_blocks: 18, rows_per_expert: ne as u32, x_stride: cfg.n_ff as u32 };
        gpu.run(|cmd| {
            gpu.dispatch(cmd, &lw.p_down, bytemuck::bytes_of(&push), (((ne as u32) + 13) / 14, cfg.n_used as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, p, bytemuck::bytes_of(&push), (((ne as u32) + 27) / 28, cfg.n_used as u32, 1));
        }).unwrap();
        let a = bytes_to_f32(&gpu.download(&act.down_y, (cfg.n_used * ne * 4) as u64).unwrap());
        let b = bytes_to_f32(&gpu.download(y2, (cfg.n_used * ne * 4) as u64).unwrap());
        let mut m = 0.0f64; let mut pk = 0.0f64;
        for i in 0..a.len() { m = m.max((a[i] as f64 - b[i] as f64).abs()); pk = pk.max((a[i] as f64).abs()); }
        println!("nvfp4 down ilp2 vs shipped: max_abs={m:.3e} rel={:.3e}", m / pk.max(1e-12));
    }

    // dense
    items.push(("Q", &lw.p_q, bytemuck::bytes_of(&GemvPush { n_rows: nqrow as u32, n_blocks: if lw.q_kind == 8 { 72 } else { 9 } }).to_vec(), (gemv_grid(lw.q_kind, nqrow as u32), 1, 1), kind_block_bytes(lw.q_kind) * (if lw.q_kind == 8 { 72 } else { 9 }) * nqrow as u64, visits));
    items.push(("K", &lw.p_k, bytemuck::bytes_of(&GemvPush { n_rows: kv as u32, n_blocks: if lw.k_kind == 8 { 72 } else { 9 } }).to_vec(), (gemv_grid(lw.k_kind, kv as u32), 1, 1), kind_block_bytes(lw.k_kind) * (if lw.k_kind == 8 { 72 } else { 9 }) * kv as u64, visits));
    items.push(("V", &lw.p_v, bytemuck::bytes_of(&GemvPush { n_rows: kv as u32, n_blocks: if lw.v_kind == 8 { 72 } else { 9 } }).to_vec(), (gemv_grid(lw.v_kind, kv as u32), 1, 1), kind_block_bytes(lw.v_kind) * (if lw.v_kind == 8 { 72 } else { 9 }) * kv as u64, visits));
    items.push(("R", &lw.p_r, bytemuck::bytes_of(&GemvPush { n_rows: 384u32, n_blocks: if lw.rel_kind == 8 { 72 } else { 9 } }).to_vec(), (gemv_grid(lw.rel_kind, 384), 1, 1), kind_block_bytes(lw.rel_kind) * (if lw.rel_kind == 8 { 72 } else { 9 }) * 384, visits));
    items.push(("sink", &lw.p_bf16, bytemuck::bytes_of(&GemvPush { n_rows: cfg.n_head as u32, n_blocks: ne as u32 }).to_vec(), (cfg.n_head as u32, 1, 1), 0, visits));
    items.push(("gate", &lw.p_gate, bytemuck::bytes_of(&GemvPush { n_rows: nqrow as u32, n_blocks: if lw.gate_kind == 8 { 72 } else { 9 } }).to_vec(), (gemv_grid(lw.gate_kind, nqrow as u32), 1, 1), kind_block_bytes(lw.gate_kind) * (if lw.gate_kind == 8 { 72 } else { 9 }) * nqrow as u64, visits));
    items.push(("O", &lw.p_o, bytemuck::bytes_of(&GemvPostPush { n_rows: ne as u32, n_blocks: if lw.o_kind == 8 { 96 } else { 12 }, block_start: 0, inv_scale: inv5 }).to_vec(), (gemv_grid_o(lw.o_kind, ne as u32), 1, 1), kind_block_bytes(lw.o_kind) * (if lw.o_kind == 8 { 96 } else { 12 }) * ne as u64, visits));
    // attention small ops
    items.push(("norm_q", &lw.p_norm_q0, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: cfg.eps }).to_vec(), (1,1,1), 0, visits));
    items.push(("q4k", &act.p_q4k, bytemuck::bytes_of(&Q4Push { n_blocks: (kv / 32) as u32 }).to_vec(), (((kv / 32) as u32 + 63) / 64, 1, 1), (kv as u64) * 4, visits));
    items.push(("relbias", &lw.p_relbias, bytemuck::bytes_of(&BiasPush { n_rel: cfg.n_rel as u32, n_heads: cfg.n_head as u32 }).to_vec(), (1,1,1), 0, visits));
    items.push(("attn", &act.p_attn, bytemuck::bytes_of(&AttnPush { n_heads: cfg.n_head as u32, hd: cfg.hd as u32, scale: 1.0 / (cfg.hd as f32).sqrt(), n_rep: (cfg.n_head / cfg.n_head_kv) as u32 }).to_vec(), (cfg.n_head as u32, 1, 1), 0, visits));
    items.push(("sigmul", &act.p_sigmul, bytemuck::bytes_of(&StorePush { n: nqrow as u32 }).to_vec(), ((nqrow as u32 + 63) / 64, 1, 1), 0, 0));
    items.push(("postconv", &lw.p_postconv, bytemuck::bytes_of(&ConvPush { n: ne as u32, inv_scale: inv5 }).to_vec(), ((ne as u32 + 63) / 64, 1, 1), 0, 0));
    // moe
    items.push(("router", &lw.p_router, bytemuck::bytes_of(&GemvPush { n_rows: cfg.n_expert as u32, n_blocks: ne as u32 }).to_vec(), (cfg.n_expert as u32, 1, 1), (cfg.n_expert * ne) as u64 * 4, visits));
    items.push(("route", &lw.p_route, bytemuck::bytes_of(&RoutePush { n_expert: cfg.n_expert as u32, n_used: cfg.n_used as u32, w_scale: cfg.w_scale as f32 }).to_vec(), (1,1,1), 0, visits));
    let gu_rows = (2 * cfg.n_ff) as u32;
    let gu_grid = if lw.gu_kind == 19 { (gu_rows + 27) / 28 } else { (gu_rows + 111) / 112 };
    items.push(("gate/up", &lw.p_gu, bytemuck::bytes_of(&DynPush { n_rows: gu_rows, n_blocks: 9, rows_per_expert: gu_rows, x_stride: 0 }).to_vec(), (gu_grid, cfg.n_used as u32, 1), kind_block_bytes(lw.gu_kind) * 9 * gu_rows as u64 * cfg.n_used as u64, visits));
    let n_total = (cfg.n_used * cfg.n_ff) as u32;
    if let Some((psg, _)) = &gusg {
        items.push(("gate/up_sg", psg, bytemuck::bytes_of(&DynPush { n_rows: gu_rows, n_blocks: 9, rows_per_expert: gu_rows, x_stride: 0 }).to_vec(), ((gu_rows + 111) / 112, cfg.n_used as u32, 1), kind_block_bytes(lw.gu_kind) * 9 * gu_rows as u64 * cfg.n_used as u64, visits));
    }
    if let Some(p56) = &gu56 {
        items.push(("gate/up56", p56, bytemuck::bytes_of(&DynPush { n_rows: gu_rows, n_blocks: 9, rows_per_expert: gu_rows, x_stride: 0 }).to_vec(), ((gu_rows + 55) / 56, cfg.n_used as u32, 1), kind_block_bytes(lw.gu_kind) * 9 * gu_rows as u64 * cfg.n_used as u64, visits));
    }
    items.push(("situ", &act.p_situ, bytemuck::bytes_of(&SituPush { n_ff: cfg.n_ff as u32, n_total, n_experts: cfg.n_used as u32, beta: cfg.situ_beta as f32, lb: cfg.situ_lb as f32 }).to_vec(), ((n_total + 63) / 64, 1, 1), 0, visits));
    items.push(("down", &lw.p_down, bytemuck::bytes_of(&DynPush { n_rows: ne as u32, n_blocks: 18, rows_per_expert: ne as u32, x_stride: cfg.n_ff as u32 }).to_vec(), ((ne as u32 + if lw.down_kind == 42 { 55 } else { 13 }) / if lw.down_kind == 42 { 56 } else { 14 }, cfg.n_used as u32, 1), kind_block_bytes(lw.down_kind) * 18 * ne as u64 * cfg.n_used as u64, visits));
    if let Some((p, _)) = &q2ilp4 {
        items.push(("down_ilp4", p, bytemuck::bytes_of(&DynPush { n_rows: ne as u32, n_blocks: 18, rows_per_expert: ne as u32, x_stride: cfg.n_ff as u32 }).to_vec(), ((ne as u32 + 55) / 56, cfg.n_used as u32, 1), kind_block_bytes(lw.down_kind) * 18 * ne as u64 * cfg.n_used as u64, visits));
    }
    if let Some((p, _)) = &nvvar {
        items.push(("down_nv2", p, bytemuck::bytes_of(&DynPush { n_rows: ne as u32, n_blocks: 18, rows_per_expert: ne as u32, x_stride: cfg.n_ff as u32 }).to_vec(), ((ne as u32 + 27) / 28, cfg.n_used as u32, 1), kind_block_bytes(lw.down_kind) * 18 * ne as u64 * cfg.n_used as u64, visits));
    }
    items.push(("wsum", &lw.p_wsum, bytemuck::bytes_of(&SumPostPush { n_experts: cfg.n_used as u32, n_embd: ne as u32, inv_scale: inv5 }).to_vec(), ((ne as u32 + 255) / 256, 1, 1), 0, visits));
    items.push(("ffnpost", &lw.p_ffnpost, bytemuck::bytes_of(&ConvPush { n: ne as u32, inv_scale: inv5 }).to_vec(), ((ne as u32 + 63) / 64, 1, 1), 0, 0));
    items.push(("add", &act.p_add, bytemuck::bytes_of(&StorePush { n: ne as u32 }).to_vec(), ((ne as u32 + 63) / 64, 1, 1), 0, 0));
    // control (pass>0 only)
    if let Some(ctrl) = lw.p_ctrl.as_ref() {
        items.push(("ctrl_rms", &ctrl[0].p_rms, bytemuck::bytes_of(&NormPush { n: ne as u32, eps: 1e-6 }).to_vec(), (2,1,1), 0, ctrl_visits));
        items.push(("ctrl_down", &ctrl[0].p_down, bytemuck::bytes_of(&GemvPush { n_rows: 64, n_blocks: (2 * ne) as u32 }).to_vec(), (64,1,1), (64 * 2 * ne) as u64 * 4, ctrl_visits));
        items.push(("ctrl_gfa", &ctrl[0].p_gfa, bytemuck::bytes_of(&GemvPush { n_rows: ne as u32, n_blocks: 64 }).to_vec(), (ne as u32,1,1), (ne * 64) as u64 * 8, ctrl_visits));
    }
    println!("--- layer {} visits={} ctrl_visits={} ---", lw.layer, visits, ctrl_visits);
    println!("{:<10} {:>10} {:>10} {:>8} {:>10} {:>12}", "kernel", "ms/call", "ms/call_nb", "GB/s", "ms/token", "bytes/call");
    let only = std::env::var("M14_ONLY").unwrap_or_default();
    for (name, pipe, push, grid, bytes, calls) in items {
        if calls == 0 { continue; }
        if !only.is_empty() && !name.contains(only.as_str()) { continue; }
        let ms = bench_pipe(gpu, pipe, &push, grid, n, true);
        let ms_nb = bench_pipe(gpu, pipe, &push, grid, n, false);
        let gbs = if bytes > 0 && ms > 0.0 { bytes as f64 / (ms / 1e3) / 1e9 } else { 0.0 };
        println!("{:<10} {:>10.4} {:>10.4} {:>8.1} {:>10.4} {:>12}", name, ms, ms_nb, gbs, ms * calls as f64, bytes);
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).cloned().unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let token: u64 = args.iter().position(|a| a == "--token").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let dump = args.iter().position(|a| a == "--dump").and_then(|i| args.get(i + 1)).cloned();
    let host_weights = args.iter().any(|a| a == "--host-weights");
    // Validation-only: put layers >= N in host-visible memory so the device footprint
    // fits while another track owns the card. Timing is then PCIe-bound and meaningless.
    let host_tail: Option<usize> = args.iter().position(|a| a == "--val-host-tail")
        .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok());
    let gguf = Gguf::open(&model)?;
    let n_phys = gguf.meta_u32("inkling2_loop.block_count").unwrap_or(24) as usize;
    let swa = match gguf.meta("inkling2_loop.attention.sliding_window_pattern") {
        Some(MetaValue::Array { values, .. }) => values.iter().map(|v| v.as_bool().unwrap_or(true)).collect(),
        _ => (0..n_phys).map(|l| l % 6 != 5).collect(),
    };
    let ctx: usize = args.iter().position(|a| a == "--ctx").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(0);
    let rel_extent = gguf.tensor_required("blk.0.attn_rel_bias.weight")?.n_elements() as usize
        / gguf.meta_u32("inkling2_loop.attention.relative_length").unwrap_or(16) as usize;
    let cfg = Cfg {
        n_embd: gguf.meta_u32("inkling2_loop.embedding_length").unwrap_or(2304) as usize,
        n_head: gguf.meta_u32("inkling2_loop.attention.head_count").unwrap_or(24) as usize,
        n_head_kv: gguf.meta_u32("inkling2_loop.attention.head_count_kv").unwrap_or(8) as usize,
        hd: 128,
        eps: gguf.meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
        cap_q: gguf.meta_f32("inkling2_loop.attention.qk_clip").unwrap_or(22.627417),
        cap_r: gguf.meta_f32("inkling2_loop.attention.relative_clip").unwrap_or(8.0),
        n_rel: gguf.meta_u32("inkling2_loop.attention.relative_length").unwrap_or(16) as usize,
        n_ff: gguf.meta_u32("inkling2_loop.expert_feed_forward_length").unwrap_or(1152) as usize,
        n_expert: gguf.meta_u32("inkling2_loop.expert_count").unwrap_or(128) as usize,
        n_used: gguf.meta_u32("inkling2_loop.expert_used_count").unwrap_or(8) as usize,
        situ_beta: gguf.meta_f32("inkling2_loop.activation.situ_beta").unwrap_or(4.0) as f64,
        situ_lb: gguf.meta_f32("inkling2_loop.activation.situ_linear_beta").unwrap_or(25.0) as f64,
        w_scale: gguf.meta_f32("inkling2_loop.expert_weights_scale").unwrap_or(8.0) as f64,
        swa,
        n_vocab: gguf.meta_u32("inkling2_loop.vocab_size").unwrap_or(201024) as usize,
        n_unpadded: gguf.meta_u32("inkling2_loop.vocab_size_unpadded").unwrap_or(200058) as usize,
        softcap: gguf.meta_f32("inkling2_loop.final_logit_softcapping").unwrap_or(30.0),
        ctx,
        rel_extent,
    };
    println!("== graph48: one token, one command buffer ==");
    if cfg.ctx > 1 {
        println!("NOTE: --ctx {} is a TIMING graph: per-layer q4 KV caches are zero-filled,", cfg.ctx);
        println!("      so the token/top5 are not a quality result. Attention cost is real.");
    }
    println!("n_embd={} heads={}/{} n_ff={} experts={}x{} swa={:?}", cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.n_ff, cfg.n_expert, cfg.n_used, cfg.swa);
    let skip: u32 = args.iter().position(|a| a == "--skip").and_then(|i| args.get(i + 1)).map(|s| {
        s.split(',').fold(0u32, |acc, x| acc | match x.trim() {
            "dense" => SKIP_DENSE, "attn" => SKIP_ATTN, "moe" => SKIP_MOE,
            "ctrl" => SKIP_CTRL, "head" => SKIP_HEAD, _ => 0,
        })
    }).unwrap_or(0);
    let gpu = Gpu::new()?;
    let mut gpu = gpu;
    gpu.no_barrier = args.iter().any(|a| a == "--no-barriers");
    gpu.barrier_lite = args.iter().any(|a| a == "--barrier-lite");
    let act = build_act(&gpu, &cfg)?;
    if args.iter().any(|a| a == "--bench-kernels") {
        let sel = args.iter().position(|a| a == "--bench-layers").and_then(|i| args.get(i + 1)).cloned()
            .unwrap_or_else(|| "0,5,18".to_string());
        let n: u32 = args.iter().position(|a| a == "--bench-reps").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(100);
        for ls in sel.split(',') {
            let l: usize = ls.trim().parse()?;
            let lw = build_layer_w(&gpu, &gguf, &cfg, &act, l, false)?;
            let visits: u32 = if (6..=17).contains(&l) { 3 } else { 1 };
            let ctrl_visits: u32 = if (6..=17).contains(&l) { 2 } else { 0 };
            bench_layer(&gpu, &cfg, &act, &lw, visits, ctrl_visits, n);
        }
        if args.iter().any(|a| a == "--bench-head") {
            let head = build_head(&gpu, &gguf, &cfg, &act)?;
            let push = GemvPush { n_rows: cfg.n_vocab as u32, n_blocks: 9 };
            let grid = (((cfg.n_vocab as u32) + 7) / 8, 1, 1);
            let ms = bench_pipe(&gpu, &head.p_head, bytemuck::bytes_of(&push), grid, n, true);
            let ms_nb = bench_pipe(&gpu, &head.p_head, bytemuck::bytes_of(&push), grid, n, false);
            let bytes = 201024.0 * 9.0 * 136.0;
            println!("head warp1 rows={} barrier {:.4} ms  nb {:.4} ms  {:.1} GB/s", cfg.n_vocab, ms, ms_nb, bytes / (ms / 1e3) / 1e9);
            let p2 = gpu.pipe(IQ4XS_WARP2_SPV, 3, 8)?;
            gpu.bind(&p2, &[&head.head_w, &head.finaln, &head.logits]);
            let ms2 = bench_pipe(&gpu, &p2, bytemuck::bytes_of(&push), grid, n, true);
            let ms2nb = bench_pipe(&gpu, &p2, bytemuck::bytes_of(&push), grid, n, false);
            println!("head warp2 rows={} barrier {:.4} ms  nb {:.4} ms  {:.1} GB/s", cfg.n_vocab, ms2, ms2nb, bytes / (ms2 / 1e3) / 1e9);
            let usage2 = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
            let logits4 = gpu.create_buffer((cfg.n_vocab * 4) as u64, usage2, false)?;
            let p4 = gpu.pipe(IQ4XS_WARP4_SPV, 3, 8)?;
            gpu.bind(&p4, &[&head.head_w, &head.finaln, &logits4]);
            let grid4 = (((cfg.n_vocab as u32) + 15) / 16, 1, 1);
            let ms4 = bench_pipe(&gpu, &p4, bytemuck::bytes_of(&push), grid4, n, true);
            let ms4nb = bench_pipe(&gpu, &p4, bytemuck::bytes_of(&push), grid4, n, false);
            println!("head warp4 rows={} barrier {:.4} ms  nb {:.4} ms  {:.1} GB/s", cfg.n_vocab, ms4, ms4nb, bytes / (ms4 / 1e3) / 1e9);
            gpu.run(|cmd| { gpu.dispatch(cmd, &head.p_head, bytemuck::bytes_of(&push), grid); })?;
            let a = bytes_to_f32(&gpu.download(&head.logits, (cfg.n_vocab * 4) as u64)?);
            gpu.run(|cmd| { gpu.dispatch(cmd, &p4, bytemuck::bytes_of(&push), grid4); })?;
            let b = bytes_to_f32(&gpu.download(&logits4, (cfg.n_vocab * 4) as u64)?);
            let mut m = 0.0f64;
            let mut pk = 0.0f64;
            for i in 0..cfg.n_vocab { m = m.max((a[i] as f64 - b[i] as f64).abs()); pk = pk.max((a[i] as f64).abs()); }
            println!("head warp1-vs-warp4: max_abs={m:.3e} rel={:.3e}", m / pk.max(1e-12));
        }
        return Ok(());
    }
    if let Some(pos) = args.iter().position(|a| a == "--single-visit") {
        let spec = args.get(pos + 1).cloned().unwrap_or_default();
        let mut it = spec.split(':');
        let layer: usize = it.next().unwrap_or("12").parse()?;
        let pass: u8 = it.next().unwrap_or("0").parse()?;
        let sd = args.iter().position(|a| a == "--states").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| r"..\results\raw\m10r".to_string());
        let lw = build_layer_w(&gpu, &gguf, &cfg, &act, layer, false)?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
        let files = [
            (format!("{sd}/l0/x0.bin"), 0usize),
            (format!("{sd}/l5/layer_out_gpu.bin"), 1),
            (format!("{sd}/p0_l11/layer_out_gpu.bin"), 2),
            (format!("{sd}/p0_l17/layer_out_gpu.bin"), 3),
            (format!("{sd}/p1_l11/layer_out_gpu.bin"), 4),
            (format!("{sd}/p1_l17/layer_out_gpu.bin"), 5),
            (format!("{sd}/p2_l11/layer_out_gpu.bin"), 6),
            (format!("{sd}/p2_l17/layer_out_gpu.bin"), 7),
            (format!("{sd}/l4/layer_out_gpu.bin"), 8),
        ];
        let mut states = Vec::new();
        for _ in 0..9 { states.push(mk((cfg.n_embd * 4) as u64)?); }
        for (f, idx) in files {
            if std::path::Path::new(&f).exists() {
                let v = bytes_to_f32(&std::fs::read(&f)?);
                gpu.upload(&states[idx], &f32_bytes(&v))?;
            }
        }
        let (prev, extras, bank, bo) = match layer {
            12 => {
                let blk = if pass == 0 { 2 } else if pass == 1 { 4 } else { 6 };
                (8usize, vec![1usize], if pass == 0 { None } else if pass == 1 { Some((3, 2)) } else { Some((5, 4)) }, None)
            }
            18 => {
                (8usize, vec![1usize, 6], None, None)
            }
            _ => (8usize, vec![], None, None),
        };
        let rp = if layer == 12 { Some(if pass == 0 { 2 } else if pass == 1 { 4 } else { 6 }) } else if layer == 18 { Some(7) } else { None };
        let v = Visit { layer, pass, prev, extras, bank, block_out: bo, reset_prev: rp };
        let profile = args.iter().any(|a| a == "--profile");
        let (rec_ms, gpu_ms) = gpu.run_timed(|cmd| {
            if profile { gpu.ts_reset(cmd); }
            record_visit(&gpu, cmd, &cfg, &act, &lw, &v, &states, &Prof { enabled: profile, skip }, 0);
        })?;
        println!("single gpu {:.3} ms rec {:.3} ms", gpu_ms, rec_ms);
        if profile {
            let ts = gpu.ts_read(12)?;
            let names = ["depth/control", "attention", "ffn mix/control", "gate/up+situ", "down+wsum", "ffn post+add"];
            for st in 0..6 {
                let a = ts[2 * st];
                let b = ts[2 * st + 1];
                if b >= a { println!("single stage {st} {:<18} {:8.3} ms", names[st], gpu.ts_ms(b - a)); }
            }
            println!("single gpu {:.3} ms", gpu_ms);
        }
        let out = bytes_to_f32(&gpu.download(&act.layer, (cfg.n_embd * 4) as u64)?);
        if let Some(dir) = &dump { std::fs::create_dir_all(dir)?; std::fs::write(format!("{dir}/single_{layer}_{pass}.bin"), f32_bytes(&out))?; }
        println!("single visit layer {layer} pass {pass} done");
        return Ok(());
    }
    let mut layers = Vec::with_capacity(n_phys);
    for l in 0..n_phys {
        let t = Instant::now();
        let hw = host_weights || host_tail.map_or(false, |n| l >= n);
        layers.push(build_layer_w(&gpu, &gguf, &cfg, &act, l, hw)?);
        println!("layer {l} weights {:.2} s", t.elapsed().as_secs_f64());
    }
    let head = build_head(&gpu, &gguf, &cfg, &act)?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let t_embd = gguf.tensor_required("token_embd.weight")?;
    let emb_raw = gguf.read_rows(t_embd, token, 1)?;
    let emb = {
        const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
        let mut y = vec![0.0f32; cfg.n_embd];
        for s in 0..cfg.n_embd / 256 {
            let b = &emb_raw[s * 136..(s + 1) * 136];
            let d = half_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
            let sh = u16::from_le_bytes([b[2], b[3]]);
            for ib in 0..8 {
                let sl = b[4 + ib / 2];
                let ls = (((sl >> (4 * (ib % 2))) & 0xf) as u32) | ((((sh >> (2 * ib)) & 3) as u32) << 4);
                let dl = d * (ls as f64 - 32.0);
                for j in 0..16 {
                    let q = b[8 + ib * 16 + j];
                    y[s * 256 + ib * 32 + j] = (dl * IQ4NL[(q & 0xf) as usize] as f64) as f32;
                    y[s * 256 + ib * 32 + 16 + j] = (dl * IQ4NL[(q >> 4) as usize] as f64) as f32;
                }
            }
        }
        y
    };
    let tok_norm = read_f32(&gguf, "token_embd_norm.weight")?;
    let x0 = rms_norm(&emb, &tok_norm, cfg.eps);
    let x0_buf = mk((cfg.n_embd * 4) as u64)?;
    gpu.upload(&x0_buf, &f32_bytes(&x0))?;
    let mut states = vec![x0_buf];
    for _ in 1..9 { states.push(mk((cfg.n_embd * 4) as u64)?); }

    let profile = args.iter().any(|a| a == "--profile");
    let prof = Prof { enabled: profile, skip };
    let mut visits: Vec<Visit> = Vec::new();
    for l in 0..6 { visits.push(Visit { layer: l, pass: 0, prev: 8, extras: vec![], bank: None, block_out: if l == 5 { Some(1) } else { None }, reset_prev: None }); }
    for l in 6..=17 {
        let extras = if l >= 13 { vec![1, 2] } else if l >= 7 { vec![1] } else { vec![] };
        visits.push(Visit { layer: l, pass: 0, prev: 8, extras, bank: None, block_out: if l == 11 { Some(2) } else if l == 17 { Some(3) } else { None }, reset_prev: None });
    }
    for pass in 1..=2u8 {
        for l in 6..=17 {
            let extras = if l >= 13 { vec![1, if pass == 1 { 4 } else { 6 }] } else if l >= 7 { vec![1] } else { vec![] };
            let bank = if pass == 1 { (3, 2) } else { (5, 4) };
            visits.push(Visit { layer: l, pass, prev: 8, extras, bank: Some(bank), block_out: if l == 11 { Some(if pass == 1 { 4 } else { 6 }) } else if l == 17 { Some(if pass == 1 { 5 } else { 7 }) } else { None }, reset_prev: if l == 6 { Some(1) } else { None } });
        }
    }
    for l in 18..n_phys {
        let extras = if l == 18 { vec![1, 6] } else { vec![1, 6, 7] };
        visits.push(Visit { layer: l, pass: 0, prev: 8, extras, bank: None, block_out: None, reset_prev: if l == 18 { Some(7) } else { None } });
    }
    println!("visits={} recording one command buffer", visits.len());
    let (rec_ms, gpu_ms) = gpu.run_timed(|cmd| {
        if profile { gpu.ts_reset(cmd); }
        for (i, v) in visits.iter().enumerate() {
            record_visit(&gpu, cmd, &cfg, &act, &layers[v.layer], v, &states, &prof, i as u32);
        }
        record_output(&gpu, cmd, &cfg, &act, &head, &states, &prof);
    })?;
    let total_ms = rec_ms + gpu_ms;
    println!("record {:.2} ms  gpu {:.2} ms  total {:.2} ms  tok/s {:.3}", rec_ms, gpu_ms, total_ms, 1000.0 / total_ms);
    if profile {
        let ts = gpu.ts_read(772)?;
        let names = ["depth/control", "attention", "ffn mix/control", "gate/up+situ", "down+wsum", "ffn post+add", "output mix/norm", "head+softcap+argmax"];
        let mut sums = [0.0f64; 8];
        for vi in 0..visits.len() {
            for st in 0..6 {
                let a = ts[vi * 16 + 2 * st];
                let b = ts[vi * 16 + 2 * st + 1];
                if b >= a { sums[st] += gpu.ts_ms(b - a); }
            }
        }
        for st in 0..2 {
            let a = ts[768 + 2 * st];
            let b = ts[768 + 2 * st + 1];
            if b >= a { sums[6 + st] += gpu.ts_ms(b - a); }
        }
        let mut tot = 0.0;
        for i in 0..8 {
            println!("stage {i} {:<20} {:8.3} ms", names[i], sums[i]);
            tot += sums[i];
        }
        println!("stage sum {:.3} ms vs gpu {:.3} ms", tot, gpu_ms);
    }
    let idxb = gpu.download(&head.idx, 4)?;
    let out_token = u32::from_le_bytes(idxb[..4].try_into().unwrap()) as usize;
    let logits = bytes_to_f32(&gpu.download(&head.capped, (cfg.n_unpadded * 4) as u64)?);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b)));
    let top5: Vec<usize> = order[..5].to_vec();
    let l23 = bytes_to_f32(&gpu.download(&states[8], (cfg.n_embd * 4) as u64)?);
    let fin = bytes_to_f32(&gpu.download(&head.finaln, (cfg.n_embd * 4) as u64)?);
    println!("token={} top5={:?} logits={:?}", out_token, top5, top5.iter().map(|&i| logits[i]).collect::<Vec<_>>());
    if let Some(dir) = &dump {
        std::fs::create_dir_all(dir)?;
        for (nm, idx) in [("l5", 1usize), ("p0l11", 2), ("p0l17", 3), ("p1l11", 4), ("p1l17", 5), ("p2l11", 6), ("p2l17", 7)] {
            let v = bytes_to_f32(&gpu.download(&states[idx], (cfg.n_embd * 4) as u64)?);
            std::fs::write(format!("{dir}/{nm}.bin"), f32_bytes(&v))?;
        }
        std::fs::write(format!("{dir}/layer23.bin"), f32_bytes(&l23))?;
        std::fs::write(format!("{dir}/final_norm.bin"), f32_bytes(&fin))?;
        let mut f = String::new();
        f.push_str(&format!("record_ms={:.3}\ngpu_ms={:.3}\ntotal_ms={:.3}\ntok_s={:.4}\ntoken={}\ntop5={:?}\n", rec_ms, gpu_ms, total_ms, 1000.0 / total_ms, out_token, top5));
        std::fs::write(format!("{dir}/graph48.txt"), f)?;
    }
    Ok(())
}