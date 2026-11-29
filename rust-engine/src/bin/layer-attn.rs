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
const REL_BIAS_SPV: &[u8] = include_bytes!("../../shaders/rel_bias_t0.spv");
const SIGMOID_MUL_SPV: &[u8] = include_bytes!("../../shaders/sigmoid_mul.spv");
const F32_GEMV_SPV: &[u8] = include_bytes!("../../shaders/f32_gemv.spv");
const IQ1S_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv.spv");
const Q2_0_GEMV_OFF_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_off.spv");
const SITU_SPV: &[u8] = include_bytes!("../../shaders/situ.spv");
const WEIGHTED_SUM_SPV: &[u8] = include_bytes!("../../shaders/weighted_sum.spv");
const DEPTH_MIX_SPV: &[u8] = include_bytes!("../../shaders/depth_mix2.spv");
const GENERAL_MIX_SPV: &[u8] = include_bytes!("../../shaders/depth_mix.spv");
const ADD_SPV: &[u8] = include_bytes!("../../shaders/add.spv");
const RMS_ROWS_SPV: &[u8] = include_bytes!("../../shaders/rms_rows.spv");
const ROUTER_SPV: &[u8] = include_bytes!("../../shaders/router_top8.spv");
const IQ1S_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv_dyn.spv");
const Q2_0_DYN_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn.spv");
const IQ2XXS_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn.spv");
const NVFP4_DYN_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn.spv");
const IQ2XS_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv_dyn.spv");
const IQ2S_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2s_gemv_dyn.spv");
const CONTROL_APPLY_SPV: &[u8] = include_bytes!("../../shaders/control_apply.spv");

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
    let full = args.iter().any(|a| a == "--full");
    let gpu_route = args.iter().any(|a| a == "--gpu-route");
    let layer: usize = args
        .iter()
        .position(|a| a == "--layer")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let prev_gpu_path = args
        .iter()
        .position(|a| a == "--prev-gpu")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let prev_cpu_path = args
        .iter()
        .position(|a| a == "--prev-cpu")
        .and_then(|i| args.get(i + 1))
        .cloned();
    if layer >= 24 {
        bail!("layer index must be < 24");
    }
    let tn = |s: &str| format!("blk.{layer}.{s}");

    let start = Instant::now();
    let gguf = Gguf::open(&model)?;
    println!("== layer-attn: blk.{layer} full layer, one token ==");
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
    let is_swa = match gguf.meta("inkling2_loop.attention.sliding_window_pattern") {
        Some(MetaValue::Array { values, .. }) => values.get(layer).and_then(|v| v.as_bool()).unwrap_or(true),
        _ => layer % 6 != 5,
    };
    let n_ff = gguf
        .meta_u32("inkling2_loop.expert_feed_forward_length")
        .unwrap_or(1152) as usize;
    let n_expert = gguf.meta_u32("inkling2_loop.expert_count").unwrap_or(128) as usize;
    let n_used = gguf.meta_u32("inkling2_loop.expert_used_count").unwrap_or(8) as usize;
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
        "n_embd={n_embd} heads={n_head}/{n_head_kv} hd={hd} eps={eps:.2e} caps=({cap_q:.4},{cap_r:.1}) n_rel={n_rel} token={token} full={full}"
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
    let attn_resq = if layer > 0 {
        Some(read_f32(&gguf, &tn("attn_res_query.weight"))?)
    } else {
        None
    };
    let prev_gpu = match &prev_gpu_path {
        Some(p) => {
            let b = std::fs::read(p)?;
            if b.len() != n_embd * 4 { bail!("prev-gpu must be {n_embd} f32"); }
            Some(bytes_to_f32(&b))
        }
        None => None,
    };
    let prev_cpu = match &prev_cpu_path {
        Some(p) => {
            let b = std::fs::read(p)?;
            if b.len() != n_embd * 4 { bail!("prev-cpu must be {n_embd} f32"); }
            Some(bytes_to_f32(&b))
        }
        None => None,
    };
    if layer > 0 && (prev_gpu.is_none() || prev_cpu.is_none()) {
        bail!("blk.1 needs --prev-gpu and --prev-cpu (blk.0 layer output)");
    }
    let extra_gpu_paths: Vec<String> = args.iter().enumerate()
        .filter(|(_, a)| a.as_str() == "--extra-gpu")
        .filter_map(|(i, _)| args.get(i + 1).cloned()).collect();
    let extra_cpu_paths: Vec<String> = args.iter().enumerate()
        .filter(|(_, a)| a.as_str() == "--extra-cpu")
        .filter_map(|(i, _)| args.get(i + 1).cloned()).collect();
    if extra_gpu_paths.len() != extra_cpu_paths.len() { bail!("extra gpu/cpu count"); }
    let extras_gpu: Vec<Vec<f32>> = extra_gpu_paths.iter().map(|p| Ok(bytes_to_f32(&std::fs::read(p)?))).collect::<Result<Vec<_>>>()?;
    let extras_cpu: Vec<Vec<f32>> = extra_cpu_paths.iter().map(|p| Ok(bytes_to_f32(&std::fs::read(p)?))).collect::<Result<Vec<_>>>()?;
    let pass_no: usize = args
        .iter()
        .position(|a| a == "--pass")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let msg_gpu_paths: Vec<String> = args.iter().enumerate()
        .filter(|(_, a)| a.as_str() == "--msg-gpu")
        .filter_map(|(i, _)| args.get(i + 1).cloned()).collect();
    let msg_cpu_paths: Vec<String> = args.iter().enumerate()
        .filter(|(_, a)| a.as_str() == "--msg-cpu")
        .filter_map(|(i, _)| args.get(i + 1).cloned()).collect();
    if msg_gpu_paths.len() != msg_cpu_paths.len() { bail!("msg gpu/cpu count"); }
    if pass_no > 0 && msg_gpu_paths.is_empty() { bail!("pass>0 needs --msg-gpu/--msg-cpu bank states"); }
    let msg_states_gpu: Vec<Vec<f32>> = msg_gpu_paths.iter().map(|p| Ok(bytes_to_f32(&std::fs::read(p)?))).collect::<Result<Vec<_>>>()?;
    let msg_states_cpu: Vec<Vec<f32>> = msg_cpu_paths.iter().map(|p| Ok(bytes_to_f32(&std::fs::read(p)?))).collect::<Result<Vec<_>>>()?;
    for s in msg_states_gpu.iter().chain(msg_states_cpu.iter()) {
        if s.len() != n_embd { bail!("msg state must be {n_embd} f32"); }
    }
    let nq = if is_swa { 1 } else { 3 };
    let attn_inputs_cpu: Vec<Vec<f32>> = if layer == 0 {
        vec![x0.clone()]
    } else if is_swa && extras_cpu.is_empty() {
        vec![depth_mix2_cpu(&x0, prev_cpu.as_ref().unwrap(), attn_resq.as_ref().unwrap(), 1e-6, 1.0 / (n_embd as f64).sqrt())]
    } else {
        let mut states = vec![x0.clone()];
        states.extend(extras_cpu.iter().cloned());
        states.push(prev_cpu.clone().unwrap());
        depth_mix_cpu(&states, attn_resq.as_ref().unwrap(), nq, 1e-6)
    };
    let msg_weights = if pass_no > 0 {
        let mq = read_f32(&gguf, &tn("loop_msg_query.weight"))?;
        if mq.len() != 4 * n_embd { bail!("loop_msg_query shape"); }
        Some(mq)
    } else {
        None
    };
    let msg_cpu: Vec<Vec<f32>> = if let Some(mq) = &msg_weights {
        depth_mix_cpu(&msg_states_cpu, mq, 4, 1e-6)
    } else {
        Vec::new()
    };
    let ctrl_names = ["q", "k", "v", "ffn"];
    let mut ctrl_wd = Vec::new();
    let mut ctrl_wg = Vec::new();
    let mut ctrl_wf = Vec::new();
    if pass_no > 0 {
        for c in ctrl_names {
            ctrl_wd.push(read_f32(&gguf, &tn(&format!("loop_{c}_ctrl_down.weight")))?);
            ctrl_wg.push(read_f32(&gguf, &tn(&format!("loop_{c}_ctrl_gain.weight")))?);
            ctrl_wf.push(read_f32(&gguf, &tn(&format!("loop_{c}_ctrl_forget.weight")))?);
        }
        if ctrl_wd[0].len() != 2 * n_embd * 64 { bail!("ctrl_down shape"); }
    }
    let ctrl_attn_cpu: Vec<Vec<f32>> = if pass_no > 0 {
        (0..3)
            .map(|j| {
                let src = &attn_inputs_cpu[if is_swa { 0 } else { j }];
                control_cpu(src, &msg_cpu[j], &ctrl_wd[j], &ctrl_wg[j], &ctrl_wf[j], 64)
            })
            .collect()
    } else {
        Vec::new()
    };
    let ffn_block_extra = layer > 0 && layer % 6 == 0;
    let mut ffn_states_cpu: Vec<Vec<f32>> = vec![x0.clone()];
    ffn_states_cpu.extend(extras_cpu.iter().cloned());
    if ffn_block_extra {
        ffn_states_cpu.push(prev_cpu.clone().unwrap());
    }

    // ---- tensor load / type checks ----
    let t_q = gguf.tensor_required(&tn("attn_q.weight"))?;
    let t_k = gguf.tensor_required(&tn("attn_k.weight"))?;
    let t_v = gguf.tensor_required(&tn("attn_v.weight"))?;
    let t_o = gguf.tensor_required(&tn("attn_output.weight"))?;
    let t_gate = gguf.tensor_required(&tn("attn_gate.weight"))?;
    let t_rel = gguf.tensor_required(&tn("attn_rel.weight"))?;
    let t_sink = gguf.tensor_required(&tn("attn_sink_proj.weight"))?;
    let q_kind = t_q.ggml_type;
    if !matches!(q_kind, 18 | 14 | 13 | 12 | 8) {
        bail!("unsupported attn_q type {q_kind}");
    }
    let gate_kind = t_gate.ggml_type;
    if !matches!(gate_kind, 14 | 13 | 12 | 8) {
        bail!("unsupported attn_gate type {gate_kind}");
    }
    let v_kind = t_v.ggml_type;
    let o_kind = t_o.ggml_type;
    if !matches!(v_kind, 14 | 13 | 12 | 8) || !matches!(o_kind, 14 | 13 | 12 | 8) {
        bail!("unsupported attn_v/o types {v_kind}/{o_kind}");
    }
    let k_kind = t_k.ggml_type;
    if !matches!(k_kind, 14 | 13 | 12 | 8) {
        bail!("unsupported attn_k type {k_kind}");
    }
    let rel_kind = t_rel.ggml_type;
    if !matches!(rel_kind, 14 | 13 | 12 | 8) {
        bail!("unsupported attn_rel type {rel_kind}");
    }
    if t_sink.ggml_type != 30 {
        bail!("attn_sink_proj must be BF16 (got type {})", t_sink.ggml_type);
    }
    let gate_q6 = gate_kind == 14;
    let q_raw = gguf.read_tensor(t_q)?;
    let k_raw = gguf.read_tensor(t_k)?;
    let v_raw = gguf.read_tensor(t_v)?;
    let o_raw = gguf.read_tensor(t_o)?;
    let gate_raw = gguf.read_tensor(t_gate)?;
    let rel_raw = gguf.read_tensor(t_rel)?;
    let sink_raw = gguf.read_tensor(t_sink)?;
    let norm_q = if is_swa { read_f32(&gguf, &tn("attn_norm.weight"))? } else { read_f32(&gguf, &tn("attn_q_inp_norm.weight"))? };
    let norm_k = if is_swa { norm_q.clone() } else { read_f32(&gguf, &tn("attn_k_inp_norm.weight"))? };
    let norm_v = if is_swa { norm_q.clone() } else { read_f32(&gguf, &tn("attn_v_inp_norm.weight"))? };
    let (k_dyn_w, v_dyn_w) = if is_swa { (None, None) } else {
        let t_kd = gguf.tensor_required(&tn("attn_k_conv_proj.weight"))?;
        let t_vd = gguf.tensor_required(&tn("attn_v_conv_proj.weight"))?;
        if t_kd.ggml_type != 30 || t_vd.ggml_type != 30 {
            bail!("attn_k/v_conv_proj must be BF16, got {}/{}; bf16_row_dot reads them as BF16 rows",
                t_kd.ggml_type, t_vd.ggml_type);
        }
        (Some(gguf.read_tensor(t_kd)?), Some(gguf.read_tensor(t_vd)?))
    };
    let q_clip_w = read_f32(&gguf, &tn("attn_q_clip.weight"))?;
    let rel_clip_w = read_f32(&gguf, &tn("attn_rel_clip.weight"))?;
    let k_conv_w = read_f32(&gguf, &tn("attn_k_conv.weight"))?;
    let v_conv_w = read_f32(&gguf, &tn("attn_v_conv.weight"))?;
    let post_conv_w = read_f32(&gguf, &tn("attn_post_conv.weight"))?;
    let rel_bias = read_f32(&gguf, &tn("attn_rel_bias.weight"))?;
    assert_eq!(rel_bias.len(), n_rel * 1024);
    println!(
        "tensors: q {} B, k {} B, v {} B, o {} B, gate {} B, rel {} B, sink {} B, rel_bias {} floats",
        q_raw.len(), k_raw.len(), v_raw.len(), o_raw.len(),
        gate_raw.len(), rel_raw.len(), sink_raw.len(), rel_bias.len()
    );

    // ---- CPU reference ----
    let t_ref = Instant::now();
    let xq = rms_norm(&if pass_no > 0 { &ctrl_attn_cpu[0] } else { &attn_inputs_cpu[0] }, &norm_q, eps);
    let xk = if pass_no > 0 {
        rms_norm(&ctrl_attn_cpu[1], &norm_k, eps)
    } else if is_swa {
        xq.clone()
    } else {
        rms_norm(&attn_inputs_cpu[1], &norm_k, eps)
    };
    let xv = if pass_no > 0 {
        rms_norm(&ctrl_attn_cpu[2], &norm_v, eps)
    } else if is_swa {
        xq.clone()
    } else {
        rms_norm(&attn_inputs_cpu[2], &norm_v, eps)
    };
    let q_rows = 3072usize;
    let qrow_bytes = if q_kind==18 { n_embd/256*98 } else if q_kind == 14 { n_embd/256*210 } else if q_kind == 13 { n_embd/256*176 } else if q_kind == 12 { n_embd/256*144 } else { n_embd/32*34 };
    let qraw_dot: Vec<f64> = (0..q_rows)
        .map(|r| {
            let row = &q_raw[r * qrow_bytes..(r + 1) * qrow_bytes];
            if q_kind == 18 { iq3_row_dot(row, &xq) }
            else if q_kind == 14 { q6k_row_dot(row, &xq) }
            else if q_kind == 13 { q5k_row_dot(row, &xq) }
            else if q_kind == 12 { q4k_row_dot(row, &xq) }
            else { q8_0_row_dot(row, &xq) }
        })
        .collect();
    let qraw32: Vec<f32> = qraw_dot.iter().map(|v| *v as f32).collect();
    let qc = head_clip(&qraw32, Some(&q_clip_w), n_head, hd, cap_q);

    let kv_rows = 1024usize;
    let q8row_kv = n_embd / 32 * 34;
    let krow_bytes = if k_kind == 14 { n_embd/256*210 } else if k_kind == 13 { n_embd/256*176 } else if k_kind == 12 { n_embd/256*144 } else { q8row_kv };
    let kraw64: Vec<f64> = (0..kv_rows)
        .map(|r| {
            let row = &k_raw[r * krow_bytes..(r + 1) * krow_bytes];
            if k_kind == 14 { q6k_row_dot(row, &xk) }
            else if k_kind == 13 { q5k_row_dot(row, &xk) }
            else if k_kind == 12 { q4k_row_dot(row, &xk) }
            else { q8_0_row_dot(row, &xk) }
        })
        .collect();
    let vrow_bytes = if v_kind == 14 { n_embd/256*210 } else if v_kind == 13 { n_embd/256*176 } else if v_kind == 12 { n_embd/256*144 } else { q8row_kv };
    let vraw64: Vec<f64> = (0..kv_rows)
        .map(|r| { let row=&v_raw[r*vrow_bytes..(r+1)*vrow_bytes];
            if v_kind==14 { q6k_row_dot(row,&xv) } else if v_kind==13 { q5k_row_dot(row,&xv) } else if v_kind==12 { q4k_row_dot(row,&xv) } else { q8_0_row_dot(row,&xv) } })
        .collect();
    let kraw32: Vec<f32> = kraw64.iter().map(|v| *v as f32).collect();
    let vraw32: Vec<f32> = vraw64.iter().map(|v| *v as f32).collect();
    let (kconv, vconv) = if is_swa {
        (conv_t0(&kraw32, &k_conv_w, 1.0 / 5.0f32.sqrt()),
         conv_t0(&vraw32, &v_conv_w, 1.0 / 5.0f32.sqrt()))
    } else {
        let dk: Vec<f64> = (0..n_head_kv*4).map(|r| bf16_row_dot(&k_dyn_w.as_ref().unwrap()[r*n_embd*2..(r+1)*n_embd*2], &xk)).collect();
        let dv: Vec<f64> = (0..n_head_kv*4).map(|r| bf16_row_dot(&v_dyn_w.as_ref().unwrap()[r*n_embd*2..(r+1)*n_embd*2], &xv)).collect();
        let mut kc = vec![0.0f32; kv_rows];
        let mut vc = vec![0.0f32; kv_rows];
        for c in 0..kv_rows {
            let head = c / (kv_rows / n_head_kv);
            kc[c] = ((kraw64[c] + k_conv_w[3+4*c] as f64*kraw64[c] + dk[head*4]*kraw64[c]) / 3.0) as f32;
            vc[c] = ((vraw64[c] + v_conv_w[3+4*c] as f64*vraw64[c] + dv[head*4]*vraw64[c]) / 3.0) as f32;
        }
        (kc, vc)
    };
    let kc = head_clip(&kconv, None, n_head_kv, hd, cap_q);
    let vr = rms_head(&vconv, n_head_kv, hd, eps);

    let rel_rows = 384usize;
    let rel_row_bytes = if rel_kind==14 { n_embd/256*210 } else if rel_kind==13 { n_embd/256*176 } else if rel_kind==12 { n_embd/256*144 } else { n_embd/32*34 };
    let rraw64: Vec<f64> = (0..rel_rows)
        .map(|r| {
            let row = &rel_raw[r * rel_row_bytes..(r + 1) * rel_row_bytes];
            if rel_kind==14 { q6k_row_dot(row,&xq) } else if rel_kind==13 { q5k_row_dot(row,&xq) } else if rel_kind==12 { q4k_row_dot(row,&xq) } else { q8_0_row_dot(row,&xq) }
        })
        .collect();
    let rraw32: Vec<f32> = rraw64.iter().map(|v| *v as f32).collect();
    let rc = head_clip(&rraw32, Some(&rel_clip_w), n_head, n_rel, cap_r);

    let sink_row_bytes = n_embd * 2;
    let sink64: Vec<f64> = (0..n_head)
        .map(|h| bf16_row_dot(&sink_raw[h * sink_row_bytes..(h + 1) * sink_row_bytes], &xq))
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
    let q8row = n_embd / 32 * 34;
    let gate_row_bytes = if gate_kind==14 { n_embd/256*210 } else if gate_kind==13 { n_embd/256*176 } else if gate_kind==12 { n_embd/256*144 } else { q8row };
    let gate64: Vec<f64> = (0..q_rows)
        .map(|r| { let row=&gate_raw[r*gate_row_bytes..(r+1)*gate_row_bytes];
            if gate_kind==14 { q6k_row_dot(row,&xq) } else if gate_kind==13 { q5k_row_dot(row,&xq) } else if gate_kind==12 { q4k_row_dot(row,&xq) } else { q8_0_row_dot(row,&xq) } })
        .collect();
    let gated_cpu: Vec<f64> = attn_cpu
        .iter()
        .zip(gate64.iter())
        .map(|(&a, &g)| a * sigmoid(g))
        .collect();
    let o_rows = n_embd;
    let q8row_o = 3072 / 32 * 34;
    let orow_bytes = if o_kind == 14 { 3072/256*210 } else if o_kind == 13 { 3072/256*176 } else if o_kind == 12 { 3072/256*144 } else { q8row_o };
    let gated32: Vec<f32> = gated_cpu.iter().map(|v| *v as f32).collect();
    let o64: Vec<f64> = (0..o_rows)
        .map(|r| { let row=&o_raw[r*orow_bytes..(r+1)*orow_bytes];
            if o_kind==14 { q6k_row_dot(row,&gated32) } else if o_kind==13 { q5k_row_dot(row,&gated32) } else if o_kind==12 { q4k_row_dot(row,&gated32) } else { q8_0_row_dot(row,&gated32) } })
        .collect();
    let o32: Vec<f32> = o64.iter().map(|v| *v as f32).collect();
    let out_cpu = conv_t0(&o32, &post_conv_w, 1.0 / 5.0f32.sqrt());
    let ffn_in_cpu: Vec<f32> = if layer % 6 == 0 {
        out_cpu.clone()
    } else {
        let p = prev_cpu.as_ref().unwrap();
        out_cpu.iter().zip(p.iter()).map(|(&a, &b)| a + b).collect()
    };
    println!(
        "cpu reference: {:.2} s  qrange=[{:.3},{:.3}] krange=[{:.3},{:.3}] out[0..4]={:?}",
        t_ref.elapsed().as_secs_f64(),
        qc.iter().fold(f32::INFINITY, |a, v| a.min(*v)),
        qc.iter().fold(f32::NEG_INFINITY, |a, v| a.max(*v)),
        kc.iter().fold(f32::INFINITY, |a, v| a.min(*v)),
        kc.iter().fold(f32::NEG_INFINITY, |a, v| a.max(*v)),
        &out_cpu[..4]
    );

    // ---- full-layer connection (attention -> depth mix -> MoE -> post conv) ----
    let full_ref = if full {
        let inv5 = 1.0 / 5.0f32.sqrt();
        let ffn_norm_w = read_f32(&gguf, &tn("ffn_norm.weight"))?;
        let resq = read_f32(&gguf, &tn("ffn_res_query.weight"))?;
        let router_w = read_f32(&gguf, &tn("ffn_gate_inp.weight"))?;
        let exp_bias = read_f32(&gguf, &tn("exp_probs_b.bias"))?;
        let gu_scale_all = if gguf.tensor(&tn("ffn_gate_up_exps.scale")).is_some() {
            read_f32(&gguf, &tn("ffn_gate_up_exps.scale"))?
        } else { vec![1.0f32; n_expert] };
        let down_scale_all = if gguf.tensor(&tn("ffn_down_exps.scale")).is_some() {
            read_f32(&gguf, &tn("ffn_down_exps.scale"))?
        } else { vec![1.0f32; n_expert] };
        let ffn_post_w = read_f32(&gguf, &tn("ffn_post_conv.weight"))?;
        let t_gu = gguf.tensor_required(&tn("ffn_gate_up_exps.weight"))?;
        let t_down = gguf.tensor_required(&tn("ffn_down_exps.weight"))?;
        let gu_kind = t_gu.ggml_type;
        let down_kind = t_down.ggml_type;
        if !matches!(gu_kind, 19 | 16 | 17 | 22) || !matches!(down_kind, 42 | 40) {
            bail!("unexpected expert types gu={gu_kind} down={down_kind}");
        }
        let gu_rows = 2 * n_ff;
        let gu_row_bytes = match gu_kind { 19 => 9*50, 16 => 9*66, 17 => 9*74, _ => 9*82 };
        let down_row_bytes = match down_kind { 42 => n_ff/64*18, _ => n_ff/64*36 };
        let mut ffn_in_states = ffn_states_cpu.clone();
        ffn_in_states.push(ffn_in_cpu.clone());
        let dfin = depth_mix_cpu(&ffn_in_states, &resq, 1, 1e-6)
            .pop()
            .unwrap();
        let ffn_ctrl_cpu = if pass_no > 0 {
            Some(control_cpu(&dfin, &msg_cpu[3], &ctrl_wd[3], &ctrl_wg[3], &ctrl_wf[3], 64))
        } else {
            None
        };
        let dfn = rms_norm(ffn_ctrl_cpu.as_ref().unwrap_or(&dfin), &ffn_norm_w, eps);
        let logits: Vec<f64> = (0..n_expert)
            .map(|r| dot_f64(&router_w[r * n_embd..(r + 1) * n_embd], &dfn))
            .collect();
        let sel: Vec<f64> = logits
            .iter()
            .zip(exp_bias.iter())
            .map(|(&l, &b)| sigmoid(l) + b as f64)
            .collect();
        let mut order: Vec<usize> = (0..n_expert).collect();
        order.sort_by(|&a, &b| {
            sel[b].partial_cmp(&sel[a]).unwrap().then(a.cmp(&b))
        });
        let ids: Vec<usize> = order[..n_used].to_vec();
        let margin = sel[order[n_used - 1]] - sel[order[n_used]];
        let raw_w: Vec<f64> = ids.iter().map(|&i| sigmoid(logits[i])).collect();
        let sum_w: f64 = raw_w.iter().sum();
        let weights: Vec<f32> = raw_w
            .iter()
            .map(|v| (v / sum_w * w_scale as f64) as f32)
            .collect();
        let gu_scale: Vec<f32> = ids.iter().map(|&id| gu_scale_all[id]).collect();
        let down_scale: Vec<f32> = ids.iter().map(|&id| down_scale_all[id]).collect();
        let mut gu_raw = Vec::new();
        let mut gateup = vec![0.0f64; n_used * gu_rows];
        for (e, &id) in ids.iter().enumerate() {
            let raw = gguf.read_rows(t_gu, id as u64 * gu_rows as u64, gu_rows as u64)?;
            for r in 0..gu_rows {
                let row = &raw[r * gu_row_bytes..(r + 1) * gu_row_bytes];
                gateup[e * gu_rows + r] = if gu_kind == 19 {
                    iq1s_row_dot(row, &dfn)
                } else {
                    iq2_row_ref(gu_kind, row, &dfn)
                };
            }
            gu_raw.extend_from_slice(&raw);
        }
        let mut act = vec![0.0f64; n_used * n_ff];
        for e in 0..n_used {
            let sc = gu_scale[e] as f64;
            for j in 0..n_ff {
                let g = gateup[e * gu_rows + j] * sc;
                let u = gateup[e * gu_rows + n_ff + j] * sc;
                let a = situ_beta * (g / situ_beta).tanh() * sigmoid(g);
                act[e * n_ff + j] = a * (situ_lb * (u / situ_lb).tanh());
            }
        }
        let mut down_raw = Vec::new();
        let mut down = vec![0.0f64; n_used * n_embd];
        for (e, &id) in ids.iter().enumerate() {
            let raw = gguf.read_rows(t_down, id as u64 * n_embd as u64, n_embd as u64)?;
            let xact: Vec<f32> = act[e * n_ff..(e + 1) * n_ff]
                .iter()
                .map(|v| *v as f32)
                .collect();
            for r in 0..n_embd {
                let row = &raw[r * down_row_bytes..(r + 1) * down_row_bytes];
                down[e * n_embd + r] = if down_kind == 42 {
                    q2_0_row_dot(row, &xact)
                } else {
                    nvfp4_row_dot(row, &xact)
                };
            }
            down_raw.extend_from_slice(&raw);
        }
        let eff_w: Vec<f32> = weights
            .iter()
            .zip(down_scale.iter())
            .map(|(&w, &s)| w * s)
            .collect();
        let mut moe = vec![0.0f64; n_embd];
        for c in 0..n_embd {
            for e in 0..n_used {
                moe[c] += eff_w[e] as f64 * down[e * n_embd + c];
            }
        }
        let moe32: Vec<f32> = moe.iter().map(|v| *v as f32).collect();
        let moe2 = conv_t0(&moe32, &ffn_post_w, inv5);
        let layer: Vec<f32> = ffn_in_cpu.iter().zip(moe2.iter()).map(|(&a, &b)| a + b).collect();
        println!(
            "full cpu ref: ids={:?} margin8-9={:.3e} weights={:?} layer[0..4]={:?} ({:.2} s)",
            ids,
            margin,
            weights,
            &layer[..4],
            t_ref.elapsed().as_secs_f64()
        );
        Some(FullRef {
            ffn_norm_w,
            resq,
            router_w,
            exp_bias,
            ffn_post_w,
            gu_scale,
            down_scale,
            gu_scale_all,
            down_scale_all,
            eff_w,
            gu_raw,
            down_raw,
            gu_kind,
            down_kind,
            ids,
            dfin,
            dfn,
            ffn_ctrl: ffn_ctrl_cpu,
            logits,
            gateup,
            act,
            down,
            moe,
            moe2,
            layer,
        })
    } else {
        None
    };

    // ---- GPU ----
    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let nwords = |n: usize| (n * 4) as u64;

    let dx0 = mk(nwords(n_embd))?;
    let d_attn_in = mk(nwords(n_embd))?;
    let d_k_in = mk(nwords(n_embd))?;
    let d_v_in = mk(nwords(n_embd))?;
    let d_prev = mk(nwords(n_embd))?;
    let mix_n = if is_swa { n_embd } else { 3 * n_embd };
    let d_attn_resq = mk(nwords(mix_n))?;
    let n_states = 1 + extras_gpu.len() + 1;
    let d_states = mk((n_states * n_embd * 4) as u64)?;
    let d_mix3 = mk(nwords(3*n_embd))?;
    let d_normw_q = mk(nwords(n_embd))?;
    let d_normw_k = mk(nwords(n_embd))?;
    let d_normw_v = mk(nwords(n_embd))?;
    let dqin = mk(nwords(n_embd))?;
    let dkin = mk(nwords(n_embd))?;
    let dvin = mk(nwords(n_embd))?;
    let q_words: Vec<u32> = if q_kind == 18 {
        repack_iq3(&q_raw)
    } else if q_kind == 14 {
        to_words(repack_q6k(&q_raw))
    } else if q_kind == 13 || q_kind == 12 {
        q_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    } else {
        to_words(repack_q8_0(&q_raw))
    };
    let dq_w = mk((q_words.len() * 4) as u64)?;
    let k_words: Vec<u32> = if k_kind == 14 {
        to_words(repack_q6k(&k_raw))
    } else if k_kind == 13 || k_kind == 12 {
        k_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    } else {
        to_words(repack_q8_0(&k_raw))
    };
    let dk_w = mk((k_words.len() * 4) as u64)?;
    let v_words: Vec<u32> = if v_kind == 14 { to_words(repack_q6k(&v_raw)) } else if v_kind == 13 || v_kind == 12 { v_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&v_raw)) };
    let dv_w = mk((v_words.len() * 4) as u64)?;
    let gate_words: Vec<u32> = if gate_kind==14 { to_words(repack_q6k(&gate_raw)) } else if gate_kind==13 || gate_kind==12 { gate_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&gate_raw)) };
    let dgate_w = mk((gate_words.len() * 4) as u64)?;
    let rel_words: Vec<u32> = if rel_kind==14 { to_words(repack_q6k(&rel_raw)) } else if rel_kind==13 || rel_kind==12 { rel_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&rel_raw)) };
    let drel_w = mk((rel_words.len() * 4) as u64)?;
    let o_words: Vec<u32> = if o_kind == 14 { to_words(repack_q6k(&o_raw)) } else if o_kind == 13 || o_kind == 12 { o_raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() } else { to_words(repack_q8_0(&o_raw)) };
    let do_w = mk((o_words.len() * 4) as u64)?;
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
    let ddynk_w = mk(k_dyn_w.as_ref().map(|r| r.len() as u64).unwrap_or(64))?;
    let ddynv_w = mk(v_dyn_w.as_ref().map(|r| r.len() as u64).unwrap_or(64))?;
    let ddynk = mk(nwords(n_head_kv*4))?;
    let ddynv = mk(nwords(n_head_kv*4))?;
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
    let d_ffn_in = mk(nwords(n_embd))?;

    let mut d_msg_states: Option<gpu::Buf> = None;
    let mut d_msg_query: Option<gpu::Buf> = None;
    let mut d_msg: Option<gpu::Buf> = None;
    let mut d_msg_rows: Vec<gpu::Buf> = Vec::new();
    let mut d_cat: Vec<gpu::Buf> = Vec::new();
    let mut d_ctrl_gate: Vec<gpu::Buf> = Vec::new();
    let mut d_ctrl_down: Vec<gpu::Buf> = Vec::new();
    let mut d_ctrl_gain: Vec<gpu::Buf> = Vec::new();
    let mut d_ctrl_forget: Vec<gpu::Buf> = Vec::new();
    let mut d_ctrl_out: Vec<gpu::Buf> = Vec::new();
    let mut d_ctrl_wd: Vec<gpu::Buf> = Vec::new();
    let mut d_ctrl_wg: Vec<gpu::Buf> = Vec::new();
    let mut d_ctrl_wf: Vec<gpu::Buf> = Vec::new();
    if pass_no > 0 {
        let nmsg = msg_states_gpu.len();
        d_msg_states = Some(mk((nmsg * n_embd * 4) as u64)?);
        d_msg_query = Some(mk((4 * n_embd * 4) as u64)?);
        d_msg = Some(mk((4 * n_embd * 4) as u64)?);
        for _ in 0..4 {
            d_msg_rows.push(mk(nwords(n_embd))?);
            d_cat.push(mk((2 * n_embd * 4) as u64)?);
            d_ctrl_gate.push(mk((2 * n_embd * 4) as u64)?);
            d_ctrl_down.push(mk(64 * 4)?);
            d_ctrl_gain.push(mk(nwords(n_embd))?);
            d_ctrl_forget.push(mk(nwords(n_embd))?);
            d_ctrl_out.push(mk(nwords(n_embd))?);
            d_ctrl_wd.push(mk((2 * n_embd * 64 * 4) as u64)?);
            d_ctrl_wg.push(mk((64 * n_embd * 4) as u64)?);
            d_ctrl_wf.push(mk((64 * n_embd * 4) as u64)?);
        }
    }

    gpu.upload(&dx0, &f32_bytes(&x0))?;
    if let Some(p) = &prev_gpu { gpu.upload(&d_prev, &f32_bytes(p))?; }
    if let Some(rq) = &attn_resq { gpu.upload(&d_attn_resq, &f32_bytes(rq))?; }
    if layer > 0 {
        let mut st = x0.clone();
        for e in &extras_gpu { st.extend_from_slice(e); }
        st.extend_from_slice(prev_gpu.as_ref().unwrap());
        gpu.upload(&d_states, &f32_bytes(&st))?;
    }
    gpu.upload(&d_normw_q, &f32_bytes(&norm_q))?;
    gpu.upload(&d_normw_k, &f32_bytes(&norm_k))?;
    gpu.upload(&d_normw_v, &f32_bytes(&norm_v))?;
    gpu.upload(&dq_w, bytemuck::cast_slice(&q_words))?;
    gpu.upload(&dk_w, bytemuck::cast_slice(&k_words))?;
    gpu.upload(&dv_w, bytemuck::cast_slice(&v_words))?;
    gpu.upload(&dgate_w, bytemuck::cast_slice(&gate_words))?;
    gpu.upload(&drel_w, bytemuck::cast_slice(&rel_words))?;
    gpu.upload(&do_w, bytemuck::cast_slice(&o_words))?;
    gpu.upload(&dsink_w, &sink_raw)?;
    gpu.upload(&d_qclip, &f32_bytes(&q_clip_w))?;
    gpu.upload(&d_ones, &f32_bytes(&vec![1.0f32; kv_rows]))?;
    gpu.upload(&d_rclip, &f32_bytes(&rel_clip_w))?;
    gpu.upload(&d_kconv_w, &f32_bytes(&k_conv_w))?;
    if let Some(r) = &k_dyn_w { gpu.upload(&ddynk_w, r)?; }
    if let Some(r) = &v_dyn_w { gpu.upload(&ddynv_w, r)?; }
    gpu.upload(&d_vconv_w, &f32_bytes(&v_conv_w))?;
    gpu.upload(&d_post_w, &f32_bytes(&post_conv_w))?;
    gpu.upload(&d_relbias, &f32_bytes(&rel_bias[..n_rel]))?;
    if pass_no > 0 {
        let mut st = Vec::with_capacity(msg_states_gpu.len() * n_embd);
        for s in &msg_states_gpu { st.extend_from_slice(s); }
        gpu.upload(d_msg_states.as_ref().unwrap(), &f32_bytes(&st))?;
        gpu.upload(d_msg_query.as_ref().unwrap(), &f32_bytes(msg_weights.as_ref().unwrap()))?;
        for j in 0..4 {
            gpu.upload(&d_ctrl_wd[j], &f32_bytes(&ctrl_wd[j]))?;
            gpu.upload(&d_ctrl_wg[j], &f32_bytes(&ctrl_wg[j]))?;
            gpu.upload(&d_ctrl_wf[j], &f32_bytes(&ctrl_wf[j]))?;
        }
    }

    let p_attn_mix = gpu.pipe(DEPTH_MIX_SPV, 4, 12)?;
    let p_mix_gen = gpu.pipe(GENERAL_MIX_SPV, 3, 20)?;
    let p_norm_q = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    let p_norm_k = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    let p_norm_v = gpu.pipe(RMSNORM_SPV, 3, 8)?;
    let p_q = gpu.pipe(if q_kind == 18 { IQ3XXS_GEMV_SPV } else if q_kind == 14 { Q6_K_GEMV_SPV } else if q_kind == 13 { Q5_K_GEMV_SPV } else if q_kind == 12 { Q4_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, if q_kind == 18 { 5 } else { 3 }, 8)?;
    let dgrid_iq3 = mk((256*4) as u64)?;
    let dsigns_iq3 = mk(128)?;
    gpu.upload(&dgrid_iq3, bytemuck::cast_slice(&iq3_table::IQ3XXS_GRID))?;
    gpu.upload(&dsigns_iq3, &iq2_tables::KSIGNS_IQ2XS)?;
    let p_k = gpu.pipe(if k_kind == 14 { Q6_K_GEMV_SPV } else if k_kind == 13 { Q5_K_GEMV_SPV } else if k_kind == 12 { Q4_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, 3, 8)?;
    let p_v = gpu.pipe(if v_kind == 14 { Q6_K_GEMV_SPV } else if v_kind == 13 { Q5_K_GEMV_SPV } else if v_kind == 12 { Q4_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, 3, 8)?;
    let p_r = gpu.pipe(if rel_kind==14 { Q6_K_GEMV_SPV } else if rel_kind==13 { Q5_K_GEMV_SPV } else if rel_kind==12 { Q4_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, 3, 8)?;
    let p_o = gpu.pipe(if o_kind == 14 { Q6_K_GEMV_SPV } else if o_kind == 13 { Q5_K_GEMV_SPV } else if o_kind == 12 { Q4_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, 3, 8)?;
    let p_gate = gpu.pipe(if gate_kind==14 { Q6_K_GEMV_SPV } else if gate_kind==13 { Q5_K_GEMV_SPV } else if gate_kind==12 { Q4_K_GEMV_SPV } else { Q8_0_GEMV_SPV }, 3, 8)?;
    let p_bf16 = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    let p_qclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    let p_kclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    let p_vrms = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    let p_rclip = gpu.pipe(HEAD_NORM_SPV, 3, 20)?;
    let p_kconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    let p_vconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    let p_dynk = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    let p_dynv = gpu.pipe(BF16_GEMV_SPV, 3, 8)?;
    let p_kconvg = gpu.pipe(CONV_T0_DYN_SPV, 4, 12)?;
    let p_vconvg = gpu.pipe(CONV_T0_DYN_SPV, 4, 12)?;
    let p_postconv = gpu.pipe(CONV_T0_SPV, 3, 8)?;
    let p_q4k = gpu.pipe(Q4_BUILD_SPV, 2, 4)?;
    let p_q4v = gpu.pipe(Q4_BUILD_SPV, 2, 4)?;
    let p_relbias = gpu.pipe(REL_BIAS_SPV, 4, 8)?;
    let p_attn = gpu.pipe(ATTN_T0_SPV, 5, 16)?;
    let p_sigmul = gpu.pipe(SIGMOID_MUL_SPV, 3, 4)?;
    let p_ffnadd = gpu.pipe(ADD_SPV, 3, 4)?;
    gpu.bind(&p_ffnadd, &[&d_prev, &dout, &d_ffn_in]);
    let p_msgmix = if pass_no > 0 { Some(gpu.pipe(GENERAL_MIX_SPV, 3, 20)?) } else { None };
    if let Some(p) = &p_msgmix {
        gpu.bind(p, &[d_msg_states.as_ref().unwrap(), d_msg_query.as_ref().unwrap(), d_msg.as_ref().unwrap()]);
    }
    let mut p_ctrl: Vec<CtrlPipes> = Vec::new();
    if pass_no > 0 {
        for j in 0..3 {
            let p_rms = gpu.pipe(RMS_ROWS_SPV, 2, 8)?;
            let p_down = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
            let p_gain = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
            let p_forget = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
            let p_apply = gpu.pipe(CONTROL_APPLY_SPV, 5, 4)?;
            gpu.bind(&p_rms, &[&d_cat[j], &d_ctrl_gate[j]]);
            gpu.bind(&p_down, &[&d_ctrl_wd[j], &d_ctrl_gate[j], &d_ctrl_down[j]]);
            gpu.bind(&p_gain, &[&d_ctrl_wg[j], &d_ctrl_down[j], &d_ctrl_gain[j]]);
            gpu.bind(&p_forget, &[&d_ctrl_wf[j], &d_ctrl_down[j], &d_ctrl_forget[j]]);
            let cur_src = if is_swa || j == 0 { &d_attn_in } else if j == 1 { &d_k_in } else { &d_v_in };
            gpu.bind(&p_apply, &[cur_src, &d_msg_rows[j], &d_ctrl_gain[j], &d_ctrl_forget[j], &d_ctrl_out[j]]);
            p_ctrl.push(CtrlPipes { p_rms, p_down, p_gain, p_forget, p_apply });
        }
    }

    if layer > 0 {
        if is_swa && extras_gpu.is_empty() {
            gpu.bind(&p_attn_mix, &[&dx0, &d_prev, &d_attn_resq, &d_attn_in]);
        } else {
            gpu.bind(&p_mix_gen, &[&d_states, &d_attn_resq, &d_mix3]);
        }
    }
    if is_swa && pass_no == 0 {
        gpu.bind(&p_norm_q, &[&d_attn_in, &d_normw_q, &dqin]);
        gpu.bind(&p_norm_k, &[&d_attn_in, &d_normw_k, &dkin]);
        gpu.bind(&p_norm_v, &[&d_attn_in, &d_normw_v, &dvin]);
    } else if pass_no == 0 {
        gpu.bind(&p_norm_q, &[&d_attn_in, &d_normw_q, &dqin]);
        gpu.bind(&p_norm_k, &[&d_k_in, &d_normw_k, &dkin]);
        gpu.bind(&p_norm_v, &[&d_v_in, &d_normw_v, &dvin]);
    } else {
        gpu.bind(&p_norm_q, &[&d_ctrl_out[0], &d_normw_q, &dqin]);
        gpu.bind(&p_norm_k, &[&d_ctrl_out[1], &d_normw_k, &dkin]);
        gpu.bind(&p_norm_v, &[&d_ctrl_out[2], &d_normw_v, &dvin]);
    }
    if q_kind == 18 { gpu.bind(&p_q, &[&dq_w, &dgrid_iq3, &dsigns_iq3, &dqin, &dq]); }
    else { gpu.bind(&p_q, &[&dq_w, &dqin, &dq]); }
    gpu.bind(&p_k, &[&dk_w, &dkin, &dk]);
    gpu.bind(&p_v, &[&dv_w, &dvin, &dv]);
    gpu.bind(&p_r, &[&drel_w, &dqin, &dr]);
    gpu.bind(&p_o, &[&do_w, &dgated, &d_o]);
    gpu.bind(&p_gate, &[&dgate_w, &dqin, &dgate]);
    gpu.bind(&p_bf16, &[&dsink_w, &dqin, &dsink]);
    gpu.bind(&p_qclip, &[&dq, &d_qclip, &dqc]);
    gpu.bind(&p_kclip, &[&dkconv, &d_ones, &dkc]);
    gpu.bind(&p_vrms, &[&dvconv, &d_ones, &dvr]);
    gpu.bind(&p_rclip, &[&dr, &d_rclip, &drc]);
    gpu.bind(&p_kconv, &[&dk, &d_kconv_w, &dkconv]);
    gpu.bind(&p_vconv, &[&dv, &d_vconv_w, &dvconv]);
    gpu.bind(&p_dynk, &[&ddynk_w, &dkin, &ddynk]);
    gpu.bind(&p_dynv, &[&ddynv_w, &dvin, &ddynv]);
    gpu.bind(&p_kconvg, &[&dk, &d_kconv_w, &ddynk, &dkconv]);
    gpu.bind(&p_vconvg, &[&dv, &d_vconv_w, &ddynv, &dvconv]);
    gpu.bind(&p_postconv, &[&d_o, &d_post_w, &dout]);
    gpu.bind(&p_q4k, &[&dkc, &dkcache]);
    gpu.bind(&p_q4v, &[&dvr, &dvcache]);
    gpu.bind(&p_relbias, &[&d_relbias, &drc, &dsink, &dbias]);
    gpu.bind(&p_attn, &[&dqc, &dkcache, &dvcache, &dbias, &dattn]);
    gpu.bind(&p_sigmul, &[&dattn, &dgate, &dgated]);

    let full_gpu = if let Some(fr) = full_ref.as_ref() {
        let dffn_w = mk(nwords(n_embd))?;
        let dresq = mk(nwords(n_embd))?;
        let drouter = mk(nwords(n_expert * n_embd))?;
        let dgrid = mk((IQ1S_GRID.len() * 8) as u64)?;
        let dgrid_xxs = mk((256 * 8) as u64)?;
        let dgrid_xs = mk((512 * 8) as u64)?;
        let dgrid_s = mk((1024 * 8) as u64)?;
        let dsigns = mk(128)?;
        let full_gu_raw = if gpu_route { gguf.read_tensor(gguf.tensor_required(&tn("ffn_gate_up_exps.weight"))?)? } else { Vec::new() };
        let full_down_raw = if gpu_route { gguf.read_tensor(gguf.tensor_required(&tn("ffn_down_exps.weight"))?)? } else { Vec::new() };
        let gu_src = if gpu_route { &full_gu_raw } else { &fr.gu_raw };
        let down_src = if gpu_route { &full_down_raw } else { &fr.down_raw };
        let gu_words: Vec<u32> = match fr.gu_kind {
            19 => to_words(repack_iq1s(gu_src)),
            16 => repack_iq2(gu_src, 66, 17),
            17 => repack_iq2(gu_src, 74, 19),
            _ => repack_iq2(gu_src, 82, 21),
        };
        let dgu_w = mk((gu_words.len() * 4) as u64)?;
        let dgu_y = mk(nwords(n_used * 2 * n_ff))?;
        let dact = mk(nwords(n_used * n_ff))?;
        let down_words: Vec<u32> = match fr.down_kind {
            42 => to_words(repack_q2_0(down_src)),
            _ => down_src.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect(),
        };
        let ddown_w = mk((down_words.len() * 4) as u64)?;
        let ddown_y = mk(nwords(n_used * n_embd))?;
        let dweights = mk(nwords(n_used))?;
        let dgu_scale = mk(nwords(n_used))?;
        let dexp_bias = mk(nwords(n_expert))?;
        let dgu_scale_all = mk(nwords(n_expert))?;
        let ddown_scale_all = mk(nwords(n_expert))?;
        let dids = mk((n_used * 4) as u64)?;
        let deff_w = mk(nwords(n_used))?;
        let dgu_w_sel = mk(nwords(n_used))?;
        let dffn_post = mk(nwords(fr.ffn_post_w.len()))?;
        let dfin = mk(nwords(n_embd))?;
        let dfn = mk(nwords(n_embd))?;
        let dlogits = mk(nwords(n_expert))?;
        let dmoe = mk(nwords(n_embd))?;
        let dmoe2 = mk(nwords(n_embd))?;
        let dlayer = mk(nwords(n_embd))?;
        let n_ffn_states = ffn_states_cpu.len() + 1;
        let dffn_states = mk((n_ffn_states * n_embd * 4) as u64)?;
        let mut ffn_host = Vec::with_capacity(n_ffn_states * n_embd);
        for s in &ffn_states_cpu { ffn_host.extend_from_slice(s); }
        ffn_host.extend(std::iter::repeat(0.0f32).take(n_embd));
        let grid_bytes: Vec<u8> =
            IQ1S_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.upload(&dffn_w, &f32_bytes(&fr.ffn_norm_w))?;
        gpu.upload(&dresq, &f32_bytes(&fr.resq))?;
        gpu.upload(&drouter, &f32_bytes(&fr.router_w))?;
        gpu.upload(&dgrid, &grid_bytes)?;
        gpu.upload(&dgrid_xxs, bytemuck::cast_slice(&iq2_tables::IQ2XXS_GRID))?;
        gpu.upload(&dgrid_xs, bytemuck::cast_slice(&iq2_tables::IQ2XS_GRID))?;
        gpu.upload(&dgrid_s, bytemuck::cast_slice(&iq2_tables::IQ2S_GRID))?;
        gpu.upload(&dsigns, &iq2_tables::KSIGNS_IQ2XS)?;
        gpu.upload(&dgu_w, bytemuck::cast_slice(&gu_words))?;
        gpu.upload(&ddown_w, bytemuck::cast_slice(&down_words))?;
        gpu.upload(&dweights, &f32_bytes(&fr.eff_w))?;
        gpu.upload(&dgu_scale, &f32_bytes(&fr.gu_scale))?;
        gpu.upload(&dexp_bias, &f32_bytes(&fr.exp_bias))?;
        gpu.upload(&dgu_scale_all, &f32_bytes(&fr.gu_scale_all))?;
        gpu.upload(&ddown_scale_all, &f32_bytes(&fr.down_scale_all))?;
        gpu.upload(&dffn_post, &f32_bytes(&fr.ffn_post_w))?;
        gpu.upload(&dffn_states, &f32_bytes(&ffn_host))?;

        let p_depth = gpu.pipe(DEPTH_MIX_SPV, 4, 12)?;
        let p_ffnmix = gpu.pipe(GENERAL_MIX_SPV, 3, 20)?;
        let p_ffnnorm = gpu.pipe(RMSNORM_SPV, 3, 8)?;
        let p_router = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
        let p_iq1s = gpu.pipe(IQ1S_GEMV_SPV, 4, 8)?;
        let p_iq2xxs = gpu.pipe(IQ2XXS_GEMV_SPV, 5, 8)?;
        let p_iq2xs = gpu.pipe(IQ2XS_GEMV_SPV, 5, 8)?;
        let p_iq2s = gpu.pipe(IQ2S_GEMV_SPV, 5, 8)?;
        let p_situ = gpu.pipe(SITU_SPV, 3, 20)?;
        let p_q2 = gpu.pipe(Q2_0_GEMV_OFF_SPV, 3, 20)?;
        let p_nvfp4 = gpu.pipe(NVFP4_OFF_SPV, 3, 20)?;
        let p_wsum = gpu.pipe(WEIGHTED_SUM_SPV, 3, 8)?;
        let p_ffnpost = gpu.pipe(CONV_T0_SPV, 3, 8)?;
        let p_add = gpu.pipe(ADD_SPV, 3, 4)?;
        let p_route = gpu.pipe(ROUTER_SPV, 7, 12)?;
        let p_iq1s_dyn = if gpu_route && fr.gu_kind == 19 { Some(gpu.pipe(IQ1S_DYN_SPV, 5, 16)?) } else { None };
        let p_q2_dyn = if gpu_route && fr.down_kind == 42 { Some(gpu.pipe(Q2_0_DYN_SPV, 4, 16)?) } else { None };
        let p_iq2xxs_dyn = if gpu_route && fr.gu_kind == 16 { Some(gpu.pipe(IQ2XXS_DYN_SPV, 6, 16)?) } else { None };
        let p_iq2xs_dyn = if gpu_route && fr.gu_kind == 17 { Some(gpu.pipe(IQ2XS_DYN_SPV, 6, 16)?) } else { None };
        let p_iq2s_dyn = if gpu_route && fr.gu_kind == 22 { Some(gpu.pipe(IQ2S_DYN_SPV, 6, 16)?) } else { None };
        let p_nvfp4_dyn = if gpu_route && fr.down_kind == 40 { Some(gpu.pipe(NVFP4_DYN_SPV, 4, 16)?) } else { None };

        gpu.bind(&p_depth, &[&dx0, &dout, &dresq, &dfin]);
        gpu.bind(&p_ffnmix, &[&dffn_states, &dresq, &dfin]);
        let ffn_norm_src = if pass_no > 0 { &d_ctrl_out[3] } else { &dfin };
        gpu.bind(&p_ffnnorm, &[ffn_norm_src, &dffn_w, &dfn]);
        gpu.bind(&p_router, &[&drouter, &dfn, &dlogits]);
        gpu.bind(&p_route, &[&dlogits, &dexp_bias, &dgu_scale_all, &ddown_scale_all, &dids, &deff_w, &dgu_w_sel]);
        gpu.bind(&p_iq1s, &[&dgu_w, &dgrid, &dfn, &dgu_y]);
        gpu.bind(&p_iq2xxs, &[&dgu_w, &dgrid_xxs, &dsigns, &dfn, &dgu_y]);
        gpu.bind(&p_iq2xs, &[&dgu_w, &dgrid_xs, &dsigns, &dfn, &dgu_y]);
        gpu.bind(&p_iq2s, &[&dgu_w, &dgrid_s, &dsigns, &dfn, &dgu_y]);
        if let Some(p) = &p_iq1s_dyn { gpu.bind(p, &[&dgu_w, &dgrid, &dfn, &dgu_y, &dids]); }
        if let Some(p) = &p_iq2xxs_dyn { gpu.bind(p, &[&dgu_w, &dgrid_xxs, &dsigns, &dfn, &dgu_y, &dids]); }
        if let Some(p) = &p_iq2xs_dyn { gpu.bind(p, &[&dgu_w, &dgrid_xs, &dsigns, &dfn, &dgu_y, &dids]); }
        if let Some(p) = &p_iq2s_dyn { gpu.bind(p, &[&dgu_w, &dgrid_s, &dsigns, &dfn, &dgu_y, &dids]); }
        if let Some(p) = &p_q2_dyn { gpu.bind(p, &[&ddown_w, &dact, &ddown_y, &dids]); }
        if let Some(p) = &p_nvfp4_dyn { gpu.bind(p, &[&ddown_w, &dact, &ddown_y, &dids]); }
        let situ_scale = if gpu_route { &dgu_w_sel } else { &dgu_scale };
        gpu.bind(&p_situ, &[&dgu_y, &dact, situ_scale]);
        gpu.bind(&p_q2, &[&ddown_w, &dact, &ddown_y]);
        gpu.bind(&p_nvfp4, &[&ddown_w, &dact, &ddown_y]);
        let wsum_w = if gpu_route { &deff_w } else { &dweights };
        gpu.bind(&p_wsum, &[wsum_w, &ddown_y, &dmoe]);
        gpu.bind(&p_ffnpost, &[&dmoe, &dffn_post, &dmoe2]);
        gpu.bind(&p_add, &[&d_ffn_in, &dmoe2, &dlayer]);

        Some(FullGpu {
            dfin,
            dfn,
            dlogits,
            dgu_y,
            dact,
            ddown_y,
            dmoe,
            dmoe2,
            dlayer,
            dffn_states,
            n_ffn_states,
            dids,
            deff_w,
            dgu_w_sel,
            p_route,
            gpu_route,
            p_iq1s_dyn,
            p_q2_dyn,
            p_iq2xxs_dyn,
            p_iq2xs_dyn,
            p_iq2s_dyn,
            p_nvfp4_dyn,
            p_depth,
            p_ffnmix,
            p_ffnnorm,
            p_router,
            p_iq1s,
            p_iq2xxs,
            p_iq2xs,
            p_iq2s,
            p_situ,
            p_q2,
            p_nvfp4,
            gu_kind: fr.gu_kind,
            down_kind: fr.down_kind,
            p_wsum,
            p_ffnpost,
            p_add,
        })
    } else {
        None
    };
    let p_ctrl_ffn = if pass_no > 0 {
        let f = full_gpu.as_ref().unwrap();
        let p_rms = gpu.pipe(RMS_ROWS_SPV, 2, 8)?;
        let p_down = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
        let p_gain = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
        let p_forget = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
        let p_apply = gpu.pipe(CONTROL_APPLY_SPV, 5, 4)?;
        gpu.bind(&p_rms, &[&d_cat[3], &d_ctrl_gate[3]]);
        gpu.bind(&p_down, &[&d_ctrl_wd[3], &d_ctrl_gate[3], &d_ctrl_down[3]]);
        gpu.bind(&p_gain, &[&d_ctrl_wg[3], &d_ctrl_down[3], &d_ctrl_gain[3]]);
        gpu.bind(&p_forget, &[&d_ctrl_wf[3], &d_ctrl_down[3], &d_ctrl_forget[3]]);
        gpu.bind(&p_apply, &[&f.dfin, &d_msg_rows[3], &d_ctrl_gain[3], &d_ctrl_forget[3], &d_ctrl_out[3]]);
        Some(CtrlPipes { p_rms, p_down, p_gain, p_forget, p_apply })
    } else {
        None
    };
    println!("pipelines: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);

    let t_gpu = Instant::now();
    gpu.run(|cmd| {
        let one = (1, 1, 1);
        if let Some(p) = &p_msgmix {
            gpu.dispatch(
                cmd,
                p,
                bytemuck::bytes_of(&GeneralMixPush {
                    n: n_embd as u32,
                    n_states: msg_states_gpu.len() as u32,
                    n_queries: 4,
                    eps: 1e-6,
                    scale: 1.0 / (n_embd as f32).sqrt(),
                }),
                (4, 1, 1),
            );
            gpu.barrier(cmd);
            for j in 0..4 {
                gpu.cmd_copy(
                    cmd,
                    d_msg.as_ref().unwrap(),
                    (j * n_embd * 4) as u64,
                    &d_msg_rows[j],
                    0,
                    (n_embd * 4) as u64,
                );
            }
            gpu.barrier(cmd);
        }
        if layer == 0 {
            gpu.cmd_copy(cmd, &dx0, 0, &d_attn_in, 0, (n_embd*4) as u64);
            gpu.barrier(cmd);
        } else if is_swa && extras_gpu.is_empty() {
            gpu.dispatch(
                cmd,
                &p_attn_mix,
                bytemuck::bytes_of(&DepthPush { n: n_embd as u32, eps: 1e-6, scale: 1.0 / (n_embd as f32).sqrt() }),
                one,
            );
            gpu.barrier(cmd);
        } else {
            gpu.dispatch(
                cmd,
                &p_mix_gen,
                bytemuck::bytes_of(&GeneralMixPush {
                    n: n_embd as u32,
                    n_states: n_states as u32,
                    n_queries: nq as u32,
                    eps: 1e-6,
                    scale: 1.0 / (n_embd as f32).sqrt(),
                }),
                (nq as u32, 1, 1),
            );
            gpu.barrier(cmd);
            gpu.cmd_copy(cmd, &d_mix3, 0, &d_attn_in, 0, (n_embd*4) as u64);
            if nq > 1 {
                gpu.cmd_copy(cmd, &d_mix3, (n_embd*4) as u64, &d_k_in, 0, (n_embd*4) as u64);
                gpu.cmd_copy(cmd, &d_mix3, (2*n_embd*4) as u64, &d_v_in, 0, (n_embd*4) as u64);
            }
            gpu.barrier(cmd);
        }
        if pass_no > 0 {
            for j in 0..3 {
                let cur_src = if is_swa || j == 0 { &d_attn_in } else if j == 1 { &d_k_in } else { &d_v_in };
                gpu.cmd_copy(cmd, cur_src, 0, &d_cat[j], 0, (n_embd * 4) as u64);
                gpu.cmd_copy(cmd, &d_msg_rows[j], 0, &d_cat[j], (n_embd * 4) as u64, (n_embd * 4) as u64);
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p_ctrl[j].p_rms, bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps: 1e-6 }), (2, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p_ctrl[j].p_down, bytemuck::bytes_of(&GemvPush { n_rows: 64, n_blocks: (2 * n_embd) as u32 }), (64, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p_ctrl[j].p_gain, bytemuck::bytes_of(&GemvPush { n_rows: n_embd as u32, n_blocks: 64 }), (n_embd as u32, 1, 1));
                gpu.dispatch(cmd, &p_ctrl[j].p_forget, bytemuck::bytes_of(&GemvPush { n_rows: n_embd as u32, n_blocks: 64 }), (n_embd as u32, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p_ctrl[j].p_apply, bytemuck::bytes_of(&StorePush { n: n_embd as u32 }), ((n_embd as u32 + 63) / 64, 1, 1));
                gpu.barrier(cmd);
            }
        }
        gpu.dispatch(cmd, &p_norm_q, bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }), one);
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &p_norm_k, bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }), one);
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &p_norm_v, bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }), one);
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_q,
            bytemuck::bytes_of(&GemvPush { n_rows: q_rows as u32, n_blocks: if q_kind == 8 { 72 } else { 9 } }),
            (q_rows as u32, 1, 1),
        );
        gpu.barrier(cmd);
        for (p, rows, blocks) in [
            (&p_k, 1024u32, if k_kind == 8 { 72 } else { 9 }),
            (&p_v, 1024u32, if v_kind == 8 { 72 } else { 9 }),
            (&p_r, 384u32, if rel_kind == 8 { 72 } else { 9 }),
        ] {
            gpu.dispatch(
                cmd,
                p,
                bytemuck::bytes_of(&GemvPush { n_rows: rows, n_blocks: blocks }),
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
        if is_swa {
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
        } else {
            gpu.dispatch(
                cmd,
                &p_dynk,
                bytemuck::bytes_of(&GemvPush { n_rows: (n_head_kv*4) as u32, n_blocks: n_embd as u32 }),
                ((n_head_kv*4) as u32, 1, 1),
            );
            gpu.dispatch(
                cmd,
                &p_dynv,
                bytemuck::bytes_of(&GemvPush { n_rows: (n_head_kv*4) as u32, n_blocks: n_embd as u32 }),
                ((n_head_kv*4) as u32, 1, 1),
            );
            gpu.barrier(cmd);
            gpu.dispatch(
                cmd,
                &p_kconvg,
                bytemuck::bytes_of(&ConvDynPush { n: kv_rows as u32, n_heads: n_head_kv as u32, inv_scale: 1.0/3.0 }),
                ((kv_rows as u32 + 63) / 64, 1, 1),
            );
            gpu.dispatch(
                cmd,
                &p_vconvg,
                bytemuck::bytes_of(&ConvDynPush { n: kv_rows as u32, n_heads: n_head_kv as u32, inv_scale: 1.0/3.0 }),
                ((kv_rows as u32 + 63) / 64, 1, 1),
            );
            gpu.barrier(cmd);
        }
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
            bytemuck::bytes_of(&GemvPush { n_rows: q_rows as u32, n_blocks: if gate_kind == 8 { 72 } else { 9 } }),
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
            bytemuck::bytes_of(&GemvPush { n_rows: n_embd as u32, n_blocks: if o_kind == 8 { 96 } else { 12 } }),
            (n_embd as u32, 1, 1),
        );
        gpu.barrier(cmd);
        gpu.dispatch(
            cmd,
            &p_postconv,
            bytemuck::bytes_of(&ConvPush { n: n_embd as u32, inv_scale: inv5 }),
            ((n_embd as u32 + 63) / 64, 1, 1),
        );

        if let Some(f) = &full_gpu {
            gpu.barrier(cmd);
            if layer % 6 == 0 {
                gpu.cmd_copy(cmd, &dout, 0, &d_ffn_in, 0, (n_embd * 4) as u64);
            } else {
                gpu.dispatch(
                    cmd,
                    &p_ffnadd,
                    bytemuck::bytes_of(&StorePush { n: n_embd as u32 }),
                    ((n_embd as u32 + 63) / 64, 1, 1),
                );
            }
            gpu.barrier(cmd);
            gpu.cmd_copy(
                cmd,
                &d_ffn_in,
                0,
                &f.dffn_states,
                ((f.n_ffn_states - 1) * n_embd * 4) as u64,
                (n_embd * 4) as u64,
            );
            gpu.barrier(cmd);
            gpu.dispatch(
                cmd,
                &f.p_ffnmix,
                bytemuck::bytes_of(&GeneralMixPush {
                    n: n_embd as u32,
                    n_states: f.n_ffn_states as u32,
                    n_queries: 1,
                    eps: 1e-6,
                    scale: 1.0 / (n_embd as f32).sqrt(),
                }),
                one,
            );
            gpu.barrier(cmd);
            if let Some(p) = &p_ctrl_ffn {
                gpu.cmd_copy(cmd, &f.dfin, 0, &d_cat[3], 0, (n_embd * 4) as u64);
                gpu.cmd_copy(cmd, &d_msg_rows[3], 0, &d_cat[3], (n_embd * 4) as u64, (n_embd * 4) as u64);
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p.p_rms, bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps: 1e-6 }), (2, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p.p_down, bytemuck::bytes_of(&GemvPush { n_rows: 64, n_blocks: (2 * n_embd) as u32 }), (64, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p.p_gain, bytemuck::bytes_of(&GemvPush { n_rows: n_embd as u32, n_blocks: 64 }), (n_embd as u32, 1, 1));
                gpu.dispatch(cmd, &p.p_forget, bytemuck::bytes_of(&GemvPush { n_rows: n_embd as u32, n_blocks: 64 }), (n_embd as u32, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p.p_apply, bytemuck::bytes_of(&StorePush { n: n_embd as u32 }), ((n_embd as u32 + 63) / 64, 1, 1));
                gpu.barrier(cmd);
            }
            gpu.dispatch(
                cmd,
                &f.p_ffnnorm,
                bytemuck::bytes_of(&NormPush { n: n_embd as u32, eps }),
                one,
            );
            gpu.barrier(cmd);
            gpu.dispatch(
                cmd,
                &f.p_router,
                bytemuck::bytes_of(&GemvPush {
                    n_rows: n_expert as u32,
                    n_blocks: n_embd as u32,
                }),
                (n_expert as u32, 1, 1),
            );
            gpu.barrier(cmd);
            gpu.dispatch(
                cmd,
                &f.p_route,
                bytemuck::bytes_of(&RoutePush {
                    n_expert: n_expert as u32,
                    n_used: n_used as u32,
                    w_scale: w_scale as f32,
                }),
                (1, 1, 1),
            );
            gpu.barrier(cmd);
            let gu_total = (n_used * 2 * n_ff) as u32;
            if f.gpu_route {
                if let Some(p) = &f.p_iq1s_dyn {
                    gpu.dispatch(
                        cmd,
                        p,
                        bytemuck::bytes_of(&DynPush {
                            n_rows: (2 * n_ff) as u32,
                            n_blocks: 9,
                            rows_per_expert: (2 * n_ff) as u32,
                            x_stride: 0,
                        }),
                        (((2 * n_ff) as u32 + 6) / 7, n_used as u32, 1),
                    );
                } else if let Some(p) = &f.p_iq2xxs_dyn {
                    gpu.dispatch(
                        cmd,
                        p,
                        bytemuck::bytes_of(&DynPush {
                            n_rows: (2 * n_ff) as u32,
                            n_blocks: 9,
                            rows_per_expert: (2 * n_ff) as u32,
                            x_stride: 0,
                        }),
                        (((2 * n_ff) as u32 + 13) / 14, n_used as u32, 1),
                    );
                } else if let Some(p) = &f.p_iq2xs_dyn {
                    gpu.dispatch(
                        cmd,
                        p,
                        bytemuck::bytes_of(&DynPush {
                            n_rows: (2 * n_ff) as u32,
                            n_blocks: 9,
                            rows_per_expert: (2 * n_ff) as u32,
                            x_stride: 0,
                        }),
                        (((2 * n_ff) as u32 + 13) / 14, n_used as u32, 1),
                    );
                } else if let Some(p) = &f.p_iq2s_dyn {
                    gpu.dispatch(
                        cmd,
                        p,
                        bytemuck::bytes_of(&DynPush {
                            n_rows: (2 * n_ff) as u32,
                            n_blocks: 9,
                            rows_per_expert: (2 * n_ff) as u32,
                            x_stride: 0,
                        }),
                        (((2 * n_ff) as u32 + 13) / 14, n_used as u32, 1),
                    );
                }
            } else if f.gu_kind == 19 {
                gpu.dispatch(
                    cmd,
                    &f.p_iq1s,
                    bytemuck::bytes_of(&GemvPush { n_rows: gu_total, n_blocks: 9 }),
                    ((gu_total + 6) / 7, 1, 1),
                );
            } else {
                let p = if f.gu_kind == 16 { &f.p_iq2xxs } else if f.gu_kind == 17 { &f.p_iq2xs } else { &f.p_iq2s };
                gpu.dispatch(
                    cmd,
                    p,
                    bytemuck::bytes_of(&GemvPush { n_rows: gu_total, n_blocks: 9 }),
                    ((gu_total + 13) / 14, 1, 1),
                );
            }
            gpu.barrier(cmd);
            let act_total = (n_used * n_ff) as u32;
            gpu.dispatch(
                cmd,
                &f.p_situ,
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
            if f.gpu_route {
                if let Some(p) = &f.p_q2_dyn {
                    gpu.dispatch(
                        cmd,
                        p,
                        bytemuck::bytes_of(&DynPush {
                            n_rows: n_embd as u32,
                            n_blocks: 18,
                            rows_per_expert: n_embd as u32,
                            x_stride: n_ff as u32,
                        }),
                        ((n_embd as u32 + 2) / 3, n_used as u32, 1),
                    );
                    gpu.barrier(cmd);
                } else if let Some(p) = &f.p_nvfp4_dyn {
                    gpu.dispatch(
                        cmd,
                        p,
                        bytemuck::bytes_of(&DynPush {
                            n_rows: n_embd as u32,
                            n_blocks: 18,
                            rows_per_expert: n_embd as u32,
                            x_stride: n_ff as u32,
                        }),
                        (n_embd as u32, n_used as u32, 1),
                    );
                    gpu.barrier(cmd);
                }
            } else {
            for e in 0..n_used {
                let push = PushQ2 {
                    n_rows: n_embd as u32,
                    n_blocks: 18,
                    w_row: (e * n_embd) as u32,
                    y_row: (e * n_embd) as u32,
                    x_off: (e * n_ff) as u32,
                };
                if f.down_kind == 42 {
                    gpu.dispatch(
                        cmd,
                        &f.p_q2,
                        bytemuck::bytes_of(&push),
                        ((n_embd as u32 + 2) / 3, 1, 1),
                    );
                } else {
                    gpu.dispatch(
                        cmd,
                        &f.p_nvfp4,
                        bytemuck::bytes_of(&push),
                        (n_embd as u32, 1, 1),
                    );
                }
                gpu.barrier(cmd);
            }
            }
            gpu.dispatch(
                cmd,
                &f.p_wsum,
                bytemuck::bytes_of(&SumPush {
                    n_experts: n_used as u32,
                    n_embd: n_embd as u32,
                }),
                ((n_embd as u32 + 255) / 256, 1, 1),
            );
            gpu.barrier(cmd);
            gpu.dispatch(
                cmd,
                &f.p_ffnpost,
                bytemuck::bytes_of(&ConvPush { n: n_embd as u32, inv_scale: inv5 }),
                ((n_embd as u32 + 63) / 64, 1, 1),
            );
            gpu.barrier(cmd);
            gpu.dispatch(
                cmd,
                &f.p_add,
                bytemuck::bytes_of(&StorePush { n: n_embd as u32 }),
                ((n_embd as u32 + 63) / 64, 1, 1),
            );
        }
    })?;
    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

    let xq_g = bytes_to_f32(&gpu.download(&dqin, nwords(n_embd))?);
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
    ok &= check("attn_norm RMS", &xq_g, &xq.iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-5, 5e-6);
    ok &= check("Q raw Q6_K", &qg, &qraw_dot, 2e-3, 1e-5);
    ok &= check("Q clip", &qcg, &qc.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check(if k_kind == 14 { "K raw Q6_K" } else { "K raw Q8_0" }, &kg, &kraw64, 5e-4, 1e-5);
    ok &= check("K conv tap3", &kconvg, &kconv.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("V conv tap3", &vconvg, &vconv.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("K clip", &kcg, &kc.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("V raw Q8_0", &vg, &vraw64, 5e-4, 1e-5);
    ok &= check("V rms head", &vrg, &vr.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-5);
    ok &= check("R raw", &rg, &rraw64, 2e-3, 1e-5);
    ok &= check("R clip", &rcg, &rc.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    ok &= check("sink BF16", &sinkg, &sink64, 2e-3, 1e-5);
    ok &= check("rel bias row0 - sink", &biasg, &bias, 2e-3, 1e-4);
    ok &= check("attention (one key)", &attng, &attn_ref, 2e-3, 1e-4);
    ok &= check(if gate_q6 { "gate Q6_K" } else { "gate Q8_0" }, &gateg, &gate64, 2e-3, 1e-5);
    ok &= check("gated attention", &gatedg, &gated_cpu, 2e-3, 1e-4);
    ok &= check("O proj Q8_0 (3072)", &og, &o64, 2e-3, 1e-5);
    ok &= check("attn_post_conv tap3", &outg, &out_cpu.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 1e-4);
    println!("q4 cache exact: {}", kdiff == 0 && vdiff == 0);
    if kdiff != 0 || vdiff != 0 {
        ok = false;
    }

    if pass_no > 0 {
        let mix0g = bytes_to_f32(&gpu.download(&d_attn_in, nwords(n_embd))?);
        ok &= check("attn mix 0", &mix0g, &attn_inputs_cpu[0].iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-6, 5e-6);
        if !is_swa {
            let mix1g = bytes_to_f32(&gpu.download(&d_k_in, nwords(n_embd))?);
            let mix2g = bytes_to_f32(&gpu.download(&d_v_in, nwords(n_embd))?);
            ok &= check("attn mix 1", &mix1g, &attn_inputs_cpu[1].iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-6, 5e-6);
            ok &= check("attn mix 2", &mix2g, &attn_inputs_cpu[2].iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-6, 5e-6);
        }
        let msg_g = bytes_to_f32(&gpu.download(d_msg.as_ref().unwrap(), (4 * n_embd * 4) as u64)?);
        for j in 0..4 {
            let row = bytes_to_f32(&gpu.download(&d_msg_rows[j], nwords(n_embd))?);
            ok &= check(&format!("msg row {j}"), &row, &msg_cpu[j].iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-6, 5e-6);
            ok &= check(
                &format!("msg {j}"),
                &msg_g[j * n_embd..(j + 1) * n_embd],
                &msg_cpu[j].iter().map(|v| *v as f64).collect::<Vec<_>>(),
                5e-6,
                5e-6,
            );
        }
        for j in 0..3 {
            let c = bytes_to_f32(&gpu.download(&d_ctrl_out[j], nwords(n_embd))?);
            ok &= check(
                ["ctrl q", "ctrl k", "ctrl v"][j],
                &c,
                &ctrl_attn_cpu[j].iter().map(|v| *v as f64).collect::<Vec<_>>(),
                5e-6,
                5e-6,
            );
            if j == 0 {
                println!("ctrl q gpu[0..4]={:?} cpu[0..4]={:?}", &c[..4], &ctrl_attn_cpu[0][..4]);
                println!("attn mix gpu[0..4]={:?} cpu[0..4]={:?}", &mix0g[..4], &attn_inputs_cpu[0][..4]);
            }
        }
    }

    if let (Some(fr), Some(fg)) = (full_ref.as_ref(), full_gpu.as_ref()) {
        let dfin_g = bytes_to_f32(&gpu.download(&fg.dfin, nwords(n_embd))?);
        let dfn_g = bytes_to_f32(&gpu.download(&fg.dfn, nwords(n_embd))?);
        let logits_g = bytes_to_f32(&gpu.download(&fg.dlogits, nwords(n_expert))?);
        let ids_g: Vec<u32> = gpu.download(&fg.dids, (n_used * 4) as u64)?
            .chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let effw_g = bytes_to_f32(&gpu.download(&fg.deff_w, nwords(n_used))?);
        let guw_g = bytes_to_f32(&gpu.download(&fg.dgu_w_sel, nwords(n_used))?);
        let ids_cpu: Vec<u32> = fr.ids.iter().map(|&v| v as u32).collect();
        println!("router top8 gpu={:?} cpu={:?} match={}", ids_g, ids_cpu, ids_g == ids_cpu);
        if ids_g != ids_cpu { ok = false; }
        ok &= check("router eff weights", &effw_g, &fr.eff_w.iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-6, 5e-6);
        ok &= check("router gu scale", &guw_g, &fr.gu_scale.iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-7, 5e-7);
        let gu_g = bytes_to_f32(&gpu.download(&fg.dgu_y, nwords(n_used * 2 * n_ff))?);
        let act_g = bytes_to_f32(&gpu.download(&fg.dact, nwords(n_used * n_ff))?);
        let down_g = bytes_to_f32(&gpu.download(&fg.ddown_y, nwords(n_used * n_embd))?);
        let moe_g = bytes_to_f32(&gpu.download(&fg.dmoe, nwords(n_embd))?);
        let moe2_g = bytes_to_f32(&gpu.download(&fg.dmoe2, nwords(n_embd))?);
        let layer_g = bytes_to_f32(&gpu.download(&fg.dlayer, nwords(n_embd))?);

        let selg: Vec<f64> = logits_g
            .iter()
            .zip(fr.exp_bias.iter())
            .map(|(&l, &b)| sigmoid(l as f64) + b as f64)
            .collect();
        let mut orderg: Vec<usize> = (0..n_expert).collect();
        orderg.sort_by(|&a, &b| {
            selg[b].partial_cmp(&selg[a]).unwrap().then(a.cmp(&b))
        });
        let idsg: Vec<usize> = orderg[..n_used].to_vec();
        println!("full: gpu top8 ids={:?} cpu ids={:?} match={}", idsg, fr.ids, idsg == fr.ids);
        if idsg != fr.ids {
            ok = false;
        }
        ok &= check("ffn depth mix", &dfin_g, &fr.dfin.iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-6, 5e-6);
        if let Some(c) = &fr.ffn_ctrl {
            let cg = bytes_to_f32(&gpu.download(&d_ctrl_out[3], nwords(n_embd))?);
            ok &= check("ffn control", &cg, &c.iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-6, 5e-6);
        }
        ok &= check("ffn norm", &dfn_g, &fr.dfn.iter().map(|v| *v as f64).collect::<Vec<_>>(), 5e-6, 5e-6);
        ok &= check("router logits (ffn)", &logits_g, &fr.logits, 2e-3, 1e-4);
        ok &= check("gate_up raw (full)", &gu_g, &fr.gateup, 3e-2, 3e-4);
        ok &= check("situ (full)", &act_g, &fr.act, 2e-2, 3e-4);
        ok &= check("down raw (full)", &down_g, &fr.down, 5e-2, 3e-4);
        ok &= check("moe sum (full)", &moe_g, &fr.moe, 2e-3, 3e-4);
        ok &= check("ffn post conv (full)", &moe2_g, &fr.moe2.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 3e-4);
        ok &= check("layer out (full)", &layer_g, &fr.layer.iter().map(|v| *v as f64).collect::<Vec<_>>(), 2e-3, 3e-4);
        println!("layer out[0..8] gpu={:?}", &layer_g[..8]);
        println!("layer out[0..8] cpu={:?}", &fr.layer[..8]);
        if let Some(dir) = &dump {
            std::fs::write(format!("{dir}/layer_out_gpu.bin"), f32_bytes(&layer_g))?;
            std::fs::write(format!("{dir}/layer_out_cpu.bin"), f32_bytes(&fr.layer))?;
            println!("dumped layer_out_gpu.bin / layer_out_cpu.bin to {dir}");
        }
    }

    let sum = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>();
    println!(
        "checksums: xin={:.6} Q={:.6} K={:.6} V={:.6} R={:.6} attn={:.6} gated={:.6} O={:.6} out={:.6}",
        sum(&xq_g), sum(&qg), sum(&kg), sum(&vg), sum(&rg),
        sum(&attng), sum(&gatedg), sum(&og), sum(&outg)
    );
    println!("attn out[0..8] gpu={:?}", &outg[..8]);
    println!("attn out[0..8] cpu={:?}", &out_cpu[..8]);
    if let Some(dir) = &dump {
        std::fs::create_dir_all(dir)?;
        std::fs::write(format!("{dir}/x0.bin"), f32_bytes(&x0))?;
        std::fs::write(format!("{dir}/xin.bin"), f32_bytes(&xq_g))?;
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

struct CtrlPipes {
    p_rms: gpu::Pipe,
    p_down: gpu::Pipe,
    p_gain: gpu::Pipe,
    p_forget: gpu::Pipe,
    p_apply: gpu::Pipe,
}
