// prefill-gemm: batched prefill GEMM on real GGUF weight rows.
//
// One weight tile is dequantized once per workgroup and reused across 64 tokens.
// Dense: blk.0.attn_output (Q8_0) 2304x3072, a q4_0-class requant of the same
// weights, and blk.18.attn_output (Q6_K) 2304x3072.
// Expert: blk.0.ffn_gate_up_exps expert 0 (IQ1_S) 2304x2304.
//
// For M = 1..256 this measures:
//   - GEMM time, tokens/s, weight payload GB/s, actual weight traffic GB/s, TFLOP/s
//   - the same tensor run through the existing GEMV kernel M times (barriered)
//   - GEMM speedup over GEMV
//   - GEMM vs CPU f64 reference (M <= 16, all rows) and vs GPU GEMV
//
// Build shaders:
//   glslc -fshader-stage=compute -DTYPE_Q4=1   shaders\prefill_gemm.comp -o shaders\prefill_gemm_q4.spv
//   glslc -fshader-stage=compute -DTYPE_Q8=1   shaders\prefill_gemm.comp -o shaders\prefill_gemm_q8.spv
//   glslc -fshader-stage=compute -DTYPE_Q6K=1  shaders\prefill_gemm.comp -o shaders\prefill_gemm_q6k.spv
//   glslc -fshader-stage=compute -DTYPE_IQ1S=1 shaders\prefill_gemm.comp -o shaders\prefill_gemm_iq1s.spv
//
// cargo run --release --bin prefill-gemm -- [gguf-path]

use anyhow::{bail, Context, Result};
use ash::vk;
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;
#[path = "iq1s_table.rs"]
mod iq1s_table;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Buf, Gpu, Pipe};
use iq1s_table::IQ1S_GRID;

const GEMM_Q4_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q4.spv");
const GEMM_Q8_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q8.spv");
const GEMM_Q6K_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_q6k.spv");
const GEMM_IQ1S_SPV: &[u8] = include_bytes!("../../shaders/prefill_gemm_iq1s.spv");
const GEMV_Q4_SPV: &[u8] = include_bytes!("../../shaders/q4_gemv.spv");
const GEMV_Q8_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv.spv");
const GEMV_Q6K_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv.spv");
const GEMV_IQ1S_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv.spv");

const MS: [usize; 7] = [1, 8, 16, 32, 64, 128, 256];

const TYPE_Q4: u32 = 99; // engine q4_0-class: [d:2][pad:2][qs:16] = 20 B
const TYPE_Q8: u32 = 8;
const TYPE_Q6K: u32 = 14;
const TYPE_IQ1S: u32 = 19;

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
struct GemvPush {
    n_rows: u32,
    n_blocks: u32,
}

// ---------- f16 ----------

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1;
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

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x7F_FFFF;
    if exp == 255 {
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
        let m = (man | 0x80_0000) >> (1 - e) as u32;
        let mut h = (m >> 13) as u16;
        let rem = m & 0x1FFF;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h = ((e as u16) << 10) | ((man >> 13) as u16);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h
}

// ---------- repack / dequant / quantize ----------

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

fn repack_q4_0(raw: &[u8]) -> Vec<u8> {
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

fn dequant_row(ty: u32, raw: &[u8], k: usize, out: &mut [f32]) {
    match ty {
        TYPE_Q4 => {
            let nb = k / 32;
            assert_eq!(raw.len(), nb * 18);
            for b in 0..nb {
                let blk = &raw[b * 18..(b + 1) * 18];
                let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    let byte = blk[2 + j / 2];
                    let q = ((byte >> (4 * (j % 2))) & 0xF) as i32;
                    out[b * 32 + j] = d * (q - 8) as f32;
                }
            }
        }
        TYPE_Q8 => {
            let nb = k / 32;
            assert_eq!(raw.len(), nb * 34);
            for b in 0..nb {
                let blk = &raw[b * 34..(b + 1) * 34];
                let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    out[b * 32 + j] = d * (blk[2 + j] as i8) as f32;
                }
            }
        }
        TYPE_Q6K => {
            let nb = k / 256;
            assert_eq!(raw.len(), nb * 210);
            for b in 0..nb {
                let blk = &raw[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = half_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for n in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[n * 64 + l] & 0xf) | ((qh[n * 32 + l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[n * 64 + l + 32] & 0xf)
                            | (((qh[n * 32 + l] >> 2) & 3) << 4)) as i32
                            - 32;
                        let q3 =
                            ((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[n * 64 + l + 32] >> 4)
                            | (((qh[n * 32 + l] >> 6) & 3) << 4)) as i32
                            - 32;
                        let xo = b * 256 + n * 128 + l;
                        out[xo] = d * (sc[n * 8 + is] as i8) as f32 * q1 as f32;
                        out[xo + 32] = d * (sc[n * 8 + is + 2] as i8) as f32 * q2 as f32;
                        out[xo + 64] = d * (sc[n * 8 + is + 4] as i8) as f32 * q3 as f32;
                        out[xo + 96] = d * (sc[n * 8 + is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        TYPE_IQ1S => {
            let nb = k / 256;
            assert_eq!(raw.len(), nb * 50);
            for b in 0..nb {
                let blk = &raw[b * 50..(b + 1) * 50];
                let d = half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..34];
                for ib in 0..8 {
                    let qh = u16::from_le_bytes([blk[34 + 2 * ib], blk[35 + 2 * ib]]);
                    let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
                    let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
                    for l in 0..4 {
                        let idx = (qs[ib * 4 + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                        let g = IQ1S_GRID[idx];
                        for j in 0..8 {
                            let v = ((g >> (8 * j)) & 0xff) as u8 as i8;
                            out[b * 256 + ib * 32 + l * 8 + j] = dl * (v as f32 + delta);
                        }
                    }
                }
            }
        }
        _ => panic!("unknown type {ty}"),
    }
}

fn quantize_q4_0(vals: &[f32], out: &mut [u8]) {
    assert_eq!(vals.len() % 32, 0);
    let nb = vals.len() / 32;
    assert_eq!(out.len(), nb * 18);
    for b in 0..nb {
        let chunk = &vals[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        // q-8 is in -8..7; scale by 7 so +amax maps to q=15 and -amax to q=1
        // without clipping the positive side.
        let d = amax / 7.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let db = f32_to_f16_bits(d).to_le_bytes();
        out[b * 18] = db[0];
        out[b * 18 + 1] = db[1];
        for j in 0..16 {
            let q0 = ((chunk[2 * j] * id + 8.0).round().clamp(0.0, 15.0)) as u8;
            let q1 = ((chunk[2 * j + 1] * id + 8.0).round().clamp(0.0, 15.0)) as u8;
            out[b * 18 + 2 + j] = q0 | (q1 << 4);
        }
    }
}

// ---------- data ----------

struct Mat {
    label: String,
    ty: u32,
    n_rows: u32,
    k: u32,
    raw: Vec<u8>,
    raw_row_bytes: usize,
    packed: Vec<u8>,
}

impl Mat {
    fn raw_row(&self, row: usize) -> &[u8] {
        &self.raw[row * self.raw_row_bytes..(row + 1) * self.raw_row_bytes]
    }
    fn groups(&self) -> u32 {
        self.k / 32
    }
    fn gemm_spv(&self) -> &'static [u8] {
        match self.ty {
            TYPE_Q4 => GEMM_Q4_SPV,
            TYPE_Q8 => GEMM_Q8_SPV,
            TYPE_Q6K => GEMM_Q6K_SPV,
            TYPE_IQ1S => GEMM_IQ1S_SPV,
            _ => unreachable!(),
        }
    }
    fn gemv_spv(&self) -> &'static [u8] {
        match self.ty {
            TYPE_Q4 => GEMV_Q4_SPV,
            TYPE_Q8 => GEMV_Q8_SPV,
            TYPE_Q6K => GEMV_Q6K_SPV,
            TYPE_IQ1S => GEMV_IQ1S_SPV,
            _ => unreachable!(),
        }
    }
}

fn load_tensor(g: &Gguf, name: &str, ty: u32) -> Result<(u32, u32, Vec<u8>)> {
    let t = g.tensor_required(name)?;
    if t.ggml_type != ty {
        bail!("{name}: expected type {ty}, got {}", t.ggml_type);
    }
    let k = t.ne(0) as u32;
    let n_rows = t.ne(1) as u32;
    let raw = g.read_tensor(t)?;
    Ok((n_rows, k, raw))
}

fn make_x(m: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * k];
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((m as u64) << 32) ^ k as u64;
    for v in out.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u0 = ((s >> 40) & 0xFF_FFFF) as f32 / 16_777_216.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u1 = ((s >> 40) & 0xFF_FFFF) as f32 / 16_777_216.0;
        *v = (u0 + u1 - 1.0) * 3.464_101_6; // triangular, std ~= 1
    }
    out
}

// ---------- GPU helpers ----------

struct MultiPipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    sets: Vec<vk::DescriptorSet>,
}

fn multi_pipe(gpu: &Gpu, spv: &[u8], bindings: u32, push_size: u32, n: usize) -> Result<MultiPipe> {
    let code = unsafe { std::slice::from_raw_parts(spv.as_ptr() as *const u32, spv.len() / 4) };
    let module = unsafe {
        gpu.device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)?
    };
    let set_bindings: Vec<_> = (0..bindings)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let set_layout = unsafe {
        gpu.device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_bindings),
            None,
        )?
    };
    let range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_size);
    let layout = unsafe {
        gpu.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&[set_layout])
                .push_constant_ranges(&[range]),
            None,
        )?
    };
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(std::ffi::CStr::from_bytes_with_nul(b"main\0")?);
    let infos = [vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout)];
    let pipeline = unsafe {
        gpu.device
            .create_compute_pipelines(vk::PipelineCache::null(), &infos, None)
            .map_err(|(_, e)| anyhow::anyhow!("create_compute_pipelines: {e:?}"))?[0]
    };
    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(bindings * n as u32)];
    let pool = unsafe {
        gpu.device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(n as u32)
                .pool_sizes(&pool_sizes),
            None,
        )?
    };
    let layouts = vec![set_layout; n];
    let sets = unsafe {
        gpu.device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?
    };
    unsafe { gpu.device.destroy_shader_module(module, None) };
    Ok(MultiPipe { pipeline, layout, sets })
}

fn info_whole(b: &Buf) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo::default().buffer(b.buffer).offset(0).range(vk::WHOLE_SIZE)
}

fn info_off(b: &Buf, off: u64, size: u64) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo::default()
        .buffer(b.buffer)
        .offset(off)
        .range(size)
}

fn update_sets(gpu: &Gpu, pipe: &MultiPipe, idx: usize, infos: &[vk::DescriptorBufferInfo]) {
    let writes: Vec<vk::WriteDescriptorSet> = infos
        .iter()
        .enumerate()
        .map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(pipe.sets[idx])
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(info))
        })
        .collect();
    unsafe { gpu.device.update_descriptor_sets(&writes, &[]) };
}

fn rec_dispatch(gpu: &Gpu, cmd: vk::CommandBuffer, pipe: &Pipe, push: &[u8], groups: (u32, u32, u32)) {
    unsafe {
        gpu.device
            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        gpu.device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipe.layout,
            0,
            &[pipe.set],
            &[],
        );
        gpu.device
            .cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
        gpu.device.cmd_dispatch(cmd, groups.0, groups.1, groups.2);
    }
}

fn rec_multi(
    gpu: &Gpu,
    cmd: vk::CommandBuffer,
    pipe: &MultiPipe,
    set: usize,
    push: &[u8],
    groups: (u32, u32, u32),
) {
    unsafe {
        gpu.device
            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        gpu.device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            pipe.layout,
            0,
            &[pipe.sets[set]],
            &[],
        );
        gpu.device
            .cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
        gpu.device.cmd_dispatch(cmd, groups.0, groups.1, groups.2);
    }
}

fn time_cb<F: FnMut(vk::CommandBuffer)>(gpu: &Gpu, reps: u32, mut f: F) -> Result<f64> {
    unsafe {
        gpu.device.begin_command_buffer(
            gpu.cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        for _ in 0..reps {
            f(gpu.cmd);
            gpu.barrier(gpu.cmd);
        }
        gpu.device.end_command_buffer(gpu.cmd)?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&gpu.cmd));
        let start = Instant::now();
        gpu.device
            .queue_submit(gpu.queue, &[submit], vk::Fence::null())?;
        gpu.device.queue_wait_idle(gpu.queue)?;
        Ok(start.elapsed().as_secs_f64() / reps as f64)
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let mut max_abs = 0.0f64;
    let mut peak = 0.0f64;
    let mut cos = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (*x as f64 - *y as f64).abs();
        if d > max_abs {
            max_abs = d;
        }
        peak = peak.max(x.abs() as f64);
        cos += *x as f64 * *y as f64;
        na += *x as f64 * *x as f64;
        nb += *y as f64 * *y as f64;
    }
    let cos = cos / (na.sqrt() * nb.sqrt()).max(1e-30);
    (max_abs, max_abs / peak.max(1e-30), cos)
}

fn cpu_ref(mat: &Mat, x: &[f32], m: usize) -> Result<Vec<f32>> {
    let k = mat.k as usize;
    let n = mat.n_rows as usize;
    let mut out = vec![0.0f32; m * n];
    let mut wrow = vec![0.0f32; k];
    for r in 0..n {
        dequant_row(mat.ty, mat.raw_row(r), k, &mut wrow);
        for t in 0..m {
            let xrow = &x[t * k..(t + 1) * k];
            let mut acc = 0.0f64;
            for j in 0..k {
                acc += wrow[j] as f64 * xrow[j] as f64;
            }
            out[t * n + r] = acc as f32;
        }
    }
    Ok(out)
}

struct MatGpu {
    _w: Buf,
    _grid: Option<Buf>,
    x: Buf,
    y: Buf,
    gemm: Pipe,
    gemv: MultiPipe,
    gemv_push: GemvPush,
    gemv_groups: (u32, u32, u32),
}

impl MatGpu {
    fn new(gpu: &Gpu, mat: &Mat, m_max: usize) -> Result<Self> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let w = gpu.create_buffer(mat.packed.len() as u64, usage, false)?;
        gpu.upload(&w, &mat.packed)?;
        let grid = if mat.ty == TYPE_IQ1S {
            let bytes: Vec<u8> = IQ1S_GRID.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b = gpu.create_buffer(bytes.len() as u64, usage, false)?;
            gpu.upload(&b, &bytes)?;
            Some(b)
        } else {
            None
        };
        let xsz = (m_max * mat.k as usize * 4) as u64;
        let ysz = (m_max * mat.n_rows as usize * 4) as u64;
        let x = gpu.create_buffer(xsz, usage, false)?;
        let y = gpu.create_buffer(ysz, usage, false)?;

        let gemm = gpu.pipe(mat.gemm_spv(), 4, 24)?;
        if let Some(g) = &grid {
            gpu.bind(&gemm, &[&w, &x, &y, g]);
        } else {
            let dummy = gpu.create_buffer(16, usage, false)?;
            gpu.bind(&gemm, &[&w, &x, &y, &dummy]);
        }

        let gemv_sets = if mat.ty == TYPE_IQ1S { 4 } else { 3 };
        let gemv = multi_pipe(gpu, mat.gemv_spv(), gemv_sets, 8, m_max)?;
        for t in 0..m_max {
            let xo = (t * mat.k as usize * 4) as u64;
            let yo = (t * mat.n_rows as usize * 4) as u64;
            let xr = mat.k as u64 * 4;
            let yr = mat.n_rows as u64 * 4;
            let infos: Vec<vk::DescriptorBufferInfo> = if let Some(g) = &grid {
                vec![
                    info_whole(&w),
                    info_whole(g),
                    info_off(&x, xo, xr),
                    info_off(&y, yo, yr),
                ]
            } else {
                vec![info_whole(&w), info_off(&x, xo, xr), info_off(&y, yo, yr)]
            };
            update_sets(gpu, &gemv, t, &infos);
        }

        let gemv_push = GemvPush {
            n_rows: mat.n_rows,
            n_blocks: mat.k / if mat.ty == TYPE_Q6K || mat.ty == TYPE_IQ1S {
                256
            } else {
                32
            },
        };
        let gemv_groups = if mat.ty == TYPE_IQ1S {
            ((mat.n_rows + 6) / 7, 1, 1)
        } else {
            (mat.n_rows, 1, 1)
        };

        Ok(Self { _w: w, _grid: grid, x, y, gemm, gemv, gemv_push, gemv_groups })
    }
}

// ---------- per-case run ----------

struct CaseResult {
    m: usize,
    gemm_ms: f64,
    gemv_ms: f64,
    gemv_gbs: f64,
    weight_gbs_payload: f64,
    weight_gbs_traffic: f64,
    tflops: f64,
    err_gemv_abs: f64,
    err_gemv_rel: f64,
    err_cpu_abs: Option<f64>,
    err_cpu_rel: Option<f64>,
    cos_gemv: f64,
}

fn run_case(
    gpu: &Gpu,
    mat: &Mat,
    mg: &MatGpu,
    m: usize,
    x: &[f32],
    do_cpu: bool,
) -> Result<CaseResult> {
    let k = mat.k as usize;
    let n = mat.n_rows as usize;
    gpu.upload(&mg.x, &f32_bytes(&x[..m * k]))?;

    let push = GemmPush {
        n_rows: mat.n_rows,
        n_groups: mat.groups(),
        n_tokens: m as u32,
        x_stride: mat.k,
        y_stride: mat.n_rows,
        w_base: 0,
    };
    let groups = (
        (mat.n_rows + 127) / 128,
        (m as u32 + 63) / 64,
        1,
    );

    // Warm-up + timing. Barriers between dispatches keep the weight tile from
    // being overlapped across repeats.
    for _ in 0..2 {
        time_cb(gpu, 1, |cmd| {
            rec_dispatch(gpu, cmd, &mg.gemm, bytemuck::bytes_of(&push), groups)
        })?;
    }
    let reps = if m >= 128 { 12 } else { 20 };
    let mut gemm_ms = f64::MAX;
    for _ in 0..5 {
        let s = time_cb(gpu, reps, |cmd| {
            rec_dispatch(gpu, cmd, &mg.gemm, bytemuck::bytes_of(&push), groups)
        })?;
        gemm_ms = gemm_ms.min(s * 1e3);
    }

    // y now holds the last GEMM repeat; capture it before the GEMV baseline runs.
    let y_gemm = bytes_to_f32(&gpu.download(&mg.y, (m * n * 4) as u64)?);

    // GEMV baseline: M sequential dispatches, barriered, one set per token.
    for _ in 0..1 {
        time_cb(gpu, 1, |cmd| {
            for t in 0..m {
                rec_multi(
                    gpu,
                    cmd,
                    &mg.gemv,
                    t,
                    bytemuck::bytes_of(&mg.gemv_push),
                    mg.gemv_groups,
                );
            }
        })?;
    }
    let mut gemv_ms = f64::MAX;
    for _ in 0..5 {
        let s = time_cb(gpu, 2, |cmd| {
            for t in 0..m {
                rec_multi(
                    gpu,
                    cmd,
                    &mg.gemv,
                    t,
                    bytemuck::bytes_of(&mg.gemv_push),
                    mg.gemv_groups,
                );
            }
        })?;
        gemv_ms = gemv_ms.min(s * 1e3);
    }

    // The last GEMV call above wrote every token row; capture it.
    let y_gemv = bytes_to_f32(&gpu.download(&mg.y, (m * n * 4) as u64)?);

    let (e_abs, e_rel, cos) = max_abs_diff(&y_gemm, &y_gemv);
    let (cpu_abs, cpu_rel) = if do_cpu {
        let cpu = cpu_ref(mat, x, m)?;
        let (a, r, _) = max_abs_diff(&y_gemm, &cpu);
        (Some(a), Some(r))
    } else {
        (None, None)
    };

    let wbytes = mat.packed.len() as f64;
    let tiles = ((m + 63) / 64) as f64;
    let sec = gemm_ms / 1e3;
    Ok(CaseResult {
        m,
        gemm_ms,
        gemv_ms,
        gemv_gbs: wbytes * m as f64 / (gemv_ms / 1e3) / 1e9,
        weight_gbs_payload: wbytes / sec / 1e9,
        weight_gbs_traffic: wbytes * tiles / sec / 1e9,
        tflops: 2.0 * m as f64 * n as f64 * k as f64 / sec / 1e12,
        err_gemv_abs: e_abs,
        err_gemv_rel: e_rel,
        err_cpu_abs: cpu_abs,
        err_cpu_rel: cpu_rel,
        cos_gemv: cos,
    })
}

// ---------- projection ----------

fn project(name: &str, d_ms: f64, e_ms: f64) {
    // Per-token dense GEMM time at M=256, and per-token single-expert GEMM time.
    let d = d_ms / 256.0;
    let e = e_ms / 256.0;

    // MAC per visit (one physical layer visit), from the model constants:
    // Q 3072x2304, K/V 1024x2304, O 2304x3072, gate 3072x2304, rel 384x2304,
    // router 128x2304; 8 experts: gu 8 x 2304x2304, down 8 x 2304x1152.
    let dense_mac = 3072.0 * 2304.0 * 3.0 + 1024.0 * 2304.0 * 2.0 + 384.0 * 2304.0
        + 128.0 * 2304.0;
    let gu_mac = 8.0 * 2304.0 * 2304.0;
    let down_mac = 8.0 * 2304.0 * 1152.0;

    let dense_units = dense_mac / (2304.0 * 3072.0);
    let gu_units = gu_mac / (2304.0 * 2304.0);
    let down_units = down_mac / (2304.0 * 2304.0);

    let per_visit_ms = dense_units * d + (gu_units + down_units) * e;
    let per_token_ms = 48.0 * per_visit_ms;
    println!("\n[{name}] GEMM-only prefill projection");
    println!(
        "  dense {:.3} units x {:.2} us = {:.2} us/token; experts {:.2} units x {:.2} us = {:.2} us/token",
        dense_units, d * 1e3, dense_units * d * 1e3,
        gu_units + down_units, e * 1e3, (gu_units + down_units) * e * 1e3
    );
    println!(
        "  x48 visits = {:.3} ms/token -> {:.1} tok/s (weight matmul only)",
        per_token_ms,
        1000.0 / per_token_ms
    );
    let budget_min = 1800.0;
    for &toks in &[4096.0f64, 32768.0, 500_000.0] {
        let min = per_token_ms * toks / 60_000.0;
        let tag = if min <= budget_min { "FITS" } else { "OVER" };
        println!(
            "  {:>6.0} tokens: {:8.1} s = {:7.1} min ({tag}, {:.1}x budget margin)",
            toks,
            per_token_ms * toks / 1000.0,
            min,
            budget_min / min
        );
    }
    let current_ms = 34_846_000.0 / 251_904.0;
    println!(
        "  observed ub128 cumulative {:.1} ms/token; the matmul is {:.2}% of it",
        current_ms,
        100.0 * per_token_ms / current_ms
    );
}

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "..\\models\\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    println!("GGUF: {path}\n");

    let g = Gguf::open(&path).with_context(|| format!("open {path}"))?;

    println!("loading real weight tensors");
    let (q8_rows, q8_k, q8_raw) = load_tensor(&g, "blk.0.attn_output.weight", TYPE_Q8)
        .context("blk.0.attn_output (Q8_0)")?;
    let (q6_rows, q6_k, q6_raw) = load_tensor(&g, "blk.18.attn_output.weight", TYPE_Q6K)
        .context("blk.18.attn_output (Q6_K)")?;
    let gu_t = g.tensor_required("blk.0.ffn_gate_up_exps.weight")?;
    if gu_t.ggml_type != TYPE_IQ1S {
        bail!("blk.0.ffn_gate_up_exps: expected IQ1_S, got {}", gu_t.ggml_type);
    }
    let gu_rows = gu_t.ne(1) as u32;
    let gu_k = gu_t.ne(0) as u32;
    // Expert 0 only: the first 2304 rows of the [2304,2304,128] tensor.
    let gu_raw = g.read_rows(gu_t, 0, gu_rows as u64)?;
    let gu_one: &[u8] = &gu_raw;

    let q8_rb = q8_k as usize / 32 * 34;
    let q4_raw = {
        let mut out = vec![0u8; q8_rows as usize * q8_k as usize / 32 * 18];
        let mut f = vec![0.0f32; q8_k as usize];
        for r in 0..q8_rows as usize {
            dequant_row(TYPE_Q8, &q8_raw[r * q8_rb..(r + 1) * q8_rb], q8_k as usize, &mut f);
            quantize_q4_0(&f, &mut out[r * q8_k as usize / 32 * 18..(r + 1) * q8_k as usize / 32 * 18]);
        }
        out
    };

    let mats = vec![
        Mat {
            label: "q8_0  blk.0.attn_output (real Q8_0)".to_string(),
            ty: TYPE_Q8,
            n_rows: q8_rows,
            k: q8_k,
            packed: repack_q8_0(&q8_raw),
            raw: q8_raw,
            raw_row_bytes: q8_rb,
        },
        Mat {
            label: "q6_K  blk.18.attn_output (real Q6_K)".to_string(),
            ty: TYPE_Q6K,
            n_rows: q6_rows,
            k: q6_k,
            packed: repack_q6k(&q6_raw),
            raw: q6_raw,
            raw_row_bytes: q6_k as usize / 256 * 210,
        },
        Mat {
            label: "q4_0  requant of blk.0.attn_output (18 B block)".to_string(),
            ty: TYPE_Q4,
            n_rows: q8_rows,
            k: q8_k,
            packed: repack_q4_0(&q4_raw),
            raw: q4_raw,
            raw_row_bytes: q8_k as usize / 32 * 18,
        },
        Mat {
            label: "IQ1_S blk.0.ffn_gate_up_exps expert 0 (real)".to_string(),
            ty: TYPE_IQ1S,
            n_rows: gu_rows,
            k: gu_k,
            packed: repack_iq1s(gu_one),
            raw: gu_one.to_vec(),
            raw_row_bytes: gu_k as usize / 256 * 50,
        },
    ];

    for mat in &mats {
        println!(
            "{}: {} rows x {} K, packed {:.2} MiB, raw {:.2} MiB",
            mat.label,
            mat.n_rows,
            mat.k,
            mat.packed.len() as f64 / (1u64 << 20) as f64,
            mat.raw.len() as f64 / (1u64 << 20) as f64
        );
    }

    let max_m = *MS.iter().max().unwrap();
    let mut results: Vec<(String, Vec<CaseResult>)> = Vec::new();

    for mat in &mats {
        println!("\n==== {} ====", mat.label);
        let mg = MatGpu::new(&gpu, mat, max_m)?;
        let x = make_x(max_m, mat.k as usize);
        let mut rs = Vec::new();
        println!(
            "{:>3}  {:>9}  {:>9}  {:>9}  {:>10}  {:>10}  {:>9}  {:>9}  {:>9}  {:>10}",
            "M", "gemm ms", "tok/s", "w GB/s", "w-traffic", "TFLOP/s", "gemv ms", "gv GB/s", "speedup", "vs gemv"
        );
        for &m in &MS {
            let do_cpu = m <= 16;
            let r = run_case(&gpu, mat, &mg, m, &x, do_cpu)?;
            println!(
                "{:>3}  {:>9.3}  {:>9.1}  {:>9.2}  {:>10.2}  {:>10.3}  {:>9.3}  {:>9.2}  {:>8.2}x  {:>10.2e}",
                r.m,
                r.gemm_ms,
                r.m as f64 / r.gemm_ms * 1e3,
                r.weight_gbs_payload,
                r.weight_gbs_traffic,
                r.tflops,
                r.gemv_ms,
                r.gemv_gbs,
                r.gemv_ms / r.gemm_ms,
                r.err_gemv_rel
            );
            if let (Some(a), Some(rel)) = (r.err_cpu_abs, r.err_cpu_rel) {
                println!(
                    "      CPU ref: max_abs {:.3e}, rel {:.3e}; GPU-vs-GEMV abs {:.3e}, cos {:.9}",
                    a, rel, r.err_gemv_abs, r.cos_gemv
                );
                if rel > 5e-4 {
                    println!("      WARNING: CPU rel error above 5e-4");
                }
            }
            rs.push(r);
        }
        // Projection uses the M=256 case (full 64-token tiles).
        if let Some(r) = rs.iter().find(|r| r.m == 256) {
            let m256 = r.gemm_ms;
            // Reuse the same per-tensor number for the expert projection; dense
            // and expert GEMMs are projected separately below.
            let _ = m256;
        }
        results.push((mat.label.clone(), rs));
    }

    // Dense projection: average of q8_0/q6_K at M=256, plus q4 as a bound.
    let dense_ms: Vec<(String, f64)> = results
        .iter()
        .filter(|(l, _)| l.starts_with("q8_0") || l.starts_with("q6_K"))
        .map(|(l, rs)| {
            (
                l.clone(),
                rs.iter().find(|r| r.m == 256).map(|r| r.gemm_ms).unwrap_or(f64::NAN),
            )
        })
        .collect();
    let expert_ms = results
        .iter()
        .find(|(l, _)| l.starts_with("IQ1_S"))
        .and_then(|(_, rs)| rs.iter().find(|r| r.m == 256))
        .map(|r| r.gemm_ms)
        .unwrap_or(f64::NAN);
    let dmean = dense_ms.iter().map(|(_, v)| *v).sum::<f64>() / dense_ms.len().max(1) as f64;
    project("Q8_0+Q6_K mean", dmean, expert_ms);
    for (l, v) in &dense_ms {
        project(l, *v, expert_ms);
    }
    if let Some((_, rs)) = results.iter().find(|(l, _)| l.starts_with("q4_0")) {
        if let Some(r) = rs.iter().find(|r| r.m == 256) {
            project("q4_0 dense", r.gemm_ms, expert_ms);
        }
    }

    // Sensitivity: what the 500K gate looks like once the missing pieces are added.
    let d = dmean / 256.0;
    let e = expert_ms / 256.0;
    let base_ms = 48.0 * (3.833 * d + 12.0 * e);
    let attn_flops = 8.0 * 24.0 * 128.0 * 4.0 * 500_000.0f64 * 500_000.0 / 2.0
        + 40.0 * 24.0 * 128.0 * 4.0 * 500_000.0 * 1024.0;
    println!("\n=== 500K budget sensitivity (matmul measured, attention estimated) ===");
    println!(
        "  base weight matmul                {:7.1} min",
        base_ms * 500_000.0 / 60_000.0
    );
    println!(
        "  + loop control (+5% matmul)       {:7.1} min",
        base_ms * 1.05 * 500_000.0 / 60_000.0
    );
    println!(
        "  + down experts 2x slower          {:7.1} min",
        (base_ms * 1.05 + 4.0 * e * 48.0) * 500_000.0 / 60_000.0
    );
    for &t in &[4.5f64, 2.0, 1.0, 0.5] {
        let attn_min = attn_flops / (t * 1e12) / 60.0;
        println!(
            "  + attention {:.1} PFLOP at {:.1} TFLOP/s = {:6.1} min -> total {:7.1} min",
            attn_flops / 1e15, t, attn_min,
            (base_ms * 1.05 * 500_000.0 / 60_000.0) + attn_min
        );
    }
    let kv_s = 4.608e9 / 255e9;
    println!("  + KV write 4.608 GB at 255 GB/s  {:7.3} s", kv_s);
    println!();
    println!("current end-to-end 500K projections (not this matmul path):");
    println!("  ub128 cumulative (138.3 ms/token)  {:7.1} min -> FITS", 500_000.0 * 138.3 / 60_000.0);
    println!("  ub128 tail rate (4.29 tok/s)       {:7.1} min -> 1.08x over budget", 500_000.0 / 4.29 / 60.0);
    println!("  ub64 projection (~37 h)            {:7.1} min -> 1.23x over budget", 37.0 * 60.0);
    println!();
    println!("NOTE: the projection is weight-matmul time only. Attention is an");
    println!("estimate, not a kernel. Expert projection assumes 4096-token chunks so");
    println!("each expert sees ~256 rows. Down experts are assumed to run at the");
    println!("measured IQ1_S gate/up rate per MAC (Q2_0/NVFP4 not measured here).");
    Ok(())
}
