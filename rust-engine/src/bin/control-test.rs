// control-test: loop-control op from real blk.6 weights.
//
// gate = rms_norm([cur; message]) (2 rows, eps 1e-6)
// down = ctrl_down[4608,64] @ gate
// gain = tanh(ctrl_gain[64,2304] @ down)
// forget = tanh(ctrl_forget[64,2304] @ down)
// out = cur - forget*cur + gain*message
//
// cur/message are real normalized token embeddings (tokens 1000/1001); the
// weights are the real blk.6 loop_q control tensors.

use anyhow::{bail, Result};
use ash::vk;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const RMS_ROWS_SPV: &[u8] = include_bytes!("../../shaders/rms_rows.spv");
const F32_GEMV_SPV: &[u8] = include_bytes!("../../shaders/f32_gemv.spv");
const APPLY_SPV: &[u8] = include_bytes!("../../shaders/control_apply.spv");
const N: usize = 2304;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush {
    n_rows: u32,
    n_cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsPush {
    n: u32,
    eps: f32,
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
            while m & 0x400 == 0 { m <<= 1; e -= 1; }
            (sign << 31) | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut s = 0.0f64;
    for &v in x { s += (v as f64) * (v as f64); }
    let inv = 1.0 / ((s / x.len() as f64) + eps as f64).sqrt();
    x.iter().zip(w).map(|(&v, &wv)| (v as f64 * inv * wv as f64) as f32).collect()
}

fn load_x0(g: &Gguf, token: u64) -> Result<Vec<f32>> {
    let t = g.tensor_required("token_embd.weight")?;
    let raw = g.read_rows(t, token, 1)?;
    const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    let mut emb = vec![0.0f32; N];
    for s in 0..9 {
        let b = &raw[s * 136..(s + 1) * 136];
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
        let sh = u16::from_le_bytes([b[2], b[3]]);
        for ib in 0..8 {
            let sl = b[4 + ib / 2];
            let ls = (((sl >> (4 * (ib % 2))) & 0xf) as u32) | ((((sh >> (2 * ib)) & 3) as u32) << 4);
            let dl = d * (ls as f64 - 32.0);
            for j in 0..16 {
                let q = b[8 + ib * 16 + j];
                emb[s * 256 + ib * 32 + j] = (dl * IQ4NL[(q & 0xf) as usize] as f64) as f32;
                emb[s * 256 + ib * 32 + 16 + j] = (dl * IQ4NL[(q >> 4) as usize] as f64) as f32;
            }
        }
    }
    let w = bytes_to_f32(&g.read_tensor(g.tensor_required("token_embd_norm.weight")?)?);
    let eps = g.meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
    Ok(rms_norm(&emb, &w, eps))
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..a.len() { s += a[i] as f64 * b[i] as f64; }
    s
}

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let g = Gguf::open(&model)?;
    let cur = load_x0(&g, 1000)?;
    let msg = load_x0(&g, 1001)?;
    let wd = bytes_to_f32(&g.read_tensor(g.tensor_required("blk.6.loop_q_ctrl_down.weight")?)?);
    let wg = bytes_to_f32(&g.read_tensor(g.tensor_required("blk.6.loop_q_ctrl_gain.weight")?)?);
    let wf = bytes_to_f32(&g.read_tensor(g.tensor_required("blk.6.loop_q_ctrl_forget.weight")?)?);
    if wd.len() != 4608 * 64 || wg.len() != 64 * 2304 || wf.len() != 64 * 2304 {
        bail!("control weight shape");
    }

    // CPU reference.
    let mut cat = Vec::with_capacity(2 * N);
    cat.extend_from_slice(&cur);
    cat.extend_from_slice(&msg);
    let mut gate = vec![0.0f32; 2 * N];
    for row in 0..2 {
        let s = &cat[row * N..(row + 1) * N];
        let n2: f64 = s.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let inv = 1.0 / ((n2 / N as f64) + 1e-6).sqrt();
        for i in 0..N { gate[row * N + i] = (s[i] as f64 * inv) as f32; }
    }
    let mut down = vec![0.0f64; 64];
    for r in 0..64 {
        down[r] = dot(&wd[r * 4608..(r + 1) * 4608], &gate);
    }
    let down32: Vec<f32> = down.iter().map(|v| *v as f32).collect();
    let mut gain_raw = vec![0.0f64; N];
    let mut forget_raw = vec![0.0f64; N];
    for r in 0..N {
        gain_raw[r] = dot(&wg[r * 64..(r + 1) * 64], &down32);
        forget_raw[r] = dot(&wf[r * 64..(r + 1) * 64], &down32);
    }
    let gain: Vec<f64> = gain_raw.iter().map(|v| v.tanh()).collect();
    let forget: Vec<f64> = forget_raw.iter().map(|v| v.tanh()).collect();
    let mut want = vec![0.0f64; N];
    for i in 0..N {
        want[i] = cur[i] as f64 - forget[i] * cur[i] as f64 + gain[i] * msg[i] as f64;
    }

    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let dcur = mk((N * 4) as u64)?;
    let dmsg = mk((N * 4) as u64)?;
    let dcat = mk((2 * N * 4) as u64)?;
    let dgate = mk((2 * N * 4) as u64)?;
    let ddown = mk((64 * 4) as u64)?;
    let dgain = mk((N * 4) as u64)?;
    let dforget = mk((N * 4) as u64)?;
    let dout = mk((N * 4) as u64)?;
    let dwd = mk((wd.len() * 4) as u64)?;
    let dwg = mk((wg.len() * 4) as u64)?;
    let dwf = mk((wf.len() * 4) as u64)?;
    gpu.upload(&dcur, &f32_bytes(&cur))?;
    gpu.upload(&dmsg, &f32_bytes(&msg))?;
    gpu.upload(&dcat, &f32_bytes(&cat))?;
    gpu.upload(&dwd, &f32_bytes(&wd))?;
    gpu.upload(&dwg, &f32_bytes(&wg))?;
    gpu.upload(&dwf, &f32_bytes(&wf))?;
    let p_rms = gpu.pipe(RMS_ROWS_SPV, 2, 8)?;
    let p_down = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
    let p_gain = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
    let p_forget = gpu.pipe(F32_GEMV_SPV, 3, 8)?;
    let p_apply = gpu.pipe(APPLY_SPV, 5, 4)?;
    gpu.bind(&p_rms, &[&dcat, &dgate]);
    gpu.bind(&p_down, &[&dwd, &dgate, &ddown]);
    gpu.bind(&p_gain, &[&dwg, &ddown, &dgain]);
    gpu.bind(&p_forget, &[&dwf, &ddown, &dforget]);
    gpu.bind(&p_apply, &[&dcur, &dmsg, &dgain, &dforget, &dout]);
    gpu.run(|cmd| {
        gpu.dispatch(cmd, &p_rms, bytemuck::bytes_of(&RmsPush { n: N as u32, eps: 1e-6 }), (2, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &p_down, bytemuck::bytes_of(&GemvPush { n_rows: 64, n_cols: 4608 }), (64, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &p_gain, bytemuck::bytes_of(&GemvPush { n_rows: N as u32, n_cols: 64 }), (N as u32, 1, 1));
        gpu.dispatch(cmd, &p_forget, bytemuck::bytes_of(&GemvPush { n_rows: N as u32, n_cols: 64 }), (N as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &p_apply, bytemuck::bytes_of(&(N as u32)), ((N as u32 + 63) / 64, 1, 1));
    })?;
    let gate_g = bytes_to_f32(&gpu.download(&dgate, (2 * N * 4) as u64)?);
    let down_g = bytes_to_f32(&gpu.download(&ddown, (64 * 4) as u64)?);
    let gain_g = bytes_to_f32(&gpu.download(&dgain, (N * 4) as u64)?);
    let forget_g = bytes_to_f32(&gpu.download(&dforget, (N * 4) as u64)?);
    let out_g = bytes_to_f32(&gpu.download(&dout, (N * 4) as u64)?);
    let chk = |name: &str, got: &[f32], want: &[f64]| {
        let mut m = 0.0f64;
        let mut p = 0.0f64;
        for (a, b) in got.iter().zip(want.iter()) { m = m.max((*a as f64 - *b).abs()); p = p.max(b.abs()); }
        println!("{name}: max_abs={m:.3e} rel={:.3e}", m / p.max(1e-12));
        m
    };
    let m_gate = chk("gate rms", &gate_g, &gate.iter().map(|v| *v as f64).collect::<Vec<_>>());
    let m_down = chk("down", &down_g, &down);
    let m_gain = chk("gain raw", &gain_g, &gain_raw);
    let m_forget = chk("forget raw", &forget_g, &forget_raw);
    let m_out = chk("control out", &out_g, &want);
    if m_gate > 1e-5 || m_down > 1e-5 || m_gain > 1e-5 || m_forget > 1e-5 || m_out > 1e-5 {
        bail!("control mismatch");
    }
    println!("RESULT: PASS");
    Ok(())
}
