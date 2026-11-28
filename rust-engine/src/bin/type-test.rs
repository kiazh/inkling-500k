// type-test: engine GEMV kernels on real GGUF rows, CPU vs GPU.
//
// Covered in this pass: IQ4_XS (output head, new kernel) and IQ2_XXS / IQ2_XS /
// IQ2_S (expert gate/up, existing vk-bench kernels ported into the engine).
// Not yet covered: NVFP4 down (no kernel), Q4_K/Q5_K (layers 18-23 dense),
// IQ3_XXS (3 dense q tensors), and the full 201024-row output head (246 MB).
//
// x is a deterministic 2304-float vector; the weights are real GGUF rows.

use anyhow::{bail, Result};
use ash::vk;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;
#[path = "iq2_tables.rs"]
mod iq2_tables;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const IQ4XS_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv.spv");
const IQ2XXS_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv.spv");
const IQ2XS_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv.spv");
const IQ2S_SPV: &[u8] = include_bytes!("../../shaders/iq2s_gemv.spv");

const ROWS: usize = 256;
const N_EMBD: usize = 2304;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush {
    n_rows: u32,
    n_blocks: u32,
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

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

const IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn iq4xs_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let mut acc = 0.0f64;
    for s in 0..9usize {
        let b = &raw[s * 136..(s + 1) * 136];
        let d = half_to_f32(rd_u16(b, 0)) as f64;
        let sh = rd_u16(b, 2);
        for ib in 0..8usize {
            let ls = (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as u32)
                | ((((sh >> (2 * ib)) & 3) as u32) << 4);
            let dl = d * (ls as f64 - 32.0);
            for j in 0..16usize {
                let q = b[8 + ib * 16 + j];
                acc += dl * IQ4NL[(q & 0xf) as usize] as f64 * x[s * 256 + ib * 32 + j] as f64;
                acc += dl * IQ4NL[(q >> 4) as usize] as f64 * x[s * 256 + ib * 32 + 16 + j] as f64;
            }
        }
    }
    acc
}

fn iq2xxs_row_ref(w: &[u8], row: u32, x: &[f32]) -> f32 {
    const STRIDE: usize = 68;
    let mut acc = 0.0f32;
    for b in 0..9u32 {
        let base = (row * 9 + b) as usize * STRIDE;
        let d = half_to_f32(rd_u16(w, base));
        let mut accb = 0.0f32;
        for ib in 0..8u32 {
            let q0 = rd_u32(w, base + 4 + 8 * ib as usize);
            let q1 = rd_u32(w, base + 8 + 8 * ib as usize);
            let db = d * (0.5 + (q1 >> 28) as f32) * 0.25;
            let mut a = 0.0f32;
            for l in 0..4u32 {
                let idx = ((q0 >> (8 * l)) & 0xFF) as usize;
                let signs = iq2_tables::KSIGNS_IQ2XS[((q1 >> (7 * l)) & 127) as usize];
                let gv = iq2_tables::IQ2XXS_GRID[idx];
                let mut v = 0.0f32;
                for j in 0..8u32 {
                    let g = ((gv >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    v += g * s * x[(b * 256 + ib * 32 + l * 8 + j) as usize];
                }
                a += v;
            }
            accb += db * a;
        }
        acc += accb;
    }
    acc
}

fn iq2xs_row_ref(w: &[u8], row: u32, x: &[f32]) -> f32 {
    const STRIDE: usize = 76;
    let mut acc = 0.0f32;
    for b in 0..9u32 {
        let base = (row * 9 + b) as usize * STRIDE;
        let d = half_to_f32(rd_u16(w, base));
        let mut accb = 0.0f32;
        for ib in 0..8u32 {
            let sc = w[base + 68 + ib as usize];
            let db0 = d * (0.5 + (sc & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            for l in 0..4u32 {
                let q = rd_u16(w, base + 4 + 8 * ib as usize + 2 * l as usize);
                let idx = (q & 511) as usize;
                let signs = iq2_tables::KSIGNS_IQ2XS[(q >> 9) as usize];
                let gv = iq2_tables::IQ2XS_GRID[idx];
                let mut v = 0.0f32;
                for j in 0..8u32 {
                    let g = ((gv >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    v += g * s * x[(b * 256 + ib * 32 + l * 8 + j) as usize];
                }
                if l < 2 {
                    a0 += v;
                } else {
                    a1 += v;
                }
            }
            accb += db0 * a0 + db1 * a1;
        }
        acc += accb;
    }
    acc
}

fn iq2s_row_ref(w: &[u8], row: u32, x: &[f32]) -> f32 {
    const STRIDE: usize = 84;
    let mut acc = 0.0f32;
    for b in 0..9u32 {
        let base = (row * 9 + b) as usize * STRIDE;
        let d = half_to_f32(rd_u16(w, base));
        let mut accb = 0.0f32;
        for ib in 0..8u32 {
            let sc = w[base + 76 + ib as usize];
            let db0 = d * (0.5 + (sc & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let qh = w[base + 68 + ib as usize] as u32;
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            for l in 0..4u32 {
                let idx = (w[base + 4 + 4 * ib as usize + l as usize] as u32
                    | ((qh << (8 - 2 * l)) & 0x300)) as usize;
                let signs = w[base + 36 + 4 * ib as usize + l as usize];
                let gv = iq2_tables::IQ2S_GRID[idx];
                let mut v = 0.0f32;
                for j in 0..8u32 {
                    let g = ((gv >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    v += g * s * x[(b * 256 + ib * 32 + l * 8 + j) as usize];
                }
                if l < 2 {
                    a0 += v;
                } else {
                    a1 += v;
                }
            }
            accb += db0 * a0 + db1 * a1;
        }
        acc += accb;
    }
    acc
}

fn repack_iq2(raw: &[u8], block_bytes: usize, block_u32: usize) -> Vec<u32> {
    let blocks = raw.len() / block_bytes;
    let stride = block_u32 * 4;
    let mut out = vec![0u8; blocks * stride];
    for b in 0..blocks {
        let src = &raw[b * block_bytes..(b + 1) * block_bytes];
        let dst = &mut out[b * stride..(b + 1) * stride];
        dst[..2].copy_from_slice(&src[..2]);
        dst[4..4 + block_bytes - 2].copy_from_slice(&src[2..]);
    }
    out.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn check(name: &str, got: &[f32], want: &[f64], tol_abs: f64, tol_rel: f64) -> bool {
    let mut max_abs = 0.0f64;
    let mut peak = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        let d = (*g as f64 - *w).abs();
        if d > max_abs { max_abs = d; }
        if w.abs() > peak { peak = w.abs(); }
    }
    let rel = max_abs / peak.max(1e-12);
    let ok = max_abs <= tol_abs.max(tol_rel * peak);
    println!(
        "{:<34} rows={:<5} max_abs={:.3e} rel_peak={:.3e}  {}",
        name, got.len(), max_abs, rel, if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let gguf = Gguf::open(&model)?;
    let x: Vec<f32> = (0..N_EMBD)
        .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1)
        .collect();
    println!("== type-test: real GGUF rows, {ROWS} rows/type ==");

    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let dx = mk(N_EMBD as u64 * 4)?;
    let dy = mk(ROWS as u64 * 4)?;
    gpu.upload(&dx, &f32_bytes(&x))?;

    let p_iq4 = gpu.pipe(IQ4XS_SPV, 3, 8)?;
    let p_xxs = gpu.pipe(IQ2XXS_SPV, 5, 8)?;
    let p_xs = gpu.pipe(IQ2XS_SPV, 5, 8)?;
    let p_s = gpu.pipe(IQ2S_SPV, 5, 8)?;
    let d_grid_xxs = mk(256 * 8)?;
    let d_grid_xs = mk(512 * 8)?;
    let d_grid_s = mk(1024 * 8)?;
    gpu.upload(&d_grid_xxs, bytemuck::cast_slice(&iq2_tables::IQ2XXS_GRID))?;
    gpu.upload(&d_grid_xs, bytemuck::cast_slice(&iq2_tables::IQ2XS_GRID))?;
    gpu.upload(&d_grid_s, bytemuck::cast_slice(&iq2_tables::IQ2S_GRID))?;
    let d_signs = mk(128)?;
    gpu.upload(&d_signs, &iq2_tables::KSIGNS_IQ2XS)?;

    let mut ok = true;

    // IQ4_XS output head, first 256 rows.
    {
        let t = gguf.tensor_required("output.weight")?;
        if t.ggml_type != 23 { bail!("output.weight type {}", t.ggml_type); }
        let raw = gguf.read_rows(t, 0, ROWS as u64)?;
        let words = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<u32>>();
        let dw = mk((words.len() * 4) as u64)?;
        gpu.upload(&dw, bytemuck::cast_slice(&words))?;
        gpu.bind(&p_iq4, &[&dw, &dx, &dy]);
        gpu.run(|cmd| {
            gpu.dispatch(cmd, &p_iq4,
                bytemuck::bytes_of(&GemvPush { n_rows: ROWS as u32, n_blocks: 9 }),
                (ROWS as u32, 1, 1));
        })?;
        let got = bytes_to_f32(&gpu.download(&dy, (ROWS * 4) as u64)?);
        let want: Vec<f64> = (0..ROWS)
            .map(|r| iq4xs_row_dot(&raw[r * 1224..(r + 1) * 1224], &x))
            .collect();
        gpu.upload(&dx, &f32_bytes(&x))?;
        let mut mi = 0usize;
        for i in 1..got.len() {
            if (got[i] as f64 - want[i]).abs() > (got[mi] as f64 - want[mi]).abs() { mi = i; }
        }
        println!("IQ4_XS row {mi}: gpu={} cpu={} | rows0..3 gpu={:?} cpu={:?}",
            got[mi], want[mi], &got[..4], &want[..4].iter().map(|v| *v as f32).collect::<Vec<_>>());
        ok &= check("IQ4_XS output head", &got, &want, 2e-2, 3e-4);
        gpu.destroy_buffer(&dw);
    }

    // IQ2 expert gate/up, first 256 rows of expert 0.
    let iq2_cases: [(&str, &str, u32, usize, usize, &[u8], &gpu::Pipe, &gpu::Buf, bool); 3] = [
        ("blk.5.ffn_gate_up_exps.weight", "IQ2_XXS", 16, 66, 17, IQ2XXS_SPV, &p_xxs, &d_grid_xxs, true),
        ("blk.9.ffn_gate_up_exps.weight", "IQ2_XS", 17, 74, 19, IQ2XS_SPV, &p_xs, &d_grid_xs, true),
        ("blk.16.ffn_gate_up_exps.weight", "IQ2_S", 22, 82, 21, IQ2S_SPV, &p_s, &d_grid_s, true),
    ];
    for (name, label, ty, bb, bu, _spv, pipe, grid, _signs) in iq2_cases {
        let t = gguf.tensor_required(name)?;
        if t.ggml_type != ty { bail!("{name} type {}, expected {ty}", t.ggml_type); }
        let row_bytes = 9 * bb;
        let raw = gguf.read_rows(t, 0, ROWS as u64)?;
        let words = repack_iq2(&raw, bb, bu);
        let dw = mk((words.len() * 4) as u64)?;
        gpu.upload(&dw, bytemuck::cast_slice(&words))?;
        gpu.bind(pipe, &[&dw, grid, &d_signs, &dx, &dy]);
        let groups = ((ROWS as u32 + 13) / 14, 1, 1);
        gpu.run(|cmd| {
            gpu.dispatch(cmd, pipe,
                bytemuck::bytes_of(&GemvPush { n_rows: ROWS as u32, n_blocks: 9 }),
                groups);
        })?;
        let got = bytes_to_f32(&gpu.download(&dy, (ROWS * 4) as u64)?);
        let want: Vec<f64> = (0..ROWS)
            .map(|r| {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                // CPU refs take the repacked bytes.
                let stride = bu * 4;
                let mut packed = vec![0u8; 9 * stride];
                for b in 0..9 {
                    let src = &row[b * bb..(b + 1) * bb];
                    let dst = &mut packed[b * stride..(b + 1) * stride];
                    dst[..2].copy_from_slice(&src[..2]);
                    dst[4..4 + bb - 2].copy_from_slice(&src[2..]);
                }
                let v = match ty {
                    16 => iq2xxs_row_ref(&packed, 0, &x),
                    17 => iq2xs_row_ref(&packed, 0, &x),
                    _ => iq2s_row_ref(&packed, 0, &x),
                };
                v as f64
            })
            .collect();
        ok &= check(label, &got, &want, 5e-2, 5e-4);
        gpu.destroy_buffer(&dw);
    }

    println!("RESULT: {}", if ok { "PASS" } else { "FAIL" });
    if !ok { bail!("type-test failed"); }
    Ok(())
}
