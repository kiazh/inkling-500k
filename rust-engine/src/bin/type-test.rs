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
#[path = "iq3_table.rs"]
mod iq3_table;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const IQ4XS_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_gemv.spv");
const NVFP4_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv.spv");
const Q4K_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv.spv");
const Q5K_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv.spv");
const IQ3_SPV: &[u8] = include_bytes!("../../shaders/iq3xxs_gemv.spv");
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

fn ue4m3(b: u8) -> f64 {
    if b == 0 || b == 0x7f {
        return 0.0;
    }
    let e = (b >> 3) & 0xf;
    let man = b & 7;
    let raw = if e == 0 {
        (man as f64) * 2f64.powi(-9)
    } else {
        (1.0 + man as f64 / 8.0) * 2f64.powi(e as i32 - 7)
    };
    raw * 0.5
}

fn nvfp4_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    const KV: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    let nb = x.len() / 64;
    assert_eq!(raw.len(), nb * 36);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 36..(b + 1) * 36];
        for s in 0..4usize {
            let ds = ue4m3(blk[s]);
            for j in 0..8usize {
                let q = blk[4 + s * 8 + j];
                let v0 = KV[(q & 0xf) as usize] as f64;
                let v1 = KV[(q >> 4) as usize] as f64;
                acc += ds * v0 * x[b * 64 + s * 16 + j] as f64;
                acc += ds * v1 * x[b * 64 + s * 16 + 8 + j] as f64;
            }
        }
    }
    acc
}

fn get_scale_min(q: &[u8], j: usize) -> (u32, u32) {
    if j < 4 {
        ((q[j] & 63) as u32, (q[j + 4] & 63) as u32)
    } else {
        (
            ((q[j + 4] & 0xf) as u32) | (((q[j - 4] >> 6) as u32) << 4),
            ((q[j + 4] >> 4) as u32) | (((q[j] >> 6) as u32) << 4),
        )
    }
}

fn q4k_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len() / 256;
    assert_eq!(raw.len(), nb * 144);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 144..(b + 1) * 144];
        let d = half_to_f32(rd_u16(blk, 0)) as f64;
        let dmin = half_to_f32(rd_u16(blk, 2)) as f64;
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        for j in 0..4usize {
            let (sc0, m0) = get_scale_min(scales, 2 * j);
            let (sc1, m1) = get_scale_min(scales, 2 * j + 1);
            let d1 = d * sc0 as f64;
            let mm1 = dmin * m0 as f64;
            let d2 = d * sc1 as f64;
            let mm2 = dmin * m1 as f64;
            for l in 0..32usize {
                let q = qs[j * 32 + l];
                acc += (d1 * (q & 0xf) as f64 - mm1) * x[b * 256 + j * 64 + l] as f64;
                acc += (d2 * (q >> 4) as f64 - mm2) * x[b * 256 + j * 64 + 32 + l] as f64;
            }
        }
    }
    acc
}

fn q5k_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len() / 256;
    assert_eq!(raw.len(), nb * 176);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 176..(b + 1) * 176];
        let d = half_to_f32(rd_u16(blk, 0)) as f64;
        let dmin = half_to_f32(rd_u16(blk, 2)) as f64;
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let ql = &blk[48..176];
        for j in 0..4usize {
            let (sc0, m0) = get_scale_min(scales, 2 * j);
            let (sc1, m1) = get_scale_min(scales, 2 * j + 1);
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

fn iq3_row_dot(raw: &[u8], x: &[f32]) -> f64 {
    let nb = x.len() / 256;
    assert_eq!(raw.len(), nb * 98);
    let mut acc = 0.0f64;
    for b in 0..nb {
        let blk = &raw[b * 98..(b + 1) * 98];
        let d = half_to_f32(rd_u16(blk, 0)) as f64;
        let qs = &blk[2..66];
        let ss = &blk[66..98];
        for ib in 0..8usize {
            let aux = rd_u32(ss, 4 * ib);
            let db = d * (0.5 + (aux >> 28) as f64) * 0.5;
            for l in 0..4usize {
                let signs = iq2_tables::KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g0 = iq3_table::IQ3XXS_GRID[qs[ib * 8 + 2 * l] as usize];
                let g1 = iq3_table::IQ3XXS_GRID[qs[ib * 8 + 2 * l + 1] as usize];
                for j in 0..4usize {
                    let v0 = ((g0 >> (8 * j)) & 0xff) as f64;
                    let v1 = ((g1 >> (8 * j)) & 0xff) as f64;
                    let s0 = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    let s1 = if signs & (1 << (j + 4)) != 0 { -1.0 } else { 1.0 };
                    acc += db * v0 * s0 * x[b * 256 + ib * 32 + l * 8 + j] as f64;
                    acc += db * v1 * s1 * x[b * 256 + ib * 32 + l * 8 + 4 + j] as f64;
                }
            }
        }
    }
    acc
}

fn repack_iq3(raw: &[u8]) -> Vec<u32> {
    let blocks = raw.len() / 98;
    let mut out = vec![0u8; blocks * 100];
    for b in 0..blocks {
        let src = &raw[b * 98..(b + 1) * 98];
        let dst = &mut out[b * 100..(b + 1) * 100];
        dst[0..2].copy_from_slice(&src[0..2]);
        dst[4..68].copy_from_slice(&src[2..66]);
        dst[68..100].copy_from_slice(&src[66..98]);
    }
    out.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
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

fn packed_chunk(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words { out.extend_from_slice(&w.to_le_bytes()); }
    out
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
    let dump = std::env::args()
        .position(|a| a == "--dump")
        .and_then(|i| std::env::args().nth(i + 1));
    let x: Vec<f32> = (0..N_EMBD)
        .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1)
        .collect();
    println!("== type-test: real GGUF rows, {ROWS} rows/type ==");
    if std::env::args().any(|a| a == "--cpu-only") {
        let mut dump_raw = |name: &str, raw: &[u8], dot: f64| -> Result<()> {
            println!("cpu row0 {name} = {dot:.9e}");
            if let Some(dir) = &dump {
                std::fs::create_dir_all(dir)?;
                std::fs::write(format!("{dir}/{name}_r0.bin"), raw)?;
                std::fs::write(format!("{dir}/x.bin"), f32_bytes(&x))?;
            }
            Ok(())
        };
        {
            let t = gguf.tensor_required("blk.5.ffn_down_exps.weight")?;
            let raw = gguf.read_rows(t, 0, 1)?;
            dump_raw("nvfp4", &raw, nvfp4_row_dot(&raw, &x[..1152]))?;
        }
        {
            let t = gguf.tensor_required("blk.23.attn_q.weight")?;
            let raw = gguf.read_rows(t, 0, 1)?;
            dump_raw("Q4_K_attn_q", &raw, q4k_row_dot(&raw, &x))?;
        }
        {
            let t = gguf.tensor_required("blk.23.attn_k.weight")?;
            let raw = gguf.read_rows(t, 0, 1)?;
            dump_raw("Q5_K_attn_k", &raw, q5k_row_dot(&raw, &x))?;
        }
        {
            let t = gguf.tensor_required("blk.20.attn_q.weight")?;
            let raw = gguf.read_rows(t, 0, 1)?;
            dump_raw("IQ3_XXS", &raw, iq3_row_dot(&raw, &x))?;
        }
        {
            let t = gguf.tensor_required("output.weight")?;
            let raw = gguf.read_rows(t, 0, 1)?;
            dump_raw("IQ4_XS", &raw, iq4xs_row_dot(&raw, &x))?;
        }
        for (name, label) in [
            ("blk.5.ffn_gate_up_exps.weight", "IQ2_XXS"),
            ("blk.9.ffn_gate_up_exps.weight", "IQ2_XS"),
            ("blk.16.ffn_gate_up_exps.weight", "IQ2_S"),
        ] {
            let t = gguf.tensor_required(name)?;
            let raw = gguf.read_rows(t, 0, 1)?;
            let bb = match label { "IQ2_XXS" => 66, "IQ2_XS" => 74, _ => 82 };
            let packed = repack_iq2(&raw, bb, if bb == 66 { 17 } else if bb == 74 { 19 } else { 21 });
            let v = match label {
                "IQ2_XXS" => iq2xxs_row_ref(&packed_chunk(&packed), 0, &x),
                "IQ2_XS" => iq2xs_row_ref(&packed_chunk(&packed), 0, &x),
                _ => iq2s_row_ref(&packed_chunk(&packed), 0, &x),
            };
            dump_raw(label, &raw, v as f64)?;
        }
        return Ok(());
    }
    if let Some(dir) = &dump {
        std::fs::create_dir_all(dir)?;
        std::fs::write(format!("{dir}/x.bin"), f32_bytes(&x))?;
    }

    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let dx = mk(N_EMBD as u64 * 4)?;
    let dy = mk(ROWS as u64 * 4)?;
    gpu.upload(&dx, &f32_bytes(&x))?;

    let p_iq4 = gpu.pipe(IQ4XS_SPV, 3, 8)?;
    let p_nvfp4 = gpu.pipe(NVFP4_SPV, 3, 8)?;
    let p_q4k = gpu.pipe(Q4K_SPV, 3, 8)?;
    let p_q5k = gpu.pipe(Q5K_SPV, 3, 8)?;
    let p_iq3 = gpu.pipe(IQ3_SPV, 5, 8)?;
    let d_grid_iq3 = mk(256 * 4)?;
    gpu.upload(&d_grid_iq3, bytemuck::cast_slice(&iq3_table::IQ3XXS_GRID))?;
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
                ((ROWS as u32 + 6) / 7, 1, 1));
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
        println!("cpu row0 IQ4_XS = {:.9e}", want[0]);
        if let Some(dir) = &dump { std::fs::write(format!("{dir}/iq4xs_r0.bin"), &raw[..1224])?; }
        ok &= check("IQ4_XS output head", &got, &want, 2e-2, 3e-4);
        gpu.destroy_buffer(&dw);
    }

    // NVFP4 down, first 256 rows of expert 0.
    {
        let t = gguf.tensor_required("blk.5.ffn_down_exps.weight")?;
        if t.ggml_type != 40 { bail!("down type {}", t.ggml_type); }
        let raw = gguf.read_rows(t, 0, ROWS as u64)?;
        let words = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<u32>>();
        let dw = mk((words.len() * 4) as u64)?;
        gpu.upload(&dw, bytemuck::cast_slice(&words))?;
        gpu.bind(&p_nvfp4, &[&dw, &dx, &dy]);
        gpu.run(|cmd| {
            gpu.dispatch(cmd, &p_nvfp4,
                bytemuck::bytes_of(&GemvPush { n_rows: ROWS as u32, n_blocks: 18 }),
                (ROWS as u32, 1, 1));
        })?;
        let got = bytes_to_f32(&gpu.download(&dy, (ROWS * 4) as u64)?);
        let want: Vec<f64> = (0..ROWS)
            .map(|r| nvfp4_row_dot(&raw[r * 648..(r + 1) * 648], &x[..1152]))
            .collect();
        println!("cpu row0 NVFP4 = {:.9e}", want[0]);
        if let Some(dir) = &dump { std::fs::write(format!("{dir}/nvfp4_r0.bin"), &raw[..648])?; }
        ok &= check("NVFP4 down", &got, &want, 5e-2, 5e-4);
        gpu.destroy_buffer(&dw);
    }

    // Q4_K / Q5_K dense, first 256 rows.
    for (name, label, ty, bb, dot_fn, pipe) in [
        ("blk.23.attn_q.weight", "Q4_K attn_q", 12u32, 144usize, q4k_row_dot as fn(&[u8], &[f32]) -> f64, &p_q4k),
        ("blk.23.attn_k.weight", "Q5_K attn_k", 13u32, 176usize, q5k_row_dot as fn(&[u8], &[f32]) -> f64, &p_q5k),
    ] {
        let t = gguf.tensor_required(name)?;
        if t.ggml_type != ty { bail!("{name} type {}, expected {ty}", t.ggml_type); }
        let row_bytes = 9 * bb;
        let raw = gguf.read_rows(t, 0, ROWS as u64)?;
        let words = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<u32>>();
        let dw = mk((words.len() * 4) as u64)?;
        gpu.upload(&dw, bytemuck::cast_slice(&words))?;
        gpu.bind(pipe, &[&dw, &dx, &dy]);
        gpu.run(|cmd| {
            gpu.dispatch(cmd, pipe,
                bytemuck::bytes_of(&GemvPush { n_rows: ROWS as u32, n_blocks: 9 }),
                (ROWS as u32, 1, 1));
        })?;
        let got = bytes_to_f32(&gpu.download(&dy, (ROWS * 4) as u64)?);
        let want: Vec<f64> = (0..ROWS)
            .map(|r| dot_fn(&raw[r * row_bytes..(r + 1) * row_bytes], &x))
            .collect();
        ok &= check(label, &got, &want, 5e-2, 5e-4);
        gpu.destroy_buffer(&dw);
    }

    // IQ3_XXS dense q, first 256 rows.
    {
        let t = gguf.tensor_required("blk.20.attn_q.weight")?;
        if t.ggml_type != 18 { bail!("IQ3 q type {}", t.ggml_type); }
        let raw = gguf.read_rows(t, 0, ROWS as u64)?;
        let words = repack_iq3(&raw);
        let dw = mk((words.len() * 4) as u64)?;
        gpu.upload(&dw, bytemuck::cast_slice(&words))?;
        gpu.bind(&p_iq3, &[&dw, &d_grid_iq3, &d_signs, &dx, &dy]);
        gpu.run(|cmd| {
            gpu.dispatch(cmd, &p_iq3,
                bytemuck::bytes_of(&GemvPush { n_rows: ROWS as u32, n_blocks: 9 }),
                (ROWS as u32, 1, 1));
        })?;
        let got = bytes_to_f32(&gpu.download(&dy, (ROWS * 4) as u64)?);
        let want: Vec<f64> = (0..ROWS)
            .map(|r| iq3_row_dot(&raw[r * 882..(r + 1) * 882], &x))
            .collect();
        println!("cpu row0 IQ3_XXS = {:.9e}", want[0]);
        if let Some(dir) = &dump { std::fs::write(format!("{dir}/iq3_r0.bin"), &raw[..882])?; }
        ok &= check("IQ3_XXS attn_q", &got, &want, 5e-2, 5e-4);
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
        println!("cpu row0 {label} = {:.9e}", want[0]);
        if let Some(dir) = &dump {
            let safe = label.replace(' ', "_");
            std::fs::write(format!("{dir}/{safe}_r0.bin"), &raw[..row_bytes])?;
        }
        ok &= check(label, &got, &want, 5e-2, 5e-4);
        gpu.destroy_buffer(&dw);
    }

    println!("RESULT: {}", if ok { "PASS" } else { "FAIL" });
    if !ok { bail!("type-test failed"); }
    Ok(())
}
