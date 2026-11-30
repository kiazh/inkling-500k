// ffn-lut-bench: the expert FFN gate/up (IQ2_XXS) and down (Q2_0) GEMVs on the
// real weights of one layer, with the shipped kernels as the reference.
//
// Reads only the 8 (or N) expert slices of `blk.L.ffn_gate_up_exps.weight` and
// `blk.L.ffn_down_exps.weight` out of the GGUF, repacks them exactly as
// `build_bank` does, and runs each kernel against the same x / ids.
//
// Correctness is bit-identity: every variant's output is compared to the
// shipped kernel's as raw f32 bits, and max_abs is printed for information.
//
//   ffn-lut-bench <gguf> [--layer 7] [--experts 8] [--reps 12]
//
// Hot = 12 back-to-back dispatches in one submit, so the weight slice stays in
// the Infinity Cache after the first. `--experts 128` deliberately exceeds the
// 96 MB IC and is the DRAM-cold stream rate for the same kernel.

use anyhow::{bail, Result};
use ash::vk;
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;
#[path = "iq2_tables.rs"]
mod iq2_tables;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const GU_SHPR: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_fast.spv");
const GU_S112: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_shape112.spv");
const GU_S56: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_shape56.spv");
const GU_S28: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_shape28.spv");
const GU_S14: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_shape14.spv");
const GU_LUT: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_lut.spv");
const GU_LUT56: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_lut56.spv");
const GU_LUT28: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_lut28.spv");
const GU_LUT16: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_lut16.spv");
const DN_SHPR: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_ilp4.spv");
const DN_S56: &[u8] = include_bytes!("../../shaders/q2_0_gemv_shape56.spv");
const DN_S28: &[u8] = include_bytes!("../../shaders/q2_0_gemv_shape28.spv");
const DN_LUT: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_lut.spv");
const DN_LUT28: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_lut28.spv");
const GU_DNOG: &[u8] = include_bytes!("../../shaders/iq2xxs_diag_nog.spv");
const GU_DNOX: &[u8] = include_bytes!("../../shaders/iq2xxs_diag_nox.spv");
const GU_DNOGX: &[u8] = include_bytes!("../../shaders/iq2xxs_diag_nogx.spv");
const GU_I4A28: &[u8] = include_bytes!("../../shaders/iq2xxs_ilp4a_28.spv");
const GU_I4A56: &[u8] = include_bytes!("../../shaders/iq2xxs_ilp4a_56.spv");
const GU_I4A112: &[u8] = include_bytes!("../../shaders/iq2xxs_ilp4a_112.spv");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GuPush {
    n_rows: u32,
    n_blocks: u32,
    rows_per_expert: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DnPush {
    n_rows: u32,
    n_blocks: u32,
    rows_per_expert: u32,
    x_stride: u32,
}

const N_ROWS: u32 = 2304;
const GU_BLOCK: usize = 68; // repacked 256-value IQ2_XXS block
const DN_BLOCK: usize = 20; // repacked 64-value Q2_0 block

fn repack(raw: &[u8], from: usize, to: usize) -> Vec<u8> {
    let blocks = raw.len() / from;
    let mut out = vec![0u8; blocks * to];
    for b in 0..blocks {
        let s = &raw[b * from..(b + 1) * from];
        let d = &mut out[b * to..(b + 1) * to];
        d[..2].copy_from_slice(&s[..2]);
        d[4..to].copy_from_slice(&s[2..from]);
    }
    out
}

/// 256-entry float table, 8 values per entry: the IQ2_XXS grid bytes as floats.
fn gu_lut_table() -> Vec<u8> {
    let mut out = Vec::with_capacity(256 * 32);
    for e in &iq2_tables::IQ2XXS_GRID {
        for j in 0..8 {
            let v = ((e >> (8 * j)) & 0xFF) as u8 as f32;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// 256-entry float4 table: a packed byte is four 2-bit codes, weight = code - 1.
fn q2_lut_table() -> Vec<u8> {
    let mut out = Vec::with_capacity(256 * 16);
    for q in 0..256u32 {
        for j in 0..4 {
            let c = ((q >> (2 * j)) & 3) as i32 - 1;
            out.extend_from_slice(&(c as f32).to_le_bytes());
        }
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = args.get(1).cloned().unwrap_or_else(|| {
        r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string()
    });
    let av = |k: &str, d: u32| -> u32 {
        args.iter().position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let layer = av("--layer", 7);
    let n_exp = av("--experts", 8);
    let reps = av("--reps", 12);

    let g = Gguf::open(&model)?;
    let t_gu = g.tensor_required(&format!("blk.{layer}.ffn_gate_up_exps.weight"))?;
    let t_dn = g.tensor_required(&format!("blk.{layer}.ffn_down_exps.weight"))?;
    if t_gu.ggml_type != 16 { bail!("gu type {} != IQ2_XXS(16)", t_gu.ggml_type); }
    if t_dn.ggml_type != 42 { bail!("dn type {} != Q2_0(42)", t_dn.ggml_type); }

    let raw_gu = g.read_rows(t_gu, 0, (n_exp as u64) * N_ROWS as u64)?;
    let gu = repack(&raw_gu, 66, GU_BLOCK);
    let raw_dn = g.read_rows(t_dn, 0, (n_exp as u64) * N_ROWS as u64)?;
    let dn = repack(&raw_dn, 18, DN_BLOCK);
    let gu_eb = N_ROWS as usize * 9 * GU_BLOCK;
    let dn_eb = N_ROWS as usize * 18 * DN_BLOCK;
    drop(raw_gu);
    drop(raw_dn);

    let words_gu: Vec<u32> = gu.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let words_dn: Vec<u32> = dn.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let n_gu_words = words_gu.len() as u64;
    let n_dn_words = words_dn.len() as u64;
    println!("layer {layer}: {n_exp} experts, gu {:.3} MB/expert, dn {:.3} MB/expert",
        gu_eb as f64 / 1e6, dn_eb as f64 / 1e6);

    if args.iter().any(|a| a == "--f16probe") {
        return f16_probe(&gu, n_exp, av("--rows", 256) as usize);
    }

    let gpu = Gpu::new()?;
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mk = |bytes: u64| gpu.create_buffer(bytes, usage, false);
    let w_gu = mk(gu.len() as u64)?;
    let w_dn = mk(dn.len() as u64)?;
    gpu.upload(&w_gu, bytemuck::cast_slice(&words_gu))?;
    gpu.upload(&w_dn, bytemuck::cast_slice(&words_dn))?;
    drop(words_gu);
    drop(words_dn);

    let grid = mk(256 * 8)?;
    gpu.upload(&grid, bytemuck::cast_slice(&iq2_tables::IQ2XXS_GRID))?;
    let signs = mk(128)?;
    gpu.upload(&signs, &iq2_tables::KSIGNS_IQ2XS)?;
    let glut = mk(256 * 32)?;
    gpu.upload(&glut, &gu_lut_table())?;
    let glut16 = mk(256 * 16)?;
    let mut g16 = Vec::with_capacity(256 * 16);
    for e in &iq2_tables::IQ2XXS_GRID {
        for j in 0..8 {
            let v = ((e >> (8 * j)) & 0xFF) as u8 as f32;
            g16.extend_from_slice(&half_bits(v).to_le_bytes());
        }
    }
    gpu.upload(&glut16, &g16)?;
    let qlut = mk(256 * 16)?;
    gpu.upload(&qlut, &q2_lut_table())?;

    let mut xn: Vec<f32> = (0..N_ROWS).map(|i| ((i as f32) * 0.00037).sin() * 0.5 + 1.0).collect();
    let x_gu = mk((N_ROWS * 4) as u64)?;
    gpu.upload(&x_gu, &f32_bytes(&xn))?;
    let xa: Vec<f32> = (0..n_exp as usize * 1152)
        .map(|i| ((i as f32) * 0.00021).cos() * 0.5 + 1.0).collect();
    let x_dn = mk((xa.len() * 4) as u64)?;
    gpu.upload(&x_dn, &f32_bytes(&xa))?;
    let y_gu = mk((n_exp as u64) * N_ROWS as u64 * 4)?;
    let y_dn = mk((n_exp as u64) * N_ROWS as u64 * 4)?;
    let ids: Vec<u32> = (0..n_exp).collect();
    let ids_b = mk((ids.len() * 4) as u64)?;
    gpu.upload(&ids_b, bytemuck::cast_slice(&ids))?;
    let _ = &mut xn;

    // ---- pipes
    // (label, spv, rows_per_wg, is_lut_table)
    let gu_vars: [(&str, &[u8], u32, bool); 30] = [
        ("gu-shipped", GU_SHPR, 112, false),
        ("gu-s112", GU_S112, 112, false),
        ("gu-s56", GU_S56, 56, false),
        ("gu-s28", GU_S28, 28, false),
        ("gu-s14", GU_S14, 14, false),
        ("gu-lut112", GU_LUT, 112, true),
        ("gu-lut56", GU_LUT56, 56, true),
        ("gu-lut28", GU_LUT28, 28, true),
        ("gu-lut16", GU_LUT16, 112, false),
        ("diag-nog", GU_DNOG, 28, false),
        ("diag-nox", GU_DNOX, 28, false),
        ("diag-nogx", GU_DNOGX, 28, false),
        ("gu-i4a28", GU_I4A28, 28, false),
        ("gu-i4a56", GU_I4A56, 56, false),
        ("gu-i4a112", GU_I4A112, 112, false),
        ("gu-m28o", GU_MAP28O, 28, false),
        ("gu-m56o", GU_MAP56O, 56, false),
        ("gu-m14o", GU_MAP14O, 14, false),
        ("gu-lds28", GU_LDS28, 28, false),
        ("gu-lds56", GU_LDS56, 56, false),
        ("gu-par28", GU_PAR28, 28, false),(
        "gu-ldsp28", GU_LDSP28, 28, false),
        ("gu-r2", GU_R2, 28, false),
        ("gu-r2p", GU_R2P, 28, false),
        ("gu-r1", GU_R1, 28, false),
        ("gu-r1p", GU_R1P, 28, false),
        ("gu-r4p", GU_R4P, 28, false),
        ("gu-r4p56", GU_R4P56, 56, false),
        ("gu-r2p56", GU_R2P56, 56, false),
        ("gu-smem56", GU_SMEM, 56, false),
    ];
    let dn_vars: [(&str, &[u8], u32, bool); 5] = [
        ("dn-shipped", DN_SHPR, 56, false),
        ("dn-s56", DN_S56, 56, false),
        ("dn-s28", DN_S28, 28, false),
        ("dn-lut56", DN_LUT, 56, true),
        ("dn-lut28", DN_LUT28, 28, true),
    ];

    let gu_push = GuPush { n_rows: N_ROWS, n_blocks: 9, rows_per_expert: N_ROWS };
    let dn_push = DnPush { n_rows: N_ROWS, n_blocks: 18, rows_per_expert: N_ROWS, x_stride: 1152 };
    let bytes_gu = n_exp as u64 * gu_eb as u64;
    let bytes_dn = n_exp as u64 * dn_eb as u64;
    let n_y = (n_exp as u64) * N_ROWS as u64;
    let only = args.iter().position(|a| a == "--only")
        .and_then(|i| args.get(i + 1)).cloned().unwrap_or_default();

    // build every pipe, bind the right table per variant
    let mut gus = Vec::new();
    for (label, spv, rows, lut) in gu_vars {
        let p = gpu.pipe(spv, 6, 16)?;
        if lut {
            gpu.bind(&p, &[&w_gu, &glut, &signs, &x_gu, &y_gu, &ids_b]);
        } else if std::ptr::eq(spv.as_ptr(), GU_LUT16.as_ptr()) {
            gpu.bind(&p, &[&w_gu, &glut16, &signs, &x_gu, &y_gu, &ids_b]);
        } else {
            gpu.bind(&p, &[&w_gu, &grid, &signs, &x_gu, &y_gu, &ids_b]);
        }
        gus.push((label, p, rows));
    }
    let mut dns = Vec::new();
    for (label, spv, rows, lut) in dn_vars {
        let p = gpu.pipe(spv, if lut { 5 } else { 4 }, 16)?;
        if lut {
            gpu.bind(&p, &[&w_dn, &x_dn, &y_dn, &ids_b, &qlut]);
        } else {
            gpu.bind(&p, &[&w_dn, &x_dn, &y_dn, &ids_b]);
        }
        dns.push((label, p, rows));
    }

    // ---- reference output from the shipped kernels
    gpu.run(|cmd| {
        gpu.dispatch(cmd, &gus[0].1, bytemuck::bytes_of(&gu_push), ((N_ROWS + 111) / 112, n_exp, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &dns[0].1, bytemuck::bytes_of(&dn_push), ((N_ROWS + 55) / 56, n_exp, 1));
    })?;
    let ref_gu = gpu.download(&y_gu, n_y * 4)?;
    let ref_dn = gpu.download(&y_dn, n_y * 4)?;

    let cmp = |label: &str, pipe: &gpu::Pipe, push: &[u8], grid: (u32, u32, u32),
               bytes: u64, y: &gpu::Buf, n: u64, reference: &[u8]| -> Result<()> {
        // exactness
        gpu.run(|cmd| { gpu.dispatch(cmd, pipe, push, grid); })?;
        let got = gpu.download(y, n * 4)?;
        let (mut diff, mut max_abs) = (0usize, 0.0f32);
        let a = bytes_to_f32(reference);
        let b = bytes_to_f32(&got);
        for (i, (x, z)) in a.iter().zip(b.iter()).enumerate() {
            if x.to_bits() != z.to_bits() {
                diff += 1;
                if diff == 1 {
                    eprintln!("  {label}: first diff at row {i}: {x:e} vs {z:e}");
                }
            }
            max_abs = max_abs.max((x - z).abs());
        }
        // hot
        gpu.run(|cmd| { for _ in 0..2 { gpu.dispatch(cmd, pipe, push, grid); } })?;
        let t = Instant::now();
        gpu.run(|cmd| { for _ in 0..reps { gpu.dispatch(cmd, pipe, push, grid); } })?;
        let hot = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        // timestamped single dispatch, right after the hot loop
        gpu.run(|cmd| {
            gpu.ts_reset(cmd);
            gpu.ts_write(cmd, 0);
            gpu.dispatch(cmd, pipe, push, grid);
            gpu.ts_write(cmd, 1);
        })?;
        let ts = gpu.ts_read(2)?;
        let ts_ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
        println!("{label:12} hot {hot:8.3} ms {:6.1} GB/s   ts {ts_ms:7.3} ms {:6.1} GB/s   diffbits {diff} max_abs {max_abs:.3e}",
            bytes as f64 / (hot * 1e6), bytes as f64 / (ts_ms * 1e6));
        Ok(())
    };

    println!("== gate/up IQ2_XXS, {:.2} MB", bytes_gu as f64 / 1e6);
    for (label, pipe, rows) in &gus {
        if !only.is_empty() && !label.contains(only.as_str()) { continue; }
        let grid = ((N_ROWS + rows - 1) / *rows, n_exp, 1);
        cmp(label, pipe, bytemuck::bytes_of(&gu_push), grid, bytes_gu, &y_gu, n_y, &ref_gu)?;
    }
    println!("== down Q2_0, {:.2} MB", bytes_dn as f64 / 1e6);
    for (label, pipe, rows) in &dns {
        if !only.is_empty() && !label.contains(only.as_str()) { continue; }
        let grid = ((N_ROWS + rows - 1) / *rows, n_exp, 1);
        cmp(label, pipe, bytemuck::bytes_of(&dn_push), grid, bytes_dn, &y_dn, n_y, &ref_dn)?;
    }
    Ok(())
}

fn half_bits(v: f32) -> u16 {
    // f32 -> f16 bits (round to nearest even), only used for the exact small
    // integers 8 / 25 / 43 so a plain truncating implementation is exact here.
    let f = v.to_bits();
    let sign = ((f >> 16) & 0x8000) as u16;
    let mut exp = ((f >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = (f >> 13) & 0x3FF;
    if exp <= 0 { return sign; }
    if exp >= 31 { exp = 30; }
    sign | ((exp as u16) << 10) | mant as u16
}
const GU_MAP28O: &[u8] = include_bytes!("../../shaders/iq2xxs_map28o.spv");
const GU_MAP56O: &[u8] = include_bytes!("../../shaders/iq2xxs_map56o.spv");
const GU_MAP14O: &[u8] = include_bytes!("../../shaders/iq2xxs_map14o.spv");

// ---------------------------------------------------------------- f16 probe
// Does an f16-pair inner product (Flint's `hfma2` / `dot2c_f32_f16` shape)
// preserve the numerics of the f32 expert GEMV? CPU-only, on the real weights
// of this layer, same accumulation order as the kernel:
//   per 8 values: ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))
//   per group:    a += tree  over l = 0..3, then acc += db*a over ib = 0..7
//   per output:   sum over the 9 blocks in ascending order
// Modes: ref = f32 x and f32 products; f16x = x rounded to f16, f32 products;
// f16p = f16 x and products rounded to f16, f32 accumulate (dot2c_f32_f16);
// f16a = f16 x, f16 products, f16 accumulate (hfma2 with an f16 accumulator).

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            // subnormal
            let mut m = m;
            let mut e: i32 = -1;
            while m & 0x400 == 0 { m <<= 1; e -= 1; }
            let exp = (127 - 15 + 1 + e) as u32;
            (s << 31) | (exp << 23) | ((m & 0x3FF) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xFF << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn f16r(v: f32) -> f32 {
    let b = v.to_bits();
    let s = (b >> 16) & 0x8000;
    let mut e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let mut m = (b >> 13) & 0x3FF;
    let rem = b & 0x1FFF;
    if e <= 0 {
        // flush tiny values to zero; the probe values are O(1)
        return f32::from_bits(s << 16);
    }
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 { m = 0; e += 1; }
    }
    if e >= 31 { return f32::from_bits((s << 16) | 0x7C00); }
    f16_to_f32(((s as u32) | ((e as u32) << 10) | m) as u16)
}

fn f16_probe(gu: &[u8], n_exp: u32, rows: usize) -> anyhow::Result<()> {
    let w: Vec<u32> = gu.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let x: Vec<f32> = (0..N_ROWS as usize)
        .map(|i| ((i as f32) * 0.00037).sin() * 0.5 + 1.0).collect();
    let xh: Vec<f32> = x.iter().map(|&v| f16r(v)).collect();
    let mut max_abs = [0f64; 4];
    let mut sum_sq = [0f64; 4];
    let mut max_out = 0f64;
    let mut n = 0usize;
    for e in 0..n_exp as usize {
        for r in 0..rows {
            let base = (e * N_ROWS as usize + r) * 9 * 17;
            let mut acc = [0f32; 4];
            let mut acc16 = 0f32;
            for k in 0..9usize {
                let b0 = base + k * 17;
                let d = f16_to_f32((w[b0] & 0xFFFF) as u16);
                for ib in 0..8usize {
                    let q00 = w[b0 + 1 + 2 * ib];
                    let q10 = w[b0 + 2 + 2 * ib];
                    let db = d * (0.5 + ((q10 >> 28) as f32)) * 0.25;
                    for mode in [0usize, 1, 2, 3] {
                        let mut a = 0f32;
                        for l in 0..4usize {
                            let gi = ((q00 >> (8 * l)) & 0xFF) as usize;
                            let sc = ((q10 >> (7 * l)) & 127) as usize;
                            let mask = iq2_tables::KSIGNS_IQ2XS[sc];
                            let g = iq2_tables::IQ2XXS_GRID[gi];
                            let mut p = [0f32; 8];
                            let xb = k * 256 + ib * 32 + l * 8;
                            for j in 0..8usize {
                                let mag = ((g >> (8 * j)) & 0xFF) as f32;
                                let v = if (mask >> j) & 1 == 1 { -mag } else { mag };
                                let xv = if mode == 0 { x[xb + j] } else { xh[xb + j] };
                                p[j] = v * xv;
                                if mode >= 2 { p[j] = f16r(p[j]); }
                            }
                            let tree = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                            if mode == 3 { a = f16r(a + tree); } else { a += tree; }
                        }
                        let t = db * a;
                        if mode == 3 {
                            acc16 = f16r(acc16 + f16r(t));
                        } else {
                            acc[mode] += t;
                        }
                    }
                }
            }
            let reference = acc[0] as f64;
            max_out = max_out.max(reference.abs());
            for mode in 1..4 {
                let v = if mode == 3 { acc16 as f64 } else { acc[mode] as f64 };
                let d = (v - reference).abs();
                max_abs[mode] = max_abs[mode].max(d);
                sum_sq[mode] += d * d;
            }
            n += 1;
        }
    }
    println!("f16 probe: {n} outputs from layer rows, |out| max {max_out:.3e}");
    let names = ["ref(f32)", "f16 x, f32 mult", "f16 x+mult, f32 acc", "f16 x+mult+acc"];
    for mode in 1..4 {
        println!("  {:20} max_abs {:.4e}  rel {:.3e}  rms_rel {:.3e}",
            names[mode], max_abs[mode], max_abs[mode] / max_out,
            (sum_sq[mode] / n as f64).sqrt() / max_out);
    }
    Ok(())
}
const GU_LDS28: &[u8] = include_bytes!("../../shaders/iq2xxs_lds28.spv");
const GU_LDS56: &[u8] = include_bytes!("../../shaders/iq2xxs_lds56.spv");
const GU_PAR28: &[u8] = include_bytes!("../../shaders/iq2xxs_par28.spv");
const GU_LDSP28: &[u8] = include_bytes!("../../shaders/iq2xxs_ldsp28.spv");
const GU_R2: &[u8] = include_bytes!("../../shaders/iq2xxs_rows2.spv");
const GU_R2P: &[u8] = include_bytes!("../../shaders/iq2xxs_rows2p.spv");
const GU_R1: &[u8] = include_bytes!("../../shaders/iq2xxs_rows1.spv");
const GU_R1P: &[u8] = include_bytes!("../../shaders/iq2xxs_rows1p.spv");
const GU_R4P: &[u8] = include_bytes!("../../shaders/iq2xxs_rows4p.spv");
const GU_R4P56: &[u8] = include_bytes!("../../shaders/iq2xxs_rows4p56.spv");
const GU_R2P56: &[u8] = include_bytes!("../../shaders/iq2xxs_rows2p56.spv");
const GU_SMEM: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_smem.spv");
