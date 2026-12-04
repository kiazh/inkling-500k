// ffn-r4-bench: the R-row expert GEMV on the real IQ2_XXS expert bytes.
//
// Runs the shipped GEMV (iq2xxs_gemv_shape28.spv: 28 rows/WG, 128 threads, one
// row-pair per thread) against ffn_r4.comp at ROWS_Q = 1 / 2 / 4, on the same
// GGUF blocks, with the same 160 MiB cold flush and GPU timestamps around the
// dispatch. R rows share one 68 B block read, so the weight bytes per output
// row fall by R while the read is unchanged.
//
// Two layouts, built from the same tensor bytes:
//   L68  the bank: 68 B per block (build_bank's 66->68 repack), 17 scalar u32
//   L80  the wpath probe's geometry: each block padded to 80 B, 5 aligned uvec4
// L80 is what the probe measured 249.9 GB/s cold in; it is not the bank. Both
// are reported so the delta is measured, not argued.
//
// Cold protocol is weight-path.md 5: a 160 MiB contiguous uvec4 read precedes
// every timed dispatch, timestamps wrap the dispatch only, median of --rounds.
// The bench also reports a host-timed cold estimate and the hot rate, because a
// cold number below the hot one is physically impossible and is flagged.
//
//   cargo build --release --bin ffn-r4-bench --target-dir target-sub-c2
//   .\target-sub-c2\release\ffn-r4-bench.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layer 7
//
// Requires glslc on PATH (or --glslc). `--cpu-check` needs no GPU at all.

use anyhow::{bail, Context, Result};
use ash::vk;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[path = "../gguf.rs"]
mod gguf;
#[path = "../gpu.rs"]
mod gpu;
#[path = "iq2_tables.rs"]
mod iq2_tables;

use gguf::Gguf;
use gpu::{bytes_to_f32, f32_bytes, Gpu};

const REF_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_shape28.spv");
const STREAM_SUM: &[u8] = include_bytes!("../../shaders/stream_sum.spv");
const STREAM_CONTIG: &[u8] = include_bytes!("../../shaders/stream.spv");
const FILL_ZERO: &[u8] = include_bytes!("../../shaders/fill_zero.spv");

const N_ROWS: u32 = 2304; // rows per expert (GGUF dims [2304, 2304, 128])
const N_BLK: u32 = 9; // 68 B blocks per row (2304 values / 256)
const BLOCK_U32: usize = 17; // 68 B
const XV: u32 = 576; // vec4 per x row (2304 f32)

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RefPush {
    n_rows: u32,
    n_blocks: u32,
    rows_per_expert: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct R4Push {
    n_rows: u32,
    rows_per_expert: u32,
    r_stride: u32,
    n_exp: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StreamPush {
    n4: u32,
    _pad: u32,
}

/// stream.comp: contiguous per-workgroup sweep (32 KB per WG at per_wg=8192).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ContigPush {
    n_words: u32,
    per_wg: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    L68,
    L80,
}

impl Layout {
    fn tag(self) -> &'static str {
        match self {
            Layout::L68 => "68",
            Layout::L80 => "80",
        }
    }
    fn block_bytes(self) -> u64 {
        match self {
            Layout::L68 => 68,
            Layout::L80 => 80,
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    layout: Layout,
    threads: u32,
    rows_q: u32,
    /// TIMING-ONLY control: collapse the x window to 1 KB (wrong output).
    nox: bool,
}

impl Cell {
    fn name(&self) -> String {
        format!(
            "L{}_T{}_R{}{}",
            self.layout.tag(),
            self.threads,
            self.rows_q,
            if self.nox { "_NOX" } else { "" }
        )
    }
    fn spv_name(&self) -> String {
        format!(
            "ffn_r4_L{}_T{}_R{}_N{}",
            if self.layout == Layout::L80 { 1 } else { 0 },
            self.threads,
            self.rows_q,
            u8::from(self.nox)
        )
    }
    fn rows_per_wg(&self) -> u32 {
        self.threads / N_BLK
    }
}

#[derive(Clone)]
struct Row {
    name: String,
    layout: &'static str,
    threads: u32,
    rows_q: u32,
    hot_gbps: f64,
    hot_ms: f64,
    cold_ms: f64,
    cold_ts_ms: f64,
    cold_gbps: f64,
    row_gbps: f64,
    ratio: f64,
    flush_gbps: f64,
    diffbits: usize,
    max_abs: f32,
    max_rel: f32,
    same_q: usize,
    nox: bool,
    flags: String,
    bytes_useful: u64,
    bytes_req: u64,
}

fn av(args: &[String], k: &str, d: u32) -> u32 {
    args.iter()
        .position(|a| a == k)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn fv(args: &[String], k: &str, d: f64) -> f64 {
    args.iter()
        .position(|a| a == k)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn has(args: &[String], k: &str) -> bool {
    args.iter().any(|a| a == k)
}

fn sval(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned()
}

fn nums<T: std::str::FromStr>(s: &str, what: &str) -> Result<Vec<T>> {
    let mut out = Vec::new();
    for p in s.split(',') {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<T>().map_err(|_| anyhow::anyhow!("bad {what}: {p}"))?);
    }
    if out.is_empty() {
        bail!("empty {what}");
    }
    Ok(out)
}

fn find_glslc(explicit: Option<&str>) -> Result<String> {
    let mut cands: Vec<String> = Vec::new();
    if let Some(e) = explicit {
        cands.push(e.to_string());
    }
    if let Ok(e) = std::env::var("GLSLC") {
        cands.push(e);
    }
    cands.push("glslc".to_string());
    cands.push(r"C:\msys64\ucrt64\bin\glslc.exe".to_string());
    for c in &cands {
        let ok = Command::new(c)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            return Ok(c.clone());
        }
    }
    bail!("glslc not found (tried {cands:?}); pass --glslc <path>")
}

fn compile_cell(
    glslc: &str,
    shader: &Path,
    spv_dir: &Path,
    cell: &Cell,
    cache: bool,
    verbose: bool,
) -> Result<PathBuf> {
    let out = spv_dir.join(format!("{}.spv", cell.spv_name()));
    let fresh = || -> bool {
        let (Ok(s), Ok(o)) = (std::fs::metadata(shader), std::fs::metadata(&out)) else {
            return false;
        };
        match (s.modified(), o.modified()) {
            (Ok(a), Ok(b)) => b >= a,
            _ => false,
        }
    };
    if cache && fresh() {
        return Ok(out);
    }
    std::fs::create_dir_all(spv_dir).with_context(|| format!("create {}", spv_dir.display()))?;
    let defs = [
        format!("-DLAYOUT80={}", u8::from(cell.layout == Layout::L80)),
        format!("-DWG_THREADS={}", cell.threads),
        format!("-DROWS_Q={}", cell.rows_q),
        format!("-DNOX={}", u8::from(cell.nox)),
    ];
    let mut cmd = Command::new(glslc);
    cmd.arg("--target-env=vulkan1.3").arg("-O");
    for d in &defs {
        cmd.arg(d);
    }
    cmd.arg("-o").arg(&out).arg(shader);
    if verbose {
        println!(
            "  glslc --target-env=vulkan1.3 -O {} -o {} {}",
            defs.join(" "),
            out.display(),
            shader.display()
        );
    }
    let o = cmd.output().with_context(|| format!("spawn {glslc}"))?;
    if !o.status.success() {
        bail!(
            "glslc failed for {}:\n{}",
            cell.spv_name(),
            String::from_utf8_lossy(&o.stderr)
        );
    }
    Ok(out)
}

fn compile_defs(glslc: &str, shader: &Path, out: &Path, defs: &[String], verbose: bool) -> Result<()> {
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut cmd = Command::new(glslc);
    cmd.arg("--target-env=vulkan1.3").arg("-O");
    for d in defs {
        cmd.arg(d);
    }
    cmd.arg("-o").arg(out).arg(shader);
    if verbose {
        println!("  glslc --target-env=vulkan1.3 -O {} -o {} {}", defs.join(" "), out.display(), shader.display());
    }
    let o = cmd.output().with_context(|| format!("spawn {glslc}"))?;
    if !o.status.success() {
        bail!("glslc failed for {}:\n{}", out.display(), String::from_utf8_lossy(&o.stderr));
    }
    Ok(())
}

/// K group sums of one 68 B block: the residual-corrected table entry.
fn block_gsums(w: &[u32], base: usize, k: usize, out: &mut [f32]) {
    let mut vals = [0f32; 256];
    dequant_block(w, base, &mut vals);
    let glen = 256 / k;
    for g in 0..k {
        let mut s = 0f32;
        for j in 0..glen {
            s += vals[g * glen + j];
        }
        out[g] = s;
    }
}

/// Sum of the 256 dequantised values of one 68 B block: the Psumbook entry.
fn block_wsum(w: &[u32], base: usize) -> f32 {
    let d = f16_to_f32((w[base] & 0xFFFF) as u16);
    let mut s = 0.0f32;
    for ib in 0..8usize {
        let q0 = w[base + 1 + 2 * ib];
        let q1 = w[base + 2 + 2 * ib];
        let db = d * (0.5 + ((q1 >> 28) as f32)) * 0.25;
        let mut a = 0.0f32;
        for l in 0..4usize {
            let i0 = ((q0 >> (8 * l)) & 0xFF) as usize;
            let sg = iq2_tables::KSIGNS_IQ2XS[((q1 >> (7 * l)) & 127) as usize];
            let g = iq2_tables::IQ2XXS_GRID[i0];
            for j in 0..8usize {
                let mag = ((g >> (8 * j)) & 0xFF) as f32;
                a += if (sg >> j) & 1 == 1 { -mag } else { mag };
            }
        }
        s += db * a;
    }
    s
}

/// One 68 B block dequantised to 256 f32 in the shipped value order
/// (v = ib*32 + l*8 + j).
fn dequant_block(w: &[u32], base: usize, out: &mut [f32; 256]) {
    let d = f16_to_f32((w[base] & 0xFFFF) as u16);
    for ib in 0..8usize {
        let q0 = w[base + 1 + 2 * ib];
        let q1 = w[base + 2 + 2 * ib];
        let db = d * (0.5 + ((q1 >> 28) as f32)) * 0.25;
        for l in 0..4usize {
            let i0 = ((q0 >> (8 * l)) & 0xFF) as usize;
            let sg = iq2_tables::KSIGNS_IQ2XS[((q1 >> (7 * l)) & 127) as usize];
            let g = iq2_tables::IQ2XXS_GRID[i0];
            let v = ib * 32 + l * 8;
            for j in 0..8usize {
                let mag = ((g >> (8 * j)) & 0xFF) as f32;
                let val = if (sg >> j) & 1 == 1 { -mag } else { mag };
                out[v + j] = db * val;
            }
        }
    }
}

/// The per-block residual family, measured on real weights without a GPU.
/// K equal groups per 256-value block: the table holds K sums per block
/// (9*K*4 bytes per row) and the kernel does 9*K madds per row. K=1 is
/// Psumbook; K=256 is the block itself at f32 (9,216 B/row).
fn rank_check(gu68: &[u8], n_exp: u32, rows: u32) -> Result<()> {
    let w: Vec<u32> = gu68
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut st = 0x1234_5678u32;
    let x: Vec<f32> = (0..N_ROWS as usize)
        .map(|_| {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            (st as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect();
    let ks: [usize; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];
    let mut cos = vec![0f64; ks.len()];
    let mut amp = vec![0f64; ks.len()];
    let mut nrows = 0usize;

    for e in 0..n_exp {
        for r in 0..rows {
            let mut exact = 0f64;
            let mut approx = [0f64; 9];
            for b in 0..N_BLK as usize {
                let base = ((e * N_ROWS + r) * N_BLK + b as u32) as usize * BLOCK_U32;
                let mut vals = [0f32; 256];
                dequant_block(&w, base, &mut vals);
                let xs = &x[b * 256..b * 256 + 256];
                let mut dot = 0f32;
                for j in 0..256 {
                    dot += vals[j] * xs[j];
                }
                exact += dot as f64;
                for (ki, &k) in ks.iter().enumerate() {
                    let glen = 256 / k;
                    let mut s = 0f64;
                    for g in 0..k {
                        let mut tw = 0f32;
                        let mut tx = 0f32;
                        for j in 0..glen {
                            tw += vals[g * glen + j];
                            tx += xs[g * glen + j];
                        }
                        s += (tw as f64) * (tx as f64);
                    }
                    approx[ki] += s;
                }
            }
            for ki in 0..ks.len() {
                cos[ki] += approx[ki] * exact;
                amp[ki] += approx[ki] * approx[ki];
            }
            // denominator for cos uses each K's own norm; the exact norm is common
            nrows += 1;
        }
    }
    // second pass for the exact norm and per-K norms
    let mut exact_norm = 0f64;
    let mut k_norm = vec![0f64; ks.len()];
    for e in 0..n_exp {
        for r in 0..rows {
            let mut exact = 0f64;
            let mut approx = [0f64; 9];
            for b in 0..N_BLK as usize {
                let base = ((e * N_ROWS + r) * N_BLK + b as u32) as usize * BLOCK_U32;
                let mut vals = [0f32; 256];
                dequant_block(&w, base, &mut vals);
                let xs = &x[b * 256..b * 256 + 256];
                let mut dot = 0f32;
                for j in 0..256 { dot += vals[j] * xs[j]; }
                exact += dot as f64;
                for (ki, &k) in ks.iter().enumerate() {
                    let glen = 256 / k;
                    let mut s = 0f64;
                    for g in 0..k {
                        let (mut tw, mut tx) = (0f32, 0f32);
                        for j in 0..glen { tw += vals[g * glen + j]; tx += xs[g * glen + j]; }
                        s += (tw as f64) * (tx as f64);
                    }
                    approx[ki] += s;
                }
            }
            exact_norm += exact * exact;
            for ki in 0..ks.len() { k_norm[ki] += approx[ki] * approx[ki]; }
        }
    }
    println!("rank-check: {nrows} rows, high-frequency x, real layer-7 bytes");
    println!("{:>5} {:>10} {:>10} {:>8} {:>9} {:>10}", "K", "bytes/row", "vs bank", "cos", "amplitude", "passes");
    let bank = 612.0f64;
    for (ki, &k) in ks.iter().enumerate() {
        let c = cos[ki] / (k_norm[ki].sqrt() * exact_norm.sqrt());
        let a = (k_norm[ki] / exact_norm).sqrt();
        let bpr = (N_BLK as usize * k * 4) as f64;
        println!(
            "{:>5} {:>10.0} {:>9.2}x {:>8.5} {:>9.2} {:>10}",
            k, bpr, bpr / bank, c, a,
            if c >= 0.99999 { "YES" } else { "no" }
        );
        let _ = amp[ki];
    }
    println!("bank (exact, 68 B block) = 612 B/row");

    // Is there low-rank structure to exploit? Top-8 eigenvalue share of the
    // residual Gram for block position 0 over one expert (2304 rows).
    let nr = N_ROWS as usize;
    let mut g = vec![0f64; 256 * 256];
    let mut vals = [0f32; 256];
    for r in 0..nr {
        let base = (r * N_BLK as usize) * BLOCK_U32;
        dequant_block(&w, base, &mut vals);
        let m = vals.iter().sum::<f32>() / 256.0;
        for v in vals.iter_mut() {
            *v -= m;
        }
        for i in 0..256 {
            let vi = vals[i] as f64;
            for j in 0..256 {
                g[i * 256 + j] += vi * (vals[j] as f64);
            }
        }
    }
    let trace: f64 = (0..256).map(|i| g[i * 256 + i]).sum();
    let mut prev: Vec<(Vec<f64>, f64)> = Vec::new();
    let mut cum = 0f64;
    let mut lam = [0f64; 8];
    for _c in 0..8 {
        let mut v = vec![0f64; 256];
        v[0] = 1.0;
        for _it in 0..60 {
            let mut nv = vec![0f64; 256];
            for i in 0..256 {
                let mut s = 0f64;
                for j in 0..256 {
                    s += g[i * 256 + j] * v[j];
                }
                nv[i] = s;
            }
            for (pv, l) in &prev {
                let d: f64 = nv.iter().zip(pv.iter()).map(|(a, b)| a * b).sum();
                for i in 0..256 {
                    nv[i] -= d * l * pv[i];
                }
            }
            let n = nv.iter().map(|a| a * a).sum::<f64>().sqrt();
            if n > 0.0 {
                for a in nv.iter_mut() {
                    *a /= n;
                }
            }
            v = nv;
        }
        let mut gv = vec![0f64; 256];
        for i in 0..256 {
            let mut s = 0f64;
            for j in 0..256 {
                s += g[i * 256 + j] * v[j];
            }
            gv[i] = s;
        }
        let l: f64 = v.iter().zip(gv.iter()).map(|(a, b)| a * b).sum();
        prev.push((v, l));
        lam[_c] = l;
        cum += l;
    }
    println!(
        "residual spectrum (block 0, {nr} rows): trace {:.3e}; top8 share {:.2}% ({})",
        trace,
        100.0 * cum / trace,
        lam.iter().map(|v| format!("{:.3}", v / trace)).collect::<Vec<_>>().join(" ")
    );
    Ok(())
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

// ------------------------------------------------------------------ CPU model
// A line-by-line transcription of the two kernels' indexing and arithmetic, on
// the same bytes the GPU reads. `--cpu-check` needs no Vulkan device.

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut m = m;
            let mut e: i32 = -1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (s << 31) | (((127 - 15 + 1 + e) as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xFF << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn grid_byte(v: u64, j: usize) -> u32 {
    ((v >> (8 * j)) & 0xFF) as u32
}

/// iq2xxs_gemv_shape.comp's madd8: 8 magnitudes, 8 sign bits, one tree.
fn madd8(gv: u64, signs: u8, x: &[f32]) -> f32 {
    let mut p = [0.0f32; 8];
    for j in 0..8 {
        let mag = grid_byte(gv, j) as f32;
        let v = if (signs >> j) & 1 == 1 { -mag } else { mag };
        p[j] = v * x[j];
    }
    ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))
}

/// One (row, block) partial, exactly as the shipped kernel's group2() builds it.
fn partial(w: &[u32], base: usize, x: &[f32], b: usize) -> f32 {
    let d = f16_to_f32((w[base] & 0xFFFF) as u16);
    let mut acc = 0.0f32;
    for ib in 0..8usize {
        let q0 = w[base + 1 + 2 * ib];
        let q1 = w[base + 2 + 2 * ib];
        let db = d * (0.5 + ((q1 >> 28) as f32)) * 0.25;
        let mut a = 0.0f32;
        for l in 0..4usize {
            let i0 = ((q0 >> (8 * l)) & 0xFF) as usize;
            let s0 = iq2_tables::KSIGNS_IQ2XS[((q1 >> (7 * l)) & 127) as usize];
            // xb = b*64 + ib*8 + l*2 in vec4 units = b*256 + ib*32 + l*8 floats
            let xb = b * 256 + ib * 32 + l * 8;
            a += madd8(iq2_tables::IQ2XXS_GRID[i0], s0, &x[xb..xb + 8]);
        }
        acc += db * a;
    }
    acc
}

/// The shipped kernel's row: sum the 9 block partials in ascending b.
fn ref_dot(w: &[u32], e: u32, row: u32, x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for b in 0..N_BLK as usize {
        let base = (((e * N_ROWS + row) * N_BLK + b as u32) as usize) * BLOCK_U32;
        s += partial(w, base, x, b);
    }
    s
}

/// ffn_r4.comp's row: blk = (e*rows_per_expert + row)*9 + b, base = blk*17.
fn r4_dot(w: &[u32], e: u32, row: u32, xq: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for b in 0..N_BLK as usize {
        let blk = (e * N_ROWS + row) * N_BLK + b as u32;
        let base = blk as usize * BLOCK_U32;
        s += partial(w, base, xq, b);
    }
    s
}

fn cpu_check(gu68: &[u8], n_exp: u32, rows: u32) -> Result<()> {
    let w: Vec<u32> = gu68
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let xq: Vec<Vec<f32>> = (0..4u32)
        .map(|q| {
            (0..N_ROWS as usize)
                .map(|i| {
                    ((i as f32 * 0.00037 + q as f32 * 0.11).sin() * 0.5 + 1.0)
                        * (1.0 + q as f32 * 0.25)
                })
                .collect()
        })
        .collect();
    // A high-frequency x with the same mean as the sine one. The sine is almost
    // constant inside a 256-value block, which flatters any method that assumes
    // within-block constancy; this one does not.
    let mut st = 0x1234_5678u32;
    let xq_rand: Vec<f32> = (0..N_ROWS as usize)
        .map(|_| {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            (st as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect();
    let (mut diffs, mut checked, mut worst) = (0usize, 0usize, 0f32);
    for e in 0..n_exp {
        for r in 0..rows {
            let a = ref_dot(&w, e, r, &xq[0]);
            let b = r4_dot(&w, e, r, &xq[0]);
            if a.to_bits() != b.to_bits() {
                diffs += 1;
                if diffs == 1 {
                    println!("  first diff e{e} row{r}: {a:e} vs {b:e}");
                }
            }
            worst = worst.max((a - b).abs());
            checked += 1;
        }
    }
    println!("cpu-check R=1 vs shipped indexing: {checked} rows, diffbits {diffs}, max_abs {worst:.3e}");
    // The R loop must not perturb query 0, and the queries must not collapse.
    let mut same = 0usize;
    let mut pairs = 0usize;
    for r in 0..rows.min(64) {
        let v: Vec<f32> = (0..4u32).map(|q| r4_dot(&w, 0, r, &xq[q as usize])).collect();
        for q in 1..4usize {
            pairs += 1;
            if (v[q] - v[0]).abs() <= 1e-6 * v[0].abs().max(1.0) {
                same += 1;
            }
        }
    }
    println!("cpu-check query separation: {same} of {pairs} pairs indistinguishable");

    // Psumbook on the same rows: y = sum_b (sum_j w) * (sum_j x). This is the
    // correctness the GPU arm will be judged on, computed without a device.
    let mut xs = [0f32; N_BLK as usize];
    for b in 0..N_BLK as usize {
        let mut s = 0f32;
        for i in 0..256 {
            s += xq[0][b * 256 + i];
        }
        xs[b] = s;
    }
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    let mut exact = 0usize;
    for e in 0..n_exp {
        for r in 0..rows {
            let mut yp = 0f32;
            for b in 0..N_BLK as usize {
                let blk = (e * N_ROWS + r) * N_BLK + b as u32;
                yp += block_wsum(&w, blk as usize * BLOCK_U32) * xs[b];
            }
            let yt = ref_dot(&w, e, r, &xq[0]);
            dot += yp as f64 * yt as f64;
            na += (yp as f64) * (yp as f64);
            nb += (yt as f64) * (yt as f64);
            if yp.to_bits() == yt.to_bits() {
                exact += 1;
            }
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    println!(
        "cpu-check Psumbook vs shipped, sine x: cos {cos:.5}  amplitude x{:.1}  exact {}/{checked}",
        (na / nb).sqrt(),
        exact
    );
    {
        let mut xs2 = [0f32; N_BLK as usize];
        for b in 0..N_BLK as usize {
            let mut s = 0f32;
            for i in 0..256 {
                s += xq_rand[b * 256 + i];
            }
            xs2[b] = s;
        }
        let (mut d2, mut a2, mut b2) = (0f64, 0f64, 0f64);
        let mut ex2 = 0usize;
        for e in 0..n_exp {
            for r in 0..rows {
                let mut yp = 0f32;
                for b in 0..N_BLK as usize {
                    let blk = (e * N_ROWS + r) * N_BLK + b as u32;
                    yp += block_wsum(&w, blk as usize * BLOCK_U32) * xs2[b];
                }
                let yt = ref_dot(&w, e, r, &xq_rand);
                d2 += yp as f64 * yt as f64;
                a2 += (yp as f64) * (yp as f64);
                b2 += (yt as f64) * (yt as f64);
                if yp.to_bits() == yt.to_bits() {
                    ex2 += 1;
                }
            }
        }
        println!(
            "cpu-check Psumbook vs shipped, random x: cos {:.5}  amplitude x{:.1}  exact {ex2}/{checked}  (independent w,x predicts cos {:.4} [A])",
            d2 / (a2.sqrt() * b2.sqrt()),
            (a2 / b2).sqrt(),
            1.0 / (256.0f64).sqrt()
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if has(&args, "--help") || has(&args, "-h") {
        println!(
            "ffn-r4-bench -- the R-row expert GEMV on real IQ2_XXS bytes (docs/ffn-r4.md)\n\
             \n\
             <gguf>            model path (default ..\\models\\Inkling-2-Mini-UD-IQ2_XXS.gguf)\n\
             --layer N         layer to read (default 7)\n\
             --experts N       experts to read (default 128 = the whole 180.5 MB bank;\n                               8 = the token's per-visit size, dispatch-limited)\n\
             --threads a,b     workgroup threads (default 128,256)\n\
             --rows a,b        queries per loaded block (default 1,2,4)\n\
             --layouts a,b     68 (the bank) and/or 80 (the probe geometry); default 68,80\n\
             --cold-mb N       flush size before every timed dispatch (default 160)\n\
             --flush K         flush kernel: fill (default, stores - the only one that\n                               evicts), sum (read sweep, does not evict), contig\n\
             --rounds N        timestamped cold rounds, median (default 3)\n\
             --iters N         iterations per timed submit (default 8)\n\
             --warm-s S        sustained clock warm-up before the matrix (default 1.5)\n\

             --gate GBPS       R4 gate on the 68 B layout (default 200)\n\
             --spv-dir DIR     default ..\\results\\raw\\ffn-r4\\spv\n\
             --csv PATH        write the raw rows\n\
             --nox             add two x-collapsed timing controls (wrong output)\n\
             --psum            run only the Psumbook arm (rank-1 per block) and exit\n\
             --psum-shader P   default shaders/gemv_psum.comp\n\
             --rank-check      the per-block residual cos-vs-bytes curve and the residual spectrum (no GPU)\n\
             --cpu-check       run the CPU transcription of both kernels and exit (no GPU)\n\
             --compile-only    compile every cell's SPIR-V and exit (no GPU)"
        );
        return Ok(());
    }

    let model = args
        .get(1)
        .filter(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let layer = av(&args, "--layer", 7);
    let n_exp = av(&args, "--experts", 128);
    let rounds = av(&args, "--rounds", 3).max(1);
    let iters = av(&args, "--iters", 8).max(2);
    let warm_s = fv(&args, "--warm-s", 1.5).max(0.0);
    let cold_mb = av(&args, "--cold-mb", 160) as u64;
    let gate = fv(&args, "--gate", 200.0);
    let cache = !has(&args, "--no-cache");
    let threads: Vec<u32> =
        nums(&sval(&args, "--threads").unwrap_or_else(|| "128,256".into()), "--threads")?;
    let rowsq: Vec<u32> = nums(&sval(&args, "--rows").unwrap_or_else(|| "1,2,4".into()), "--rows")?;
    let layouts: Vec<u32> =
        nums(&sval(&args, "--layouts").unwrap_or_else(|| "68,80".into()), "--layouts")?;
    let spv_dir = PathBuf::from(
        sval(&args, "--spv-dir").unwrap_or_else(|| r"..\results\raw\ffn-r4\spv".to_string()),
    );
    let shader =
        PathBuf::from(sval(&args, "--shader").unwrap_or_else(|| r"shaders\ffn_r4.comp".to_string()));
    if !shader.exists() {
        bail!("shader not found: {}", shader.display());
    }

    // ---- the tensor, repacked exactly as build_bank does
    let g = Gguf::open(&model)?;
    let t = g.tensor_required(&format!("blk.{layer}.ffn_gate_up_exps.weight"))?;
    if t.ggml_type != 16 {
        bail!("gu type {} != IQ2_XXS(16)", t.ggml_type);
    }
    let rpe = t.ne(1);
    let exp_max = t.ne(2);
    if rpe != N_ROWS as u64 {
        bail!("rows per expert {rpe} != {N_ROWS}; dims are not [2304,2304,N]");
    }
    if n_exp as u64 > exp_max {
        bail!("{n_exp} experts > {exp_max} in the tensor");
    }
    println!("layer {layer}: {n_exp}/{exp_max} experts, {N_ROWS} rows x {N_BLK} blocks of 68 B");

    let raw = g.read_rows(t, 0, n_exp as u64 * rpe)?;
    let gu68 = repack(&raw, 66, 68);
    drop(raw);
    let n_blocks_total = n_exp as u64 * N_ROWS as u64 * N_BLK as u64;
    let bytes68 = n_blocks_total * 68;
    println!(
        "gu68 {:.2} MB ({} blocks of 68 B); gu80 padding would be {:.2} MB",
        bytes68 as f64 / 1e6,
        n_blocks_total,
        (n_blocks_total * 80) as f64 / 1e6
    );

    if has(&args, "--cpu-check") {
        return cpu_check(&gu68, n_exp, 256);
    }
    if has(&args, "--rank-check") {
        return rank_check(&gu68, n_exp, 512);
    }

    let mut cells: Vec<Cell> = Vec::new();
    for &l in &layouts {
        let layout = match l {
            68 => Layout::L68,
            80 => Layout::L80,
            other => bail!("unknown layout {other}"),
        };
        for &t in &threads {
            for &r in &rowsq {
                cells.push(Cell { layout, threads: t, rows_q: r, nox: false });
            }
        }
    }
    if has(&args, "--nox") {
        // x-load control: same weight read, 1 KB x window, wrong output by design.
        for r in [1u32, 4u32] {
            cells.push(Cell { layout: Layout::L68, threads: 128, rows_q: r, nox: true });
        }
    }
    let glslc = find_glslc(sval(&args, "--glslc").as_deref())?;
    if has(&args, "--compile-only") {
        for (i, c) in cells.iter().enumerate() {
            compile_cell(&glslc, &shader, &spv_dir, c, cache, i == 0)?;
        }
        println!("compiled {} cells -> {}", cells.len(), spv_dir.display());
        return Ok(());
    }

    // ---- GPU
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    if !gpu.timestamps {
        println!("timestamps unavailable: cold falls back to the hot rate and is flagged");
    }
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let w68 = gpu.create_buffer(gu68.len() as u64 + 64, usage, false)?;
    gpu.upload(&w68, &gu68)?;
    let w80 = gpu.create_buffer(n_blocks_total * 80 + 64, usage, false)?;
    if !has(&args, "--psum") && !has(&args, "--psumk") && !has(&args, "--sx") && !has(&args, "--wall") && !has(&args, "--pattern") && !has(&args, "--heat") && !has(&args, "--kv") && !has(&args, "--size") && !has(&args, "--dma") && !has(&args, "--ladder") && !has(&args, "--gstage") && !has(&args, "--lane") && !has(&args, "--dotinfo") && !has(&args, "--tr8") && !has(&args, "--fmt") {
        // 68 B block -> 80 B slot, zero padding: every base becomes 16 B aligned.
        let mut pad = vec![0u8; (n_blocks_total * 80) as usize];
        for i in 0..n_blocks_total as usize {
            pad[i * 80..i * 80 + 68].copy_from_slice(&gu68[i * 68..i * 68 + 68]);
        }
        gpu.upload(&w80, &pad)?;
    }
    let flush = gpu.create_buffer(cold_mb << 20, usage, false)?;
    let flush_out = gpu.create_buffer(4096 * 4, usage, false)?;
    {
        let fbuf = vec![0xA5A5_5A5Au32; (cold_mb << 20) as usize / 4];
        gpu.upload(&flush, bytemuck::cast_slice(&fbuf))?;
    }
    let grid = gpu.create_buffer(256 * 8, usage, false)?;
    gpu.upload(&grid, bytemuck::cast_slice(&iq2_tables::IQ2XXS_GRID))?;
    let signs = gpu.create_buffer(128, usage, false)?;
    gpu.upload(&signs, &iq2_tables::KSIGNS_IQ2XS)?;
    let x = gpu.create_buffer(4 * XV as u64 * 16, usage, false)?;
    {
        let mut xf = Vec::with_capacity(4 * N_ROWS as usize);
        for q in 0..4u32 {
            for i in 0..N_ROWS as usize {
                xf.push(
                    ((i as f32 * 0.00037 + q as f32 * 0.11).sin() * 0.5 + 1.0)
                        * (1.0 + q as f32 * 0.25),
                );
            }
        }
        gpu.upload(&x, &f32_bytes(&xf))?;
    }
    let ids: Vec<u32> = (0..n_exp).collect();
    let ids_b = gpu.create_buffer(n_exp as u64 * 4, usage, false)?;
    gpu.upload(&ids_b, bytemuck::cast_slice(&ids))?;
    let y_ref = gpu.create_buffer(n_exp as u64 * N_ROWS as u64 * 4, usage, false)?;
    let y_r4 = gpu.create_buffer(n_exp as u64 * 4 * N_ROWS as u64 * 4, usage, false)?;

    // Two flush kernels. `sum` is the wpath/ffn-lut-bench flush (grid-stride with a
    // 16 MB stride); `contig` is a contiguous 32 KB-per-workgroup sweep. Which one
    // actually evicts is measured, not assumed (see the control stream's cold/hot).
    let flush_kind = sval(&args, "--flush").unwrap_or_else(|| "fill".into());
    let flush_contig = flush_kind == "contig";
    let flush_fill = flush_kind == "fill";
    let p_flush = gpu.pipe(STREAM_SUM, 2, 8)?;
    gpu.bind(&p_flush, &[&flush, &flush_out]);
    let flush_push = StreamPush { n4: (cold_mb << 20) as u32 / 16, _pad: 0 };
    let fgrid = (4096u32, 1, 1);
    let p_contig = gpu.pipe(STREAM_CONTIG, 2, 8)?;
    gpu.bind(&p_contig, &[&flush, &flush_out]);
    let n_words = (cold_mb << 20) as u32 / 4;
    let per_wg = 8192u32;
    let contig_push = ContigPush { n_words, per_wg };
    let cgrid = ((n_words + per_wg - 1) / per_wg, 1, 1);
    // `fill` writes the 160 MiB buffer instead of reading it: dirty lines must be
    // allocated and evicted, which a read-only sweep can dodge via the streaming
    // replacement policy. It is the flush that cannot be bypassed.
    let p_fill = gpu.pipe(FILL_ZERO, 1, 4)?;
    gpu.bind(&p_fill, &[&flush]);
    let fill_n = (cold_mb << 20) as u32 / 4;
    let fill_push: u32 = fill_n;
    let fill_grid = ((fill_n + 63) / 64, 1, 1);
    let flush_once = |cmd: vk::CommandBuffer| {
        if flush_fill {
            gpu.dispatch(cmd, &p_fill, bytemuck::bytes_of(&fill_push), fill_grid);
        } else if flush_contig {
            gpu.dispatch(cmd, &p_contig, bytemuck::bytes_of(&contig_push), cgrid);
        } else {
            gpu.dispatch(cmd, &p_flush, bytemuck::bytes_of(&flush_push), fgrid);
        }
        gpu.barrier(cmd);
    };
    println!(
        "flush kernel: {}",
        match flush_kind.as_str() {
            "contig" => "contig (32 KB/WG sweep)",
            "fill" => "fill (160 MiB of stores)",
            _ => "sum (16 MB stride)",
        }
    );

    // ---- clock warm-up: bring the card to a sustained state before any cell, so
    // the cold/hot comparison is not boost-vs-throttle. The flush kernel is used
    // because it is the same memory path the cells use.
    if warm_s > 0.0 {
        let t = Instant::now();
        let mut n = 0u32;
        while t.elapsed().as_secs_f64() < warm_s {
            gpu.run(|cmd| {
                for _ in 0..16 {
                    flush_once(cmd);
                }
            })?;
            n += 16;
        }
        let dt = t.elapsed().as_secs_f64();
        println!(
            "clock warm: {n} x {cold_mb} MiB flush in {dt:.2} s ({:.0} GB/s sustained)",
            n as f64 * (cold_mb << 20) as f64 / dt / 1e9
        );
    }

    // ---- session calibration, measured before and after the matrix: a contiguous
    // uvec4 stream over the same bytes. A drift here means the session moved.
    // Returns (cold GB/s, hot GB/s). The stream is pure memory traffic, so its
    // cold/hot ratio is the eviction test: it cannot be confused by an ALU-bound
    // GEMV the way a kernel-based ratio can.
    let stream_control = |label: &str| -> Result<(f64, f64)> {
        let p = gpu.pipe(STREAM_SUM, 2, 8)?;
        let out = gpu.create_buffer(4096 * 4, usage, false)?;
        gpu.bind(&p, &[&w68, &out]);
        let n4 = (gu68.len() / 16) as u32;
        let push = StreamPush { n4, _pad: 0 };
        let pb = bytemuck::bytes_of(&push);
        gpu.run(|cmd| flush_once(cmd))?;
        // hot: no flush, barriered, m dispatches
        let m = iters;
        let t = Instant::now();
        gpu.run(|cmd| {
            for _ in 0..m {
                gpu.dispatch(cmd, &p, pb, fgrid);
                gpu.barrier(cmd);
            }
        })?;
        let hot = gu68.len() as f64 / (t.elapsed().as_secs_f64() * 1e3 / m as f64 * 1e6);
        // cold: flush before every dispatch, timestamps
        let mut v = Vec::new();
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &p, pb, fgrid);
                gpu.barrier(cmd);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(gu68.len() as f64 / (ms * 1e6));
            }
        }
        let cold = if v.is_empty() { f64::NAN } else { median(&mut v) };
        println!(
            "control stream {label} ({:.1} MB, contiguous uvec4): cold {cold:.1} GB/s  hot {hot:.1} GB/s  cold/hot {:.2}",
            gu68.len() as f64 / 1e6,
            cold / hot
        );
        Ok((cold, hot))
    };
    let (stream_before, stream_hot_before) = stream_control("before")?;
    let evicts = stream_before < stream_hot_before * 0.87;

    // ---- the shipped kernel as the R=1 reference
    let p_ref = gpu.pipe(REF_SPV, 6, 16)?;
    gpu.bind(&p_ref, &[&w68, &grid, &signs, &x, &y_ref, &ids_b]);
    let ref_push = RefPush { n_rows: N_ROWS, n_blocks: N_BLK, rows_per_expert: N_ROWS };
    let ref_grid = ((N_ROWS + 27) / 28, n_exp, 1);
    {
        let n = n_exp as u64 * N_ROWS as u64;
        gpu.run(|cmd| gpu.dispatch(cmd, &p_ref, bytemuck::bytes_of(&ref_push), ref_grid))?;
        let vals = bytes_to_f32(&gpu.download(&y_ref, n * 4)?);
        let mx = vals.iter().fold(0f32, |a, b| a.max(b.abs()));
        println!("ref (shipped shape28) ran: {n} outputs, |y| max {mx:.3e}");

        // Same v2 protocol as the cells: barriered hot, flush-subtract cold.
        let m = iters;
        let rp = bytemuck::bytes_of(&ref_push);
        let hot_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    gpu.dispatch(cmd, &p_ref, rp, ref_grid);
                    gpu.barrier(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let f_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    flush_once(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let c_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    flush_once(cmd);
                    gpu.dispatch(cmd, &p_ref, rp, ref_grid);
                    gpu.barrier(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let hot_ms = hot_total / m as f64;
        let cold_ms = ((c_total - f_total) / m as f64).max(1e-4);
        let mut v = Vec::new();
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &p_ref, rp, ref_grid);
                gpu.barrier(cmd);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(ms);
            }
        }
        let cold_ts = if v.is_empty() { f64::NAN } else { median(&mut v) };
        println!(
            "ref (shipped shape28): hot {:.1} GB/s ({:.3} ms)  cold {:.1} GB/s ({:.3} ms)  c/h {:.2}  ts {:.3} ms  (weight-path 5.1 records 136.0 at 180 MB)",
            bytes68 as f64 / (hot_ms * 1e6),
            hot_ms,
            bytes68 as f64 / (cold_ms * 1e6),
            cold_ms,
            cold_ms / hot_ms,
            cold_ts
        );
        println!();
    }
    let ref_f = bytes_to_f32(&gpu.download(&y_ref, n_exp as u64 * N_ROWS as u64 * 4)?);
    let ref_absmax = ref_f.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-30);

    // ---- Psumbook arm (docs/ffn-r4.md 18). y[row] = sum_b Wsum[row][b] * Xsum[b].
    // The table replaces 612 B of block per row with 36 B, so it reads 17x fewer
    // bytes; whether it computes the GEMV is what cos answers.
    if has(&args, "--psum") {
        println!();
        println!("== psum (Psumbook: rank-1 per block, NOT the GEMV)");
        let w: Vec<u32> = gu68
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let nrow_tot = n_exp as usize * N_ROWS as usize;
        let mut table = vec![0f32; nrow_tot * N_BLK as usize];
        let t0 = Instant::now();
        for e in 0..n_exp as usize {
            for row in 0..N_ROWS as usize {
                for b in 0..N_BLK as usize {
                    let blk = (e * N_ROWS as usize + row) * N_BLK as usize + b;
                    table[(e * N_ROWS as usize + row) * N_BLK as usize + b] =
                        block_wsum(&w, blk * BLOCK_U32);
                }
            }
        }
        let tbytes = (table.len() * 4) as u64;
        println!(
            "table: {nrow_tot} rows x {N_BLK} blocks = {:.2} MB, built in {:.1} s from the real 68 B blocks",
            tbytes as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        );

        let tbl = gpu.create_buffer(tbytes + 64, usage, false)?;
        gpu.upload(&tbl, bytemuck::cast_slice(&table))?;
        let y_psum = gpu.create_buffer(nrow_tot as u64 * 4, usage, false)?;
        let spv_path = spv_dir.join("gemv_psum.spv");
        compile_defs(
            &glslc,
            &PathBuf::from(sval(&args, "--psum-shader").unwrap_or_else(|| r"shaders\gemv_psum.comp".to_string())),
            &spv_path,
            &["-DWG_THREADS=128".to_string()],
            true,
        )?;
        let code = std::fs::read(&spv_path)?;
        let p_psum = gpu.pipe(&code, 3, 16)?;
        gpu.bind(&p_psum, &[&tbl, &x, &y_psum]);
        let push = R4Push { n_rows: N_ROWS, rows_per_expert: N_ROWS, r_stride: 1, n_exp };
        let pb = bytemuck::bytes_of(&push);
        let pgrid = (((N_ROWS + 127) / 128), n_exp, 1);

        // cos against the shipped GEMV, for both x distributions. The sine x is
        // almost constant inside a 256-value block, so a rank-1-per-block method
        // looks near-exact on it; the random x does not have that property.
        let cos_pair = |gpu: &Gpu, p: &gpu::Pipe, pb: &[u8], grid: (u32, u32, u32), n: usize, refs: &[f32]| -> Result<(f32, f32, usize, f32)> {
            gpu.run(|cmd| gpu.dispatch(cmd, p, pb, grid))?;
            let got = bytes_to_f32(&gpu.download(&y_psum, n as u64 * 4)?);
            let (mut dot, mut na, mut nb, mut exact, mut max_abs) = (0f64, 0f64, 0f64, 0usize, 0f32);
            for i in 0..got.len() {
                let a = got[i] as f64;
                let b = refs[i] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
                max_abs = max_abs.max((got[i] - refs[i]).abs());
                if got[i].to_bits() == ref_f[i].to_bits() {
                    exact += 1;
                }
            }
            Ok(((dot / (na.sqrt() * nb.sqrt())) as f32, (na / nb).sqrt() as f32, exact, max_abs))
        };
        let (cos_sine, amp_sine, exact_sine, max_sine) =
            cos_pair(&gpu, &p_psum, pb, pgrid, nrow_tot, &ref_f)?;
        // reload x with a high-frequency vector and re-measure
        let mut st2 = 0x1234_5678u32;
        let xr: Vec<f32> = (0..N_ROWS as usize)
            .map(|_| {
                st2 ^= st2 << 13;
                st2 ^= st2 >> 17;
                st2 ^= st2 << 5;
                (st2 as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect();
        gpu.upload(&x, &f32_bytes(&xr))?;
        // the reference must see the same x, or the cos is against the wrong vector
        gpu.run(|cmd| gpu.dispatch(cmd, &p_ref, bytemuck::bytes_of(&ref_push), ref_grid))?;
        let ref_rand = bytes_to_f32(&gpu.download(&y_ref, nrow_tot as u64 * 4)?);
        let (cos, amp, exact, max_abs) = cos_pair(&gpu, &p_psum, pb, pgrid, nrow_tot, &ref_rand)?;

        let m = iters;
        let hot_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    gpu.dispatch(cmd, &p_psum, pb, pgrid);
                    gpu.barrier(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let f_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    flush_once(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let c_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    flush_once(cmd);
                    gpu.dispatch(cmd, &p_psum, pb, pgrid);
                    gpu.barrier(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let hot_ms = hot_total / m as f64;
        let flush_ms = f_total / m as f64;
        let cold_ms = ((c_total - f_total) / m as f64).max(1e-4);
        let mut v = Vec::new();
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &p_psum, pb, pgrid);
                gpu.barrier(cmd);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(ms);
            }
        }
        let cold_ts = if v.is_empty() { f64::NAN } else { median(&mut v) };
        let cold_use = if cold_ms < 0.35 * flush_ms && cold_ts.is_finite() { cold_ts } else { cold_ms };
        let cold = tbytes as f64 / (cold_use * 1e6);
        let hot = tbytes as f64 / (hot_ms * 1e6);
        let row_gbps = cold;
        let ratio = cold_use / hot_ms;

        // implied FFN bytes/token if the table replaced the weights
        let real_visit = (N_ROWS as u64) * (N_BLK as u64) * 68;
        let psum_visit = (N_ROWS as u64) * (N_BLK as u64) * 4;
        let ffn_token = 0.945e9f64; // plan-50: 0.945 GB/token of expert weights
        let psum_token = ffn_token * (psum_visit as f64 / real_visit as f64);
        let ms_token = psum_token / (cold * 1e6);

        println!(
            "psum: cold {cold:.1} GB/s ({cold_use:.3} ms)  hot {hot:.1}  c/h {ratio:.2}  flush {:.0} GB/s  ts {cold_ts:.3} ms",
            (cold_mb << 20) as f64 / (flush_ms * 1e6)
        );
        println!(
            "correction vs shipped GEMV, sine x  : cos {cos_sine:.5}  amplitude x{amp_sine:.1}  exact {exact_sine}/{nrow_tot}  max_abs {max_sine:.3e}"
        );
        println!(
            "correction vs shipped GEMV, random x: cos {cos:.5}  amplitude x{amp:.1}  exact {exact}/{nrow_tot}  max_abs {max_abs:.3e}"
        );
        println!(
            "bytes: {psum_visit} B/visit vs {real_visit} B/visit ({:.1}x fewer) -> {:.1} MB/token, {ms_token:.2} ms/token at the measured cold rate [A]",
            real_visit as f64 / psum_visit as f64,
            psum_token / 1e6
        );
        println!(
            "gate: cold >= 140 -> {}; cos >= 0.99999 -> {}; all rows exact -> {}",
            if cold >= 140.0 { "PASS" } else { "FAIL" },
            if cos >= 0.99999 { "PASS" } else { "FAIL" },
            if exact == nrow_tot { "PASS" } else { "FAIL" }
        );
        println!(
            "VERDICT: {}",
            if cold >= 140.0 && cos >= 0.99999 && exact == nrow_tot {
                "PASS"
            } else if cos < 0.99999 {
                "FAIL on correctness -- rank-1 per block is not the GEMV; the rate is not usable"
            } else {
                "FAIL"
            }
        );
        return Ok(());
    }

    // ---- the matrix
    // ---- per-block residual correction arm (docs/ffn-r4.md 20). K group sums
    // per 256-value block instead of one; the table grows to 9*K*4 bytes per row.
    if has(&args, "--psumk") {
        println!();
        println!("== psumk (per-block residual correction: K group sums per block)");
        // high-frequency x, and the shipped kernel's output for that same x
        let mut st2 = 0x1234_5678u32;
        let xr: Vec<f32> = (0..N_ROWS as usize)
            .map(|_| {
                st2 ^= st2 << 13;
                st2 ^= st2 >> 17;
                st2 ^= st2 << 5;
                (st2 as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect();
        gpu.upload(&x, &f32_bytes(&xr))?;
        gpu.run(|cmd| gpu.dispatch(cmd, &p_ref, bytemuck::bytes_of(&ref_push), ref_grid))?;
        let ref_rand = bytes_to_f32(&gpu.download(&y_ref, n_exp as u64 * N_ROWS as u64 * 4)?);

        let w: Vec<u32> = gu68
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let nrow_tot = n_exp as usize * N_ROWS as usize;
        let klist: Vec<usize> =
            nums(&sval(&args, "--k-list").unwrap_or_else(|| "1,8,16".into()), "--k-list")?;
        let kmax = klist.iter().cloned().max().unwrap_or(1);
        let tbl = gpu.create_buffer(nrow_tot as u64 * N_BLK as u64 * kmax as u64 * 4 + 64, usage, false)?;
        let y_k = gpu.create_buffer(nrow_tot as u64 * 4, usage, false)?;

        println!(
            "{:>5} {:>10} {:>8} {:>10} {:>9} {:>8} {:>8} {:>7}",
            "K", "bytes/row", "vs bank", "cold GB/s", "cold ms", "hot", "cos", "rows"
        );
        for k in klist {
            if k == 0 || 256 % k != 0 {
                println!("{k:>5} skipped: 256 % K != 0");
                continue;
            }
            let nb = N_BLK as usize * k;
            let mut table = vec![0f32; nrow_tot * nb];
            let mut gbuf = vec![0f32; k];
            for e in 0..n_exp as usize {
                for row in 0..N_ROWS as usize {
                    for b in 0..N_BLK as usize {
                        let blk = (e * N_ROWS as usize + row) * N_BLK as usize + b;
                        block_gsums(&w, blk * BLOCK_U32, k, &mut gbuf);
                        let dst = ((e * N_ROWS as usize + row) * N_BLK as usize + b) * k;
                        table[dst..dst + k].copy_from_slice(&gbuf);
                    }
                }
            }
            let tbytes = (table.len() * 4) as u64;
            gpu.upload_range(&tbl, 0, bytemuck::cast_slice(&table))?;
            let spv_path = spv_dir.join(format!("gemv_psumk_{k}.spv"));
            compile_defs(
                &glslc,
                &PathBuf::from(r"shaders\gemv_psumk.comp"),
                &spv_path,
                &["-DWG_THREADS=128".to_string(), format!("-DKGRP={k}")],
                false,
            )?;
            let code = std::fs::read(&spv_path)?;
            let p_k = gpu.pipe(&code, 3, 16)?;
            gpu.bind(&p_k, &[&tbl, &x, &y_k]);
            let push = R4Push {
                n_rows: N_ROWS,
                rows_per_expert: N_ROWS,
                r_stride: k as u32,
                n_exp,
            };
            let pb = bytemuck::bytes_of(&push);
            let grid = ((N_ROWS + 127) / 128, n_exp, 1);

            gpu.run(|cmd| gpu.dispatch(cmd, &p_k, pb, grid))?;
            let got = bytes_to_f32(&gpu.download(&y_k, nrow_tot as u64 * 4)?);
            let (mut dot, mut na, mut nb2) = (0f64, 0f64, 0f64);
            for i in 0..got.len() {
                let a = got[i] as f64;
                let b = ref_rand[i] as f64;
                dot += a * b;
                na += a * a;
                nb2 += b * b;
            }
            let cos = (dot / (na.sqrt() * nb2.sqrt())) as f32;

            let m = iters;
            let hot_total = {
                let t = Instant::now();
                gpu.run(|cmd| {
                    for _ in 0..m {
                        gpu.dispatch(cmd, &p_k, pb, grid);
                        gpu.barrier(cmd);
                    }
                })?;
                t.elapsed().as_secs_f64() * 1e3
            };
            let f_total = {
                let t = Instant::now();
                gpu.run(|cmd| {
                    for _ in 0..m {
                        flush_once(cmd);
                    }
                })?;
                t.elapsed().as_secs_f64() * 1e3
            };
            let c_total = {
                let t = Instant::now();
                gpu.run(|cmd| {
                    for _ in 0..m {
                        flush_once(cmd);
                        gpu.dispatch(cmd, &p_k, pb, grid);
                        gpu.barrier(cmd);
                    }
                })?;
                t.elapsed().as_secs_f64() * 1e3
            };
            let hot_ms = hot_total / m as f64;
            let flush_ms = f_total / m as f64;
            let cold_sub = ((c_total - f_total) / m as f64).max(1e-4);
            let mut vv = Vec::new();
            for _ in 0..rounds {
                gpu.run(|cmd| {
                    flush_once(cmd);
                    gpu.ts_reset(cmd);
                    gpu.ts_write(cmd, 0);
                    gpu.dispatch(cmd, &p_k, pb, grid);
                    gpu.barrier(cmd);
                    gpu.ts_write(cmd, 1);
                })?;
                let ts = gpu.ts_read(2)?;
                let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
                if ms > 0.0 {
                    vv.push(ms);
                }
            }
            let cts = if vv.is_empty() { f64::NAN } else { median(&mut vv) };
            let cold_ms = if cts.is_finite() && cold_sub < 0.35 * flush_ms { cts } else { cold_sub };
            let cold = tbytes as f64 / (cold_ms * 1e6);
            let hot = tbytes as f64 / (hot_ms * 1e6);
            println!(
                "{:>5} {:>10} {:>7.2}x {:>10.1} {:>9.3} {:>8.1} {:>8.5} {:>7}",
                k,
                nb * 4,
                (nb * 4) as f64 / 612.0,
                cold,
                cold_ms,
                hot,
                cos,
                if cos >= 0.99999 { "exact" } else { "no" }
            );
        }
        println!("bank (exact) = 612 B/row; K=256 = 9,216 B/row, 15.06x the bank");
        return Ok(());
    }

    // ---- shared-x arm (docs/ffn-r4.md 21). Same arithmetic as ffn_r4, x staged
    // in shared memory; the shipped GEMV is re-timed in the same session first.
    if has(&args, "--sx") {
        println!();
        println!("== sx (x staged in shared memory; read-path change, same arithmetic)");
        let rp = bytemuck::bytes_of(&ref_push);
        let (_, ref_cold, ref_hot) = {
            let m = iters;
            let hot_total = {
                let t = Instant::now();
                gpu.run(|cmd| {
                    for _ in 0..m {
                        gpu.dispatch(cmd, &p_ref, rp, ref_grid);
                        gpu.barrier(cmd);
                    }
                })?;
                t.elapsed().as_secs_f64() * 1e3
            };
            let f_total = {
                let t = Instant::now();
                gpu.run(|cmd| {
                    for _ in 0..m {
                        flush_once(cmd);
                    }
                })?;
                t.elapsed().as_secs_f64() * 1e3
            };
            let c_total = {
                let t = Instant::now();
                gpu.run(|cmd| {
                    for _ in 0..m {
                        flush_once(cmd);
                        gpu.dispatch(cmd, &p_ref, rp, ref_grid);
                        gpu.barrier(cmd);
                    }
                })?;
                t.elapsed().as_secs_f64() * 1e3
            };
            let hot_ms = hot_total / m as f64;
            let cold_ms = ((c_total - f_total) / m as f64).max(1e-4);
            (
                hot_ms,
                bytes68 as f64 / (cold_ms * 1e6),
                bytes68 as f64 / (hot_ms * 1e6),
            )
        };
        println!(
            "shipped shape28, same session: cold {ref_cold:.1} GB/s  hot {ref_hot:.1} GB/s  c/h {:.2}",
            ref_hot / ref_cold
        );

        // high-frequency x and the shipped reference for that x
        let mut st3 = 0x1234_5678u32;
        let xr: Vec<f32> = (0..N_ROWS as usize)
            .map(|_| {
                st3 ^= st3 << 13;
                st3 ^= st3 >> 17;
                st3 ^= st3 << 5;
                (st3 as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect();
        gpu.upload(&x, &f32_bytes(&xr))?;
        gpu.run(|cmd| gpu.dispatch(cmd, &p_ref, rp, ref_grid))?;
        let ref_rand = bytes_to_f32(&gpu.download(&y_ref, n_exp as u64 * N_ROWS as u64 * 4)?);

        let nrow_tot = n_exp as usize * N_ROWS as usize;
        println!(
            "{:>4} {:>3} {:>3} {:>8} {:>10} {:>9} {:>6} {:>9} {:>9} {:>8}",
            "T", "R", "XQ", "shared", "cold GB/s", "hot GB/s", "c/h", "cos(rand)", "diffbits", "vs ref"
        );
        let mut best_r1: Option<(f64, f64, usize)> = None;
        for &t in &threads {
            let rpw = t / N_BLK;
            if rpw == 0 {
                continue;
            }
            for &r in &[1u32, 2, 4] {
                let xq = if r >= 4 { 2u32 } else { r };
                let kb = if xq == 1 {
                    (9.0 * 65.0 * 16.0 + r as f64 * t as f64 * 4.0) / 1024.0
                } else {
                    (2.0 * 9.0 * 65.0 * 16.0 + r as f64 * t as f64 * 4.0) / 1024.0
                };
                let spv_path = spv_dir.join(format!("ffn_r4s_T{t}_R{r}_X{xq}.spv"));
                compile_defs(
                    &glslc,
                    &PathBuf::from(r"shaders\ffn_r4s.comp"),
                    &spv_path,
                    &[
                        format!("-DWG_THREADS={t}"),
                        format!("-DROWS_Q={r}"),
                        format!("-DXQ={xq}"),
                    ],
                    false,
                )?;
                let code = std::fs::read(&spv_path)?;
                let p_sx = gpu.pipe(&code, 5, 16)?;
                gpu.bind(&p_sx, &[&w68, &grid, &signs, &x, &y_r4]);
                let push = R4Push {
                    n_rows: N_ROWS,
                    rows_per_expert: N_ROWS,
                    r_stride: r,
                    n_exp,
                };
                let pb = bytemuck::bytes_of(&push);
                let pgrid = ((N_ROWS + rpw - 1) / rpw, n_exp, 1);
                let ny = n_exp as u64 * r as u64 * N_ROWS as u64;

                gpu.run(|cmd| gpu.dispatch(cmd, &p_sx, pb, pgrid))?;
                let got = bytes_to_f32(&gpu.download(&y_r4, ny * 4)?);
                let (mut dot, mut na, mut nb, mut exact, mut max_abs) = (0f64, 0f64, 0f64, 0usize, 0f32);
                for e in 0..n_exp as usize {
                    for row in 0..N_ROWS as usize {
                        let a = got[e * r as usize * N_ROWS as usize + row];
                        let bref = ref_rand[e * N_ROWS as usize + row];
                        dot += a as f64 * bref as f64;
                        na += (a as f64) * (a as f64);
                        nb += (bref as f64) * (bref as f64);
                        max_abs = max_abs.max((a - bref).abs());
                        if a.to_bits() == bref.to_bits() {
                            exact += 1;
                        }
                    }
                }
                let cos = (dot / (na.sqrt() * nb.sqrt())) as f32;
                let _ = max_abs;

                let m = iters;
                let hot_total = {
                    let t0 = Instant::now();
                    gpu.run(|cmd| {
                        for _ in 0..m {
                            gpu.dispatch(cmd, &p_sx, pb, pgrid);
                            gpu.barrier(cmd);
                        }
                    })?;
                    t0.elapsed().as_secs_f64() * 1e3
                };
                let f_total = {
                    let t0 = Instant::now();
                    gpu.run(|cmd| {
                        for _ in 0..m {
                            flush_once(cmd);
                        }
                    })?;
                    t0.elapsed().as_secs_f64() * 1e3
                };
                let c_total = {
                    let t0 = Instant::now();
                    gpu.run(|cmd| {
                        for _ in 0..m {
                            flush_once(cmd);
                            gpu.dispatch(cmd, &p_sx, pb, pgrid);
                            gpu.barrier(cmd);
                        }
                    })?;
                    t0.elapsed().as_secs_f64() * 1e3
                };
                let hot_ms = hot_total / m as f64;
                let flush_ms = f_total / m as f64;
                let cold_sub = ((c_total - f_total) / m as f64).max(1e-4);
                let mut vv = Vec::new();
                for _ in 0..rounds {
                    gpu.run(|cmd| {
                        flush_once(cmd);
                        gpu.ts_reset(cmd);
                        gpu.ts_write(cmd, 0);
                        gpu.dispatch(cmd, &p_sx, pb, pgrid);
                        gpu.barrier(cmd);
                        gpu.ts_write(cmd, 1);
                    })?;
                    let ts = gpu.ts_read(2)?;
                    let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
                    if ms > 0.0 {
                        vv.push(ms);
                    }
                }
                let cts = if vv.is_empty() { f64::NAN } else { median(&mut vv) };
                let cold_ms =
                    if cts.is_finite() && cold_sub < 0.35 * flush_ms { cts } else { cold_sub };
                let cold = bytes68 as f64 / (cold_ms * 1e6);
                let hot = bytes68 as f64 / (hot_ms * 1e6);
                let ratio = cold_ms / hot_ms;
                println!(
                    "{:>4} {:>3} {:>3} {:>7.1}K {:>10.1} {:>9.1} {:>6.2} {:>9.5} {:>4}/{:<4} {:>7.2}x",
                    t,
                    r,
                    xq,
                    kb,
                    cold,
                    hot,
                    ratio,
                    cos,
                    exact,
                    nrow_tot,
                    cold / ref_cold
                );
                if r == 1 {
                    let cand = (cold, cos as f64, exact);
                    if best_r1.map(|(c, _, _)| cold > c).unwrap_or(true) {
                        best_r1 = Some(cand);
                    }
                }
            }
        }
        if let Some((cold, cos, exact)) = best_r1 {
            let ok = cold >= 190.0 && cos >= 0.99999 && exact == nrow_tot;
            println!(
                "sx gate: cold {cold:.1} >= 190 -> {}; cos {cos:.5} >= 0.99999 -> {}; exact {exact}/{nrow_tot} -> {}; VERDICT {}",
                if cold >= 190.0 { "PASS" } else { "FAIL" },
                if cos >= 0.99999 { "PASS" } else { "FAIL" },
                if exact == nrow_tot { "PASS" } else { "FAIL" },
                if ok { "PASS" } else { "FAIL" }
            );
        }
        return Ok(());
    }

    // ---- wall probe (docs/ffn-r4.md 22): sustained series, dequant isolation,
    // occupancy sweep. One session, one job.
    if has(&args, "--wall") {
        println!();
        println!("== wall probe (128 experts, 180.49 MB, same 68 B bank)");
        let n_series = av(&args, "--series", 1000).min(1023);
        let bytes = bytes68 as f64;
        let nrow_tot = n_exp as usize * N_ROWS as usize;

        // --- 1. sustained series on ffn_r4s R1, one submit, no flush
        let spv = spv_dir.join("ffn_r4s_T128_R1_X1.spv");
        compile_defs(
            &glslc,
            &PathBuf::from(r"shaders\ffn_r4s.comp"),
            &spv,
            &["-DWG_THREADS=128".to_string(), "-DROWS_Q=1".to_string(), "-DXQ=1".to_string()],
            false,
        )?;
        let code = std::fs::read(&spv)?;
        let p_sx = gpu.pipe(&code, 5, 16)?;
        gpu.bind(&p_sx, &[&w68, &grid, &signs, &x, &y_r4]);
        let push = R4Push { n_rows: N_ROWS, rows_per_expert: N_ROWS, r_stride: 1, n_exp };
        let pb = bytemuck::bytes_of(&push);
        let sgrid = (((N_ROWS + 13) / 14), n_exp, 1);

        let series = |p: &gpu::Pipe, pb: &[u8], grid: (u32, u32, u32)| -> Result<Vec<f64>> {
            let t0 = Instant::now();
            gpu.run(|cmd| {
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                for i in 0..n_series {
                    gpu.dispatch(cmd, p, pb, grid);
                    gpu.barrier(cmd);
                    gpu.ts_write(cmd, i + 1);
                }
            })?;
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            let ts = gpu.ts_read(n_series + 1)?;
            let v: Vec<f64> = (0..n_series as usize)
                .map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i])))
                .collect();
            let _ = wall;
            Ok(v)
        };
        let stats = |v: &[f64]| -> (f64, f64, f64) {
            let mut s = v.to_vec();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = s[s.len() / 2];
            let p10 = s[s.len() / 10];
            let p90 = s[s.len() * 9 / 10];
            (med, p10, p90)
        };

        // warm one dispatch
        gpu.run(|cmd| gpu.dispatch(cmd, &p_sx, pb, sgrid))?;
        let v1 = series(&p_sx, pb, sgrid)?;
        let (med, p10, p90) = stats(&v1);
        let total: f64 = v1.iter().sum();
        println!(
            "series sx R1 T128: {n_series} dispatches, no flush, barriered; total {total:.1} ms = {:.1} GB/s",
            bytes * n_series as f64 / (total * 1e6)
        );
        print!("  first 10 ms:");
        for x in v1.iter().take(10) {
            print!(" {x:.3}");
        }
        println!();
        print!("  first 10 GB/s:");
        for x in v1.iter().take(10) {
            print!(" {:.0}", bytes / (x * 1e6));
        }
        println!();
        print!("  last 10 ms:");
        for x in v1.iter().skip(v1.len() - 10) {
            print!(" {x:.3}");
        }
        println!();
        print!("  last 10 GB/s:");
        for x in v1.iter().skip(v1.len() - 10) {
            print!(" {:.0}", bytes / (x * 1e6));
        }
        println!();
        println!(
            "  median {med:.3} ms = {:.1} GB/s | p10 {p10:.3} ms = {:.1} GB/s | p90 {p90:.3} ms = {:.1} GB/s",
            bytes / (med * 1e6),
            bytes / (p10 * 1e6),
            bytes / (p90 * 1e6)
        );

        // cold reference in the same session
        let m = iters;
        let f_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    flush_once(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let c_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    flush_once(cmd);
                    gpu.dispatch(cmd, &p_sx, pb, sgrid);
                    gpu.barrier(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let cold_ms = ((c_total - f_total) / m as f64).max(1e-4);
        println!("  cold (flush-subtract, same session): {cold_ms:.3} ms = {:.1} GB/s", bytes / (cold_ms * 1e6));

        // the shipped kernel through the same instrument: the 8-dispatch average
        // is what the cold/hot columns have been using, so measure the series too
        let vref = series(&p_ref, bytemuck::bytes_of(&ref_push), ref_grid)?;
        let (mref, rlo, rhi) = stats(&vref);
        println!(
            "  shipped shape28 series: median {mref:.3} ms = {:.1} GB/s [p10 {:.1}, p90 {:.1}]  -> sx/shipped {:.2}x",
            bytes / (mref * 1e6),
            bytes / (rlo * 1e6),
            bytes / (rhi * 1e6),
            med.recip() / mref.recip()
        );

        // --- 2. dequant isolation: MODE 0 (full) vs 1 (raw words) vs 2 (x + 16 madds)
        println!();
        println!("dequant isolation (same grid, same block per thread, {n_series} sustained):");
        let mut modes: Vec<(u32, f64)> = Vec::new();
        for mode in [0u32, 1, 2] {
            println!("  mode {mode}: compile");
            let sp = spv_dir.join(format!("ffn_wall_m{mode}.spv"));
            compile_defs(
                &glslc,
                &PathBuf::from(r"shaders\ffn_wall.comp"),
                &sp,
                &["-DWG_THREADS=128".to_string(), format!("-DMODE={mode}")],
                false,
            )?;
            let c2 = std::fs::read(&sp)?;
            let p = gpu.pipe(&c2, 5, 16)?;
            gpu.bind(&p, &[&w68, &grid, &signs, &x, &y_r4]);
            println!("  mode {mode}: warm");
            gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, sgrid))?;
            println!("  mode {mode}: series");
            let v = series(&p, pb, sgrid)?;
            println!("  mode {mode}: done");
            let (mm, lo, hi) = stats(&v);
            let gb = bytes / (mm * 1e6);
            modes.push((mode, gb));
            println!(
                "  MODE {mode}: median {mm:.3} ms = {gb:.1} GB/s  [p10 {:.1}, p90 {:.1}]",
                bytes / (lo * 1e6),
                bytes / (hi * 1e6)
            );
        }
        if modes.len() == 3 {
            println!(
                "  ratio MODE1/MODE0 = {:.2}x (instruction cost of the format); MODE2/MODE0 = {:.2}x",
                modes[1].1 / modes[0].1,
                modes[2].1 / modes[0].1
            );
        }

        // --- 3. occupancy sweep on ffn_r4s R1
        println!();
        println!("occupancy sweep (ffn_r4s R1, shared 9.6 KB, series median):");
        println!("{:>5} {:>8} {:>9} {:>10} {:>9}", "T", "rows/WG", "WGs", "median GB/s", "cold GB/s");
        let mut best = (0u32, 0f64);
        for &t in &[64u32, 128, 256, 512] {
            let rpw = t / N_BLK;
            if rpw == 0 {
                continue;
            }
            let sp = spv_dir.join(format!("ffn_r4s_T{t}_R1_X1.spv"));
            compile_defs(
                &glslc,
                &PathBuf::from(r"shaders\ffn_r4s.comp"),
                &sp,
                &[format!("-DWG_THREADS={t}"), "-DROWS_Q=1".to_string(), "-DXQ=1".to_string()],
                false,
            )?;
            let c3 = std::fs::read(&sp)?;
            let p = gpu.pipe(&c3, 5, 16)?;
            gpu.bind(&p, &[&w68, &grid, &signs, &x, &y_r4]);
            let gr = ((N_ROWS + rpw - 1) / rpw, n_exp, 1);
            gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, gr))?;
            let v = series(&p, pb, gr)?;
            let (mm, _, _) = stats(&v);
            let gb = bytes / (mm * 1e6);
            // cold: timestamps around the kernel, immune to the flush-rate swing
            let mut vc = Vec::new();
            for _ in 0..rounds {
                gpu.run(|cmd| {
                    flush_once(cmd);
                    gpu.ts_reset(cmd);
                    gpu.ts_write(cmd, 0);
                    gpu.dispatch(cmd, &p, pb, gr);
                    gpu.barrier(cmd);
                    gpu.ts_write(cmd, 1);
                })?;
                let ts = gpu.ts_read(2)?;
                let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
                if ms > 0.0 {
                    vc.push(ms);
                }
            }
            let cm = if vc.is_empty() { 1.0 } else { median(&mut vc) };
            println!(
                "{:>5} {:>8} {:>9} {:>10.1} {:>9.1}",
                t,
                rpw,
                gr.0 as u64 * n_exp as u64,
                gb,
                bytes / (cm * 1e6)
            );
            if gb > best.1 {
                best = (t, gb);
            }
        }
        println!(
            "wall gate: best sustained {:.1} GB/s at T={} -> {} (>= 190)",
            best.1,
            best.0,
            if best.1 >= 190.0 { "PASS" } else { "FAIL" }
        );
        let _ = nrow_tot;
        return Ok(());
    }

    // ---- pattern probe (docs/ffn-r4.md 23): the same 180.49 MB read three ways.
    if has(&args, "--pattern") {
        println!();
        println!("== pattern probe: 180.49 MB, 1000 dispatches each, per-dispatch timestamps");
        let n_series = av(&args, "--series", 1000).min(1023);
        let bytes = bytes68 as f64;
        let bpe: u32 = 20736; // 2304 rows * 9 blocks
        let n_tasks = bpe * n_exp;
        let stride_blocks: u32 = 450_000; // 30.6 MB per slot; 128 slots = 3.92 GB, under the 4 GB maxStorageBufferRange
        let bank_bytes = (n_exp as u64) * (stride_blocks as u64) * 68;
        println!(
            "bank {:.2} GB ({} slots x {:.1} MB), {} blocks of 68 B per expert",
            bank_bytes as f64 / 1e9,
            n_exp,
            (stride_blocks as f64 * 68.0) / 1e6,
            bpe
        );

        // slot tables and orders
        let mut st = 0x9E37_79B9u32;
        let mut perm: Vec<u32> = (0..n_exp).collect();
        for i in (1..perm.len()).rev() {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            let j = (st as usize) % (i + 1);
            perm.swap(i, j);
        }
        // routing order: 16 tokens x 8 experts, each token's eight scattered
        let mut route: Vec<u32> = Vec::with_capacity(n_exp as usize);
        for tok in 0..(n_exp / 8) as usize {
            for j in 0..8usize {
                route.push(perm[tok * 8 + j]);
            }
        }
        let identity: Vec<u32> = (0..n_exp).collect();
        let slot_dense: Vec<u32> = (0..n_exp).map(|e| e * bpe).collect();
        let slot_bank: Vec<u32> = (0..n_exp).map(|e| perm[e as usize] * stride_blocks).collect();

        let bank = match gpu.create_buffer(bank_bytes, usage, false) {
            Ok(b) => b,
            Err(e) => {
                println!("bank allocation failed: {e}");
                return Ok(());
            }
        };
        let t0 = Instant::now();
        let per = (bpe as usize) * 68;
        for e in 0..n_exp as usize {
            let off = (perm[e] as u64) * (stride_blocks as u64) * 68;
            gpu.upload_range(&bank, off, &gu68[e * per..(e + 1) * per])?;
        }
        println!("bank populated: {:.0} MB in {:.1} s", (n_exp as f64) * 1.41, t0.elapsed().as_secs_f64());

        let ord_b = gpu.create_buffer(512 * 4, usage, false)?;
        let slot_b = gpu.create_buffer(512 * 4, usage, false)?;
        let yb = gpu.create_buffer(4096 * 4 * 8, usage, false)?;
        let spv_path = spv_dir.join("bank_gather.spv");
        compile_defs(
            &glslc,
            &PathBuf::from(r"shaders\bank_gather.comp"),
            &spv_path,
            &["-DWG_THREADS=128".to_string()],
            false,
        )?;
        let code = std::fs::read(&spv_path)?;
        let p = gpu.pipe(&code, 4, 16)?;
        let push = R4Push { n_rows: n_tasks, rows_per_expert: bpe, r_stride: 0, n_exp };
        let pb = bytemuck::bytes_of(&push);
        let grid = ((n_tasks + 127) / 128, 1, 1);

        let run_one = |label: &str, buf: &gpu::Buf, ord: &[u32], slot: &[u32]| -> Result<f64> {
            gpu.upload(&ord_b, bytemuck::cast_slice(ord))?;
            gpu.upload(&slot_b, bytemuck::cast_slice(slot))?;
            let p2 = gpu.pipe(&code, 4, 16)?;
            gpu.bind(&p2, &[buf, &ord_b, &slot_b, &yb]);
            gpu.run(|cmd| gpu.dispatch(cmd, &p2, pb, grid))?;
            gpu.run(|cmd| {
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                for i in 0..n_series {
                    gpu.dispatch(cmd, &p2, pb, grid);
                    gpu.barrier(cmd);
                    gpu.ts_write(cmd, i + 1);
                }
            })?;
            let ts = gpu.ts_read(n_series + 1)?;
            let mut v: Vec<f64> = (0..n_series as usize)
                .map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i])))
                .collect();
            let raw = v.clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = v[v.len() / 2];
            println!(
                "  {label:<18} median {med:.3} ms = {:6.1} GB/s  [p10 {:.1}, p90 {:.1}]",
                bytes / (med * 1e6),
                bytes / (v[v.len() / 10] * 1e6),
                bytes / (v[v.len() * 9 / 10] * 1e6)
            );
            // integrity: the same 180.49 MB read in a different order must sum to
            // the same value. A case that reads nothing sums to ~0.
            let yv = bytes_to_f32(&gpu.download(&yb, (n_tasks / 128) as u64 * 4)?);
            let tot: f64 = yv.iter().map(|v| *v as f64).sum();
            println!("    integrity sum {tot:.6e}");
            println!(
                "    first5 {:?}  last5 {:?}",
                raw.iter().take(5).map(|x| format!("{x:.3}")).collect::<Vec<_>>(),
                raw.iter().skip(raw.len() - 5).map(|x| format!("{x:.3}")).collect::<Vec<_>>()
            );
            let _ = p;
            Ok(bytes / (med * 1e6))
        };

        let a_contig = run_one("contiguous", &w68, &identity, &slot_dense)?;
        let c_sorted = run_one("bank sorted", &bank, &identity, &slot_bank)?;
        let a_routed = run_one("bank routed", &bank, &route, &slot_bank)?;
        println!(
            "  ratios: sorted/contig {:.2}x, routed/contig {:.2}x, routed/sorted {:.2}x",
            c_sorted / a_contig,
            a_routed / a_contig,
            a_routed / c_sorted
        );
        let best = a_contig.max(c_sorted).max(a_routed);
        println!(
            "  pattern gate: best {best:.1} GB/s -> {} (>= 250 means gather locality)",
            if best >= 250.0 { "PATTERN-BOUND" } else { "NOT the pattern" }
        );
        return Ok(());
    }

    // ---- thermal / power probe (docs/ffn-r4.md 24): sustained heat and the KV
    // control in the same session.
    if has(&args, "--heat") {
        let secs = fv(&args, "--heat", 300.0);
        println!();
        println!("== heat: contiguous 68 B read for {secs:.0} s, no idle");
        let bpe: u32 = 20736;
        let n_tasks = bpe * n_exp;
        let identity: Vec<u32> = (0..n_exp).collect();
        let slot_dense: Vec<u32> = (0..n_exp).map(|e| e * bpe).collect();
        let ord_b = gpu.create_buffer(512 * 4, usage, false)?;
        let slot_b = gpu.create_buffer(512 * 4, usage, false)?;
        gpu.upload(&ord_b, bytemuck::cast_slice(&identity))?;
        gpu.upload(&slot_b, bytemuck::cast_slice(&slot_dense))?;
        let yb = gpu.create_buffer(4096 * 4 * 8, usage, false)?;
        let spv_path = spv_dir.join("bank_gather.spv");
        compile_defs(
            &glslc,
            &PathBuf::from(r"shaders\bank_gather.comp"),
            &spv_path,
            &["-DWG_THREADS=128".to_string()],
            false,
        )?;
        let code = std::fs::read(&spv_path)?;
        let p = gpu.pipe(&code, 4, 16)?;
        gpu.bind(&p, &[&w68, &ord_b, &slot_b, &yb]);
        let push = R4Push { n_rows: n_tasks, rows_per_expert: bpe, r_stride: 0, n_exp };
        let pb = bytemuck::bytes_of(&push);
        let grid = ((n_tasks + 127) / 128, 1, 1);
        let bytes = bytes68 as f64;

        let t0 = Instant::now();
        let mut win_t = 0.0f64;
        let mut win_n = 0u32;
        let mut next_print = 0.0f64;
        while t0.elapsed().as_secs_f64() < secs {
            let tb = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..1000 {
                    gpu.dispatch(cmd, &p, pb, grid);
                    gpu.barrier(cmd);
                }
            })?;
            let dt = tb.elapsed().as_secs_f64();
            win_t += dt;
            win_n += 1000;
            let t = t0.elapsed().as_secs_f64();
            if t >= next_print {
                println!(
                    "  t={:6.1} s  last {:.1} s: {:6.1} GB/s  (cumulative {:.1})",
                    t,
                    win_t,
                    win_n as f64 * bytes / (win_t * 1e6),
                    win_n as f64 * bytes / (t * 1e6)
                );
                next_print += 10.0;
                win_t = 0.0;
                win_n = 0;
            }
        }
        return Ok(());
    }

    if has(&args, "--kv") {
        println!();
        println!("== kv control: 80 B cells, one thread per key, series");
        let kv_mb = av(&args, "--kv-mb", 640) as u64; // 8 kv * 500,114 keys * 80 B
        let kv_bytes = kv_mb << 20;
        let n_cells = (kv_bytes / 80) as u32;
        let kvb = gpu.create_buffer(kv_bytes, usage, false)?;
        // populate so the reads are real; a cheap pattern is enough
        let mut pat = vec![0u32; (16 << 20) / 4];
        let mut st = 0x51ED_2701u32;
        for v in pat.iter_mut() {
            st ^= st << 13;
            st ^= st >> 17;
            st ^= st << 5;
            *v = st;
        }
        let mut off = 0u64;
        while off < kv_bytes {
            let n = (((kv_bytes - off) as usize).min(pat.len() * 4)) & !3;
            gpu.upload_range(&kvb, off, bytemuck::cast_slice(&pat[..n / 4]))?;
            off += n as u64;
        }
        println!("kv buffer {:.1} MB ({} cells of 80 B) populated", kv_bytes as f64 / 1e6, n_cells);
        let yk = gpu.create_buffer(4096 * 4 * 8, usage, false)?;
        let spv_path = spv_dir.join("kv_sweep.spv");
        compile_defs(
            &glslc,
            &PathBuf::from(r"shaders\kv_sweep.comp"),
            &spv_path,
            &["-DWG_THREADS=128".to_string()],
            false,
        )?;
        let code = std::fs::read(&spv_path)?;
        let p = gpu.pipe(&code, 2, 16)?;
        gpu.bind(&p, &[&kvb, &yk]);
        let push = R4Push { n_rows: n_cells, rows_per_expert: 0, r_stride: 0, n_exp };
        let pb = bytemuck::bytes_of(&push);
        let grid = ((n_cells + 127) / 128, 1, 1);
        gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, grid))?;
        let n_series = av(&args, "--series", 300).min(1023);
        gpu.run(|cmd| {
            gpu.ts_reset(cmd);
            gpu.ts_write(cmd, 0);
            for i in 0..n_series {
                gpu.dispatch(cmd, &p, pb, grid);
                gpu.barrier(cmd);
                gpu.ts_write(cmd, i + 1);
            }
        })?;
        let ts = gpu.ts_read(n_series + 1)?;
        let mut v: Vec<f64> = (0..n_series as usize)
            .map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i])))
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = v[v.len() / 2];
        println!(
            "  kv 80 B cells: median {med:.3} ms = {:.1} GB/s  [p10 {:.1}, p90 {:.1}]",
            kv_bytes as f64 / (med * 1e6),
            kv_bytes as f64 / (v[v.len() / 10] * 1e6),
            kv_bytes as f64 / (v[v.len() * 9 / 10] * 1e6)
        );
        let yv = bytes_to_f32(&gpu.download(&yk, (n_cells / 128) as u64 * 4)?);
        let tot: f64 = yv.iter().map(|x| *x as f64).sum();
        println!("  integrity sum {tot:.6e}");
        return Ok(());
    }

    // ---- addendum: size curve and DMA vs compute (docs/ffn-r4.md 24.3-24.4)
    if has(&args, "--size") {
        println!();
        println!("== size curve: contiguous 68 B read, same kernel, 1000 dispatches each");
        let max_mb = av(&args, "--size-max-mb", 3900) as u64;
        let max_bytes = max_mb << 20;
        let big = match gpu.create_buffer(max_bytes, usage, false) {
            Ok(b) => b,
            Err(e) => {
                println!("allocation of {max_mb} MB failed: {e}");
                return Ok(());
            }
        };
        // fill once so the reads are real; fill_zero is the store path
        let n_fill = (max_bytes / 4) as u32;
        let fpush: u32 = n_fill;
        let fgrid = ((n_fill + 63) / 64, 1, 1);
        gpu.bind(&p_fill, &[&big]);
        let t0 = Instant::now();
        gpu.run(|cmd| gpu.dispatch(cmd, &p_fill, bytemuck::bytes_of(&fpush), fgrid))?;
        println!("filled {max_mb} MB in {:.1} s ({:.0} GB/s stores)", t0.elapsed().as_secs_f64(),
            max_bytes as f64 / t0.elapsed().as_secs_f64() / 1e9);

        let identity: Vec<u32> = (0..n_exp).collect();
        let ord_b = gpu.create_buffer(512 * 4, usage, false)?;
        gpu.upload(&ord_b, bytemuck::cast_slice(&identity))?;
        let slot_b = gpu.create_buffer(512 * 4, usage, false)?;
        let yb = gpu.create_buffer(4096 * 4 * 8, usage, false)?;
        let spv_path = spv_dir.join("bank_gather.spv");
        compile_defs(&glslc, &PathBuf::from(r"shaders\bank_gather.comp"), &spv_path,
            &["-DWG_THREADS=128".to_string()], false)?;
        let code = std::fs::read(&spv_path)?;
        println!("{:>8} {:>10} {:>9} {:>10}", "MB", "blocks", "median ms", "GB/s");
        let mut curve: Vec<(u64, f64)> = Vec::new();
        for mb in [64u64, 180, 512, 2048, max_mb] {
            if mb > max_mb {
                continue;
            }
            let bytes = mb << 20;
            let nb = (bytes / 68) as u32; // one block per thread
            // slot table: identity over blocks-per-expert so slot[e]=e*bpe covers
            // only the first 128*bpe blocks; instead read a flat window
            let slot_flat: Vec<u32> = (0..n_exp).map(|e| e * (nb / n_exp)).collect();
            gpu.upload(&slot_b, bytemuck::cast_slice(&slot_flat))?;
            let p = gpu.pipe(&code, 4, 16)?;
            gpu.bind(&p, &[&big, &ord_b, &slot_b, &yb]);
            let push = R4Push { n_rows: nb, rows_per_expert: nb / n_exp, r_stride: 0, n_exp };
            let pb = bytemuck::bytes_of(&push);
            let grid = ((nb + 127) / 128, 1, 1);
            gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, grid))?;
            let n_series = av(&args, "--series", 200).min(1023);
            gpu.run(|cmd| {
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                for i in 0..n_series {
                    gpu.dispatch(cmd, &p, pb, grid);
                    gpu.barrier(cmd);
                    gpu.ts_write(cmd, i + 1);
                }
            })?;
            let ts = gpu.ts_read(n_series + 1)?;
            let mut v: Vec<f64> = (0..n_series as usize)
                .map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i])))
                .collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = v[v.len() / 2];
            let gb = bytes as f64 / (med * 1e6);
            println!("{:>8} {:>10} {:>9.3} {:>10.1}", mb, nb, med, gb);
            curve.push((mb, gb));
        }
        if let (Some(a), Some(b)) = (curve.first(), curve.last()) {
            println!("  curve: {:.1} GB/s at {} MB -> {:.1} GB/s at {} MB ({:+.1}%)",
                a.1, a.0, b.1, b.0, (b.1 / a.1 - 1.0) * 100.0);
        }
        let _ = p_fill;
        return Ok(());
    }

    if has(&args, "--dma") {
        println!();
        println!("== dma vs compute: vkCmdCopyBuffer, same bytes");
        let dst180 = gpu.create_buffer(bytes68 + 64, usage, false)?;
        let mut reps = 20u32;
        gpu.run(|cmd| {
            for _ in 0..reps {
                gpu.cmd_copy(cmd, &w68, 0, &dst180, 0, bytes68);
            }
        })?;
        let t = Instant::now();
        gpu.run(|cmd| {
            for _ in 0..reps {
                gpu.cmd_copy(cmd, &w68, 0, &dst180, 0, bytes68);
            }
        })?;
        let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!(
            "  180.49 MB copy: {ms:.3} ms = {:.1} GB/s moved (read+write traffic {:.0} GB/s)",
            bytes68 as f64 / (ms * 1e6),
            2.0 * bytes68 as f64 / (ms * 1e6)
        );
        // 2 GB copy
        let two_gb = 2u64 << 30;
        let src2 = gpu.create_buffer(two_gb, usage, false)?;
        let dst2 = gpu.create_buffer(two_gb, usage, false)?;
        let n2 = (two_gb / 4) as u32;
        let fpush2: u32 = n2;
        let fgrid2 = ((n2 + 63) / 64, 1, 1);
        gpu.bind(&p_fill, &[&src2]);
        gpu.run(|cmd| gpu.dispatch(cmd, &p_fill, bytemuck::bytes_of(&fpush2), fgrid2))?;
        reps = 3;
        gpu.run(|cmd| {
            for _ in 0..reps {
                gpu.cmd_copy(cmd, &src2, 0, &dst2, 0, two_gb);
            }
        })?;
        let t = Instant::now();
        gpu.run(|cmd| {
            for _ in 0..reps {
                gpu.cmd_copy(cmd, &src2, 0, &dst2, 0, two_gb);
            }
        })?;
        let ms2 = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!(
            "  2.00 GB copy: {ms2:.3} ms = {:.1} GB/s moved (read+write traffic {:.0} GB/s)",
            two_gb as f64 / (ms2 * 1e6),
            2.0 * two_gb as f64 / (ms2 * 1e6)
        );
        let _ = &p_fill;
        return Ok(());
    }

    // ---- load-width ladder (docs/ffn-r4.md 25): 1 GiB, 4/8/16 B per lane.
    if has(&args, "--ladder") {
        println!();
        println!("== load-width ladder: 1 GiB contiguous, 256 thr/WG, 4096 WGs");
        let gb1: u64 = (av(&args, "--ladder-mb", 1024) as u64) << 20;
        let buf = gpu.create_buffer(gb1, usage, false)?;
        let nf = (gb1 / 4) as u32;
        let fpush: u32 = nf;
        let fgrid = ((nf + 63) / 64, 1, 1);
        gpu.bind(&p_fill, &[&buf]);
        let t0 = Instant::now();
        gpu.run(|cmd| gpu.dispatch(cmd, &p_fill, bytemuck::bytes_of(&fpush), fgrid))?;
        println!(
            "filled {:.2} GiB in {:.1} s ({:.0} GB/s stores)",
            gb1 as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64(),
            gb1 as f64 / t0.elapsed().as_secs_f64() / 1e9
        );
        let out = gpu.create_buffer(4096 * 4 * 8, usage, false)?;
        let wgs: u32 = 4096;
        let threads: u32 = 256;
        let lanes = wgs * threads;
        println!("{:>6} {:>5} {:>10} {:>10} {:>10} {:>9}", "width", "pair", "median ms", "GB/s", "p10", "p90");
        let mut res: Vec<(u32, u32, f64)> = Vec::new();
        for (width, pair, ns) in [(4u32, 1u32, 300u32), (8, 1, 300), (16, 1, 1000), (16, 2, 300)] {
            let spv = spv_dir.join(format!("ladder_w{width}_p{pair}.spv"));
            compile_defs(
                &glslc,
                &PathBuf::from(r"shaders\ladder.comp"),
                &spv,
                &[
                    "-DWG_THREADS=256".to_string(),
                    format!("-DWIDTH={width}"),
                    format!("-DPAIR={pair}"),
                ],
                false,
            )?;
            let code = std::fs::read(&spv)?;
            let p = gpu.pipe(&code, 2, 16)?;
            gpu.bind(&p, &[&buf, &out]);
            let n = (gb1 / width as u64) as u32;
            let push = R4Push { n_rows: n, rows_per_expert: lanes * pair, r_stride: 0, n_exp: 0 };
            let pb = bytemuck::bytes_of(&push);
            let grid = (wgs, 1, 1);
            gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, grid))?;
            gpu.run(|cmd| {
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                for i in 0..ns {
                    gpu.dispatch(cmd, &p, pb, grid);
                    gpu.barrier(cmd);
                    gpu.ts_write(cmd, i + 1);
                }
            })?;
            let ts = gpu.ts_read(ns + 1)?;
            let mut v: Vec<f64> = (0..ns as usize)
                .map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i])))
                .collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = v[v.len() / 2];
            let gb = gb1 as f64 / (med * 1e6);
            println!(
                "{:>5}B {:>5} {:>10.3} {:>10.1} {:>10.1} {:>9.1}",
                width,
                pair,
                med,
                gb,
                gb1 as f64 / (v[v.len() / 10] * 1e6),
                gb1 as f64 / (v[v.len() * 9 / 10] * 1e6)
            );
            res.push((width, pair, gb));
        }
        let w4 = res.iter().find(|r| r.0 == 4).map(|r| r.2).unwrap_or(0.0);
        let w16 = res.iter().find(|r| r.0 == 16 && r.1 == 1).map(|r| r.2).unwrap_or(0.0);
        let w16p = res.iter().find(|r| r.0 == 16 && r.1 == 2).map(|r| r.2).unwrap_or(0.0);
        println!(
            "  ladder: 4B {w4:.1} -> 16B {w16:.1} ({:.2}x); 16B+pair {w16p:.1}",
            w16 / w4
        );
        println!(
            "  gate: 16B >= 250 -> {}; else the box is the limit",
            if w16 >= 250.0 { "load-width-bound" } else { "box-bound" }
        );
        return Ok(());
    }

    // ---- coalesced weight stage on the real bank (docs/ffn-r4.md 25.4)
    if has(&args, "--gstage") {
        println!();
        println!("== staged weight read: iq2xxs_gemv_dyn_smem on the real 68 B bank");
        let spv = std::fs::read(r"shaders\iq2xxs_gemv_dyn_smem.spv")?;
        let p = gpu.pipe(&spv, 6, 16)?;
        gpu.bind(&p, &[&w68, &grid, &signs, &x, &y_r4, &ids_b]);
        let push = RefPush { n_rows: N_ROWS, n_blocks: N_BLK, rows_per_expert: N_ROWS };
        let pb = bytemuck::bytes_of(&push);
        let grid = ((N_ROWS + 55) / 56, n_exp, 1);
        gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, grid))?;
        let n_series = av(&args, "--series", 300).min(1023);
        gpu.run(|cmd| {
            gpu.ts_reset(cmd);
            gpu.ts_write(cmd, 0);
            for i in 0..n_series {
                gpu.dispatch(cmd, &p, pb, grid);
                gpu.barrier(cmd);
                gpu.ts_write(cmd, i + 1);
            }
        })?;
        let ts = gpu.ts_read(n_series + 1)?;
        let mut v: Vec<f64> = (0..n_series as usize)
            .map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i])))
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = v[v.len() / 2];
        println!(
            "  smem GEMV (56 rows/WG, coalesced uvec4 stage): median {med:.3} ms = {:.1} GB/s [p10 {:.1}, p90 {:.1}]",
            bytes68 as f64 / (med * 1e6),
            bytes68 as f64 / (v[v.len() / 10] * 1e6),
            bytes68 as f64 / (v[v.len() * 9 / 10] * 1e6)
        );
        return Ok(());
    }
    // ---- lane-contiguous slab GEMV (docs/ffn-r4.md 26)
    if has(&args, "--lane") {
        println!();
        println!("== lane: coalesced slab stage + block-per-thread dequant");
        for &t in &threads {
            if t > 256 {
                continue;
            }
            for &r in &[1u32, 4] {
                let xq = if r >= 4 { 2u32 } else { r };
                let rpw = t / N_BLK;
                let spv = spv_dir.join(format!("ffn_lane_T{t}_R{r}_X{xq}.spv"));
                compile_defs(
                    &glslc,
                    &PathBuf::from(r"shaders\ffn_lane.comp"),
                    &spv,
                    &[format!("-DWG_THREADS={t}"), format!("-DROWS_Q={r}"), format!("-DXQ={xq}")],
                    false,
                )?;
                let code = std::fs::read(&spv)?;
                let p = gpu.pipe(&code, 5, 16)?;
                gpu.bind(&p, &[&w68, &grid, &signs, &x, &y_r4]);
                let push = R4Push { n_rows: N_ROWS, rows_per_expert: N_ROWS, r_stride: r, n_exp };
                let pb = bytemuck::bytes_of(&push);
                let pgrid = ((N_ROWS + rpw - 1) / rpw, n_exp, 1);
                let ny = n_exp as u64 * r as u64 * N_ROWS as u64;
                gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, pgrid))?;
                let got = bytes_to_f32(&gpu.download(&y_r4, ny * 4)?);
                let mut diffbits = 0usize;
                for e in 0..n_exp as usize {
                    for row in 0..N_ROWS as usize {
                        let a = got[e * r as usize * N_ROWS as usize + row];
                        let bb = ref_f[e * N_ROWS as usize + row];
                        if a.to_bits() != bb.to_bits() {
                            diffbits += 1;
                        }
                    }
                }
                let n_series = av(&args, "--series", 300).min(1023);
                gpu.run(|cmd| {
                    gpu.ts_reset(cmd);
                    gpu.ts_write(cmd, 0);
                    for i in 0..n_series {
                        gpu.dispatch(cmd, &p, pb, pgrid);
                        gpu.barrier(cmd);
                        gpu.ts_write(cmd, i + 1);
                    }
                })?;
                let ts = gpu.ts_read(n_series + 1)?;
                let mut v: Vec<f64> = (0..n_series as usize)
                    .map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i])))
                    .collect();
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = v[v.len() / 2];
                println!(
                    "  T{t} R{r} XQ{xq}: median {med:.3} ms = {:6.1} GB/s [p10 {:.1}, p90 {:.1}]  diffbits {diffbits}",
                    bytes68 as f64 / (med * 1e6),
                    bytes68 as f64 / (v[v.len() / 10] * 1e6),
                    bytes68 as f64 / (v[v.len() * 9 / 10] * 1e6)
                );
            }
        }
        return Ok(());
    }
    // ---- dot-product capability probe (docs/ffn-r4.md 27)
    if has(&args, "--dotinfo") {
        println!("== dot-product capability");
        let pdevs = unsafe { gpu.instance.enumerate_physical_devices()? };
        for pd in pdevs {
            let props = unsafe { gpu.instance.get_physical_device_properties(pd) };
            let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if name != gpu.name {
                continue;
            }
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let int16;
            {
                let mut f2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut f12)
                    .push_next(&mut f13);
                unsafe { gpu.instance.get_physical_device_features2(pd, &mut f2) };
                int16 = f2.features.shader_int16 == vk::TRUE;
            }
            println!("  device {name} api {:?}", props.api_version);
            println!("  shaderIntegerDotProduct: {}", f13.shader_integer_dot_product == vk::TRUE);
            println!("  shaderInt8: {}  shaderInt16: {}", f12.shader_int8 == vk::TRUE, int16);
            // what the extension list says
            let exts = unsafe { gpu.instance.enumerate_device_extension_properties(pd)? };
            let names: Vec<String> = exts.iter().map(|e| unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy().into_owned()).collect();
            println!("  VK_KHR_shader_integer_dot_product advertised: {}", names.iter().any(|n| n == "VK_KHR_shader_integer_dot_product"));
        }
        return Ok(());
    }
    // ---- thread-major 8-lane repack (docs/ffn-r4.md 28)
    if has(&args, "--tr8") {
        println!();
        println!("== tr8: 8-lane thread-major repack, 5 uvec4 per lane");
        let words: Vec<u32> = gu68.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let n_blocks = words.len() / 17;
        let n_groups = (n_blocks + 7) / 8;
        let mut tr = vec![0u32; n_groups * 5 * 8 * 4];
        let t0 = Instant::now();
        for k in 0..n_blocks {
            let gidx = k / 8;
            let lane = k % 8;
            for s in 0..5usize {
                for j in 0..4usize {
                    let w = s * 4 + j;
                    let v = if w < 17 { words[k * 17 + w] } else { 0 };
                    tr[((gidx * 5 + s) * 8 + lane) * 4 + j] = v;
                }
            }
        }
        let tr_bytes = (tr.len() * 4) as u64;
        println!("repacked {n_blocks} blocks -> {n_groups} groups, {:.2} MB ({:.0} B per 68 B block) in {:.2} s",
            tr_bytes as f64 / 1e6, tr_bytes as f64 / n_blocks as f64, t0.elapsed().as_secs_f64());
        let trb = gpu.create_buffer(tr_bytes + 64, usage, false)?;
        gpu.upload(&trb, bytemuck::cast_slice(&tr))?;
        drop(tr);
        for &t in &[128u32] {
            let rpw = t / N_BLK;
            let spv = spv_dir.join(format!("ffn_tr8_T{t}.spv"));
            compile_defs(&glslc, &PathBuf::from(r"shaders\ffn_tr8.comp"), &spv,
                &[format!("-DWG_THREADS={t}")], false)?;
            let code = std::fs::read(&spv)?;
            let p = gpu.pipe(&code, 5, 16)?;
            gpu.bind(&p, &[&trb, &grid, &signs, &x, &y_r4]);
            let push = R4Push { n_rows: N_ROWS, rows_per_expert: N_ROWS, r_stride: 1, n_exp };
            let pb = bytemuck::bytes_of(&push);
            let pgrid = ((N_ROWS + rpw - 1) / rpw, n_exp, 1);
            gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, pgrid))?;
            let got = bytes_to_f32(&gpu.download(&y_r4, n_exp as u64 * N_ROWS as u64 * 4)?);
            let mut diffbits = 0usize;
            for i in 0..got.len() {
                if got[i].to_bits() != ref_f[i].to_bits() { diffbits += 1; }
            }
            let n_series = av(&args, "--series", 300).min(1023);
            gpu.run(|cmd| {
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                for i in 0..n_series {
                    gpu.dispatch(cmd, &p, pb, pgrid);
                    gpu.barrier(cmd);
                    gpu.ts_write(cmd, i + 1);
                }
            })?;
            let ts = gpu.ts_read(n_series + 1)?;
            let mut v: Vec<f64> = (0..n_series as usize)
                .map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i]))).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = v[v.len() / 2];
            println!("  T{t} R1: median {med:.3} ms = {:.1} GB/s useful ({:.1} requested) [p10 {:.1}, p90 {:.1}]  diffbits {diffbits}",
                bytes68 as f64 / (med * 1e6),
                tr_bytes as f64 / (med * 1e6),
                bytes68 as f64 / (v[v.len() / 10] * 1e6),
                bytes68 as f64 / (v[v.len() * 9 / 10] * 1e6));
        }
        return Ok(());
    }
    // ---- per-format GEMV rate (docs/ffn-r4.md 29)
    if has(&args, "--fmt") {
        println!();
        println!("== per-format GEMV rate, 128 MB buffer, 300 dispatches each");
        let mb = av(&args, "--fmt-mb", 128) as u64;
        let bytes = mb << 20;
        let fbuf = gpu.create_buffer(bytes, usage, false)?;
        let mut st = 0x2545_F491u32;
        let mut pat = vec![0u32; (16 << 20) / 4];
        for v in pat.iter_mut() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; *v = st; }
        let mut off = 0u64;
        while off < bytes {
            let n = (((bytes - off) as usize).min(pat.len() * 4)) & !3;
            gpu.upload_range(&fbuf, off, bytemuck::cast_slice(&pat[..n / 4]))?;
            off += n as u64;
        }
        let fx = gpu.create_buffer(3072 * 4, usage, false)?;
        let fxv: Vec<f32> = (0..3072).map(|i| ((i as f32) * 0.001).sin() + 0.5).collect();
        gpu.upload(&fx, &gpu::f32_bytes(&fxv))?;
        let fy = gpu.create_buffer(1 << 20, usage, false)?;
        println!("{:>8} {:>6} {:>10} {:>10} {:>9} {:>12}", "format", "bpw", "B/row", "GB/s", "rate/bpw", "vs iq2_xxs");
        let iq2 = 139.3f64; // measured, docs/ffn-r4.md 22
        let iq2_bpr = 816.0f64;
        for (label, spv_name, bpb, vpb, rpw) in [
            ("q8_0", "q8_0_gemv_warps.spv", 36u32, 32u32, 8u32),
            ("q4_k", "q4k_gemv_fast.spv", 144, 256, 28),
            ("q5_k", "q5k_gemv_fast.spv", 176, 256, 28),
            ("q6_k", "q6_k_gemv_fast.spv", 210, 256, 28),
        ] {
            let nblk = 3072 / vpb;
            let row_bytes = (nblk * bpb) as u64;
            let rows = ((bytes / row_bytes) as u32).max(rpw);
            let spv = std::fs::read(format!(r"shaders\{spv_name}"))?;
            let p = gpu.pipe(&spv, 3, 16)?;
            gpu.bind(&p, &[&fbuf, &fx, &fy]);
            let push = RefPush { n_rows: rows, n_blocks: nblk, rows_per_expert: 0 };
            let pb = bytemuck::bytes_of(&push);
            let grid = ((rows + rpw - 1) / rpw, 1, 1);
            gpu.run(|cmd| gpu.dispatch(cmd, &p, pb, grid))?;
            let ns = av(&args, "--series", 300).min(1023);
            gpu.run(|cmd| {
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                for i in 0..ns {
                    gpu.dispatch(cmd, &p, pb, grid);
                    gpu.barrier(cmd);
                    gpu.ts_write(cmd, i + 1);
                }
            })?;
            let ts = gpu.ts_read(ns + 1)?;
            let mut v: Vec<f64> = (0..ns as usize).map(|i| gpu.ts_ms(ts[i + 1].saturating_sub(ts[i]))).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = v[v.len() / 2];
            let used = (rows as u64 * row_bytes) as f64;
            let gb = used / (med * 1e6);
            let bpw = (bpb * 8) as f64 / vpb as f64;
            let bpr = row_bytes as f64;
            println!("{:>8} {:>6.2} {:>10} {:>10.1} {:>9.1} {:>10.2}x",
                label, bpw, row_bytes, gb, gb / bpw,
                (bpr / gb) / (iq2_bpr / iq2));
        }
        println!("  iq2_xxs reference: 2.125 bpw, 816 B/row, 139.3 GB/s -> 65.5 rate/bpw, 5.86 ns/row");
        println!("  column 'vs iq2_xxs' > 1 means slower per row (bytes/rate), at 3072 values/row");
        return Ok(());
    }
    let ic_fits = bytes68 < (96u64 << 20);
    let mut out: Vec<Row> = Vec::new();
    println!(
        "{:<12} {:>6} {:>8} {:>7} {:>7} {:>8} {:>7} {:>9} {:>7} {:>8} {:>8} {:>6}",
        "cell", "fma/B", "hot GB/s", "hot ms", "cold ms", "cold GB/s", "c/h", "row-GB/s", "flush", "diffbits", "max_rel", "flags"
    );
    for (i, c) in cells.iter().enumerate() {
        let rpw = c.rows_per_wg();
        if rpw == 0 {
            continue;
        }
        let wbuf = if c.layout == Layout::L80 { &w80 } else { &w68 };
        let spv = compile_cell(&glslc, &shader, &spv_dir, c, cache, i == 0)?;
        let code = std::fs::read(&spv)?;
        let pipe = gpu.pipe(&code, 5, 16)?;
        gpu.bind(&pipe, &[wbuf, &grid, &signs, &x, &y_r4]);
        let push = R4Push { n_rows: N_ROWS, rows_per_expert: N_ROWS, r_stride: c.rows_q, n_exp };
        let grid4 = ((N_ROWS + rpw - 1) / rpw, n_exp, 1);
        let pushb = bytemuck::bytes_of(&push);
        let ny = n_exp as u64 * c.rows_q as u64 * N_ROWS as u64;

        // correctness: query 0 of every R against the shipped kernel
        gpu.run(|cmd| gpu.dispatch(cmd, &pipe, pushb, grid4))?;
        let got = bytes_to_f32(&gpu.download(&y_r4, ny * 4)?);
        let (mut diffbits, mut max_abs) = (0usize, 0f32);
        for e in 0..n_exp as usize {
            for row in 0..N_ROWS as usize {
                let a = ref_f[e * N_ROWS as usize + row];
                let b = got[e * c.rows_q as usize * N_ROWS as usize + row];
                if a.to_bits() != b.to_bits() {
                    diffbits += 1;
                }
                max_abs = max_abs.max((a - b).abs());
            }
        }
        let max_rel = max_abs / ref_absmax;
        // non-degeneracy: the extra queries must not reproduce query 0
        let mut same_q = 0usize;
        if c.rows_q > 1 {
            for e in 0..n_exp as usize {
                for row in 0..N_ROWS as usize / 64 {
                    let v0 = got[e * c.rows_q as usize * N_ROWS as usize + row];
                    for r in 1..c.rows_q as usize {
                        let vr = got[e * c.rows_q as usize * N_ROWS as usize + r * N_ROWS as usize + row];
                        if (vr - v0).abs() <= 1e-6 * v0.abs().max(1.0) {
                            same_q += 1;
                        }
                    }
                }
            }
        }

        // ---- timing protocol v2 (docs/ffn-r4.md 4.1)
        // The v1 hot loop enqueued 8 dispatches with no barrier between them. On
        // this driver that lets consecutive 180 MB streams overlap, which
        // depresses the "hot" rate by 1.6-2.4x (the 11:41 run: hot 82.7 -> 51.8,
        // ref 189 -> 79). Every dispatch below is separated by a barrier.
        // All three submits run the same iteration count, so the per-submit
        // overhead cancels in (cold_total - flush_total), and the flush time is
        // measured in the same sustained state as the cold loop.
        let m = iters;
        let hot_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    gpu.dispatch(cmd, &pipe, pushb, grid4);
                    gpu.barrier(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let flush_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    flush_once(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let cold_total = {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..m {
                    flush_once(cmd);
                    gpu.dispatch(cmd, &pipe, pushb, grid4);
                    gpu.barrier(cmd);
                }
            })?;
            t.elapsed().as_secs_f64() * 1e3
        };
        let hot_ms = hot_total / m as f64;
        let flush_ms = flush_total / m as f64;
        let cold_sub = ((cold_total - flush_total) / m as f64).max(1e-4);

        // Independent clock: GPU timestamps around the kernel, barrier before the
        // closing timestamp so it cannot be taken before the dispatch drains.
        let mut v = Vec::new();
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &pipe, pushb, grid4);
                gpu.barrier(cmd);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(ms);
            }
        }
        let cold_ts = if v.is_empty() { f64::NAN } else { median(&mut v) };
        // If the kernel is much shorter than the flush, the subtraction is
        // noise-dominated (an 8-expert dispatch is ~0.1 ms against a 0.57 ms
        // flush), so the timestamp becomes the primary cold number there and the
        // source is printed.
        let sub_ok = cold_sub > 0.35 * flush_ms;
        let (cold_ms, cold_src) = if !sub_ok && cold_ts.is_finite() {
            (cold_ts, "TS")
        } else {
            (cold_sub, "SUB")
        };

        let useful = n_blocks_total * 68;
        let req = n_blocks_total * c.layout.block_bytes();
        let flush_bytes = cold_mb << 20;
        let cold = useful as f64 / (cold_ms * 1e6);
        let hot = useful as f64 / (hot_ms * 1e6);
        let row_gbps = cold * c.rows_q as f64;
        let ratio = cold_ms / hot_ms;
        let flush_gbps = flush_bytes as f64 / (flush_ms * 1e6);

        let mut flags = String::new();
        if cold_ms < hot_ms * 0.85 {
            flags.push_str("COLD<HOT ");
        }
        if cold_ts.is_finite() && ((cold_ts / cold_ms) - 1.0).abs() > 0.15 {
            flags.push_str("TS-DISAGREE ");
        }
        if ic_fits && !evicts {
            flags.push_str("NO-EVICT ");
        }
        if flush_gbps < 60.0 {
            flags.push_str("FLUSH-SLOW ");
        }
        if cold_src == "TS" {
            flags.push_str("SRC-TS ");
        }
        if diffbits > 0 && !c.nox {
            flags.push_str("DIFFBITS ");
        }
        if c.nox {
            flags.push_str("NOX ");
        }
        if same_q > 0 {
            flags.push_str("QUERIES-COLLIDE ");
        }
        println!(
            "{:<12} {:>6.2} {:>8.1} {:>7.3} {:>7.3} {:>8.1} {:>7.2} {:>9.1} {:>7.1} {:>8} {:>8.2e} {:>6}",
            c.name(),
            3.7647 * c.rows_q as f64,
            hot,
            hot_ms,
            cold_ms,
            cold,
            ratio,
            row_gbps,
            flush_gbps,
            diffbits,
            max_rel,
            flags
        );
        out.push(Row {
            name: c.name(),
            layout: c.layout.tag(),
            threads: c.threads,
            rows_q: c.rows_q,
            hot_gbps: hot,
            hot_ms,
            cold_ms,
            cold_ts_ms: cold_ts,
            cold_gbps: cold,
            row_gbps,
            ratio,
            flush_gbps,
            diffbits,
            max_abs,
            max_rel,
            same_q,
            nox: c.nox,
            flags,
            bytes_useful: useful,
            bytes_req: req,
        });
    }

    let (stream_after, _) = stream_control("after")?;
    println!(
        "stream drift over the matrix: {:+.1}% (before {stream_before:.1}, after {stream_after:.1} GB/s)",
        (stream_after / stream_before - 1.0) * 100.0
    );

    // ---- summary
    println!();
    println!("== summary");
    if n_exp < 64 {
        println!(
            "  CAUTION: {n_exp} experts is a dispatch-limited arm (weight-path 5.6); the gate is defined at 128"
        );
    }
    // ---- validity: the numbers below are only admissible if these pass
    let n_bad_hot = out.iter().filter(|r| r.flags.contains("COLD<HOT")).count();
    let n_bad_ts = out.iter().filter(|r| r.flags.contains("TS-DISAGREE")).count();
    let n_bad_evict = out.iter().filter(|r| r.flags.contains("NO-EVICT")).count();
    let n_flush_slow = out.iter().filter(|r| r.flags.contains("FLUSH-SLOW")).count();
    let flush_rate = out.first().map(|r| r.flush_gbps).unwrap_or(0.0);
    println!(
        "  validity: {} cells; COLD<HOT {n_bad_hot}; TS-DISAGREE {n_bad_ts}; NO-EVICT {n_bad_evict}; FLUSH-SLOW {n_flush_slow}; flush {:.0} GB/s over {} MiB",
        out.len(),
        flush_rate,
        cold_mb
    );
    if ic_fits {
        // The working set fits the 96 MB IC, so the flush is what makes it cold.
        // If cold is not clearly slower than hot, the flush does not evict.
        let cr: Vec<f64> = out.iter().filter(|r| !r.nox).map(|r| r.ratio).collect();
        if !cr.is_empty() {
            let lo = cr.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = cr.iter().cloned().fold(0.0f64, f64::max);
            println!(
                "  eviction: working set {:.1} MB fits the IC; pure-stream cold/hot {:.2} ({})",
                bytes68 as f64 / 1e6,
                stream_before / stream_hot_before,
                if evicts { "flush EVICTS" } else { "flush DOES NOT EVICT" }
            );
            let _ = (lo, hi);
        }
    } else {
        println!(
            "  eviction: working set {:.1} MB > 96 MB IC, so cold == hot is the expected result; cold/hot must be ~1",
            bytes68 as f64 / 1e6
        );
    }
    let l68: Vec<&Row> = out.iter().filter(|r| r.layout == "68" && !r.nox).collect();
    let l80: Vec<&Row> = out.iter().filter(|r| r.layout == "80" && !r.nox).collect();
    for rq in [1u32, 2, 4] {
        let a = l68.iter().copied().filter(|r| r.rows_q == rq).max_by(|x, y| x.cold_gbps.partial_cmp(&y.cold_gbps).unwrap());
        let b = l80.iter().copied().filter(|r| r.rows_q == rq).max_by(|x, y| x.cold_gbps.partial_cmp(&y.cold_gbps).unwrap());
        if let (Some(a), Some(b)) = (a, b) {
            println!(
                "  R{rq}: L68 {:.1} GB/s  L80 {:.1} GB/s  -> L80 {:+.1}%  (row-GB/s L68 {:.1}, L80 {:.1})",
                a.cold_gbps,
                b.cold_gbps,
                (b.cold_gbps / a.cold_gbps - 1.0) * 100.0,
                a.row_gbps,
                b.row_gbps
            );
        }
    }
    let nox: Vec<&Row> = out.iter().filter(|r| r.nox).collect();
    for r in &nox {
        println!(
            "  NOX {} (x-collapsed control, wrong output): cold {:.1} GB/s, c/h {:.2} -> real R4 is x-{}",
            r.name,
            r.cold_gbps,
            r.ratio,
            if r.cold_gbps > 2.0 * out.iter().filter(|q| !q.nox && q.rows_q == r.rows_q && q.layout == r.layout).map(|q| q.cold_gbps).fold(0.0, f64::max) {
                "BOUND"
            } else {
                "neutral (not the binding term)"
            }
        );
    }
    if l68.is_empty() {
        println!("no 68 B layout cell ran");
    } else {
        let r4: Vec<&Row> = l68.iter().copied().filter(|r| r.rows_q == 4).collect();
        for r in &r4 {
            println!(
                "  R4 {}: cold {:.1} GB/s ({:.1} row-GB/s), hot {:.1}, c/h {:.2}, ts {:.3} ms, flush {:.0} GB/s, diffbits {}",
                r.name, r.cold_gbps, r.row_gbps, r.hot_gbps, r.ratio, r.cold_ts_ms, r.flush_gbps, r.diffbits
            );
        }
        match r4.iter().max_by(|a, b| a.cold_gbps.partial_cmp(&b.cold_gbps).unwrap()) {
            None => println!("  R4 gate: no R4 cell"),
            Some(b) => {
                let ok_rate = b.cold_gbps >= gate;
                let ok_exact = b.max_rel <= 1e-6 && b.diffbits == 0;
                let bad: Vec<&str> = ["COLD<HOT", "TS-DISAGREE", "NO-EVICT", "FLUSH-SLOW"]
                    .into_iter()
                    .filter(|f| b.flags.contains(f))
                    .collect();
                let ok_phys = bad.is_empty();
                println!(
                    "  R4 gate: rate {:.1} >= {:.0} -> {}; R=1 exact {} (max_rel {:.2e}, diffbits {}); valid {}",
                    b.cold_gbps,
                    gate,
                    if ok_rate { "PASS" } else { "FAIL" },
                    if ok_exact { "PASS" } else { "FAIL" },
                    b.max_rel,
                    b.diffbits,
                    if ok_phys { "yes".to_string() } else { format!("NO {:?}", bad) }
                );
                println!(
                    "  VERDICT: {}",
                    if ok_rate && ok_exact && ok_phys { "PASS" } else { "FAIL" }
                );
            }
        }
        if let Some(b) = l68
            .iter()
            .copied()
            .filter(|r| r.rows_q == 1)
            .max_by(|a, b| a.cold_gbps.partial_cmp(&b.cold_gbps).unwrap())
        {
            println!(
                "  best R1 (68 B): cold {:.1} GB/s ({}), diffbits {} max_rel {:.2e}",
                b.cold_gbps, b.name, b.diffbits, b.max_rel
            );
        }
    }
    if let Some(b) = out
        .iter()
        .filter(|r| r.layout == "80" && r.rows_q == 4)
        .max_by(|a, b| a.cold_gbps.partial_cmp(&b.cold_gbps).unwrap())
    {
        println!(
            "  L80 (probe geometry, not the bank) best R4: cold {:.1} GB/s ({})",
            b.cold_gbps, b.name
        );
    }

    if let Some(p) = sval(&args, "--csv") {
        let mut s = String::from(
            "cell,layout,threads,rows_q,hot_gbps,hot_ms,cold_ms,cold_ts_ms,cold_gbps,row_gbps,ratio,flush_gbps,diffbits,max_abs,max_rel,same_q,flags,bytes_useful,bytes_req\n",
        );
        for r in &out {
            s.push_str(&format!(
                "{},{},{},{},{:.1},{:.4},{:.4},{:.4},{:.1},{:.1},{:.3},{:.0},{},{:.4e},{:.3e},{},{},{},{}\n",
                r.name, r.layout, r.threads, r.rows_q, r.hot_gbps, r.hot_ms, r.cold_ms,
                r.cold_ts_ms, r.cold_gbps, r.row_gbps, r.ratio, r.flush_gbps, r.diffbits,
                r.max_abs, r.max_rel, r.same_q, r.flags, r.bytes_useful, r.bytes_req
            ));
        }
        std::fs::write(&p, s).with_context(|| format!("write {p}"))?;
        println!("csv: {p}");
    }
    Ok(())
}

/// 66 -> 68 B: [d:2 pad:2][qs:64], exactly build_bank's repack.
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
