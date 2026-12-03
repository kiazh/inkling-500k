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
    cold_ms: f64,
    cold_gbps: f64,
    row_gbps: f64,
    host_cold_gbps: f64,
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
             --rounds N        cold rounds, median (default 3)\n\
             --reps N          hot dispatches (default 8)\n\
             --gate GBPS       R4 gate on the 68 B layout (default 200)\n\
             --spv-dir DIR     default ..\\results\\raw\\ffn-r4\\spv\n\
             --csv PATH        write the raw rows\n\
             --nox             add two x-collapsed timing controls (wrong output)\n\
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
    let reps = av(&args, "--reps", 8).max(1);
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
    {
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

    let p_flush = gpu.pipe(STREAM_SUM, 2, 8)?;
    gpu.bind(&p_flush, &[&flush, &flush_out]);
    let flush_push = StreamPush { n4: (cold_mb << 20) as u32 / 16, _pad: 0 };
    let fgrid = (4096u32, 1, 1);
    let flush_once = |cmd: vk::CommandBuffer| {
        gpu.dispatch(cmd, &p_flush, bytemuck::bytes_of(&flush_push), fgrid);
        gpu.barrier(cmd);
    };

    // ---- session calibration: a contiguous uvec4 stream over the same bytes
    {
        let p = gpu.pipe(STREAM_SUM, 2, 8)?;
        let out = gpu.create_buffer(4096 * 4, usage, false)?;
        gpu.bind(&p, &[&w68, &out]);
        let n4 = (gu68.len() / 16) as u32;
        let push = StreamPush { n4, _pad: 0 };
        gpu.run(|cmd| flush_once(cmd))?;
        let mut v = Vec::new();
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &p, bytemuck::bytes_of(&push), fgrid);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(gu68.len() as f64 / (ms * 1e6));
            }
        }
        if v.is_empty() {
            println!("control stream over gu68: no timestamps");
        } else {
            println!(
                "control stream over gu68 ({:.1} MB, contiguous uvec4): cold {:.1} GB/s",
                gu68.len() as f64 / 1e6,
                median(&mut v)
            );
        }
    }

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

        let t = Instant::now();
        gpu.run(|cmd| {
            for _ in 0..reps {
                gpu.dispatch(cmd, &p_ref, bytemuck::bytes_of(&ref_push), ref_grid);
            }
        })?;
        let hot = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let mut v = Vec::new();
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &p_ref, bytemuck::bytes_of(&ref_push), ref_grid);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(ms);
            }
        }
        let cold = if v.is_empty() { 0.0 } else { median(&mut v) };
        let cg = if cold > 0.0 { bytes68 as f64 / (cold * 1e6) } else { 0.0 };
        println!(
            "ref (shipped shape28): hot {:.1} GB/s ({:.3} ms)  cold {:.1} GB/s ({:.3} ms)",
            bytes68 as f64 / (hot * 1e6),
            hot,
            cg,
            cold
        );
        println!();
    }
    let ref_f = bytes_to_f32(&gpu.download(&y_ref, n_exp as u64 * N_ROWS as u64 * 4)?);
    let ref_absmax = ref_f.iter().fold(0f32, |a, b| a.max(b.abs())).max(1e-30);

    // ---- the matrix
    let mut out: Vec<Row> = Vec::new();
    println!(
        "{:<12} {:>6} {:>9} {:>8} {:>9} {:>10} {:>9} {:>8} {:>9} {:>6}",
        "cell", "fma/B", "hot GB/s", "cold ms", "cold GB/s", "row-GB/s", "host GB/s", "diffbits", "max_rel", "flags"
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

        let t = Instant::now();
        gpu.run(|cmd| {
            for _ in 0..reps {
                gpu.dispatch(cmd, &pipe, pushb, grid4);
            }
        })?;
        let hot_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;

        let mut v = Vec::new();
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &pipe, pushb, grid4);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(ms);
            }
        }
        let cold_ms = if v.is_empty() { hot_ms } else { median(&mut v) };

        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..rounds {
            let t = Instant::now();
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.dispatch(cmd, &pipe, pushb, grid4);
            })?;
            a.push(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            gpu.run(|cmd| flush_once(cmd))?;
            b.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let host_ms = (median(&mut a) - median(&mut b)).max(0.0);

        let useful = n_blocks_total * 68;
        let req = n_blocks_total * c.layout.block_bytes();
        let cold = useful as f64 / (cold_ms * 1e6);
        let hot = useful as f64 / (hot_ms * 1e6);
        let host = if host_ms > 0.0 { useful as f64 / (host_ms * 1e6) } else { 0.0 };
        let row_gbps = cold * c.rows_q as f64;

        let mut flags = String::new();
        if cold_ms < hot_ms * 0.95 {
            flags.push_str("COLD<HOT ");
        }
        if host > 0.0 && (cold / host - 1.0).abs() > 0.15 {
            flags.push_str("CLOCK-DISAGREE ");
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
            "{:<12} {:>6.2} {:>9.1} {:>8.3} {:>9.1} {:>10.1} {:>9.1} {:>8} {:>9.2e} {:>6}",
            c.name(),
            3.7647 * c.rows_q as f64,
            hot,
            cold_ms,
            cold,
            row_gbps,
            host,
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
            cold_ms,
            cold_gbps: cold,
            row_gbps,
            host_cold_gbps: host,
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

    // ---- summary
    println!();
    println!("== summary");
    if n_exp < 64 {
        println!(
            "  CAUTION: {n_exp} experts is a dispatch-limited arm (weight-path 5.6); the gate is defined at 128"
        );
    }
    let l68: Vec<&Row> = out.iter().filter(|r| r.layout == "68" && !r.nox).collect();
    if l68.is_empty() {
        println!("no 68 B layout cell ran");
    } else {
        let r4: Vec<&Row> = l68.iter().copied().filter(|r| r.rows_q == 4).collect();
        for r in &r4 {
            println!(
                "  R4 {}: cold {:.1} GB/s ({:.1} row-GB/s), hot {:.1}, host {:.1}, diffbits {}",
                r.name, r.cold_gbps, r.row_gbps, r.hot_gbps, r.host_cold_gbps, r.diffbits
            );
        }
        match r4.iter().max_by(|a, b| a.cold_gbps.partial_cmp(&b.cold_gbps).unwrap()) {
            None => println!("  R4 gate: no R4 cell"),
            Some(b) => {
                let ok_rate = b.cold_gbps >= gate;
                let ok_exact = b.max_rel <= 1e-6 && b.diffbits == 0;
                let ok_phys = !b.flags.contains("COLD<HOT");
                println!(
                    "  R4 gate: rate {:.1} >= {:.0} -> {}; R=1 exact {} (max_rel {:.2e}, diffbits {}); physically admissible {}",
                    b.cold_gbps,
                    gate,
                    if ok_rate { "PASS" } else { "FAIL" },
                    if ok_exact { "PASS" } else { "FAIL" },
                    b.max_rel,
                    b.diffbits,
                    if ok_phys { "yes" } else { "NO -- cold < hot" }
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
            "cell,layout,threads,rows_q,hot_gbps,cold_ms,cold_gbps,row_gbps,host_cold_gbps,diffbits,max_abs,max_rel,same_q,flags,bytes_useful,bytes_req\n",
        );
        for r in &out {
            s.push_str(&format!(
                "{},{},{},{},{:.1},{:.4},{:.1},{:.1},{:.1},{},{:.4e},{:.3e},{},{},{},{}\n",
                r.name, r.layout, r.threads, r.rows_q, r.hot_gbps, r.cold_ms, r.cold_gbps,
                r.row_gbps, r.host_cold_gbps, r.diffbits, r.max_abs, r.max_rel, r.same_q,
                r.flags, r.bytes_useful, r.bytes_req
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
