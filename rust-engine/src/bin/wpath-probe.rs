// wpath-probe: is the cold weight path memory-level parallelism?
//
// Reads a weight buffer laid out exactly like the repacked FFN expert bank
// (68 B IQ2_XXS blocks, `build_bank`'s 66->68 repack) and measures the cold
// rate as a matrix of four axes, all compile-time:
//
//   --streams   independent windows in flight per thread   1 / 2 / 4 / 8
//   --bytes     bytes per stream-iteration (window)        32 / 64 / 128
//   --threads   threads per workgroup                      128 / 256 / 512
//   --rows      x-rows served by one loaded window         1 / 2 / 4
//
// plus `--modes block`, which makes the window one real 68 B block read as 5
// uvec4 (80 B requested) instead of `--bytes` contiguous bytes.
//
// Cold protocol is weight-path.md section 5's: a >=160 MB contiguous uvec4 read
// (larger than the 96 MB Infinity Cache) precedes every timed dispatch, and the
// GPU timestamps wrap the timed dispatch only. `--ws-mb` defaults to 192 MB so
// the working set is itself larger than the IC; that is the point of the probe,
// and `--ws-mb 2` is the negative control that shows what an L2-resident "cold"
// number looks like.
//
// Nothing here is a token. The rate is (useful weight bytes) / (kernel time),
// and `row-GB/s` = rate x ROWS is bytes of output rows served per second.
//
//   cd rust-engine
//   cargo build --release --bin wpath-probe --target-dir target-sub-c
//   .\target-sub-c\release\wpath-probe.exe --csv ..\results\raw\wpath\matrix.csv
//
// Requires glslc on PATH (or --glslc). Each cell's SPIR-V is compiled on first
// use into results/raw/wpath/spv/ and reused after that.

use anyhow::{bail, Context, Result};
use ash::vk;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[path = "../gpu.rs"]
mod gpu;
use gpu::Gpu;

const STREAM_SUM: &[u8] = include_bytes!("../../shaders/stream_sum.spv");

const BLOCK_BYTES: u64 = 68; // repacked IQ2_XXS block: [d f16][64 B qs]
const BLOCK_U4: u32 = 5; // 68 B covered by 5 aligned uvec4 = 80 B requested
const X_VECS_PER_ROW: u32 = 1024; // 16 KB of x per row, L1-resident
const MAX_THREADS: u32 = 512;
const MAX_WGS: u32 = 576;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push {
    nt: u32,
    iters: u32,
    n_win: u32,
    row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StreamPush {
    n4: u32,
    _pad: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Stream,
    Block,
}

impl Mode {
    fn tag(self) -> &'static str {
        match self {
            Mode::Stream => "stream",
            Mode::Block => "block",
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    mode: Mode,
    streams: u32,
    bytes: u32, // ignored for Mode::Block
    threads: u32,
    rows: u32,
    dep: bool,
}

impl Cell {
    fn nu(&self) -> u32 {
        match self.mode {
            Mode::Stream => self.bytes / 16,
            Mode::Block => BLOCK_U4,
        }
    }
    fn slots(&self) -> u32 {
        self.streams * self.nu()
    }
    /// Bytes a window contributes to the numerator: useful weight bytes.
    fn window_useful(&self) -> u64 {
        match self.mode {
            Mode::Stream => self.bytes as u64,
            Mode::Block => BLOCK_BYTES,
        }
    }
    fn window_requested(&self) -> u64 {
        self.nu() as u64 * 16
    }
    fn in_flight(&self) -> u64 {
        self.slots() as u64 * 16
    }
    /// madd8 multiply-adds per useful weight byte: 16 per uvec4 per row in the
    /// shader, and block mode spends 80 B of requests to use 68 B.
    fn fma_per_byte(&self) -> f64 {
        self.rows as f64 * 16.0 * self.nu() as f64 / self.window_useful() as f64
    }
    fn name(&self) -> String {
        let b = match self.mode {
            Mode::Stream => format!("B{}", self.bytes),
            Mode::Block => "BLK".to_string(),
        };
        format!(
            "S{}_{}_T{}_R{}{}",
            self.streams,
            b,
            self.threads,
            self.rows,
            if self.dep { "_G" } else { "" }
        )
    }
    fn spv_name(&self) -> String {
        format!(
            "wpath_{}_S{}_X{}_T{}_R{}_G{}",
            self.mode.tag(),
            self.streams,
            self.bytes,
            self.threads,
            self.rows,
            self.dep as u8
        )
    }
}

#[derive(Clone)]
struct Row {
    name: String,
    mode: &'static str,
    streams: u32,
    bytes: u32,
    threads: u32,
    rows: u32,
    in_flight: u64,
    fma_per_byte: f64,
    hot_gbps: f64,
    cold_ms: f64,
    cold_gbps: f64,
    row_gbps: f64,
    read_useful: u64,
    read_req: u64,
    windows: u64,
    nt: u32,
    iters: u64,
    host_timed: u32,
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
    bail!(
        "glslc not found (tried {cands:?}). Pass --glslc <path> or put glslc on PATH; \
         the probe builds every matrix cell's SPIR-V at run time."
    )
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
    let bytes = match cell.mode {
        Mode::Stream => cell.bytes,
        Mode::Block => 64,
    };
    let defs = [
        format!("-DSTREAMS={}", cell.streams),
        format!("-DBYTES={bytes}"),
        format!("-DWG_THREADS={}", cell.threads),
        format!("-DROWS={}", cell.rows),
        format!("-DMODE_BLOCK={}", u8::from(cell.mode == Mode::Block)),
        format!("-DDEP_GATHER={}", u8::from(cell.dep)),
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

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let pos = |k: &str| args.iter().position(|a| a == k);
    let sval = |k: &str| -> Option<String> { pos(k).and_then(|i| args.get(i + 1)).cloned() };
    let av = |k: &str, d: u32| -> u32 { sval(k).and_then(|v| v.parse().ok()).unwrap_or(d) };
    let fv = |k: &str, d: f64| -> f64 { sval(k).and_then(|v| v.parse().ok()).unwrap_or(d) };
    let has = |k: &str| args.iter().any(|a| a.as_str() == k);

    if has("--help") || has("-h") {
        println!(
            "wpath-probe -- cold weight-read matrix for the FFN path (see docs/wpath-mlp.md)\n\
             \n\
             --ws-mb N        working set in MiB (default 192; must exceed the 96 MB IC)\n\
             --cold-mb N      flush size in MiB before every timed dispatch (default 160)\n\
             --rounds N       cold rounds per cell, median reported (default 3)\n\
             --reps N         back-to-back dispatches for the hot column (default 8)\n\
             --streams a,b,c  default 1,2,4,8\n\
             --bytes a,b,c    default 32,64,128\n\
             --threads a,b,c  default 128,256,512\n\
             --rows a,b,c     default 1,2,4\n\
             --modes m,m      stream,block (default both)\n\
             --dep-gather     restore the codebook-gather chain (default off)\n\
             --only SUBSTR    run only cells whose name contains SUBSTR\n\
             --gate GBPS      pass mark for the cold rate (default 170)\n\
             --spv-dir DIR    where per-cell SPIR-V lands (default ..\\results\\raw\\wpath\\spv)\n\
             --shader PATH    default shaders\\wpath_mlp.comp\n\
             --glslc PATH     default: PATH, then $GLSLC, then C:\\msys64\\ucrt64\\bin\\glslc.exe\n\
             --no-cache       recompile every cell\n\
             --compile-only   compile the matrix and exit without touching the GPU\n\
             --list           print the cell list and exit\n\
             --csv PATH       write the raw rows as CSV"
        );
        return Ok(());
    }

    let ws_mb = av("--ws-mb", 192) as u64;
    let cold_mb = av("--cold-mb", 160) as u64;
    let rounds = av("--rounds", 3).max(1);
    let reps = av("--reps", 8).max(1);
    let gate = fv("--gate", 170.0);
    let dep = has("--dep-gather");
    let cache = !has("--no-cache");
    let compile_only = has("--compile-only");

    let streams: Vec<u32> = nums(&sval("--streams").unwrap_or_else(|| "1,2,4,8".into()), "--streams")?;
    let bytes: Vec<u32> = nums(&sval("--bytes").unwrap_or_else(|| "32,64,128".into()), "--bytes")?;
    let threads: Vec<u32> = nums(&sval("--threads").unwrap_or_else(|| "128,256,512".into()), "--threads")?;
    let rows: Vec<u32> = nums(&sval("--rows").unwrap_or_else(|| "1,2,4".into()), "--rows")?;
    let modes: Vec<String> = sval("--modes")
        .unwrap_or_else(|| "stream,block".into())
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let only = sval("--only").unwrap_or_default();
    let spv_dir =
        PathBuf::from(sval("--spv-dir").unwrap_or_else(|| r"..\results\raw\wpath\spv".to_string()));
    let shader =
        PathBuf::from(sval("--shader").unwrap_or_else(|| r"shaders\wpath_mlp.comp".to_string()));
    if !shader.exists() {
        bail!("shader not found: {}", shader.display());
    }

    // ---- the matrix
    let mut cells: Vec<Cell> = Vec::new();
    for m in &modes {
        for &s in &streams {
            for &t in &threads {
                for &r in &rows {
                    match m.as_str() {
                        "stream" => {
                            for &b in &bytes {
                                cells.push(Cell { mode: Mode::Stream, streams: s, bytes: b, threads: t, rows: r, dep });
                            }
                        }
                        "block" => cells.push(Cell {
                            mode: Mode::Block,
                            streams: s,
                            bytes: 0,
                            threads: t,
                            rows: r,
                            dep,
                        }),
                        other => bail!("unknown mode {other}"),
                    }
                }
            }
        }
    }
    cells.retain(|c| only.is_empty() || c.name().contains(only.as_str()));
    if cells.is_empty() {
        bail!("no cells selected");
    }

    println!(
        "wpath-probe: {} cells, ws {ws_mb} MiB, flush {cold_mb} MiB, rounds {rounds}, reps {reps}, gate {gate:.0} GB/s cold",
        cells.len()
    );

    if has("--list") {
        for c in &cells {
            println!(
                "  {:<24} mode {:<6} slots {:2}  in-flight {:4} B  fma/B {:.2}{}",
                c.name(),
                c.mode.tag(),
                c.slots(),
                c.in_flight(),
                c.fma_per_byte(),
                if c.dep { "  DEP_GATHER" } else { "" }
            );
        }
        return Ok(());
    }

    let glslc = find_glslc(sval("--glslc").as_deref())?;

    if compile_only {
        println!("compile-only: glslc = {glslc}");
        let t0 = Instant::now();
        let mut bytes_total = 0u64;
        for (i, c) in cells.iter().enumerate() {
            let p = compile_cell(&glslc, &shader, &spv_dir, c, cache, i == 0)?;
            bytes_total += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        }
        println!(
            "compiled {} cells, {:.1} MB of SPIR-V, {:.1} s -> {}",
            cells.len(),
            bytes_total as f64 / 1e6,
            t0.elapsed().as_secs_f64(),
            spv_dir.display()
        );
        return Ok(());
    }

    // ---- GPU
    let gpu = Gpu::new()?;
    println!("GPU: {}", gpu.name);
    if !gpu.timestamps {
        println!("timestamps unavailable: the cold column falls back to host-subtract");
    }

    let ws_bytes = (ws_mb << 20).max(2 << 20);
    if ws_bytes < (96u64 << 20) {
        println!(
            "WARNING: ws {} MiB <= 96 MB Infinity Cache -- this run cannot be cold. \
             The gate is only meaningful at >= 160 MiB.",
            ws_bytes >> 20
        );
    }
    let n_u4_total = ws_bytes / 16; // uvec4 in the weight buffer

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    // +64 B of slack so a 5-uvec4 block read at the last window stays in bounds.
    let w = gpu.create_buffer(ws_bytes + 64, usage, false)?;
    let flush = gpu.create_buffer(cold_mb << 20, usage, false)?;
    let flush_out = gpu.create_buffer(4096 * 4, usage, false)?;
    let x = gpu.create_buffer(X_VECS_PER_ROW as u64 * 4 * 16, usage, false)?;
    let gr = gpu.create_buffer(1024 * 8, usage, false)?;
    let sgn = gpu.create_buffer(256, usage, false)?;
    let max_nt = (MAX_WGS * MAX_THREADS) as u64;
    let y = gpu.create_buffer(max_nt * 4 * 4, usage, false)?;

    // Deterministic non-constant content: a constant buffer is the one input the
    // memory system can compress, and this probe is about bytes actually moved.
    let mut st = 0x9E37_79B9u32;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        st
    };
    let mut buf = vec![0u32; 4 << 20]; // 16 MiB chunks
    let mut off = 0u64;
    while off < ws_bytes {
        let n = ((ws_bytes - off) as usize / 4).min(buf.len());
        for v in buf[..n].iter_mut() {
            *v = rnd();
        }
        gpu.upload_range(&w, off, bytemuck::cast_slice(&buf[..n]))?;
        off += (n * 4) as u64;
    }
    drop(buf);
    // The flush buffer only has to be resident and read; constant content there
    // cannot inflate a bandwidth claim because its time is excluded by timestamp.
    let fbuf = vec![0xA5A5_5A5Au32; (cold_mb << 20) as usize / 4];
    gpu.upload(&flush, bytemuck::cast_slice(&fbuf))?;
    drop(fbuf);
    let xf: Vec<f32> = (0..(X_VECS_PER_ROW * 4 * 4) as usize)
        .map(|i| ((i as f32) * 0.00037).sin() * 0.5 + 1.0)
        .collect();
    gpu.upload(&x, &gpu::f32_bytes(&xf))?;
    let gv: Vec<u32> = (0..2048).map(|_| rnd()).collect();
    gpu.upload(&gr, bytemuck::cast_slice(&gv))?;
    let sv: Vec<u32> = (0..64).map(|_| rnd()).collect();
    gpu.upload(&sgn, bytemuck::cast_slice(&sv))?;

    let p_flush = gpu.pipe(STREAM_SUM, 2, 8)?;
    gpu.bind(&p_flush, &[&flush, &flush_out]);
    let flush_push = StreamPush { n4: (cold_mb << 20) as u32 / 16, _pad: 0 };
    let flush_grid = (4096u32, 1, 1);
    let flush_once = |cmd: vk::CommandBuffer| {
        gpu.dispatch(cmd, &p_flush, bytemuck::bytes_of(&flush_push), flush_grid);
        gpu.barrier(cmd);
    };

    // ---- calibration: the same contiguous uvec4 stream over the same working
    // set, i.e. the pattern weight-path.md 5.5 records at 140.5-140.7 GB/s.
    let p_ref = gpu.pipe(STREAM_SUM, 2, 8)?;
    let ref_out = gpu.create_buffer(4096 * 4, usage, false)?;
    gpu.bind(&p_ref, &[&w, &ref_out]);
    let ref_push = StreamPush { n4: n_u4_total as u32, _pad: 0 };
    {
        gpu.run(|cmd| {
            flush_once(cmd);
            gpu.dispatch(cmd, &p_ref, bytemuck::bytes_of(&ref_push), flush_grid);
        })?;
        let mut v = Vec::new();
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &p_ref, bytemuck::bytes_of(&ref_push), flush_grid);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(ws_bytes as f64 / (ms * 1e6));
            }
        }
        if v.is_empty() {
            println!("control ref-stream: no timestamps, skipped");
        } else {
            println!(
                "control ref-stream: contiguous uvec4 over the same {ws_mb} MiB: cold {:.1} GB/s \
                 (this box's recorded plateau is 139.5-141.4)",
                median(&mut v)
            );
        }
    }

    // ---- the matrix
    let mut out: Vec<Row> = Vec::new();
    println!();
    println!(
        "{:<26} {:>9} {:>6} {:>9} {:>8} {:>9} {:>10} {:>8}",
        "cell", "inflight", "fma/B", "hot GB/s", "cold ms", "cold GB/s", "row-GB/s", "vs gate"
    );
    for (i, c) in cells.iter().enumerate() {
        let nu = c.nu();
        let n_win = n_u4_total / nu as u64;
        if n_win < 64 {
            println!("{:<26} skipped: working set holds {n_win} windows", c.name());
            continue;
        }
        // Grid: target ~8 iterations per thread, then floor, so the shader never
        // needs a clamp (see KOFF in the shader). The lower bound is small so the
        // --ws-mb 2 control still runs every cell (there it is launch-limited).
        let it_target = 8u64;
        let mut wgs = (n_win / (c.streams as u64 * c.threads as u64 * it_target))
            .clamp(1, MAX_WGS as u64) as u32;
        let mut iters = n_win / (c.streams as u64 * wgs as u64 * c.threads as u64);
        while iters == 0 && wgs > 1 {
            wgs = (wgs * 3 / 4).max(1);
            iters = n_win / (c.streams as u64 * wgs as u64 * c.threads as u64);
        }
        if iters == 0 {
            println!("{:<26} skipped: {n_win} windows < one iteration", c.name());
            continue;
        }
        let nt = wgs * c.threads;
        let used = iters * c.streams as u64 * nt as u64;
        let read_useful = used * c.window_useful();
        let read_req = used * c.window_requested();
        let push = Push { nt, iters: iters as u32, n_win: n_win as u32, row_stride: X_VECS_PER_ROW };
        let grid = (wgs, 1, 1);

        let spv = compile_cell(&glslc, &shader, &spv_dir, c, cache, i == 0)?;
        let code = std::fs::read(&spv).with_context(|| format!("read {}", spv.display()))?;
        let pipe = gpu.pipe(&code, 5, 16)?;
        gpu.bind(&pipe, &[&w, &x, &y, &gr, &sgn]);
        let pushb = bytemuck::bytes_of(&push);

        // warm: pipeline JIT + first touch of the descriptor set
        gpu.run(|cmd| gpu.dispatch(cmd, &pipe, pushb, grid))?;

        // hot: back-to-back with no flush. The working set is >= 192 MB, so this
        // is "same bytes, no flush between", not an IC-resident rate.
        let t = Instant::now();
        gpu.run(|cmd| {
            for _ in 0..reps {
                gpu.dispatch(cmd, &pipe, pushb, grid);
            }
        })?;
        let hot_ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;

        // cold: flush, barrier, timestamped single dispatch
        let mut v = Vec::new();
        let mut host_timed = 0u32;
        for _ in 0..rounds {
            gpu.run(|cmd| {
                flush_once(cmd);
                gpu.ts_reset(cmd);
                gpu.ts_write(cmd, 0);
                gpu.dispatch(cmd, &pipe, pushb, grid);
                gpu.ts_write(cmd, 1);
            })?;
            let ts = gpu.ts_read(2)?;
            let ms = gpu.ts_ms(ts[1].saturating_sub(ts[0]));
            if ms > 0.0 {
                v.push(ms);
            }
        }
        let cold_ms = if !v.is_empty() {
            median(&mut v)
        } else {
            host_timed = 1;
            // host-subtract: (flush + kernel) - (flush)
            let mut a = Vec::new();
            let mut b = Vec::new();
            for _ in 0..rounds {
                let t = Instant::now();
                gpu.run(|cmd| {
                    flush_once(cmd);
                    gpu.dispatch(cmd, &pipe, pushb, grid);
                })?;
                a.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                gpu.run(|cmd| flush_once(cmd))?;
                b.push(t.elapsed().as_secs_f64() * 1e3);
            }
            (median(&mut a) - median(&mut b)).max(0.0)
        };
        if cold_ms <= 0.0 {
            println!("{:<26} skipped: no usable timing", c.name());
            continue;
        }
        let cold = read_useful as f64 / (cold_ms * 1e6);
        let hot = read_useful as f64 / (hot_ms * 1e6);
        let eff = cold * c.rows as f64;
        println!(
            "{:<26} {:>7} B {:>6.2} {:>9.1} {:>8.3} {:>9.1} {:>10.1} {:>+7.1}%",
            c.name(),
            c.in_flight(),
            c.fma_per_byte(),
            hot,
            cold_ms,
            cold,
            eff,
            (cold / gate - 1.0) * 100.0
        );
        out.push(Row {
            name: c.name(),
            mode: c.mode.tag(),
            streams: c.streams,
            bytes: c.bytes,
            threads: c.threads,
            rows: c.rows,
            in_flight: c.in_flight(),
            fma_per_byte: c.fma_per_byte(),
            hot_gbps: hot,
            cold_ms,
            cold_gbps: cold,
            row_gbps: eff,
            read_useful,
            read_req,
            windows: used,
            nt,
            iters,
            host_timed,
        });
    }

    if out.is_empty() {
        bail!("no cell completed");
    }

    // ---- summary
    let n_pass = out.iter().filter(|r| r.cold_gbps >= gate).count();
    let mut best = 0usize;
    let mut best_eff = 0usize;
    let mut worst = 0usize;
    for (i, r) in out.iter().enumerate() {
        if r.cold_gbps > out[best].cold_gbps {
            best = i;
        }
        if r.row_gbps > out[best_eff].row_gbps {
            best_eff = i;
        }
        if r.cold_gbps < out[worst].cold_gbps {
            worst = i;
        }
    }
    println!();
    println!("== summary");
    println!(
        "best cold rate   : {:<26} {:7.1} GB/s  ({:+.1}% vs gate)",
        out[best].name,
        out[best].cold_gbps,
        (out[best].cold_gbps / gate - 1.0) * 100.0
    );
    println!(
        "best row service : {:<26} {:7.1} row-GB/s at R{}  (cold {:.1} GB/s)",
        out[best_eff].name, out[best_eff].row_gbps, out[best_eff].rows, out[best_eff].cold_gbps
    );
    println!("worst            : {:<26} {:7.1} GB/s", out[worst].name, out[worst].cold_gbps);
    println!("cells >= gate    : {n_pass} / {}", out.len());
    let mut rs: Vec<u32> = out.iter().map(|r| r.rows).collect();
    rs.sort_unstable();
    rs.dedup();
    for r in rs {
        if let Some(b) = out
            .iter()
            .filter(|x| x.rows == r)
            .max_by(|a, b| a.cold_gbps.partial_cmp(&b.cold_gbps).unwrap())
        {
            println!("  R{r}: best {:7.1} GB/s cold -> {:7.1} row-GB/s  ({})", b.cold_gbps, b.row_gbps, b.name);
        }
    }
    if n_pass == 0 {
        println!(
            "VERDICT: gate FAILED on every cell. The cold rate did not respond to in-flight bytes\n\
             (max {} B/thread), request span, workgroup shape or rows-per-window. MLP is not the\n\
             explanation for this plateau at these shapes; the escape is bytes per output row\n\
             (the row-GB/s column), not rate.",
            out[best].in_flight
        );
    } else {
        println!("VERDICT: gate PASSED on {n_pass} cell(s); see the table for which axis moved it.");
    }

    if let Some(p) = sval("--csv") {
        let mut s = String::from(
            "cell,mode,streams,bytes,threads,rows,in_flight_B,fma_per_byte,hot_gbps,cold_ms,cold_gbps,row_gbps,read_useful_B,read_req_B,windows,nt,iters,host_timed\n",
        );
        for r in &out {
            s.push_str(&format!(
                "{},{},{},{},{},{},{},{:.3},{:.1},{:.4},{:.1},{:.1},{},{},{},{},{},{}\n",
                r.name, r.mode, r.streams, r.bytes, r.threads, r.rows, r.in_flight,
                r.fma_per_byte, r.hot_gbps, r.cold_ms, r.cold_gbps, r.row_gbps,
                r.read_useful, r.read_req, r.windows, r.nt, r.iters, r.host_timed
            ));
        }
        std::fs::write(&p, s).with_context(|| format!("write {p}"))?;
        println!("csv: {p}");
    }
    Ok(())
}
