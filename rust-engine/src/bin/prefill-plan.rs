// prefill-plan: CPU-only byte budget and expert-streaming schedule for the
// 16K-token chunked prefill engine at 500K context.
//
// This tool does not touch Vulkan and does not run a GPU job. It reads the real
// GGUF tensor table, applies the engine's repack layouts, and prints:
//   - raw vs engine-packed weight bytes per physical layer;
//   - the 4.4 GB resident-weight / stream-ring / checkpoint-ring allocation;
//   - 4 shared global KV slots + 40 SWA slots (48 visits) at 500K;
//   - chunk states, tile scratch, conv history, checkpoint buffers, workspace;
//   - which expert bytes are resident and which stream per layer, with PCIe
//     time at the measured 12.7 GB/s pinned-upload rate and overlap margin;
//   - the measured ncmoe/ub memory ceiling and the exact 500K shortfall.
//
// Build (std only; a Cargo entry is optional):
//   rustc --edition 2021 -O rust-engine/src/bin/prefill-plan.rs -o prefill-plan.exe
// Run:
//   .\prefill-plan.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
//
// The numbers are arithmetic from the GGUF and the engine layouts. They are not
// an end-to-end 500K measurement and imply no 40/50 tok/s claim.

use std::env;
use std::process::ExitCode;

#[path = "../gguf.rs"]
mod gguf;

use gguf::Gguf;

const MIB: f64 = 1_048_576.0;
const GIB: f64 = 1_073_741_824.0;
const GB: f64 = 1_000_000_000.0;
const MIB_U64: u64 = 1_048_576;

const DEFAULT_GGUF: &str = "../models/Inkling-2-Mini-UD-IQ2_XXS.gguf";
const DEFAULT_ARENA_MIB: u64 = 4_400;
const DEFAULT_CHUNK: u64 = 16_384;
const DEFAULT_CTX: u64 = 500_010;
const DEFAULT_PCIE_GBPS: f64 = 12.7;
const DEFAULT_TFLOPS: f64 = 4.5;
const DEFAULT_ENGINE_MIB: u64 = 9_431; // 9.21 GiB device-local heap budget
const DEFAULT_CARD_MIB: u64 = 10_224;

const NH: u64 = 24;
const NKV: u64 = 8;
const NQ_ROWS: u64 = 3_072;
const NKV_ROWS: u64 = 1_024;
const NREL_ROWS: u64 = 384;
const N_EMBD: u64 = 2_304;
const N_EXPERT: u64 = 128;
const TOP_K: u64 = 8;
const N_FF: u64 = 1_152;

// 80 B per key per KV head: 4 blocks x 20 B (q4_0 with the engine's 2 B pad).
const KV_BYTES_PER_KEY: u64 = NKV * 80 * 2;
// K + V + attn post + FFN post: 3 rows each.
const CONV_BYTES_PER_SLOT: u64 = 3 * (NKV_ROWS + NKV_ROWS + N_EMBD + N_EMBD) * 4;

#[derive(Default, Clone, Copy)]
struct LayerBytes {
    attn: u64,
    exps: u64,
    ffn_dense: u64,
    loop_ctrl: u64,
    total: u64,
}

#[derive(Clone, Copy)]
struct Alloc {
    tag: &'static str,
    ncmoe: u32,
    ub: &'static str,
    kv_mib: f64,
    compute_mib: f64,
    dedicated_mib: f64,
    shared_mib: f64,
    splits: u32,
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / GB
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB
}

fn align_up(x: u64, a: u64) -> u64 {
    (x + a - 1) / a * a
}

fn packed_layout(ggml_type: u32) -> Option<(u64, u64)> {
    // (elements per block, bytes per block) for the layout the engine uploads.
    // Q8_0/Q6_K/IQ1_S/IQ2*/Q2_0 add the engine's alignment pad; BF16 sink and
    // conv projections are expanded to F32 on the device.
    Some(match ggml_type {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        7 => (1, 1),      // bool (not present in weights)
        8 => (32, 36),    // Q8_0: 34 -> 36
        12 => (256, 144), // Q4_K: raw
        13 => (256, 176), // Q5_K: raw
        14 => (256, 212), // Q6_K: 210 -> 212
        16 => (256, 68),  // IQ2_XXS: 66 -> 68
        17 => (256, 76),  // IQ2_XS: 74 -> 76
        18 => (256, 100), // IQ3_XXS: 98 -> 100
        19 => (256, 52),  // IQ1_S: 50 -> 52
        22 => (256, 84),  // IQ2_S: 82 -> 84
        23 => (256, 136), // IQ4_XS: raw (output head / embedding)
        30 => (1, 4),     // BF16 -> F32 on device
        40 => (64, 36),   // NVFP4: raw
        42 => (64, 20),   // Q2_0: 18 -> 20
        _ => return None,
    })
}

fn packed_bytes(t: &gguf::TensorInfo) -> Result<u64, String> {
    let n = t.n_elements();
    let (eb, pb) = packed_layout(t.ggml_type)
        .ok_or_else(|| format!("unknown ggml type {} for {}", t.ggml_type, t.name))?;
    if n % eb != 0 {
        return Err(format!("{}: {n} elements not a multiple of {eb}", t.name));
    }
    Ok(n / eb * pb)
}

fn layer_of(name: &str) -> Option<usize> {
    if !name.starts_with("blk.") {
        return None;
    }
    name.split('.').nth(1)?.parse().ok()
}

fn category(rest: &str) -> usize {
    // 0 attn, 1 exps, 2 ffn_dense, 3 loop_ctrl
    if rest.contains("exps") {
        1
    } else if rest.starts_with("ffn_") || rest.starts_with("exp_probs") {
        2
    } else if rest.starts_with("loop_") {
        3
    } else {
        0
    }
}

fn next_arg(args: &[String], i: &mut usize, name: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("{name} needs a value"))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("prefill-plan: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut path = DEFAULT_GGUF.to_string();
    let mut arena_mib = DEFAULT_ARENA_MIB;
    let mut chunk = DEFAULT_CHUNK;
    let mut ctx = DEFAULT_CTX;
    let mut pcie_gbps = DEFAULT_PCIE_GBPS;
    let mut tflops = DEFAULT_TFLOPS;
    let mut engine_mib = DEFAULT_ENGINE_MIB;
    let mut card_mib = DEFAULT_CARD_MIB;

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arena-mib" => arena_mib = next_arg(&args, &mut i, "--arena-mib")?.parse().map_err(|_| "bad --arena-mib")?,
            "--chunk" => chunk = next_arg(&args, &mut i, "--chunk")?.parse().map_err(|_| "bad --chunk")?,
            "--ctx" => ctx = next_arg(&args, &mut i, "--ctx")?.parse().map_err(|_| "bad --ctx")?,
            "--pcie-gbps" => pcie_gbps = next_arg(&args, &mut i, "--pcie-gbps")?.parse().map_err(|_| "bad --pcie-gbps")?,
            "--tflops" => tflops = next_arg(&args, &mut i, "--tflops")?.parse().map_err(|_| "bad --tflops")?,
            "--engine-mib" => engine_mib = next_arg(&args, &mut i, "--engine-mib")?.parse().map_err(|_| "bad --engine-mib")?,
            "--card-mib" => card_mib = next_arg(&args, &mut i, "--card-mib")?.parse().map_err(|_| "bad --card-mib")?,
            "--help" | "-h" => {
                println!("usage: prefill-plan [gguf] [--arena-mib N] [--chunk N] [--ctx N]");
                println!("                    [--pcie-gbps F] [--tflops F] [--engine-mib N] [--card-mib N]");
                return Ok(());
            }
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => path = s.to_string(),
        }
        i += 1;
    }

    let g = Gguf::open(&path).map_err(|e| format!("open {path}: {e}"))?;

    let n_layer = g.meta_u32("inkling2_loop.block_count").unwrap_or(24) as usize;
    let n_embd = g.meta_u32("inkling2_loop.embedding_length").unwrap_or(N_EMBD as u32) as u64;
    let n_head = g.meta_u32("inkling2_loop.attention.head_count").unwrap_or(NH as u32) as u64;
    let n_kv = g.meta_u32("inkling2_loop.attention.head_count_kv").unwrap_or(NKV as u32) as u64;
    let n_expert = g.meta_u32("inkling2_loop.expert_count").unwrap_or(N_EXPERT as u32) as u64;
    let top_k = g.meta_u32("inkling2_loop.expert_used_count").unwrap_or(TOP_K as u32) as u64;
    if n_layer != 24 || n_embd != 2304 || n_head != 24 || n_kv != 8 || n_expert != 128 || top_k != 8 {
        return Err(format!(
            "unexpected model shape: layers={n_layer} embd={n_embd} heads={n_head} kv={n_kv} experts={n_expert} top={top_k}"
        ));
    }

    let mut layers = vec![LayerBytes::default(); n_layer];
    let mut global_raw: u64 = 0;
    let mut global_packed: u64 = 0;
    let mut head_packed: u64 = 0;
    let mut embd_packed: u64 = 0;
    let mut total_raw: u64 = 0;
    let mut total_packed: u64 = 0;

    for t in &g.tensors {
        let raw = g.tensor_bytes(t).map_err(|e| format!("{}: {e}", t.name))?;
        let packed = packed_bytes(t)?;
        total_raw += raw;
        total_packed += packed;
        if let Some(il) = layer_of(&t.name) {
            if il >= n_layer {
                return Err(format!("layer index out of range: {}", t.name));
            }
            let rest = t.name.splitn(3, '.').nth(2).unwrap_or("");
            match category(rest) {
                0 => layers[il].attn += packed,
                1 => layers[il].exps += packed,
                2 => layers[il].ffn_dense += packed,
                3 => layers[il].loop_ctrl += packed,
                _ => unreachable!(),
            }
            layers[il].total += packed;
        } else {
            global_raw += raw;
            global_packed += packed;
            if t.name == "output.weight" {
                head_packed = packed;
            } else if t.name == "token_embd.weight" {
                embd_packed = packed;
            }
        }
    }

    let dense: u64 = layers.iter().map(|l| l.attn + l.ffn_dense + l.loop_ctrl).sum();
    let dense_attn: u64 = layers.iter().map(|l| l.attn).sum();
    let dense_ffn: u64 = layers.iter().map(|l| l.ffn_dense).sum();
    let dense_loop: u64 = layers.iter().map(|l| l.loop_ctrl).sum();
    let core_all: u64 = (6..18).map(|i| layers[i].exps).sum();
    let pre_exps: u64 = (0..6).map(|i| layers[i].exps).sum();
    let post_exps: u64 = (18..24).map(|i| layers[i].exps).sum();

    // Pin every dense tensor and core experts 7..17. Layer 6 is the smallest
    // core expert set (232.9 MiB); stream it three times per chunk.
    let streamed_core: usize = 6;
    let resident_core = core_all - layers[streamed_core].exps;
    let resident_weights = dense + resident_core;

    // 2-deep ring of 8-expert groups, sized by the largest streamed expert.
    let pinned_core = |i: usize| (6..18).contains(&i) && i != streamed_core;
    let max_expert = (0..n_layer)
        .filter(|&i| !pinned_core(i))
        .map(|i| align_up(layers[i].exps / n_expert, 256))
        .max()
        .unwrap_or(0);
    let stream_ring = 2 * 8 * max_expert;

    let ckpt_ring = 64 * MIB_U64;
    let head_tile = 32 * MIB_U64;
    let arena_pad = 8 * MIB_U64;
    let arena_cap = arena_mib * MIB_U64;
    let arena_used = resident_weights + stream_ring + ckpt_ring + head_tile + arena_pad;
    if arena_used > arena_cap {
        return Err(format!(
            "arena over cap: used {:.1} MiB > cap {} MiB",
            mib(arena_used),
            arena_mib
        ));
    }

    // Streamed expert bytes per chunk: prelude once, postlude once, layer 6 x3.
    let stream_chunk = pre_exps + post_exps + 3 * layers[streamed_core].exps;

    // 48 visits = 8 global + 40 SWA. Sharing collapses the 8 global visits to
    // 4 KV slots, so the cache holds 44 slots: 4 global + 40 SWA. Conv/post
    // history is budgeted for all 48 visits.
    let global_slots = 4u64;
    let swa_slots = 40u64;
    let kv_slots = global_slots + swa_slots;
    let visit_slots = 48u64;
    if kv_slots != 44 || visit_slots != 48 {
        return Err("visit/slot count is not 48 visits / 44 KV slots".into());
    }
    let global_kv = global_slots * ctx * KV_BYTES_PER_KEY;
    let swa_kv = swa_slots * 1_024 * KV_BYTES_PER_KEY;
    let kv_total = global_kv + swa_kv;
    let conv_total = visit_slots * CONV_BYTES_PER_SLOT;

    // Activations: five full-chunk F32 states (x0, prev, y5, y11, y17) plus a
    // 256-token tile scratch. The tile itemisation is printed separately.
    let state_buf = chunk * n_embd * 4;
    let chunk_states = 5 * state_buf;
    let tile_m = 256u64;
    let n = tile_m * n_embd * 4;
    let q = tile_m * NQ_ROWS * 4;
    let kvbuf = tile_m * NKV_ROWS * 4;
    let r = tile_m * NREL_ROWS * 4;
    let tile_norms = 4 * n;
    let tile_dmix = 3 * n;
    let tile_q = 5 * q;
    let tile_kv = 4 * kvbuf;
    let tile_r = 2 * r;
    let tile_opost = 2 * n;
    let tile_ffn = 8 * n + n / 2;
    let tile_small = tile_m * 24 * 4 + 2 * tile_m * 32 * 4;
    let tile_buffers = tile_norms + tile_dmix + tile_q + tile_kv + tile_r + tile_opost + tile_ffn + tile_small;
    let tile_scratch = align_up(tile_buffers + 4 * MIB_U64, MIB_U64);
    let window_staging = 8 * MIB_U64;
    let cmd_workspace = 4 * MIB_U64;

    let device_total = arena_cap + kv_total + conv_total + chunk_states + tile_scratch + window_staging + cmd_workspace;
    let engine_bytes = engine_mib * MIB_U64;
    let card_bytes = card_mib * MIB_U64;
    if device_total > engine_bytes {
        return Err(format!(
            "device over engine budget: {:.1} MiB > {} MiB",
            mib(device_total),
            engine_mib
        ));
    }

    // Checkpoint: per-chunk append of 4 global slots + all 40 SWA rolling slots.
    let global_slot_payload = ctx * KV_BYTES_PER_KEY + CONV_BYTES_PER_SLOT;
    let swa_slot_payload = 1_024 * KV_BYTES_PER_KEY + CONV_BYTES_PER_SLOT;
    let ckpt_host = global_slots * global_slot_payload + swa_slots * swa_slot_payload;
    let ckpt_chunk = global_slots * (chunk * KV_BYTES_PER_KEY + CONV_BYTES_PER_SLOT)
        + swa_slots * swa_slot_payload;
    let ckpt_write_lo_s = ckpt_chunk as f64 / 0.13e9;
    let ckpt_write_hi_s = ckpt_chunk as f64 / 0.70e9;
    let ckpt_reload_s = ckpt_host as f64 / 0.25e9;

    // Expert and dense GEMM arithmetic at the measured prefill-GEMM rates.
    let expert_flops_per_token = (TOP_K * (N_EMBD * N_EMBD + N_FF * N_EMBD) * 2) as f64;
    let dense_macs_per_token = 27_131_904f64; // from docs/prefill-gemm.md
    let expert_ms_visit = chunk as f64 * expert_flops_per_token / (tflops * 1e12) * 1e3;
    let dense_ms_visit = chunk as f64 * dense_macs_per_token * 2.0 / (tflops * 1e12) * 1e3;
    let n_chunks = (ctx + chunk - 1) / chunk;

    // ---------------------------------------------------------------- report
    println!("Inkling 2 Mini chunked-prefill arena plan (CPU-only; no GPU job)");
    println!("model: {path}");
    println!(
        "shape: layers={n_layer} embd={n_embd} heads={n_head}/{n_kv} experts={n_expert} top={top_k} ffn={N_FF}"
    );
    println!(
        "budget: chunk={chunk} ctx={ctx} arena={arena_mib} MiB pcie={pcie_gbps:.1} GB/s tflops={tflops:.1} engine={engine_mib} MiB card={card_mib} MiB"
    );
    println!(
        "gguf tensors: {} raw {:.3} MiB ({:.3} GiB) packed {:.3} MiB ({:.3} GiB); globals raw {:.3} MiB / packed {:.3} MiB",
        g.tensors.len(),
        mib(total_raw),
        gib(total_raw),
        mib(total_packed),
        gib(total_packed),
        mib(global_raw),
        mib(global_packed)
    );
    println!();

    println!("== 1. weight bytes per physical layer (engine-packed) ==");
    println!(
        "{:>3} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "blk", "visits", "attn", "ffn", "loop", "experts", "total"
    );
    for il in 0..n_layer {
        let visits = if (6..18).contains(&il) { 3 } else { 1 };
        let l = layers[il];
        println!(
            "{:>3} {:>7} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3}",
            il,
            visits,
            mib(l.attn),
            mib(l.ffn_dense),
            mib(l.loop_ctrl),
            mib(l.exps),
            mib(l.total)
        );
    }
    println!(
        "sums: dense {:.3} MiB (attn {:.3} + ffn {:.3} + loop {:.3}); experts {:.3} MiB; head {:.3} MiB; embd {:.3} MiB",
        mib(dense),
        mib(dense_attn),
        mib(dense_ffn),
        mib(dense_loop),
        mib(layers.iter().map(|l| l.exps).sum::<u64>()),
        mib(head_packed),
        mib(embd_packed)
    );
    let raw_dense: u64 = g
        .tensors
        .iter()
        .filter(|t| layer_of(&t.name).is_some())
        .filter(|t| {
            let rest = t.name.splitn(3, '.').nth(2).unwrap_or("");
            category(rest) != 1
        })
        .map(|t| g.tensor_bytes(t).unwrap_or(0))
        .sum();
    let raw_core: u64 = g
        .tensors
        .iter()
        .filter(|t| {
            layer_of(&t.name)
                .map(|il| (6..18).contains(&il))
                .unwrap_or(false)
                && t.name.contains("exps")
        })
        .map(|t| g.tensor_bytes(t).unwrap_or(0))
        .sum();
    let raw_exps: u64 = g
        .tensors
        .iter()
        .filter(|t| t.name.contains("exps"))
        .map(|t| g.tensor_bytes(t).unwrap_or(0))
        .sum();
    println!(
        "repack overhead: dense {:+.2}% ({} -> {} B); core experts {:+.2}% ({} -> {} B); all experts {:+.2}% ({} -> {} B)",
        100.0 * (dense as f64 / raw_dense as f64 - 1.0),
        raw_dense,
        dense,
        100.0 * (core_all as f64 / raw_core as f64 - 1.0),
        raw_core,
        core_all,
        100.0 * (layers.iter().map(|l| l.exps).sum::<u64>() as f64 / raw_exps as f64 - 1.0),
        raw_exps,
        layers.iter().map(|l| l.exps).sum::<u64>()
    );
    println!();

    println!("== 2. 4.4 GB (4,400 MiB) prefill arena ==");
    println!("{:<34} {:>14} {:>10} {:>7}", "item", "bytes", "MiB", "% cap");
    let row = |name: &str, b: u64| {
        println!(
            "{:<34} {:>14} {:>10.3} {:>6.2}%",
            name,
            b,
            mib(b),
            100.0 * b as f64 / arena_cap as f64
        );
    };
    row("dense attention (24 layers)", dense_attn);
    row("dense FFN/router (24 layers)", dense_ffn);
    row("loop control (12 core layers)", dense_loop);
    row("core experts 7-17 (pin)", resident_core);
    println!(
        "{:<34} {:>14} {:>10.3} {:>6.2}%",
        "resident weights subtotal",
        resident_weights,
        mib(resident_weights),
        100.0 * resident_weights as f64 / arena_cap as f64
    );
    row("stream ring 2 x 8 experts", stream_ring);
    row("checkpoint ring", ckpt_ring);
    row("head tile ring (one 29.3 MiB tile)", head_tile);
    row("alignment / reserve", arena_pad);
    println!(
        "{:<34} {:>14} {:>10.3} {:>6.2}%",
        "arena used",
        arena_used,
        mib(arena_used),
        100.0 * arena_used as f64 / arena_cap as f64
    );
    println!(
        "{:<34} {:>14} {:>10.3} {:>6.2}%",
        "arena cap",
        arena_cap,
        mib(arena_cap),
        100.0
    );
    println!(
        "{:<34} {:>14} {:>10.3}",
        "arena slack",
        arena_cap - arena_used,
        mib(arena_cap - arena_used)
    );
    println!(
        "resident weights are {:.3} GB decimal / {:.3} GiB; max streamed expert {:.3} MiB; max 8-expert group {:.3} MiB",
        gb(resident_weights),
        gib(resident_weights),
        mib(max_expert),
        mib(max_expert * 8)
    );
    println!();

    println!("== 3. KV at 500K: 48 visits -> 44 cache slots (4 shared global + 40 SWA) ==");
    println!("{:<30} {:>8} {:>14} {:>10}", "slot group", "slots", "bytes", "MiB");
    println!("{:<30} {:>8} {:>14} {:>10.3}", "global shared @ ctx", global_slots, global_kv, mib(global_kv));
    println!("{:<30} {:>8} {:>14} {:>10.3}", "SWA @ 1024 keys", swa_slots, swa_kv, mib(swa_kv));
    println!("{:<30} {:>8} {:>14} {:>10.3}", "KV subtotal", kv_slots, kv_total, mib(kv_total));
    println!("{:<30} {:>8} {:>14} {:>10.3}", "conv state (4 tensors x 3 rows)", visit_slots, conv_total, mib(conv_total));
    println!("{:<30} {:>8} {:>14} {:>10.3}", "KV + conv", visit_slots, kv_total + conv_total, mib(kv_total + conv_total));
    println!(
        "per key: {KV_BYTES_PER_KEY} B (K+V); per global slot {:.3} MiB; per SWA slot {:.3} MiB; per conv slot {} B",
        mib(ctx * KV_BYTES_PER_KEY),
        mib(1_024 * KV_BYTES_PER_KEY),
        CONV_BYTES_PER_SLOT
    );
    println!(
        "without sharing (8 global slots) KV would be {:.3} MiB; sharing saves {:.3} MiB",
        mib(8 * ctx * KV_BYTES_PER_KEY + swa_kv),
        mib(4 * ctx * KV_BYTES_PER_KEY)
    );
    println!();

    println!("== 4. activations, checkpoint, workspace, device total ==");
    println!("{:<34} {:>14} {:>10.3}", "item", "bytes", "MiB");
    println!("{:<34} {:>14} {:>10.3}", "weight arena (cap)", arena_cap, mib(arena_cap));
    println!("{:<34} {:>14} {:>10.3}", "KV slots (4 global + 40 SWA)", kv_total, mib(kv_total));
    println!("{:<34} {:>14} {:>10.3}", "conv state (48 visit slots)", conv_total, mib(conv_total));
    println!("{:<34} {:>14} {:>10.3}", "chunk states (5 x chunk x 2304 f32)", chunk_states, mib(chunk_states));
    println!("{:<34} {:>14} {:>10.3}", "tile scratch (M=256)", tile_scratch, mib(tile_scratch));
    println!("{:<34} {:>14} {:>10.3}", "SWA window staging", window_staging, mib(window_staging));
    println!("{:<34} {:>14} {:>10.3}", "command/query workspace", cmd_workspace, mib(cmd_workspace));
    println!("{:<34} {:>14} {:>10.3}", "device total", device_total, mib(device_total));
    println!("{:<34} {:>14} {:>10.3}", "engine budget (9.21 GiB)", engine_bytes, mib(engine_bytes));
    println!("{:<34} {:>14} {:>10.3}", "headroom", engine_bytes - device_total, mib(engine_bytes - device_total));
    println!(
        "device total is {:.3} GiB; uses {:.2}% of the engine budget and {:.2}% of the {} MiB card",
        gib(device_total),
        100.0 * device_total as f64 / engine_bytes as f64,
        100.0 * device_total as f64 / card_bytes as f64,
        card_mib
    );
    println!(
        "tile scratch: norms {:.3} + dmix {:.3} + Q/gate {:.3} + KV {:.3} + R {:.3} + O/post {:.3} + FFN {:.3} + small {:.3} MiB; + 4 MiB pad -> {:.3} MiB",
        mib(tile_norms),
        mib(tile_dmix),
        mib(tile_q),
        mib(tile_kv),
        mib(tile_r),
        mib(tile_opost),
        mib(tile_ffn),
        mib(tile_small),
        mib(tile_scratch)
    );
    println!();

    println!("== 5. expert streaming schedule ==");
    println!(
        "{:>3} {:>6} {:>9} {:>8} {:>12} {:>10} {:>10} {:>12}",
        "blk", "visits", "experts", "residency", "stream/chunk", "PCIe ms", "expert ms", "dense ms"
    );
    let mut stream_total = 0u64;
    let mut pcie_total = 0.0;
    for il in 0..n_layer {
        let visits = if (6..18).contains(&il) { 3 } else { 1 };
        let l = layers[il];
        let (res, stream) = if il == streamed_core {
            ("stream x3", 3 * l.exps)
        } else if (6..18).contains(&il) {
            ("pin", 0)
        } else {
            ("stream x1", l.exps)
        };
        let pcie = stream as f64 / (pcie_gbps * 1e9) * 1e3;
        let ex_ms = visits as f64 * expert_ms_visit;
        let de_ms = visits as f64 * dense_ms_visit;
        stream_total += stream;
        pcie_total += pcie;
        println!(
            "{:>3} {:>6} {:>9.3} {:>8} {:>12.3} {:>10.2} {:>10.1} {:>12.1}",
            il,
            visits,
            mib(l.exps),
            res,
            mib(stream),
            pcie,
            ex_ms,
            de_ms
        );
    }
    if stream_total != stream_chunk {
        return Err(format!("stream sum {stream_total} != {stream_chunk}"));
    }
    println!(
        "streamed per chunk {:.3} MiB = {:.3} GB; PCIe {:.2} ms at {:.1} GB/s; expert GEMM {:.2} s; stream is {:.2}% of expert GEMM",
        mib(stream_total),
        gb(stream_total),
        pcie_total,
        pcie_gbps,
        expert_ms_visit * 48.0 / 1e3,
        100.0 * pcie_total / (expert_ms_visit * 48.0)
    );
    println!(
        "streamed per 500K run: {} chunks, {:.2} GB, {:.2} s at {:.1} GB/s",
        n_chunks,
        gb(stream_total) * n_chunks as f64,
        pcie_total / 1e3 * n_chunks as f64,
        pcie_gbps
    );
    println!(
        "2-deep ring: max group {:.3} MiB, transfer {:.2} ms, expert GEMM {:.2} ms, required {:.3} GB/s, margin {:.1}x",
        mib(max_expert * 8),
        (max_expert * 8) as f64 / (pcie_gbps * 1e9) * 1e3,
        expert_ms_visit / 16.0,
        (max_expert * 8) as f64 / (expert_ms_visit / 16.0 * 1e-3) / 1e9,
        (expert_ms_visit / 16.0) / ((max_expert * 8) as f64 / (pcie_gbps * 1e9) * 1e3)
    );
    println!(
        "expert GEMM: {:.1} ms per 16K visit at {:.1} TFLOP/s; {:.2} s per chunk (48 visits); dense GEMM {:.1} ms/visit",
        expert_ms_visit, tflops, expert_ms_visit * 48.0 / 1e3, dense_ms_visit
    );
    println!();

    println!("== 6. checkpoint ==");
    println!("{:<38} {:>14} {:>10.3}", "item", "bytes", "MiB");
    println!("{:<38} {:>14} {:>10.3}", "one global slot payload", global_slot_payload, mib(global_slot_payload));
    println!("{:<38} {:>14} {:>10.3}", "one SWA slot payload", swa_slot_payload, mib(swa_slot_payload));
    println!("{:<38} {:>14} {:>10.3}", "full host shadow (44 cache slots)", ckpt_host, mib(ckpt_host));
    println!("{:<38} {:>14} {:>10.3}", "append per 16K chunk", ckpt_chunk, mib(ckpt_chunk));
    println!(
        "write per chunk {:.1}-{:.1} ms at 0.70-0.13 GB/s; full reload {:.2} s at 0.25 GB/s",
        ckpt_write_hi_s * 1e3,
        ckpt_write_lo_s * 1e3,
        ckpt_reload_s
    );
    println!(
        "host shadow is {:.3} GiB; it can live on disk with a {:.1} MiB write-back ring, so host RAM stays near the {:.2} GiB GGUF",
        gib(ckpt_host),
        mib(ckpt_ring),
        gib(total_raw)
    );
    println!();

    println!("== 7. ncmoe/ub memory ceiling and 500K shortfall ==");
    let allocs = [
        Alloc { tag: "ncmoe6  default", ncmoe: 6, ub: "256", kv_mib: 2_256.75, compute_mib: 1_195.71 + 739.89, dedicated_mib: 9_757.5, shared_mib: 1_851.7, splits: 14 },
        Alloc { tag: "ncmoe8  default", ncmoe: 8, ub: "256", kv_mib: 2_256.75, compute_mib: 1_362.77 + 739.89, dedicated_mib: 9_509.4, shared_mib: 1_851.0, splits: 26 },
        Alloc { tag: "ncmoe8  ub128", ncmoe: 8, ub: "128", kv_mib: 2_256.75, compute_mib: 944.70 + 369.94, dedicated_mib: 9_091.0, shared_mib: 1_412.5, splits: 26 },
        Alloc { tag: "ncmoe8  ub64", ncmoe: 8, ub: "64", kv_mib: 2_256.75, compute_mib: 755.92 + 184.97, dedicated_mib: 9_098.3, shared_mib: 1_038.6, splits: 26 },
        Alloc { tag: "ncmoe10 default", ncmoe: 10, ub: "256", kv_mib: 2_256.75, compute_mib: 2_081.64 + 739.89, dedicated_mib: 6_214.5, shared_mib: 5_078.7, splits: 38 },
        Alloc { tag: "ncmoe10 ub128", ncmoe: 10, ub: "128", kv_mib: 2_256.75, compute_mib: 1_663.58 + 369.94, dedicated_mib: 9_316.7, shared_mib: 1_186.6, splits: 38 },
        Alloc { tag: "ncmoe12 default", ncmoe: 12, ub: "256", kv_mib: 2_256.75, compute_mib: 2_729.64 + 739.89, dedicated_mib: 9_717.3, shared_mib: 1_575.9, splits: 50 },
        Alloc { tag: "ncmoe14 default", ncmoe: 14, ub: "256", kv_mib: 0.0, compute_mib: 3_246.0, dedicated_mib: 9_408.0, shared_mib: 4_133.0, splits: 62 },
    ];
    println!(
        "{:<17} {:>7} {:>8} {:>6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
        "setting", "ncmoe", "ub", "splits", "KV", "compute", "dedicated", "shared", "total", "over card"
    );
    for a in &allocs {
        let total = a.dedicated_mib + a.shared_mib;
        let kv = if a.kv_mib > 0.0 {
            format!("{:.1}", a.kv_mib)
        } else {
            "n/a".to_string()
        };
        println!(
            "{:<17} {:>7} {:>8} {:>6} {:>9} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>+9.1}",
            a.tag,
            a.ncmoe,
            a.ub,
            a.splits,
            kv,
            a.compute_mib,
            a.dedicated_mib,
            a.shared_mib,
            total,
            total - card_mib as f64
        );
    }
    println!(
        "card total {card_mib} MiB; engine device-local budget {engine_mib} MiB (9.21 GiB); measured peaks are summed (upper bound)."
    );
    let best = allocs[3];
    let best_total = best.dedicated_mib + best.shared_mib;
    let n14 = allocs[7];
    let n14_total = n14.dedicated_mib + n14.shared_mib;
    println!(
        "smallest measured global allocation (ncmoe{}/ub{}): {:.1} MiB total = {:+.1} MiB vs card; {:+.1} MiB vs engine; {:.1} MiB in shared host memory.",
        best.ncmoe,
        best.ub,
        best_total,
        best_total - card_mib as f64,
        best_total - engine_mib as f64,
        best.shared_mib
    );
    println!(
        "stock 500K ncmoe14: {:.0} MiB total = {:+.0} MiB vs card; {:+.0} MiB vs engine.",
        n14_total,
        n14_total - card_mib as f64,
        n14_total - engine_mib as f64
    );
    println!(
        "arena plan: {:.1} MiB device = {:+.1} MiB vs engine (surplus), {:+.1} MiB vs card.",
        mib(device_total),
        mib(device_total) - engine_mib as f64,
        mib(device_total) - card_mib as f64
    );
    println!();

    println!("== 8. assertions ==");
    println!("[ok] 48 visits = 8 global + 40 SWA; 44 KV slots = 4 shared global + 40 SWA");
    println!("[ok] arena used {:.1} MiB <= cap {} MiB ({:.1} MiB slack)", mib(arena_used), arena_mib, mib(arena_cap - arena_used));
    println!("[ok] device total {:.1} MiB <= engine budget {} MiB ({:.1} MiB headroom)", mib(device_total), engine_mib, engine_mib as f64 - mib(device_total));
    println!("[ok] resident weights {:.1} MiB; streamed {:.1} MiB/chunk", mib(resident_weights), mib(stream_total));
    println!("[ok] layer {streamed_core} is the only streamed core layer (x3); every other core expert set is pinned");
    println!("[note] arithmetic only; no GPU run, no end-to-end 500K run, no 40/50 tok/s claim");

    Ok(())
}
