// ctx-plan: 128K / 256K / 500K / 1M context budget for Inkling 2 Mini on a
// 10 GiB RX 6700. CPU-only: parses the GGUF header and tensor table, does no
// GPU work.
//
// Model geometry (results/raw/gguf-dump.txt):
//   24 physical layers, 6 prelude + 3x12 core + 6 postlude = 48 visits
//   global-attention physical layers 5, 11, 17, 23 (8 visits unshared)
//   global cross-pass sharing maps core visits of 11 and 17 to the pass-0
//   slot: 4 global KV slots, 2 of them shared read-only by later passes.
//   40 SWA visits, window 1024, 8 KV heads, head_dim 128.
//
// KV byte rates are exact for the two layouts in the tree:
//   llama.cpp q4_0: 18 B / 32 values  -> 576 B per K or V row -> 1152 B/key
//   llama.cpp q8_0: 34 B / 32 values  -> 1088 B per K or V row -> 2176 B/key
//   engine q4:      20 B / 32 values  -> 640 B per K or V row -> 1280 B/key
//   engine q8:      36 B / 32 values  -> 1152 B per K or V row -> 2304 B/key
// (the engine pads each 32-value block to a 4-byte boundary; prefill-chunk.md)
//
// This is a budget tool, not a run. No tok/s claim.

use anyhow::{bail, Result};
use std::fs;

#[path = "../gguf.rs"]
mod gguf;

use gguf::{Gguf, MetaValue};

const MIB: f64 = 1_048_576.0;
const GIB: f64 = 1_073_741_824.0;
const GB: f64 = 1_000_000_000.0;
const CARD_MIB: f64 = 10_240.0; // RX 6700 10 GiB, measured adapter limit
const RESERVE_MIB: f64 = 512.0; // desktop/driver headroom target
const CHUNK: u64 = 16_384;
const SWA_WINDOW: u64 = 1024;
const SWA_VISITS: u64 = 40;
const SHARED_GLOBAL: u64 = 2; // layers 11, 17
const OUTER_GLOBAL: u64 = 2; // layers 5, 23

#[derive(Clone, Copy)]
struct Fmt {
    bytes_per_key: u64, // K+V, all 8 KV heads, one token
}

const Q4_LLAMA: Fmt = Fmt { bytes_per_key: 2 * 8 * 4 * 18 };
const Q8_LLAMA: Fmt = Fmt { bytes_per_key: 2 * 8 * 4 * 34 };
const Q4_ENGINE: Fmt = Fmt { bytes_per_key: 2 * 8 * 4 * 20 };
const Q8_ENGINE: Fmt = Fmt { bytes_per_key: 2 * 8 * 4 * 36 };
const K8V4_LLAMA: Fmt = Fmt { bytes_per_key: 8 * 4 * 34 + 8 * 4 * 18 };
const K5V4_LLAMA: Fmt = Fmt { bytes_per_key: 8 * 4 * 24 + 8 * 4 * 18 };

#[derive(Clone, Copy)]
struct Mode {
    label: &'static str,
    shared: Fmt,
    outer: Fmt,
    swa: Fmt,
}

const MODES: [Mode; 8] = [
    Mode { label: "q4/q4 llama", shared: Q4_LLAMA, outer: Q4_LLAMA, swa: Q4_LLAMA },
    Mode { label: "q8/q8 shared llama", shared: Q8_LLAMA, outer: Q4_LLAMA, swa: Q4_LLAMA },
    Mode { label: "q8/q8 all llama", shared: Q8_LLAMA, outer: Q8_LLAMA, swa: Q8_LLAMA },
    Mode { label: "k8v4 shared llama", shared: K8V4_LLAMA, outer: Q4_LLAMA, swa: Q4_LLAMA },
    Mode { label: "q5_1/q4 shared llama", shared: K5V4_LLAMA, outer: Q4_LLAMA, swa: Q4_LLAMA },
    Mode { label: "q4/q4 engine", shared: Q4_ENGINE, outer: Q4_ENGINE, swa: Q4_ENGINE },
    Mode { label: "q8/q8 shared engine", shared: Q8_ENGINE, outer: Q4_ENGINE, swa: Q4_ENGINE },
    Mode { label: "q8/q8 all engine", shared: Q8_ENGINE, outer: Q8_ENGINE, swa: Q8_ENGINE },
];

struct Weights {
    attention: u64,
    ffn: u64,
    loop_ctrl: u64,
    head: u64,
    embd: u64,
    experts: u64,
    total: u64,
    file_overhead: u64,
    tensor_count: usize,
}

impl Weights {
    fn dense(&self) -> u64 {
        self.attention + self.ffn + self.loop_ctrl + self.head
    }
    fn dense_plus_embd(&self) -> u64 {
        self.dense() + self.embd
    }
}

fn meta_u32_array_at(g: &Gguf, key: &str, idx: usize) -> Option<u32> {
    match g.meta(key)? {
        MetaValue::Array { values, .. } => values.get(idx)?.as_u32(),
        _ => None,
    }
}

fn read_weights(g: &Gguf) -> Result<Weights> {
    let mut w = Weights {
        attention: 0,
        ffn: 0,
        loop_ctrl: 0,
        head: 0,
        embd: 0,
        experts: 0,
        total: 0,
        file_overhead: 0,
        tensor_count: g.tensors.len(),
    };
    for t in &g.tensors {
        let n = g.tensor_bytes(t)?;
        w.total += n;
        if t.name == "token_embd.weight" || t.name == "token_embd_norm.weight" {
            w.embd += n;
        } else if t.name == "output.weight"
            || t.name == "output_norm.weight"
            || t.name == "output_res_query.weight"
        {
            w.head += n;
        } else if t.name.contains("_exps.") {
            w.experts += n;
        } else if t.name.contains("loop_") {
            w.loop_ctrl += n;
        } else if t.name.contains(".attn_") {
            w.attention += n;
        } else if t.name.contains(".ffn_") || t.name.contains("exp_probs") {
            w.ffn += n;
        } else {
            bail!("uncategorised tensor {}", t.name);
        }
    }
    let file_len = fs::metadata(&g.path)?.len();
    w.file_overhead = file_len.saturating_sub(w.total);
    Ok(w)
}

fn kv_parts(ctx: u64, m: Mode) -> (u64, u64, u64) {
    let shared = SHARED_GLOBAL * ctx * m.shared.bytes_per_key;
    let outer = OUTER_GLOBAL * ctx * m.outer.bytes_per_key;
    let swa = SWA_VISITS * SWA_WINDOW * m.swa.bytes_per_key;
    (shared + outer, swa, shared + outer + swa)
}

fn fmt_mib(b: u64) -> String {
    format!("{:.2}", b as f64 / MIB)
}
fn fmt_gb(b: u64) -> String {
    format!("{:.3}", b as f64 / GB)
}
fn row() {
    println!("{}", "-".repeat(118));
}

fn ctx_label(ctx: u64) -> &'static str {
    match ctx {
        131_072 => "128K",
        262_144 => "256K",
        500_000 => "500K",
        500_736 => "500K*",
        1_048_576 => "1M",
        _ => "ctx",
    }
}

fn parse_u32(g: &Gguf, key: &str, default: u32) -> u32 {
    g.meta_u32(key).unwrap_or(default)
}

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let g = Gguf::open(&model)?;

    let n_phys = parse_u32(&g, "inkling2_loop.block_count", 24) as u64;
    let start = parse_u32(&g, "inkling2_loop.loop.start", 6) as u64;
    let end = parse_u32(&g, "inkling2_loop.loop.end", 18) as u64;
    let passes = parse_u32(&g, "inkling2_loop.loop.count", 3) as u64;
    let n_ctx = parse_u32(&g, "inkling2_loop.context_length", 1_048_576) as u64;
    let n_kv = meta_u32_array_at(&g, "inkling2_loop.attention.head_count_kv", 0).unwrap_or(8) as u64;
    let n_head = meta_u32_array_at(&g, "inkling2_loop.attention.head_count", 0).unwrap_or(24) as u64;
    let swa_window = parse_u32(&g, "inkling2_loop.attention.sliding_window", 1024) as u64;
    let head_dim = g.tensor_required("blk.0.attn_k.weight")?.ne(1) / n_kv;
    let visits_total = n_phys + (passes - 1) * (end - start);

    // Global physical layers are pattern=false; shared ones are the global
    // layers inside the repeated core [start,end).
    let mut global_phys = Vec::new();
    let mut shared_global = 0u64;
    for il in 0..n_phys {
        let swa = match g.meta("inkling2_loop.attention.sliding_window_pattern") {
            Some(MetaValue::Array { values, .. }) => {
                values.get(il as usize).and_then(|v| v.as_bool()).unwrap_or(true)
            }
            _ => true,
        };
        if !swa {
            global_phys.push(il);
            if il >= start && il < end {
                shared_global += 1;
            }
        }
    }
    if shared_global != SHARED_GLOBAL {
        bail!("expected {SHARED_GLOBAL} shared global layers, got {shared_global}");
    }
    let global_slots = global_phys.len() as u64;
    if global_slots != 4 {
        bail!("expected 4 global KV slots, got {global_slots}");
    }
    let global_visits = global_phys.len() as u64 * passes;
    let swa_visits = visits_total - (global_visits - global_slots); // 48 - 8 + 4
    if swa_visits != SWA_VISITS || swa_window != SWA_WINDOW {
        bail!("unexpected visit/window geometry: swa_visits={swa_visits} window={swa_window}");
    }

    let w = read_weights(&g)?;

    println!("== Inkling 2 Mini context budget (CPU-only, no GPU) ==");
    println!("model: {}  file {} B ({:.3} GiB)", model, fs::metadata(&g.path)?.len(),
        fs::metadata(&g.path)?.len() as f64 / GIB);
    println!(
        "geometry: n_ctx={n_ctx} n_phys={n_phys} visits={visits_total} global_slots={global_slots} \
         shared_global={shared_global} swa_visits={SWA_VISITS} window={swa_window} kv_heads={n_kv} \
         q_heads={n_head} head_dim={head_dim}"
    );
    println!(
        "loop: start={start} end={end} passes={passes} (6 prelude + 3x12 core + 6 postlude); \
         checkpoint chunk={CHUNK} tokens"
    );

    println!();
    println!("== exact tensor bytes (GGUF table, no alignment padding) ==");
    println!("{:<34} {:>14} {:>12} {:>12}", "component", "bytes", "MiB", "GB");
    row();
    let rows = [
        ("attention weights (24 physical layers)", w.attention),
        ("ffn dense / router / exp scales", w.ffn),
        ("loop control (12 core layers)", w.loop_ctrl),
        ("output head", w.head),
        ("token embedding", w.embd),
        ("experts + per-expert scales", w.experts),
    ];
    for (name, b) in rows {
        println!("{:<34} {:>14} {:>12} {:>12}", name, b, fmt_mib(b), fmt_gb(b));
    }
    row();
    println!("{:<34} {:>14} {:>12} {:>12}", "tensor sum", w.total, fmt_mib(w.total), fmt_gb(w.total));
    println!("{:<34} {:>14} {:>12} {:>12}", "metadata + alignment", w.file_overhead,
        fmt_mib(w.file_overhead), fmt_gb(w.file_overhead));
    println!("{:<34} {:>14} {:>12} {:>12}", "dense resident (attn+ffn+loop+head)", w.dense(),
        fmt_mib(w.dense()), fmt_gb(w.dense()));
    println!("{:<34} {:>14} {:>12} {:>12}", "dense + token embedding", w.dense_plus_embd(),
        fmt_mib(w.dense_plus_embd()), fmt_gb(w.dense_plus_embd()));
    println!("tensors={} (model metadata says 744)", w.tensor_count);

    println!();
    println!("== KV at 1M (1,048,576 tokens), global cross-pass sharing ==");
    println!("4 global slots = 2 shared (11,17) + 2 outer (5,23); 40 SWA visits x 1024 keys");
    println!();
    println!("{:<22} {:>10} {:>10} {:>12} {:>10} {:>12} {:>12}", "mode", "B/key", "shared MiB",
        "outer MiB", "global MiB", "SWA MiB", "total MiB");
    row();
    for m in MODES {
        let per_shared = (n_ctx * m.shared.bytes_per_key) as f64 / MIB;
        let per_outer = (n_ctx * m.outer.bytes_per_key) as f64 / MIB;
        let (global, swa, total) = kv_parts(n_ctx, m);
        println!("{:<22} {:>10} {:>10.2} {:>12.2} {:>10.2} {:>12.2} {:>12.2}",
            m.label, m.shared.bytes_per_key, per_shared, per_outer,
            global as f64 / MIB, swa as f64 / MIB, total as f64 / MIB);
    }
    println!();
    println!("q4/q4 per global layer: {:.3} MiB ({:.3} GB); 4 slots {:.3} MiB",
        (n_ctx * Q4_LLAMA.bytes_per_key) as f64 / MIB,
        (n_ctx * Q4_LLAMA.bytes_per_key) as f64 / GB,
        4.0 * (n_ctx * Q4_LLAMA.bytes_per_key) as f64 / MIB);
    println!("q8/q8 per global layer: {:.3} MiB ({:.3} GB); 4 slots {:.3} MiB",
        (n_ctx * Q8_LLAMA.bytes_per_key) as f64 / MIB,
        (n_ctx * Q8_LLAMA.bytes_per_key) as f64 / GB,
        4.0 * (n_ctx * Q8_LLAMA.bytes_per_key) as f64 / MIB);
    println!("engine q4 per layer: {:.3} MiB; engine q8 per layer: {:.3} MiB",
        (n_ctx * Q4_ENGINE.bytes_per_key) as f64 / MIB,
        (n_ctx * Q8_ENGINE.bytes_per_key) as f64 / MIB);
    println!("NOTE: llama.cpp allocates 1,280 SWA cells per layer, not 1,024; +25% on the");
    println!("      SWA row (q4 56.25 MiB). The 1M projection below uses the exact 1,024 ring.");
    println!("Engine q8 rows are byte projections; the engine's implemented KV path is q4.");

    println!();
    println!("== KV totals by context (llama-packed q4/q8; engine padded in brackets) ==");
    println!("{:<8} {:>12} {:>10} {:>12} {:>14} {:>14} {:>14}",
        "ctx", "q4 global", "q4 SWA", "q4 total", "q8s global", "q8s total", "q8all total");
    row();
    for ctx in [131_072u64, 262_144, 500_000, 1_048_576] {
        let (g4, s4, t4) = kv_parts(ctx, MODES[0]);
        let (g8, _s8, t8) = kv_parts(ctx, MODES[1]);
        let (_ga, _sa, ta) = kv_parts(ctx, MODES[2]);
        let (e4, es4, et4) = kv_parts(ctx, MODES[5]);
        let (e8, _es8, et8) = kv_parts(ctx, MODES[6]);
        println!("{:<8} {:>12.2} {:>10.2} {:>12.2} {:>14.2} {:>14.2} {:>14.2}",
            ctx_label(ctx),
            g4 as f64 / MIB, s4 as f64 / MIB, t4 as f64 / MIB,
            g8 as f64 / MIB, t8 as f64 / MIB, ta as f64 / MIB);
        println!("{:<8} {:>12.2} {:>10.2} {:>12.2} {:>14.2} {:>14.2} {:>14.2}",
            "  engine", e4 as f64 / MIB, es4 as f64 / MIB, et4 as f64 / MIB,
            e8 as f64 / MIB, et8 as f64 / MIB, (kv_parts(ctx, MODES[7]).2 as f64) / MIB);
    }
    println!("q8s = q8 on the 2 shared core slots, q4 on the 2 outer global slots");
    println!("q8all = q8 on all 4 global slots (not the promoted patch mode)");
    println!("k8v4/q5 rows are shared-only too; SWA stays q4 in the measured patch.");

    println!();
    println!("== 1M engine arena / fit on the 10 GiB card ==");
    println!("staging=500 MB, workspace=300 MB, card={CARD_MIB:.0} MiB, reserve={RESERVE_MIB:.0} MiB");
    println!("{:<22} {:>11} {:>8} {:>8} {:>11} {:>9} {:>11} {:>11} {:>12}",
        "mode", "KV MiB", "dense", "embd", "staging+ws", "total MiB", "headroom", "cache-512", "verdict");
    row();
    let staging = 500_000_000u64;
    let workspace = 300_000_000u64;
    for m in [MODES[5], MODES[6], MODES[7]] {
        let (_, _, kv) = kv_parts(1_048_576, m);
        let total = kv + w.dense() + w.embd + staging + workspace;
        let total_mib = total as f64 / MIB;
        let headroom = CARD_MIB - total_mib;
        let cache = headroom - RESERVE_MIB;
        let verdict = if cache >= 0.0 { "fit" } else { "SHORT" };
        println!("{:<22} {:>11.2} {:>8.1} {:>8.1} {:>11.1} {:>9.1} {:>+11.1} {:>+11.1} {:>12}",
            m.label, kv as f64 / MIB, w.dense() as f64 / MIB, w.embd as f64 / MIB,
            (staging + workspace) as f64 / MIB, total_mib, headroom, cache, verdict);
    }
    println!("headroom is below the 10,240 MiB adapter limit; cache-512 is VRAM left for");
    println!("a hot expert cache after a 512 MiB desktop/driver reserve. Negative = short.");
    println!("Checkpoint staging is host-side (one 16K slot set: 80/112/144 MiB q4/q8s/q8all);");
    println!("if double-buffered in VRAM instead, subtract 160/224/288 MiB from headroom.");
    let all_q4 = w.total + kv_parts(1_048_576, MODES[5]).2 + staging + workspace;
    println!("All weights resident + q4 KV + arena = {:.1} MiB, {:.1} MiB over the card;",
        all_q4 as f64 / MIB, all_q4 as f64 / MIB - CARD_MIB);
    println!("streaming the 7.251 GB expert set is mandatory at 1M.");

    println!();
    println!("== llama.cpp 1M extrapolation from the measured 500K allocations ==");
    println!("1M q4 KV = 4,664.25 MiB (4,608 base + 56.25 SWA); measured 500K = 2,256.75 MiB");
    println!("{:<18} {:>10} {:>10} {:>12} {:>12} {:>12} {:>12} {:>12}",
        "config", "500K ded", "shared", "1M ded", "over ded", "1M visible", "over vis", "status");
    row();
    let kv1m_q4 = 4_664.25f64;
    let configs = [
        ("ub128/ncmoe8", 9_091.0f64, 1_412.5f64),
        ("ub64/ncmoe8", 9_098.3, 1_038.6),
        ("ub128/ncmoe10", 9_316.7, 1_186.6),
    ];
    for (name, ded500, shared500) in configs {
        let ded1 = ded500 + (kv1m_q4 - 2_256.75);
        let vis1 = ded1 + shared500;
        println!("{:<18} {:>10.1} {:>10.1} {:>12.1} {:>+12.1} {:>12.1} {:>+12.1} {:>12}",
            name, ded500, shared500, ded1, ded1 - CARD_MIB, vis1, vis1 - CARD_MIB, "SHORT");
    }
    println!("No ncmoe/ub setting closes this: at 500K the total working set is conserved");
    println!("(~10.5 GiB) across placements; 1M adds 2,407.5 MiB of KV. The chunked engine");
    println!("streams experts and is the only path that fits (table above).");
    println!("Caveat: these hold the 500K compute arena; a context-scaled mask arena is worse.");
    let kv1m_q8s = 6_712.25f64;
    let kv1m_q8a = 8_760.25f64;
    for (name, kv) in [("q8 shared 1M", kv1m_q8s), ("q8 all 1M", kv1m_q8a)] {
        let ded1 = 9_098.3 + (kv - 2_256.75);
        let vis1 = ded1 + 1_038.6;
        println!("{:<18} {:>10} {:>10} {:>12.1} {:>+12.1} {:>12.1} {:>+12.1} {:>12}",
            name, "ub64", "ncmoe8", ded1, ded1 - CARD_MIB, vis1, vis1 - CARD_MIB, "SHORT");
    }

    println!();
    println!("== checkpoint budget at 1M (append-only, 16K chunks) ==");
    let chunks = (1_048_576 + CHUNK - 1) / CHUNK;
    println!("chunks={chunks}; per-chunk bytes are the newly appended 4 global slots + conv history");
    println!("{:<22} {:>12} {:>9} {:>12} {:>10} {:>12} {:>12} {:>12}",
        "mode", "chunk MiB", "chunks", "global GB", "SWA MiB", "disk GB", "write s", "reload s");
    row();
    for m in [MODES[5], MODES[6], MODES[7]] {
        let per_chunk = CHUNK * (SHARED_GLOBAL * m.shared.bytes_per_key
            + OUTER_GLOBAL * m.outer.bytes_per_key);
        let (global, swa, _) = kv_parts(1_048_576, m);
        let _ = global;
        let disk = chunks * per_chunk + swa;
        // Measured checkpoint path: 84.09 MB in 120.4 ms write (0.70 GB/s) and
        // 80.2 MiB in 208.3 ms reload (0.40 GB/s).
        let write_s = disk as f64 / 0.70e9;
        let reload_s = disk as f64 / 0.40e9;
        println!("{:<22} {:>12.2} {:>9} {:>12.3} {:>10.1} {:>12.3} {:>12.1} {:>12.1}",
            m.label, per_chunk as f64 / MIB, chunks, (chunks * per_chunk) as f64 / GB,
            swa as f64 / MIB, disk as f64 / GB, write_s, reload_s);
    }
    println!("reload is the measured 0.40 GB/s compact/re-expand/upload path; the raw PCIe");
    println!("floor is 12.7 GB/s (0.43/0.60/0.77 s for the three totals).");

    println!();
    println!("== prefill component budget (measured 500K anchors, scaled) ==");
    println!("500K: global attention 115.7 min, matmul 15.3, SWA 2.3, KV build 0.3 = 133.6");
    println!("{:<8} {:>12} {:>10} {:>9} {:>8} {:>12} {:>10}",
        "ctx", "global attn", "matmul", "SWA", "KV", "total min", "hours");
    row();
    for ctx in [131_072u64, 262_144, 500_000, 1_048_576] {
        let scale = ctx as f64 / 500_000.0;
        let attn = 115.7 * scale * scale;
        let matmul = 15.3 * scale;
        let swa = 2.3 * scale;
        let kv = 0.3 * scale;
        let total = attn + matmul + swa + kv;
        println!("{:<8} {:>12.1} {:>10.1} {:>9.1} {:>8.1} {:>12.1} {:>10.2}",
            ctx_label(ctx), attn, matmul, swa, kv, total, total / 60.0);
    }
    println!("Component budget only; it excludes the non-attention per-token path. The measured");
    println!("500K ub128 path was 138.3 ms/token, which is 40.3 h at 1M if it stayed flat.");
    println!("The 500K late marginal was 4.29 tok/s (233 ms/token), ~67.9 h at 1M.");
    println!("No end-to-end 1M run exists; the 500K device hang at 9.68 h makes resume mandatory.");

    println!();
    println!("== verdict ==");
    println!("1M q4/q4: memory-fit in the chunked streamed-expert engine (7,100 MiB, ~2.6 GiB");
    println!("  expert cache after reserve). llama.cpp is short 1,258.5 MiB dedicated / 2,671 MiB");
    println!("  GPU-visible at ub128/ncmoe8; best ub64/ncmoe8 is 1,265.8 / 2,304.4 MiB short.");
    println!("1M q8 on the 2 shared slots: fit but tight (9,148 MiB, ~580 MiB cache after reserve).");
    println!("1M q8 on all 4 global slots: does NOT fit (11,236 MiB, 996 MiB over the card,");
    println!("  1,508 MiB over after the 512 MiB reserve).");
    println!("Time: component budget 9.11 h; the measured 500K path projects ~40 h. Checkpoints");
    println!("  (84 MB/chunk, 5.37 GB total q4) make a device loss cost one 16K chunk, not 9.7 h.");
    println!("No 40/50 tok/s claim. This is a byte/time budget, not a measured 1M run.");
    Ok(())
}
