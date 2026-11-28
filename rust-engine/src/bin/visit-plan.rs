// visit-plan: the 48-visit schedule for inkling2_loop, without running the graph.
//
// Mirrors llama_model_inkling2_loop::build_arch_graph:
//   prelude [0, start) once, then n_passes of core [start, end), then postlude
//   [end, n_phys) once. Cache slot mapping:
//     prelude/postlude: slot = physical layer
//     pass 0 core:      slot = ip
//     pass p>0 core:    slot = n_phys + (p-1)*(end-start) + (ip-start)
// Physical weights are shared; each slot keeps its own KV and conv state.
//
// This validates the visit counts (6 + 3*12 + 6 = 48), the 8 global / 40 SWA
// split, and the padded q4 KV budget at 4K and 500K.

use anyhow::{bail, Result};

#[path = "../gguf.rs"]
mod gguf;

use gguf::{Gguf, MetaValue};

struct Visit {
    index: usize,
    slot: usize,
    phys: usize,
    pass: i32,
    kind: &'static str,
    swa: bool,
    window: u32,
    keys_4k: usize,
    keys_500k: usize,
}

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
    let g = Gguf::open(&model)?;
    let n_phys = g.meta_u32("inkling2_loop.block_count").unwrap_or(24) as usize;
    let start = g.meta_u32("inkling2_loop.loop.start").unwrap_or(6) as usize;
    let end = g.meta_u32("inkling2_loop.loop.end").unwrap_or(18) as usize;
    let n_passes = g.meta_u32("inkling2_loop.loop.count").unwrap_or(3) as usize;
    let swa = g
        .meta_u32("inkling2_loop.attention.sliding_window")
        .unwrap_or(1024) as usize;
    let n_kv = g
        .meta_u32("inkling2_loop.attention.head_count_kv")
        .unwrap_or(8) as usize;
    let pattern: Vec<bool> = match g.meta("inkling2_loop.attention.sliding_window_pattern") {
        Some(MetaValue::Array { values, .. }) => values
            .iter()
            .map(|v| v.as_bool().unwrap_or(true))
            .collect(),
        _ => bail!("missing sliding window pattern"),
    };
    if pattern.len() != n_phys {
        bail!("pattern length {} != {n_phys}", pattern.len());
    }

    let n_slots = n_phys + (n_passes - 1) * (end - start);
    let mut visits: Vec<Visit> = Vec::new();
    let mut push = |slot: usize, phys: usize, pass: i32, kind: &'static str, visits: &mut Vec<Visit>| {
        let is_swa = pattern[phys];
        visits.push(Visit {
            index: visits.len(),
            slot,
            phys,
            pass,
            kind,
            swa: is_swa,
            window: if is_swa { swa as u32 } else { 0 },
            keys_4k: 4096,
            keys_500k: if is_swa { swa } else { 500_000 },
        });
    };
    for il in 0..start {
        push(il, il, 0, "prelude", &mut visits);
    }
    for pass in 0..n_passes {
        for ip in start..end {
            let slot = if pass == 0 {
                ip
            } else {
                n_phys + (pass - 1) * (end - start) + (ip - start)
            };
            push(slot, ip, pass as i32, if pass == 0 { "core-p0" } else { "core-extra" }, &mut visits);
        }
    }
    for il in end..n_phys {
        push(il, il, 0, "postlude", &mut visits);
    }

    if visits.len() != n_slots {
        bail!("visit count {} != slot count {n_slots}", visits.len());
    }
    let mut seen = vec![false; n_slots];
    for v in &visits {
        if v.slot >= n_slots || seen[v.slot] {
            bail!("slot {} duplicated or out of range", v.slot);
        }
        seen[v.slot] = true;
    }
    let global = visits.iter().filter(|v| !v.swa).count();
    let swa_visits = visits.len() - global;
    let mut phys_visits = vec![0usize; n_phys];
    for v in &visits {
        phys_visits[v.phys] += 1;
    }

    // Padded q4 cache: [K,V][kv_head][key][4 blocks][20 B].
    let per_key = 2 * n_kv * 4 * 20;
    let kv_4k: usize = visits.iter().map(|v| per_key * v.keys_4k).sum();
    let kv_500k: usize = visits.iter().map(|v| per_key * v.keys_500k).sum();

    println!("== inkling2_loop visit plan ==");
    println!(
        "n_phys={n_phys} core=[{start},{end}) passes={n_passes} slots={n_slots} swa_window={swa}"
    );
    println!("visits={} global={global} swa={swa_visits}", visits.len());
    println!(
        "q4 KV padded: 4K total {:.1} MiB, 500K total {:.2} GiB ({per_key} B/key)",
        kv_4k as f64 / (1u64 << 20) as f64,
        kv_500k as f64 / (1u64 << 30) as f64
    );
    println!();
    println!("idx slot phys pass kind       mode   window keys4k keys500k");
    for v in &visits {
        println!(
            "{:3} {:4} {:4} {:4} {:<10} {:<6} {:6} {:6} {:8}",
            v.index,
            v.slot,
            v.phys,
            v.pass,
            v.kind,
            if v.swa { "SWA" } else { "global" },
            v.window,
            v.keys_4k,
            v.keys_500k
        );
    }
    println!();
    println!("physical layer visit counts:");
    for (il, n) in phys_visits.iter().enumerate() {
        println!("  blk.{il:02}: {n}");
    }
    if global != 8 || swa_visits != 40 {
        bail!("expected 8 global / 40 SWA, got {global} / {swa_visits}");
    }
    if visits.len() != 48 {
        bail!("expected 48 visits");
    }
    println!("\nRESULT: PASS (48 visits, 8 global, 40 SWA, {n_slots} unique slots)");
    Ok(())
}
