// CPU-only GGUF load audit for the 704-tensor Unbound v3 IQ2_XS 500K file.
//
// This test compiles the engine's real reader (`src/gguf.rs`) and checks the
// file against a checked-in manifest of the 744-tensor base model. It never
// creates a GPU device and never runs inference.
//
// The decode-path request list below is a transcription of the name lookups in
// `src/bin/prefill-chain.rs` (used by serve-500k through include!):
//   load_spec      lines 1131-1176
//   load_ffn       lines 1038-1095
//   load_loop      lines 1102-1129
//   HeadGpu::new   lines 1452-1486
// plus `token_embd` / `token_embd_norm` from serve-500k / Chain::new.
//
// Run from rust-engine:
//   rustc --edition 2021 --test tests/gguf_load_audit.rs -o target/gguf_load_audit.exe
//   .\target\gguf_load_audit.exe --nocapture
//
// Do not use `cargo test --test`: Cargo auto-discovers src/bin/iq2_tables.rs
// (a module file with no main) as a bin and the package build fails before the
// test runs. The rustc invocation above isolates this test and needs no GPU.

#[path = "../src/gguf.rs"]
mod gguf;

use gguf::Gguf;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

const MODEL_NAME: &str = "Inkling-2-Mini-Unbound-v3-IQ2_XS-500K.gguf";
const MANIFEST: &str = include_str!("data/base-744-tensor-manifest.tsv");

#[derive(Clone, Debug)]
struct BaseTensor {
    dims: Vec<u64>,
    ty: String,
}

fn base_manifest() -> BTreeMap<String, BaseTensor> {
    let mut out = BTreeMap::new();
    for line in MANIFEST.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut cols = line.split('\t');
        let name = cols.next().expect("manifest name").to_string();
        let dims = cols
            .next()
            .expect("manifest dims")
            .split(',')
            .map(|s| s.parse::<u64>().expect("manifest dim"))
            .collect::<Vec<_>>();
        let ty = cols.next().expect("manifest type").to_string();
        out.insert(name, BaseTensor { dims, ty });
    }
    out
}

fn model_path() -> PathBuf {
    if let Ok(p) = std::env::var("INKLING_GGUF") {
        return PathBuf::from(p);
    }
    for candidate in [
        format!("../models/{MODEL_NAME}"),
        format!("models/{MODEL_NAME}"),
    ] {
        let p = PathBuf::from(&candidate);
        if p.exists() {
            return p;
        }
    }
    panic!(
        "cannot find {MODEL_NAME}; run from rust-engine or the repo root, or set INKLING_GGUF"
    );
}

fn type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        30 => "BF16",
        40 => "NVFP4",
        42 => "Q2_0",
        _ => "UNKNOWN",
    }
}

fn type_id(name: &str) -> Option<u32> {
    Some(match name {
        "F32" => 0,
        "F16" => 1,
        "Q8_0" => 8,
        "Q4_K" => 12,
        "Q5_K" => 13,
        "Q6_K" => 14,
        "IQ2_XXS" => 16,
        "IQ2_XS" => 17,
        "IQ3_XXS" => 18,
        "IQ1_S" => 19,
        "IQ2_S" => 22,
        "IQ4_XS" => 23,
        "BF16" => 30,
        "NVFP4" => 40,
        "Q2_0" => 42,
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    /// load_quant_mat -> MatGpu. MatGpu only has pipes for these types.
    Dense,
    /// load_bf16_as_f32: the loader hard-requires GGML type 30.
    Bf16,
    /// read_f32: the loader hard-requires GGML type 0.
    F32,
    /// load_ffn: gate/up accepts 19, 16, 17, 22.
    ExpertGu,
    /// load_ffn: down accepts 42, 40.
    ExpertDown,
    /// optional per-expert scale; if present read_f32 requires type 0.
    ScaleGu,
    ScaleDown,
    /// HeadGpu::new hard-requires IQ4_XS (23) for output.weight.
    Head,
    /// load_x / load_x_ids hardcode IQ4_XS row geometry.
    Embed,
    /// load_loop probes loop_msg_query; if present read_f32 requires type 0.
    LoopProbe,
}

fn role_accepts(role: Role, ty: u32) -> bool {
    match role {
        Role::Dense => matches!(ty, 8 | 12 | 13 | 14 | 18),
        Role::Bf16 => ty == 30,
        Role::F32 => ty == 0,
        Role::ExpertGu => matches!(ty, 19 | 16 | 17 | 22),
        Role::ExpertDown => matches!(ty, 42 | 40),
        Role::ScaleGu | Role::ScaleDown => ty == 0,
        Role::Head => ty == 23,
        Role::Embed => ty == 23,
        Role::LoopProbe => ty == 0,
    }
}

fn role_expectation(role: Role) -> &'static str {
    match role {
        Role::Dense => "Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS (MatGpu pipes)",
        Role::Bf16 => "BF16 (30)",
        Role::F32 => "F32 (0)",
        Role::ExpertGu => "IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S",
        Role::ExpertDown => "Q2_0/NVFP4",
        Role::ScaleGu | Role::ScaleDown => "F32 (0)",
        Role::Head => "IQ4_XS (23)",
        Role::Embed => "IQ4_XS (23)",
        Role::LoopProbe => "F32 (0)",
    }
}

#[derive(Clone, Debug)]
struct Request {
    name: String,
    role: Role,
    optional: bool,
}

fn add(reqs: &mut Vec<Request>, name: String, role: Role, optional: bool) {
    reqs.push(Request { name, role, optional });
}

fn decode_requests() -> Vec<Request> {
    let mut r = Vec::new();
    add(&mut r, "token_embd.weight".into(), Role::Embed, false);
    add(&mut r, "token_embd_norm.weight".into(), Role::F32, false);
    add(&mut r, "output.weight".into(), Role::Head, false);
    add(&mut r, "output_norm.weight".into(), Role::F32, false);
    add(&mut r, "output_res_query.weight".into(), Role::F32, false);

    for il in 0..24usize {
        let p = format!("blk.{il}.");
        let is_swa = il % 6 != 5;

        for suffix in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "attn_rel.weight",
        ] {
            add(&mut r, format!("{p}{suffix}"), Role::Dense, false);
        }
        add(&mut r, format!("{p}attn_sink_proj.weight"), Role::Bf16, false);

        if is_swa {
            add(&mut r, format!("{p}attn_norm.weight"), Role::F32, false);
        } else {
            for suffix in [
                "attn_q_inp_norm.weight",
                "attn_k_inp_norm.weight",
                "attn_v_inp_norm.weight",
            ] {
                add(&mut r, format!("{p}{suffix}"), Role::F32, false);
            }
            add(&mut r, format!("{p}attn_k_conv_proj.weight"), Role::Bf16, false);
            add(&mut r, format!("{p}attn_v_conv_proj.weight"), Role::Bf16, false);
        }

        if il != 0 {
            add(&mut r, format!("{p}attn_res_query.weight"), Role::F32, false);
        }
        for suffix in [
            "attn_q_clip.weight",
            "attn_rel_clip.weight",
            "attn_k_conv.weight",
            "attn_v_conv.weight",
            "attn_post_conv.weight",
            "attn_rel_bias.weight",
        ] {
            add(&mut r, format!("{p}{suffix}"), Role::F32, false);
        }

        add(&mut r, format!("{p}ffn_gate_up_exps.weight"), Role::ExpertGu, false);
        add(&mut r, format!("{p}ffn_down_exps.weight"), Role::ExpertDown, false);
        add(&mut r, format!("{p}ffn_gate_inp.weight"), Role::F32, false);
        add(&mut r, format!("{p}exp_probs_b.bias"), Role::F32, false);
        add(&mut r, format!("{p}ffn_norm.weight"), Role::F32, false);
        add(&mut r, format!("{p}ffn_res_query.weight"), Role::F32, false);
        add(&mut r, format!("{p}ffn_post_conv.weight"), Role::F32, false);
        add(&mut r, format!("{p}ffn_gate_up_exps.scale"), Role::ScaleGu, true);
        add(&mut r, format!("{p}ffn_down_exps.scale"), Role::ScaleDown, true);

        // load_loop() probes loop_msg_query and returns None when it is absent.
        add(&mut r, format!("{p}loop_msg_query.weight"), Role::LoopProbe, true);
        if (6..=17).contains(&il) {
            for c in ["q", "k", "v", "ffn"] {
                for t in ["down", "gain", "forget"] {
                    add(
                        &mut r,
                        format!("{p}loop_{c}_ctrl_{t}.weight"),
                        Role::F32,
                        false,
                    );
                }
            }
        }
    }
    r
}

#[test]
fn unbound_gguf_load_audit() {
    let path = model_path();
    let g = Gguf::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let file_size = std::fs::metadata(&path)
        .unwrap_or_else(|e| panic!("stat {}: {e}", path.display()))
        .len();

    println!("\n=== Inkling GGUF load audit (CPU only, no GPU device) ===");
    println!("file:        {}", path.display());
    println!("size:        {} bytes", file_size);
    println!(
        "version:     {}   tensors: {}   metadata keys: {}",
        g.version,
        g.tensors.len(),
        g.metadata.len()
    );
    println!(
        "alignment:   {}   data_offset: {}   header_end: {}",
        g.alignment, g.data_offset, g.data_offset
    );

    // ---- 1. header count, uniqueness, base-name membership, shapes ----
    assert_eq!(g.version, 3, "expected GGUF v3");
    assert_eq!(g.tensors.len(), 704, "expected 704 tensors");
    let file_names: BTreeSet<String> = g.tensors.iter().map(|t| t.name.clone()).collect();
    assert_eq!(
        file_names.len(),
        g.tensors.len(),
        "duplicate tensor names in the file; Gguf::by_name would silently keep the last"
    );
    println!("\n[count] PASS: 704 tensors, 704 unique names");

    // The decode path hardcodes these architecture constants (24 layers,
    // 128 experts, 2304-wide embeddings, 1152-wide expert FFN, 201024 logits).
    for (key, want) in [
        ("inkling2_loop.block_count", 24),
        ("inkling2_loop.expert_count", 128),
        ("inkling2_loop.expert_used_count", 8),
        ("inkling2_loop.embedding_length", 2304),
        ("inkling2_loop.expert_feed_forward_length", 1152),
        ("inkling2_loop.vocab_size", 201024),
        ("inkling2_loop.vocab_size_unpadded", 200058),
    ] {
        assert_eq!(
            g.meta_u32(key),
            Some(want),
            "metadata {key} does not match the decode path constant"
        );
    }
    println!("[metadata] PASS: block_count=24 experts=128 used=8 n_embd=2304 n_ff=1152 vocab=201024/200058");

    let base = base_manifest();
    assert_eq!(base.len(), 744, "base manifest must have 744 names");
    let base_names: BTreeSet<String> = base.keys().cloned().collect();

    let only_file: Vec<&String> = file_names.difference(&base_names).collect();
    assert!(
        only_file.is_empty(),
        "Unbound-only names not in the base manifest: {only_file:?}"
    );
    println!("[names] PASS: every Unbound name exists in the 744-name base manifest (0 extra)");

    let mut shape_mismatch = Vec::new();
    for t in &g.tensors {
        let b = base.get(&t.name).expect("name checked above");
        if t.dims != b.dims {
            shape_mismatch.push((t.name.clone(), b.dims.clone(), t.dims.clone()));
        }
    }
    assert!(
        shape_mismatch.is_empty(),
        "shared-name shape mismatches: {shape_mismatch:?}"
    );
    println!("[shapes] PASS: 704/704 shared names have identical dims");

    let missing: Vec<String> = base_names.difference(&file_names).cloned().collect();
    let expected_missing: BTreeSet<String> = (0..20)
        .flat_map(|l| {
            [
                format!("blk.{l}.ffn_down_exps.scale"),
                format!("blk.{l}.ffn_gate_up_exps.scale"),
            ]
        })
        .collect();
    let missing_set: BTreeSet<String> = missing.iter().cloned().collect();
    assert_eq!(
        missing_set, expected_missing,
        "missing base tensors are not exactly the 40 per-expert scales for layers 0-19"
    );
    println!(
        "[missing] PASS: exactly 40 base tensors absent (2 scales x layers 0-19, 20,480 bytes)"
    );

    // ---- 2. layout self-consistency (no index/offset assumption) ----
    assert_eq!(g.data_offset % g.alignment, 0, "data_offset not aligned");
    let mut ranges: Vec<(u64, u64, String)> = Vec::new();
    for t in &g.tensors {
        let bytes = g
            .tensor_bytes(t)
            .unwrap_or_else(|e| panic!("tensor_bytes {}: {e}", t.name));
        assert_eq!(
            t.offset % g.alignment,
            0,
            "tensor {} offset {} is not {}-aligned",
            t.name,
            t.offset,
            g.alignment
        );
        let start = g.data_offset + t.offset;
        let end = start + bytes;
        assert!(
            end <= file_size,
            "tensor {} ends at {end}, past EOF {file_size}",
            t.name
        );
        ranges.push((start, end, t.name.clone()));
    }
    assert!(
        g.tensors.windows(2).all(|w| w[0].offset < w[1].offset),
        "header offsets are not strictly increasing"
    );
    ranges.sort();
    let mut prev_end = g.data_offset;
    for (start, end, name) in &ranges {
        assert!(
            *start >= prev_end,
            "tensor {name} starts at {start}, overlapping previous end {prev_end}"
        );
        prev_end = *end;
    }
    assert_eq!(
        ranges.first().map(|r| r.0),
        Some(g.data_offset),
        "first tensor does not start at data_offset"
    );
    assert_eq!(
        prev_end, file_size,
        "tensor payload ends at {prev_end}, file is {file_size}; silent tail gap/truncation"
    );
    println!(
        "[layout] PASS: offsets aligned, sorted, non-overlapping, payload ends exactly at EOF"
    );

    // ---- 3. scale inventory: present/absent per layer ----
    println!("\n[scale inventory]  P = tensor present, A = absent (loader default 1.0)");
    println!("layer  gate_up.scale  down.scale   base(gate_up/down)");
    let mut unb_present = 0usize;
    let mut base_present = 0usize;
    let mut base_default_pairs = 0usize;
    for il in 0..24usize {
        let gu = format!("blk.{il}.ffn_gate_up_exps.scale");
        let dn = format!("blk.{il}.ffn_down_exps.scale");
        let gu_p = g.tensor(&gu).is_some();
        let dn_p = g.tensor(&dn).is_some();
        let bgu = base.contains_key(&gu);
        let bdn = base.contains_key(&dn);
        unb_present += gu_p as usize + dn_p as usize;
        base_present += bgu as usize + bdn as usize;
        if !bgu && !bdn {
            base_default_pairs += 1;
        }
        println!(
            "{il:>5}  {:>13}  {:>10}   {}/{}",
            if gu_p { "P" } else { "A" },
            if dn_p { "P" } else { "A" },
            if bgu { "P" } else { "A" },
            if bdn { "P" } else { "A" }
        );
        for (name, present) in [(&gu, gu_p), (&dn, dn_p)] {
            if present {
                let t = g.tensor(name).unwrap();
                assert_eq!(t.ggml_type, 0, "{name} must be F32 when present");
                assert_eq!(t.dims, vec![128], "{name} must be [128]");
            }
        }
    }
    assert_eq!(unb_present, 0, "Unbound should have no .scale tensors");
    assert_eq!(base_present, 40, "base should have 40 .scale tensors");
    assert_eq!(
        base_default_pairs, 4,
        "base layers 20-23 should also take the 1.0 default (8 absent names)"
    );
    println!(
        "[scale inventory] PASS: Unbound has 0; base has 40 (layers 0-19). Base layers 20-23 have 8 absent names, so the 1.0 default is already exercised on the base model."
    );

    // ---- 4. decode-path name lookup ----
    let reqs = decode_requests();
    let mut requested_names: BTreeSet<String> = BTreeSet::new();
    let mut missing_hard = Vec::new();
    let mut optional_present = 0usize;
    let mut optional_absent = 0usize;
    for req in &reqs {
        requested_names.insert(req.name.clone());
        match g.tensor(&req.name) {
            Some(_) => {
                if req.optional {
                    optional_present += 1;
                }
            }
            None => {
                if req.optional {
                    optional_absent += 1;
                } else {
                    missing_hard.push(req.name.clone());
                }
            }
        }
    }
    assert!(
        missing_hard.is_empty(),
        "decode path hard-requires tensors absent from the file: {missing_hard:?}"
    );
    let unrequested: Vec<&String> = file_names.difference(&requested_names).collect();
    assert!(
        unrequested.is_empty(),
        "file tensors that the transcribed decode path never requests: {unrequested:?}"
    );
    println!(
        "\n[lookup] PASS: {} hard requests resolve; {} optional names absent ({} scales + {} loop probes), {} optional present; all 704 file tensors are covered",
        reqs.iter().filter(|r| !r.optional).count(),
        optional_absent,
        48,
        12,
        optional_present
    );

    // Missing required names are a loud error, not a zero-length buffer.
    let e = g
        .tensor_required("blk.0.ffn_gate_up_exps.scale")
        .expect_err("scale is absent in Unbound");
    assert!(
        e.to_string().contains("tensor not found"),
        "unexpected missing-tensor error: {e}"
    );
    assert!(
        g.tensor("blk.0.ffn_gate_up_exps.scale").is_none(),
        "scale lookup unexpectedly returned a tensor"
    );
    println!("[missing semantics] PASS: tensor() -> None, tensor_required() -> io::Error(\"tensor not found: ...\")");

    // ---- 5. type contract of every hard request ----
    let mut violations: Vec<(String, Role, u32)> = Vec::new();
    for req in &reqs {
        if req.optional {
            continue;
        }
        let Some(t) = g.tensor(&req.name) else { continue };
        if !role_accepts(req.role, t.ggml_type) {
            violations.push((req.name.clone(), req.role, t.ggml_type));
        }
    }
    println!("\n[type contract] hard decode-path tensors vs loader expectations");
    if violations.is_empty() {
        println!("  PASS: every hard tensor has a type the loader accepts");
    } else {
        println!(
            "  {} hard violations (all are loud bails in the current loader, not silent reads):",
            violations.len()
        );
        for (name, role, ty) in &violations {
            println!(
                "    {name}: loader requires {} but file has {} ({ty})",
                role_expectation(*role),
                type_name(*ty)
            );
        }
        assert!(
            violations.iter().all(|(name, role, ty)| {
                *role == Role::Bf16
                    && *ty == 8
                    && (name.contains("attn_sink_proj")
                        || name.contains("attn_k_conv_proj")
                        || name.contains("attn_v_conv_proj"))
            }),
            "unexpected type violation beyond the known BF16-only roles: {violations:?}"
        );
        assert_eq!(
            violations.len(),
            32,
            "expected 24 sink + 8 k/v conv_proj BF16-only tensors"
        );
    }

    // The added type guards in graph48/layer-attn/layer-seq must accept the
    // base model. Check that from the checked-in base manifest, not from the
    // Unbound file.
    let mut base_guard_rejects = Vec::new();
    for req in &reqs {
        if req.optional {
            continue;
        }
        let b = base.get(&req.name).expect("hard request must exist in base");
        let bt = type_id(&b.ty).unwrap_or_else(|| panic!("unknown base type {}", b.ty));
        if !role_accepts(req.role, bt) {
            base_guard_rejects.push((req.name.clone(), req.role, b.ty.clone()));
        }
    }
    assert!(
        base_guard_rejects.is_empty(),
        "new guards would reject the base model: {base_guard_rejects:?}"
    );
    println!("[base compatibility] PASS: every hard request is type-compatible in the base manifest (guards do not change base behaviour)");

    // ---- 6. verdict ----
    println!("\n=== VERDICT ===");
    println!("missing .scale tensors: SAFE (optional-with-1.0 at all four read sites; no hard-required .scale read)");
    println!("name lookup:             BY NAME only; absent required -> loud error; extra names -> ignored; no index/offset matching");
    println!("truncation:              no open-time size check, but read_exact/tensor_bytes/read_rows reject short data; this file's payload ends exactly at EOF");
    println!("tensor-count assumption: none in the loader; it iterates the header's n_tensors");
    if violations.is_empty() {
        println!("Unbound loadability:     type contract PASS");
    } else {
        println!(
            "Unbound loadability:     BLOCKED (loud) by {} BF16-only tensors that are Q8_0",
            violations.len()
        );
        println!("                         prefill-chain.rs:888-890 load_bf16_as_f32 bails on type 8; first call is :1141 blk.0.attn_sink_proj.weight");
        println!("                         graph48/layer-attn/layer-seq also check sink==BF16; their k/v conv_proj reads are now guarded");
    }
}
