# GGUF load-path audit: the 704-tensor Unbound file on the 744-tensor engine

Status: 2026-11-29. CPU only. No GPU device was created and no inference was run; the
card is owned by another job. Everything below is either a header fact measured on disk,
a static code fact with a line reference, or an explicitly marked projection.

Artifacts:

- test: `rust-engine/tests/gguf_load_audit.rs`
- hardcoded base manifest: `rust-engine/tests/data/base-744-tensor-manifest.tsv`
- raw test output: `results/gguf-load-audit/load-test.log`

## 0. Verdict

| Question | Verdict |
|---|---|
| Do the 40 missing `.scale` tensors break the loader? | **No.** Every read is optional-with-1.0. There is no hard-required `.scale` read in the engine. |
| Does a missing expected tensor become a zero-length buffer or zero-fill? | **No.** `tensor()` returns `None`; `tensor_required()` returns a loud `io::Error`. |
| Are tensors matched by index or file offset? | **No.** The loader is name-keyed. Each tensor carries its own offset; removing 40 tensors shifts nothing. |
| Is an extra/unexpected tensor mixed up by index? | **No.** It is stored but never consulted. |
| Is there a silent-truncation assumption? | **No.** Reads use `read_exact`; `tensor_bytes` and `read_rows` validate block/row geometry. This file's payload ends exactly at EOF. |
| Is the file loadable by the current engine? | **No.** 32 tensors the loader treats as BF16-only are Q8_0. This is a **loud** `blk.0` failure, not silent nonsense. |

The expensive failure mode in the prompt — fluent output from a half-loaded model — is
not what happens here. The engine stops at `blk.0.attn_sink_proj.weight` before any
token is generated. The prior log entry that attributed this stop to the missing scales
is wrong; see section 7.

## 1. Lookup semantics

`rust-engine/src/gguf.rs` is the reader used by `serve-500k` (`serve-500k.rs:2135`,
`Gguf::open`). `serve-500k.rs:27-28` `include!`s `prefill-chain.rs` into its `engine`
module, so the prefill-chain loader is the serve loader. `serve-500k` also has a
tokenizer-only metadata scanner (`load_token_strings`, lines 209-236); it never reads
tensor payloads.

| Situation | Code | Behaviour | Silent? |
|---|---|---|---|
| Expected tensor absent, direct lookup | `Gguf::tensor` (`gguf.rs:332-334`) | `Option::None` | No, caller decides |
| Expected tensor absent, required lookup | `Gguf::tensor_required` (`gguf.rs:336-339`) | `Err(InvalidData, "tensor not found: {name}")` | **No — loud** |
| Optional tensor absent | `tensor(...).is_some()` at the four scale sites, or `load_loop`'s probe | explicit fallback: `vec![1.0; n_expert]`, or `None` for a missing loop | Deliberate, documented |
| File contains a name the loader does not request | `Gguf::open` inserts every header tensor into `by_name` (`gguf.rs:312-315`); `tensor()` only looks up requested names | stored, ignored | No effect |
| Two tensors with the same name | `by_name.insert` (`gguf.rs:314`) | last one wins, silently | Latent; **this file has 704 unique names** (test) |
| Tensor matched by position/index | none | only `by_name[name] -> tensors[i]`; no `tensors[k]` for a k derived from a count or offset | No |
| Tensor matched by file offset ordering | none | `read_tensor`/`read_rows` use `t.offset` for that tensor (`gguf.rs:363-380`) | No |
| File is shorter than a tensor payload | `read_range` -> `read_exact` (`gguf.rs:354-359`) | `UnexpectedEof` error | **No — loud** |
| Tensor element count is not a whole number of blocks | `tensor_bytes` (`gguf.rs:341-352`) | `InvalidData` error | **No — loud** |
| Row slice is out of range | `read_rows` (`gguf.rs:369-381`) | `InvalidData("read_rows out of range")` | **No — loud** |
| Header says 704 but code expects 744 | `Gguf::open` loops `0..n_tensors` from the header (`gguf.rs:274,286`) | no expected count anywhere in the loader | No |
| Header data offset is wrong | `data_offset = align(header_end, general.alignment)` (`gguf.rs:301-310`) | no open-time bounds check; first read would be wrong or fail | Latent malformed-file hazard; **this file's offset is exact** (test) |

### Why missing tensors cannot shift the rest

GGUF stores a per-tensor byte offset relative to `data_offset`. The engine never walks
tensors in file order to locate tensor *n*; it looks up the name and then uses that
tensor's own offset. The 40 missing scales are removed from the header, and the writer
recomputed every remaining offset. This is why the file can be 704 tensors while the
engine's source was written against 744: the only thing that matters is that every
*name the loader asks for* still resolves. The load test checks that directly.

The only `enumerate` over tensors in `gguf.rs` builds the name map; it does not pair a
tensor with an expected index. `ctx-plan.rs:256` prints the string `"metadata says 744"`,
but that is a planning banner, not a load-time expectation.

## 2. Every `.scale` read in the engine

Grep over `rust-engine/src/**/*.rs` for both scale names finds exactly four read sites.
There are no other `.scale` tensor names in the engine.

| Site | Tensors | Missing branch | Scope | Classification |
|---|---|---|---|---|
| `graph48.rs:1466-1467` (was 1452-1453 before the audit's guard block shifted lines) | `ffn_gate_up_exps.scale`, `ffn_down_exps.scale` | `vec![1.0f32; cfg.n_expert]` | per layer via `build_layer_w` | optional-with-1.0 |
| `layer-attn.rs:1421-1426` (was 1414-1419 before the k/v guard shifted lines) | both | `vec![1.0f32; n_expert]` | per layer | optional-with-1.0 |
| `prefill-chain.rs:1066-1073` | both | `vec![1.0; 128]` | per layer via `load_ffn`; used by `serve-500k` | optional-with-1.0 |
| `layer-test.rs:456-463` (the task's `:454` patch) | both, `blk.0` only | `vec![1.0f32; n_expert]` | diagnostic binary | optional-with-1.0 |

The claim in the task is **verified**: both names are defaulted, not just one, and on
every code path that reads them. The `serve-500k` path is the `prefill-chain` path, so
the third row covers serve. `graph48` and `layer-attn` are separate GPU binaries;
`layer-test` is the diagnostic that was patched.

No hard-required `.scale` read exists. A missing scale cannot produce a zero-length
buffer: the fallback is an explicit `[1.0; 128]`, and the present branch goes through
`read_f32`, which requires GGML type F32 and returns an error otherwise.

All four sites assume a **present** scale tensor has length `n_expert` (128). Only
`layer-test` checks that length; `graph48`, `layer-attn`, and `prefill-chain` index it by
expert id, so a present-but-short tensor would panic rather than silently rescale. This
file has no scale tensors, so the branch is not exercised; the base file's scales are all
`[128]` F32 (manifest).

### Base-model nuance

The base 744-tensor file has 40 scale tensors, but only for layers 0-19. Layers 20-23
have none in the base file either. Therefore the 1.0 default is **already exercised on
the base model** for 8 of the 48 per-layer scale lookups (2 names x layers 20-23). The
statement in `docs/unbound.md` section 7 that "the base model still has all 40 tensors,
so the default branch must not be taken there" is imprecise: it is not taken for layers
0-19, but it is taken for layers 20-23. This makes the default path less novel than the
prior note implied. It does not, by itself, prove that 1.0 is numerically correct for
layers 0-19; that is a conversion-semantics question, not a loader question.

The Unbound v3 **Q8_0 source** also has zero `.scale` tensors (header parse, 704
tensors). The requant did not invent the absence. The working hypothesis, stated in the
`layer-test` comment, is that the upcast BF16 model absorbed the per-expert scales into
the expert weights, so identity is correct. That hypothesis is **unmeasured** here: no
PPL/KL or hidden-state comparison was run. What is measured is that the loader will not
crash or zero-fill on the absence.

## 3. The actual load blocker: 32 BF16-only tensors are Q8_0

The header type histogram is in `docs/unbound.md` section 5. It is easy to read that as
"only F32, Q8_0, IQ2_XS, Q2_0, IQ4_XS, all supported" and stop. But "supported" is
per-role, not global. The decode loader has three roles that hard-require BF16:

- `blk.{0..23}.attn_sink_proj.weight`, shape `[2304, 24]`
- `blk.{5,11,17,23}.attn_k_conv_proj.weight`, shape `[2304, 32]`
- `blk.{5,11,17,23}.attn_v_conv_proj.weight`, shape `[2304, 32]`

In the base IQ2_XXS file these 32 tensors are BF16 (GGML type 30). In the Unbound v3
Q8_0 source and in the 500K output they are Q8_0 (type 8). This is 24 sink + 8 k/v
projections = 32 tensors.

`prefill-chain.rs:888-890`:

```rust
fn load_bf16_as_f32(g: &Gguf, name: &str) -> Result<Mat> {
    let t = g.tensor_required(name)?;
    if t.ggml_type != 30 { bail!("{name}: expected BF16, got {}", t.ggml_type); }
```

`load_spec` calls it at `:1141` for the sink and `:1156-1157` for the k/v projections.
`Chain::new` wraps the layer load with `blk.{il}` context (`:2398`). The first failure is
therefore:

```
blk.0
  blk.0.attn_sink_proj.weight: expected BF16, got 8
```

This is exactly the `Error: blk.0` that the 2026-11-30 log entry saw. It is **loud**:
the process exits before a token is generated, so it cannot be misread as a model
quality result.

`graph48.rs:1409`, `layer-attn.rs:1229`, and `layer-seq.rs:525` also reject a non-BF16
sink. Their k/v projection reads were previously unguarded (section 5).

### Fix options

1. **Model-side (unblocks serve without touching `prefill-chain.rs`):** store those 32
   tensors as BF16 in the GGUF. They are small: 24 x 2304 x 24 x 2 = 2,654,208 bytes for
   the sinks and 8 x 2304 x 32 x 2 = 1,179,648 bytes for the k/v projections, about
   3.83 MB, versus about 2.04 MB as Q8_0. The file has 54.9 MB of headroom under 8.4 GB.
   The current loaders then work unchanged. This is a GGUF rewrite (dequantize those 32
   tensors, rebuild offsets), not a `llama-quantize` rerun as-is; the quantizer plan
   currently assigns them the source Q8_0 type.
2. **Engine-side (blocked by the task's file restriction):** make the three call sites
   in `prefill-chain.rs` type-flexible (`load_bf16_as_f32` or `load_quant_mat` for Q8_0)
   and add a Q8 sink/projection path to the GPU binaries. This is the smaller code
   change but `prefill-chain.rs` is off-limits here.
3. **Do not synthesize the 40 scales.** The scales are already optional. Adding them
   would change nothing; the process would still stop at `blk.0.attn_sink_proj.weight`.

## 4. Silent-failure verdicts

| # | Hazard | Verdict | Evidence |
|---|---|---|---|
| 1 | Missing required dense tensor | **Safe (loud)** | `tensor_required` returns `Err`; no zero-fill |
| 2 | Missing optional `.scale` | **Safe (deliberate 1.0)** | all four sites; test asserts 0 present in Unbound and the default precondition |
| 3 | Missing expert weight | **Safe (loud)** | `load_ffn` returns `None` for a missing pair or unsupported expert type; `build_bank`/`ensure_ffn` then fail; Unbound has both weights |
| 4 | Extra tensor | **Safe (ignored)** | name map only |
| 5 | Duplicate tensor name | **Latent silent** | `by_name` last-wins; this file has 704 unique names, test asserts |
| 6 | Index/offset matching | **Safe (none)** | name lookup; per-tensor offsets |
| 7 | Tensor-count 744 assumption | **Safe (none)** | header `n_tensors` loop |
| 8 | Offset-order assumption | **Safe (none)** | no cross-tensor walk |
| 9 | Truncated payload | **Safe (loud on read)** | `read_exact`; this file ends exactly at EOF |
| 10 | Unknown dense type in `graph48` | **Was silent, now guarded** | old `else` repacked as Q8_0; guard added |
| 11 | Unknown expert type in `graph48` | **Was silent, now guarded** | old `_` assumed IQ2_S / NVFP4; guard added |
| 12 | Q8_0 k/v conv_proj read as BF16 in graph48/layer-attn/layer-seq | **Was latent silent, now guarded** | new BF16 type check; base passes |
| 13 | Q8_0 sink in the main serve path | **Loud blocker** | `load_bf16_as_f32` bails at `blk.0` |
| 14 | `token_embd` type changed away from IQ4_XS | **Latent silent in `prefill-chain`** | `load_x`/`load_x_ids` hardcode the IQ4_XS 136-byte row; Unbound is IQ4_XS; not fixed (file off-limits); test asserts type 23 |
| 15 | Dense type that `load_quant_mat` accepts but `MatGpu::new` has no pipe for (e.g. IQ2_XS) | **Loud panic (`unreachable!`)** | not silent; Unbound dense attention is Q8_0 |

The only hazard that fires on this file is #13. It is loud. The latent silent hazards
#10-#12 are now converted to loud errors in the binaries this task allowed us to edit.

## 5. Fixes and base-behaviour proof

Changed files (all outside `prefill-chain.rs`):

| File | Change |
|---|---|
| `graph48.rs` | Reject dense attention types the repack chain does not implement (q allows 18/14/13/12/8; k/v/o/gate/rel allow 14/13/12/8). Reject expert types outside {19,16,17,22} / {42,40}. Type-check `attn_k/v_conv_proj` before uploading them as BF16 rows. Sink error now names the type. |
| `layer-attn.rs` | Type-check `attn_k/v_conv_proj` before `bf16_row_dot`. Sink error now names the type. |
| `layer-seq.rs` | Same k/v conv_proj guard and sink message. |
| `rust-engine/tests/gguf_load_audit.rs` | CPU-only header/name/shape/lookup/type test. |
| `rust-engine/tests/data/base-744-tensor-manifest.tsv` | Hardcoded 744-name base manifest with dims and types. |

Why base behaviour is unchanged:

- The base dense types per layer are {8,12,13,14}; `attn_q` is 18 only in layers
  20-22. All are inside the new guard sets. No base tensor takes a new `bail!`.
- The base expert gate/up types are {19,16,17,22}; down is {42,40}. All pass.
- The base sink and k/v conv_proj are BF16 (30), so the new BF16 checks pass.
- The changes add only type predicates and error paths. No numeric constant, shader
  binding, buffer size, or dispatch changed.
- The load test's `[base compatibility]` section re-runs the same role predicates over
  the checked-in base manifest and passes for every hard request.
- `cargo check --bin graph48 --bin layer-attn --bin layer-seq` finished with warnings
  only; no errors.

## 6. Load test

The test compiles the engine's real `src/gguf.rs` with `rustc --test` (no Cargo
dependencies, no Vulkan, no GPU). It parses only the header and tensor table, asserts the
744-name base manifest, and resolves every name the decode path requests.

Invocation:

```powershell
cd rust-engine
rustc --edition 2021 --test tests\gguf_load_audit.rs -o target\gguf_load_audit.exe
.\target\gguf_load_audit.exe --nocapture
```

Raw output is `results/gguf-load-audit/load-test.log`. Key lines:

```
[count] PASS: 704 tensors, 704 unique names
[metadata] PASS: block_count=24 experts=128 used=8 n_embd=2304 n_ff=1152 vocab=201024/200058
[names] PASS: every Unbound name exists in the 744-name base manifest (0 extra)
[shapes] PASS: 704/704 shared names have identical dims
[missing] PASS: exactly 40 base tensors absent (2 scales x layers 0-19, 20,480 bytes)
[layout] PASS: offsets aligned, sorted, non-overlapping, payload ends exactly at EOF
[lookup] PASS: 692 hard requests resolve; 60 optional names absent (48 scales + 12 loop probes), 12 optional present; all 704 file tensors are covered
[missing semantics] PASS: tensor() -> None, tensor_required() -> io::Error("tensor not found: ...")
[type contract] 32 hard violations ... all BF16-only roles that are Q8_0
[base compatibility] PASS: every hard request is type-compatible in the base manifest
Unbound loadability: BLOCKED (loud) by 32 BF16-only tensors that are Q8_0
test result: ok. 1 passed; 0 failed; 0 ignored
```

The test **passes** because it asserts the header/name/shape/lookup invariants and the
exact known blocker set. It does not assert that the file is loadable; the verdict line
says it is not. If the 32 tensors are re-quantized to BF16, the type section prints
`PASS` and the verdict changes to loadable, so the test tracks the fix rather than
freezing the bug.

The 12 absent loop probes are layers 0-5 and 18-23: `load_loop` probes
`loop_msg_query` and returns `None` when absent. They are optional by design, not a
missing-weight bug. Layers 6-17 have all 12 control tensors each.

## 7. Corrections to the prior record

The 2026-11-30 entry in `docs/autonomous-log.md` says:

> serve includes prefill-chain.rs, which reads them unconditionally, and that file is
> off-limits. Fix options: (a) synthesize the 40 scale tensors as 1.0 into a derived
> gguf, (b) patch the optional-scale read in prefill-chain.rs.

The first clause is false. `prefill-chain.rs:1066-1073` is a `match` with
`None => vec![1.0; n_exp]` for both names. It does not read them unconditionally. The
`blk.0` failure is the BF16 sink check, not a missing scale. Both proposed fixes would
leave the process failing at `blk.0.attn_sink_proj.weight`.

`docs/unbound.md` section 7 also says the base model has all 40 scales and therefore
never takes the default branch. It has 40 for layers 0-19 and none for layers 20-23, so
the default is already taken on the base for those four layers.

`docs/unbound.md` section 6's "types statically supported" line is true at the
`type_layout` level but not at the role level: `type_layout` supports Q8_0, but
`load_bf16_as_f32` does not accept it for the sink/projection roles. That distinction is
the whole blocker.

`docs/MASTER-HANDOFF.md` was not edited by this audit.

## 8. Reproduce / next gate

1. CPU-only load audit: the command in section 6. Expected: header PASS, type contract
   reports 32 BF16-only mismatches, loadability BLOCKED.
2. Base-model regression: the same test's `[base compatibility]` section passes; the
   guards add only type predicates. A GPU run of `graph48`/`layer-attn` on the base file
   is still the end-to-end gate, but it is not needed to prove the guards' predicate
   behaviour.
3. Unblock Unbound: rewrite the 32 BF16-only tensors as BF16 in a derived GGUF, then
   re-run the test; the type section should be empty and the file should reach the GPU
   load path. Do not synthesize scales first; that is not the blocker.
4. After load succeeds, the 1.0 scale default still needs the GPU equal-results gate
   from `docs/unbound.md` section 7 (base before/after, and Unbound vs an explicit
   `[1.0; 128]` injection). The loader audit cannot settle numerics.
