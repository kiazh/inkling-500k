// serve-500k: persistent 500K Q&A on the validated 48-visit graph, with a
// GPU-resident 4 GiB hot-expert bank and split-K q4 attention.
//
// The engine (Chain, LayerGpu, HeadGpu, checkpoint layout) is include!()d from
// prefill-chain.rs unchanged. This file adds the decode integration:
//
//   * Expert bank: per-layer pinned slots + a 16-slot LRU tail, 4 GiB total.
//     The pin comes from the measured MCT1 trace (scripts/serve-500k-plan.py,
//     docs/expert-prefetch.md). Pinned weights are uploaded once; the unpinned
//     experts live packed in a host-visible store. slot_lookup.comp maps the
//     router top-8 to slots on the GPU and evicts the LRU tail; expert_gather.comp
//     copies only the misses from the host store. No host round-trip per layer.
//   * One command buffer per token: all 48 visits + the output head. The static
//     mix/ffn-mix pipes are per visit, the extra-slot append/window pipes are
//     per visit, the expert pipes are per layer, so nothing is rebound while
//     recording.
//   * Split-K q4 attention (attn_fast + combine) for the 8 global visits. It is
//     A/B checked against attn_prefill_1 on the real 16K c0 checkpoint before
//     the 500K checkpoint is loaded; a mismatch falls back to the slow path.
//   * The question prefill is the same m=1 token batch: the document checkpoint
//     is loaded once, then only question/answer tokens are appended.
//
// Honest scope: the 500K document prefill is loaded from c30, not re-run. The
// gate (docs/integration-plan.md) is >=25 tok/s, <=9.5 GB device, <=25 MB
// cold/token, 256 coherent tokens. The log reports what was measured.

mod engine {
    include!("prefill-chain.rs");

    use std::collections::{HashMap, HashSet};
    use std::fs;
    use std::io::{BufReader, Seek, SeekFrom};
    use std::path::{Path, PathBuf};

    const FAST_SPV: &[u8] = include_bytes!("../../shaders/attn_fast.spv");
    const FAST_COMBINE_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_combine.spv");
    const SLOT_SPV: &[u8] = include_bytes!("../../shaders/slot_lookup.spv");
    const EXP_GATHER_SPV: &[u8] = include_bytes!("../../shaders/expert_gather.spv");
    const DEPTH_MIX_SPV: &[u8] = include_bytes!("../../shaders/depth_mix.spv");
    const WEIGHTED_SUM_SPV: &[u8] = include_bytes!("../../shaders/weighted_sum.spv");
    const SITU_SPV: &[u8] = include_bytes!("../../shaders/situ.spv");
    const ROUTER_PAR_SPV: &[u8] = include_bytes!("../../shaders/router_top8_par.spv");
    const COPY_SPV: &[u8] = include_bytes!("../../shaders/copy_ranges.spv");
    const HIST_STEP_SPV: &[u8] = include_bytes!("../../shaders/hist_step.spv");
    const HEAD2_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_head2.spv");
    const HEAD3_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_head3.spv");    const Q8_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv.spv");
    const F32_GEMV_SPV: &[u8] = include_bytes!("../../shaders/f32_gemv.spv");
    const F16_GEMV_SPV: &[u8] = include_bytes!("../../shaders/f16_gemv.spv");
    const Q6K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv.spv");
    const Q5K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv.spv");
    const Q4K_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv.spv");
    const Q8_WARPS_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv_warps.spv");
    const Q6K_FAST_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv_fast.spv");
    const Q5K_FAST_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv_fast.spv");
    const Q4K_FAST_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv_fast.spv");
    const Q6K_FAST21_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv_fast21.spv");
    const Q5K_FAST21_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv_fast21.spv");
    const Q4K_FAST21_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv_fast21.spv");
    const IQ3_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq3xxs_gemv.spv");
    const IQ1S_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv_dyn_fast.spv");
    const IQ2XXS_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_fast.spv");
    // Same kernel, 28 rows per workgroup (84 WGs instead of 21): bit-exact,
    // +19% hot on the real bank. `INKLING_GU_S28=0` restores the shipped shape.
    const IQ2XXS_S28_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_shape28.spv");
    const IQ2XS_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv_dyn_fast.spv");
    const IQ2S_DYN_SPV: &[u8] = include_bytes!("../../shaders/iq2s_gemv_dyn_fast.spv");
    const Q2_ILP4_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_ilp4.spv");
    const NVFP4_FAST2_SPV: &[u8] = include_bytes!("../../shaders/nvfp4_gemv_dyn_fast2.spv");
    const IQ2XXS_SMEM_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_smem.spv");
    const IQ2XXS_ILP4_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv_dyn_ilp4.spv");
    const Q2_SMEM_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv_dyn_smem.spv");
    const STREAM_SPV: &[u8] = include_bytes!("../../shaders/stream_sum.spv");

    const FCHUNK: usize = 2048;
    // 30 slots/layer needs 5.37 GB of device-local bank. With the 1440p desktop
    // holding ~100-200 MB of VRAM, the 57 MB slot buffer at layer 20 no longer
    // fits (the same code built at 3:07 PM). 26 slots frees ~236 MB; the pinned
    // 3.6 GB still covers the measured hot experts.
    const TAIL_SLOTS_DEFAULT: usize = 26;
/// Tail slot count per layer. Shrink it when the card is contended: the bank is a
/// budget, not a target, and an A/B only needs both arms to use the same one.
fn tail_slots() -> usize {
    std::env::var("INKLING_TAIL_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(TAIL_SLOTS_DEFAULT)
}
    // 5.0 GB bank + 3.96 GB chain + 48 MB scores is exactly at the device
    // budget with the desktop holding VRAM; 4.75 GB leaves ~250 MB of slack.
    const BANK_BUDGET: u64 = 5 * 1024 * 1024 * 1024 - 256 * 1024 * 1024;
    // INKLING_BANK_MB overrides the bank size for command-count runs and for
    // fitting beside another process. It does not change the graph's shape.
    const SCORES_SPV: &[u8] = include_bytes!("../../shaders/attn_scores.spv");
    const STATS_SPV: &[u8] = include_bytes!("../../shaders/attn_stats.spv");
    const STATS_RED_SPV: &[u8] = include_bytes!("../../shaders/attn_stats_reduce.spv");
    const VSUM_SPV: &[u8] = include_bytes!("../../shaders/attn_vsum.spv");
    const VSUM_RED_SPV: &[u8] = include_bytes!("../../shaders/attn_vsum_reduce.spv");
    const FUSED_SPV: &[u8] = include_bytes!("../../shaders/attn_fused4.spv");
    const FUSED_RED_SPV: &[u8] = include_bytes!("../../shaders/attn_fused_reduce.spv");
    const VSUM_ONES_SPV: &[u8] = include_bytes!("../../shaders/attn_vsum_ones.spv");
    const ATTN_BLOCK: usize = 2048;
    const ATTN_CHUNK: usize = 8192;
    // Fused pass partials are per 2048 keys, not 8192: 4 KV heads per
    // workgroup gives only 2 x 62 = 124 workgroups at the old chunk size, and
    // 16 of 36 CUs would get 4 workgroups against 3. 245 chunks -> 490
    // workgroups, so the tail is 4%.
    const FUSED_CHUNK: usize = 2048;

    static ABL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    /// `--trace-routes`: copy each visit's router top-8 into `Bank::trace`.
    static TRACE_ROUTES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    const A_COPIES: u32 = 1 << 0;
    const A_MIX: u32 = 1 << 1;
    const A_CTRL: u32 = 1 << 2;
    const A_NORMS: u32 = 1 << 3;
    const A_PRE: u32 = 1 << 4;
    const A_ATTN: u32 = 1 << 5;
    const A_POST: u32 = 1 << 6;
    const A_FFNMIX: u32 = 1 << 7;
    const A_ROUTER: u32 = 1 << 8;
    const A_LOOKUP: u32 = 1 << 9;
    const A_GU: u32 = 1 << 10;
    const A_SITU: u32 = 1 << 11;
    const A_DN: u32 = 1 << 12;
    const A_WSUM: u32 = 1 << 13;
    const A_FFNPOST: u32 = 1 << 14;
    const A_HIST: u32 = 1 << 15;
    const A_FFNCTRL: u32 = 1 << 16;
    const A_PASS0: u32 = 1 << 17;
    // Spec-only: skip every visit (head + argmax only) for the timing ladder.
    const A_SPEC_HEAD: u32 = 1 << 18;

    fn abl(b: u32) -> bool { ABL.load(std::sync::atomic::Ordering::Relaxed) & b != 0 }

    /// `INKLING_KV_CLAMP=f` truncates the global attention key bound to
    /// floor(f * n_keys). Clamp 1.0 (or unset) is the control. SWA is untouched.
    fn kv_clamp(n: usize) -> usize {
        match std::env::var("INKLING_KV_CLAMP").ok().and_then(|v| v.parse::<f64>().ok()) {
            Some(f) if f > 0.0 && f < 1.0 => ((n as f64 * f).floor() as usize).max(1),
            _ => n,
        }
    }

    static RPT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    static RPT_BIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    // last token's command counts, set by record_token
    static TOK_DIS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static TOK_BAR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static TOK_BAR_SKIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static TOK_COPY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    const R_NORMS: u32 = 0; const R_Q: u32 = 1; const R_K: u32 = 2; const R_V: u32 = 3;
    const R_REL: u32 = 4; const R_SINK: u32 = 5; const R_GATE: u32 = 6; const R_HEADQR: u32 = 7;
    const R_CONV: u32 = 8; const R_APPEND: u32 = 9; const R_O: u32 = 10; const R_FFNPOST: u32 = 11;
    const R_GU: u32 = 12; const R_SITU: u32 = 13; const R_DN: u32 = 14; const R_WSUM: u32 = 15;
    const R_CTRL: u32 = 16; const R_ATTNG: u32 = 17; const R_ATTNS: u32 = 18;
    const R_LOOKUP: u32 = 19; const R_MIX: u32 = 20; const R_FFNMIX: u32 = 21; const R_HIST: u32 = 22;
    const R_ROUTER: u32 = 23; const R_HEAD: u32 = 24;
    const R_FFNCTRL: u32 = 25; const R_COPY: u32 = 26; const R_PASS0: u32 = 27;
    const R_NOPD: u32 = 28; const R_NOPDB: u32 = 29;
    const R_DYNK: u32 = 30; const R_DYNV: u32 = 31;

    fn rn(bit: u32) -> u32 {
        if RPT_BIT.load(std::sync::atomic::Ordering::Relaxed) == bit {
            RPT.load(std::sync::atomic::Ordering::Relaxed).max(1)
        } else { 1 }
    }
    fn rpt_bit(name: &str) -> Option<u32> {
        Some(match name {
            "norms" => R_NORMS, "q" => R_Q, "k" => R_K, "v" => R_V, "rel" => R_REL,
            "sink" => R_SINK, "gate" => R_GATE, "headqr" => R_HEADQR, "conv" => R_CONV,
            "append" => R_APPEND, "o" => R_O, "ffnpost" => R_FFNPOST, "gu" => R_GU,
            "situ" => R_SITU, "dn" => R_DN, "wsum" => R_WSUM, "ctrl" => R_CTRL,
            "attng" => R_ATTNG, "attns" => R_ATTNS, "lookup" => R_LOOKUP, "mix" => R_MIX,
            "ffnmix" => R_FFNMIX, "hist" => R_HIST, "router" => R_ROUTER,
            "ffnctrl" => R_FFNCTRL, "copy" => R_COPY, "pass0" => R_PASS0,
            "nopd" => R_NOPD, "nopdb" => R_NOPDB,
            _ => return None,
        })
    }

    fn abl_name(name: &str) -> Option<u32> {
        Some(match name {
            "copies" => A_COPIES, "mix" => A_MIX, "ctrl" => A_CTRL, "norms" => A_NORMS,
            "pre" => A_PRE, "attn" => A_ATTN, "post" => A_POST, "ffnmix" => A_FFNMIX,
            "router" => A_ROUTER, "lookup" => A_LOOKUP, "gu" => A_GU, "situ" => A_SITU,
            "dn" => A_DN, "wsum" => A_WSUM, "ffnpost" => A_FFNPOST, "hist" => A_HIST,
            "ffnctrl" => A_FFNCTRL, "pass0" => A_PASS0,
            _ => return None,
        })
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct FastPush {
        n_keys: u32,
        max_keys: u32,
        n_heads: u32,
        n_kv_heads: u32,
        hd: u32,
        window: u32,
        extent: u32,
        scale: f32,
        query_pos: u32,
        tau: f32,
        chunk_start: u32,
        chunk_keys: u32,
        n_chunks: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct CombPush { n_chunks: u32, n_heads: u32, hd: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct MixPush5 { n: u32, n_states: u32, n_queries: u32, eps: f32, scale: f32 }

    /// The exact push layout depth_mix_rows.comp declares. The head mix still
    /// uses MixPush5 (20 B) above; changing that would change its arithmetic,
    /// so it is left alone here on purpose.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct MixPush6 { n: u32, n_states: u32, n_queries: u32, n_tokens: u32, eps: f32, scale: f32 }

    /// copy_ranges.comp: n ranges of (src, dst, src_word, dst_word, n_words).
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct CRPush { n: u32, r: [u32; 30] }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct HistPush { rows: u32, insert: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct ScorePush {
        n_keys: u32, max_keys: u32, n_heads: u32, n_kv_heads: u32, hd: u32,
        extent: u32, scale: f32, tau: f32, query_pos: u32, n_rep: u32,
        sink_keys: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct StatsPush { n_keys: u32, max_keys: u32, n_heads: u32, block_keys: u32, n_blocks: u32 }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct StatsRedPush { n_blocks: u32, n_heads: u32 }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct VSumPush { n_keys: u32, max_keys: u32, n_kv_heads: u32, hd: u32, chunk_keys: u32, n_chunks: u32, sink_keys: u32 }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct VRedPush { n_chunks: u32, n_kv_heads: u32, hd: u32 }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct FusedPush {
        n_keys: u32, max_keys: u32, n_kv_heads: u32, hd: u32, extent: u32,
        chunk_keys: u32, n_chunks: u32, scale: f32, tau: f32, query_pos: u32, mode: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct FusedRedPush { n_chunks: u32, n_kv_heads: u32, hd: u32 }

    /// attn_vsum_v3.comp: the q4 push plus the absolute key base (SWA window)
    /// and the per-layer blob geometry.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct V3PlanePush {
        n_keys: u32, max_keys: u32, n_kv_heads: u32, hd: u32,
        chunk_keys: u32, n_chunks: u32, key_base_abs: u32, v3_keycap: u32, v3_noff: u32, window: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct VSumV3Push {
        n_keys: u32, max_keys: u32, n_kv_heads: u32, hd: u32,
        chunk_keys: u32, n_chunks: u32, key_base_abs: u32, v3_keycap: u32, v3_noff: u32, window: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct FusedV3Push {
        n_keys: u32, max_keys: u32, n_kv_heads: u32, hd: u32, extent: u32,
        chunk_keys: u32, n_chunks: u32, scale: f32, tau: f32, query_pos: u32, mode: u32,
        key_base_abs: u32, v3_keycap: u32, v3_noff: u32, window: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct DynPush4 { n_rows: u32, n_blocks: u32, rows_per_expert: u32, x_stride: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SituPush5 { n_ff: u32, n_total: u32, n_experts: u32, beta: f32, lb: f32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct RoutePush { n_expert: u32, n_used: u32, w_scale: f32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SlotPush { n_used: u32, n_slots: u32, n_pin: u32, clock: u32, expert_words: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SumPush { n_experts: u32, n_embd: u32 }

    // ---------------------------------------------------------------- tokenizer / detok

    fn read_u32_io<R: Read>(r: &mut R) -> Result<u32> {
        let mut b = [0u8; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b))
    }
    fn read_u64_io<R: Read>(r: &mut R) -> Result<u64> {
        let mut b = [0u8; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b))
    }
    fn read_str_io<R: Read>(r: &mut R) -> Result<String> {
        let n = read_u64_io(r)?;
        if n > 64 * 1024 * 1024 { bail!("gguf string too large"); }
        let mut b = vec![0u8; n as usize]; r.read_exact(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn gguf_type_size(t: u32) -> Result<u64> {
        Ok(match t { 0 | 1 | 7 => 1, 2 | 3 => 2, 4 | 5 | 6 => 4, 10 | 11 | 12 => 8,
            _ => bail!("unsupported gguf meta type {t}") })
    }
    fn load_token_strings(path: &Path) -> Result<Vec<String>> {
        let f = File::open(path)?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        if read_u32_io(&mut r)? != 0x4655_4747 { bail!("bad gguf magic"); }
        let _ver = read_u32_io(&mut r)?;
        let _nt = read_u64_io(&mut r)?;
        let n_kv = read_u64_io(&mut r)?;
        for _ in 0..n_kv {
            let key = read_str_io(&mut r)?;
            let t = read_u32_io(&mut r)?;
            if t == 9 {
                let et = read_u32_io(&mut r)?;
                let len = read_u64_io(&mut r)?;
                if key == "tokenizer.ggml.tokens" {
                    if et != 8 { bail!("tokenizer.ggml.tokens is not a string array"); }
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len { v.push(read_str_io(&mut r)?); }
                    return Ok(v);
                }
                if et == 8 {
                    for _ in 0..len { let n = read_u64_io(&mut r)?; r.seek(SeekFrom::Current(n as i64))?; }
                } else { r.seek(SeekFrom::Current((gguf_type_size(et)? * len) as i64))?; }
            } else if t == 8 {
                let _ = read_str_io(&mut r)?;
            } else { r.seek(SeekFrom::Current(gguf_type_size(t)? as i64))?; }
        }
        bail!("no tokenizer.ggml.tokens in {}", path.display())
    }
    fn byte_decoder() -> HashMap<char, u8> {
        let mut bs: Vec<u32> = (33u32..=126).chain(161..=172).chain(174..=255).collect();
        let mut cs: Vec<u32> = bs.clone();
        let mut n = 0u32;
        for b in 0..256u32 {
            if !bs.contains(&b) { bs.push(b); cs.push(256 + n); n += 1; }
        }
        let mut m = HashMap::new();
        for (b, c) in bs.iter().zip(cs.iter()) {
            if let Some(ch) = char::from_u32(*c) { m.insert(ch, *b as u8); }
        }
        m
    }
    struct Detok { toks: Vec<String>, dec: HashMap<char, u8>, pending: Vec<u8> }
    impl Detok {
        fn new(path: &Path) -> Result<Self> {
            let toks = load_token_strings(path)?;
            eprintln!("  tokenizer: {} tokens", toks.len());
            Ok(Self { toks, dec: byte_decoder(), pending: Vec::new() })
        }
        fn bytes_of(&self, id: u32) -> Vec<u8> {
            let Some(s) = self.toks.get(id as usize) else { return format!("<|special:{id}|>").into_bytes(); };
            if s.starts_with("<|") && s.ends_with("|>") { return s.clone().into_bytes(); }
            let mut out = Vec::with_capacity(s.len());
            for ch in s.chars() {
                if let Some(&b) = self.dec.get(&ch) { out.push(b); }
                else { let mut buf = [0u8; 4]; out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes()); }
            }
            out
        }
        fn push(&mut self, id: u32) -> String {
            self.pending.extend_from_slice(&self.bytes_of(id));
            let mut out = String::new();
            loop {
                match std::str::from_utf8(&self.pending) {
                    Ok(s) => { out.push_str(s); self.pending.clear(); break; }
                    Err(e) => {
                        let n = e.valid_up_to();
                        if n > 0 { out.push_str(unsafe { std::str::from_utf8_unchecked(&self.pending[..n]) }); self.pending.drain(..n); }
                        if e.error_len().is_some() { out.push('\u{FFFD}'); self.pending.remove(0); } else { break; }
                    }
                }
            }
            if self.pending.len() > 16 { out.push_str(&String::from_utf8_lossy(&self.pending)); self.pending.clear(); }
            out
        }
        fn flush(&mut self) -> String {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear(); s
        }
    }

    // ---------------------------------------------------------------- checkpoint

    fn read_ckpt(path: &Path) -> Result<Vec<u8>> {
        let mut all = Vec::new();
        File::open(path)?.read_to_end(&mut all)?;
        if all.len() < 32 || &all[0..8] != b"INKP48\0\0" { bail!("bad part header {}", path.display()); }
        let wht = u32::from_le_bytes(all[24..28].try_into().unwrap());
        if wht != wht_on() as u32 { bail!("{} has KV basis {wht}, engine is at {}; pass --no-wht or re-prefill", path.display(), wht_on() as u32); }
        let total = u64::from_le_bytes(all[8..16].try_into().unwrap()) as usize;
        let hash = u64::from_le_bytes(all[16..24].try_into().unwrap());
        let p = &all[32..];
        if p.len() != total { bail!("bad payload size {}", path.display()); }
        if fnv1a(p) != hash { bail!("bad payload hash {}", path.display()); }
        Ok(all.split_off(32))
    }

    /// The slot/ctx contract in one place. A checkpoint slot holds `old_max`
    /// document keys; the engine may serve fewer (32K/64K from a 128K
    /// checkpoint) but never more, and the target cache must be at least as
    /// long as the load. Bails with the file name instead of slicing.
    fn check_slot_span(name: &str, old_max: usize, new_max: usize, n_keys: usize) -> Result<()> {
        if n_keys > old_max {
            bail!("{name}: ctx {n_keys} > checkpoint stride {old_max} (the slot holds {old_max} document keys); use --ctx <= {old_max}");
        }
        if n_keys > new_max {
            bail!("{name}: ctx {n_keys} > target stride {new_max} (chain max_keys too small)");
        }
        Ok(())
    }

    /// Document keys a stored global slot holds, from the s05 probe file.
    /// `old_max` used to be derived inline in three places; one helper keeps the
    /// stride and the slot/ctx check on the same number.
    fn ckpt_keys(dir: &Path, tag: &str) -> Result<usize> {
        let probe = dir.join(format!("kv48-{tag}-s05.bin"));
        let len = fs::metadata(&probe).with_context(|| format!("probe {}", probe.display()))?.len() as usize;
        if len < 32 + 79872 { bail!("{}: {} B is shorter than a slot header", probe.display(), len); }
        let n = (len - 32 - 79872) / (2 * NKV * 80);
        if n == 0 { bail!("{}: zero keys", probe.display()); }
        Ok(n)
    }

    fn load_slot_resized(gpu: &Gpu, dir: &Path, name: &str, kc: &Buf, vc: &Buf,
        hist: Option<[&Buf; 4]>, old_max: usize, n_keys: usize) -> Result<usize> {
        let p = read_ckpt(&dir.join(name))?;
        let old_kv = NKV * old_max * 80;
        let new_max = (kc.size / (NKV as u64 * 80)) as usize;
        check_slot_span(name, old_max, new_max, n_keys)?;
        if p.len() < 2 * old_kv { bail!("{name}: payload {} < {}", p.len(), 2 * old_kv); }
        let row = n_keys * 80;
        let mut tmp = vec![0u8; row];
        // Zero the rows the checkpoint does not cover [n_keys, new_max). They
        // are only reachable if a ring append lands at pos >= ctx; uninitialised
        // VRAM there would be read as keys. Cost is (new_max - n_keys) rows.
        let pad = (new_max - n_keys) * 80;
        let zrow = vec![0u8; pad.max(1)];
        for kvh in 0..NKV {
            let src = kvh * old_max * 80;
            tmp.copy_from_slice(&p[src..src + row]);
            gpu.upload_range(kc, (kvh * new_max * 80) as u64, &tmp)?;
            tmp.copy_from_slice(&p[old_kv + src..old_kv + src + row]);
            gpu.upload_range(vc, (kvh * new_max * 80) as u64, &tmp)?;
            if pad > 0 {
                gpu.upload_range(kc, (kvh * new_max * 80 + row) as u64, &zrow[..pad])?;
                gpu.upload_range(vc, (kvh * new_max * 80 + row) as u64, &zrow[..pad])?;
            }
        }
        if let Some(h) = hist {
            let mut o = 2 * old_kv;
            let nk = (3 * NKV_ROWS * 4) as usize;
            let np = (3 * 2304 * 4) as usize;
            for (b, sz) in h.iter().zip([nk, nk, np, np].iter()) {
                if o + sz > p.len() { bail!("{name}: short history"); }
                gpu.upload(b, &p[o..o + sz])?; o += sz;
            }
        }
        Ok(p.len())
    }

    fn load_slot_exact(gpu: &Gpu, dir: &Path, name: &str, parts: &[&Buf]) -> Result<usize> {
        let p = read_ckpt(&dir.join(name))?;
        let mut off = 0usize;
        for b in parts {
            let n = b.size as usize;
            if off + n > p.len() { bail!("{name}: short payload"); }
            gpu.upload(b, &p[off..off + n])?; off += n;
        }
        Ok(p.len())
    }

    // ---------------------------------------------------------------- v3 loader

    struct V3File {
        n_keys: usize,
        keycap: usize,
        noff: usize,
        blob: Vec<u8>,
        v: Vec<u8>,
    }

    /// `v3-<tag>-sXX.v3`: 32 B header, the per-layer side blob, then
    /// NKV * n_keys rows of V3_ROW bytes (head-major).
    fn load_v3_file(path: &Path) -> Result<V3File> {
        let b = fs::read(path)?;
        if b.len() < 32 || &b[0..8] != b"V3KV0001" { bail!("{}: not a V3KV0001 file", path.display()); }
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let ver = u(8);
        let nh = u(12);
        let n_keys = u(16);
        let keycap = u(20);
        let noff = u(24);
        let blob_bytes = u(28);
        if ver != 1 || nh != NKV { bail!("{}: version {ver} heads {nh}", path.display()); }
        if b.len() != 32 + blob_bytes + NKV * n_keys * V3_ROW {
            bail!("{}: size {} != header {}", path.display(), b.len(), 32 + blob_bytes + NKV * n_keys * V3_ROW);
        }
        let blob = b[32..32 + blob_bytes].to_vec();
        let v = b[32 + blob_bytes..].to_vec();
        Ok(V3File { n_keys, keycap, noff, blob, v })
    }

    /// Translate a file blob (its own keycap/noff) into the engine's geometry.
    fn v3_reblob(vf: &V3File, e_keycap: usize, e_noff: usize) -> Result<Vec<u8>> {
        let f_keycap = vf.keycap;
        let f_noff = vf.noff;
        if vf.blob.len() != v3_blob_bytes(vf.n_keys) { bail!("v3 blob size mismatch"); }
        let out_u32 = V3_SIDE_U32 + 8 * e_keycap + 8 * e_noff + 64 * e_keycap;
        let mut out = vec![0u8; out_u32 * 4];
        let f = &vf.blob;
        // fixed side blocks, head by head (patch the list geometry)
        for h in 0..NKV {
            let so = h * 8840 * 4;
            out[so..so + 8840 * 4].copy_from_slice(&f[so..so + 8840 * 4]);
            let hdr = so + 35344;
            out[hdr + 8..hdr + 12].copy_from_slice(&((h * e_keycap) as u32).to_le_bytes());
            out[hdr + 12..hdr + 16].copy_from_slice(&((h * e_noff) as u32).to_le_bytes());
        }
        let fk = V3_SIDE_U32;
        let fo = V3_SIDE_U32 + 8 * f_keycap;
        let fp = fo + 8 * f_noff;
        let ek = V3_SIDE_U32;
        let eo = V3_SIDE_U32 + 8 * e_keycap;
        let ep = eo + 8 * e_noff;
        for h in 0..NKV {
            let nsel = u32::from_le_bytes(f[h * 8840 * 4 + 35348..h * 8840 * 4 + 35352].try_into().unwrap()) as usize;
            // keys
            let n_copy = nsel.min(f_keycap).min(e_keycap);
            let src = &f[(fk + h * f_keycap) * 4..(fk + h * f_keycap + n_copy) * 4];
            out[(ek + h * e_keycap) * 4..(ek + h * e_keycap + n_copy) * 4].copy_from_slice(src);
            // offsets
            let no = f_noff.min(e_noff);
            let src = &f[(fo + h * f_noff) * 4..(fo + h * f_noff + no) * 4];
            out[(eo + h * e_noff) * 4..(eo + h * e_noff + no) * 4].copy_from_slice(src);
            // planes
            let np = n_copy * 8;
            let src = &f[(fp + h * f_keycap * 8) * 4..(fp + h * f_keycap * 8 + np) * 4];
            out[(ep + h * e_keycap * 8) * 4..(ep + h * e_keycap * 8 + np) * 4].copy_from_slice(src);
        }
        Ok(out)
    }

    /// K comes from the q4 slot, V and the side blob from the v3 file.
    fn load_slot_v3(gpu: &Gpu, dir: &Path, name: &str, l: &LayerGpu,
        hist: Option<[&Buf; 4]>, old_max: usize, n_keys: usize) -> Result<usize> {
        let p = read_ckpt(&dir.join(name))?;
        let old_kv = NKV * old_max * 80;
        let new_max = (l.kcache.size / (NKV as u64 * 80)) as usize;
        check_slot_span(name, old_max, new_max, n_keys)?;
        if p.len() < 2 * old_kv { bail!("{name}: payload {} < {}", p.len(), 2 * old_kv); }
        let row = n_keys * 80;
        let mut tmp = vec![0u8; row];
        for kvh in 0..NKV {
            let src = kvh * old_max * 80;
            tmp.copy_from_slice(&p[src..src + row]);
            gpu.upload_range(&l.kcache, (kvh * new_max * 80) as u64, &tmp)?;
        }
        let vname = name.replace(".bin", ".v3");
        let vf = load_v3_file(&dir.join(&vname))?;
        let nv = vf.n_keys.min(n_keys);
        if nv < n_keys {
            bail!("{vname}: {} keys < ctx {}", vf.n_keys, n_keys);
        }
        let vrow = nv * V3_ROW;
        let mut vtmp = vec![0u8; vrow];
        let vnew_max = (l.vcache.size / (NKV as u64 * V3_ROW as u64)) as usize;
        if n_keys > vnew_max { bail!("{vname}: ctx {n_keys} > target V stride {vnew_max}"); }
        let vpad = (vnew_max - n_keys) * V3_ROW;
        let zv = vec![0u8; vpad.max(1)];
        for kvh in 0..NKV {
            let src = kvh * vf.n_keys * V3_ROW;
            vtmp.copy_from_slice(&vf.v[src..src + vrow]);
            gpu.upload_range(&l.vcache, (kvh * vnew_max * V3_ROW) as u64, &vtmp)?;
            if vpad > 0 {
                gpu.upload_range(&l.vcache, (kvh * vnew_max * V3_ROW + vrow) as u64, &zv[..vpad])?;
            }
        }
        let side = l.v3data.as_ref().expect("v3 side buffer");
        let blob = v3_reblob(&vf, l.v3_keycap as usize, l.v3_noff as usize)?;
        if blob.len() != side.size as usize { bail!("{vname}: reblob {} != {}", blob.len(), side.size); }
        gpu.upload(side, &blob)?;
        if let Some(h) = hist {
            let mut o = 2 * old_kv;
            let nk = (3 * NKV_ROWS * 4) as usize;
            let np = (3 * 2304 * 4) as usize;
            for (b, sz) in h.iter().zip([nk, nk, np, np].iter()) {
                if o + sz > p.len() { bail!("{name}: short history"); }
                gpu.upload(b, &p[o..o + sz])?; o += sz;
            }
        }
        Ok(p.len())
    }

    fn load_ckpt_v3(gpu: &Gpu, chain: &Chain, dir: &Path, tag: &str, n_keys: usize) -> Result<usize> {
        let t0 = Instant::now();
        let mut bytes = 0usize;
        // Global slots carry the old stride in the header; the probe slot is 05.
        let old_max = ckpt_keys(dir, tag)?;
        check_slot_span(&format!("checkpoint {tag}"), old_max, chain.max_keys, n_keys)?;
        eprintln!("  v3 checkpoint {tag}: source stride {old_max}, target stride {}, n_keys {n_keys}",
            chain.max_keys);
        for slot in 0..24usize {
            let l = &chain.layers[slot];
            let name = format!("kv48-{tag}-s{slot:02}.bin");
            let hist = [&l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn];
            let om = if l.is_swa { 1088 } else { old_max };
            let slot_keys = if l.is_swa { om } else { n_keys };
            if slot == 11 || slot == 17 {
                bytes += load_slot_v3(gpu, dir, &name, l, None, om, slot_keys)?;
            } else {
                bytes += load_slot_v3(gpu, dir, &name, l, Some(hist), om, slot_keys)?;
            }
        }
        // Pass-1/2 slots: their V cache is never read (kv_ro), but the history is.
        for i in 0..24usize {
            if let Some(s) = &chain.slots[i] {
                let name = format!("kv48-{tag}-s{:02}.bin", 24 + i);
                let p = read_ckpt(&dir.join(&name))?;
                let old_kv = NKV * old_max.min(1088) * 80;
                let mut o = 2 * old_kv;
                let nk = (3 * NKV_ROWS * 4) as usize;
                let np = (3 * 2304 * 4) as usize;
                for (b, sz) in [&s.hk, &s.hv, &s.hp, &s.hf].iter().zip([nk, nk, np, np].iter()) {
                    if o + sz > p.len() { bail!("{name}: short history"); }
                    gpu.upload(b, &p[o..o + sz])?; o += sz;
                }
            }
        }
        for (k, il) in [11usize, 17].iter().enumerate() {
            let (hk, hv, hp, hf) = chain.shared_hist[k].as_ref().unwrap();
            bytes += load_slot_exact(gpu, dir, &format!("kv48-{tag}-sh{il}.bin"), &[hk, hv, hp, hf])?;
        }
        eprintln!("  v3 checkpoint {tag}: {:.2} MB in {:.1} s", bytes as f64 / 1e6, t0.elapsed().as_secs_f64());
        Ok(bytes)
    }

    fn load_ckpt(gpu: &Gpu, chain: &Chain, dir: &Path, tag: &str, n_keys: usize) -> Result<usize> {
        let t0 = Instant::now();
        let mut bytes = 0usize;
        let old_max = ckpt_keys(dir, tag)?;
        check_slot_span(&format!("checkpoint {tag}"), old_max, chain.max_keys, n_keys)?;
        eprintln!("  checkpoint {tag}: source stride {old_max}, target stride {}, n_keys {n_keys}",
            chain.max_keys);
        for slot in 0..24usize {
            let l = &chain.layers[slot];
            let name = format!("kv48-{tag}-s{slot:02}.bin");
            let hist = [&l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn];
            if slot == 11 || slot == 17 {
                bytes += load_slot_resized(gpu, dir, &name, &l.kcache, &l.vcache, None, old_max, n_keys)?;
            } else if slot % 6 == 5 {
                bytes += load_slot_resized(gpu, dir, &name, &l.kcache, &l.vcache, Some(hist), old_max, n_keys)?;
            } else {
                bytes += load_slot_exact(gpu, dir, &name,
                    &[&l.kcache, &l.vcache, &l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn])?;
            }
        }
        for i in 0..24usize {
            if let Some(s) = &chain.slots[i] {
                let name = format!("kv48-{tag}-s{:02}.bin", 24 + i);
                bytes += load_slot_exact(gpu, dir, &name, &[&s.kc, &s.vc, &s.hk, &s.hv, &s.hp, &s.hf])?;
            }
        }
        for (k, il) in [11usize, 17].iter().enumerate() {
            let (hk, hv, hp, hf) = chain.shared_hist[k].as_ref().unwrap();
            bytes += load_slot_exact(gpu, dir, &format!("kv48-{tag}-sh{il}.bin"), &[hk, hv, hp, hf])?;
        }
        eprintln!("  checkpoint {tag}: {:.2} MB in {:.1} s", bytes as f64 / 1e6, t0.elapsed().as_secs_f64());
        Ok(bytes)
    }

    fn load_any(gpu: &Gpu, chain: &Chain, dir: &Path, tag: &str, n_keys: usize) -> Result<usize> {
        if v3_serve() { load_ckpt_v3(gpu, chain, dir, tag, n_keys) }
        else { load_ckpt(gpu, chain, dir, tag, n_keys) }
    }

    /// SealKV sink sidecar: first P keys in f32 (from the f16 pre-quant K/V).
    /// `INKLING_SINK=1` enables it; `INKLING_SINK_DIR` / `INKLING_SINK_P` select
    /// the file.  No file or sink off -> (None, None, 0), the shipped path.
    fn load_sink(gpu: &Gpu, li: usize) -> Result<(Option<Buf>, Option<Buf>, u32)> {
        if std::env::var("INKLING_SINK").is_err() { return Ok((None, None, 0)); }
        let dir = std::env::var("INKLING_SINK_DIR")
            .unwrap_or_else(|_| r"..\results\raw\quality-sink".to_string());
        let p: usize = std::env::var("INKLING_SINK_P").ok()
            .and_then(|s| s.parse().ok()).unwrap_or(128);
        let path = Path::new(&dir).join(format!("sink-l{li}-p{p}.bin"));
        if !path.exists() { return Ok((None, None, 0)); }
        let b = std::fs::read(&path)?;
        if b.len() < 24 || &b[0..8] != b"SINK1\x00\x00\x00" {
            bail!("bad sink sidecar {}", path.display());
        }
        let pp = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let nkv = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        let hd = u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize;
        if nkv != NKV || hd != HD || pp == 0 || b.len() < 24 + 2 * pp * nkv * hd * 4 {
            bail!("sink sidecar {}: p={pp} nkv={nkv} hd={hd} bytes={}", path.display(), b.len());
        }
        let n = pp * nkv * hd;
        let kb = buf(gpu, (n * 4) as u64)?;
        gpu.upload(&kb, &b[24..24 + n * 4])?;
        let vb = buf(gpu, (n * 4) as u64)?;
        gpu.upload(&vb, &b[24 + n * 4..24 + 2 * n * 4])?;
        eprintln!("  sink L{li}: {pp} keys f32 K/V from {}", path.display());
        Ok((Some(kb), Some(vb), pp as u32))
    }

    // ---------------------------------------------------------------- two-pass attention

    struct Attn2 {
        scores: Buf,
        part: Buf,
        stats: Buf,
        vpart: Buf,
        cstat: Buf,
        p_stats: Pipe,
        p_sred: Pipe,
        p_vred: Pipe,
        p_fred: Pipe,
        per_layer: Vec<Option<(Pipe, Pipe)>>,
        fused_layer: Vec<Option<Pipe>>,
        v3_vred: Vec<Option<Pipe>>,
        v3_plane: Vec<Option<Pipe>>,
        v3_fred: Vec<Option<Pipe>>,
        v3: bool,
        v3_keycap: u32,
        v3_noff: u32,
        wsel: Option<Buf>,
        swa: bool,
        win: Option<Box<Attn2>>,
        sink_k: Vec<Option<Buf>>,
        sink_v: Vec<Option<Buf>>,
        sink_p: Vec<u32>,
        sink_dummy: Buf,
        max_keys: usize,
        n_blocks_max: usize,
        n_chunks_max: usize,
    }

    impl Attn2 {
        fn new(gpu: &Gpu, chain: &Chain, max_keys: usize, swa: bool) -> Result<Self> {
            let scores = buf(gpu, (NH * max_keys * 4) as u64)?;
            let n_blocks_max = (max_keys + 255) / 256;
            let n_chunks_max = (max_keys + ATTN_CHUNK - 1) / ATTN_CHUNK;
            let n_chunks_fmax = (max_keys + FUSED_CHUNK - 1) / FUSED_CHUNK;
            let n_chunks_alloc = n_chunks_max.max(n_chunks_fmax);
            let part = buf(gpu, (NH * n_blocks_max * 2 * 4) as u64)?;
            let stats = buf(gpu, (NH * 2 * 4) as u64)?;
            let vpart = buf(gpu, (NKV * n_chunks_alloc * 3 * 128 * 4) as u64)?;
            let cstat = buf(gpu, (NKV * n_chunks_alloc * 3 * 2 * 4) as u64)?;
            let acts = &chain.acts;
            let p_stats = gpu.pipe(STATS_SPV, 2, 20)?;
            gpu.bind(&p_stats, &[&scores, &part]);
            let p_sred = gpu.pipe(STATS_RED_SPV, 3, 8)?;
            gpu.bind(&p_sred, &[&part, &acts.dsink, &stats]);
            let p_vred = gpu.pipe(VSUM_RED_SPV, 3, 12)?;
            gpu.bind(&p_vred, &[&vpart, &stats, &acts.dattn]);
            let p_fred = gpu.pipe(FUSED_RED_SPV, 4, 12)?;
            gpu.bind(&p_fred, &[&vpart, &cstat, &acts.dsink, &acts.dattn]);
            let v3 = v3_serve();
            let wsel = if v3 { Some(buf(gpu, (NKV * n_chunks_alloc * 512 * 3 * 4) as u64)?) } else { None };
            let (v3_keycap, v3_noff) = (v3_keycap(max_keys) as u32, v3_noff(max_keys) as u32);
            let mut per_layer = Vec::new();
            let mut fused_layer = Vec::new();
            let mut v3_vred = Vec::new();
            let mut v3_fred = Vec::new();
            let mut v3_plane = Vec::new();
            let mut sink_k = Vec::new();
            let mut sink_v = Vec::new();
            let mut sink_p = Vec::new();
            let sink_dummy = buf(gpu, 4)?;
            for (li, l) in chain.layers.iter().enumerate() {
                if l.is_swa != swa {
                    per_layer.push(None); fused_layer.push(None); v3_vred.push(None); v3_fred.push(None);
                    v3_plane.push(None);
                    sink_k.push(None); sink_v.push(None); sink_p.push(0);
                    continue;
                }
                let (sk, sv, sp) = if !swa { load_sink(gpu, li)? } else { (None, None, 0) };
                let skr = sk.as_ref().unwrap_or(&sink_dummy);
                let svr = sv.as_ref().unwrap_or(&sink_dummy);
                let (kb, vb) = if swa { (&acts.wck, &acts.wcv) } else { (&l.kcache, &l.vcache) };
                let ps = gpu.pipe(SCORES_SPV, 7, 44)?;
                gpu.bind(&ps, &[&acts.dqc, kb, &acts.drc, &l.rel_bias, &scores, &part, skr]);
                let (pv, pf) = if v3 {
                    let side = l.v3data.as_ref().expect("v3 side");
                    let pv = gpu.pipe(V3_VSUM_SPV, 5, 40)?;
                    gpu.bind(&pv, &[&scores, vb, &stats, &vpart, side]);
                    let pf = gpu.pipe(V3_FUSED_SPV, 9, 60)?;
                    gpu.bind(&pf, &[&acts.dqc, kb, vb, &acts.drc, &l.rel_bias, &vpart, &cstat,
                        side, wsel.as_ref().unwrap()]);
                    (pv, pf)
                } else {
                    let pv = gpu.pipe(VSUM_SPV, 5, 28)?;
                    gpu.bind(&pv, &[&scores, vb, &stats, &vpart, svr]);
                    let pf = gpu.pipe(FUSED_SPV, 7, 44)?;
                    gpu.bind(&pf, &[&acts.dqc, kb, vb, &acts.drc, &l.rel_bias, &vpart, &cstat]);
                    (pv, pf)
                };
                if v3 {
                    let side = l.v3data.as_ref().unwrap();
                    let vr = gpu.pipe(V3_VSUM_RED_SPV, 4, 12)?;
                    gpu.bind(&vr, &[&vpart, &stats, &acts.dattn, side]);
                    let fr = gpu.pipe(V3_FUSED_RED_SPV, 5, 12)?;
                    gpu.bind(&fr, &[&vpart, &cstat, &acts.dsink, &acts.dattn, side]);
                    v3_vred.push(Some(vr));
                    v3_fred.push(Some(fr));
                    let pp = gpu.pipe(V3_PLANE_SPV, 4, 40)?;
                    gpu.bind(&pp, &[&scores, side, &vpart, &stats]);
                    v3_plane.push(Some(pp));
                } else {
                    v3_vred.push(None);
                    v3_fred.push(None);
                    v3_plane.push(None);
                }
                per_layer.push(Some((ps, pv)));
                fused_layer.push(Some(pf));
                sink_k.push(sk); sink_v.push(sv); sink_p.push(if v3 { 0 } else { sp });
            }
            eprintln!("  two-pass attention{}: scores {:.1} MB, blocks {}, chunks {}, v3 {}",
                if swa { " (swa window)" } else { "" },
                (NH * max_keys * 4) as f64 / 1e6, n_blocks_max, n_chunks_max, v3);
            Ok(Self { scores, part, stats, vpart, cstat, p_stats, p_sred, p_vred, p_fred,
                swa, win: None, per_layer, fused_layer, v3_vred, v3_fred, v3_plane,
                v3, v3_keycap, v3_noff, wsel, sink_k, sink_v, sink_p, sink_dummy,
                max_keys, n_blocks_max, n_chunks_max })
        }

        fn dispatch(&self, gpu: &Gpu, cmd: vk::CommandBuffer, li: usize, q0: usize, n_keys: usize) {
            let Some((ps, pv)) = self.per_layer[li].as_ref() else { return };
            let n_keys = if self.swa { n_keys.min(1024) } else { n_keys };
            let (qpos, tau) = if self.swa {
                ((n_keys.max(1) - 1) as u32, 1.0f32)
            } else {
                (q0 as u32, tau_of(q0, TAU_ALPHA) as f32)
            };
            let n_blocks = (n_keys + 255) / 256;
            let n_chunks = (n_keys + ATTN_CHUNK - 1) / ATTN_CHUNK;
            let sp = ScorePush {
                n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                n_heads: NH as u32, n_kv_heads: NKV as u32, hd: HD as u32,
                extent: EXTENT, scale: 1.0 / (HD as f32).sqrt(),
                tau, query_pos: qpos, n_rep: 3, sink_keys: self.sink_p[li],
            };
            gpu.dispatch(cmd, ps, bytemuck::bytes_of(&sp), (((n_keys + 255) / 256) as u32, NKV as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_sred,
                bytemuck::bytes_of(&StatsRedPush { n_blocks: n_blocks as u32, n_heads: NH as u32 }),
                (NH as u32, 1, 1));
            gpu.barrier(cmd);
            let kb_abs = if self.swa { (q0 + 1).saturating_sub(n_keys) as u32 } else { 0 };
            let vs = VSumPush { n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                n_kv_heads: NKV as u32, hd: HD as u32, chunk_keys: ATTN_CHUNK as u32, n_chunks: n_chunks as u32,
                sink_keys: self.sink_p[li] };
            let vs3 = VSumV3Push { n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                n_kv_heads: NKV as u32, hd: HD as u32, chunk_keys: ATTN_CHUNK as u32,
                n_chunks: n_chunks as u32, key_base_abs: kb_abs,
                v3_keycap: self.v3_keycap, v3_noff: self.v3_noff, window: if self.swa { 1 } else { 0 } };
            gpu.dispatch(cmd, pv, if self.v3 { bytemuck::bytes_of(&vs3) } else { bytemuck::bytes_of(&vs) },
                (4u32, n_chunks as u32, 1));
            gpu.barrier(cmd);
            if self.v3 {
                let pp3 = V3PlanePush { n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                    n_kv_heads: NKV as u32, hd: HD as u32, chunk_keys: ATTN_CHUNK as u32,
                    n_chunks: n_chunks as u32, key_base_abs: kb_abs,
                    v3_keycap: self.v3_keycap, v3_noff: self.v3_noff,
                    window: if self.swa { 1 } else { 0 } };
                gpu.dispatch(cmd, self.v3_plane[li].as_ref().unwrap(), bytemuck::bytes_of(&pp3),
                    (NKV as u32, n_chunks as u32, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, self.v3_vred[li].as_ref().unwrap(),
                    bytemuck::bytes_of(&VRedPush { n_chunks: n_chunks as u32, n_kv_heads: NKV as u32, hd: HD as u32 }),
                    ((((NH * HD) + 127) / 128) as u32, 1, 1));
            } else {
                gpu.dispatch(cmd, &self.p_vred,
                    bytemuck::bytes_of(&VRedPush { n_chunks: n_chunks as u32, n_kv_heads: NKV as u32, hd: HD as u32 }),
                    ((((NH * HD) + 255) / 256) as u32, 1, 1));
            }
            gpu.barrier(cmd);
        }

        /// One pass over K and V with no score plane: attn_fused + reduce.
        /// Saves the 48.1 MB score write and the 48.1 MB read per visit, and
        /// two dispatches + two barriers per visit.
        fn dispatch_fused(&self, gpu: &Gpu, cmd: vk::CommandBuffer, li: usize, q0: usize, n_keys: usize) {
            // The two-pass path carries the sparse key plane in v3_plane; the
            // fused in-kernel copy is not used until it is A/B-validated.
            if self.v3 { self.dispatch(gpu, cmd, li, q0, n_keys); return; }
            // The sink sidecar is wired into the two-pass kernels only.
            if self.sink_p.iter().any(|&p| p > 0) { self.dispatch(gpu, cmd, li, q0, n_keys); return; }
            let Some(pf) = self.fused_layer[li].as_ref() else { return };
            let n_keys = if self.swa { n_keys.min(1024) } else { n_keys };
            let (qpos, tau) = if self.swa {
                ((n_keys.max(1) - 1) as u32, 1.0f32)
            } else {
                (q0 as u32, tau_of(q0, TAU_ALPHA) as f32)
            };
            let n_chunks = (n_keys + FUSED_CHUNK - 1) / FUSED_CHUNK;
            let fp = FusedPush {
                n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                n_kv_heads: NKV as u32, hd: HD as u32, extent: EXTENT,
                chunk_keys: FUSED_CHUNK as u32, n_chunks: n_chunks as u32,
                scale: 1.0 / (HD as f32).sqrt(), tau, query_pos: qpos, mode: 0,
            };
            let kb_abs = if self.swa { (q0 + 1).saturating_sub(n_keys) as u32 } else { 0 };
            let fp3 = FusedV3Push {
                n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                n_kv_heads: NKV as u32, hd: HD as u32, extent: EXTENT,
                chunk_keys: FUSED_CHUNK as u32, n_chunks: n_chunks as u32,
                scale: 1.0 / (HD as f32).sqrt(), tau, query_pos: qpos, mode: 0,
                key_base_abs: kb_abs, v3_keycap: self.v3_keycap, v3_noff: self.v3_noff, window: if self.swa { 1 } else { 0 },
            };
            gpu.dispatch(cmd, pf, if self.v3 { bytemuck::bytes_of(&fp3) } else { bytemuck::bytes_of(&fp) },
                ((NKV / 4) as u32, n_chunks as u32, 1));
            gpu.barrier(cmd);
            if self.v3 {
                gpu.dispatch(cmd, self.v3_fred[li].as_ref().unwrap(),
                    bytemuck::bytes_of(&FusedRedPush { n_chunks: n_chunks as u32, n_kv_heads: NKV as u32, hd: HD as u32 }),
                    ((((NH * HD) + 127) / 128) as u32, 1, 1));
            } else {
                gpu.dispatch(cmd, &self.p_fred,
                    bytemuck::bytes_of(&FusedRedPush { n_chunks: n_chunks as u32, n_kv_heads: NKV as u32, hd: HD as u32 }),
                    ((((NH * HD) + 255) / 256) as u32, 1, 1));
            }
            gpu.barrier(cmd);
        }
    }

    // ---------------------------------------------------------------- sparse KV (--sel-gpu)

    // The measured pieces, wired together (docs/kv-sparse-engine.md):
    //   selector kernel pq_scan         4.31-4.34 ms / 8 layers at 500K
    //   indirect read in place          90 GB/s interleaved, 60 GB/s on planes
    //   tail vector (kbar, vbar, count) lambda 1.4, one per head per layer
    // The dense path stays the reference; this path is opt-in and never selected
    // by default.
    const SEL_ENC_SPV: &[u8] = include_bytes!("../../shaders/pq_encode.spv");
    const SEL_LUT_SPV: &[u8] = include_bytes!("../../shaders/pq_lut.spv");
    const SEL_THR_SPV: &[u8] = include_bytes!("../../shaders/pq_thresh_eng.spv");
    const SEL_SCAN_SPV: &[u8] = include_bytes!("../../shaders/pq_scan_eng.spv");
    const SEL_ATTN_SPV: &[u8] = include_bytes!("../../shaders/attn_sel.spv");
    const SEL_TAIL_SPV: &[u8] = include_bytes!("../../shaders/tail_sel.spv");
    const SEL_SUM_SPV: &[u8] = include_bytes!("../../shaders/kv_rowsum.spv");
    const SEL_NSPLIT: usize = 8;
    const SEL_KSUB: usize = 256;
    const SEL_SDIM: usize = 16;
    const SEL_CHUNK: usize = 2048;
    const SEL_S0: usize = 4;          // forced sink keys
    const SEL_RECENT: usize = 1024;   // forced recent window (the bias ramp)
    const SEL_FRAC_DEFAULT: f32 = 0.055;
    const SEL_LAMBDA_DEFAULT: f32 = 1.4;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SelEncPush { max_keys: u32, row0: u32, n_rows: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SelLutPush { n_split: u32, ksub: u32, dim: u32, hd: u32, scale: f32, qbase: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SelThrPush {
        n_keys: u32, nmax: u32, n_heads: u32, stride: u32,
        frac: f32, qpos: u32, s0: u32, r0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SelScanPush {
        n_keys: u32, nmax: u32, n_heads: u32, n_chunks: u32,
        qpos: u32, s0: u32, r0: u32, mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SelAttnPush {
        n_keys: u32, max_keys: u32, n_kv_heads: u32, hd: u32,
        extent: u32, chunk_keys: u32, n_chunks: u32, n_out: u32,
        scale: f32, tau: f32, query_pos: u32, s0: u32, r0: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SelTailPush {
        n_keys: u32, n_chunks: u32, n_out: u32, s0: u32, r0: u32,
        scale: f32, tau: f32, lambda: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SelSumPush { max_keys: u32, n_keys: u32 }

    // ---- the per-layer sketch fit (CPU, once per checkpoint, cached) ----

    fn sel_jacobi(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut v = vec![0.0f64; n * n];
        for i in 0..n { v[i * n + i] = 1.0; }
        for _sweep in 0..24 {
            let mut off = 0.0f64;
            for p in 0..n { for q in p + 1..n { off += a[p * n + q] * a[p * n + q]; } }
            if off < 1e-24 { break; }
            for p in 0..n {
                for q in p + 1..n {
                    let apq = a[p * n + q];
                    if apq.abs() < 1e-30 { continue; }
                    let app = a[p * n + p];
                    let aqq = a[q * n + q];
                    let theta = 0.5 * (aqq - app) / apq;
                    let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let c = 1.0 / (t * t + 1.0).sqrt();
                    let s = t * c;
                    for k in 0..n {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        a[k * n + p] = c * akp - s * akq;
                        a[k * n + q] = s * akp + c * akq;
                    }
                    for k in 0..n {
                        let apk = a[p * n + k];
                        let aqk = a[q * n + k];
                        a[p * n + k] = c * apk - s * aqk;
                        a[q * n + k] = s * apk + c * aqk;
                    }
                    for k in 0..n {
                        let vkp = v[k * n + p];
                        let vkq = v[k * n + q];
                        v[k * n + p] = c * vkp - s * vkq;
                        v[k * n + q] = s * vkp + c * vkq;
                    }
                }
            }
        }
        let vals: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
        (vals, v)
    }

    fn sel_matvec(m: &[f64], n: usize, x: &[f32], out: &mut [f32]) {
        for i in 0..n {
            let mut s = 0.0f64;
            let row = &m[i * n..i * n + n];
            for k in 0..n { s += row[k] * x[k] as f64; }
            out[i] = s as f32;
        }
    }

    /// Deterministic k-means, the analyzer's initialisation (attn-refine
    /// `train_pq`) so the engine's codebook is the same family that measured
    /// 4.412% on the dump.
    fn sel_train_pq(pts: &[f32], n: usize, iters: usize) -> Vec<f32> {
        let dim = SEL_SDIM;
        let ksub = SEL_KSUB;
        let mut cent = vec![0.0f32; SEL_NSPLIT * ksub * dim];
        let mut sum = vec![0.0f32; ksub * dim];
        let mut cnt = vec![0u32; ksub];
        for s in 0..SEL_NSPLIT {
            let off = s * dim;
            let cb = &mut cent[s * ksub * dim..][..ksub * dim];
            for c in 0..ksub {
                let p = (c * 7919 + 13) % n;
                cb[c * dim..c * dim + dim].copy_from_slice(&pts[p * 128 + off..p * 128 + off + dim]);
            }
            for _ in 0..iters {
                for x in sum.iter_mut() { *x = 0.0; }
                for c in cnt.iter_mut() { *c = 0; }
                for p in 0..n {
                    let pt = &pts[p * 128 + off..p * 128 + off + dim];
                    let mut best = 0usize;
                    let mut bd = f32::INFINITY;
                    for c in 0..ksub {
                        let cv = &cb[c * dim..c * dim + dim];
                        let mut acc = 0.0f32;
                        for d in 0..dim {
                            let t = pt[d] - cv[d];
                            acc += t * t;
                        }
                        if acc < bd { bd = acc; best = c; }
                    }
                    cnt[best] += 1;
                    let sv = &mut sum[best * dim..best * dim + dim];
                    for d in 0..dim { sv[d] += pt[d]; }
                }
                for c in 0..ksub {
                    if cnt[c] > 0 {
                        let inv = 1.0 / cnt[c] as f32;
                        for d in 0..dim { cb[c * dim + d] = sum[c * dim + d] * inv; }
                    }
                }
            }
        }
        cent
    }

    /// What one KV head's whitening looks like, kept for the fit log. The
    /// spectrum is the evidence for or against "the whitening is the defect".
    struct SelSpec {
        trace: f64,
        lmax: f64,
        lmin: f64,
        cond: f64,
        top1: f64,
        top10: f64,
        diag_ratio: f64,
        clipped: usize,
        vals: Vec<f64>,
    }

    /// One KV head: whitening (Sigma^+1/2 for keys, ^-1/2 for the query) then
    /// pq88w on the centred whitened keys. Both sides commute, so
    /// q_w . k_w = q . k exactly and only the quantiser's residual metric changes.
    ///
    /// `sig` selects the metric. `Some(Sigma_q)` is the measured recipe: the
    /// query second moment, E[q q^T], uncentred, summed over the three query
    /// heads of this KV head — this is what `attn-select2` fitted and what
    /// measured 4.412% on the dump. `None` is the pre-2026-11-30 engine default
    /// (the key covariance), kept so the two can be A/B'd on one binary.
    fn sel_fit_head(src: &[f32], ns: usize, sig: Option<&[f64]>) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, SelSpec) {
        let mut mu_k = vec![0.0f64; 128];
        for j in 0..ns { for d in 0..128 { mu_k[d] += src[j * 128 + d] as f64; } }
        for d in 0..128 { mu_k[d] /= ns as f64; }
        let mut metric = if let Some(s) = sig {
            s.to_vec()
        } else {
            let mut cov = vec![0.0f64; 128 * 128];
            let mut x = vec![0.0f64; 128];
            for j in 0..ns {
                for d in 0..128 { x[d] = src[j * 128 + d] as f64 - mu_k[d]; }
                for a in 0..128 {
                    let xa = x[a];
                    if xa == 0.0 { continue; }
                    for b in a..128 { cov[a * 128 + b] += xa * x[b]; }
                }
            }
            for a in 0..128 {
                for b in a..128 {
                    let v = cov[a * 128 + b] / ns as f64;
                    cov[a * 128 + b] = v;
                    cov[b * 128 + a] = v;
                }
            }
            cov
        };
        let diag: Vec<f64> = (0..128).map(|i| metric[i * 128 + i]).collect();
        let dmax = diag.iter().cloned().fold(0.0f64, f64::max).max(1e-30);
        let dmin = diag.iter().cloned().fold(f64::INFINITY, f64::min).max(1e-30);
        let diag_ratio = dmax / dmin;
        let diag_trace: f64 = diag.iter().sum();
        let (vals, v) = sel_jacobi(&mut metric, 128);
        let lmax = vals.iter().cloned().fold(0.0f64, f64::max).max(1e-12);
        let l10 = lmax * 1e-4;
        let mut clipped = 0usize;
        let vals: Vec<f64> = vals.iter().map(|&x| {
            if x < l10 { clipped += 1; x.max(l10) } else { x }
        }).collect();
        let spec = {
            let mut s: Vec<f64> = vals.clone();
            s.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let trace: f64 = s.iter().sum::<f64>().max(1e-30);
            SelSpec {
                trace: diag_trace,
                lmax: s[0],
                lmin: s[127],
                cond: s[0] / s[127].max(1e-30),
                top1: s[0] / trace,
                top10: s.iter().take(10).sum::<f64>() / trace,
                diag_ratio,
                clipped,
                vals: vals.clone(),
            }
        };
        let mut wq = vec![0.0f64; 128 * 128];
        let mut wk = vec![0.0f64; 128 * 128];
        for i in 0..128 {
            for j in 0..128 {
                let mut a = 0.0f64;
                let mut b = 0.0f64;
                for k in 0..128 {
                    let vik = v[i * 128 + k];
                    let vjk = v[j * 128 + k];
                    a += vik * vjk / vals[k].sqrt();
                    b += vik * vjk * vals[k].sqrt();
                }
                wq[i * 128 + j] = a;
                wk[i * 128 + j] = b;
            }
        }
        // mu_w = wk @ mu_k, and the codes are on wk @ (k - mu_k)
        let mu_k32: Vec<f32> = mu_k.iter().map(|&x| x as f32).collect();
        let mut mu_w = vec![0.0f32; 128];
        sel_matvec(&wk, 128, &mu_k32, &mut mu_w);
        let mut pts = vec![0.0f32; ns * 128];
        let mut tmp = vec![0.0f32; 128];
        for j in 0..ns {
            for d in 0..128 { tmp[d] = src[j * 128 + d] - mu_k32[d]; }
            let mut o = vec![0.0f32; 128];
            sel_matvec(&wk, 128, &tmp, &mut o);
            pts[j * 128..j * 128 + 128].copy_from_slice(&o);
        }
        let cent = sel_train_pq(&pts, ns, 6);
        let wq32: Vec<f32> = wq.iter().map(|&x| x as f32).collect();
        let wk32: Vec<f32> = wk.iter().map(|&x| x as f32).collect();
        (wq32, wk32, cent, mu_w, spec)
    }

    struct SelFit {
        wq: Vec<f32>,
        wkey: Vec<f32>,
        cent: Vec<f32>,
        mu: Vec<f32>,
    }

    fn sel_fit_layer(dec: &[f32], ns: usize, qsig: Option<&[Vec<f64>]>) -> (SelFit, Vec<SelSpec>) {
        let mut wq = vec![0.0f32; NKV * 128 * 128];
        let mut wkey = vec![0.0f32; NKV * 128 * 128];
        let mut cent = vec![0.0f32; NKV * SEL_NSPLIT * SEL_KSUB * SEL_SDIM];
        let mut mu = vec![0.0f32; NKV * 128];
        let mut specs = Vec::new();
        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for h in 0..NKV {
                let src = &dec[h * ns * 128..(h + 1) * ns * 128];
                let sig = qsig.map(|q| q[h].as_slice());
                hs.push(s.spawn(move || sel_fit_head(src, ns, sig)));
            }
            for (h, j) in hs.into_iter().enumerate() {
                let (a, b, c, d, spec) = j.join().unwrap();
                wq[h * 16384..][..16384].copy_from_slice(&a);
                wkey[h * 16384..][..16384].copy_from_slice(&b);
                let cn = SEL_NSPLIT * SEL_KSUB * SEL_SDIM;
                cent[h * cn..][..cn].copy_from_slice(&c);
                mu[h * 128..][..128].copy_from_slice(&d);
                specs.push(spec);
            }
        });
        (SelFit { wq, wkey, cent, mu }, specs)
    }

    /// SLFIT2 carries the metric and the query count, so a Sigma_k cache can
    /// never be loaded as a Sigma_q fit. SLFIT1 (metric 0 only) still loads.
    fn sel_fit_save(path: &Path, f: &SelFit, metric: u32, nq: usize) -> Result<()> {
        let mut b = Vec::with_capacity(f.wq.len() * 4 * 2 + f.cent.len() * 4 + f.mu.len() * 4 + 24);
        b.extend_from_slice(b"SLFIT2\0\0");
        b.extend_from_slice(&(NKV as u32).to_le_bytes());
        b.extend_from_slice(&(SEL_NSPLIT as u32).to_le_bytes());
        b.extend_from_slice(&metric.to_le_bytes());
        b.extend_from_slice(&(nq as u32).to_le_bytes());
        for v in [&f.wq, &f.wkey, &f.cent, &f.mu] {
            for &x in v.iter() { b.extend_from_slice(&x.to_le_bytes()); }
        }
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        fs::write(path, &b)?;
        Ok(())
    }

    fn sel_fit_load(path: &Path, metric: u32) -> Option<SelFit> {
        let b = fs::read(path).ok()?;
        if b.len() < 24 { return None; }
        let mut o = 24usize;
        if &b[0..8] == b"SLFIT1\0\0" {
            if metric != 0 { return None; }
            o = 16;
        } else if &b[0..8] == b"SLFIT2\0\0" {
            let m = u32::from_le_bytes(b[16..20].try_into().ok()?);
            if m != metric { return None; }
        } else { return None; }
        let cn = SEL_NSPLIT * SEL_KSUB * SEL_SDIM;
        let want = o + (NKV * 16384 * 2 + NKV * cn + NKV * 128) * 4;
        if b.len() != want { return None; }
        let mut take = |n: usize| -> Vec<f32> {
            let v = b[o..o + n * 4].chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            o += n * 4;
            v
        };
        let wq = take(NKV * 16384);
        let wkey = take(NKV * 16384);
        let cent = take(NKV * cn);
        let mu = take(NKV * 128);
        Some(SelFit { wq, wkey, cent, mu })
    }

    // ---- the reference-query pass: dumped dqc -> Sigma_q per KV head ----

    /// `INKLING_QDUMP=<file>` from serve-500k's `--qdump` run:
    ///   "QDMP1\0\0", u32 n_slots, u32 nh, u32 hd, u32 n_tok,
    ///   n_slots x u32 layer, then n_tok x n_slots x nh x hd f32.
    /// One record per *visit*, not per layer: a global layer is visited once per
    /// pass and each pass has its own hidden state, so both queries are real.
    struct QDump {
        n_slots: usize,
        nh: usize,
        hd: usize,
        layer: Vec<usize>,
        data: Vec<f32>,
    }

    fn qdump_load(path: &Path) -> Result<QDump> {
        let b = fs::read(path)?;
        if b.len() < 24 || &b[0..8] != b"QDMP1\0\0\0" { bail!("{}: not a QDMP1 file", path.display()); }
        let g = |i: usize| u32::from_le_bytes(b[8 + i * 4..12 + i * 4].try_into().unwrap()) as usize;
        let (n_slots, nh, hd, n_tok) = (g(0), g(1), g(2), g(3));
        if nh != NH || hd != HD || n_slots == 0 { bail!("{}: shape {nh}x{hd} slots {n_slots}", path.display()); }
        let ho = 24 + n_slots * 4;
        if b.len() != ho + n_tok * n_slots * nh * hd * 4 { bail!("{}: size mismatch", path.display()); }
        let layer: Vec<usize> = (0..n_slots)
            .map(|i| u32::from_le_bytes(b[24 + i * 4..28 + i * 4].try_into().unwrap()) as usize)
            .collect();
        let data: Vec<f32> = b[ho..].chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(QDump { n_slots, nh, hd, layer, data })
    }

    /// Sigma_q[kv] = (1/nq) sum over the three query heads of kv and every
    /// dumped visit of `layer` of q q^T, uncentred - exactly `attn-select2`'s
    /// fit. Returns the per-KV-head matrices and the number of query rows each
    /// head contributed. `skip` excludes held-out query tokens so a fit and
    /// its audit cannot share a token.
    fn q_sigma(d: &QDump, layer: usize, skip: &std::collections::HashSet<usize>) -> (Vec<Vec<f64>>, usize) {
        let mut sig = vec![vec![0.0f64; 128 * 128]; NKV];
        let mut nq = 0usize;
        let slots: Vec<usize> = (0..d.n_slots).filter(|&s| d.layer[s] == layer).collect();
        let ntok = d.data.len() / (d.n_slots * d.nh * d.hd);
        for t in 0..ntok {
            if skip.contains(&t) { continue; }
            for &s in &slots {
                let base = ((t * d.n_slots + s) * d.nh) * d.hd;
                for kv in 0..NKV {
                    for j in 0..3usize {
                        let h = kv * 3 + j;
                        let q = &d.data[base + h * d.hd..base + h * d.hd + d.hd];
                        let sp = &mut sig[kv];
                        for a in 0..128 {
                            let qa = q[a] as f64;
                            if qa == 0.0 { continue; }
                            for b in a..128 { sp[a * 128 + b] += qa * q[b] as f64; }
                        }
                    }
                }
                nq += 3;
            }
        }
        // symmetrise and normalise
        for sp in sig.iter_mut() {
            for a in 0..128 {
                for b in a..128 {
                    let v = sp[a * 128 + b] / nq.max(1) as f64;
                    sp[a * 128 + b] = v;
                    sp[b * 128 + a] = v;
                }
            }
        }
        (sig, nq)
    }

    fn qspec_save(path: &Path, tag: &str, li: usize, specs: &[SelSpec], nq: usize) -> Result<()> {
        let mut s = String::from("kv,nq,lmax,lmin,cond,top1,top10,diag_ratio,clipped,eig0..eig127\n");
        for (kv, sp) in specs.iter().enumerate() {
            s.push_str(&format!("{kv},{nq},{:.6e},{:.6e},{:.1},{:.6},{:.6},{:.3},{},", sp.lmax,
                sp.lmin, sp.cond, sp.top1, sp.top10, sp.diag_ratio, sp.clipped));
            for (i, v) in sp.vals.iter().enumerate() {
                if i > 0 { s.push(','); }
                s.push_str(&format!("{v:.6e}"));
            }
            s.push('\n');
        }
        if let Some(p) = path.parent() { fs::create_dir_all(p)?; }
        fs::write(path, s)?;
        let _ = tag;
        Ok(())
    }

    /// Load the analyzer's fitted pq88w codebook (RFQP2, attn-refine) as an
    /// engine fit. `whiten` in that file is the query side (V L^-1/2 V^T), so the
    /// key side is its inverse, which is what the encode kernel needs. This is
    /// the A/B that decides whether the engine's own fit is the weak link.
    fn sel_load_pqfile(path: &Path) -> Option<SelFit> {
        let b = fs::read(path).ok()?;
        if b.len() < 20 || &b[0..8] != b"RFQP2\0\0\0" { return None; }
        let bits = u32::from_le_bytes(b[16..20].try_into().unwrap());
        if bits != 8 { return None; }
        let mut o = 20usize;
        let cn = SEL_NSPLIT * SEL_KSUB * SEL_SDIM;
        let mut wq = vec![0.0f32; NKV * 16384];
        let mut wkey = vec![0.0f32; NKV * 16384];
        let mut a = vec![0.0f64; 128 * 128];
        let mut inv = vec![0.0f64; 128 * 128];
        for kv in 0..NKV {
            for i in 0..128 * 128 {
                a[i] = f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
                o += 8;
            }
            // gauss-jordan with a ridge: whiten is SPD by construction
            inv.iter_mut().for_each(|x| *x = 0.0);
            for i in 0..128 { inv[i * 128 + i] = 1.0; }
            let mut m = a.clone();
            for i in 0..128 { m[i * 128 + i] += 1e-6; }
            for c in 0..128usize {
                let mut piv = c;
                for r in c + 1..128 {
                    if m[r * 128 + c].abs() > m[piv * 128 + c].abs() { piv = r; }
                }
                if piv != c {
                    for k in 0..128 {
                        m.swap(c * 128 + k, piv * 128 + k);
                        inv.swap(c * 128 + k, piv * 128 + k);
                    }
                }
                let d = m[c * 128 + c];
                if d.abs() < 1e-18 { return None; }
                for k in 0..128 { m[c * 128 + k] /= d; inv[c * 128 + k] /= d; }
                for r in 0..128usize {
                    if r == c { continue; }
                    let f = m[r * 128 + c];
                    if f == 0.0 { continue; }
                    for k in 0..128 {
                        m[r * 128 + k] -= f * m[c * 128 + k];
                        inv[r * 128 + k] -= f * inv[c * 128 + k];
                    }
                }
            }
            for i in 0..128 * 128 {
                wq[kv * 16384 + i] = a[i] as f32;
                wkey[kv * 16384 + i] = inv[i] as f32;
            }
        }
        let mut mu = vec![0.0f32; NKV * 128];
        for kv in 0..NKV {
            for d in 0..128 {
                mu[kv * 128 + d] = f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                o += 4;
            }
        }
        let mut cent = vec![0.0f32; NKV * cn];
        for kv in 0..NKV {
            for c in 0..cn {
                cent[kv * cn + c] = f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
                o += 4;
            }
        }
        Some(SelFit { wq, wkey, cent, mu })
    }

    /// Decode one q4 key row (80 B, the attn_fused4 layout) to f32.
    fn sel_deq_row(row: &[u8], out: &mut [f32]) {
        for b in 0..4usize {
            let o = b * 20;
            let d = half_val(u16::from_le_bytes([row[o], row[o + 1]]));
            for j in 0..16usize {
                let bi = match j {
                    0..=1 => 2 + j,
                    2..=5 => 4 + (j - 2),
                    6..=9 => 8 + (j - 6),
                    10..=13 => 12 + (j - 10),
                    _ => 16 + (j - 14),
                };
                let byte = row[o + bi];
                out[b * 32 + j] = d * ((byte & 15) as i32 - 8) as f32;
                out[b * 32 + j + 16] = d * ((byte >> 4) as i32 - 8) as f32;
            }
        }
    }

    fn half_val(h: u16) -> f32 {
        let s = (h >> 15) as u32;
        let e = ((h >> 10) & 0x1f) as u32;
        let m = (h & 0x3ff) as u32;
        let bits = if e == 0 {
            if m == 0 { s << 31 } else {
                let mut e2 = 127 - 15 + 1;
                let mut m2 = m;
                while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
                (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
            }
        } else if e == 31 { (s << 31) | (0xff << 23) | (m << 13) }
        else { (s << 31) | ((e + 127 - 15) << 23) | (m << 13) };
        f32::from_bits(bits)
    }

    struct SelLayer {
        codes: Buf,
        wq: Buf,
        wkey: Buf,
        cent: Buf,
        mu: Buf,
        bias: Buf,
        kt: Buf,
        vt: Buf,
        p_enc: Pipe,
        p_lut: Pipe,
        p_thr: Pipe,
        p_scan: Pipe,
        p_attn: Pipe,
        p_tail: Pipe,
        encoded: std::cell::Cell<usize>,
    }

    struct SelState {
        layers: Vec<Option<Box<SelLayer>>>,
        lut: Buf,
        thr: Buf,
        sel: Buf,
        cnt: Buf,
        ks: Buf,
        vs: Buf,
        acc: Buf,
        cst: Buf,
        p_red: Pipe,
        max_keys: usize,
        frac: f32,
        lambda: f32,
        scan_mask: u32,
        /// host mirror of the selection, for --sel-audit
        audit: std::cell::RefCell<Option<Vec<u32>>>,
    }

    impl SelState {
        fn new(gpu: &Gpu, chain: &Chain, max_keys: usize, frac: f32, lambda: f32) -> Result<Self> {
            let n_chunks_max = max_keys.div_ceil(SEL_CHUNK);
            let nrec = n_chunks_max + 2;
            let lut = buf(gpu, (NH * (SEL_NSPLIT * SEL_KSUB + 1) * 4) as u64)?;
            let thr = buf(gpu, (NH * 4) as u64)?;
            let sel = buf(gpu, (NKV * n_chunks_max * SEL_CHUNK * 4) as u64)?;
            let cnt = buf(gpu, (NKV * n_chunks_max * 4) as u64)?;
            let cn = (SEL_NSPLIT * SEL_KSUB * SEL_SDIM) as u64;
            let mut layers: Vec<Option<Box<SelLayer>>> = Vec::new();
            let mut ks = None;
            let mut vs = None;
            let mut acc = None;
            let mut cst = None;
            for l in &chain.layers {
                if l.is_swa { layers.push(None); continue; }
                let codes = buf(gpu, (NKV * max_keys * 8) as u64)?;
                let wq = buf(gpu, (NKV * 128 * 128 * 4) as u64)?;
                let wkey = buf(gpu, (NKV * 128 * 128 * 4) as u64)?;
                let cent = buf(gpu, (NKV as u64) * cn * 4)?;
                let mu = buf(gpu, (NKV * 128 * 4) as u64)?;
                let bias = buf(gpu, (NH * 1025 * 4) as u64)?;
                let kt = buf(gpu, (NKV * 128 * 4) as u64)?;
                let vt = buf(gpu, (NKV * 128 * 4) as u64)?;
                if ks.is_none() {
                    ks = Some(buf(gpu, (NKV * nrec * 128 * 4) as u64)?);
                    vs = Some(buf(gpu, (NKV * nrec * 128 * 4) as u64)?);
                    acc = Some(buf(gpu, (NKV * nrec * 3 * 128 * 4) as u64)?);
                    cst = Some(buf(gpu, (NKV * nrec * 6 * 4) as u64)?);
                }
                let ks_b = ks.as_ref().unwrap();
                let vs_b = vs.as_ref().unwrap();
                let acc_b = acc.as_ref().unwrap();
                let cst_b = cst.as_ref().unwrap();
                let p_enc = gpu.pipe(SEL_ENC_SPV, 5, 12)?;
                gpu.bind(&p_enc, &[&l.kcache, &wkey, &cent, &mu, &codes]);
                let p_lut = gpu.pipe(SEL_LUT_SPV, 5, 24)?;
                gpu.bind(&p_lut, &[&chain.acts.dqc, &wq, &cent, &mu, &lut]);
                let p_thr = gpu.pipe(SEL_THR_SPV, 4, 32)?;
                gpu.bind(&p_thr, &[&codes, &lut, &bias, &thr]);
                let p_scan = gpu.pipe(SEL_SCAN_SPV, 6, 32)?;
                gpu.bind(&p_scan, &[&codes, &lut, &bias, &thr, &sel, &cnt]);
                let p_attn = gpu.pipe(SEL_ATTN_SPV, 11, 52)?;
                gpu.bind(&p_attn, &[&chain.acts.dqc, &l.kcache, &l.vcache, &chain.acts.drc,
                    &l.rel_bias, &sel, &cnt, acc_b, cst_b, ks_b, vs_b]);
                let p_tail = gpu.pipe(SEL_TAIL_SPV, 9, 32)?;
                gpu.bind(&p_tail, &[&chain.acts.dqc, ks_b, vs_b, &cnt, &kt, &vt, &bias, acc_b, cst_b]);
                layers.push(Some(Box::new(SelLayer {
                    codes, wq, wkey, cent, mu, bias, kt, vt,
                    p_enc, p_lut, p_thr, p_scan, p_attn, p_tail,
                    encoded: std::cell::Cell::new(0),
                })));
            }
            let ks = ks.unwrap();
            let vs = vs.unwrap();
            let acc = acc.unwrap();
            let cst = cst.unwrap();
            let p_red = gpu.pipe(FUSED_RED_SPV, 4, 12)?;
            gpu.bind(&p_red, &[&acc, &cst, &chain.acts.dsink, &chain.acts.dattn]);
            let scan_mask = if std::env::var("MODE").map(|m| m == "ballot" || m == "0").unwrap_or(false) { 0 } else { 1 };
            Ok(Self { layers, lut, thr, sel, cnt, ks, vs, acc, cst, p_red,
                max_keys, frac, lambda, scan_mask, audit: std::cell::RefCell::new(None) })
        }

        fn pool(&self, n_keys: usize) -> (u32, u32, u32) {
            let s0 = SEL_S0.min(n_keys);
            let r0 = n_keys.saturating_sub(SEL_RECENT).max(s0);
            let pool = (r0 - s0) as u32;
            let stride = ((pool + 4095) / 4096).max(64);
            (s0 as u32, r0 as u32, stride)
        }

        /// Drop the sketch above `from`; the question region is rewritten by
        /// every question (pos resets to ctx), so its codes must be rebuilt.
        fn invalidate(&self, from: usize) {
            for l in self.layers.iter().flatten() {
                if l.encoded.get() > from { l.encoded.set(from); }
            }
        }

        /// Fit the codebooks from the live K cache and build the sketch, the
        /// exact row sums and the distance-bias table. Runs once per checkpoint;
        /// the fit is cached on disk because it is the only CPU cost here.
        fn setup(&self, gpu: &Gpu, chain: &Chain, tag: &str, n_keys: usize,
                 cache: &Path, refit: bool) -> Result<()> {
            let t0 = Instant::now();
            let mut cache_hits = 0usize;
            // The reference-query pass: one dump, fitted once per layer.
            // Absent -> the historical Sigma_k fit, so the two metrics A/B on
            // the same binary and the same checkpoint.
            let qd = match std::env::var("INKLING_SEL_QDUMP") {
                Ok(p) => { let q = qdump_load(Path::new(&p))?;
                    eprintln!("  sel qdump {}: {} tokens x {} global visits, 3 rows per KV head per visit",
                        p, q.data.len() / (q.n_slots * q.nh * q.hd), q.n_slots);
                    Some(q) }
                Err(_) => None,
            };
            // The document-reading regime dump. With both dumps present the
            // metric is the mixture `alpha * Sigma_q(doc) + (1-alpha) *
            // Sigma_q(answer)`; the two regimes are near-orthogonal, so this
            // is a linear combination before the eigendecomposition, not a new
            // kernel. The answer dump is the reference-query pass; the document
            // dump is the 128-query 128K document dump.
            let qd_doc = match std::env::var("INKLING_SEL_QDUMP_DOC") {
                Ok(p) => { let q = qdump_load(Path::new(&p))?;
                    eprintln!("  sel qdump doc {}: {} document tokens x {} global visits",
                        p, q.data.len() / (q.n_slots * q.nh * q.hd), q.n_slots);
                    Some(q) }
                Err(_) => None,
            };
            if qd_doc.is_some() && qd.is_none() {
                bail!("INKLING_SEL_QDUMP_DOC is set but INKLING_SEL_QDUMP (answer dump) is not");
            }
            let skip = |var: &str| -> std::collections::HashSet<usize> {
                std::env::var(var).ok().map(|s| s.split(',')
                    .filter_map(|x| x.trim().parse::<usize>().ok()).collect())
                    .unwrap_or_default()
            };
            // Held-out tokens are excluded from the fit, not from the audit.
            let skip_ans = skip("INKLING_SEL_QDUMP_SKIP");
            let skip_doc = skip("INKLING_SEL_QDUMP_DOC_SKIP");
            let alpha: f64 = std::env::var("INKLING_SEL_ALPHA").ok()
                .and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.5).clamp(0.0, 1.0);
            let metric = if qd_doc.is_some() { 2u32 } else if qd.is_some() { 1u32 } else { 0u32 };
            if metric == 2 {
                eprintln!("  sel mixture: alpha {alpha:.4} * Sigma_q(doc) + {:.4} * Sigma_q(answer); skip answer {:?}, doc {:?}",
                    (1.0 - alpha), skip_ans, skip_doc);
            }
            for (li, l) in chain.layers.iter().enumerate() {
                if l.is_swa { continue; }
                let sl = self.layers[li].as_ref().unwrap();
                let suffix = match metric {
                    2 => format!("-mix{:04}", (alpha * 9999.0).round() as u32),
                    1 => "-q".to_string(),
                    _ => String::new(),
                };
                let path = cache.join(format!("{tag}-{n_keys}-L{li}{suffix}.bin"));
                let ext = std::env::var("INKLING_SEL_FIT_FILE").ok().map(PathBuf::from);
                let qfit = match (qd.as_ref(), qd_doc.as_ref()) {
                    (Some(qa), Some(qdoc)) => {
                        let (sa, na) = q_sigma(qa, li, &skip_ans);
                        let (sd, nd) = q_sigma(qdoc, li, &skip_doc);
                        // The document dump is layer 5 only. A layer with no
                        // doc rows must not fall to alpha=1 * 0 (a zero metric
                        // clips to 1e-12 and the whitening blows up): it keeps
                        // the answer metric, scaled. This is not a mixture, it
                        // is the one regime that layer has data for.
                        let (wa, wd) = match (na > 0, nd > 0) {
                            (true, true) => (1.0 - alpha, alpha),
                            (true, false) => (1.0, 0.0),
                            (false, true) => (0.0, 1.0),
                            (false, false) => bail!("layer {li}: no query rows in either dump"),
                        };
                        let mut sm = vec![vec![0.0f64; 128 * 128]; NKV];
                        for kv in 0..NKV {
                            for i in 0..128 * 128 {
                                sm[kv][i] = wd * sd[kv][i] + wa * sa[kv][i];
                            }
                        }
                        Some((sm, na + nd))
                    }
                    (Some(qa), None) => { let (s, n) = q_sigma(qa, li, &skip_ans); Some((s, n)) }
                    _ => None,
                };
                let qsig = qfit.as_ref().map(|(s, _)| s);
                let fit = if let Some(fp) = ext.as_ref() {
                    match sel_load_pqfile(fp) {
                        Some(f) => { if li == 5 { eprintln!("  sel L{li}: codebook from {} (A/B)", fp.display()); } f }
                        None => bail!("cannot parse {}", fp.display()),
                    }
                } else if !refit {
                    match sel_fit_load(&path, metric) { Some(f) => { cache_hits += 1; f } , None => self.fit_one(gpu, l, n_keys, &path, qfit.as_ref(), metric)? }
                } else { self.fit_one(gpu, l, n_keys, &path, qfit.as_ref(), metric)? };
                if let Some((_, nq)) = qfit.as_ref() {
                    let label = if metric == 2 { "Sigma_mix" } else { "Sigma_q" };
                    eprintln!("  sel L{li}: fit metric {label}, {nq} query rows per KV head (holds excluded)");
                }
                gpu.upload(&sl.wq, bytemuck::cast_slice(&fit.wq))?;
                gpu.upload(&sl.wkey, bytemuck::cast_slice(&fit.wkey))?;
                gpu.upload(&sl.cent, bytemuck::cast_slice(&fit.cent))?;
                gpu.upload(&sl.mu, bytemuck::cast_slice(&fit.mu))?;
                // distance bias: bias[head][dd] = r_bias[dd] . r[head]
                let rb = gpu.download(&l.rel_bias, (EXTENT as u64) * 16 * 4)?;
                let r = gpu.download(&chain.acts.drc, (NH * 16 * 4) as u64)?;
                let rbf = bytes_to_f32(&rb);
                let rf = bytes_to_f32(&r);
                let mut bias = vec![0.0f32; NH * 1025];
                for h in 0..NH {
                    for dd in 0..1025usize {
                        let d = dd.min(EXTENT as usize - 1);
                        let mut s = 0.0f32;
                        for j in 0..16 { s += rbf[d * 16 + j] * rf[h * 16 + j]; }
                        bias[h * 1025 + dd] = s;
                    }
                }
                gpu.upload(&sl.bias, bytemuck::cast_slice(&bias))?;
                // exact row sums over the whole cache, then the sketch
                let p_sum = gpu.pipe(SEL_SUM_SPV, 4, 8)?;
                gpu.bind(&p_sum, &[&l.kcache, &l.vcache, &sl.kt, &sl.vt]);
                gpu.run(|cmd| {
                    gpu.dispatch(cmd, &p_sum,
                        bytemuck::bytes_of(&SelSumPush { max_keys: self.max_keys as u32, n_keys: n_keys as u32 }),
                        (NKV as u32, 1, 1));
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &sl.p_enc,
                        bytemuck::bytes_of(&SelEncPush { max_keys: self.max_keys as u32, row0: 0, n_rows: n_keys as u32 }),
                        ((n_keys as u32 + 127) / 128, NKV as u32, 1));
                })?;
                sl.encoded.set(n_keys);
                eprintln!("  sel L{}: fit {} ({:.2} MB codes), kt/vt rowsum over {} keys",
                    li, if cache_hits > 0 { "cache" } else { "built" },
                    (NKV * n_keys * 8) as f64 / 1e6, n_keys);
            }
            eprintln!("  sel setup {:.1} s ({} fit cache hits), frac {} lambda {}",
                t0.elapsed().as_secs_f64(), cache_hits, self.frac, self.lambda);
            Ok(())
        }

        fn fit_one(&self, gpu: &Gpu, l: &LayerGpu, n_keys: usize, path: &Path,
                   qfit: Option<&(Vec<Vec<f64>>, usize)>, metric: u32) -> Result<SelFit> {
            // How many keys the codebook is trained on. 3072 is the historical
            // value (4 windows of 768). The analyzer's codebook was trained on a
            // 128K dump; with 8 splits x 256 centroids, 3072 keys is ~1 point per
            // centroid and the k-means cannot resolve the codebook. This is the
            // knob that tests "the fit is the data, not the metric".
            let total: usize = std::env::var("INKLING_SEL_FIT_KEYS").ok()
                .and_then(|v| v.parse().ok()).unwrap_or(3072).max(256);
            let per = 768usize.min(n_keys.max(1));
            let wins = (total / per).max(1).min(n_keys.max(1));
            let ns = per * wins;
            eprintln!("  sel fit: {ns} K rows per KV head (INKLING_SEL_FIT_KEYS {total})");
            let mut dec = vec![0.0f32; NKV * ns * 128];
            let mut row = vec![0.0f32; 128];
            for kv in 0..NKV {
                for w in 0..wins {
                    let off = if n_keys > per { (w * (n_keys - per)) / (wins - 1) } else { 0 };
                    let bytes = gpu.download_range(&l.kcache,
                        ((kv * self.max_keys + off) * 80) as u64, (per * 80) as u64)?;
                    for r in 0..per {
                        sel_deq_row(&bytes[r * 80..r * 80 + 80], &mut row);
                        let dst = ((kv * ns) + w * per + r) * 128;
                        dec[dst..dst + 128].copy_from_slice(&row);
                    }
                }
            }
            let qsig = qfit.map(|(s, _)| s.as_slice());
            let nq = qfit.map(|(_, n)| *n).unwrap_or(0);
            let (fit, specs) = sel_fit_layer(&dec, ns, qsig);
            // The spectrum is the evidence for the question this fit exists to
            // answer: is Sigma_q anisotropic enough that the whitening can be
            // the whole 2.4x, or is the metric only part of it.
            if qfit.is_some() {
                let label = if metric == 2 { "Sigma_mix" } else { "Sigma_q" };
                let mut cp = format!("  {label} per KV head (lambda, after the 1e-4 lmax clip):\n");
                for (kv, s) in specs.iter().enumerate() {
                    cp.push_str(&format!(
                        "    kv{kv}: trace {:.4e} lmax {:.3e} lmin {:.3e} cond {:.1} top1 {:.1}% top10 {:.1}% diag {:.2} clipped {}\n",
                        s.trace, s.lmax, s.lmin, s.cond, 100.0 * s.top1, 100.0 * s.top10, s.diag_ratio, s.clipped));
                }
                eprint!("{cp}");
                let sp = path.with_extension("qspec.csv");
                if let Err(e) = qspec_save(&sp, "", 0, &specs, nq) {
                    eprintln!("  qspec save failed: {e}");
                }
            }
            sel_fit_save(path, &fit, metric, nq)?;
            Ok(fit)
        }

        fn select(&self, gpu: &Gpu, cmd: vk::CommandBuffer, li: usize, q0: usize, n_keys: usize) {
            let Some(sl) = self.layers[li].as_ref() else { return };
            let done = sl.encoded.get();
            if done < n_keys {
                gpu.dispatch(cmd, &sl.p_enc,
                    bytemuck::bytes_of(&SelEncPush { max_keys: self.max_keys as u32,
                        row0: done as u32, n_rows: (n_keys - done) as u32 }),
                    (((n_keys - done) as u32 + 127) / 128, NKV as u32, 1));
                gpu.barrier(cmd);
                sl.encoded.set(n_keys);
            }
            let lp = SelLutPush { n_split: SEL_NSPLIT as u32, ksub: SEL_KSUB as u32,
                dim: SEL_SDIM as u32, hd: HD as u32, scale: 1.0 / (HD as f32).sqrt(), qbase: 0 };
            gpu.dispatch(cmd, &sl.p_lut, bytemuck::bytes_of(&lp), (NH as u32, 1, 1));
            gpu.barrier(cmd);
            let (s0, r0, stride) = self.pool(n_keys);
            let tp = SelThrPush { n_keys: n_keys as u32, nmax: self.max_keys as u32,
                n_heads: NH as u32, stride, frac: self.frac, qpos: q0 as u32, s0, r0 };
            gpu.dispatch(cmd, &sl.p_thr, bytemuck::bytes_of(&tp), (NH as u32, 1, 1));
            gpu.barrier(cmd);
            let nch = n_keys.div_ceil(SEL_CHUNK);
            let sp = SelScanPush { n_keys: n_keys as u32, nmax: self.max_keys as u32,
                n_heads: NH as u32, n_chunks: nch as u32, qpos: q0 as u32, s0, r0,
                mask: self.scan_mask };
            gpu.dispatch(cmd, &sl.p_scan, bytemuck::bytes_of(&sp), (NKV as u32, nch as u32, 1));
            gpu.barrier(cmd);
        }

        /// Read the selected rows in place, fold the tail, combine with the sink.
        /// Chunk 0..n_chunks are the selector's sets; chunk n_chunks is the forced
        /// sink/recent window; chunk n_chunks+1 is the tail record.
        fn attend(&self, gpu: &Gpu, cmd: vk::CommandBuffer, li: usize, q0: usize, n_keys: usize) {
            let Some(sl) = self.layers[li].as_ref() else { return };
            let (s0, r0, _) = self.pool(n_keys);
            let nch = n_keys.div_ceil(SEL_CHUNK);
            let n_out = nch + 2;
            let ap = SelAttnPush { n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                n_kv_heads: NKV as u32, hd: HD as u32, extent: EXTENT,
                chunk_keys: SEL_CHUNK as u32, n_chunks: nch as u32, n_out: n_out as u32,
                scale: 1.0 / (HD as f32).sqrt(), tau: tau_of(q0, TAU_ALPHA) as f32,
                query_pos: q0 as u32, s0, r0 };
            gpu.dispatch(cmd, &sl.p_attn, bytemuck::bytes_of(&ap),
                ((NKV / 4) as u32, (nch + 1) as u32, 1));
            gpu.barrier(cmd);
            let tp = SelTailPush { n_keys: n_keys as u32, n_chunks: nch as u32,
                n_out: n_out as u32, s0, r0,
                scale: 1.0 / (HD as f32).sqrt(), tau: tau_of(q0, TAU_ALPHA) as f32,
                lambda: self.lambda };
            gpu.dispatch(cmd, &sl.p_tail, bytemuck::bytes_of(&tp), (NKV as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_red,
                bytemuck::bytes_of(&FusedRedPush { n_chunks: n_out as u32, n_kv_heads: NKV as u32, hd: HD as u32 }),
                ((((NH * HD) + 255) / 256) as u32, 1, 1));
            gpu.barrier(cmd);
        }
    }

    /// The reference-query pass, GPU side: `dqc` is rewritten by every visit, so
    /// each global visit's query is copied into its own slot inside the token's
    /// command buffer and downloaded after the token completes. The slot list is
    /// visit-indexed because a global layer is visited once per pass and each
    /// pass is a different hidden state.
    struct QueryDump {
        buf: Buf,
        slot: Vec<Option<usize>>,
        layers: Vec<usize>,
    }

    impl QueryDump {
        fn new(gpu: &Gpu, chain: &Chain) -> Result<Self> {
            let mut slot = vec![None; chain.visits.len()];
            let mut layers = Vec::new();
            for (vi, v) in chain.visits.iter().enumerate() {
                if chain.layers[v.phys].is_swa { continue; }
                slot[vi] = Some(layers.len());
                layers.push(v.phys);
            }
            let buf = gpu.create_buffer((layers.len() * NH * HD * 4) as u64,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, false)?;
            Ok(Self { buf, slot, layers })
        }

        fn bytes(&self) -> u64 { (self.layers.len() * NH * HD * 4) as u64 }

        fn header(&self, n_tok: usize) -> Vec<u8> {
            let mut b = Vec::with_capacity(24 + self.layers.len() * 4);
            b.extend_from_slice(b"QDMP1\0\0\0");
            b.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
            b.extend_from_slice(&(NH as u32).to_le_bytes());
            b.extend_from_slice(&(HD as u32).to_le_bytes());
            b.extend_from_slice(&(n_tok as u32).to_le_bytes());
            for &l in &self.layers { b.extend_from_slice(&(l as u32).to_le_bytes()); }
            b
        }
    }

    // ---------------------------------------------------------------- expert bank

    #[derive(Clone, Copy)]
    struct LayerSmall {
        map: Buf,
        age: Buf,
        se: Buf,
        slots: Buf,
        miss: Buf,
        off_gu: Buf,
        off_dn: Buf,
        bias: Buf,
        gus: Buf,
        dns: Buf,
    }

    struct LayerBank {
        gu: Buf,
        dn: Buf,
        map: Buf,
        age: Buf,
        se: Buf,
        slots: Buf,
        miss: Buf,
        off_gu: Buf,
        off_dn: Buf,
        _bias: Buf,
        _gus: Buf,
        _dns: Buf,
        _grid: Option<Buf>,
        _signs: Option<Buf>,
        p_route: Pipe,
        p_slot: Pipe,
        p_gather_gu: Pipe,
        p_gather_dn: Pipe,
        p_gu: Pipe,
        p_situ: Pipe,
        p_dn: Pipe,
        p_wsum: Pipe,
        n_slots: u32,
        n_pin: u32,
        gu_words4: u32,
        dn_words4: u32,
        gu_grid: u32,
        dn_grid: u32,
    }

    struct Bank {
        layers: Vec<LayerBank>,
        stores: Vec<Buf>,
        host_bytes: u64,
        counters: Buf,
        /// visits x 8 router ids, host-visible. Filled only with
        /// `--trace-routes`; one 32 B copy + barrier per visit on that run.
        trace: Buf,
        _tables: Vec<Buf>,
    }

    /// Q2_0 down layout used by the decode `_dyn_fast` kernels: the 18-byte
    /// block payload starts at byte 2 (graph48's repack_q2_0). The prefill_gemm
    /// Q2 variant uses the other layout (payload at byte 4), so the two packs
    /// must not be mixed.
    fn repack_q2_dyn(raw: &[u8]) -> Vec<u8> {
        let blocks = raw.len() / 18;
        let mut out = vec![0u8; blocks * 20];
        for b in 0..blocks {
            let s = &raw[b * 18..(b + 1) * 18];
            let d = &mut out[b * 20..(b + 1) * 20];
            d[0..2].copy_from_slice(&s[0..2]);
            d[2..18].copy_from_slice(&s[2..18]);
        }
        out
    }

    fn load_plan(path: &Path) -> Result<Vec<(u32, u32, u32)>> {
        let s = fs::read_to_string(path)?;
        let mut v = Vec::new();
        for line in s.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() < 3 { continue; }
            let l: u32 = p[0].parse()?;
            let e: u32 = p[1].parse()?;
            let c: u32 = p[2].parse()?;
            v.push((l, e, c));
        }
        v.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        Ok(v)
    }

    fn build_bank(gpu: &Gpu, g: &Gguf, chain: &Chain, plan: &[(u32, u32, u32)]) -> Result<Bank> {
        let t0 = Instant::now();
        let n_layers = chain.specs.len();
        let mut gu_eb = vec![0usize; n_layers];
        let mut dn_eb = vec![0usize; n_layers];
        let mut per = vec![0u64; n_layers];
        for l in 0..n_layers {
            let f = chain.specs[l].ffn.as_ref().ok_or_else(|| anyhow::anyhow!("blk.{l}: no ffn"))?;
            gu_eb[l] = f.gu_expert_bytes;
            dn_eb[l] = f.down_expert_bytes;
            per[l] = (gu_eb[l] + dn_eb[l]) as u64;
        }
        let tail_slots = tail_slots();
        let tail_bytes: u64 = tail_slots as u64 * per.iter().sum::<u64>();
        let budget = std::env::var("INKLING_BANK_MB").ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mb| mb * 1_000_000)
            .or_else(|| std::env::var("INKLING_BANK_GB").ok()
                .and_then(|v| v.parse::<f64>().ok())
                .map(|g| (g * 1e9) as u64))
            .unwrap_or(BANK_BUDGET);
        let mut pin_budget = budget.saturating_sub(tail_bytes).saturating_sub(4 * 1024 * 1024);
        let mut pin: Vec<Vec<u32>> = vec![Vec::new(); n_layers];
        let mut pinned: Vec<HashSet<u32>> = vec![HashSet::new(); n_layers];
        for &(l, e, _c) in plan {
            let l = l as usize;
            if l >= n_layers || e >= 128 || pinned[l].contains(&e) { continue; }
            if pin_budget >= per[l] {
                pin_budget -= per[l];
                pin[l].push(e);
                pinned[l].insert(e);
            }
        }
        let total_host: u64 = (0..n_layers).map(|l| (128 - pin[l].len() as u64) * per[l]).sum();
        eprintln!("  bank plan: pin {:.2} GB, tail {} slots/layer {:.2} GB, host store {:.2} GB",
            (budget - tail_bytes - pin_budget) as f64 / 1e9, tail_slots,
            tail_bytes as f64 / 1e9, total_host as f64 / 1e9);
        eprintln!("  bank expert bytes: {}", per.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));

        let counters = buf(gpu, 16)?;
        gpu.upload(&counters, &[0u8; 16])?;
        let trace = gpu.create_buffer((chain.visits.len() * 8 * 4) as u64,
            ash::vk::BufferUsageFlags::STORAGE_BUFFER
                | ash::vk::BufferUsageFlags::TRANSFER_DST
                | ash::vk::BufferUsageFlags::TRANSFER_SRC, true)?;
        // The host store used to be one buffer per layer. At 24 x ~165 MB the
        // host-visible heap fragments: when another process holds ~1 GB, a
        // 57 MiB per-layer allocation fails at layer 20 even though 5 GB is
        // reported free. Allocate in groups of four layers, before any layer is
        // packed, so the heap sees six large blocks instead of 24 medium ones.
        const STORE_GROUP: usize = 4;
        let n_groups = (n_layers + STORE_GROUP - 1) / STORE_GROUP;
        let mut group_bytes = vec![0u64; n_groups];
        for l in 0..n_layers {
            group_bytes[l / STORE_GROUP] += ((128 - pin[l].len()) as u64) * per[l];
        }
        let mut stores: Vec<Buf> = Vec::new();
        let mut group_ptr: Vec<*mut u8> = Vec::new();
        for g in 0..n_groups {
            let b = gpu.create_buffer(group_bytes[g].max(16),
                ash::vk::BufferUsageFlags::STORAGE_BUFFER | ash::vk::BufferUsageFlags::TRANSFER_SRC, true)?;
            let p = unsafe { gpu.device.map_memory(b.memory, 0, group_bytes[g].max(16),
                ash::vk::MemoryMapFlags::empty())? as *mut u8 };
            stores.push(b);
            group_ptr.push(p);
        }
        let mut group_used = vec![0usize; n_groups];
        // Allocate every per-layer small buffer before the 5.3 GB of gu/dn
        // slots. The device heap has ~0.5 GB of headroom; a 512 B map[] at
        // layer 20 cannot find a hole after 40 large slot buffers exist.
        let mut small: Vec<LayerSmall> = Vec::new();
        for l in 0..n_layers {
            let f = chain.specs[l].ffn.as_ref().unwrap();
            let ns = pin[l].len() + tail_slots;
            small.push(LayerSmall {
                map: buf(gpu, 512)?,
                age: buf(gpu, (ns * 4) as u64)?,
                se: buf(gpu, (ns * 4) as u64)?,
                slots: buf(gpu, 32)?,
                miss: buf(gpu, 68)?,
                off_gu: buf(gpu, 512)?,
                off_dn: buf(gpu, 512)?,
                bias: buf(gpu, (f.bias.len() * 4) as u64)?,
                gus: buf(gpu, (f.gu_scale.len() * 4) as u64)?,
                dns: buf(gpu, (f.down_scale.len() * 4) as u64)?,
            });
        }
        let mut host_bytes = 0u64;
        let mut grid19: Option<Buf> = None;
        let mut grid16: Option<Buf> = None;
        let mut grid17: Option<Buf> = None;
        let mut grid22: Option<Buf> = None;
        let mut signs: Option<Buf> = None;
        let mut layers = Vec::new();
        let acts = &chain.acts;

        for l in 0..n_layers {
            let f = chain.specs[l].ffn.as_ref().unwrap();
            let n_pin = pin[l].len();
            let n_slots = n_pin + tail_slots;
            // One host-visible group store; each layer's experts are packed at
            // group_used[g] and addressed by absolute 16-byte offsets.
            let grp = l / STORE_GROUP;
            let layer_host = (128 - n_pin) * per[l] as usize;
            let store = stores[grp];
            let ptr = group_ptr[grp];
            let mut cursor = group_used[grp];
            let gu = buf(gpu, (n_slots * gu_eb[l]) as u64)?;
            let dn = buf(gpu, (n_slots * dn_eb[l]) as u64)?;
            // Pack in 8-expert groups. The old whole-tensor read allocated
            // 128*expert_bytes (up to 200 MB) in one Vec and a second Vec for
            // the repack; with the 4 GB host store mapped that transient was
            // the allocation that failed at layer 16. Same bytes, 16x smaller
            // peak. Expert rows are contiguous, so the repack is unchanged.
            const EG: usize = 8;
            let mut pin_slot = vec![-1i32; 128];
            for (s, &e) in pin[l].iter().enumerate() { pin_slot[e as usize] = s as i32; }
            let t_gu = g.tensor_required(&format!("blk.{l}.ffn_gate_up_exps.weight"))?;
            let mut pin_gu = vec![0u8; n_pin * gu_eb[l]];
            let mut off_gu = vec![0xFFFF_FFFFu32; 128];
            for ge in 0..128 / EG {
                let e0 = ge * EG;
                let raw = g.read_rows(t_gu, (e0 * 2304) as u64, (EG * 2304) as u64)
                    .with_context(|| format!("blk.{l} gu group {ge}"))?;
                let packed = repack_bytes(&raw, f.gu.ty);
                if packed.len() != EG * gu_eb[l] { bail!("blk.{l}: gu pack size group {ge}"); }
                for j in 0..EG {
                    let e = e0 + j;
                    let src = &packed[j * gu_eb[l]..(j + 1) * gu_eb[l]];
                    let s = pin_slot[e];
                    if s >= 0 {
                        pin_gu[s as usize * gu_eb[l]..(s as usize + 1) * gu_eb[l]].copy_from_slice(src);
                    } else {
                        if cursor % 16 != 0 { bail!("host store misaligned"); }
                        off_gu[e] = (cursor / 16) as u32;
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.add(cursor), gu_eb[l]); }
                        cursor += gu_eb[l];
                    }
                }
            }
            if n_pin > 0 { gpu.upload(&gu, &pin_gu)?; }

            let t_dn = g.tensor_required(&format!("blk.{l}.ffn_down_exps.weight"))?;
            let mut pin_dn = vec![0u8; n_pin * dn_eb[l]];
            let mut off_dn = vec![0xFFFF_FFFFu32; 128];
            for ge in 0..128 / EG {
                let e0 = ge * EG;
                let raw = g.read_rows(t_dn, (e0 * 2304) as u64, (EG * 2304) as u64)
                    .with_context(|| format!("blk.{l} dn group {ge}"))?;
                let packed = if f.down.ty == 42 { repack_q2_dyn(&raw) } else { repack_bytes(&raw, f.down.ty) };
                if packed.len() != EG * dn_eb[l] { bail!("blk.{l}: dn pack size group {ge}"); }
                for j in 0..EG {
                    let e = e0 + j;
                    let src = &packed[j * dn_eb[l]..(j + 1) * dn_eb[l]];
                    let s = pin_slot[e];
                    if s >= 0 {
                        pin_dn[s as usize * dn_eb[l]..(s as usize + 1) * dn_eb[l]].copy_from_slice(src);
                    } else {
                        off_dn[e] = (cursor / 16) as u32;
                        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.add(cursor), dn_eb[l]); }
                        cursor += dn_eb[l];
                    }
                }
            }
            if n_pin > 0 { gpu.upload(&dn, &pin_dn)?; }

            let mut mapv = vec![0xFFFF_FFFFu32; 128];
            let mut sev = vec![0xFFFF_FFFFu32; n_slots];
            for (s, &e) in pin[l].iter().enumerate() {
                mapv[e as usize] = s as u32;
                sev[s] = e;
            }
            let sb = small[l];
            let map = sb.map; gpu.upload(&map, bytemuck::cast_slice(&mapv))?;
            let age = sb.age; gpu.upload(&age, &vec![0u8; n_slots * 4])?;
            let se = sb.se; gpu.upload(&se, bytemuck::cast_slice(&sev))?;
            let slots = sb.slots; gpu.upload(&slots, &[0u8; 32])?;
            let miss = sb.miss; gpu.upload(&miss, &[0u8; 68])?;
            let off_gu_b = sb.off_gu; gpu.upload(&off_gu_b, bytemuck::cast_slice(&off_gu))?;
            let off_dn_b = sb.off_dn; gpu.upload(&off_dn_b, bytemuck::cast_slice(&off_dn))?;
            let bias = sb.bias; gpu.upload(&bias, &f32_bytes(&f.bias))?;
            let gus = sb.gus; gpu.upload(&gus, &f32_bytes(&f.gu_scale))?;
            let dns = sb.dns; gpu.upload(&dns, &f32_bytes(&f.down_scale))?;

            let p_route = gpu.pipe(ROUTER_PAR_SPV, 7, 12)?;
            gpu.bind(&p_route, &[&acts.dlogits, &bias, &gus, &dns, &acts.dids, &acts.deffw, &acts.dguw]);
            let p_slot = gpu.pipe(SLOT_SPV, 7, 20)?;
            gpu.bind(&p_slot, &[&map, &age, &se, &acts.dids, &slots, &miss, &counters]);
            let p_gather_gu = gpu.pipe(EXP_GATHER_SPV, 4, 4)?;
            gpu.bind(&p_gather_gu, &[&store, &off_gu_b, &miss, &gu]);
            let p_gather_dn = gpu.pipe(EXP_GATHER_SPV, 4, 4)?;
            gpu.bind(&p_gather_dn, &[&store, &off_dn_b, &miss, &dn]);
            let p_situ = gpu.pipe(SITU_SPV, 3, 20)?;
            gpu.bind(&p_situ, &[&acts.dgu, &acts.dact, &acts.dguw]);
            let p_wsum = gpu.pipe(WEIGHTED_SUM_SPV, 3, 8)?;
            gpu.bind(&p_wsum, &[&acts.deffw, &acts.ddn, &acts.dmoe]);

            let (p_gu, gu_grid, gu_grid_b, gu_signs_b) = match f.gu.ty {
                19 => {
                    if grid19.is_none() {
                        let b = buf(gpu, (iq1s_table::IQ1S_GRID.len() * 8) as u64)?;
                        gpu.upload(&b, bytemuck::cast_slice(&iq1s_table::IQ1S_GRID))?;
                        grid19 = Some(b);
                    }
                    let p = gpu.pipe(IQ1S_DYN_SPV, 5, 16)?;
                    gpu.bind(&p, &[&gu, grid19.as_ref().unwrap(), &acts.dfn, &acts.dgu, &slots]);
                    (p, (2304 + 27) / 28, grid19, None)
                }
                16 => {
                    if grid16.is_none() {
                        let b = buf(gpu, (iq2_tables::IQ2XXS_GRID.len() * 8) as u64)?;
                        gpu.upload(&b, bytemuck::cast_slice(&iq2_tables::IQ2XXS_GRID))?;
                        grid16 = Some(b);
                        let s = buf(gpu, 128)?; gpu.upload(&s, &iq2_tables::KSIGNS_IQ2XS)?;
                        signs = Some(s);
                    }
                    if std::env::var("INKLING_FFN_ILP4").is_ok() {
                        let p = gpu.pipe(IQ2XXS_ILP4_SPV, 6, 16)?;
                        gpu.bind(&p, &[&gu, grid16.as_ref().unwrap(), signs.as_ref().unwrap(), &acts.dfn, &acts.dgu, &slots]);
                        (p, (2304 + 55) / 56, grid16, signs)
                    } else if std::env::var("INKLING_GU_S112").is_err() {
                        let p = gpu.pipe(IQ2XXS_S28_SPV, 6, 16)?;
                        gpu.bind(&p, &[&gu, grid16.as_ref().unwrap(), signs.as_ref().unwrap(), &acts.dfn, &acts.dgu, &slots]);
                        (p, (2304 + 27) / 28, grid16, signs)
                    } else {
                        let p = gpu.pipe(IQ2XXS_DYN_SPV, 6, 16)?;
                        gpu.bind(&p, &[&gu, grid16.as_ref().unwrap(), signs.as_ref().unwrap(), &acts.dfn, &acts.dgu, &slots]);
                        (p, (2304 + 111) / 112, grid16, signs)
                    }
                }
                17 => {
                    if grid17.is_none() {
                        let b = buf(gpu, (iq2_tables::IQ2XS_GRID.len() * 8) as u64)?;
                        gpu.upload(&b, bytemuck::cast_slice(&iq2_tables::IQ2XS_GRID))?;
                        grid17 = Some(b);
                        let s = buf(gpu, 128)?; gpu.upload(&s, &iq2_tables::KSIGNS_IQ2XS)?;
                        signs = Some(s);
                    }
                    let p = gpu.pipe(IQ2XS_DYN_SPV, 6, 16)?;
                    gpu.bind(&p, &[&gu, grid17.as_ref().unwrap(), signs.as_ref().unwrap(), &acts.dfn, &acts.dgu, &slots]);
                    (p, (2304 + 111) / 112, grid17, signs)
                }
                _ => {
                    if grid22.is_none() {
                        let b = buf(gpu, (iq2_tables::IQ2S_GRID.len() * 8) as u64)?;
                        gpu.upload(&b, bytemuck::cast_slice(&iq2_tables::IQ2S_GRID))?;
                        grid22 = Some(b);
                        let s = buf(gpu, 128)?; gpu.upload(&s, &iq2_tables::KSIGNS_IQ2XS)?;
                        signs = Some(s);
                    }
                    let p = gpu.pipe(IQ2S_DYN_SPV, 6, 16)?;
                    gpu.bind(&p, &[&gu, grid22.as_ref().unwrap(), signs.as_ref().unwrap(), &acts.dfn, &acts.dgu, &slots]);
                    (p, (2304 + 111) / 112, grid22, signs)
                }
            };
            let (p_dn, dn_grid) = if f.down.ty == 42 {
                let p = gpu.pipe(Q2_ILP4_SPV, 4, 16)?;
                gpu.bind(&p, &[&dn, &acts.dact, &acts.ddn, &slots]);
                (p, (2304 + 55) / 56)
            } else {
                let p = gpu.pipe(NVFP4_FAST2_SPV, 4, 16)?;
                gpu.bind(&p, &[&dn, &acts.dact, &acts.ddn, &slots]);
                (p, (2304 + 13) / 14)
            };
            if l % 4 == 3 {
                let done: usize = group_used[..grp].iter().sum::<usize>() + cursor;
                eprintln!("  bank: {} / {} layers, host store {:.2} GB, {:.0} s",
                    l + 1, n_layers, done as f64 / 1e9,
                    t0.elapsed().as_secs_f64());
            }
            layers.push(LayerBank {
                gu, dn, map, age, se, slots, miss, off_gu: off_gu_b, off_dn: off_dn_b,
                _bias: bias, _gus: gus, _dns: dns, _grid: gu_grid_b, _signs: gu_signs_b,
                p_route, p_slot, p_gather_gu, p_gather_dn, p_gu, p_situ, p_dn, p_wsum,
                n_slots: n_slots as u32, n_pin: n_pin as u32,
                gu_words4: (gu_eb[l] / 16) as u32, dn_words4: (dn_eb[l] / 16) as u32,
                gu_grid, dn_grid,
            });
            debug_assert_eq!(cursor - group_used[grp], layer_host);
            group_used[grp] = cursor;
        }
        for b in &stores {
            unsafe { gpu.device.unmap_memory(b.memory); }
        }
        host_bytes = group_used.iter().sum::<usize>() as u64;
        eprintln!("  bank ready: {:.2} GB host store written, {:.0} s", host_bytes as f64 / 1e9, t0.elapsed().as_secs_f64());
        Ok(Bank { layers, stores, host_bytes, counters, trace, _tables: Vec::new() })
    }

    // ---------------------------------------------------------------- visit pipes

    #[derive(Clone)]
    struct DMat { p: Pipe, n_rows: u32, second: u32, rows_per_wg: u32, name: &'static str }

    struct DenseV {
        q: DMat, k: DMat, v: DMat, rel: DMat, sink: DMat, gate: DMat, o: DMat, router: DMat,
        dynk: Option<DMat>, dynv: Option<DMat>,
        ctrl: Vec<DMat>,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct GemvPushQC { n_rows: u32, n_blocks: u32 }

    fn clone_pipe(p: &Pipe) -> Pipe {
        Pipe { pipeline: p.pipeline, layout: p.layout, set: p.set, bindings: p.bindings }
    }

    fn clone_dmat(d: &DMat) -> DMat {
        DMat { p: clone_pipe(&d.p), n_rows: d.n_rows, second: d.second, rows_per_wg: d.rows_per_wg, name: d.name }
    }

    fn clone_dense(d: &DenseV) -> DenseV {
        DenseV { q: clone_dmat(&d.q), k: clone_dmat(&d.k), v: clone_dmat(&d.v),
            rel: clone_dmat(&d.rel), sink: clone_dmat(&d.sink), gate: clone_dmat(&d.gate),
            o: clone_dmat(&d.o), router: clone_dmat(&d.router),
            dynk: d.dynk.as_ref().map(clone_dmat), dynv: d.dynv.as_ref().map(clone_dmat),
            ctrl: d.ctrl.iter().map(clone_dmat).collect() }
    }

    /// graph48's warp-coalesced GEMV kernels on serve's packed buffers. The
    /// prefill GEMM shader is tiled for 64 tokens and reads a 1-row GEMV at
    /// ~16 GB/s (312-404 us); these do the same dot at 140-220 GB/s. The weight
    /// type is detected from the row stride so Q8_0/Q6_K/Q5_K/Q4_K/F32 all map
    /// to the kernel that matches the same packed layout the GEMM path uses.
    fn dense_mat(gpu: &Gpu, m: &MatGpu, x: &Buf, y: &Buf, n_rows: u32, k: u32,
        what: &'static str) -> Result<DMat> {
        let w = &m._w;
        let row = w.size / n_rows.max(1) as u64;
        // The multi-row dense kernels are opt-in. Their isolated A/B is
        // cos 1.000000000 / max_abs 3.6e-7, but that did not predict the
        // 16K QA loss (k01, k02, k10) on the q16d1 checkpoint. Default is
        // the old one-WG-per-row kernel that produced 10/10.
        let dense_fast = std::env::var("INKLING_DENSE_FAST").map(|v| v != "0").unwrap_or(false);
        let (spv, second, rows_per_wg) = if !dense_fast {
            // Pre-012cacd selection, preserved verbatim.
            if row == (k as u64 / 32) * 36 { (Q8_GEMV_SPV, k / 32, 1) }
            else if row == (k as u64 / 256) * 212 { (Q6K_GEMV_SPV, k / 256, 1) }
            else if row == (k as u64 / 256) * 176 { (Q5K_GEMV_SPV, k / 256, 1) }
            else if row == (k as u64 / 256) * 144 { (Q4K_GEMV_SPV, k / 256, 1) }
            else if row == (k as u64 / 256) * 100 { (IQ3_GEMV_SPV, k / 256, 1) }
            else if row == k as u64 * 2 { (F16_GEMV_SPV, k, 1) }
            else if row == k as u64 * 4 { (F32_GEMV_SPV, k, 1) }
            else { anyhow::bail!("{what}: no gemv for row {row} n_rows {n_rows} k {k}") }
        } else if row == (k as u64 / 32) * 36 {
            if n_rows >= 1024 { (Q8_WARPS_SPV, k / 32, 8) } else { (Q8_GEMV_SPV, k / 32, 1) }
        } else if row == (k as u64 / 256) * 212 {
            if k == 3072 { (Q6K_FAST21_SPV, k / 256, 21) } else { (Q6K_FAST_SPV, k / 256, 28) }
        } else if row == (k as u64 / 256) * 176 {
            if k == 3072 { (Q5K_FAST21_SPV, k / 256, 21) } else { (Q5K_FAST_SPV, k / 256, 28) }
        } else if row == (k as u64 / 256) * 144 {
            if k == 3072 { (Q4K_FAST21_SPV, k / 256, 21) } else { (Q4K_FAST_SPV, k / 256, 28) }
        } else if row == (k as u64 / 256) * 100 { (IQ3_GEMV_SPV, k / 256, 1) }
        else if row == k as u64 * 2 { (F16_GEMV_SPV, k, 1) }
        else if row == k as u64 * 4 { (F32_GEMV_SPV, k, 1) }
        else { anyhow::bail!("{what}: no gemv for row {row} n_rows {n_rows} k {k}") };
        let p = if row == (k as u64 / 256) * 100 {
            let g = m._grid.as_ref().ok_or_else(|| anyhow::anyhow!("{what}: iq3 grid"))?;
            let sc = m._signs.as_ref().ok_or_else(|| anyhow::anyhow!("{what}: iq3 signs"))?;
            let p = gpu.pipe(spv, 5, 8).with_context(|| format!("pipe {what} iq3"))?;
            gpu.bind(&p, &[w, g, sc, x, y]);
            p
        } else {
            let p = gpu.pipe(spv, 3, 8).with_context(|| format!("pipe {what} row {row}"))?;
            gpu.bind(&p, &[w, x, y]);
            p
        };
        Ok(DMat { p, n_rows, second, rows_per_wg, name: what })
    }

    fn dmat(gpu: &Gpu, cmd: vk::CommandBuffer, d: &DMat) {
        let push = GemvPushQC { n_rows: d.n_rows, n_blocks: d.second };
        let grid = ((d.n_rows + d.rows_per_wg - 1) / d.rows_per_wg, 1, 1);
        m1_note(M1_KIND_GEMV, d.name, grid, 1);
        gpu.dispatch(cmd, &d.p, bytemuck::bytes_of(&push), grid);
    }

    fn dense_or_old(gpu: &Gpu, cmd: vk::CommandBuffer, d: &DMat, old: &MatGpu, m: usize) {
        if m == 1 { dmat(gpu, cmd, d); } else { old.dispatch(gpu, cmd, m); }
    }

    fn build_dense(gpu: &Gpu, chain: &Chain) -> Result<Vec<DenseV>> {
        let acts = &chain.acts;
        let mut out = Vec::with_capacity(chain.layers.len());
        for l in &chain.layers {
            let xq = &acts.dnorm;
            let xk = &acts.dnk;
            let xv = &acts.dnv;
            let q = dense_mat(gpu, &l.q, xq, &acts.dq, l.q.n_rows, l.q.k, "q")?;
            let k = dense_mat(gpu, &l.k, xk, &acts.dk, l.k.n_rows, l.k.k, "k")?;
            let v = dense_mat(gpu, &l.v, xv, &acts.dv, l.v.n_rows, l.v.k, "v")?;
            let rel = dense_mat(gpu, &l.rel, xq, &acts.dr, l.rel.n_rows, l.rel.k, "rel")?;
            let sink = dense_mat(gpu, &l.sink, xq, &acts.dsink, l.sink.n_rows, l.sink.k, "sink")?;
            let gate = dense_mat(gpu, &l.gate, xq, &acts.dgate, l.gate.n_rows, l.gate.k, "gate")?;
            let o = dense_mat(gpu, &l.o, &acts.dgated, &acts.do_, l.o.n_rows, l.o.k, "o")?;
            let rm = l.router.as_ref().ok_or_else(|| anyhow::anyhow!("no router"))?;
            let router = dense_mat(gpu, rm, &acts.dfn, &acts.dlogits, 128, 2304, "router")?;
            // The two dynamic conv projections are 32x2304 F32. They were the last
            // prefill-GEMM dispatches left on the decode path: grid (1,1,1) at m=1,
            // ~8-12 us each. One WG per row is ~3 us, but the f32_gemv dot is not
            // bit-identical and it is part of the QA drift; opt in only.
            let fast_dyn = std::env::var("INKLING_FAST_DYN").map(|v| v != "0").unwrap_or(false);
            let dynk = if fast_dyn {
                match &l.dynk {
                    Some(mm) => Some(dense_mat(gpu, mm, xk, &acts.ddynk, mm.n_rows, mm.k, "dynk")?),
                    None => None,
                }
            } else { None };
            let dynv = if fast_dyn {
                match &l.dynv {
                    Some(mm) => Some(dense_mat(gpu, mm, xv, &acts.ddynv, mm.n_rows, mm.k, "dynv")?),
                    None => None,
                }
            } else { None };
            let mut ctl = Vec::with_capacity(16);
            if let Some(cg) = l.loop_gpu.as_ref() {
                for j in 0..4usize {
                    ctl.push(dense_mat(gpu, &cg.down_cur[j], &acts.dfin, acts.dctrld.as_ref().unwrap(),
                        cg.down_cur[j].n_rows, cg.down_cur[j].k, "ctrl_down_cur")?);
                    ctl.push(dense_mat(gpu, &cg.down_msg[j], &acts.dpost, acts.dctrld2.as_ref().unwrap(),
                        cg.down_msg[j].n_rows, cg.down_msg[j].k, "ctrl_down_msg")?);
                    ctl.push(dense_mat(gpu, &cg.gain[j], acts.dctrld.as_ref().unwrap(), &acts.dfn,
                        cg.gain[j].n_rows, cg.gain[j].k, "ctrl_gain")?);
                    ctl.push(dense_mat(gpu, &cg.forget[j], acts.dctrld.as_ref().unwrap(), &acts.dffnout,
                        cg.forget[j].n_rows, cg.forget[j].k, "ctrl_forget")?);
                }
            }
            out.push(DenseV { q, k, v, rel, sink, gate, o, router, dynk, dynv, ctrl: ctl });
        }
        Ok(out)
    }

    /// `record_ctrl` with the four 64x2304 F32 projections on f32_gemv instead
    /// of the prefill GEMM at m=1; same ops, same order.
    #[allow(clippy::too_many_arguments)]
    fn record_ctrl_v(gpu: &Gpu, cmd: vk::CommandBuffer, l: &LayerGpu, dv: &DenseV,
        acts: &Acts, m: usize, j: usize, pass: i32) {
        let cg = l.loop_gpu.as_ref().expect("loop control");
        let mp = MixPush { n: 2304, n_states: 2, n_queries: 1, n_tokens: m as u32,
            eps: l.eps, scale: 1.0 / (2304.0f32).sqrt() };
        let msg_pipe = if pass == 1 { &cg.msg_p1[j] } else { &cg.msg_p2[j] };
        gpu.dispatch(cmd, msg_pipe, bytemuck::bytes_of(&mp), (m as u32, 1, 1));
        if j < 3 {
            // SWA mixes one plane and every control starts from it; the global
            // layers mix one plane per control (llama inkling2.cpp:326).
            // The copy reads dmix and the message wrote dpost: independent, so
            // one barrier covers both.
            let row = if l.is_swa { 0 } else { j };
            gpu.cmd_copy(cmd, &acts.dmix, (row * m * 2304 * 4) as u64, &acts.dfin, 0,
                (m * 2304 * 4) as u64);
        }
        gpu.barrier(cmd);
        // pair reads dfin/dpost and writes dinv; down_cur reads dfin and
        // down_msg reads dpost. No buffer is written and read in the group.
        let pp = PairInvPush { n: 2304, n_tokens: m as u32, eps: l.eps };
        gpu.dispatch(cmd, &cg.pair, bytemuck::bytes_of(&pp), (m as u32, 1, 1));
        if !dv.ctrl.is_empty() {
            dense_or_old(gpu, cmd, &dv.ctrl[j * 4], &cg.down_cur[j], m);
            dense_or_old(gpu, cmd, &dv.ctrl[j * 4 + 1], &cg.down_msg[j], m);
        } else {
            cg.down_cur[j].dispatch(gpu, cmd, m);
            cg.down_msg[j].dispatch(gpu, cmd, m);
        }
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &cg.add, bytemuck::bytes_of(&StorePush { n: (m * 64) as u32 }), grid64(m * 64));
        gpu.barrier(cmd);
        if !dv.ctrl.is_empty() {
            dense_or_old(gpu, cmd, &dv.ctrl[j * 4 + 2], &cg.gain[j], m);
            dense_or_old(gpu, cmd, &dv.ctrl[j * 4 + 3], &cg.forget[j], m);
        } else {
            cg.gain[j].dispatch(gpu, cmd, m);
            cg.forget[j].dispatch(gpu, cmd, m);
        }
        gpu.barrier(cmd);
        let ap = CtrlApplyPush { n: 2304, n_tokens: m as u32 };
        gpu.dispatch(cmd, &cg.apply[j], bytemuck::bytes_of(&ap), grid64(m * 2304));
        gpu.barrier(cmd);
    }

    /// Per-j control scratch (j=0..2). The three Q/K/V control chains share
    /// `dpost`, `dfin`, `dctrld`, `dctrld2`, `dinv`, `dfn`, `dffnout` today, and
    /// that sharing is the only reason stage k+1 of j=1 cannot run while stage k
    /// of j=0 still reads them (cross-j WAR). Per-j copies remove the WAR; they
    /// do not remove any within-j RAW, so the five stage barriers stay.
    /// 112 KB at m=1 (4 x 9 KiB + 2 x 256 B + 4 B, times 3).
    struct CtrlScratch {
        dpost: [Buf; 3],
        dfin: [Buf; 3],
        dctrld: [Buf; 3],
        dctrld2: [Buf; 3],
        dinv: [Buf; 3],
        dfn: [Buf; 3],
        dffnout: [Buf; 3],
    }

    /// Per-layer pipes for the scratch path: same SPIR-V and push constants as
    /// `CtrlGpu`, rebound to the j-specific buffers. The apply outputs stay the
    /// shared `dnq/dnk/dnv` (one plane per j, never aliased).
    #[derive(Clone)]
    struct CtrlPipes {
        /// Only buffer the recorder needs by name; every other stage buffer is
        /// bound inside the pipes below.
        dfin: [Buf; 3],
        msg_p1: [Pipe; 3],
        msg_p2: [Pipe; 3],
        pair: [Pipe; 3],
        add: [Pipe; 3],
        apply: [Pipe; 3],
        down_cur: [DMat; 3],
        down_msg: [DMat; 3],
        gain: [DMat; 3],
        forget: [DMat; 3],
    }

    /// Default on; `INKLING_CTRL_SCRATCH=0` restores the serial per-j path in
    /// the same binary for an A/B.
    fn ctrl_scratch_on() -> bool {
        std::env::var("INKLING_CTRL_SCRATCH").map(|v| v != "0").unwrap_or(true)
    }

    fn build_ctrl_scratch(gpu: &Gpu, m: usize) -> Result<CtrlScratch> {
        let n = (m * 2304 * 4) as u64;
        let c = (m * 64 * 4) as u64;
        let v = (m * 4) as u64;
        let mut mk3 = |sz: u64| -> Result<[Buf; 3]> {
            Ok([buf(gpu, sz)?, buf(gpu, sz)?, buf(gpu, sz)?])
        };
        Ok(CtrlScratch {
            dpost: mk3(n)?, dfin: mk3(n)?, dctrld: mk3(c)?, dctrld2: mk3(c)?,
            dinv: mk3(v)?, dfn: mk3(n)?, dffnout: mk3(n)?,
        })
    }

    fn build_ctrl_pipes(gpu: &Gpu, l: &LayerGpu, acts: &Acts, sc: &CtrlScratch) -> Result<CtrlPipes> {
        let cg = l.loop_gpu.as_ref()
            .ok_or_else(|| anyhow::anyhow!("ctrl pipes: layer {} has no loop control", l.il))?;
        let dummy = &acts.dummy;
        let s2 = &acts.blocks[1];
        let s3 = &acts.blocks[2];
        let s4 = acts.state4.as_ref().ok_or_else(|| anyhow::anyhow!("ctrl pipes: state4"))?;
        let s5 = acts.state5.as_ref().ok_or_else(|| anyhow::anyhow!("ctrl pipes: state5"))?;
        let outs = [&acts.dnq, &acts.dnk, &acts.dnv];
        let (mut m1v, mut m2v, mut prv, mut adv, mut apv) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for j in 0..3 {
            let a = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
            gpu.bind(&a, &[s3, s2, dummy, dummy, dummy, &cg.msg_q[j], &sc.dpost[j]]);
            m1v.push(a);
            let b = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
            gpu.bind(&b, &[s5, s4, dummy, dummy, dummy, &cg.msg_q[j], &sc.dpost[j]]);
            m2v.push(b);
            let p = gpu.pipe(PAIR_INV_SPV, 3, 12)?;
            gpu.bind(&p, &[&sc.dfin[j], &sc.dpost[j], &sc.dinv[j]]);
            prv.push(p);
            let ad = gpu.pipe(ADD_ROWS_SPV, 3, 4)?;
            gpu.bind(&ad, &[&sc.dctrld[j], &sc.dctrld2[j], &sc.dctrld[j]]);
            adv.push(ad);
            let ap = gpu.pipe(CONTROL_INV_SPV, 6, 8)?;
            gpu.bind(&ap, &[&sc.dfin[j], &sc.dpost[j], &sc.dfn[j], &sc.dffnout[j],
                &sc.dinv[j], outs[j]]);
            apv.push(ap);
        }
        let (mut dcv, mut dmv, mut gav, mut fov) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for j in 0..3 {
            dcv.push(dense_mat(gpu, &cg.down_cur[j], &sc.dfin[j], &sc.dctrld[j],
                cg.down_cur[j].n_rows, cg.down_cur[j].k, "ctrl_down_cur")?);
            dmv.push(dense_mat(gpu, &cg.down_msg[j], &sc.dpost[j], &sc.dctrld2[j],
                cg.down_msg[j].n_rows, cg.down_msg[j].k, "ctrl_down_msg")?);
            gav.push(dense_mat(gpu, &cg.gain[j], &sc.dctrld[j], &sc.dfn[j],
                cg.gain[j].n_rows, cg.gain[j].k, "ctrl_gain")?);
            fov.push(dense_mat(gpu, &cg.forget[j], &sc.dctrld[j], &sc.dffnout[j],
                cg.forget[j].n_rows, cg.forget[j].k, "ctrl_forget")?);
        }
        let arr = |v: Vec<Pipe>| -> Result<[Pipe; 3]> {
            v.try_into().map_err(|_| anyhow::anyhow!("ctrl pipes: want 3"))
        };
        let darr = |v: Vec<DMat>| -> Result<[DMat; 3]> {
            v.try_into().map_err(|_| anyhow::anyhow!("ctrl pipes: want 3"))
        };
        Ok(CtrlPipes {
            dfin: sc.dfin,
            msg_p1: arr(m1v)?, msg_p2: arr(m2v)?, pair: arr(prv)?, add: arr(adv)?,
            apply: arr(apv)?,
            down_cur: darr(dcv)?, down_msg: darr(dmv)?, gain: darr(gav)?, forget: darr(fov)?,
        })
    }

    /// The stage-grouped control path for j=0,1,2: five barriers per visit
    /// instead of fifteen. Each barrier is a true RAW for every j; no within-j
    /// order changes, so the arithmetic per j is identical.
    fn record_ctrl_grp(gpu: &Gpu, cmd: vk::CommandBuffer, l: &LayerGpu, cp: &CtrlPipes,
        acts: &Acts, m: usize, pass: i32) {
        let mp = MixPush { n: 2304, n_states: 2, n_queries: 1, n_tokens: m as u32,
            eps: l.eps, scale: 1.0 / (2304.0f32).sqrt() };
        // 1: msg writes dpost[j], copy writes dfin[j]; pair/down/apply read both.
        for j in 0..3 {
            let p = if pass == 1 { &cp.msg_p1[j] } else { &cp.msg_p2[j] };
            gpu.dispatch(cmd, p, bytemuck::bytes_of(&mp), (m as u32, 1, 1));
            let row = if l.is_swa { 0 } else { j };
            gpu.cmd_copy(cmd, &acts.dmix, (row * m * 2304 * 4) as u64, &cp.dfin[j], 0,
                (m * 2304 * 4) as u64);
        }
        gpu.barrier(cmd);
        // 2: pair -> dinv; down_cur/down_msg -> dctrld/dctrld2. No write is read
        // by another member of this group.
        let pp = PairInvPush { n: 2304, n_tokens: m as u32, eps: l.eps };
        for j in 0..3 {
            gpu.dispatch(cmd, &cp.pair[j], bytemuck::bytes_of(&pp), (m as u32, 1, 1));
            dmat(gpu, cmd, &cp.down_cur[j]);
            dmat(gpu, cmd, &cp.down_msg[j]);
        }
        gpu.barrier(cmd);
        // 3: add reads the two 64-wide planes, writes dctrld[j] in place.
        for j in 0..3 {
            gpu.dispatch(cmd, &cp.add[j], bytemuck::bytes_of(&StorePush { n: (m * 64) as u32 }),
                grid64(m * 64));
        }
        gpu.barrier(cmd);
        // 4: gain/forget read dctrld[j], write dfn[j]/dffnout[j].
        for j in 0..3 {
            dmat(gpu, cmd, &cp.gain[j]);
            dmat(gpu, cmd, &cp.forget[j]);
        }
        gpu.barrier(cmd);
        // 5: apply reads dfin/dpost/dfn/dffnout/dinv of its own j, writes the
        // shared output plane dnq/dnk/dnv (one per j).
        let ap = CtrlApplyPush { n: 2304, n_tokens: m as u32 };
        for j in 0..3 {
            gpu.dispatch(cmd, &cp.apply[j], bytemuck::bytes_of(&ap), grid64(m * 2304));
        }
        gpu.barrier(cmd);
    }

    /// `--ctrl-diff`: both paths run on the same visit inputs (the control
    /// block is pure w.r.t. dmix and the state blocks), each writes its three
    /// output planes to a dump slot, and the host compares bytes afterwards.
    struct CtrlDiff {
        dump: Buf,
    }

    fn ctrl_diff_compare(gpu: &Gpu, chain: &Chain, cd: &CtrlDiff) -> Result<()> {
        let nb = 9216usize;
        let all = gpu.download(&cd.dump, (chain.visits.len() * 2 * 3 * nb) as u64)?;
        let (mut bad, mut worst, mut visits) = (0usize, 0f64, 0usize);
        for (vi, v) in chain.visits.iter().enumerate() {
            if v.pass <= 0 { continue; }
            visits += 1;
            let l = &chain.layers[v.phys];
            for k in 0..3 {
                let o0 = ((vi * 2) * 3 + k) * nb;
                let o1 = ((vi * 2 + 1) * 3 + k) * nb;
                let (mut nd, mut md) = (0usize, 0f64);
                for (p, q) in all[o0..o0 + nb].chunks_exact(4).zip(all[o1..o1 + nb].chunks_exact(4)) {
                    if p != q {
                        nd += 1;
                        let x = f32::from_le_bytes(p.try_into().unwrap()) as f64;
                        let z = f32::from_le_bytes(q.try_into().unwrap()) as f64;
                        let d = (x - z).abs();
                        md = if d.is_finite() { md.max(d) } else { f64::INFINITY };
                    }
                }
                if nd != 0 { bad += 1; worst = worst.max(md); }
                eprintln!("ctrl-diff v{vi:02} L{:<2} pass {} {:<3} bits_diff {nd:<6} max_abs {md:.3e}",
                    l.il, v.pass, ["dnq", "dnk", "dnv"][k]);
            }
        }
        eprintln!("ctrl-diff: {visits} ctrl visits x 3 planes, {bad} differ, worst {worst:.3e} -> {}",
            if bad == 0 { "PASS" } else { "FAIL" });
        if bad != 0 { anyhow::bail!("per-j control scratch is not bit-exact"); }
        Ok(())
    }

    /// `record_post` with the O GEMV on the fast kernel; same ops, same order.
    fn record_post_v(gpu: &Gpu, cmd: vk::CommandBuffer, l: &LayerGpu, dv: &DenseV,
        acts: &Acts, m: usize, p_add: &Pipe) {
        let sp = StorePush { n: (m * NQ_ROWS) as u32 };
        for _ in 0..rn(R_FFNPOST) {
        if wht_on() {
            gpu.dispatch(cmd, &l.p_sigmul_wht, bytemuck::bytes_of(&sp), grid_rows(m * NH));
        } else {
            gpu.dispatch(cmd, &l.p_sigmul, bytemuck::bytes_of(&sp), grid64(m * NQ_ROWS));
        }
        gpu.barrier(cmd);
        }
        for _ in 0..rn(R_O) { dense_or_old(gpu, cmd, &dv.o, &l.o, m); }
        gpu.barrier(cmd);
        let cp = ConvPush { n_ch: 2304, n_heads: 0, n_tokens: m as u32,
            inv_scale: 1.0 / 5.0f32.sqrt(), has_dyn: 0 };
        for _ in 0..rn(R_FFNPOST) {
        gpu.dispatch(cmd, &l.p_conv_post, bytemuck::bytes_of(&cp), conv_grid(m * 2304));
        gpu.barrier(cmd);
        let n = (m * 2304 * 4) as u64;
        if l.il % 6 == 0 {
            gpu.cmd_copy(cmd, &acts.dpost, 0, &acts.res, 0, n);
        } else {
            let ap = StorePush { n: (m * 2304) as u32 };
            gpu.dispatch(cmd, p_add, bytemuck::bytes_of(&ap), grid64(m * 2304));
        }
        }
        gpu.barrier(cmd);
        if m >= 3 {
            for (src, dst, row_bytes) in [(&acts.dk, &l.hist_k, NKV_ROWS), (&acts.dv, &l.hist_v, NKV_ROWS),
                (&acts.do_, &l.hist_post, 2304)] {
                for lag in 0..3u64 {
                    gpu.cmd_copy(cmd, src, ((m as u64 - 1 - lag) * row_bytes as u64) * 4,
                        dst, lag * row_bytes as u64 * 4, row_bytes as u64 * 4);
                }
            }
        }
    }

    struct VisitPipes {
        dv: DenseV,
        ctrl: Option<CtrlPipes>,
        mix: Option<Pipe>,
        mix_state: Buf,
        mix_srcs: Vec<Buf>,
        ffn: Option<Pipe>,
        ffn_state: Buf,
        ffn_srcs: Vec<Buf>,
        copy_pre: Option<(Pipe, CRPush)>,
        copy_post: Option<(Pipe, CRPush)>,
        hist: [Option<(Pipe, HistPush)>; 4],
        app_k: Option<Pipe>,
        app_v: Option<Pipe>,
        wcopy: Option<Pipe>,
    }

    /// Build one copy_ranges dispatch for a static set of (src, dst, src_word,
    /// dst_word, n_words) ranges. Ranges are independent by construction: no
    /// destination is another range's source, which is what makes a single
    /// workgroup-per-range dispatch safe without an intra-dispatch barrier.
    fn build_copy_pipe(gpu: &Gpu, dummy: &Buf, srcs: &[&Buf], dsts: &[&Buf],
        ranges: &[(usize, usize, u64, u64, u64)]) -> Result<Option<(Pipe, CRPush)>> {
        if ranges.is_empty() { return Ok(None); }
        debug_assert!(ranges.len() <= 6 && srcs.len() <= 6 && dsts.len() <= 6);
        let mut sb: Vec<&Buf> = srcs.to_vec();
        while sb.len() < 6 { sb.push(dummy); }
        let mut db: Vec<&Buf> = dsts.to_vec();
        while db.len() < 6 { db.push(dummy); }
        let p = gpu.pipe(COPY_SPV, 12, 124)?;
        gpu.bind(&p, &[sb[0], sb[1], sb[2], sb[3], sb[4], sb[5],
            db[0], db[1], db[2], db[3], db[4], db[5]]);
        let mut push = CRPush { n: ranges.len() as u32, r: [0u32; 30] };
        for (i, &(s, d, so, dof, nw)) in ranges.iter().enumerate() {
            assert!(so % 4 == 0 && dof % 4 == 0 && nw % 4 == 0);
            push.r[i * 5] = s as u32;
            push.r[i * 5 + 1] = d as u32;
            push.r[i * 5 + 2] = (so / 4) as u32;
            push.r[i * 5 + 3] = (dof / 4) as u32;
            push.r[i * 5 + 4] = (nw / 4) as u32;
        }
        Ok(Some((p, push)))
    }

    fn build_visit_pipes(gpu: &Gpu, chain: &Chain, dvs: &[DenseV], scr: Option<&CtrlScratch>) -> Result<Vec<VisitPipes>> {
        let acts = &chain.acts;
        // One CtrlPipes per layer, cloned into each visit: the pipes bind the
        // layer weights plus the global scratch, so they do not vary by visit.
        let mut layer_ctrl: Vec<Option<CtrlPipes>> = Vec::with_capacity(chain.layers.len());
        for l in &chain.layers {
            layer_ctrl.push(match (scr, l.loop_gpu.as_ref()) {
                (Some(s), Some(_)) => Some(build_ctrl_pipes(gpu, l, acts, s)?),
                _ => None,
            });
        }
        let mut out = Vec::new();
        for (vi, v) in chain.visits.iter().enumerate() {
            let l = &chain.layers[v.phys];
            let mut mix_stream = None;
            let mut mix_srcs = Vec::new();
            let mut mix_state = buf(gpu, 16)?;
            if v.phys > 0 {
                mix_srcs.push(acts.x0);
                mix_srcs.push(acts.prev);
                for &x in &v.extras { mix_srcs.push(*l.state_buf(acts, x)); }
                // Bind the states directly: DEPTH_MIX_ROWS reads five separate
                // buffers, so the six-way gather copy the single-buffer mix
                // needed is gone. Missing states alias x0; n_states limits reads.
                let mut bsrc = mix_srcs.clone();
                while bsrc.len() < 5 { bsrc.push(acts.dummy); }
                let p = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
                gpu.bind(&p, &[&bsrc[0], &bsrc[1], &bsrc[2], &bsrc[3], &bsrc[4], &l.mix_q, &acts.dmix]);
                mix_stream = Some(p);
            }
            let mut ffn_stream = None;
            let mut ffn_srcs = Vec::new();
            let mut ffn_state = buf(gpu, 16)?;
            if l.p_ffnmix.is_some() {
                ffn_srcs.push(acts.x0);
                for &x in &v.extras { ffn_srcs.push(*l.state_buf(acts, x)); }
                let block_start = v.phys % 6 == 0;
                if block_start && v.phys > 0 { ffn_srcs.push(acts.prev); }
                ffn_srcs.push(acts.res);
                let mut bsrc = ffn_srcs.clone();
                while bsrc.len() < 5 { bsrc.push(acts.dummy); }
                let p = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
                gpu.bind(&p, &[&bsrc[0], &bsrc[1], &bsrc[2], &bsrc[3], &bsrc[4], &l.ffn_q, &acts.dfin]);
                ffn_stream = Some(p);
            }
            let (app_k, app_v, wcopy) = if let Some(s) = if !v.shared && v.slot != v.phys {
                chain.slots[v.slot - 24].as_ref()
            } else { None } {
                let pk = gpu.pipe(Q4_ROWS_SPV, 2, 24)?;
                gpu.bind(&pk, &[&acts.dkc, &s.kc]);
                let pv = gpu.pipe(Q4_ROWS_SPV, 2, 24)?;
                gpu.bind(&pv, &[&acts.dvr, &s.vc]);
                let wc = gpu.pipe(WCOPY_SPV, 6, 32)?;
                gpu.bind(&wc, &[&s.kc, &s.vc, &acts.wck, &acts.wcv, &acts.wnk, &acts.wkb]);
                (Some(pk), Some(pv), Some(wc))
            } else { (None, None, None) };
            // Static copy sets for this visit, batched into one dispatch each.
            let is_sg = v.phys == 11 || v.phys == 17;
            let extra = if !v.shared && v.slot != v.phys {
                chain.slots[v.slot - 24].as_ref()
            } else { None };
            let sh = if v.shared || (is_sg && v.pass == 0) {
                chain.shared_hist[if v.phys == 11 { 0 } else { 1 }].as_ref()
            } else { None };
            let nk = (3 * NKV_ROWS * 4) as u64;
            let np = (3 * 2304 * 4) as u64;
            let nbf = (2304 * 4) as u64;
            // pre: history staged into this layer, plus the prev reset.
            let mut ps: Vec<&Buf> = Vec::new();
            let mut pd: Vec<&Buf> = Vec::new();
            let mut pr: Vec<(usize, usize, u64, u64, u64)> = Vec::new();
            fn push_range<'a>(ps: &mut Vec<&'a Buf>, pd: &mut Vec<&'a Buf>,
                pr: &mut Vec<(usize, usize, u64, u64, u64)>, src: &'a Buf, dst: &'a Buf, n: u64) {
                ps.push(src); pd.push(dst);
                pr.push((ps.len() - 1, pd.len() - 1, 0, 0, n));
            }
            if let Some((hk, hv, hp, hf)) = sh {
                push_range(&mut ps, &mut pd, &mut pr, hk, &l.hist_k, nk);
                push_range(&mut ps, &mut pd, &mut pr, hv, &l.hist_v, nk);
                push_range(&mut ps, &mut pd, &mut pr, hp, &l.hist_post, np);
                push_range(&mut ps, &mut pd, &mut pr, hf, &l.hist_ffn, np);
            } else if let Some(s) = extra {
                push_range(&mut ps, &mut pd, &mut pr, &s.hk, &l.hist_k, nk);
                push_range(&mut ps, &mut pd, &mut pr, &s.hv, &l.hist_v, nk);
                push_range(&mut ps, &mut pd, &mut pr, &s.hp, &l.hist_post, np);
                push_range(&mut ps, &mut pd, &mut pr, &s.hf, &l.hist_ffn, np);
            }
            if let Some(src) = v.reset_prev {
                push_range(&mut ps, &mut pd, &mut pr, l.state_buf(acts, src), &acts.prev, nbf);
            }
            let copy_pre = build_copy_pipe(gpu, &acts.dummy, &ps, &pd, &pr)?;
            // post: prev, block_out, and the history write-back.
            let mut qs: Vec<&Buf> = Vec::new();
            let mut qd: Vec<&Buf> = Vec::new();
            let mut qr: Vec<(usize, usize, u64, u64, u64)> = Vec::new();
            let fsrc: &Buf = if l.p_ffnmix.is_some() { &acts.dffnout } else { &acts.res };
            push_range(&mut qs, &mut qd, &mut qr, fsrc, &acts.prev, nbf);
            if let Some(bo) = v.block_out {
                push_range(&mut qs, &mut qd, &mut qr, fsrc, l.state_buf(acts, bo), nbf);
            }
            if let Some((hk, hv, hp, hf)) = sh {
                if v.shared {
                    if v.pass == 2 {
                        push_range(&mut qs, &mut qd, &mut qr, &l.hist_post, hp, np);
                        push_range(&mut qs, &mut qd, &mut qr, &l.hist_ffn, hf, np);
                    }
                } else if is_sg && v.pass == 0 {
                    push_range(&mut qs, &mut qd, &mut qr, &l.hist_k, hk, nk);
                    push_range(&mut qs, &mut qd, &mut qr, &l.hist_v, hv, nk);
                }
            } else if let Some(s) = extra {
                push_range(&mut qs, &mut qd, &mut qr, &l.hist_k, &s.hk, nk);
                push_range(&mut qs, &mut qd, &mut qr, &l.hist_v, &s.hv, nk);
                push_range(&mut qs, &mut qd, &mut qr, &l.hist_post, &s.hp, np);
                push_range(&mut qs, &mut qd, &mut qr, &l.hist_ffn, &s.hf, np);
            }
            let copy_post = build_copy_pipe(gpu, &acts.dummy, &qs, &qd, &qr)?;
            // 3-tap conv history: shift + insert in one dispatch per buffer,
            // replacing 12 copies. K/V are shift-only on shared (read-only) visits.
            let mut hist: [Option<(Pipe, HistPush)>; 4] = [None, None, None, None];
            {
                let kv_ins = if v.shared { 0u32 } else { 1u32 };
                let specs: [(&Buf, &Buf, u32, u32); 4] = [
                    (&l.hist_k, &acts.dk, NKV_ROWS as u32, kv_ins),
                    (&l.hist_v, &acts.dv, NKV_ROWS as u32, kv_ins),
                    (&l.hist_post, &acts.do_, 2304, 1),
                    (&l.hist_ffn, &acts.dmoe, 2304, 1),
                ];
                for (i, (hb, sb2, rows, ins)) in specs.iter().enumerate() {
                    let p = gpu.pipe(HIST_STEP_SPV, 2, 8)?;
                    gpu.bind(&p, &[hb, sb2]);
                    hist[i] = Some((p, HistPush { rows: *rows, insert: *ins }));
                }
            }
            let _ = vi;
            let ctrl = layer_ctrl[v.phys].clone();
            out.push(VisitPipes { dv: clone_dense(&dvs[v.phys]), ctrl, mix: mix_stream, mix_state,
                mix_srcs, ffn: ffn_stream, ffn_state,
                ffn_srcs, copy_pre, copy_post, hist, app_k, app_v, wcopy });
        }
        Ok(out)
    }

    // ---------------------------------------------------------------- recording

    fn pre_rest_v(gpu: &Gpu, cmd: vk::CommandBuffer, l: &LayerGpu, acts: &Acts, m: usize,
        q0: usize, max_keys: usize, ctl: bool, ring: bool, kv_ro: bool,
        ak: &Pipe, av: &Pipe, wc: Option<&Pipe>, skip_norms: bool, dv: &DenseV) {
        for _ in 0..rn(R_NORMS) {
        if skip_norms { /* ablation: leave normed buffers stale */ }
        else if ctl {
            // One control per plane, normalised in place (llama inkling2.cpp:330-340).
            let rp = RmsPush { n: 2304, eps: l.eps, row0: 0 };
            gpu.dispatch(cmd, &l.p_norm_qc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            if !kv_ro {
                gpu.dispatch(cmd, &l.p_norm_kc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
                gpu.dispatch(cmd, &l.p_norm_vc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            }
        } else {
            // A SWA layer mixes one plane and reads it for Q, K and V.
            let rows = if l.is_swa { [0u32; 3] } else { [0, m as u32, 2 * m as u32] };
            for (p, row0) in [(&l.p_norm_q, rows[0]), (&l.p_norm_k, rows[1]), (&l.p_norm_v, rows[2])] {
                if kv_ro && row0 != 0 { continue; }
                let rp = RmsPush { n: 2304, eps: l.eps, row0 };
                gpu.dispatch(cmd, p, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            }
        }
        gpu.barrier(cmd);
        }
        for _ in 0..rn(R_Q) { dense_or_old(gpu, cmd, &dv.q, &l.q, m); }
        for _ in 0..rn(R_K) { if !kv_ro { dense_or_old(gpu, cmd, &dv.k, &l.k, m); } }
        for _ in 0..rn(R_V) { if !kv_ro { dense_or_old(gpu, cmd, &dv.v, &l.v, m); } }
        for _ in 0..rn(R_REL) { dense_or_old(gpu, cmd, &dv.rel, &l.rel, m); }
        for _ in 0..rn(R_SINK) { dense_or_old(gpu, cmd, &dv.sink, &l.sink, m); }
        for _ in 0..rn(R_GATE) { dense_or_old(gpu, cmd, &dv.gate, &l.gate, m); }
        if !kv_ro {
            match (&dv.dynk, &l.dynk) {
                (Some(d), Some(o)) => dense_or_old(gpu, cmd, d, o, m),
                (_, Some(o)) => o.dispatch(gpu, cmd, m),
                _ => {}
            }
            match (&dv.dynv, &l.dynv) {
                (Some(d), Some(o)) => dense_or_old(gpu, cmd, d, o, m),
                (_, Some(o)) => o.dispatch(gpu, cmd, m),
                _ => {}
            }
        }
        gpu.barrier(cmd);
        let qp = HeadRotPush { n_heads: NH as u32, hd: HD as u32, cap: l.cap_q, eps: l.eps, mode: 0, rot: wht_on() as u32 };
        let rp2 = HeadPush { n_heads: NH as u32, hd: NREL as u32, cap: l.cap_r, eps: l.eps, mode: 0 };
        for _ in 0..rn(R_HEADQR) {
        gpu.dispatch(cmd, &l.p_head_q, bytemuck::bytes_of(&qp), (m as u32, NH as u32, 1));
        gpu.dispatch(cmd, &l.p_head_r, bytemuck::bytes_of(&rp2), (m as u32, NH as u32, 1));
        }
        if kv_ro { gpu.barrier(cmd); return; }
        let cp = ConvPush { n_ch: NKV_ROWS as u32, n_heads: NKV as u32, n_tokens: m as u32,
            inv_scale: if l.is_swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 },
            has_dyn: if l.is_swa { 0 } else { 1 } };
        // head_q/head_r write dnq/drc; conv_k/conv_v read dnk/dnv. Disjoint, so
        // they share the barrier that publishes all four.
        for _ in 0..rn(R_CONV) {
        gpu.dispatch(cmd, &l.p_conv_k, bytemuck::bytes_of(&cp), conv_grid(m * NKV_ROWS));
        gpu.dispatch(cmd, &l.p_conv_v, bytemuck::bytes_of(&cp), conv_grid(m * NKV_ROWS));
        }
        gpu.barrier(cmd);
        let kp = HeadRotPush { n_heads: NKV as u32, hd: HD as u32, cap: l.cap_q, eps: l.eps, mode: 0, rot: wht_on() as u32 };
        let vp = HeadRotPush { n_heads: NKV as u32, hd: HD as u32, cap: 0.0, eps: l.eps, mode: 1, rot: wht_on() as u32 };
        gpu.dispatch(cmd, &l.p_head_k, bytemuck::bytes_of(&kp), (m as u32, NKV as u32, 1));
        gpu.dispatch(cmd, &l.p_head_v, bytemuck::bytes_of(&vp), (m as u32, NKV as u32, 1));
        gpu.barrier(cmd);
        if ring {
            let nblocks = (m + BQ - 1) / BQ;
            let z = ((WINDOW_CAP * 20) as u32 + 255) / 256;
            for _ in 0..rn(R_APPEND) {
            for b in 0..nblocks {
                let nb = (m - b * BQ).min(BQ);
                let ap = AppendPush { n_heads: NKV as u32, max_keys: max_keys as u32,
                    key0: (q0 + b * BQ) as u32, n_tokens: nb as u32, tok0: (b * BQ) as u32, ring: 1 };
                gpu.dispatch(cmd, ak, bytemuck::bytes_of(&ap), grid64(nb * NKV * 4));
                gpu.dispatch(cmd, av, bytemuck::bytes_of(&ap), append_grid(v3_serve(), nb));
                gpu.barrier(cmd);
                if let Some(pc) = wc {
                    let wp = WCopyPush { n_q: nb as u32, n_kv_heads: NKV as u32,
                        window_cap: WINDOW_CAP as u32, max_keys: max_keys as u32,
                        q0: (q0 + b * BQ) as u32, ring: 1, b0: b as u32 };
                    gpu.dispatch(cmd, pc, bytemuck::bytes_of(&wp), (1, NKV as u32, z));
                    gpu.barrier(cmd);
                }
            }
            }
            return;
        }
        let ap = AppendPush { n_heads: NKV as u32, max_keys: max_keys as u32,
            key0: q0 as u32, n_tokens: m as u32, tok0: 0, ring: 0 };
        for _ in 0..rn(R_APPEND) {
        gpu.dispatch(cmd, ak, bytemuck::bytes_of(&ap), grid64(m * NKV * 4));
        gpu.dispatch(cmd, av, bytemuck::bytes_of(&ap), append_grid(v3_serve(), m));
        }
        gpu.barrier(cmd);
        if let Some(pc) = wc {
            let wp = WCopyPush { n_q: m as u32, n_kv_heads: NKV as u32,
                window_cap: WINDOW_CAP as u32, max_keys: max_keys as u32, q0: q0 as u32, ring: 0, b0: 0 };
            let nblocks = ((m + BQ - 1) / BQ) as u32;
            let z = ((WINDOW_CAP * 20) as u32 + 255) / 256;
            gpu.dispatch(cmd, pc, bytemuck::bytes_of(&wp), (nblocks, NKV as u32, z));
            gpu.barrier(cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_visit(gpu: &Gpu, cmd: vk::CommandBuffer, chain: &Chain, bank: &LayerBank,
        vp: &VisitPipes, vi: usize, q0: usize, clock: u32, attn_mode: u8,
        p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2, sel: Option<&SelState>,
        qd: Option<&QueryDump>, trace: Option<&Buf>,
        cd: Option<&CtrlDiff>, dump: Option<&StageDump>, dump_row: usize) {
        let v = &chain.visits[vi];
        let li = v.phys;
        let l = &chain.layers[li];
        let acts = &chain.acts;
        let is_sg = li == 11 || li == 17;
        let extra = if !v.shared && v.slot != li { chain.slots[v.slot - 24].as_ref() } else { None };
        let sh = if v.shared || (is_sg && v.pass == 0) {
            chain.shared_hist[if li == 11 { 0 } else { 1 }].as_ref()
        } else { None };
        let nk = (3 * NKV_ROWS * 4) as u64;
        let np = (3 * 2304 * 4) as u64;
        let nb = (2304 * 4) as u64;
        let n_keys = q0 + 1;
        // Cheap KV-container control: truncate the global attention loop to a
        // fraction of the keys (scores and vsum both use this bound). SWA is
        // untouched. Answers are wrong by design; this is a time experiment.
        let attn_keys = if l.is_swa { n_keys } else { kv_clamp(n_keys) };

        if !abl(A_COPIES) {
            if let Some((p, push)) = &vp.copy_pre {
                for _ in 0..rn(R_COPY) { gpu.dispatch(cmd, p, bytemuck::bytes_of(push), (push.n, 1, 1)); }
            }
        }
        gpu.barrier(cmd);
        if !abl(A_MIX) {
        if let Some(p) = &vp.mix {
            let mp = MixPush6 { n: 2304, n_states: vp.mix_srcs.len() as u32,
                n_queries: l.nq as u32, n_tokens: 1, eps: l.eps, scale: 1.0 / (2304.0f32).sqrt() };
            for _ in 0..rn(R_MIX) { gpu.dispatch(cmd, p, bytemuck::bytes_of(&mp), (1, l.nq as u32, 1)); }
            gpu.barrier(cmd);
        }
        }
        if v.pass > 0 && !abl(A_CTRL) {
            // Q, K and V each get their own control (llama inkling2.cpp:330-335).
            for _ in 0..rn(R_CTRL) {
                match (cd, vp.ctrl.as_ref()) {
                    // --ctrl-diff: run the serial path first, copy its three
                    // outputs, then the grouped path into the other slot. The
                    // control block is pure w.r.t. its inputs (dmix + the state
                    // blocks), so both paths see identical inputs.
                    (Some(d), Some(cp)) => {
                        for &j in &[0usize, 1, 2] {
                            record_ctrl_v(gpu, cmd, l, &vp.dv, acts, 1, j, v.pass);
                        }
                        for (k, b) in [&acts.dnq, &acts.dnk, &acts.dnv].iter().enumerate() {
                            gpu.cmd_copy(cmd, b, 0, &d.dump,
                                (((vi * 2) * 3 + k) * 9216) as u64, 9216);
                        }
                        gpu.barrier(cmd);
                        record_ctrl_grp(gpu, cmd, l, cp, acts, 1, v.pass);
                        for (k, b) in [&acts.dnq, &acts.dnk, &acts.dnv].iter().enumerate() {
                            gpu.cmd_copy(cmd, b, 0, &d.dump,
                                (((vi * 2 + 1) * 3 + k) * 9216) as u64, 9216);
                        }
                    }
                    (_, Some(cp)) => record_ctrl_grp(gpu, cmd, l, cp, acts, 1, v.pass),
                    _ => {
                        for &j in &[0usize, 1, 2] {
                            record_ctrl_v(gpu, cmd, l, &vp.dv, acts, 1, j, v.pass);
                        }
                    }
                }
            }
            gpu.barrier(cmd);
        }
        let mkeys = extra.map(|s| (s.kc.size / (NKV as u64 * 80)) as usize)
            .unwrap_or((l.kcache.size / (NKV as u64 * 80)) as usize);
        let (ak, av, wc) = if let (Some(k), Some(v2), Some(w)) = (&vp.app_k, &vp.app_v, &vp.wcopy) {
            (k, v2, Some(w))
        } else { (&l.p_append_k, &l.p_append_v, l.p_wcopy.as_ref()) };
        if !abl(A_PRE) {
            pre_rest_v(gpu, cmd, l, acts, 1, q0, mkeys,
                v.pass > 0, l.is_swa && mkeys == WINDOW_CAP, v.shared, ak, av, wc, abl(A_NORMS), &vp.dv);
        }
        // The query this visit will score with, before the next visit overwrites
        // dqc. pre_rest_v leaves a barrier after head_q, but one here is cheap
        // and makes the copy independent of that detail.
        if let Some(q) = qd {
            if let Some(s) = q.slot[vi] {
                gpu.barrier(cmd);
                gpu.cmd_copy(cmd, &acts.dqc, 0, &q.buf, (s * NH * HD * 4) as u64, (NH * HD * 4) as u64);
            }
        }
        // Slope probes for the two dynamic K/V conv projections, which are the
        // only prefill-GEMM dispatches left on the decode path (shape 32x2304 F32).
        for (bit, dm) in [(R_DYNK, &l.dynk), (R_DYNV, &l.dynv)] {
            if RPT_BIT.load(std::sync::atomic::Ordering::Relaxed) == bit {
                if let Some(d) = dm {
                    for _ in 0..rn(bit) {
                        match bit {
                            R_DYNK => match &vp.dv.dynk {
                                Some(g) => dense_or_old(gpu, cmd, g, d, 1),
                                None => d.dispatch(gpu, cmd, 1),
                            },
                            _ => match &vp.dv.dynv {
                                Some(g) => dense_or_old(gpu, cmd, g, d, 1),
                                None => d.dispatch(gpu, cmd, 1),
                            },
                        }
                    }
                    gpu.barrier(cmd);
                }
            }
        }
        if !abl(A_ATTN) {
        if l.is_swa {
            // Patch B (docs/swa-unify.md): the m=1 decode runs the *same*
            // `attn_window` kernel that the m=4 verify pass uses, so the two
            // arms are bit-exact by construction instead of by tolerance.
            // `attn_window` is chunk-boundary invariant and reads the same
            // compact ring plane `[q0-1023 .. q0]` at the same relative
            // distance, so n_q=1 and n_q=4 agree per query.
            // INKLING_SWA_LEGACY=1 restores the two-pass window kernel for A/B.
            let legacy = std::env::var("INKLING_SWA_LEGACY").is_ok();
            match attn2.win.as_deref() {
                Some(w) if legacy => {
                    for _ in 0..rn(R_ATTNS) { w.dispatch(gpu, cmd, li, q0, n_keys); }
                }
                _ => {
                    for _ in 0..rn(R_ATTNS) {
                        l.record_attn(gpu, cmd, acts, 1, q0, n_keys, 0, 1, true);
                    }
                }
            }
        } else if attn_mode == 2 {
            for _ in 0..rn(R_ATTNG) { attn2.dispatch(gpu, cmd, li, q0, attn_keys); }
        } else if attn_mode == 3 {
            for _ in 0..rn(R_ATTNG) { attn2.dispatch_fused(gpu, cmd, li, q0, attn_keys); }
        } else if attn_mode == 4 {
            // Sparse KV: select from the pq88w sketch over this query, read the
            // selected rows in place through the index list, fold the tail.
            if let Some(s) = sel {
                for _ in 0..rn(R_ATTNG) {
                    s.select(gpu, cmd, li, q0, attn_keys);
                    s.attend(gpu, cmd, li, q0, attn_keys);
                }
            } else {
                l.record_attn(gpu, cmd, acts, 1, q0, attn_keys, 0, 1, true);
            }
        } else if attn_mode == 1 {
            let p = p_fast[li].as_ref().expect("fast pipe");
            let n_chunks = ((attn_keys + FCHUNK - 1) / FCHUNK) as u32;
            let fp = FastPush {
                n_keys: attn_keys as u32, max_keys: (l.kcache.size / (NKV as u64 * 80)) as u32,
                n_heads: NH as u32, n_kv_heads: NKV as u32, hd: HD as u32,
                window: 0, extent: EXTENT, scale: 1.0 / (HD as f32).sqrt(),
                query_pos: q0 as u32, tau: tau_of(q0, TAU_ALPHA) as f32,
                chunk_start: 0, chunk_keys: FCHUNK as u32, n_chunks,
            };
            gpu.dispatch(cmd, p, bytemuck::bytes_of(&fp), (NH as u32 * n_chunks, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, p_comb,
                bytemuck::bytes_of(&CombPush { n_chunks, n_heads: NH as u32, hd: HD as u32 }),
                (NH as u32, 1, 1));
            gpu.barrier(cmd);
        } else {
            l.record_attn(gpu, cmd, acts, 1, q0, attn_keys, 0, 1, true);
        }
        }
        if !abl(A_POST) { record_post_v(gpu, cmd, l, &vp.dv, acts, 1, &chain.p_add); }
        let has_ffn = l.p_ffnmix.is_some();
        if has_ffn {
            if !abl(A_FFNMIX) {
            if let Some(p) = &vp.ffn {
                let mp = MixPush6 { n: 2304, n_states: vp.ffn_srcs.len() as u32,
                    n_queries: 1, n_tokens: 1, eps: l.eps, scale: 1.0 / (2304.0f32).sqrt() };
                for _ in 0..rn(R_FFNMIX) { gpu.dispatch(cmd, p, bytemuck::bytes_of(&mp), (1, 1, 1)); }
                gpu.barrier(cmd);
            }
            if v.pass > 0 && !abl(A_FFNCTRL) {
                // j=3 was the last control still on `LayerGpu::record_ctrl`,
                // i.e. four 64x2304 prefill-GEMM projections at m=1: 357 us per
                // visit, 8.6 ms/token. record_ctrl_v is the same arithmetic on
                // f32_gemv at ~60 us, but the dot is not bit-identical and it
                // is the first QA drop (10/10 -> 8/10 at 7e57012). Default is
                // the old path; INKLING_FAST_FFNCTRL=1 opts into the fast one.
                let fast_ffnctrl = std::env::var("INKLING_FAST_FFNCTRL").is_ok()
                    && std::env::var("INKLING_OLD_FFNCTRL").is_err();
                if fast_ffnctrl {
                    for _ in 0..rn(R_FFNCTRL) {
                        record_ctrl_v(gpu, cmd, l, &vp.dv, acts, 1, 3, v.pass);
                    }
                } else {
                    for _ in 0..rn(R_FFNCTRL) { l.record_ctrl(gpu, cmd, acts, 1, 3, v.pass); }
                }
            }
            }
            if !abl(A_ROUTER) {
            for _ in 0..rn(R_ROUTER) {
            gpu.dispatch(cmd, l.p_ffnnorm.as_ref().unwrap(),
                bytemuck::bytes_of(&RmsPush { n: 2304, eps: l.eps, row0: 0 }), (1, 1, 1));
            gpu.barrier(cmd);
            dmat(gpu, cmd, &vp.dv.router);
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &bank.p_route,
                bytemuck::bytes_of(&RoutePush { n_expert: 128, n_used: 8, w_scale: 8.0 }), (1, 1, 1));
            gpu.barrier(cmd);
            }
            }
            if let Some(tb) = trace {
                gpu.cmd_copy(cmd, &acts.dids, 0, tb, (vi * 32) as u64, 32);
                gpu.barrier(cmd);
            }
            if !abl(A_LOOKUP) {
            for _ in 0..rn(R_LOOKUP) {
            gpu.dispatch(cmd, &bank.p_slot,
                bytemuck::bytes_of(&SlotPush { n_used: 8, n_slots: bank.n_slots,
                    n_pin: bank.n_pin, clock, expert_words: bank.gu_words4 * 4 + bank.dn_words4 * 4 }),
                (1, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &bank.p_gather_gu, bytemuck::bytes_of(&bank.gu_words4),
                ((bank.gu_words4 + 255) / 256, 8, 1));
            gpu.dispatch(cmd, &bank.p_gather_dn, bytemuck::bytes_of(&bank.dn_words4),
                ((bank.dn_words4 + 255) / 256, 8, 1));
            gpu.barrier(cmd);
            }
            }
            if !abl(A_GU) {
            for _ in 0..rn(R_GU) { m1_note(M1_KIND_GEMV, "expert_gu", (bank.gu_grid, 8, 1), 1);
                gpu.dispatch(cmd, &bank.p_gu,
                bytemuck::bytes_of(&DynPush4 { n_rows: 2304, n_blocks: 9, rows_per_expert: 2304, x_stride: 0 }),
                (bank.gu_grid, 8, 1));
            gpu.barrier(cmd);
            }
            }
            if !abl(A_SITU) {
            for _ in 0..rn(R_SITU) { gpu.dispatch(cmd, &bank.p_situ,
                bytemuck::bytes_of(&SituPush5 { n_ff: 1152, n_total: 8 * 1152, n_experts: 8, beta: 4.0, lb: 25.0 }),
                ((8 * 1152 + 63) / 64, 1, 1));
            gpu.barrier(cmd);
            }
            }
            if !abl(A_DN) {
            for _ in 0..rn(R_DN) { m1_note(M1_KIND_GEMV, "expert_dn", (bank.dn_grid, 8, 1), 1);
                gpu.dispatch(cmd, &bank.p_dn,
                bytemuck::bytes_of(&DynPush4 { n_rows: 2304, n_blocks: 18, rows_per_expert: 2304, x_stride: 1152 }),
                (bank.dn_grid, 8, 1));
            gpu.barrier(cmd);
            }
            }
            if !abl(A_WSUM) {
            for _ in 0..rn(R_WSUM) { gpu.dispatch(cmd, &bank.p_wsum,
                bytemuck::bytes_of(&SumPush { n_experts: 8, n_embd: 2304 }), ((2304 + 255) / 256, 1, 1));
            gpu.barrier(cmd);
            }
            }
            if !abl(A_FFNPOST) {
            gpu.dispatch(cmd, l.p_ffnconv.as_ref().unwrap(),
                bytemuck::bytes_of(&ConvPush { n_ch: 2304, n_heads: 0, n_tokens: 1,
                    inv_scale: 1.0 / 5.0f32.sqrt(), has_dyn: 0 }), conv_grid(2304));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, l.p_ffnadd.as_ref().unwrap(),
                bytemuck::bytes_of(&StorePush { n: 2304 }), grid64(2304));
            gpu.barrier(cmd);
            }
        }
        if !abl(A_HIST) {
            for _ in 0..rn(R_HIST) {
                for h in vp.hist.iter().flatten() {
                    gpu.dispatch(cmd, &h.0, bytemuck::bytes_of(&h.1), (1, 1, 1));
                }
            }
            gpu.barrier(cmd);
            if let Some((p, push)) = &vp.copy_post {
                for _ in 0..rn(R_COPY) { gpu.dispatch(cmd, p, bytemuck::bytes_of(push), (push.n, 1, 1)); }
            }
        }
        // Pass 0 owns its shortconv state; snapshot it before passes 1/2 reuse
        // the layer's hist_* scratch. record_token restores it after the visits.
        if v.pass == 0 && chain.pass0_on {
            if let Some(p) = &chain.pass0[li] {
                for _ in 0..rn(R_PASS0) {
                    gpu.cmd_copy(cmd, &l.hist_k, 0, &p.hk, 0, nk);
                    gpu.cmd_copy(cmd, &l.hist_v, 0, &p.hv, 0, nk);
                    gpu.cmd_copy(cmd, &l.hist_post, 0, &p.hp, 0, np);
                    gpu.cmd_copy(cmd, &l.hist_ffn, 0, &p.hf, 0, np);
                }
            }
        }
        let nopbit = RPT_BIT.load(std::sync::atomic::Ordering::Relaxed);
        if nopbit == R_NOPD || nopbit == R_NOPDB {
            let nopb = nopbit == R_NOPDB;
            for _ in 0..rn(nopbit) {
                gpu.dispatch(cmd, &l.p_sigmul, bytemuck::bytes_of(&StorePush { n: 1 }), (1, 1, 1));
                if nopb { gpu.barrier(cmd); }
            }
        }
        if let Some(d) = dump {
            d.capture(gpu, cmd, acts, vi, dump_row, 1);
            if li == 0 && std::env::var("INKLING_DUMP_KV").is_ok() {
                d.capture_kv(gpu, cmd, l, q0, vi, dump_row);
            }
        }
        gpu.barrier(cmd);
    }

    struct HeadStatic {
        mix: Pipe,
        states: Buf,
        /// Per-visit `acts.prev` snapshots for the INKLING_VISDUMP bisect.
        vis_prev: Buf,
    }

    /// Two pre-allocated command buffers so the next token's recording overlaps
    /// the current token's GPU execution. The input embedding is written only
    /// after the previous token's argmax is known, just before submission.
    struct TokPipe {
        pool: ash::vk::CommandPool,
        cmds: [vk::CommandBuffer; 2],
        x0h: [Buf; 2],
        idxh: [Buf; 2],
        cnth: [Buf; 2],
        logitsh: [Buf; 2],
        n_unpadded: usize,
        cur: usize,
        pending: Option<usize>,
        rec_ms: [f64; 2],
        submitted: [Option<Instant>; 2],
    }

    impl TokPipe {
        fn new(gpu: &Gpu, n_unpadded: usize) -> Result<Self> {
            let pool = unsafe {
                gpu.device.create_command_pool(
                    &ash::vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.qfam)
                        .flags(ash::vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)?
            };
            let cmds = unsafe {
                gpu.device.allocate_command_buffers(
                    &ash::vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(ash::vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(2))?
            };
            let usage = ash::vk::BufferUsageFlags::STORAGE_BUFFER
                | ash::vk::BufferUsageFlags::TRANSFER_SRC
                | ash::vk::BufferUsageFlags::TRANSFER_DST;
            let x0h = [gpu.create_buffer(9216, usage, true)?, gpu.create_buffer(9216, usage, true)?];
            let idxh = [gpu.create_buffer(4, usage, true)?, gpu.create_buffer(4, usage, true)?];
            let cnth = [gpu.create_buffer(16, usage, true)?, gpu.create_buffer(16, usage, true)?];
            let lb = (n_unpadded * 4) as u64;
            let logitsh = [gpu.create_buffer(lb, usage, true)?, gpu.create_buffer(lb, usage, true)?];
            Ok(Self { pool, cmds: [cmds[0], cmds[1]], x0h, idxh, cnth, logitsh, n_unpadded, cur: 0,
                pending: None, rec_ms: [0.0; 2], submitted: [None; 2] })
        }

        #[allow(clippy::too_many_arguments)]
        fn prepare(&mut self, gpu: &Gpu, chain: &Chain, bank: &Bank, vps: &[VisitPipes],
            p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2, sel: Option<&SelState>,
            qd: Option<&QueryDump>, head: &HeadStatic, q0: usize, token_idx: usize, attn_mode: u8,
            dump: Option<&StageDump>, dump_row: usize) -> Result<()> {
            let i = self.cur;
            let t = Instant::now();
            unsafe {
                gpu.device.begin_command_buffer(self.cmds[i],
                    &ash::vk::CommandBufferBeginInfo::default()
                        .flags(ash::vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            }
            record_token(gpu, self.cmds[i], chain, bank, vps, p_fast, p_comb, attn2, sel, qd, head,
                &self.x0h[i], &self.idxh[i], &self.cnth[i], &self.logitsh[i], q0, token_idx, attn_mode,
                None, dump, dump_row);
            unsafe { gpu.device.end_command_buffer(self.cmds[i])?; }
            self.rec_ms[i] = t.elapsed().as_secs_f64() * 1e3;
            Ok(())
        }

        fn commit(&mut self, gpu: &Gpu, xs: &[f32]) -> Result<()> {
            let i = self.cur;
            map_write(gpu, &self.x0h[i], &f32_bytes(xs))?;
            unsafe {
                let submit = ash::vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmds[i]));
                gpu.device.queue_submit(gpu.queue, &[submit], ash::vk::Fence::null())?;
            }
            self.submitted[i] = Some(Instant::now());
            self.pending = Some(i);
            self.cur ^= 1;
            Ok(())
        }

        fn wait(&mut self, gpu: &Gpu) -> Result<(u32, Vec<f32>, [u32; 4], f64, f64)> {
            let i = self.pending.ok_or_else(|| anyhow::anyhow!("no pending token"))?;
            unsafe { gpu.device.queue_wait_idle(gpu.queue)?; }
            let wall = self.submitted[i].map(|t| t.elapsed().as_secs_f64() * 1e3).unwrap_or(0.0);
            self.submitted[i] = None;
            let out = u32::from_le_bytes(map_read(gpu, &self.idxh[i], 4)?.try_into().unwrap());
            let c = map_read(gpu, &self.cnth[i], 16)?;
            let cnt = [u32::from_le_bytes(c[0..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..8].try_into().unwrap()),
                u32::from_le_bytes(c[8..12].try_into().unwrap()),
                u32::from_le_bytes(c[12..16].try_into().unwrap())];
            let lg = bytes_to_f32(&map_read(gpu, &self.logitsh[i], self.n_unpadded * 4)?);
            self.pending = None;
            Ok((out, lg, cnt, self.rec_ms[i], wall))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_token(gpu: &Gpu, cmd: vk::CommandBuffer, chain: &Chain, bank: &Bank,
        vps: &[VisitPipes], p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2,
        sel: Option<&SelState>, qd: Option<&QueryDump>, head: &HeadStatic, x0h: &Buf, idxh: &Buf, cnth: &Buf,
        logitsh: &Buf, q0: usize, token_idx: usize, attn_mode: u8,
        cd: Option<&CtrlDiff>, dump: Option<&StageDump>, dump_row: usize) {
        let acts = &chain.acts;
        let dump_vis = std::env::var("INKLING_VISDUMP").is_ok();
        if token_idx == 0 { let _ = m1_take_gemm(); }
        use std::sync::atomic::Ordering as O;
        let c0 = (gpu::DISPATCHES.load(O::Relaxed), gpu::BARRIERS.load(O::Relaxed),
            gpu::BARRIERS_SKIPPED.load(O::Relaxed), gpu::COPIES.load(O::Relaxed));
        gpu.cmd_fill(cmd, &acts.prev, 0, acts.prev.size, 0);
        for b2 in &acts.blocks {
            gpu.cmd_fill(cmd, b2, 0, b2.size, 0);
        }
        gpu.cmd_fill(cmd, &bank.counters, 0, 16, 0);
        gpu.cmd_copy(cmd, x0h, 0, &acts.x0, 0, 9216);
        gpu.barrier(cmd);
        let skip_p2 = std::env::var("INKLING_SKIP_PASS2").is_ok();
        for vi in 0..chain.visits.len() {
            if skip_p2 && chain.visits[vi].pass == 2 { continue; }
            let li = chain.visits[vi].phys;
            let clock = 1 + (token_idx as u32) * 64 + vi as u32;
            let trace = if TRACE_ROUTES.load(std::sync::atomic::Ordering::Relaxed) {
                Some(&bank.trace)
            } else { None };
            record_visit(gpu, cmd, chain, &bank.layers[li], &vps[vi], vi, q0, clock, attn_mode, p_fast, p_comb, attn2, sel, qd, trace, cd, dump, dump_row);
            if dump_vis {
                gpu.cmd_copy(cmd, &acts.prev, 0, &head.vis_prev, (vi * 9216) as u64, 9216);
                gpu.barrier(cmd);
            }
        }
        // Leave every loop layer at its pass-0 shortconv state for the next
        // token. Without this, pass 0 would continue from pass 2's history.
        for li in 6..18usize {
            if !chain.pass0_on || li == 11 || li == 17 { continue; }
            if let Some(p) = &chain.pass0[li] {
                let l = &chain.layers[li];
                for _ in 0..rn(R_PASS0) {
                    gpu.cmd_copy(cmd, &p.hk, 0, &l.hist_k, 0, (3 * NKV_ROWS * 4) as u64);
                    gpu.cmd_copy(cmd, &p.hv, 0, &l.hist_v, 0, (3 * NKV_ROWS * 4) as u64);
                    gpu.cmd_copy(cmd, &p.hp, 0, &l.hist_post, 0, (3 * 2304 * 4) as u64);
                    gpu.cmd_copy(cmd, &p.hf, 0, &l.hist_ffn, 0, (3 * 2304 * 4) as u64);
                }
            }
        }
        gpu.barrier(cmd);
        let h = chain.head.as_ref().unwrap();
        for _ in 0..rn(R_HEAD) {
        // serve's head mix is DEPTH_MIX over one 5-state buffer (HeadGpu's own
        // 7-binding p_mix is not used here), so this gather is load-bearing.
        for (i, src) in [&acts.x0, &acts.blocks[0], &acts.blocks[1], &acts.blocks[2], &acts.prev].iter().enumerate() {
            gpu.cmd_copy(cmd, src, 0, &head.states, (i * 9216) as u64, 9216);
        }
        gpu.barrier(cmd);
        let eps = chain.layers[0].eps;
        gpu.dispatch(cmd, &head.mix,
            bytemuck::bytes_of(&MixPush5 { n: 2304, n_states: 5, n_queries: 1, eps, scale: 1.0 / (2304.0f32).sqrt() }),
            (1, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &h.p_norm, bytemuck::bytes_of(&RmsPush { n: 2304, eps, row0: 0 }), (1, 1, 1));
        gpu.barrier(cmd);
        m1_note(M1_KIND_GEMV, "head_iq4xs", ((h.n_vocab + 7) / 8, 1, 1), 1);
        gpu.dispatch(cmd, &h.p_head,
            bytemuck::bytes_of(&HeadPush2 { n_rows: h.n_vocab, n_blocks: 9 }), ((h.n_vocab + 7) / 8, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &h.p_soft,
            bytemuck::bytes_of(&SoftPush { n: h.n_unpadded, cap: h.softcap }), ((h.n_unpadded + 255) / 256, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &h.p_arg, bytemuck::bytes_of(&StorePush { n: h.n_unpadded }), (1, 1, 1));
        gpu.barrier(cmd);
        gpu.cmd_copy(cmd, &h.idx, 0, idxh, 0, 4);
        gpu.cmd_copy(cmd, &h.capped, 0, logitsh, 0, (h.n_unpadded * 4) as u64);
        gpu.cmd_copy(cmd, &bank.counters, 0, cnth, 0, 16);
        gpu.barrier(cmd);
        }
        // Task 4: the m=1 GEMM regression detector. MatGpu/ExpGemm counted every
        // row-tiled GEMM dispatched with m<8 while this token was recorded.
        let n_m1 = m1_take_gemm();
        if n_m1 > 0 {
            if !M1_ALARMED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("m1-audit: ALARM {n_m1} row-tiled GEMM dispatch(es) at m<8 in token {}; \
                    run with INKLING_M1_LOG=1 for the name, grid and m of every matmul", token_idx);
            }
        } else if token_idx == 0 && !M1_SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("m1-audit: clean: 0 row-tiled GEMM dispatches at m<8 in token 0 \
                (INKLING_M1_LOG=1 lists every matmul's name, grid and m)");
        }
        TOK_DIS.store(gpu::DISPATCHES.load(O::Relaxed) - c0.0, O::Relaxed);
        TOK_BAR.store(gpu::BARRIERS.load(O::Relaxed) - c0.1, O::Relaxed);
        TOK_BAR_SKIP.store(gpu::BARRIERS_SKIPPED.load(O::Relaxed) - c0.2, O::Relaxed);
        TOK_COPY.store(gpu::COPIES.load(O::Relaxed) - c0.3, O::Relaxed);
    }

    // ---------------------------------------------------------------- speculative verify (m=4)
    //
    // One m=4 forward per verify pass, on serve-500k's resident bank graph:
    //   * dense + loop projections: the `*_gemv_rows4` kernels, i.e. the m=1
    //     GEMV shape with four accumulators. Each row's dot is bit-identical to
    //     the m=1 kernel (same expression order, same tree), so exactness is by
    //     construction rather than by tolerance.
    //   * global attention: `attn_fast_rows4`, the split-K launch with
    //     attn_prefill2's QPT idea (four queries per key decode). SWA attention
    //     reuses attn_window, which already carries n_q and the ring cache.
    //   * KV append / conv / norms: the existing m-aware kernels, n_tokens=4.
    //   * head: `iq4xs_head_rows4` (one 246 MB read for four logit rows) and
    //     `argmax_rows` (4 indices, 16 B download).
    //   * experts: the resident bank per row. This first landing runs the four
    //     rows' router top-8 and expert FFN sequentially on the same scratch
    //     (four x-rows are not yet shared across an expert union); the bytes
    //     are 4 x 0.86 GB instead of the 2.07 GB union. The union kernel is the
    //     one remaining piece, stated in the report and docs/spec-verify.md.
    //   * conv history: captures into a 7-row stack per target (3 pre-pass rows
    //     + 4 batch rows), then repairs rows A-2..A after the pass. That makes
    //     pos = q0+A+1 the only rollback.
    //
    // The m=1 path is untouched, so G1 can still compare against
    // token-bank51-verify.txt.

    const SPEC_ROWS: usize = 4;
    const ATTN4_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_rows4.spv");
    const ATTN4_COMB_SPV: &[u8] = include_bytes!("../../shaders/attn_fast_combine_rows4.spv");
    const Q8R4_SPV: &[u8] = include_bytes!("../../shaders/q8_0_gemv_rows4.spv");
    const Q6R4_SPV: &[u8] = include_bytes!("../../shaders/q6_k_gemv_rows4.spv");
    const Q5R4_SPV: &[u8] = include_bytes!("../../shaders/q5k_gemv_rows4.spv");
    const Q4R4_SPV: &[u8] = include_bytes!("../../shaders/q4k_gemv_rows4.spv");
    const F32R4_SPV: &[u8] = include_bytes!("../../shaders/f32_gemv_rows4.spv");
    const HEADR4_SPV: &[u8] = include_bytes!("../../shaders/iq4xs_head_rows4.spv");
    const SOFT_ROWS_SPV: &[u8] = include_bytes!("../../shaders/softcap_rows.spv");
    const ARGMAX_ROWS_SPV: &[u8] = include_bytes!("../../shaders/argmax_rows.spv");
    // Exact 4-query two-pass attention: the shipped attn_scores/vsum/reduce
    // arithmetic with a row dimension, so row j is bit-identical to the m=1
    // default two-pass path.
    const SCORES4_SPV: &[u8] = include_bytes!("../../shaders/attn_scores4.spv");
    const VSUM4_SPV: &[u8] = include_bytes!("../../shaders/attn_vsum4.spv");
    const STATS4_SPV: &[u8] = include_bytes!("../../shaders/attn_stats4.spv");
    const VSUM4_RED_SPV: &[u8] = include_bytes!("../../shaders/attn_vsum4_reduce.spv");

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Rows4Push { n_rows: u32, n_blocks: u32, x_stride: u32, y_stride: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Attn4Push {
        n_keys: u32, max_keys: u32, n_heads: u32, n_kv_heads: u32, hd: u32,
        window: u32, extent: u32, scale: f32, query_pos: u32, n_q: u32,
        chunk_start: u32, chunk_keys: u32, n_chunks: u32,
        tau0: f32, tau1: f32, tau2: f32, tau3: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Comb4Push { n_chunks: u32, n_heads: u32, hd: u32, n_q: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SoftRowsPush { n_rows: u32, n: u32, cap: f32, stride: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct ArgmaxRowsPush { n: u32, stride: u32 }

    struct DMat4 { p: Pipe, n_rows: u32, k: u32, n_blocks: u32 }

    fn rows4_mat(gpu: &Gpu, m: &MatGpu, x: &Buf, y: &Buf, what: &'static str) -> Result<Option<DMat4>> {
        let n_rows = m.n_rows;
        let k = m.k;
        let row = m._w.size / n_rows.max(1) as u64;
        let (spv, n_blocks) = if row == (k as u64 / 32) * 36 { (Q8R4_SPV, k / 32) }
            else if row == (k as u64 / 256) * 212 { (Q6R4_SPV, k / 256) }
            else if row == (k as u64 / 256) * 176 { (Q5R4_SPV, k / 256) }
            else if row == (k as u64 / 256) * 144 { (Q4R4_SPV, k / 256) }
            else if row == k as u64 * 4 { (F32R4_SPV, k) }
            else { return Ok(None) };
        let p = gpu.pipe(spv, 3, 16).with_context(|| format!("rows4 pipe {what} row {row}"))?;
        gpu.bind(&p, &[&m._w, x, y]);
        Ok(Some(DMat4 { p, n_rows, k, n_blocks }))
    }

    fn dmat4(gpu: &Gpu, cmd: vk::CommandBuffer, d: &DMat4) {
        let push = Rows4Push { n_rows: d.n_rows, n_blocks: d.n_blocks, x_stride: d.k, y_stride: d.n_rows };
        gpu.dispatch(cmd, &d.p, bytemuck::bytes_of(&push), (d.n_rows, 1, 1));
    }

    fn dense4_or_old(gpu: &Gpu, cmd: vk::CommandBuffer, d: &Option<DMat4>, old: &MatGpu) {
        match d { Some(x) => dmat4(gpu, cmd, x), None => old.dispatch(gpu, cmd, SPEC_ROWS) }
    }

    struct DenseV4 {
        q: Option<DMat4>, k: Option<DMat4>, v: Option<DMat4>, rel: Option<DMat4>,
        sink: Option<DMat4>, gate: Option<DMat4>, o: Option<DMat4>, router: Option<DMat4>,
        ctrl: Vec<Option<DMat4>>,
    }

    fn build_dense4(gpu: &Gpu, chain: &Chain) -> Result<Vec<DenseV4>> {
        let acts = &chain.acts;
        let mut out = Vec::with_capacity(chain.layers.len());
        for l in &chain.layers {
            let xq = &acts.dnorm;
            let q = rows4_mat(gpu, &l.q, xq, &acts.dq, "q")?;
            let k = rows4_mat(gpu, &l.k, &acts.dnk, &acts.dk, "k")?;
            let v = rows4_mat(gpu, &l.v, &acts.dnv, &acts.dv, "v")?;
            let rel = rows4_mat(gpu, &l.rel, xq, &acts.dr, "rel")?;
            let sink = rows4_mat(gpu, &l.sink, xq, &acts.dsink, "sink")?;
            let gate = rows4_mat(gpu, &l.gate, xq, &acts.dgate, "gate")?;
            let o = rows4_mat(gpu, &l.o, &acts.dgated, &acts.do_, "o")?;
            let rm = l.router.as_ref().ok_or_else(|| anyhow::anyhow!("no router"))?;
            let router = rows4_mat(gpu, rm, &acts.dfn, &acts.dlogits, "router")?;
            let mut ctl = Vec::with_capacity(16);
            if let Some(cg) = l.loop_gpu.as_ref() {
                for j in 0..4usize {
                    ctl.push(rows4_mat(gpu, &cg.down_cur[j], &acts.dfin,
                        acts.dctrld.as_ref().unwrap(), "ctrl_down_cur")?);
                    ctl.push(rows4_mat(gpu, &cg.down_msg[j], &acts.dpost,
                        acts.dctrld2.as_ref().unwrap(), "ctrl_down_msg")?);
                    ctl.push(rows4_mat(gpu, &cg.gain[j], acts.dctrld.as_ref().unwrap(),
                        &acts.dfn, "ctrl_gain")?);
                    ctl.push(rows4_mat(gpu, &cg.forget[j], acts.dctrld.as_ref().unwrap(),
                        &acts.dffnout, "ctrl_forget")?);
                }
            }
            out.push(DenseV4 { q, k, v, rel, sink, gate, o, router, ctrl: ctl });
        }
        Ok(out)
    }

    struct Attn4 {
        part: Buf,
        p_layer: Vec<Option<Pipe>>,
        p_comb: Pipe,
        tp: Tp4,
        max_keys: usize,
        n_chunks_max: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Scores4Push {
        n_keys: u32, max_keys: u32, n_heads: u32, n_kv_heads: u32, hd: u32,
        extent: u32, scale: f32, tau0: f32, tau1: f32, tau2: f32, tau3: f32,
        query_pos: u32, n_rep: u32, n_q: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Vsum4Push {
        n_keys: u32, max_keys: u32, n_kv_heads: u32, hd: u32,
        chunk_keys: u32, n_chunks: u32, n_heads: u32, n_q: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Stats4Push { n_blocks: u32, n_heads: u32 }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Reduce4Push { n_chunks: u32, n_kv_heads: u32, hd: u32, n_heads: u32, n_q: u32 }

    /// Exact 4-query two-pass attention (scores -> stats -> vsum -> reduce),
    /// the m=1 default path extended with a query-row dimension.
    struct Tp4 {
        scores: Buf,
        spart: Buf,
        stats: Buf,
        vpart: Buf,
        p_scores: Vec<Option<Pipe>>,
        p_vsum: Vec<Option<Pipe>>,
        p_stats: Pipe,
        p_red: Pipe,
        max_keys: usize,
        nb_max: usize,
        nc_max: usize,
    }

    impl Tp4 {
        fn new(gpu: &Gpu, chain: &Chain, max_keys: usize) -> Result<Self> {
            let acts = &chain.acts;
            let nb_max = (max_keys + 255) / 256;
            let nc_max = (max_keys + ATTN_CHUNK - 1) / ATTN_CHUNK;
            let scores = buf(gpu, (SPEC_ROWS * NH * max_keys * 4) as u64)?;
            let spart = buf(gpu, (SPEC_ROWS * NH * nb_max * 2 * 4) as u64)?;
            let stats = buf(gpu, (SPEC_ROWS * NH * 2 * 4) as u64)?;
            let vpart = buf(gpu, (SPEC_ROWS * NH * nc_max * 128 * 4) as u64)?;
            let p_stats = gpu.pipe(STATS4_SPV, 3, 8)?;
            gpu.bind(&p_stats, &[&spart, &acts.dsink, &stats]);
            let p_red = gpu.pipe(VSUM4_RED_SPV, 3, 20)?;
            gpu.bind(&p_red, &[&vpart, &stats, &acts.dattn]);
            let mut p_scores = Vec::new();
            let mut p_vsum = Vec::new();
            for l in &chain.layers {
                if l.is_swa { p_scores.push(None); p_vsum.push(None); continue; }
                let ps = gpu.pipe(SCORES4_SPV, 6, 56)?;
                gpu.bind(&ps, &[&acts.dqc, &l.kcache, &acts.drc, &l.rel_bias, &scores, &spart]);
                p_scores.push(Some(ps));
                let pv = gpu.pipe(VSUM4_SPV, 4, 32)?;
                gpu.bind(&pv, &[&scores, &l.vcache, &stats, &vpart]);
                p_vsum.push(Some(pv));
            }
            eprintln!("  spec two-pass4: scores {:.1} MB, spart {:.1} MB, vpart {:.1} MB",
                (SPEC_ROWS * NH * max_keys * 4) as f64 / 1e6,
                (SPEC_ROWS * NH * nb_max * 2 * 4) as f64 / 1e6,
                (SPEC_ROWS * NH * nc_max * 128 * 4) as f64 / 1e6);
            Ok(Self { scores, spart, stats, vpart, p_scores, p_vsum, p_stats, p_red,
                max_keys, nb_max, nc_max })
        }

        fn dispatch(&self, gpu: &Gpu, cmd: vk::CommandBuffer, li: usize, q0: usize) {
            let Some(ps) = self.p_scores[li].as_ref() else { return };
            let pv = self.p_vsum[li].as_ref().unwrap();
            let n_keys = q0 + SPEC_ROWS;
            let nb = (n_keys + 255) / 256;
            let nc = (n_keys + ATTN_CHUNK - 1) / ATTN_CHUNK;
            let sp = Scores4Push {
                n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                n_heads: NH as u32, n_kv_heads: NKV as u32, hd: HD as u32,
                extent: EXTENT, scale: 1.0 / (HD as f32).sqrt(),
                tau0: tau_of(q0, TAU_ALPHA) as f32,
                tau1: tau_of(q0 + 1, TAU_ALPHA) as f32,
                tau2: tau_of(q0 + 2, TAU_ALPHA) as f32,
                tau3: tau_of(q0 + 3, TAU_ALPHA) as f32,
                query_pos: q0 as u32, n_rep: (NH / NKV) as u32, n_q: SPEC_ROWS as u32,
            };
            gpu.dispatch(cmd, ps, bytemuck::bytes_of(&sp), (nb as u32, NKV as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_stats,
                bytemuck::bytes_of(&Stats4Push { n_blocks: nb as u32, n_heads: NH as u32 }),
                ((SPEC_ROWS * NH) as u32, 1, 1));
            gpu.barrier(cmd);
            let vp = Vsum4Push {
                n_keys: n_keys as u32, max_keys: self.max_keys as u32,
                n_kv_heads: NKV as u32, hd: HD as u32,
                chunk_keys: ATTN_CHUNK as u32, n_chunks: nc as u32,
                n_heads: NH as u32, n_q: SPEC_ROWS as u32,
            };
            gpu.dispatch(cmd, pv, bytemuck::bytes_of(&vp), ((NKV / 2) as u32, nc as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.p_red,
                bytemuck::bytes_of(&Reduce4Push { n_chunks: nc as u32, n_kv_heads: NKV as u32,
                    hd: HD as u32, n_heads: NH as u32, n_q: SPEC_ROWS as u32 }),
                (((SPEC_ROWS * NH * 128) as u32 + 255) / 256, 1, 1));
            gpu.barrier(cmd);
        }
    }

    impl Attn4 {
        fn new(gpu: &Gpu, chain: &Chain, max_keys: usize) -> Result<Self> {
            let acts = &chain.acts;
            let n_chunks_max = (max_keys + FCHUNK - 1) / FCHUNK;
            let part = buf(gpu, (NH * n_chunks_max * 4 * (8 + SPEC_ROWS * 128) * 4) as u64)?;
            let p_comb = gpu.pipe(ATTN4_COMB_SPV, 3, 16)?;
            gpu.bind(&p_comb, &[&part, &acts.dsink, &acts.dattn]);
            let mut p_layer = Vec::new();
            for l in &chain.layers {
                if l.is_swa { p_layer.push(None); continue; }
                let p = gpu.pipe(ATTN4_SPV, 6, 68)?;
                gpu.bind(&p, &[&acts.dqc, &l.kcache, &l.vcache, &acts.drc, &l.rel_bias, &part]);
                p_layer.push(Some(p));
            }
            eprintln!("  spec attention: split-K rows4 partials {:.1} MB ({} chunks)",
                (NH * n_chunks_max * 4 * (8 + SPEC_ROWS * 128) * 4) as f64 / 1e6, n_chunks_max);
            let tp = Tp4::new(gpu, chain, max_keys)?;
            Ok(Self { part, p_layer, p_comb, tp, max_keys, n_chunks_max })
        }

        fn dispatch(&self, gpu: &Gpu, cmd: vk::CommandBuffer, li: usize, q0: usize) {
            // Exact path: the m=1 two-pass attention, extended to four query
            // rows. The fused split-K rows4 (p_layer/p_comb) is kept for A/B
            // but is not dispatched here.
            self.tp.dispatch(gpu, cmd, li, q0);
        }
    }

    struct SpecHead {
        mix: Pipe, norm: Pipe, head: Pipe, soft: Pipe, arg: Pipe,
        mix_out: Buf, finaln: Buf, logits: Buf, capped: Buf, idx: Buf,
        n_vocab: u32, n_unpadded: u32, softcap: f32,
    }

    impl SpecHead {
        fn new(gpu: &Gpu, g: &Gguf, chain: &Chain) -> Result<Self> {
            let acts = &chain.acts;
            let h = chain.head.as_ref().ok_or_else(|| anyhow::anyhow!("no head"))?;
            let n = (SPEC_ROWS * 2304 * 4) as u64;
            let mix_out = buf(gpu, n)?;
            let finaln = buf(gpu, n)?;
            let logits = buf(gpu, (SPEC_ROWS as u64) * (h.n_vocab as u64) * 4)?;
            let capped = buf(gpu, (SPEC_ROWS as u64) * (h.n_vocab as u64) * 4)?;
            let idx = buf(gpu, 16)?;
            let nw = read_f32(g, "output_norm.weight")?;
            let nwb = buf(gpu, (2304 * 4) as u64)?;
            gpu.upload(&nwb, &f32_bytes(&nw))?;
            let mix = gpu.pipe(MIX_ROWS_SPV, 7, 24)?;
            gpu.bind(&mix, &[&acts.x0, &acts.blocks[0], &acts.blocks[1], &acts.blocks[2],
                &acts.prev, &h.resq, &mix_out]);
            let norm = gpu.pipe(RMS_W_SPV, 3, 12)?;
            gpu.bind(&norm, &[&mix_out, &nwb, &finaln]);
            let head = gpu.pipe(HEADR4_SPV, 3, 16)?;
            gpu.bind(&head, &[&h.head_w, &finaln, &logits]);
            let soft = gpu.pipe(SOFT_ROWS_SPV, 2, 16)?;
            gpu.bind(&soft, &[&logits, &capped]);
            let arg = gpu.pipe(ARGMAX_ROWS_SPV, 2, 8)?;
            gpu.bind(&arg, &[&capped, &idx]);
            eprintln!("  spec head: {:.1} MB logits + {:.1} MB capped (4 rows), norm {:.1} KB",
                logits.size as f64 / 1e6, capped.size as f64 / 1e6, nwb.size as f64 / 1e3);
            Ok(Self { mix, norm, head, soft, arg, mix_out, finaln, logits, capped, idx,
                n_vocab: h.n_vocab, n_unpadded: h.n_unpadded, softcap: h.softcap })
        }

        fn dispatch(&self, gpu: &Gpu, cmd: vk::CommandBuffer, eps: f32) {
            gpu.dispatch(cmd, &self.mix,
                bytemuck::bytes_of(&MixPush6 { n: 2304, n_states: 5, n_queries: 1,
                    n_tokens: SPEC_ROWS as u32, eps, scale: 1.0 / (2304.0f32).sqrt() }),
                (SPEC_ROWS as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.norm,
                bytemuck::bytes_of(&RmsPush { n: 2304, eps, row0: 0 }),
                (SPEC_ROWS as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.head,
                bytemuck::bytes_of(&Rows4Push { n_rows: self.n_vocab, n_blocks: 9,
                    x_stride: 2304, y_stride: self.n_vocab }),
                ((self.n_vocab + 7) / 8, 1, 1));
            gpu.barrier(cmd);
            let tot = SPEC_ROWS as u32 * self.n_unpadded;
            gpu.dispatch(cmd, &self.soft,
                bytemuck::bytes_of(&SoftRowsPush { n_rows: SPEC_ROWS as u32,
                    n: self.n_unpadded, cap: self.softcap, stride: self.n_vocab }),
                ((tot + 255) / 256, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &self.arg,
                bytemuck::bytes_of(&ArgmaxRowsPush { n: self.n_unpadded, stride: self.n_vocab }),
                (SPEC_ROWS as u32, 1, 1));
            gpu.barrier(cmd);
        }
    }

    struct SpecScratch {
        ids8: Buf, guw8: Buf, effw8: Buf, moe_tmp: Buf,
        x0h: Buf, idxh: Buf, cnth: Buf,
        // Debug A/B: dattn of the 4-row pass and of the matching m=1 kernel on
        // the same layer's buffers (INKLING_SPEC_ATTN_AB=<layer>; 0 = SWA,
        // 5 = global). The reference is attn2.win on SWA, attn2 elsewhere.
        ab4: Buf, ab1: Buf,
    }

    impl SpecScratch {
        fn new(gpu: &Gpu) -> Result<Self> {
            let usage = ash::vk::BufferUsageFlags::STORAGE_BUFFER
                | ash::vk::BufferUsageFlags::TRANSFER_SRC
                | ash::vk::BufferUsageFlags::TRANSFER_DST;
            Ok(Self {
                ids8: buf(gpu, 32)?, guw8: buf(gpu, 32)?, effw8: buf(gpu, 32)?,
                moe_tmp: buf(gpu, (2304 * 4) as u64)?,
                x0h: gpu.create_buffer((SPEC_ROWS * 9216) as u64, usage, true)?,
                idxh: gpu.create_buffer(16, usage, true)?,
                cnth: gpu.create_buffer(16, usage, true)?,
                ab4: buf(gpu, (SPEC_ROWS * NQ_ROWS * 4) as u64)?,
                ab1: buf(gpu, (NQ_ROWS * 4) as u64)?,
            })
        }
    }

    struct SpecLayerBank { p_route: Pipe, p_slot: Pipe, p_situ: Pipe, p_ws: Pipe }

    fn build_spec_bank(gpu: &Gpu, chain: &Chain, bank: &Bank, sc: &SpecScratch) -> Result<Vec<SpecLayerBank>> {
        let acts = &chain.acts;
        let mut out = Vec::with_capacity(chain.layers.len());
        for (li, lb) in bank.layers.iter().enumerate() {
            let _ = li;
            let p_route = gpu.pipe(ROUTER_ROWS_SPV, 7, 12)?;
            gpu.bind(&p_route, &[&acts.dlogits, &lb._bias, &lb._gus, &lb._dns,
                &acts.dids, &acts.deffw, &acts.dguw]);
            let p_slot = gpu.pipe(SLOT_SPV, 7, 20)?;
            gpu.bind(&p_slot, &[&lb.map, &lb.age, &lb.se, &sc.ids8,
                &lb.slots, &lb.miss, &bank.counters]);
            let p_situ = gpu.pipe(SITU_SPV, 3, 20)?;
            gpu.bind(&p_situ, &[&acts.dgu, &acts.dact, &sc.guw8]);
            let p_ws = gpu.pipe(WEIGHTED_SUM_SPV, 3, 8)?;
            gpu.bind(&p_ws, &[&sc.effw8, &acts.ddn, &sc.moe_tmp]);
            out.push(SpecLayerBank { p_route, p_slot, p_situ, p_ws });
        }
        Ok(out)
    }

    #[derive(Clone, Copy)]
    struct HistSite {
        dst: Buf,
        rows: u32,
        stack: u64,
        kind: u8,      // 0 = k, 1 = v, 2 = post, 3 = ffn
    }

    struct SpecHist {
        arena: Buf,
        sites: Vec<HistSite>,
        caps: Vec<Vec<usize>>,
        bytes: u64,
    }

    impl SpecHist {
        fn new(gpu: &Gpu, chain: &Chain) -> Result<Self> {
            let mut sites: Vec<HistSite> = Vec::new();
            let mut layer_site = vec![[usize::MAX; 4]; chain.layers.len()];
            for (li, l) in chain.layers.iter().enumerate() {
                let specs: [(&Buf, u32, u8); 4] = [
                    (&l.hist_k, NKV_ROWS as u32, 0), (&l.hist_v, NKV_ROWS as u32, 1),
                    (&l.hist_post, 2304, 2), (&l.hist_ffn, 2304, 3),
                ];
                for (bi, &(b, rows, kind)) in specs.iter().enumerate() {
                    layer_site[li][bi] = sites.len();
                    sites.push(HistSite { dst: *b, rows, stack: 0, kind });
                }
            }
            let mut slot_site = vec![[usize::MAX; 4]; chain.slots.len()];
            for (si, s) in chain.slots.iter().enumerate() {
                if let Some(s) = s {
                    let specs: [(&Buf, u32, u8); 4] = [
                        (&s.hk, NKV_ROWS as u32, 0), (&s.hv, NKV_ROWS as u32, 1),
                        (&s.hp, 2304, 2), (&s.hf, 2304, 3),
                    ];
                    for (bi, &(b, rows, kind)) in specs.iter().enumerate() {
                        slot_site[si][bi] = sites.len();
                        sites.push(HistSite { dst: *b, rows, stack: 0, kind });
                    }
                }
            }
            let mut shared_site = [[usize::MAX; 4]; 2];
            for (k, sh) in chain.shared_hist.iter().enumerate() {
                if let Some((hk, hv, hp, hf)) = sh {
                    let specs: [(&Buf, u32, u8); 4] = [
                        (hk, NKV_ROWS as u32, 0), (hv, NKV_ROWS as u32, 1),
                        (hp, 2304, 2), (hf, 2304, 3),
                    ];
                    for (bi, &(b, rows, kind)) in specs.iter().enumerate() {
                        shared_site[k][bi] = sites.len();
                        sites.push(HistSite { dst: *b, rows, stack: 0, kind });
                    }
                }
            }
            let mut off = 0u64;
            for s in sites.iter_mut() { s.stack = off; off += 7 * s.rows as u64 * 4; }
            let arena = buf(gpu, off)?;
            let mut caps: Vec<Vec<usize>> = vec![Vec::new(); chain.visits.len()];
            for (vi, v) in chain.visits.iter().enumerate() {
                let li = v.phys;
                caps[vi].push(layer_site[li][2]);
                caps[vi].push(layer_site[li][3]);
                if !v.shared {
                    caps[vi].push(layer_site[li][0]);
                    caps[vi].push(layer_site[li][1]);
                }
                let is_sg = li == 11 || li == 17;
                if !v.shared && v.slot != v.phys {
                    let si = v.slot - 24;
                    for b in 0..4 { if slot_site[si][b] != usize::MAX { caps[vi].push(slot_site[si][b]); } }
                } else if v.shared {
                    let shi = if li == 11 { 0 } else { 1 };
                    if v.pass == 2 {
                        caps[vi].push(shared_site[shi][2]);
                        caps[vi].push(shared_site[shi][3]);
                    }
                } else if is_sg && v.pass == 0 {
                    let shi = if li == 11 { 0 } else { 1 };
                    caps[vi].push(shared_site[shi][0]);
                    caps[vi].push(shared_site[shi][1]);
                }
            }
            // 7 rows/site: [3 pre-pass][4 batch]. The repair is a row of this
            // stack indexed by 3+A-lag, so no branch and no host arithmetic
            // beyond A itself.
            let bytes = off;
            Ok(Self { arena, sites, caps, bytes })
        }

        fn snapshot(&self, gpu: &Gpu, cmd: vk::CommandBuffer) {
            // Reverse the three history slots into the stack: slot 2 (oldest)
            // -> stack row 0, slot 1 -> row 1, slot 0 (newest) -> row 2. Then
            // the repair target[lag] = stack[3 + A - lag] is the sequential
            // history [row A, row A-1, row A-2] for every A. Copying slots in
            // forward order here was the bug: it made lag 1 read t-3.
            for s in &self.sites {
                for i in 0..3usize {
                    let slot = 2 - i;
                    gpu.cmd_copy(cmd, &s.dst, (slot as u64) * s.rows as u64 * 4,
                        &self.arena, s.stack + (i as u64) * s.rows as u64 * 4,
                        (s.rows * 4) as u64);
                }
            }
        }

        fn restore(&self, gpu: &Gpu, cmd: vk::CommandBuffer) {
            // Inverse of snapshot: stack row 0 is the oldest slot (2), row 2
            // the newest (0). A forward copy here ran the reference rows 0..2
            // with a reversed 3-tap conv history.
            for s in &self.sites {
                for i in 0..3usize {
                    let slot = 2 - i;
                    gpu.cmd_copy(cmd, &self.arena, s.stack + (i as u64) * s.rows as u64 * 4,
                        &s.dst, (slot as u64) * s.rows as u64 * 4, (s.rows * 4) as u64);
                }
            }
        }

        fn capture(&self, gpu: &Gpu, cmd: vk::CommandBuffer, vi: usize, acts: &Acts) {
            for &si in &self.caps[vi] {
                let s = &self.sites[si];
                let src = match s.kind { 0 => &acts.dk, 1 => &acts.dv, 2 => &acts.do_, _ => &acts.dmoe };
                gpu.cmd_copy(cmd, src, 0, &self.arena,
                    s.stack + 3 * s.rows as u64 * 4, (SPEC_ROWS as u64) * s.rows as u64 * 4);
            }
        }

        /// rows q0+A-lag for lag 0..2, from the 7-row stack (3+A-lag).
        fn repair(&self, gpu: &Gpu, cmd: vk::CommandBuffer, a: usize) {
            debug_assert!(a < SPEC_ROWS);
            for s in &self.sites {
                for lag in 0..3usize {
                    let row = 3 + a - lag;
                    gpu.cmd_copy(cmd, &self.arena, s.stack + (row as u64) * s.rows as u64 * 4,
                        &s.dst, (lag as u64) * s.rows as u64 * 4, (s.rows * 4) as u64);
                }
            }
        }
    }

    /// `record_ctrl_v` with the rows4 dense kernels. Same arithmetic order per
    /// row as the m=1 GEMV path.
    #[allow(clippy::too_many_arguments)]
    fn record_ctrl_v4(gpu: &Gpu, cmd: vk::CommandBuffer, l: &LayerGpu, dv: &DenseV4,
        acts: &Acts, m: usize, j: usize, pass: i32) {
        let cg = l.loop_gpu.as_ref().expect("loop control");
        let mp = MixPush { n: 2304, n_states: 2, n_queries: 1, n_tokens: m as u32,
            eps: l.eps, scale: 1.0 / (2304.0f32).sqrt() };
        let msg_pipe = if pass == 1 { &cg.msg_p1[j] } else { &cg.msg_p2[j] };
        gpu.dispatch(cmd, msg_pipe, bytemuck::bytes_of(&mp), (m as u32, 1, 1));
        if j < 3 {
            let row = if l.is_swa { 0 } else { j };
            gpu.cmd_copy(cmd, &acts.dmix, (row * m * 2304 * 4) as u64, &acts.dfin, 0,
                (m * 2304 * 4) as u64);
        }
        gpu.barrier(cmd);
        let pp = PairInvPush { n: 2304, n_tokens: m as u32, eps: l.eps };
        gpu.dispatch(cmd, &cg.pair, bytemuck::bytes_of(&pp), (m as u32, 1, 1));
        if !dv.ctrl.is_empty() {
            dense4_or_old(gpu, cmd, &dv.ctrl[j * 4], &cg.down_cur[j]);
            dense4_or_old(gpu, cmd, &dv.ctrl[j * 4 + 1], &cg.down_msg[j]);
        } else {
            cg.down_cur[j].dispatch(gpu, cmd, m);
            cg.down_msg[j].dispatch(gpu, cmd, m);
        }
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &cg.add, bytemuck::bytes_of(&StorePush { n: (m * 64) as u32 }), grid64(m * 64));
        gpu.barrier(cmd);
        if !dv.ctrl.is_empty() {
            dense4_or_old(gpu, cmd, &dv.ctrl[j * 4 + 2], &cg.gain[j]);
            dense4_or_old(gpu, cmd, &dv.ctrl[j * 4 + 3], &cg.forget[j]);
        } else {
            cg.gain[j].dispatch(gpu, cmd, m);
            cg.forget[j].dispatch(gpu, cmd, m);
        }
        gpu.barrier(cmd);
        let ap = CtrlApplyPush { n: 2304, n_tokens: m as u32 };
        gpu.dispatch(cmd, &cg.apply[j], bytemuck::bytes_of(&ap), grid64(m * 2304));
        gpu.barrier(cmd);
    }

    /// `pre_rest_v` with the rows4 dense kernels. All of the mask/conv/append
    /// plumbing is the existing m-aware code, called with m=4.
    #[allow(clippy::too_many_arguments)]
    fn pre_rest_v4(gpu: &Gpu, cmd: vk::CommandBuffer, l: &LayerGpu, acts: &Acts, m: usize,
        q0: usize, max_keys: usize, ctl: bool, ring: bool, kv_ro: bool,
        ak: &Pipe, av: &Pipe, wc: Option<&Pipe>, skip_norms: bool, dv: &DenseV4) {
        for _ in 0..rn(R_NORMS) {
        if skip_norms { }
        else if ctl {
            let rp = RmsPush { n: 2304, eps: l.eps, row0: 0 };
            gpu.dispatch(cmd, &l.p_norm_qc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            if !kv_ro {
                gpu.dispatch(cmd, &l.p_norm_kc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
                gpu.dispatch(cmd, &l.p_norm_vc, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            }
        } else {
            let rows = if l.is_swa { [0u32; 3] } else { [0, m as u32, 2 * m as u32] };
            for (p, row0) in [(&l.p_norm_q, rows[0]), (&l.p_norm_k, rows[1]), (&l.p_norm_v, rows[2])] {
                if kv_ro && row0 != 0 { continue; }
                let rp = RmsPush { n: 2304, eps: l.eps, row0 };
                gpu.dispatch(cmd, p, bytemuck::bytes_of(&rp), (m as u32, 1, 1));
            }
        }
        gpu.barrier(cmd);
        }
        for _ in 0..rn(R_Q) { dense4_or_old(gpu, cmd, &dv.q, &l.q); }
        for _ in 0..rn(R_K) { if !kv_ro { dense4_or_old(gpu, cmd, &dv.k, &l.k); } }
        for _ in 0..rn(R_V) { if !kv_ro { dense4_or_old(gpu, cmd, &dv.v, &l.v); } }
        for _ in 0..rn(R_REL) { dense4_or_old(gpu, cmd, &dv.rel, &l.rel); }
        for _ in 0..rn(R_SINK) { dense4_or_old(gpu, cmd, &dv.sink, &l.sink); }
        for _ in 0..rn(R_GATE) { dense4_or_old(gpu, cmd, &dv.gate, &l.gate); }
        if !kv_ro {
            match &l.dynk {
                Some(o) => o.dispatch(gpu, cmd, m),
                None => {}
            }
            match &l.dynv {
                Some(o) => o.dispatch(gpu, cmd, m),
                None => {}
            }
        }
        gpu.barrier(cmd);
        let qp = HeadRotPush { n_heads: NH as u32, hd: HD as u32, cap: l.cap_q, eps: l.eps, mode: 0, rot: wht_on() as u32 };
        let rp2 = HeadPush { n_heads: NH as u32, hd: NREL as u32, cap: l.cap_r, eps: l.eps, mode: 0 };
        for _ in 0..rn(R_HEADQR) {
        gpu.dispatch(cmd, &l.p_head_q, bytemuck::bytes_of(&qp), (m as u32, NH as u32, 1));
        gpu.dispatch(cmd, &l.p_head_r, bytemuck::bytes_of(&rp2), (m as u32, NH as u32, 1));
        }
        if kv_ro { gpu.barrier(cmd); return; }
        let cp = ConvPush { n_ch: NKV_ROWS as u32, n_heads: NKV as u32, n_tokens: m as u32,
            inv_scale: if l.is_swa { 1.0 / 5.0f32.sqrt() } else { 1.0 / 3.0 },
            has_dyn: if l.is_swa { 0 } else { 1 } };
        for _ in 0..rn(R_CONV) {
        gpu.dispatch(cmd, &l.p_conv_k, bytemuck::bytes_of(&cp), conv_grid(m * NKV_ROWS));
        gpu.dispatch(cmd, &l.p_conv_v, bytemuck::bytes_of(&cp), conv_grid(m * NKV_ROWS));
        }
        gpu.barrier(cmd);
        let kp = HeadRotPush { n_heads: NKV as u32, hd: HD as u32, cap: l.cap_q, eps: l.eps, mode: 0, rot: wht_on() as u32 };
        let vp = HeadRotPush { n_heads: NKV as u32, hd: HD as u32, cap: 0.0, eps: l.eps, mode: 1, rot: wht_on() as u32 };
        gpu.dispatch(cmd, &l.p_head_k, bytemuck::bytes_of(&kp), (m as u32, NKV as u32, 1));
        gpu.dispatch(cmd, &l.p_head_v, bytemuck::bytes_of(&vp), (m as u32, NKV as u32, 1));
        gpu.barrier(cmd);
        if ring {
            let nblocks = (m + BQ - 1) / BQ;
            let z = ((WINDOW_CAP * 20) as u32 + 255) / 256;
            for _ in 0..rn(R_APPEND) {
            for b in 0..nblocks {
                let nb = (m - b * BQ).min(BQ);
                let ap = AppendPush { n_heads: NKV as u32, max_keys: max_keys as u32,
                    key0: (q0 + b * BQ) as u32, n_tokens: nb as u32, tok0: (b * BQ) as u32, ring: 1 };
                gpu.dispatch(cmd, ak, bytemuck::bytes_of(&ap), grid64(nb * NKV * 4));
                gpu.dispatch(cmd, av, bytemuck::bytes_of(&ap), grid64(nb * NKV * 4));
                gpu.barrier(cmd);
                if let Some(pc) = wc {
                    let wp = WCopyPush { n_q: nb as u32, n_kv_heads: NKV as u32,
                        window_cap: WINDOW_CAP as u32, max_keys: max_keys as u32,
                        q0: (q0 + b * BQ) as u32, ring: 1, b0: b as u32 };
                    gpu.dispatch(cmd, pc, bytemuck::bytes_of(&wp), (1, NKV as u32, z));
                    gpu.barrier(cmd);
                }
            }
            }
            return;
        }
        let ap = AppendPush { n_heads: NKV as u32, max_keys: max_keys as u32,
            key0: q0 as u32, n_tokens: m as u32, tok0: 0, ring: 0 };
        for _ in 0..rn(R_APPEND) {
        gpu.dispatch(cmd, ak, bytemuck::bytes_of(&ap), grid64(m * NKV * 4));
        gpu.dispatch(cmd, av, bytemuck::bytes_of(&ap), grid64(m * NKV * 4));
        }
        gpu.barrier(cmd);
        if let Some(pc) = wc {
            let wp = WCopyPush { n_q: m as u32, n_kv_heads: NKV as u32,
                window_cap: WINDOW_CAP as u32, max_keys: max_keys as u32, q0: q0 as u32, ring: 0, b0: 0 };
            let nblocks = ((m + BQ - 1) / BQ) as u32;
            let z = ((WINDOW_CAP * 20) as u32 + 255) / 256;
            gpu.dispatch(cmd, pc, bytemuck::bytes_of(&wp), (nblocks, NKV as u32, z));
            gpu.barrier(cmd);
        }
    }

    fn record_post_v4(gpu: &Gpu, cmd: vk::CommandBuffer, l: &LayerGpu, dv: &DenseV4,
        acts: &Acts, m: usize, p_add: &Pipe) {
        let sp = StorePush { n: (m * NQ_ROWS) as u32 };
        for _ in 0..rn(R_FFNPOST) {
        if wht_on() {
            gpu.dispatch(cmd, &l.p_sigmul_wht, bytemuck::bytes_of(&sp), grid_rows(m * NH));
        } else {
            gpu.dispatch(cmd, &l.p_sigmul, bytemuck::bytes_of(&sp), grid64(m * NQ_ROWS));
        }
        gpu.barrier(cmd);
        }
        for _ in 0..rn(R_O) { dense4_or_old(gpu, cmd, &dv.o, &l.o); }
        gpu.barrier(cmd);
        let cp = ConvPush { n_ch: 2304, n_heads: 0, n_tokens: m as u32,
            inv_scale: 1.0 / 5.0f32.sqrt(), has_dyn: 0 };
        for _ in 0..rn(R_FFNPOST) {
        gpu.dispatch(cmd, &l.p_conv_post, bytemuck::bytes_of(&cp), conv_grid(m * 2304));
        gpu.barrier(cmd);
        let n = (m * 2304 * 4) as u64;
        if l.il % 6 == 0 {
            gpu.cmd_copy(cmd, &acts.dpost, 0, &acts.res, 0, n);
        } else {
            let ap = StorePush { n: (m * 2304) as u32 };
            gpu.dispatch(cmd, p_add, bytemuck::bytes_of(&ap), grid64(m * 2304));
        }
        }
        gpu.barrier(cmd);
        // History is not written here: the spec path captures the batch rows
        // and repairs rows A-2..A after the pass.
    }

    fn record_experts4(gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, bank: &LayerBank,
        sb: &SpecLayerBank, sc: &SpecScratch, clock: u32) {
        for r in 0..SPEC_ROWS {
            if r != 0 {
                let ro = (r * 8 * 4) as u64;
                gpu.cmd_copy(cmd, &acts.dids, ro, &sc.ids8, 0, 32);
                gpu.cmd_copy(cmd, &acts.deffw, ro, &sc.effw8, 0, 32);
                gpu.cmd_copy(cmd, &acts.dguw, ro, &sc.guw8, 0, 32);
                gpu.cmd_copy(cmd, &acts.dfn, (r * 2304 * 4) as u64, &acts.dfn, 0, 9216);
                gpu.barrier(cmd);
            } else {
                gpu.cmd_copy(cmd, &acts.dids, 0, &sc.ids8, 0, 32);
                gpu.cmd_copy(cmd, &acts.deffw, 0, &sc.effw8, 0, 32);
                gpu.cmd_copy(cmd, &acts.dguw, 0, &sc.guw8, 0, 32);
                gpu.barrier(cmd);
            }
            gpu.dispatch(cmd, &sb.p_slot,
                bytemuck::bytes_of(&SlotPush { n_used: 8, n_slots: bank.n_slots,
                    n_pin: bank.n_pin, clock, expert_words: bank.gu_words4 * 4 + bank.dn_words4 * 4 }),
                (1, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &bank.p_gather_gu, bytemuck::bytes_of(&bank.gu_words4),
                ((bank.gu_words4 + 255) / 256, 8, 1));
            gpu.dispatch(cmd, &bank.p_gather_dn, bytemuck::bytes_of(&bank.dn_words4),
                ((bank.dn_words4 + 255) / 256, 8, 1));
            gpu.barrier(cmd);
            for _ in 0..rn(R_GU) { m1_note(M1_KIND_GEMV, "expert_gu", (bank.gu_grid, 8, 1), 1);
                gpu.dispatch(cmd, &bank.p_gu,
                bytemuck::bytes_of(&DynPush4 { n_rows: 2304, n_blocks: 9, rows_per_expert: 2304, x_stride: 0 }),
                (bank.gu_grid, 8, 1));
            gpu.barrier(cmd);
            }
            for _ in 0..rn(R_SITU) { gpu.dispatch(cmd, &sb.p_situ,
                bytemuck::bytes_of(&SituPush5 { n_ff: 1152, n_total: 8 * 1152, n_experts: 8, beta: 4.0, lb: 25.0 }),
                ((8 * 1152 + 63) / 64, 1, 1));
            gpu.barrier(cmd);
            }
            for _ in 0..rn(R_DN) { m1_note(M1_KIND_GEMV, "expert_dn", (bank.dn_grid, 8, 1), 1);
                gpu.dispatch(cmd, &bank.p_dn,
                bytemuck::bytes_of(&DynPush4 { n_rows: 2304, n_blocks: 18, rows_per_expert: 2304, x_stride: 1152 }),
                (bank.dn_grid, 8, 1));
            gpu.barrier(cmd);
            }
            for _ in 0..rn(R_WSUM) { gpu.dispatch(cmd, &sb.p_ws,
                bytemuck::bytes_of(&SumPush { n_experts: 8, n_embd: 2304 }), ((2304 + 255) / 256, 1, 1));
            gpu.barrier(cmd);
            }
            // moe_tmp is the shared scratch, so row r is copied out before the
            // next row overwrites it (row 0 would be lost otherwise).
            gpu.cmd_copy(cmd, &sc.moe_tmp, 0, &acts.dmoe, (r * 2304 * 4) as u64, 9216);
            gpu.barrier(cmd);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_visit_spec(gpu: &Gpu, cmd: vk::CommandBuffer, chain: &Chain, bank: &Bank,
        sb: &SpecLayerBank, vp: &VisitPipes, dv4: &DenseV4, vi: usize, q0: usize, clock: u32,
        attn4: &Attn4, hist: &SpecHist, sc: &SpecScratch, dump: Option<&StageDump>,
        attn2: Option<&Attn2>) {
        let v = &chain.visits[vi];
        let li = v.phys;
        if abl(A_SPEC_HEAD) { return; }
        let l = &chain.layers[li];
        let acts = &chain.acts;
        let is_sg = li == 11 || li == 17;
        let extra = if !v.shared && v.slot != li { chain.slots[v.slot - 24].as_ref() } else { None };
        let sh = if v.shared || (is_sg && v.pass == 0) {
            chain.shared_hist[if li == 11 { 0 } else { 1 }].as_ref()
        } else { None };
        let m = SPEC_ROWS;
        let n_keys = q0 + m;

        if !abl(A_COPIES) {
            if let Some((p, push)) = &vp.copy_pre {
                for _ in 0..rn(R_COPY) { gpu.dispatch(cmd, p, bytemuck::bytes_of(push), (push.n, 1, 1)); }
            }
        }
        // copy_pre's reset_prev range is one row (the m=1 shape); the m=4 path
        // needs all four state rows in acts.prev before the depth mix.
        if let Some(src) = v.reset_prev {
            gpu.cmd_copy(cmd, l.state_buf(acts, src), 0, &acts.prev, 0, (m * 2304 * 4) as u64);
        }
        gpu.barrier(cmd);
        if !abl(A_MIX) {
        if let Some(p) = &vp.mix {
            let mp = MixPush6 { n: 2304, n_states: vp.mix_srcs.len() as u32,
                n_queries: l.nq as u32, n_tokens: m as u32, eps: l.eps, scale: 1.0 / (2304.0f32).sqrt() };
            for _ in 0..rn(R_MIX) { gpu.dispatch(cmd, p, bytemuck::bytes_of(&mp), (m as u32, l.nq as u32, 1)); }
            gpu.barrier(cmd);
        }
        }
        if v.pass > 0 && !abl(A_CTRL) {
            let js: &[usize] = &[0, 1, 2];
            for _ in 0..rn(R_CTRL) {
            for &j in js { record_ctrl_v4(gpu, cmd, l, dv4, acts, m, j, v.pass); }
            }
            gpu.barrier(cmd);
        }
        let mkeys = extra.map(|s| (s.kc.size / (NKV as u64 * 80)) as usize)
            .unwrap_or((l.kcache.size / (NKV as u64 * 80)) as usize);
        let (ak, av, wc) = if let (Some(k), Some(v2), Some(w)) = (&vp.app_k, &vp.app_v, &vp.wcopy) {
            (k, v2, Some(w))
        } else { (&l.p_append_k, &l.p_append_v, l.p_wcopy.as_ref()) };
        if !abl(A_PRE) {
            pre_rest_v4(gpu, cmd, l, acts, m, q0, mkeys,
                v.pass > 0, l.is_swa && mkeys == WINDOW_CAP, v.shared, ak, av, wc, abl(A_NORMS), dv4);
        }
        if !abl(A_ATTN) {
        if l.is_swa {
            l.record_attn(gpu, cmd, acts, m, q0, n_keys, 0, 1, true);
        } else {
            for _ in 0..rn(R_ATTNG) { attn4.dispatch(gpu, cmd, li, q0); }
        }
        // A/B: run the *matching* m=1 kernel on the exact same buffers (Q row 0,
        // rel row 0, sink row 0, the same KV cache) and keep both dattn copies.
        // Only the kernel arithmetic can differ, so this separates a kernel
        // defect from a K/V or projection byte difference. The reference must be
        // the *window* Attn2 on SWA layers and the global Attn2 elsewhere: the
        // global Attn2 has `per_layer[li] = None` at an SWA layer, so using it
        // there dispatches nothing and compares the buffer to itself (the false
        // "max_abs 0 cos 1.0" of 201a20f).
        // INKLING_SPEC_ATTN_AB=<layer> selects the layer (0 = SWA, 5 = global).
        let ab_layer = std::env::var("INKLING_SPEC_ATTN_AB").ok()
            .and_then(|v| v.parse::<usize>().ok());
        if ab_layer == Some(li) {
            if let Some(a2) = attn2 {
                let refp = if l.is_swa { a2.win.as_deref() } else { Some(a2) };
                if let Some(rp) = refp {
                    gpu.cmd_copy(cmd, &acts.dattn, 0, &sc.ab4, 0, (SPEC_ROWS * NQ_ROWS * 4) as u64);
                    gpu.barrier(cmd);
                    rp.dispatch(gpu, cmd, li, q0, q0 + 1);
                    gpu.cmd_copy(cmd, &acts.dattn, 0, &sc.ab1, 0, (NQ_ROWS * 4) as u64);
                    gpu.cmd_copy(cmd, &sc.ab4, 0, &acts.dattn, 0, (NQ_ROWS * 4) as u64);
                    gpu.barrier(cmd);
                }
            }
        }
        }
        if !abl(A_POST) { record_post_v4(gpu, cmd, l, dv4, acts, m, &chain.p_add); }
        let has_ffn = l.p_ffnmix.is_some();
        if has_ffn {
            if !abl(A_FFNMIX) {
            if let Some(p) = &vp.ffn {
                let mp = MixPush6 { n: 2304, n_states: vp.ffn_srcs.len() as u32,
                    n_queries: 1, n_tokens: m as u32, eps: l.eps, scale: 1.0 / (2304.0f32).sqrt() };
                for _ in 0..rn(R_FFNMIX) { gpu.dispatch(cmd, p, bytemuck::bytes_of(&mp), (m as u32, 1, 1)); }
                gpu.barrier(cmd);
            }
            if v.pass > 0 && !abl(A_FFNCTRL) {
                let fast_ffnctrl = std::env::var("INKLING_FAST_FFNCTRL").is_ok()
                    && std::env::var("INKLING_OLD_FFNCTRL").is_err();
                if fast_ffnctrl {
                    for _ in 0..rn(R_FFNCTRL) {
                        record_ctrl_v4(gpu, cmd, l, dv4, acts, m, 3, v.pass);
                    }
                } else {
                    for _ in 0..rn(R_FFNCTRL) { l.record_ctrl(gpu, cmd, acts, m, 3, v.pass); }
                }
            }
            }
            if !abl(A_ROUTER) {
            for _ in 0..rn(R_ROUTER) {
            gpu.dispatch(cmd, l.p_ffnnorm.as_ref().unwrap(),
                bytemuck::bytes_of(&RmsPush { n: 2304, eps: l.eps, row0: 0 }), (m as u32, 1, 1));
            gpu.barrier(cmd);
            dense4_or_old(gpu, cmd, &dv4.router, l.router.as_ref().unwrap());
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &sb.p_route,
                bytemuck::bytes_of(&RoutePush { n_expert: 128, n_used: 8, w_scale: 8.0 }),
                (m as u32, 1, 1));
            gpu.barrier(cmd);
            }
            }
            if !abl(A_LOOKUP) {
            for _ in 0..rn(R_LOOKUP) {
                record_experts4(gpu, cmd, acts, &bank.layers[li], sb, sc, clock);
            }
            }
            if !abl(A_FFNPOST) {
            gpu.dispatch(cmd, l.p_ffnconv.as_ref().unwrap(),
                bytemuck::bytes_of(&ConvPush { n_ch: 2304, n_heads: 0, n_tokens: m as u32,
                    inv_scale: 1.0 / 5.0f32.sqrt(), has_dyn: 0 }), conv_grid(m * 2304));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, l.p_ffnadd.as_ref().unwrap(),
                bytemuck::bytes_of(&StorePush { n: (m * 2304) as u32 }), grid64(m * 2304));
            gpu.barrier(cmd);
            }
        }
        // Replace hist_step + copy_post with captures. No target is read
        // before its own visit in the same token, so only the post-pass repair
        // needs the accepted prefix. copy_post's other two jobs (prev and the
        // block state) are m=1-sized in the shared pipes, so issue them here
        // for all four rows.
        let fsrc: &Buf = if l.p_ffnmix.is_some() { &acts.dffnout } else { &acts.res };
        gpu.cmd_copy(cmd, fsrc, 0, &acts.prev, 0, (m * 2304 * 4) as u64);
        if let Some(bo) = v.block_out {
            gpu.cmd_copy(cmd, fsrc, 0, l.state_buf(acts, bo), 0, (m * 2304 * 4) as u64);
        }
        if !abl(A_HIST) {
            hist.capture(gpu, cmd, vi, acts);
        }
        if let Some(d) = dump {
            d.capture(gpu, cmd, acts, vi, 0, SPEC_ROWS);
            if li == 0 && std::env::var("INKLING_DUMP_KV").is_ok() {
                for r in 0..SPEC_ROWS { d.capture_kv(gpu, cmd, l, q0 + r, vi, r); }
            }
        }
        gpu.barrier(cmd);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_token_spec(gpu: &Gpu, cmd: vk::CommandBuffer, chain: &Chain, bank: &Bank,
        vps: &[VisitPipes], dv4: &[DenseV4], sbs: &[SpecLayerBank], attn4: &Attn4,
        hist: &SpecHist, sc: &SpecScratch, head4: &SpecHead, x0h: &Buf, idxh: &Buf,
        cnth: &Buf, q0: usize, token_idx: usize, dump: Option<&StageDump>,
        attn2: Option<&Attn2>) {
        let acts = &chain.acts;
        use std::sync::atomic::Ordering as O;
        let c0 = (gpu::DISPATCHES.load(O::Relaxed), gpu::BARRIERS.load(O::Relaxed),
            gpu::BARRIERS_SKIPPED.load(O::Relaxed), gpu::COPIES.load(O::Relaxed));
        gpu.cmd_fill(cmd, &acts.prev, 0, acts.prev.size, 0);
        for b2 in &acts.blocks {
            gpu.cmd_fill(cmd, b2, 0, b2.size, 0);
        }
        gpu.cmd_fill(cmd, &bank.counters, 0, 16, 0);
        gpu.cmd_copy(cmd, x0h, 0, &acts.x0, 0, (SPEC_ROWS * 9216) as u64);
        gpu.barrier(cmd);
        hist.snapshot(gpu, cmd);
        gpu.barrier(cmd);
        for vi in 0..chain.visits.len() {
            let li = chain.visits[vi].phys;
            let clock = 1 + (token_idx as u32) * 64 + vi as u32;
            record_visit_spec(gpu, cmd, chain, bank, &sbs[li], &vps[vi], &dv4[li], vi,
                q0, clock, attn4, hist, sc, dump, attn2);
        }
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &head4.mix,
            bytemuck::bytes_of(&MixPush6 { n: 2304, n_states: 5, n_queries: 1,
                n_tokens: SPEC_ROWS as u32, eps: chain.layers[0].eps,
                scale: 1.0 / (2304.0f32).sqrt() }),
            (SPEC_ROWS as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &head4.norm,
            bytemuck::bytes_of(&RmsPush { n: 2304, eps: chain.layers[0].eps, row0: 0 }),
            (SPEC_ROWS as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &head4.head,
            bytemuck::bytes_of(&Rows4Push { n_rows: head4.n_vocab, n_blocks: 9,
                x_stride: 2304, y_stride: head4.n_vocab }),
            ((head4.n_vocab + 7) / 8, 1, 1));
        gpu.barrier(cmd);
        let tot = SPEC_ROWS as u32 * head4.n_unpadded;
        gpu.dispatch(cmd, &head4.soft,
            bytemuck::bytes_of(&SoftRowsPush { n_rows: SPEC_ROWS as u32,
                n: head4.n_unpadded, cap: head4.softcap, stride: head4.n_vocab }),
            ((tot + 255) / 256, 1, 1));
        gpu.barrier(cmd);
        gpu.dispatch(cmd, &head4.arg,
            bytemuck::bytes_of(&ArgmaxRowsPush { n: head4.n_unpadded, stride: head4.n_vocab }),
            (SPEC_ROWS as u32, 1, 1));
        gpu.barrier(cmd);
        gpu.cmd_copy(cmd, &head4.idx, 0, idxh, 0, 16);
        gpu.cmd_copy(cmd, &bank.counters, 0, cnth, 0, 16);
        gpu.barrier(cmd);
        TOK_DIS.store(gpu::DISPATCHES.load(O::Relaxed) - c0.0, O::Relaxed);
        TOK_BAR.store(gpu::BARRIERS.load(O::Relaxed) - c0.1, O::Relaxed);
        TOK_BAR_SKIP.store(gpu::BARRIERS_SKIPPED.load(O::Relaxed) - c0.2, O::Relaxed);
        TOK_COPY.store(gpu::COPIES.load(O::Relaxed) - c0.3, O::Relaxed);
    }

    struct SpecPipe {
        pool: vk::CommandPool,
        cmd: vk::CommandBuffer,
        pending: Option<Instant>,
        rec_ms: f64,
    }

    impl SpecPipe {
        fn new(gpu: &Gpu) -> Result<Self> {
            let pool = unsafe {
                gpu.device.create_command_pool(
                    &ash::vk::CommandPoolCreateInfo::default()
                        .queue_family_index(gpu.qfam)
                        .flags(ash::vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)?
            };
            let cmd = unsafe {
                gpu.device.allocate_command_buffers(
                    &ash::vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(ash::vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1))?
            }[0];
            Ok(Self { pool, cmd, pending: None, rec_ms: 0.0 })
        }

        #[allow(clippy::too_many_arguments)]
        fn prepare(&mut self, gpu: &Gpu, chain: &Chain, bank: &Bank, vps: &[VisitPipes],
            dv4: &[DenseV4], sbs: &[SpecLayerBank], attn4: &Attn4, hist: &SpecHist,
            attn2: Option<&Attn2>, sc: &SpecScratch, head4: &SpecHead, q0: usize, tok_idx: usize,
            dump: Option<&StageDump>) -> Result<()> {
            let t = Instant::now();
            unsafe {
                gpu.device.begin_command_buffer(self.cmd,
                    &ash::vk::CommandBufferBeginInfo::default()
                        .flags(ash::vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            }
            record_token_spec(gpu, self.cmd, chain, bank, vps, dv4, sbs, attn4, hist, sc, head4,
                &sc.x0h, &sc.idxh, &sc.cnth, q0, tok_idx, dump, attn2);
            unsafe { gpu.device.end_command_buffer(self.cmd)?; }
            self.rec_ms = t.elapsed().as_secs_f64() * 1e3;
            Ok(())
        }

        fn commit(&mut self, gpu: &Gpu, x0h: &Buf, xs: &[f32]) -> Result<()> {
            map_write(gpu, x0h, &f32_bytes(xs))?;
            unsafe {
                let submit = ash::vk::SubmitInfo::default()
                    .command_buffers(std::slice::from_ref(&self.cmd));
                gpu.device.queue_submit(gpu.queue, &[submit], ash::vk::Fence::null())?;
            }
            self.pending = Some(Instant::now());
            Ok(())
        }

        fn wait(&mut self, gpu: &Gpu, sc: &SpecScratch) -> Result<([u32; 4], [u32; 4], f64, f64)> {
            let t0 = self.pending.ok_or_else(|| anyhow::anyhow!("no pending spec pass"))?;
            unsafe { gpu.device.queue_wait_idle(gpu.queue)?; }
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            let b = map_read(gpu, &sc.idxh, 16)?;
            let arg = [u32::from_le_bytes(b[0..4].try_into().unwrap()),
                u32::from_le_bytes(b[4..8].try_into().unwrap()),
                u32::from_le_bytes(b[8..12].try_into().unwrap()),
                u32::from_le_bytes(b[12..16].try_into().unwrap())];
            let c = map_read(gpu, &sc.cnth, 16)?;
            let cnt = [u32::from_le_bytes(c[0..4].try_into().unwrap()),
                u32::from_le_bytes(c[4..8].try_into().unwrap()),
                u32::from_le_bytes(c[8..12].try_into().unwrap()),
                u32::from_le_bytes(c[12..16].try_into().unwrap())];
            self.pending = None;
            Ok((arg, cnt, self.rec_ms, wall))
        }
    }

    /// One small command buffer for history snapshot / restore / repair. These
    /// are pure vkCmdCopyBuffer entries: no kernel, no new arithmetic.
    fn hist_cmd(gpu: &Gpu, pool: vk::CommandPool, cmd: vk::CommandBuffer,
        f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        unsafe {
            gpu.device.begin_command_buffer(cmd,
                &ash::vk::CommandBufferBeginInfo::default()
                    .flags(ash::vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            f(cmd);
            gpu.device.end_command_buffer(cmd)?;
            let submit = ash::vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            gpu.device.queue_submit(gpu.queue, &[submit], ash::vk::Fence::null())?;
            gpu.device.queue_wait_idle(gpu.queue)?;
        }
        let _ = pool;
        Ok(())
    }

    /// The drafter interface. `Stub` proposes the last committed token k times;
    /// it exists so the verify pass and the accept loop can be measured before
    /// any real drafter lands. `Oracle` is the check mode: it proposes the
    /// target's own greedy continuation, which forces full acceptance and
    /// makes every row comparable with a sequential decode.
    fn spec_stub(last: u32, k: usize, out: &mut [u32]) {
        for x in out.iter_mut().take(k) { *x = last; }
    }

    #[allow(clippy::too_many_arguments)]
    fn spec_run(gpu: &Gpu, g: &Gguf, t_embd: &gguf::TensorInfo, tok_norm: &[f32],
        eps: f32, chain: &Chain, bank: &Bank, vps: &[VisitPipes], p_fast: &[Option<Pipe>],
        p_comb: &Pipe, attn2: &Attn2, head: &HeadStatic, q: &Question, ctx: usize,
        n_out: usize, check: bool, oracle: bool, attn_mode: u8,
        ids_out: Option<&Path>, stage: bool, breakdown: bool) -> Result<()> {
        if n_out == 0 { bail!("--spec-check/--spec-run needs a positive token count"); }
        let t0 = Instant::now();
        let dv4 = build_dense4(gpu, chain)?;
        let sc = SpecScratch::new(gpu)?;
        let sbs = build_spec_bank(gpu, chain, bank, &sc)?;
        let attn4 = Attn4::new(gpu, chain, max_of_keys(chain))?;
        let head4 = SpecHead::new(gpu, g, chain)?;
        let hist = SpecHist::new(gpu, chain)?;
        eprintln!("  spec: {} dense rows4 sets, {} hist sites ({:.2} MB arena, 7 rows/site), setup {:.1} s",
            dv4.iter().filter(|d| d.q.is_some()).count(), hist.sites.len(),
            hist.bytes as f64 / 1e6, t0.elapsed().as_secs_f64());
        let spec_dump = if stage { Some(StageDump::new(gpu, chain)?) } else { None };
        let ref_dump = if stage { Some(StageDump::new(gpu, chain)?) } else { None };
        let mut repair_ms: Vec<f64> = Vec::new();
        let repair_pool = unsafe {
            gpu.device.create_command_pool(
                &ash::vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.qfam)
                    .flags(ash::vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)?
        };
        let repair_cmd = unsafe {
            gpu.device.allocate_command_buffers(
                &ash::vk::CommandBufferAllocateInfo::default()
                    .command_pool(repair_pool)
                    .level(ash::vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1))?
        }[0];
        let mut sp = SpecPipe::new(gpu)?;
        // Question prefill on the normal m=1 path, then switch to the m=4 loop.
        let mut tp = TokPipe::new(gpu, chain.head.as_ref().unwrap().n_unpadded as usize)?;
        let qlen = q.ids.len();
        let mut last = 0u32;
        let t_pre = Instant::now();
        for j in 0..qlen {
            if j > 0 {
                let xs = load_x_ids(g, t_embd, tok_norm, &[q.ids[j]], eps)?;
                tp.commit(gpu, &xs)?;
            } else {
                let xs = load_x_ids(g, t_embd, tok_norm, &[q.ids[0]], eps)?;
                tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head,
                    ctx, 0, attn_mode, None, 0)?;
                tp.commit(gpu, &xs)?;
            }
            if j + 1 < qlen {
                tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head,
                    ctx + j + 1, j + 1, attn_mode, None, 0)?;
            }
            let (out, _lg, _cnt, _rec, _wall) = tp.wait(gpu)?;
            last = out;
        }
        let pos0 = ctx + qlen;
        eprintln!("  spec: question prefill {} tok in {:.2} s, start pos {pos0}, x0 {last}",
            qlen, t_pre.elapsed().as_secs_f64());
        if breakdown {
            spec_breakdown(gpu, &mut sp, &sc, chain, bank, vps, &dv4, &sbs, &attn4, &hist,
                &head4, g, t_embd, tok_norm, eps, pos0, last)?;
            return Ok(());
        }
        let mut pos = pos0;
        let mut x0 = last;
        let mut tok_idx = 0usize;
        let mut emitted: Vec<u32> = Vec::new();
        let mut pass_ms: Vec<f64> = Vec::new();
        let mut rec_ms: Vec<f64> = Vec::new();
        let mut mismatch = 0usize;
        let mut ctot = [0u64; 4];
        let t_loop = Instant::now();
        let mut pass_no = 0usize;
        while emitted.len() < n_out {
            let mut greedy = [0u32; SPEC_ROWS];
            let mut ref_out = [0u32; SPEC_ROWS];
            let mut ref_lg: [Vec<f32>; SPEC_ROWS] = std::array::from_fn(|_| Vec::new());
            if check {
                eprintln!("  pass {pass_no} pos {pos} x0 {x0} check");
                hist_cmd(gpu, repair_pool, repair_cmd, |cmd| hist.snapshot(gpu, cmd))?;
                // (B) normal greedy continuation, feeding each argmax back.
                let mut input = x0;
                for j in 0..SPEC_ROWS {
                    if j > 0 {
                        let xs = load_x_ids(g, t_embd, tok_norm, &[input], eps)?;
                        tp.commit(gpu, &xs)?;
                    } else {
                        let xs = load_x_ids(g, t_embd, tok_norm, &[input], eps)?;
                        tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head,
                            pos, tok_idx, attn_mode, ref_dump.as_ref(), j)?;
                        tp.commit(gpu, &xs)?;
                    }
                    if j + 1 < SPEC_ROWS {
                        tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head,
                            pos + j + 1, tok_idx + j + 1, attn_mode, ref_dump.as_ref(), j + 1)?;
                    }
                    let (out, _lg, _cnt, _rec, _wall) = tp.wait(gpu)?;
                    greedy[j] = out;
                    input = out;
                }
                tok_idx += SPEC_ROWS;
                hist_cmd(gpu, repair_pool, repair_cmd, |cmd| hist.restore(gpu, cmd))?;
            }
            // Draft tokens: the constant stub, or the greedy continuation for
            // the exactness check.
            let mut drafts = [0u32; SPEC_ROWS - 1];
            if oracle && check {
                drafts.copy_from_slice(&greedy[0..SPEC_ROWS - 1]);
            } else {
                let mut all = [0u32; SPEC_ROWS];
                spec_stub(x0, SPEC_ROWS, &mut all);
                drafts.copy_from_slice(&all[0..SPEC_ROWS - 1]);
            }
            let mut same = [0u32; SPEC_ROWS];
            if check {
                // (E) the same-input m=1 reference: every row must match.
                // Feed same[j] literally. Feeding `out` back would run the
                // greedy continuation, not the verify pass's input sequence,
                // and every row after 0 would be compared against a different
                // token (the first stage run showed exactly that: dnorm row 1
                // differed by 12.57 while the four m=4 rows agreed).
                hist_cmd(gpu, repair_pool, repair_cmd, |cmd| hist.snapshot(gpu, cmd))?;
                same[0] = x0;
                same[1..].copy_from_slice(&drafts);
                for j in 0..SPEC_ROWS {
                    let tok_in = same[j];
                    if j > 0 {
                        let xs = load_x_ids(g, t_embd, tok_norm, &[tok_in], eps)?;
                        tp.commit(gpu, &xs)?;
                    } else {
                        let xs = load_x_ids(g, t_embd, tok_norm, &[tok_in], eps)?;
                        tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head,
                            pos, tok_idx, attn_mode, ref_dump.as_ref(), j)?;
                        tp.commit(gpu, &xs)?;
                    }
                    if j + 1 < SPEC_ROWS {
                        tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head,
                            pos + j + 1, tok_idx + j + 1, attn_mode, ref_dump.as_ref(), j + 1)?;
                    }
                    let (out, lg, _cnt, _rec, _wall) = tp.wait(gpu)?;
                    ref_out[j] = out;
                    ref_lg[j] = lg;
                }
                tok_idx += SPEC_ROWS;
                hist_cmd(gpu, repair_pool, repair_cmd, |cmd| hist.restore(gpu, cmd))?;
            }
            // (F) the verify pass.
            same[0] = x0;
            same[1..].copy_from_slice(&drafts);
            let xs = load_x_ids(g, t_embd, tok_norm, &same, eps)?;
            sp.prepare(gpu, chain, bank, vps, &dv4, &sbs, &attn4, &hist, Some(attn2), &sc, &head4, pos, tok_idx,
                spec_dump.as_ref())?;
            sp.commit(gpu, &sc.x0h, &xs)?;
            let (arg, cnt, rec, wall) = sp.wait(gpu, &sc)?;
            if let Ok(v) = std::env::var("INKLING_SPEC_ATTN_AB") {
                let abl = v.parse::<usize>().unwrap_or(usize::MAX);
                let d4 = bytes_to_f32(&gpu.download(&sc.ab4, (NQ_ROWS * 4) as u64)?);
                let d1 = bytes_to_f32(&gpu.download(&sc.ab1, (NQ_ROWS * 4) as u64)?);
                let (mut ma, mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                let mut nz = 0usize;
                for i in 0..NQ_ROWS {
                    let a = d4[i] as f64;
                    let b = d1[i] as f64;
                    ma = ma.max((a - b).abs());
                    dot += a * b;
                    na += a * a;
                    nb += b * b;
                    if d1[i] != 0.0 { nz += 1; }
                }
                let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 0.0 };
                if nz == 0 {
                    eprintln!("  spec attn AB pass {pass_no} layer {abl}: NOT RUN (no visit at that layer)");
                } else {
                    eprintln!("  spec attn AB pass {pass_no} layer {abl} row0: max_abs {ma:.3e} cos {cos:.9} nz {nz}");
                }
            }
            for (k, v) in cnt.iter().enumerate() { ctot[k] += *v as u64; }
            pass_ms.push(wall);
            rec_ms.push(rec);
            pass_no += 1;
            let mut any_bad = false;
            if check {
                for j in 0..SPEC_ROWS {
                    if arg[j] != ref_out[j] {
                        eprintln!("  SPEC MISMATCH pass {pass_no} row {j}: m=4 argmax {} vs m=1 {} (pos {})",
                            arg[j], ref_out[j], pos + j);
                        mismatch += 1;
                        any_bad = true;
                    }
                }
                // Compare the four logit rows before argmax. This separates
                // attention/state defects (rows differ from m=1) from a head or
                // argmax defect (rows match but indices differ). It also prints
                // row t vs row 0 so a collapsed pass (all rows equal) is named.
                if pass_no == 1 || any_bad {
                    let nb = (SPEC_ROWS * head4.n_vocab as usize * 4) as u64;
                    let sv = bytes_to_f32(&gpu.download(&head4.capped, nb)?);
                    let n = head4.n_unpadded as usize;
                    let stride = head4.n_vocab as usize;
                    for j in 0..SPEC_ROWS {
                        let a = &sv[j * stride..j * stride + n];
                        let r = &ref_lg[j];
                        let (mut ma, mut dot, mut na, mut nr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                        let mut m0 = 0.0f64;
                        for i in 0..n.min(r.len()) {
                            let av = a[i] as f64;
                            let rv = r[i] as f64;
                            ma = ma.max((av - rv).abs());
                            dot += av * rv;
                            na += av * av;
                            nr += rv * rv;
                            m0 = m0.max((av - sv[i] as f64).abs());
                        }
                        let cos = if na > 0.0 && nr > 0.0 { dot / (na.sqrt() * nr.sqrt()) } else { 0.0 };
                        eprintln!("  spec logits pass {pass_no} row {j}: vs m=1 max_abs {ma:.3e} cos {cos:.9}; vs row0 max_abs {m0:.3e}");
                    }
                }
                if stage && pass_no == 1 {
                    if let (Some(sd), Some(rd)) = (spec_dump.as_ref(), ref_dump.as_ref()) {
                        dump_report(gpu, chain, sd, rd)?;
                    }
                }
            }
            // (2) accept the longest draft prefix that matches the target.
            let mut a = 0usize;
            while a < SPEC_ROWS - 1 && drafts[a] == arg[a] { a += 1; }
            let mut emit_now = Vec::with_capacity(a + 1);
            for j in 0..=a { emit_now.push(arg[j]); }
            if check {
                for (j, &e) in emit_now.iter().enumerate() {
                    if e != greedy[j] {
                        eprintln!("  SPEC EMIT MISMATCH pass {pass_no}: emitted[{j}] {e} vs greedy {} at pos {}",
                            greedy[j], pos + j);
                        mismatch += 1;
                    }
                }
            }
            emitted.extend_from_slice(&emit_now);
            // Rollback is the integer, then repair rows A-2..A of every
            // history target from the 7-row stack.
            let tr = Instant::now();
            hist_cmd(gpu, repair_pool, repair_cmd, |cmd| hist.repair(gpu, cmd, a))?;
            repair_ms.push(tr.elapsed().as_secs_f64() * 1e3);
            pos += a + 1;
            x0 = arg[a];
            if env_flag("INKLING_SPEC_TRACE") {
                eprintln!("  spec pass {pass_no}: A {a} emit {:?} next {x0} pos {pos}", emit_now);
            }
        }
        emitted.truncate(n_out);
        let dtw = t_loop.elapsed().as_secs_f64();
        let p50 = pct(&pass_ms, 0.5);
        eprintln!("== spec {}: {} passes, {} emitted tokens, {:.2} tok/pass, {:.2} tok/s e2e ==",
            if check { "check" } else { "run" }, pass_no, emitted.len(),
            pass_ms.len() as f64, emitted.len() as f64 / dtw.max(1e-9));
        eprintln!("  pass GPU submit->idle p50 {:.1} ms p95 {:.1} ms; record p50 {:.1} ms; wall {:.2} s",
            p50, pct(&pass_ms, 0.95), pct(&rec_ms, 0.5), dtw);
        eprintln!("  history repair p50 {:.2} ms (3 copies/site x {} sites)",
            pct(&repair_ms, 0.5), hist.sites.len());
        let np = pass_ms.len().max(1) as f64;
        eprintln!("  last pass commands: dispatch {} barrier {} copy {}",
            TOK_DIS.load(std::sync::atomic::Ordering::Relaxed),
            TOK_BAR.load(std::sync::atomic::Ordering::Relaxed),
            TOK_COPY.load(std::sync::atomic::Ordering::Relaxed));
        eprintln!("  expert cache/pass: hits {:.0} misses {:.0} evictions {:.0} cold {:.1} MB ({:.1} MB/pass)",
            ctot[0] as f64 / np, ctot[1] as f64 / np, ctot[2] as f64 / np,
            ctot[3] as f64 * 4.0 / 1e6, ctot[3] as f64 * 4.0 / 1e6 / np);
        eprintln!("  tokens: {:?}", emitted);
        if mismatch > 0 {
            bail!("spec-check: {mismatch} mismatch(es) between the m=4 pass and the m=1 reference");
        }
        if let Some(p) = ids_out {
            let csv = emitted.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
            if let Some(d) = p.parent() { fs::create_dir_all(d)?; }
            fs::write(p, format!("{csv}\n"))?;
            eprintln!("  spec ids: {}", p.display());
        }
        if check {
            eprintln!("  spec-check: PASS ({} passes x {} rows matched the m=1 forward exactly)",
                pass_no, SPEC_ROWS);
        }
        Ok(())
    }

    fn max_of_keys(chain: &Chain) -> usize {
        chain.layers.iter()
            .map(|l| (l.kcache.size / (NKV as u64 * 80)) as usize)
            .max().unwrap_or(0)
    }

    fn env_flag(name: &str) -> bool { std::env::var(name).is_ok() }

    /// Optional per-visit stage dump for the exactness bisect. The layout is
    /// [visit][row][buffer][len]; the spec pass fills all four rows and the
    /// four m=1 reference tokens fill one row each, so a host diff names the
    /// first visit and buffer where the m=4 path leaves the m=1 state.
    struct StageDump { bufs: [Buf; 16], n_visits: usize }

    const STAGE_LENS: [usize; 16] = [2304, 3072, 1024, 1024, 3072, 2304, 2304, 2304, 2304, 1024, 1024, 3072, 384, 24, 160, 160];
    const STAGE_NAMES: [&str; 16] = ["dnorm", "dq", "dk", "dv", "dattn", "do", "dpost", "dmoe", "prev", "dkc", "dvr", "dqc", "drc", "dsink", "kvk", "kvv"];

    impl StageDump {
        fn new(gpu: &Gpu, chain: &Chain) -> Result<Self> {
            let usage = ash::vk::BufferUsageFlags::STORAGE_BUFFER
                | ash::vk::BufferUsageFlags::TRANSFER_DST;
            let mut bufs = [buf(gpu, 16)?; 16];
            for b in 0..16 {
                bufs[b] = gpu.create_buffer((chain.visits.len() * SPEC_ROWS * STAGE_LENS[b] * 4) as u64,
                    usage, true)?;
            }
            Ok(Self { bufs, n_visits: chain.visits.len() })
        }

        fn capture(&self, gpu: &Gpu, cmd: vk::CommandBuffer, acts: &Acts, vi: usize,
            dst_row: usize, n_rows: usize) {
            let srcs: [&Buf; 16] = [&acts.dnorm, &acts.dq, &acts.dk, &acts.dv, &acts.dattn,
                &acts.do_, &acts.dpost, &acts.dmoe, &acts.prev, &acts.dkc, &acts.dvr,
                &acts.dqc, &acts.drc, &acts.dsink, &acts.dkc, &acts.dvr];
            for b in 0..14 {
                let len = STAGE_LENS[b];
                let dst = ((vi * SPEC_ROWS + dst_row) * len * 4) as u64;
                gpu.cmd_copy(cmd, srcs[b], 0, &self.bufs[b], dst, (n_rows * len * 4) as u64);
            }
        }
        /// Dump one key's q4 K and V blocks (all KV heads) into the kvk/kvv
        /// stages, at this visit's slot for `row`.
        fn capture_kv(&self, gpu: &Gpu, cmd: vk::CommandBuffer, l: &LayerGpu, key: usize,
            vi: usize, row: usize) {
            let max_keys = (l.kcache.size / (NKV as u64 * 80)) as usize;
            for kv in 0..NKV {
                let src = ((kv * max_keys + key) * 80) as u64;
                let dst = (((vi * SPEC_ROWS + row) * 160 + kv * 20) as u64) * 4;
                gpu.cmd_copy(cmd, &l.kcache, src, &self.bufs[14], dst, 80);
                gpu.cmd_copy(cmd, &l.vcache, src, &self.bufs[15], dst, 80);
            }
        }
    }
    /// Name the first (visit, buffer, row) where the m=4 state leaves the
    /// m=1 state, and print whether the spec rows collapsed onto row 0 at the
    /// first visit. Host diff of two host-visible dumps; check mode only.
    fn dump_report(gpu: &Gpu, chain: &Chain, spec: &StageDump, refd: &StageDump) -> Result<()> {
        // Visit-major: the first stage is the first (visit, buffer, row) in
        // model order. The previous scan was buffer-major, which reported
        // visit 1/dnorm without ever testing visit 0's dattn.
        let mut data: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(16);
        for b in 0..16 {
            let s = bytes_to_f32(&map_read(gpu, &spec.bufs[b], spec.bufs[b].size as usize)?);
            let r = bytes_to_f32(&map_read(gpu, &refd.bufs[b], refd.bufs[b].size as usize)?);
            data.push((s, r));
        }
        // Visit-0 table: every buffer, every row, m=4 vs the m=1 reference.
        print!("  visit 0 vs m=1:");
        for b in 0..16 {
            let (s, r) = &data[b];
            let len = STAGE_LENS[b];
            for row in 0..SPEC_ROWS {
                let off = row * len;
                let mut ma = 0.0f64;
                for i in 0..len { ma = ma.max((s[off + i] - r[off + i]).abs() as f64); }
                print!(" {}/{row} {ma:.2e}", STAGE_NAMES[b]);
            }
        }
        println!();
        // First divergence in visit-major order.
        let mut first = None;
        'outer: for vi in 0..spec.n_visits {
            for b in 0..16 {
                let (s, r) = &data[b];
                let len = STAGE_LENS[b];
                for row in 0..SPEC_ROWS {
                    let off = (vi * SPEC_ROWS + row) * len;
                    let mut ma = 0.0f64;
                    for i in 0..len { ma = ma.max((s[off + i] - r[off + i]).abs() as f64); }
                    if ma > 1e-5 { first = Some((vi, b, row, ma)); break 'outer; }
                }
            }
        }
        // Collapse probe at visit 0: spec row r vs spec row 0.
        print!("  stage visit 0 collapse (rows 1..3 vs row 0):");
        for b in [0usize, 4, 8] {
            let (s, _) = &data[b];
            let len = STAGE_LENS[b];
            for row in 1..SPEC_ROWS {
                let mut m0 = 0.0f64;
                for i in 0..len { m0 = m0.max((s[row * len + i] - s[i]).abs() as f64); }
                print!(" {}/{row} {m0:.1e}", STAGE_NAMES[b]);
            }
        }
        println!();
        if let Some((vi, b, row, ma)) = first {
            let v = &chain.visits[vi];
            eprintln!("  FIRST DIVERGENCE: visit {vi} (layer {} pass {}) {} row {row} max_abs {ma:.3e} vs m=1",
                v.phys, v.pass, STAGE_NAMES[b]);
        } else {
            eprintln!("  stage: no visit differs above 1e-5; the divergence is in the head or argmax");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn spec_breakdown(gpu: &Gpu, sp: &mut SpecPipe, sc: &SpecScratch, chain: &Chain,
        bank: &Bank, vps: &[VisitPipes], dv4: &[DenseV4], sbs: &[SpecLayerBank],
        attn4: &Attn4, hist: &SpecHist, head4: &SpecHead,
        g: &Gguf, t_embd: &gguf::TensorInfo, tok_norm: &[f32], eps: f32, pos: usize,
        x0: u32) -> Result<()> {
        let xs = load_x_ids(g, t_embd, tok_norm, &[x0; SPEC_ROWS], eps)?;
        let masks: [(&str, u32); 9] = [
            ("full", 0), ("head-only", A_SPEC_HEAD), ("no-attn", A_ATTN),
            ("no-experts", A_LOOKUP), ("no-router", A_ROUTER), ("no-pre", A_PRE),
            ("no-post", A_POST), ("no-ffnpost", A_FFNPOST | A_FFNMIX), ("no-copies", A_COPIES),
        ];
        for (name, mask) in masks {
            ABL.store(mask, std::sync::atomic::Ordering::Relaxed);
            let mut ms = Vec::new();
            for k in 0..3 {
                sp.prepare(gpu, chain, bank, vps, dv4, sbs, attn4, hist, None, sc, head4, pos, 0, None)?;
                sp.commit(gpu, &sc.x0h, &xs)?;
                let (_a, _c, _r, w) = sp.wait(gpu, sc)?;
                if k > 0 { ms.push(w); }
            }
            eprintln!("  breakdown {name:12}: {:.1} ms p50", pct(&ms, 0.5));
        }
        ABL.store(0, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    // ---------------------------------------------------------------- questions

    struct Question { id: String, text: String, ids: Vec<u32> }
    fn load_questions(path: &Path) -> Result<Vec<Question>> {
        let s = fs::read_to_string(path)?;
        let mut out = Vec::new();
        for (ln, line) in s.lines().enumerate() {
            let line = line.trim_end();
            if line.is_empty() || line.starts_with('#') { continue; }
            let mut it = line.splitn(3, '\t');
            let id = it.next().unwrap_or("").to_string();
            let text = it.next().unwrap_or("").to_string();
            let ids_s = it.next().ok_or_else(|| anyhow::anyhow!("{}:{}: want id<TAB>text<TAB>ids", path.display(), ln + 1))?;
            let ids: Vec<u32> = ids_s.split(',').filter(|x| !x.trim().is_empty())
                .map(|x| x.trim().parse::<u32>().map_err(|e| anyhow::anyhow!("{}:{}: {e}", path.display(), ln + 1)))
                .collect::<Result<_>>()?;
            if ids.is_empty() { bail!("{}:{}: no ids", path.display(), ln + 1); }
            out.push(Question { id, text, ids });
        }
        if out.is_empty() { bail!("no questions in {}", path.display()); }
        Ok(out)
    }
    fn pct(v: &[f64], p: f64) -> f64 {
        if v.is_empty() { return 0.0; }
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[((s.len() - 1) as f64 * p).round() as usize]
    }
    fn arg_val(args: &[String], name: &str) -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
    }
    fn flag(args: &[String], name: &str) -> bool { args.iter().any(|a| a == name) }

    fn map_write(gpu: &Gpu, b: &Buf, data: &[u8]) -> Result<()> {
        unsafe {
            let ptr = gpu.device.map_memory(b.memory, 0, data.len() as u64, ash::vk::MemoryMapFlags::empty())? as *mut u8;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
            gpu.device.unmap_memory(b.memory);
        }
        Ok(())
    }
    fn map_read(gpu: &Gpu, b: &Buf, n: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; n];
        unsafe {
            let ptr = gpu.device.map_memory(b.memory, 0, n as u64, ash::vk::MemoryMapFlags::empty())? as *const u8;
            std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), n);
            gpu.device.unmap_memory(b.memory);
        }
        Ok(out)
    }

    /// Tiny standalone check of slot_lookup + expert_gather on a 1 KiB expert.
    /// Run on the Intel iGPU (INKLING_GPU=Intel) so the AMD card stays free.
    fn test_cache() -> Result<()> {
        let gpu = Gpu::new()?;
        let words4 = 64usize; // 1 KiB expert
        let n_slots = 8u32;
        let n_pin = 4u32;
        let mut off = vec![0xFFFF_FFFFu32; 128];
        let mut store = vec![0u32; 6 * words4 * 4];
        for (i, e) in [100u32, 101, 102, 103, 104, 105].iter().enumerate() {
            off[*e as usize] = (i * words4) as u32;
            for j in 0..words4 * 4 { store[i * words4 * 4 + j] = (*e) * 1000 + j as u32; }
        }
        let host = gpu.create_buffer((store.len() * 4) as u64, ash::vk::BufferUsageFlags::STORAGE_BUFFER
            | ash::vk::BufferUsageFlags::TRANSFER_SRC, true)?;
        gpu.upload(&host, bytemuck::cast_slice(&store))?;
        let bank = buf(&gpu, (n_slots as usize * words4 * 16) as u64)?;
        let mut pin_bytes = vec![0u32; (n_pin as usize) * words4 * 4];
        for e in 0..n_pin as usize {
            for j in 0..words4 * 4 { pin_bytes[e * words4 * 4 + j] = (e as u32) * 1000 + j as u32; }
        }
        gpu.upload(&bank, bytemuck::cast_slice(&pin_bytes))?;
        let mut map = vec![0xFFFF_FFFFu32; 128];
        let mut se = vec![0xFFFF_FFFFu32; n_slots as usize];
        for e in 0..n_pin as usize { map[e] = e as u32; se[e] = e as u32; }
        let map_b = buf(&gpu, 512)?; gpu.upload(&map_b, bytemuck::cast_slice(&map))?;
        let age_b = buf(&gpu, (n_slots * 4) as u64)?; gpu.upload(&age_b, &vec![0u8; n_slots as usize * 4])?;
        let se_b = buf(&gpu, (n_slots * 4) as u64)?; gpu.upload(&se_b, bytemuck::cast_slice(&se))?;
        let slots_b = buf(&gpu, 32)?; gpu.upload(&slots_b, &[0u8; 32])?;
        let miss_b = buf(&gpu, 68)?; gpu.upload(&miss_b, &[0u8; 68])?;
        let off_b = buf(&gpu, 512)?; gpu.upload(&off_b, bytemuck::cast_slice(&off))?;
        let cnt_b = buf(&gpu, 16)?; gpu.upload(&cnt_b, &[0u8; 16])?;
        let p_slot = gpu.pipe(SLOT_SPV, 7, 20)?;
        let ids_b = buf(&gpu, 32)?;
        gpu.bind(&p_slot, &[&map_b, &age_b, &se_b, &ids_b, &slots_b, &miss_b, &cnt_b]);
        let p_g = gpu.pipe(EXP_GATHER_SPV, 4, 4)?;
        gpu.bind(&p_g, &[&host, &off_b, &miss_b, &bank]);
        let mut run = |ids: &[u32], clock: u32| -> Result<(Vec<u32>, Vec<u32>, [u32; 4])> {
            gpu.upload(&ids_b, bytemuck::cast_slice(ids))?;
            gpu.upload(&cnt_b, &[0u8; 16])?;
            gpu.run(|cmd| {
                gpu.dispatch(cmd, &p_slot, bytemuck::bytes_of(&SlotPush { n_used: ids.len() as u32,
                    n_slots, n_pin, clock, expert_words: words4 as u32 * 4 }), (1, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &p_g, bytemuck::bytes_of(&(words4 as u32)), ((words4 as u32 + 255) / 256, 8, 1));
                gpu.barrier(cmd);
            })?;
            let bank_v = bytes_to_u32(&gpu.download(&bank, bank.size)?);
            let c = bytes_to_u32(&gpu.download(&cnt_b, 16)?);
            Ok((bank_v, bytes_to_u32(&gpu.download(&slots_b, 32)?), [c[0], c[1], c[2], c[3]]))
        };
        // 4 hits, 3 misses into tail slots 4/5/6, no eviction.
        let ids = [0u32, 1, 2, 3, 100, 101, 100, 102];
        let (bank_v, slots, cnt) = run(&ids, 1)?;
        eprintln!("test-cache: slots {:?} counters {:?}", slots, cnt);
        for (pos, e) in [(4usize, 100u32), (5, 101), (7, 102)] {
            let s = slots[pos] as usize;
            for j in 0..words4 * 4 {
                if bank_v[s * words4 * 4 + j] != e * 1000 + j as u32 {
                    bail!("test-cache: slot {s} expert {e} word {j} mismatch");
                }
            }
        }
        if cnt != [5, 3, 0, 3 * words4 as u32 * 4] { bail!("test-cache: counter mismatch {cnt:?}"); }
        // Fill the last free tail slot, then evict the two oldest across visits.
        let (_, s3, c3) = run(&[103u32], 2)?;
        eprintln!("test-cache fill: slots {:?} counters {:?}", s3, c3);
        if s3[0] != 7 || c3 != [0, 1, 0, words4 as u32 * 4] { bail!("test-cache: fill mismatch"); }
        let (bank4, _, c4) = run(&[104u32], 3)?;
        if c4 != [0, 1, 1, words4 as u32 * 4] { bail!("test-cache: first evict counter mismatch {c4:?}"); }
        for j in 0..words4 * 4 {
            if bank4[4 * words4 * 4 + j] != 104 * 1000 + j as u32 { bail!("test-cache: evict 104 mismatch"); }
        }
        let (bank5, _, c5) = run(&[105u32], 4)?;
        if c5 != [0, 1, 1, words4 as u32 * 4] { bail!("test-cache: second evict counter mismatch {c5:?}"); }
        for j in 0..words4 * 4 {
            if bank5[5 * words4 * 4 + j] != 105 * 1000 + j as u32 { bail!("test-cache: evict 105 mismatch"); }
        }
        eprintln!("test-cache: PASS (slot lookup, LRU eviction, host gather)");
        Ok(())
    }

    /// Time pass A (scores) and pass B (stats + V) separately on the real 500K
    /// global cache of layer 5. One visit; multiply by 8 for the token.
    /// `--bench-sel`: the four-gate audit of the wired selector on one real
    /// visit, without the expert bank, so it fits beside a co-tenant.
    ///
    /// Dense (two-pass) and sparse run on the same query, the same K/V and the
    /// same sink. The score plane the dense pass already materialises is the
    /// reference: it gives the exact weights, so the audit can state error, cos,
    /// decision margin and p_tail on the engine's own selection, and can check
    /// that the sparse kernel agrees with a CPU recomputation of its own math.
    #[allow(clippy::too_many_lines)]
    fn bench_sel(gpu: &Gpu, chain: &Chain, attn2: &Attn2, st: &SelState, ctx: usize) -> Result<()> {
        let acts = &chain.acts;
        let li = chain.layers.iter().position(|l| !l.is_swa)
            .ok_or_else(|| anyhow::anyhow!("no global layer"))?;
        let q0 = ctx - 1;
        eprintln!("== sel-audit: layer {li}, {ctx} keys, one visit, q0 {q0} ==");
        let dump = std::env::var("SEL_DUMP")
            .unwrap_or_else(|_| r"..\results\raw\sparse-128k-final\dump".into());
        let t: usize = std::env::var("SEL_TOK").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let qpath = Path::new(&dump).join("q.bin");
        let q: Vec<f32> = if qpath.exists() {
            let b = fs::read(&qpath)?;
            let all: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            if all.len() < (t + 1) * NH * HD { bail!("q.bin too short for token {t}"); }
            eprintln!("sel-audit: query from {} token {t} (real 24x128)", qpath.display());
            all[t * NH * HD..(t + 1) * NH * HD].to_vec()
        } else {
            eprintln!("sel-audit: WARN no {} - synthetic query", qpath.display());
            let mut s: u64 = 0x1234_5678_9abc_def0;
            (0..NH * HD).map(|_| {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                (((s >> 40) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.05
            }).collect()
        };
        // r (the relative-bias query): least squares against the dump's own bias
        // table, so the position prior is the real one and not a stand-in.
        let rb = bytes_to_f32(&gpu.download(&chain.layers[li].rel_bias, (EXTENT as u64) * 16 * 4)?);
        let bpath = Path::new(&dump).join("bias.bin");
        let mut r = vec![0.0f32; NH * 16];
        if bpath.exists() {
            let b = fs::read(&bpath)?;
            let all: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let base = t * NH * 1025;
            let mut a = vec![0.0f64; 16 * 16];
            for dd in 0..EXTENT as usize {
                for i in 0..16usize {
                    for j in 0..16usize { a[i * 16 + j] += (rb[dd * 16 + i] as f64) * (rb[dd * 16 + j] as f64); }
                }
            }
            for i in 0..16 { a[i * 16 + i] += 1e-9; }
            for h in 0..NH {
                let mut m = a.clone();
                let mut rhs = vec![0.0f64; 16];
                for dd in 0..EXTENT as usize {
                    let y = all[base + h * 1025 + dd] as f64;
                    for i in 0..16usize { rhs[i] += rb[dd * 16 + i] as f64 * y; }
                }
                for c in 0..16usize {
                    let piv = m[c * 16 + c];
                    for rr in 0..16usize {
                        if rr == c { continue; }
                        let f = m[rr * 16 + c] / piv;
                        if f != 0.0 {
                            for cc in 0..16usize { m[rr * 16 + cc] -= f * m[c * 16 + cc]; }
                            rhs[rr] -= f * rhs[c];
                        }
                    }
                }
                for i in 0..16usize { r[h * 16 + i] = (rhs[i] / m[i * 16 + i]) as f32; }
            }
            eprintln!("sel-audit: r fitted from {} (rank-16 bias), sink 0", bpath.display());
        } else {
            eprintln!("sel-audit: WARN no {} - r = 0 (no position prior)", bpath.display());
        }
        gpu.upload(&acts.dqc, &f32_bytes(&q))?;
        gpu.upload(&acts.drc, &f32_bytes(&r))?;
        gpu.upload(&acts.dsink, &f32_bytes(&vec![0.0f32; NH]))?;

        let t0 = Instant::now();
        let mut dense_ms = f64::INFINITY;
        for _ in 0..3 {
            let (_, ms) = gpu.run_timed(|cmd| { attn2.dispatch(gpu, cmd, li, q0, ctx); })?;
            dense_ms = dense_ms.min(ms);
        }
        let (_, dense_rec) = gpu.run_timed(|cmd| { attn2.dispatch(gpu, cmd, li, q0, ctx); })?;
        let dense_out = bytes_to_f32(&gpu.download(&acts.dattn, (NH * HD * 4) as u64)?);
        let smk = attn2.max_keys;
        let scores = bytes_to_f32(&gpu.download(&attn2.scores, (NH * smk * 4) as u64)?);
        let mut sparse_ms = f64::INFINITY;
        for _ in 0..3 {
            let (_, ms) = gpu.run_timed(|cmd| { st.select(gpu, cmd, li, q0, ctx); st.attend(gpu, cmd, li, q0, ctx); })?;
            sparse_ms = sparse_ms.min(ms);
        }
        let (_, sparse_rec) = gpu.run_timed(|cmd| { st.select(gpu, cmd, li, q0, ctx); st.attend(gpu, cmd, li, q0, ctx); })?;
        let sparse_out = bytes_to_f32(&gpu.download(&acts.dattn, (NH * HD * 4) as u64)?);
        let (s0, r0, _) = st.pool(ctx);
        let nch = ctx.div_ceil(SEL_CHUNK);
        let n_out = nch + 2;
        let cnt = bytes_to_u32(&gpu.download(&st.cnt, (NKV * nch * 4) as u64)?);
        let selv = bytes_to_u32(&gpu.download(&st.sel, (NKV * nch * SEL_CHUNK * 4) as u64)?);
        let cst = bytes_to_f32(&gpu.download(&st.cst, (NKV * n_out * 6 * 4) as u64)?);
        let tacc = bytes_to_f32(&gpu.download(&st.acc, (NKV * n_out * 3 * 128 * 4) as u64)?);
        let mut vv = vec![0.0f32; NKV * ctx * HD];
        let mut drow = vec![0.0f32; 128];
        for kv in 0..NKV {
            let vraw = gpu.download_range(&chain.layers[li].vcache,
                (kv * smk * 80) as u64, (ctx * 80) as u64)?;
            for k in 0..ctx {
                sel_deq_row(&vraw[k * 80..k * 80 + 80], &mut drow);
                vv[(kv * ctx + k) * HD..][..HD].copy_from_slice(&drow);
            }
        }

        // ---- selector diagnostic: does the pq score rank like the true score? ----
        let forced_n = (s0 as usize).min(ctx) + ctx.saturating_sub(r0 as usize);
        if std::env::var("SEL_DIAG").is_ok() {
            let sl = st.layers[li].as_ref().unwrap();
            let lutv = bytes_to_f32(&gpu.download(&st.lut, (NH * 2049 * 4) as u64)?);
            let biasv = bytes_to_f32(&gpu.download(&sl.bias, (NH * 1025 * 4) as u64)?);
            let codev = gpu.download(&sl.codes, (NKV * smk * 8) as u64)?;
            let nf = (ctx - forced_n).max(1);
            let want = ((nf as f64) * st.frac as f64) as usize;
            for kv in 0..NKV {
                for j in 0..3usize {
                    let head = kv * 3 + j;
                    let lb = head * 2049;
                    let mdot = lutv[lb + 2048];
                    let mut pq = Vec::with_capacity(ctx);
                    for k in 0..ctx {
                        let o = (kv * smk + k) * 8;
                        let c0 = u32::from_le_bytes(codev[o..o + 4].try_into().unwrap());
                        let c1 = u32::from_le_bytes(codev[o + 4..o + 8].try_into().unwrap());
                        let dd = 1024usize.min(q0 - k);
                        let mut sc = mdot + biasv[head * 1025 + dd];
                        for q in 0..4 { sc += lutv[lb + q * 256 + ((c0 >> (8 * q)) & 0xFF) as usize]; }
                        for q in 0..4 { sc += lutv[lb + (4 + q) * 256 + ((c1 >> (8 * q)) & 0xFF) as usize]; }
                        pq.push(sc);
                    }
                    let sp = &scores[head * smk..head * smk + ctx];
                    // pearson over the pool
                    let (mut mx, mut my, mut xx, mut yy, mut xy) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
                    let (mut nn) = 0.0f64;
                    for k in (s0 as usize)..(r0 as usize) {
                        let a = pq[k] as f64;
                        let b = sp[k] as f64;
                        mx += a; my += b; xx += a * a; yy += b * b; xy += a * b; nn += 1.0;
                    }
                    let cov = xy / nn - (mx / nn) * (my / nn);
                    let sdx = (xx / nn - (mx / nn).powi(2)).max(1e-30).sqrt();
                    let sdy = (yy / nn - (my / nn).powi(2)).max(1e-30).sqrt();
                    let corr = cov / (sdx * sdy);
                    // what the pq top-f captures, and the overlap with the true top-f
                    let mut ord: Vec<usize> = ((s0 as usize)..(r0 as usize)).collect();
                    ord.sort_unstable_by(|&a, &b| pq[b].partial_cmp(&pq[a]).unwrap());
                    let mut true_ord = ord.clone();
                    true_ord.sort_unstable_by(|&a, &b| sp[b].partial_cmp(&sp[a]).unwrap());
                    let mut m = sp.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let _ = &mut m;
                    let mut tot = 0.0f64;
                    for k in 0..ctx { tot += ((sp[k] as f64) - m).exp(); }
                    let mut cap = 0.0f64;
                    for &k in ord.iter().take(want) { cap += ((sp[k] as f64) - m).exp(); }
                    let full = if want <= ord.len() { 1.0 } else { 0.0 };
                    let mut hit = 0usize;
                    {
                        let set: std::collections::HashSet<usize> = ord.iter().take(want).cloned().collect();
                        for &k in true_ord.iter().take(want) { if set.contains(&k) { hit += 1; } }
                    }
                    eprintln!("  diag h{head} (kv{kv} j{j}): pq-vs-true corr {corr:.4}, pq top-{want} captures {:.3} of the mass, overlap {:.3}{}",
                        cap / tot, hit as f64 / want.max(1) as f64, if full > 0.0 { "" } else { "" });
                }
            }
        }
        let forced_n = (s0 as usize).min(ctx) + ctx.saturating_sub(r0 as usize);
        if std::env::var("SEL_DEBUG").is_ok() {
            let kt = bytes_to_f32(&gpu.download(&st.layers[li].as_ref().unwrap().kt, (NKV * 128 * 4) as u64)?);
            let ksv = bytes_to_f32(&gpu.download(&st.ks, (NKV * n_out * 128 * 4) as u64)?);
            let kraw = gpu.download_range(&chain.layers[li].kcache, 0, (ctx * 80) as u64)?;
            let mut kcpu = vec![0.0f32; 128];
            let mut krow = vec![0.0f32; 128];
            for k in 0..ctx {
                sel_deq_row(&kraw[k * 80..k * 80 + 80], &mut krow);
                for d in 0..128 { kcpu[d] += krow[d]; }
            }
            let mut ks_sum = vec![0.0f32; 128];
            for c in 0..(nch + 1) { for d in 0..128 { ks_sum[d] += ksv[c * 128 + d]; } }
            eprintln!("  dbg kv0 K sums: cpu[{:.3},{:.3}] ktot[{:.3},{:.3}] sel[{:.3},{:.3}]",
                kcpu[0], kcpu[1], kt[0], kt[1], ks_sum[0], ks_sum[1]);
            let vt = bytes_to_f32(&gpu.download(&st.layers[li].as_ref().unwrap().vt, (NKV * 128 * 4) as u64)?);
            let finite = |v: &[f32]| v.iter().filter(|x| x.is_finite()).count();
            eprintln!("  dbg kt finite {}/{}, vt finite {}/{}", finite(&kt), kt.len(), finite(&vt), vt.len());
            eprintln!("  dbg dense_out finite {}/{}, sparse_out finite {}/{}",
                finite(&dense_out), dense_out.len(), finite(&sparse_out), sparse_out.len());
            for kv in 0..NKV {
                let t = (kv * n_out + nch + 1) * 6;
                let ai = ((kv * n_out + nch + 1) * 3) * 128;
                let am = tacc[ai..ai + 384].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                eprintln!("  dbg kv{kv}: tail m/l = {:?} accmax {am:.4}", &cst[t..t + 6]);
            }
            eprintln!("  dbg cnt[0..8] = {:?}", &cnt[..8.min(cnt.len())]);
        }
        let mut union_sel = 0usize;
        let mut ukeys: Vec<Vec<u32>> = vec![Vec::new(); NKV];
        for kv in 0..NKV {
            for c in 0..nch {
                let n = cnt[kv * nch + c] as usize;
                let b = (kv * nch + c) * SEL_CHUNK;
                union_sel += n;
                ukeys[kv].extend_from_slice(&selv[b..b + n]);
            }
            for i in 0..(s0 as usize).min(ctx) { ukeys[kv].push(i as u32); }
            for i in (r0 as usize)..ctx { ukeys[kv].push(i as u32); }
        }
        let mut err_num = 0.0f64;
        let mut err_den = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut mrg_d = 0.0f64;
        let mut mrg_s = 0.0f64;
        let mut ptail = 0.0f64;
        let mut maxp_d = 0.0f64;
        let mut maxp_s = 0.0f64;
        let mut top10_d = 0.0f64;
        let mut top10_s = 0.0f64;
        let mut kerr = 0.0f64;
        let mut kden = 0.0f64;
        let mut dref = vec![0.0f32; NH * HD];
        let mut derr = 0.0f64;
        let mut dden = 0.0f64;
        for kv in 0..NKV {
            for j in 0..3usize {
                let h = kv * 3 + j;
                let sp = &scores[h * smk..h * smk + ctx];
                let m = sp.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut wsum = 0.0f64;
                for k in 0..ctx { wsum += ((sp[k] as f64) - m).exp(); }
                wsum += (-m).exp();
                let mut dout = vec![0.0f64; HD];
                for k in 0..ctx {
                    let w = ((sp[k] as f64) - m).exp();
                    if w == 0.0 { continue; }
                    for d in 0..HD { dout[d] += w * vv[(kv * ctx + k) * HD + d] as f64; }
                }
                for d in 0..HD { dout[d] /= wsum; }
                let mut dc = 0.0f64; let mut dc2 = 0.0f64;
                for d in 0..HD {
                    dref[h * HD + d] = dout[d] as f32;
                    let kd = dense_out[h * HD + d] as f64;
                    dc += kd * dout[d];
                    dc2 += kd * kd;
                    derr += (kd - dout[d]).powi(2);
                    dden += kd * kd;
                }
                let _ = (dc, dc2);
                let mut top = [0.0f64; 10];
                for k in 0..ctx {
                    let w = ((sp[k] as f64) - m).exp();
                    if w > top[9] {
                        let mut i = 9usize;
                        while i > 0 && top[i - 1] < w { top[i] = top[i - 1]; i -= 1; }
                        top[i] = w;
                    }
                }
                mrg_d += (top[0] - top[1]) / wsum;
                maxp_d += top[0] / wsum;
                top10_d += top.iter().sum::<f64>() / wsum;

                let mut wsum_s = (-m).exp();
                let mut sout = vec![0.0f64; HD];
                let mut top_s = [0.0f64; 10];
                let mut seen = vec![false; ctx];
                for &k in &ukeys[kv] {
                    let k = k as usize;
                    if seen[k] { continue; }
                    seen[k] = true;
                    let w = ((sp[k] as f64) - m).exp();
                    wsum_s += w;
                    if w > top_s[9] {
                        let mut i = 9usize;
                        while i > 0 && top_s[i - 1] < w { top_s[i] = top_s[i - 1]; i -= 1; }
                        top_s[i] = w;
                    }
                    for d in 0..HD { sout[d] += w * vv[(kv * ctx + k) * HD + d] as f64; }
                }
                let tail_i = (kv * n_out + nch + 1) * 6 + j * 2;
                let tm = cst[tail_i] as f64;
                let tl = cst[tail_i + 1] as f64;
                let tw = tl * (tm - m).exp();
                let ti = ((kv * n_out + nch + 1) * 3 + j) * 128;
                let ta = &tacc[ti..ti + 128];
                wsum_s += tw;
                for d in 0..HD { sout[d] += ta[d] as f64 * (tm - m).exp(); }
                for d in 0..HD { sout[d] /= wsum_s; }
                ptail += tw / wsum_s;
                let t1 = if tw > top_s[0] { tw } else { top_s[0] };
                let t2 = if tw > top_s[0] { top_s[0] } else { top_s[1] };
                mrg_s += (t1 - t2) / wsum_s;
                maxp_s += t1 / wsum_s;
                top10_s += (top_s.iter().sum::<f64>() + tw) / wsum_s;
                let mut hk = 0.0f64; let mut hs = 0.0f64; let mut hd2 = 0.0f64;
                for d in 0..HD {
                    err_num += (sout[d] - dout[d]).powi(2);
                    err_den += dout[d].powi(2);
                    dot += sout[d] * dout[d];
                    na += sout[d] * sout[d];
                    nb += dout[d] * dout[d];
                    kerr += (sparse_out[h * HD + d] as f64 - sout[d]).powi(2);
                    kden += sout[d].powi(2);
                    hk += sparse_out[h * HD + d] as f64 * sout[d];
                    hs += sparse_out[h * HD + d] as f64 * sparse_out[h * HD + d] as f64;
                    hd2 += sout[d] * sout[d];
                }
                if std::env::var("SEL_DEBUG").is_ok() {
                    eprintln!("  dbg h{h} (kv{kv} j{j}) kernel-vs-cpu cos {:.4} wsum {:.4e} wsum_s {:.4e} tw {:.4e} top_s {:.3e} {:.3e} m {:.3}",
                        hk / (hs.sqrt() * hd2.sqrt()).max(1e-30), wsum, wsum_s, tw, top_s[0], top_s[1], m);
                    eprintln!("      cpu sout[0..4] {:?}", &sout[..4]);
                    eprintln!("      ker out[0..4]  {:?}", &sparse_out[h * HD..h * HD + 4]);
                    let mut bad: Vec<(usize, f64, f64)> = Vec::new();
                    for d in 0..HD {
                        let a = sparse_out[h * HD + d] as f64;
                        if (a - sout[d]).abs() > 1e-4 { bad.push((d, a, sout[d])); }
                    }
                    eprintln!("      dims off: {} first {:?}", bad.len(), &bad[..bad.len().min(8)]);
                    eprintln!("      sel/cnt for kv{kv}: cnt {:?}", &cnt[kv * nch..(kv * nch + nch).min(cnt.len())]);
                }
            }
        }
        let err = (err_num / err_den).sqrt();
        let cos = dot / (na.sqrt() * nb.sqrt());
        let mut kdot = 0.0f64;
        let mut kna = 0.0f64;
        let mut knb = 0.0f64;
        for i in 0..NH * HD {
            kdot += sparse_out[i] as f64 * dense_out[i] as f64;
            kna += (sparse_out[i] as f64).powi(2);
            knb += (dense_out[i] as f64).powi(2);
        }
        let kernel_cos = kdot / (kna.sqrt() * knb.sqrt());
        let union = union_sel as f64 / (NKV as f64 * (ctx - forced_n) as f64);
        let eff = (union_sel + NKV * forced_n) as f64 / (NKV * ctx) as f64;
        eprintln!("sel-audit: union {:.2}% of the pool, {:.2}% of all keys incl. {} forced",
            100.0 * union, 100.0 * eff, forced_n);
        eprintln!("sel-audit: out err {:.3}%  cos {cos:.6}  p_tail {:.4}", 100.0 * err, ptail / (NH as f64));
        eprintln!("sel-audit: margin dense {:.4} sparse {:.4} ratio {:.4}",
            mrg_d / NH as f64, mrg_s / NH as f64, mrg_s / mrg_d);
        eprintln!("sel-audit: maxp dense {:.4} sparse {:.4} | top10 dense {:.4} sparse {:.4}",
            maxp_d / NH as f64, maxp_s / NH as f64, top10_d / NH as f64, top10_s / NH as f64);
        let kern_err = (kerr / kden.max(1e-30)).sqrt();
        let mut ddot = 0.0f64; let mut dna = 0.0f64; let mut dnb = 0.0f64;
        for i in 0..NH * HD {
            ddot += dref[i] as f64 * dense_out[i] as f64;
            dna += (dref[i] as f64).powi(2);
            dnb += (dense_out[i] as f64).powi(2);
        }
        eprintln!("sel-audit: CPU dense reference vs dense kernel: err {:.3}%, cos {:.6}",
            100.0 * (derr / dden.max(1e-30)).sqrt(), ddot / (dna.sqrt() * dnb.sqrt()));
        eprintln!("sel-audit: kernel vs CPU reference err {:.3}%, kernel-vs-dense cos {kernel_cos:.6}",
            100.0 * kern_err);
        eprintln!("sel-audit: dense {dense_ms:.3} ms/visit (rec {dense_rec:.3}), sparse {sparse_ms:.3} ms/visit (rec {sparse_rec:.3})");
        eprintln!("sel-audit: x8 visits  dense {:.2} ms  sparse {:.2} ms", 8.0 * dense_ms, 8.0 * sparse_ms);
        eprintln!("sel-audit: total {:.1} s", t0.elapsed().as_secs_f64());
        Ok(())
    }

    fn bench_attn2(gpu: &Gpu, chain: &Chain, attn2: &Attn2, ctx: usize) -> Result<()> {
        let a = &chain.acts;
        let mut s: u64 = 0x1234_5678_9abc_def0;
        let mut rnd = |n: usize, mag: f32| -> Vec<f32> {
            (0..n).map(|_| {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                (((s >> 40) & 0xFFFF) as f32 / 32768.0 - 1.0) * mag
            }).collect()
        };
        let q = rnd(24 * 128, 0.05);
        let r = rnd(24 * 16, 0.05);
        let sink = rnd(24, 0.05);
        gpu.upload(&a.dqc, &f32_bytes(&q))?;
        gpu.upload(&a.drc, &f32_bytes(&r))?;
        gpu.upload(&a.dsink, &f32_bytes(&sink))?;
        let n_keys = ctx;
        let q0 = ctx - 1;
        let li = 5usize;
        let (ps, pv) = attn2.per_layer[li].as_ref().unwrap();
        let n_blocks = (n_keys + 255) / 256;
        let n_chunks = (n_keys + ATTN_CHUNK - 1) / ATTN_CHUNK;
        let n_chunks_f = (n_keys + FUSED_CHUNK - 1) / FUSED_CHUNK;
        let sp = ScorePush { n_keys: n_keys as u32, max_keys: attn2.max_keys as u32,
            n_heads: NH as u32, n_kv_heads: NKV as u32, hd: HD as u32, extent: EXTENT,
            scale: 1.0 / (HD as f32).sqrt(), tau: tau_of(q0, TAU_ALPHA) as f32,
            query_pos: q0 as u32, n_rep: 3, sink_keys: 0 };
        let sr = StatsRedPush { n_blocks: n_blocks as u32, n_heads: NH as u32 };
        let vs = VSumPush { n_keys: n_keys as u32, max_keys: attn2.max_keys as u32,
            n_kv_heads: NKV as u32, hd: HD as u32, chunk_keys: ATTN_CHUNK as u32, n_chunks: n_chunks as u32,
            sink_keys: 0 };
        let vr = VRedPush { n_chunks: n_chunks as u32, n_kv_heads: NKV as u32, hd: HD as u32 };
        let pf = attn2.fused_layer[li].as_ref().unwrap();
        let fp = FusedPush {
            n_keys: n_keys as u32, max_keys: attn2.max_keys as u32,
            n_kv_heads: NKV as u32, hd: HD as u32, extent: EXTENT,
            chunk_keys: FUSED_CHUNK as u32, n_chunks: n_chunks_f as u32,
            scale: 1.0 / (HD as f32).sqrt(), tau: tau_of(q0, TAU_ALPHA) as f32,
            query_pos: q0 as u32, mode: 0,
        };
        let fp_nov = FusedPush { mode: 1, ..fp };
        let fp_nodot = FusedPush { mode: 2, ..fp };
        let fr = FusedRedPush { n_chunks: n_chunks_f as u32, n_kv_heads: NKV as u32, hd: HD as u32 };
        let pones = gpu.pipe(VSUM_ONES_SPV, 4, 24)?;
        gpu.bind(&pones, &[&attn2.scores, &chain.layers[li].vcache, &attn2.stats, &attn2.vpart]);
        let mut best = [f64::INFINITY; 9];
        for _ in 0..5 {
            let g1 = ((n_keys + 255) / 256) as u32;
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, ps, bytemuck::bytes_of(&sp), (g1, NKV as u32, 1)))?;
            best[0] = best[0].min(ms);
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, &attn2.p_sred, bytemuck::bytes_of(&sr),
                (NH as u32, 1, 1)))?;
            best[1] = best[1].min(ms);
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, pv, bytemuck::bytes_of(&vs),
                (4u32, n_chunks as u32, 1)))?;
            best[2] = best[2].min(ms);
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, &attn2.p_vred, bytemuck::bytes_of(&vr),
                ((((NH * HD) + 255) / 256) as u32, 1, 1)))?;
            best[3] = best[3].min(ms);
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, pf, bytemuck::bytes_of(&fp),
                ((NKV / 4) as u32, n_chunks_f as u32, 1)))?;
            best[4] = best[4].min(ms);
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, &attn2.p_fred, bytemuck::bytes_of(&fr),
                ((((NH * HD) + 255) / 256) as u32, 1, 1)))?;
            best[5] = best[5].min(ms);
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, pf, bytemuck::bytes_of(&fp_nov),
                ((NKV / 4) as u32, n_chunks_f as u32, 1)))?;
            best[6] = best[6].min(ms);
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, pf, bytemuck::bytes_of(&fp_nodot),
                ((NKV / 4) as u32, n_chunks_f as u32, 1)))?;
            best[7] = best[7].min(ms);
            let (_, ms) = gpu.run_timed(|cmd| gpu.dispatch(cmd, &pones, bytemuck::bytes_of(&vs),
                (4u32, n_chunks as u32, 1)))?;
            best[8] = best[8].min(ms);
        }
        let pass_a = best[0];
        let pass_b = best[1] + best[2] + best[3];
        let fused = best[4] + best[5];
        // same input, both paths: the fused V output must match the score plane.
        gpu.run(|cmd| {
            gpu.dispatch(cmd, ps, bytemuck::bytes_of(&sp), (((n_keys + 255) / 256) as u32, NKV as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &attn2.p_sred, bytemuck::bytes_of(&sr), (NH as u32, 1, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, pv, bytemuck::bytes_of(&vs), (4u32, n_chunks as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &attn2.p_vred, bytemuck::bytes_of(&vr), ((((NH * HD) + 255) / 256) as u32, 1, 1));
        })?;
        let old = dl_f32(gpu, &a.dattn, NH * HD)?;
        gpu.run(|cmd| {
            gpu.dispatch(cmd, pf, bytemuck::bytes_of(&fp), ((NKV / 4) as u32, n_chunks_f as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &attn2.p_fred, bytemuck::bytes_of(&fr), ((((NH * HD) + 255) / 256) as u32, 1, 1));
        })?;
        let new = dl_f32(gpu, &a.dattn, NH * HD)?;
        let (mx, _, cs) = chain_diff(&new, &old);
        let nf = new.iter().filter(|x| !x.is_finite()).count();
        let mut worst = (0usize, 0.0f64);
        for (i, (n, o)) in new.iter().zip(old.iter()).enumerate() {
            let d = (*n as f64 - *o as f64).abs();
            if d > worst.1 { worst = (i, d); }
        }
        let nn: f64 = new.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        let on: f64 = old.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        eprintln!("  worst element {} fused {:.6} scoreplane {:.6} | |fused| {:.3} |old| {:.3}",
            worst.0, new[worst.0], old[worst.0], nn, on);
        eprintln!("bench-attn2 (n_keys {n_keys}, one visit, best of 5):");
        eprintln!("  pass A scores+stats    {:.2} ms", best[0]);
        eprintln!("  pass B stats reduce    {:.2} ms", best[1]);
        eprintln!("  pass B V sum           {:.2} ms", best[2]);
        eprintln!("  pass B V reduce        {:.2} ms", best[3]);
        eprintln!("  pass B total           {:.2} ms", pass_b);
        eprintln!("  one visit              {:.2} ms; 8 visits {:.1} ms", pass_a + pass_b, 8.0 * (pass_a + pass_b));
        eprintln!("  fused pass             {:.2} ms", best[4]);
        eprintln!("  fused dot-only         {:.2} ms", best[6]);
        eprintln!("  fused V-only           {:.2} ms", best[7]);
        eprintln!("  old V, no score read   {:.2} ms", best[8]);
        eprintln!("  fused reduce           {:.2} ms", best[5]);
        eprintln!("  fused one visit        {:.2} ms; 8 visits {:.1} ms", fused, 8.0 * fused);
        eprintln!("  fused vs score-plane dattn: max_abs {mx:.3e} cos {cs:.9} nonfinite {nf}");
        eprintln!("  score plane removed: {:.1} MB write + {:.1} MB read per visit, {:.0} MB/token",
            (NH * n_keys * 4) as f64 / 1e6, (NH * n_keys * 4) as f64 / 1e6,
            (16.0 * (NH * n_keys * 4) as f64) / 1e6);
        Ok(())
    }

    /// Ablation bench: one token through the full 48-visit graph, baseline then
    /// each phase skipped. The delta is the phase's GPU cost including the
    /// barriers inside it. Also reports dispatch/barrier/copy counts per visit.
    #[allow(clippy::too_many_arguments)]
    fn bench_visits(gpu: &Gpu, chain: &Chain, bank: &Bank, vps: &[VisitPipes],
        p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2, head: &HeadStatic,
        g: &Gguf, t_embd: &gguf::TensorInfo, tok_norm: &[f32], eps: f32,
        doc_ids: &[u32], ctx: usize) -> Result<()> {
        let configs: [(&str, u32); 19] = [
            ("baseline", 0), ("copies", A_COPIES), ("mix", A_MIX), ("ctrl", A_CTRL),
            ("ffnctrl", A_FFNCTRL), ("pass0", A_PASS0),
            ("norms", A_NORMS), ("pre", A_PRE), ("attn", A_ATTN), ("post", A_POST),
            ("ffnmix", A_FFNMIX), ("router", A_ROUTER), ("lookup", A_LOOKUP),
            ("gu", A_GU), ("situ", A_SITU), ("dn", A_DN), ("wsum", A_WSUM),
            ("ffnpost", A_FFNPOST), ("hist", A_HIST),
        ];
        let n = 8usize;
        let tok = doc_ids[ctx - 1];
        let mut tp = TokPipe::new(gpu, chain.head.as_ref().unwrap().n_unpadded as usize)?;
        for (name, bit) in configs {
            ABL.store(bit, std::sync::atomic::Ordering::Relaxed);
            let mut pos = ctx;
            let mut tidx = 0usize;
            let mut walls = Vec::new();
            let d0 = gpu::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed);
            let b0 = gpu::BARRIERS.load(std::sync::atomic::Ordering::Relaxed);
            let c0 = gpu::COPIES.load(std::sync::atomic::Ordering::Relaxed);
            for s in 0..(n + 2) {
                let xs = load_x_ids(g, t_embd, tok_norm, &[tok], eps)?;
                tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head, pos, tidx, 2, None, 0)?;
                tp.commit(gpu, &xs)?;
                let (_, _, _, _, wall) = tp.wait(gpu)?;
                if s >= 2 { walls.push(wall); }
                pos += 1; tidx += 1;
            }
            let mean = walls.iter().sum::<f64>() / walls.len().max(1) as f64;
            let d = gpu::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed) - d0;
            let b = gpu::BARRIERS.load(std::sync::atomic::Ordering::Relaxed) - b0;
            let c = gpu::COPIES.load(std::sync::atomic::Ordering::Relaxed) - c0;
            eprintln!("visit-bench {name:9} {mean:8.2} ms/token  ({:.2} ms/visit)  \
                dispatch {:.1}/tok {:.2}/visit  barrier {:.1}/tok {:.2}/visit  copy {:.1}/tok",
                mean / 48.0, d as f64 / (n + 2) as f64, d as f64 / (n + 2) as f64 / 48.0,
                b as f64 / (n + 2) as f64, b as f64 / (n + 2) as f64 / 48.0,
                c as f64 / (n + 2) as f64);
        }
        ABL.store(0, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    // ------------------------------------------------------- multi-lane decode
    //
    // Weight-amortized multi-request decode: N independent sequences decoded in
    // lockstep against ONE resident expert bank. Each lane owns its own Chain
    // (KV caches, conv history, activation planes), its own visit pipes, its own
    // attention scratch and its own head scratch. Nothing about the m=1 kernels
    // changes: a lane's dispatch sequence is exactly the single-sequence token,
    // so its arithmetic is bit-identical to a solo run by construction. The
    // interleaved arm only changes the *order between* lanes (visit v of lane 0,
    // then visit v of lane 1, ...), which is what lets one weight read serve all
    // lanes out of the 96 MB Infinity Cache.
    //
    // VRAM: lanes 1..N re-upload the dense + head weights (1.48 GB/lane) because
    // the weight buffers live inside Chain. That is the measured cost of not
    // aliasing them; the expert bank (5.1 GB) is shared.
    struct Lane<'a> {
        chain: Chain<'a>,
        attn2: Attn2,
        vps: Vec<VisitPipes>,
        p_fast: Vec<Option<Pipe>>,
        p_comb: Pipe,
        head: HeadStatic,
        x0h: Buf,
        idxh: Buf,
        cnth: Buf,
        logitsh: Buf,
    }

    #[allow(clippy::too_many_arguments)]
    fn build_lane<'a>(gpu: &Gpu, g: &'a Gguf, ckpt_dir: &Path, tag: &str, ctx: usize,
        max_keys: usize, eps: f32, cap_q: f32, cap_r: f32, prebuilt: Option<Chain<'a>>)
        -> Result<Lane<'a>> {
        let t = Instant::now();
        let chain = match prebuilt {
            Some(c) => c,
            None => Chain::new(gpu, g, 24, 1, max_keys, eps, cap_q, cap_r, true, true, false, true)?,
        };
        load_any(gpu, &chain, ckpt_dir, tag, ctx)?;
        let mut attn2 = Attn2::new(gpu, &chain, max_keys, false)?;
        attn2.win = Some(Box::new(Attn2::new(gpu, &chain, WINDOW_CAP, true)?));
        let dvs = build_dense(gpu, &chain)?;
        let scr = if ctrl_scratch_on() { Some(build_ctrl_scratch(gpu, 1)?) } else { None };
        let vps = build_visit_pipes(gpu, &chain, &dvs, scr.as_ref())?;
        let acts = &chain.acts;
        let fa_part = buf(gpu, (NH * ((max_keys + FCHUNK - 1) / FCHUNK) * 4 * 130 * 4) as u64)?;
        let p_comb = gpu.pipe(FAST_COMBINE_SPV, 3, 12)?;
        gpu.bind(&p_comb, &[&fa_part, &acts.dsink, &acts.dattn]);
        let mut p_fast: Vec<Option<Pipe>> = Vec::new();
        for l in &chain.layers {
            if l.is_swa { p_fast.push(None); }
            else {
                let p = gpu.pipe(FAST_SPV, 6, 52)?;
                gpu.bind(&p, &[&acts.dqc, &l.kcache, &l.vcache, &acts.drc, &l.rel_bias, &fa_part]);
                p_fast.push(Some(p));
            }
        }
        let h = chain.head.as_ref().unwrap();
        let head_states = buf(gpu, (5 * 2304 * 4) as u64)?;
        let head_mix = gpu.pipe(DEPTH_MIX_SPV, 3, 20)?;
        gpu.bind(&head_mix, &[&head_states, &h.resq, &h.outmix]);
        let head = HeadStatic { mix: head_mix, states: head_states, vis_prev: head_states };
        let usage = ash::vk::BufferUsageFlags::STORAGE_BUFFER
            | ash::vk::BufferUsageFlags::TRANSFER_SRC | ash::vk::BufferUsageFlags::TRANSFER_DST;
        let x0h = gpu.create_buffer(9216, usage, true)?;
        let idxh = gpu.create_buffer(4, usage, true)?;
        let cnth = gpu.create_buffer(16, usage, true)?;
        let logitsh = gpu.create_buffer((h.n_unpadded * 4) as u64, usage, true)?;
        eprintln!("  lane: chain+KV+head {:.1} s", t.elapsed().as_secs_f64());
        Ok(Lane { chain, attn2, vps, p_fast, p_comb, head, x0h, idxh, cnth, logitsh })
    }

    /// One pass over N lanes. `interleave` orders the visits lane-minor (v of
    /// lane 0, v of lane 1, ...) so the visit's weight pages are read once and
    /// hit for the other lanes; otherwise each lane's whole token runs in turn.
    fn record_token_lanes(gpu: &Gpu, cmd: vk::CommandBuffer, ls: &[Lane], bank: &Bank,
        q0s: &[usize], token_idx: usize, attn_mode: u8, interleave: bool) {
        gpu.cmd_fill(cmd, &bank.counters, 0, 16, 0);
        for l in ls.iter() {
            let a = &l.chain.acts;
            gpu.cmd_fill(cmd, &a.prev, 0, a.prev.size, 0);
            for b2 in &a.blocks { gpu.cmd_fill(cmd, b2, 0, b2.size, 0); }
            gpu.cmd_copy(cmd, &l.x0h, 0, &a.x0, 0, 9216);
        }
        gpu.barrier(cmd);
        let nvi = ls[0].chain.visits.len();
        if interleave {
            for vi in 0..nvi {
                for (i, l) in ls.iter().enumerate() {
                    let li = l.chain.visits[vi].phys;
                    let clock = 1 + (token_idx as u32 * 64) + vi as u32 + (i as u32) * 4096;
                    record_visit(gpu, cmd, &l.chain, &bank.layers[li], &l.vps[vi], vi,
                        q0s[i], clock, attn_mode, &l.p_fast, &l.p_comb, &l.attn2,
                        None, None, None, None, None, 0);
                }
            }
        } else {
            for (i, l) in ls.iter().enumerate() {
                for vi in 0..nvi {
                    let li = l.chain.visits[vi].phys;
                    let clock = 1 + (token_idx as u32 * 64) + vi as u32 + (i as u32) * 4096;
                    record_visit(gpu, cmd, &l.chain, &bank.layers[li], &l.vps[vi], vi,
                        q0s[i], clock, attn_mode, &l.p_fast, &l.p_comb, &l.attn2,
                        None, None, None, None, None, 0);
                }
            }
        }
        // Pass-0 shortconv restore, then the head, per lane.
        for l in ls.iter() {
            let chain = &l.chain;
            for li in 6..18usize {
                if !chain.pass0_on || li == 11 || li == 17 { continue; }
                if let Some(p) = &chain.pass0[li] {
                    let lay = &chain.layers[li];
                    for _ in 0..rn(R_PASS0) {
                        gpu.cmd_copy(cmd, &p.hk, 0, &lay.hist_k, 0, (3 * NKV_ROWS * 4) as u64);
                        gpu.cmd_copy(cmd, &p.hv, 0, &lay.hist_v, 0, (3 * NKV_ROWS * 4) as u64);
                        gpu.cmd_copy(cmd, &p.hp, 0, &lay.hist_post, 0, (3 * 2304 * 4) as u64);
                        gpu.cmd_copy(cmd, &p.hf, 0, &lay.hist_ffn, 0, (3 * 2304 * 4) as u64);
                    }
                }
            }
            gpu.barrier(cmd);
            let h = chain.head.as_ref().unwrap();
            let acts = &chain.acts;
            let hs = &l.head.states;
            for _ in 0..rn(R_HEAD) {
                for (i, src) in [&acts.x0, &acts.blocks[0], &acts.blocks[1], &acts.blocks[2], &acts.prev].iter().enumerate() {
                    gpu.cmd_copy(cmd, src, 0, hs, (i * 9216) as u64, 9216);
                }
                gpu.barrier(cmd);
                let eps = chain.layers[0].eps;
                gpu.dispatch(cmd, &l.head.mix,
                    bytemuck::bytes_of(&MixPush5 { n: 2304, n_states: 5, n_queries: 1, eps, scale: 1.0 / (2304.0f32).sqrt() }),
                    (1, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &h.p_norm, bytemuck::bytes_of(&RmsPush { n: 2304, eps, row0: 0 }), (1, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &h.p_head,
                    bytemuck::bytes_of(&HeadPush2 { n_rows: h.n_vocab, n_blocks: 9 }), ((h.n_vocab + 7) / 8, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &h.p_soft,
                    bytemuck::bytes_of(&SoftPush { n: h.n_unpadded, cap: h.softcap }), ((h.n_unpadded + 255) / 256, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &h.p_arg, bytemuck::bytes_of(&StorePush { n: h.n_unpadded }), (1, 1, 1));
                gpu.barrier(cmd);
                gpu.cmd_copy(cmd, &h.idx, 0, &l.idxh, 0, 4);
                gpu.cmd_copy(cmd, &h.capped, 0, &l.logitsh, 0, (h.n_unpadded * 4) as u64);
                gpu.cmd_copy(cmd, &bank.counters, 0, &l.cnth, 0, 16);
                gpu.barrier(cmd);
            }
        }
    }

    fn logits_hash(lg: &[f32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &x in lg { h ^= x.to_bits() as u64; h = h.wrapping_mul(0x100_0000_01b3); }
        h
    }

    /// `--lanes N`: N independent greedy sequences, one command buffer per
    /// lockstep pass. `--lane-check` hashes every lane's 200,058 logits per step
    /// so a solo transcript and a dual transcript can be compared bit for bit.
    #[allow(clippy::too_many_arguments)]
    fn lane_bench(gpu: &Gpu, g: &Gguf, chain0: Chain, bank: &Bank, ckpt_dir: &Path, tag: &str,
        ctx: usize, doc: &[u32], t_embd: &gguf::TensorInfo, tok_norm: &[f32], eps: f32,
        cap_q: f32, cap_r: f32, n_lanes: usize, steps: usize, interleave: bool, check: bool,
        starts: &[u32], attn_mode: u8) -> Result<()> {
        let max_keys = chain0.max_keys;
        let t_setup = Instant::now();
        let mut ls: Vec<Lane> = Vec::new();
        ls.push(build_lane(gpu, g, ckpt_dir, tag, ctx, max_keys, eps, cap_q, cap_r, Some(chain0))?);
        for _ in 1..n_lanes {
            ls.push(build_lane(gpu, g, ckpt_dir, tag, ctx, max_keys, eps, cap_q, cap_r, None)?);
        }
        {
            let (dl, hv) = gpu::mem_class();
            eprintln!("lanes: {n_lanes} built in {:.1} s; device-local {:.2} GB; host-visible {:.2} GB",
                t_setup.elapsed().as_secs_f64(), dl as f64 / 1e9, hv as f64 / 1e9);
        }
        let mut cur: Vec<u32> = (0..n_lanes).map(|i| starts[i % starts.len()]).collect();
        let q0s: Vec<usize> = (0..n_lanes).map(|_| ctx).collect();
        let mut walls: Vec<f64> = Vec::new();
        for step in 0..steps {
            for (i, l) in ls.iter().enumerate() {
                let xs = load_x_ids(g, t_embd, tok_norm, &[cur[i]], eps)?;
                map_write(gpu, &l.x0h, &f32_bytes(&xs))?;
            }
            let qs: Vec<usize> = q0s.iter().map(|q| q + step).collect();
            let (rec, ms) = gpu.run_timed(|cmd| {
                record_token_lanes(gpu, cmd, &ls, bank, &qs, step, attn_mode, interleave);
            })?;
            walls.push(ms);
            let _ = rec;
            let mut line = String::new();
            for (i, l) in ls.iter().enumerate() {
                let idx = u32::from_le_bytes(map_read(gpu, &l.idxh, 4)?.try_into().unwrap());
                cur[i] = idx;
                if check {
                    let lg = bytes_to_f32(&map_read(gpu, &l.logitsh, l.logitsh.size as usize)?);
                    line.push_str(&format!(" {}:{:016x}", idx, logits_hash(&lg)));
                } else {
                    line.push_str(&format!(" {idx}"));
                }
            }
            eprintln!("lane-step {step} {ms:8.2} ms{line}");
        }
        let mut s = walls.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = s[s.len() / 2];
        let mean = walls.iter().sum::<f64>() / walls.len() as f64;
        let d = gpu::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed);
        eprintln!("lane-bench lanes={n_lanes} interleave={interleave} steps={} p50 {p50:.2} ms mean {mean:.2} ms  agg {:.2} tok/s  per-lane {:.2} tok/s  {:.2} ms/token/lane  total dispatch {d}",
            walls.len(), n_lanes as f64 * 1e3 / p50, 1e3 / p50, p50 / n_lanes as f64);
        Ok(())
    }

    /// Head kernel A/B: same weights, same input row, two SPVs. Reports the
    /// bitwise difference of the 201,024 logits and hot/cold ms for each.
    fn bench_head2(gpu: &Gpu, chain: &Chain, n: u32) -> Result<()> {
        let h = chain.head.as_ref().unwrap();
        let hv = HeadPush2 { n_rows: h.n_vocab, n_blocks: 9 };
        let grid = ((h.n_vocab + 7) / 8, 1, 1);
        let p2 = gpu.pipe(HEAD2_SPV, 3, 8)?;
        gpu.bind(&p2, &[&h.head_w, &h.finaln, &h.logits]);
        let p3 = gpu.pipe(HEAD3_SPV, 3, 8)?;
        gpu.bind(&p3, &[&h.head_w, &h.finaln, &h.logits]);
        let bytes = (h.n_vocab as u64) * 9 * 136;
        let flush = gpu.create_buffer(128 << 20, vk::BufferUsageFlags::TRANSFER_DST, true)?;

        // same input for both: one deterministic finaln
        let x: Vec<f32> = (0..2304).map(|i| ((i as f32) * 0.001).sin()).collect();
        gpu.upload(&h.finaln, &f32_bytes(&x))?;

        let mut ref_v = Vec::new();
        for (label, p) in [("v1", &h.p_head), ("v2", &p2), ("v3", &p3)] {
            gpu.run(|cmd| {
                gpu.dispatch(cmd, p, bytemuck::bytes_of(&hv), grid);
            })?;
            let v = dl_f32(gpu, &h.logits, h.n_vocab as usize)?;
            if label == "v1" {
                ref_v = v;
            } else {
                let mut max_abs = 0.0f32;
                let mut diff = 0usize;
                for (a, b) in ref_v.iter().zip(v.iter()) {
                    if a.to_bits() != b.to_bits() { diff += 1; }
                    max_abs = max_abs.max((a - b).abs());
                }
                eprintln!("head2 exact: differing_rows {diff} / {} max_abs {max_abs:.3e}",
                    h.n_vocab);
            }
            // hot
            gpu.run(|cmd| {
                for _ in 0..n { gpu.dispatch(cmd, p, bytemuck::bytes_of(&hv), grid); }
            })?;
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..n { gpu.dispatch(cmd, p, bytemuck::bytes_of(&hv), grid); }
            })?;
            let hot = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            // cold
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..n {
                    unsafe { gpu.device.cmd_fill_buffer(cmd, flush.buffer, 0, flush.size, 0) };
                    gpu.dispatch(cmd, p, bytemuck::bytes_of(&hv), grid);
                }
            })?;
            let tot = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..n {
                    unsafe { gpu.device.cmd_fill_buffer(cmd, flush.buffer, 0, flush.size, 0) };
                }
            })?;
            let fill = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            eprintln!("head2 {label}: hot {hot:7.3} ms ({:.1} GB/s)  cold net {:.3} ms ({:.1} GB/s)",
                bytes as f64 / (hot * 1e6), tot - fill, bytes as f64 / ((tot - fill) * 1e6));
        }
        gpu.destroy_buffer(&flush);
        Ok(())
    }

    /// Head in isolation, hot and cold. "hot" repeats the dispatch so the tail of
    /// the 246 MB weight buffer stays in Infinity Cache; "cold" evicts with a
    /// 400 MB fill before every call, which is the state the head actually sees
    /// in the token after 1.5 GB of dense weights and 640 MB of KV.
    fn bench_head(gpu: &Gpu, chain: &Chain, n: u32) -> Result<()> {
        let h = chain.head.as_ref().unwrap();
        let eps = chain.layers[0].eps;
        let head_bytes = (h.n_vocab as u64) * 9 * 136;
        // Host-visible: the 9.39 GB graph has no device-local headroom left
        // (a 128 MiB device-local alloc fails). Writes still pass through L2 and
        // evict the 80 MB Infinity Cache, which is all this needs to do.
        let flush = gpu.create_buffer(128 << 20, vk::BufferUsageFlags::TRANSFER_DST, true)?;
        let mut one = |label: &str, cold: bool| -> Result<()> {
            // one warm-up
            gpu.run(|cmd| {
                gpu.dispatch(cmd, &h.p_head,
                    bytemuck::bytes_of(&HeadPush2 { n_rows: h.n_vocab, n_blocks: 9 }),
                    ((h.n_vocab + 7) / 8, 1, 1));
            })?;
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..n {
                    if cold {
                        unsafe { gpu.device.cmd_fill_buffer(cmd, flush.buffer, 0, flush.size, 0) };
                    }
                    gpu.dispatch(cmd, &h.p_head,
                        bytemuck::bytes_of(&HeadPush2 { n_rows: h.n_vocab, n_blocks: 9 }),
                        ((h.n_vocab + 7) / 8, 1, 1));
                }
            })?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let mut per = ms / n as f64;
            if cold {
                // subtract the measured fill cost so the number is the head alone
                let t2 = Instant::now();
                gpu.run(|cmd| {
                    for _ in 0..n {
                        unsafe { gpu.device.cmd_fill_buffer(cmd, flush.buffer, 0, flush.size, 0) };
                    }
                })?;
                let fill = t2.elapsed().as_secs_f64() * 1e3 / n as f64;
                eprintln!("head-check {label:6} total {per:7.3} ms fill {fill:7.3} ms -> net {:.3} ms  {:.1} GB/s",
                    per - fill, head_bytes as f64 / ((per - fill) * 1e6));
            } else {
                eprintln!("head-check {label:6} {per:7.3} ms  {:.1} GB/s",
                    head_bytes as f64 / (per * 1e6));
            }
            let _ = &mut per;
            Ok(())
        };
        one("hot", false)?;
        one("cold", true)?;
        // the tail of the head phase: mix, norm, softcap, argmax
        let t = Instant::now();
        gpu.run(|cmd| {
            for _ in 0..20 {
                gpu.dispatch(cmd, &h.p_mix,
                    bytemuck::bytes_of(&MixPush5 { n: 2304, n_states: 5, n_queries: 1, eps, scale: 1.0 / (2304.0f32).sqrt() }),
                    (1, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &h.p_norm, bytemuck::bytes_of(&RmsPush { n: 2304, eps, row0: 0 }), (1, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &h.p_soft,
                    bytemuck::bytes_of(&SoftPush { n: h.n_unpadded, cap: h.softcap }), ((h.n_unpadded + 255) / 256, 1, 1));
                gpu.barrier(cmd);
                gpu.dispatch(cmd, &h.p_arg, bytemuck::bytes_of(&StorePush { n: h.n_unpadded }), (1, 1, 1));
                gpu.barrier(cmd);
            }
        })?;
        eprintln!("head-check tail   mix+norm+soft+argmax {:.3} ms/token",
            t.elapsed().as_secs_f64() * 1e3 / 20.0);
        gpu.destroy_buffer(&flush);
        Ok(())
    }

    /// FFN bank A/B: the shipped expert GEMVs vs shared-staged variants, on the
    /// real slot buffers, hot and after a 128 MB L2 flush. Also measures the
    /// cold streaming ceiling over the same 8-expert byte range.
    fn bench_ffn(gpu: &Gpu, chain: &Chain, bank: &Bank, n: u32) -> Result<()> {
        let li = (6..18).find(|&i| bank.layers[i].gu_grid == 21 && bank.layers[i].dn_grid == 42)
            .unwrap_or(11);
        let lb = &bank.layers[li];
        eprintln!("ffn-bench layer {li} n_pin {} gu {:.3} MB/expert dn {:.3} MB/expert",
            lb.n_pin, (lb.gu_words4 as f64 * 16.0) / 1e6, (lb.dn_words4 as f64 * 16.0) / 1e6);
        let ids: Vec<u32> = (0..8).collect();
        gpu.upload(&lb.slots, bytemuck::cast_slice(&ids))?;
        let mut x: Vec<f32> = (0..2304).map(|i| ((i as f32) * 0.00037).sin() * 0.5).collect();
        for v in x.iter_mut() { *v += 1.0; }
        gpu.upload(&chain.acts.dfn, &f32_bytes(&x))?;
        let xa: Vec<f32> = (0..8 * 1152).map(|i| ((i as f32) * 0.00021).cos() * 0.5 + 1.0).collect();
        gpu.upload(&chain.acts.dact, &f32_bytes(&xa))?;

        let grid = lb._grid.ok_or_else(|| anyhow::anyhow!("layer {li} has no IQ grid table"))?;
        let signs = lb._signs.ok_or_else(|| anyhow::anyhow!("layer {li} has no IQ sign table"))?;

        let p_gu = gpu.pipe(IQ2XXS_SMEM_SPV, 6, 16)?;
        gpu.bind(&p_gu, &[&lb.gu, &grid, &signs, &chain.acts.dfn, &chain.acts.dgu, &lb.slots]);
        let p_gu4 = gpu.pipe(IQ2XXS_ILP4_SPV, 6, 16)?;
        gpu.bind(&p_gu4, &[&lb.gu, &grid, &signs, &chain.acts.dfn, &chain.acts.dgu, &lb.slots]);
        let p_dn = gpu.pipe(Q2_SMEM_SPV, 4, 16)?;
        gpu.bind(&p_dn, &[&lb.dn, &chain.acts.dact, &chain.acts.ddn, &lb.slots]);

        let gu_push = DynPush4 { n_rows: 2304, n_blocks: 9, rows_per_expert: 2304, x_stride: 0 };
        let dn_push = DynPush4 { n_rows: 2304, n_blocks: 18, rows_per_expert: 2304, x_stride: 1152 };
        let gu_grid = ((2304 + 55) / 56, 8, 1);
        let dn_grid = ((2304 + 55) / 56, 8, 1);
        let bytes_gu = 8 * lb.gu_words4 as u64 * 16;
        let bytes_dn = 8 * lb.dn_words4 as u64 * 16;

        // exactness: shipped vs smem, one dispatch each, same x/ids/slots
        gpu.run(|cmd| { gpu.dispatch(cmd, &lb.p_gu, bytemuck::bytes_of(&gu_push), (lb.gu_grid, 8, 1)); })?;
        let ref_gu = dl_f32(gpu, &chain.acts.dgu, 8 * 2304)?;
        gpu.run(|cmd| { gpu.dispatch(cmd, &p_gu, bytemuck::bytes_of(&gu_push), gu_grid); })?;
        let new_gu = dl_f32(gpu, &chain.acts.dgu, 8 * 2304)?;
        let mut max_gu = 0.0f32;
        for (a, b) in ref_gu.iter().zip(new_gu.iter()) { max_gu = max_gu.max((a - b).abs()); }
        gpu.run(|cmd| { gpu.dispatch(cmd, &p_gu4, bytemuck::bytes_of(&gu_push), gu_grid); })?;
        let new4_gu = dl_f32(gpu, &chain.acts.dgu, 8 * 2304)?;
        let mut max_gu4 = 0.0f32;
        for (a, b) in ref_gu.iter().zip(new4_gu.iter()) { max_gu4 = max_gu4.max((a - b).abs()); }
        gpu.run(|cmd| { gpu.dispatch(cmd, &lb.p_dn, bytemuck::bytes_of(&dn_push), (lb.dn_grid, 8, 1)); })?;
        let ref_dn = dl_f32(gpu, &chain.acts.ddn, 8 * 2304)?;
        gpu.run(|cmd| { gpu.dispatch(cmd, &p_dn, bytemuck::bytes_of(&dn_push), dn_grid); })?;
        let new_dn = dl_f32(gpu, &chain.acts.ddn, 8 * 2304)?;
        let mut max_dn = 0.0f32;
        for (a, b) in ref_dn.iter().zip(new_dn.iter()) { max_dn = max_dn.max((a - b).abs()); }
        eprintln!("ffn-bench exact: gu max_abs {max_gu:.3e}  gu-ilp4 max_abs {max_gu4:.3e}  dn max_abs {max_dn:.3e}");

        // NOTE: the host-visible 128 MB fill used by bench_head takes 18 ms here
        // and does not flush the device-side L2, so a fill-subtracted "cold"
        // number is not usable. Hot repeats + the in-token --bench-rpt slope are
        // the two honest rates in this log.
        // one warm-up each
        gpu.run(|cmd| {
            gpu.dispatch(cmd, &lb.p_gu, bytemuck::bytes_of(&gu_push), (lb.gu_grid, 8, 1));
            gpu.dispatch(cmd, &p_gu, bytemuck::bytes_of(&gu_push), gu_grid);
            gpu.dispatch(cmd, &p_gu4, bytemuck::bytes_of(&gu_push), gu_grid);
        })?;

        let bench = |label: &str, pipe: &Pipe, push: &DynPush4, g: (u32, u32, u32),
                     bytes: u64| -> Result<()> {
            let t = Instant::now();
            gpu.run(|cmd| {
                for _ in 0..n { gpu.dispatch(cmd, pipe, bytemuck::bytes_of(push), g); }
            })?;
            let hot = t.elapsed().as_secs_f64() * 1e3 / n as f64;
            eprintln!("ffn-bench {label:12} hot {hot:8.3} ms {:6.1} GB/s",
                bytes as f64 / (hot * 1e6));
            Ok(())
        };
        bench("gu-shipped", &lb.p_gu, &gu_push, (lb.gu_grid, 8, 1), bytes_gu)?;
        bench("gu-smem", &p_gu, &gu_push, gu_grid, bytes_gu)?;
        bench("gu-ilp4", &p_gu4, &gu_push, gu_grid, bytes_gu)?;
        bench("dn-shipped", &lb.p_dn, &dn_push, (lb.dn_grid, 8, 1), bytes_dn)?;
        bench("dn-smem", &p_dn, &dn_push, dn_grid, bytes_dn)?;

        // pure-stream ceiling over the same 8 expert gate/up slots
        let p_stream = gpu.pipe(STREAM_SPV, 2, 4)?;
        let n4 = (bytes_gu / 16) as u32;
        gpu.bind(&p_stream, &[&lb.gu, &chain.acts.ddn]);
        let gg = ((n4 + 255) / 256, 1, 1);
        let sp = bytemuck::bytes_of(&n4);
        let t = Instant::now();
        gpu.run(|cmd| {
            for _ in 0..n { gpu.dispatch(cmd, &p_stream, sp, gg); }
        })?;
        let hot = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        eprintln!("ffn-bench stream-{n4} hot {hot:8.3} ms {:6.1} GB/s",
            bytes_gu as f64 / (hot * 1e6));
        Ok(())
    }


    /// Cumulative ablation: remove phases in a fixed order and report the p50
    /// drop at each step. Unlike the independent table, the drops are additive
    /// by construction and sum to baseline - residual.
    #[allow(clippy::too_many_arguments)]
    fn bench_cum(gpu: &Gpu, chain: &Chain, bank: &Bank, vps: &[VisitPipes],
        p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2, head: &HeadStatic,
        g: &Gguf, t_embd: &gguf::TensorInfo, tok_norm: &[f32], eps: f32,
        doc_ids: &[u32], ctx: usize) -> Result<()> {
        let seq: [(&str, u32); 10] = [
            ("baseline", 0),
            ("-attn", A_ATTN),
            ("-pre", A_ATTN | A_PRE),
            ("-post", A_ATTN | A_PRE | A_POST),
            ("-ctrl", A_ATTN | A_PRE | A_POST | A_CTRL),
            ("-ffnctrl", A_ATTN | A_PRE | A_POST | A_CTRL | A_FFNCTRL),
            ("-moe", A_ATTN | A_PRE | A_POST | A_CTRL | A_FFNCTRL | A_GU | A_SITU | A_DN | A_WSUM | A_FFNPOST),
            ("-router", A_ATTN | A_PRE | A_POST | A_CTRL | A_FFNCTRL | A_GU | A_SITU | A_DN | A_WSUM | A_FFNPOST | A_ROUTER | A_LOOKUP | A_FFNMIX),
            ("-mixhist", A_ATTN | A_PRE | A_POST | A_CTRL | A_FFNCTRL | A_GU | A_SITU | A_DN | A_WSUM | A_FFNPOST | A_ROUTER | A_LOOKUP | A_FFNMIX | A_MIX | A_HIST),
            ("-copies", A_ATTN | A_PRE | A_POST | A_CTRL | A_FFNCTRL | A_GU | A_SITU | A_DN | A_WSUM | A_FFNPOST | A_ROUTER | A_LOOKUP | A_FFNMIX | A_MIX | A_HIST | A_COPIES),
        ];
        let n = 10usize;
        let tok = doc_ids[ctx - 1];
        let mut tp = TokPipe::new(gpu, chain.head.as_ref().unwrap().n_unpadded as usize)?;
        let mut prev = 0.0f64;
        for (name, bits) in seq {
            ABL.store(bits, std::sync::atomic::Ordering::Relaxed);
            let mut pos = ctx;
            let mut walls = Vec::new();
            for s in 0..(n + 2) {
                let xs = load_x_ids(g, t_embd, tok_norm, &[tok], eps)?;
                tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head, pos, s, 2, None, 0)?;
                tp.commit(gpu, &xs)?;
                let (_, _, _, _, wall) = tp.wait(gpu)?;
                if s >= 2 { walls.push(wall); }
                pos += 1;
            }
            walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let p50 = walls[walls.len() / 2];
            if prev > 0.0 {
                eprintln!("cum {name:10} p50 {p50:7.2} ms   drop {:6.2} ms", prev - p50);
            } else {
                eprintln!("cum {name:10} p50 {p50:7.2} ms");
            }
            prev = p50;
        }
        ABL.store(0, std::sync::atomic::Ordering::Relaxed);
        eprintln!("cum residual {prev:.2} ms (head, fills, x0, pass0, submit, empty visits)");
        Ok(())
    }


    /// In-graph phase slope: repeat one phase N times inside the recorded token
    /// and read the p50 slope. This is the method that resolved the router.
    #[allow(clippy::too_many_arguments)]
    fn bench_rpt(gpu: &Gpu, chain: &Chain, bank: &Bank, vps: &[VisitPipes],
        p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2, head: &HeadStatic,
        g: &Gguf, t_embd: &gguf::TensorInfo, tok_norm: &[f32], eps: f32,
        doc_ids: &[u32], ctx: usize) -> Result<()> {
        let phases: [(&str, u32, u32); 32] = [
            ("norms", R_NORMS, 64), ("q", R_Q, 48), ("k", R_K, 48), ("v", R_V, 48),
            ("rel", R_REL, 48), ("sink", R_SINK, 48), ("gate", R_GATE, 48),
            ("headqr", R_HEADQR, 48), ("conv", R_CONV, 48), ("append", R_APPEND, 48),
            ("o", R_O, 48), ("ffnpost", R_FFNPOST, 48), ("gu", R_GU, 48),
            ("situ", R_SITU, 48), ("dn", R_DN, 48), ("wsum", R_WSUM, 48),
            ("ctrl", R_CTRL, 24), ("attng", R_ATTNG, 8), ("attns", R_ATTNS, 40),
            ("lookup", R_LOOKUP, 48), ("mix", R_MIX, 48), ("ffnmix", R_FFNMIX, 48),
            ("hist", R_HIST, 48), ("router", R_ROUTER, 48), ("head", R_HEAD, 1),
            ("ffnctrl", R_FFNCTRL, 24), ("copy", R_COPY, 48), ("pass0", R_PASS0, 10),
            ("nopd", R_NOPD, 48), ("nopdb", R_NOPDB, 48),
            ("dynk", R_DYNK, 4), ("dynv", R_DYNV, 4),
        ];
        let tok = doc_ids[ctx - 1];
        let mut tp = TokPipe::new(gpu, chain.head.as_ref().unwrap().n_unpadded as usize)?;
        // Bench-only filter: INKLING_RPT_ONLY=q,gate,o runs just those phases, so a
        // 16K slope check fits a short gap between co-tenant jobs.
        let only = std::env::var("INKLING_RPT_ONLY").ok();
        let mut run = |bit: u32, n: u32, pos: usize| -> Result<f64> {
            RPT_BIT.store(bit, std::sync::atomic::Ordering::Relaxed);
            RPT.store(n, std::sync::atomic::Ordering::Relaxed);
            let mut walls = Vec::new();
            for s in 0..7usize {
                let xs = load_x_ids(g, t_embd, tok_norm, &[tok], eps)?;
                tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head, pos + s, s, 2, None, 0)?;
                tp.commit(gpu, &xs)?;
                let (_, _, _, _, wall) = tp.wait(gpu)?;
                if s >= 2 { walls.push(wall); }
            }
            walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
            Ok(walls[walls.len() / 2])
        };
        let base = run(u32::MAX, 1, ctx)?;
        eprintln!("rpt baseline {base:7.2} ms/token");
        let mut tot = 0.0f64;
        for (name, bit, occ) in phases {
            if let Some(o) = &only {
                if !o.split(',').any(|s| s == name) { continue; }
            }
            let m1 = run(bit, 1, ctx)?;
            let m5 = run(bit, 5, ctx)?;
            let slope = m5 - m1;
            let us = slope * 1000.0 / (4.0 * occ as f64);
            tot += slope;
            eprintln!("rpt {name:8} occ {occ:3} n1 {m1:7.2} n5 {m5:7.2} slope {slope:7.2} ms/tok  {us:7.2} us/occ");
        }
        RPT_BIT.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        RPT.store(1, std::sync::atomic::Ordering::Relaxed);
        eprintln!("rpt sum of slopes {tot:.2} ms (raw 5x delta; /4 = {:.2} ms/token)", tot / 4.0);
        eprintln!("rpt this sum is HOT-repeat marginal: each phase is read 5x back-to-back, \
            so dense/expert phases are L2-resident on repeats 2..5");
        Ok(())
    }

    /// Per-visit split: one command buffer per visit, submitted and waited one at
    /// a time, swept over the phase ablations. The empty-buffer control bounds
    /// the submit round trip; class totals are the phase table over 48 visits.
    #[allow(clippy::too_many_arguments)]
    fn bench_vseg(gpu: &Gpu, chain: &Chain, bank: &Bank, vps: &[VisitPipes],
        p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2,
        doc_ids: &[u32], ctx: usize) -> Result<()> {
        let n = chain.visits.len();
        let pool = unsafe {
            gpu.device.create_command_pool(
                &ash::vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.qfam)
                    .flags(ash::vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)?
        };
        let cbs = unsafe {
            gpu.device.allocate_command_buffers(
                &ash::vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(ash::vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(n as u32 + 1))?
        };
        let q0 = ctx;
        let _ = doc_ids;
        let configs: [(&str, u32); 14] = [
            ("baseline", 0), ("attn", A_ATTN), ("pre", A_PRE), ("ctrl", A_CTRL),
            ("router", A_ROUTER), ("post", A_POST), ("mix", A_MIX), ("copies", A_COPIES),
            ("gu", A_GU), ("situ", A_SITU), ("dn", A_DN), ("wsum", A_WSUM),
            ("ffnpost", A_FFNPOST), ("hist", A_HIST),
        ];
        let reps = 3usize;
        eprintln!("vseg-sweep: {n} visits x {reps} reps, empty submit control included");
        for (name, bit) in configs {
            ABL.store(bit, std::sync::atomic::Ordering::Relaxed);
            for (vi, cb) in cbs.iter().take(n).enumerate() {
                unsafe {
                    gpu.device.begin_command_buffer(*cb, &ash::vk::CommandBufferBeginInfo::default()
                        .flags(ash::vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                }
                let li = chain.visits[vi].phys;
                record_visit(gpu, *cb, chain, &bank.layers[li], &vps[vi], vi, q0, 0, 2,
                    p_fast, p_comb, attn2, None, None, None, None, None, 0);
                unsafe { gpu.device.end_command_buffer(*cb)?; }
            }
            let empty = cbs[n];
            unsafe {
                gpu.device.begin_command_buffer(empty, &ash::vk::CommandBufferBeginInfo::default()
                    .flags(ash::vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
                gpu.barrier(empty);
                gpu.device.end_command_buffer(empty)?;
            }
            let mut sums = vec![0.0f64; n + 1];
            for _ in 0..reps {
                for vi in 0..=n {
                    let t = Instant::now();
                    unsafe {
                        let submit = ash::vk::SubmitInfo::default()
                            .command_buffers(std::slice::from_ref(&cbs[vi]));
                        gpu.device.queue_submit(gpu.queue, &[submit], ash::vk::Fence::null())?;
                        gpu.device.queue_wait_idle(gpu.queue)?;
                    }
                    sums[vi] += t.elapsed().as_secs_f64() * 1e3;
                }
            }
            let mut by_class = [0.0f64; 3];
            let mut cnt_class = [0usize; 3];
            let mut tot = 0.0;
            for vi in 0..n {
                let v = &chain.visits[vi];
                let l = &chain.layers[v.phys];
                let ms = sums[vi] / reps as f64;
                let cls = if !l.is_swa { 0 } else if v.pass > 0 { 2 } else { 1 };
                by_class[cls] += ms;
                cnt_class[cls] += 1;
                tot += ms;
                if name == "baseline" {
                    eprintln!("vseg {vi:2} L{:2} pass{} {:<6} {ms:8.3} ms", v.phys, v.pass,
                        if l.is_swa { "swa" } else { "global" });
                }
            }
            eprintln!("vseg-sweep {name:9} global {:6.2} ({:5.2}/v) swa0 {:6.2} ({:5.2}/v) swaP {:6.2} ({:5.2}/v) sum {:6.2} ms  empty {:.3}",
                by_class[0], by_class[0] / cnt_class[0].max(1) as f64,
                by_class[1], by_class[1] / cnt_class[1].max(1) as f64,
                by_class[2], by_class[2] / cnt_class[2].max(1) as f64,
                tot, sums[n] / reps as f64);
        }
        ABL.store(0, std::sync::atomic::Ordering::Relaxed);
        unsafe { gpu.device.destroy_command_pool(pool, None); }
        Ok(())
    }

    /// Standalone dispatch bench on the real layer-0 buffers: 100 back-to-back
    /// reps in one command buffer so the submit round trip is amortised. The
    /// "artifact" row (barrier only) is the per-call floor.
    fn bench_mats(gpu: &Gpu, chain: &Chain, bank: &Bank, q0: usize) -> Result<()> {
        let l = &chain.layers[0];
        let eps = l.eps;
        let acts = &chain.acts;
        let lb = &bank.layers[0];
        let max_keys = (l.kcache.size / (NKV as u64 * 80)) as usize;
        let n = 100u32;
        let run = |name: &str, f: &dyn Fn(vk::CommandBuffer)| -> Result<()> {
            let (rec, ms) = gpu.run_timed(|cmd| {
                for _ in 0..n {
                    f(cmd);
                    gpu.barrier(cmd);
                }
            })?;
            eprintln!("mat-bench {name:22} {:9.2} us/call  (rec {rec:.3} ms)", ms * 1e3 / n as f64);
            Ok(())
        };
        let rp = RmsPush { n: 2304, eps, row0: 0 };
        run("artifact_barrier", &|_| {})?;
        run("rmsnorm2304", &|cmd| {
            gpu.dispatch(cmd, &l.p_norm_q, bytemuck::bytes_of(&rp), (1, 1, 1));
        })?;
        run("ffnnorm2304", &|cmd| {
            gpu.dispatch(cmd, l.p_ffnnorm.as_ref().unwrap(), bytemuck::bytes_of(&rp), (1, 1, 1));
        })?;
        run("router_gemm128x2304", &|cmd| {
            l.router.as_ref().unwrap().dispatch(gpu, cmd, 1);
        })?;
        run("route_top8", &|cmd| {
            gpu.dispatch(cmd, &lb.p_route,
                bytemuck::bytes_of(&RoutePush { n_expert: 128, n_used: 8, w_scale: 8.0 }), (1, 1, 1));
        })?;
        run("slot", &|cmd| {
            gpu.dispatch(cmd, &lb.p_slot,
                bytemuck::bytes_of(&SlotPush { n_used: 8, n_slots: lb.n_slots,
                    n_pin: lb.n_pin, clock: 1, expert_words: lb.gu_words4 * 4 + lb.dn_words4 * 4 }),
                (1, 1, 1));
        })?;
        run("gather_gu", &|cmd| {
            gpu.dispatch(cmd, &lb.p_gather_gu, bytemuck::bytes_of(&lb.gu_words4),
                ((lb.gu_words4 + 255) / 256, 8, 1));
        })?;
        run("gather_dn", &|cmd| {
            gpu.dispatch(cmd, &lb.p_gather_dn, bytemuck::bytes_of(&lb.dn_words4),
                ((lb.dn_words4 + 255) / 256, 8, 1));
        })?;
        run("gu_gemv", &|cmd| {
            gpu.dispatch(cmd, &lb.p_gu,
                bytemuck::bytes_of(&DynPush4 { n_rows: 2304, n_blocks: 9, rows_per_expert: 2304, x_stride: 0 }),
                (lb.gu_grid, 8, 1));
        })?;
        run("situ", &|cmd| {
            gpu.dispatch(cmd, &lb.p_situ,
                bytemuck::bytes_of(&SituPush5 { n_ff: 1152, n_total: 8 * 1152, n_experts: 8, beta: 4.0, lb: 25.0 }),
                ((8 * 1152 + 63) / 64, 1, 1));
        })?;
        run("dn_gemv", &|cmd| {
            gpu.dispatch(cmd, &lb.p_dn,
                bytemuck::bytes_of(&DynPush4 { n_rows: 2304, n_blocks: 18, rows_per_expert: 2304, x_stride: 1152 }),
                (lb.dn_grid, 8, 1));
        })?;
        run("wsum", &|cmd| {
            gpu.dispatch(cmd, &lb.p_wsum,
                bytemuck::bytes_of(&SumPush { n_experts: 8, n_embd: 2304 }), ((2304 + 255) / 256, 1, 1));
        })?;
        run("ffnconv", &|cmd| {
            gpu.dispatch(cmd, l.p_ffnconv.as_ref().unwrap(),
                bytemuck::bytes_of(&ConvPush { n_ch: 2304, n_heads: 0, n_tokens: 1,
                    inv_scale: 1.0 / 5.0f32.sqrt(), has_dyn: 0 }), conv_grid(2304));
        })?;
        run("ffnadd", &|cmd| {
            gpu.dispatch(cmd, l.p_ffnadd.as_ref().unwrap(),
                bytemuck::bytes_of(&StorePush { n: 2304 }), grid64(2304));
        })?;
        run("q_gemv", &|cmd| l.q.dispatch(gpu, cmd, 1))?;
        run("k_gemv", &|cmd| l.k.dispatch(gpu, cmd, 1))?;
        run("v_gemv", &|cmd| l.v.dispatch(gpu, cmd, 1))?;
        run("rel_bias", &|cmd| l.rel.dispatch(gpu, cmd, 1))?;
        run("sink", &|cmd| l.sink.dispatch(gpu, cmd, 1))?;
        run("gate", &|cmd| l.gate.dispatch(gpu, cmd, 1))?;
        run("head_q", &|cmd| {
            let qp = HeadRotPush { n_heads: NH as u32, hd: HD as u32, cap: l.cap_q, eps, mode: 0, rot: wht_on() as u32 };
            gpu.dispatch(cmd, &l.p_head_q, bytemuck::bytes_of(&qp), (1, NH as u32, 1));
        })?;
        run("conv_k", &|cmd| {
            let cp = ConvPush { n_ch: NKV_ROWS as u32, n_heads: NKV as u32, n_tokens: 1,
                inv_scale: 1.0 / 5.0f32.sqrt(), has_dyn: 0 };
            gpu.dispatch(cmd, &l.p_conv_k, bytemuck::bytes_of(&cp), conv_grid(NKV_ROWS));
        })?;
        run("append_k_ring", &|cmd| {
            let ap = AppendPush { n_heads: NKV as u32, max_keys: max_keys as u32,
                key0: q0 as u32, n_tokens: 1, tok0: 0, ring: 1 };
            gpu.dispatch(cmd, &l.p_append_k,
                bytemuck::bytes_of(&ap), grid64(NKV * 4));
        })?;
        if let Some(pc) = l.p_wcopy.as_ref() {
            run("wcopy_ring", &|cmd| {
                let z = ((WINDOW_CAP * 20) as u32 + 255) / 256;
                let wp = WCopyPush { n_q: 1, n_kv_heads: NKV as u32,
                    window_cap: WINDOW_CAP as u32, max_keys: max_keys as u32,
                    q0: q0 as u32, ring: 1, b0: 0 };
                gpu.dispatch(cmd, pc, bytemuck::bytes_of(&wp), (1, NKV as u32, z));
            })?;
        }
        run("attn_swa", &|cmd| l.record_attn(gpu, cmd, acts, 1, q0, q0 + 1, 0, 1, true))?;
        let h = chain.head.as_ref().unwrap();
        run("head_gemv_200k", &|cmd| {
            gpu.dispatch(cmd, &h.p_head,
                bytemuck::bytes_of(&HeadPush2 { n_rows: h.n_vocab, n_blocks: 9 }),
                ((h.n_vocab + 7) / 8, 1, 1));
        })?;

        // Dense-kernel A/B on the real operands. serve binds the 64-thread,
        // one-WG-per-row kernels; graph48 measured the 8-row warp Q8_0 and the
        // 28-row K-type variants 1.3-1.8x faster. Time both, then compare outputs.
        // The 28-row kernels need 28*n_blocks <= 256 threads, so k=3072 (o) must
        // use the 21-row variant.
        let vv: Vec<f32> = (0..3072).map(|i| ((i as f32) * 0.001).sin() + 0.5).collect();
        for b in [&acts.dnorm, &acts.dnk, &acts.dnv, &acts.dgated] {
            gpu.upload(b, &f32_bytes(&vv[..(b.size / 4) as usize]))?;
        }
        let mk = |spv: &[u8], w: &Buf, x: &Buf, y: &Buf| -> Result<Pipe> {
            let p = gpu.pipe(spv, 3, 8)?;
            gpu.bind(&p, &[w, x, y]);
            Ok(p)
        };
        let bench2 = |name: &str, p: &Pipe, n_rows: u32, n_blocks: u32, grid: u32| -> Result<f64> {
            let push = GemvPushQC { n_rows, n_blocks };
            let (_, ms) = gpu.run_timed(|cmd| {
                for _ in 0..n {
                    gpu.dispatch(cmd, p, bytemuck::bytes_of(&push), (grid, 1, 1));
                    gpu.barrier(cmd);
                }
            })?;
            let us = ms * 1e3 / n as f64;
            eprintln!("mat-bench {name:22} {us:9.2} us/call  grid {grid}");
            Ok(us)
        };
        let chk_pair = |name: &str, pa: &Pipe, pb: &Pipe, push: &GemvPushQC,
                        ya: &Buf, yb: &Buf, ga: u32, gb: u32, cnt: usize| -> Result<()> {
            gpu.run(|cmd| gpu.dispatch(cmd, pa, bytemuck::bytes_of(push), (ga, 1, 1)))?;
            let va = dl_f32(gpu, ya, cnt)?;
            gpu.run(|cmd| gpu.dispatch(cmd, pb, bytemuck::bytes_of(push), (gb, 1, 1)))?;
            let vb = dl_f32(gpu, yb, cnt)?;
            let (mut md, mut dot, mut na, mut nb) = (0f64, 0f64, 0f64, 0f64);
            for (x, z) in va.iter().zip(vb.iter()) {
                md = md.max((x - z).abs() as f64);
                dot += (x * z) as f64; na += (x * x) as f64; nb += (z * z) as f64;
            }
            eprintln!("check-kernel {name:14} max_abs {md:.3e} cos {:.9}", dot / (na.sqrt() * nb.sqrt()).max(1e-30));
            Ok(())
        };
        for (li, names) in [(0usize, "L0"), (20usize, "L20")] {
            let l = &chain.layers[li];
            for (name, w, x, y, rows, k) in [
                ("q", &l.q._w, &acts.dnorm, &acts.dq, l.q.n_rows, l.q.k),
                ("k", &l.k._w, &acts.dnk, &acts.dk, l.k.n_rows, l.k.k),
                ("v", &l.v._w, &acts.dnv, &acts.dv, l.v.n_rows, l.v.k),
                ("rel", &l.rel._w, &acts.dnorm, &acts.dr, l.rel.n_rows, l.rel.k),
                ("gate", &l.gate._w, &acts.dnorm, &acts.dgate, l.gate.n_rows, l.gate.k),
                ("o", &l.o._w, &acts.dgated, &acts.do_, l.o.n_rows, l.o.k),
            ] {
                let row = w.size / rows as u64;
                let (old_spv, fast_spv, nblk, fast_rpw) = if row == (k as u64 / 32) * 36 {
                    (Q8_GEMV_SPV, Q8_WARPS_SPV, k / 32, 8)
                } else if row == (k as u64 / 256) * 212 {
                    if k == 3072 { (Q6K_GEMV_SPV, Q6K_FAST21_SPV, k / 256, 21) }
                    else { (Q6K_GEMV_SPV, Q6K_FAST_SPV, k / 256, 28) }
                } else if row == (k as u64 / 256) * 176 {
                    if k == 3072 { (Q5K_GEMV_SPV, Q5K_FAST21_SPV, k / 256, 21) }
                    else { (Q5K_GEMV_SPV, Q5K_FAST_SPV, k / 256, 28) }
                } else if row == (k as u64 / 256) * 144 {
                    if k == 3072 { (Q4K_GEMV_SPV, Q4K_FAST21_SPV, k / 256, 21) }
                    else { (Q4K_GEMV_SPV, Q4K_FAST_SPV, k / 256, 28) }
                } else { continue };
                let push = GemvPushQC { n_rows: rows, n_blocks: nblk };
                let grid_old = rows;
                let grid_new = (rows + fast_rpw - 1) / fast_rpw;
                let po = mk(old_spv, w, x, y)?;
                let pn = mk(fast_spv, w, x, y)?;
                let a = bench2(&format!("{names}_{name}_old"), &po, rows, nblk, grid_old)?;
                let b = bench2(&format!("{names}_{name}_fast"), &pn, rows, nblk, grid_new)?;
                eprintln!("mat-delta {names}_{name:5} old {a:7.2} new {b:7.2} us  {:.2}x", a / b.max(1e-9));
                chk_pair(&format!("{names}_{name}"), &po, &pn, &push, y, y, grid_old, grid_new, rows as usize)?;
            }
        }
        Ok(())
    }

    /// Old prefill-GEMM path vs the new warp GEMV on identical buffers.
    fn check_dense(gpu: &Gpu, chain: &Chain, dvs: &[DenseV]) -> Result<()> {
        let acts = &chain.acts;
        let v: Vec<f32> = (0..2304).map(|i| ((i as f32) * 0.001).sin() + 0.5).collect();
        for b in [&acts.dnorm, &acts.dnq, &acts.dnk, &acts.dnv, &acts.dfn, &acts.dgated] {
            gpu.upload(b, &f32_bytes(&v))?;
        }
        for li in [0usize, 5, 20, 23] {
            let l = &chain.layers[li];
            let dv = &dvs[li];
            let chk = |name: &str, d: &DMat, old: &MatGpu, y: &Buf, n: usize, f32m: bool| -> Result<()> {
                gpu.run(|cmd| old.dispatch(gpu, cmd, 1))?;
                let a = dl_f32(gpu, y, n)?;
                let _ = f32m;
                gpu.run(|cmd| dmat(gpu, cmd, d))?;
                let b = dl_f32(gpu, y, n)?;
                let (mut md, mut dot, mut na, mut nb) = (0f64, 0f64, 0f64, 0f64);
                for (x, z) in a.iter().zip(b.iter()) {
                    let d = (x - z) as f64;
                    md = md.max(d.abs());
                    dot += (x * z) as f64;
                    na += (x * x) as f64;
                    nb += (z * z) as f64;
                }
                eprintln!("check-gemv L{li} {name:6} max_abs {md:.3e} cos {:.9}",
                    dot / (na.sqrt() * nb.sqrt()).max(1e-30));
                Ok(())
            };
            chk("q", &dv.q, &l.q, &acts.dq, l.q.n_rows as usize, false)?;
            chk("k", &dv.k, &l.k, &acts.dk, l.k.n_rows as usize, false)?;
            chk("v", &dv.v, &l.v, &acts.dv, l.v.n_rows as usize, false)?;
            chk("rel", &dv.rel, &l.rel, &acts.dr, l.rel.n_rows as usize, false)?;
            chk("sink", &dv.sink, &l.sink, &acts.dsink, l.sink.n_rows as usize, false)?;
            chk("gate", &dv.gate, &l.gate, &acts.dgate, l.gate.n_rows as usize, false)?;
            chk("o", &dv.o, &l.o, &acts.do_, l.o.n_rows as usize, false)?;
            chk("router", &dv.router, l.router.as_ref().unwrap(), &acts.dlogits, 128, true)?;
            if let (Some(d), Some(o)) = (&dv.dynk, &l.dynk) {
                chk("dynk", d, o, &acts.ddynk, o.n_rows as usize, false)?;
            }
            if let (Some(d), Some(o)) = (&dv.dynv, &l.dynv) {
                chk("dynv", d, o, &acts.ddynv, o.n_rows as usize, false)?;
            }
        }
        Ok(())
    }

    /// Old attn_window kernel vs the two-pass window path on the same copy.
    fn check_swa(gpu: &Gpu, chain: &Chain, attn2: &Attn2, q0: usize) -> Result<()> {
        let acts = &chain.acts;
        let li = chain.layers.iter().position(|l| l.is_swa)
            .ok_or_else(|| anyhow::anyhow!("no swa layer"))?;
        let l = &chain.layers[li];
        let v: Vec<f32> = (0..NH * HD).map(|i| ((i as f32) * 0.0007).sin()).collect();
        gpu.upload(&acts.dqc, &f32_bytes(&v))?;
        let r: Vec<f32> = (0..NH * 16).map(|i| ((i as f32) * 0.01).cos()).collect();
        gpu.upload(&acts.drc, &f32_bytes(&r))?;
        let max_keys = (l.kcache.size / (NKV as u64 * 80)) as usize;
        let wp = WCopyPush { n_q: 1, n_kv_heads: NKV as u32, window_cap: WINDOW_CAP as u32,
            max_keys: max_keys as u32, q0: q0 as u32, ring: 1, b0: 0 };
        let z = ((WINDOW_CAP * 20) as u32 + 255) / 256;
        gpu.run(|cmd| {
            gpu.dispatch(cmd, l.p_wcopy.as_ref().unwrap(), bytemuck::bytes_of(&wp),
                (1, NKV as u32, z));
            gpu.barrier(cmd);
        })?;
        gpu.run(|cmd| l.record_attn(gpu, cmd, acts, 1, q0, q0 + 1, 0, 1, true))?;
        let a = dl_f32(gpu, &acts.dattn, NH * HD)?;
        let w = attn2.win.as_ref().ok_or_else(|| anyhow::anyhow!("no swa attn2"))?;
        gpu.run(|cmd| w.dispatch(gpu, cmd, li, q0, q0 + 1))?;
        let b = dl_f32(gpu, &acts.dattn, NH * HD)?;
        let (mut md, mut dot, mut na, mut nb) = (0f64, 0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b.iter()) {
            let d = (x - y) as f64;
            md = md.max(d.abs());
            dot += (x * y) as f64;
            na += (x * x) as f64;
            nb += (y * y) as f64;
        }
        eprintln!("check-swa L{li} max_abs {md:.3e} cos {:.9}",
            dot / (na.sqrt() * nb.sqrt()).max(1e-30));
        Ok(())
    }

    /// Real 500K score distribution: run one token, then dump pass-A scores and
    /// report the per-head softmax mass held by the top key blocks.
    #[allow(clippy::too_many_arguments)]
    fn dump_scores(gpu: &Gpu, chain: &Chain, bank: &Bank, vps: &[VisitPipes],
        p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2, head: &HeadStatic,
        g: &Gguf, t_embd: &gguf::TensorInfo, tok_norm: &[f32], eps: f32,
        doc_ids: &[u32], ctx: usize) -> Result<()> {
        let mut tp = TokPipe::new(gpu, chain.head.as_ref().unwrap().n_unpadded as usize)?;
        let xs = load_x_ids(g, t_embd, tok_norm, &[doc_ids[ctx - 1]], eps)?;
        tp.prepare(gpu, chain, bank, vps, p_fast, p_comb, attn2, None, None, head, ctx, 0, 2, None, 0)?;
        tp.commit(gpu, &xs)?;
        tp.wait(gpu)?;
        let li = 5usize;
        let nk = ctx + 1;
        let (ps, _) = attn2.per_layer[li].as_ref().unwrap();
        let sp = ScorePush { n_keys: nk as u32, max_keys: attn2.max_keys as u32,
            n_heads: NH as u32, n_kv_heads: NKV as u32, hd: HD as u32, extent: EXTENT,
            scale: 1.0 / (HD as f32).sqrt(), tau: tau_of(ctx, TAU_ALPHA) as f32,
            query_pos: ctx as u32, n_rep: 3, sink_keys: 0 };
        gpu.run(|cmd| {
            gpu.dispatch(cmd, ps, bytemuck::bytes_of(&sp), (((nk + 255) / 256) as u32, NKV as u32, 1));
            gpu.barrier(cmd);
            gpu.dispatch(cmd, &attn2.p_sred,
                bytemuck::bytes_of(&StatsRedPush { n_blocks: ((nk + 255) / 256) as u32, n_heads: NH as u32 }),
                (NH as u32, 1, 1));
        })?;
        let sink = dl_f32(gpu, &chain.acts.dsink, 24)?;
        let gstat = dl_f32(gpu, &attn2.stats, NH * 2)?;
        let gstat = if gstat.len() >= NH * 2 { gstat } else { vec![0.0; NH * 2] };
        let bk = 2048usize;
        let nb = (nk + bk - 1) / bk;
        let mut all_keys = Vec::new();
        for h in 0..24usize {
            let bytes = gpu.download_range(&attn2.scores, (h * attn2.max_keys * 4) as u64,
                (nk * 4) as u64)?;
            let sc = bytes_to_f32(&bytes);
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut blocks = vec![0f64; nb];
            let mut n1e6 = 0usize;
            let mut k1e6 = 0usize;
            let mut tot = 0f64;
            for (i, &v) in sc.iter().enumerate() {
                let w = ((v - mx) as f64).exp();
                blocks[i / bk] += w;
                tot += w;
                if w > 1e-6 { n1e6 += 1; }
                if w > 1e-9 { k1e6 += 1; }
            }
            let den = tot + ((sink[h] - mx) as f64).exp();
            blocks.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let mut cum = 0f64;
            let mut n7 = 0usize;
            let mut f8 = 0f64;
            let mut f32b = 0f64;
            for (i, &b) in blocks.iter().enumerate() {
                cum += b / den;
                if i == 7 { f8 = cum; }
                if i == 31 { f32b = cum; }
                if cum < 1.0 - 1e-7 { n7 = i + 1; }
            }
            eprintln!("score h{h:2} max {mx:8.3}/{:.3} sumexp {tot:10.3}/{:.3} sink {:.3} peakw {:.3}                 keys>1e-6 {n1e6:6} keys>1e-9 {k1e6:6} mass top8blk {f8:.6} top32blk {f32b:.6} blk1e-7 {n7}",
                gstat[h * 2], gstat[h * 2 + 1], sink[h], 1.0 / den);
            if h == 20 {
                let nb = (nk + 255) / 256;
                let pv = dl_f32(gpu, &attn2.part, 16)?;
                let off = 20 * nb * 2;
                let pg = gpu.download_range(&attn2.part, (off * 4) as u64, 16 * 4)?;
                let pg = bytes_to_f32(&pg);
                let _ = pv;
                let nbf = (nk + 255) / 256;
                let pall = bytes_to_f32(&gpu.download_range(&attn2.part, (off * 4) as u64,
                    (nbf * 2 * 4) as u64)?);
                let mut cm = f32::NEG_INFINITY;
                for b in 0..nbf { cm = cm.max(pall[b * 2]); }
                let mut cs = 0f64;
                for b in 0..nbf { cs += pall[b * 2 + 1] as f64 * ((pall[b * 2] - cm) as f64).exp(); }
                eprintln!("part h20 cpu-reduce max {cm:.6} sum {cs:.3} (gpu {:.3})", gstat[20 * 2 + 1]);
                for b in 0..4usize {
                    let seg = &sc[b * 256..(b + 1) * 256];
                    let bm = seg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let bs: f64 = seg.iter().map(|&v| ((v - bm) as f64).exp()).sum();
                    eprintln!("blk h20 b{b} gpu max {:.6} sum {:.3} | cpu max {:.6} sum {:.3}",
                        pg[b * 2], pg[b * 2 + 1], bm, bs);
                }
            }
            all_keys.push((n1e6, k1e6, n7));
        }
        let n7max = all_keys.iter().map(|v| v.2).max().unwrap_or(0);
        eprintln!("score summary: worst-case blocks for 1-1e-7 = {n7max} ({} keys)", n7max * bk);
        Ok(())
    }

    pub fn serve_main() -> Result<()> {
        m1_init();
        let args: Vec<String> = std::env::args().collect();
        if args.iter().any(|a| a == "--wht") { set_wht(true); }
        if args.iter().any(|a| a == "--no-wht") { set_wht(false); }
        if args.iter().any(|a| a == "--v3") || std::env::var("INKLING_V3").is_ok() {
            v3_set_serve(true);
        }
        if v3_serve() {
            eprintln!("V container: v3 48 B (32 base + 16 plane) + sparse key plane; q4 V is the default without --v3");
        }
        eprintln!("KV basis: {} ({})", wht_on() as u32, if wht_on() { "WHT-128, opt-in" } else { "none, default q4" });
        if args.iter().any(|a| a == "--test-cache") { return test_cache(); }
        if args.iter().any(|a| a == "--test-tokens") {
            let d = Detok::new(Path::new(args.get(1).map(|s| s.as_str()).unwrap_or(r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf")))?;
            eprintln!("tokens {}: first {:?} last {:?}", d.toks.len(), d.toks.get(0), d.toks.last());
            return Ok(());
        }
        let path = args.get(1).cloned().unwrap_or_else(|| r"..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf".to_string());
        if let Some(f) = arg_val(&args, "--encode-specials") {
            let cv = chat::Vocab::load(&path)?;
            let t = std::fs::read_to_string(&f)?;
            let ids = chat::encode_with_specials(&cv, &t);
            eprintln!("encode_with_specials: {} ids, first {:?}", ids.len(), &ids[..ids.len().min(12)]);
            return Ok(());
        }
        if let Some(csv) = arg_val(&args, "--detok-ids") {
            let cv = chat::Vocab::load(&path)?;
            let ids: Vec<u32> = csv.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            eprintln!("ids {}: {:?}", ids.len(), ids);
            eprintln!("chat::detokenize: {:?}", chat::detokenize(&cv, &ids));
            let mut dt = Detok::new(Path::new(&path))?;
            let mut out = String::new();
            for &i in &ids { out.push_str(&dt.push(i)); }
            eprintln!("Detok: {:?}", out);
            return Ok(());
        }
        let ckpt_dir = PathBuf::from(arg_val(&args, "--ckpt-dir").unwrap_or_else(|| r"..\results\raw\prefill-chain".into()));
        let ckpt_tag = arg_val(&args, "--ckpt-tag").unwrap_or_else(|| "c30".into());
        let ctx: usize = arg_val(&args, "--ctx").unwrap_or_else(|| "499995".into()).parse()?;
        // 500K expert-bank default: 4.29 GB / tail 16. The <=128K compiled
        // default (4.29-5.1 GB / tail 26) is kept; an explicit env always wins.
        // The measured 500K pair: 3.0/8 176.4 ms vs 4.29/16 79.6 ms, cold
        // 95.0 vs 40.9 MB/tok. 5.1/tail26 does not fit at 500K.
        if ctx > 262144 {
            if std::env::var("INKLING_BANK_MB").is_err() && std::env::var("INKLING_BANK_GB").is_err() {
                std::env::set_var("INKLING_BANK_MB", "4290");
            }
            if std::env::var("INKLING_TAIL_SLOTS").is_err() {
                std::env::set_var("INKLING_TAIL_SLOTS", "16");
            }
        }
        let bank_log = std::env::var("INKLING_BANK_MB").map(|v| format!("{v} MB"))
            .or_else(|_| std::env::var("INKLING_BANK_GB").map(|v| format!("{v} GB")))
            .unwrap_or_else(|_| "compiled default".into());
        let tail_log = std::env::var("INKLING_TAIL_SLOTS").unwrap_or_else(|_| "26".into());
        eprintln!("expert bank config: ctx {ctx} -> {bank_log} / tail {tail_log} (ctx>262144 default 4290 MB / 16)");
        let decode_n: usize = arg_val(&args, "--decode").unwrap_or_else(|| "256".into()).parse()?;
        // The spec verify chain needs four activation rows. Its token count also
        // sets the KV rows the run will touch, so widen decode_n (which sizes
        // max_keys) to at least the spec output length.
        let spec_out_n = ["--spec-check", "--spec-exact", "--spec-run"].iter()
            .filter_map(|f| arg_val(&args, f))
            .filter_map(|v| v.parse::<usize>().ok()).max();
        let spec_mode = spec_out_n.is_some();
        let decode_n = if let Some(n) = spec_out_n { decode_n.max(n + SPEC_ROWS) } else { decode_n };
        let temp: f32 = arg_val(&args, "--temp").unwrap_or_else(|| "0.6".into()).parse()?;
        let top_p: f32 = arg_val(&args, "--top-p").unwrap_or_else(|| "1.0".into()).parse()?;
        // Fixed by default: the sampler stream is part of the A/B protocol
        // (docs/plan-50.md). --seed only changes it deliberately.
        let seed: u64 = arg_val(&args, "--seed").and_then(|v| v.parse().ok())
            .unwrap_or(0x9e37_79b9_7f4a_7c15);
        // Persistent-session mode: one process, one loaded checkpoint, one KV
        // that grows across turns. The outer harness speaks a tiny line
        // protocol on stdin (TURN id decode_n nbytes + raw UTF-8) and reads
        // BEGIN/END/APPEND/METRICS on stdout. No reload and no re-prefill of
        // the document between turns.
        let session_mode = flag(&args, "--session");
        let ids_as_is = flag(&args, "--ids-as-is");
        let session_max: usize = arg_val(&args, "--session-max")
            .map(|v| v.parse::<usize>()).transpose()?.unwrap_or(4096);
        let qpath = if session_mode {
            arg_val(&args, "--questions").unwrap_or_default()
        } else {
            arg_val(&args, "--questions").ok_or_else(|| anyhow::anyhow!("--questions <tsv> required"))?
        };
        let plan_path = PathBuf::from(arg_val(&args, "--plan").unwrap_or_else(|| r"..\fixtures\serve-500k-expert-plan.txt".into()));
        let out_path = PathBuf::from(arg_val(&args, "--out").unwrap_or_else(|| r"..\results\raw\serve-500k\transcript.txt".into()));
        let jsonl_path = PathBuf::from(arg_val(&args, "--jsonl").unwrap_or_else(|| r"..\results\raw\serve-500k\run.jsonl".into()));
        let no_fast_req = flag(&args, "--no-fast-attn");
        let skip_check = flag(&args, "--skip-fast-check");
        let load_only = flag(&args, "--load-only");
        let trace_path = arg_val(&args, "--trace-routes").map(PathBuf::from);
        if trace_path.is_some() {
            TRACE_ROUTES.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let dump_prefix = arg_val(&args, "--dump-step0");
        let dump_steps: usize = arg_val(&args, "--dump-steps")
            .and_then(|v| v.parse().ok()).unwrap_or(1);
        let save_tag = arg_val(&args, "--save-tag");

        let questions = if session_mode { Vec::new() } else { load_questions(Path::new(&qpath))? };
        let plan = load_plan(&plan_path)?;
        let effort = arg_val(&args, "--effort")
            .map(|e| chat::ReasoningEffort::parse(&e).map_err(|x| anyhow::anyhow!(x)))
            .transpose()?;
        let think_budget: usize = arg_val(&args, "--think-budget")
            .map(|v| v.parse::<usize>()).transpose()?.unwrap_or(0);
        let mut questions = questions;
        let mut force3 = [0u32; 3];
        {
            let cv = chat::Vocab::load(&path)?;
            let mut cc = chat::ChatConfig::default();
            if let Some(e) = effort { cc.effort = e; }
            let doc_turn = flag(&args, "--doc-turn");
            let st = chat::SpecialTokens::from_vocab(&cv).map_err(|x| anyhow::anyhow!(x))?;
            force3 = st.force_end_of_thinking();
            eprintln!("answer path: effort {:?} think_budget {think_budget} force_end {:?} temp {temp} top_p {top_p} seed {seed:#x} doc_turn {doc_turn}",
                cc.effort, force3);
            if !ids_as_is {
            for q in questions.iter_mut() {
                // Segments with special ids inserted directly: the markers must
                // be control tokens, never spelled text (chat-plan's 29-id France
                // reference). encode(render(...)) produced 77 ids and the model
                // continued the template.
                let mut ids = Vec::new();
                if doc_turn {
                    // Canonical template: the checkpoint already holds
                    // <|message_system|>effort<|end_message|> and the document as a
                    // <|message_user|> turn, so the question turn only closes that
                    // message and opens the next one. This is llama16k-prompt.txt's
                    // shape (render([user(doc), user(q)])), 15,802 ids exact.
                    ids.push(st.end_message);
                } else {
                    ids.push(st.message_system);
                    ids.push(st.content_text);
                    ids.extend(cv.encode(&format!("Thinking effort level: {}", cc.effort.render())));
                    ids.push(st.end_message);
                }
                ids.push(st.message_user);
                ids.push(st.content_text);
                ids.extend(cv.encode(&q.text));
                ids.push(st.end_message);
                ids.push(st.message_model);
                ids.push(st.content_thinking);
                if !doc_turn && q.text.contains("capital of France") {
                    let ok = ids.len() == 29 && ids[0] == st.message_system
                        && ids[ids.len() - 2] == st.message_model
                        && ids[ids.len() - 1] == st.content_thinking
                        && ids.iter().filter(|&&x| x >= 200000).count() == 8;
                    eprintln!("france prompt assert: len {} ids {:?}", ids.len(), ids);
                    if !ok { anyhow::bail!("France prompt is not the 29-id reference"); }
                }
                q.ids = ids;
            }
            }
        }
        let max_keys = if session_mode {
            ctx + session_max + 32
        } else {
            ctx + questions.iter().map(|q| q.ids.len() + decode_n).max().unwrap_or(0) + 32
        };
        eprintln!("== serve-500k: {} questions, doc {ctx}, max_keys {max_keys}, decode {decode_n} ==", questions.len());

        let gpu = Gpu::new()?;
        eprintln!("GPU: {}", gpu.name);
        let g = Gguf::open(&path).with_context(|| format!("open {path}"))?;
        if flag(&args, "--dtypes") {
            for t in &g.tensors {
                if t.name.contains("attn_q.") || t.name.contains("attn_k.") || t.name.contains("attn_v.") || t.name.contains("attn_output.") || t.name.contains("attn_gate.") || t.name.contains("attn_rel") || t.name.contains("attn_sink") || t.name.contains("ffn_gate_inp") {
                    eprintln!("{} type {} dims {:?} layout {:?} bytes {}", t.name, t.ggml_type, t.dims, gguf::type_layout(t.ggml_type), g.tensor_bytes(t).unwrap_or(0));
                }
            }
            return Ok(());
        }
        let mut detok = match Detok::new(Path::new(&path)) {
            Ok(d) => Some(d), Err(e) => { eprintln!("  tokenizer unavailable ({e})"); None }
        };
        let eps = g.meta_f32("inkling2_loop.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let cap_q = g.meta_f32("inkling2_loop.attention.qk_clip").unwrap_or(22.627417);
        let cap_r = g.meta_f32("inkling2_loop.attention.relative_clip").unwrap_or(8.0);
        let tok_norm = read_f32(&g, "token_embd_norm.weight")?;
        let t_embd = g.tensor_required("token_embd.weight")?;

        // Reference token through the already-validated prefill_gemm/scatter FFN
        // path at 16K (top8 off, full 128-expert stream). Used to check that the
        // slot-bank dynamic FFN produces the same logits.
        if flag(&args, "--ref-16k") {
            let doc: Vec<u32> = {
                let b = std::fs::read("../fixtures/prompt-500k.ids")?;
                b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
            };
            let tok = doc[16384];
            let mut c = Chain::new(&gpu, &g, 24, 2, 16385, eps, cap_q, cap_r, true, true, false, true)?;
            load_any(&gpu, &c, &ckpt_dir, "c0", 16384)?;
            c.top8 = false;
            if let Some(sf) = c.stream.as_mut() { sf.loaded = None; }
            let xs = load_x_ids(&g, t_embd, &tok_norm, &[tok], eps)?;
            gpu.upload(&c.acts.x0, &f32_bytes(&xs))?;
            c.zero_state(&gpu, 1)?;
            let t = Instant::now();
            for vi in 0..c.visits.len() { c.run_visit(&gpu, vi, 1, 16384, 16385, false)?; }
            let lg = c.head.as_ref().unwrap().probe(&gpu,
                [&c.acts.x0, &c.acts.blocks[0], &c.acts.blocks[1], &c.acts.blocks[2], &c.acts.prev], 0, eps)?;
            // Same states through the server's contiguous head mix. If this
            // differs from probe, the head path is the bug; if it matches, the
            // dynamic visit's prev/blocks are.
            {
                let h = c.head.as_ref().unwrap();
                let hs = buf(&gpu, (5 * 2304 * 4) as u64)?;
                let hm = gpu.pipe(DEPTH_MIX_SPV, 3, 20)?;
                gpu.bind(&hm, &[&hs, &h.resq, &h.outmix]);
                gpu.run(|cmd| {
                    for (i, src) in [&c.acts.x0, &c.acts.blocks[0], &c.acts.blocks[1], &c.acts.blocks[2], &c.acts.prev].iter().enumerate() {
                        gpu.cmd_copy(cmd, src, 0, &hs, (i * 9216) as u64, 9216);
                    }
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &hm,
                        bytemuck::bytes_of(&MixPush5 { n: 2304, n_states: 5, n_queries: 1, eps, scale: 1.0 / (2304.0f32).sqrt() }),
                        (1, 1, 1));
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &h.p_norm, bytemuck::bytes_of(&RmsPush { n: 2304, eps, row0: 0 }), (1, 1, 1));
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &h.p_head,
                        bytemuck::bytes_of(&HeadPush2 { n_rows: h.n_vocab, n_blocks: 9 }), ((h.n_vocab + 7) / 8, 1, 1));
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &h.p_soft,
                        bytemuck::bytes_of(&SoftPush { n: h.n_unpadded, cap: h.softcap }), ((h.n_unpadded + 255) / 256, 1, 1));
                })?;
                let outmix = dl_f32(&gpu, &h.outmix, 8)?;
                let fin = dl_f32(&gpu, &h.finaln, 8)?;
                let raw = dl_f32(&gpu, &h.logits, 8)?;
                let capm = bytes_to_f32(&gpu.download(&h.capped, (h.n_unpadded * 4) as u64)?);
                let (ma, _, cos) = chain_diff(&capm, &lg);
                eprintln!("  headmix outmix {:?} fin {:?} raw {:?}", &outmix[..4], &fin[..4], &raw[..4]);
                eprintln!("  headmix vs probe: cos {cos:.9} max_abs {ma:.3e}");
            }
            // Decisive FFN check: run the dynamic 8-expert GEMV block on the
            // validated last visit's dfin/ids/scales and compare dmoe.
            {
                let f = load_ffn(&g, 23, true)?.ok_or_else(|| anyhow::anyhow!("no layer 23 ffn"))?;
                let a = &c.acts;
                let gu_w = buf(&gpu, f.gu.packed.len() as u64)?;
                let t_dn = g.tensor_required("blk.23.ffn_down_exps.weight")?;
                let raw_dn = g.read_tensor(t_dn)?;
                let dn_packed = if f.down.ty == 42 { repack_q2_dyn(&raw_dn) } else { repack_bytes(&raw_dn, f.down.ty) };
                drop(raw_dn);
                let dn_w = buf(&gpu, dn_packed.len() as u64)?;
                gpu.upload(&gu_w, &f.gu.packed)?;
                gpu.upload(&dn_w, &dn_packed)?;
                let mut tabs: Vec<Buf> = Vec::new();
                let mut signs: Option<Buf> = None;
                let (p_gu, gu_grid) = match f.gu.ty {
                    19 => {
                        let b = buf(&gpu, (iq1s_table::IQ1S_GRID.len() * 8) as u64)?;
                        gpu.upload(&b, bytemuck::cast_slice(&iq1s_table::IQ1S_GRID))?;
                        let p = gpu.pipe(IQ1S_DYN_SPV, 5, 16)?;
                        gpu.bind(&p, &[&gu_w, &b, &a.dfn, &a.dgu, &a.dids]);
                        tabs.push(b); (p, (2304 + 27) / 28)
                    }
                    16 | 17 | 22 => {
                        let (grid, gspv, nbind) = if f.gu.ty == 16 { (256, IQ2XXS_DYN_SPV, 6) } else if f.gu.ty == 17 { (512, IQ2XS_DYN_SPV, 6) } else { (1024, IQ2S_DYN_SPV, 6) };
                        let b = buf(&gpu, (grid * 8) as u64)?;
                        let bytes: Vec<u8> = match f.gu.ty {
                            16 => iq2_tables::IQ2XXS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            17 => iq2_tables::IQ2XS_GRID.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            _ => iq2_tables::IQ2S_GRID.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        };
                        gpu.upload(&b, &bytes)?;
                        let s = buf(&gpu, 128)?; gpu.upload(&s, &iq2_tables::KSIGNS_IQ2XS)?;
                        let p = gpu.pipe(gspv, nbind, 16)?;
                        gpu.bind(&p, &[&gu_w, &b, &s, &a.dfn, &a.dgu, &a.dids]);
                        tabs.push(b); tabs.push(s);
                        (p, (2304 + 111) / 112)
                    }
                    _ => bail!("layer 23 gu type"),
                };
                let p_situ = gpu.pipe(SITU_SPV, 3, 20)?;
                gpu.bind(&p_situ, &[&a.dgu, &a.dact, &a.dguw]);
                let (p_dn, dn_grid) = if f.down.ty == 42 {
                    let p = gpu.pipe(Q2_ILP4_SPV, 4, 16)?;
                    gpu.bind(&p, &[&dn_w, &a.dact, &a.ddn, &a.dids]);
                    (p, (2304 + 55) / 56)
                } else {
                    let p = gpu.pipe(NVFP4_FAST2_SPV, 4, 16)?;
                    gpu.bind(&p, &[&dn_w, &a.dact, &a.ddn, &a.dids]);
                    (p, (2304 + 13) / 14)
                };
                let tmp = buf(&gpu, (2304 * 4) as u64)?;
                let p_wsum = gpu.pipe(WEIGHTED_SUM_SPV, 3, 8)?;
                gpu.bind(&p_wsum, &[&a.deffw, &a.ddn, &tmp]);
                gpu.run(|cmd| {
                    gpu.dispatch(cmd, &p_gu,
                        bytemuck::bytes_of(&DynPush4 { n_rows: 2304, n_blocks: 9, rows_per_expert: 2304, x_stride: 0 }),
                        (gu_grid, 8, 1));
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &p_situ,
                        bytemuck::bytes_of(&SituPush5 { n_ff: 1152, n_total: 8 * 1152, n_experts: 8, beta: 4.0, lb: 25.0 }),
                        ((8 * 1152 + 63) / 64, 1, 1));
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &p_dn,
                        bytemuck::bytes_of(&DynPush4 { n_rows: 2304, n_blocks: 18, rows_per_expert: 2304, x_stride: 1152 }),
                        (dn_grid, 8, 1));
                    gpu.barrier(cmd);
                    gpu.dispatch(cmd, &p_wsum,
                        bytemuck::bytes_of(&SumPush { n_experts: 8, n_embd: 2304 }), ((2304 + 255) / 256, 1, 1));
                })?;
                let dyn_moe = dl_f32(&gpu, &tmp, 2304)?;
                let ref_moe = dl_f32(&gpu, &a.dmoe, 2304)?;
                let gv = dl_f32(&gpu, &a.dgu, 8 * 2304)?;
                let av = dl_f32(&gpu, &a.dact, 8 * 1152)?;
                let dv = dl_f32(&gpu, &a.ddn, 8 * 2304)?;
                let ids = bytes_to_u32(&gpu.download(&a.dids, 32)?);
                let gsc = dl_f32(&gpu, &a.dguw, 8)?;
                let ew = dl_f32(&gpu, &a.deffw, 8)?;
                eprintln!("  dyn ids {:?} guw {:?} effw {:?}", ids, gsc, ew);
                for (nm, v) in [("gu", &gv), ("act", &av), ("dn", &dv), ("dynmoe", &dyn_moe), ("refmoe", &ref_moe)] {
                    let mn = v.iter().cloned().fold(f32::INFINITY, f32::min);
                    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let rms = (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / v.len() as f64).sqrt();
                    eprintln!("  dyn stage {nm:7} min {mn:10.4} max {mx:10.4} rms {rms:.5}");
                }
                let (ma, _, cos) = chain_diff(&dyn_moe, &ref_moe);
                eprintln!("  dyn-ffn vs ref (layer 23, same dfin/ids): cos {cos:.9} max_abs {ma:.3e}");
                let _ = &tabs; let _ = &signs;
            }
            let dir = Path::new(r"..\results\raw\serve-500k");
            fs::create_dir_all(dir)?;
            fs::write(dir.join("ref16k.f32"), f32_bytes(&lg))?;
            let mut top: Vec<usize> = (0..lg.len()).collect();
            top.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
            fs::write(dir.join("ref16k.txt"),
                format!("token {tok} at q0 16384\ntop5 {:?}\n{:?}\nwall {:.1} ms\n",
                    &top[..5], &top[..5].iter().map(|&i| lg[i]).collect::<Vec<_>>(),
                    t.elapsed().as_secs_f64() * 1e3))?;
            eprintln!("ref-16k: token {tok} top5 {:?} wall {:.1} ms", &top[..5], t.elapsed().as_secs_f64() * 1e3);
            return Ok(());
        }

        let t0 = Instant::now();
        let mut chain = Chain::new(&gpu, &g, 24, if spec_mode { SPEC_ROWS } else { 1 },
            max_keys, eps, cap_q, cap_r, true, true, false, true)?;
        {
            let (hb, hc) = gpu::h2d();
            let (dl, hv) = gpu::mem_class();
            eprintln!("  chain weights: h2d {:.2} MB in {} calls; device-local {:.2} GB; host-visible {:.2} GB",
                hb as f64 / 1e6, hc, dl as f64 / 1e9, hv as f64 / 1e9);
        }
        eprintln!("  chain ready {:.1} s, allocated {:.2} GB",
            t0.elapsed().as_secs_f64(), gpu::ALLOCATED.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9);
        // Kernel-only attention A/B: no expert bank and no full-token graph, so
        // it fits beside another agent's resident server. This is the raw
        // pass A/B, fused, and dattn cos/max_abs measurement.
        if flag(&args, "--bench-sel") {
            // Kernel-level four-gate audit: no expert bank, one visit, dense
            // reference from the two-pass score plane.
            let attn2 = Attn2::new(&gpu, &chain, max_keys, false)?;
            load_any(&gpu, &chain, &ckpt_dir, &ckpt_tag, ctx)?;
            let frac = arg_val(&args, "--sel-frac").and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(SEL_FRAC_DEFAULT);
            let lambda = arg_val(&args, "--sel-lambda").and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(SEL_LAMBDA_DEFAULT);
            let st = SelState::new(&gpu, &chain, max_keys, frac, lambda)?;
            let cache = PathBuf::from(arg_val(&args, "--sel-fit-cache")
                .unwrap_or_else(|| r"target\sel-fit".into()));
            st.setup(&gpu, &chain, &ckpt_tag, ctx, &cache, flag(&args, "--sel-refit"))?;
            bench_sel(&gpu, &chain, &attn2, &st, ctx)?;
            return Ok(());
        }
        if flag(&args, "--bench-attn2-early") || flag(&args, "--bench-attn2-synth") {
            let attn2 = Attn2::new(&gpu, &chain, max_keys, false)?;
            if flag(&args, "--bench-attn2-synth") {
                // Kernel-only timing without the 2.6 GB checkpoint or the bank:
                // fill one layer's K/V with a uniform q4 cell (f16 scale 1.0,
                // nibbles 0/12) so the decode path sees finite values. Memory
                // traffic and instruction count are the same as real data.
                let l = &chain.layers[5];
                gpu.run(|cmd| {
                    gpu.cmd_fill(cmd, &l.kcache, 0, l.kcache.size, 0x3C00_3C00);
                    gpu.cmd_fill(cmd, &l.vcache, 0, l.vcache.size, 0x3C00_3C00);
                })?;
            } else {
                load_any(&gpu, &chain, &ckpt_dir, &ckpt_tag, ctx)?;
            }
            bench_attn2(&gpu, &chain, &attn2, ctx)?;
            return Ok(());
        }
        // Reserve the 48 MB two-pass score buffer after the 5.3 GB bank. The
        // bank's big slot buffers are the hard allocation; the score buffer fits
        // in the remaining headroom on this device.
        let bank = build_bank(&gpu, &g, &chain, &plan)?;
        let mut attn2 = Attn2::new(&gpu, &chain, max_keys, false)?;
        attn2.win = Some(Box::new(Attn2::new(&gpu, &chain, WINDOW_CAP, true)?));
        if flag(&args, "--dense-info") {
            let mut tot = 0u64;
            for l in chain.layers.iter() {
                let r = |m: &MatGpu| format!("{}x{} w{}", m.n_rows, m.k, m._w.size);
                tot += l.q._w.size + l.k._w.size + l.v._w.size + l.rel._w.size
                    + l.sink._w.size + l.gate._w.size + l.o._w.size
                    + l.router.as_ref().map(|m| m._w.size).unwrap_or(0);
                eprintln!("dense L{} ctl {} q {} k {} v {} rel {} sink {} gate {} o {} router {}",
                    l.il, l.is_swa, r(&l.q), r(&l.k), r(&l.v), r(&l.rel), r(&l.sink), r(&l.gate), r(&l.o),
                    l.router.as_ref().map(|m| r(m)).unwrap_or_default());
            }
            let (dl, hv) = gpu::mem_class();
            eprintln!("dense-info: {} layers, weight bytes {:.2} MB, device-local allocated {:.2} MB, host-visible {:.2} MB",
                chain.layers.len(), tot as f64 / 1e6, dl as f64 / 1e6, hv as f64 / 1e6);
            return Ok(());
        }
        let h2d_pre_dense = gpu::h2d();
        let dvs = build_dense(&gpu, &chain)?;
        let h2d_dense = gpu::h2d();
        eprintln!("  dense alloc: {} layer sets, h2d +{:.2} MB in {} calls",
            dvs.len(), (h2d_dense.0 - h2d_pre_dense.0) as f64 / 1e6,
            h2d_dense.1 - h2d_pre_dense.1);
        let scr = if ctrl_scratch_on() || flag(&args, "--ctrl-diff") {
            Some(build_ctrl_scratch(&gpu, 1)?)
        } else { None };
        let vps = build_visit_pipes(&gpu, &chain, &dvs, scr.as_ref())?;
        if flag(&args, "--check-gemv") {
            check_dense(&gpu, &chain, &dvs)?;
            eprintln!("--check-gemv: done");
            return Ok(());
        }
        let acts = &chain.acts;
        let fa_part = buf(&gpu, (NH * ((max_keys + FCHUNK - 1) / FCHUNK) * 4 * 130 * 4) as u64)?;
        let p_comb = gpu.pipe(FAST_COMBINE_SPV, 3, 12)?;
        gpu.bind(&p_comb, &[&fa_part, &acts.dsink, &acts.dattn]);
        let mut p_fast: Vec<Option<Pipe>> = Vec::new();
        for l in &chain.layers {
            if l.is_swa { p_fast.push(None); }
            else {
                let p = gpu.pipe(FAST_SPV, 6, 52)?;
                gpu.bind(&p, &[&acts.dqc, &l.kcache, &l.vcache, &acts.drc, &l.rel_bias, &fa_part]);
                p_fast.push(Some(p));
            }
        }
        let h = chain.head.as_ref().unwrap();
        let head_states = buf(&gpu, (5 * 2304 * 4) as u64)?;
        let head_mix = gpu.pipe(DEPTH_MIX_SPV, 3, 20)?;
        gpu.bind(&head_mix, &[&head_states, &h.resq, &h.outmix]);
        // The per-visit dump buffer is only needed by the INKLING_VISDUMP bisect;
        // at 500K the device-local heap has <1 MB of headroom, so do not reserve
        // 432 KB on every run.
        let vis_prev = if std::env::var("INKLING_VISDUMP").is_ok() {
            buf(&gpu, (chain.visits.len() * 2304 * 4) as u64)?
        } else {
            // 500K leaves no device-local headroom for an extra allocation;
            // the field is never written unless the env var is set.
            head_states
        };
        let head = HeadStatic { mix: head_mix, states: head_states, vis_prev };
        let x0h = gpu.create_buffer(9216, ash::vk::BufferUsageFlags::STORAGE_BUFFER
            | ash::vk::BufferUsageFlags::TRANSFER_SRC | ash::vk::BufferUsageFlags::TRANSFER_DST, true)?;
        let idxh = gpu.create_buffer(4, ash::vk::BufferUsageFlags::TRANSFER_DST | ash::vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        let cnth = gpu.create_buffer(16, ash::vk::BufferUsageFlags::TRANSFER_DST | ash::vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        eprintln!("  total setup {:.1} s, allocated {:.2} GB",
            t0.elapsed().as_secs_f64(), gpu::ALLOCATED.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9);
        {
            let (hb, hc) = gpu::h2d();
            let (dl, hv) = gpu::mem_class();
            eprintln!("  residency: h2d total {:.2} MB in {} calls; device-local {:.2} GB; host-visible {:.2} GB; d2h {:.2} MB",
                hb as f64 / 1e6, hc, dl as f64 / 1e9, hv as f64 / 1e9,
                gpu::d2h() as f64 / 1e6);
        }
        if load_only {
            // A load-only probe must exercise the loader, not just the bank:
            // this is the diagnostic the slot/ctx contract is checked with.
            eprintln!("== loading {ckpt_tag} ({ctx} tokens) ==");
            load_any(&gpu, &chain, &ckpt_dir, &ckpt_tag, ctx)?;
            eprintln!("--load-only: done");
            return Ok(());
        }

        let doc_ids: Vec<u32> = {
            let b = std::fs::read("../fixtures/prompt-500k.ids")?;
            b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        // The fused one-pass attention is the default: it reads K and V once and
        // never materialises the 48 MB score plane. `--scoreplane` keeps the
        // old two-pass path for A/B; `--fused` still selects the default.
        // Two-pass attention is the default. The fused one-pass kernel measured
        // 2.54 vs 3.12 ms/visit in the bench (cos 1.0) but 87 vs 77 ms p50 in the
        // real 500K graph on 2026-11-30 -- a 10 ms regression. It stays behind
        // `--fused` until its in-graph occupancy is explained. `--scoreplane` is
        // kept as an explicit alias for the default so old A/B scripts still run.
        let sel_want = flag(&args, "--sel-gpu");
        if v3_serve() && sel_want { anyhow::bail!("--sel-gpu is q4-only; drop it for --v3"); }
        let mut attn_mode: u8 = if sel_want { 4 }
            else if no_fast_req { 0 }
            else if flag(&args, "--fused") { 3 }
            else if flag(&args, "--fast1") { 1 } else { 2 };
        if v3_serve() {
            attn_mode = if flag(&args, "--fused") { 3 } else { 2 };
            eprintln!("v3: attention mode {attn_mode}; the q4 kernel A/B at 16K is skipped");
        }
        // Multi-lane (weight-amortized multi-request) bench. Runs before the
        // single-sequence question loop; shares the resident expert bank.
        if let Some(nl) = arg_val(&args, "--lanes").and_then(|v| v.parse::<usize>().ok()) {
            let steps = arg_val(&args, "--lane-steps").and_then(|v| v.parse().ok()).unwrap_or(24);
            let interleave = flag(&args, "--lane-interleave");
            let check = flag(&args, "--lane-check");
            let starts: Vec<u32> = arg_val(&args, "--lane-start")
                .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
                .unwrap_or_default();
            let starts = if starts.is_empty() { vec![doc_ids[ctx - 1]] } else { starts };
            lane_bench(&gpu, &g, chain, &bank, &ckpt_dir, &ckpt_tag, ctx, &doc_ids, t_embd,
                &tok_norm, eps, cap_q, cap_r, nl.max(1), steps, interleave, check, &starts,
                attn_mode)?;
            return Ok(());
        }
        let mut fast_report = String::from("not checked");
        if flag(&args, "--ctrl-diff") {
            // One real token at the end of the checkpoint the run selected via
            // --ckpt-tag/--ctx. Do NOT hardcode a tag here: `c0` is a 1,024-key
            // prefix checkpoint (kv48-c0-s05.bin is 1,390,624 B), so a
            // load_ckpt("c0", 16384) reads past its payload (row 1,310,720 of
            // 1,390,592). The control block only needs one real token, and it
            // must come from the checkpoint whose max_keys the chain was built
            // for.
            let cd = CtrlDiff { dump: buf(&gpu, (chain.visits.len() * 2 * 3 * 9216) as u64)? };
            let logitsh = gpu.create_buffer((chain.head.as_ref().unwrap().n_unpadded * 4) as u64,
                ash::vk::BufferUsageFlags::TRANSFER_DST | ash::vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
            if ctx == 0 { anyhow::bail!("--ctrl-diff needs --ctx > 0 (the checkpoint length)"); }
            load_any(&gpu, &chain, &ckpt_dir, &ckpt_tag, ctx)?;
            let tok = doc_ids[ctx.min(doc_ids.len() - 1)];
            let xs = load_x_ids(&g, t_embd, &tok_norm, &[tok], eps)?;
            map_write(&gpu, &x0h, &f32_bytes(&xs))?;
            let (rec, ms) = gpu.run_timed(|cmd| {
                record_token(&gpu, cmd, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, None, None,
                    &head, &x0h, &idxh, &cnth, &logitsh, ctx, 0, 2, Some(&cd), None, 0);
            })?;
            eprintln!("--ctrl-diff: token at pos {ctx} on {ckpt_tag}, rec {rec:.1} ms gpu {ms:.1} ms");
            ctrl_diff_compare(&gpu, &chain, &cd)?;
            eprintln!("--ctrl-diff: done");
            return Ok(());
        }
        // c0 on disk is a 1,024-key prefix, not a 16K checkpoint. The old A/B
        // sliced past its payload (range end 1,966,080); a slot/ctx check now
        // bails, so probe the real stride and skip instead of aborting a run.
        let c0_keys = ckpt_keys(&ckpt_dir, "c0").unwrap_or(0);
        if attn_mode > 0 && !skip_check && attn_mode != 4 && !v3_serve() && c0_keys >= 16384 {
            let check_token = doc_ids[16384];
            eprintln!("== attention A/B on the real 16K c0 checkpoint (token {check_token}) ==");
            let logitsh = gpu.create_buffer((chain.head.as_ref().unwrap().n_unpadded * 4) as u64,
                ash::vk::BufferUsageFlags::TRANSFER_DST | ash::vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
            let mut run = |mode: u8, tag: &str| -> Result<Vec<f32>> {
                load_any(&gpu, &chain, &ckpt_dir, "c0", 16384)?;
                let xs = load_x_ids(&g, t_embd, &tok_norm, &[check_token], eps)?;
                map_write(&gpu, &x0h, &f32_bytes(&xs))?;
                let (rec, gpu_ms) = gpu.run_timed(|cmd| {
                    record_token(&gpu, cmd, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, None, None, &head,
                        &x0h, &idxh, &cnth, &logitsh, 16384, 0, mode, None, None, 0);
                })?;
                let tok = u32::from_le_bytes(map_read(&gpu, &idxh, 4)?.try_into().unwrap());
                let lg = chain.head.as_ref().unwrap().logits(&gpu)?;
                let at = dl_f32(&gpu, &chain.acts.dattn, 24 * 128)?;
                let _ = std::fs::create_dir_all("../results/raw/serve-500k");
                let _ = std::fs::write(format!("../results/raw/serve-500k/attn16-{tag}.f32"), f32_bytes(&at));
                if tag == "fast2" {
                    let nk = 16385usize;
                    let sc = dl_f32(&gpu, &attn2.scores, nk)?; // head 0, keys 0..nk-1
                    let st = dl_f32(&gpu, &attn2.stats, 2)?;
                    let qv = dl_f32(&gpu, &chain.acts.dqc, 128)?;
                    let kb = gpu.download_range(&chain.layers[23].kcache, 0, 80)?;
                    let kvv = decode_key(&kb, 0, 1, 0);
                    let dot: f64 = qv.iter().zip(kvv.iter()).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
                    let tau = tau_of(16384, TAU_ALPHA);
                    let cpu0 = dot * (1.0 / 128f64.sqrt()) * tau;
                    let mut m = f32::NEG_INFINITY;
                    for v in &sc { m = m.max(*v); }
                    let sink = dl_f32(&gpu, &chain.acts.dsink, 1)?[0];
                    let m2 = m.max(sink);
                    let mut sum = (sink - m2).exp();
                    for v in &sc { sum += (*v - m2).exp(); }
                    eprintln!("  attn2 scores[0..4] {:?} cpu key0 {:.6}", &sc[..4], cpu0);
                    let rq = dl_f32(&gpu, &chain.acts.drc, 16)?;
                    let rb = dl_f32(&gpu, &chain.layers[23].rel_bias, 16 * 1024)?;
                    for kk in [8192usize, 16000, 16384] {
                        let kb2 = gpu.download_range(&chain.layers[23].kcache, (kk * 80) as u64, 80)?;
                        let kvv2 = decode_key(&kb2, 0, 1, 0);
                        let dot2: f64 = qv.iter().zip(kvv2.iter()).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
                        let dd = 16384usize - kk;
                        let mut bias = 0.0f64;
                        if dd < 1024 { for j in 0..16 { bias += (rb[16 * dd + j] as f64) * (rq[j] as f64); } }
                        let cpu = (dot2 * (1.0 / 128f64.sqrt()) + bias) * tau;
                        eprintln!("  attn2 key {kk} gpu {:.6} cpu {:.6} dot {:.4} bias {:.4}", sc[kk], cpu, dot2, bias);
                    }
                    eprintln!("  attn2 stats {:?} cpu max {:.6} sum {:.6}", st, m2, sum);
                    let vb = gpu.download_range(&chain.layers[23].vcache, 0, (nk * 80) as u64)?;
                    let mut acc = 0.0f64;
                    for k in 0..nk {
                        let vv = decode_key(&vb, 0, nk, k);
                        acc += ((sc[k] - m2).exp() / sum) as f64 * vv[0] as f64;
                    }
                    eprintln!("  attn2 cpu V head0 dim0 {:.6}, gpu {:.6}", acc, at[0]);
                    let stats3 = dl_f32(&gpu, &attn2.stats, 6)?;
                    for hh in 0..3usize {
                        let sch = bytes_to_f32(&gpu.download_range(&attn2.scores,
                            (hh * attn2.max_keys * 4) as u64, (nk * 4) as u64)?);
                        let mh = stats3[hh * 2];
                        let sh = stats3[hh * 2 + 1];
                        let mut a = 0.0f64;
                        for k in 0..nk {
                            a += ((sch[k] - mh).exp() / sh) as f64 * decode_key(&vb, 0, nk, k)[0] as f64;
                        }
                        eprintln!("  attn2 head{hh} dim0 cpu {:.6} gpu {:.6}", a, at[hh * 128]);
                    }
                    for dim in [1usize, 15, 16, 31, 32, 63, 64, 127] {
                        let mut a = 0.0f64;
                        for k in 0..nk {
                            a += ((sc[k] - m2).exp() / sum) as f64 * decode_key(&vb, 0, nk, k)[dim] as f64;
                        }
                        eprintln!("  attn2 head0 dim{dim} cpu {:.6} gpu {:.6}", a, at[dim]);
                    }
                }
                eprintln!("  {tag}: rec {rec:.1} ms gpu {gpu_ms:.1} ms tok {tok}");
                if flag(&args, "--dump-acts") && tag == "slow#1" {
                    let a = &chain.acts;
                    let h = chain.head.as_ref().unwrap();
                    let items: [(&str, &Buf, usize); 21] = [
                        ("x0", &a.x0, 2304), ("blocks0", &a.blocks[0], 2304),
                        ("blocks1", &a.blocks[1], 2304), ("blocks2", &a.blocks[2], 2304),
                        ("res", &a.res, 2304), ("dpost", &a.dpost, 2304),
                        ("dattn", &a.dattn, 2304),
                        ("dfin", &a.dfin, 2304), ("dfn", &a.dfn, 2304),
                        ("dgu", &a.dgu, 8 * 2304), ("dact", &a.dact, 8 * 1152),
                        ("ddn", &a.ddn, 8 * 2304), ("dmoe", &a.dmoe, 2304),
                        ("dmoe2", &a.dmoe2, 2304), ("dffnout", &a.dffnout, 2304),
                        ("prev", &a.prev, 2304), ("outmix", &h.outmix, 2304),
                        ("finaln", &h.finaln, 2304),
                        ("rawlogits", &h.logits, 16), ("dids", &a.dids, 8),
                        ("deffw", &a.deffw, 8),
                    ];
                    for (name, b, n) in items {
                        let v = dl_f32(&gpu, b, n)?;
                        let mn = v.iter().cloned().fold(f32::INFINITY, f32::min);
                        let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let nf = v.iter().filter(|x| !x.is_finite()).count();
                        eprintln!("  dump {name:10} min {mn:12.4} max {mx:12.4} nonfinite {nf} first {:?}",
                            &v[..v.len().min(4)]);
                    }
                    let gw = dl_f32(&gpu, &a.dguw, 8)?;
                    eprintln!("  dump dguw {:?}", gw);
                }
                Ok(lg)
            };
            let slow1 = run(0, "slow#1")?;
            let slow2 = run(0, "slow#2")?;
            let fast1 = run(1, "fast1")?;
            let fast2 = Some(run(2, "fast2")?);
            let fast3 = Some(run(3, "fast3")?);
            let (m12, _, c12) = chain_diff(&slow1, &slow2);
            eprintln!("  slow repeat: max_abs {m12:.3e} cos {c12:.9}");
            if !c12.is_finite() || c12 < 0.999 {
                eprintln!("  WARN: the dynamic path is not repeatable; answers may be invalid");
            }
            let dir = Path::new(r"..\results\raw\serve-500k");
            fs::create_dir_all(dir)?;
            fs::write(dir.join("check16k-slow.f32"), f32_bytes(&slow1))?;
            fs::write(dir.join("check16k-fast1.f32"), f32_bytes(&fast1))?;
            let (m1, _, c1) = chain_diff(&fast1, &slow1);
            eprintln!("  fast1 vs slow: max_abs {m1:.3e} cos {c1:.9}");
            let mut m2 = f64::NAN; let mut c2 = f64::NAN;
            if let Some(f) = &fast2 {
                fs::write(dir.join("check16k-fast2.f32"), f32_bytes(f))?;
                let (mm, _, cc) = chain_diff(f, &fast1);
                m2 = mm; c2 = cc;
                eprintln!("  fast2 vs fast1: max_abs {m2:.3e} cos {c2:.9}");
                if !c2.is_finite() || c2 < 0.99999 || !m2.is_finite() {
                    eprintln!("  WARN: two-pass attention mismatch; falling back to attn_fast");
                    attn_mode = 1;
                }
            }
            if !c1.is_finite() || c1 < 0.9999 || !m1.is_finite() || m1 > 2e-2 {
                eprintln!("  WARN: fast1 vs slow mismatch; falling back to attn_prefill_1");
                attn_mode = 0;
            }
            let mut m3 = f64::NAN; let mut c3 = f64::NAN;
            if let (Some(f3), Some(f2)) = (&fast3, &fast2) {
                fs::write(dir.join("check16k-fast3.f32"), f32_bytes(f3))?;
                let (mm, _, cc) = chain_diff(f3, f2);
                m3 = mm; c3 = cc;
                eprintln!("  fast3 fused vs fast2 score-plane: max_abs {m3:.3e} cos {c3:.9}");
                if !c3.is_finite() || c3 < 0.999999 || !m3.is_finite() {
                    eprintln!("  WARN: fused attention mismatch; using the score-plane path");
                    if attn_mode == 3 { attn_mode = 2; }
                }
            }
            fast_report = format!("checked at 16K: slow-repeat cos {c12:.9}, fast1-vs-slow max_abs {m1:.3e} cos {c1:.9}, fast2-vs-fast1 max_abs {m2:.3e} cos {c2:.9}, fused-vs-scoreplane max_abs {m3:.3e} cos {c3:.9}");
        } else if attn_mode > 0 && !skip_check && !v3_serve() && c0_keys < 16384 {
            eprintln!("  fast attention A/B skipped: c0 holds {c0_keys} keys (< 16384); pass --skip-fast-check");
        }
        if flag(&args, "--check-only") { eprintln!("--check-only: done"); return Ok(()); }
        eprintln!("== loading {ckpt_tag} ({ctx} tokens) ==");
        let h2d_pre_ckpt = gpu::h2d();
        load_any(&gpu, &chain, &ckpt_dir, &ckpt_tag, ctx)?;
        {
            let now = gpu::h2d();
            eprintln!("  checkpoint h2d +{:.2} MB in {} calls",
                (now.0 - h2d_pre_ckpt.0) as f64 / 1e6, now.1 - h2d_pre_ckpt.1);
        }
        // Sparse KV (--sel-gpu): fit the per-layer codebooks from the loaded K,
        // build the sketch, the exact row sums and the distance-bias tables.
        let sel: Option<Box<SelState>> = if sel_want {
            let frac = arg_val(&args, "--sel-frac").and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(SEL_FRAC_DEFAULT);
            let lambda = arg_val(&args, "--sel-lambda").and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(SEL_LAMBDA_DEFAULT);
            let st = Box::new(SelState::new(&gpu, &chain, max_keys, frac, lambda)?);
            let cache = PathBuf::from(arg_val(&args, "--sel-fit-cache")
                .unwrap_or_else(|| r"target\sel-fit".into()));
            st.setup(&gpu, &chain, &ckpt_tag, ctx, &cache, flag(&args, "--sel-refit"))?;
            Some(st)
        } else { None };
        // INKLING_QDUMP=<file>: the reference-query pass for the Sigma_q fit.
        // No selector needed and none is built; the attention path is whatever
        // the flags say, so a dense run dumps the queries a dense token uses.
        let qdump_path = std::env::var("INKLING_QDUMP").ok().map(PathBuf::from);
        let qd = match qdump_path.as_ref() {
            Some(_) => { let q = QueryDump::new(&gpu, &chain)?;
                eprintln!("  qdump: {} global visits per token (layers {:?}), {} B/token",
                    q.layers.len(), q.layers, q.bytes()); Some(q) }
            None => None,
        };
        let qd_max: usize = std::env::var("INKLING_QDUMP_MAX").ok()
            .and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        let mut qd_file = match (qdump_path.as_ref(), qd.as_ref()) {
            (Some(p), Some(q)) => {
                use std::io::Write as _;
                if let Some(d) = p.parent() { fs::create_dir_all(d)?; }
                let mut w = std::io::BufWriter::new(fs::File::create(p)?);
                w.write_all(&q.header(0))?;   // n_tok patched at close
                Some(w)
            }
            _ => None,
        };
        let mut qd_tok = 0usize;
        if let Some(name) = arg_val(&args, "--ablate") {
            if let Some(bit) = abl_name(&name) {
                ABL.store(bit, std::sync::atomic::Ordering::Relaxed);
                eprintln!("ablate: {name}");
            } else { eprintln!("unknown ablation {name}"); }
        }
        if flag(&args, "--dump-scores") {
            dump_scores(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, &head,
                &g, t_embd, &tok_norm, eps, &doc_ids, ctx)?;
            return Ok(());
        }
        if let Some(n) = arg_val(&args, "--repeat-router").and_then(|v| v.parse::<u32>().ok()) {
            RPT.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
            eprintln!("repeat-router: {n}");
        }
        if flag(&args, "--check-swa") {
            check_swa(&gpu, &chain, &attn2, ctx)?;
            return Ok(());
        }
        // Speculative verification on the resident bank: the m=4 forward, the
        // greedy accept loop and the conv-history repair. --spec-check and
        // --spec-exact run the normal m=1 forward on the same inputs and
        // compare all k argmaxes; --spec-run is the plain e2e loop.
        let spec_check = arg_val(&args, "--spec-check").and_then(|v| v.parse::<usize>().ok());
        let spec_exact = arg_val(&args, "--spec-exact").and_then(|v| v.parse::<usize>().ok());
        let spec_plain = arg_val(&args, "--spec-run").and_then(|v| v.parse::<usize>().ok());
        if let Some(k) = arg_val(&args, "--spec-k").and_then(|v| v.parse::<usize>().ok()) {
            if k != SPEC_ROWS { bail!("--spec-k {k}: this landing implements k={SPEC_ROWS} only"); }
        }
        if let Some(n) = spec_check.or(spec_exact).or(spec_plain) {
            if chain.pass0_on {
                bail!("spec path: INKLING_PASS0_HIST is not implemented (its pass-0 restore would \
                    overwrite the accepted-prefix repair)");
            }
            if sel.is_some() { bail!("spec path: --sel-gpu is not supported on the verify graph"); }
            if trace_path.is_some() { bail!("spec path: --trace-routes is not supported yet (32 B/visit trace)"); }
            if qd.is_some() { bail!("spec path: INKLING_QDUMP is not supported"); }
            let check = spec_check.is_some() || spec_exact.is_some();
            let oracle = spec_exact.is_some();
            let ids_out = arg_val(&args, "--spec-ids").map(PathBuf::from);
            spec_run(&gpu, &g, t_embd, &tok_norm, eps, &chain, &bank, &vps, &p_fast, &p_comb,
                &attn2, &head, &questions[0], ctx, n, check, oracle, attn_mode,
                ids_out.as_deref(), flag(&args, "--spec-stage"),
                flag(&args, "--spec-breakdown"))?;
            return Ok(());
        }
        if flag(&args, "--bench-mats") {
            bench_mats(&gpu, &chain, &bank, ctx)?;
            return Ok(());
        }
        if let Some(n) = arg_val(&args, "--bench-head").and_then(|v| v.parse::<u32>().ok()) {
            bench_head(&gpu, &chain, n.max(1))?;
            return Ok(());
        }
        if let Some(n) = arg_val(&args, "--bench-head2").and_then(|v| v.parse::<u32>().ok()) {
            bench_head2(&gpu, &chain, n.max(1))?;
            return Ok(());
        }
        if flag(&args, "--bench-all") {
            bench_visits(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, &head,
                &g, t_embd, &tok_norm, eps, &doc_ids, ctx)?;
            bench_cum(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, &head,
                &g, t_embd, &tok_norm, eps, &doc_ids, ctx)?;
            bench_rpt(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, &head,
                &g, t_embd, &tok_norm, eps, &doc_ids, ctx)?;
            bench_ffn(&gpu, &chain, &bank, 12)?;
            return Ok(());
        }
        if flag(&args, "--bench-cum") {
            bench_cum(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, &head,
                &g, t_embd, &tok_norm, eps, &doc_ids, ctx)?;
            return Ok(());
        }
        if flag(&args, "--bench-rpt") {
            bench_rpt(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, &head,
                &g, t_embd, &tok_norm, eps, &doc_ids, ctx)?;
            return Ok(());
        }
        if let Some(n) = arg_val(&args, "--bench-ffn").and_then(|v| v.parse::<u32>().ok()) {
            bench_ffn(&gpu, &chain, &bank, n.max(1))?;
            return Ok(());
        }
        if flag(&args, "--bench-vseg") {
            bench_vseg(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, &doc_ids, ctx)?;
            return Ok(());
        }
        if flag(&args, "--bench-visits") {
            bench_visits(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, &head,
                &g, t_embd, &tok_norm, eps, &doc_ids, ctx)?;
            return Ok(());
        }
        if flag(&args, "--bench-attn2") {
            bench_attn2(&gpu, &chain, &attn2, ctx)?;
            return Ok(());
        }
        let alloc = gpu::ALLOCATED.load(std::sync::atomic::Ordering::Relaxed) as f64;
        eprintln!("  allocated {:.2} GB total; host store {:.2} GB; device-local ~{:.2} GB",
            alloc / 1e9, bank.host_bytes as f64 / 1e9, (alloc - bank.host_bytes as f64) / 1e9);

        if session_mode {
            // ---------------------------------------------------------------
            // Persistent session: the checkpoint and the KV stay resident; each
            // turn appends only its prompt + answer tokens. Protocol:
            //   TURN <id> <decode_n> <nbytes>\n<utf8 prompt bytes>\n
            //   QUIT\n
            // stdout: BEGIN <id> / text / END <id> / APPEND <id> <ids> /
            //         METRICS <id> turn_ms=... ttft_ms=... ...
            // ---------------------------------------------------------------
            use std::io::{BufRead as _, Read as _, Write as _};
            let cv = chat::Vocab::load(&path)?;
            let st = chat::SpecialTokens::from_vocab(&cv).map_err(|x| anyhow::anyhow!(x))?;
            let mut pos = ctx;
            let mut tp = TokPipe::new(&gpu, chain.head.as_ref().unwrap().n_unpadded as usize)?;
            let mut rng = seed;
            let mut recent: Vec<u32> = Vec::new();
            let mut stream = detok.take();
            let mut turn_no = 0usize;
            let mut transcript = String::new();
            transcript.push_str("# serve-500k session transcript\n\n");
            transcript.push_str(&format!("- checkpoint `{}` tag `{}`, document {ctx} tokens\n", ckpt_dir.display(), ckpt_tag));
            transcript.push_str(&format!("- max_keys {max_keys}, sampler: {}\n\n",
                if temp > 0.0 { format!("temp {temp} top_p {top_p} seed {seed:#x}") } else { "greedy (temp 0)".to_string() }));
            let mut jsonl = String::new();
            let stdin = std::io::stdin();
            let mut sin = std::io::BufReader::new(stdin.lock());
            let stdout = std::io::stdout();
            let mut sout = std::io::BufWriter::new(stdout.lock());
            loop {
                let mut header = String::new();
                if sin.read_line(&mut header)? == 0 { break; }
                let header = header.trim();
                if header.is_empty() { continue; }
                if header == "QUIT" { break; }
                let parts: Vec<&str> = header.split_whitespace().collect();
                if parts.len() < 4 || parts[0] != "TURN" {
                    bail!("session: bad header {header:?} (want TURN id decode_n nbytes)");
                }
                let id = parts[1].to_string();
                let turn_decode: usize = parts[2].parse()
                    .map_err(|e| anyhow::anyhow!("session decode_n: {e}"))?;
                let nbytes: usize = parts[3].parse()
                    .map_err(|e| anyhow::anyhow!("session nbytes: {e}"))?;
                let mut buf = vec![0u8; nbytes];
                sin.read_exact(&mut buf)?;
                let mut nl = [0u8; 1];
                let _ = sin.read_exact(&mut nl);
                let text = String::from_utf8(buf).map_err(|e| anyhow::anyhow!("session utf8: {e}"))?;

                // The first turn closes the document's open user message. Later
                // turns follow the assistant's <|content_model_end_sampling|>.
                let mut ids: Vec<u32> = Vec::new();
                if turn_no == 0 { ids.push(st.end_message); }
                ids.push(st.message_user);
                ids.push(st.content_text);
                ids.extend(cv.encode(&text));
                ids.push(st.end_message);
                ids.push(st.message_model);
                ids.push(st.content_thinking);

                let base_pos = pos;
                let total_steps = ids.len() + turn_decode;
                eprintln!("\n== session turn {n}: id {id}, {} prompt tok, pos {base_pos}, decode {turn_decode} ==",
                    ids.len(), n = turn_no + 1);
                writeln!(sout, "PROMPT {id} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))?;
                sout.flush()?;
                let t_start = Instant::now();
                let mut kv_end = base_pos;
                let xs = load_x_ids(&g, t_embd, &tok_norm, &[ids[0]], eps)?;
                tp.prepare(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, None, None, &head,
                    base_pos, base_pos, attn_mode, None, 0)?;
                tp.commit(&gpu, &xs)?;
                kv_end += 1;
                let mut out_ids: Vec<u32> = Vec::new();
                let mut append_ids: Vec<u32> = Vec::new();
                let mut text_out = String::new();
                let mut dec_ms: Vec<f64> = Vec::new();
                let mut ttft = 0.0f64;
                let mut t_dec = Instant::now();
                let mut answer_started = think_budget == 0;
                let mut last_out = 0u32;
                let mut stopped = false;
                for step in 0..total_steps {
                    let next = step + 1;
                    if next < total_steps {
                        tp.prepare(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, None, None, &head,
                            base_pos + next, base_pos + next, attn_mode, None, 0)?;
                    }
                    let (argmax, lg, _cnt, _rec, wall) = tp.wait(&gpu)?;
                    let mut out = if temp > 0.0 && step >= ids.len() - 1 {
                        sample_logits(&lg, &mut rng, &mut recent, temp, top_p)
                    } else { argmax };
                    if think_budget > 0 && step >= ids.len() - 1 {
                        let k = step - (ids.len() - 1);
                        if k >= think_budget && k < think_budget + 3 {
                            out = force3[k - think_budget];
                            if k == think_budget + 2 { answer_started = true; }
                        }
                    }
                    last_out = out;
                    if step == ids.len() - 1 {
                        ttft = t_start.elapsed().as_secs_f64() * 1e3;
                        out_ids.push(out);
                        if let Some(d) = stream.as_mut() { text_out.push_str(&d.push(out)); }
                        t_dec = Instant::now();
                    } else if step > ids.len() - 1 {
                        if step < total_steps - 1 {
                            out_ids.push(out);
                            dec_ms.push(wall);
                            if let Some(d) = stream.as_mut() { text_out.push_str(&d.push(out)); }
                        }
                    }
                    let is_stop = out == st.model_end_sampling
                        || (out == st.end_message && answer_started);
                    if is_stop {
                        // The stop token was sampled but not committed yet. It
                        // is part of this turn's KV; close the assistant turn
                        // with <|content_model_end_sampling|> if the model did
                        // not emit it itself.
                        let xs = load_x_ids(&g, t_embd, &tok_norm, &[out], eps)?;
                        if next < total_steps {
                            tp.commit(&gpu, &xs)?;
                        } else {
                            tp.prepare(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, None, None, &head,
                                kv_end, kv_end, attn_mode, None, 0)?;
                            tp.commit(&gpu, &xs)?;
                        }
                        kv_end += 1;
                        append_ids.push(out);
                        let already_pushed = step < total_steps - 1;
                        if out != st.model_end_sampling && !already_pushed {
                            out_ids.push(out);
                            if let Some(d) = stream.as_mut() { text_out.push_str(&d.push(out)); }
                        }
                        if out != st.model_end_sampling {
                            let xs2 = load_x_ids(&g, t_embd, &tok_norm, &[st.model_end_sampling], eps)?;
                            tp.prepare(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, None, None, &head,
                                kv_end, kv_end, attn_mode, None, 0)?;
                            tp.commit(&gpu, &xs2)?;
                            kv_end += 1;
                            append_ids.push(st.model_end_sampling);
                        }
                        let _ = tp.wait(&gpu)?;
                        stopped = true;
                        break;
                    }
                    if next < total_steps {
                        let next_in = if next < ids.len() { ids[next] } else { out };
                        if next >= ids.len() { append_ids.push(out); }
                        let xs = load_x_ids(&g, t_embd, &tok_norm, &[next_in], eps)?;
                        tp.commit(&gpu, &xs)?;
                        kv_end += 1;
                    }
                }
                if !stopped {
                    // Budget exhausted: the last sampled token is still the
                    // model's next token, so commit it and force a clean close.
                    let xs = load_x_ids(&g, t_embd, &tok_norm, &[last_out], eps)?;
                    tp.prepare(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, None, None, &head,
                        kv_end, kv_end, attn_mode, None, 0)?;
                    tp.commit(&gpu, &xs)?;
                    kv_end += 1;
                    append_ids.push(last_out);
                    // Drain before the third commit reuses this x0h buffer.
                    let _ = tp.wait(&gpu)?;
                    for &t in &[st.end_message, st.model_end_sampling] {
                        let xs = load_x_ids(&g, t_embd, &tok_norm, &[t], eps)?;
                        tp.prepare(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, None, None, &head,
                            kv_end, kv_end, attn_mode, None, 0)?;
                        tp.commit(&gpu, &xs)?;
                        kv_end += 1;
                        append_ids.push(t);
                    }
                    let _ = tp.wait(&gpu)?;
                }
                if let Some(d) = stream.as_mut() {
                    text_out.push_str(&d.flush());
                }
                let turn_ms = t_start.elapsed().as_secs_f64() * 1e3;
                let dec_s = t_dec.elapsed().as_secs_f64();
                let ntok = out_ids.len();
                let tok_s = if ntok > 1 && dec_s > 1e-9 { (ntok - 1) as f64 / dec_s } else { 0.0 };
                pos = kv_end;
                eprintln!("  session turn {id}: turn {turn_ms:.0} ms, TTFT {ttft:.0} ms, {ntok} tok, {tok_s:.2} tok/s, pos {pos}");

                writeln!(sout, "BEGIN {id}")?;
                write!(sout, "{text_out}")?;
                if !text_out.ends_with('\n') { writeln!(sout)?; }
                writeln!(sout, "END {id}")?;
                writeln!(sout, "APPEND {id} {}", append_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))?;
                writeln!(sout, "ANSWER {id} {}", out_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))?;
                writeln!(sout, "METRICS {id} turn_ms={turn_ms:.1} ttft_ms={ttft:.1} decode_s={dec_s:.3} tok_s={tok_s:.3} ntok={ntok} prompt_tok={} pos={pos}",
                    ids.len())?;
                sout.flush()?;

                transcript.push_str(&format!("## {id}\n\n```\n{}\n```\n\n", text_out.trim()));
                transcript.push_str(&format!("- prompt {} tok, answer {ntok}; TTFT {ttft:.0} ms, turn {turn_ms:.0} ms\n", ids.len()));
                transcript.push_str(&format!("- decode {dec_s:.2} s = {tok_s:.2} tok/s; p50 {:.0} ms, p95 {:.0} ms; KV end {pos}\n\n",
                    pct(&dec_ms, 0.5), pct(&dec_ms, 0.95)));
                jsonl.push_str(&format!(
                    "{{\"q\":\"{}\",\"answer_ids\":[{}],\"append_ids\":[{}],\"prompt_tokens\":{},\"answer_tokens\":{},\"ttft_ms\":{:.1},\"turn_ms\":{:.1},\"decode_s\":{:.3},\"tok_s\":{:.3},\"p50_ms\":{:.1},\"p95_ms\":{:.1},\"pos\":{}}}\n",
                    id, out_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
                    append_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
                    ids.len(), ntok, ttft, turn_ms, dec_s, tok_s,
                    pct(&dec_ms, 0.5), pct(&dec_ms, 0.95), pos));
                turn_no += 1;
            }
            fs::write(&out_path, transcript)?;
            fs::write(&jsonl_path, jsonl)?;
            eprintln!("session transcript: {}", out_path.display());
            return Ok(());
        }

        if let Some(p) = out_path.parent() { fs::create_dir_all(p)?; }
        if let Some(p) = jsonl_path.parent() { fs::create_dir_all(p)?; }
        let mut transcript = String::new();
        transcript.push_str("# serve-500k transcript — 4 GiB GPU expert bank\n\n");
        transcript.push_str(&format!("- model: `{path}`\n- checkpoint: `{}` tag `{}`, document {ctx} tokens\n", ckpt_dir.display(), ckpt_tag));
        transcript.push_str(&format!("- max_keys {max_keys}, decode {decode_n}, sampler: {}\n- fast attention: {}\n\n",
            if temp > 0.0 { format!("temp {temp} top_p {top_p} seed {seed:#x} (sampled)") } else { "greedy (temp 0)".to_string() },
            fast_report));
        let mut jsonl = String::new();
        let mut pos = ctx;
        let mut token_idx = 0usize;
        let mut stream = detok;
        let mut rng: u64 = seed;
        let mut recent: Vec<u32> = Vec::new();
        let logits_hash = flag(&args, "--logits-hash");
        use std::io::Write as _;
        let mut trace_w: Option<std::io::BufWriter<fs::File>> = match &trace_path {
            Some(p) => {
                if let Some(d) = p.parent() { fs::create_dir_all(d)?; }
                let mut w = std::io::BufWriter::new(fs::File::create(p)?);
                writeln!(w, "# serve-500k route trace: token visit layer pass expert0..expert7")?;
                writeln!(w, "# checkpoint {ckpt_tag} ctx {ctx} sampler temp {temp} top_p {top_p} decode {decode_n}")?;
                Some(w)
            }
            None => None,
        };

        for (qi, q) in questions.iter().enumerate() {
            pos = ctx;
            // The question region [ctx, ...) is rewritten by every question, so
            // the sketch over it is stale from the previous one.
            if let Some(s) = sel.as_deref() { s.invalidate(ctx); }
            let kv_before = pos as u64 * (4 * NKV as u64 * 80);
            eprintln!("\n== q{}/{} {}: {} ({} tokens, pos {pos}) ==", qi + 1, questions.len(), q.id, q.text, q.ids.len());
            let base_pos = pos;
            let base_tok = token_idx;
            let total_steps = q.ids.len() + decode_n; // q prefill + decode + flush
            let mut tp = TokPipe::new(&gpu, chain.head.as_ref().unwrap().n_unpadded as usize)?;
            let mut ctot = [0u64; 4];
            let mut dtot = [0u64; 4];
            let mut dfwd = 0u64;
            let t_start = Instant::now();
            let mut first = 0u32;
            let mut ttft = 0.0f64;
            let mut out_ids: Vec<u32> = Vec::new();
            let mut text = String::new();
            let mut t_dec = Instant::now();
            let mut dec_ms: Vec<f64> = Vec::new();
            let mut dec_wall = 0.0f64;
            {
                let xs = load_x_ids(&g, t_embd, &tok_norm, &[q.ids[0]], eps)?;
                tp.prepare(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, sel.as_deref(), qd.as_ref(), &head,
                    base_pos, base_tok, attn_mode, None, 0)?;
                if flag(&args, "--count-commands") {
                    use std::sync::atomic::Ordering as CO;
                    eprintln!("count-commands/token (mode {attn_mode}): dispatch {} barrier {} skipped-empty {} copy {}",
                        TOK_DIS.load(CO::Relaxed), TOK_BAR.load(CO::Relaxed),
                        TOK_BAR_SKIP.load(CO::Relaxed), TOK_COPY.load(CO::Relaxed));
                    return Ok(());
                }
                tp.commit(&gpu, &xs)?;
            }
            for step in 0..total_steps {
                let next = step + 1;
                let h2d_at_step = gpu::h2d();
                let d2h_at_step = gpu::d2h();
                let h2dc_at_step = gpu::h2d_copy();
                let d2hc_at_step = gpu::d2h_copy();
                if next < total_steps {
                    tp.prepare(&gpu, &chain, &bank, &vps, &p_fast, &p_comb, &attn2, sel.as_deref(), qd.as_ref(), &head,
                        base_pos + next, base_tok + next, attn_mode, None, 0)?;
                }
                let (argmax, lg, cnt, rec, wall) = tp.wait(&gpu)?;
                if let (Some(q), Some(f)) = (qd.as_ref(), qd_file.as_mut()) {
                    if qd_tok < qd_max {
                        let b = gpu.download(&q.buf, q.bytes())?;
                        f.write_all(&b)?;
                        qd_tok += 1;
                    }
                }
                if flag(&args, "--h2d-report") {
                    let now = gpu::h2d();
                    eprintln!("  h2d step {step}: upload +{} bytes in {} calls (cumulative {} bytes), host-src cmd_copy +{} bytes, host-dst cmd_copy +{} bytes, d2h +{} bytes",
                        now.0 - h2d_at_step.0, now.1 - h2d_at_step.1, now.0,
                        gpu::h2d_copy() - h2dc_at_step, gpu::d2h_copy() - d2hc_at_step,
                        gpu::d2h() - d2h_at_step);
                }
                if let Some(tw) = trace_w.as_mut() {
                    let tb = map_read(&gpu, &bank.trace, chain.visits.len() * 8 * 4)?;
                    let ids: Vec<u32> = tb.chunks_exact(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                    let gt = base_tok + step;
                    writeln!(tw, "# t {gt} q {qi} step {step} pos {} np {}", base_pos + step, q.ids.len())?;
                    for vi in 0..chain.visits.len() {
                        let v = &chain.visits[vi];
                        write!(tw, "{gt} {vi} {} {} ", v.phys, v.pass)?;
                        for k in 0..8 {
                            if k > 0 { write!(tw, " ")?; }
                            write!(tw, "{}", ids[vi * 8 + k])?;
                        }
                        writeln!(tw)?;
                    }
                    tw.flush()?;
                }
                if step == 0 {
                    if let Some(h) = chain.head.as_ref() {
                        let raw = h.raw_logits(&gpu)?;
                        let fin = h.finaln_dump(&gpu)?;
                        let nn = raw.iter().filter(|v| !v.is_finite()).count();
                        let fnn = fin.iter().filter(|v| !v.is_finite()).count();
                        eprintln!("serve step0: logits nan={nn}/{} finaln nan={fnn}/2304 argmax={argmax}",
                            raw.len());
                    }
                    if let Ok(pref) = std::env::var("INKLING_VISDUMP") {
                        let all = gpu.download(&head.vis_prev, head.vis_prev.size)?;
                        for vi in 0..chain.visits.len() {
                            let off = vi * 9216;
                            let _ = fs::write(format!("{pref}.v{vi:02}.prev.f32"), &all[off..off + 9216]);
                        }
                        eprintln!("  dumped {} per-visit prev rows to {pref}.v*.prev.f32", chain.visits.len());
                    }
                }
                if let Some(p) = dump_prefix.as_ref() {
                    if step < dump_steps {
                        if let Some(h) = chain.head.as_ref() {
                            let capped = h.logits(&gpu)?;
                            let raw = h.raw_logits(&gpu)?;
                            let fin = h.finaln_dump(&gpu)?;
                            let st = gpu.download(&head.states, head.states.size)?;
                            fs::write(format!("{p}.step{step}.logits.f32"), f32_bytes(&capped))?;
                            fs::write(format!("{p}.step{step}.raw.f32"), f32_bytes(&raw))?;
                            fs::write(format!("{p}.step{step}.finaln.f32"), f32_bytes(&fin))?;
                            fs::write(format!("{p}.step{step}.states.f32"), &st)?;
                            eprintln!("  dumped step {step} logits/raw/finaln/states to {p}.step{step}.*");
                        }
                    }
                }
                if logits_hash {
                    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                    for &x in &lg {
                        h ^= x.to_bits() as u64;
                        h = h.wrapping_mul(0x100_0000_01b3);
                    }
                    eprintln!("  logits-hash step {step} {h:016x} argmax {argmax}");
                }
                let mut out = if temp > 0.0 && step >= q.ids.len() - 1 {
                    sample_logits(&lg, &mut rng, &mut recent, temp, top_p)
                } else { argmax };
                if think_budget > 0 && step >= q.ids.len() - 1 {
                    let k = step - (q.ids.len() - 1);
                    if k >= think_budget && k < think_budget + 3 {
                        out = force3[k - think_budget];
                        if k == think_budget {
                            eprintln!("  forced end-of-thinking at {think_budget} tokens: {:?}", force3);
                        }
                    }
                }
                for k in 0..4 { ctot[k] += cnt[k] as u64; }
                if step + 1 >= q.ids.len() {
                    for k in 0..4 { dtot[k] += cnt[k] as u64; }
                    dfwd += 1;
                }
                if step == q.ids.len() - 1 {
                    first = out;
                    ttft = t_start.elapsed().as_secs_f64() * 1e3;
                    out_ids.push(first);
                    if let Some(d) = stream.as_mut() {
                        let piece = d.push(first); print!("{piece}");
                        use std::io::Write as _; let _ = std::io::stdout().flush();
                        text.push_str(&piece);
                    } else { println!("TOKEN {first}"); }
                    eprintln!("  question prefill {} tok: TTFT {:.0} ms, first answer tok {first}",
                        q.ids.len(), ttft);
                    t_dec = Instant::now();
                } else if step > q.ids.len() - 1 {
                    if step < total_steps - 1 {
                        out_ids.push(out);
                        dec_ms.push(wall);
                        if let Some(d) = stream.as_mut() {
                            let piece = d.push(out); print!("{piece}");
                            use std::io::Write as _; let _ = std::io::stdout().flush();
                            text.push_str(&piece);
                        } else { println!("TOKEN {out}"); }
                    }
                    if step % 32 == 0 || step + 1 == total_steps - 1 {
                        eprintln!("  decode {}/{decode_n}: {:.1} ms, rec {:.1} ms, {:.2} tok/s mean, cold {:.1} MB/tok",
                            out_ids.len().saturating_sub(1), wall, rec,
                            out_ids.len().saturating_sub(1) as f64 / t_dec.elapsed().as_secs_f64().max(1e-9),
                            ctot[3] as f64 * 4.0 / 1e6 / (q.ids.len() + out_ids.len()) as f64);
                    }
                    if step + 1 == total_steps - 1 { dec_wall = t_dec.elapsed().as_secs_f64(); }
                }
                if out == 200006u32 {
                    // Early EOS skips the final-step assignment above; without
                    // this the answer reports decode 0.00 s / tok_s inf.
                    if step >= q.ids.len() - 1 && dec_wall == 0.0 {
                        dec_wall = t_dec.elapsed().as_secs_f64();
                    }
                    break;
                }
                if next < total_steps {
                    let next_in = if next < q.ids.len() { q.ids[next] } else { out };
                    let xs = load_x_ids(&g, t_embd, &tok_norm, &[next_in], eps)?;
                    tp.commit(&gpu, &xs)?;
                }
            }
            pos = base_pos + total_steps;
            token_idx = base_tok + total_steps;
            if let Some(d) = stream.as_mut() {
                let piece = d.flush(); print!("{piece}");
                use std::io::Write as _; let _ = std::io::stdout().flush();
                text.push_str(&piece);
            }
            let n_dec = out_ids.len();
            let dec_s = if dec_wall.is_finite() { dec_wall } else { 0.0 };
            let tok_s = if n_dec > 1 && dec_s > 1e-9 { (n_dec - 1) as f64 / dec_s } else { 0.0 };
            let kv_after = pos as u64 * (4 * NKV as u64 * 80);
            let cold_mb = ctot[3] as f64 * 4.0 / 1e6;
            eprintln!("  answer {n_dec} tok ({:.0} decode after the first) in {dec_s:.2} s = {tok_s:.2} tok/s; p50 {:.0} ms p95 {:.0} ms",
                n_dec as f64 - 1.0, pct(&dec_ms, 0.5), pct(&dec_ms, 0.95));
            eprintln!("  commands/token: dispatch {} barrier {} (skipped empty {}) copy {}",
                TOK_DIS.load(std::sync::atomic::Ordering::Relaxed),
                TOK_BAR.load(std::sync::atomic::Ordering::Relaxed),
                TOK_BAR_SKIP.load(std::sync::atomic::Ordering::Relaxed),
                TOK_COPY.load(std::sync::atomic::Ordering::Relaxed));
            eprintln!("  cache: hits {} misses {} evictions {} cold {:.2} MB ({:.2} MB/tok)",
                ctot[0], ctot[1], ctot[2], cold_mb, cold_mb / (n_dec + q.ids.len() + 1) as f64);
            let d_cold = dtot[3] as f64 * 4.0 / 1e6;
            let d_tot = (dtot[0] + dtot[1]).max(1) as f64;
            eprintln!("  cache (answer path, {} forwards): hits {} misses {} evictions {} cold {:.2} MB ({:.2} MB/tok, hit {:.2}%)",
                dfwd, dtot[0], dtot[1], dtot[2], d_cold, d_cold / dfwd.max(1) as f64,
                100.0 * dtot[0] as f64 / d_tot);
            transcript.push_str(&format!("## {} — {}\n\n```\n{}\n```\n\n", q.id, q.text, text.trim()));
            transcript.push_str(&format!("- question {} tokens, answer {n_dec}; TTFT {ttft:.0} ms\n", q.ids.len()));
            transcript.push_str(&format!("- decode {dec_s:.2} s = {tok_s:.2} tok/s; p50 {:.0} ms, p95 {:.0} ms\n",
                pct(&dec_ms, 0.5), pct(&dec_ms, 0.95)));
            transcript.push_str(&format!("- cache: hits {}, misses {}, evictions {}, cold {:.2} MB ({:.2} MB/tok)\n",
                ctot[0], ctot[1], ctot[2], cold_mb, cold_mb / (n_dec + q.ids.len() + 1) as f64));
            transcript.push_str(&format!("- KV +{:.2} MB, end pos {pos}; allocated {:.2} GB\n\n",
                (kv_after - kv_before) as f64 / 1e6,
                gpu::ALLOCATED.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9));
            jsonl.push_str(&format!(
                "{{\"q\":\"{}\",\"answer_ids\":[{}],\"question_tokens\":{},\"answer_tokens\":{},\"ttft_ms\":{:.0},\"decode_s\":{:.3},\"tok_s\":{:.3},\"p50_ms\":{:.1},\"p95_ms\":{:.1},\"hits\":{},\"misses\":{},\"evictions\":{},\"cold_mb\":{:.2},\"pos\":{},\"dec_forwards\":{},\"dec_hits\":{},\"dec_misses\":{},\"dec_evictions\":{},\"dec_cold_mb\":{:.2},\"dec_cold_mb_tok\":{:.2},\"dec_hit_pct\":{:.3}}}\n",
                q.id, out_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
                q.ids.len(), n_dec, ttft, dec_s, tok_s, pct(&dec_ms, 0.5), pct(&dec_ms, 0.95),
                ctot[0], ctot[1], ctot[2], cold_mb, pos, dfwd, dtot[0], dtot[1], dtot[2], d_cold,
                d_cold / dfwd.max(1) as f64, 100.0 * dtot[0] as f64 / d_tot));
        }
        if let (Some(q), Some(w)) = (qd.as_ref(), qd_file.take()) {
            let mut f = w.into_inner().map_err(|e| anyhow::anyhow!("qdump flush: {e}"))?;
            if qd_tok == 0 { bail!("qdump: no tokens captured"); }
            f.seek(SeekFrom::Start(20))?;
            f.write_all(&(qd_tok as u32).to_le_bytes())?;
            f.flush()?;
            eprintln!("  qdump: {qd_tok} tokens x {} global visits = {} rows per KV head -> {} ({:.1} MB)",
                q.layers.len(), 3 * q.layers.len() * qd_tok,
                qdump_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
                (qd_tok as f64) * (q.bytes() as f64) / 1e6);
        }
        fs::write(&out_path, transcript)?;
        fs::write(&jsonl_path, jsonl)?;
        eprintln!("transcript: {}", out_path.display());
        if let Some(tag) = save_tag {
            let bytes = save_parts_ckpt(&gpu, &chain, &ckpt_dir, &tag, pos, max_keys)?;
            eprintln!("saved checkpoint {tag}: {:.2} MB (n_keys {pos})", bytes as f64 / 1e6);
        }
        Ok(())
    }

    fn save_parts_ckpt(gpu: &Gpu, chain: &Chain, dir: &Path, tag: &str, n_keys: usize, max_keys: usize) -> Result<usize> {
        let mut bytes = 0usize;
        for slot in 0..24usize {
            let l = &chain.layers[slot];
            let name = format!("kv48-{tag}-s{slot:02}.bin");
            if slot == 11 || slot == 17 {
                bytes += save_parts(gpu, dir, &name, &[&l.kcache, &l.vcache])?;
            } else {
                bytes += save_parts(gpu, dir, &name, &[&l.kcache, &l.vcache, &l.hist_k, &l.hist_v, &l.hist_post, &l.hist_ffn])?;
            }
        }
        for i in 0..24usize {
            if let Some(s) = &chain.slots[i] {
                bytes += save_parts(gpu, dir, &format!("kv48-{tag}-s{:02}.bin", 24 + i), &[&s.kc, &s.vc, &s.hk, &s.hv, &s.hp, &s.hf])?;
            }
        }
        for (k, il) in [11usize, 17].iter().enumerate() {
            let (hk, hv, hp, hf) = chain.shared_hist[k].as_ref().unwrap();
            bytes += save_parts(gpu, dir, &format!("kv48-{tag}-sh{il}.bin"), &[hk, hv, hp, hf])?;
        }
        fs::write(dir.join(format!("serve-{tag}.meta")), format!("n_keys={n_keys}\nmax_keys={max_keys}\nbasis={}\n", wht_on() as u32))?;
        Ok(bytes)
    }
}

fn main() -> anyhow::Result<()> { engine::serve_main() }




