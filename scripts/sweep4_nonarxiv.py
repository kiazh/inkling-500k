"""Append the non-arXiv half of sweep 4 (HF models, GitHub repos, systems blog).

Each record keeps the same schema as the arXiv harvest plus a `source` field, so
sweep4.jsonl is one auditable file.  Facts are copied from the HF API / repo
README on 2026-12-03; nothing here is inferred.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "raw" / "research" / "sweep4.jsonl"

HITS = [
    ("kv cache", 3), ("quantiz", 2), ("2-bit", 3), ("speculative", 3), ("draft", 2),
    ("acceptance", 2), ("verify", 2), ("long context", 2), ("offload", 3),
    ("moe", 2), ("expert", 1), ("persistent", 3), ("megakernel", 4),
    ("memory-bound", 3), ("bandwidth", 3), ("attention", 1), ("kernel", 1),
    ("dequant", 1), ("codebook", 2), ("gemv", 3), ("gemm", 2), ("loop", 2),
    ("mtp", 3), ("dfash", 2), ("dflash", 3), ("lora", 1), ("gguf", 1),
]


def rec(rid, title, abstract, url, query, source, date=""):
    text = (title + " " + abstract).lower()
    hits = [t for t, _ in HITS if t in text]
    return {
        "rid": rid, "base": rid, "title": title, "abstract": abstract,
        "year": "2026", "published": date, "url": url, "query": query,
        "source": source, "score": sum(w for t, w in HITS if t in text),
        "hits": hits,
    }


ROWS = [
    rec("hf:thinkingmachines/Inkling-2-Mini",
        "thinkingmachines/Inkling-2-Mini - base checkpoint, includes mtp.safetensors",
        "HF API file list on 2026-12-03: .eval_results/Inkling-2-Mini.yaml, README.md, "
        "chat_template.jinja, config.json, generation_config.json, hf_quant_config.json, "
        "model-00001-of-00001.safetensors, model.safetensors.index.json, mtp.safetensors, "
        "processor_config.json, special_tokens_map.json, tiktoken/tokenizer.model, tokenizer.json, "
        "tokenizer_config.json. 300,528 downloads, last modified 2026-11-30. The separate MTP "
        "tensor file is the acceptance source for a native draft head; our local IQ2_XXS GGUF "
        "does not contain it.",
        "https://huggingface.co/thinkingmachines/Inkling-2-Mini", "hf model card", "hf",
        "2026-11-30T22:50:10Z"),
    rec("hf:maternion/Inkling-2-Mini-DFlash2-GGUF",
        "Inkling-2-Mini-DFlash2 GGUF (BF16/Q4_K_M/Q5_K_M/Q6_K/Q8_0 draft)",
        "HF API: files Inkling-2-Mini-DFlash2-Draft-BF16.gguf, -Q4_K_M.gguf, -Q5_K_M.gguf, "
        "-Q6_K.gguf, -Q8_0.gguf, README.md. Tags llama.cpp, gguf, speculative-decoding, "
        "draft-model, dflash2, base_model incoai/Inkling-2-Mini-DFlash2. 7,899 downloads, "
        "modified 2026-12-03 11:24. This is the Q4_K_M artifact the plan assumed (~300 MB) and "
        "the fastest path to a real acceptance number without converting safetensors.",
        "https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF", "hf model card", "hf",
        "2026-12-03T11:24:44Z"),
    rec("hf:parth-thakre/Inkling-2-Mini-DFlash2-EXL3-8.0bpw",
        "Inkling-2-Mini-DFlash2 EXL3 8.0 bpw",
        "HF API: exllamav3, safetensors, qwen3, exl3, dflash2, speculative-decoding, draft-model, "
        "inkling, 8-bit; one model.safetensors + quantization_config.json. Modified 2026-12-03 "
        "15:27. An 8 bpw drafter is the quality ceiling for the block-draft acceptance A/B: if the "
        "Q4_K_M draft loses acceptance against it, the loss is the drafter's weight precision, not "
        "the head.",
        "https://huggingface.co/parth-thakre/Inkling-2-Mini-DFlash2-EXL3-8.0bpw", "hf model card",
        "hf", "2026-12-03T15:27:19Z"),
    rec("hf:Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150",
        "Inkling-2-Mini mixed BFP4/BFP8 for Tenstorrent P150, with mtp.safetensors",
        "HF API tags: tenstorrent, blackhole, p150, ttnn, bfp4, bfp8, mixed-precision, gptq, "
        "speculative-decoding, batched-inference, prefix-caching, long-context, moe. Files include "
        "checkpoint/mtp.safetensors, checkpoint/hf_quant_config.json, evidence/lmx/*.bench.json. "
        "A second independent package that ships the target's MTP head separately; confirms the "
        "head is a first-class checkpoint component, not an artifact of one repo.",
        "https://huggingface.co/Lottolabs/Inkling-2-Mini-TT-Mixed-BFP4-BFP8-P150", "hf model card",
        "hf", "2026-12-04T01:16:42Z"),
    rec("hf:jcbtc/M5-Ultra-256-CVQ-Inkling-2-Mini",
        "Inkling-2-Mini CVQ 256-entry codebook quant (g4 + vq4 tiers)",
        "HF API file list: per-layer L0_w13.g4, L0_w13.vq4, L0_w2.g4, L0_w2.vq4 and .sc/.tiers "
        "sidecars for every layer. Tags cvq, ciru-rcs, apple-silicon, m5-ultra, quantized, moe. "
        "A published 4-bit codebook quant of our exact target: a reference for what a codebook "
        "weight path costs in accuracy and how tiers/scales are laid out per layer.",
        "https://huggingface.co/jcbtc/M5-Ultra-256-CVQ-Inkling-2-Mini", "hf model card", "hf",
        "2026-12-04T00:33:01Z"),
    rec("hf:incoai/Inkling-2-Mini-DFlash2",
        "incoai/Inkling-2-Mini-DFlash2 - official block drafter for our target",
        "HF API: config.json, model.safetensors (989,975,616 B), sglang_inkling_dflash2.py, "
        "README.md, figure. 18,039 downloads, modified 2026-11-24. The vendor drafter we already "
        "have on disk at models/dflash2; listed here because the sweep must keep the acceptance "
        "source auditable.",
        "https://huggingface.co/incoai/Inkling-2-Mini-DFlash2", "hf model card", "hf",
        "2026-11-24T00:53:30Z"),
    rec("gh:dangxingyu/megakernel-zoo",
        "megakernel-zoo - model-specific megakernel engines, incl. exact speculative decode on Inkling-2-Mini",
        "GitHub README (2026-12-03), 72 stars, Apache-2.0. A megakernel runs the whole decode step "
        "as one persistent kernel: no per-operator launch, no host sync between tokens. Nine models "
        "8B-594B; steady decode 1.13-1.77x the fastest general engine on the same GPU, 2.05x with "
        "lossless model-specific storage. Track C on thinkingmachines/Inkling-2-Mini (our exact "
        "model) uses the checkpoint's own MTP draft head: 1.26 ms/token on one B200 (0.80 ms on "
        "natural text), 1.24x vLLM+DSpark, and greedy tokens exactly equal to its own "
        "one-token-per-step tokens. The evaluator checks logits against an FP64 reference at every "
        "position and checks track-C tokens for exactness. Includes mkprof (phase timings inside a "
        "persistent kernel), bitcheck.py, weights_census.py, and runs/ with each submission's "
        "source and hypothesis.",
        "https://github.com/dangxingyu/megakernel-zoo", "github megakernel", "github",
        "2026-12-03"),
    rec("gh:mirage-project/mirage",
        "Mirage / MPK - compile a model into one persistent megakernel (SM-level task graph)",
        "GitHub README, 2,650 stars, Apache-2.0, pushed 2026-12-01. MPK instantiates a persistent "
        "kernel with num_workers + schedulers matching the physical SM count; the user composes "
        "fused layers (rmsnorm_linear_layer, ...) with an explicit grid/block per task; compile() "
        "lowers the tensor program to an SM-level task graph executed by a decentralized in-kernel "
        "runtime. Reported up to 1.7x lower end-to-end latency than kernel-per-operator serving. "
        "Paper 2512.22219 is already in sweep3; the repo is the implementation path.",
        "https://github.com/mirage-project/mirage", "github persistent kernel", "github",
        "2026-12-01"),
    rec("gh:z-lab/dflash",
        "z-lab/dflash - official DFlash block-diffusion drafter",
        "GitHub README, 6,275 stars, pushed 2026-12-02. Reference implementation of the parallel "
        "block drafter family our DFlash2 head belongs to; the place to check block size, anchor "
        "handling and the accept/rollback contract before changing our k=4 verify.",
        "https://github.com/z-lab/dflash", "github dflash", "github", "2026-12-02"),
    rec("gh:tahaenasraoui-debug/qtip-cpp",
        "qtip-cpp - from-scratch QTIP trellis quantization + low-bit GEMV kernels",
        "GitHub description: C++/CUDA reproduction of QTIP (bitshift trellis quantization and "
        "low-bit GEMV kernels), based on Cornell-RelaxML/qtip. A second implementation of a trellis "
        "codebook GEMV; relevant to the weight path if a 2-bit trellis replaces our block codebook.",
        "https://github.com/tahaenasraoui-debug/qtip-cpp", "github quantized gemv", "github",
        "2026-12-01"),
    rec("gh:JayYun98/Draftfit",
        "Draftfit - train/adapt DSpark, DFlash, DFlash2, EAGLE3/4 drafts",
        "GitHub description: train and adapt speculative decoding drafts for LLM inference "
        "(DSpark, DFlash, DFlash2, EAGLE3, official EAGLE4 checkpoints), 5 stars, pushed "
        "2026-12-04. The fallback if the native MTP head and the shipped DFlash2 both miss the "
        "2.59 tokens/pass gate: it is a training path for the drafter only, not the target.",
        "https://github.com/JayYun98/Draftfit", "github draft training", "github", "2026-12-04"),
    rec("gh:inclusionAI/ASpec",
        "ASpec - high-throughput training framework for speculative decoding models",
        "GitHub description: a high-throughput training framework for speculative decoding models; "
        "60 stars, pushed 2026-12-03. Catalogue: only relevant if a drafter must be retrained.",
        "https://github.com/inclusionAI/ASpec", "github spec training", "github", "2026-12-03"),
    rec("gh:RunanywhereAI/trnrt",
        "trnrt - NKI megakernels, 1M-token context (Trainium)",
        "GitHub description: open LLM inference engine for AWS Trainium, NKI megakernels, "
        "1M-token context, OpenAI-compatible API; 1,661 stars, pushed 2026-12-02. Catalogue: the "
        "1M-context megakernel is evidence that a single persistent program can span the whole "
        "context, but NKI does not port to RDNA2.",
        "https://github.com/RunanywhereAI/trnrt", "github megakernel", "github", "2026-12-02"),
    rec("gh:Yougori/Ling-mini-2.0-Megakernel",
        "Ling-mini-2.0-Megakernel - a published model-specific megakernel weight package",
        "HF API: 592 downloads, modified 2026-11-08, tags megakernel. A weight package laid out for "
        "a single persistent-kernel engine; catalogue evidence that model-specific layout (not a "
        "general kernel) is where the megakernel speed comes from.",
        "https://huggingface.co/Yougori/Ling-mini-2.0-Megakernel", "hf megakernel", "hf",
        "2026-11-08T12:02:47Z"),
    rec("blog:dangxingyu/megakernel",
        "A Megakernel per Model - write-up and full benchmark tables",
        "Blog (dangxingyu.github.io/megakernel, 2026-11-16+, linked from megakernel-zoo). Reports "
        "per-model steady-decode engines with phase-profiled time inside one kernel, a playbook of "
        "what paid and what was a dead end, and the exactness traps (the evaluator compares logits "
        "to an FP64 reference at every position; track-C greedy tokens must equal step-by-step "
        "tokens). The playbook is the closest external analogue of our dispatch/serialization work.",
        "https://dangxingyu.github.io/megakernel/", "systems blog megakernel", "blog", "2026-11-22"),
]


def main() -> None:
    with OUT.open("a", encoding="utf-8") as f:
        for r in ROWS:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"appended {len(ROWS)} records to {OUT}")


if __name__ == "__main__":
    main()
