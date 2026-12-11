# Qwen 250K budget profile

Use the same unpruned GGUF with 250,112 effective context on the local Windows GPU.

    pwsh -File tools/qwen-serve-budget.ps1

The existing launcher and default model files are unchanged. This is an opt-in launcher. It refuses to load a second model server. The local endpoint and existing OpenCode credential are unchanged. It warms a short synthetic request once at startup unless resuming a named session.

| Setting | Target microbatch | Expert cache | Typical use |
|---|---:|---:|---|
| Standard, default | 512 | 2,240 MiB | Balanced prefill, decode and memory margin |
| WidePrefill | 768 | 2,048 MiB | Faster tested fresh long prefill, smaller margin |
| ConservativePrefill | 256 | 2,432 MiB | Smaller graph batches |
| FastDraft | 256 | 2,432 MiB | Depth 3 for shorter drafting; do not use as long-context default |

    pwsh -File tools/qwen-serve-budget.ps1 -Action status
    pwsh -File tools/qwen-serve-budget.ps1 -Action save -Session my-project

After the server has stopped normally, resume the exact saved session:

    pwsh -File tools/qwen-serve-budget.ps1 -Session my-project

Saving/restoring is local. Cache files contain model session state and should not be committed or shared. Use an explicit session name and do not restore over an active reply.

## Measured on this Windows PC

- Standard, fresh 2,048-token code request: 5.62 s to first text, 7.51 s total, 67.21 decode tok/s. Prior warmed full-cache configuration: 7.31 s, 9.30 s, 63.76 tok/s. The token stream changed with microbatch shape; the same six fixed-answer checks passed.
- Standard, fresh 20,000 input tokens: 133.36 s to first text, 135.49 s total, 59.61 decode tok/s, 7,845.65 MiB sampled peak total dedicated GPU memory including desktop.
- WidePrefill, fresh 20,000 input tokens: 125.63 s to first text, 127.85 s total, 57.33 decode tok/s, 7,926.14 MiB sampled peak.
- An identical synthetic reply after restarting and restoring 2,022 tokens: 0.54 s to restore plus 0.53 s for the reply, versus 7.62 s forced cold after the same restart. This is reuse, not a cold-prefill speedup. Startup of the model is separate.
- The exact installed standard launch was smoke-tested at 250,112 context. Its one-time warmup took 1.15 s outside the first real request. A new 2,014-token greeting then took 5.34 s to first text and 5.55 s total.

Memory numbers are whole-adapter samples, not a cap enforced on other desktop programs. They are 250K configured capacity, not a benchmark of all 250K positions filled. Fresh 20K prefill has not yet been cut in half.
