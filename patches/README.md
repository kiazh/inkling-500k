# Patch: Inkling compact bias graph side

`inkling-compact-bias-b12810.patch` is the reverse of the graph-side changes in upstream
commit `9cd1953046e6f5f54b339924d5dbd8733ce5411f` ("move the CUDA/HIP and Inkling 2 graph
changes out of this PR"), applied to llama.cpp `ca123ba76311290ec6ab041dd2058fed8d9f03d2`
(b12810). It restores the compact indexed relative-bias path for the Inkling 2 graph while
keeping b12810's other changes.

It is a local experiment, not a submission. Measured effect at 32K q8: prefill 23.6 ->
28.9 tok/s (+22%), decode 19.8 -> 23.0 tok/s, zero-truncation. It did not remove the
500K mask cost (3.2-5.6 GiB compute buffer, 62 splits), so it is **not promoted**; the
stock b12810 result remains the reference.

The patch touches only:

- `src/llama-graph.cpp`
- `src/llama-graph.h`
- `src/llama-kv-cache.cpp`
- `src/llama-kv-cache.h`

Build tested with MSYS2 UCRT64 GCC 15.2.0, CMake/Ninja, Vulkan 1.4.341 and shaderc 2026.1
on Windows 11. The binary is at `build/llama-patched/build-vulkan/bin/llama-server.exe`
(git-ignored).
