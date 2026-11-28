# Small-memory M14 validation (fits while dwm holds several GB).
# 1) dense-diff: warp Q8_0 vs the exact old Q8_0 kernel on real GGUF rows.
# 2) kernel bench on one layer: isolated ms for Q/K/V/gate/O and the control ops.
# 3) single visit layer 12 pass 1: exercises the interleaved control chains.
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false
$root = 'C:\Users\kiash\inkling-500k'
$raw = Join-Path $root 'results\raw\m14'
$exe = Join-Path $root 'rust-engine\target\release'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'

function Assert-Free() {
    $busy = Get-Process llama-server,prefill-chain,prefill-chunk,prefill-attn -ErrorAction SilentlyContinue
    if ($busy) { Write-Host "GPU BUSY ($($busy[0].ProcessName)); not running."; exit 2 }
}

Push-Location (Join-Path $root 'rust-engine')
try {
    Assert-Free
    Write-Host '=== dense-diff (warp Q8_0 vs old) ==='
    & (Join-Path $exe 'dense-diff.exe') $model 2>&1 | Tee-Object (Join-Path $raw 'dense-diff-warps.txt') |
        Select-String -Pattern 'blk|Error'
    Assert-Free
    Write-Host '=== kernel bench layer 11 ==='
    & (Join-Path $exe 'graph48.exe') $model --bench-kernels --bench-layers 11 --bench-reps 200 2>&1 |
        Tee-Object (Join-Path $raw 'bench-kernels-warps.txt') |
        Select-String -Pattern '^---|^kernel|^(Q|K|V|R|gate|O|router|route|gate/up|down|wsum|ctrl_)'
    Assert-Free
    Write-Host '=== single visit 12:1 ==='
    & (Join-Path $exe 'graph48.exe') $model --single-visit '12:1' --states (Join-Path $root 'results\raw\m10r') 2>&1 |
        Tee-Object (Join-Path $raw 'single-12-1-warps.txt') |
        Select-String -Pattern 'single|Error'
} finally {
    Pop-Location
}
Write-Host "small validation done $(Get-Date -Format o)"
