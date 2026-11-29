# M17 hunt: control-fusion numeric diff first (small), then the full graph when VRAM allows.
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false
$root = 'C:\Users\kiash\inkling-500k'
$raw = Join-Path $root 'results\raw\m17'
$exe = Join-Path $root 'rust-engine\target\release'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
New-Item -ItemType Directory -Force $raw | Out-Null

function Get-Vram() {
    $v = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples |
        Where-Object { $_.CookedValue -gt 0 } | Select-Object -First 1 -ExpandProperty CookedValue
    if (-not $v) { return 0 }
    return [int]($v / 1MB)
}
function Free() { return (-not (Get-Process llama-server,prefill-chain,prefill-chunk,prefill-attn -ErrorAction SilentlyContinue)) }

Push-Location (Join-Path $root 'rust-engine')
try {
    $gotDiff = $false
    $gotKey = $false
    $gotCtx = $false
    for ($i = 1; $i -le 60; $i++) {
        if (-not $gotDiff -and (Free)) {
            $out = Join-Path $raw 'ctrl-diff.txt'
            & (Join-Path $exe 'ctrl-diff.exe') 2>&1 | Tee-Object $out | Out-Null
            $l = Get-Content $out | Select-String -Pattern 'old-vs-fused'
            if ($l) { Write-Host "DIFF ($(Get-Date -Format HH:mm:ss)): $l"; $gotDiff = $true }
        }
        if ($gotDiff -and -not $gotKey -and (Free) -and ((Get-Vram) -lt 1800)) {
            $out = Join-Path $raw 'm17-1key.txt'
            & (Join-Path $exe 'graph48.exe') $model --dump (Join-Path $raw 'm17-dump') 2>&1 | Tee-Object $out | Out-Null
            $l = Get-Content $out | Select-String -Pattern '^record|^token'
            if ($l) { Write-Host "1KEY ($(Get-Date -Format HH:mm:ss)):"; $l; $gotKey = $true }
            else { Write-Host "1key attempt $i failed (vram $(Get-Vram))" }
        }
        if ($gotKey -and -not $gotCtx -and (Free) -and ((Get-Vram) -lt 1800)) {
            $out = Join-Path $raw 'm17-ctx4096.txt'
            & (Join-Path $exe 'graph48.exe') $model --ctx 4096 2>&1 | Tee-Object $out | Out-Null
            $l = Get-Content $out | Select-String -Pattern '^record|^token'
            if ($l) { Write-Host "CTX ($(Get-Date -Format HH:mm:ss)):"; $l; $gotCtx = $true }
            else { Write-Host "ctx attempt $i failed (vram $(Get-Vram))" }
        }
        if ($gotDiff -and $gotKey -and $gotCtx) { break }
        Start-Sleep -Seconds 15
    }
} finally {
    Pop-Location
}
Write-Host "m17 hunt done $(Get-Date -Format o)"
