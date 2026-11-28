# Hunt for a GPU window and run the two full-graph validations.
# The M4 prefill track and dwm's VRAM both fluctuate; each attempt takes ~50 s and
# fails fast (layer ~20 OOM) if a window closes. Stops as soon as both results exist.
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false
$root = 'C:\Users\kiash\inkling-500k'
$raw = Join-Path $root 'results\raw\m14'
$exe = Join-Path $root 'rust-engine\target\release\graph48.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'

function Get-DedicatedMB() {
    $v = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples |
        Where-Object { $_.CookedValue -gt 0 } | Select-Object -First 1 -ExpandProperty CookedValue
    if (-not $v) { return 0 }
    return [int]($v / 1MB)
}
function Free-Low() {
    $busy = Get-Process llama-server,prefill-chain,prefill-chunk,prefill-attn -ErrorAction SilentlyContinue
    return ((-not $busy) -and ((Get-DedicatedMB) -lt 1500))
}

Push-Location (Join-Path $root 'rust-engine')
try {
    $got1 = $false; $got4 = $false
    for ($i = 1; $i -le 40; $i++) {
        if (-not $got1) {
            if (Free-Low) {
                $out = Join-Path $raw 'final-q8warp-1key.txt'
                & $exe $model --dump (Join-Path $raw 'q8warp-final') 2>&1 | Tee-Object $out | Out-Null
                $l = Get-Content $out | Select-String -Pattern '^record|^token'
                if ($l) { Write-Host "1KEY ($(Get-Date -Format HH:mm:ss)):"; $l; $got1 = $true }
                else { Write-Host "attempt $i 1key failed (vram $(Get-DedicatedMB))" }
            }
        }
        if ($got1 -and -not $got4) {
            if (Free-Low) {
                $out = Join-Path $raw 'final-q8warp-ctx4096.txt'
                & $exe $model --ctx 4096 2>&1 | Tee-Object $out | Out-Null
                $l = Get-Content $out | Select-String -Pattern '^record|^token'
                if ($l) { Write-Host "CTX4096 ($(Get-Date -Format HH:mm:ss)):"; $l; $got4 = $true }
                else { Write-Host "attempt $i ctx failed (vram $(Get-DedicatedMB))" }
            }
        }
        if ($got1 -and $got4) { break }
        Start-Sleep -Seconds 15
    }
    if (-not ($got1 -and $got4)) { Write-Host 'hunt: incomplete' }
} finally {
    Pop-Location
}
Write-Host "hunt done $(Get-Date -Format o)"
