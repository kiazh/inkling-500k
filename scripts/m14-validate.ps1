if (Test-Path C:\Users\kiash\inkling-500k\.gpu-owner-m5) { Write-Host 'GPU reserved for M5'; exit 0 }
# Validate the M14 graph after a code change. Retries the marginal type-0 OOM and
# waits for dwm's dedicated VRAM to drop (it swings 0.7-4.2 GB and the graph needs ~8.7).
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false
$root = 'C:\Users\kiash\inkling-500k'
$raw = Join-Path $root 'results\raw\m14'
$exe = Join-Path $root 'rust-engine\target\release\graph48.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$tag = if ($args.Count -gt 0) { $args[0] } else { 'validate' }

function Get-DedicatedMB() {
    $v = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples |
        Where-Object { $_.CookedValue -gt 0 } | Select-Object -First 1 -ExpandProperty CookedValue
    if (-not $v) { return 0 }
    return [int]($v / 1MB)
}
function Assert-Free() {
    $busy = Get-Process llama-server,prefill-chain,prefill-chunk,prefill-attn -ErrorAction SilentlyContinue
    if ($busy) { Write-Host "GPU BUSY ($($busy[0].ProcessName)); not running."; exit 2 }
}
function Wait-LowVram([int]$limit = 2000, [int]$secs = 150) {
    $t = 0
    while ($t -lt $secs) {
        $v = Get-DedicatedMB
        if ($v -lt $limit) { return $true }
        Start-Sleep -Seconds 5; $t += 5
    }
    return $false
}

Push-Location (Join-Path $root 'rust-engine')
try {
    Write-Host "dedicated before: $(Get-DedicatedMB) MB"
    $ok = $false
    foreach ($try in 1..4) {
        Assert-Free
        if (-not (Wait-LowVram 2000 150)) { Write-Host "1key try${try}: vram still high ($(Get-DedicatedMB) MB)"; continue }
        $out = Join-Path $raw ($tag + '-1key.txt')
        & $exe $model --dump (Join-Path $raw ($tag + '-dump')) 2>&1 | Tee-Object $out | Out-Null
        $line = Get-Content $out | Select-String -Pattern '^record|^token'
        if ($line) { Write-Host "1key try${try} (vram $(Get-DedicatedMB)):"; $line; $ok = $true; break }
        Write-Host "1key try${try}: failed"
    }
    if (-not $ok) { Write-Host '1key: no result'; exit 1 }
    $ok = $false
    foreach ($try in 1..4) {
        Assert-Free
        if (-not (Wait-LowVram 2000 120)) { Write-Host "ctx try${try}: vram high"; continue }
        $out = Join-Path $raw ($tag + '-ctx4096.txt')
        & $exe $model --ctx 4096 2>&1 | Tee-Object $out | Out-Null
        $line = Get-Content $out | Select-String -Pattern '^record|^token'
        if ($line) { Write-Host "ctx4096 try${try} (vram $(Get-DedicatedMB)):"; $line; $ok = $true; break }
        Write-Host "ctx4096 try${try}: failed"
    }
    if (-not $ok) { Write-Host 'ctx4096: no result'; exit 1 }
} finally {
    Pop-Location
}
Write-Host "validate done $(Get-Date -Format o)"
