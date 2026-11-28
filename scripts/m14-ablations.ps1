# Hunt for GPU windows and re-run the five ablations on the final build.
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
    foreach ($s in 'moe','dense','attn','ctrl','head') {
        $done = $false
        for ($i = 1; $i -le 12; $i++) {
            if (-not (Free-Low)) { Start-Sleep -Seconds 15; continue }
            $out = Join-Path $raw ('abl3-' + $s + '.txt')
            & $exe $model --skip $s 2>&1 | Tee-Object $out | Out-Null
            $l = Get-Content $out | Select-String -Pattern '^record'
            if ($l) { Write-Host ($s + ' (' + (Get-Date -Format HH:mm:ss) + '): ' + $l); $done = $true; break }
            Write-Host ($s + ' attempt ' + $i + ' failed (vram ' + (Get-DedicatedMB) + ')')
        }
        if (-not $done) { Write-Host ($s + ': incomplete') }
    }
} finally {
    Pop-Location
}
Write-Host "ablations done $(Get-Date -Format o)"
