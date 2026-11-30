# Reference-query pass for Attention Matching, run once when the GPU is free.
#
# The 128K dump gives 384 reference queries per KV head against 14,660 retained keys
# (n/t = 0.026). The measured learning curve on that dump is still improving steeply
# at n = 64 fit rows, so the fit is query-starved, not method-limited. This script
# prefills the same 128K document plus ~58K tokens of continuation and dumps 2,048
# query rows from the last full ubatch, i.e. 6,144 queries per KV head, all of which
# see every key of the 128K document.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$done = Join-Path $root 'results\raw\attn-match-192k\run.done'
if (Test-Path $done) { Write-Output 'already done'; exit 0 }

# never run two GPU jobs at once: another track may own the card
$busy = Get-Process -Name llama-server, llama-cli, vk-bench, serve-500k, prefill-chain, prefill-attn, layer-test, prefill-gemm -ErrorAction SilentlyContinue
if ($busy) {
    Write-Output ("gpu busy: " + (($busy | ForEach-Object { $_.ProcessName }) -join ','))
    exit 0
}
$lock = Join-Path $root 'results\raw\attn-match-192k\started.lock'
if (Test-Path $lock) {
    $age = (Get-Date) - (Get-Item $lock).LastWriteTime
    if ($age.TotalMinutes -lt 180) { Write-Output 'already started'; exit 0 }
}
New-Item -ItemType Directory -Force -Path (Split-Path $lock) | Out-Null
Set-Content $lock (Get-Date -Format o)

Write-Output 'starting reference-query pass'
pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/attn-match-run.ps1 `
    -Tag attn-match-192k -Fixture attn-match-192k.txt -Ctx 212992 -UBatch 2048 -Batch 2048 `
    -Ncmoe 10 -DumpMinKv 190000 -Port 8097 -TimeoutMinutes 150 *>&1 |
    Tee-Object -FilePath results\raw\attn-match-192k\driver.log

if (-not (Test-Path 'results\raw\attn-match-192k\dump\meta.txt')) {
    Write-Output 'dump failed; leaving lock to expire'
    exit 1
}

# same-KV check: the first 129,280 keys must be bit identical to sparse-128k-final
$new = 'results\raw\attn-match-192k\dump\l5_k.bin'
$old = 'results\raw\sparse-128k-final\dump\k.bin'
$n = 129280 * 8 * 72
$a = [IO.File]::ReadAllBytes((Resolve-Path $new))
$b = [IO.File]::ReadAllBytes((Resolve-Path $old))
$same = $true
for ($i = 0; $i -lt $n; $i++) { if ($a[$i] -ne $b[$i]) { $same = $false; break } }
"prefix_kv_identical=$same at_byte=$i" | Set-Content results\raw\attn-match-192k\prefix-check.txt

$env:TARGET_KEYS = '129434'
$env:NROWS = '2048'
$env:CHUNK = '256'
$env:UNIONS = '0.16,0.14,0.12,0.10,0.08,0.06,0.05,0.04'
$env:PERQ_ROWS = '1024'
$env:PERQ_F = '0.04,0.05,0.06,0.08'
$env:FIT_MOD = '5'
$env:FIT_REM = '3'
rust-engine\target\release\attn-match.exe results\raw\attn-match-192k\dump results\raw\attn-match-192k *>&1 |
    Tee-Object -FilePath results\raw\attn-match-192k\analyzer.log

Set-Content $done (Get-Date -Format o)
Write-Output 'done'
