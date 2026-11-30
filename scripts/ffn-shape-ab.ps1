# FFN expert-GEMV workgroup-shape A/B, in-token.
# Two arms, same binary, same bank: shipped 112-row gate/up shape vs the 28-row
# shape (84 workgroups instead of 21). Measures the recorded rpt slope for the
# gu and dn phases only (INKLING_RPT_ONLY), which is the in-token rate the
# docs/weight-path.md gate is stated in.
#
# Waits for a quiet GPU, claims a marker, runs both arms, releases.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\ffn-shape'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Marker = Join-Path $Root '.gpu-owner-ffnshape'
$Log = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Get-Owners {
    $names = @('prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
               'llama-server','llama-completion','llama-cli','llama-perplexity','llama-tokenize','serve-500k',
               'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
               'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
               'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test',
               'ffn-lut-bench')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$Exe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
foreach ($e in @($Exe, $Model, $Plan, $Qs, $Wd)) { if (-not (Test-Path $e)) { throw "missing $e" } }

$start = Get-Date
$quiet = 0
while ($true) {
    if ((Get-Owners).Count -eq 0) { $quiet++ } else { $quiet = 0; Log ("busy: " + ((Get-Owners | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',')) }
    if ($quiet -ge 8) { break }
    if (((Get-Date) - $start).TotalMinutes -gt 60) { throw 'GPU busy past 60 min' }
    Start-Sleep -Seconds 10
}
Set-Content -Path $Marker -Value "ffnshape pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker"
function Run($name, $argv, $envs) {
    $out = Join-Path $Raw "$name.out"; $err = Join-Path $Raw "$name.err"
    Log "run $name  env $envs"
    $t = Get-Date
    foreach ($k in $envs.Keys) { Set-Item -Path "env:$k" -Value $envs[$k] }
    $env:INKLING_RPT_ONLY = 'gu,dn'
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    foreach ($k in $envs.Keys) { Remove-Item -Path "env:$k" -ErrorAction SilentlyContinue }
    Remove-Item -Path env:INKLING_RPT_ONLY -ErrorAction SilentlyContinue
    Log ("  {0} exit {1} in {2:N1} s" -f $name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
}
try {
    $common = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
                '--plan', $Plan, '--questions', $Qs, '--skip-fast-check', '--bench-rpt')
    Run 'rpt-shape112' $common @{ 'INKLING_GU_S112' = '1' }
    Run 'rpt-shape28'  $common @{}
    $e2e = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
             '--plan', $Plan, '--questions', $Qs, '--skip-fast-check',
             '--decode', '64', '--temp', '0.6', '--top-p', '1.0', '--logits-hash')
    Run 'e2e-shape112' ($e2e + @('--out', (Join-Path $Raw 'e2e-shape112.txt'),
        '--jsonl', (Join-Path $Raw 'e2e-shape112.jsonl'))) @{ 'INKLING_GU_S112' = '1' }
    Run 'e2e-shape28' ($e2e + @('--out', (Join-Path $Raw 'e2e-shape28.txt'),
        '--jsonl', (Join-Path $Raw 'e2e-shape28.jsonl'))) @{}
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
