# Weight-path measurement: residual decomposition + FFN bank A/B.
# Waits for a quiet GPU, claims one marker, runs the four jobs sequentially.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\weight-path'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Marker = Join-Path $Root '.gpu-owner-weightpath'
$Log = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Get-Owners {
    $names = @('prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
               'llama-server','llama-completion','llama-cli','llama-perplexity','llama-tokenize','serve-500k',
               'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
               'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
               'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test')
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
    if ($quiet -ge 5) { break }
    if (((Get-Date) - $start).TotalMinutes -gt 40) { throw 'GPU busy past 40 min' }
    Start-Sleep -Seconds 10
}
Set-Content -Path $Marker -Value "weightpath pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker"
function Run($name, $argv) {
    $out = Join-Path $Raw "$name.out"; $err = Join-Path $Raw "$name.err"
    Log "run $name"
    $t = Get-Date
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Log ("  {0} exit {1} in {2:N1} s" -f $name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
}
try {
    $common = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
                '--plan', $Plan, '--questions', $Qs, '--skip-fast-check')
    Run 'e2e-64' ($common + @('--decode', '64', '--temp', '0.6', '--top-p', '1.0', '--logits-hash',
        '--out', (Join-Path $Raw 'e2e-64.txt'), '--jsonl', (Join-Path $Raw 'e2e-64.jsonl')))
    Run 'bench-all' ($common + @('--bench-all'))
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
