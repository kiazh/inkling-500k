# Win 1 + Win 4 measurement pass. Waits for the card, claims it once, then runs:
#   1. baseline (clean HEAD worktree) decode 64 + per-token logits hash
#   2. this tree decode 64 + per-token logits hash   -> bit-identity + copies
#   3. this tree --bench-head 20                     -> head hot / cold
#   4. this tree --bench-rpt                         -> in-graph head slope
#
# serve-500k reads ../fixtures/prompt-500k.ids with a relative path, so every
# invocation runs from its own rust-engine directory (the documented cwd).
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Base = 'C:\Users\kiash\inkling-base'
$Raw = Join-Path $Root 'results\raw\decode'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Marker = Join-Path $Root '.gpu-owner-decode-w1'
$Log = Join-Path $Raw 'w1-driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Get-Owners {
    $names = @('prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
               'llama-server','llama-completion','llama-cli','llama-perplexity','llama-tokenize','serve-500k')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$ExeBase = Join-Path $Base 'rust-engine\target-base\release\serve-500k.exe'
$ExeNew = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$WdBase = Join-Path $Base 'rust-engine'
$WdNew = Join-Path $Root 'rust-engine'
foreach ($e in @($ExeBase, $ExeNew, $Model, $Plan, $Qs, $WdBase, $WdNew)) { if (-not (Test-Path $e)) { throw "missing $e" } }

$start = Get-Date
$quiet = 0
while ($true) {
    if ((Get-Owners).Count -eq 0) { $quiet++ } else { $quiet = 0; Log ("busy: " + ((Get-Owners | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',')) }
    if ($quiet -ge 5) { break }
    if (((Get-Date) - $start).TotalMinutes -gt 70) { throw 'GPU busy past 70 min' }
    Start-Sleep -Seconds 20
}
Set-Content -Path $Marker -Value "w1 pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker"
function Run($name, $exe, $wd, $argv) {
    $out = Join-Path $Raw "$name.out"; $err = Join-Path $Raw "$name.err"
    Log "run $name (cwd $wd)"
    $t = Get-Date
    $p = Start-Process -FilePath $exe -WorkingDirectory $wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Log ("  {0} exit {1} in {2:N1} s" -f $name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
}
try {
    Start-Sleep -Seconds 5
    $common = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
                '--plan', $Plan, '--questions', $Qs, '--decode', '64', '--temp', '0.6',
                '--top-p', '1.0', '--skip-fast-check', '--logits-hash')
    Run 'w1-base-decode' $ExeBase $WdBase ($common + @('--out', (Join-Path $Raw 'w1-base.txt'), '--jsonl', (Join-Path $Raw 'w1-base.jsonl')))
    Run 'w1-new-decode' $ExeNew $WdNew ($common + @('--out', (Join-Path $Raw 'w1-new.txt'), '--jsonl', (Join-Path $Raw 'w1-new.jsonl')))
    Run 'w1-bench-head' $ExeNew $WdNew @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
        '--plan', $Plan, '--questions', $Qs, '--skip-fast-check', '--bench-head', '20')
    Run 'w1-bench-rpt' $ExeNew $WdNew @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
        '--plan', $Plan, '--questions', $Qs, '--skip-fast-check', '--bench-rpt')
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
