# head-audit: one m=1 token at 16K, the output-head/dense/control split.
#
# Waits for a genuinely free card, takes the advisory gpu.lock, then runs five
# serial invocations (never two GPU jobs):
#   1. --bench-all   : 19 phase ablations + cumulative + hot slope + FFN bench
#   2. --bench-head  : head kernel cold/hot + mix/norm/softcap/argmax tail
#   3. --bench-head2 : head kernel v1/v2/v3 bitwise A/B, hot and cold
#   4. qa-base       : fixed-seed 16K QA on the banked install (target\release)
#   5. qa-fix        : same run on target-head (persistent GGUF handle only)
#
# RULE, stated before numbers:
#   - The 16K QA reference is whatever target\release scores on q16d3 at the
#     fixed seed. plan-50 Wake 8 says the historical 10/10 is not reproducible;
#     the accepted band is 6-10/10. A change must stay within 1 point.
#   - qa-fix must be answer-identical to qa-base: the gguf.rs change reads the
#     same 1,224 B row, so any answer difference voids it.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\head-audit'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Log = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Procs { (Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match 'serve-500k|prefill-chain|ffn-r4-bench|llama-server' } | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',' }
function VramGB { $s = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.CookedValue -gt 100MB } | Measure-Object -Property CookedValue -Sum; if ($s.Sum) { [math]::Round($s.Sum / 1GB, 2) } else { 0 } }

$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$ModelF16 = Join-Path $Root 'models\inkling-ptqF16.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Exe = Join-Path $Root 'rust-engine\target\release\serve-500k.exe'
$ExeFix = Join-Path $Root 'rust-engine\target-head\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Seed = '11400714819323198485'

# ---- wait for a free window: no GPU process for 20 s straight -----------------
$deadline = (Get-Date).AddMinutes(75)
$quiet = 0
while ((Get-Date) -lt $deadline) {
    if (-not (Procs)) { $quiet++ } else { $quiet = 0 }
    if ($quiet -ge 2) { break }
    Start-Sleep -Seconds 10
}
if ($quiet -lt 2) { Log 'TIMEOUT waiting for a free card'; exit 4 }
Log "free window vram $(VramGB) GB"
& pwsh -NoProfile -File (Join-Path $Root 'scripts\gpu-lock.ps1') acquire 'head-audit' 'serve-500k head/dense audit' | ForEach-Object { Log $_ }
try {
    $live = Procs
    Log "pre-run gpu procs: '$live' vram $(VramGB) GB base $(Get-Item $Exe | Select-Object -ExpandProperty LastWriteTime) fix $(Get-Item $ExeFix | Select-Object -ExpandProperty LastWriteTime)"
    if ($live) { throw "GPU busy after lock: $live" }

    $common = @('--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d3', '--ctx', '16384',
        '--plan', $Plan, '--questions', $Qs, '--skip-fast-check')

    function Run([string]$tag, [string]$exe, [string[]]$extra, [string]$model = $Model) {
        $err = Join-Path $Raw "$tag.err"
        $out = Join-Path $Raw "$tag.out"
        $argv = @($model) + $common + $extra
        Log "run $tag vram_before=$(VramGB) GB"
        $t = Get-Date
        $p = Start-Process -FilePath $exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $out -RedirectStandardError $err
        Log ("  exit {0} in {1:N1} s vram_after={2} GB" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds, (VramGB))
        if ($p.ExitCode -ne 0) { Log "  FAILED: tail of $err"; Get-Content $err -Tail 8 | ForEach-Object { Log "  $_" } }
        return $p.ExitCode
    }

    Run 'bench-all' $Exe @('--bench-all', '--decode', '64') | Out-Null
    Run 'bench-head' $Exe @('--bench-head', '20', '--decode', '2') | Out-Null
    Run 'bench-head2' $Exe @('--bench-head2', '20', '--decode', '2') | Out-Null
    Run 'qa-base' $Exe @('--decode', '320', '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0',
        '--effort', 'high', '--seed', $Seed, '--out', (Join-Path $Raw 'qa-base.txt')) | Out-Null
    Run 'qa-fix' $ExeFix @('--decode', '320', '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0',
        '--effort', 'high', '--seed', $Seed, '--out', (Join-Path $Raw 'qa-fix.txt')) | Out-Null
    Run 'qa-f16ctl' $Exe @('--decode', '320', '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0',
        '--effort', 'high', '--seed', $Seed, '--out', (Join-Path $Raw 'qa-f16ctl.txt')) $ModelF16 | Out-Null
    foreach ($tag in @('qa-base', 'qa-fix', 'qa-f16ctl')) {
        $score = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture (Join-Path $Root 'fixtures\qa-gt16k.json') --transcript (Join-Path $Raw "$tag.txt") 2>&1
        $score | Set-Content -Path (Join-Path $Raw "$tag.score.txt") -Encoding utf8
        Log "score $tag"
        $score | Where-Object { $_ -match 'score:|FAIL' } | ForEach-Object { Log "  $_" }
    }
} finally {
    & pwsh -NoProfile -File (Join-Path $Root 'scripts\gpu-lock.ps1') release 'head-audit' | ForEach-Object { Log $_ }
    Log "post-run gpu procs: '$(Procs)' vram $(VramGB) GB"
}
Log 'head-audit driver complete'
