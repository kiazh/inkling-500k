# sel-mixture-qa3: the fixed 3-seed QA protocol for --sel-gpu.
#
# Three seeds, 10 questions each, 30 samples per arm.  Dense and the selector
# run on the same binary, checkpoint (q16d1), questions, decode length and
# sampler.  The selector arm is the generated-position half of the per-visit
# choice: answer-generation positions use Sigma_q(answer).  Document positions
# are not scored by --sel-gpu in this path (prefill is dense), so no doc metric
# is loaded here.
#
# Rule fixed in advance: sel >=27/30 and within 2 of dense -> keep;
# sel <=25/30 -> off; between -> undecided.
param(
    [string[]]$Seeds = @('11400714819323198485', '2611923443488327891', '13249961062380153450'),
    [string]$SelFrac = '',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\sel-fit\mixture\qa3'
$Log = Join-Path $Root 'results\raw\sel-fit\mixture\qa3-driver.log'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('serve-500k','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48',
    'vk-bench','attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht')
function GpuBusy {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $names -contains $_.ProcessName -or $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|wht-serve$)'
    })
}
function Wait-Quiet {
    # 6 hours, and require 90 s of sustained quiet.  A one-poll gap is how the
    # 11:06 dense arm raced a sibling's next process and OOM'd at 10.21 GB.
    for ($k = 0; $k -lt 4320; $k++) {
        $g = GpuBusy
        if ($g.Count -eq 0) {
            Start-Sleep -Seconds 90
            $g2 = GpuBusy
            if ($g2.Count -eq 0) { return }
            $g = $g2
        }
        if ($k % 60 -eq 0) { Log "wait busy: $((($g | ForEach-Object { $_.ProcessName }) -join ','))" }
        Start-Sleep -Seconds 5
    }
    throw 'gpu stayed busy for 6 h'
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Fixture = Join-Path $Root 'fixtures\qa-gt16k.json'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Qdump = Join-Path $Root 'results\raw\sel-fit\qdump-16k-q16d1.bin'
$Cache = Join-Path $Root 'results\raw\sel-fit\mixture\qa3\cache-ans-prefill'
# The 16K dump is 17.3% question-prefill rows.  The QA arm is a generated-
# position selector, so fit the answer metric on generated rows only.
$PrefillSkip = (Get-Content (Join-Path $Root 'results\raw\sel-fit\mix2\q16k.prefill.txt') -Raw).Trim()
if (-not (Test-Path $Qdump)) { throw "missing $Qdump" }
# The QA arm is answer-generation only.  A stale doc dump or skip list would
# silently turn it into a mixture, so clear them in this process.
foreach ($v in 'INKLING_SEL_QDUMP_DOC', 'INKLING_SEL_QDUMP_SKIP', 'INKLING_SEL_QDUMP_SKIP_FILE',
    'INKLING_SEL_QDUMP_DOC_SKIP', 'INKLING_SEL_ALPHA') {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
$fitPresent = @(Get-ChildItem $Cache -Filter 'q16d1-16384-L5*.bin' -ErrorAction SilentlyContinue).Count -gt 0

function Run-Arm([string]$seed, [string]$name, [string[]]$extra, [hashtable]$envs) {
    $tag = "s$seed-$name"
    if ($SelFrac) { $tag = "f$($SelFrac -replace '\.','')-" + $tag }
    $out = Join-Path $Raw "$tag.txt"
    $err = Join-Path $Raw "$tag.err"
    $stdout = Join-Path $Raw "$tag.out"
    $jsonl = Join-Path $Raw "$tag.jsonl"
    $done = (Test-Path $jsonl) -and ((Get-Content $jsonl -ErrorAction SilentlyContinue).Count -ge 10)
    if (-not $Force -and $done -and (Test-Path $out) -and (Test-Path $err) -and (Select-String -Path $err -Pattern 'answer path' -Quiet)) {
        Log "skip $tag (existing complete run)"
    } else {
        $ok = $false
        for ($try = 1; $try -le 3; $try++) {
            Wait-Quiet
            Log "run $tag try $try"
            $old = @{}
            foreach ($k in $envs.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); Set-Item -Path "Env:$k" -Value $envs[$k] }
            $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d1', '--ctx', '16384',
                '--no-wht', '--plan', $Plan, '--questions', $Qs, '--decode', '320',
                '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
                '--seed', $seed, '--skip-fast-check', '--out', $out, '--jsonl', $jsonl) + $extra
            $t = Get-Date
            $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
                -RedirectStandardOutput $stdout -RedirectStandardError $err
            foreach ($k in $envs.Keys) { if ($null -eq $old[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item -Path "Env:$k" -Value $old[$k] } }
            Log ("  exit {0} in {1:N1} s" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
            if ($p.ExitCode -eq 0 -and (Test-Path $out) -and ((Get-Content $jsonl -ErrorAction SilentlyContinue).Count -ge 10)) {
                $ok = $true; break
            }
            Start-Sleep -Seconds 10
        }
        if (-not $ok) { Log "FAILED $tag after 3 tries"; return $null }
    }
    $score = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture $Fixture --transcript $out 2>&1
    $score | Set-Content -Path (Join-Path $Raw "$tag.score.txt") -Encoding utf8
    $fails = @()
    foreach ($line in $score) {
        $m = [regex]::Match($line, '^(k\d+)\s+\S+\s+FAIL')
        if ($m.Success) { $fails += $m.Groups[1].Value }
    }
    $sm = [regex]::Match(($score -join "`n"), 'score:\s*(\d+)/10')
    $n = if ($sm.Success) { [int]$sm.Groups[1].Value } else { -1 }
    $fs = if ($fails.Count) { $fails -join ',' } else { '-' }
    Log "SCORE $tag $n/10 fail=$fs"
    return [pscustomobject]@{ seed = $seed; arm = $name; score = $n; fails = $fs }
}

$rows = @()
foreach ($s in $Seeds) {
    $rows += Run-Arm $s 'dense' @() @{}
    $selExtra = @('--sel-gpu', '--sel-fit-cache', $Cache)
    if ($SelFrac) { $selExtra += @('--sel-frac', $SelFrac) }
    if (-not $fitPresent) { $selExtra += '--sel-refit'; $fitPresent = $true }
    $rows += Run-Arm $s 'sel-ans' $selExtra @{ INKLING_SEL_QDUMP = $Qdump; INKLING_SEL_QDUMP_SKIP = $PrefillSkip }
}
Log '--- summary ---'
$dense = $rows | Where-Object { $_.arm -eq 'dense' }
$sel = $rows | Where-Object { $_.arm -eq 'sel-ans' }
$ds = ($dense | Measure-Object -Property score -Sum).Sum
$ss = ($sel | Measure-Object -Property score -Sum).Sum
foreach ($r in $rows) { Log ("ROW seed={0} arm={1} score={2}/10 fail={3}" -f $r.seed, $r.arm, $r.score, $r.fails) }
Log "TOTAL dense $ds/30 | sel-ans $ss/30 | delta $($ss-$ds)"
if ($ss -ge 27 -and ($ds - $ss) -le 2) { Log 'RULE keep --sel-gpu' }
elseif ($ss -le 25) { Log 'RULE off --sel-gpu' }
else { Log 'RULE undecided' }
Log 'qa3 complete'
