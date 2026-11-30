# sel-mix-qa3: the 3-seed, 30-sample QA gate at 16K.
#
# Rule fixed before the run:
#   >= 27/30 and within 2 questions of dense -> keep --sel-gpu on
#   <= 25/30                                   -> keep it off
#   otherwise                                  -> undecided
#
# Arms: dense, and --sel-gpu with Sigma_q fitted on GENERATED positions only
# (the 670 per-question prompt tokens are excluded from the fit). The fit
# questions (qa-gt20) are disjoint from the gate (k01..k10), so a fit that
# uses every generated token still does not see a gate query.
#
# One GPU job at a time; waits for a quiet window, never kills a co-tenant.
param([string]$Tag = 'qa3', [int]$Retries = 2, [int]$WaitMinutes = 360)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\sel-mix'
$Qa = Join-Path $Raw $Tag
$Log = Join-Path $Raw "$Tag-driver.log"
New-Item -ItemType Directory -Force -Path $Qa | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('serve-500k','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench','attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht')
function GpuBusy { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName -or $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|wht-serve$)' }) }
function Wait-Quiet {
    $n = [int]($WaitMinutes * 12)
    for ($k = 0; $k -lt $n; $k++) {
        $g = GpuBusy
        if ($g.Count -eq 0) { return $true }
        if ($k % 60 -eq 0) { Log "wait busy: $(($g | ForEach-Object { $_.ProcessName }) -join ',')" }
        Start-Sleep -Seconds 5
    }
    Log "BLOCKED: GPU busy for $WaitMinutes minutes; no run started"
    return $false
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Fixture = Join-Path $Root 'fixtures\qa-gt16k.json'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Qdump = Join-Path $Root 'results\raw\sel-fit\qdump-16k-q16d1.bin'
$Skip = Get-Content (Join-Path $Root 'results\raw\sel-fit\mix2\q16k.prefill.txt') -Raw
$Seeds = @('11400714819323198485', '2611923443488327891', '13249961062380153450')
$Jsonl = Join-Path $Qa 'results.jsonl'

$done = @{}
if (Test-Path $Jsonl) {
    foreach ($line in Get-Content $Jsonl) {
        if (-not $line.Trim()) { continue }
        try { $r = $line | ConvertFrom-Json; if ($null -ne $r.score) { $done["$($r.arm)|$($r.seed)"] = $true } } catch {}
    }
}
$firstSel = -not ($done.Keys | Where-Object { $_ -like 'sel-ans|*' })

function Run-Arm([string]$arm, [string]$seed, [hashtable]$envs, [string[]]$extra, [bool]$refit) {
    $out = Join-Path $Qa "$arm-seed$seed.txt"
    $runLog = Join-Path $Qa "$arm-seed$seed.log"
    $jsonl = Join-Path $Qa "$arm-seed$seed.jsonl"
    for ($try = 1; $try -le $Retries; $try++) {
        if (-not (Wait-Quiet)) { Log "ABORT $arm seed ${seed}: no quiet window"; return }
        Log "run $arm seed $seed try $try"
        $old = @{}
        foreach ($k in $envs.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); Set-Item -Path "Env:$k" -Value $envs[$k] }
        $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d1', '--ctx', '16384',
            '--no-wht', '--plan', $Plan, '--questions', $Qs, '--decode', '320',
            '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
            '--seed', $seed, '--skip-fast-check', '--out', $out, '--jsonl', $jsonl) + $extra
        $t0 = Get-Date
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput (Join-Path $Qa "$arm-seed$seed.out") -RedirectStandardError $runLog
        foreach ($k in $envs.Keys) { if ($null -eq $old[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item -Path "Env:$k" -Value $old[$k] } }
        $dt = ((Get-Date) - $t0).TotalSeconds
        Log ("  exit {0} in {1:N0} s" -f $p.ExitCode, $dt)
        if ($p.ExitCode -ne 0 -or -not (Test-Path $out)) { Start-Sleep -Seconds 5; continue }
        $score = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture $Fixture --transcript $out 2>&1
        $score | Set-Content -Path (Join-Path $Qa "$arm-seed$seed.score.txt") -Encoding utf8
        $fails = @()
        foreach ($line in $score) { $m = [regex]::Match($line, '^(k\d+)\s+\S+\s+FAIL'); if ($m.Success) { $fails += $m.Groups[1].Value } }
        $sm = [regex]::Match(($score -join "`n"), 'score:\s*(\d+)/10')
        $n = if ($sm.Success) { [int]$sm.Groups[1].Value } else { -1 }
        $row = [ordered]@{ arm = $arm; seed = $seed; score = $n; fails = @($fails); secs = [math]::Round($dt, 0); when = (Get-Date -Format o) }
        ($row | ConvertTo-Json -Compress) | Add-Content -Path $Jsonl
        Log "SCORE $arm seed $seed $n/10 fail=$(if ($fails.Count) { $fails -join ',' } else { '-' })"
        return
    }
    Log "FAILED $arm seed $seed"
}

foreach ($seed in $Seeds) {
    if (-not $done.ContainsKey("dense|$seed")) {
        Run-Arm 'dense' $seed @{} @() $false
    }
    if (-not $done.ContainsKey("sel-ans|$seed")) {
        $extra = @('--sel-gpu', '--sel-fit-cache', (Join-Path $Root 'results\raw\sel-fit\mix2\qa16k-ans-decode'))
        $refit = $false
        if ($firstSel) { $extra += '--sel-refit'; $refit = $true }
        Run-Arm 'sel-ans' $seed @{ INKLING_SEL_QDUMP = $Qdump; INKLING_SEL_QDUMP_SKIP = $Skip } $extra $refit
        if ($refit) { $firstSel = $false }
    }
}

$rows = Get-Content $Jsonl | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json }
foreach ($arm in 'dense', 'sel-ans') {
    $a = @($rows | Where-Object { $_.arm -eq $arm })
    if (-not $a.Count) { continue }
    $tot = ($a | Measure-Object score -Sum).Sum
    $fails = @($a | ForEach-Object { $_.fails } | Sort-Object -Unique)
    $per = ($a | ForEach-Object { "$($_.seed.Substring([Math]::Max(0,$_.seed.Length-6))):$($_.score)" }) -join ' '
    Log "GATE $arm total $tot/$($a.Count*10) per-seed $per union-fails $(if ($fails.Count) { $fails -join ',' } else { '-' })"
}
$d = @($rows | Where-Object { $_.arm -eq 'dense' }); $s = @($rows | Where-Object { $_.arm -eq 'sel-ans' })
if ($d.Count -and $s.Count -and $d.Count -eq $s.Count) {
    $dt = ($d | Measure-Object score -Sum).Sum; $st = ($s | Measure-Object score -Sum).Sum
    $verdict = if ($st -ge 27 -and ($dt - $st) -le 2) { 'KEEP ON' } elseif ($st -le 25) { 'KEEP OFF' } else { 'UNDECIDED' }
    Log "GATE VERDICT $verdict (dense $dt, sel $st, deficit $($dt - $st))"
}
Log "$Tag complete"
