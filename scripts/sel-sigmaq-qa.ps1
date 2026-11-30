# sel-sigmaq-qa: the 16K QA gate with the Sigma_q fit, against dense on the same
# binary, same checkpoint (q16d1), same seed, same questions.
#
# The fit's reference-query dump comes from qa-gt20.tsv (20 questions disjoint
# from the gate's k01..k10), so the gate is not calibrated on its own queries.
param([int]$Retries = 4)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\sel-gpu'
$Fit = Join-Path $Root 'results\raw\sel-fit'
$Log = Join-Path $Raw 'sigmaq-qa-driver.log'
New-Item -ItemType Directory -Force -Path $Raw, $Fit | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('serve-500k','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench','attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht')
function GpuBusy { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName -or $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|wht-serve$)' }) }
function Wait-Quiet {
    for ($k = 0; $k -lt 240; $k++) {
        $g = GpuBusy
        if ($g.Count -eq 0) { return }
        if ($k % 6 -eq 0) { Log "wait busy: $(($g | ForEach-Object { $_.ProcessName }) -join ',')" }
        Start-Sleep -Seconds 5
    }
    throw 'gpu busy'
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Seed = '11400714819323198485'
$Qdump = Join-Path $Fit 'qdump-16k-q16d1.bin'
if (-not (Test-Path $Qdump)) { throw "missing $Qdump" }

function Run-Arm([string]$name, [string[]]$extra, [hashtable]$envs) {
    $out = Join-Path $Raw "qa-16k-$name.txt"
    $err = Join-Path $Raw "qa-16k-$name.err"
    $stdout = Join-Path $Raw "qa-16k-$name.out"
    $jsonl = Join-Path $Raw "qa-16k-$name.jsonl"
    for ($try = 1; $try -le $Retries; $try++) {
        Wait-Quiet
        Log "run $name try $try"
        $old = @{}
        foreach ($k in $envs.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); Set-Item -Path "Env:$k" -Value $envs[$k] }
        $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d1', '--ctx', '16384',
            '--no-wht', '--plan', $Plan, '--questions', $Qs, '--decode', '320',
            '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
            '--seed', $Seed, '--skip-fast-check', '--out', $out, '--jsonl', $jsonl) + $extra
        $t = Get-Date
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $stdout -RedirectStandardError $err
        foreach ($k in $envs.Keys) { if ($null -eq $old[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item -Path "Env:$k" -Value $old[$k] } }
        Log ("  exit {0} in {1:N1} s" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
        if ($p.ExitCode -eq 0 -and (Test-Path $out)) { break }
        Start-Sleep -Seconds 5
    }
    $score = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture (Join-Path $Root 'fixtures\qa-gt16k.json') --transcript $out 2>&1
    $score | Set-Content -Path (Join-Path $Raw "qa-16k-$name.score.txt") -Encoding utf8
    $fails = @()
    foreach ($line in $score) { $m = [regex]::Match($line, '^(k\d+)\s+\S+\s+FAIL'); if ($m.Success) { $fails += $m.Groups[1].Value } }
    $sm = [regex]::Match(($score -join "`n"), 'score:\s*(\d+)/10')
    $n = if ($sm.Success) { [int]$sm.Groups[1].Value } else { -1 }
    Log "SCORE $name $n/10 fail=$(if ($fails.Count) { $fails -join ',' } else { '-' })"
}

Run-Arm 'dense-sigmaq' @() @{}
Run-Arm 'sel-sigmaq' @('--sel-gpu', '--sel-fit-cache', (Join-Path $Fit 'qa16k'), '--sel-refit') @{ INKLING_SEL_QDUMP = $Qdump }
Log 'sigmaq-qa complete'
