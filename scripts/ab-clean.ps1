# ab-clean: controlled A/B on both resources (GPU and host RAM).
#
# Why: the first P3/fused runs were invalidated by co-tenants - one died on host
# RAM at layer 12, another built its bank in 26 s against 12 s. This script
# waits until no serve/prefill process exists AND there is host RAM to spare,
# then runs paired arms with the SAME binary so everything except the flag is
# controlled.
#
#   worktree binary: m1-base (no env) vs m1-seq (INKLING_M1_SEQ=1) -> isolates P3
#   main binary:     two-pass (no flag) vs fused (--fused)       -> isolates fused
#
# Two reps each, alternating. Gate: p50 of the pair and identical answer text.
param([int]$Reps = 2, [int]$WaitMinutes = 90)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\ab-clean'
$Log = Join-Path $Raw 'driver.log'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$busyPat = '^(serve-500k|prefill-chain|prefill-chunk|prefill-gemm|prefill-attn|vk-bench|barrier-inst|attn-.*|wht-.*|graph48|llama-(cli|completion|perplexity))$'
function GpuOwners { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $busyPat }) }
function MemFree {
    $os = Get-CimInstance Win32_OperatingSystem
    [pscustomobject]@{
        commit = [math]::Round($os.FreeVirtualMemory / 1MB, 1)
        phys = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
    }
}
function Wait-Clean([int]$minutes) {
    # 30 s of CONTINUOUS quiet (six 5 s checks) plus a final re-check. The
    # 11:14 race started between a single check and Start-Process; the
    # co-tenant's Wait-Quiet only sees a live process, so both grabbed the box.
    $start = Get-Date
    $quiet = 0
    while ($true) {
        $o = GpuOwners
        $m = MemFree
        if ($o.Count -eq 0 -and $m.commit -ge 14 -and $m.phys -ge 8) {
            $quiet++
            if ($quiet -ge 6) {
                Start-Sleep -Seconds 5
                if ((GpuOwners).Count -eq 0 -and (MemFree).commit -ge 14) { return $true }
                $quiet = 0
            }
        } else {
            $quiet = 0
        }
        if (((Get-Date) - $start).TotalMinutes -gt $minutes) { return $false }
        if ($quiet -eq 0) {
            Log ("wait: owners=" + (($o | ForEach-Object { $_.ProcessName }) -join ',') + " commit=$($m.commit) phys=$($m.phys)")
        }
        Start-Sleep -Seconds 5
    }
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$WtExe = 'C:\Users\kiash\inkling-500k-wt\m1seq\rust-engine\target-serve\release\serve-500k.exe'
$MainExe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$MainWd = Join-Path $Root 'rust-engine'
$WtWd = 'C:\Users\kiash\inkling-500k-wt\m1seq\rust-engine'

$arms = @(
    @{ name = 'main-two';   exe = $MainExe; wd = $MainWd; extra = @(); envs = @{} },
    @{ name = 'main-fused'; exe = $MainExe; wd = $MainWd; extra = @('--fused'); envs = @{} },
    @{ name = 'm1-base';    exe = $WtExe;   wd = $WtWd;   extra = @(); envs = @{} },
    @{ name = 'm1-seq';     exe = $WtExe;   wd = $WtWd;   extra = @(); envs = @{ INKLING_M1_SEQ = '1' } }
)

foreach ($rep in 1..$Reps) {
    foreach ($a in $arms) {
        if (-not (Wait-Clean $WaitMinutes)) { Log "STOP: not clean before $($a.name) rep $rep"; exit 1 }
        $tag = "$($a.name)-r$rep"
        $out = Join-Path $Raw "$tag.txt"
        $err = Join-Path $Raw "$tag.err"
        $old = @{}
        foreach ($k in $a.envs.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); Set-Item -Path "Env:$k" -Value $a.envs[$k] }
        $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
            '--plan', $Plan, '--questions', $Qs, '--decode', '64', '--temp', '0', '--top-p', '1.0',
            '--skip-fast-check', '--logits-hash', '--out', $out) + $a.extra
        Log "run $tag"
        $t = Get-Date
        $p = Start-Process -FilePath $a.exe -WorkingDirectory $a.wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput (Join-Path $Raw "$tag.out") -RedirectStandardError $err
        foreach ($k in $a.envs.Keys) { if ($null -eq $old[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item -Path "Env:$k" -Value $old[$k] } }
        $secs = [math]::Round(((Get-Date) - $t).TotalSeconds, 1)
        $p50 = ''
        if (Test-Path $out) { $m2 = [regex]::Match((Get-Content $out -Raw), 'p50 (\d+) ms'); if ($m2.Success) { $p50 = $m2.Groups[1].Value } }
        Log "DONE $tag p50=$p50 ms in $secs s exit=$($p.ExitCode)"
    }
}
Log 'ab-clean complete'
