# serve-500k one-shot runner.
#
# Waits for the M6 prefill-chain job (and any other GPU owner) to exit, waits
# for a quiet window, snapshots the c30 checkpoint to srv30 so a later M6 job
# cannot overwrite it, then runs the 4 GiB expert-bank decode once.
#
# Usage: powershell -File scripts/serve-500k-run.ps1
# It is safe to launch while the GPU is busy; it only polls processes.

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Raw = Join-Path $Root 'results\raw\serve-500k'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$WaitLog = Join-Path $Raw 'run70-wait.txt'
$LoadLog = Join-Path $Raw 'run70-load.txt'
$RunLog = Join-Path $Raw 'run70-serve.txt'
$Exe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Questions = Join-Path $Root 'fixtures\serve-500k-questions.tsv'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$CkptDir = Join-Path $Root 'results\raw\prefill-chain'

function Log-Wait($msg) {
    $line = "$(Get-Date -Format o) $msg"
    Add-Content -Path $WaitLog -Value $line
    Write-Host $line
}

function Get-GpuOwners {
    $names = @('prefill-chain', 'prefill-chunk', 'prefill-gemm', 'graph48', 'vk-bench',
               'llama-server', 'llama-cli', 'llama-perplexity', 'llama-tokenize')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}

if (-not (Test-Path $Exe)) { throw "missing $Exe" }
if (-not (Test-Path $Questions)) { throw "missing $Questions" }
if (-not (Test-Path $Plan)) { throw "missing $Plan" }

Log-Wait "waiting for the GPU; exe $Exe"
$start = Get-Date
while ($true) {
    $owners = Get-GpuOwners
    if ($owners.Count -gt 0) {
        Log-Wait ("busy: " + (($owners | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))
        Start-Sleep -Seconds 60
        continue
    }
    # Require three consecutive idle minutes so a job that is between phases
    # (for example M6 prefill -> decode) is not mistaken for a free card.
    $quiet = $true
    for ($i = 0; $i -lt 3; $i++) {
        Start-Sleep -Seconds 60
        if ((Get-GpuOwners).Count -gt 0) { $quiet = $false; break }
    }
    if ($quiet) { break }
    if (((Get-Date) - $start).TotalHours -gt 8) { throw "GPU still busy after 8 h" }
}
Log-Wait "gpu idle; waiting 15 s for the driver"
Start-Sleep -Seconds 15

# Snapshot c30 so the run is reproducible even if another agent writes c30.
$src = @(Get-ChildItem -Path $CkptDir -Filter 'kv48-c30-*.bin')
if ($src.Count -ne 46) { throw "expected 46 c30 files (24 physical + 20 extra + 2 shared), found $($src.Count)" }
Log-Wait "snapshotting c30 -> srv30 ($($src.Count) files)"
foreach ($f in $src) {
    $dstName = $f.Name -replace '^kv48-c30-', 'kv48-srv30-'
    $dst = Join-Path $CkptDir $dstName
    Copy-Item -Path $f.FullName -Destination $dst -Force
    if ((Get-Item $dst).Length -ne $f.Length) { throw "copy mismatch: $dstName" }
}
$probe = Join-Path $CkptDir 'kv48-srv30-s05.bin'
if ((Get-Item $probe).Length -lt 640000000) { throw "srv30 checkpoint looks incomplete" }
Log-Wait "checkpoint snapshot ok ($((Get-Item $probe).Length) bytes s05)"

$common = @($Model,
    '--ckpt-dir', $CkptDir,
    '--ckpt-tag', 'srv30',
    '--ctx', '499995',
    '--questions', $Questions,
    '--plan', $Plan,
    '--decode', '256')

Log-Wait "load-only check"
# Native stderr is normal for this binary (all metrics go to stderr). Do not use
# `*>` with ErrorActionPreference=Stop: PowerShell turns the first stderr line
# into a terminating NativeCommandError and kills the job before it starts.
$loadOut = Join-Path $Raw 'run70-load.out'
$loadErr = $Raw + '\run70-load.txt'
$p = Start-Process -FilePath $Exe -ArgumentList ($common + '--load-only') -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput $loadOut -RedirectStandardError $loadErr
if ($p.ExitCode -ne 0) {
    Log-Wait "load-only FAILED (exit $($p.ExitCode)); see run70-load.txt"
    exit 1
}
Log-Wait "load-only ok; starting the full run after a 10 s driver settle"
Start-Sleep -Seconds 10

$runArgs = $common + @(
    '--out', (Join-Path $Raw 'transcript.txt'),
    '--jsonl', (Join-Path $Raw 'run70.jsonl'),
    '--save-tag', 'srv70')
$textOut = Join-Path $Raw 'run70-text.txt'
$p = Start-Process -FilePath $Exe -ArgumentList $runArgs -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput $textOut -RedirectStandardError $RunLog
$code = $p.ExitCode
Log-Wait "full run exit $code"
exit $code
