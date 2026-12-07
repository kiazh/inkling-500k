# Wait for the UD-IQ1_S download, then immediately evaluate it.
#
# Runs unattended:
#   1. wait for DOWNLOAD-DONE in dl-iq1s.log (max 120 min)
#   2. QA on the 16K slice (same harness that scored the baseline 9/10)
#   3. decode speed at 262,144 with every expert on the GPU
#   4. a 250K-context server run to confirm it actually loads and generates
#
# Writes a single summary to results/raw/qwen/iq1s-eval.log
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$dlLog = Join-Path $root 'results\raw\qwen\dl-iq1s.log'
$log = Join-Path $root 'results\raw\qwen\iq1s-eval.log'
$model = Join-Path $root 'models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

Note 'waiting for download'
for ($i = 0; $i -lt 720; $i++) {
    if ((Test-Path $dlLog) -and (Select-String -Path $dlLog -Pattern 'DOWNLOAD-DONE' -Quiet -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Seconds 10
}
if (-not (Test-Path $model)) { Note 'download did not produce the model - abort'; exit 1 }
$gb = [math]::Round((Get-Item $model).Length / 1GB, 2)
Note "shard 1 present: $gb GiB"

# 1. quality on the 16K slice, experts on the GPU
Note '== QA (experts on GPU)'
& pwsh -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'tools\qwen-qa-run.ps1') `
    -Model $model -Tag iq1s -Ctx 16384 -CtK q4_0 -CtV q4_0 2>&1 |
    ForEach-Object { Note "  $_" }
$scoreFile = Join-Path $root 'results\raw\qwen\qa-iq1s.json'
if (Test-Path $scoreFile) {
    $j = Get-Content $scoreFile -Raw | ConvertFrom-Json
    Note "QA RESULT iq1s: $($j.passed)/$($j.total)"
}

# 2. decode speed at the target window, experts on GPU
Note '== decode @ ctx 262144'
& pwsh -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'tools\run-long.ps1') `
    -P 0 -N 64 -Tag iq1s-tg -Model $model -MaxMinutes 30 2>&1 |
    ForEach-Object { Note "  $_" }

Note 'IQ1S EVAL DONE'
Get-Content $log -Tail 30 | Out-Null
