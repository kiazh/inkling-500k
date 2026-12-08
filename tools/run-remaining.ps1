# Run the remaining GPU measurements in one batch, in priority order.
# Serialised by design: one llama-server at a time, killed between arms.
param(
    [int]$N = 32,
    [string]$ServerArgs = ''
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$log = Join-Path $root 'results\raw\qwen\batch.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

$arms = @(
    # quality recovery candidates at the target window (500K dropped by decision:
    # it needs a 53% prune, ~64 min of prefill, and quality would not survive)
    @{ name = 'p216-262k'; model = 'Qwen4-35B-A3B-IQ1S-pruned216.gguf'; ctx = 262144 },
    @{ name = 'p224-262k'; model = 'Qwen4-35B-A3B-IQ1S-pruned224.gguf'; ctx = 262144 }
)

foreach ($a in $arms) {
    $path = Join-Path $root "models\qwen4\$($a.model)"
    if (-not (Test-Path $path)) { Note "== $($a.name): model missing"; continue }
    Note "== $($a.name)  ctx=$($a.ctx)"
    $args = @('-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        (Join-Path $root 'tools\qwen-spec.ps1'),
        '-Model', $path, '-SpecType', 'none', '-Ctx', "$($a.ctx)", '-N', "$N",
        '-Ub', '256', '-Batch', '1024', '-CtK', 'q4_0', '-CtV', 'q4_0', '-Tag', $a.name)
    if ($ServerArgs -ne '') { $args += @('-ServerArgs', $ServerArgs) }
    & pwsh @args 2>&1 | Select-String -Pattern 'open  decode|repeat  decode|FAILED|LOAD' |
        ForEach-Object { Note "   $($_.Line)" }
    Get-Process llama-server,llama-bench -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
}
Note 'BATCH DONE'
