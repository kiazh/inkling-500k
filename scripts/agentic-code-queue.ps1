# agentic-code-queue.ps1 - wait for the one-GPU-job rule, then run the
# persistent-session harness at 16K and 128K back to back.
#
# The box is shared with other agents. This script polls for any serve/prefill
# process, requires a quiet window, runs one context, then repeats. If another
# agent starts mid-run the harness records the contention and the run is marked
# (not silently claimed as clean).

param(
    [int[]]$Ctxs = @(16384, 131072),
    [string[]]$Tags = @('q16d3', 'srv128'),
    [int]$Decode = 48,
    [int]$ThinkBudget = 16,
    [int]$QuietSeconds = 45,
    [int]$MaxHours = 8
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Raw = Join-Path $Root 'results\raw\agentic-code'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Log = Join-Path $Raw 'queue.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content $Log $l; Write-Host $l }
function GpuOwners {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|llama-)' -or
        $_.ProcessName -in @('graph48','vk-bench','llama-server','llama-cli','llama-perplexity')
    })
}
$start = Get-Date
foreach ($i in 0..($Ctxs.Count - 1)) {
    $ctx = $Ctxs[$i]; $tag = $Tags[$i]
    Log "waiting for a quiet GPU for ctx $ctx ($tag)"
    while ($true) {
        if (((Get-Date) - $start).TotalHours -gt $MaxHours) { throw 'GPU busy past MaxHours' }
        $owners = GpuOwners
        if ($owners.Count -gt 0) {
            Log ("busy: " + (($owners | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))
            Start-Sleep -Seconds 20
            continue
        }
        $quiet = $true
        for ($k = 0; $k -lt [Math]::Ceiling($QuietSeconds / 15.0); $k++) {
            Start-Sleep -Seconds 15
            if ((GpuOwners).Count -gt 0) { $quiet = $false; break }
        }
        if ($quiet) { break }
    }
    Log "quiet; 10 s driver settle, then ctx $ctx"
    Start-Sleep -Seconds 10
    $sargs = @('-Ctx', "$ctx", '-CkptTag', $tag, '-Decode', "$Decode", '-ThinkBudget', "$ThinkBudget")
    $summary = Join-Path $Raw ("ctx-{0}\summary.json" -f $ctx)
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        & pwsh -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root 'scripts\agentic-code.ps1') @sargs
        if (Test-Path $summary) { break }
        Log "ctx $ctx attempt $attempt produced no summary (engine startup or contention); waiting for another quiet window"
        Start-Sleep -Seconds 20
        while ((GpuOwners).Count -gt 0) { Start-Sleep -Seconds 15 }
        Start-Sleep -Seconds 10
    }
    Log "ctx $ctx done (exit $LASTEXITCODE)"
}
Log 'queue complete'
