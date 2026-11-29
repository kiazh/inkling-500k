# Wait for the GPU to be idle, claim it with an owner marker, run one command,
# release the marker. Mirrors scripts/serve-500k-run.ps1's guard so two agents
# never overlap on the card.
#
# Usage:
#   powershell -File scripts/decode-gpu-run.ps1 -Tag w1-copy-base -Exe <path> -RunArgs @('...')
#
# All stdout/stderr go to results/raw/decode/<tag>.out and <tag>.err.
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Exe,
    [string[]]$RunArgs = @(),
    [int]$QuietSeconds = 90,
    [int]$MaxWaitMinutes = 90,
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Raw = Join-Path $Root 'results\raw\decode'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Marker = Join-Path $Root ".gpu-owner-decode-$Tag"
$WaitLog = Join-Path $Raw "$Tag.wait.txt"

function Log($msg) {
    $line = "$(Get-Date -Format o) $msg"
    Add-Content -Path $WaitLog -Value $line
    Write-Host $line
}

function Get-Owners {
    $names = @('prefill-chain', 'prefill-chunk', 'prefill-gemm', 'prefill-attn', 'graph48',
               'vk-bench', 'llama-server', 'llama-completion', 'llama-cli', 'llama-perplexity',
               'llama-tokenize', 'serve-500k')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}

$start = Get-Date
while ($true) {
    $o = Get-Owners
    if ($o.Count -gt 0) {
        Log ("busy: " + (($o | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ','))
        if (((Get-Date) - $start).TotalMinutes -gt $MaxWaitMinutes) { throw "GPU busy past $MaxWaitMinutes min" }
        Start-Sleep -Seconds 20
        continue
    }
    if ($QuietSeconds -gt 0) {
        Log "idle; waiting $QuietSeconds s for a stable window"
        Start-Sleep -Seconds $QuietSeconds
        if ((Get-Owners).Count -gt 0) { continue }
        $QuietSeconds = 0
    }
    break
}

Set-Content -Path $Marker -Value "tag=$Tag pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker"
try {
    Start-Sleep -Seconds 5
    $out = Join-Path $Raw "$Tag.out"
    $err = Join-Path $Raw "$Tag.err"
    $t0 = Get-Date
    $p = Start-Process -FilePath $Exe -ArgumentList $RunArgs -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    $dt = ((Get-Date) - $t0).TotalSeconds
    Log ("exit {0} in {1:N1} s -> {2}" -f $p.ExitCode, $dt, $err)
    exit $p.ExitCode
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
