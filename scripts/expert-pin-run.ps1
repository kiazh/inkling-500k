# One expert-pin GPU job at a time.
#   baseline : old 32K-greedy pin, sampled decode (temp 0.6)
#   new      : sampled-routing pin, sampled decode
#   greedy   : sampled-routing pin, greedy decode (temp 0)
# The 500K checkpoint c30 predates WHT, so --no-wht is required.
param(
    [Parameter(Mandatory = $true)][ValidateSet('baseline', 'new', 'greedy')][string]$Stage,
    [int]$Decode = 128,
    [double]$BankGiB = 4.75,
    [int]$StagingMB = 16,
    [int]$TailSlots = 26,
    [int]$QuietSeconds = 60,
    [int]$WaitMinutes = 35,
    [string]$Tag = '',
    [switch]$Trace,
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\expert-pin'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Driver = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Driver -Value $l; Write-Host $l }
function Owners {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -match '^(serve-500k|prefill|graph48|vk-bench|attn|llama-server|llama-cli|llama-completion|m1-|dense-diff|expert-diff|head-test)'
    })
}
# never let llama-server hold the card
Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object {
    Log "killing llama-server pid $($_.Id) on sight"
    Stop-Process -Id $_.Id -Force
}
if (-not $Force) {
    $start = Get-Date
    $quiet = 0
    while ($true) {
        $o = Owners
        if ($o.Count -eq 0) { $quiet += 3 } else { $quiet = 0; Log ("busy: " + (($o | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',')) }
        if ($quiet -ge $QuietSeconds) { break }
        if (((Get-Date) - $start).TotalMinutes -gt $WaitMinutes) { throw "GPU busy past $WaitMinutes min" }
        Start-Sleep -Seconds 3
    }
    Log "quiet ${QuietSeconds}s; claiming"
}
$Marker = Join-Path $Root '.gpu-owner-expertpin'
Set-Content -Path $Marker -Value "expertpin pid=$PID stage=$Stage start=$(Get-Date -Format o)"
Log "claimed $Marker"

$Exe = Join-Path $Root 'wt-expert-pin\rust-engine\target\release\serve-500k.exe'
$Wd = Join-Path $Root 'wt-expert-pin\rust-engine'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Qs = Join-Path $Root 'fixtures\expert-pin-8q.tsv'
$OldPlan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$NewPlan = Join-Path $Root 'fixtures\serve-500k-sampled-expert-plan.txt'
if (-not $Tag) { $Tag = if ($Stage -eq 'baseline') { 'baseline-sampled' } elseif ($Stage -eq 'new') { 'new-sampled' } else { 'new-greedy' } }
$plan = if ($Stage -eq 'baseline') { $OldPlan } else { $NewPlan }
$temp = if ($Stage -eq 'greedy') { '0' } else { '0.6' }
# INKLING_BANK_GB is decimal GB; convert the GiB budget the bank code uses.
$env:INKLING_BANK_GB = ("{0:F8}" -f ($BankGiB * 1GB / 1e9))
$env:INKLING_STAGING_MB = "$StagingMB"
$env:INKLING_TAIL_SLOTS = "$TailSlots"
Log "bank budget $BankGiB GiB (INKLING_BANK_GB=$env:INKLING_BANK_GB), staging $StagingMB MB, tail $TailSlots"
$argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'c30', '--ctx', '499995',
    '--plan', $plan, '--questions', $Qs, '--decode', "$Decode", '--temp', $temp,
    '--top-p', '1.0', '--think-budget', '0', '--no-wht', '--skip-fast-check',
    '--out', (Join-Path $Raw "$Tag.txt"), '--jsonl', (Join-Path $Raw "$Tag.jsonl"))
if ($Trace) { $argv += @('--trace-routes', (Join-Path $Raw "$Tag.trace")) }
try {
    Log "run $Tag (stage $Stage, plan $plan, temp $temp, decode $Decode, trace $Trace)"
    $t = Get-Date
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv `
        -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $Raw "$Tag.out") `
        -RedirectStandardError (Join-Path $Raw "$Tag.err")
    Log ("  {0} exit {1} in {2:N1} s" -f $Tag, $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
    if ($p.ExitCode -ne 0) { throw "$Tag exited $($p.ExitCode)" }
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
