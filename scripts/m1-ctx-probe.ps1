# m1-ctx-probe: one m=1 context probe with an idle-GPU gate.
#
# The box runs several agents; a token measured beside another serve/prefill is
# not a datum (16K read 125 ms instead of 55). This script waits for the card,
# runs, samples for peer GPU processes, and marks the run contaminated if one
# appeared. It never kills a peer.
param(
    [Parameter(Mandatory)][int]$Ctx,
    [Parameter(Mandatory)][string]$Tag,
    [string]$Ckpt = 'q16d3',
    [string]$Out = '',
    [int]$Decode = 128,
    [string]$BankGb = '',
    [int]$Tail = 0,
    [int]$IdleWaitS = 900
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wd = Join-Path $Root 'rust-engine'
$Exe = Join-Path $Wd 'target-loader\release\serve-500k.exe'
$Raw = Join-Path $Root 'results\raw\quality-500k'
if (-not $Out) { $Out = "ctx$([int]($Ctx/1024))k-$Ckpt" }
$names = @('serve-500k', 'prefill-chain', 'prefill-chunk', 'prefill-gemm', 'prefill-attn',
    'attn-match', 'attn-refine', 'attn-readsel', 'attn-select2', 'attn-ports', 'attn-wht', 'graph48', 'vk-bench')
function Peers { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName }) }
$t0 = Get-Date
$waited = 0
while ($true) {
    $p = Peers
    if ($p.Count -eq 0) { break }
    if ($waited -ge $IdleWaitS) { throw "gpu still busy after ${IdleWaitS}s: $(($p | ForEach-Object ProcessName) -join ',')" }
    if ($waited % 30 -eq 0) { Write-Host "wait $waited s: $((($p | ForEach-Object { $_.ProcessName + ':' + $_.Id }) -join ','))" }
    Start-Sleep -Seconds 5; $waited += 5
}
Write-Host "card idle after $waited s"
$env:INKLING_BANK_GB = $BankGb
if ($Tail -gt 0) { $env:INKLING_TAIL_SLOTS = "$Tail" } else { Remove-Item Env:INKLING_TAIL_SLOTS -ErrorAction SilentlyContinue }
$argv = @(
    '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
    '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', $Ckpt,
    '--ctx', "$Ctx", '--plan', '..\fixtures\serve-500k-expert-plan.txt',
    '--questions', '..\fixtures\qa-gt16k-serve.tsv',
    '--decode', "$Decode", '--think-budget', '32', '--temp', '0', '--top-p', '1.0',
    '--effort', 'high', '--seed', '0x9e3779b97f4a7c15', '--skip-fast-check',
    '--out', "..\results\raw\quality-500k\$Out.md", '--jsonl', "..\results\raw\quality-500k\$Out.jsonl"
)
$mp = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -PassThru `
    -RedirectStandardOutput (Join-Path $Raw "$Out.out") -RedirectStandardError (Join-Path $Raw "$Out.log")
$contaminated = @()
$lastSample = Get-Date
while (-not $mp.HasExited) {
    Start-Sleep -Seconds 2
    if (((Get-Date) - $lastSample).TotalSeconds -ge 20) {
        $lastSample = Get-Date
        $q = Peers | Where-Object { $_.Id -ne $mp.Id }
        if ($q) { $contaminated += ($q | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) }
    }
}
$mp.WaitForExit()
$sec = [int]((Get-Date) - $t0).TotalSeconds
$cont = if ($contaminated) { ($contaminated | Select-Object -Unique) -join ',' } else { '' }
"RESULT $Out ctx=$Ctx ckpt=$Ckpt exit=$($mp.ExitCode) wall=${sec}s contaminated=$cont" |
    Tee-Object -FilePath (Join-Path $Raw 'm1-ctx-summary.txt') -Append
