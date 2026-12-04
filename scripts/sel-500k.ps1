# sel-500k: measure the 500K token with sparse KV selection at a chosen union.
# Usage: powershell -File scripts/sel-500k.ps1 -Frac 0.22 -Name f022
param(
    [string]$Frac = '0.22',
    [string]$Name = 'f022',
    [int]$Decode = 64
)
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$wd = Join-Path $root 'rust-engine'
$out = Join-Path $root "results\raw\sel-500k"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$o = Join-Path $out "$Name.md"
$j = Join-Path $out "$Name.jsonl"
$so = Join-Path $out "$Name.out"
$se = Join-Path $out "$Name.err"
$env:INKLING_FAST_FFNCTRL = '1'
$argv = @(
    '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
    '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', 'srv30',
    '--ctx', '499995',
    '--plan', '..\fixtures\serve-500k-expert-plan.txt',
    '--questions', '..\fixtures\serve-500k-questions.tsv',
    '--decode', "$Decode", '--temp', '0',
    '--sel-gpu', '--sel-frac', $Frac, '--sel-lambda', '1.4',
    '--skip-fast-check',
    '--out', $o, '--jsonl', $j
)
$t = Get-Date
$p = Start-Process -FilePath (Join-Path $wd 'target\release\serve-500k.exe') `
    -WorkingDirectory $wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput $so -RedirectStandardError $se
$sec = [math]::Round(((Get-Date) - $t).TotalSeconds, 1)
"exit $($p.ExitCode) in $sec s" | Tee-Object -FilePath (Join-Path $out "$Name.time.txt")
if (Test-Path $o) {
    Select-String -Path $o -Pattern '^- decode|^- cache:'
}
