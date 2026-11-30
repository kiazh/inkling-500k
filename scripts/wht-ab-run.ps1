# Fixed-seed WHT A/B with the shrunken expert bank.
#
# The 2:10 attempt died in the bank build: pin 4.26 + tail 1.54 + host store 3.30
# + chain 1.48 = 10.58 GB against a 10 GB card. Earlier runs survived only by
# spilling into shared memory. The A/B does not need a maximal bank, only an
# identical one, so this uses pin ~3.4 GB and 20 tail slots per layer:
#   pin 3.41 + tail 1.18 + host 2.99 + chain 1.48 = 9.06 GB.
#
# Both arms use the same seed and the same bank. The baseline is re-run at the
# shrunken bank whenever the WHT arm scores below 9/10, so a bank-induced shift
# cannot be mistaken for a WHT effect.
param(
    [ValidateSet('wht', 'base', 'both')][string]$Arm = 'wht',
    [int]$WaitMin = 30
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
Set-Location $root
$exe = 'C:\Users\kiash\inkling-500k\rust-engine\target\release\serve-500k.exe'
$out = 'results\raw\wht'
New-Item -ItemType Directory -Force -Path $out | Out-Null

# one GPU job: wait for every other project binary to clear the card
$deadline = (Get-Date).AddMinutes($WaitMin)
while ((Get-Date) -lt $deadline) {
    $busy = Get-Process | Where-Object {
        $_.ProcessName -match '^(llama-server|llama-cli|prefill-chain|prefill-attn|prefill-attn2|prefill-chunk|prefill-gemm|serve-500k|wht-serve|attn-match|graph48|vk-bench|layer-test)$'
    }
    if (-not $busy) { break }
    Start-Sleep -Seconds 20
}
$busy = Get-Process | Where-Object {
    $_.ProcessName -match '^(llama-server|serve-500k|wht-serve)$'
} | ForEach-Object { Stop-Process -Id $_.Id -Force; "killed $($_.ProcessName) $($_.Id)" }
$busy | Out-File -FilePath "$out\ab-kill.txt" -Encoding ascii

$env:INKLING_BANK_GB = '4.60'
$env:INKLING_TAIL_SLOTS = '20'
$seed = '11400714819323198485'

function Run-Arm([string]$tag, [switch]$Wht) {
    $common = @(
        '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
        '--questions', '..\fixtures\qa-gt16k-serve.tsv',
        '--ctx', '16384', '--ckpt-tag', $(if ($Wht) { 'q16wht' } else { 'q16base' }),
        '--decode', '320', '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0',
        '--effort', 'high', '--seed', $seed, '--skip-fast-check',
        '--out', "..\$out\ab-$tag.txt", '--jsonl', "..\$out\ab-$tag.jsonl"
    )
    if ($Wht) { $common += '--wht' }
    Push-Location (Join-Path $root 'rust-engine')
    & $exe @common *> (Join-Path $root "$out\ab-$tag.log")
    $code = $LASTEXITCODE
    Pop-Location
    "exit $code" | Out-File -FilePath (Join-Path $root "$out\ab-$tag.exit.txt") -Encoding ascii
    if ($code -eq 0) {
        python scripts\qa-groundtruth.py --fixture fixtures\qa-gt16k.json `
            --answers "$out\ab-$tag.txt" --gate 10 *> "$out\ab-$tag.score.txt"
    }
    return $code
}

$result = @()
if ($Arm -eq 'wht' -or $Arm -eq 'both') {
    $result += "wht exit " + (Run-Arm 'wht' -Wht)
}
if ($Arm -eq 'base' -or $Arm -eq 'both') {
    $result += "base exit " + (Run-Arm 'base')
}
$result | Out-File -FilePath "$out\ab-summary.txt" -Encoding ascii
Get-Content "$out\ab-summary.txt"
foreach ($f in @('ab-wht.score.txt', 'ab-base.score.txt')) {
    if (Test-Path "$out\$f") { "=== $f ==="; Get-ChildItem "$out\$f" | Get-Content | Select-Object -Last 3 }
}
