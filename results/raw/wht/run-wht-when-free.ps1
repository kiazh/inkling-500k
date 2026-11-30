# Wait for the co-tenant GPU jobs to clear, then run the fixed-seed WHT b32 QA.
# Started after the other session's prefill/attn-match processes kept the card busy.
$ErrorActionPreference = "Continue"
$root = "C:\Users\kiash\inkling-500k"
$exe = Join-Path $root "rust-engine\target\release\wht-serve.exe"
$log = Join-Path $root "results\raw\wht\seed-b32-wht2.log"
$deadline = (Get-Date).AddMinutes(45)
while ((Get-Date) -lt $deadline) {
    $busy = Get-Process | Where-Object {
        $_.ProcessName -match '^(prefill-chain|attn-match|m1-|serve-500k|serve-500k-inst2|llama-server)$'
    }
    if (-not $busy) { break }
    Start-Sleep -Seconds 20
}
Start-Sleep -Seconds 3
$env:INKLING_BANK_GB = "5.8"
Push-Location (Join-Path $root "rust-engine")
& $exe "..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf" --questions "..\fixtures\qa-gt16k-serve.tsv" `
    --ctx 16384 --ckpt-tag q16wht --decode 320 --think-budget 32 --temp 0.6 --top-p 1.0 `
    --effort high --seed 11400714819323198485 --skip-fast-check --wht `
    --out "..\results\raw\wht\seed-b32-wht2.txt" --jsonl "..\results\raw\wht\seed-b32-wht2.jsonl" `
    *> $log
$code = $LASTEXITCODE
Pop-Location
Get-Process | Where-Object { $_.ProcessName -match 'wht-serve' } | Stop-Process -Force
"exit $code" | Out-File -FilePath (Join-Path $root "results\raw\wht\seed-b32-wht2.exit.txt") -Encoding ascii
