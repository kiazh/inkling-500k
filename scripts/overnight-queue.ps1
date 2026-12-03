# overnight-queue: after the 20Q QA, run the real FFN R4 bench, build the merged
# verify-pass binary, then gate it. One GPU job at a time.
while (Get-Process -Id 16352 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
$root = 'C:\Users\kiash\inkling-500k'
Set-Location (Join-Path $root 'rust-engine')
New-Item -ItemType Directory -Force -Path (Join-Path $root 'results\raw\swa-unify\gates') | Out-Null
.\target-sub-c2\release\ffn-r4-bench.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layer 7 --experts 128 --csv ..\results\raw\ffn-r4\matrix.csv 2>&1 | Tee-Object ..\results\raw\ffn-r4\run.log
$env:CARGO_TARGET_DIR = 'target-merged'
cargo build --release --bin serve-500k 2>&1 | Tee-Object ..\results\raw\swa-unify\gates\build.log
Remove-Item Env:CARGO_TARGET_DIR
Set-Location $root
powershell -ExecutionPolicy Bypass -File scripts\spec-gates.ps1
