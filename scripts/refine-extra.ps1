$ErrorActionPreference = "Continue"
Set-Location C:\Users\kiash\inkling-500k\rust-engine
$exe = ".\target\release\attn-refine.exe"
$dump = "..\results\raw\sparse-128k-final\dump"
$out = "..\results\raw\refine"
$env:PHASE = "eval"
$env:THREADS = "8"
$env:GAIN = "off"
$env:SPLIT = "all"
$env:LAMBDA = ""
$env:ARMS = ""
$env:FGRID = ""

foreach ($c in 256, 512) {
  $env:CHUNKSZ = "$c"
  $env:OUTNAME = "refine-c$c"
  Write-Host "=== chunk $c ==="
  & $exe $dump $out 2>&1 | Out-Null
}

# shrinkage at the winning chunk size
$env:CHUNKSZ = "128"
$env:ARMS = "pq"
$env:LAMBDA = "1.4"
$env:FGRID = "0.040,0.050,0.060,0.080,0.100"
$env:OUTNAME = "refine-lam1.40-c128"
Write-Host "=== lambda 1.4 chunk 128 ==="
& $exe $dump $out 2>&1 | Out-Null
Write-Host "EXTRA DONE"
