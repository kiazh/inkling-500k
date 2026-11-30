$ErrorActionPreference = "Continue"
Set-Location C:\Users\kiash\inkling-500k\rust-engine
$exe = ".\target\release\attn-refine.exe"
$dump = "..\results\raw\sparse-128k-final\dump"
$out = "..\results\raw\refine"
$env:PHASE = "eval"
$env:THREADS = "8"
$env:GAIN = "off"
$env:SPLIT = "all"
$env:ARMS = "pq"
$env:CHUNKSZ = "200000"
$env:FGRID = "0.040,0.050,0.060,0.080,0.100"

foreach ($l in 1.4, 2.0, 3.0, 4.0) {
  $env:LAMBDA = "$l"
  $env:OUTNAME = "refine-lam$($l.ToString('0.0'))-cglob"
  Write-Host "=== lambda $l global ==="
  & $exe $dump $out 2>&1 | Out-Null
}
Write-Host "GLOB DONE"
