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
$env:ARMS = "pq"
$env:FGRID = ""

# how coarse can the tail summary get before it stops paying?
foreach ($c in 1024, 4096, 200000) {
  $env:CHUNKSZ = "$c"
  $env:OUTNAME = "refine-c$c"
  Write-Host "=== chunk $c ==="
  & $exe $dump $out 2>&1 | Out-Null
}
Write-Host "COARSE DONE"
