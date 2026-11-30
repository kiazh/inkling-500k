$ErrorActionPreference = "Continue"
Set-Location C:\Users\kiash\inkling-500k\rust-engine
$exe = ".\target\release\attn-refine.exe"
$dump = "..\results\raw\sparse-128k-final\dump"
$out = "..\results\raw\refine"
$env:PHASE = "eval"
$env:THREADS = "8"
$env:FGRID = ""
$env:LAMBDA = ""
$env:ARMS = ""
$env:GAIN = "off"
$env:SPLIT = "all"

foreach ($c in 16, 64, 128) {
  $env:CHUNKSZ = "$c"
  $env:OUTNAME = "refine-c$c"
  Write-Host "=== chunk $c ==="
  & $exe $dump $out 2>&1 | Out-Null
}

# stored chunk mass: fit on even tokens, evaluate on odd
$env:CHUNKSZ = "32"
$env:GAIN = "fit"
$env:SPLIT = "even"
$env:OUTNAME = "refine-fit-c32"
$env:ARMS = "pq"
Write-Host "=== gain fit (even) ==="
& $exe $dump $out 2>&1 | Out-Null
$env:GAIN = "use"
$env:SPLIT = "odd"
$env:OUTNAME = "refine-gain-odd-c32"
$env:ARMS = ""
Write-Host "=== gain eval (odd) ==="
& $exe $dump $out 2>&1 | Out-Null

# shrinkage lambda: one scalar on the tail term
$env:GAIN = "off"
$env:SPLIT = "all"
$env:ARMS = "pq"
$env:FGRID = "0.050,0.075,0.100"
foreach ($l in 0.5, 0.75, 1.25, 1.5, 2.0) {
  $env:LAMBDA = "$l"
  $env:OUTNAME = "refine-lam$($l.ToString('0.00'))-c32"
  Write-Host "=== lambda $l ==="
  & $exe $dump $out 2>&1 | Out-Null
}
Write-Host "ALL DONE"

