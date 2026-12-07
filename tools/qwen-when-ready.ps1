# If the Qwen download is complete and no curl is running, launch the benchmark once.
$root = "C:\Users\kiash\inkling-500k"
$dir = Join-Path $root "models\qwen4"
$marker = Join-Path $root "results\raw\qwen\.started"
$out = Join-Path $root "results\raw\qwen"
New-Item -ItemType Directory -Force -Path $out | Out-Null

if (Test-Path $marker) { exit 0 }

$s1 = Join-Path $dir "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
$s2 = Join-Path $dir "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf"
if (-not (Test-Path $s1) -or -not (Test-Path $s2)) { exit 0 }

$curl = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'curl.exe' }
if ($curl) { exit 0 }

$inc = Get-ChildItem $dir -Filter "*.incomplete" -ErrorAction SilentlyContinue
if ($inc) { exit 0 }

$l1 = (Get-Item $s1).Length
$l2 = (Get-Item $s2).Length
if ($l1 -lt 1000000000 -or $l2 -lt 1000) { exit 0 }

"$(Get-Date -Format o) ready: s1=$l1 s2=$l2" | Out-File (Join-Path $out "ready.log") -Append -Encoding utf8
New-Item -ItemType File -Path $marker -Force | Out-Null
Start-Process pwsh -ArgumentList '-NoLogo','-NoProfile','-ExecutionPolicy','Bypass','-File',(Join-Path $root 'tools\qwen-bench.ps1') -WindowStyle Hidden
exit 0
