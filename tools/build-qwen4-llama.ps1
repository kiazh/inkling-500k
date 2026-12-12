# Build llama.cpp at the Qwen4-capable commit (7a7142b) with the Vulkan backend,
# using the same MSYS2 + Ninja toolchain that built the earlier binaries here.
$ErrorActionPreference = 'Continue'
$log = "C:\Users\kiash\inkling-500k\results\raw\qwen\build.log"
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
function Note($s) { "$(Get-Date -Format o) $s" | Out-File $log -Append -Encoding utf8 }

$msys = "C:\msys64\ucrt64\bin"
$cmake = Join-Path $msys "cmake.exe"
$ninja = Join-Path $msys "ninja.exe"
$gcc = Join-Path $msys "gcc.exe"
$gpp = Join-Path $msys "g++.exe"
foreach ($t in @($cmake, $ninja, $gcc, $gpp)) { if (-not (Test-Path $t)) { Note "missing $t"; exit 1 } }

$vulkan = $null
if (Test-Path "C:\VulkanSDK") {
  $vulkan = (Get-ChildItem "C:\VulkanSDK" -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
}
Note "vulkan_sdk=$vulkan"

$env:PATH = "$msys;C:\msys64\usr\bin;" + $env:PATH
if ($vulkan) { $env:VULKAN_SDK = $vulkan; $env:PATH = "$vulkan\Bin;" + $env:PATH }

$src = "C:\Users\kiash\inkling-500k\build\llama-qwen4"
Set-Location $src
Note "configure"
& $cmake -B build-vulkan -G Ninja -DCMAKE_MAKE_PROGRAM="$($ninja -replace '\\','/')" -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_CURL=OFF `
  -DCMAKE_C_COMPILER="$($gcc -replace '\\','/')" -DCMAKE_CXX_COMPILER="$($gpp -replace '\\','/')" *>> $log
if ($LASTEXITCODE -ne 0) { Note "configure failed ($LASTEXITCODE)"; exit 1 }
Note "build"
& $cmake --build build-vulkan -j 6 *>> $log
$rc = $LASTEXITCODE
Note "build exit=$rc"
$exe = Join-Path $src "build-vulkan\bin\llama-server.exe"
if (Test-Path $exe) { Note "OK exe=$exe size=$((Get-Item $exe).Length)" } else { Note "no exe" }
exit $rc
