# Requantize the Qwen4 routed-expert stacks to q2_K, leaving every other tensor
# bit-identical. This is the decode lever: the experts are currently IQ types
# (iq2_xxs / iq2_xs / iq2_s / iq3_xxs), none of which has a repacked CPU kernel,
# so they run on the slow generic path. Measured on this CPU at m=4096,n=1,k=14336:
#   q2_K 160.25 GFLOPS   iq2_s 101.83   iq2_xs 111.56   iq2_xxs 116.22
#
# Safety: tools/qwen4-exp-q2k.types pins all 789 non-expert tensors to the type they
# already have, and llama-quant.cpp copies a tensor verbatim when the requested type
# equals its current type. Dry run confirms 22302 MiB -> 23322 MiB.
param(
    [string]$TypesFile = 'tools\qwen4-exp-q2k.types',
    [string]$OutName   = 'Qwen4-35B-A3B-UD-IQ2_XXS-q2kexp.gguf',
    [string]$TargetType = 'Q2_K',
    [string]$InputFile = '',
    [int]$Threads = 6,
    # The 11 GiB per_layer_token_embd tensor is copied verbatim, but the default slab is
    # 8 GiB. With ~3.4 GB free RAM that thrashed for 20 min at 0 MB/s of output. 512 MiB
    # slabs stream instead of fighting the page cache.
    [int]$MaxBufferMiB = 512,
    [string]$Imatrix = ''
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$bin = Join-Path $root 'build\llama-qwen4\build-vulkan\bin'
$quant = Join-Path $bin 'llama-quantize.exe'
$inp = if ($InputFile -ne '') { if ([System.IO.Path]::IsPathRooted($InputFile)) { $InputFile } else { Join-Path $root $InputFile } }
       else { Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf' }
$out = Join-Path $root "models\qwen4\$OutName"
$logDir = Join-Path $root 'results\raw\qwen'
$log = Join-Path $logDir 'requant.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

if (-not (Test-Path $inp)) { Note "missing input $inp"; exit 1 }
if (-not (Test-Path (Join-Path $root $TypesFile))) { Note "missing types file $TypesFile"; exit 1 }
if (Test-Path $out) { Note "output already exists: $out ($([math]::Round((Get-Item $out).Length/1GB,2)) GB) - not overwriting"; exit 0 }

$free = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
Note "free disk: $free GB, need ~23 GB"
if ($free -lt 26) { Note 'not enough disk'; exit 1 }

$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'
Note "quantizing experts -> $TargetType : $inp -> $out"
$sw = [Diagnostics.Stopwatch]::StartNew()
$extra = @()
if ($Imatrix -ne '') {
    $imx = if ([System.IO.Path]::IsPathRooted($Imatrix)) { $Imatrix } else { Join-Path $root $Imatrix }
    if (-not (Test-Path $imx)) { Note "missing imatrix $imx"; exit 1 }
    $extra += @('--imatrix', $imx)
    Note "imatrix: $imx"
}
& $quant --allow-requantize --max-buffer-size $MaxBufferMiB @extra --tensor-type-file (Join-Path $root $TypesFile) $inp $out $TargetType $Threads *>> $log
$rc = $LASTEXITCODE
$sw.Stop()
Note "quantize exit=$rc elapsed_min=$([math]::Round($sw.Elapsed.TotalMinutes,1))"
if (Test-Path $out) {
    $gb = [math]::Round((Get-Item $out).Length / 1GB, 2)
    Note "output: $out  $gb GB"
} else { Note 'NO OUTPUT' }
Note 'DONE'
exit $rc
