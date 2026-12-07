# Download the author's UD-IQ1_S quant (BF16-sourced, proper imatrix).
# This is the GPU-resident candidate: experts ~6 GiB, so they fit in VRAM at 250K
# without re-quantizing an already-quantized file (which measured 0/10 quality).
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$dir = Join-Path $root 'models\qwen4\iq1s'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$log = Join-Path $root 'results\raw\qwen\dl-iq1s.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

$base = 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S'
foreach ($f in @('Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf', 'Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf')) {
    $out = Join-Path $dir $f
    Note "fetch $f -> $out"
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        & curl.exe -L --fail --retry 3 --retry-delay 5 --connect-timeout 30 -C - -o $out "$base/$f" 2>&1 |
            ForEach-Object { Note "  curl| $_" }
        if (Test-Path $out) {
            $gb = [math]::Round((Get-Item $out).Length / 1GB, 2)
            Note "  attempt $attempt result: $gb GB"
            if ($gb -gt 3) { break }
        }
        Start-Sleep -Seconds 5
    }
}
Get-ChildItem $dir | Select-Object Name, @{n = 'GB'; e = { [math]::Round($_.Length / 1GB, 2) } } |
    Format-Table -AutoSize | Out-String | ForEach-Object { Note $_ }
Note 'DOWNLOAD-DONE'
