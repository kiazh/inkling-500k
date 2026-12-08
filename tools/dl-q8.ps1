# Download Q8_0 as the high-precision source for a properly-made q1_0.
#
# Why: our earlier q1_0 scored 0/10 because it was requantized FROM an already-2-bit file.
# UD-IQ1_S proved that quantizing once from a high-precision source keeps 9/10. A q1_0 built
# the same way from Q8_0 lands at ~4.3 GiB of experts, which puts total VRAM at ~7.4 GiB -
# comfortably under the ~9.2 GiB available after the desktop's 0.73 GB - and that should stop
# the spill that costs ~18 ms/token at a 262144 window.
#
# Same resilient pattern as the IQ1_S download: per-pass cap, speed floor, resume, and
# verification against the byte size from the HF API.
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$dir = Join-Path $root 'models\qwen4\q8'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$log = Join-Path $root 'results\raw\qwen\dl-q8.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

$repo = 'unsloth/Qwen4-35B-A3B-GGUF'
$base = "https://huggingface.co/$repo/resolve/main/Q8_0"
$names = @('Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf', 'Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf')

$sizes = @{}
try {
    $api = Invoke-RestMethod "https://huggingface.co/api/models/$repo`?blobs=true" -TimeoutSec 60
    foreach ($s in $api.siblings) {
        $leaf = ($s.rfilename -split '/')[-1]
        if ($names -contains $leaf) { $sizes[$leaf] = [int64]$s.size }
    }
} catch { Note "api failed: $($_.Exception.Message)" }

Note ("free disk GB before: " + [math]::Round((Get-PSDrive C).Free / 1GB, 1))

foreach ($n in $names) {
    $out = Join-Path $dir $n
    $want = if ($sizes.ContainsKey($n)) { $sizes[$n] } else { 0 }
    Note "== $n expected $([math]::Round($want/1GB,2)) GB"
    for ($pass = 1; $pass -le 60; $pass++) {
        $have = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
        if ($want -gt 0 -and $have -ge $want) { Note '  complete'; break }
        if ($want -gt 0 -and (Get-PSDrive C).Free -lt 25GB) { Note '  low disk - stopping'; break }
        $pct = if ($want -gt 0) { [math]::Round(100.0 * $have / $want, 1) } else { 0 }
        Note "  pass $pass from $([math]::Round($have/1GB,2)) GB (${pct}%)"
        $t0 = Get-Date
        & curl.exe -L --fail --retry 2 --retry-all-errors -C - `
            --max-time 300 --speed-limit 150000 --speed-time 30 `
            -o $out "$base/$n" 2>&1 | Out-Null
        $after = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
        $dt = ((Get-Date) - $t0).TotalSeconds
        if ($dt -gt 0) {
            Note ("    +{0:N1} MB in {1:N0}s = {2:N2} MB/s" -f (($after-$have)/1MB), $dt, (($after-$have)/1MB/$dt))
        }
        if ($after -eq $have) { Start-Sleep -Seconds 5 }
    }
}
Get-ChildItem $dir | Select-Object Name, @{n = 'GB'; e = { [math]::Round($_.Length / 1GB, 2) } } |
    Format-Table -AutoSize | Out-String | ForEach-Object { Note $_ }
Note 'Q8 DOWNLOAD DONE'
