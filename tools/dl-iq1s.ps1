# Resilient download of UD-IQ1_S (two shards), resuming through stalls.
# The plain `curl -C -` run stalled at 356 MB with 0 MB/s and never recovered,
# so this loops: each pass has a wall-clock cap and a speed floor, and progress is
# verified against the expected byte size fetched from the HF API.
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$dir = Join-Path $root 'models\qwen4\iq1s'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$log = Join-Path $root 'results\raw\qwen\dl-iq1s.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

$repo = 'unsloth/Qwen4-35B-A3B-GGUF'
$base = "https://huggingface.co/$repo/resolve/main/UD-IQ1_S"
$names = @('Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf', 'Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf')

# expected sizes from the API, so completion is verified rather than assumed
$sizes = @{}
try {
    $api = Invoke-RestMethod "https://huggingface.co/api/models/$repo`?blobs=true" -TimeoutSec 60
    foreach ($s in $api.siblings) {
        $leaf = ($s.rfilename -split '/')[-1]
        if ($names -contains $leaf) { $sizes[$leaf] = [int64]$s.size }
    }
} catch { Note "api failed: $($_.Exception.Message)" }

foreach ($n in $names) {
    $out = Join-Path $dir $n
    $want = if ($sizes.ContainsKey($n)) { $sizes[$n] } else { 0 }
    Note "== $n  expected $([math]::Round($want/1GB,2)) GB"

    for ($pass = 1; $pass -le 40; $pass++) {
        $have = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
        if ($want -gt 0 -and $have -ge $want) { Note "  complete"; break }
        $pct = if ($want -gt 0) { [math]::Round(100.0 * $have / $want, 1) } else { 0 }
        Note "  pass $pass from $([math]::Round($have/1GB,2)) GB (${pct}%)"
        $t0 = Get-Date
        & curl.exe -L --fail --retry 2 --retry-all-errors -C - `
            --max-time 240 --speed-limit 150000 --speed-time 30 `
            -o $out "$base/$n" 2>&1 | ForEach-Object { if ($_ -notmatch '^\s*%') { Note "    curl| $_" } }
        $after = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
        $dt = ((Get-Date) - $t0).TotalSeconds
        $rate = if ($dt -gt 0) { ($after - $have) / 1MB / $dt } else { 0 }
        Note "    +$([math]::Round(($after-$have)/1MB,1)) MB in $([math]::Round($dt,0))s = $([math]::Round($rate,2)) MB/s"
        if ($after -eq $have) { Start-Sleep -Seconds 5 }
    }
}
Get-ChildItem $dir | Select-Object Name, @{n = 'GB'; e = { [math]::Round($_.Length / 1GB, 2) } } |
    Format-Table -AutoSize | Out-String | ForEach-Object { Note $_ }
Note 'DOWNLOAD-DONE'
