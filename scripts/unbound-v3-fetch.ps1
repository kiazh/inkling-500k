# unbound-v3-fetch.ps1 - idempotent, resumable fetch for the Unbound v3 requant.
#
# CPU/disk only. Does not touch the GPU and does not run inference.
#
#   powershell -NoProfile -File scripts/unbound-v3-fetch.ps1
#
# Behaviour:
#   * If another curl is already writing the same target, wait for it to exit
#     before starting our own transfer (avoids two connections competing).
#   * Resume with `curl -C -`; a complete file is skipped by size.
#   * Sizes are the Hugging Face LFS sizes (verified against the API on
#     2026-11-29), so a completed file is recognizable without a full hash.
#   * Optional -VerifyHash re-hashes large files with Get-FileHash.

param(
    [string]$Models = (Join-Path $PSScriptRoot '..\models'),
    [switch]$VerifyHash
)

$ErrorActionPreference = 'Stop'
$Models = [IO.Path]::GetFullPath($Models)
New-Item -ItemType Directory -Force -Path $Models | Out-Null
$logDir = Join-Path $PSScriptRoot '..\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir 'unbound-fetch.log'

function Log([string]$msg) {
    $line = "{0:yyyy-MM-dd HH:mm:ss} {1}" -f (Get-Date), $msg
    Write-Host $line
    Add-Content -Path $log -Value $line
}

$files = @(
    @{ Name = 'Inkling-2-Mini-Unbound-v3-IQ2_M.gguf'
       Size = 11156525856
       Url  = 'https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF/resolve/main/Inkling-2-Mini-Unbound-v3-IQ2_M.gguf'
       Note = 'read-only reference (parent download); completed here only if its writer died' }
    @{ Name = 'Inkling-2-Mini-Unbound-v3-Q8_0.gguf'
       Size = 27820099264
       Sha256 = 'a497670d6d9ac3be262953c0679dc064bc92ba8af198e6f7073bc3d41f7efd2a'
       Url  = 'https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF/resolve/main/Inkling-2-Mini-Unbound-v3-Q8_0.gguf'
       Note = 'requant source (near-lossless)' }
    @{ Name = 'imatrix-Inkling-2-Mini.gguf'
       Size = 90752032
       Sha256 = '553662ef0d5e3d047e5753bf8275c26bbdd4306c60ddf6dc9f46c7f49f19452a'
       Url  = 'https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/imatrix.gguf'
       Note = 'official ggml-org imatrix for Inkling-2-Mini' }
)

function Get-Writers([string]$leaf) {
    Get-CimInstance Win32_Process -Filter "Name='curl.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine.Contains($leaf) }
}

foreach ($f in $files) {
    $path = Join-Path $Models $f.Name
    if ((Test-Path $path) -and ((Get-Item $path).Length -eq $f.Size)) {
        Log "skip $($f.Name): already $($f.Size) bytes"
    } else {
        # Wait for any other transfer of the same file (parent session) to finish.
        $waited = 0
        while (Get-Writers $f.Name) {
            if ($waited -ge 21600) { throw "another curl has held $($f.Name) for 6h" }
            if ($waited % 60 -eq 0) { Log "waiting for other curl on $($f.Name) (${waited}s)" }
            Start-Sleep -Seconds 15
            $waited += 15
        }
        $have = if (Test-Path $path) { (Get-Item $path).Length } else { 0 }
        if ($have -gt $f.Size) {
            throw "$path is larger than the expected $($f.Size) bytes; refusing to overwrite"
        }
        if ($have -eq $f.Size) {
            Log "skip $($f.Name): completed by the other writer"
        } else {
            Log "fetch $($f.Name): have $have / $($f.Size) bytes - $($f.Note)"
            & curl.exe -L -C - --retry 8 --retry-delay 10 --connect-timeout 30 `
                -o $path $f.Url
            $code = $LASTEXITCODE
            $now = if (Test-Path $path) { (Get-Item $path).Length } else { 0 }
            Log "curl exit $code; $($f.Name) = $now bytes"
            # 33 = server does not support resume, usually because the file is complete
            if ($now -ne $f.Size) { throw "incomplete $($f.Name): $now / $($f.Size) bytes (curl $code)" }
        }
    }
    if ($VerifyHash -and $f.Sha256) {
        Log "sha256 $($f.Name) ..."
        $h = (Get-FileHash -Algorithm SHA256 -Path $path).Hash.ToLowerInvariant()
        if ($h -ne $f.Sha256) { throw "sha256 mismatch for $($f.Name): $h" }
        Log "sha256 ok $($f.Name)"
    }
}

Log 'all files complete'
exit 0
