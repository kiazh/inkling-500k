# Park a llama-server context on NVMe and swap it back later.
#
# Validated 2026-12-07 (results/raw/qwen/slots/): a 5,002-token context saves to 224 MB in
# 307 ms and restores in 316 ms; the next request then reports prompt_n=4 cache_n=4997 and
# returns in 0.1 s instead of paying a full prefill.
#
# This is how you run several projects on one 10 GB card: keep one context resident, park the
# rest on disk, swap in seconds. At a 262144 window the KV is ~1.4 GiB, so expect a few
# seconds per swap (not measured yet) instead of a ~40 minute prefill.
#
# Requires the server to be started with --slot-save-path (qwen-serve.ps1 sets it).
param(
    [Parameter(Mandatory=$true)][ValidateSet('save','restore','erase','list')][string]$Action,
    [string]$Name = '',
    [int]$Slot = 0,
    [string]$Server = 'http://127.0.0.1:8099',
    [string]$ApiKey = '',
    [switch]$AsJson
)
$ErrorActionPreference = 'Stop'

$address = [uri]$Server
if (-not $address.IsAbsoluteUri -or $address.Scheme -notin 'http','https' -or $address.UserInfo -or $address.Query -or $address.Fragment) {
    throw 'Use a plain HTTP(S) server base address.'
}
$Server = $Server.TrimEnd('/')
if (-not $ApiKey -and $address.IsLoopback -and $address.Port -eq 8099) {
    $privateKeyFile = Join-Path $env:TEMP 'opencode\api-key.txt'
    if (Test-Path -LiteralPath $privateKeyFile -PathType Leaf) {
        $ApiKey = [IO.File]::ReadAllText($privateKeyFile).Trim()
    }
}
$headers = @{}
if ($ApiKey) {
    if (-not $address.IsLoopback -and $address.Scheme -ne 'https') {
        throw 'Refusing to send a credential over non-loopback plain HTTP.'
    }
    $headers.Authorization = "Bearer $ApiKey"
}

function Invoke-Slot($url, $body) {
    $params = @{ Uri = $url; Method = 'Post'; ContentType = 'application/json'
                 SkipHttpErrorCheck = $true; TimeoutSec = 600; Headers = $headers }
    if ($body) { $params.Body = ($body | ConvertTo-Json) }
    $r = Invoke-WebRequest @params
    $j = if ($r.Content) { $r.Content | ConvertFrom-Json } else { $null }
    if ($r.StatusCode -ne 200) {
        throw ("HTTP {0}: {1}" -f $r.StatusCode, $r.Content)
    }
    return $j
}

switch ($Action) {
    'save' {
        if ($Name -eq '') { throw '-Name is required for save' }
        $r = Invoke-Slot "$Server/slots/$Slot`?id_slot=$Slot&action=save" @{ filename = $Name }
        if($AsJson){$r|ConvertTo-Json -Compress -Depth 8; return}
        "saved  {0}: {1} tokens, {2:N1} MB, {3:N0} ms" -f $r.filename, $r.n_saved, ($r.n_written/1MB), $r.timings.save_ms
    }
    'restore' {
        if ($Name -eq '') { throw '-Name is required for restore' }
        $r = Invoke-Slot "$Server/slots/$Slot`?id_slot=$Slot&action=restore" @{ filename = $Name }
        if($AsJson){$r|ConvertTo-Json -Compress -Depth 8; return}
        "restored {0}: {1} tokens, {2:N1} MB, {3:N0} ms" -f $r.filename, $r.n_restored, ($r.n_read/1MB), $r.timings.restore_ms
    }
    'erase' {
        $r = Invoke-Slot "$Server/slots/$Slot`?id_slot=$Slot&action=erase" @{ filename = '' }
        "erased slot $Slot"
    }
    'list' {
        $r = Invoke-RestMethod "$Server/slots" -Headers $headers -TimeoutSec 30
        $r | ForEach-Object {
            "slot {0}: prompt_tokens={1}, busy={2}" -f $_.id, $_.n_prompt_tokens, $_.is_processing
        }
    }
}
