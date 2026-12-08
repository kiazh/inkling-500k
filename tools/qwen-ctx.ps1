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
    [string]$Server = 'http://127.0.0.1:8099'
)
$ErrorActionPreference = 'Stop'

function Invoke-Slot($url, $body) {
    $params = @{ Uri = $url; Method = 'Post'; ContentType = 'application/json'
                 SkipHttpErrorCheck = $true; TimeoutSec = 600 }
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
        "saved  {0}: {1} tokens, {2:N1} MB, {3:N0} ms" -f $r.filename, $r.n_saved, ($r.n_written/1MB), $r.timings.save_ms
    }
    'restore' {
        if ($Name -eq '') { throw '-Name is required for restore' }
        $r = Invoke-Slot "$Server/slots/$Slot`?id_slot=$Slot&action=restore" @{ filename = $Name }
        "restored {0}: {1} tokens, {2:N1} MB, {3:N0} ms" -f $r.filename, $r.n_restored, ($r.n_read/1MB), $r.timings.restore_ms
    }
    'erase' {
        $r = Invoke-Slot "$Server/slots/$Slot`?id_slot=$Slot&action=erase" @{ filename = '' }
        "erased slot $Slot"
    }
    'list' {
        $r = Invoke-RestMethod "$Server/slots" -TimeoutSec 30
        $r | ForEach-Object {
            "slot {0}: n_past={1}" -f $_.id_slot, $(if ($_.PSObject.Properties.Name -contains 'n_past') { $_.n_past } else { '?' })
        }
    }
}
