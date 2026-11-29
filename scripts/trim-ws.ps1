# trim-ws.ps1 - periodically trim a file-backed working set while a long
# CPU job runs. Windows counts mmap'd GGUF pages in the process working set;
# on a 16 GB box a 27.8 GB source can fill RAM with evictable file cache.
# EmptyWorkingSet drops those pages; they are re-read from disk as needed.
#
#   powershell -NoProfile -File scripts\trim-ws.ps1 -ProcessName llama-quantize
#
# Safe to kill at any time.

param(
    [string]$ProcessName = 'llama-quantize',
    [int]$IntervalSec = 10,
    [int]$WaitStartSec = 120
)

$ErrorActionPreference = 'Stop'
$sig = '[DllImport("psapi.dll")] public static extern bool EmptyWorkingSet(IntPtr h);'
Add-Type -MemberDefinition $sig -Name PsapiTrim -Namespace W32 | Out-Null

$deadline = (Get-Date).AddSeconds($WaitStartSec)
while (-not (Get-Process -Name $ProcessName -ErrorAction SilentlyContinue)) {
    if ((Get-Date) -gt $deadline) { Write-Error "no $ProcessName within $WaitStartSec s"; exit 1 }
    Start-Sleep -Seconds 1
}
while ($p = Get-Process -Name $ProcessName -ErrorAction SilentlyContinue) {
    [W32.PsapiTrim]::EmptyWorkingSet($p.Handle) | Out-Null
    Start-Sleep -Seconds $IntervalSec
}
Write-Host "$ProcessName exited; trim loop end"
