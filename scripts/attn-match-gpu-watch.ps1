param()
$root = "C:\Users\kiash\inkling-500k"
Set-Location $root
if (Test-Path "$root\results\raw\attn-match-192k\run.done") { exit 0 }
$busy = Get-Process -Name llama-server,serve-500k,prefill-chain,prefill-attn,layer-test,vk-bench -ErrorAction SilentlyContinue
if ($busy) { exit 0 }
$lock = "$root\results\raw\attn-match-192k\started.lock"
if (Test-Path $lock) { if (((Get-Date) - (Get-Item $lock).LastWriteTime).TotalMinutes -lt 180) { exit 0 } }
Start-Process pwsh -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"$root\scripts\attn-match-gpu-once.ps1" -WindowStyle Hidden
Start-Sleep -Seconds 2
'launched'
