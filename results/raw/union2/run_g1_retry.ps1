# Wait for the card, run g1 (--spec-exact 256), retry if a co-tenant killed the allocation.
$Raw = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'
$log = "$Raw\g1-spec-exact-256.log"
for ($try = 1; $try -le 6; $try++) {
  while (Get-Process serve-500k,prefill-chain -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 5 }
  Start-Sleep -Seconds 2
  "## g1 try $try $(Get-Date -Format o)" | Out-File "$Raw\g1-retry-progress.txt" -Append -Encoding utf8
  & pwsh -NoProfile -File "$Raw\gates.ps1" g1 *> "$Raw\g1-try$try.stdout.txt"
  $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
  if ($t -match '== spec check') { "## g1 OK try $try" | Out-File "$Raw\g1-retry-progress.txt" -Append -Encoding utf8; break }
  "## g1 failed try $try" | Out-File "$Raw\g1-retry-progress.txt" -Append -Encoding utf8
  Start-Sleep -Seconds 15
}
