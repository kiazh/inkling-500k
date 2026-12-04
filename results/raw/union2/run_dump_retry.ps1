# Wait for the card, run the widened stage dump with TP4W, retry if a co-tenant wins.
$Raw = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'
$log = "$Raw\g1-dumpall-tp4w.log"
$exe = 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine\target-sub-union2\release\serve-500k.exe'
$argv = @('C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
  '--ckpt-dir','C:\Users\kiash\inkling-500k\results\raw\prefill-chain','--ckpt-tag','srv30',
  '--ctx','499995','--plan','C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt',
  '--questions','C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv','--skip-fast-check',
  '--spec-exact','2','--spec-stage')
for ($try = 1; $try -le 6; $try++) {
  while (Get-Process serve-500k,prefill-chain -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 5 }
  Start-Sleep -Seconds 2
  "## dump try $try $(Get-Date -Format o)" | Out-File "$Raw\dump-retry-progress.txt" -Append -Encoding utf8
  $env:INKLING_BANK_GB = '4.5'; $env:INKLING_TP4W = '1'
  Push-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'
  try { & $exe @argv 2>&1 | Tee-Object -FilePath $log -Append }
  finally { Pop-Location; Remove-Item Env:INKLING_BANK_GB,Env:INKLING_TP4W -ErrorAction SilentlyContinue }
  $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
  if ($t -match 'stage divergences') { "## dump OK try $try" | Out-File "$Raw\dump-retry-progress.txt" -Append -Encoding utf8; break }
  "## dump failed try $try" | Out-File "$Raw\dump-retry-progress.txt" -Append -Encoding utf8
  Start-Sleep -Seconds 15
}
