# Fallback baseline: four sequential m=1 tokens (the exact-by-construction verify), srv30 500K.
$Raw  = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'
$Exe  = 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine\target-sub-union2\release\serve-500k-histfix.exe'
$base = @('C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
  '--ckpt-dir','C:\Users\kiash\inkling-500k\results\raw\prefill-chain','--ckpt-tag','srv30',
  '--ctx','499995','--plan','C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt',
  '--questions','C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions-1.tsv','--skip-fast-check',
  '--decode','4','--temp','0','--top-p','1.0')
function Busy { [bool](Get-Process serve-500k,prefill-chain -ErrorAction SilentlyContinue) }
function Wait-Gap {
  $q = $null; $t0 = Get-Date
  while ($true) {
    if (Busy) { $q = $null }
    elseif ($null -eq $q) { $q = Get-Date }
    elseif (((Get-Date) - $q).TotalSeconds -ge 30) { return }
    if (((Get-Date) - $t0).TotalSeconds -ge 1800) { return }
    Start-Sleep -Milliseconds 500
  }
}
$log = "$Raw\fallback-decode4.log"
for ($try = 1; $try -le 20; $try++) {
  Wait-Gap
  "## fallback decode4 try $try $(Get-Date -Format o)" | Out-File "$Raw\fallback-progress.txt" -Append -Encoding utf8
  $env:INKLING_BANK_GB='4.5'
  Push-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'
  try { & $Exe @base 2>&1 | Tee-Object -FilePath $log -Append }
  finally { Pop-Location; Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue }
  $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
  if ($t -match 'answer 4 tok') { "## fallback OK try $try" | Out-File "$Raw\fallback-progress.txt" -Append -Encoding utf8; break }
  Start-Sleep -Seconds 10
}
"## done $(Get-Date -Format o)" | Out-File "$Raw\fallback-progress.txt" -Append -Encoding utf8
