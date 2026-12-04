# Oracle test: sequential-replay history kept for the spec pass (INKLING_HIST_ORACLE=1), TP4W on.
$Raw  = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'
$Exe  = 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine\target-sub-union2\release\serve-500k-histfix.exe'
$base = @('C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
  '--ckpt-dir','C:\Users\kiash\inkling-500k\results\raw\prefill-chain','--ckpt-tag','srv30',
  '--ctx','499995','--plan','C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt',
  '--questions','C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv','--skip-fast-check')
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
foreach ($n in @(64,256)) {
  $log = "$Raw\oracle-exact$n.log"
  for ($try = 1; $try -le 20; $try++) {
    Wait-Gap
    "## oracle $n try $try $(Get-Date -Format o)" | Out-File "$Raw\oracle-progress.txt" -Append -Encoding utf8
    $env:INKLING_BANK_GB='4.5'; $env:INKLING_TP4W='1'; $env:INKLING_HIST_ORACLE='1'
    Push-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'
    try { & $Exe @base '--spec-exact' "$n" 2>&1 | Tee-Object -FilePath $log -Append }
    finally { Pop-Location; Remove-Item Env:INKLING_BANK_GB,Env:INKLING_TP4W,Env:INKLING_HIST_ORACLE -ErrorAction SilentlyContinue }
    $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
    if ($t -match '== spec check') { "## oracle $n OK try $try" | Out-File "$Raw\oracle-progress.txt" -Append -Encoding utf8; break }
    Start-Sleep -Seconds 10
  }
  $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
  if ($t -notmatch 'spec-check: PASS') { "## oracle $n not PASS; stop" | Out-File "$Raw\oracle-progress.txt" -Append -Encoding utf8; break }
}
"## done $(Get-Date -Format o)" | Out-File "$Raw\oracle-progress.txt" -Append -Encoding utf8
