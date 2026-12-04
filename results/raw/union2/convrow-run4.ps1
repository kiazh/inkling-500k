# Detached: 256 with TP4W on, then off, on the conv-row binary; 30 s quiet claim.
$Raw  = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'
$Exe  = 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine\target-sub-union2\release\serve-500k-histfix.exe'
$base = @('C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
  '--ckpt-dir','C:\Users\kiash\inkling-500k\results\raw\prefill-chain','--ckpt-tag','srv30',
  '--ctx','499995','--plan','C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt',
  '--questions','C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv','--skip-fast-check',
  '--spec-exact','256')
function Busy { [bool](Get-Process serve-500k,prefill-chain -ErrorAction SilentlyContinue) }
function Wait-Gap {
  $quiet = $null; $t0 = Get-Date
  while ($true) {
    if (Busy) { $quiet = $null }
    elseif ($null -eq $quiet) { $quiet = Get-Date }
    elseif (((Get-Date) - $quiet).TotalSeconds -ge 30) { return }
    if (((Get-Date) - $t0).TotalSeconds -ge 1800) { return }
    Start-Sleep -Milliseconds 500
  }
}
foreach ($cfg in @('tp4w','off')) {
  $log = "$Raw\convrow4-256-$cfg.log"
  for ($try = 1; $try -le 20; $try++) {
    Wait-Gap
    "## 256-$cfg try $try $(Get-Date -Format o)" | Out-File "$Raw\convrow4-progress.txt" -Append -Encoding utf8
    $env:INKLING_BANK_GB = '4.5'
    if ($cfg -eq 'tp4w') { $env:INKLING_TP4W = '1' } else { Remove-Item Env:INKLING_TP4W -ErrorAction SilentlyContinue }
    Push-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'
    try { & $Exe @base 2>&1 | Tee-Object -FilePath $log -Append }
    finally { Pop-Location; Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue }
    $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
    if ($t -match '== spec check') { "## 256-$cfg OK try $try" | Out-File "$Raw\convrow4-progress.txt" -Append -Encoding utf8; break }
    Start-Sleep -Seconds 10
  }
}
"## done $(Get-Date -Format o)" | Out-File "$Raw\convrow4-progress.txt" -Append -Encoding utf8
