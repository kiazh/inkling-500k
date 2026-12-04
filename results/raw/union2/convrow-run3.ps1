# Detached: wait for a real gap, validate the conv-row fix at 64, then 256 TP4W on/off.
$Raw  = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'
$Exe  = 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine\target-sub-union2\release\serve-500k-histfix.exe'
$base = @('C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
  '--ckpt-dir','C:\Users\kiash\inkling-500k\results\raw\prefill-chain','--ckpt-tag','srv30',
  '--ctx','499995','--plan','C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt',
  '--questions','C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv','--skip-fast-check')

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

$runs = @(
  @{ name='64-tp4w';  args=@('--spec-exact','64');  tp4w='1' },
  @{ name='256-tp4w'; args=@('--spec-exact','256'); tp4w='1' },
  @{ name='256-off';  args=@('--spec-exact','256'); tp4w='0' }
)
foreach ($r in $runs) {
  $log = "$Raw\convrow3-$($r.name).log"
  $got = $false
  for ($try = 1; $try -le 10; $try++) {
    Wait-Gap
    "## $($r.name) try $try $(Get-Date -Format o)" | Out-File "$Raw\convrow3-progress.txt" -Append -Encoding utf8
    $env:INKLING_BANK_GB = '4.5'
    if ($r.tp4w -eq '1') { $env:INKLING_TP4W = '1' } else { Remove-Item Env:INKLING_TP4W -ErrorAction SilentlyContinue }
    Push-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'
    try { & $Exe @base @($r.args) 2>&1 | Tee-Object -FilePath $log -Append }
    finally { Pop-Location; Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue }
    $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
    if ($t -match '== spec check') { $got = $true; "## $($r.name) OK try $try" | Out-File "$Raw\convrow3-progress.txt" -Append -Encoding utf8; break }
    Start-Sleep -Seconds 10
  }
  if (-not $got) { "## $($r.name) FAILED all tries" | Out-File "$Raw\convrow3-progress.txt" -Append -Encoding utf8 }
  if ($r.name -eq '64-tp4w') {
    $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
    if ($t -notmatch 'spec-check: PASS') { "## 64 failed, skipping 256" | Out-File "$Raw\convrow3-progress.txt" -Append -Encoding utf8; break }
  }
}
"## done $(Get-Date -Format o)" | Out-File "$Raw\convrow3-progress.txt" -Append -Encoding utf8
