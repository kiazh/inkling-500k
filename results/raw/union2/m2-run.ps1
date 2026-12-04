# m=2 verify (SPEC_ROWS=2), union off (the union shaders hardcode 4 rows), TP4W off.
$Raw  = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'
$Exe  = 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine\target-sub-union2\release\serve-500k-m2.exe'
function Busy { [bool](Get-Process serve-500k,prefill-chain -ErrorAction SilentlyContinue) }
function Wait-Gap {
  $q=$null; $t0=Get-Date
  while ($true) {
    if (Busy) { $q=$null } elseif ($null -eq $q) { $q=Get-Date }
    elseif (((Get-Date)-$q).TotalSeconds -ge 30) { return }
    if (((Get-Date)-$t0).TotalSeconds -ge 1800) { return }
    Start-Sleep -Milliseconds 500
  }
}
$runs = @(
  @{ name='16k'; ctx='16384';  tag='q16d3' },
  @{ name='500k'; ctx='499995'; tag='srv30' }
)
foreach ($r in $runs) {
  $log = "$Raw\m2-exact64-$($r.name).log"
  $argv = @('C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
    '--ckpt-dir','C:\Users\kiash\inkling-500k\results\raw\prefill-chain','--ckpt-tag',$r.tag,
    '--ctx',$r.ctx,'--plan','C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt',
    '--questions','C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv','--skip-fast-check',
    '--spec-exact','64','--expert-union-off')
  for ($try=1; $try -le 20; $try++) {
    Wait-Gap
    "## m2 $($r.name) try $try $(Get-Date -Format o)" | Out-File "$Raw\m2-progress.txt" -Append -Encoding utf8
    $env:INKLING_BANK_GB='4.5'
    Push-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'
    try { & $Exe @argv 2>&1 | Tee-Object -FilePath $log -Append }
    finally { Pop-Location; Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue }
    $t = if (Test-Path $log) { Get-Content $log -Raw } else { '' }
    if ($t -match '== spec check') { "## m2 $($r.name) OK try $try" | Out-File "$Raw\m2-progress.txt" -Append -Encoding utf8; break }
    Start-Sleep -Seconds 10
  }
}
"## done $(Get-Date -Format o)" | Out-File "$Raw\m2-progress.txt" -Append -Encoding utf8
