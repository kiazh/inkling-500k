# union2 GPU gates. One gate per invocation; every log carries a device header.
# Usage: pwsh -File gates.ps1 <g1|g2l0|g2l0legacy|g2l5|udiff|ab-union|ab-perrow|cc-union|cc-perrow|m1|m1legacy|qa>
param([Parameter(Mandatory=$true)][string]$Gate)

$ErrorActionPreference = 'Stop'
$Exe   = 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine\target-sub-union2\release\serve-500k.exe'
$Model = 'C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt  = 'C:\Users\kiash\inkling-500k\results\raw\prefill-chain'
$Plan  = 'C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt'
$Q1    = 'C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions-1.tsv'
$QN    = 'C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv'
$Qa    = 'C:\Users\kiash\inkling-500k\fixtures\qa-gt16k-serve.tsv'
$Raw   = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'

$Base = @($Model,'--ckpt-dir',$Ckpt,'--ctx','499995','--plan',$Plan,'--skip-fast-check')
# The union's 32-slot tail raises the pin plan 2.86 -> 3.21 GB and device-local to 9.24 GB;
# the Tp4 score plane (183 MiB) then fails on the 10 GB card even when idle (dedicated
# 0.43 GB held by the desktop). 4.50 GB budget pins 2.61 GB -- the 26-slot pin size --
# and leaves 32 tail slots. Cache composition only; exactness is unaffected.
$env:INKLING_BANK_GB = '4.5'

function Header([string]$log) {
  "# gate $Gate  $(Get-Date -Format o)" | Out-File -FilePath $log -Encoding utf8
  $gpu = Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty CounterSamples | Where-Object { $_.CookedValue -gt 2 } |
    ForEach-Object { '{0}={1:N1}%' -f $_.InstanceName,$_.CookedValue }
  $procs = Get-Process | Where-Object { $_.ProcessName -match 'serve-500k|prefill-chain|llama' } |
    ForEach-Object { '{0}:{1}' -f $_.ProcessName,$_.Id }
  "# gpu: $($gpu -join ' ')" | Out-File -FilePath $log -Append -Encoding utf8
  "# procs: $($procs -join ' ')" | Out-File -FilePath $log -Append -Encoding utf8
}

function Run([string]$log, [string[]]$argv, [hashtable]$envs = @{}) {
  Header $log
  $saved = @{}
  $cwd = (Get-Location).Path
  Set-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'   # ../fixtures/prompt-500k.ids
  foreach ($k in $envs.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); Set-Item -Path "Env:$k" -Value $envs[$k] }
  try { & $Exe @argv 2>&1 | Tee-Object -FilePath $log -Append }
  finally {
    Set-Location $cwd
    foreach ($k in $envs.Keys) {
      if ($null -eq $saved[$k]) { Remove-Item -Path "Env:$k" -ErrorAction SilentlyContinue }
      else { Set-Item -Path "Env:$k" -Value $saved[$k] }
    }
  }
  "# exit $LASTEXITCODE" | Out-File -FilePath $log -Append -Encoding utf8
}

switch ($Gate) {
  'g1'          { Run "$Raw\g1-spec-exact-256.log" ($Base + @('--ckpt-tag','srv30','--questions',$QN,'--spec-exact','256','--spec-ids',"$Raw\g1-spec-exact-256.ids")) }
  'g2l0'        { Run "$Raw\g2-ab-layer0.log"        ($Base + @('--ckpt-tag','srv30','--questions',$QN,'--spec-check','2')) @{INKLING_SPEC_ATTN_AB='0'} }
  'g2l0legacy'  { Run "$Raw\g2-ab-layer0-legacy.log" ($Base + @('--ckpt-tag','srv30','--questions',$QN,'--spec-check','2')) @{INKLING_SPEC_ATTN_AB='0';INKLING_SWA_LEGACY='1'} }
  'g2l5'        { Run "$Raw\g2-ab-layer5.log"        ($Base + @('--ckpt-tag','srv30','--questions',$QN,'--spec-check','2')) @{INKLING_SPEC_ATTN_AB='5'} }
  'udiff'       { Run "$Raw\g-u2-uniondiff.log"      ($Base + @('--ckpt-tag','srv30','--questions',$QN,'--spec-check','1','--expert-union-diff')) }
  'ab-union'    { Run "$Raw\g-u4-pass-union.log"     ($Base + @('--ckpt-tag','srv30','--questions',$QN,'--spec-check','64')) }
  'ab-perrow'   { Run "$Raw\g-u4-pass-perrow.log"    ($Base + @('--ckpt-tag','srv30','--questions',$QN,'--spec-check','64','--expert-union-off')) }
  'cc-union'    { Run "$Raw\g-u4-count-union.log"    ($Base + @('--ckpt-tag','srv30','--questions',$Q1,'--count-commands')) }
  'cc-perrow'   { Run "$Raw\g-u4-count-perrow.log"   ($Base + @('--ckpt-tag','srv30','--questions',$Q1,'--count-commands','--expert-union-off')) }
  'm1'          { Run "$Raw\g3-m1-64-default.log"    ($Base + @('--ckpt-tag','srv30','--questions',$Q1,'--no-wht','--decode','64','--temp','0','--top-p','1.0','--logits-hash','--out',"$Raw\g3-m1-64-default.jsonl")) }
  'm1legacy'    { Run "$Raw\g3-m1-64-legacy.log"     ($Base + @('--ckpt-tag','srv30','--questions',$Q1,'--no-wht','--decode','64','--temp','0','--top-p','1.0','--logits-hash','--out',"$Raw\g3-m1-64-legacy.jsonl")) @{INKLING_SWA_LEGACY='1'} }
  'qa' {
    $qabase = @($Model,'--ckpt-dir',$Ckpt,'--ckpt-tag','q16d3','--ctx','16384','--plan',$Plan,
                '--questions',$Qa,'--decode','320','--think-budget','32','--temp','0.6','--top-p','1.0',
                '--effort','high','--skip-fast-check')
    foreach ($s in '11400714819323198485','13787848793156543929','10723151780598845931') {
      Run "$Raw\qa16k-union-s$s.log" ($qabase + @('--seed',$s,'--out',"$Raw\qa16k-union-s$s.txt")) @{}
      Run "$Raw\qa16k-legacy-s$s.log" ($qabase + @('--seed',$s,'--out',"$Raw\qa16k-legacy-s$s.txt")) @{INKLING_SWA_LEGACY='1'}
    }
  }
  default { throw "unknown gate $Gate" }
}
