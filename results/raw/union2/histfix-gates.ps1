# spec-exactness history fix: validation + gates, waiting for the card.
# One job at a time: waits for a 20 s window with no serve/prefill/llama process.
$ErrorActionPreference = 'Continue'
$Raw    = 'C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2'
$Exe    = 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine\target-sub-union2\release\serve-500k-histfix.exe'
$Model  = 'C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt   = 'C:\Users\kiash\inkling-500k\results\raw\prefill-chain'
$Plan   = 'C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt'
$Q500   = 'C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv'
$Qa     = 'C:\Users\kiash\inkling-500k\fixtures\qa-gt16k-serve.tsv'
$Prog   = "$Raw\histfix-progress.txt"

function Busy {
  [bool](Get-Process | Where-Object { $_.ProcessName -match 'serve-500k|prefill-chain|llama-server' })
}
function Wait-Idle([int]$need = 20) {
  $quiet = $null
  while ($true) {
    if (Busy) { $quiet = $null }
    elseif ($null -eq $quiet) { $quiet = Get-Date }
    elseif (((Get-Date) - $quiet).TotalSeconds -ge $need) { return $true }
    Start-Sleep -Milliseconds 500
  }
}
function Note($s) { "$s $(Get-Date -Format o)" | Out-File $Prog -Append -Encoding utf8 }
function Run500($log, [string[]]$flags) {
  Wait-Idle | Out-Null
  Note "## $log"
  Push-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'
  try { & $Exe @argv500 @flags 2>&1 | Tee-Object -FilePath "$Raw\$log" }
  finally { Pop-Location }
}

$argv500 = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
             '--questions', $Q500, '--plan', $Plan, '--skip-fast-check')

# ---- G0: the 2-pass stage dump with TP4W; visit 6 must be 0.00e0.
$env:INKLING_BANK_GB = '4.5'; $env:INKLING_TP4W = '1'; $env:INKLING_HIST_TRACE = '1'
Run500 'histfix-stage2.log' @('--spec-exact', '2', '--spec-stage')
Remove-Item Env:INKLING_HIST_TRACE -ErrorAction SilentlyContinue
$stage = Get-Content "$Raw\histfix-stage2.log" -Raw -ErrorAction SilentlyContinue
if ($stage -match 'no visit differs above 1e-5') { Note '## G0 PASS (no visit >1e-5)' } else { Note '## G0 see log' }

# ---- G1: 0/256 x3, TP4W on (the exact SWA planes).
foreach ($i in 1..3) {
  $env:INKLING_BANK_GB = '4.5'; $env:INKLING_TP4W = '1'
  Run500 "histfix-exact256-tp4w-r$i.log" @('--spec-exact', '256')
}
Remove-Item Env:INKLING_TP4W -ErrorAction SilentlyContinue

# ---- G2: 0/256 x3, TP4W off (the 329.9 ms / 2,504 dispatch configuration).
foreach ($i in 1..3) {
  $env:INKLING_BANK_GB = '4.5'
  Run500 "histfix-exact256-r$i.log" @('--spec-exact', '256')
}

# ---- G3: 64 ids (TP4W, the exact gate arm).
$env:INKLING_BANK_GB = '4.5'; $env:INKLING_TP4W = '1'
Run500 'histfix-ids64.log' @('--spec-exact', '64', '--spec-ids', "$Raw\histfix-ids64.txt")
Remove-Item Env:INKLING_TP4W -ErrorAction SilentlyContinue

# ---- G4: 16K QA, 3 seeds x (default, INKLING_PASS0_HIST=1). CPU scoring after.
Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue
$argvqa = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d3', '--ctx', '16384',
            '--plan', $Plan, '--questions', $Qa, '--decode', '320',
            '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0',
            '--effort', 'high', '--skip-fast-check')
foreach ($s in '11400714819323198485', '13787848793156543929', '10723151780598845931') {
  foreach ($arm in 'default', 'pass0') {
    $out = "$Raw\qa16k-histfix-$arm-s$s.txt"
    if (Test-Path $out) { continue }
    Wait-Idle | Out-Null
    Note "## G4 qa $arm seed $s"
    if ($arm -eq 'pass0') { $env:INKLING_PASS0_HIST = '1' }
    Push-Location 'C:\Users\kiash\inkling-500k-wt\union2\rust-engine'
    try {
      & $Exe @argvqa --seed $s --out $out 2>&1 |
        Tee-Object -FilePath "$Raw\qa16k-histfix-$arm-s$s.log"
    } finally {
      Pop-Location
      Remove-Item Env:INKLING_PASS0_HIST -ErrorAction SilentlyContinue
    }
  }
}
foreach ($s in '11400714819323198485', '13787848793156543929', '10723151780598845931') {
  foreach ($arm in 'default', 'pass0') {
    $out = "$Raw\qa16k-histfix-$arm-s$s.txt"
    if (Test-Path $out) {
      python C:\Users\kiash\inkling-500k\scripts\qa-groundtruth.py `
        --fixture C:\Users\kiash\inkling-500k\fixtures\qa-gt16k.json --transcript $out 2>&1 |
        Tee-Object -FilePath "$Raw\qa16k-histfix-$arm-s$s.score.txt"
    }
  }
}
Note '## histfix batch done'
