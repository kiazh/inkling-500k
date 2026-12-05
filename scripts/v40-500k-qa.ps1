# v40-500k-qa.ps1: post-capture pipeline for the 500K V40 cell.
#   1. move kv48-srv30v3-*.bin + v3-srv30v3-*.f32 from the prefill's cwd-relative
#      output dir (C:\Users\kiash\results\raw\prefill-chain) into the repo
#   2. convert the f32 capture to .v40 sidecars (tag srv30v3)
#   3. hardlink the checkpoint .bin slots next to the .v40 so one dir serves both
#   4. run the matched 10Q pair with the combined binary (IQ4_XS + fused):
#        ref  = srv30 (q4 KV, no --v40)      v40 = srv30v3 (V40 KV, --v40)
#   5. score with qa-groundtruth (qa-gt16k.json) and print score/p50/tok/s/TTFT/bytes
# Gates: QA >= 6/10 (the same-window IQ4_XS-only arm) and bytes/token <= 7.4 GB.
param(
    [switch]$SkipMove,
    [switch]$SkipConvert
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wd = Join-Path $Root 'rust-engine'
$Exe = 'C:\Users\kiash\AppData\Local\Temp\opencode\integrate-exes\combo.exe'
$Src = 'C:\Users\kiash\results\raw\prefill-chain'
$Dst = Join-Path $Root 'results\raw\prefill-chain'
$Ck = Join-Path $Root 'results\raw\v40\ckpt500k'
$Out = Join-Path $Root 'results\raw\decv\qa500k'
$py = 'C:\Users\kiash\AppData\Local\Programs\Python\Python312\python.exe'
New-Item -ItemType Directory -Force $Out | Out-Null

if (-not $SkipMove) {
    $caps = @(Get-ChildItem $Src -Filter 'v3-srv30v3-s05.f32' -ErrorAction SilentlyContinue)
    if (-not $caps) { throw "no 500K capture at $Src\v3-srv30v3-s05.f32" }
    foreach ($f in Get-ChildItem $Src -Filter 'kv48-srv30v3-s*.bin') { Move-Item $f.FullName (Join-Path $Dst $f.Name) -Force }
    foreach ($f in Get-ChildItem $Src -Filter 'v3-srv30v3-s*.f32') { Move-Item $f.FullName (Join-Path $Dst $f.Name) -Force }
    "moved $(@(Get-ChildItem $Dst -Filter 'v3-srv30v3-s*.f32').Count) captures and $(@(Get-ChildItem $Dst -Filter 'kv48-srv30v3-s*.bin').Count) slots"
}
if (-not $SkipConvert) {
    & $py (Join-Path $Root 'scripts\v40_pack.py') --convert --cap-dir results\raw\prefill-chain `
        --cap-tag srv30v3 --tag srv30v3 --slots 5,11,17,23 --qslot 5 --out-dir results\raw\v40\ckpt500k
    if ($LASTEXITCODE -ne 0) { throw 'v40_pack convert failed' }
}
New-Item -ItemType Directory -Force $Ck | Out-Null
foreach ($f in Get-ChildItem $Dst -Filter 'kv48-srv30v3-s*.bin') {
    $t = Join-Path $Ck $f.Name
    if (-not (Test-Path $t)) { New-Item -ItemType HardLink -Path $t -Target $f.FullName | Out-Null }
}

& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire v40qa 'V40 500K 10Q pair'
if ($LASTEXITCODE -ne 0) { throw 'GPU busy; retry' }
$rows = @()
try {
    $cells = @(
        @{ n = 'ref-iq4xs-fused'; ckpt = $Dst; tag = 'srv30'; v40 = $false },
        @{ n = 'v40-iq4xs-fused'; ckpt = $Ck; tag = 'srv30v3'; v40 = $true }
    )
    foreach ($c in $cells) {
        $D = Join-Path $Out $c.n
        New-Item -ItemType Directory -Force $D | Out-Null
        $md = Join-Path $D 'answers.md'; $jsonl = Join-Path $D 'answers.jsonl'
        $env:INKLING_IQ4XS_WEIGHTS = '1'
        $env:INKLING_BANK_MB = '2048'
        $env:INKLING_SLOT_CAP_MB = '256'
        $cli = @('..\models\inkling-ptqAn.gguf', '--ckpt-dir', $c.ckpt, '--ckpt-tag', $c.tag,
            '--ctx', '499995', '--plan', '..\fixtures\serve-500k-expert-plan.txt',
            '--questions', '..\fixtures\qa-gt16k-serve.tsv', '--decode', '320',
            '--temp', '0.6', '--top-p', '1.0', '--seed', '0x9e3779b97f4a7c15',
            '--skip-fast-check', '--fused', '--no-repeat-ngram-family', '4',
            '--out', $md, '--jsonl', $jsonl)
        if ($c.v40) { $cli += '--v40' }
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList ($cli -join ' ') `
            -PassThru -NoNewWindow -RedirectStandardOutput (Join-Path $D 'serve.out') `
            -RedirectStandardError (Join-Path $D 'serve.log')
        while (-not $p.HasExited) { Start-Sleep -Seconds 5 }
        $p.WaitForExit()
        Remove-Item Env:INKLING_IQ4XS_WEIGHTS, Env:INKLING_BANK_MB, Env:INKLING_SLOT_CAP_MB -ErrorAction SilentlyContinue
        $score = -1
        if (Test-Path $md) {
            & $py (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture (Join-Path $Root 'fixtures\qa-gt16k.json') `
                --transcript $md --gate 10 *> (Join-Path $D 'score.txt')
            $st = Get-Content (Join-Path $D 'score.txt') -Raw
            if ($st -match 'score:\s*(\d+)/10') { $score = [int]$Matches[1] }
        }
        $p50 = $null; $toks = $null; $ttft = $null
        if (Test-Path $jsonl) {
            $rs = @(Get-Content $jsonl | Where-Object { $_.Trim().StartsWith('{') } | ForEach-Object { $_ | ConvertFrom-Json })
            if ($rs) {
                $p50 = [math]::Round((($rs | Measure-Object p50_ms -Average).Average), 1)
                $toks = [math]::Round((($rs | Measure-Object tok_s -Average).Average), 2)
                $ttft = [math]::Round((($rs | Measure-Object ttft_ms -Average).Average), 0)
            }
        }
        $rows += [pscustomobject]@{ cell = $c.n; score = $score; p50 = $p50; tok_s = $toks; ttft = $ttft; exit = $p.ExitCode }
        $rows[-1] | Format-Table -AutoSize | Out-String | Write-Host
    }
} finally {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release v40qa | Out-Null
}

# bytes/token: KV read is the measured engine stride. 8 global visits x 8 KV heads x 500,507 keys.
$nk = 500507
$kvQ4 = 8 * 8 * $nk * 160 / 1e9
$kvV40 = 8 * 8 * $nk * 120 / 1e9
$rows | ConvertTo-Json -Depth 3 | Set-Content (Join-Path $Out 'v40-500k.json') -Encoding utf8
$t = @('# V40 500K 10Q (decode 320, temp 0.6, family ban 4, fused, IQ4_XS)', '',
    '| cell | QA | p50 ms | tok/s | TTFT ms | exit |', '|---|---:|---:|---:|---:|---:|')
foreach ($r in $rows) { $t += "| $($r.cell) | $($r.score)/10 | $($r.p50) | $($r.tok_s) | $($r.ttft) | $($r.exit) |" }
$t += ''
$t += "KV stride: q4 $([math]::Round($kvQ4,3)) GB/token; V40 $([math]::Round($kvV40,3)) GB/token; delta $([math]::Round($kvQ4 - $kvV40,3)) GB."
$t += 'Token bytes: 8.18 GB (measured, IQ4_XS combo) - the KV delta = the V40 token bytes.'
$t += 'Gate: QA >= 6/10 and bytes <= 7.4 GB; revert if QA <= 5/10.'
$t | Set-Content (Join-Path $Out 'v40-500k.md') -Encoding utf8
"V40-500K-DONE"
