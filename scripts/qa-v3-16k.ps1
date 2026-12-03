# qa-v3-16k: 3-seed 16K QA on the v3 sparse-V container (target-serve binary).
# Gate: >=9/10 per seed, >=27/30 total (plan-50 quality gate).
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$wd = Join-Path $root 'rust-engine'
$out = Join-Path $root 'results\raw\v3-qa'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$exe = Join-Path $root 'rust-engine\target-serve\release\serve-500k.exe'
$seeds = @('11400714819323198485', '13787848793156543929', '10723151780598845931')
$total = 0
foreach ($s in $seeds) {
    $md = Join-Path $out "v3-s$s.md"
    $so = Join-Path $out "v3-s$s.out"
    $se = Join-Path $out "v3-s$s.err"
    $argv = @(
        '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
        '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', 'v3-16k',
        '--ctx', '16384', '--no-wht',
        '--plan', '..\fixtures\serve-500k-expert-plan.txt',
        '--questions', '..\fixtures\qa-gt16k-serve.tsv',
        '--decode', '320', '--think-budget', '32',
        '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
        '--seed', $s, '--skip-fast-check', '--v3',
        '--out', $md
    )
    $t = Get-Date
    $p = Start-Process -FilePath $exe -WorkingDirectory $wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $so -RedirectStandardError $se
    $sec = [math]::Round(((Get-Date) - $t).TotalSeconds, 1)
    if ($p.ExitCode -ne 0 -or -not (Test-Path $md)) {
        "v3 seed $s ${sec}s | RUN FAILED exit $($p.ExitCode)" | Tee-Object -FilePath (Join-Path $out 'sweep.txt') -Append
        continue
    }
    $score = & python (Join-Path $root 'scripts\qa-groundtruth.py') --fixture (Join-Path $root 'fixtures\qa-gt16k.json') --transcript $md 2>&1
    $score | Set-Content (Join-Path $out "v3-s$s.score.txt")
    $line = ($score | Select-String 'score:').Line
    $n = [int]([regex]::Match($line, '(\d+)/10').Groups[1].Value)
    $total += $n
    "v3 seed $s ${sec}s | $line" | Tee-Object -FilePath (Join-Path $out 'sweep.txt') -Append
}
"v3 total $total/30" | Tee-Object -FilePath (Join-Path $out 'sweep.txt') -Append
