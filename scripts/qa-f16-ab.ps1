# qa-f16-ab: F32 control vs F16 control (0.170 GB, +0.05% PPL), 16K QA gate >=9/10.
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$wd = Join-Path $root 'rust-engine'
$out = Join-Path $root 'results\raw\f16-control'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$exe = Join-Path $wd 'target-sub-b2\release\serve-500k.exe'
$common = @(
    '--ckpt-dir', (Join-Path $root 'results\raw\prefill-chain'), '--no-wht',
    '--ckpt-tag', 'q16d1', '--ctx', '16384',
    '--plan', (Join-Path $root 'fixtures\serve-500k-expert-plan.txt'),
    '--questions', (Join-Path $root 'fixtures\qa-gt16k-serve.tsv'),
    '--decode', '320', '--think-budget', '32',
    '--temp', '0.6', '--top-p', '1.0', '--effort', 'high', '--skip-fast-check'
)
$arms = @(
    @{ n = 'A-f32'; model = (Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf') },
    @{ n = 'B-f16'; model = (Join-Path $root 'models\inkling-ptqF16.gguf') }
)
foreach ($a in $arms) {
    $txt = Join-Path $out "qa-$($a.n).txt"
    $err = Join-Path $out "qa-$($a.n).err"
    $t = Get-Date
    $p = Start-Process -FilePath $exe -WorkingDirectory $wd `
        -ArgumentList (@($a.model) + $common + @('--out', $txt)) `
        -NoNewWindow -Wait -PassThru -RedirectStandardError $err
    $sec = [math]::Round(((Get-Date) - $t).TotalSeconds, 1)
    if ($p.ExitCode -ne 0 -or -not (Test-Path $txt)) {
        "$($a.n) ${sec}s RUN FAILED exit $($p.ExitCode)" | Tee-Object -FilePath (Join-Path $out 'ab.txt') -Append
        continue
    }
    $score = & python (Join-Path $root 'scripts\qa-groundtruth.py') --fixture (Join-Path $root 'fixtures\qa-gt16k.json') --transcript $txt 2>&1
    $score | Set-Content (Join-Path $out "qa-$($a.n).score.txt")
    $line = ($score | Select-String 'score:').Line
    "$($a.n) ${sec}s | $line" | Tee-Object -FilePath (Join-Path $out 'ab.txt') -Append
}
