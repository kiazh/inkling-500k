$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$wd = Join-Path $root 'rust-engine'
$out = Join-Path $root 'results\raw\sel-qa-sweep'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$exe = Join-Path $wd 'target\release\serve-500k.exe'
$seed = '11400714819323198485'
$arms = @(
    @{ n = 'dense'; a = @() },
    @{ n = 'f008'; a = @('--sel-gpu', '--sel-frac', '0.08', '--sel-lambda', '1.4') },
    @{ n = 'f011'; a = @('--sel-gpu', '--sel-frac', '0.11', '--sel-lambda', '1.4') },
    @{ n = 'f015'; a = @('--sel-gpu', '--sel-frac', '0.15', '--sel-lambda', '1.4') },
    @{ n = 'f022'; a = @('--sel-gpu', '--sel-frac', '0.22', '--sel-lambda', '1.4') }
)
foreach ($arm in $arms) {
    $name = $arm.n
    $o = Join-Path $out "$name.md"
    $j = Join-Path $out "$name.jsonl"
    $so = Join-Path $out "$name.out"
    $se = Join-Path $out "$name.err"
    Remove-Item $o, $j, $so, $se -Force -ErrorAction SilentlyContinue
    $argv = @(
        '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
        '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', 'q16d1',
        '--ctx', '16384', '--no-wht',
        '--plan', '..\fixtures\serve-500k-expert-plan.txt',
        '--questions', '..\fixtures\qa-gt16k-serve.tsv',
        '--decode', '320', '--think-budget', '32',
        '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
        '--seed', $seed, '--skip-fast-check',
        '--out', $o, '--jsonl', $j
    ) + $arm.a
    $t = Get-Date
    $p = Start-Process -FilePath $exe -WorkingDirectory $wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $so -RedirectStandardError $se
    $sec = [math]::Round(((Get-Date) - $t).TotalSeconds, 1)
    if ($p.ExitCode -ne 0 -or -not (Test-Path $o)) {
        "$name $sec s | RUN FAILED exit $($p.ExitCode)" | Add-Content (Join-Path $out 'sweep.txt')
        Write-Host "$name $sec s | RUN FAILED exit $($p.ExitCode)"
        continue
    }
    $score = python (Join-Path $root 'scripts\qa-groundtruth.py') --fixture (Join-Path $root 'fixtures\qa-gt16k.json') --transcript $o --gate 10 2>&1
    $score | Set-Content (Join-Path $out "$name.score.txt")
    $line = ($score | Select-String 'score:').Line
    "$name $sec s | $line" | Add-Content (Join-Path $out 'sweep.txt')
    Write-Host "$name $sec s | $line"
}
