$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$wd = Join-Path $root 'rust-engine'
$out = Join-Path $root 'results\raw\speed-qa3'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$exe = Join-Path $wd 'target\release\serve-500k.exe'
$seeds = @('11400714819323198485', '2611923443488327891', '13249961062380153450')
$arms = @(
    @{ n = 'ffnctrl'; env = @{ INKLING_FAST_FFNCTRL = '1' }; a = @() },
    @{ n = 'fused'; env = @{}; a = @('--fused') }
)
$rows = @()
foreach ($s in $seeds) {
    foreach ($arm in $arms) {
        $name = $arm.n
        $tag = "s$s-$name"
        $o = Join-Path $out "$tag.md"
        $j = Join-Path $out "$tag.jsonl"
        $so = Join-Path $out "$tag.out"
        $se = Join-Path $out "$tag.err"
        Remove-Item $o, $j, $so, $se -Force -ErrorAction SilentlyContinue
        $argv = @(
            '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
            '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', 'q16d1',
            '--ctx', '16384', '--no-wht',
            '--plan', '..\fixtures\serve-500k-expert-plan.txt',
            '--questions', '..\fixtures\qa-gt16k-serve.tsv',
            '--decode', '320', '--think-budget', '32',
            '--temp', '0.6', '--top-p', '1.0', '--effort', 'high',
            '--seed', $s, '--skip-fast-check',
            '--out', $o, '--jsonl', $j
        ) + $arm.a
        $old = @{}
        foreach ($k in $arm.env.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); Set-Item -Path "Env:$k" -Value $arm.env[$k] }
        $t = Get-Date
        try {
            $p = Start-Process -FilePath $exe -WorkingDirectory $wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
                -RedirectStandardOutput $so -RedirectStandardError $se
        } finally {
            foreach ($k in $arm.env.Keys) { if ($null -eq $old[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item -Path "Env:$k" -Value $old[$k] } }
        }
        $sec = [math]::Round(((Get-Date) - $t).TotalSeconds, 1)
        if ($p.ExitCode -ne 0 -or -not (Test-Path $o)) {
            "FAIL $tag $sec s exit $($p.ExitCode)" | Add-Content (Join-Path $out 'summary.txt')
            Write-Host "FAIL $tag exit $($p.ExitCode)"
            continue
        }
        $score = python (Join-Path $root 'scripts\qa-groundtruth.py') --fixture (Join-Path $root 'fixtures\qa-gt16k.json') --transcript $o 2>&1
        $score | Set-Content (Join-Path $out "$tag.score.txt")
        $sm = [regex]::Match(($score -join "`n"), 'score:\s*(\d+)/10')
        $n = if ($sm.Success) { [int]$sm.Groups[1].Value } else { -1 }
        $rows += [pscustomobject]@{ seed = $s; arm = $name; score = $n }
        "$tag $sec s | score $n/10" | Add-Content (Join-Path $out 'summary.txt')
        Write-Host "$tag $sec s | $n/10"
    }
}
foreach ($n in @('ffnctrl', 'fused')) {
    $sum = ($rows | Where-Object { $_.arm -eq $n } | Measure-Object -Property score -Sum).Sum
    "TOTAL $n $sum/30 (dense baseline 24/30)" | Add-Content (Join-Path $out 'summary.txt')
    Write-Host "TOTAL $n $sum/30"
}
