if (Test-Path C:\Users\kiash\inkling-500k\.gpu-owner-m5) { Write-Host GPU reserved for M5; waiting; exit 0 }
param(
    [string]$OutRoot = 'kv-synth-ppl',
    [int]$TriesPerCase = 8,
    [int]$WaitMinutes = 420
)

# Remaining quality cases, one GPU job at a time, retried when the Track M4
# owner kills llama-perplexity to take the GPU.

$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root 'build\llama-b12810-xkv\build-vulkan\bin\llama-perplexity.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$prompt = Join-Path $root 'fixtures\prompt-32k.txt'
$corr = Join-Path $root 'results\raw\kv4-dump-32k'
$deadline = (Get-Date).AddMinutes($WaitMinutes)

$cases = @(
    @{ tag = 'ppl-g2-r8';   share = 'global2'; synth = "$corr\corr-g2-r8.bin" },
    @{ tag = 'ppl-g1-plain'; share = 'global1'; synth = '' },
    @{ tag = 'ppl-g1-id';   share = 'global1'; synth = "$corr\corr-g1-id.bin" },
    @{ tag = 'ppl-g1-r4';   share = 'global1'; synth = "$corr\corr-g1-r4.bin" },
    @{ tag = 'ppl-g1-r8';   share = 'global1'; synth = "$corr\corr-g1-r8.bin" }
)

function Log-Ppl([string]$path) {
    if (-not (Test-Path $path)) { return $null }
    $m = Select-String -Path $path -Pattern 'Final estimate: PPL' -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($m) { return $m.Line }
    return $null
}

foreach ($c in $cases) {
    $logDir = Join-Path $root "results\raw\$OutRoot\$($c.tag)"
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    if (Test-Path (Join-Path $logDir 'ppl.txt')) {
        $done = Get-Content (Join-Path $logDir 'ppl.txt') -Raw
        if ($done -match 'Final estimate') { "skip $($c.tag) done" | Add-Content (Join-Path $root "results\raw\$OutRoot\rest.txt"); continue }
    }

    $ok = $false
    for ($i = 1; $i -le $TriesPerCase -and -not $ok; $i++) {
        if ((Get-Date) -gt $deadline) { break }
        $busy = Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue
        while ($busy) {
            Start-Sleep -Seconds 10
            $busy = Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue
            if ((Get-Date) -gt $deadline) { break }
        }
        $env:INKLING_KV_SHARE = $c.share
        if ($c.synth) { $env:INKLING_KV_SYNTH = $c.synth } else { Remove-Item Env:\INKLING_KV_SYNTH -ErrorAction SilentlyContinue }
        "tag=$($c.tag) share=$($c.share) synth=$($c.synth) try=$i start=$(Get-Date -Format o)" | Set-Content (Join-Path $logDir 'argv.txt')
        $errPath = Join-Path $logDir "stderr-try$i.log"
        $outPath = Join-Path $logDir "stdout-try$i.log"
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $p = Start-Process $exe -ArgumentList @(
            '-m', $model, '-f', $prompt,
            '-c', '4096', '-b', '2048', '-ub', '256',
            '-ngl', '99', '--n-cpu-moe', '0', '-fa', 'on',
            '-ctk', 'q4_0', '-ctv', 'q4_0', '--chunks', '4'
        ) -NoNewWindow -PassThru -RedirectStandardOutput $outPath -RedirectStandardError $errPath
        $null = $p.WaitForExit(3600000)
        $sw.Stop()
        $ppl = Log-Ppl $errPath
        "try=$i exit=$($p.ExitCode) elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds,1)) ppl=$(if ($ppl) { 'yes' } else { 'no' })" | Add-Content (Join-Path $logDir 'retries.txt')
        if ($ppl) {
            Copy-Item $errPath (Join-Path $logDir 'stderr.log') -Force
            Copy-Item $outPath (Join-Path $logDir 'stdout.log') -Force
            "PPL: $ppl" | Set-Content (Join-Path $logDir 'ppl.txt')
            $loop = (Select-String -Path $errPath -Pattern 'kv_synth:' -ErrorAction SilentlyContinue | ForEach-Object { $_.Line.Trim() }) -join ' | '
            "kv_synth: $loop" | Add-Content (Join-Path $logDir 'ppl.txt')
            "$($c.tag) $ppl tries=$i elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds,1))" | Add-Content (Join-Path $root "results\raw\$OutRoot\rest.txt")
            $ok = $true
        }
    }
    if (-not $ok) { "$($c.tag) FAILED" | Add-Content (Join-Path $root "results\raw\$OutRoot\rest.txt") }
}
"rest_done_at=$(Get-Date -Format o)" | Add-Content (Join-Path $root "results\raw\$OutRoot\rest.txt")
Get-Content (Join-Path $root "results\raw\$OutRoot\rest.txt")
