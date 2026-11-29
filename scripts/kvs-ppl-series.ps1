if (Test-Path C:\Users\kiash\inkling-500k\.gpu-owner-m5) { Write-Host GPU reserved for M5; waiting; exit 0 }
param(
    [string]$OutRoot = 'kv-synth-ppl',
    [int]$WaitMinutes = 480
)

# Run the quality series one job at a time, only when the GPU is idle.
# The GPU owner is the Track M4 prefill job; this script waits for it.

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root 'build\llama-b12810-xkv\build-vulkan\bin\llama-perplexity.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$prompt = Join-Path $root 'fixtures\prompt-32k.txt'
$corr = Join-Path $root 'results\raw\kv4-dump-32k'
$seriesLog = Join-Path $root "results\raw\$OutRoot\series.txt"
New-Item -ItemType Directory -Force -Path (Join-Path $root "results\raw\$OutRoot") | Out-Null

function Gpu-Busy {
    $p = Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue |
        Where-Object { $_.Id -ne $PID }
    return [bool]$p
}

$waitStart = Get-Date
while (Gpu-Busy) {
    Start-Sleep -Seconds 20
    if (((Get-Date) - $waitStart).TotalMinutes -gt $WaitMinutes) {
        "gave up waiting for the GPU at $(Get-Date -Format o)" | Set-Content $seriesLog
        exit 3
    }
}
"gpu_free_at=$(Get-Date -Format o) waited_s=$([math]::Round(((Get-Date)-$waitStart).TotalSeconds,1))" | Set-Content $seriesLog

$cases = @(
    @{ tag = 'ppl-g2-plain2'; share = 'global2'; synth = '' },
    @{ tag = 'ppl-g2-id';   share = 'global2'; synth = "$corr\corr-g2-id.bin" },
    @{ tag = 'ppl-g2-r4';   share = 'global2'; synth = "$corr\corr-g2-r4.bin" },
    @{ tag = 'ppl-g2-r8';   share = 'global2'; synth = "$corr\corr-g2-r8.bin" },
    @{ tag = 'ppl-g1-plain'; share = 'global1'; synth = '' },
    @{ tag = 'ppl-g1-id';   share = 'global1'; synth = "$corr\corr-g1-id.bin" },
    @{ tag = 'ppl-g1-r4';   share = 'global1'; synth = "$corr\corr-g1-r4.bin" },
    @{ tag = 'ppl-g1-r8';   share = 'global1'; synth = "$corr\corr-g1-r8.bin" }
)

foreach ($c in $cases) {
    $tag = "$OutRoot/$($c.tag)"
    $logDir = Join-Path $root "results\raw\$tag"
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    if (Test-Path (Join-Path $logDir 'ppl.txt')) {
        "skip $($c.tag) (done)" | Add-Content $seriesLog
        continue
    }
    while (Gpu-Busy) {
        Start-Sleep -Seconds 20
        if (((Get-Date) - $waitStart).TotalMinutes -gt $WaitMinutes) {
            "gave up before $($c.tag)" | Add-Content $seriesLog
            exit 3
        }
    }
    $env:INKLING_KV_SHARE = $c.share
    if ($c.synth) { $env:INKLING_KV_SYNTH = $c.synth } else { Remove-Item Env:\INKLING_KV_SYNTH -ErrorAction SilentlyContinue }
    "tag=$($c.tag) share=$($c.share) synth=$($c.synth) start=$(Get-Date -Format o)" | Set-Content (Join-Path $logDir 'argv.txt')

    $othersBefore = @(Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue |
        Where-Object { $_.Id -ne $PID } | ForEach-Object { $_.Id })

    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process $exe -ArgumentList @(
        '-m', $model, '-f', $prompt,
        '-c', '4096', '-b', '2048', '-ub', '256',
        '-ngl', '99', '--n-cpu-moe', '0', '-fa', 'on',
        '-ctk', 'q4_0', '-ctv', 'q4_0', '--chunks', '4'
    ) -NoNewWindow -PassThru `
      -RedirectStandardOutput (Join-Path $logDir 'stdout.log') `
      -RedirectStandardError (Join-Path $logDir 'stderr.log')
    $contended = $false
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 5
        $now = @(Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue |
            Where-Object { $_.Id -ne $PID -and $_.Id -ne $p.Id })
        foreach ($o in $now) {
            if ($othersBefore -notcontains $o.Id) { $contended = $true }
        }
    }
    $sw.Stop()
    $out = (Get-Content (Join-Path $logDir 'stdout.log') -ErrorAction SilentlyContinue) -join ' '
    $ppl = (Select-String -Path (Join-Path $logDir 'stderr.log') -Pattern 'Final estimate: PPL = ' -ErrorAction SilentlyContinue |
        Select-Object -Last 1).Line
    $loop = (Select-String -Path (Join-Path $logDir 'stderr.log') -Pattern 'inkling2_loop:' -ErrorAction SilentlyContinue |
        Select-Object -Last 1).Line
    $kv = (Select-String -Path (Join-Path $logDir 'stderr.log') -Pattern 'KV buffer size' -ErrorAction SilentlyContinue |
        ForEach-Object { $_.Line.Trim() }) -join ' | '
    "elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds,1)) contended=$contended" | Add-Content (Join-Path $logDir 'argv.txt')
    "PPL: $ppl" | Set-Content (Join-Path $logDir 'ppl.txt')
    "$ppl" | Add-Content (Join-Path $logDir 'ppl.txt')
    "loop: $loop" | Add-Content (Join-Path $logDir 'ppl.txt')
    "kv: $kv" | Add-Content (Join-Path $logDir 'ppl.txt')
    "$($c.tag) $ppl elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds,1)) contended=$contended" | Add-Content $seriesLog
}

"series_done_at=$(Get-Date -Format o)" | Add-Content $seriesLog
Get-Content $seriesLog
