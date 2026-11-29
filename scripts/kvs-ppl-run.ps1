if (Test-Path C:\Users\kiash\inkling-500k\.gpu-owner-m5) { Write-Host GPU reserved for M5; waiting; exit 0 }
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [string]$Share = 'global',
    [string]$Synth = '',
    [string]$Fixture = 'prompt-32k.txt',
    [int]$Ctx = 4096,
    [int]$Chunks = 4,
    [int]$Ncmoe = 0,
    [int]$Batch = 2048,
    [int]$UBatch = 256,
    [int]$TimeoutMinutes = 60,
    [switch]$WaitGpu
)

# 4K-context PPL over 4 chunks (16,384 tokens) for one KV mode.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root 'build\llama-b12810-xkv\build-vulkan\bin\llama-perplexity.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$prompt = Join-Path $root "fixtures\$Fixture"
$logDir = Join-Path $root "results\raw\$Tag"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$busy = Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue
if ($busy) {
    if (-not $WaitGpu) { throw "GPU busy: $($busy[0].ProcessName) pid $($busy[0].Id)" }
    $waitStart = Get-Date
    while ($busy) {
        Start-Sleep -Seconds 15
        $busy = Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue
        if (((Get-Date) - $waitStart).TotalMinutes -gt 180) { throw "GPU still busy after 180 min" }
    }
    "gpu_wait_s=$([math]::Round(((Get-Date)-$waitStart).TotalSeconds,1))" | Set-Content (Join-Path $logDir 'wait.txt')
}

$env:INKLING_KV_SHARE = $Share
if ($Synth) { $env:INKLING_KV_SYNTH = (Resolve-Path $Synth).Path } else { Remove-Item Env:\INKLING_KV_SYNTH -ErrorAction SilentlyContinue }

"tag=$Tag share=$Share synth=$Synth ctx=$Ctx chunks=$Chunks n_cpu_moe=$Ncmoe" | Set-Content (Join-Path $logDir 'argv.txt')
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process $exe -ArgumentList @(
    '-m', $model, '-f', $prompt,
    '-c', "$Ctx", '-b', "$Batch", '-ub', "$UBatch",
    '-ngl', '99', '--n-cpu-moe', "$Ncmoe", '-fa', 'on',
    '-ctk', 'q4_0', '-ctv', 'q4_0', '--chunks', "$Chunks"
) -NoNewWindow -PassThru `
  -RedirectStandardOutput (Join-Path $logDir 'stdout.log') `
  -RedirectStandardError (Join-Path $logDir 'stderr.log')

$done = $p.WaitForExit($TimeoutMinutes * 60000)
if (-not $done) { try { Stop-Process -Id $p.Id -Force } catch { }; throw "timeout" }
$sw.Stop()
"exit=$($p.ExitCode) elapsed_s=$([math]::Round($sw.Elapsed.TotalSeconds,1))" | Add-Content (Join-Path $logDir 'argv.txt')
Get-Content (Join-Path $logDir 'stdout.log')
Select-String -Path (Join-Path $logDir 'stderr.log') -Pattern 'Final estimate|inkling2_loop:|KV buffer size' | ForEach-Object { $_.Line }
