if (Test-Path C:\Users\kiash\inkling-500k\.gpu-owner-m5) { Write-Host GPU reserved for M5; waiting; exit 0 }
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Share,
    [string]$Synth = '',
    [int]$Tries = 10,
    [int]$WaitMinutes = 300
)

# Self-contained retry runner for one 4K/16K PPL case. The Track M4 owner kills
# llama-perplexity when it takes the GPU, so the case is retried in the next gap.

$ErrorActionPreference = 'Continue'
$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root 'build\llama-b12810-xkv\build-vulkan\bin\llama-perplexity.exe'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$prompt = Join-Path $root 'fixtures\prompt-32k.txt'
$logDir = Join-Path $root "results\raw\$Tag"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$deadline = (Get-Date).AddMinutes($WaitMinutes)

function Log-Ppl([string]$path) {
    if (-not (Test-Path $path)) { return $null }
    $m = Select-String -Path $path -Pattern 'Final estimate: PPL' -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($m) { return $m.Line }
    return $null
}

for ($i = 1; $i -le $Tries; $i++) {
    if ((Get-Date) -gt $deadline) { break }

    $busy = Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue
    while ($busy) {
        Start-Sleep -Seconds 10
        $busy = Get-Process -Name 'llama*', 'prefill*', 'vk-bench*', 'strata*' -ErrorAction SilentlyContinue
        if ((Get-Date) -gt $deadline) { break }
    }

    $env:INKLING_KV_SHARE = $Share
    if ($Synth) { $env:INKLING_KV_SYNTH = (Resolve-Path $Synth).Path } else { Remove-Item Env:\INKLING_KV_SYNTH -ErrorAction SilentlyContinue }
    "tag=$Tag share=$Share synth=$Synth try=$i start=$(Get-Date -Format o)" | Set-Content (Join-Path $logDir 'argv.txt')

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
        Get-Content (Join-Path $logDir 'ppl.txt')
        Get-Content $outPath
        return
    }
}

"no PPL after $Tries tries" | Set-Content (Join-Path $logDir 'ppl.txt')
Get-Content (Join-Path $logDir 'ppl.txt')
