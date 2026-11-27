param(
    [Parameter(Mandatory = $true)][int]$Ncmoe,
    [Parameter(Mandatory = $true)][string]$Tag,
    [int]$Port = 8090,
    [int]$Ctx = 500512,
    [int]$UBatch = 256,
    [int]$Threads = 8,
    [int]$ThreadsBatch = 12,
    [string]$Server = 'build\llama-master\build-vulkan\bin\llama-server.exe'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$logDir = Join-Path $root "results\raw\$Tag"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stderrPath = Join-Path $logDir 'stderr.log'
$stdoutPath = Join-Path $logDir 'stdout.log'
$allocPath = Join-Path $logDir 'alloc.txt'
Remove-Item $allocPath -ErrorAction SilentlyContinue

$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$args = @(
    '-m', $model, '-c', "$Ctx", '-ngl', '99', '-fa', 'on',
    '-ctk', 'q4_0', '-ctv', 'q4_0',
    '-b', '2048', '-ub', "$UBatch",
    '--no-context-shift', '--jinja', '--metrics', '--slots',
    '--ctx-checkpoints', '0', '-np', '1',
    '--n-cpu-moe', "$Ncmoe",
    '-t', "$Threads", '-tb', "$ThreadsBatch",
    '-lv', '4', '--host', '127.0.0.1', '--port', "$Port"
)
$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'
$srv = Start-Process (Join-Path $root $Server) -ArgumentList $args -NoNewWindow -PassThru `
    -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath

try {
    $ready = $false
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while (-not $ready -and $sw.Elapsed.TotalMinutes -lt 5) {
        Start-Sleep -Milliseconds 500
        if ($srv.HasExited) { break }
        try {
            $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
            if ($h.status -eq 'ok') { $ready = $true }
        } catch { }
    }
    if (-not $ready) { throw 'server did not become healthy' }
    Start-Sleep -Seconds 3

    $counters = Get-Counter -Counter @(
        '\GPU Adapter Memory(*)\Dedicated Usage',
        '\GPU Adapter Memory(*)\Shared Usage',
        '\Memory\Available Bytes'
    ) -SampleInterval 1 -MaxSamples 2 -ErrorAction SilentlyContinue
    $ded = @(); $shr = @(); $avail = @()
    foreach ($set in $counters) {
        foreach ($s in $set.CounterSamples) {
            if ($s.Path -match 'Dedicated') { $ded += $s.CookedValue }
            elseif ($s.Path -match 'Shared') { $shr += $s.CookedValue }
            elseif ($s.Path -match 'Available') { $avail += $s.CookedValue }
        }
    }
    $log = Get-Content $stderrPath -Raw
    $kv = [regex]::Matches($log, 'KV buffer size =\s*([0-9.]+) MiB') | ForEach-Object { $_.Groups[1].Value }
    $compute = [regex]::Matches($log, 'compute buffer size =\s*([0-9.]+) MiB') | ForEach-Object { $_.Groups[1].Value }
    $splits = ([regex]::Matches($log, 'splits = (\d+)') | Select-Object -Last 1).Groups[1].Value
    @(
        "tag=$Tag",
        "n_cpu_moe=$Ncmoe",
        "ready=True",
        "load_s=$([math]::Round($sw.Elapsed.TotalSeconds,2))",
        "kv_mib=$($kv -join ',')",
        "compute_mib=$($compute -join ',')",
        "splits=$splits",
        "adapter_dedicated_max_mib=$([math]::Round(($ded | Measure-Object -Maximum).Maximum / 1MB,1))",
        "adapter_shared_max_mib=$([math]::Round(($shr | Measure-Object -Maximum).Maximum / 1MB,1))",
        "available_min_mib=$([math]::Round(($avail | Measure-Object -Minimum).Minimum / 1MB,1))"
    ) | Set-Content $allocPath
} finally {
    try { Stop-Process -Id $srv.Id -Force } catch { }
    Start-Sleep -Seconds 3
}
Get-Content $allocPath
