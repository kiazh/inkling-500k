# Ramp test: is the ~140 GB/s cold plateau a memory property or a pre-boost
# clock state?  1) 12 blocks x 64 contiguous 180 MB streams, host-timed;
# 2) if it ramps, the same cold matrix after a 3 s sustained flush pre-warm.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\ffn-mlp'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Marker = Join-Path $Root '.gpu-owner-mlp'
$Log = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Get-Owners {
    $names = @('prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
               'llama-server','llama-completion','llama-cli','llama-perplexity','llama-tokenize','serve-500k',
               'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
               'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
               'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test',
               'ffn-lut-bench')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
function FreeMB { [int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1KB) }
$Bench = Join-Path $Root 'rust-engine\target-serve\release\ffn-lut-bench.exe'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Wd = Join-Path $Root 'rust-engine'
foreach ($e in @($Bench, $Model, $Wd)) { if (-not (Test-Path $e)) { throw "missing $e" } }

$start = Get-Date
$quiet = 0
while ($true) {
    $owners = Get-Owners
    $freeMB = FreeMB
    if ($owners.Count -eq 0 -and $freeMB -gt 6000) { $quiet++ } else {
        $quiet = 0
        Log ("busy: " + (($owners | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',') + " freeVirtMB=$freeMB")
    }
    if ($quiet -ge 6) { break }
    if (((Get-Date) - $start).TotalMinutes -gt 150) { throw 'GPU/host busy past 150 min' }
    Start-Sleep -Seconds 10
}
Set-Content -Path $Marker -Value "ramp pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker (freeVirtMB=$(FreeMB))"
function Run($name, $argv) {
    $out = Join-Path $Raw "$name.out"; $err = Join-Path $Raw "$name.err"
    Log "run $name (freeVirtMB=$(FreeMB))"
    $t = Get-Date
    $p = Start-Process -FilePath $Bench -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Log ("  {0} exit {1} in {2:N1} s" -f $name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
}
try {
    Run 'ramp' @($Model, '--layer', '7', '--experts', '128', '--reps', '2', '--ramp')
    $base = @($Model, '--layer', '7', '--experts', '128', '--reps', '3',
              '--cold-mb', '160', '--cold-rounds', '3', '--warm-s', '3')
    Run 'warm-s'    ($base + @('--only', 'gu-s'))
    Run 'warm-depth' ($base + @('--only', 'depth'))
    Run 'warm-bread' ($base + @('--only', 'bread'))
    Run 'warm-bwide' ($base + @('--only', 'bwide'))
    Run 'warm-dwide' ($base + @('--only', 'dwide'))
    Run 'warm-s2'   ($base + @('--only', 'gu-s'))
    Run 'warm-depth2' ($base + @('--only', 'depth'))
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
