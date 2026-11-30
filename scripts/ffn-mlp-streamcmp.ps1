# Positive controls for the cold stream ceiling, one claimed window:
# the same contiguous uvec4 kernel on 11.28 MB (IC-hot), 180 MB (flushed cold)
# and 268 MB x 16 (the exact pattern behind the recorded 312.5 GB/s).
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
Set-Content -Path $Marker -Value "control pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker (freeVirtMB=$(FreeMB))"
try {
    $out = Join-Path $Raw 'streamcmp.out'; $err = Join-Path $Raw 'streamcmp.err'
    $argv = @($Model, '--layer', '7', '--experts', '128', '--reps', '2', '--cold-mb', '160', '--streamcmp')
    $t = Get-Date
    $p = Start-Process -FilePath $Bench -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Log ("streamcmp exit {0} in {1:N1} s" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
