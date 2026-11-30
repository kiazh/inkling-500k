# Final FFN weight-path window: fixed double-buffered pipe (bit-exact) and the
# per-visit 8-expert cold rate (11.28 MB read after a full 160 MB IC flush),
# which is the pattern the 500K token actually sees.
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
Set-Content -Path $Marker -Value "final pid=$PID start=$(Get-Date -Format o)"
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
    $base = @($Model, '--layer', '7', '--reps', '3', '--cold-mb', '160', '--cold-rounds', '3')
    Run 'pipe-pass3'  ($base + @('--experts', '128', '--only', 'pipe'))
    Run 'pipe-pass4'  ($base + @('--experts', '128', '--only', 'pipe'))
    Run 's28-pass3'   ($base + @('--experts', '128', '--only', 'gu-s28'))
    Run 'pervisit-s28'   ($base + @('--experts', '8', '--reps', '6', '--only', 'gu-s28'))
    Run 'pervisit-dwide' ($base + @('--experts', '8', '--reps', '6', '--only', 'dwide'))
    Run 'pervisit-depth2' ($base + @('--experts', '8', '--reps', '6', '--only', 'depth2'))
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
