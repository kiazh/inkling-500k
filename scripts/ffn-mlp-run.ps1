# FFN weight-path MLP experiment in one claimed GPU window.
#
#  1. poll for a quiet 60 s window (no known GPU owner, enough host memory)
#  2. claim .gpu-owner-mlp
#  3. run ffn-lut-bench --experts 128 (180 MB > 96 MB IC) with a 160 MB
#     cold-flush before every timed GEMV; the same flush precedes a pure
#     uvec4 stream over the same 180 MB as the DRAM reference
#  4. run the same probe a second time to expose variant-order drift
#
# Cold only for decisions: `cold` columns are flush-cold, `ts` is the old
# 180 MB thrash, `hot` is the 8-expert in-cache rate kept for continuity.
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
Set-Content -Path $Marker -Value "mlp pid=$PID start=$(Get-Date -Format o)"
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
    $base = @($Model, '--layer', '7', '--experts', '128', '--reps', '3',
              '--cold-mb', '160', '--cold-rounds', '3')
    # s112/s28/s56 and dn controls first so a failure is diagnosable.
    Run 'bench-pass1' ($base + @('--only', 'gu-s', '--only', 'dn-s'))
    Run 'bench-pass2' ($base + @('--only', 'gu-s', '--only', 'dn-s'))
    Run 'mlp-pass1'   ($base + @('--only', 'depth'))
    Run 'mlp-pass2'   ($base + @('--only', 'depth'))
    Run 'bread-pass1' ($base + @('--only', 'bread'))
    Run 'bread-pass2' ($base + @('--only', 'bread'))
    Run 'bwide-pass1' ($base + @('--only', 'bwide'))
    Run 'bwide-pass2' ($base + @('--only', 'bwide'))
    Run 'pipe-pass1'  ($base + @('--only', 'pipe'))
    Run 'pipe-pass2'  ($base + @('--only', 'pipe'))
    Run 'tile-pass1'  ($base + @('--only', 'gu-t'))
    Run 'tile-pass2'  ($base + @('--only', 'gu-t'))
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
