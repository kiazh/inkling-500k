# FFN expert-GEMV measurement in one claimed GPU window.
#
# Host memory is the binding constraint today: co-tenants leave 3-6 GB of free
# virtual memory, so a 500K chain (3.96 GB device + a 4 GB host store) fails at
# chain setup. The 16K checkpoint needs a fraction of that and is measured
# first; the 500K arms run only if the host has the room.
#
#   1. standalone bench, DRAM-cold (128 experts, 180 MB) -> bench-cold.err
#   2. e2e 64 tokens at 16K, shipped shape vs 28-row     -> e2e16-* (token delta)
#   3. in-token rpt slope (gu,dn) at 16K                 -> rpt16-*
#   4. e2e 64 tokens at 500K, same two arms (if mem)     -> e2e-*
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\ffn-shape'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Marker = Join-Path $Root '.gpu-owner-ffnshape'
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
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$Exe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$Bench = Join-Path $Root 'rust-engine\target-serve\release\ffn-lut-bench.exe'
$Wd = Join-Path $Root 'rust-engine'
foreach ($e in @($Exe, $Bench, $Model, $Plan, $Qs, $Wd)) { if (-not (Test-Path $e)) { throw "missing $e" } }

$start = Get-Date
$quiet = 0
while ($true) {
    $owners = Get-Owners
    $freeMB = FreeMB
    if ($owners.Count -eq 0 -and $freeMB -gt 9000) { $quiet++ }
    else {
        $quiet = 0
        Log ("busy: " + (($owners | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',') + " freeVirtMB=$freeMB")
    }
    if ($quiet -ge 6) { break }
    if (((Get-Date) - $start).TotalMinutes -gt 150) { throw 'GPU/host busy past 150 min' }
    Start-Sleep -Seconds 10
}
Set-Content -Path $Marker -Value "ffnshape pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker (freeVirtMB=$(FreeMB))"
function Run($name, $exe, $argv, $envs) {
    $out = Join-Path $Raw "$name.out"; $err = Join-Path $Raw "$name.err"
    Log "run $name (freeVirtMB=$(FreeMB))"
    $t = Get-Date
    if ($envs) { foreach ($k in $envs.Keys) { Set-Item -Path "env:$k" -Value $envs[$k] } }
    $p = Start-Process -FilePath $exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    if ($envs) { foreach ($k in $envs.Keys) { Remove-Item -Path "env:$k" -ErrorAction SilentlyContinue } }
    Remove-Item -Path env:INKLING_RPT_ONLY -ErrorAction SilentlyContinue
    Log ("  {0} exit {1} in {2:N1} s" -f $name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
}
try {
    Run 'bench-cold' $Bench @($Model, '--layer', '7', '--experts', '128', '--reps', '3') $null

    # ---- 16K token arms (small host footprint; q16d1 checkpoint)
    $e2e16 = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d1', '--ctx', '16384',
               '--plan', $Plan, '--questions', $Qs, '--skip-fast-check',
               '--decode', '64', '--temp', '0.6', '--top-p', '1.0', '--logits-hash')
    Run 'e2e16-shape112' $Exe ($e2e16 + @('--out', (Join-Path $Raw 'e2e16-shape112.txt'),
        '--jsonl', (Join-Path $Raw 'e2e16-shape112.jsonl'))) @{ 'INKLING_GU_S112' = '1' }
    Run 'e2e16-shape28' $Exe ($e2e16 + @('--out', (Join-Path $Raw 'e2e16-shape28.txt'),
        '--jsonl', (Join-Path $Raw 'e2e16-shape28.jsonl'))) @{}
    $rpt16 = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d1', '--ctx', '16384',
               '--plan', $Plan, '--questions', $Qs, '--skip-fast-check', '--bench-rpt')
    $env:INKLING_RPT_ONLY = 'gu,dn'
    Run 'rpt16-shape112' $Exe $rpt16 @{ 'INKLING_GU_S112' = '1' }
    Run 'rpt16-shape28'  $Exe $rpt16 @{}

    # ---- 500K token arms, only if the host has room for the chain + bank
    if ((FreeMB) -gt 12000) {
        $e2e = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
                 '--plan', $Plan, '--questions', $Qs, '--skip-fast-check',
                 '--decode', '64', '--temp', '0.6', '--top-p', '1.0', '--logits-hash')
        Run 'e2e-shape112' $Exe ($e2e + @('--out', (Join-Path $Raw 'e2e-shape112.txt'),
            '--jsonl', (Join-Path $Raw 'e2e-shape112.jsonl'))) @{ 'INKLING_GU_S112' = '1' }
        Run 'e2e-shape28' $Exe ($e2e + @('--out', (Join-Path $Raw 'e2e-shape28.txt'),
            '--jsonl', (Join-Path $Raw 'e2e-shape28.jsonl'))) @{}
        $rpt = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
                 '--plan', $Plan, '--questions', $Qs, '--skip-fast-check', '--bench-rpt')
        $env:INKLING_RPT_ONLY = 'gu,dn'
        Run 'rpt-shape112' $Exe $rpt @{ 'INKLING_GU_S112' = '1' }
        Run 'rpt-shape28'  $Exe $rpt @{}
    } else {
        Log "skipped 500K arms: freeVirtMB=$(FreeMB) <= 12000"
    }
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
