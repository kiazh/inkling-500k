# Quality attribution on the exact 10/10 checkpoint (q16d1, basis 0):
#   1. main's pre-merge binary, fused default  -> did main's code already regress?
#   2. my merged binary, two-pass              -> does my kernel change the gate?
#   3. my merged binary, greedy fused          -> deterministic repeat
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wt = Join-Path $Root 'wt-merge'
$Raw = Join-Path $Wt 'results\raw\merge'
$Log = Join-Path $Raw 'driver-ctr.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Kill-Server {
    Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object { Log ("kill llama-server " + $_.Id); Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
}
function Busy {
    $names = @('serve-500k','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','vk-bench',
               'graph48','attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht',
               'attn-qsa-oracle','attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep',
               'attn4k-test','layer-test','layer-attn','layer-seq','head-test','control-test',
               'depth-test','type-test','m1-gemvfix6','llama-cli','llama-completion','llama-perplexity')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
function Quiet($need) {
    $q = 0
    while ($q -lt $need) {
        Kill-Server
        $b = Busy
        if ($b.Count -eq 0) { $q++ } else { $q = 0; Log ("busy: " + (($b | ForEach-Object { $_.ProcessName + ':' + $_.Id }) -join ',')) }
        Start-Sleep -Seconds 5
    }
}
$MyServe = Join-Path $Wt 'rust-engine\target-serve\release\serve-500k.exe'
$MainServe = Join-Path $Root 'rust-engine\target\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$base = @($Model, '--ckpt-dir', $Ckpt, '--no-wht', '--ckpt-tag', 'q16d1', '--ctx', '16384',
          '--plan', $Plan, '--questions', (Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'),
          '--decode', '320', '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0',
          '--effort', 'high', '--skip-fast-check')

function RunQa($name, $exe, $extra, $temp) {
    for ($try = 1; $try -le 10; $try++) {
        Quiet 2
        $err = Join-Path $Raw "$name.err"
        Log "run $name try $try"
        $t = Get-Date
        $p = Start-Process -FilePath $exe -WorkingDirectory $Wd -NoNewWindow -Wait -PassThru `
            -ArgumentList ($base + $extra + @('--temp', $temp, '--out', (Join-Path $Raw "$name.txt"),
                '--jsonl', (Join-Path $Raw "$name.jsonl"))) `
            -RedirectStandardOutput (Join-Path $Raw "$name.out") -RedirectStandardError $err
        $ok = (Test-Path $err) -and (Select-String -Path $err -Pattern 'transcript:' -Quiet)
        Log ("  exit {0} in {1:N1} s ok={2}" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds, $ok)
        if ($ok) { return }
    }
}

RunQa 'qa-mainbin-fused' $MainServe @('--fused') '0.6'
RunQa 'qa-d1-sp2' $MyServe @('--scoreplane') '0.6'
RunQa 'qa-d1-fused-greedy' $MyServe @('--fused') '0'
Log 'done'
