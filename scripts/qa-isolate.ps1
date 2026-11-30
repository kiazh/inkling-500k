# Isolate the 8/10 QA result: (a) two-pass path on the same m16k0 checkpoint,
# (b) the fused default on the older unb16d1 checkpoint (pre-WHT, same basis).
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wt = Join-Path $Root 'wt-merge'
$Raw = Join-Path $Wt 'results\raw\merge'
$Log = Join-Path $Raw 'driver-qa.log'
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
$Serve = Join-Path $Wt 'rust-engine\target-serve\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$base = @($Model, '--ckpt-dir', $Ckpt, '--no-wht',
          '--plan', $Plan, '--questions', (Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'),
          '--decode', '320', '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0',
          '--effort', 'high', '--skip-fast-check')

function RunQa($name, $tag, $extra) {
    for ($try = 1; $try -le 8; $try++) {
        Quiet 2
        $out = Join-Path $Raw "$name.out"; $err = Join-Path $Raw "$name.err"
        Log "run $name try $try"
        $t = Get-Date
        $p = Start-Process -FilePath $Serve -WorkingDirectory $Wd -NoNewWindow -Wait -PassThru `
            -ArgumentList ($base + @('--ckpt-tag', $tag) + $extra + @('--out', (Join-Path $Raw "$name.txt"),
                '--jsonl', (Join-Path $Raw "$name.jsonl"))) `
            -RedirectStandardOutput $out -RedirectStandardError $err
        $ok = (Test-Path $err) -and (Select-String -Path $err -Pattern 'answer ' -Quiet)
        Log ("  exit {0} in {1:N1} s ok={2}" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds, $ok)
        if ($ok) { return }
    }
}

RunQa 'qa-b32-0-sp' 'm16k0' @('--scoreplane', '--ctx', '16384')
RunQa 'qa-b32-unb-fused' 'unb16d1' @('--ctx', '16384')
Log 'done'
