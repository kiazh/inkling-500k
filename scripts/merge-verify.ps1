# Main-tree verification, basis 0 (--no-wht), so srv30 (500K) and a fresh 16K
# checkpoint are both valid and the QA gate matches the pre-WHT 10/10 baseline.
#   1. 500K attention A/B on real data (--bench-attn2-early)
#   2. 500K token A/B, greedy (same tokens, routing cannot diverge)
#   3. 16K basis-0 re-prefill, then QA at budget 32
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wt = Join-Path $Root 'wt-merge'
$Raw = Join-Path $Wt 'results\raw\merge'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Log = Join-Path $Raw 'driver0.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Kill-Server {
    Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object {
        Log ("kill llama-server " + $_.Id); Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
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
$Prefill = Join-Path $Wt 'rust-engine\target-serve\release\prefill-chain.exe'
$Wd = Join-Path $Root 'rust-engine'
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$c500 = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995', '--no-wht',
          '--plan', $Plan, '--questions', $Qs, '--skip-fast-check')

function RunExe($name, $exe, $argv, $okPattern, $okFile) {
    for ($try = 1; $try -le 8; $try++) {
        Quiet 2
        $out = Join-Path $Raw "$name.out"; $err = Join-Path $Raw "$name.err"
        Log "run $name try $try"
        $t = Get-Date
        $p = Start-Process -FilePath $exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $out -RedirectStandardError $err
        $ok = $false
        if ($okFile) { $ok = Test-Path $okFile }
        else { $ok = (Test-Path $err) -and (Select-String -Path $err -Pattern $okPattern -Quiet) }
        Log ("  exit {0} in {1:N1} s ok={2}" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds, $ok)
        if ($ok) { return $true }
    }
    return $false
}

# 1. 500K attention A/B on real data, basis 0
RunExe 'bench500' $Serve ($c500 + @('--bench-attn2-early')) 'fused one visit' $null | Out-Null

# 2. 500K token A/B, greedy
RunExe 'e2e500-fused' $Serve ($c500 + @('--fused', '--decode', '24', '--temp', '0',
    '--logits-hash', '--out', (Join-Path $Raw 'e2e500-fused.txt'))) 'commands/token:' $null | Out-Null
RunExe 'e2e500-sp' $Serve ($c500 + @('--scoreplane', '--decode', '24', '--temp', '0',
    '--logits-hash', '--out', (Join-Path $Raw 'e2e500-sp.txt'))) 'commands/token:' $null | Out-Null

# 3. 16K basis-0 checkpoint on the merged tree, then QA at budget 32
RunExe 'prefill16k0' $Prefill @($Model, '--ids', '..\results\ref-logits\prompt-16k.ids',
    '--no-wht', '--ctx', '16384', '--layers', '24', '--visits48', '--no-validate',
    '--ckpt-tag', 'm16k0') 'checkpoint' (Join-Path $Ckpt 'kv48-m16k0-s00.bin') | Out-Null

RunExe 'qa-b32-0' $Serve @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'm16k0', '--ctx', '16384', '--no-wht',
    '--plan', $Plan, '--questions', (Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'),
    '--decode', '320', '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0',
    '--effort', 'high', '--skip-fast-check',
    '--out', (Join-Path $Raw 'qa-b32-0.txt'), '--jsonl', (Join-Path $Raw 'qa-b32-0.jsonl')) 'answer ' $null | Out-Null
Log 'done'
