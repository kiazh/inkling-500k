# Pounce on the first GPU gaps and run the remaining score-plane measurements,
# retrying each job on the next gap until it produces its result line.
# llama-server is not part of any measurement here and holds ~7.9 GB; project
# policy (docs/plan-50.md) is to kill it on sight.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k\wt-scoreplane'
$Raw = Join-Path $Root 'results\raw\score-plane'
$Log = Join-Path $Raw 'driver-v2.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Kill-Server {
    Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object {
        Log ("kill llama-server " + $_.Id)
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
}
function Get-Owners {
    $names = @('serve-500k','llama-completion','llama-cli','llama-perplexity',
               'prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','vk-bench','graph48',
               'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
               'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
               'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
function Wait-Quiet($need) {
    $q = 0
    while ($q -lt $need) {
        Kill-Server
        $o = Get-Owners
        if ($o.Count -eq 0) { $q++ } else { $q = 0; Log ("busy: " + (($o | ForEach-Object { $_.ProcessName }) -join ',')) }
        Start-Sleep -Seconds 10
    }
}
$Exe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Model = 'C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$common = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
            '--plan', $Plan, '--questions', $Qs, '--skip-fast-check')
$jobs = @(
    @{ n='bench-v2-a'; a=($common + @('--bench-attn2-early')); ok='fused one visit' },
    @{ n='bench-v2-b'; a=($common + @('--bench-attn2-early')); ok='fused one visit' },
    @{ n='e2e-sp-a'; a=($common + @('--scoreplane','--decode','24','--temp','0.6','--top-p','1.0','--logits-hash','--out',(Join-Path $Raw 'e2e-sp-a.txt'))); ok='commands/token:' },
    @{ n='e2e-fused-a'; a=($common + @('--fused','--decode','24','--temp','0.6','--top-p','1.0','--logits-hash','--out',(Join-Path $Raw 'e2e-fused-a.txt'))); ok='commands/token:' },
    @{ n='count-sp'; a=($common + @('--scoreplane','--count-commands','--decode','2')); ok='count-commands/token' },
    @{ n='count-fused'; a=($common + @('--fused','--count-commands','--decode','2')); ok='count-commands/token' },
    @{ n='e2e-sp-b'; a=($common + @('--scoreplane','--decode','24','--temp','0.6','--top-p','1.0','--logits-hash','--out',(Join-Path $Raw 'e2e-sp-b.txt'))); ok='commands/token:' },
    @{ n='e2e-fused-b'; a=($common + @('--fused','--decode','24','--temp','0.6','--top-p','1.0','--logits-hash','--out',(Join-Path $Raw 'e2e-fused-b.txt'))); ok='commands/token:' }
)
$t0 = Get-Date
foreach ($j in $jobs) {
    if (((Get-Date) - $t0).TotalMinutes -gt 95) { Log 'out of time'; break }
    $done = $false
    for ($try = 1; $try -le 6 -and -not $done; $try++) {
        Wait-Quiet 2
        $out = Join-Path $Raw "$($j.n).out"; $err = Join-Path $Raw "$($j.n).err"
        Kill-Server
        Log "run $($j.n) try $try"
        $t = Get-Date
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $j.a -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $out -RedirectStandardError $err
        $okline = (Test-Path $err) -and (Select-String -Path $err -Pattern ([regex]::Escape($j.ok)) -Quiet)
        Log ("  exit {0} in {1:N1} s ok={2}" -f $p.ExitCode, ((Get-Date) - $t).TotalSeconds, $okline)
        if ($okline) { $done = $true }
    }
}
Log 'done'
