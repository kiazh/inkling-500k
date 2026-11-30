# Grab short gaps for the token A/B: alternate score-plane and fused e2e runs
# until each has one completed run, polling every 3 s.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k\wt-scoreplane'
$Raw = Join-Path $Root 'results\raw\score-plane'
$Log = Join-Path $Raw 'driver-e2e.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Kill-Server {
    Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object {
        Log ("kill llama-server " + $_.Id); Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
}
function Busy {
    $names = @('prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','vk-bench','graph48',
               'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
               'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
               'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test',
               'serve-500k','m1-gemvfix6','m1-gemvfix','llama-cli','llama-completion','llama-perplexity')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
$Exe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Model = 'C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$common = @($Model, '--ckpt-dir', (Join-Path $Root 'results\raw\prefill-chain'), '--ckpt-tag', 'srv30',
            '--ctx', '499995', '--plan', (Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'),
            '--questions', (Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'), '--skip-fast-check',
            '--decode', '24', '--temp', '0.6', '--top-p', '1.0', '--logits-hash')
$haveSp = $false; $haveFu = $false
$t0 = Get-Date
while (((Get-Date) - $t0).TotalMinutes -lt 85 -and -not ($haveSp -and $haveFu)) {
    $b = Busy
    if ($b.Count -ne 0) { Start-Sleep -Seconds 3; continue }
    Kill-Server
    if (-not $haveSp) {
        $name = 'e2e-sp-a'
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -PassThru -NoNewWindow -Wait `
            -ArgumentList ($common + @('--scoreplane','--out',(Join-Path $Raw 'e2e-sp-a.txt'))) `
            -RedirectStandardOutput (Join-Path $Raw 'e2e-sp-a.out') -RedirectStandardError (Join-Path $Raw 'e2e-sp-a.err')
        $ok = (Test-Path (Join-Path $Raw 'e2e-sp-a.err')) -and (Select-String -Path (Join-Path $Raw 'e2e-sp-a.err') -Pattern 'commands/token:' -Quiet)
        Log ("sp exit {0} ok={1}" -f $p.ExitCode, $ok)
        if ($ok) { $haveSp = $true }
    } else {
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -PassThru -NoNewWindow -Wait `
            -ArgumentList ($common + @('--fused','--out',(Join-Path $Raw 'e2e-fused-a.txt'))) `
            -RedirectStandardOutput (Join-Path $Raw 'e2e-fused-a.out') -RedirectStandardError (Join-Path $Raw 'e2e-fused-a.err')
        $ok = (Test-Path (Join-Path $Raw 'e2e-fused-a.err')) -and (Select-String -Path (Join-Path $Raw 'e2e-fused-a.err') -Pattern 'commands/token:' -Quiet)
        Log ("fused exit {0} ok={1}" -f $p.ExitCode, $ok)
        if ($ok) { $haveFu = $true }
    }
}
Log "done sp=$haveSp fused=$haveFu"
