# Fused v2 (4 KV heads/workgroup) measurement: grab the first 20 s GPU gap for
# the kernel A/B, then the first longer gap for the token A/B.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k\wt-scoreplane'
$Raw = Join-Path $Root 'results\raw\score-plane'
$Marker = Join-Path $Root '.gpu-owner-scoreplane'
$Log = Join-Path $Raw 'driver-scoreplane.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Get-Owners {
    $names = @('serve-500k','llama-server','llama-completion','llama-cli','llama-perplexity',
               'prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','vk-bench','graph48',
               'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
               'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
               'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
function Quiet($label, $need, $allowServer) {
    $quiet = 0
    while ($quiet -lt $need) {
        $o = Get-Owners
        if ($allowServer) { $o = @($o | Where-Object { $_.ProcessName -ne 'llama-server' }) }
        if ($o.Count -eq 0) { $quiet++ } else { $quiet = 0; Log ("$label busy: " + (($o | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',')) }
        Start-Sleep -Seconds 10
    }
}
$Model = 'C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$Exe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$start = Get-Date
function Run($name, $argv) {
    $out = Join-Path $Raw "$name.out"; $err = Join-Path $Raw "$name.err"
    Log "run $name"
    $t = Get-Date
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Log ("  {0} exit {1} in {2:N1} s" -f $name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
}
Set-Content -Path $Marker -Value "scoreplane4 pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker"
try {
    $common = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
                '--plan', $Plan, '--questions', $Qs, '--skip-fast-check')
    Quiet 'k1' 2 $true
    Run 'bench-fused4-a' ($common + @('--bench-attn2-early'))
    Quiet 'k2' 2 $true
    Run 'bench-fused4-b' ($common + @('--bench-attn2-early'))
    if (((Get-Date) - $start).TotalMinutes -lt 80) {
        Quiet 'e1' 3 $false
        Run 'e2e-scoreplane-clean' ($common + @('--scoreplane', '--decode', '24', '--temp', '0.6', '--top-p', '1.0', '--logits-hash',
            '--out', (Join-Path $Raw 'e2e-scoreplane-clean.txt')))
        Run 'e2e-fused-clean' ($common + @('--fused', '--decode', '24', '--temp', '0.6', '--top-p', '1.0', '--logits-hash',
            '--out', (Join-Path $Raw 'e2e-fused-clean.txt')))
        Run 'e2e-scoreplane-clean2' ($common + @('--scoreplane', '--decode', '24', '--temp', '0.6', '--top-p', '1.0', '--logits-hash',
            '--out', (Join-Path $Raw 'e2e-scoreplane-clean2.txt')))
        Run 'e2e-fused-clean2' ($common + @('--fused', '--decode', '24', '--temp', '0.6', '--top-p', '1.0', '--logits-hash',
            '--out', (Join-Path $Raw 'e2e-fused-clean2.txt')))
        Run 'bench-fused4-c' ($common + @('--bench-attn2-early'))
    }
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
