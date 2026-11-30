# Score-plane measurement. Waits for a quiet GPU and grabs the first window:
#   1. synthetic K/V kernel A/B (needs ~4 GB, ~10 s) twice
#   2. the full-bank token A/B (needs ~10 GB, ~30 s per run) if the window lasts
# Every run is marked CONTAMINATED if another GPU owner appears while it runs.
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k\wt-scoreplane'
$Raw = Join-Path $Root 'results\raw\score-plane'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Marker = Join-Path $Root '.gpu-owner-scoreplane'
$Log = Join-Path $Raw 'driver-scoreplane.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Get-Owners($allowServer) {
    $names = @('serve-500k','llama-server','llama-completion','llama-cli','llama-perplexity',
               'prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','vk-bench','graph48',
               'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
               'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
               'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test')
    if ($allowServer) { $names = $names | Where-Object { $_ -ne 'llama-server' } }
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
function Quiet($label, $need, $allowServer) {
    $quiet = 0
    while ($quiet -lt $need) {
        $o = Get-Owners $allowServer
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
    $bad = (Get-Owners $false).Count -gt 0
    Log ("  {0} exit {1} in {2:N1} s{3}" -f $name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds,
        $(if ($bad) { ' CONTAMINATED' } else { '' }))
}

Quiet 'wait1' 3 $true
Set-Content -Path $Marker -Value "scoreplane pid=$PID start=$(Get-Date -Format o)"
Log "claimed $Marker"
try {
    $common = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
                '--plan', $Plan, '--questions', $Qs, '--skip-fast-check')
    Run 'synth-1' ($common + @('--bench-attn2-synth'))
    Quiet 'wait2' 2 $true
    Run 'synth-2' ($common + @('--bench-attn2-synth'))
    if (((Get-Date) - $start).TotalMinutes -lt 70) {
        Quiet 'wait3' 3 $false
        Run 'e2e-scoreplane' ($common + @('--scoreplane', '--decode', '16', '--temp', '0.6', '--top-p', '1.0', '--logits-hash',
            '--out', (Join-Path $Raw 'e2e-scoreplane.txt')))
        Run 'e2e-fused' ($common + @('--fused', '--decode', '16', '--temp', '0.6', '--top-p', '1.0', '--logits-hash',
            '--out', (Join-Path $Raw 'e2e-fused.txt')))
        Run 'synth-3' ($common + @('--bench-attn2-synth'))
    } else { Log 'window budget spent; skipping e2e' }
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'

