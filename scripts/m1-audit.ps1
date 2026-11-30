# m1-audit: one GPU job at a time. Runs serve-500k rpt/e2e into results/raw/m1-audit.
# Stale .gpu-owner-* marker files are ignored: ownership is decided by live processes.
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [ValidateSet('rpt', 'e2e', 'both', 'mats', 'check', 'dump')][string]$Mode = 'rpt',
    [string]$Extra = '',
    [string]$ServeArgs = '',
    [string]$Exe = '',
    [string]$Ckpt = 'srv30',
    [int]$Ctx = 499995
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\m1-audit'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Marker = Join-Path $Root '.gpu-owner-m1audit'
$Log = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
function Get-Owners {
    $names = @('prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
               'llama-server','llama-completion','llama-cli','llama-perplexity','serve-500k',
               'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
               'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
               'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test')
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName })
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$CkptDir = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$Exe = if ($Exe) { $Exe } else { Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe' }
$Wd = Join-Path $Root 'rust-engine'
foreach ($e in @($Exe, $Model, $Plan, $Qs, $Wd)) { if (-not (Test-Path $e)) { throw "missing $e" } }

$owners = Get-Owners
if ($owners.Count -gt 0) { throw ('GPU busy: ' + (($owners | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) -join ',')) }
Set-Content -Path $Marker -Value "m1audit tag=$Tag pid=$PID start=$(Get-Date -Format o)"
Remove-Item Env:INKLING_OLD_FFNCTRL -ErrorAction SilentlyContinue
if ($Extra) { foreach ($kv in ($Extra -split ';')) { if ($kv) { $p = $kv -split '=', 2; Set-Item -Path "Env:$($p[0])" -Value $p[1] } } }
$head = (git -C $Root rev-parse --short HEAD)
$exeInfo = Get-Item $Exe
Log "tag $Tag mode $Mode head $head exe $($exeInfo.Length) bytes $($exeInfo.LastWriteTime.ToString('o'))"
function Run($name, $argv) {
    $out = Join-Path $Raw "$Tag-$name.out"; $err = Join-Path $Raw "$Tag-$name.err"
    Log "run $name"
    $t = Get-Date
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    Log ("  {0} exit {1} in {2:N1} s" -f $name, $p.ExitCode, ((Get-Date) - $t).TotalSeconds)
    if ($p.ExitCode -ne 0) { throw "$name exit $($p.ExitCode)" }
}
try {
    $common = @($Model, '--ckpt-dir', $CkptDir, '--ckpt-tag', $Ckpt, '--ctx', "$Ctx",
                '--plan', $Plan, '--questions', $Qs, '--skip-fast-check')
    if ($Mode -eq 'mats') { Run 'mats' ($common + @('--bench-mats')) }
    elseif ($Mode -eq 'check') { Run 'check' ($common + @('--check-gemv')) }
    elseif ($Mode -eq 'dump') {
        Run 'dump' ($common + @('--decode', '8', '--temp', '0', '--top-p', '1',
            '--dump-step0', (Join-Path $Raw "$Tag-dump"), '--dump-steps', '8', '--logits-hash'))
    }
    else {
        if ($Mode -ne 'e2e') { Run 'rpt' ($common + @('--bench-rpt') + ($ServeArgs -split ' ' | Where-Object { $_ })) }
        if ($Mode -ne 'rpt') {
            Run 'e2e' ($common + @('--decode', '64', '--temp', '0.6', '--top-p', '1.0', '--logits-hash',
                '--out', (Join-Path $Raw "$Tag-e2e.txt"), '--jsonl', (Join-Path $Raw "$Tag-e2e.jsonl")))
        }
    }
}
finally {
    Remove-Item -Path $Marker -Force -ErrorAction SilentlyContinue
    Log "released $Marker"
}
Log 'done'
