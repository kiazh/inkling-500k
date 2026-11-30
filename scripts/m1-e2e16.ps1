# m1-e2e16: paired before/after 16-token decode at 16K, in whatever gap the
# co-tenant leaves. Old kernels = m1-dynfix (pre-WHT build, loads unb16);
# new kernels = m1-gemvfix6 (needs --no-wht for the basis-0 checkpoint).
param([int]$Retries = 40)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\m1-audit'
$Log = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
           'serve-500k','attn-match','attn-refine','attn-readsel','attn-select2','attn-ports',
           'attn-wht','attn-qsa-oracle','attn-sparsity','attn-shared','attn-bias','attn-coarse',
           'attn-kvrep','attn4k-test','layer-test','layer-attn','layer-seq','head-test')
function Busy { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName }) }
function FreeGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2) }
function Wait-Quiet {
    for ($k = 0; $k -lt 120; $k++) { if ((Busy).Count -eq 0 -and (FreeGB) -gt 4.5) { break }; Start-Sleep -Seconds 2 }
}
$common = @((Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'),
    '--ckpt-dir', (Join-Path $Root 'results\raw\prefill-chain'), '--ckpt-tag', 'unb16',
    '--ctx', '16384', '--plan', (Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'),
    '--questions', (Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'),
    '--skip-fast-check', '--decode', '16', '--temp', '0', '--top-p', '1.0')
$runs = @(
    @{ name = 'c16k-e2e-before'; exe = 'results\raw\m1-audit\bin\m1-dynfix.exe'; extra = @() },
    @{ name = 'c16k-e2e-after';  exe = 'results\raw\m1-audit\bin\m1-gemvfix6.exe'; extra = @('--no-wht') }
)
foreach ($r in $runs) {
    $done = $false
    for ($i = 0; $i -lt $Retries -and -not $done; $i++) {
        Wait-Quiet
        Get-Process -Name llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 1
        Log "e2e $($r.name) attempt $($i + 1) free $(FreeGB) GB"
        $exe = Join-Path $Root $r.exe
        $out = Join-Path $Raw "$($r.name).txt"
        $err = Join-Path $Raw "$($r.name).err"
        $argv = $common + $r.extra + @('--out', $out, '--jsonl', (Join-Path $Raw "$($r.name).jsonl"))
        $p = Start-Process -FilePath $exe -WorkingDirectory (Join-Path $Root 'rust-engine') -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput (Join-Path $Raw "$($r.name).stdout") -RedirectStandardError $err -ArgumentList $argv
        if ($p.ExitCode -eq 0) { $done = $true; Log "e2e $($r.name) done" }
        else { Log "e2e $($r.name) failed exit $($p.ExitCode)"; Start-Sleep -Seconds 8 }
    }
    if (-not $done) { Log "e2e $($r.name) GAVE UP" }
}
Log 'e2e16 complete'
