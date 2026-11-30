# m1-seq16: the same paired A/B on the 16K unb16 checkpoint, which leaves enough
# VRAM for the 500K session's co-tenant jobs. Default bank; only the context and
# checkpoint differ from the 500K run.
param([string]$Only = '', [int]$Retries = 6)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\m1-audit'
$Log = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
           'llama-server','llama-completion','llama-cli','llama-perplexity','serve-500k',
           'attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
           'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
           'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test',
           'dense-diff')
function Busy { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName }) }
function FreeGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2) }
function Wait-Quiet {
    $ok = 0
    while ($ok -lt 2) {
        if ((Busy).Count -eq 0 -and (FreeGB) -gt 5.0) { $ok++ } else { $ok = 0 }
        Start-Sleep -Seconds 10
    }
}
$steps = @(
    @{ tag = 'c16k-gemvfix-rpt';   kind = 'rpt';  exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe' },
    @{ tag = 'c16k-gemvfix-check'; kind = 'check';exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe' },
    @{ tag = 'c16k-dynfix-dump';   kind = 'dump'; exe = 'results\raw\m1-audit\bin\m1-dynfix.exe' },
    @{ tag = 'c16k-gemvfix-dump';  kind = 'dump'; exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe' }
)
foreach ($s in $steps) {
    if ($Only -and $Only -ne $s.tag) { continue }
    $done = $false
    for ($i = 0; $i -lt $Retries -and -not $done; $i++) {
        Wait-Quiet
        Log "step $($s.tag) attempt $($i + 1) free $(FreeGB) GB"
        $exe = Join-Path $Root $s.exe
        if (-not (Test-Path $exe)) { throw "missing $exe" }
        Start-Sleep -Seconds 5
        try {
            $extraArg = if ($s.ContainsKey('extra')) { $s.extra } else { '' }
            & (Join-Path $Root 'scripts\m1-audit.ps1') -Tag $s.tag -Mode $s.kind -Exe $exe -Extra $extraArg -Ckpt 'unb16' -Ctx 16384
            $p = $null
        } catch {
            Log "  exception: $($_.Exception.Message)"
            $p = [pscustomobject]@{ ExitCode = 1 }
        }
        if ($null -eq $p -or $p.ExitCode -eq 0) { $done = $true; Log "step $($s.tag) done" }
        else { Log "step $($s.tag) failed exit $($p.ExitCode); retry"; Start-Sleep -Seconds 20 }
    }
    if (-not $done) { Log "step $($s.tag) GAVE UP" }
}
Log 'sequence16 complete'
