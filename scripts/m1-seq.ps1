# m1-seq: run the m1-audit measurement sequence, waiting for a quiet GPU between
# steps and retrying when the concurrent 500K session takes the card.
# Stale .gpu-owner-* files are ignored; only live processes count.
param([string]$Only = '', [int]$Retries = 4)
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
        if ((Busy).Count -eq 0 -and (FreeGB) -gt 6.0) { $ok++ } else { $ok = 0 }
        Start-Sleep -Seconds 10
    }
}
$steps = @(
    @{ tag = 'dense-diff';           kind = 'tool';  exe = 'rust-engine\target-serve\release\dense-diff.exe' },
    @{ tag = 'gemvfix-check';        kind = 'check'; exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe' },
    @{ tag = 'gemvfix-mats';         kind = 'mats';  exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe' },
    @{ tag = 'dynfix2-rpt';          kind = 'rpt';   exe = 'results\raw\m1-audit\bin\m1-dynfix.exe' },
    @{ tag = 'gemvfix-rpt';          kind = 'rpt';   exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe' },
    @{ tag = 'oldctrl-rpt';          kind = 'rpt';   exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe'; extra = 'INKLING_OLD_FFNCTRL=1' },
    @{ tag = 'dynfix2-dump';         kind = 'dump';  exe = 'results\raw\m1-audit\bin\m1-dynfix.exe' },
    @{ tag = 'gemvfix-dump';         kind = 'dump';  exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe' },
    @{ tag = 'gemvfix-e2e';          kind = 'e2e';   exe = 'results\raw\m1-audit\bin\m1-gemvfix.exe' }
)
foreach ($s in $steps) {
    if ($Only -and $Only -ne $s.tag) { continue }
    $done = $false
    for ($i = 0; $i -lt $Retries -and -not $done; $i++) {
        Wait-Quiet
        Log "step $($s.tag) attempt $($i + 1) free $(FreeGB) GB"
        $exe = Join-Path $Root $s.exe
        if (-not (Test-Path $exe)) { throw "missing $exe" }
        if ($s.kind -eq 'tool') {
            $out = Join-Path $Raw "$($s.tag).out"; $err = Join-Path $Raw "$($s.tag).err"
            $p = Start-Process -FilePath $exe -WorkingDirectory (Join-Path $Root 'rust-engine') `
                -ArgumentList @((Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf')) `
                -NoNewWindow -Wait -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
        } else {
            try {
                $extraArg = if ($s.ContainsKey('extra')) { $s.extra } else { '' }
                & (Join-Path $Root 'scripts\m1-audit.ps1') -Tag $s.tag -Mode $s.kind -Exe $exe -Extra $extraArg
                $p = $null
            } catch {
                Log "  exception: $($_.Exception.Message)"
                $p = [pscustomobject]@{ ExitCode = 1 }
            }
        }
        if ($null -eq $p -or $p.ExitCode -eq 0) { $done = $true; Log "step $($s.tag) done" }
        else { Log "step $($s.tag) failed exit $($p.ExitCode); retry"; Start-Sleep -Seconds 20 }
    }
    if (-not $done) { Log "step $($s.tag) GAVE UP" }
}
Log 'sequence complete'
