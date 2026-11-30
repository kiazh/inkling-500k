# sel-token-ab: the 500K decode token with the sparse selector in and out of the
# graph. Same binary, same checkpoint, same greedy prompt; only --sel-gpu differs.
# Protocol matches scripts/combined-ab.ps1: srv30 at 499995, 64 greedy tokens.
param([int]$Repeats = 2, [int]$Retries = 8)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\sel-gpu'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Log = Join-Path $Raw 'token-ab-driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('serve-500k','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
           'attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht')
function GpuBusy { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName -or $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|wht-serve$)' }) }
function FreeGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2) }
function Wait-Quiet {
    for ($k = 0; $k -lt 720; $k++) {
        Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object {
            Log "kill llama-server $($_.Id)"; Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
        }
        $g = GpuBusy
        if ($g.Count -eq 0 -and (FreeGB) -gt 3.0) { return }
        if ($k % 6 -eq 0) {
            $b = @(); if ($g.Count) { $b += ($g | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) }
            Log "wait $($k*5)s free $(FreeGB) GB busy: $($b -join ',')"
        }
        Start-Sleep -Seconds 5
    }
    throw 'no quiet window within 60 min'
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
foreach ($e in @($Exe, $Model, $Plan, $Qs)) { if (-not (Test-Path $e)) { throw "missing $e" } }
$common = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
            '--no-wht', '--plan', $Plan, '--questions', $Qs, '--skip-fast-check',
            '--decode', '64', '--temp', '0', '--top-p', '1.0', '--logits-hash')
$arms = @(
    @{ name = 'dense';    extra = @() },
    @{ name = 'sel-gpu';  extra = @('--sel-gpu') }
)
function Run-Arm($arm, $rep) {
    for ($try = 1; $try -le $Retries; $try++) {
        Wait-Quiet
        $tag = "$($arm.name)-$rep"
        $out = Join-Path $Raw "$tag.txt"; $err = Join-Path $Raw "$tag.err"
        Log "run $tag try $try"
        $t = Get-Date
        $argv = $common + $arm.extra + @('--out', $out, '--jsonl', (Join-Path $Raw "$tag.jsonl"))
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput (Join-Path $Raw "$tag.stdout") -RedirectStandardError $err
        $ok = $false
        if ($p.ExitCode -eq 0 -and (Test-Path $out)) {
            $ok = [bool](Select-String -Path $out -Pattern 'p50' -Quiet)
        }
        Log ("  {0} exit {1} in {2:N1} s ok={3}" -f $tag, $p.ExitCode, ((Get-Date) - $t).TotalSeconds, $ok)
        if ($ok) { return }
        $tail = if (Test-Path $err) { (Get-Content $err -Tail 6) -join ' | ' } else { '' }
        Log "  fail tail: $tail"
        Start-Sleep -Seconds 8
    }
    throw "$($arm.name) failed"
}
Wait-Quiet
for ($r = 1; $r -le $Repeats; $r++) { foreach ($arm in $arms) { Run-Arm $arm $r } }
Log 'sel-token-ab complete'
