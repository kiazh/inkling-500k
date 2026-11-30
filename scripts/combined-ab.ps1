# combined-ab: one clean end-to-end token A/B for the dense-kernel swap + fused
# attention + barrier merges. Same checkpoint, prompt, decode length, greedy
# sampler; the RNG seed is the hard-coded 0x9e3779b97f4a7c15 in both builds.
#
#   before = 4027218 (dynk/dynv fix; old dense GEMVs, two-pass attention, 2104 bars)
#   after  = 7fc2d8c scoreplane-merge (dense swap, fused attention, 1891 bars)
#
# Both binaries are built in separate worktrees so the main tree's WIP is untouched.
param([int]$Repeats = 3, [int]$Retries = 12)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\combined-ab'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Log = Join-Path $Raw 'driver.log'
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('serve-500k','serve-500k-inst2','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench',
           'attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht','attn-qsa-oracle',
           'attn-sparsity','attn-shared','attn-bias','attn-coarse','attn-kvrep','attn4k-test',
           'layer-test','layer-attn','layer-seq','head-test','control-test','depth-test','type-test')
function GpuBusy { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName -or $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|wht-serve$)' }) }
function MergeVerifyBusy {
    @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'powershell' -and $_.CommandLine -match 'merge-verify\.ps1' })
}
function FreeGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2) }
function Wait-Quiet {
    for ($k = 0; $k -lt 480; $k++) {
        Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object {
            Log "kill llama-server $($_.Id)"; Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
        }
        $mv = MergeVerifyBusy
        $g = GpuBusy
        if ($mv.Count -eq 0 -and $g.Count -eq 0 -and (FreeGB) -gt 8.0) { return }
        if ($k % 6 -eq 0) {
            $b = @(); if ($mv.Count) { $b += 'merge-verify' }; if ($g.Count) { $b += ($g | ForEach-Object { "$($_.ProcessName):$($_.Id)" }) }
            Log "wait $($k*5)s free $(FreeGB) GB busy: $($b -join ',')"
        }
        Start-Sleep -Seconds 5
    }
    throw 'no quiet window within 20 min'
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$Before = Join-Path $Root 'wt-before\rust-engine\target-serve\release\serve-500k.exe'
$After = Join-Path $Root 'wt-merge\rust-engine\target-serve\release\serve-500k.exe'
foreach ($e in @($Before, $After, $Model, $Plan, $Qs)) { if (-not (Test-Path $e)) { throw "missing $e" } }
$common = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
            '--plan', $Plan, '--questions', $Qs, '--skip-fast-check',
            '--decode', '64', '--temp', '0', '--top-p', '1.0', '--logits-hash')
$arms = @(
    @{ name = 'before'; exe = $Before; extra = @(); wd = (Join-Path $Root 'wt-before\rust-engine') },
    @{ name = 'after';  exe = $After;  extra = @('--fused', '--no-wht'); wd = (Join-Path $Root 'wt-merge\rust-engine') }
)
function Run-Arm($arm, $rep) {
    for ($try = 1; $try -le $Retries; $try++) {
        Wait-Quiet
        $tag = "$($arm.name)-$rep"
        $out = Join-Path $Raw "$tag.txt"; $err = Join-Path $Raw "$tag.err"
        Log "run $tag try $try"
        $t = Get-Date
        $argv = $common + $arm.extra + @('--out', $out, '--jsonl', (Join-Path $Raw "$tag.jsonl"))
        $p = Start-Process -FilePath $arm.exe -WorkingDirectory $arm.wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput (Join-Path $Raw "$tag.stdout") -RedirectStandardError $err
        $ok = $false
        if ($p.ExitCode -eq 0 -and (Test-Path $out)) {
            $ok = [bool](Select-String -Path $out -Pattern 'decode .*p50' -Quiet)
        }
        Log ("  {0} exit {1} in {2:N1} s ok={3}" -f $tag, $p.ExitCode, ((Get-Date) - $t).TotalSeconds, $ok)
        if ($ok) { return }
        Start-Sleep -Seconds 8
    }
    throw "$($arm.name) failed"
}
Wait-Quiet
for ($r = 1; $r -le $Repeats; $r++) {
    foreach ($arm in $arms) { Run-Arm $arm $r }
}
# command counts: before uses --bench-visits (no --count-commands at 4027218);
# after uses --count-commands (one token, no sampling).
Wait-Quiet
Log 'count before'
$a = Start-Process -FilePath $Before -WorkingDirectory (Join-Path $Root 'wt-before\rust-engine') -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput (Join-Path $Raw 'count-before.out') -RedirectStandardError (Join-Path $Raw 'count-before.err') `
    -ArgumentList (@($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995', '--plan', $Plan,
        '--questions', $Qs, '--skip-fast-check', '--bench-visits'))
Log "count before exit $($a.ExitCode)"
Wait-Quiet
Log 'count after'
$b = Start-Process -FilePath $After -WorkingDirectory (Join-Path $Root 'wt-merge\rust-engine') -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput (Join-Path $Raw 'count-after.out') -RedirectStandardError (Join-Path $Raw 'count-after.err') `
    -ArgumentList (@($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995', '--no-wht', '--plan', $Plan,
        '--questions', $Qs, '--skip-fast-check', '--count-commands'))
Log "count after exit $($b.ExitCode)"
Log 'combined-ab complete'
