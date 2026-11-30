# sel-sigmaq-audit: the four-gate audit of the sparse selector at 500K, after
# the fit change. Same checkpoint (c30), same single real query, same union
# sweep, three fits on the same binary:
#
#   sigmak : the engine's historical fit (key covariance, INKLING_SEL_QDUMP unset)
#   sigmaq : E[q q^T] per KV head from a real 500K decode (INKLING_SEL_QDUMP)
#   anacb  : the analyzer's measured RFQP2 codebook (INKLING_SEL_FIT_FILE), the
#            ceiling this experiment can reach without new data
#
# Union is an output, not an input: each arm gets the same --sel-frac sweep so
# the comparison can be made at a matched union. SEL_DIAG=1 adds the pq-vs-true
# score correlation and the captured mass that named the defect.
param([int]$Retries = 6)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\sel-gpu'
$Fit = Join-Path $Root 'results\raw\sel-fit'
$Log = Join-Path $Raw 'sigmaq-audit-driver.log'
New-Item -ItemType Directory -Force -Path $Raw, $Fit | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('serve-500k','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48','vk-bench','attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht')
function GpuBusy { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName -or $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|wht-serve$)' }) }
function Wait-Quiet {
    for ($k = 0; $k -lt 240; $k++) {
        $g = GpuBusy
        if ($g.Count -eq 0) { return }
        if ($k % 6 -eq 0) { Log "wait busy: $(($g | ForEach-Object { $_.ProcessName }) -join ',')" }
        Start-Sleep -Seconds 5
    }
    throw 'gpu busy'
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Fracs = @('0.050','0.055','0.060','0.065','0.070')
$Arms = @(
    @{ name = 'sigmak'; qdump = $null;                                              cb = $null },
    @{ name = 'sigmaq'; qdump = (Join-Path $Fit 'qdump-500k-c30.bin');              cb = $null },
    @{ name = 'anacb';  qdump = $null;                                              cb = (Join-Path $Root 'results\raw\refine\refine-pq88w.bin') }
)
foreach ($a in $Arms) {
    if ($a.qdump -and -not (Test-Path $a.qdump)) { throw "missing $($a.qdump)" }
    if ($a.cb -and -not (Test-Path $a.cb)) { throw "missing $($a.cb)" }
}
foreach ($a in $Arms) {
    foreach ($f in $Fracs) {
        $tag = "$($a.name)-f$($f.Replace('.',''))"
        $out = Join-Path $Raw "$tag.txt"; $err = Join-Path $Raw "$tag.err"
        $ok = $false
        for ($try = 1; $try -le $Retries; $try++) {
            Wait-Quiet
            Log "run $tag try $try"
            $env:SEL_DIAG = '1'
            if ($a.qdump) { $env:INKLING_SEL_QDUMP = $a.qdump } else { Remove-Item Env:INKLING_SEL_QDUMP -ErrorAction SilentlyContinue }
            if ($a.cb) { $env:INKLING_SEL_FIT_FILE = $a.cb } else { Remove-Item Env:INKLING_SEL_FIT_FILE -ErrorAction SilentlyContinue }
            # The fit does not depend on frac: refit on the first run of an arm,
            # then reuse the SLFIT2 cache (the metric is in the file name, so a
            # Sigma_k cache can never be read as a Sigma_q fit).
            $refit = if ($f -eq $Fracs[0]) { @('--sel-refit') } else { @() }
            $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'c30', '--ctx', '499995', '--no-wht',
                '--questions', $Qs, '--bench-sel', '--sel-frac', $f, '--sel-lambda', '1.4',
                '--sel-fit-cache', (Join-Path $Fit "audit-$($a.name)")) + $refit
            $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
                -RedirectStandardOutput (Join-Path $Raw "$tag.out") -RedirectStandardError $err
            if ($p.ExitCode -eq 0 -and (Test-Path $err) -and (Select-String -Path $err -Pattern 'sel-audit: out err' -Quiet)) {
                $ok = $true; break
            }
            $tail = if (Test-Path $err) { (Get-Content $err -Tail 4) -join ' | ' } else { '' }
            Log "  exit $($p.ExitCode) $tail"
            Start-Sleep -Seconds 5
        }
        if (-not $ok) { Log "FAILED $tag"; continue }
        $union = (Select-String -Path $err -Pattern 'union ([\d.]+)% of the pool').Matches.Groups[1].Value
        $errl = (Select-String -Path $err -Pattern 'out err ([\d.]+)%  cos ([\d.]+)  p_tail ([\d.]+)').Matches
        $mrg = (Select-String -Path $err -Pattern 'margin dense ([\d.]+) sparse ([\d.]+) ratio ([\d.]+)').Matches
        $corr = @(Select-String -Path $err -Pattern 'pq-vs-true corr ([\d.]+), pq top-\d+ captures ([\d.]+)')
        $cm = $corr | ForEach-Object { [double]$_.Matches.Groups[1].Value }
        $cap = $corr | ForEach-Object { [double]$_.Matches.Groups[2].Value }
        $line = "RESULT $tag union $union | err $($errl.Groups[1].Value) cos $($errl.Groups[2].Value) p_tail $($errl.Groups[3].Value) | margin $($mrg.Groups[3].Value) | corr $(($cm | Measure-Object -Minimum).Minimum)-$(($cm | Measure-Object -Maximum).Maximum) mean $([math]::Round(($cm | Measure-Object -Average).Average,3)) | cap $(($cap | Measure-Object -Minimum).Minimum)-$(($cap | Measure-Object -Maximum).Maximum) mean $([math]::Round(($cap | Measure-Object -Average).Average,3))"
        Log $line
    }
}
Log 'sigmaq-audit complete'
