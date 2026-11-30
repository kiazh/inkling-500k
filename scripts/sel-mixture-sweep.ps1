# sel-mixture-sweep: measured out-err curve for
#   Sigma_mix(alpha) = alpha * Sigma_q(doc) + (1-alpha) * Sigma_q(answer)
# on held-out queries only.  The fit excludes every audited token:
#   answer dump : skip 1000,1500,2000,3000,4000,5000
#   doc dump    : skip 0
#
# One GPU process at a time; waits for a quiet card, never kills a co-tenant.
# The fit cache is per alpha, so alpha=0.3 and alpha=0.6 cannot share a codebook.
param(
    [string[]]$Alphas = @('0','0.1','0.2','0.3','0.4','0.5','0.6','0.7','0.8','0.9','1.0'),
    [string[]]$Queries = @('doc-t0','ans-t1500','ans-t3000','ans-t4000'),
    [switch]$SkipExisting
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\sel-fit\mixture'
$CacheRoot = Join-Path $Raw 'cache'
$Log = Join-Path $Raw 'sweep-driver.log'
$Csv = Join-Path $Raw 'sweep.csv'
New-Item -ItemType Directory -Force -Path $Raw, $CacheRoot | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$names = @('serve-500k','prefill-chain','prefill-chunk','prefill-gemm','prefill-attn','graph48',
    'vk-bench','attn-match','attn-refine','attn-readsel','attn-select2','attn-ports','attn-wht')
function GpuBusy {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $names -contains $_.ProcessName -or $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|wht-serve$)'
    })
}
function Wait-Quiet {
    for ($k = 0; $k -lt 360; $k++) {
        $g = GpuBusy
        if ($g.Count -eq 0) { return }
        if ($k % 12 -eq 0) { Log "wait busy: $((($g | ForEach-Object { $_.ProcessName }) -join ','))" }
        Start-Sleep -Seconds 5
    }
    throw 'gpu stayed busy'
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$AnsDump = Join-Path $Root 'results\raw\sel-fit\qdump-500k-c30.bin'
$DocDump = Join-Path $Root 'results\raw\sel-fit\qdump-128k-l5.bin'
$SkipAns = '1000,1500,2000,3000,4000,5000'
$SkipDoc = '0'
if (-not (Test-Path $Csv)) {
    Set-Content -Path $Csv -Value 'alpha,query,union_pool,union_all,err_pct,cos,p_tail,margin_ratio,log'
}
foreach ($a in $Alphas) {
    $tag = 'a' + ($a -replace '\.', '')
    $cache = Join-Path $CacheRoot $tag
    New-Item -ItemType Directory -Force -Path $cache | Out-Null
    $fitPresent = @(Get-ChildItem $cache -Filter 'c30-499995-L5*.bin' -ErrorAction SilentlyContinue).Count -gt 0
    foreach ($q in $Queries) {
        $out = Join-Path $Raw "$tag-$q.log"
        if ($SkipExisting -and (Test-Path $out) -and (Select-String -Path $out -Pattern 'sel-audit: out err' -Quiet)) {
            Log "skip $tag $q (existing)"
            continue
        }
        $qdir = Join-Path $Root "results\raw\sel-fit\mix-q\$q"
        if (-not (Test-Path (Join-Path $qdir 'q.bin'))) { throw "missing query $qdir" }
        Wait-Quiet
        Log "run alpha=$a $q"
        $env:INKLING_SEL_QDUMP = $AnsDump
        $env:INKLING_SEL_QDUMP_DOC = $DocDump
        $env:INKLING_SEL_QDUMP_SKIP = $SkipAns
        $env:INKLING_SEL_QDUMP_DOC_SKIP = $SkipDoc
        $env:INKLING_SEL_ALPHA = $a
        $env:SEL_DUMP = $qdir
        $env:SEL_TOK = '0'
        $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'c30', '--ctx', '499995', '--no-wht',
            '--questions', $Qs, '--bench-sel', '--sel-frac', '0.055', '--sel-lambda', '1.4',
            '--sel-fit-cache', $cache)
        if (-not $fitPresent) { $argv += '--sel-refit' }
        $err = "$out.err"
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput $out -RedirectStandardError $err
        if ($p.ExitCode -ne 0 -or -not (Select-String -Path $err -Pattern 'sel-audit: out err' -Quiet)) {
            Log "FAILED alpha=$a $q exit=$($p.ExitCode)"
            continue
        }
        $fitPresent = $true
        $u = (Select-String -Path $err -Pattern 'union ([\d.]+)% of the pool, ([\d.]+)% of all keys').Matches
        $e = (Select-String -Path $err -Pattern 'out err ([\d.]+)%  cos ([\d.]+)  p_tail ([\d.]+)').Matches
        $m = (Select-String -Path $err -Pattern 'ratio ([\d.]+)').Matches | Select-Object -Last 1
        $line = "$a,$q,$($u.Groups[1].Value),$($u.Groups[2].Value),$($e.Groups[1].Value),$($e.Groups[2].Value),$($e.Groups[3].Value),$($m.Groups[1].Value),$out"
        Add-Content -Path $Csv -Value $line
        Log "RESULT $line"
    }
}
Log 'sweep complete'
