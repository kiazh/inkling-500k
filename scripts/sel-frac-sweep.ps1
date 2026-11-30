# sel-frac-sweep: error vs union at fixed answer-regime Sigma_q.
#
# Why: the alpha curve at frac 0.055 puts the answer queries at 5.8-7.3% error,
# above the 4.5% gate, and no alpha fixes it. Error tracks the unread mass, so
# the honest knob is the union, not the metric. This sweep measures the
# error/union curve on the same four held-out answer queries, with the same
# stripe holdout the curve uses, and the production Sigma_q (no doc dump).
#
# Rule, stated before numbers: choose the smallest frac whose mean error over
# the four held-out queries is <=4.5% and whose worst query is <=6.0%. If no
# frac does that, report the curve and keep --sel-gpu off.
param(
    [double[]]$Fracs = @(0.055, 0.10, 0.16, 0.25),
    [string[]]$QueryNames = @('ans-t1000', 'ans-t2000', 'ans-t3000', 'ans-t4000'),
    [int]$Retries = 3,
    [string]$Qdump = '',
    [string]$SkipAns = ''
)
if (-not $Qdump) { $Qdump = 'C:\Users\kiash\inkling-500k\results\raw\sel-fit\qdump-500k-k.bin' }
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Fit = Join-Path $Root 'results\raw\sel-fit'
$Mix = Join-Path $Fit 'mix2'
$Raw = Join-Path $Root 'results\raw\sel-mix'
$Log = Join-Path $Raw 'frac-driver.log'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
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
    Log 'BLOCKED: GPU busy for 20 minutes; no run started'
    throw 'gpu busy'
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Cache = Join-Path $Mix ('cache-frac-' + [IO.Path]::GetFileNameWithoutExtension($Qdump))
$Jsonl = Join-Path $Raw 'frac\results.jsonl'
New-Item -ItemType Directory -Force -Path (Join-Path $Raw 'frac') | Out-Null
$done = @{}
if (Test-Path $Jsonl) {
    foreach ($line in Get-Content $Jsonl) {
        if (-not $line.Trim()) { continue }
        try { $r = $line | ConvertFrom-Json; if ($null -ne $r.err) { $done["$($r.frac)|$($r.query)"] = $true } } catch {}
    }
}
Log "plan: $($Fracs.Count) fracs x $($QueryNames.Count) queries; resume $($done.Count) rows"
$first = $true
foreach ($f in $Fracs) {
    foreach ($q in $QueryNames) {
        if ($done.ContainsKey("$f|$q")) { continue }
        $ok = $false
        for ($try = 1; $try -le $Retries; $try++) {
            Wait-Quiet
            $log = Join-Path $Raw "frac\$q-f$f.log"
            Log "run frac=$f q=$q try $try"
            $env:INKLING_SEL_QDUMP = $Qdump
            if ($SkipAns) { $env:INKLING_SEL_QDUMP_SKIP = $SkipAns } else { Remove-Item Env:INKLING_SEL_QDUMP_SKIP -ErrorAction SilentlyContinue }
            Remove-Item Env:INKLING_SEL_QDUMP_DOC -ErrorAction SilentlyContinue
            Remove-Item Env:INKLING_SEL_ALPHA -ErrorAction SilentlyContinue
            $env:SEL_DIAG = '1'
            $env:SEL_DUMP = (Join-Path $Mix "q\$q")
            $env:SEL_TOK = '0'
            $refit = if ($first) { @('--sel-refit') } else { @() }
            $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'c30', '--ctx', '499995', '--no-wht',
                '--questions', $Qs, '--bench-sel', '--sel-frac', [string]$f, '--sel-lambda', '1.4',
                '--sel-fit-cache', $Cache) + $refit
            $t0 = Get-Date
            $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
                -RedirectStandardOutput (Join-Path $Raw "frac\$q-f$f.out") -RedirectStandardError $log
            $dt = ((Get-Date) - $t0).TotalSeconds
            if ($p.ExitCode -eq 0 -and (Test-Path $log) -and (Select-String -Path $log -Pattern 'sel-audit: out err' -Quiet)) {
                $ok = $true; $first = $false
            } else {
                $tail = if (Test-Path $log) { (Get-Content $log -Tail 3) -join ' | ' } else { '' }
                Log "  exit $($p.ExitCode) in $([math]::Round($dt,1))s $tail"
                Start-Sleep -Seconds 5
                continue
            }
            $txt = Get-Content $log -Raw
            $err = [regex]::Match($txt, 'out err ([\d.]+)%  cos ([\d.]+)  p_tail ([\d.]+)')
            $un = [regex]::Match($txt, 'union ([\d.]+)% of the pool')
            $mrg = [regex]::Match($txt, 'margin dense ([\d.]+) sparse ([\d.]+) ratio ([\d.]+)')
            $row = [ordered]@{
                frac = $f; query = $q
                union_pool = if ($un.Success) { [double]$un.Groups[1].Value } else { $null }
                err = [double]$err.Groups[1].Value; cos = [double]$err.Groups[2].Value
                p_tail = [double]$err.Groups[3].Value
                margin = if ($mrg.Success) { [double]$mrg.Groups[3].Value } else { $null }
                secs = [math]::Round($dt, 1); when = (Get-Date -Format o)
            }
            ($row | ConvertTo-Json -Compress) | Add-Content -Path $Jsonl
            Log ("RESULT frac={0} {1} union {2}% err {3}% cos {4} p_tail {5} ({6}s)" -f `
                $f, $q, $row.union_pool, $row.err, $row.cos, $row.p_tail, $row.secs)
            break
        }
        if (-not $ok) { Log "FAILED frac=$f q=$q" }
    }
}
Log 'frac sweep complete'
