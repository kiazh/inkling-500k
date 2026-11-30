# sel-mix-audit: the held-out regime-mixture curve at 500K.
#
# For each alpha in plan.json:
#   fit Sigma_mix = alpha * Sigma_q(doc) + (1-alpha) * Sigma_q(answer)
#   on the training tokens only (question-prefill tokens and a decode stripe
#   are excluded from the fit), then audit the held-out queries at a fixed
#   --sel-frac 0.055 on the real 500K cache. One visit, layer 5, dense
#   two-pass reference; union is reported because it is an output.
#
# One GPU job at a time: every run waits for the co-tenant set to be empty and
# never kills a process. A 20-minute busy window is a BLOCKED result, not a
# projection.
param([string]$Tag = 'curve', [int]$Retries = 3, [double[]]$Alphas = $null, [string[]]$QueryNames = $null)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Fit = Join-Path $Root 'results\raw\sel-fit'
$Mix = Join-Path $Fit 'mix2'
$Raw = Join-Path $Root 'results\raw\sel-mix'
$Log = Join-Path $Raw "$Tag-driver.log"
New-Item -ItemType Directory -Force -Path $Raw, (Join-Path $Raw $Tag) | Out-Null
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
$plan = Get-Content (Join-Path $Mix 'plan.json') -Raw | ConvertFrom-Json
$SkipAns = Get-Content (Join-Path $Mix 'skip-ans.txt') -Raw
$SkipDoc = Get-Content (Join-Path $Mix 'skip-doc.txt') -Raw
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_IQ2_XXS.gguf'
if (-not (Test-Path $Model)) { $Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf' }
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Qs = Join-Path $Root 'fixtures\qa-gt16k-serve.tsv'
$Exe = Join-Path $Root 'rust-engine\target-sel\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'
$Cache = Join-Path $Fit 'mix2\cache-stripe'
$Jsonl = Join-Path $Raw "$Tag\results.jsonl"
$Queries = @()
foreach ($t in $plan.ans_audit) { $Queries += @{ name = "ans-t$t"; regime = 'ans'; dump = (Join-Path $Mix "q\ans-t$t"); tok = 0 } }
foreach ($t in $plan.doc_audit) { $Queries += @{ name = "doc-t$t"; regime = 'doc'; dump = $plan.doc_dump_dir; tok = [int]$t } }
if ($QueryNames) { $Queries = @($Queries | Where-Object { $QueryNames -contains $_.name }) }
if (-not $Queries.Count) { throw 'no queries selected' }
$AlphaList = if ($Alphas) { $Alphas } else { $plan.alphas }

# Resume: a row with a parsed error is final.
$done = @{}
if (Test-Path $Jsonl) {
    foreach ($line in Get-Content $Jsonl) {
        if (-not $line.Trim()) { continue }
        try { $r = $line | ConvertFrom-Json; if ($null -ne $r.err) { $done["$($r.alpha)|$($r.query)"] = $true } } catch {}
    }
}
Log "plan: $($AlphaList.Count) alphas x $($Queries.Count) held-out queries; fit skips $($plan.skip_ans_count) answer and $($plan.skip_doc_count) doc tokens; resume $($done.Count) rows"

foreach ($a in $AlphaList) {
    $aTag = ('{0:0000}' -f [int][math]::Round($a * 9999))
    $alphaDir = Join-Path $Raw "$Tag\a$('{0:0.0}' -f $a)"
    New-Item -ItemType Directory -Force -Path $alphaDir | Out-Null
    $first = $true
    foreach ($q in $Queries) {
        $key = "$a|$($q.name)"
        if ($done.ContainsKey($key)) { continue }
        $ok = $false
        for ($try = 1; $try -le $Retries; $try++) {
            Wait-Quiet
            $log = Join-Path $alphaDir "$($q.name).log"
            Log "run a=$a q=$($q.name) try $try"
            $env:INKLING_SEL_QDUMP = $plan.answer_dump
            $env:INKLING_SEL_QDUMP_DOC = $plan.doc_dump
            $env:INKLING_SEL_QDUMP_SKIP = $SkipAns
            $env:INKLING_SEL_QDUMP_DOC_SKIP = $SkipDoc
            $env:INKLING_SEL_ALPHA = [string]$a
            $env:SEL_DIAG = '1'
            $env:SEL_DUMP = $q.dump
            $env:SEL_TOK = [string]$q.tok
            $refit = if ($first) { @('--sel-refit') } else { @() }
            $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'c30', '--ctx', '499995', '--no-wht',
                '--questions', $Qs, '--bench-sel', '--sel-frac', [string]$plan.frac, '--sel-lambda', '1.4',
                '--sel-fit-cache', $Cache) + $refit
            $t0 = Get-Date
            $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
                -RedirectStandardOutput (Join-Path $alphaDir "$($q.name).out") -RedirectStandardError $log
            $dt = ((Get-Date) - $t0).TotalSeconds
            if ($p.ExitCode -eq 0 -and (Test-Path $log) -and (Select-String -Path $log -Pattern 'sel-audit: out err' -Quiet)) {
                $ok = $true
                $first = $false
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
            $ms = [regex]::Match($txt, 'sparse ([\d.]+) ms/visit')
            $rows = [regex]::Match($txt, 'sel L5: fit metric (\w+), (\d+) query rows')
            $row = [ordered]@{
                alpha = $a; query = $q.name; regime = $q.regime; frac = $plan.frac
                union_pool = if ($un.Success) { [double]$un.Groups[1].Value } else { $null }
                err = [double]$err.Groups[1].Value; cos = [double]$err.Groups[2].Value
                p_tail = [double]$err.Groups[3].Value
                margin = if ($mrg.Success) { [double]$mrg.Groups[3].Value } else { $null }
                sparse_ms = if ($ms.Success) { [double]$ms.Groups[1].Value } else { $null }
                fit_metric = if ($rows.Success) { $rows.Groups[1].Value } else { $null }
                fit_rows = if ($rows.Success) { [int]$rows.Groups[2].Value } else { $null }
                secs = [math]::Round($dt, 1); when = (Get-Date -Format o)
            }
            ($row | ConvertTo-Json -Compress) | Add-Content -Path $Jsonl
            Log ("RESULT a={0} {1} union {2}% err {3}% cos {4} margin {5} ({6}s)" -f `
                $a, $q.name, $row.union_pool, $row.err, $row.cos, $row.margin, $row.secs)
            break
        }
        if (-not $ok) { Log "FAILED a=$a q=$($q.name)" }
    }
}
Log "$Tag complete"
