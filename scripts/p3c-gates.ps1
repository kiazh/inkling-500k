# p3c-gates: the vec4 seq-GEMV gates, in value order.
#
# G1 bits (14 s) -> G3b 500K p50/text (30 s) -> only then G2 16K QA (5 min).
# The ab-clean 4-arm waiter is stopped on purpose: it tests the 1-row form that
# is already rejected, and a second waiter would race this one.
param([int]$WaitMinutes = 90)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wt = 'C:\Users\kiash\inkling-500k-wt\m1seq'
$Exe = Join-Path $Wt 'target-m1seq\release\serve-500k.exe'
$Raw = Join-Path $Root 'results\raw\m1seq-p3c'
$Log = Join-Path $Raw 'driver.log'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Log -Value $l; Write-Host $l }
$busyPat = '^(serve-500k|prefill-chain|prefill-chunk|prefill-gemm|prefill-attn|vk-bench|barrier-inst|attn-.*|wht-.*|graph48|llama-(cli|completion|perplexity))$'
function GpuOwners { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $busyPat }) }
function MemFree { $os = Get-CimInstance Win32_OperatingSystem; [pscustomobject]@{ commit = [math]::Round($os.FreeVirtualMemory / 1MB, 1); phys = [math]::Round($os.FreePhysicalMemory / 1MB, 1) } }
function Wait-Clean([int]$minutes) {
    $start = Get-Date; $quiet = 0
    while ($true) {
        $o = GpuOwners; $m = MemFree
        if ($o.Count -eq 0 -and $m.commit -ge 14 -and $m.phys -ge 8) {
            $quiet++
            if ($quiet -ge 6) { Start-Sleep -Seconds 5; if ((GpuOwners).Count -eq 0 -and (MemFree).commit -ge 14) { return $true }; $quiet = 0 }
        } else { $quiet = 0 }
        if (((Get-Date) - $start).TotalMinutes -gt $minutes) { return $false }
        if ($quiet -eq 0) { Log ("wait: owners=" + (($o | ForEach-Object { $_.ProcessName }) -join ',') + " commit=$($m.commit) phys=$($m.phys)") }
        Start-Sleep -Seconds 5
    }
}
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
if (-not (Wait-Clean $WaitMinutes)) { Log 'STOP: box never clean'; exit 1 }
$env:INKLING_M1_SEQ = '1'

# G1 - bits at ctx 512 (no checkpoint load; the 104 dense ctrl/dyn sites).
$g1 = Join-Path $Raw 'g1.log'
$argv1 = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '512',
    '--plan', $Plan, '--questions', $Qs, '--skip-fast-check', '--seq-diff')
$p = Start-Process -FilePath $Exe -WorkingDirectory (Join-Path $Wt 'rust-engine') -ArgumentList $argv1 `
    -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $Raw 'g1.out') -RedirectStandardError $g1
$okBits = (Select-String -Path $g1 -Pattern '0 with a bit mismatch -> PASS' -Quiet)
Log "G1 exit=$($p.ExitCode) pass=$okBits"
if (-not $okBits) { Log 'STOP: G1 failed'; exit 1 }

# G3b - 500K, 64 greedy tokens, identical text and p50 <= 67.
$out = Join-Path $Raw 'g3b.txt'
$g3 = Join-Path $Raw 'g3b.log'
$argv3 = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'srv30', '--ctx', '499995',
    '--plan', $Plan, '--questions', $Qs, '--skip-fast-check', '--decode', '64',
    '--temp', '0', '--top-p', '1.0', '--logits-hash', '--out', $out)
$t = Get-Date
$p3 = Start-Process -FilePath $Exe -WorkingDirectory (Join-Path $Wt 'rust-engine') -ArgumentList $argv3 `
    -NoNewWindow -Wait -PassThru -RedirectStandardOutput (Join-Path $Raw 'g3b.out') -RedirectStandardError $g3
$m = [regex]::Match((Get-Content $g3 -Raw), 'p50 (\d+) ms')
$p50 = if ($m.Success) { [int]$m.Groups[1].Value } else { -1 }
function Fenced($path) { $t = Get-Content $path -Raw; $mm = [regex]::Match($t, '```\r?\n(.*?)```', 'Singleline'); if ($mm.Success) { $mm.Groups[1].Value.Trim() } else { '' } }
$same = (Fenced $out) -eq (Fenced (Join-Path $Root 'results\raw\token-bank51-verify.txt'))
Log "G3b p50=$p50 ms identical=$same exit=$($p3.ExitCode) in $([math]::Round(((Get-Date)-$t).TotalSeconds,1))s"

if ($p50 -gt 0 -and $p50 -le 67 -and $same) {
    Log 'G3b PASS; running G2 16K QA'
    & pwsh -NoProfile -File (Join-Path $Root 'scripts\bisect-qa.ps1') -Worktree $Wt -Tag 'm1seq-p3c-qa'
    Log "G2 exit $LASTEXITCODE"
} else {
    Log 'STOP: G3b did not pass (p50 or text); no QA spent'
}
Remove-Item Env:INKLING_M1_SEQ -ErrorAction SilentlyContinue
Log 'p3c gates complete'
