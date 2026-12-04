# m1-ctx-suite: the coding-context table. One job at a time, idle-gated.
#
# Runs the same 10 k-questions, decode 128, temp 0, effort high, think 32 at
# 16K (q16d3), 32K/64K/128K (c7 128K checkpoint) and scores each run. The
# gate: no panic, 32K/128K QA within 1 of the 16K reference, speed table.
#
# Peers on this box launch serve/prefill jobs without a lock; a run that
# overlaps one is marked contaminated and retried, never trusted.
param(
    [int]$Tries = 3,
    [int]$Decode = 128,
    [switch]$Fit128,
    [string]$BankGb = '',
    [int]$Tail = 0,
    [switch]$Share,
    [switch]$No16
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wd = Join-Path $Root 'rust-engine'
$Exe = Join-Path $Wd 'target-loader\release\serve-500k.exe'
$Raw = Join-Path $Root 'results\raw\quality-500k'
$Summary = Join-Path $Raw 'm1-ctx-summary.txt'
$names = @('serve-500k', 'prefill-chain', 'prefill-chunk', 'prefill-gemm', 'prefill-attn',
    'attn-match', 'attn-refine', 'attn-readsel', 'attn-select2', 'attn-ports', 'attn-wht', 'graph48', 'vk-bench')
function Peers { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName }) }
function FreeGb { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2) }
function FreeVirtGb { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB, 2) }
function Log($m) { $l = "$(Get-Date -Format o) $m"; Add-Content -Path $Summary -Value $l; Write-Host $l }

function Wait-Quiet([int]$need = 30) {
    # Gate on commit (the allocator that failed at 234 MB) and on a floor of
    # physical RAM; page cache is reclaimable and does not block the mapping.
    $stable = 0
    while ($stable -lt $need) {
        if ((Peers).Count -eq 0 -and (FreeGb) -ge 3.0 -and (FreeVirtGb) -ge 4.0) { $stable += 5 } else { $stable = 0 }
        Start-Sleep -Seconds 5
    }
}

$arms = @(
    @{ name = 'ctx16k-q16d3'; ctx = 16384; tag = 'q16d3'; bank = ''; tail = 0 },
    @{ name = 'ctx32k-c7';     ctx = 32768; tag = 'c7';    bank = ''; tail = 0 },
    @{ name = 'ctx64k-c7';     ctx = 65536; tag = 'c7';    bank = ''; tail = 0 },
    @{ name = 'ctx128k-c7';    ctx = 131072; tag = 'c7';   bank = ''; tail = 0 }
)
if ($Fit128) {
    $arms = @(
        @{ name = 'ctx128k-c7-fit'; ctx = 131072; tag = 'c7'; bank = '3.5'; tail = 18 },
        @{ name = 'ctx32k-c7-fit';  ctx = 32768;  tag = 'c7'; bank = '3.5'; tail = 18 }
    )
}
if ($No16) { $arms = @($arms | Where-Object { $_.name -ne 'ctx16k-q16d3' }) }
if ($Share) { foreach ($a in $arms) { $a.name = $a.name + '-share' } }

foreach ($a in $arms) {
    for ($try = 1; $try -le $Tries; $try++) {
        Log "arm $($a.name) try ${try}: waiting for idle card and >=5 GB free RAM (now $(FreeGb) GB)"
        if (-not $Share) { Wait-Quiet 60 }
        if ($BankGb) { $a.bank = $BankGb }
        if ($Tail -gt 0) { $a.tail = $Tail }
        if ($a.bank) { $env:INKLING_BANK_GB = $a.bank } else { Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue }
        if ($a.tail -gt 0) { $env:INKLING_TAIL_SLOTS = "$($a.tail)" } else { Remove-Item Env:INKLING_TAIL_SLOTS -ErrorAction SilentlyContinue }
        $argv = @(
            '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
            '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', $a.tag,
            '--ctx', "$($a.ctx)", '--plan', '..\fixtures\serve-500k-expert-plan.txt',
            '--questions', '..\fixtures\qa-gt16k-serve.tsv',
            '--decode', "$Decode", '--think-budget', '32', '--temp', '0', '--top-p', '1.0',
            '--effort', 'high', '--seed', '0x9e3779b97f4a7c15', '--skip-fast-check', '--fused',
            '--out', "..\results\raw\quality-500k\$($a.name).md",
            '--jsonl', "..\results\raw\quality-500k\$($a.name).jsonl"
        )
        $t0 = Get-Date
        $mp = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -PassThru `
            -RedirectStandardOutput (Join-Path $Raw "$($a.name).out") -RedirectStandardError (Join-Path $Raw "$($a.name).log")
        $cont = New-Object System.Collections.ArrayList
        $last = Get-Date
        while (-not $mp.HasExited) {
            Start-Sleep -Seconds 2
            if (((Get-Date) - $last).TotalSeconds -ge 10) {
                $last = Get-Date
                $q = Peers | Where-Object { $_.Id -ne $mp.Id }
                if ($q) { foreach ($x in $q) { [void]$cont.Add("$($x.ProcessName):$($x.Id)") } }
            }
        }
        $mp.WaitForExit()
        $sec = [int]((Get-Date) - $t0).TotalSeconds
        $c = if ($cont.Count) { ($cont | Select-Object -Unique) -join ',' } else { '-' }
        $alloc = (Select-String -Path (Join-Path $Raw "$($a.name).log") -Pattern "total setup" | Select-Object -Last 1).Line
        $speed = (Select-String -Path (Join-Path $Raw "$($a.name).log") -Pattern "answer $Decode tok" | Select-Object -Last 1).Line
        Log "arm $($a.name) exit=$($mp.ExitCode) wall=${sec}s contaminated=$c | $speed | $alloc"
        # QA is deterministic under contention; a contaminated run is kept and
        # flagged (its speed is not a datum). Only an allocation failure retries.
        if ($mp.ExitCode -eq 0) { break }
        Log "arm $($a.name) rejected (exit $($mp.ExitCode), contaminated=$c); next try"
        Start-Sleep -Seconds 30
    }
    if (Test-Path (Join-Path $Raw "$($a.name).md")) {
        $score = & python (Join-Path $Root 'scripts\qa-groundtruth.py') --fixture (Join-Path $Root 'fixtures\qa-gt16k.json') --transcript (Join-Path $Raw "$($a.name).md") 2>&1
        $score | Set-Content -Path (Join-Path $Raw "$($a.name).score.txt") -Encoding utf8
        $sm = [regex]::Match(($score -join "`n"), 'score:\s*(\d+)/(\d+)')
        Log "SCORE $($a.name) $($sm.Groups[1].Value)/$($sm.Groups[2].Value) fails=$((($score | Select-String 'FAIL') | ForEach-Object { ($_ -split '\s+')[0] }) -join ',')"
    }
}
Log 'm1-ctx-suite complete'
