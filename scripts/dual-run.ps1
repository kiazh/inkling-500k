# dual-run: run one serve-500k arm at 16K, retrying while a co-tenant holds the card.
# Usage: dual-run.ps1 -Name <tag> -Extra @('--temp','0') [-Decode 48] [-Ctx 16384] [-Bank 5.1]
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [string[]]$Extra = @(),
    [int]$Decode = 48,
    [int]$Ctx = 16384,
    [string]$Bank = '',
    [int]$Retries = 40,
    [int]$MaxWaitMin = 25
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Raw = Join-Path $Root 'results\raw\dual'
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$Ckpt = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Qs = Join-Path $Root 'fixtures\serve-500k-questions-1.tsv'
$Exe = Join-Path $Root 'rust-engine\target-serve\release\serve-500k.exe'
$Wd = Join-Path $Root 'rust-engine'

function VramGB {
    $s = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples |
        Where-Object { $_.CookedValue -gt 100MB } | Measure-Object -Property CookedValue -Sum
    if ($s.Sum) { [math]::Round($s.Sum / 1GB, 2) } else { 0 }
}
function OtherGpu() {
    @(Get-Process -ErrorAction SilentlyContinue |
        Where-Object { $_.ProcessName -match 'llama|prefill|serve-500k|graph48|attn-|ffn-|union' -and $_.Id -ne $PID } |
        Select-Object -ExpandProperty ProcessName)
}

$out = Join-Path $Raw "$Name.txt"
$err = Join-Path $Raw "$Name.err"
$stdout = Join-Path $Raw "$Name.out"
for ($try = 1; $try -le $Retries; $try++) {
    $others = OtherGpu
    if ($others.Count -gt 0) {
        if ($try -eq 1) { $waitStart = Get-Date }
        if (((Get-Date) - $waitStart).TotalMinutes -gt $MaxWaitMin) {
            Write-Host "give up: co-tenant held the card for $MaxWaitMin min"
            exit 2
        }
        Write-Host "wait: co-tenant $($others -join ',') live; sleep 20"
        Start-Sleep -Seconds 20
        continue
    }
    Write-Host "run $Name try $try vram_before=$(VramGB) GB"
    if ($Bank) { $env:INKLING_BANK_GB = $Bank } else { Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue }
    $argv = @($Model, '--ckpt-dir', $Ckpt, '--ckpt-tag', 'q16d3', '--ctx', "$Ctx",
        '--plan', $Plan, '--questions', $Qs, '--decode', "$Decode",
        '--think-budget', '0', '--skip-fast-check', '--out', $out) + $Extra
    $t = Get-Date
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $err
    $secs = ((Get-Date) - $t).TotalSeconds
    Remove-Item Env:INKLING_BANK_GB -ErrorAction SilentlyContinue
    Write-Host ("  exit {0} in {1:N1} s vram_after={2} GB" -f $p.ExitCode, $secs, (VramGB))
    if ($p.ExitCode -eq 0) { break }
    if (Select-String -Path $err -Pattern 'device memory allocation has failed|memory allocation of' -Quiet) {
        Write-Host "  alloc failure; wait 20"
        Start-Sleep -Seconds 20
    } else { break }
}
$summary = @()
foreach ($pat in @('p50 (\d+) ms', 'tok/s', 'lane-bench', 'visit-bench baseline', 'lanes:')) {
    foreach ($m in Select-String -Path @($err, $stdout) -Pattern $pat -ErrorAction SilentlyContinue) { $summary += $m.Line.Trim() }
}
Write-Host "---- $Name ----"
$summary | ForEach-Object { Write-Host $_ }
