# m1_one_qa: run the 10 k-questions one process at a time.
#
# The box restarts the agent server (and its process tree) every few minutes;
# a 3-minute 10-question run does not survive. One question is ~40 s: load the
# bank + checkpoint, prefill 30-40 tokens, decode 128. A killed run loses one
# answer, not the context.
param(
    [Parameter(Mandatory)][int]$Ctx,
    [Parameter(Mandatory)][string]$Tag,
    [string]$Ckpt = 'c7',
    [string]$Name = '',
    [int]$Decode = 128
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wd = Join-Path $Root 'rust-engine'
$Exe = Join-Path $Wd 'target-loader\release\serve-500k.exe'
$Raw = Join-Path $Root 'results\raw\quality-500k'
if (-not $Name) { $Name = "ctx$([int]($Ctx/1024))k-$Ckpt" }
$names = @('serve-500k', 'prefill-chain', 'prefill-chunk', 'prefill-gemm', 'prefill-attn',
    'attn-match', 'attn-refine', 'attn-readsel', 'attn-select2', 'attn-ports', 'attn-wht', 'graph48', 'vk-bench')
function Peers { @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName }) }
function FreeGb { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2) }
function FreeVirtGb { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB, 2) }
function Wait-Idle([int]$maxS = 600) {
    $t = Get-Date
    while ($true) {
        $p = Peers | Where-Object { $_.Id -ne $PID }
        if (-not $p -and (FreeGb) -ge 3.0 -and (FreeVirtGb) -ge 5.0) { return $true }
        if (((Get-Date) - $t).TotalSeconds -ge $maxS) { return $false }
        Start-Sleep -Seconds 5
    }
}
$qsrc = Get-Content (Join-Path $Root 'fixtures\qa-gt16k-serve.tsv') | Where-Object { $_ -and -not $_.StartsWith('#') }
$tmp = Join-Path $Raw 'q1tmp.tsv'
foreach ($line in $qsrc) {
    $f = $line -split "`t"
    $qid = $f[0]
    $out = Join-Path $Raw "$Name-$qid.md"
    if (Test-Path $out) { Write-Host "skip $qid (exists)"; continue }
    @("# id`tquestion`tids", $line) | Set-Content $tmp -Encoding utf8
    $argv = @(
        '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf',
        '--ckpt-dir', '..\results\raw\prefill-chain', '--ckpt-tag', $Ckpt,
        '--ctx', "$Ctx", '--plan', '..\fixtures\serve-500k-expert-plan.txt',
        '--questions', "..\results\raw\quality-500k\q1tmp.tsv",
        '--decode', "$Decode", '--think-budget', '32', '--temp', '0', '--top-p', '1.0',
        '--effort', 'high', '--seed', '0x9e3779b97f4a7c15', '--skip-fast-check', '--fused',
        '--out', "..\results\raw\quality-500k\$Name-$qid.md",
        '--jsonl', "..\results\raw\quality-500k\$Name-$qid.jsonl"
    )
    $ok = $false
    if (-not (Wait-Idle 600)) { Write-Host "FAIL ${qid}: card busy for 10 min"; break }
    for ($try = 1; $try -le 3; $try++) {
        $t = Get-Date
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
            -RedirectStandardOutput (Join-Path $Raw "$Name-$qid.out") -RedirectStandardError (Join-Path $Raw "$Name-$qid.log")
        $sec = [int]((Get-Date) - $t).TotalSeconds
        "$(Get-Date -Format o) $Name $qid try $try exit=$($p.ExitCode) ${sec}s" | Add-Content (Join-Path $Raw 'm1-one-qa.log')
        if ($p.ExitCode -eq 0) { $ok = $true; break }
        Write-Host "retry $qid after exit $($p.ExitCode)"
        Start-Sleep -Seconds 20
    }
    if (-not $ok) { Write-Host "FAIL $qid after 3 tries"; break }
    Write-Host "ok $qid ${sec}s"
}
