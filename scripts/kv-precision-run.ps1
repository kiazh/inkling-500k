param(
    [string]$Bin        = 'build\llama-b12810-xkvp\build-vulkan\bin\llama-perplexity.exe',
    [string]$TagPrefix  = 'kvp',
    [switch]$WaitIdle,
    [int]$WaitMinutes   = 780,
    [int]$SettleSeconds = 120
)

$ErrorActionPreference = 'Stop'
$root    = Split-Path $PSScriptRoot -Parent
$binPath = Join-Path $root $Bin
$model   = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$fixture = Join-Path $root 'fixtures\prompt-32k.txt'
$outRoot = Join-Path $root 'results\raw\kv-precision'
$waitLog = Join-Path $outRoot 'wait.log'
New-Item -ItemType Directory -Force -Path $outRoot | Out-Null

if (-not (Test-Path $binPath)) { throw "missing binary: $binPath" }

# control first, then one row per precision variant
$variants = @(
    @{ tag = 'none';         share = 'none';   prec = $null  },
    @{ tag = 'global-q4q4';  share = 'global'; prec = 'base' },
    @{ tag = 'global-k8v4';  share = 'global'; prec = 'k8v4' },
    @{ tag = 'global-k4v8';  share = 'global'; prec = 'k4v8' },
    @{ tag = 'global-k5v4';  share = 'global'; prec = 'k5v4' },
    @{ tag = 'global-k5v5';  share = 'global'; prec = 'k5v5' },
    @{ tag = 'global-k8v8';  share = 'global'; prec = 'k8v8' }
)

function Get-Busy {
    @(Get-Process llama-server, llama-perplexity -ErrorAction SilentlyContinue)
}

if ($WaitIdle) {
    $deadline = (Get-Date).AddMinutes($WaitMinutes)
    while ((Get-Date) -lt $deadline) {
        $busy = Get-Busy
        if ($busy.Count -eq 0) { break }
        $hb = Join-Path $root 'results\raw\xkv-cold-500k-global-ncmoe8\heartbeat.txt'
        $last = if (Test-Path $hb) { (Get-Content $hb | Where-Object { $_ -like 'last=*' } | Select-Object -Last 1) } else { '' }
        "$((Get-Date).ToString('o')) waiting: $($busy.Count) gpu job(s); $last" |
            Add-Content $waitLog
        Start-Sleep -Seconds 60
    }
}

$busy = Get-Busy
if ($busy.Count -gt 0) {
    "still busy after wait: $($busy.Id -join ',')" | Add-Content $waitLog
    exit 2
}

# let the driver release the adapter and the page file settle
Start-Sleep -Seconds $SettleSeconds

$rows = @()
foreach ($v in $variants) {
    $tag = "$TagPrefix-$($v.tag)"
    $dir = Join-Path $outRoot $tag
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $out = Join-Path $dir 'stdout.log'
    $err = Join-Path $dir 'stderr.log'

    $env:INKLING_KV_SHARE = $v.share
    if ($v.prec) { $env:INKLING_KV_PREC = $v.prec } else { Remove-Item Env:INKLING_KV_PREC -ErrorAction SilentlyContinue }

    $argv = @(
        '-m', $model,
        '-f', $fixture,
        '-c', '4096', '-b', '2048', '-ub', '256',
        '-ngl', '99', '--n-cpu-moe', '0', '-fa', 'on',
        '-ctk', 'q4_0', '-ctv', 'q4_0',
        '--chunks', '4',
        '-lv', '4'
    )

    "$((Get-Date).ToString('o')) run $tag share=$($v.share) prec=$($v.prec)" | Add-Content $waitLog
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process $binPath -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $out -RedirectStandardError $err
    $sw.Stop()
    "exit=$($p.ExitCode) seconds=$([math]::Round($sw.Elapsed.TotalSeconds,1))" | Set-Content (Join-Path $dir 'exit.txt')

    $ppl = $null
    $pm  = $null
    $m = Select-String -Path $err -Pattern 'Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)' -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($m) {
        $ppl = [double]$m.Matches[0].Groups[1].Value
        $pm  = [double]$m.Matches[0].Groups[2].Value
    }

    $kvBase = Select-String -Path $err -Pattern 'llama_kv_cache: size =\s+([\d.]+) MiB.*?(\d+) layers.*?K \(([^)]*)\):\s+([\d.]+) MiB, V \(([^)]*)\):\s+([\d.]+) MiB' -ErrorAction SilentlyContinue
    $kvBaseMib = $null; $kvBaseK = $null; $kvBaseV = $null
    $kvSwaMib = $null
    foreach ($line in $kvBase) {
        $layers = [int]$line.Matches[0].Groups[2].Value
        if ($layers -le 8) {
            $kvBaseMib = [double]$line.Matches[0].Groups[1].Value
            $kvBaseK   = [double]$line.Matches[0].Groups[4].Value
            $kvBaseV   = [double]$line.Matches[0].Groups[6].Value
        } else {
            $kvSwaMib  = [double]$line.Matches[0].Groups[1].Value
        }
    }

    $row = [pscustomobject]@{
        tag        = $tag
        share      = $v.share
        prec       = if ($v.prec) { $v.prec } else { 'base' }
        ppl        = $ppl
        pm         = $pm
        kv_base_mib= $kvBaseMib
        kv_base_k  = $kvBaseK
        kv_base_v  = $kvBaseV
        kv_swa_mib = $kvSwaMib
        total_mib  = if ($kvBaseMib -and $kvSwaMib) { [math]::Round($kvBaseMib + $kvSwaMib, 2) } else { $null }
        seconds    = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        exit       = $p.ExitCode
    }
    $rows += $row
    $rows | Export-Csv -Path (Join-Path $outRoot 'summary.csv') -NoTypeInformation
}

# deltas against the unshared control and the shared q4/q4 control
$none = $rows | Where-Object { $_.tag -eq "$TagPrefix-none" } | Select-Object -First 1
$base = $rows | Where-Object { $_.tag -eq "$TagPrefix-global-q4q4" } | Select-Object -First 1
foreach ($r in $rows) {
    $r | Add-Member -NotePropertyName delta_none_pct -NotePropertyValue $(if ($none.ppl -and $r.ppl) { [math]::Round(100.0*($r.ppl/$none.ppl - 1), 2) } else { $null })
    $r | Add-Member -NotePropertyName delta_q4_pct   -NotePropertyValue $(if ($base.ppl -and $r.ppl) { [math]::Round(100.0*($r.ppl/$base.ppl - 1), 2) } else { $null })
}
$rows | Export-Csv -Path (Join-Path $outRoot 'summary.csv') -NoTypeInformation

$md = @('| variant | share | K/V | PPL | +/- | vs none | vs q4/q4 | KV base MiB | KV SWA MiB | total KV MiB |', '|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
foreach ($r in $rows) {
    $md += ('| {0} | {1} | {2} | {3} | {4} | {5} | {6} | {7} | {8} | {9} |' -f `
        $r.tag, $r.share, $r.prec, $r.ppl, $r.pm, $r.delta_none_pct, $r.delta_q4_pct, $r.kv_base_mib, $r.kv_swa_mib, $r.total_mib)
}
$md | Set-Content (Join-Path $outRoot 'summary.md')
"$((Get-Date).ToString('o')) done" | Add-Content $waitLog
