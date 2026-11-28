# Run the true 48-visit Inkling 2 Mini order as 48 chained layer-attn processes.
# Prelude 0-5, core 6-17 x3 passes, postlude 18-23.
# This validates the order and gives a GPU-chain sum; it is not the single-process
# command-buffer runner.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$model = Join-Path $root "models\Inkling-2-Mini-UD-IQ2_XXS.gguf"
$exe = Join-Path $PSScriptRoot "target\release\layer-attn.exe"
$base = Join-Path $root "results\raw\m10r"
New-Item -ItemType Directory -Force $base | Out-Null

function Wait-GpuIdle {
    $deadline = (Get-Date).AddMinutes(30)
    while ((Get-Date) -lt $deadline) {
        $s = (Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples |
            Where-Object { $_.InstanceName -match 'engtype_3d' } | Measure-Object CookedValue -Sum
        $g = if ($s) { [math]::Round($s.Sum, 1) } else { 0 }
        if ($g -lt 5) { return $g }
        Start-Sleep -Seconds 15
    }
    throw "GPU stayed busy"
}

function Run-Visit {
    param([int]$Layer, [string]$PrevDir, [string[]]$ExtraDirs, [int]$Pass, [string[]]$MsgDirs, [string]$Tag)
    $dir = Join-Path $base $Tag
    New-Item -ItemType Directory -Force $dir | Out-Null
    $argv = @($model, "--token", "1000", "--full", "--gpu-route", "--layer", "$Layer", "--dump", $dir)
    if ($PrevDir) {
        $argv += @("--prev-gpu", (Join-Path $PrevDir "layer_out_gpu.bin"))
        $argv += @("--prev-cpu", (Join-Path $PrevDir "layer_out_cpu.bin"))
    }
    foreach ($e in $ExtraDirs) {
        $argv += @("--extra-gpu", (Join-Path $e "layer_out_gpu.bin"))
        $argv += @("--extra-cpu", (Join-Path $e "layer_out_cpu.bin"))
    }
    if ($Pass -gt 0) {
        $argv += @("--pass", "$Pass")
        foreach ($m in $MsgDirs) {
            $argv += @("--msg-gpu", (Join-Path $m "layer_out_gpu.bin"))
            $argv += @("--msg-cpu", (Join-Path $m "layer_out_cpu.bin"))
        }
    }
    $out = & $exe @argv 2>&1
    $out | Set-Content (Join-Path $base "visit_$Tag.txt")
    $line = $out | Select-String 'layer out \(full\)|RESULT|Error|FAIL|match' | ForEach-Object { $_.Line }
    Write-Output ("{0}: {1}" -f $Tag, ($line -join ' | '))
}

Write-Output ("gpu={0}" -f (Wait-GpuIdle))

# prelude
Run-Visit -Layer 0 -PrevDir $null -ExtraDirs @() -Pass 0 -MsgDirs @() -Tag "l0"
for ($i = 1; $i -le 5; $i++) {
    $prev = Join-Path $base ("l" + ($i - 1))
    Run-Visit -Layer $i -PrevDir $prev -ExtraDirs @() -Pass 0 -MsgDirs @() -Tag ("l$i")
}
$l5 = Join-Path $base "l5"

# core pass 0
for ($i = 6; $i -le 17; $i++) {
    $prev = if ($i -eq 6) { $l5 } else { Join-Path $base ("p0_l" + ($i - 1)) }
    $extras = @($l5)
    if ($i -ge 13) { $extras += (Join-Path $base "p0_l11") }
    Run-Visit -Layer $i -PrevDir $prev -ExtraDirs $extras -Pass 0 -MsgDirs @() -Tag ("p0_l$i")
}

# core pass 1
$msg1 = @((Join-Path $base "p0_l17"), (Join-Path $base "p0_l11"))
for ($i = 6; $i -le 17; $i++) {
    $prev = if ($i -eq 6) { $l5 } else { Join-Path $base ("p1_l" + ($i - 1)) }
    $extras = @($l5)
    if ($i -ge 13) { $extras += (Join-Path $base "p1_l11") }
    Run-Visit -Layer $i -PrevDir $prev -ExtraDirs $extras -Pass 1 -MsgDirs $msg1 -Tag ("p1_l$i")
}

# core pass 2
$msg2 = @((Join-Path $base "p1_l17"), (Join-Path $base "p1_l11"))
for ($i = 6; $i -le 17; $i++) {
    $prev = if ($i -eq 6) { $l5 } else { Join-Path $base ("p2_l" + ($i - 1)) }
    $extras = @($l5)
    if ($i -ge 13) { $extras += (Join-Path $base "p2_l11") }
    Run-Visit -Layer $i -PrevDir $prev -ExtraDirs $extras -Pass 2 -MsgDirs $msg2 -Tag ("p2_l$i")
}

# postlude
$post_extras = @($l5, (Join-Path $base "p2_l11"), (Join-Path $base "p2_l17"))
for ($i = 18; $i -le 23; $i++) {
    $prev = if ($i -eq 18) { Join-Path $base "p2_l17" } else { Join-Path $base ("post_l" + ($i - 1)) }
    Run-Visit -Layer $i -PrevDir $prev -ExtraDirs $post_extras -Pass 0 -MsgDirs @() -Tag ("post_l$i")
}

$sum = 0.0
$count = 0
Get-ChildItem $base -Filter "visit_*.txt" | ForEach-Object {
    $m = Select-String -Path $_.FullName -Pattern 'gpu chain: ([0-9.]+) ms'
    if ($m) { $sum += [double]$m.Matches[0].Groups[1].Value; $count++ }
}
Write-Output ("visits={0} gpu_chain_sum={1:N2} ms" -f $count, $sum)
