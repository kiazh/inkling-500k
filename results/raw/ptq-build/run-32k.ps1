param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [Parameter(Mandatory = $true)][string]$Model
)
$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\kiash\inkling-500k'
$exe = '.\build\b12810-cpu-quant\llama-perplexity.exe'
$file = 'fixtures\prompt-128k.txt'   # >65536 tokens so -c 32768 is legal
$log = 'results\raw\ptq-build\ppl.tsv'
$t0 = Get-Date
$out = & $exe -m $Model -f $file -c 32768 --chunks 1 -t 2 2>&1
$dt = [math]::Round(((Get-Date) - $t0).TotalSeconds)
$out | Out-File "results\raw\ptq-build\ppl-32k-$Tag.log" -Encoding utf8
$line = $out | Select-String -Pattern 'Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)' | Select-Object -Last 1
if ($line) {
    $ppl = $line.Matches[0].Groups[1].Value
    $se = $line.Matches[0].Groups[2].Value
    "32768`t$Tag`t$ppl`t$se`t$dt`t$exe -m $Model -f $file -c 32768 --chunks 1 -t 2" |
        Add-Content $log -Encoding utf8
} else {
    "32768`t$Tag`tFAIL`t`t$dt`t$exe -m $Model -f $file -c 32768 --chunks 1 -t 2" |
        Add-Content $log -Encoding utf8
}
"DONE 32k $Tag" | Add-Content $log -Encoding utf8
