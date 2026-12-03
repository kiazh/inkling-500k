$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\kiash\inkling-500k'
$exe = '.\build\b12810-cpu-quant\llama-perplexity.exe'
# prompt-4k.txt is only 3828 tokens; llama-perplexity needs >= 2*ctx. The project's PPL
# harness uses prompt-32k.txt at -c 4096, so reuse that text for a like-for-like run.
$file = 'fixtures\prompt-32k.txt'
$log = 'results\raw\ptq-build\ppl.tsv'
"ctx`tmodel`tppl`tstderr`twall_s`tcmd" | Set-Content $log -Encoding utf8
$models = @(
  @{ n = 'base'; p = 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf' },
  @{ n = 'B';    p = 'models\inkling-ptqB.gguf' },
  @{ n = 'C';    p = 'models\inkling-ptqC.gguf' },
  @{ n = 'F16';  p = 'models\inkling-ptqF16.gguf' }
)
foreach ($m in $models) {
    $t0 = Get-Date
    $out = & $exe -m $m.p -f $file -c 4096 --chunks 1 -t 2 2>&1
    $dt = [math]::Round(((Get-Date) - $t0).TotalSeconds)
    $out | Out-File "results\raw\ptq-build\ppl-4k-$($m.n).log" -Encoding utf8
    $line = $out | Select-String -Pattern 'Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)' | Select-Object -Last 1
    if ($line) {
        $ppl = $line.Matches[0].Groups[1].Value
        $se = $line.Matches[0].Groups[2].Value
        "4096`t$($m.n)`t$ppl`t$se`t$dt`t$exe -m $($m.p) -f $file -c 4096 --chunks 1 -t 2" |
            Add-Content $log -Encoding utf8
    } else {
        "4096`t$($m.n)`tFAIL`t`t$dt`t$exe -m $($m.p) -f $file -c 4096 --chunks 1 -t 2" |
            Add-Content $log -Encoding utf8
    }
}
"DONE 4k" | Add-Content $log -Encoding utf8
