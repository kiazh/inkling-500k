# Sweep the cheap levers on the existing IQ2_S model: threads, and how many
# expert layers ride on the GPU. Establishes the real baseline before requantizing.
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$bin = Join-Path $root 'build\llama-qwen4\build-vulkan\bin'
$bench = Join-Path $bin 'llama-bench.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$out = Join-Path $root 'results\raw\qwen\sweep.jsonl'
$log = Join-Path $root 'results\raw\qwen\sweep.log'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'
# llama-bench has no --fit off; its --fit-target defaults to off, so no silent ctx shrink.
$common = @('-m', $model, '-p', '0', '-n', '64', '-r', '3', '-ngl', '99',
    '-ot', 'per_layer_token_embd=CPU', '-fa', 'on',
    '-ctk', 'q8_0', '-ctv', 'q8_0', '-o', 'json')

$configs = @(
    @{ name = 'iq2s_t6_allcpu';  t = '6';  extra = @('-ot', 'exps=CPU') },
    @{ name = 'iq2s_t8_allcpu';  t = '8';  extra = @('-ot', 'exps=CPU') },
    @{ name = 'iq2s_t12_allcpu'; t = '12'; extra = @('-ot', 'exps=CPU') },
    @{ name = 'iq2s_t12_5gpu';   t = '12'; extra = @('-ncmoe', '36') },
    @{ name = 'iq2s_t12_10gpu';  t = '12'; extra = @('-ncmoe', '31') }
)

foreach ($c in $configs) {
    Note "=== $($c.name) ==="
    $a = $common + @('-t', $c.t) + $c.extra
    $raw = & $bench @a 2>&1 | Out-String
    $raw | Out-File (Join-Path $root "results\raw\qwen\bench-$($c.name).txt") -Encoding utf8
    try {
        $j = ($raw | ConvertFrom-Json)
        foreach ($row in $j) {
            $rec = @{ name = $c.name; t = $c.t; ngl = 99; n = $row.n_gen
                tg_tps = [math]::Round($row.avg_ts, 2); tg_std = [math]::Round($row.stddev_ts, 2)
                model = $row.model_filename; backends = ($row.backend_name -join '+') }
            ($rec | ConvertTo-Json -Compress) | Out-File $out -Append -Encoding utf8
            Note ("  tg=$($rec.tg_tps) +/- $($rec.tg_std) tok/s  backends=$($rec.backends)  n=$($rec.n)")
        }
    } catch {
        Note "  parse failed, raw tail:"
        ($raw -split "`n" | Select-Object -Last 6) | ForEach-Object { Note "    $_" }
    }
    Start-Sleep -Seconds 2
}
Note 'SWEEP DONE'
