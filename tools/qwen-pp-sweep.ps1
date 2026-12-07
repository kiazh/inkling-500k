# Prefill scaling diagnostics. Prefill is the real blocker for 250K-500K:
# measured 178 tok/s @512 falling to 72 tok/s @8K, and a 16K prefill at c=262144
# hung the Vulkan device. Isolate the cause: ubatch, flash-attn, quantized KV, GPU vs CPU.
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$bench = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-bench.exe'
$model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'
$log = Join-Path $root 'results\raw\qwen\pp-sweep.log'
$jsonl = Join-Path $root 'results\raw\qwen\pp-sweep.jsonl'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'
function Stop-Srv { Get-Process llama-server,llama-bench -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 2 }

$base = @('-m', $model, '-p', '2048,8192', '-n', '0', '-r', '1', '-t', '6',
    '-ot', 'per_layer_token_embd=CPU', '-o', 'json')

$configs = @(
    @{ name = 'gpu_ub512_fa_q8';   extra = @('-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-ub', '512', '-b', '2048') },
    @{ name = 'gpu_ub2048_fa_q8';  extra = @('-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-ub', '2048', '-b', '2048') },
    @{ name = 'gpu_ub128_fa_q8';   extra = @('-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-ub', '128', '-b', '2048') },
    @{ name = 'gpu_ub512_fa_f16kv'; extra = @('-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-b', '2048') },
    @{ name = 'cpu_only_ub512';    extra = @('-ngl', '0', '-ot', 'exps=CPU', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-ub', '512', '-b', '2048') },
    @{ name = 'gpu_ub512_faoff';   extra = @('-ngl', '99', '-ot', 'exps=CPU', '-fa', 'off', '-ctk', 'f16', '-ctv', 'f16', '-ub', '512', '-b', '2048') }
)

foreach ($c in $configs) {
    Note "=== $($c.name) ==="
    $raw = & $bench @($base + $c.extra) 2>&1 | Out-String
    $raw | Out-File (Join-Path $root "results\raw\qwen\pp-$($c.name).txt") -Encoding utf8
    $i = $raw.IndexOf('[')
    if ($i -lt 0) { Note '  no json'; ($raw -split "`n" | Select-Object -Last 4) | ForEach-Object { Note "    $_" }; continue }
    try {
        $rows = $raw.Substring($i) | ConvertFrom-Json
        foreach ($r in $rows) {
            $rec = @{ name = $c.name; p = $r.n_prompt; n = $r.n_gen; tps = [math]::Round($r.avg_ts, 1) }
            ($rec | ConvertTo-Json -Compress) | Out-File $jsonl -Append -Encoding utf8
            Note ("  p=$($rec.p) n=$($rec.n)  $($rec.tps) tok/s")
        }
    } catch { Note "  parse fail: $_" }
    Stop-Srv
}
Note 'PP SWEEP DONE'
