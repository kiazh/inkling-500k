# Model-free n-gram speculative decoding on Qwen4 at long context.
# Two workloads:
#   open   - ordinary open-ended generation (honest number for free-form chat)
#   repeat - asks the model to reproduce a passage that is in the prompt
#            (ngram lookup's best case; the upper bound, not the average)
param(
    [string]$SpecType = 'ngram-simple',
    [int]$Ctx = 262144,
    [int]$N = 96,
    [string]$Tag = '',
    [string]$Model = '',
    [string]$Ngl = '99',
    [string]$Ub = '512',
    [string]$Batch = '2048',
    [string]$CtK = 'q8_0',
    [string]$CtV = 'q8_0',
    [switch]$ExpertsOnCpu,
    [switch]$NoPerLayerTableOnGpu,
    [string]$SpecArgs = '',
    [string]$ServerArgs = ''
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
if ($Model -eq '') { $Model = Join-Path $root 'models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf' }
if ($Tag -eq '') { $Tag = $SpecType }
$log = Join-Path $root "results\raw\qwen\spec-$Tag.log"
$jsonl = Join-Path $root 'results\raw\qwen\spec.jsonl'
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }
function Stop-Srv { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 3 }

$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'
Stop-Srv
$a = @('-m', $Model, '-ngl', $Ngl,
    '--fit', 'off', '-fa', 'on', '-ctk', $CtK, '-ctv', $CtV, '-np', '1', '-t', '6',
    '-ub', $Ub, '-b', $Batch, '--no-warmup', '--host', '127.0.0.1', '--port', '8099', '-c', "$Ctx")
if ($ExpertsOnCpu) { $a += @('-ot', 'exps=CPU') }
if (-not $NoPerLayerTableOnGpu) { $a += @('-ot', 'per_layer_token_embd=CPU') }
if ($SpecType -ne 'none') { $a += @('--spec-type', $SpecType) }
if ($SpecArgs -ne '') { $a += ($SpecArgs -split '\s+' | Where-Object { $_ -ne '' }) }
if ($ServerArgs -ne '') { $a += ($ServerArgs -split '\s+' | Where-Object { $_ -ne '' }) }
Note ("spec-type=" + $SpecType + " ctx=" + $Ctx)
$p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "results\raw\qwen\spec-server-$Tag.log") `
    -RedirectStandardError (Join-Path $root "results\raw\qwen\spec-server-$Tag.log.err")
$ok = $false
for ($i = 0; $i -lt 120; $i++) { Start-Sleep -Seconds 2; if ($p.HasExited) { break }; try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {} }
if (-not $ok) {
    Note 'LOAD FAILED'
    Get-Content (Join-Path $root "results\raw\qwen\spec-server-$Tag.log") -Tail 15 | ForEach-Object { Note "  | $_" }
    Get-Content (Join-Path $root "results\raw\qwen\spec-server-$Tag.log.err") -Tail 10 | ForEach-Object { Note "  e| $_" }
    Stop-Srv; exit 2
}
Note 'ready'

function Run($name, $prompt, $n) {
    $body = @{ prompt = $prompt; n_predict = $n; temperature = 0; cache_prompt = $false } | ConvertTo-Json
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $r = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -TimeoutSec 3600 -ContentType 'application/json' -Body $body
        $sw.Stop()
        $t = $r.timings
        $rec = @{ spec = $SpecType; task = $name; ctx = $Ctx; ok = $true
            model = (Split-Path $Model -Leaf); ctk = $CtK; ctv = $CtV; ub = $Ub
            prompt_n = $t.prompt_n; prefill_tps = [math]::Round($t.prompt_per_second, 2)
            pred_n = $t.predicted_n; pred_tps = [math]::Round($t.predicted_per_second, 2)
            pred_ms = [math]::Round($t.predicted_ms, 1); wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 1) }
        foreach ($k in $t.PSObject.Properties.Name) {
            if ($k -like '*draft*' -or $k -like '*accept*') { $rec[$k] = $t.$k }
        }
        ($rec | ConvertTo-Json -Compress) | Out-File $jsonl -Append -Encoding utf8
        $extra = ''
        foreach ($k in $rec.Keys) { if ($k -like '*draft*' -or $k -like '*accept*') { $extra += " $k=$($rec[$k])" } }
        Note ("$name  decode=$($rec.pred_tps) tok/s  n=$($rec.pred_n)  prefill=$($rec.prefill_tps) tok/s$extra")
        Note ("  text: " + ((($r.content -replace "[\r\n]+", ' ')) | ForEach-Object { $_.Substring(0, [math]::Min(110, $_.Length)) }))
    } catch { Note "$name FAILED: $($_.Exception.Message)" }
}

$passage = 'The Kestrel-9 telemetry bus samples the gyroscope at four hundred hertz, packs each sample into a sixteen bit frame, and forwards the frames to the flight computer over a shared serial link that also carries the barometer and magnetometer channels. When the link saturates the flight computer drops the oldest barometer frames first, because altitude changes slowly and the gyroscope drives the attitude controller that keeps the vehicle upright in gusting wind.'

Run 'open' 'Explain how a Kalman filter blends a gyroscope and an accelerometer, and why the gyroscope bias has to be estimated as part of the state.' $N

$repPrompt = $passage + "`n`nRepeat the passage above word for word:`n"
Run 'repeat' $repPrompt $N

Note 'DONE'
Stop-Srv
