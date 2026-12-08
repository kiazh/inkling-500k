# Chunked prefill: build a long KV cache in small requests instead of one big dispatch.
#
# Motivation: a single 32,768-token fill wedged the Vulkan device twice (5.7 min and
# ~17 min in), with no Windows TDR/WER event, and setting TdrDelay=60 did NOT fix it.
# That points at sustained-load instability (this box has a history of hard resets under
# load with no bugcheck) rather than a timeout. So: feed the document in chunks with
# cache_prompt=true, letting each request process only the new tokens and reuse the KV,
# then measure decode at the resulting depth.
#
# This is the same idea as the Inkling prefill chain: process once, in pieces, keep the state.
param(
    [int]$ChunkTokens = 4096,
    [int]$Chunks = 8,
    [int]$Ctx = 262144,
    [int]$TimeoutSec = 600,
    [string]$Tag = 'chunked',
    [string]$Model = 'C:\Users\kiash\inkling-500k\models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf'
)
$ErrorActionPreference = 'Continue'
$root = 'C:\Users\kiash\inkling-500k'
$srv = Join-Path $root 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$log = Join-Path $root "results\raw\qwen\$Tag.log"
function Note($s) { $l = "$(Get-Date -Format o) $s"; $l | Tee-Object -FilePath $log -Append }

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 3
$env:GGML_VK_DISABLE_HOST_VISIBLE_VMEM = '1'

$a = @('-m', $Model, '-ngl', '99', '-ot', 'per_layer_token_embd=CPU', '--fit', 'off',
    '-fa', 'on', '-ctk', 'q4_0', '-ctv', 'q4_0', '-np', '1', '-t', '6',
    '-ub', '256', '-b', '1024', '--no-warmup', '--host', '127.0.0.1', '--port', '8099',
    '-c', "$Ctx")
# llama-server refuses --slot-save-path unless the directory already exists.
$slotDir = Join-Path $root 'results\raw\qwen\slots'
New-Item -ItemType Directory -Force -Path $slotDir | Out-Null
$a += @('--slot-save-path', $slotDir)
$p = Start-Process -FilePath $srv -ArgumentList $a -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root "results\raw\qwen\$Tag-server.log") `
    -RedirectStandardError (Join-Path $root "results\raw\qwen\$Tag-server.log.err")
$ok = $false
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 2
    if ($p.HasExited) { break }
    try { $h = Invoke-RestMethod 'http://127.0.0.1:8099/health' -TimeoutSec 3; if ($h.status -eq 'ok') { $ok = $true; break } } catch {}
}
if (-not $ok) { Note 'LOAD FAILED'; exit 1 }
Note "loaded, ctx=$Ctx chunk=$ChunkTokens x $Chunks"

# ~3.82 chars/token of War and Peace, so chunk boundaries are distinct text
$text = Get-Content (Join-Path $root 'fixtures\prompt-500k.txt') -Raw
$unit = 'The quick brown fox jumps over the lazy dog and keeps running through the meadow. '
$words = [math]::Ceiling($ChunkTokens / 17)

$built = ''
$totalTokens = 0
for ($c = 1; $c -le $Chunks; $c++) {
    $built += ($unit * $words)
    # n_predict 0 = evaluate the prompt into the cache and stop. Required here: this model
    # is recurrent (n_rs_seq == 0), so a generated token cannot be rolled back, and any
    # generation would turn the next chunk into a full reprocess.
    $body = @{ prompt = $built; n_predict = 0; temperature = 0; cache_prompt = $true; id_slot = 0 } | ConvertTo-Json
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $r = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post `
            -ContentType 'application/json' -Body $body -TimeoutSec $TimeoutSec
        $sw.Stop()
        $pn = $r.timings.prompt_n
        $cn = $r.timings.cache_n
        $totalTokens += ($pn + $cn)
        Note ("chunk {0}/{1}: prompt_n={2} cache_n={3} {4:N0}s {5:N1} tok/s  cumulative={6}" -f `
            $c, $Chunks, $pn, $cn, $sw.Elapsed.TotalSeconds, $r.timings.prompt_per_second, $totalTokens)
    } catch {
        $sw.Stop()
        Note ("chunk {0}/{1}: FAILED after {2:N0}s - {3}" -f $c, $Chunks, $sw.Elapsed.TotalSeconds, $_.Exception.Message)
        if ($p.HasExited) {
            Note 'server exited - device lost?'
            Get-Content (Join-Path $root "results\raw\qwen\$Tag-server.log.err") -Tail 5 | ForEach-Object { Note "  | $_" }
            exit 3
        }
        exit 2
    }
}

Note ("built {0} tokens across {1} chunks" -f $totalTokens, $Chunks)
$q = @{ prompt = $built + "`n`nQuestion: What animal is mentioned most in the text above?`nAnswer:"; n_predict = 48; temperature = 0; cache_prompt = $true } | ConvertTo-Json
try {
    $res = Invoke-RestMethod 'http://127.0.0.1:8099/completion' -Method Post -ContentType 'application/json' -Body $q -TimeoutSec 900
    Note ("DECODE at depth {0}: {1:N2} tok/s  prefill {2:N2} tok/s" -f $totalTokens, $res.timings.predicted_per_second, $res.timings.prompt_per_second)
    Note ("answer: " + (($res.content -replace "[\r\n]+", ' ').Substring(0, [math]::Min(120, ($res.content -replace "[\r\n]+", ' ').Length))))
} catch { Note ("decode failed: " + $_.Exception.Message) }

Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Note 'DONE'
