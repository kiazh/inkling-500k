# Benchmark Qwen4-35B-A3B on the Vulkan llama.cpp build, once the weights are complete.
# Writes results/raw/qwen/bench.jsonl. One server, one job, killed at the end.
$ErrorActionPreference = 'Continue'
$root = "C:\Users\kiash\inkling-500k"
$exe = Join-Path $root "build\llama-b12810\build-vulkan\bin\llama-server.exe"
$dir = Join-Path $root "models\qwen4"
$model = Join-Path $dir "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
$out = Join-Path $root "results\raw\qwen"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log = Join-Path $out "server.log"
$jsonl = Join-Path $out "bench.jsonl"
$port = 8099

function Note($s) { "$(Get-Date -Format o) $s" | Out-File (Join-Path $out "bench.log") -Append -Encoding utf8 }

if (-not (Test-Path $model)) { Note "model missing"; exit 1 }
Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

$args = @('-m', $model, '-ngl', '99', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0',
          '-c', '262144', '--host', '127.0.0.1', '--port', "$port", '-np', '1', '--no-warmup')
Note "starting: $exe $($args -join ' ')"
$p = Start-Process -FilePath $exe -ArgumentList $args -RedirectStandardOutput $log -RedirectStandardError "$log.err" -WindowStyle Hidden -PassThru

$ok = $false
for ($i = 0; $i -lt 240; $i++) {
  Start-Sleep -Seconds 5
  if ($p.HasExited) { Note "server exited code $($p.ExitCode)"; break }
  try { $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -TimeoutSec 2 -UseBasicParsing; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {}
}
Note "health=$ok after $($i*5)s"
if (-not $ok) { try { Stop-Process -Id $p.Id -Force } catch {}; exit 1 }

# A short paragraph, repeated to the requested token length (~4 chars/token).
$para = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. How vexingly quick daft zebras jump. Sphinx of black quartz, judge my vow. "
$targets = @(16384, 131072, 262144)
foreach ($ctx in $targets) {
  $reps = [Math]::Max(1, [int]($ctx * 4 / $para.Length))
  $prompt = ($para * $reps) + "`nSummarize the text above in one sentence."
  $body = @{ prompt = $prompt; n_predict = 64; temperature = 0; top_k = 1; cache_prompt = $false; n_probs = 0 } | ConvertTo-Json -Compress
  $sw = [Diagnostics.Stopwatch]::StartNew()
  try {
    $r = Invoke-RestMethod -Uri "http://127.0.0.1:$port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 3600
    $sw.Stop()
    $row = [pscustomobject]@{
      ctx = $ctx; ok = $true; wall_s = [math]::Round($sw.Elapsed.TotalSeconds,2)
      prompt_tokens = $r.timings.prompt_n; prompt_tok_s = [math]::Round($r.timings.prompt_per_second,2)
      gen_tokens = $r.timings.predicted_n; gen_tok_s = [math]::Round($r.timings.predicted_per_second,2)
      answer = ($r.content -replace '\s+',' ').Substring(0, [Math]::Min(120, ($r.content -replace '\s+',' ').Length))
    }
  } catch {
    $sw.Stop()
    $row = [pscustomobject]@{ ctx = $ctx; ok = $false; wall_s = [math]::Round($sw.Elapsed.TotalSeconds,2); error = $_.Exception.Message }
  }
  $row | ConvertTo-Json -Compress | Out-File $jsonl -Append -Encoding utf8
  Note ("ctx={0} ok={1} prompt={2} tok/s={3} gen={4} tok/s={5}" -f $row.ctx, $row.ok, $row.prompt_tokens, $row.prompt_tok_s, $row.gen_tokens, $row.gen_tok_s)
}
try { Stop-Process -Id $p.Id -Force } catch {}
Note "done"
