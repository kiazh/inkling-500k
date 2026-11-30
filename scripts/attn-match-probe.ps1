param([string]$Tag,[int]$Ctx,[int]$Ub,[switch]$Dump)
$env:GGML_VK_ALLOW_GRAPHICS_QUEUE='1'
if ($Dump) { $env:INKLING_ATTN_DUMP="$PWD\results\raw\$Tag\dump"; $env:INKLING_ATTN_DUMP_LAYER='5'; $env:INKLING_ATTN_DUMP_MIN_KV='2'; $env:INKLING_ATTN_DUMP_QFULL='1'; $env:INKLING_ATTN_DUMP_END_POS_FILE="$PWD\results\raw\$Tag\end_pos.txt" }
New-Item -ItemType Directory -Force -Path "results\raw\$Tag\dump" | Out-Null
$sargs=@('-m','models\Inkling-2-Mini-UD-IQ2_XXS.gguf','-c',"$Ctx",'-ngl','99','-fa','on','-ctk','q4_0','-ctv','q4_0','-b','2048','-ub',"$Ub",'--no-context-shift','--jinja','-np','1','--n-cpu-moe','10','-t','8','-tb','8','--host','127.0.0.1','--port','8099')
$p = Start-Process build\llama-b12810\build-vulkan\bin\llama-server.exe -ArgumentList $sargs -NoNewWindow -PassThru -RedirectStandardOutput "results\raw\$Tag\out.log" -RedirectStandardError "results\raw\$Tag\err.log"
for($i=0;$i -lt 160;$i++){ Start-Sleep -Milliseconds 500; try{$h=Invoke-RestMethod "http://127.0.0.1:8099/health" -TimeoutSec 2; if($h.status -eq 'ok'){break}}catch{} }
$prompt = [string](Get-Content fixtures\attn-match-4k.txt -Raw)
$tpl = Invoke-RestMethod "http://127.0.0.1:8099/apply-template" -Method Post -ContentType 'application/json' -Body (@{messages=@(@{role='user';content=$prompt})}|ConvertTo-Json -Depth 5 -Compress) -TimeoutSec 600
$q = Invoke-RestMethod "http://127.0.0.1:8099/tokenize" -Method Post -ContentType 'application/json' -Body (@{content=[string]$tpl.prompt;add_special=$false;parse_special=$true}|ConvertTo-Json -Compress) -TimeoutSec 600
if ($Dump) { ($q.tokens.Count-1) | Set-Content "results\raw\$Tag\end_pos.txt" }
$body = @{prompt=[string]$tpl.prompt;n_predict=1;temperature=0.0;top_k=0;top_p=1.0;seed=42;stream=$false;cache_prompt=$false;ignore_eos=$true;timings_per_token=$true} | ConvertTo-Json -Depth 5 -Compress
$r = Invoke-RestMethod "http://127.0.0.1:8099/completion" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 900
$t=$r.timings
"tokens=$($q.tokens.Count) pp=$([math]::Round($t.prompt_per_second,1))/s prompt_ms=$([math]::Round($t.prompt_ms,0))"
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
