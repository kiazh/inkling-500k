param(
    [ValidateSet('start','save','restore','status')][string]$Action='start',
    [string]$Session='',
    [int]$Port=8099,
    [switch]$FastDraft,
    [switch]$ConservativePrefill,
    [switch]$WidePrefill,
    [switch]$SkipWarmStart,
    [switch]$ConfigOnly
)
$ErrorActionPreference='Stop'
if($Session -and ($Session -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$')){
    throw 'Use a session name made of 1–64 letters, digits, hyphens, or underscores.'
}
if($Action -in 'save','restore' -and !$Session){throw 'Provide -Session for save or restore.'}
if($ConfigOnly -and $Action -ne 'start'){throw 'ConfigOnly is valid only with start.'}
$homeRepo=Join-Path $HOME 'inkling-500k'
$slotDir=Join-Path $homeRepo 'results\raw\qwen\slots'
$exe=Join-Path $homeRepo 'build\llama-qwen4\build-vulkan\bin\llama-server.exe'
$keyPath=Join-Path $env:TEMP 'opencode\api-key.txt'
$key=if(Test-Path -LiteralPath $keyPath -PathType Leaf){[IO.File]::ReadAllText($keyPath).Trim()}else{''}
$server="http://127.0.0.1:$Port"
$ctxTool=Join-Path $PSScriptRoot 'qwen-ctx.ps1'
if($Action -eq 'status'){& $ctxTool -Action list -Server $server -ApiKey $key; return}
if($Action -in 'save','restore'){
    & $ctxTool -Action $Action -Name "$Session.bin" -Server $server -ApiKey $key
    return
}
if($Session -and -not (Test-Path -LiteralPath (Join-Path $slotDir "$Session.bin") -PathType Leaf)){
    throw 'No saved session with that name. No server started.'
}
$depth=if($FastDraft){3}else{6}
$draftUb=if($FastDraft){16}else{64}
if($WidePrefill -and ($FastDraft -or $ConservativePrefill)){throw 'Choose one performance preset.'}
$ub=if($WidePrefill){768}elseif($FastDraft -or $ConservativePrefill){256}else{512}
$cache=if($ub -eq 768){2048}elseif($ub -eq 512){2240}else{2432}
$batch=if($ub -eq 768){1536}else{1024}
$lp=@{Frugal=$true;Ctx=250000;Ub=$ub;Batch=$batch;MoeCacheMib=$cache;SpecType='draft-mtp';SpecDraftMax=$depth;SpecDraftUb=$draftUb;CtK='q4_0';CtV='q4_0';ServerExe=$exe;NoAdaptCtx=$true;SlotSavePath=$slotDir;Port=$Port;Bind='127.0.0.1';ApiKey=$key;ConfigOnly=$ConfigOnly}
& (Join-Path $PSScriptRoot 'qwen-serve.ps1') @lp
if(!$ConfigOnly -and !$Session -and !$SkipWarmStart){
    $h=@{}
    if($key){$h.Authorization="Bearer $key"}
    try {
        $slots=Invoke-RestMethod "$server/slots" -Headers $h -TimeoutSec 5
        if($slots.Count -eq 1 -and !$slots[0].is_processing -and !$slots[0].n_prompt_tokens){
            $body=@{messages=@(@{role='user';content='Say hello briefly.'});max_tokens=16;temperature=0;cache_prompt=$false} | ConvertTo-Json -Depth 5 -Compress
            $sw=[Diagnostics.Stopwatch]::StartNew()
            $null=Invoke-RestMethod "$server/v1/chat/completions" -Method Post -Headers $h -Body $body -ContentType 'application/json' -TimeoutSec 30
            Write-Host ("short runway warmup: {0:F2} s" -f $sw.Elapsed.TotalSeconds)
        }
    } catch {
        Write-Warning 'The one-time warmup did not complete. The launcher left the ready server running.'
    }
}
if($Session -and -not $ConfigOnly){
    & $ctxTool -Action restore -Name "$Session.bin" -Server $server -ApiKey $key
}
