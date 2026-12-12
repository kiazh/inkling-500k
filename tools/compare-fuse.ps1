param([string]$Fuse = "$HOME\llama-fuse\build-vulkan\bin\llama-server.exe", [int]$Port = 18099)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$url = "http://127.0.0.1:$Port"
$out = Join-Path $root 'results/raw/qwen'
$run = Join-Path $out ('compare-' + (Get-Date -Format yyyyMMdd-HHmmss))
$plan = & "$PSScriptRoot/qwen-serve.ps1" -ConfigOnly -Frugal -NoAdaptCtx -Port $Port -SlotSavePath $run 6>$null
if ((Get-Process llama-server -ErrorAction SilentlyContinue) -or (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)) { throw 'Busy server or port' }
New-Item -ItemType Directory -Path $run | Out-Null
$prompts = [ordered]@{
    warm = 'Write a Python function that adds two numbers. Code only.'
    limiter = 'Write a Python function `token_bucket_rate_limiter` as a class with `allow(tokens)` and refill logic using time.monotonic, thread-safe with a lock. Code only.'
    dedupe = 'Write a Python function `dedupe_preserve_order(items)` that removes duplicates keeping first occurrence, handling unhashable items too. Code only.'
    duration = "Write a Python function ``parse_duration(s)`` converting strings like '1h30m15s' to total seconds, raising ValueError on malformed input. Code only."
    edit = "Rename total to amount throughout. Return the entire Python file, no explanation.`n" + ((1..16 | ForEach-Object { "def bill_$_(total):`n    return round(total * 1.$_, 2)`n" }) -join "`n")
}
$sha = [Security.Cryptography.SHA256]::Create()
foreach ($mode in 'current','fuse','suffix') {
    $exe = if ($mode -eq 'current') { $plan.Executable } else { $Fuse }
    $argv = [string[]]$plan.Argv.Clone()
    $ot = [array]::IndexOf($argv,'-ot')
    $last = [array]::LastIndexOf($argv,'-ot')
    if ($last -gt $ot) {
        $argv[$ot+1] += ',' + $argv[$last+1]
        $argv = $argv[0..($last-1)] + $argv[($last+2)..($argv.Length-1)]
    }
    if ($mode -eq 'suffix') {
        $argv[([array]::IndexOf($argv,'--spec-type')+1)] = 'ngram-simple,draft-mtp'
        $argv += @('--spec-ngram-simple-size-n','5','--spec-ngram-simple-size-m','12')
    }
    $info = [Diagnostics.ProcessStartInfo]::new($exe)
    $info.UseShellExecute = $false
    foreach ($arg in $argv) { $info.ArgumentList.Add($arg) }
    foreach ($entry in $plan.Environment.GetEnumerator()) { $info.Environment[$entry.Key] = $entry.Value }
    $hash = (Get-FileHash $exe).Hash
    $proc = [Diagnostics.Process]::Start($info)
    try {
        $deadline = (Get-Date).AddMinutes(3)
        do {
            if ($proc.HasExited -or (Get-Date) -gt $deadline) { throw "$mode failed to start" }
            Start-Sleep -Milliseconds 500
            try { $health = (Invoke-RestMethod "$url/health" -TimeoutSec 2).status } catch { $health = '' }
        } until ($health -eq 'ok')
        $ctx = (Invoke-RestMethod "$url/props").default_generation_settings.n_ctx
        if ($ctx -ne 250112) { throw "unexpected context $ctx" }
        Start-Sleep -Seconds 10
        foreach ($task in $prompts.Keys) {
            $body = @{messages=@(@{role='user';content=$prompts[$task]});temperature=0.2;seed=42;n_predict=400;chat_template_kwargs=@{enable_thinking=$false;reasoning_effort='off'}} | ConvertTo-Json -Depth 5
            $r = Invoke-RestMethod "$url/v1/chat/completions" -Method Post -ContentType application/json -Body $body -TimeoutSec 180
            $text = $r.choices[0].message.content
            if (!$text) { throw 'empty completion' }
            $digest = [Convert]::ToHexString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($text)))
            $row = @{mode=$mode;task=$task;binary=$hash;ctx=$ctx;answer=$digest;timings=$r.timings;parsec=[bool](Get-Process 'parsec*' -ErrorAction SilentlyContinue)}
            $row | ConvertTo-Json -Depth 6 -Compress | Add-Content "$run.jsonl"
            Write-Host "$mode $task $($r.timings.predicted_per_second) tok/s"
        }
    } finally {
        if (!$proc.HasExited) { $proc.Kill(); $proc.WaitForExit() }
    }
}
