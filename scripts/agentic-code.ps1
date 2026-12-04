# agentic-code.ps1 - persistent 3-turn code-agent harness for serve-500k.
#
# The old serving pattern starts one serve-500k process per question: every
# turn pays the checkpoint read (2.5 GB at 500K, 1.2 s at 128K, 0.6 s at 16K)
# plus engine setup, then re-prefills the turn. This harness starts ONE process
# in --session mode, sends read/edit/test turns over stdin, and keeps the
# document KV resident across all of them. It measures:
#
#   - cold start: process launch -> first answer token (includes checkpoint)
#   - warm per-turn: engine turn_ms and harness wall, TTFT, decode tok/s
#   - cold baseline: the same accumulated turn run in a fresh process
#     (--ids-as-is, full prefix prefill) for each turn
#   - QA: warm answer tokens == cold from-scratch prefill answer tokens
#
# Usage:
#   powershell -File scripts/agentic-code.ps1 -All
#   powershell -File scripts/agentic-code.ps1 -Ctx 16384 -CkptTag q16d3
#
# Labels: [M] latency and token equality are measured; the scripted edit/test
# are real tool executions, but the edit itself is fixed (the model reviews it,
# it does not author arbitrary code).

param(
    [int]$Ctx = 16384,
    [string]$CkptTag = 'q16d3',
    [int]$Decode = 48,
    [int]$ThinkBudget = 16,
    [int]$SessionMax = 1024,
    [string]$OutRoot = 'results\raw\agentic-code',
    [string]$Exe = '',
    [switch]$All,
    [switch]$SkipCold,
    [switch]$SkipQa
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
if (-not $Exe) { $Exe = Join-Path $Root 'rust-engine\target\release\serve-500k.exe' }
$Model = Join-Path $Root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$CkptDir = Join-Path $Root 'results\raw\prefill-chain'
$Plan = Join-Path $Root 'fixtures\serve-500k-expert-plan.txt'
$Wd = Join-Path $Root 'rust-engine'
if (-not (Test-Path $Exe)) { throw "missing $Exe" }
if (-not (Test-Path $Plan)) { throw "missing $Plan" }

function Log($msg) {
    $line = "$(Get-Date -Format o) $msg"
    Write-Host $line
}

# ---------------------------------------------------------------- task files
function Initialize-Task([string]$dir) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Copy-Item (Join-Path $Root 'fixtures\agentic-code\calc.py') (Join-Path $dir 'calc.py') -Force
    Copy-Item (Join-Path $Root 'fixtures\agentic-code\test_calc.py') (Join-Path $dir 'test_calc.py') -Force
    return (Get-Content (Join-Path $dir 'calc.py') -Raw)
}

function Invoke-Edit([string]$dir) {
    $path = Join-Path $dir 'calc.py'
    $old = Get-Content $path -Raw
    $new = $old.Replace('return a - b', 'return a + b')
    if ($new -eq $old) { throw 'scripted edit did not change calc.py' }
    Set-Content -Path $path -Value $new -Encoding utf8 -NoNewline
    return @{
        diff = "-    return a - b`n+    return a + b"
        file = $new
    }
}

function Invoke-Test([string]$dir) {
    Push-Location $dir
    try {
        $out = & python test_calc.py 2>&1
        return @{ text = ($out -join "`n"); code = $LASTEXITCODE }
    } finally { Pop-Location }
}

# ------------------------------------------------------------ process plumbing
# A C# helper owns the stderr drain: PowerShell event handlers run without a
# runspace on the stderr thread and throw, so the drain must live in C#.
if (-not ('InklingSessionProc' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Text;

public sealed class InklingSessionProc : IDisposable {
    public Process P;
    public ConcurrentQueue<string> Err = new ConcurrentQueue<string>();

    public InklingSessionProc(string exe, string cwd, string[] args) {
        var psi = new ProcessStartInfo(exe);
        foreach (var a in args) psi.ArgumentList.Add(a);
        psi.WorkingDirectory = cwd;
        psi.UseShellExecute = false;
        psi.RedirectStandardInput = true;
        psi.RedirectStandardOutput = true;
        psi.RedirectStandardError = true;
        psi.StandardOutputEncoding = new UTF8Encoding(false);
        psi.StandardErrorEncoding = new UTF8Encoding(false);
        P = Process.Start(psi);
        P.ErrorDataReceived += (s, e) => { if (e.Data != null) Err.Enqueue(e.Data); };
        P.BeginErrorReadLine();
    }

    public Stream In { get { return P.StandardInput.BaseStream; } }
    public string ReadLine() { return P.StandardOutput.ReadLine(); }
    public bool WaitExit(int ms) { return P.WaitForExit(ms); }
    public string[] DrainErr() {
        var list = new System.Collections.Generic.List<string>();
        string item;
        while (Err.TryDequeue(out item)) list.Add(item);
        return list.ToArray();
    }
    public void Dispose() { try { P.Dispose(); } catch {} }
}
'@
}

function Start-Engine([string]$runDir, [string]$tag, [int]$ctx) {
    $argv = @(
        $Model,
        '--ckpt-dir', $CkptDir,
        '--ckpt-tag', $tag,
        '--ctx', "$ctx",
        '--plan', $Plan,
        '--session',
        '--session-max', "$SessionMax",
        '--temp', '0',
        '--think-budget', "$ThinkBudget",
        '--decode', "$Decode",
        '--skip-fast-check',
        '--out', (Join-Path $runDir 'session-transcript.md'),
        '--jsonl', (Join-Path $runDir 'session.jsonl')
    )
    $e = [InklingSessionProc]::new($Exe, $Wd, [string[]]$argv)
    return [pscustomobject]@{ Eng = $e; Proc = $e.P; Start = [Diagnostics.Stopwatch]::StartNew() }
}

function Send-Turn($eng, [string]$id, [string]$prompt, [int]$decode) {
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($prompt)
    $hdr = [System.Text.Encoding]::ASCII.GetBytes("TURN $id $decode $($bytes.Length)`n")
    $s = $eng.Proc.StandardInput.BaseStream
    $s.Write($hdr, 0, $hdr.Length)
    $s.Write($bytes, 0, $bytes.Length)
    $s.WriteByte(10)
    $s.Flush()
    $wall = [Diagnostics.Stopwatch]::StartNew()
    $promptIds = $null; $append = $null; $answer = $null; $meta = $null
    $text = [System.Collections.Generic.List[string]]::new()
    $inText = $false
    while ($true) {
        $line = $eng.Proc.StandardOutput.ReadLine()
        if ($null -eq $line) { throw "engine stdout closed during $id" }
        if ($line.StartsWith("PROMPT $id ")) { $promptIds = $line.Substring(("PROMPT $id ").Length); continue }
        if ($line.StartsWith("APPEND $id ")) { $append = $line.Substring(("APPEND $id ").Length); continue }
        if ($line.StartsWith("ANSWER $id ")) { $answer = $line.Substring(("ANSWER $id ").Length); continue }
        if ($line.StartsWith("METRICS $id ")) { $meta = $line.Substring(("METRICS $id ").Length); break }
        if ($line -eq "BEGIN $id") { $inText = $true; continue }
        if ($line -eq "END $id") { $inText = $false; continue }
        if ($inText) { $text.Add($line) }
    }
    $wall.Stop()
    $kv = @{}
    foreach ($pair in ($meta -split ' ')) {
        $i = $pair.IndexOf('=')
        if ($i -gt 0) { $kv[$pair.Substring(0, $i)] = $pair.Substring($i + 1) }
    }
    return [pscustomobject]@{
        id = $id
        text = ($text -join "`n")
        prompt_ids = if ($promptIds) { $promptIds -split ',' | ForEach-Object { [int]$_ } } else { @() }
        append_ids = if ($append) { $append -split ',' | Where-Object { $_ } | ForEach-Object { [int]$_ } } else { @() }
        turn_ms = [double]$kv['turn_ms']
        ttft_ms = [double]$kv['ttft_ms']
        decode_s = [double]$kv['decode_s']
        tok_s = [double]$kv['tok_s']
        ntok = [int]$kv['ntok']
        prompt_tok = [int]$kv['prompt_tok']
        pos = [int]$kv['pos']
        wall_ms = $wall.Elapsed.TotalMilliseconds
        answer_ids = if ($answer) { $answer -split ',' | Where-Object { $_ } | ForEach-Object { [int]$_ } } else { @() }
    }
}

function Stop-Engine($eng, [string]$errPath) {
    try {
        $s = $eng.Proc.StandardInput.BaseStream
        $q = [System.Text.Encoding]::ASCII.GetBytes("QUIT`n")
        $s.Write($q, 0, $q.Length); $s.Flush()
    } catch {}
    if (-not $eng.Eng.WaitExit(120000)) { $eng.Proc.Kill(); Log 'engine kill after 120 s' }
    $eng.Proc.WaitForExit()
    $lines = $eng.Eng.DrainErr()
    $lines | Set-Content -Path $errPath -Encoding utf8
    return $lines
}

# ------------------------------------------------------------- cold reference
function Invoke-Cold([string]$runDir, [string]$tag, [int]$ctx, [string]$name, [int[]]$ids, [int]$decode) {
    $qfile = Join-Path $runDir "cold-$name.tsv"
    "$name`t$name`t$($ids -join ',')" | Set-Content -Path $qfile -Encoding ascii
    $out = Join-Path $runDir "cold-$name.md"
    $jsonl = Join-Path $runDir "cold-$name.jsonl"
    $err = Join-Path $runDir "cold-$name.err"
    $stdout = Join-Path $runDir "cold-$name.out"
    $argv = @(
        $Model, '--ckpt-dir', $CkptDir, '--ckpt-tag', $tag, '--ctx', "$ctx",
        '--plan', $Plan, '--questions', $qfile, '--ids-as-is',
        '--decode', "$decode", '--temp', '0', '--think-budget', "$ThinkBudget",
        '--skip-fast-check', '--out', $out, '--jsonl', $jsonl
    )
    $t = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList $argv -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdout -RedirectStandardError $err
    $t.Stop()
    $rec = $null
    if (Test-Path $jsonl) {
        $line = Get-Content $jsonl -TotalCount 1
        if ($line) { $rec = $line | ConvertFrom-Json }
    }
    $errLines = if (Test-Path $err) { Get-Content $err } else { @() }
    $setupS = Get-ErrMetric $errLines 'total setup ([\d.]+) s'
    $ttft = if ($rec) { [double]$rec.ttft_ms } else { 0 }
    return [pscustomobject]@{
        exit = $p.ExitCode; wall_ms = $t.Elapsed.TotalMilliseconds
        setup_s = $setupS
        cold_start_ms = if ($setupS) { $setupS * 1000.0 + $ttft } else { $t.Elapsed.TotalMilliseconds }
        answer_ids = if ($rec) { @($rec.answer_ids) } else { @() }
        ttft_ms = $ttft
        tok_s = if ($rec) { [double]$rec.tok_s } else { 0 }
        err = $err
    }
}

function Get-ErrMetric($lines, [string]$pattern) {
    foreach ($l in $lines) {
        $m = [regex]::Match($l, $pattern)
        if ($m.Success) { return [double]$m.Groups[1].Value }
    }
    return $null
}

function Get-OtherGpu([int]$exclude) {
    @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.Id -ne $exclude -and (
            $_.ProcessName -match '^(serve-|prefill-|attn-|graph48$|vk-bench$|llama-)' -or
            $_.ProcessName -in @('graph48','vk-bench','llama-server','llama-cli','llama-perplexity'))
    })
}

# ---------------------------------------------------------------- one context
function Run-Context([int]$ctx, [string]$tag) {
    $runDir = Join-Path $Root (Join-Path $OutRoot ("ctx-{0}" -f $ctx))
    New-Item -ItemType Directory -Force -Path $runDir | Out-Null
    $taskDir = Join-Path $runDir 'task'
    $logPath = Join-Path $runDir 'agentic.log'
    Log "=== context $ctx checkpoint $tag ==="
    $file = Initialize-Task $taskDir

    $p1 = @"
You are a coding agent working in a repository. The read tool returned this file.

FILE: calc.py
$file
Question: which line contains the bug? Answer in one sentence.
"@

    $eng = Start-Engine $runDir $tag $ctx
    $contended = (Get-OtherGpu $eng.Proc.Id).Count -gt 0
    if ($contended) { Log "WARNING: another GPU process is running; numbers are contended" }
    Log "engine pid $($eng.Proc.Id); sending read turn"
    try {
    $r1 = Send-Turn $eng 'read' $p1 $Decode
    Log ("read: wall {0:N0} ms, turn {1:N0} ms, TTFT {2:N0} ms, {3} tok, {4:N2} tok/s, pos {5}" -f $r1.wall_ms, $r1.turn_ms, $r1.ttft_ms, $r1.ntok, $r1.tok_s, $r1.pos)

    $edit = Invoke-Edit $taskDir
    if ((Get-OtherGpu $eng.Proc.Id).Count -gt 0) { $contended = $true }
    $p2 = @"
The edit tool applied this diff to calc.py:
$($edit.diff)

The new file is:
$($edit.file)
Question: what will test_calc.py verify now? Answer in one sentence.
"@
    Log 'sending edit turn'
    $r2 = Send-Turn $eng 'edit' $p2 $Decode
    Log ("edit: wall {0:N0} ms, turn {1:N0} ms, TTFT {2:N0} ms, {3} tok, {4:N2} tok/s, pos {5}" -f $r2.wall_ms, $r2.turn_ms, $r2.ttft_ms, $r2.ntok, $r2.tok_s, $r2.pos)

    $test = Invoke-Test $taskDir
    if ((Get-OtherGpu $eng.Proc.Id).Count -gt 0) { $contended = $true }
    $p3 = @"
The test tool ran: python test_calc.py
Output:
$($test.text)
Exit code: $($test.code)

Question: did the fix pass the test? Answer PASS or FAIL and say why in one sentence.
"@
    Log 'sending test turn'
    $r3 = Send-Turn $eng 'test' $p3 $Decode
    Log ("test: wall {0:N0} ms, turn {1:N0} ms, TTFT {2:N0} ms, {3} tok, {4:N2} tok/s, pos {5}" -f $r3.wall_ms, $r3.turn_ms, $r3.ttft_ms, $r3.ntok, $r3.tok_s, $r3.pos)
    } catch {
        $null = Stop-Engine $eng (Join-Path $runDir 'engine.err.log')
        throw
    }

    $errLines = Stop-Engine $eng (Join-Path $runDir 'engine.err.log')
    $setupS = Get-ErrMetric $errLines 'total setup ([\d.]+) s'
    $ckptS = Get-ErrMetric $errLines 'checkpoint .*: [\d.]+ MB in ([\d.]+) s'
    $reloads = @($errLines | Where-Object { $_ -match 'checkpoint .*: [\d.]+ MB in [\d.]+ s' }).Count
    $pids = @($eng.Proc.Id)
    # Process launch -> first answer token, end to end. r1.wall includes the
    # pre-turn GGUF/tokenizer/chain/bank setup plus the first turn; subtract the
    # decode+close part of the first turn and keep setup + TTFT.
    $coldStartMs = [Math]::Max(0.0, $r1.wall_ms - ($r1.turn_ms - $r1.ttft_ms))
    $turns = @($r1, $r2, $r3)
    $tags = @('read', 'edit', 'test')

    # cold baseline + QA, one fresh process per turn, full prefix prefill.
    $cold = @()
    $qa = @()
    if (-not $SkipCold) {
        $prefix = [System.Collections.Generic.List[int]]::new()
        for ($i = 0; $i -lt $turns.Count; $i++) {
            $ids = @($prefix) + @($turns[$i].prompt_ids)
            Log ("cold {0}: {1} prompt tokens" -f $tags[$i], $ids.Count)
            $c = Invoke-Cold $runDir $tag $ctx $tags[$i] $ids $Decode
            $cold += $c
            $warmAns = @($turns[$i].answer_ids)
            $coldAns = @($c.answer_ids)
            if (-not $SkipQa) {
                $n = [Math]::Min($warmAns.Count, $coldAns.Count)
                $eq = $n -gt 0
                for ($k = 0; $k -lt $n; $k++) { if ($warmAns[$k] -ne $coldAns[$k]) { $eq = $false; break } }
                $qa += [pscustomobject]@{ turn = $tags[$i]; warm = $warmAns.Count; cold = $coldAns.Count; compared = $n; equal = $eq }
                Log ("QA {0}: warm {1} tok vs cold {2} tok, first {3} equal = {4}" -f $tags[$i], $warmAns.Count, $coldAns.Count, $n, $eq)
            }
            $prefix.AddRange([int[]]$turns[$i].prompt_ids)
            $prefix.AddRange([int[]]$turns[$i].append_ids)
        }
    }

    # assemble a machine-readable summary
    $summary = [pscustomobject]@{
        ctx = $ctx
        ckpt = $tag
        cold_start_ms = [Math]::Round($coldStartMs, 1)
        warm_total_ms = [Math]::Round($coldStartMs + (($turns | Measure-Object -Property turn_ms -Sum).Sum) - $r1.ttft_ms, 1)
        cold_total_ms = if ($cold.Count) { [Math]::Round((($cold | Measure-Object -Property wall_ms -Sum).Sum), 1) } else { $null }
        setup_s = $setupS
        checkpoint_load_s = $ckptS
        decode_n = $Decode
        think_budget = $ThinkBudget
        contended = $contended
        pids = $pids
        checkpoint_reads = $reloads
        bug_named = [bool]($r1.text -match 'a\s*-\s*b|subtract|minus')
        pass_said = [bool]($r3.text -match 'PASS|pass')
        turn_text = @($turns | ForEach-Object { $_.text })
        turns = @($turns | ForEach-Object {
            [pscustomobject]@{
                id = $_.id; turn_ms = [Math]::Round($_.turn_ms, 1); wall_ms = [Math]::Round($_.wall_ms, 1)
                ttft_ms = [Math]::Round($_.ttft_ms, 1); ntok = $_.ntok; tok_s = [Math]::Round($_.tok_s, 3)
                prompt_tok = $_.prompt_tok; pos = $_.pos
            }
        })
        qa = $qa
        cold = @($cold | ForEach-Object {
            [pscustomobject]@{ wall_ms = [Math]::Round($_.wall_ms, 1); cold_start_ms = [Math]::Round($_.cold_start_ms, 1); setup_s = $_.setup_s; ttft_ms = [Math]::Round($_.ttft_ms, 1); tok_s = [Math]::Round($_.tok_s, 3); ntok = @($_.answer_ids).Count }
        })
    }
    $summary | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $runDir 'summary.json') -Encoding utf8
    $summary | ConvertTo-Json -Depth 6 | Add-Content $logPath
    Log "summary: $(Join-Path $runDir 'summary.json')"
}

if ($All) {
    Run-Context 16384 'q16d3'
    Run-Context 131072 'srv128'
} else {
    Run-Context $Ctx $CkptTag
}
