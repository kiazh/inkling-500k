param()
$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot '..\tools\qwen-serve.ps1'
if (-not (Get-Command -Name $launcher).Parameters.ContainsKey('ConfigOnly')) {
    throw 'FAIL: launcher lacks a side-effect-free -ConfigOnly entry point; not invoking it'
}
function Start-Process { throw 'ConfigOnly must not start a process' }
function Stop-Process { throw 'ConfigOnly must not stop a process' }
function Get-Process { throw 'ConfigOnly must not inspect a live process' }
function New-Item { throw 'ConfigOnly must not write files or directories' }
$before = [Environment]::GetEnvironmentVariable('LLAMA_ARG_CHAT_TEMPLATE_KWARGS', 'Process')
$count = 0
function Check($name, $condition) {
    if (-not $condition) { throw "FAIL: $name" }
    Write-Output "PASS: $name"
    $script:count++
}
function Plan([hashtable]$extra) {
    & $launcher -ConfigOnly -NoAdaptCtx -Model 'unit-test-IQ1_S.gguf' @extra 6>$null
}
function Flag($p, $name) {
    $i = [array]::IndexOf([string[]]$p.Argv, $name)
    if ($i -ge 0) { return [string]$p.Argv[$i+1] }
    return $null
}
$p = Plan @{Frugal=$true;Ub=128;SpecDraftMax=4;CtxCheckpoints=0;ApiKey='FAKE_PREVIEW_KEY'}
Check 'Frugal respects explicit ubatch 128' ((Flag $p '-ub') -ceq '128')
Check 'Frugal respects explicit depth 4' ((Flag $p '--spec-draft-n-max') -ceq '4')
Check 'explicit zero checkpoints is passed literally' ((Flag $p '--ctx-checkpoints') -ceq '0')
Check 'credential redacted in preview' (((Flag $p '--api-key') -ceq '[redacted]') -and (($p | ConvertTo-Json -Depth 5) -notmatch 'FAKE_PREVIEW_KEY'))
$p = Plan @{Frugal=$true}
Check 'baseline ubatch 256, d3 (from-scratch depth), cache 3584' (((Flag $p '-ub') -eq '256') -and ((Flag $p '--spec-draft-n-max') -eq '3') -and ((Flag $p '--moe-cache-mib') -eq '3584'))
$p = Plan @{Max=$true}
Check 'Max keeps d6 (proven copy-code depth)' ((Flag $p '--spec-draft-n-max') -eq '6')
Check 'baseline preserves live checkpoint behavior (server default)' ($null -eq (Flag $p '--ctx-checkpoints'))
$p = Plan @{Lite=$true;Ub=64;SpecDraftMax=3;CtxCheckpoints=4}
Check 'Lite honors explicit ubatch, depth and checkpoints' (((Flag $p '-ub') -eq '64') -and ((Flag $p '--spec-draft-n-max') -eq '3') -and ((Flag $p '--ctx-checkpoints') -eq '4'))
$p = Plan @{Max=$true;Ub=192;SpecDraftMax=3}
Check 'Max honors explicit ubatch and d3' (((Flag $p '-ub') -eq '192') -and ((Flag $p '--spec-draft-n-max') -eq '3'))
$p = Plan @{}
Check 'classic preserves four checkpoints and d4' (((Flag $p '--ctx-checkpoints') -eq '4') -and ((Flag $p '--spec-draft-n-max') -eq '4'))
Check 'preview leaves caller environment unchanged' ([Environment]::GetEnvironmentVariable('LLAMA_ARG_CHAT_TEMPLATE_KWARGS', 'Process') -ceq $before)
Check 'launcher accepts a distinct draft microbatch (without changing target ubatch)' ((Get-Command -Name $launcher).Parameters.ContainsKey('SpecDraftUb'))
$p = Plan @{Frugal=$true;Ub=256;SpecDraftUb=64}
Check 'draft-only microbatch is 64 while target stays 256' (((Flag $p '--spec-draft-n-ubatch') -eq '64') -and ((Flag $p '-ub') -eq '256'))
Write-Output "$count checks passed"
