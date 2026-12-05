# kv72-128k.ps1: bit-identity + window gate at 128K, 80 B control vs INKLING_KV72=1.
# Same binary, same checkpoint (srv30, first 131072 keys), same seed, greedy decode.
# Gate: answer token ids identical; the 80 B arm's answer_ids are the reference.
param(
    [string]$CkptTag = 'srv30',
    [int]$Decode = 32,
    [switch]$Bench
)
$ErrorActionPreference = 'Stop'
$Root = 'C:\Users\kiash\inkling-500k'
$Wd = Join-Path $Root 'rust-engine'
$Exe = 'C:\Users\kiash\inkling-500k-wt\kv72\target-kv72\release\serve-500k.exe'
$Out = Join-Path $Root 'results\raw\kv72'
New-Item -ItemType Directory -Force $Out | Out-Null
& pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') acquire kv72test '128K kv72 bit-exact'
if ($LASTEXITCODE -ne 0) { throw 'GPU busy' }
try {
    $common = @('..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf', '--ckpt-dir', '..\results\raw\prefill-chain',
        '--ckpt-tag', $CkptTag, '--ctx', '131072', '--plan', '..\fixtures\serve-500k-expert-plan.txt',
        '--questions', '..\fixtures\serve-500k-q1.tsv', '--decode', [string]$Decode,
        '--temp', '0', '--top-p', '1.0', '--seed', '0x9e3779b97f4a7c15', '--skip-fast-check')
    foreach ($arm in @('ctrl', 'kv72')) {
        if ($arm -eq 'kv72') { Set-Item Env:INKLING_KV72 '1' } else { Remove-Item Env:INKLING_KV72 -ErrorAction SilentlyContinue }
        $cli = $common + @('--out', (Join-Path $Out "$arm-128k.md"), '--jsonl', (Join-Path $Out "$arm-128k.jsonl"))
        $p = Start-Process -FilePath $Exe -WorkingDirectory $Wd -ArgumentList ($cli -join ' ') -PassThru -NoNewWindow `
            -RedirectStandardOutput (Join-Path $Out "$arm-128k.out") -RedirectStandardError (Join-Path $Out "$arm-128k.log")
        while (-not $p.HasExited) { Start-Sleep -Seconds 5 }
        $p.WaitForExit()
        "arm $arm exit=$($p.ExitCode)"
    }
    Remove-Item Env:INKLING_KV72 -ErrorAction SilentlyContinue
    # compare the answer token ids
    $ids = @{}
    foreach ($arm in @('ctrl', 'kv72')) {
        $f = Join-Path $Out "$arm-128k.jsonl"
        if (Test-Path $f) {
            $r = Get-Content $f | Where-Object { $_.Trim().StartsWith('{') } | Select-Object -First 1 | ConvertFrom-Json
            $ids[$arm] = ($r.answer_ids -join ',')
        }
    }
    $ok = ($ids['ctrl'] -and $ids['ctrl'] -eq $ids['kv72'])
    "ctrl ids: $($ids['ctrl'])"
    "kv72 ids: $($ids['kv72'])"
    "IDENTICAL=$ok"
    if ($Bench) {
        foreach ($arm in @('ctrl', 'kv72')) {
            if ($arm -eq 'kv72') { Set-Item Env:INKLING_KV72 '1' } else { Remove-Item Env:INKLING_KV72 -ErrorAction SilentlyContinue }
            $b = @('..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf', '--ckpt-dir', '..\results\raw\prefill-chain',
                '--ckpt-tag', $CkptTag, '--ctx', '131072', '--plan', '..\fixtures\serve-500k-expert-plan.txt',
                '--skip-fast-check', '--bench-visits')
            & $Exe @b *> (Join-Path $Out "bench-$arm.log")
            "bench $arm exit=$LASTEXITCODE"
        }
        Remove-Item Env:INKLING_KV72 -ErrorAction SilentlyContinue
    }
} finally {
    & pwsh (Join-Path $Root 'scripts\gpu-lock.ps1') release kv72test | Out-Null
}

