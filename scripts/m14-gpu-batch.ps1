# M14 GPU batch: run only when no llama/prefill job owns the card.
# Graph validation first (shortest path to the deliverable), then attention experiments.
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$re = Join-Path $root 'rust-engine'
$raw = Join-Path $root 'results\raw\m14'
$exe = Join-Path $re 'target\release'
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'

function Assert-Free() {
    $busy = Get-Process llama-server,prefill-chain,prefill-chunk,prefill-attn -ErrorAction SilentlyContinue
    if ($busy) {
        Write-Host "GPU BUSY: $($busy[0].ProcessName) pid $($busy[0].Id); aborting batch."
        exit 2
    }
}

function Run-Step($name, $file, $exePath, $argv, $filter) {
    Assert-Free
    Write-Host "=== $name ==="
    & $exePath @argv 2>&1 | Tee-Object -FilePath (Join-Path $raw $file) |
        Select-String -Pattern $filter
}

Push-Location $exe
try {
    Run-Step 'graph48 1-key'       'final-1key.txt'       (Join-Path $exe 'graph48.exe') @($model) '^record|^token'
    Run-Step 'graph48 ctx4096 a'   'final-ctx4096-a.txt'  (Join-Path $exe 'graph48.exe') @($model,'--ctx','4096') '^record|^token'
    Run-Step 'graph48 ctx4096 b'   'final-ctx4096-b.txt'  (Join-Path $exe 'graph48.exe') @($model,'--ctx','4096') '^record|^token'
    foreach ($s in 'moe','dense','attn','ctrl','head') {
        Run-Step "ablate $s" "abl2-$s.txt" (Join-Path $exe 'graph48.exe') @($model,'--skip',$s) '^record'
    }
    Run-Step 'no barriers'         'abl2-nobar.txt'       (Join-Path $exe 'graph48.exe') @($model,'--no-barriers') '^record'
    Run-Step 'attn 4096 fast'      'attn4k-4096-fast.txt' (Join-Path $exe 'attn4k-test.exe') @($model,'--keys','4096','--fast','--chunk','512') '^gpu|PASS|FAIL|max_abs'
    Run-Step 'attn 4096 smem'      'attn4k-4096-smem.txt' (Join-Path $exe 'attn4k-test.exe') @($model,'--keys','4096','--fast','--chunk','512','--smem') '^gpu|PASS|FAIL|max_abs'
    Run-Step 'attn 1024 fast'      'attn4k-1024-fast.txt' (Join-Path $exe 'attn4k-test.exe') @($model,'--keys','1024','--window','1024','--fast','--chunk','128') '^gpu|PASS|FAIL|max_abs'
    Run-Step 'attn 1024 smem'      'attn4k-1024-smem.txt' (Join-Path $exe 'attn4k-test.exe') @($model,'--keys','1024','--window','1024','--fast','--chunk','128','--smem') '^gpu|PASS|FAIL|max_abs'
    Run-Step 'bench kernels'       'bench-kernels3.txt'   (Join-Path $exe 'graph48.exe') @($model,'--bench-kernels','--bench-layers','18,11,0','--bench-reps','200') '^---|^kernel|^(Q|K|V|R|gate|O|router|route|gate/up|down|wsum|ctrl_)'
} finally {
    Pop-Location
}
Write-Host "batch done $(Get-Date -Format o)"
