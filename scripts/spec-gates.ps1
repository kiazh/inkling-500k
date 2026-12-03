# spec-gates: G1-G4 for the merged verify pass (target-merged binary).
# G1 --spec-exact 256 -> 0 mismatches; G2 layer-0 control ~6.2e-6 and unified 0;
# G3 paired 64-token ids equal; G4 3-seed 16K QA both arms (unified >=9/10, total >=27/30).
$ErrorActionPreference = 'Stop'
$root = 'C:\Users\kiash\inkling-500k'
$wd = Join-Path $root 'rust-engine'
$out = Join-Path $root 'results\raw\swa-unify\gates'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$exe = Join-Path $wd 'target-merged\release\serve-500k.exe'
if (-not (Test-Path $exe)) { throw "missing $exe - build target-merged first" }
$model = Join-Path $root 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf'
$base = @($model, '--ckpt-dir', (Join-Path $root 'results\raw\prefill-chain'), '--ckpt-tag', 'srv30',
    '--ctx', '499995', '--no-wht', '--plan', (Join-Path $root 'fixtures\serve-500k-expert-plan.txt'),
    '--skip-fast-check')
$q3 = Join-Path $root 'fixtures\serve-500k-questions.tsv'
$q1 = Join-Path $root 'fixtures\serve-500k-questions-1.tsv'

# G1 exactness
& $exe @base --questions $q3 --spec-exact 256 2>&1 | Tee-Object (Join-Path $out 'g1-spec-exact.log')

# G2 A/B: control (legacy vs spec), unified, global layer 5
$env:INKLING_SWA_LEGACY = '1'; $env:INKLING_SPEC_ATTN_AB = '0'
& $exe @base --questions $q3 --spec-check 2 2>&1 | Tee-Object (Join-Path $out 'g2-control-layer0.log')
Remove-Item Env:INKLING_SWA_LEGACY, Env:INKLING_SPEC_ATTN_AB -ErrorAction SilentlyContinue
$env:INKLING_SPEC_ATTN_AB = '0'
& $exe @base --questions $q3 --spec-check 2 2>&1 | Tee-Object (Join-Path $out 'g2-unified-layer0.log')
Remove-Item Env:INKLING_SPEC_ATTN_AB -ErrorAction SilentlyContinue
$env:INKLING_SPEC_ATTN_AB = '5'
& $exe @base --questions $q3 --spec-check 2 2>&1 | Tee-Object (Join-Path $out 'g2-unified-layer5.log')
Remove-Item Env:INKLING_SPEC_ATTN_AB -ErrorAction SilentlyContinue

# G3 paired 64-token ids
$g3 = @($model, '--ckpt-dir', (Join-Path $root 'results\raw\prefill-chain'), '--ckpt-tag', 'srv30',
    '--ctx', '499995', '--no-wht', '--plan', (Join-Path $root 'fixtures\serve-500k-expert-plan.txt'),
    '--questions', $q1, '--skip-fast-check', '--decode', '64', '--temp', '0', '--top-p', '1.0', '--logits-hash')
& $exe @g3 --out (Join-Path $out 'g3-unified.md') --jsonl (Join-Path $out 'g3-unified.jsonl')
$env:INKLING_SWA_LEGACY = '1'
& $exe @g3 --out (Join-Path $out 'g3-legacy.md') --jsonl (Join-Path $out 'g3-legacy.jsonl')
Remove-Item Env:INKLING_SWA_LEGACY -ErrorAction SilentlyContinue
& python -c "import json,sys; a=json.load(open(r'$out\g3-unified.jsonl'))['answer_ids']; b=json.load(open(r'$out\g3-legacy.jsonl'))['answer_ids']; d=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]; print('G3 diff',len(d),'first',d[:8])" 2>&1 | Tee-Object (Join-Path $out 'g3-compare.txt')

# G4 3-seed 16K QA both arms
$qa = @($model, '--ckpt-dir', (Join-Path $root 'results\raw\prefill-chain'), '--ckpt-tag', 'q16d1',
    '--ctx', '16384', '--plan', (Join-Path $root 'fixtures\serve-500k-expert-plan.txt'),
    '--questions', (Join-Path $root 'fixtures\qa-gt16k-serve.tsv'), '--decode', '320',
    '--think-budget', '32', '--temp', '0.6', '--top-p', '1.0', '--effort', 'high', '--skip-fast-check')
$seeds = @('11400714819323198485', '13787848793156543929', '10723151780598845931')
$tot = @{ u = 0; l = 0 }
foreach ($s in $seeds) {
    foreach ($arm in @('u', 'l')) {
        if ($arm -eq 'l') { $env:INKLING_SWA_LEGACY = '1' } else { Remove-Item Env:INKLING_SWA_LEGACY -ErrorAction SilentlyContinue }
        $md = Join-Path $out "qa16k-$arm-s$s.md"
        & $exe @qa --seed $s --out $md
        $sc = & python (Join-Path $root 'scripts\qa-groundtruth.py') --fixture (Join-Path $root 'fixtures\qa-gt16k.json') --transcript $md 2>&1
        $sc | Set-Content (Join-Path $out "qa16k-$arm-s$s.score.txt")
        $line = ($sc | Select-String 'score:').Line
        $n = [int]([regex]::Match($line, '(\d+)/10').Groups[1].Value)
        $tot[$arm] += $n
        "$arm seed $s | $line" | Tee-Object -FilePath (Join-Path $out 'qa16k-totals.txt') -Append
    }
}
Remove-Item Env:INKLING_SWA_LEGACY -ErrorAction SilentlyContinue
"unified $($tot['u'])/30 legacy $($tot['l'])/30" | Tee-Object -FilePath (Join-Path $out 'qa16k-totals.txt') -Append
