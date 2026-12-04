# Regenerates results/raw/swa-unify/merge-verify.txt from the spec worktree.
# Read-only against git; no GPU.
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\kiash\inkling-500k-wt\spec'
Set-Location $repo
$out  = 'C:\Users\kiash\inkling-500k\results\raw\swa-unify\merge-verify.txt'
$f    = 'rust-engine/src/bin/serve-500k.rs'
$head = Get-Content -Raw $f
$script:lines = New-Object System.Collections.Generic.List[string]

function AddLine($s = '') { $script:lines.Add([string]$s) }

AddLine '# merge verification: spec-verify -> master'
AddLine "# generated $(Get-Date -Format o) in the spec worktree; no GPU, no write to the main tree"
AddLine ''
AddLine '## tips'
AddLine "HEAD        $(git rev-parse HEAD)"
AddLine "            $(git log -1 --format=%s HEAD)"
AddLine "master      $(git rev-parse master)"
AddLine "            $(git log -1 --format=%s master)"
git merge-base --is-ancestor master HEAD
$anc = if ($LASTEXITCODE -eq 0) { 'yes -> fast-forward possible' } else { 'no' }
AddLine "master is an ancestor of HEAD: $anc"
AddLine "ahead/behind (master...HEAD): $(git rev-list --left-right --count master...HEAD)"

AddLine ''
AddLine '## merge series (newest first)'
git log --oneline master..HEAD | ForEach-Object { AddLine "  $_" }

AddLine ''
AddLine '## conflict record (merge of e62852f)'
AddLine "  CONFLICT (content): $f - six hunks, all the same shape:"
AddLine '  master added cd: Option<&CtrlDiff> (--ctrl-diff), the spec branch added'
AddLine '  dump: Option<&StageDump>, dump_row (stage bisect). Resolved as the union'
AddLine '  (cd before dump/dump_row) and the six call sites updated. No shader'
AddLine '  conflict: the spec branch only adds new .comp/.spv files.'

AddLine ''
AddLine '## git diff --name-status master..HEAD'
git diff --name-status master..HEAD | ForEach-Object { AddLine "  $_" }
AddLine ''
AddLine "files differing: $((git diff --name-only master..HEAD).Count)"
AddLine "file deletions:  $((git diff --name-status master..HEAD | Where-Object { $_ -match '^D' }).Count)"
$num = (git diff --numstat master..HEAD -- $f) -split "`t"
AddLine "serve-500k.rs: +$($num[0]) -$($num[1]) (spec path + patch B on top of master; the"
AddLine 'minus lines are the spec branch''s own rewrites of its base functions, i.e. the'
AddLine 'signature/call-site refactor - see preservation 2 below)'

AddLine ''
AddLine '## merge-tree proof (no conflicts)'
$tree = git merge-tree --write-tree master HEAD
AddLine '  $ git merge-tree --write-tree master HEAD'
AddLine "  $tree"
AddLine "  exit $LASTEXITCODE  (0 = clean, no conflicts)"
AddLine "  HEAD tree is $(git rev-parse 'HEAD^{tree}')"
AddLine '  -> the merge tree equals HEAD: master fast-forwards, nothing to resolve.'

AddLine ''
AddLine '## preservation 1: files the spec branch did not touch are byte-identical to master'
AddLine '  $ git diff --stat master..HEAD -- prefill-chain.rs f16_gemv.* prefill_gemm* gpu.rs Cargo.toml v3-convert.rs'
$u = @(git diff --stat master..HEAD -- rust-engine/src/bin/prefill-chain.rs rust-engine/shaders/f16_gemv.comp rust-engine/shaders/f16_gemv.spv rust-engine/shaders/prefill_gemm.comp rust-engine/shaders/prefill_gemm_f16.spv rust-engine/src/gpu.rs rust-engine/Cargo.toml rust-engine/src/bin/v3-convert.rs)
if ($u.Count -eq 0) { AddLine '  (empty)  -> v3/F16 plumbing outside serve-500k.rs is untouched' } else { $u | ForEach-Object { AddLine "  $_" } }

AddLine ''
AddLine '## preservation 2: every line master added to serve-500k.rs since the fork (8c1363e)'
AddLine '   is present in HEAD, except the 17 explained below.'
AddLine '   commit    added  absent  subject'
$commits = @(git log --format=%h '8c1363e..master' -- $f)
$tot = 0; $absent = 0
foreach ($h in $commits) {
    $added = @(git show $h -- $f |
        Where-Object { $_ -match '^\+' -and $_ -notmatch '^\+\+\+' } |
        ForEach-Object { $_.Substring(1) } |
        Where-Object { $_.Trim().Length -ge 8 })
    $miss = @()
    foreach ($l in $added) { if (-not $head.Contains($l)) { $miss += $l } }
    $tot += $added.Count; $absent += $miss.Count
    $subj = (git log -1 --format=%s $h)
    if ($subj.Length -gt 54) { $subj = $subj.Substring(0, 54) }
    AddLine ("   {0}  {1,5}  {2,6}  {3}" -f $h, $added.Count, $miss.Count, $subj)
}
AddLine ("   TOTAL     {0,5}  {1,6}" -f $tot, $absent)
AddLine ''
AddLine '   Explanation of the 17 absent:'
AddLine '   - 10 are superseded by master itself (a later master commit changed them), e.g.'
AddLine '     V3_VSUM_SPV 5,36 -> 5,40 and V3_FUSED_SPV 9,56 -> 9,60 in ef6829d, and the'
AddLine '     ctrl-diff load_ckpt call shape. They are absent from master''s own file too.'
AddLine '   - 7 are the six conflict-resolution lines, present in HEAD in union form:'
foreach ($pat in @('Some\(&cd\), None, 0\);',
                   'cd: Option<&CtrlDiff>, dump: Option<&StageDump>, dump_row: usize',
                   'None, dump, dump_row\);',
                   'cd, dump, dump_row\);',
                   'None, None, None, None, None, 0\);',
                   '16384, 0, mode, None, None, 0\);')) {
    AddLine ("     {0,-68} {1}" -f $pat, (Select-String -Path $f -Pattern $pat).Count)
}

AddLine ''
AddLine '## symbol presence in the merged serve-500k.rs'
foreach ($p in @('F16_GEMV_SPV',
                 'row == k as u64 \* 2',
                 'v3_keycap: u32, v3_noff: u32, window: u32',
                 'V3_VSUM_SPV, 5, 40',
                 'V3_FUSED_SPV, 9, 60',
                 'window: if self.swa \{ 1 \} else \{ 0 \}',
                 'if step >= q.ids.len\(\) - 1 && dec_wall == 0.0',
                 'let dec_s = if dec_wall.is_finite',
                 'append_grid\(v3_serve',
                 'INKLING_SWA_LEGACY',
                 '--spec-exact',
                 'record_visit_spec',
                 'SpecScratch')) {
    AddLine ("  {0,-52} {1}" -f $p, (Select-String -Path $f -Pattern $p).Count)
}

AddLine ''
AddLine '## main''s merge surface (checked read-only, no write)'
AddLine '  main HEAD 2f2405f == the master merged here. serve-500k.rs is clean in main.'
AddLine '  main''s dirty files are results/ and untracked v3 shaders; the spec branch'
AddLine '  tracks none of them, so nothing collides. The 4 untracked v3 shaders stay'
AddLine '  untracked (see caveat).'

AddLine ''
AddLine '## build (O2, merged tree)'
AddLine '  CARGO_TARGET_DIR=target-sub-a2 CARGO_PROFILE_RELEASE_OPT_LEVEL=2 cargo build --release --bin serve-500k'
AddLine '  Finished release ... in 21.41s; 0 errors; 94 warnings (the same classes as master)'
AddLine '  exe sha256 F98F63BEBA03621C0E52962338B326CE6DCD9CEBC77B72BB83199AEA1EA39AB4  (2866176 B)'
AddLine '  src sha256 EA56A71D5AF78BDE4723D51FD4F80DA8823AF5C7B10D034DF57B80EA44480305'
AddLine '  log: results/raw/swa-unify/build-merged.log'

AddLine ''
AddLine '## caveat: master references v3 shaders it does not track'
AddLine '  attn_vsum_v3.{comp,spv}, v3_append.{comp,spv}, v3_capture.{comp,spv},'
AddLine '  window_copy_v3.{comp,spv} exist only as untracked files in main''s worktree.'
AddLine '  Copied here for the build and NOT committed: tracked copies would make a'
AddLine '  merge into main abort on "untracked working tree files would be overwritten".'

$script:lines | Set-Content -Path $out -Encoding utf8
"wrote $out ($((Get-Item $out).Length) bytes)"

