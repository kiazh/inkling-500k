param([string]$Root = 'C:\Users\kiash\inkling-500k')
$out = Join-Path $Root 'results\raw\decv\capture-500k.out'
$prog = Join-Path $Root 'results\raw\decv\capture-progress.txt'
$lock = Join-Path $Root 'results\raw\gpu.lock'
while (Test-Path $lock) {
  $t = Get-Date -Format 'o'
  $last = if (Test-Path $out) { (Get-Content $out -Tail 1 -ErrorAction SilentlyContinue) } else { '' }
  $sz = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
  Add-Content $prog ("{0}  out={1}  {2}" -f $t, $sz, $last)
  Start-Sleep -Seconds 60
}
Add-Content $prog ("{0}  capture ended (lock released)" -f (Get-Date -Format 'o'))
