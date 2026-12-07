# Elevated command helper: one UAC, then the agent can run admin commands by writing
# tools\elev-cmd.txt; output goes to tools\elev-out.txt.
# Stop it by writing "EXIT" as the only line in elev-cmd.txt.
$root = "C:\Users\kiash\inkling-500k\tools"
$cmdFile = Join-Path $root "elev-cmd.txt"
$outFile = Join-Path $root "elev-out.txt"
$seen = ""
"elev-helper ready $(Get-Date -Format o)" | Out-File $outFile -Encoding utf8
while ($true) {
  if (Test-Path $cmdFile) {
    $c = (Get-Content $cmdFile -Raw -ErrorAction SilentlyContinue)
    if ($c -and $c -ne $seen) {
      $seen = $c
      if ($c.Trim() -eq "EXIT") { "EXIT" | Out-File $outFile -Encoding utf8; break }
      "=== $(Get-Date -Format o) cmd ===" | Out-File $outFile -Encoding utf8
      $c | Out-File $outFile -Append -Encoding utf8
      "--- output ---" | Out-File $outFile -Append -Encoding utf8
      try { Invoke-Expression $c *>&1 | Out-File $outFile -Append -Encoding utf8 }
      catch { "ERROR: $($_.Exception.Message)" | Out-File $outFile -Append -Encoding utf8 }
      "--- done ---" | Out-File $outFile -Append -Encoding utf8
    }
  }
  Start-Sleep -Milliseconds 700
}
