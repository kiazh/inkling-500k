$errs = $null
[System.Management.Automation.Language.Parser]::ParseFile('C:\Users\kiash\inkling-500k\scripts\v40-500k-qa.ps1', [ref]$null, [ref]$errs) | Out-Null
if ($errs) { $errs | ForEach-Object { $_.Message } } else { 'ps syntax ok' }
