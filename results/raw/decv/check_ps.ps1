$errs=$null; [System.Management.Automation.Language.Parser]::ParseFile('C:\Users\kiash\inkling-500k\scripts\kv72-128k.ps1',[ref]$null,[ref]$errs) | Out-Null
if ($errs) { $errs | ForEach-Object { $_.Message } } else { 'ps syntax ok' }
