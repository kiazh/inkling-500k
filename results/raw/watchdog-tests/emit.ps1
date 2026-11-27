param($path)
for($i=1; $i -le 20; $i++){ Add-Content -Path $path -Value ("prompt processing, n_tokens = " + ($i*2048) + ", t = " + $i + " s"); Start-Sleep 1 }
