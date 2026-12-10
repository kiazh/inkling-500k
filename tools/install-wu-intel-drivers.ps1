# Install only the Intel system/chipset driver updates that Windows Update offers.
#
# Windows Update will not offer a driver for hardware it cannot see, so anything returned here is
# matched to a device actually present on this board. That makes it a safer source than a vendor
# package of unknown vintage, and far safer than a third-party driver updater.
#
# Filtered on purpose: the same search also returns an Intel Display driver for an iGPU that an
# F-suffix CPU does not have, plus printer and phone drivers. Those are skipped.
$ErrorActionPreference = 'Continue'
$log = 'C:\Users\kiash\AppData\Local\Temp\opencode\wu-drivers.txt'
Start-Transcript -Path $log -Force | Out-Null

$pattern = 'Intel.*(System|Chipset|Management Engine|Serial IO|Thunderbolt|SoftwareComponent)'
try {
    $session  = New-Object -ComObject Microsoft.Update.Session
    $searcher = $session.CreateUpdateSearcher()
    $result   = $searcher.Search("IsInstalled=0 and Type='Driver'")
    Write-Host ("offered: " + $result.Updates.Count)

    $coll = New-Object -ComObject Microsoft.Update.UpdateColl
    foreach ($u in $result.Updates) {
        if ($u.Title -match $pattern) {
            Write-Host ("  selected: " + $u.Title)
            try { $u.AcceptEula() } catch {}
            $coll.Add($u) | Out-Null
        }
    }
    Write-Host ("selected total: " + $coll.Count)

    if ($coll.Count -gt 0) {
        $dl = $session.CreateUpdateDownloader()
        $dl.Updates = $coll
        $d = $dl.Download()
        Write-Host ("download result: " + $d.ResultCode + " (2 = succeeded)")

        $inst = $session.CreateUpdateInstaller()
        $inst.Updates = $coll
        $i = $inst.Install()
        Write-Host ("install result: " + $i.ResultCode + " (2 = succeeded)")
        Write-Host ("reboot required: " + $i.RebootRequired)
        for ($n = 0; $n -lt $coll.Count; $n++) {
            Write-Host ("  [{0}] rc={1} {2}" -f $n, $inst.GetUpdateResult($n).ResultCode, $coll.Item($n).Title)
        }
    }
} catch {
    Write-Host ("failed: " + $_.Exception.Message)
}
Stop-Transcript | Out-Null
