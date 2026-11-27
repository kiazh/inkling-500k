# Watchdog audit

Script: `scripts/watchdog.ps1`. Defaults: 5-minute progress stall, no absolute deadline,
512 MiB page-file growth, 10 s poll. Progress is matched against prompt/decode heartbeat
lines, not arbitrary stdout chatter.

Three kill paths were tested separately against dummy processes:

| Test | Setup | Observed |
|---|---|---|
| Stall | dummy process, one progress line, `StallMinutes=0.05`, poll 1 s | process killed; `watchdog.txt` reason `stall_minutes=0.05` |
| Live progress | dummy process appending a unique progress line every second, `StallMinutes=0.05`, poll 1 s | **not killed** after 7 s; no new kill file |
| Deadline | same live progress, `DeadlineMinutes=0.05`, poll 1 s | process killed; reason `deadline_minutes=0.05`; last progress `n_tokens=8192` |
| Page-file growth | dummy process, `PagefileGrowthMiB=-1` so the zero-growth baseline exceeds the threshold | process killed; reason `pagefile_growth_mib=0` |

The first 64K attempt was killed at 5 minutes by the earlier watchdog implementation,
which opened the log with a share mode that could not see the server's progress writes.
That run is recorded as a watchdog timeout, not a model or allocation failure. The reader
was changed to a tail-based heartbeat match and the four tests above were rerun.

The page-file test exercises the kill path, not real page-file growth; it is labelled as a
logic test. The stall and deadline tests use live processes and the real log reader.

`watchdog.txt` is written with reason, timestamp, elapsed minutes and the last matched
progress line. The runner records the killed run as a timeout, not as an allocation
failure.

Limitations: the watchdog kills the server, not the parent PowerShell request; the parent
then sees a closed connection and must record the failure. It does not enforce a zero-swap
guarantee; it detects growth above the configured threshold.
