# Using the model from another machine (MacBook, anywhere)

The model runs on the Windows box. It is reachable from any device on the same tailnet,
including outside the home network, without port forwarding.

## Why Tailscale and not port forwarding

llama-server has no authentication and no TLS. Exposing it through the router would mean
publishing an unauthenticated GPU endpoint to the internet. Tailscale gives an encrypted
WireGuard link with device identity, and the loopback-only default stays intact for everything
else. The firewall rule added on this box allows TCP 8099 **only** from `100.64.0.0/10`
(the tailnet range), so devices on the local Wi-Fi cannot reach it either.

## Server side (already configured)

| item | value |
|---|---|
| base URL | `http://100.109.255.95:8099/v1` |
| api key | in `.secrets/qwen-api-key.txt` (gitignored) |
| bind | `0.0.0.0:8099`, firewall scoped to the tailnet |
| model | `Qwen4-35B-A3B-IQ1S-norm208.gguf`, n_ctx 250112 |

Start it with the key:

```powershell
pwsh -File tools\qwen-serve.ps1 -Bind 0.0.0.0 -ApiKey (Get-Content .secrets\qwen-api-key.txt -Raw).Trim()
```

The launcher refuses to bind a non-loopback address without `-ApiKey`, because otherwise
anything on the tailnet could drive the GPU.

Sleep is disabled on AC (`standby-timeout 0`), otherwise the box leaves the tailnet the moment
the display turns off and requests fail. Revert with `powercfg /change standby-timeout-ac 30`.

## Mac side

1. Install Tailscale: `brew install --cask tailscale`, or the Mac App Store app.
2. Sign in as the same account (`kiazh@`). `tailscale status` should list
   `desktop-q0ielfo` at `100.109.255.95`.
3. Verify:

```bash
curl -s http://100.109.255.95:8099/v1/models \
  -H "Authorization: Bearer $(cat ~/.qwen-api-key)" | head -c 300
```

Save the key once: `echo '<key>' > ~/.qwen-api-key && chmod 600 ~/.qwen-api-key`.

## Point your harness at it

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://100.109.255.95:8099/v1",
    api_key=open("~/.qwen-api-key").read().strip(),   # expand the path in real code
)

r = client.chat.completions.create(
    model="qwen4",                      # any name works; the server has one model loaded
    messages=[{"role": "user", "content": "Write a Python LRU cache with a lock."}],
    max_tokens=1024,
    temperature=0.2,
)
print(r.choices[0].message.content)
```

Streaming works (`stream=True`), as do `tools`/`tool_choice` and JSON mode.

## What to expect from the far side

- **Decode is ~44-47 tok/s** regardless of distance; the network is not the bottleneck, the GPU is.
- **Prefill is the thing you feel.** A 5K-token prompt is seconds; a 100K-token prompt is minutes.
  Keep harness context under roughly 60K tokens for interactive use, and reuse conversations so
  the cached prefix is not re-prefilled.
- **One request at a time** (`-np 1`). A second concurrent call waits in the queue rather than
  slowing the first. If your harness fans out, serialize it.
- Reasoning is `off` by default (server-side). Per-request control:
  `chat_template_kwargs: {"enable_thinking": false, "reasoning_effort": "off"}`. Note the
  template only distinguishes off from on; `low`/`high`/`xhigh` differ only by a prompt word.

## Rotating the key

```powershell
# new key, then restart the server with it
$b = New-Object byte[] 24; [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
($b | ForEach-Object { $_.ToString('x2') }) -join '' | Set-Content .secrets\qwen-api-key.txt -NoNewline
```

## Stopping access

```powershell
Get-Process llama-server | Stop-Process -Force
```

That closes the port for every client. Removing the firewall rule also works:
`Remove-NetFirewallRule -DisplayName 'qwen llama-server (tailnet)'` (needs an elevated shell).
