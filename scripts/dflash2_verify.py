"""Torch-vs-numpy equivalence on both reference cases + IQ4_XS dequant cross-check."""
import sys, json
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\models\dflash2")
import numpy as np, torch
import dflash2_ref as R
from transformers import Qwen3Config
from ref_dflash_model import DFlash2DraftModel
from safetensors.torch import load_file

cfg = json.load(open(r"C:\Users\kiash\inkling-500k\models\dflash2\config.json"))
config = Qwen3Config(**{k: v for k, v in cfg.items() if k not in ("architectures", "dflash_config", "dtype")})
for k, v in cfg["dflash_config"].items():
    setattr(config, k, v)
model = DFlash2DraftModel(config).eval()
sd = load_file(r"C:\Users\kiash\inkling-500k\models\dflash2\model.safetensors")
for n in ("predecessor_codebook", "successor_codebook"):
    sd[f"candidate_selector.{n}.weight"] = sd.pop(f"candidate_selector.{n}")
model.load_state_dict(sd, strict=True)

st = R.ST(R.ST_PATH); tg = R.Target(R.GGUF_PATH, R.GGUF_INV); d = R.Draft(st, tg)
tn = torch.from_numpy(tg.f32("token_embd_norm.weight")).float()
rng = np.random.default_rng(20261203)

for tag, n_ctx, anchor in (("A ctx=1", 1, 12345), ("B ctx=32", 32, 6789)):
    taps_np = (rng.standard_normal((n_ctx, 4, 2304)) * 0.5).astype(np.float32)
    block = np.array([anchor] + [R.MASK_ID] * 7)
    raw = torch.from_numpy(tg.emb_rows(block)).float()
    noise = (raw / raw.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * tn)[None]
    with torch.no_grad():
        h_t = model(noise_embedding=noise,
                    target_hidden=torch.from_numpy(taps_np).reshape(1, n_ctx, 9216),
                    position_ids=torch.arange(n_ctx + 8)[None])[0].numpy()
    h_np = d.forward(taps_np, np.arange(n_ctx), block, np.arange(n_ctx, n_ctx + 8))
    diff = np.abs(h_np - h_t)
    print(f"{tag}: torch rms={np.sqrt((h_t**2).mean()):.4f} numpy rms={np.sqrt((h_np**2).mean()):.4f} "
          f"max|d|={diff.max():.2e} rel={diff.max()/np.abs(h_t).max():.2e}")

# ---- IQ4_XS dequant cross-check against the Q8_0 GGUF -----------------------
import subprocess
q8 = r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-Unbound-v3-Q8_0.gguf"
try:
    out = subprocess.run([sys.executable, r"C:\Users\kiash\inkling-500k\scripts\gguf_inventory.py", q8],
                         capture_output=True, text=True, timeout=900).stdout
    for line in out.splitlines():
        if "token_embd" in line or "output.weight" in line or "histogram" in line:
            print(line.strip())
except Exception as e:
    print("q8 inventory failed:", e)
