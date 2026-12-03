"""Full-path equivalence: official torch DFlash2DraftModel vs numpy reference.

Inkling path: noise = RMSNorm(embed(ids), token_embd_norm)  (llama.cpp PR #33073).
Compares draft hidden (5 layers) and the selector walk on identical logits.
"""
import sys, json
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\models\dflash2")
import numpy as np
import torch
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
print("load:", model.load_state_dict(sd, strict=True))

st = R.ST(R.ST_PATH); tg = R.Target(R.GGUF_PATH, R.GGUF_INV); d = R.Draft(st, tg)

rng = np.random.default_rng(20261203)
taps_np = (rng.standard_normal((1, 4, 2304)) * 0.5).astype(np.float32)
block = np.array([12345] + [R.MASK_ID] * 7)

tn = torch.from_numpy(tg.f32("token_embd_norm.weight")).float()
raw = torch.from_numpy(tg.emb_rows(block)).float()
noise = (raw / raw.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * tn)[None]
taps = torch.from_numpy(taps_np).reshape(1, 1, 9216)
pos = torch.arange(9)[None]

with torch.no_grad():
    h_t = model(noise_embedding=noise, target_hidden=taps, position_ids=pos)[0]

h_np = d.forward(taps_np, np.arange(1), block, np.arange(1, 9), verbose=False)
diff = np.abs(h_np - h_t.numpy())
print(f"hidden torch rms {float(h_t.pow(2).mean().sqrt()):.6f}   numpy rms {float(np.sqrt((h_np**2).mean())):.6f}")
print(f"hidden max|d| {diff.max():.3e}  mean|d| {diff.mean():.3e}  rel {diff.max()/np.abs(h_t.numpy()).max():.3e}")

lg_np = d.logits(h_np[1:])
ids_np, cand_np = d.select(h_np[1:], lg_np, 12345, verbose=False)

lg_t = torch.from_numpy(lg_np)[None]                     # identical logits
with torch.no_grad():
    ids_t, cand_t, _ = model.candidate_selector.select(
        torch.from_numpy(h_np[1:])[None], lg_t, torch.tensor([12345]), 0)
print("selector ids torch:", ids_t[0].tolist())
print("selector ids numpy:", ids_np.tolist())
print("candidates equal:", bool((np.sort(cand_t[0].numpy(), 1) == np.sort(cand_np, 1)).all()))

# torch end-to-end logits with a torch copy of the real head (chunked), then selector
import torch.nn.functional as F
hsel = torch.from_numpy(h_np[1:]).float()
acc = []
with torch.no_grad():
    for r0 in range(0, R.VOCAB, 32768):
        n = min(32768, R.VOCAB - r0)
        W = torch.from_numpy(R.deq_iq4_xs(tg._read("output.weight", r0, n), n))
        acc.append(hsel @ W.T)
    lg_full = torch.cat(acc, 1)
    lg_full = 30.0 * torch.tanh(lg_full / 30.0)
    ids_full, _, _ = model.candidate_selector.select(torch.from_numpy(h_np[1:])[None], lg_full[None],
                                                     torch.tensor([12345]), 0)
print("numpy logits vs torch logits max|d|:", float((lg_full.numpy() - lg_np).__abs__().max()))
print("ids via torch-head+torch-walk:", ids_full[0].tolist())
