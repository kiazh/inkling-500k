"""Stage-by-stage torch vs numpy comparison for DFlash2 layer 0."""
import sys, json
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\models\dflash2")
import numpy as np
import torch
import dflash2_ref as R

from transformers import Qwen3Config
from ref_dflash_model import DFlash2DraftModel
cfg = json.load(open(r"C:\Users\kiash\inkling-500k\models\dflash2\config.json"))
config = Qwen3Config(**{k: v for k, v in cfg.items() if k not in ("architectures", "dflash_config", "dtype")})
for k, v in cfg["dflash_config"].items():
    setattr(config, k, v)
from safetensors.torch import load_file
model = DFlash2DraftModel(config).eval()
model.load_state_dict(load_file(r"C:\Users\kiash\inkling-500k\models\dflash2\model.safetensors"), strict=False)

st = R.ST(R.ST_PATH); tg = R.Target(R.GGUF_PATH, R.GGUF_INV); d = R.Draft(st, tg)
rng = np.random.default_rng(20261203)
taps_np = (rng.standard_normal((1, 4, 2304)) * 0.5).astype(np.float32)
block = np.array([12345] + [R.MASK_ID] * 7)
emb = torch.from_numpy(tg.emb_rows(block)).float()[None]
taps = torch.from_numpy(taps_np).reshape(1, 1, 9216)

def rms(t):
    return float(t.pow(2).mean().sqrt())

with torch.no_grad():
    ctx = model.hidden_norm(model.fc(taps))
    print("ctx fc+norm rms", rms(ctx))
    x = emb
    print("embed rms", rms(x), "(no tok_norm)")
    L = model.layers[0]
    y = L.input_layernorm(x)
    print("ln rms", rms(y))
    y2, kern = L.attention_conv.prepare(y)
    print("prepare conv rms", rms(y2), "kern rms", rms(kern))
    att = L.self_attn
    q = att.q_norm(att.q_proj(y2).view(1, 8, -1, 128)).transpose(1, 2)
    kc = att.k_proj(ctx); kn = att.k_proj(y2)
    k = att.k_norm(torch.cat([kc, kn], 1).view(1, 9, -1, 128)).transpose(1, 2)
    v = torch.cat([att.v_proj(ctx), att.v_proj(y2)], 1).view(1, 9, -1, 128).transpose(1, 2)
    print("q rms", rms(q), "k rms", rms(k), "v rms", rms(v))
    cos, sin = model.rotary_emb(x, torch.arange(9)[None])
    from ref_dflash_model import apply_rotary_pos_emb
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    print("q rope rms", rms(q), "k rope rms", rms(k))
    from ref_dflash_model import _attention_mask
    m = _attention_mask(q, k, is_causal=False, sliding_window=2048)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=att.scaling,
                                                          enable_gqa=True)
    print("attn out rms", rms(out))
    o = att.o_proj(out.transpose(1, 2).reshape(1, 8, -1))
    print("o_proj rms", rms(o))
    o = L.attention_conv.finish(o, kern)
    print("finish conv rms", rms(o))
    x1 = x + o
    print("after attn residual rms", rms(x1))
    y = L.post_attention_layernorm(x1)
    y2, kern2 = L.mlp_conv.prepare(y)
    print("mlp prepare rms", rms(y2), "kern2 rms", rms(kern2))
    h = L.mlp(y2)
    print("mlp rms", rms(h))
    h = L.mlp_conv.finish(h, kern2)
    print("mlp finish rms", rms(h))
    x2 = x1 + h
    print("layer0 out rms", rms(x2))

# numpy same
print("\n--- numpy")
ctxn = R.rms_norm((d.fc @ taps_np.reshape(1, -1).T).T, d.hidden_norm)
print("ctx fc+norm rms", float(np.sqrt((ctxn**2).mean())))
xn = d.embed(block)                          # WITH tok_norm
print("embed rms (with tok_norm)", float(np.sqrt((xn**2).mean())))
xn_raw = tg.emb_rows(block).astype(np.float32)
print("embed rms (raw)", float(np.sqrt((xn_raw**2).mean())))
for tag, x0 in (("normed", xn), ("raw", xn_raw)):
    p = "layers.0."
    y = R.rms_norm(x0, st.get(p + "input_layernorm.weight"))
    print(f"[{tag}] ln rms", float(np.sqrt((y**2).mean())))
    wp = st.get(p + "attention_conv.kernel_projection.weight")
    base = st.get(p + "attention_conv.base_kernel")
    dyn = (y @ wp.T).reshape(8, 2, 2, 144)
    y2 = R.grouped_conv(y, dyn[:, 0], base[0])
    print(f"[{tag}] prepare rms", float(np.sqrt((y2**2).mean())), "kern rms", float(np.sqrt((dyn[:,1]**2).mean())))
    L0 = d
    x1 = L0.layer(0, x0, ctxn, np.arange(1), np.arange(1, 9), R.attn_mask(8, 9))
    print(f"[{tag}] layer0 out rms", float(np.sqrt((x1**2).mean())))
