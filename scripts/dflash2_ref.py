"""DFlash2 draft head: CPU reference (numpy only, no torch, no GPU).

Implements the forward exactly as z-lab/dflash dflash/model.py (DFlash2DraftModel),
with the Inkling integration rules from llama.cpp PR #33073:
  - draft input embedding = RMSNorm(target token_embd[id], target token_embd_norm)
  - vocab truncated to 200058 (unpadded); padded rows 200058..201023 are not real
  - selector softcap applied AFTER the correction (selector_softcap_mode=after_correction)

Weights: incoai/Inkling-2-Mini-DFlash2 model.safetensors (BF16, 81 tensors).
Borrowed tensors: target GGUF token_embd.weight / token_embd_norm.weight / output.weight.

Usage:
  python scripts/dflash2_ref.py            # both tests
  python scripts/dflash2_ref.py --quick    # test A only
"""
import json
import mmap
import struct
import sys
import time

import numpy as np

ST_PATH = r"C:\Users\kiash\inkling-500k\models\dflash2\model.safetensors"
GGUF_PATH = r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf"
GGUF_INV = r"C:\Users\kiash\inkling-500k\models\dflash2\target_gguf_inv.json"

HIDDEN = 2304
NLAYER = 5
NHEAD = 32
NKV = 8
HDIM = 128
INTER = 6912
VOCAB_PADDED = 201024
VOCAB = 200058          # vocab_size_unpadded from the GGUF
BLOCK = 8
MASK_ID = 200056
EPS = 1e-6
SWA = 2048
SOFTCAP = 30.0
TOPK = 16
RANK = 256
CONV_K = 2
CONV_G = 16
TARGET_LAYERS = [5, 23, 41, 48]

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.2f}s] {msg}", flush=True)


# --------------------------------------------------------------------------
# BF16 safetensors
# --------------------------------------------------------------------------
def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


class ST:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.hdr = json.loads(self.f.read(n))
        self.base = 8 + n
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def shape(self, name):
        return tuple(self.hdr[name]["shape"])

    def _raw(self, name):
        t = self.hdr[name]
        numel = int(np.prod(t["shape"])) if t["shape"] else 1
        off = self.base + t["data_offsets"][0]
        assert t["dtype"] == "BF16", (name, t["dtype"])
        return np.frombuffer(self.mm, dtype=np.uint16, count=numel, offset=off)

    def get(self, name):
        return bf16_to_f32(self._raw(name)).reshape(self.shape(name)).copy()

    def rows(self, name, ids):
        t = self.hdr[name]
        R = t["shape"][1]
        off = self.base + t["data_offsets"][0]
        out = np.empty((len(ids), R), np.float32)
        for i, r in enumerate(ids):
            u = np.frombuffer(self.mm, np.uint16, R, off + int(r) * R * 2)
            out[i] = bf16_to_f32(u)
        return out


# --------------------------------------------------------------------------
# GGUF IQ4_XS reader (borrowed embedding / head / norms)
# --------------------------------------------------------------------------
IQ4_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)
IQ4_BLOCK = 136       # bytes
QK_K = 256


def deq_iq4_xs(raw, nrows):
    """raw: bytes of nrows*9*136. returns (nrows, 2304) float32."""
    u8 = np.frombuffer(raw, np.uint8).reshape(nrows, 9, IQ4_BLOCK)
    u16 = np.frombuffer(raw, np.uint16).reshape(nrows, 9, IQ4_BLOCK // 2)
    d = np.ascontiguousarray(u16[:, :, 0]).view(np.float16).astype(np.float32)   # (n,9)
    scales_h = u16[:, :, 1].astype(np.uint32)                                   # (n,9)
    sl32 = u16[:, :, 2].astype(np.uint32) | (u16[:, :, 3].astype(np.uint32) << 16)
    qs = u8[:, :, 8:136]                                                        # (n,9,128)
    out = np.empty((nrows, 9, 256), np.float32)
    for ib in range(8):
        byte = (sl32 >> np.uint32(8 * (ib // 2))) & np.uint32(0xFF)
        ls = (byte >> np.uint32(4 * (ib % 2))) & np.uint32(0xF)
        ls = ls | (((scales_h >> np.uint32(2 * ib)) & 3) << 4)
        dl = d * (ls.astype(np.float32) - 32.0)                                 # (n,9)
        q = qs[:, :, ib * 16:(ib + 1) * 16]                                     # (n,9,16)
        lo = IQ4_LUT[q & 0xF]
        hi = IQ4_LUT[q >> 4]
        out[:, :, ib * 32:(ib + 1) * 32] = np.concatenate([lo, hi], axis=2) * dl[:, :, None]
    return out.reshape(nrows, 2304)


class Target:
    """The three tensors the draft borrows from the target."""

    def __init__(self, path, inv_path):
        inv = json.load(open(inv_path))
        self.data_start = inv["data_start"]
        self.t = {x["name"]: x for x in inv["tensors"]}
        self.f = open(path, "rb")

    def _read(self, name, first_row, nrows):
        t = self.t[name]
        R = t["dims"][0]
        row_bytes = t["bytes"] // t["dims"][1]
        self.f.seek(self.data_start + t["offset"] + first_row * row_bytes)
        return self.f.read(nrows * row_bytes)

    def emb_rows(self, ids):
        t = self.t["token_embd.weight"]
        assert t["type"] == 23
        ids = np.asarray(ids)
        out = np.empty((len(ids), HIDDEN), np.float32)
        for i, r in enumerate(ids):
            out[i] = deq_iq4_xs(self._read("token_embd.weight", int(r), 1), 1)[0]
        return out

    def f32(self, name):
        t = self.t[name]
        assert t["type"] == 0
        self.f.seek(self.data_start + t["offset"])
        return np.frombuffer(self.f.read(t["bytes"]), np.float32).copy()

    def head_logits(self, x, chunk=8192):
        """x: (n,2304) -> (n,VOCAB) logits of the target head, IQ4_XS dequantised."""
        t = self.t["output.weight"]
        V = t["dims"][1]
        assert t["type"] == 23
        out = np.empty((x.shape[0], VOCAB), np.float32)
        for r0 in range(0, VOCAB, chunk):
            n = min(chunk, VOCAB - r0)
            W = deq_iq4_xs(self._read("output.weight", r0, n), n)
            out[:, r0:r0 + n] = x @ W.T
        return out


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------
def rms_norm(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def rope_tables(positions, theta=10000.0, dim=HDIM):
    inv = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    ang = np.asarray(positions, np.float64)[:, None] * inv[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return np.concatenate([-x2, x1], axis=-1)


def apply_rope(x, cos, sin):
    """x: (..., seq, hdim); cos/sin: (seq, hdim/2) already full-dim duplicated."""
    c = np.concatenate([cos, cos], axis=-1)[:, None, :]   # (seq,1,dim)
    s = np.concatenate([sin, sin], axis=-1)[:, None, :]
    return x * c + rotate_half(x) * s


def attn_mask(n_q, n_k, window=SWA):
    qp = n_k - n_q + np.arange(n_q)[:, None]
    kp = np.arange(n_k)[None, :]
    vis = np.abs(qp - kp) < window
    return vis  # (n_q, n_k) non-causal symmetric SWA


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


# --------------------------------------------------------------------------
# Draft model
# --------------------------------------------------------------------------
class Draft:
    def __init__(self, st, target):
        self.st = st
        self.tg = target
        self.fc = st.get("fc.weight")                       # (2304, 9216)
        self.hidden_norm = st.get("hidden_norm.weight")
        self.final_norm = st.get("norm.weight")
        self.tok_norm = target.f32("token_embd_norm.weight")
        self.prev_cb = st.hdr["candidate_selector.predecessor_codebook"]
        self.next_cb = st.hdr["candidate_selector.successor_codebook"]
        self.sel_proj = st.get("candidate_selector.hidden_projection.weight")  # (256,2304)

    # ---- borrowed embedding path (llama.cpp PR #33073) -------------------
    def embed(self, ids):
        e = self.tg.emb_rows(ids)
        return rms_norm(e, self.tok_norm)

    # ---- one decoder layer ----------------------------------------------
    def layer(self, i, x, ctx, ctx_pos, blk_pos, mask):
        p = f"layers.{i}."
        # ---- attention block
        r = x
        y = rms_norm(x, self.st.get(p + "input_layernorm.weight"))
        w_proj = self.st.get(p + "attention_conv.kernel_projection.weight")  # (576,2304)
        base = self.st.get(p + "attention_conv.base_kernel")                 # (2,2,2304)
        dyn = (y @ w_proj.T).reshape(len(y), 2, CONV_K, HIDDEN // CONV_G)
        y = grouped_conv(y, dyn[:, 0], base[0])
        q = (y @ self.st.get(p + "self_attn.q_proj.weight").T).reshape(len(y), NHEAD, HDIM)
        q = rms_norm(q, self.st.get(p + "self_attn.q_norm.weight"))
        kc = (ctx @ self.st.get(p + "self_attn.k_proj.weight").T).reshape(len(ctx), NKV, HDIM)
        vc = (ctx @ self.st.get(p + "self_attn.v_proj.weight").T).reshape(len(ctx), NKV, HDIM)
        kn = (y @ self.st.get(p + "self_attn.k_proj.weight").T).reshape(len(y), NKV, HDIM)
        vn = (y @ self.st.get(p + "self_attn.v_proj.weight").T).reshape(len(y), NKV, HDIM)
        k = np.concatenate([kc, kn], 0)
        v = np.concatenate([vc, vn], 0)
        k = rms_norm(k, self.st.get(p + "self_attn.k_norm.weight"))

        cos_q, sin_q = rope_tables(blk_pos)
        cos_k, sin_k = rope_tables(np.concatenate([ctx_pos, blk_pos]))
        q = apply_rope(q, cos_q, sin_q)                    # (nq,32,128)
        k = apply_rope(k, cos_k, sin_k)                    # (nk,8,128)
        k = np.repeat(k, NHEAD // NKV, axis=1)             # (nk,32,128)
        v = np.repeat(v, NHEAD // NKV, axis=1)
        scores = np.einsum("qhd,khd->hqk", q, k) * (HDIM ** -0.5)
        scores = np.where(mask[None], scores, -np.inf)
        a = softmax(scores)                                # (32,nq,nk)
        o = np.einsum("hqk,khd->qhd", a, v).reshape(len(y), NHEAD * HDIM)
        o = o @ self.st.get(p + "self_attn.o_proj.weight").T
        o = grouped_conv(o, dyn[:, 1], base[1])            # attention_conv.finish
        x = r + o

        # ---- mlp block
        r = x
        y = rms_norm(x, self.st.get(p + "post_attention_layernorm.weight"))
        w_proj = self.st.get(p + "mlp_conv.kernel_projection.weight")
        base = self.st.get(p + "mlp_conv.base_kernel")
        dyn = (y @ w_proj.T).reshape(len(y), 2, CONV_K, HIDDEN // CONV_G)
        y = grouped_conv(y, dyn[:, 0], base[0])
        g = y @ self.st.get(p + "mlp.gate_proj.weight").T
        u = y @ self.st.get(p + "mlp.up_proj.weight").T
        y = (g / (1.0 + np.exp(-np.clip(g, -80.0, 80.0)))) * u   # silu * up
        y = y @ self.st.get(p + "mlp.down_proj.weight").T
        y = grouped_conv(y, dyn[:, 1], base[1])            # mlp_conv.finish
        x = r + y
        return x

    def forward(self, taps, ctx_pos, block_ids, blk_pos, verbose=False):
        """taps: (ctx, 4, 2304) or (ctx, 9216). block_ids: (8,) anchor+masks."""
        n_ctx = taps.shape[0]
        h = taps.reshape(n_ctx, -1) if taps.ndim == 3 else taps
        ctx = self.fc @ h.T                                  # (2304, ctx)
        ctx = rms_norm(ctx.T, self.hidden_norm)
        x = self.embed(block_ids)                            # (8,2304)
        if verbose:
            print(f"  taps in            {taps.shape}  -> cat {h.shape}")
            print(f"  fc                 {h.shape} @ (9216,2304)^T -> {ctx.shape}")
            print(f"  embed(ids)         {x.shape}  (rmsnorm tok_norm)")
        mask = attn_mask(len(block_ids), n_ctx + len(block_ids))
        if verbose:
            print(f"  attn mask          {mask.shape}  visible/row min={mask.sum(1).min()} max={mask.sum(1).max()}")
        for i in range(NLAYER):
            x = self.layer(i, x, ctx, ctx_pos, blk_pos, mask)
            if verbose:
                print(f"  layer {i} out        {x.shape}  rms={np.sqrt((x**2).mean()):9.3f} "
                      f"max|x|={np.abs(x).max():11.1f}")
        x = rms_norm(x, self.final_norm)
        return x

    def logits(self, h):
        z = self.tg.head_logits(h)                           # (n,VOCAB)
        return SOFTCAP * np.tanh(z / SOFTCAP)

    def select(self, h, logits, anchor_id, verbose=True):
        n = h.shape[0]
        cand = np.argpartition(-logits, TOPK, axis=-1)[:, :TOPK]      # (n,16)
        unary = np.take_along_axis(logits, cand, axis=1)
        gate = h @ self.sel_proj.T                                     # (n,256)
        prev = int(anchor_id)
        path = []
        for pos in range(n):
            pv = self.st.rows("candidate_selector.predecessor_codebook", [prev])[0] * gate[pos]
            sc = self.st.rows("candidate_selector.successor_codebook", cand[pos]) @ pv + unary[pos]
            sc = SOFTCAP * np.tanh(sc / SOFTCAP)                       # after_correction
            j = int(np.argmax(sc))
            prev = int(cand[pos][j])
            path.append(prev)
            if verbose and pos < 3:
                print(f"  selector pos {pos}: unary_top={unary[pos][j]:+.3f} "
                      f"score={sc[j]:+.3f} cand[0]={int(cand[pos][0])} chosen={prev}")
        return np.array(path), cand


def grouped_conv(x, dyn, base):
    """x:(n,2304) dyn:(n,2,144) base:(2,2304); causal 2-tap grouped, within block only."""
    n = x.shape[0]
    g = HIDDEN // CONV_G
    blocks = x.reshape(n, g, CONV_G)
    out = np.zeros_like(blocks)
    for off in range(min(CONV_K, n)):
        vals = blocks if off == 0 else np.concatenate(
            [np.zeros((off, g, CONV_G), np.float32), blocks[:-off]], 0)
        w = (base[off].reshape(g, CONV_G) + dyn[:, off][:, :, None]).astype(np.float32)
        out += w * vals
    return out.reshape(n, HIDDEN)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def run_case(name, draft, rng, n_ctx, seed_anchor=None):
    log(f"=== {name} ===")
    taps = rng.standard_normal((n_ctx, len(TARGET_LAYERS), HIDDEN)).astype(np.float32) * 0.5
    anchor = int(seed_anchor if seed_anchor is not None else rng.integers(0, VOCAB))
    block_ids = np.array([anchor] + [MASK_ID] * (BLOCK - 1), dtype=np.int64)
    ctx_pos = np.arange(n_ctx)
    blk_pos = np.arange(n_ctx, n_ctx + BLOCK)
    t = time.time()
    h = draft.forward(taps, ctx_pos, block_ids, blk_pos, verbose=True)
    log(f"  draft hidden       {h.shape}  ({(time.time()-t)*1e3:.0f} ms)  rms={np.sqrt((h**2).mean()):.3f}")
    assert np.isfinite(h).all(), "non-finite draft hidden"
    lg = draft.logits(h[1:])                       # rows 1..7 only
    log(f"  logits (7 rows)    {lg.shape}   valid_vocab={VOCAB}")
    ids, cand = draft.select(h[1:], lg, anchor, verbose=True)
    print(f"  anchor={anchor} mask={MASK_ID} x{BLOCK-1}")
    print(f"  draft ids          {ids.tolist()}")
    print(f"  top-16 @ pos0      {sorted(cand[0].tolist())}")
    print(f"  logit stats        min={lg.min():+.3f} max={lg.max():+.3f} mean={lg.mean():+.3f}")
    return ids


def mask_selfcheck():
    m = attn_mask(8, 2108, SWA)
    row_sums = m.sum(1)
    # query at 2100..2107: symmetric |q-k| < 2048, so row 0 sees 2055 keys (53..2107),
    # the last row sees exactly 2048 (60..2107).
    assert row_sums[0] == 2055 and row_sums[-1] == 2048, row_sums
    assert not m[0, 52] and m[0, 53] and not m[-1, 59] and m[-1, 60]
    log(f"mask self-check OK: 8x2108, row sums {row_sums[0]}..{row_sums[-1]}")


def main():
    log("loading")
    st = ST(ST_PATH)
    log(f"safetensors: {len(st.hdr)} tensors, header {st.base} B")
    tg = Target(GGUF_PATH, GGUF_INV)
    d = Draft(st, tg)
    if "--no-embed-norm" in sys.argv:
        d.tok_norm = np.ones(HIDDEN, np.float32)
        log("embed norm DISABLED (generic HF reference convention)")
    else:
        log("embed norm ENABLED (llama.cpp PR #33073 Inkling convention)")
    log("draft ready")

    rng = np.random.default_rng(20261203)
    mask_selfcheck()
    a = run_case("A: 1 context position, 4 synthetic taps", d, rng, 1, seed_anchor=12345)
    if "--quick" not in sys.argv:
        b = run_case("B: 32-token synthetic sequence", d, rng, 32, seed_anchor=6789)
    log("done")


if __name__ == "__main__":
    main()
