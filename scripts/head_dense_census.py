#!/usr/bin/env python3
"""head_dense_census: exact per-token byte census for the m=1 token.

CPU only. Parses the GGUF tensor table and the engine's 48-visit schedule
(scripts/../rust-engine/src/bin/prefill-chain.rs make_visits) and reports what
one decode token reads, by term. No timing: the ms column is filled by
scripts/head-audit.ps1 / docs/head-dense-audit.md.

Terms match the engine's ablation names:
  attn_pre   q, k, v, rel, sink, gate, q_clip, convs, norm weights
  attn_kv    8 global visits x n_keys x 1280 B + 40 SWA x 1024 x 1280 B
  attn_post  attn_output (O)
  control    4 loop controls x 24 pass>0 visits (down/gain/forget/msg_query)
  router     ffn_gate_inp + exp_probs + scales (48 visits)
  experts    8 experts x (gate_up + down) x 48 visits
  densemix   mix/ffn-mix/hist/copies/norms activation traffic (estimate)
  head       output.weight + output_norm + res_query (once per token)
  embed      token_embd one row + x0 upload (once per token)

Usage: python scripts/head_dense_census.py [model.gguf] [--ctx 16384]
"""
import struct
import sys

MIB = 1024.0 * 1024.0
GIB = 1024.0 ** 3
GB = 1e9

TYPE_LAYOUT = {
    0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176),
    14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    19: (256, 50), 22: (256, 82), 23: (256, 136), 30: (1, 2),
    40: (64, 36), 42: (64, 18),
}
TYPE_NAME = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K",
             14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
             19: "IQ1_S", 22: "IQ2_S", 23: "IQ4_XS", 30: "BF16",
             40: "NVFP4", 42: "Q2_0"}


class R:
    def __init__(self, b):
        self.b = b
        self.o = 0

    def take(self, n):
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def s(self):
        n = self.u64()
        return self.take(n).decode("utf-8", "replace")


def skip_value(r, t):
    if t in (0, 1, 7):
        r.take(1)
    elif t in (2, 3):
        r.take(2)
    elif t in (4, 5, 6):
        r.take(4)
    elif t in (10, 11, 12):
        r.take(8)
    elif t == 8:
        r.s()
    elif t == 9:
        et = r.u32()
        n = r.u64()
        for _ in range(n):
            skip_value(r, et)
    else:
        raise SystemExit(f"bad meta type {t}")


def parse(path):
    b = open(path, "rb").read()
    r = R(b)
    if r.u32() != 0x46554747:
        raise SystemExit("not a GGUF")
    r.u32()
    nt = r.u64()
    nkv = r.u64()
    meta = {}
    for _ in range(nkv):
        key = r.s()
        t = r.u32()
        start = r.o
        # keep only a few scalar keys; skip the rest
        if t in (4, 5, 6):
            v = struct.unpack("<I" if t == 4 else "<i" if t == 5 else "<f", r.take(4))[0]
            meta[key] = v
        elif t == 0:
            meta[key] = r.take(1)[0]
        else:
            r.o = start
            skip_value(r, t)
    tensors = []
    for _ in range(nt):
        name = r.s()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        ty = r.u32()
        off = r.u64()
        tensors.append((name, dims, ty, off))
    return meta, tensors


def tbytes(dims, ty):
    eb, bb = TYPE_LAYOUT[ty]
    n = 1
    for d in dims:
        n *= d
    assert n % eb == 0, (dims, ty)
    return n // eb * bb


def main():
    path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") \
        else r"models\Inkling-2-Mini-UD-IQ2_XXS.gguf"
    ctx = 16384
    if "--ctx" in sys.argv:
        ctx = int(sys.argv[sys.argv.index("--ctx") + 1])
    meta, ts = parse(path)
    T = {n: (d, ty) for (n, d, ty, o) in ts}
    vocab = meta.get("inkling2_loop.vocab_size", 201024)
    unpadded = meta.get("inkling2_loop.vocab_size_unpadded", 200058)
    n_emb = meta.get("inkling2_loop.embedding_length", 2304)

    # schedule from make_visits(): 6 prelude (pass0) + 3x12 core + 6 postlude
    visits = []
    for il in range(6):
        visits.append((il, 0))
    for p in range(3):
        for il in range(6, 18):
            visits.append((il, p))
    for il in range(18, 24):
        visits.append((il, 0))
    assert len(visits) == 48

    def tb(name):
        d, ty = T[name]
        return tbytes(d, ty), ty

    terms = {}

    def add(term, nbytes, note=""):
        b, notes = terms.get(term, (0, set()))
        notes = set(notes)
        if note:
            notes.add(note)
        terms[term] = (b + nbytes, notes)

    # head and embedding
    hb, hty = tb("output.weight")
    add("head", hb, f"output.weight {TYPE_NAME[hty]} {hb/1e6:.1f} MB")
    add("head", tb("output_norm.weight")[0])
    add("head", tb("output_res_query.weight")[0])
    row_bytes = T["token_embd.weight"][0][0] // 256 * 136
    add("embed", row_bytes, f"1 row gather {row_bytes} B")
    add("embed", n_emb * 4, "x0 upload 9216 B")

    # per-visit weight classes
    for (il, p) in visits:
        pre = f"blk.{il}."
        # attention pre: q/k/v/rel/sink/gate + norms/clips/convs
        names = ["attn_q.weight", "attn_k.weight", "attn_v.weight",
                 "attn_rel.weight", "attn_sink_proj.weight", "attn_gate.weight",
                 "attn_norm.weight", "attn_q_inp_norm.weight",
                 "attn_k_inp_norm.weight", "attn_v_inp_norm.weight",
                 "attn_q_clip.weight", "attn_rel_clip.weight", "attn_rel_bias.weight",
                 "attn_k_conv.weight", "attn_v_conv.weight", "attn_post_conv.weight",
                 "attn_res_query.weight", "attn_k_conv_proj.weight", "attn_v_conv_proj.weight"]
        for nm in names:
            if pre + nm in T:
                add("attn_pre", tb(pre + nm)[0], nm)
        add("attn_post", tb(pre + "attn_output.weight")[0], "attn_output.weight")
        # ffn dense: router + exp scales/bias + norms/post
        for nm in ["ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_up_exps.scale",
                   "ffn_down_exps.scale", "ffn_norm.weight", "ffn_res_query.weight",
                   "ffn_post_conv.weight"]:
            if pre + nm in T:
                add("router", tb(pre + nm)[0], nm)
        # experts: 8 of 128 for both tensors
        for nm in ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"]:
            if pre + nm in T:
                d, ty = T[pre + nm]
                per = tbytes(d[:2], ty)  # first two dims = one expert
                add("experts", 8 * per, f"{nm} 8/128 x {per/1e6:.3f} MB")
        # loop control, only pass>0 visits
        if p > 0 and pre + "loop_msg_query.weight" in T:
            for c in ["q", "k", "v", "ffn"]:
                for nm in [f"loop_{c}_ctrl_down.weight", f"loop_{c}_ctrl_gain.weight",
                           f"loop_{c}_ctrl_forget.weight"]:
                    add("control", tb(pre + nm)[0], nm)
            add("control", tb(pre + "loop_msg_query.weight")[0])

    # KV read: 8 global visits (2 shared slots read 3x) + 40 SWA x 1024
    kv_bpk = 2 * 8 * 4 * 20  # engine q4 block: 20 B / 32 values, K+V, 8 KV heads, hd 128
    kv_global = 8 * ctx * kv_bpk
    kv_swa = 40 * 1024 * kv_bpk
    add("attn_kv", kv_global + kv_swa,
        f"8x{ctx} global + 40x1024 SWA x {kv_bpk} B/key")

    # activation traffic: conservative estimate. 48 visits x (mix in 2-6 states +
    # out, 3 norms, q/k/v/rel/sink/gate outputs, convs, post, ffn post) = 24 x 9216 B
    # + head logits write/softcap/argmax (0.8 MB x 3) + copy_pre/post 2.1 MB measured.
    act_visit = 24 * 9216
    act = 48 * act_visit + 3 * unpadded * 4 + 2_100_000
    add("activations", act, "24 x 9216 B/visit + 3 x logits + 2.1 MB copies")

    total = sum(v[0] for v in terms.values())
    print(f"== head/dense census: {path} ==")
    print(f"vocab {vocab} (unpadded {unpadded}), n_emb {n_emb}, ctx {ctx}")
    print(f"{'term':<14} {'bytes':>14} {'MB':>10} {'GB':>8} {'share':>7}  detail")
    print("-" * 110)
    for k in ["attn_kv", "attn_pre", "attn_post", "control", "router", "experts",
              "head", "embed", "activations"]:
        b, notes = terms[k]
        note = "; ".join(sorted(notes))[:60]
        print(f"{k:<14} {b:>14} {b/MIB:>10.2f} {b/GB:>8.4f} {100*b/total:>6.1f}%  {note}")
    print("-" * 110)
    print(f"{'TOTAL':<14} {total:>14} {total/MIB:>10.2f} {total/GB:>8.4f}")
    weights = sum(terms[k][0] for k in ["attn_pre", "attn_post", "control",
                                        "router", "experts", "head"])
    print(f"weights only: {weights/GB:.4f} GB/token "
          f"(plan-50 says 2.811 GB: attn 1.244 + ctrl 0.341 + dense 0.059 + experts 0.920 + head 0.246)")
    for k, plan in [("attn_pre", None), ("control", 0.341), ("router", 0.059),
                    ("experts", 0.920), ("head", 0.246)]:
        print(f"  {k:<10} {terms[k][0]/GB:.4f} GB")
    print(f"  attn total {((terms['attn_pre'][0]+terms['attn_post'][0])/GB):.4f} GB")


if __name__ == "__main__":
    main()
