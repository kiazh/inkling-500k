"""Tensor-by-tensor byte verification for PTQ routes B and C.

CPU only: reads GGUF headers (tensor tables), never tensor payloads, so it cannot
disturb a GPU job and takes seconds.

Why this exists: docs/ptq-2026.md quotes 1.887 GB/token (route B) and 1.890
(route C) from a *nominal* model in which every attention matmul is one type.
docs/ptq-build.md measured 1.921 and 1.850 on the files that were actually built.
Both are right about different objects. This script separates them:

  nominal  = every one of the 120 attention matmuls at one type (the plan number)
  actual   = the type llama-quantize really emitted, read from the surviving
             donor GGUFs, plus the real visit-weighted bytes

and it checks the actual column against the census JSON that ptq_census.py wrote
on the built files (which were deleted after measurement to reclaim 32 GB).

Usage:
    python scripts/ptq_routes.py \
        --baseline models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
        --donor B=results/raw/ptq-build/donor-B.gguf \
        --donor C=results/raw/ptq-build/donor-C.gguf \
        --census B=results/raw/ptq-build/census-inkling-ptqB.json \
        --census C=results/raw/ptq-build/census-inkling-ptqC.json \
        --out results/raw/ptq-routes

Outputs (under --out):
    byte-table-<arm>.tsv     one row per tensor: type, bytes, visits, bytes/token
    summary.txt              per-term store / bytes-per-token / bpw, and the
                             nominal-vs-actual delta with its cause
    verify.txt               actual totals vs census JSON, byte for byte
"""

import argparse
import collections
import json
import os
import re
import struct

# ggml type id -> (name, weights per block, bytes per block).
# Same table as scripts/ptq_census.py, plus the ids that matter for the routes.
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    40: ("NVFP4", 64, 36), 42: ("Q2_0", 64, 18),
}
TYPE_ID = {v[0]: k for k, v in TYPES.items()}

ATTN_MATMUL = re.compile(r"^blk\.\d+\.attn_(q|k|v|output|gate)\.weight$")
CTRL = re.compile(r"^blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|forget|gain)\.weight$")
HEAD = re.compile(r"^output\.weight$")

# The visit model is the shipped one (docs/ptq-2026.md section 0, and
# scripts/ptq_census.py): loop.start=6, loop.end=18, loop.count=3, so blk.6..17
# are read 3x per token and every other block 1x. Experts are read 8 of 128 per
# visit; token_embd is not read at decode.
LOOP_LO, LOOP_HI, LOOP_COUNT = 6, 17, 3
EXPERTS_READ, EXPERTS_TOTAL = 8, 128
BW_GBS = 140.0  # measured cold plateau, docs/weight-path.md 5.5 (139.5-141.4)


class Reader:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def string(self):
        return self.f.read(self.u64()).decode("utf-8", "replace")

    def skip(self, t):
        if t == 8:
            self.string()
        elif t == 9:
            et, n = self.u32(), self.u64()
            for _ in range(n):
                self.skip(et)
        else:
            size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                    10: 8, 11: 8, 12: 8}.get(t)
            if size is None:
                raise ValueError(f"unknown metadata type {t}")
            self.f.read(size)


def load_table(path):
    """Return [(name, dims, ggml_type)] from a GGUF header only."""
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        f.read(4)  # version
        n_tensors, n_kv = r.u64(), r.u64()
        for _ in range(n_kv):
            r.string()
            r.skip(r.u32())
        out = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tt = r.u32()
            r.u64()  # data offset, not needed
            out.append((name, dims, tt))
    return out


def n_elements(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def nbytes(n, tt):
    if tt not in TYPES:
        raise SystemExit(f"unhandled ggml type {tt}")
    _, w, b = TYPES[tt]
    if n % w:
        raise SystemExit(f"type {tt}: {n} elements is not a whole number of {w}-blocks")
    return n // w * b


def layer_of(name):
    return int(name.split(".")[1]) if name.startswith("blk.") else None


def visits(name):
    l = layer_of(name)
    return LOOP_COUNT if (l is not None and LOOP_LO <= l <= LOOP_HI) else 1


def category(name):
    if "exps" in name:
        return "experts"
    if name in ("output.weight", "token_embd.weight"):
        return "head"
    if "attn" in name:
        return "attn"
    if "loop" in name or "control" in name:
        return "loop"
    if "ffn" in name:
        return "ffn"
    return "other"


def build_rows(baseline, type_override):
    """type_override: name -> ggml_type. Every other tensor keeps baseline type."""
    rows = []
    for name, dims, bt in baseline:
        tt = type_override.get(name, bt)
        n = n_elements(dims)
        b = nbytes(n, tt)
        cat = category(name)
        v = visits(name)
        if cat == "experts":
            per_tok = b * (EXPERTS_READ / EXPERTS_TOTAL) * v
        elif cat == "head":
            per_tok = b if name == "output.weight" else 0
        else:
            per_tok = b * v
        rows.append(dict(name=name, dims=dims, type=tt, type_name=TYPES[tt][0],
                         params=n, bytes=b, visits=v, category=cat,
                         bytes_per_token=per_tok))
    return rows


def summarise(rows):
    store = collections.defaultdict(int)
    per_tok = collections.defaultdict(float)
    params = collections.defaultdict(int)
    by_type = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        store[r["category"]] += r["bytes"]
        per_tok[r["category"]] += r["bytes_per_token"]
        params[r["category"]] += r["params"]
        by_type[r["type_name"]][0] += r["params"]
        by_type[r["type_name"]][1] += r["bytes"]
    order = ["attn", "loop", "ffn", "experts", "head", "other"]
    return dict(
        store={c: store[c] for c in order},
        per_token={c: per_tok[c] for c in order},
        params={c: params[c] for c in order},
        by_type={k: tuple(v) for k, v in by_type.items()},
        total_store=sum(store.values()),
        total_per_token=sum(per_tok.values()),
        total_params=sum(params.values()),
    )


def bpw(nbytes_, params):
    return 8.0 * nbytes_ / params if params else 0.0


DENSE = re.compile(r"^blk\.\d+\.ffn_(gate_inp|norm|post_conv|res_query)\.weight$")
GROUPS = [
    ("attn_matmul", lambda n: bool(ATTN_MATMUL.match(n))),
    ("attn_vec", lambda n: ".attn" in n),
    ("head_out", lambda n: n == "output.weight"),
    ("token_embd", lambda n: n == "token_embd.weight"),
    ("loop_ctrl", lambda n: bool(CTRL.match(n))),
    ("loop_msg", lambda n: n.endswith("loop_msg_query.weight")),
    ("dense_ffn", lambda n: bool(DENSE.match(n))),
    ("experts", lambda n: "exps" in n),
]


def group_of(name):
    for g, test in GROUPS:
        if test(name):
            return g
    return "other"


def group_summary(rows):
    out = collections.defaultdict(lambda: [0, 0.0])
    for r in rows:
        g = group_of(r["name"])
        out[g][0] += r["bytes"]
        out[g][1] += r["bytes_per_token"]
    return out


def fmt_groups(gs, order):
    out = [f"{'group':11s} {'store GB':>9s} {'GB/token':>9s}"]
    for g in order:
        if g not in gs:
            continue
        out.append(f"{g:11s} {gs[g][0]/1e9:9.3f} {gs[g][1]/1e9:9.3f}")
    return "\n".join(out)



def tsv(rows, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("name\tdims\ttype\tparams\tbytes\tvisits\tbytes_per_token\tcategory\n")
        for r in rows:
            f.write("%s\t%s\t%s\t%d\t%d\t%d\t%d\t%s\n" % (
                r["name"], "x".join(str(d) for d in r["dims"]), r["type_name"],
                r["params"], r["bytes"], r["visits"],
                int(round(r["bytes_per_token"])), r["category"]))


def fmt_terms(s, label):
    out = [f"== {label} ==",
           f"{'term':9s} {'params B':>9s} {'store GB':>9s} {'bpw':>6s} "
           f"{'GB/token':>9s} {'ms@140':>7s}"]
    for c in ["attn", "loop", "ffn", "experts", "head", "other"]:
        if not s["store"][c]:
            continue
        out.append(f"{c:9s} {s['params'][c]/1e9:9.2f} {s['store'][c]/1e9:9.3f} "
                   f"{bpw(s['store'][c], s['params'][c]):6.2f} "
                   f"{s['per_token'][c]/1e9:9.3f} "
                   f"{s['per_token'][c]/1e9/BW_GBS*1000:7.2f}")
    out.append(f"{'TOTAL':9s} {s['total_params']/1e9:9.2f} "
               f"{s['total_store']/1e9:9.3f} "
               f"{bpw(s['total_store'], s['total_params']):6.2f} "
               f"{s['total_per_token']/1e9:9.3f} "
               f"{s['total_per_token']/1e9/BW_GBS*1000:7.2f}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--donor", action="append", default=[],
                    help="NAME=path.gguf of the quantized attention+head subset")
    ap.add_argument("--census", action="append", default=[],
                    help="NAME=census.json written by ptq_census.py on the built file")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    baseline = load_table(args.baseline)
    base_rows = build_rows(baseline, {})
    base = summarise(base_rows)
    tsv(base_rows, os.path.join(args.out, "byte-table-base.tsv"))

    lines = [fmt_terms(base, "baseline (shipped IQ2_XXS)"), ""]

    # ---- nominal models: the arithmetic docs/ptq-2026.md quotes -------------
    nominal = {
        # route B in docs/ptq-2026.md row 3 (attention IQ3_S + head IQ3_XXS)
        "B": {"attn": "IQ3_S", "head": "IQ3_XXS"},
        # route C in docs/ptq-2026.md row 4 (attention IQ3_XXS, head untouched)
        "C": {"attn": "IQ3_XXS", "head": None},
        # the file ptq-build actually built for C: head cut included
        "C-head": {"attn": "IQ3_XXS", "head": "IQ3_XXS"},
    }
    nominal_s = {}
    arm_rows = {"base": base_rows}
    for arm, spec in nominal.items():
        ov = {}
        for name, dims, tt in baseline:
            if ATTN_MATMUL.match(name):
                ov[name] = TYPE_ID[spec["attn"]]
            elif HEAD.match(name) and spec["head"]:
                ov[name] = TYPE_ID[spec["head"]]
            elif CTRL.match(name):
                ov[name] = TYPE_ID["F16"]
        rows = build_rows(baseline, ov)
        nominal_s[arm] = summarise(rows)
        arm_rows[f"nominal-{arm}"] = rows
        tsv(rows, os.path.join(args.out, f"byte-table-nominal-{arm}.tsv"))
        lines.append(fmt_terms(nominal_s[arm], f"nominal {arm} (uniform attn type)"))
        lines.append("")

    # ---- actual models: the types llama-quantize emitted -------------------
    donors = {}
    for spec in args.donor:
        arm, path = spec.split("=", 1)
        donors[arm] = {n: t for n, _, t in load_table(path)}

    actual_s = {}
    for arm, dmap in donors.items():
        ov = dict(dmap)
        for name, dims, tt in baseline:
            if CTRL.match(name):
                ov[name] = TYPE_ID["F16"]
        rows = build_rows(baseline, ov)
        actual_s[arm] = summarise(rows)
        arm_rows[f"actual-{arm}"] = rows
        tsv(rows, os.path.join(args.out, f"byte-table-{arm}.tsv"))
        lines.append(fmt_terms(actual_s[arm], f"actual {arm} (donor types as emitted)"))
        lines.append("")

        # attention-only variant: the same attention recipe with the head left
        # at IQ4_XS. This is docs/ptq-2026.md route C (head untouched) and
        # ptq-build's Cn arm.
        ov2 = dict(dmap)
        ov2.pop("output.weight", None)
        for name, dims, tt in baseline:
            if CTRL.match(name):
                ov2[name] = TYPE_ID["F16"]
        rows2 = build_rows(baseline, ov2)
        actual_s[arm + "-attnonly"] = summarise(rows2)
        arm_rows[f"actual-{arm}-attnonly"] = rows2
        tsv(rows2, os.path.join(args.out, f"byte-table-{arm}-attnonly.tsv"))
        lines.append(fmt_terms(actual_s[arm + "-attnonly"],
                               f"actual {arm} attention only (head IQ4_XS)"))
        lines.append("")

        # per-type breakdown of the attention term: the recipe, not the request
        attn_types = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            if r["category"] == "attn":
                attn_types[r["type_name"]][0] += r["params"]
                attn_types[r["type_name"]][1] += r["bytes"]
        lines.append(f"  attention by type, {arm}:")
        for tn, (p, b) in sorted(attn_types.items(), key=lambda kv: -kv[1][1]):
            lines.append(f"    {tn:9s} params={p/1e9:6.3f}B bytes={b/1e6:8.1f} MB "
                         f"eff_bpw={bpw(b, p):5.2f}")
        lines.append("")

        # where the nominal number went
        if arm in nominal_s:
            d = (actual_s[arm]["total_per_token"] - nominal_s[arm]["total_per_token"]) / 1e9
            lines.append(f"  actual {arm} - nominal {arm} = {d:+.3f} GB/token")
            for c in ["attn", "head", "loop", "ffn", "experts"]:
                dd = (actual_s[arm]["per_token"][c] - nominal_s[arm]["per_token"][c]) / 1e9
                if abs(dd) > 1e-6:
                    lines.append(f"    {c:8s} {dd:+.3f} GB/token")
            lines.append("")

    # ---- per-tensor-group table --------------------------------------------
    gorder = ["attn_matmul", "attn_vec", "head_out", "token_embd", "loop_ctrl",
              "loop_msg", "dense_ffn", "experts", "other"]
    with open(os.path.join(args.out, "groups.tsv"), "w", encoding="utf-8",
              newline="\n") as gf:
        gf.write("arm\tgroup\tstore_bytes\tbytes_per_token\n")
        for label, rows in arm_rows.items():
            gs = group_summary(rows)
            for g in gorder:
                if g in gs:
                    gf.write(f"{label}\t{g}\t{gs[g][0]}\t{int(round(gs[g][1]))}\n")
    lines.append("== bytes by tensor group (store GB / GB per token) ==")
    for label in ["base"] + [f"nominal-{a}" for a in nominal] + \
                 [k for k in arm_rows if k.startswith("actual-")]:
        lines.append(f"-- {label}")
        lines.append(fmt_groups(group_summary(arm_rows[label]), gorder))
    lines.append("")

    # ---- attention split: loop layers are read 3x, so they own most bytes ---
    lines.append("== attention bytes/token by visit count (baseline types) ==")
    split = collections.defaultdict(int)
    for r in base_rows:
        if r["category"] == "attn":
            split["loop" if r["visits"] == LOOP_COUNT else "outer"] += r["bytes_per_token"]
    tot = sum(split.values())
    for k, v in split.items():
        lines.append(f"  {k:6s} {v/1e9:7.3f} GB/token  ({100*v/tot:5.1f}%)")
    lines.append(f"  ratio loop:outer = {split['loop']/split['outer']:.2f}x")
    lines.append("")

    # ---- the model docs/ptq-2026.md actually used ---------------------------
    # Its rows 3-4 apply one bpw to the WHOLE attention term and use a flat 2.0
    # visits. Both are approximations; this prints them and the two error terms.
    attn_params = base["params"]["attn"]
    lines.append("== doc model (ptq-2026 rows 3-4): uniform bpw over all attention "
                 "params, flat 2.0 visits ==")
    for arm, abpw, hb in (("B", 3.4375, 3.0625), ("C", 3.0625, 4.25)):
        a = attn_params * abpw / 8 * 2.0
        h = 926318592 // 2 * hb / 8
        tot_doc = (a + base["per_token"]["loop"] * 0.5 + base["per_token"]["ffn"]
                   + base["per_token"]["experts"] + h)
        lines.append(f"  {arm}: attn {a/1e9:.3f} + loop {base['per_token']['loop']*0.5/1e9:.3f}"
                     f" + ffn {base['per_token']['ffn']/1e9:.3f} + experts "
                     f"{base['per_token']['experts']/1e9:.3f} + head {h/1e9:.3f} "
                     f"= {tot_doc/1e9:.3f} GB/token")
    lines.append("")

    for arm in actual_s:
        a_s = actual_s[arm]["total_per_token"]
        save = base["total_per_token"] - a_s
        lines.append(f"  {arm:16s} {a_s/1e9:6.3f} GB/token  saves {save/1e9:5.3f} GB "
                     f"= {save/1e9/BW_GBS*1000:5.2f} ms  -> {BW_GBS/(a_s/1e9):5.1f} tok/s "
                     f"(weights only, zero KV/overhead)")
    lines.append("")

    # ---- verify actual totals against the census JSON ----------------------
    verify = ["census check (pts: actual table vs census JSON on the built file)"]
    ok = True
    for spec in args.census:
        arm, path = spec.split("=", 1)
        if arm not in actual_s:
            verify.append(f"{arm}: SKIP (no donor given)")
            continue
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        s = actual_s[arm]
        rows = [
            ("store_gb", s["total_store"] / 1e9, c["store_gb"], 1e-9),
            ("gb_per_token", s["total_per_token"] / 1e9, c["gb_per_token"], 1e-9),
            ("params", s["total_params"], c["params"], 0.0),
        ]
        for term in ["attn", "loop", "ffn", "experts", "head", "other"]:
            rows.append((f"{term}.store_gb", s["store"][term] / 1e9,
                         c["terms"][term]["store_gb"], 1e-9))
            rows.append((f"{term}.gb_per_token", s["per_token"][term] / 1e9,
                         c["terms"][term]["gb_per_token"], 1e-9))
        for key, mine, theirs, tol in rows:
            good = abs(mine - theirs) <= tol
            ok &= good
            verify.append(f"{'PASS' if good else 'FAIL'} {arm} {key:22s} "
                          f"table={mine:.9f} census={theirs:.9f}")
        verify.append("")
    verify.append("ALL PASS" if ok else "MISMATCH")
    lines.extend(verify)

    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    with open(os.path.join(args.out, "verify.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(verify) + "\n")
    print(text)


if __name__ == "__main__":
    main()
