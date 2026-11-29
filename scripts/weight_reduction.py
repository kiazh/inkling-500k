#!/usr/bin/env python3
"""Offline weight-reduction analysis for docs/weight-reduction.md.

Inputs (all local, no GPU):
  models/Inkling-2-Mini-UD-IQ2_XXS.gguf   tensor table (dims, type, offsets)
  results/raw/gguf-tensors.txt            cached dump (fallback parser)
  results/raw/loop-bytes.txt              exact per-layer bytes / visits
  results/raw/moe-cache-tune-32k/run-640-0.trace   MCT1 MoE trace, 316 tokens

Outputs:
  results/raw/weight-reduction/summary.json
  results/raw/weight-reduction/experts.csv          per (layer, expert) counts
  results/raw/weight-reduction/layers.csv           per-layer traffic / prune exposure
  results/raw/weight-reduction/prune.csv            prune scenarios
  results/raw/weight-reduction/head.csv             head / candidate-list / hierarchy
  results/raw/weight-reduction/loop.csv             1/2/3-pass byte + time model
  results/raw/weight-reduction/student.csv          distilled student budgets
  results/raw/weight-reduction/report.txt

The trace has 14 physical layers (0-13). For the full 24-layer model the same
transplant as scripts/expert_prefetch_sim.py is used:
  layers 14-17 <- sequences of 10-13 (core, 3 visits)
  layers 18-23 <- sequences of 0-5  (outer, 1 visit)
Only per-layer routing is transplanted; cross-layer correlation is not used, so
per-layer prune statistics are valid and token-level joint statistics are not.

No 50 or 100 tok/s claim is made. All tok/s numbers are byte/bandwidth models.
"""
import collections
import csv
import json
import os
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GGUF = os.path.join(ROOT, "models", "Inkling-2-Mini-UD-IQ2_XXS.gguf")
TRACE = os.path.join(ROOT, "results", "raw", "moe-cache-tune-32k", "run-640-0.trace")
LOOP = os.path.join(ROOT, "results", "raw", "loop-bytes.txt")
OUT = os.path.join(ROOT, "results", "raw", "weight-reduction")
MiB = 1024.0 * 1024.0

# Measured device rates (docs/MASTER-HANDOFF.md).
BW_ATTN = 255.0     # GB/s, q4 KV attention pattern
BW_STREAM = 312.0   # GB/s, q4 KV sequential stream ceiling
HEAD_GBPS = 91.0    # GB/s, in-graph head (M14: 246 MB in 2.74 ms)
HEAD_KERNEL_GBPS = 40.0 * 1.073741824  # 40 GiB/s measured kernel = 42.9 GB/s

# Handoff sparse-KV union results (docs/MASTER-HANDOFF.md 0d, read-sparse.md).
UNION_10 = 0.2306   # q2 10%/head union fraction, 4.44% mean error
UNION_25 = 0.4936   # per-head exact 25% union, 1.22% union error
UNION_5 = 0.2025    # per-KV 5% allocation union (read-sparse.md)
UNION_5_1BIT = 0.2734  # optimistic 1-bit selector at the 5% allocation

VISITS = {il: (3 if 6 <= il <= 17 else 1) for il in range(24)}


def gguf_tensors():
    """Return [(name, dims, type, offset, nbytes)] from the real GGUF."""
    f = open(GGUF, "rb")
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    assert ver == 3, ver
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    types = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
             7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def rd_str():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rd_val(t):
        if t == 8:
            return rd_str()
        if t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [rd_val(et) for _ in range(n)]
        fmt = types[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    for _ in range(n_kv):
        rd_str()
        rd_val(struct.unpack("<I", f.read(4))[0])

    tens = []
    for _ in range(n_tensors):
        name = rd_str()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        t = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        tens.append([name, dims, t, off])
    pos = f.tell()
    pos = (pos + 31) // 32 * 32
    fsize = os.path.getsize(GGUF)
    tens.sort(key=lambda x: x[3])
    out = []
    for i, (name, dims, t, off) in enumerate(tens):
        if i + 1 < len(tens):
            nb = tens[i + 1][3] - off
        else:
            nb = fsize - pos - off
        out.append((name, dims, t, off, nb))
    return out


def loop_layers():
    """Per-layer MiB: total, attn, exps_all, exps_act, ffn, loop; and visits."""
    rows = {}
    for line in open(LOOP):
        p = line.split()
        if len(p) == 9 and p[0].isdigit():
            il = int(p[0])
            rows[il] = dict(visits=int(p[1]), total_MiB=float(p[2]),
                            attn_MiB=float(p[3]), exps_all_MiB=float(p[4]),
                            exps_act_MiB=float(p[5]), ffn_MiB=float(p[6]),
                            loop_MiB=float(p[7]), active_MiB=float(p[8]))
    return rows


def load_trace():
    b = open(TRACE, "rb").read()
    assert b[:4] == b"MCT1"
    o = 4

    def u32():
        nonlocal o
        v = struct.unpack_from("<I", b, o)[0]
        o += 4
        return v

    n_layer, n_used, n_groups = u32(), u32(), u32()
    for _ in range(n_groups):
        u32()
        u32()
        nly = u32()
        for _ in range(nly):
            u32()
        o += 8 * 5
        nt = u32()
        o += 8 * nt
    recs = []
    while o + 12 <= len(b):
        il, nu, nids = struct.unpack_from("<iii", b, o)
        if nids < 0 or o + 12 + 4 * nids > len(b):
            break
        ids = struct.unpack_from("<%di" % nids, b, o + 12)
        o += 12 + 4 * nids
        recs.append((il, ids))
    return n_layer, n_used, recs


def split_steps(recs):
    steps, cur = [], []
    for r in recs:
        if cur and r[0] < cur[-1][0]:
            steps.append(cur)
            cur = []
        cur.append(r)
    if cur:
        steps.append(cur)
    return steps


def phys(slot):
    if slot < 24:
        return slot
    if slot < 36:
        return slot - 18
    return slot - 30


def pass_no(slot):
    return 0 if slot < 24 else (1 if slot < 36 else 2)


# ---------------------------------------------------------------- trace model
def build_stream():
    """Full 48-visit per-token stream as [(layer, pass, ids)] with transplants."""
    n_layer, n_used, recs = load_trace()
    steps = split_steps(recs)
    clean = [s for s in steps[2:-1] if len(s) == 30 and all(len(x[1]) == 8 for x in s)]
    src = collections.defaultdict(list)  # (layer,pass) -> list of id tuples
    for step in clean:
        for slot, ids in step:
            src[(phys(slot), pass_no(slot))].append(tuple(ids))
    # per physical layer, ordered per-token visit list
    per_layer = collections.defaultdict(list)
    for (il, p), seqs in src.items():
        per_layer[il].append(seqs)  # [pass][token]
    # fill missing layers
    for il in range(14, 18):
        per_layer[il] = per_layer[il - 4]
    for il in range(18, 24):
        per_layer[il] = per_layer[il - 18]
    n_tok = len(clean)
    stream = []
    for t in range(n_tok):
        toks = []
        for il in range(0, 6):
            toks.append((il, 0, per_layer[il][0][t]))
        for p in range(3):
            for il in range(6, 18):
                toks.append((il, p, per_layer[il][p][t]))
        for il in range(18, 24):
            toks.append((il, 0, per_layer[il][0][t]))
        stream.append(toks)
    assert all(len(s) == 48 for s in stream)
    return n_tok, stream, per_layer


def main():
    os.makedirs(OUT, exist_ok=True)
    layers = loop_layers()
    expert_bytes = {il: layers[il]["exps_all_MiB"] * MiB / 128 for il in range(24)}
    n_tok, stream, per_layer = build_stream()
    total_visits = n_tok * 48
    total_selections = total_visits * 8

    # ---------------------------------------------------- GGUF parameter table
    tens = gguf_tensors()
    total_params = 0
    active_params = 0.0
    total_bytes = 0
    active_bytes_gguf = 0.0
    by_cat = collections.Counter()
    by_cat_active = collections.Counter()
    for name, dims, t, off, nb in tens:
        n = 1
        for d in dims:
            n *= d
        total_params += n
        total_bytes += nb
        is_expert = "exps.weight" in name
        frac = 8.0 / 128.0 if is_expert else 1.0
        active_params += n * frac
        active_bytes_gguf += nb * frac
        if is_expert:
            cat = "experts"
        elif name.startswith("blk."):
            rest = name.split(".", 2)[2]
            if rest.startswith("loop_"):
                cat = "loop_ctrl"
            elif rest.startswith(("ffn_gate_inp", "exp_probs", "ffn_norm")):
                cat = "ffn_dense"
            else:
                cat = "attn"
        else:
            cat = "global"
        by_cat[cat] += nb
        by_cat_active[cat] += nb * frac
    bpw_total = total_bytes * 8.0 / total_params
    bpw_active = active_bytes_gguf * 8.0 / active_params

    # bytes per token from the exact visit accounting (loop-bytes.txt)
    weights_per_token_MB = sum(
        layers[il]["attn_MiB"] * VISITS[il] + layers[il]["exps_act_MiB"] * VISITS[il]
        + layers[il]["ffn_MiB"] * VISITS[il] + layers[il]["loop_MiB"] * VISITS[il]
        for il in range(24)) * MiB / 1e6
    weights_per_token_MB += layers[0]["total_MiB"] * 0  # head handled below
    head_MB = 246.05
    weights_per_token_MB += head_MB

    # ------------------------------------------------------ expert activation
    counts = collections.Counter()   # (layer, expert) -> selections
    rank_counts = collections.defaultdict(collections.Counter)  # (layer,expert) -> rank hist
    layer_sel = collections.Counter()
    layer_visits_affected = collections.Counter()
    for toks in stream:
        for il, p, ids in toks:
            assert len(ids) == 8
            for r, e in enumerate(ids):
                counts[(il, int(e))] += 1
                rank_counts[(il, int(e))][r] += 1
                layer_sel[il] += 1

    # per-layer table
    dense_ffn_MB = (2304 * 2304 * 2 + 2304 * 1152) * 4.5 / 8 / 1e6  # one dense FFN at 4.5 bpw
    layer_rows = []
    for il in range(24):
        v = VISITS[il]
        sel = layer_sel[il]
        nz = sum(1 for e in range(128) if counts[(il, e)] > 0)
        srt = sorted((counts[(il, e)] for e in range(128)), reverse=True)
        top8 = sum(srt[:8]) / sel
        top32 = sum(srt[:32]) / sel
        top64 = sum(srt[:64]) / sel
        act_mb = layers[il]["exps_act_MiB"]
        layer_rows.append(dict(
            layer=il, visits=v, distinct=nz,
            expert_MiB=expert_bytes[il] / MiB,
            selections=sel,
            share_of_selections=sel / total_selections,
            share_of_expert_bytes=(layers[il]["exps_act_MiB"] * v) /
                                  sum(layers[j]["exps_act_MiB"] * VISITS[j] for j in range(24)),
            top8=top8, top32=top32, top64=top64,
            bytes_per_token_MB=act_mb * v * MiB / 1e6,
            dense_fallback_MB=dense_ffn_MB,
            dense_fallback_saving_MB=(act_mb - dense_ffn_MB) * v * MiB / 1e6,
        ))

    # ------------------------------------------------------------ prune plans
    def eval_plan(name, pruned, kind):
        removed_mb = sum(expert_bytes[il] for (il, e) in pruned) / 1e6
        sel_removed = sum(counts[p] for p in pruned)
        share = sel_removed / total_selections
        # visits with at least one pruned expert
        visits_hit = 0
        survivors = []
        rank_hist = collections.Counter()
        for toks in stream:
            for il, p, ids in toks:
                hit = 0
                for r, e in enumerate(ids):
                    if (il, int(e)) in pruned:
                        hit += 1
                        rank_hist[r] += 1
                if hit:
                    visits_hit += 1
                survivors.append(8 - hit)
        survivors.sort()
        n = len(survivors)
        return dict(
            name=name, kind=kind, pruned_entries=len(pruned),
            removed_MB=removed_mb,
            store_after_MB=sum(layers[il]["exps_all_MiB"] for il in range(24)) * MiB / 1e6 - removed_mb,
            selection_share_removed=share,
            visits_with_a_pruned_expert=visits_hit / total_visits,
            visits_untouched=1.0 - visits_hit / total_visits,
            mean_survivors_of_top8=sum(survivors) / n,
            visits_ge6_survivors=sum(1 for s in survivors if s >= 6) / n,
            visits_ge4_survivors=sum(1 for s in survivors if s >= 4) / n,
            rank_hist={str(k): v for k, v in sorted(rank_hist.items())},
            core_entries=sum(1 for (il, e) in pruned if il in range(6, 18)),
            outer_entries=sum(1 for (il, e) in pruned if il not in range(6, 18)),
            layer_hist={str(il): sum(1 for (l, e) in pruned if l == il) for il in range(24)},
        )

    def global_prune(frac, key):
        entries = [(il, e) for il in range(24) for e in range(128)]
        entries.sort(key=key)
        k = int(round(frac * len(entries)))
        return set(entries[:k])

    def per_layer_prune(frac, key):
        out = set()
        for il in range(24):
            ents = [(il, e) for e in range(128)]
            ents.sort(key=lambda x: key(x))
            out.update(ents[:int(round(frac * 128))])
        return out

    by_count = lambda x: (counts[x], expert_bytes[x[0]])
    by_density = lambda x: (counts[x] / expert_bytes[x[0]], counts[x])

    def core_prune(frac, key):
        entries = [(il, e) for il in range(6, 18) for e in range(128)]
        entries.sort(key=key)
        k = int(round(frac * len(entries)))
        return set(entries[:k])

    plans = []
    for frac in (0.25, 0.50):
        plans.append(eval_plan("global_cold_%d_by_count" % int(frac * 100),
                               global_prune(frac, by_count), "global"))
        plans.append(eval_plan("global_cold_%d_by_count_per_byte" % int(frac * 100),
                               global_prune(frac, by_density), "global_density"))
        plans.append(eval_plan("layer_cold_%d" % int(frac * 100),
                               per_layer_prune(frac, by_count), "per_layer"))
        plans.append(eval_plan("core_cold_%d" % int(frac * 100),
                               core_prune(frac, by_count), "core_only"))

    # where does global pruning land?
    # (handled by layer_hist)

    # ------------------------------------------------------------- head model
    head_bytes_MB = 246.05
    vocab = 201024
    head_rows = []
    for K in (8192, 16384, 32768, 65536, 100000):
        mb = head_bytes_MB * K / vocab
        head_rows.append(dict(
            kind="candidate_list", k=K, bytes_MB=mb,
            ms_91=mb / HEAD_GBPS, ms_255=mb / BW_ATTN,
            save_ms_91=(head_bytes_MB - mb) / HEAD_GBPS,
        ))
    # two-level hierarchy: C clusters of ~vocab/C rows, cluster matrix C x 2304
    for C in (512, 1024, 2048):
        cluster_mb = C * 2304 * 4.25 / 8 / 1e6  # same 4.25 bpw as head
        top = 8
        rows = top * (vocab / C)
        leaf_mb = rows * 2304 * 4.25 / 8 / 1e6
        head_rows.append(dict(
            kind="hierarchy", clusters=C, k=top, bytes_MB=cluster_mb + leaf_mb,
            cluster_MB=cluster_mb, leaf_MB=leaf_mb,
            ms_91=(cluster_mb + leaf_mb) / HEAD_GBPS,
            ms_255=(cluster_mb + leaf_mb) / BW_ATTN,
            save_ms_91=(head_bytes_MB - cluster_mb - leaf_mb) / HEAD_GBPS,
        ))

    # ------------------------------------------------------- loop / pass model
    # per-visit weight bytes (MB) by category, from exact loop accounting
    attn_visit = sum(layers[il]["attn_MiB"] * VISITS[il] for il in range(24)) * MiB / 1e6 / 48
    exp_visit = sum(layers[il]["exps_act_MiB"] * VISITS[il] for il in range(24)) * MiB / 1e6 / 48
    ffn_visit = sum(layers[il]["ffn_MiB"] * VISITS[il] for il in range(24)) * MiB / 1e6 / 48
    loop_per_pass = 341.07 / 3.0
    core_attn = sum(layers[il]["attn_MiB"] for il in range(6, 18)) * MiB / 1e6
    core_exp = sum(layers[il]["exps_act_MiB"] for il in range(6, 18)) * MiB / 1e6
    core_ffn = sum(layers[il]["ffn_MiB"] for il in range(6, 18)) * MiB / 1e6
    pre_attn = sum(layers[il]["attn_MiB"] for il in range(0, 6)) * MiB / 1e6
    post_attn = sum(layers[il]["attn_MiB"] for il in range(18, 24)) * MiB / 1e6
    pre_exp = sum(layers[il]["exps_act_MiB"] for il in range(0, 6)) * MiB / 1e6
    post_exp = sum(layers[il]["exps_act_MiB"] for il in range(18, 24)) * MiB / 1e6
    pre_ffn = sum(layers[il]["ffn_MiB"] for il in range(0, 6)) * MiB / 1e6
    post_ffn = sum(layers[il]["ffn_MiB"] for il in range(18, 24)) * MiB / 1e6

    def pass_model(n_core_passes, kv_union=None, head_mb=head_MB):
        attn = pre_attn + post_attn + n_core_passes * core_attn
        exp = pre_exp + post_exp + n_core_passes * core_exp
        ffn = pre_ffn + post_ffn + n_core_passes * core_ffn
        loop = loop_per_pass * n_core_passes
        w = attn + exp + ffn + loop + head_mb
        visits = 6 + 12 * n_core_passes + 6
        glob = 2 + 2 * n_core_passes      # global visits: prelude 5, postlude 23, core 11/17
        swa = visits - glob
        kv_dense = glob * 576.0 + swa * 1.18
        kv = kv_dense if kv_union is None else kv_dense * kv_union
        tot = w + kv
        return dict(
            core_passes=n_core_passes,
            visits=6 + 12 * n_core_passes + 6,
            attn_MB=attn, experts_MB=exp, ffn_MB=ffn, loop_MB=loop, head_MB=head_mb,
            weights_MB=w, kv_dense_MB=kv_dense,
            kv_union=(kv_union if kv_union is not None else 1.0),
            kv_MB=kv, total_MB=tot,
            ms_255=tot / BW_ATTN, toks_255=1000.0 / (tot / BW_ATTN),
            ms_312=tot / BW_STREAM, toks_312=1000.0 / (tot / BW_STREAM),
        )

    # measured scan-inclusive attention per global visit (docs/MASTER-HANDOFF.md 0d)
    ATTN_MS_PER_VISIT = {
        "dense": 18.07 / 8.0,
        "union10": 13.24 / 8.0,
        "union25": 17.99 / 8.0,
        "union5": 12.71 / 8.0,
        "union5_1bit": 9.48 / 8.0,
    }

    def time_model(n_core_passes, kv_variant, head_mb=head_MB):
        r = pass_model(n_core_passes, None, head_mb)
        glob = 2 + 2 * n_core_passes
        attn_ms = glob * ATTN_MS_PER_VISIT[kv_variant]
        w = r["weights_MB"]
        total_ms = w / BW_ATTN + attn_ms
        return dict(
            core_passes=n_core_passes, visits=r["visits"], kv_variant=kv_variant,
            head_MB=head_mb, weights_MB=w, attn_ms=attn_ms,
            total_ms=total_ms, toks_255=1000.0 / total_ms,
            total_ms_312=w / BW_STREAM + attn_ms,
            toks_312=1000.0 / (w / BW_STREAM + attn_ms),
        )

    loop_rows = []
    for p in (3, 2, 1):
        loop_rows.append(pass_model(p))
    for p in (2, 1):
        for u, label in ((UNION_10, "union10"), (UNION_25, "union25"),
                         (UNION_5, "union5"), (UNION_5_1BIT, "union5_1bit")):
            r = pass_model(p, kv_union=u)
            r["kv_variant"] = label
            loop_rows.append(r)
    # head candidate list on top of the pass model (32k candidates)
    head32 = head_bytes_MB * 32768 / vocab
    for p in (2, 1):
        r = pass_model(p, kv_union=None, head_mb=head32)
        r["kv_variant"] = "head32k"
        loop_rows.append(r)
        r = pass_model(p, kv_union=UNION_10, head_mb=head32)
        r["kv_variant"] = "head32k+" + "union10"
        loop_rows.append(r)

    # measured-attention timing model (scan-inclusive attention replaces the KV term)
    time_rows = []
    for p, var, hm in [
        (3, "dense", head_MB),
        (2, "dense", head_MB),
        (1, "dense", head_MB),
        (2, "union10", head_MB),
        (2, "union25", head_MB),
        (1, "union10", head_MB),
        (1, "union25", head_MB),
        (1, "union10", head32),
        (1, "union5", head32),
        (1, "union5_1bit", head32),
        (2, "union10", head32),
    ]:
        time_rows.append(time_model(p, var, hm))

    # ladder from the current model to the 100 tok/s byte target, at 255 GB/s
    ladder = []
    base = time_model(3, "dense", head_MB)
    ladder.append(dict(step="current 3-pass, dense KV, full head", **base))
    s = time_model(3, "dense", head32)
    ladder.append(dict(step="+ 32K head candidate list", **s))
    # + top-6 experts (25% of expert bytes)
    r = time_model(3, "dense", head32)
    r["weights_MB"] -= exp_visit * 48 * 0.25
    r["total_ms"] = r["weights_MB"] / BW_ATTN + r["attn_ms"]
    r["toks_255"] = 1000.0 / r["total_ms"]
    r["total_ms_312"] = r["weights_MB"] / BW_STREAM + r["attn_ms"]
    r["toks_312"] = 1000.0 / r["total_ms_312"]
    ladder.append(dict(step="+ top-6 experts (prune 50%)", **r))
    # 1-pass
    r = time_model(1, "dense", head32)
    ladder.append(dict(step="1-pass student, dense KV", **r))
    r = time_model(1, "union25", head32)
    ladder.append(dict(step="1-pass + 25% per-head sparse KV", **r))
    r = time_model(1, "union10", head32)
    ladder.append(dict(step="1-pass + 10% q2 sparse KV", **r))
    r = time_model(1, "union5_1bit", head32)
    ladder.append(dict(step="1-pass + 5% 1-bit selector", **r))

    # measured scan-inclusive attention per global visit (docs/MASTER-HANDOFF.md 0d)
    # unigram prior from the real 499,995-token War and Peace prompt
    uni = {}
    try:
        raw = open(os.path.join(ROOT, "fixtures", "prompt-500k.ids"), "rb").read()
        ids_doc = struct.unpack("<%di" % (len(raw) // 4), raw)
        cnt = collections.Counter(ids_doc)
        tot = len(ids_doc)
        srt = sorted(cnt.values(), reverse=True)
        for K in (8192, 16384, 32768, 65536, 100000):
            uni[str(K)] = dict(covered=sum(srt[:K]) / tot, distinct=len(cnt))
        uni["n_tokens"] = tot
    except Exception as e:  # noqa: BLE001
        uni = {"error": repr(e)}

    # ---------------------------------------------------------- student budget
    # parameter accounting for a 1-pass / 2-pass student at the same width
    attn_params = 0
    expert_params_total = 0
    other_layer_params = 0
    for name, dims, t, off, nb in tens:
        n = 1
        for d in dims:
            n *= d
        if name.startswith("blk."):
            rest = name.split(".", 2)[2]
            if "exps.weight" in name:
                expert_params_total += n
            elif rest.startswith("attn"):
                attn_params += n
            else:
                other_layer_params += n
    global_params = total_params - attn_params - expert_params_total - other_layer_params
    active_expert_params = expert_params_total * 8 / 128
    active_params_no_head = attn_params + active_expert_params + other_layer_params

    student_rows = []
    for passes in (1, 2):
        # weights at the same physical precision, reads scaled by visits
        r = pass_model(passes)
        w = r["weights_MB"]
        # 100 tok/s byte budgets
        student_rows.append(dict(
            variant="%d-pass same-width" % passes,
            visits=r["visits"],
            weights_MB=w,
            kv_dense_MB=r["kv_dense_MB"],
            total_dense_MB=r["total_MB"],
            toks_255=r["toks_255"], toks_312=r["toks_312"],
            active_params_B=active_params_no_head / 1e9,
            token_active_params_B=w * 1e6 * 8 / bpw_active / 1e9,
            bpw=bpw_active,
        ))

    # training cost: 6ND on rented H100s; teacher forward 2ND at the same rate
    token_active_1pass = pass_model(1)["weights_MB"] * 1e6 * 8 / bpw_active
    train_costs = []
    for tokens_b in (20, 50, 100):
        n = tokens_b * 1e9
        flops_student = 6.0 * token_active_1pass * n
        flops_teacher = 2.0 * token_active_1pass * 3.0 * n
        flops = flops_student + flops_teacher
        for gpus, mfu, usd in ((8, 0.25, 2.5), (16, 0.30, 2.5), (8, 0.15, 3.0)):
            gpu_s = flops / (gpus * 989e12 * mfu)
            cents = gpu_s / 3600.0 * gpus * usd
            train_costs.append(dict(
                tokens_B=tokens_b, gpus=gpus, mfu=mfu, usd_per_gpu_hr=usd,
                flops_E=flops / 1e18, wall_days=gpu_s / 86400.0,
                cost_usd=cents,
            ))

    # ------------------------------------------------------------- write CSVs
    with open(os.path.join(OUT, "experts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "expert", "selections", "rank0", "rank1", "rank2", "rank3",
                    "rank4", "rank5", "rank6", "rank7", "expert_MiB"])
        for il in range(24):
            for e in range(128):
                c = counts[(il, e)]
                rc = rank_counts[(il, e)]
                w.writerow([il, e, c] + [rc.get(r, 0) for r in range(8)] +
                           [round(expert_bytes[il] / MiB, 6)])

    with open(os.path.join(OUT, "layers.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(layer_rows[0].keys()))
        w.writeheader()
        for r in layer_rows:
            w.writerow(r)

    with open(os.path.join(OUT, "prune.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "kind", "pruned_entries", "removed_MB", "store_after_MB",
                    "selection_share_removed", "visits_with_a_pruned_expert",
                    "visits_untouched", "mean_survivors_of_top8",
                    "visits_ge6_survivors", "visits_ge4_survivors",
                    "core_entries", "outer_entries"])
        for p in plans:
            w.writerow([p["name"], p["kind"], p["pruned_entries"], round(p["removed_MB"], 3),
                        round(p["store_after_MB"], 3),
                        round(p["selection_share_removed"], 6),
                        round(p["visits_with_a_pruned_expert"], 6),
                        round(p["visits_untouched"], 6),
                        round(p["mean_survivors_of_top8"], 4),
                        round(p["visits_ge6_survivors"], 4),
                        round(p["visits_ge4_survivors"], 4),
                        p["core_entries"], p["outer_entries"]])

    with open(os.path.join(OUT, "head.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "k", "bytes_MB", "ms_91", "ms_255", "save_ms_91"])
        for r in head_rows:
            w.writerow([r["kind"], r.get("k"), round(r["bytes_MB"], 3),
                        round(r["ms_91"], 4), round(r["ms_255"], 4),
                        round(r["save_ms_91"], 4)])

    with open(os.path.join(OUT, "loop.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["core_passes", "visits", "weights_MB", "kv_dense_MB", "kv_variant",
                    "kv_MB", "total_MB", "ms_255", "toks_255", "ms_312", "toks_312"])
        for r in loop_rows:
            w.writerow([r["core_passes"], r["visits"], round(r["weights_MB"], 2),
                        round(r["kv_dense_MB"], 2), r.get("kv_variant", "dense"),
                        round(r["kv_MB"], 2), round(r["total_MB"], 2),
                        round(r["ms_255"], 3), round(r["toks_255"], 2),
                        round(r["ms_312"], 3), round(r["toks_312"], 2)])

    with open(os.path.join(OUT, "student.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "variant", "visits", "weights_MB", "kv_dense_MB",
                    "total_MB", "toks_255", "toks_312", "token_active_params_B", "bpw"])
        for r in student_rows:
            w.writerow(["student", r["variant"], r["visits"], round(r["weights_MB"], 1),
                        round(r["kv_dense_MB"], 1), round(r["total_dense_MB"], 1),
                        round(r["toks_255"], 1), round(r["toks_312"], 1),
                        round(r["token_active_params_B"], 3), round(r["bpw"], 3)])
        for r in train_costs:
            w.writerow(["train_cost", "%dB tokens" % r["tokens_B"], r["gpus"],
                        r["mfu"], r["usd_per_gpu_hr"], round(r["wall_days"], 2),
                        round(r["cost_usd"], 0), round(r["flops_E"], 2)])

    with open(os.path.join(OUT, "time.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "core_passes", "visits", "kv_variant", "head_MB",
                    "weights_MB", "attn_ms", "total_ms", "toks_255", "toks_312"])
        for r in time_rows:
            w.writerow(["time", r["core_passes"], r["visits"], r["kv_variant"],
                        round(r["head_MB"], 2), round(r["weights_MB"], 2),
                        round(r["attn_ms"], 3), round(r["total_ms"], 3),
                        round(r["toks_255"], 2), round(r["toks_312"], 2)])
        for r in ladder:
            w.writerow(["ladder", r.get("core_passes"), r.get("visits"), r["step"],
                        round(r.get("head_MB", 0), 2), round(r["weights_MB"], 2),
                        round(r["attn_ms"], 3), round(r["total_ms"], 3),
                        round(r["toks_255"], 2), round(r["toks_312"], 2)])

    # --------------------------------------------------------------- summary
    summary = dict(
        trace_tokens=n_tok,
        visits_per_token=48,
        selections_per_token=384,
        gguf=dict(total_params_B=total_params / 1e9,
                  active_params_B=active_params / 1e9,
                  active_params_no_head_B=active_params_no_head / 1e9,
                  total_bytes_GB=total_bytes / 1e9,
                  bpw_total=bpw_total, bpw_active=bpw_active,
                  by_category_GB={k: v / 1e9 for k, v in by_cat.items()},
                  active_by_category_GB={k: v / 1e9 for k, v in by_cat_active.items()}),
        weights_per_token_MB=weights_per_token_MB,
        plans=plans,
        head=head_rows,
        loop=loop_rows,
        time=time_rows,
        ladder=ladder,
        students=student_rows,
        train_costs=train_costs,
        unigram=uni,
        budgets=dict(
            B100_255=10.0 * BW_ATTN,  # MB in a 10 ms token at 255 GB/s
            B100_312=10.0 * BW_STREAM,
        ),
    )
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ---------------------------------------------------------------- print
    L = []
    p = L.append
    p("Inkling 2 Mini 500K weight-reduction analysis (CPU only)")
    p("=" * 66)
    p("trace tokens %d, visits/token 48, selections/token %d" % (n_tok, total_visits * 8 // n_tok))
    p("GGUF: %.2fB params total, %.2fB active, %.2fB active-no-head"
      % (total_params / 1e9, active_params / 1e9, active_params_no_head / 1e9))
    p("GGUF bytes %.3f GB, bpw total %.3f, bpw active %.3f"
      % (total_bytes / 1e9, bpw_total, bpw_active))
    p("weights/token from visit accounting: %.1f MB" % weights_per_token_MB)
    p("")
    p("100 tok/s byte budget: %.0f MB at 255 GB/s, %.0f MB at 312 GB/s"
      % (summary["budgets"]["B100_255"], summary["budgets"]["B100_312"]))
    p("")
    p("per-layer expert traffic (full 48-visit model)")
    p("layer  visits  distinct  exp_MiB  share_sel  share_bytes  MB/token  top64")
    for r in layer_rows:
        p("%5d  %6d  %8d  %7.2f  %9.4f  %11.4f  %8.2f  %.4f"
          % (r["layer"], r["visits"], r["distinct"], r["expert_MiB"],
             r["share_of_selections"], r["share_of_expert_bytes"],
             r["bytes_per_token_MB"], r["top64"]))
    p("")
    p("prune plans")
    p("%-38s %5s %8s %8s %9s %9s %8s %7s %5s %5s"
      % ("plan", "cuts", "rm_MB", "store", "sel_loss", "untouched", "mean_sv", ">=6sv",
         "core", "outer"))
    for r in plans:
        p("%-38s %5d %8.1f %8.1f %9.4f %9.4f %8.2f %7.3f %5d %5d"
          % (r["name"], r["pruned_entries"], r["removed_MB"], r["store_after_MB"],
             r["selection_share_removed"], r["visits_untouched"],
             r["mean_survivors_of_top8"], r["visits_ge6_survivors"],
             r["core_entries"], r["outer_entries"]))
    for r in plans:
        if r["name"].startswith(("global_cold_50_by_count", "layer_cold_50", "core_cold_50")):
            p("  rank histogram of pruned selections, %s: %s"
              % (r["name"], r["rank_hist"]))
            p("  layers touched: %s" % {k: v for k, v in r["layer_hist"].items() if v})
    p("")
    p("head")
    for r in head_rows:
        tag = r.get("clusters", r.get("k"))
        p("  %-14s k/clusters=%-7s %8.2f MB  %6.3f ms@91  %5.3f ms@255"
          % (r["kind"], tag, r["bytes_MB"], r["ms_91"], r["ms_255"]))
    p("")
    p("measured-attention time model (scan-inclusive attention per global visit)")
    p("%3s %6s %10s %8s %9s %8s %8s"
      % ("ps", "visits", "kv", "w_MB", "attn_ms", "tok255", "tok312"))
    for r in time_rows:
        p("%3d %6d %10s %8.1f %9.2f %8.1f %8.1f"
          % (r["core_passes"], r["visits"], r["kv_variant"], r["weights_MB"],
             r["attn_ms"], r["toks_255"], r["toks_312"]))
    p("")
    p("head candidate-list prior on the real 499,995-token prompt: %s" % uni)
    p("")
    p("training cost model (6ND student + 2ND teacher forward, H100 989 TFLOP/s)")
    for r in train_costs:
        p("  %3dB tok  %2d GPUs  MFU %.0f%%  %6.1f wall days  $%7.0f"
          % (r["tokens_B"], r["gpus"], r["mfu"] * 100, r["wall_days"], r["cost_usd"]))
    p("")
    p("ladder (255 GB/s byte model + measured attention for sparse steps)")
    for r in ladder:
        p("  %-42s w=%8.1f  attn=%5.2f ms  total=%6.2f ms  %5.1f / %5.1f tok/s"
          % (r["step"], r["weights_MB"], r["attn_ms"], r["total_ms"],
             r["toks_255"], r["toks_312"]))
    p("loop model (pure byte ceiling, no scan cost; see the time model above)")
    p("%3s %6s %9s %9s %10s %9s %8s %8s"
      % ("ps", "visits", "w_MB", "kv_MB", "variant", "total_MB", "tok255", "tok312"))
    for r in loop_rows:
        p("%3d %6d %9.1f %9.1f %10s %9.1f %8.1f %8.1f"
          % (r["core_passes"], r["visits"], r["weights_MB"], r["kv_MB"],
             r.get("kv_variant", "dense"), r["total_MB"], r["toks_255"], r["toks_312"]))
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, "report.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
