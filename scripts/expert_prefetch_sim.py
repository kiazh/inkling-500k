#!/usr/bin/env python3
"""Offline analysis for docs/expert-prefetch.md.

Input:  results/raw/moe-cache-tune-32k/run-640-0.trace (llama.cpp MCT1 MoE trace)
        results/raw/loop-bytes.txt (exact expert bytes per physical layer)
Output: results/raw/expert-prefetch/*.csv, summary.json

The trace covers 316 clean decode tokens of a 32K run with 14 physical layers on
the host (n_cpu_moe 14).  It logs 30 host-layer visits per token: prelude 0-5
once and core 6-13 three times.  Layers 14-23 and their two repeat visits are
not in the trace because their experts stayed on the GPU.

For the full 24-layer model this script builds a *transplanted* 48-visit stream:
  layers 0-13  use their own trace sequences
  layers 14-17 use the sequences of layers 10-13 (core, similar expert bytes)
  layers 18-23 use the sequences of layers 0-5  (outer, similar expert bytes)
Every per-layer sequence is real routing data; only the layer label and the
expert byte size change.  Cross-layer correlation is not preserved, which does
not affect a per-layer cache.  This is a model, not a measurement; the doc says
so.
"""
import collections
import json
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACE = os.path.join(ROOT, "results", "raw", "moe-cache-tune-32k", "run-640-0.trace")
LOOP = os.path.join(ROOT, "results", "raw", "loop-bytes.txt")
OUT = os.path.join(ROOT, "results", "raw", "expert-prefetch")
MiB = 1024 * 1024


def load_expert_bytes():
    exps_mib = {}
    for line in open(LOOP):
        p = line.split()
        if len(p) == 9 and p[0].isdigit():
            exps_mib[int(p[0])] = float(p[4])
    return {il: exps_mib[il] * MiB / 128 for il in range(24)}


def load_trace():
    b = open(TRACE, "rb").read()
    if b[:4] != b"MCT1":
        raise SystemExit("not an MCT1 trace")
    o = 4

    def u32():
        nonlocal o
        v = struct.unpack_from("<I", b, o)[0]
        o += 4
        return v

    n_layer, n_used, n_groups = u32(), u32(), u32()
    groups = []
    for _ in range(n_groups):
        gid, n_expert, n_layers = u32(), u32(), u32()
        layers = [u32() for _ in range(n_layers)]
        o += 8 * 5  # split, split_sum, group/host bytes, alignment
        n_tensors = u32()
        bytes_per_expert = [struct.unpack_from("<Q", b, o + 8 * i)[0] for i in range(n_tensors)]
        o += 8 * n_tensors
        groups.append(dict(device=gid, n_expert=n_expert, layers=layers,
                           bytes_per_expert=bytes_per_expert))

    recs = []
    while o + 12 <= len(b):
        il, nu, nids = struct.unpack_from("<iii", b, o)
        if nids < 0 or o + 12 + 4 * nids > len(b):
            break
        ids = struct.unpack_from("<%di" % nids, b, o + 12)
        o += 12 + 4 * nids
        recs.append((il, ids))
    return n_layer, n_used, groups, recs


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


def main():
    os.makedirs(OUT, exist_ok=True)
    expert_bytes = load_expert_bytes()
    n_layer, n_used, groups, recs = load_trace()
    steps = split_steps(recs)
    # step 0 is the first generated token, step 1 is a 2-token ubatch, step 318
    # is cut off when the server was stopped.  Step 1 has n_ids=16.
    clean = [s for s in steps[2:-1] if len(s) == 30 and all(len(x[1]) == 8 for x in s)]
    toks = [[(phys(slot), pass_no(slot), tuple(ids)) for slot, ids in s] for s in clean]
    N = len(toks)
    train_end = N // 2

    print(f"trace: {n_layer} slots, {n_used} used, {len(groups)} groups, {len(recs)} records")
    print(f"clean tokens: {N}, host visits/token: 30, expert requests/token: 240")

    # ---------------- per-layer popularity ----------------
    freq_all = collections.defaultdict(collections.Counter)
    for reqs in toks:
        for p, k, ids in reqs:
            for e in ids:
                freq_all[p][e] += 1
    layer_rows = []
    for p in sorted(freq_all):
        c = freq_all[p]
        vals = sorted(c.values(), reverse=True)
        tot = sum(vals)
        row = dict(layer=p, visits=3 if 6 <= p <= 17 else 1, distinct=len(c),
                   expert_mib=expert_bytes[p] / MiB, layer_mib=expert_bytes[p] * 128 / MiB,
                   top8=sum(vals[:8]) / tot, top16=sum(vals[:16]) / tot,
                   top32=sum(vals[:32]) / tot, top64=sum(vals[:64]) / tot,
                   top96=sum(vals[:96]) / tot)
        layer_rows.append(row)
    with open(os.path.join(OUT, "layer-popularity.csv"), "w") as f:
        f.write("layer,visits,distinct,expert_MiB,layer_MiB,top8,top16,top32,top64,top96\n")
        for r in layer_rows:
            f.write(f"{r['layer']},{r['visits']},{r['distinct']},{r['expert_mib']:.3f},"
                    f"{r['layer_mib']:.1f},{r['top8']:.4f},{r['top16']:.4f},"
                    f"{r['top32']:.4f},{r['top64']:.4f},{r['top96']:.4f}\n")
    print("\npopularity: layer visits distinct top8 top32 top64")
    for r in layer_rows:
        print(f"  {r['layer']:2d} {r['visits']} {r['distinct']:4d} "
              f"{r['top8']*100:5.1f} {r['top32']*100:5.1f} {r['top64']*100:5.1f}")

    # ---------------- reuse distance (host trace) ----------------
    flat = []  # (token, phys, expert)
    for t, reqs in enumerate(toks):
        for p, k, ids in reqs:
            for e in ids:
                flat.append((t, p, e))
    last = {}
    stack_bytes, token_dist, between = [], [], []
    for i, (t, p, e) in enumerate(flat):
        key = (p, e)
        if key in last:
            j = last[key]
            seen = {(pp, ee) for tt, pp, ee in flat[j + 1:i]}
            stack_bytes.append(sum(expert_bytes[pp] for pp, _ in seen))
            token_dist.append(t - flat[j][0])
            between.append(i - j - 1)
        last[key] = i

    def quant(v, q):
        s = sorted(v)
        return s[int(q * (len(s) - 1))]

    reuse = dict(n_reuse=len(stack_bytes),
                 stack_mib_p25=quant(stack_bytes, .25) / MiB,
                 stack_mib_p50=quant(stack_bytes, .50) / MiB,
                 stack_mib_p75=quant(stack_bytes, .75) / MiB,
                 stack_mib_p90=quant(stack_bytes, .90) / MiB,
                 stack_mib_p99=quant(stack_bytes, .99) / MiB,
                 token_p50=quant(token_dist, .50),
                 token_p90=quant(token_dist, .90),
                 token_same=sum(1 for d in token_dist if d == 0) / len(token_dist),
                 token_one=sum(1 for d in token_dist if d == 1) / len(token_dist),
                 token_le4=sum(1 for d in token_dist if d <= 4) / len(token_dist),
                 token_le16=sum(1 for d in token_dist if d <= 16) / len(token_dist))
    with open(os.path.join(OUT, "reuse-distance.csv"), "w") as f:
        f.write("cap_MiB,reuses_inside\n")
        for cap in [64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144]:
            n = sum(1 for d in stack_bytes if d <= cap * MiB)
            f.write(f"{cap},{n/len(stack_bytes):.4f}\n")
    print(f"\nreuse: {reuse['n_reuse']} reuses, stack p50 {reuse['stack_mib_p50']:.0f} MiB, "
          f"p90 {reuse['stack_mib_p90']:.0f} MiB, same-token {reuse['token_same']*100:.1f}%")

    # ---------------- transplanted 24-layer stream ----------------
    mapping = {p: p for p in range(14)}
    mapping.update({14: 10, 15: 11, 16: 12, 17: 13})
    mapping.update({18: 0, 19: 1, 20: 2, 21: 3, 22: 4, 23: 5})
    synth = []
    for reqs in toks:
        byp = collections.defaultdict(list)
        for p, k, ids in reqs:
            byp[p].append(set(ids))
        seq = []
        for p in range(6):
            seq.append((p, 0, byp[p][0]))
        for k in range(3):
            for p in range(6, 18):
                seq.append((p, k, byp[mapping[p]][k]))
        for p in range(18, 24):
            seq.append((p, 0, byp[mapping[p]][0]))
        synth.append(seq)
    assert len(synth[0]) == 48
    print(f"synth: 48 visits/token, 384 expert requests/token, "
          f"{sum(expert_bytes[p] for p, _, ids in synth[0] for _ in ids)/1e6:.0f} MB/token")

    # ---------------- cache policies ----------------
    def pin_set(cap, order):
        pinned, used = set(), 0
        for key in order:
            sz = expert_bytes[key[0]]
            if used + sz <= cap:
                pinned.add(key)
                used += sz
        return pinned, used

    def static_eval(cap, order):
        pinned, used = pin_set(cap, order)
        cold = 0
        total = 0
        per_tok = []
        for seq in synth[train_end:]:
            m = 0
            for p, _k, ids in seq:
                for e in ids:
                    sz = expert_bytes[p]
                    total += sz
                    if (p, e) not in pinned:
                        cold += sz
                        m += sz
            per_tok.append(m)
        n = len(synth) - train_end
        cbytes = sum(expert_bytes[p] for p, _e in pinned if 6 <= p <= 17) / MiB
        obytes = sum(expert_bytes[p] for p, _e in pinned if not (6 <= p <= 17)) / MiB
        return dict(cap_MiB=cap / MiB, used_MiB=used / MiB, hit=1 - cold / total,
                    cold_MB=cold / n / 1e6,
                    cold_p95_MB=sorted(per_tok)[int(.95 * n)] / 1e6,
                    core_entries=sum(1 for p, _e in pinned if 6 <= p <= 17),
                    outer_entries=sum(1 for p, _e in pinned if not (6 <= p <= 17)),
                    core_MiB=cbytes, outer_MiB=obytes)

    train_freq = collections.Counter()
    for seq in synth[:train_end]:
        for p, _k, ids in seq:
            for e in ids:
                train_freq[(p, e)] += 1
    global_order = sorted(train_freq, key=lambda k: -train_freq[k])
    core_first = sorted(train_freq, key=lambda k: (0 if 6 <= k[0] <= 17 else 1, -train_freq[k]))
    outer_first = sorted(train_freq, key=lambda k: (0 if not (6 <= k[0] <= 17) else 1, -train_freq[k]))

    # all core experts first (including experts not seen in the training half),
    # then outer experts by frequency.  This is the loop-reuse "pin the 3x core"
    # policy, not the global value-density policy.
    def all_core_order():
        keys = [(p, e) for p in range(6, 18) for e in range(128)]
        keys += sorted([k for k in train_freq if not (6 <= k[0] <= 17)],
                       key=lambda k: -train_freq[k])
        return keys

    # per-layer equal quota: cap/24 bytes per physical layer, top experts in each layer
    def equal_order(cap):
        quota = cap / 24
        order = []
        for p in range(24):
            keys = sorted([k for k in train_freq if k[0] == p], key=lambda k: -train_freq[k])
            used = 0
            for k in keys:
                if used + expert_bytes[p] <= quota:
                    order.append(k)
                    used += expert_bytes[p]
        return order

    caps = [512, 1024, 1536, 2048, 2560, 3072, 3584, 3968, 4096, 4608, 5120]
    rows = []
    for capm in caps:
        for name, order in [("global", global_order), ("core-first", core_first),
                            ("outer-first", outer_first)]:
            r = static_eval(capm * MiB, order)
            r["policy"] = name
            rows.append(r)
        r = static_eval(capm * MiB, equal_order(capm * MiB))
        r["policy"] = "per-layer-quota"
        rows.append(r)
        r = static_eval(capm * MiB, all_core_order())
        r["policy"] = "all-core"
        rows.append(r)
    with open(os.path.join(OUT, "cache-static.csv"), "w") as f:
        f.write("cap_MiB,policy,used_MiB,hit,cold_MB_tok,cold_p95_MB_tok,"
                "core_entries,outer_entries,core_MiB,outer_MiB\n")
        for r in rows:
            f.write(f"{r['cap_MiB']:.0f},{r['policy']},{r['used_MiB']:.1f},{r['hit']:.4f},"
                    f"{r['cold_MB']:.2f},{r['cold_p95_MB']:.2f},{r['core_entries']},"
                    f"{r['outer_entries']},{r['core_MiB']:.0f},{r['outer_MiB']:.0f}\n")

    # LRU, byte capacity
    def total_cache_bytes(warm):
        return sum(expert_bytes[p] for seq in synth[warm:] for p, _k, ids in seq for _e in ids)

    def cold_cache_bytes(cap, warm=16):
        cache = collections.OrderedDict()
        used = 0
        cold = 0
        for ti, seq in enumerate(synth):
            for p, _k, ids in seq:
                for e in ids:
                    key = (p, e)
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        sz = expert_bytes[p]
                        if ti >= warm:
                            cold += sz
                        cache[key] = None
                        used += sz
                        while used > cap and cache:
                            kk, _ = cache.popitem(last=False)
                            used -= expert_bytes[kk[0]]
        return cold

    lru_rows = []
    for capm in caps:
        cold = cold_cache_bytes(capm * MiB)
        n = len(synth) - 16
        total = total_cache_bytes(16)
        lru_rows.append(dict(cap_MiB=capm, hit=1 - cold / total, cold_MB=cold / n / 1e6))
    with open(os.path.join(OUT, "cache-lru.csv"), "w") as f:
        f.write("cap_MiB,hit,cold_MB_tok\n")
        for r in lru_rows:
            f.write(f"{r['cap_MiB']},{r['hit']:.4f},{r['cold_MB']:.2f}\n")

    print("\nstatic 4 GiB placement")
    for r in rows:
        if r["cap_MiB"] == 4096:
            print(f"  {r['policy']:16s} hit {r['hit']*100:5.1f}% cold {r['cold_MB']:5.1f} MB/tok "
                  f"core {r['core_entries']} ({r['core_MiB']:.0f} MiB) "
                  f"outer {r['outer_entries']} ({r['outer_MiB']:.0f} MiB)")

    # static pin + LRU tail: the recommended layout.  The pin is never evicted;
    # the tail is an LRU over the remaining experts.  Total = pin + tail + stage.
    def hybrid_eval(pin_mib, tail_mib, warm=16):
        pinned, used = pin_set(pin_mib * MiB, global_order)
        tail = collections.OrderedDict()
        tail_used = 0
        cold = 0
        total = 0
        per_tok = []
        for ti, seq in enumerate(synth):
            m = 0
            for p, _k, ids in seq:
                for e in ids:
                    key = (p, e)
                    sz = expert_bytes[p]
                    total += sz
                    if key in pinned:
                        continue
                    if key in tail:
                        tail.move_to_end(key)
                        continue
                    if ti >= warm:
                        cold += sz
                        m += sz
                    tail[key] = None
                    tail_used += sz
                    while tail_used > tail_mib * MiB and tail:
                        kk, _ = tail.popitem(last=False)
                        tail_used -= expert_bytes[kk[0]]
            if ti >= warm:
                per_tok.append(m)
        n = len(synth) - warm
        return dict(pin_MiB=pin_mib, tail_MiB=tail_mib,
                    pin_used_MiB=used / MiB, tail_used_MiB=tail_used / MiB,
                    hit=1 - cold / total, cold_MB=cold / n / 1e6,
                    cold_p95_MB=sorted(per_tok)[int(.95 * n)] / 1e6)

    hybrid_rows = []
    for pin_mib, tail_mib in [(3072, 1024), (3328, 768), (3456, 640), (3584, 512),
                              (3456, 576), (3584, 448), (3712, 320), (3840, 192)]:
        r = hybrid_eval(pin_mib, tail_mib)
        hybrid_rows.append(r)
    with open(os.path.join(OUT, "cache-hybrid.csv"), "w") as f:
        f.write("pin_MiB,tail_MiB,pin_used_MiB,tail_used_MiB,hit,cold_MB_tok,cold_p95_MB_tok\n")
        for r in hybrid_rows:
            f.write(f"{r['pin_MiB']},{r['tail_MiB']},{r['pin_used_MiB']:.1f},"
                    f"{r['tail_used_MiB']:.1f},{r['hit']:.4f},{r['cold_MB']:.2f},"
                    f"{r['cold_p95_MB']:.2f}\n")
    print("\nstatic pin + LRU tail (total 4 GiB before the stage)")
    for r in hybrid_rows:
        print(f"  pin {r['pin_MiB']:4d} + tail {r['tail_MiB']:4d} hit {r['hit']*100:5.1f}% "
              f"cold {r['cold_MB']:5.1f} MB/tok p95 {r['cold_p95_MB']:5.1f} MB")

    # ---------------- predictors ----------------
    static_top = {}
    for p in range(24):
        keys = [k for k in global_order if k[0] == p]
        static_top[p] = {e for _p, e in keys[:8]}

    # transition matrices
    m_visit = collections.defaultdict(collections.Counter)   # layer, prev set -> current
    m_layer = collections.defaultdict(collections.Counter)   # layer, prev layer set -> current
    for reqs in toks:
        byp = collections.defaultdict(dict)
        for p, k, ids in reqs:
            byp[p][k] = set(ids)
        for p, d in byp.items():
            for k in sorted(d):
                if k > 0:
                    for a in d[k - 1]:
                        for b in d[k]:
                            m_visit[(p, a)][b] += 1
        for i in range(1, len(reqs)):
            for a in reqs[i - 1][2]:
                for b in reqs[i][2]:
                    m_layer[(reqs[i][0], a)][b] += 1

    def pred_markov(m, p, prev):
        sc = collections.Counter()
        for a in prev:
            for b, c in m.get((p, a), {}).items():
                sc[b] += c
        return {b for b, _ in sc.most_common(8)}

    def eval_predictors():
        res = collections.defaultdict(lambda: collections.Counter())
        hist = collections.defaultdict(dict)
        prev_tok = {}
        for ti, reqs in enumerate(toks):
            for p, k, ids in reqs:
                cur = set(ids)
                if ti >= train_end:
                    pv = hist[p].get(k - 1) if k > 0 else None
                    if pv is None:
                        pv = prev_tok.get(p, set())
                    pt = prev_tok.get(p, set())
                    preds = {
                        "static-top8": static_top[p],
                        "prev-token": pt,
                        "prev-visit": pv,
                        "union": set(pv) | set(pt),
                        "markov-visit": pred_markov(m_visit, p, pv),
                        "prev-layer": pred_markov(m_layer, p, set(reqs[reqs.index((p, k, ids)) - 1][2])) if reqs.index((p, k, ids)) > 0 else static_top[p],
                        "oracle": cur,
                    }
                    for name, pred in preds.items():
                        r = res[name]
                        r["n"] += len(cur)
                        r["hit"] += len(set(pred) & cur)
                        r["pred"] += len(pred)
                        r["exact"] += (set(pred) == cur)
                        r["pred_bytes"] += sum(expert_bytes[p] for _ in pred)
                        r["over_bytes"] += sum(expert_bytes[p] for _ in set(pred) - cur)
                        r["under_bytes"] += sum(expert_bytes[p] for _ in cur - set(pred))
                hist[p][k] = cur
            prev_tok = {p: hist[p][max(hist[p])] for p in hist}
        out = {}
        nvis = (N - train_end) * 30
        for name, r in res.items():
            out[name] = dict(recall=r["hit"] / r["n"], precision=r["hit"] / max(1, r["pred"]),
                             exact=r["exact"] / nvis,
                             pred_MB=r["pred_bytes"] / nvis / 1e6 * 48,
                             over_MB=r["over_bytes"] / nvis / 1e6 * 48,
                             under_MB=r["under_bytes"] / nvis / 1e6 * 48)
        return out

    preds = eval_predictors()
    with open(os.path.join(OUT, "predictors.csv"), "w") as f:
        f.write("predictor,recall,precision,exact,pred_MB_tok,over_MB_tok,under_MB_tok\n")
        for name, r in preds.items():
            f.write(f"{name},{r['recall']:.4f},{r['precision']:.4f},{r['exact']:.5f},"
                    f"{r['pred_MB']:.1f},{r['over_MB']:.1f},{r['under_MB']:.1f}\n")
    print("\npredictor (held-out half, layers 0-13)")
    for name in ["static-top8", "prev-token", "prev-visit", "union", "markov-visit",
                 "prev-layer", "oracle"]:
        r = preds[name]
        print(f"  {name:14s} recall {r['recall']*100:5.1f}% prec {r['precision']*100:5.1f}% "
              f"exact {r['exact']*100:4.2f}% pred {r['pred_MB']:6.1f} MB/tok "
              f"over {r['over_MB']:6.1f} under {r['under_MB']:6.1f}")

    # ---------------- conditional prefetch on full synth ----------------
    cond_rows = []
    for capm in [1024, 2048, 3072, 3584, 3968, 4096]:
        pinned, used = pin_set(capm * MiB, global_order)
        hist = collections.defaultdict(dict)
        prev_tok = {}
        n_tok = 0
        tot = miss = cov = pref = over = demand = 0
        for ti, seq in enumerate(synth):
            for p, k, ids in seq:
                cur = set(ids)
                if ti >= train_end:
                    n_tok += 1
                    tot += sum(expert_bytes[p] for _ in cur)
                    misses = {e for e in cur if (p, e) not in pinned}
                    pv = hist[p].get(k - 1) if k > 0 else None
                    if pv is None:
                        pv = prev_tok.get(p, set())
                    pc = {e for e in pv if (p, e) not in pinned}
                    miss += len(misses)
                    cov += len(pc & misses)
                    pref += len(pc) * expert_bytes[p]
                    over += len(pc - misses) * expert_bytes[p]
                    demand += len(misses - pc) * expert_bytes[p]
                hist[p][k] = cur
            prev_tok = {p: hist[p][max(hist[p])] for p in hist}
        nt = len(synth) - train_end
        cond_rows.append(dict(cap_MiB=capm, used_MiB=used / MiB,
                              miss_experts_tok=miss / nt,
                              miss_cov=cov / max(1, miss),
                              prefetch_MB=pref / nt / 1e6,
                              overfetch_MB=over / nt / 1e6,
                              demand_MB=demand / nt / 1e6,
                              cold_MB=(demand + 0) / nt / 1e6))
    with open(os.path.join(OUT, "prefetch-conditional.csv"), "w") as f:
        f.write("cap_MiB,used_MiB,miss_experts_tok,miss_coverage,prefetch_MB_tok,"
                "overfetch_MB_tok,demand_MB_tok\n")
        for r in cond_rows:
            f.write(f"{r['cap_MiB']},{r['used_MiB']:.1f},{r['miss_experts_tok']:.2f},"
                    f"{r['miss_cov']:.4f},{r['prefetch_MB']:.1f},{r['overfetch_MB']:.1f},"
                    f"{r['demand_MB']:.1f}\n")
    print("\nconditional prefetch (full synth, prev-visit / prev-token)")
    for r in cond_rows:
        print(f"  cap {r['cap_MiB']:5d} miss {r['miss_experts_tok']:5.1f} experts/tok "
              f"cov {r['miss_cov']*100:4.1f}% prefetch {r['prefetch_MB']:5.1f} "
              f"over {r['overfetch_MB']:5.1f} demand {r['demand_MB']:5.1f} MB/tok")

    # ---------------- summary ----------------
    four = [r for r in rows if r["cap_MiB"] == 4096 and r["policy"] == "global"][0]
    lru4 = [r for r in lru_rows if r["cap_MiB"] == 4096][0]
    hyb = [r for r in hybrid_rows if r["pin_MiB"] == 3584 and r["tail_MiB"] == 448][0]
    allcore = [r for r in rows if r["cap_MiB"] == 4096 and r["policy"] == "all-core"][0]
    pcie = 12.7e9
    summary = dict(
        trace_tokens=N,
        trace_records=len(recs),
        expert_requests=len(flat),
        layers_in_trace=14,
        total_experts_MiB=sum(expert_bytes[p] * 128 for p in range(24)) / MiB,
        per_token_active_MB=sum(expert_bytes[p] for p, _k, ids in synth[0] for _e in ids) / 1e6,
        reuse=reuse,
        static_4g=four,
        lru_4g=lru4,
        hybrid_3p5g=hyb,
        all_core_4g=allcore,
        pcie_4g_static_ms=four["cold_MB"] * 1e6 / pcie * 1000,
        pcie_4g_lru_ms=lru4["cold_MB"] * 1e6 / pcie * 1000,
        pcie_hybrid_ms=hyb["cold_MB"] * 1e6 / pcie * 1000,
        predictors={k: v for k, v in preds.items()},
        prefetch_conditional=cond_rows,
    )
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n4 GiB global static: {four['cold_MB']:.1f} MB/tok, "
          f"{four['cold_MB']*1e6/pcie*1000:.2f} ms at 12.7 GB/s")
    print(f"4 GiB LRU:          {lru4['cold_MB']:.1f} MB/tok, "
          f"{lru4['cold_MB']*1e6/pcie*1000:.2f} ms at 12.7 GB/s")
    print(f"3.5 GiB pin + 0.44 GiB tail: {hyb['cold_MB']:.1f} MB/tok, "
          f"{hyb['cold_MB']*1e6/pcie*1000:.2f} ms at 12.7 GB/s")
    print(f"all-core 4 GiB:     {allcore['cold_MB']:.1f} MB/tok, "
          f"{allcore['cold_MB']*1e6/pcie*1000:.2f} ms at 12.7 GB/s")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
