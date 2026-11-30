"""Build the serve-500k expert pin from a measured routing trace, offline.

Input trace: `serve-500k --trace-routes <file>` rows
    <token> <visit> <layer> <pass> <expert0> .. <expert7>
with a per-token header `# t <token> q <q> step <s> pos <p> np <prompt_tokens>`.

The trace records the router's top-8 for every visit, i.e. exactly what
slot_lookup.comp receives. This script:

1. ranks (layer, expert) by frequency x recency (exponential token decay),
2. fills the pin to the same byte budget the Rust bank uses
   (build_bank: budget - TAIL_SLOTS * sum(per_layer_expert_bytes) - 4 MiB),
3. replays the trace through a bit-exact model of slot_lookup.comp
   (pinned hits + per-layer LRU tail, no duplicate slot in one dispatch),
4. reports predicted hit rate and cold MB/token for sampled and greedy traces,
   for the old plan and the new one,
5. sweeps the bank budget to the size that reaches 98% at sampling.

Everything is CPU; no GPU and no model needed. Per-expert byte sizes come from
`--per-bytes` (24 comma-separated bytes, printed by build_bank as
`bank expert bytes: ...`). If omitted, the layer exps_all_MiB column of
`results/raw/loop-bytes.txt` is used (24x128 experts, scaled to the exact
budget total when `--bank-gb` is given).
"""
import argparse
import collections
import hashlib
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOP_BYTES = os.path.join(ROOT, "results", "raw", "loop-bytes.txt")
MIB = 1024.0 * 1024.0
DEFAULT_BUDGET = 5 * 1024**3 - 256 * 1024**2   # serve-500k BANK_BUDGET, 4.75 GiB


def parse_trace(path):
    toks = []
    cur = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                p = s[1:].split()
                if p and p[0] == "t":
                    kv = dict(zip(p[0::2], p[1::2]))
                    cur = dict(t=int(kv["t"]), q=int(kv.get("q", -1)),
                               step=int(kv.get("step", -1)),
                               np=int(kv.get("np", 0)), pos=int(kv.get("pos", -1)),
                               visits=[])
                    toks.append(cur)
                continue
            p = s.split()
            if len(p) != 12:
                raise SystemExit(f"{path}: bad row: {s[:80]}")
            t, vi, layer, pss = (int(x) for x in p[:4])
            ids = [int(x) for x in p[4:12]]
            if cur is None or cur["t"] != t:
                raise SystemExit(f"{path}: row token {t} without header")
            cur["visits"].append((vi, layer, pss, ids))
    for t in toks:
        t["visits"].sort()
        if len(t["visits"]) != 48:
            raise SystemExit(f"{path}: token {t['t']} has {len(t['visits'])} visits")
    if not toks:
        raise SystemExit(f"{path}: empty trace")
    return toks


def decode_tokens(toks):
    """Forwards whose input token was generated (the steady-state decode)."""
    return [t for t in toks if t["np"] > 0 and t["step"] + 1 >= t["np"]]


def per_expert_bytes(arg, loop_bytes=LOOP_BYTES):
    if arg:
        vals = [float(x) for x in arg.split(",")]
        if len(vals) != 24:
            raise SystemExit("--per-bytes needs 24 values")
        return [int(round(v)) for v in vals]
    vals = {}
    for line in open(loop_bytes, encoding="utf-8"):
        p = line.split()
        if len(p) == 9 and p[0].isdigit():
            vals[int(p[0])] = float(p[4])
    if len(vals) != 24:
        raise SystemExit(f"{loop_bytes}: expected 24 layers")
    return [int(round(vals[l] * MIB / 128)) for l in range(24)]


def score_weights(toks, mode, half_life, fit_end=None):
    """Raw rank weight per (layer, expert): frequency, frequency x recency, or
    the tail-only miss count (marginal)."""
    end = len(toks) if fit_end is None else fit_end
    if mode == "marginal":
        return None
    out = collections.defaultdict(float)
    for i in range(end):
        tok = toks[i]
        w = 1.0 if mode == "freq" else 0.5 ** ((end - 1 - i) / float(half_life))
        for _vi, layer, _p, ids in tok["visits"]:
            for e in ids:
                out[(layer, e)] += w
    return out


def rank_order(weights, per, order_kind):
    """Turn weights into build_bank order, then unique descending scores."""
    rows = list(weights.items())
    if order_kind == "per-byte":
        rows.sort(key=lambda kv: (-(kv[1] / per[kv[0][0]]), kv[0][0], kv[0][1]))
    else:
        rows.sort(key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    n = len(rows)
    return [(k, n - i) for i, (k, _v) in enumerate(rows)]


def load_plan(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        if len(p) < 3:
            continue
        rows.append(((int(p[0]), int(p[1])), int(p[2])))
    rows.sort(key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    return rows


def fill_pin(order, per, budget, tail_slots):
    tail_bytes = tail_slots * sum(per)
    pin_budget = max(0, budget - tail_bytes - 4 * 1024 * 1024)
    pin = [set() for _ in range(24)]
    used = 0
    for (layer, e), _s in order:
        if 0 <= layer < 24 and 0 <= e < 128 and e not in pin[layer]:
            if pin_budget >= per[layer]:
                pin_budget -= per[layer]
                pin[layer].add(e)
                used += per[layer]
    return pin, used, tail_bytes, pin_budget


def simulate(toks, pin, per, tail_slots):
    """Bit-exact replay of slot_lookup.comp over the trace."""
    hit = miss = evict = 0
    cold = 0
    miss_by_key = collections.Counter()
    maps = [dict() for _ in range(24)]     # expert -> tail slot
    se = [dict() for _ in range(24)]       # tail slot -> expert
    age = [dict() for _ in range(24)]
    clock = 0
    per_tok_cold = []
    for tok in toks:
        tc = 0
        for _vi, layer, _p, ids in tok["visits"]:
            clock += 1
            taken = set()
            pm = pin[layer]
            for e in ids:
                if e in pm:
                    hit += 1
                    continue
                if e in maps[layer]:
                    hit += 1
                    age[layer][maps[layer][e]] = clock
                    continue
                best = None
                ba = None
                for s in range(tail_slots):
                    if s in taken:
                        continue
                    a = age[layer].get(s, 0)
                    if best is None or a < ba:
                        best, ba = s, a
                old = se[layer].get(best)
                if old is not None:
                    del maps[layer][old]
                    evict += 1
                maps[layer][e] = best
                se[layer][best] = e
                age[layer][best] = clock
                taken.add(best)
                miss += 1
                cold += per[layer]
                tc += per[layer]
                miss_by_key[(layer, e)] += 1
        per_tok_cold.append(tc)
    n = max(1, len(toks))
    return dict(tokens=len(toks), hits=hit, misses=miss, evictions=evict,
                hit_pct=100.0 * hit / max(1, hit + miss),
                cold_mb=cold / 1e6, cold_mb_tok=cold / 1e6 / n,
                cold_mb_tok_p50=sorted(per_tok_cold)[len(per_tok_cold) // 2] / 1e6,
                miss_by_key=dict(miss_by_key))


def slim(sim):
    return {k: v for k, v in sim.items() if k != "miss_by_key"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_plan(path, order, header):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# serve-500k expert pin: score-ranked (layer, expert)\n")
        for h in header:
            f.write(f"# {h}\n")
        for (layer, e), s in order:
            f.write(f"{layer} {e} {s}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, help="sampled-routing trace")
    ap.add_argument("--greedy-trace", help="optional greedy trace, same checkpoint")
    ap.add_argument("--old-plan", help="existing plan to score for comparison")
    ap.add_argument("--per-bytes", help="24 comma-separated per-expert bytes")
    ap.add_argument("--per-bytes-log", help="serve-500k log containing 'bank expert bytes:'")
    ap.add_argument("--bank-gib", type=float, default=DEFAULT_BUDGET / 1024**3,
                    help="bank budget in GiB (BANK_BUDGET default 4.75)")
    ap.add_argument("--bank-bytes", type=int, help="exact bank budget in bytes (wins)")
    ap.add_argument("--tail", type=int, default=26)
    ap.add_argument("--mode", choices=["freq", "freq-recency", "marginal"], default="freq-recency")
    ap.add_argument("--order", choices=["raw", "per-byte"], default="per-byte")
    ap.add_argument("--half-life", type=float, default=256.0, help="tokens")
    ap.add_argument("--fit-frac", type=float, default=0.75)
    ap.add_argument("--holdout-q", type=int, default=0,
                    help="hold out the last N question ids and fit on the rest")
    ap.add_argument("--out-plan", required=True)
    ap.add_argument("--out-json")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--sweep-holdout", action="store_true",
                    help="sweep with the out-of-sample fit and test split")
    args = ap.parse_args()

    sampled = parse_trace(args.trace)
    greedy = parse_trace(args.greedy_trace) if args.greedy_trace else None
    if args.per_bytes_log:
        import re
        txt = open(args.per_bytes_log, encoding="utf-8", errors="replace").read()
        m = re.search(r"bank expert bytes:\s*([0-9,]+)", txt)
        if not m:
            raise SystemExit(f"{args.per_bytes_log}: no 'bank expert bytes:' line")
        args.per_bytes = m.group(1)
    per = per_expert_bytes(args.per_bytes)
    budget = args.bank_bytes if args.bank_bytes else int(args.bank_gib * 1024**3)

    dec = decode_tokens(sampled)
    print(f"trace {args.trace}: {len(sampled)} tokens ({len(dec)} decode forwards), "
          f"{sum(len(v) for t in sampled for v in t['visits']) * 8} selections")
    print(f"per-expert bytes/layer: min {min(per)} max {max(per)} sum {sum(per)} "
          f"(128 experts = {128 * sum(per) / 1e9:.2f} GB)")

    # Honest out-of-sample estimate. Default: fit the first fit_frac of the
    # trace and score the held-out tail. `--holdout-q N` instead holds out the
    # last N whole questions, which cannot leak neighbouring tokens.
    if args.holdout_q:
        qids = sorted({t["q"] for t in sampled})
        hold = set(qids[-args.holdout_q:])
        fit_toks = [t for t in sampled if t["q"] not in hold]
        test_toks = [t for t in sampled if t["q"] in hold]
        split_name = f"hold out q {sorted(hold)}"
    else:
        fit_end = int(len(sampled) * args.fit_frac)
        fit_toks = sampled[:fit_end]
        test_toks = sampled[fit_end:]
        split_name = f"hold out tokens {fit_end}..{len(sampled) - 1}"
    empty_pin = [set() for _ in range(24)]
    if args.mode == "marginal":
        fit_weights = simulate(fit_toks, empty_pin, per, args.tail)["miss_by_key"]
    else:
        fit_weights = score_weights(fit_toks, args.mode, args.half_life)
    fit_rows = rank_order(fit_weights, per, args.order)
    pin_fit, used_fit, tail_bytes, left_fit = fill_pin(fit_rows, per, budget, args.tail)
    ho = simulate(test_toks, pin_fit, per, args.tail)
    print(f"\n[out-of-sample, fit {len(fit_toks)} tokens, {split_name}, "
          f"test {len(test_toks)} tokens]")
    print(f"  pin {used_fit / 1e9:.3f} GB + tail {tail_bytes / 1e9:.3f} GB "
          f"+ slack {left_fit / 1e9:.3f} GB = {(used_fit + tail_bytes + left_fit) / 1e9:.3f} GB")
    print(f"  held-out: hit {ho['hit_pct']:.2f}%  cold {ho['cold_mb_tok']:.2f} MB/tok")

    # Shipped plan: fit the whole trace.
    if args.mode == "marginal":
        weights = simulate(sampled, empty_pin, per, args.tail)["miss_by_key"]
    else:
        weights = score_weights(sampled, args.mode, args.half_life)
    rows = rank_order(weights, per, args.order)
    pin, used, tail_bytes, left = fill_pin(rows, per, budget, args.tail)
    write_plan(args.out_plan, rows, [
        f"source: {os.path.basename(args.trace)} sha256:{sha256(args.trace)}",
        f"rank: mode={args.mode} order={args.order} half_life={args.half_life} tokens={len(sampled)}",
        f"bank: budget={budget} pin={used} tail={tail_bytes} slack={left} bytes, "
        f"tail_slots={args.tail}, per_expert_bytes=" + ",".join(str(v) for v in per),
    ])
    print(f"\n[shipped plan] {args.out_plan}")
    print(f"  pin {used / 1e9:.3f} GB + tail {args.tail} slots/layer {tail_bytes / 1e9:.3f} GB "
          f"+ slack {left / 1e9:.3f} GB; bank {(used + tail_bytes) / 1e9:.3f} GB "
          f"(budget {budget / 1e9:.3f} GB)")
    print(f"  pinned experts/layer: {[len(p) for p in pin]}")

    report = dict(trace=args.trace, tail_slots=args.tail, mode=args.mode,
                  order=args.order, half_life=args.half_life, bank_budget=budget,
                  pin_bytes=used, tail_bytes=tail_bytes, slack_bytes=left,
                  bank_bytes=used + tail_bytes, per_expert_bytes=per,
                  trace_sha256=sha256(args.trace),
                  pinned_per_layer=[len(p) for p in pin],
                  pinned=[sorted(p) for p in pin],
                  out_of_sample=slim(ho))
    full = simulate(sampled, pin, per, args.tail)
    report["sampled_in_sample"] = slim(full)
    print(f"  sampled (full trace): hit {full['hit_pct']:.2f}%  "
          f"cold {full['cold_mb_tok']:.2f} MB/tok (p50 {full['cold_mb_tok_p50']:.2f})")
    dec_sim = simulate(dec, pin, per, args.tail)
    report["sampled_decode"] = slim(dec_sim)
    print(f"  sampled decode only:  hit {dec_sim['hit_pct']:.2f}%  "
          f"cold {dec_sim['cold_mb_tok']:.2f} MB/tok (p50 {dec_sim['cold_mb_tok_p50']:.2f})")

    if greedy:
        g_dec = decode_tokens(greedy)
        g = simulate(greedy, pin, per, args.tail)
        gd = simulate(g_dec, pin, per, args.tail)
        report["greedy_in_sample"] = slim(g)
        report["greedy_decode"] = slim(gd)
        print(f"  greedy trace ({len(greedy)} tok): hit {g['hit_pct']:.2f}%  "
              f"cold {g['cold_mb_tok']:.2f} MB/tok; decode: {gd['hit_pct']:.2f}% / "
              f"{gd['cold_mb_tok']:.2f} MB/tok")

    if args.old_plan:
        old_order = load_plan(args.old_plan)
        opin, oused, otail, oleft = fill_pin(old_order, per, budget, args.tail)
        o_full = simulate(sampled, opin, per, args.tail)
        o_dec = simulate(dec, opin, per, args.tail)
        report["old_plan"] = dict(pin_bytes=oused, tail_bytes=otail,
                                  sampled=slim(o_full), sampled_decode=slim(o_dec),
                                  pinned_per_layer=[len(p) for p in opin])
        print(f"\n[old plan] {args.old_plan}")
        print(f"  pin {oused / 1e9:.3f} GB + tail {otail / 1e9:.3f} GB; "
              f"sampled hit {o_full['hit_pct']:.2f}% cold {o_full['cold_mb_tok']:.2f} MB/tok; "
              f"decode {o_dec['hit_pct']:.2f}% / {o_dec['cold_mb_tok']:.2f} MB/tok")
        if greedy:
            og = simulate(greedy, opin, per, args.tail)
            ogd = simulate(decode_tokens(greedy), opin, per, args.tail)
            report["old_plan"]["greedy"] = slim(og)
            report["old_plan"]["greedy_decode"] = slim(ogd)
            print(f"  greedy trace: hit {og['hit_pct']:.2f}% cold {og['cold_mb_tok']:.2f} MB/tok")

    if args.sweep:
        sweep = []
        base_rows = fit_rows if args.sweep_holdout else rows
        eval_toks = test_toks if args.sweep_holdout else dec
        label = "held-out" if args.sweep_holdout else "full trace"
        print(f"\n[budget sweep, {label}, tail %d]" % args.tail)
        print("  bank_GiB  pin_GB  hit%   cold_MB/tok")
        for gib in [4.75, 5.0, 5.25, 5.5, 5.75, 6.0, 6.25, 6.5, 6.75, 7.0, 7.25, 7.5, 8.0]:
            b = int(gib * 1024**3)
            p2, u2, t2, l2 = fill_pin(base_rows, per, b, args.tail)
            s2 = simulate(eval_toks, p2, per, args.tail)
            sweep.append(dict(bank_gib=gib, pin_gb=u2 / 1e9, hit_pct=s2["hit_pct"],
                              cold_mb_tok=s2["cold_mb_tok"]))
            print(f"  {gib:8.2f}  {u2 / 1e9:6.2f}  {s2['hit_pct']:5.2f}  {s2['cold_mb_tok']:6.2f}")
        report["sweep"] = sweep
        # interpolation to 98% on decode
        best = None
        for s in sweep:
            if s["hit_pct"] >= 98.0:
                best = s
                break
        if best:
            print(f"  first sweep point >= 98%: bank {best['bank_gib']:.2f} GiB "
                  f"(pin {best['pin_gb']:.2f} GB), cold {best['cold_mb_tok']:.2f} MB/tok")
            report["bank_gib_for_98"] = best
        else:
            print("  no sweep point reached 98%; the next lever is more pin budget or "
                  "a different residency split")
            report["bank_gib_for_98"] = None

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        print(f"\nwrote {args.out_json}")


if __name__ == "__main__":
    main()
