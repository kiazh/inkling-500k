#!/usr/bin/env python3
"""Held-out CPU replay of top-8 expert routes under LRU and static mass pinning."""
import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN_SCRIPT = ROOT / "scripts" / "expert-pin.py"
spec = importlib.util.spec_from_file_location("expert_pin", PIN_SCRIPT)
expert_pin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(expert_pin)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def add_access(stats, key, size, hit):
    stats["accesses"] += 1
    stats["bytes"] += size
    if hit:
        stats["hits"] += 1
    else:
        stats["misses"] += 1
        stats["cold_bytes"] += size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="results/raw/expert-pin/baseline-sampled.trace")
    ap.add_argument("--per-bytes-log", default="results/raw/expert-pin/baseline-sampled.err")
    ap.add_argument("--holdout-questions", type=int, default=2)
    ap.add_argument("--out", default="results/raw/expert-residency/replay.json")
    args = ap.parse_args()

    trace_path = ROOT / args.trace
    toks = expert_pin.parse_trace(str(trace_path))
    byte_log = (ROOT / args.per_bytes_log).read_text(encoding="utf-8", errors="replace")
    import re
    match = re.search(r"bank expert bytes:\s*([0-9,]+)", byte_log)
    if match:
        per = expert_pin.per_expert_bytes(match.group(1))
        byte_source = args.per_bytes_log
    else:
        per = expert_pin.per_expert_bytes(None)
        byte_source = "results/raw/loop-bytes.txt (24 physical layers, 128 experts/layer)"
    qids = sorted({t["q"] for t in toks})
    if len(qids) <= args.holdout_questions:
        raise SystemExit("need at least one fit question and the requested holdout questions")
    held = set(qids[-args.holdout_questions:])
    fit = [t for t in toks if t["q"] not in held]
    test = [t for t in toks if t["q"] in held]
    # Report steady-state generated-token forwards, not prompt/prefill rows.
    fit = expert_pin.decode_tokens(fit)
    test = expert_pin.decode_tokens(test)
    if not fit or not test:
        raise SystemExit("empty fit or held-out decode split")

    freq = collections.Counter()
    for tok in fit:
        for _visit, layer, _pass, ids in tok["visits"]:
            freq.update((layer, e) for e in ids)
    mass_order = sorted(freq, key=lambda k: (-freq[k], k[0], k[1]))

    out = {
        "trace": args.trace,
        "trace_sha256": sha256(trace_path),
        "fit_questions": sorted({t["q"] for t in toks if t["q"] not in held}),
        "heldout_questions": sorted(held),
        "fit_decode_tokens": len(fit),
        "heldout_decode_tokens": len(test),
        "routes_per_token": sum(len(v[3]) for v in test[0]["visits"]),
        "per_expert_bytes_source": byte_source,
        "per_expert_bytes_range": [min(per), max(per)],
        "cache_sweep": [],
    }
    for gib in (2, 3, 4, 5):
        cap = gib * 1024**3

        # Static highest-mass experts: resident for the entire held-out split.
        pinned, used = set(), 0
        for key in mass_order:
            size = per[key[0]]
            if used + size <= cap:
                pinned.add(key)
                used += size
        pin_stats = collections.Counter()
        for tok in test:
            for _visit, layer, _pass, ids in tok["visits"]:
                for e in ids:
                    key = (layer, e)
                    add_access(pin_stats, key, per[layer], key in pinned)

        # Byte-capacity global LRU, warmed by the fit questions in their trace order.
        cache = collections.OrderedDict()
        used_lru = 0
        lru_stats = collections.Counter()
        for i, tok in enumerate(fit + test):
            measured = i >= len(fit)
            for _visit, layer, _pass, ids in tok["visits"]:
                for e in ids:
                    key = (layer, e)
                    size = per[layer]
                    hit = key in cache
                    if measured:
                        add_access(lru_stats, key, size, hit)
                    if hit:
                        cache.move_to_end(key)
                    else:
                        cache[key] = size
                        used_lru += size
                        while used_lru > cap:
                            _old_key, old_size = cache.popitem(last=False)
                            used_lru -= old_size

        def result(stats, resident_bytes):
            return {
                "hit_pct": 100 * stats["hits"] / stats["accesses"],
                "cold_mb_per_token": stats["cold_bytes"] / 1e6 / len(test),
                "cold_mb_total": stats["cold_bytes"] / 1e6,
                "hits": stats["hits"],
                "misses": stats["misses"],
                "resident_bytes": resident_bytes,
            }

        out["cache_sweep"].append({
            "cache_gib": gib,
            "capacity_bytes": cap,
            "static_highest_mass": result(pin_stats, used),
            "global_lru_warm_from_fit": result(lru_stats, used_lru),
            "static_pinned_expert_count": len(pinned),
        })

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"trace_sha256={out['trace_sha256']}")
    print(f"fit_questions={out['fit_questions']} heldout_questions={out['heldout_questions']}")
    print(f"fit_decode_tokens={len(fit)} heldout_decode_tokens={len(test)} "
          f"routes_per_token={out['routes_per_token']}")
    print("cache_GiB policy                    hit_pct cold_MB/token resident_GiB")
    for row in out["cache_sweep"]:
        for policy, r in (("LRU warm-fit", row["global_lru_warm_from_fit"]),
                          ("mass pin", row["static_highest_mass"])):
            print(f"{row['cache_gib']:9d} {policy:24s} {r['hit_pct']:7.2f} "
                  f"{r['cold_mb_per_token']:13.3f} "
                  f"{r['resident_bytes']/1024**3:12.3f}")
    print(f"wrote={args.out}")


if __name__ == "__main__":
    main()
