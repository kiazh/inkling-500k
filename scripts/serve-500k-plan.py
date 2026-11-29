"""Emit the hot-expert placement plan for serve-500k from the measured MCT1 trace.

Reuses scripts/expert_prefetch_sim.py (load_trace / split_steps / load_expert_bytes)
and the same transplanted 48-visit stream as docs/expert-prefetch.md.  This does
not re-derive the hit rate; the cold-byte numbers stay in that document.  The
output is a count table, which the Rust server turns into a 4 GiB pin+tail bank
using the real per-expert byte sizes.

Output: fixtures/serve-500k-expert-plan.txt
    # layer expert count
    <layer> <expert> <count>
"""
import collections
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "scripts", "expert_prefetch_sim.py")
OUT = os.path.join(ROOT, "fixtures", "serve-500k-expert-plan.txt")


def load_sim():
    spec = importlib.util.spec_from_file_location("expert_prefetch_sim", SIM)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    sim = load_sim()
    n_layer, n_used, groups, recs = sim.load_trace()
    steps = sim.split_steps(recs)
    clean = [s for s in steps[2:-1] if len(s) == 30 and all(len(x[1]) == 8 for x in s)]
    toks = [[(sim.phys(slot), sim.pass_no(slot), tuple(ids)) for slot, ids in s] for s in clean]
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

    freq = collections.Counter()
    for seq in synth:
        for p, _k, ids in seq:
            for e in ids:
                freq[(p, e)] += 1
    rows = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("# serve-500k expert plan: (layer, expert, visit-weighted selections)\n")
        f.write("# source: results/raw/moe-cache-tune-32k/run-640-0.trace, transplanted\n")
        f.write("# tokens: %d; visits/token: 48\n" % len(synth))
        for (p, e), c in rows:
            f.write(f"{p} {e} {c}\n")
    print(f"wrote {OUT}: {len(rows)} (layer, expert) entries, {len(synth)} tokens")
    per = collections.Counter(p for (p, _e), _c in rows)
    print("seen experts per layer:", [per[p] for p in range(24)])


if __name__ == "__main__":
    main()
