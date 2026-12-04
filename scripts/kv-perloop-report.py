"""Render the per-loop KV cell tables from l5.json / loop.json / bytes.json."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/raw/kv-perloop")


def load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def l5_table(d):
    print("### Layer 5, f16 source, real bias/mask, odd queries (absolute gate)\n")
    print("| arm | B | mean | p99 | worst | cos |")
    print("|---|---:|---:|---:|---:|---:|")
    order = ["q4_0/q4_0", "q4_0/V_exact", "K_exact/q4_0", "q3/q3", "q4_0/q3",
             "q3/q4_0", "q2/q2", "q4_0/q2", "q2/q4_0", "q4_0/Vr32", "q4_0/Vr16",
             "q4_0/Vr8", "Kr32/q4_0", "Kr16/q4_0", "Kr8/q4_0", "Kr16/Vr16", "Kr8/Vr8"]
    for k in order:
        if k not in d:
            continue
        a = d[k]
        o = a["odd"]
        print(f"| {k} | {a['b']:.1f} | {o['mean']:.3f} | {o['p99']:.2f} | "
              f"{o['worst']:.2f} | {a['cos']:.6f} |")
    print()


def loop_table(d):
    for layer, arms in d["visits"].items():
        print(f"### {layer}: added attention-output error over the shared q4 cell "
              f"(qdump queries, no bias/mask)\n")
        print("| arm | B/visit | v0 | v1 | v2 | pooled | cos |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for tag, v in arms.items():
            vs = [v.get(f"v{i}") for i in range(3)]
            if any(x is None for x in vs):
                continue
            pooled = sum(x["all"]["mean"] for x in vs) / 3.0
            b = vs[0]["bK"] + vs[0]["bV"]
            print(f"| {tag} | {b:.1f} | " + " | ".join(f"{x['all']['mean']:.3f}" for x in vs) +
                  f" | {pooled:.3f} | {sum(x['cos'] for x in vs)/3:.6f} |")
        print()
    print("### Cross-visit divergence, same K/V, different pass queries\n")
    print("| layer | pair | output cos | top-64 key overlap | entropy v0/v1/v2 |")
    print("|---|---|---:|---:|---|")
    for layer, dv in d["divergence"].items():
        ent = dv.get("entropy", {})
        es = " / ".join(f"{ent.get('v'+str(i), float('nan')):.4f}" for i in range(3))
        for k, v in dv.items():
            if not k.startswith("v"):
                continue
            print(f"| {layer} | {k} | {v['cos_mean']:.4f} | {v['top64_overlap']:.3f} | {es} |")
    print()


def bytes_table(rows):
    print("### 500K byte model (payload; read uses the measured 5.1275 GB q4 baseline)\n")
    print("| arm | read GB | d read | ms at 153 GB/s | cache GB |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['tag']} | {r['read']:.3f} | {r['d_read']:+.3f} | {r['ms']:.1f} | "
              f"{r['cache']:.3f} |")
    print()


def main():
    l5 = load("l5.json")
    loop = load("loop.json")
    byt = load("bytes.json")
    if l5:
        l5_table(l5)
    if loop:
        loop_table(loop)
    if byt:
        bytes_table(byt)


if __name__ == "__main__":
    main()
