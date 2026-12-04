import json
rows=[json.loads(l) for l in open('results/raw/expert-pin/baseline-sampled.jsonl') if l.strip()]
print("q,dec_forwards,hit,cold_mb_tok,p50,p95")
for r in rows:
    print(f"{r['q']},{r['dec_forwards']},{r['dec_hit_pct']:.2f},{r['dec_cold_mb_tok']:.2f},{r['p50_ms']:.1f},{r['p95_ms']:.1f}")
