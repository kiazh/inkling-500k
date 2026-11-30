import json

rows = [
    {"format": "reference f32", "entropy": 5.9327, "top10": 0.3274, "maxp": 0.1670,
     "margin": 0.1243, "kv_err_cos": None, "k_err_norm": None, "v_err_norm": None,
     "bias": None, "orth": None, "pairs": 2304, "dump": "results/raw/kv16-16k/dump", "layer": 5},
    {"format": "q4_0 blk32 direct", "entropy": 5.9728, "top10": 0.3221, "maxp": 0.1642,
     "margin": 0.1222, "delta_ent_vs_ref": 0.0401, "delta_top10_vs_ref": -0.0052,
     "delta_margin_vs_ref": -0.0021, "kv_err_cos": 0.0126, "k_err_norm": 2.5739,
     "v_err_norm": 1.3450, "bias": -0.0334, "abs_bias": 0.0352, "orth": 0.0685,
     "pairs": 2304, "dump": "results/raw/kv16-16k/dump", "layer": 5},
    {"format": "WHT + q4_0 blk32", "entropy": 5.9758, "top10": 0.3223, "maxp": 0.1632,
     "margin": 0.1203, "delta_ent_vs_ref": 0.0431, "delta_top10_vs_ref": -0.0051,
     "delta_margin_vs_ref": -0.0040, "kv_err_cos": 0.0050, "k_err_norm": 2.0832,
     "v_err_norm": 1.0374, "bias": -0.0170, "abs_bias": 0.0185, "orth": 0.0499,
     "pairs": 2304, "dump": "results/raw/kv16-16k/dump", "layer": 5},
    {"run": "qa16k", "checkpoint": "q16d1", "wht": False, "budget": 32, "temp": 0.6,
     "seed": "0x9e3779b97f4a7c15", "score": 9, "n": 10, "transcript": "results/raw/wht/seed-b32-base.txt"},
    {"run": "qa16k", "checkpoint": "q16wht", "wht": True, "budget": 32, "temp": 0.6,
     "seed": "0x9e3779b97f4a7c15", "score": 6, "n": 10, "transcript": "results/raw/wht/qa16k-wht-b32.txt"},
    {"run": "qa16k", "checkpoint": "q16wht", "wht": True, "budget": 0, "temp": 0.6,
     "seed": "0x9e3779b97f4a7c15", "score": 8, "n": 10, "transcript": "results/raw/wht/qa16k-wht-b0.txt"},
    {"run": "qa16k", "checkpoint": "q16d1", "wht": False, "budget": 0, "temp": 0.6,
     "score": 6, "n": 10, "note": "baseline budget 0 from the gate run"},
    {"stat": "wilson95", "score": "6/10", "lo": 0.313, "hi": 0.832},
    {"stat": "wilson95", "score": "9/10", "lo": 0.596, "hi": 0.982},
    {"stat": "fisher_exact_two_sided", "score_6_10_vs_9_10": 0.3034},
]

with open("results/raw/wht/wht-mechanism.ndjson", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, separators=(",", ":")) + "\n")
print("wrote", len(rows), "rows")
