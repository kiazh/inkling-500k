"""Shared ranking against the 500K-inference binding terms.

Keep this in one place: the spider, the offline harvester and the analysis all
score the same way, so a "score 15" means the same thing in every artifact.
"""

TERMS = {
    "kv": 3, "cache": 2, "compression": 3, "quantization": 2, "quant": 2,
    "eviction": 3, "sparse": 2, "attention": 2, "token": 1, "pruning": 2,
    "long": 2, "context": 2, "million": 2, "500k": 4, "128k": 2, "1m": 2,
    "offload": 3, "expert": 2, "moe": 3, "mixture": 2, "speculative": 2,
    "draft": 2, "low-bit": 3, "2-bit": 3, "3-bit": 3, "memory": 2,
    "single gpu": 3, "serving": 2, "inference": 1, "latency": 2,
    "bandwidth": 3, "paged": 2, "loop": 2, "recurrent": 2,
}


def score(*parts: str) -> int:
    text = " ".join(p or "" for p in parts).lower()
    return sum(w for k, w in TERMS.items() if k in text)
