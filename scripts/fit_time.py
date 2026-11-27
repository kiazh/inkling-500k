"""Exploratory linear + growing-attention fit to prompt-progress samples."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def fit(rows: list[tuple[float, float]]) -> tuple[float, float]:
    """Fit cumulative time y = c*x + d*x^2 by normal equations."""
    s2 = sum(x * x for x, _ in rows)
    s3 = sum(x**3 for x, _ in rows)
    s4 = sum(x**4 for x, _ in rows)
    b1 = sum(x * y for x, y in rows)
    b2 = sum(x * x * y for x, y in rows)
    det = s2 * s4 - s3 * s3
    if det == 0:
        raise ValueError("not enough distinct samples")
    c = (b1 * s4 - b2 * s3) / det
    d = (s2 * b2 - s3 * b1) / det
    return c, d


def predict(c: float, d: float, tokens: int) -> float:
    return c * tokens + d * tokens * tokens


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = []
    for path in args.csv:
        rows = []
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append((float(row["tokens"]), float(row["elapsed_s"])))
        if len(rows) < 3:
            continue
        rows.append((0.0, 0.0))
        c, d = fit(rows)
        last = max(rows)
        results.append(
            {
                "source": str(path),
                "samples": len(rows) - 1,
                "last_tokens": int(last[0]),
                "last_seconds": last[1],
                "c_s_per_token": c,
                "d_s_per_token2": d,
                "projected_hours": {
                    "64k": round(predict(c, d, 65536) / 3600, 2),
                    "128k": round(predict(c, d, 131072) / 3600, 2),
                    "256k": round(predict(c, d, 262144) / 3600, 2),
                    "500k": round(predict(c, d, 500000) / 3600, 2),
                },
                "note": "Exploratory projection from observed depth samples, not a measured long run.",
            }
        )
    payload = {"fits": results}
    if args.out:
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
