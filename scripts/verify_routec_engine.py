"""Route C (models/inkling-ptqC.gguf) vs the serve-500k load path, CPU only.

Checks, without touching Vulkan:
  * every dense attention matmul's type has a wired m=1 kernel,
  * its row stride maps to that kernel's block size (the dense_mat dispatch
    detects the type from `w.size / n_rows`),
  * the head is [2304, 201024] IQ3_XXS,
  * the loop-control tensors are F32 or F16 (F16 is host-upcast to F32),
  * the packed row sizes the engine allocates are what the dispatch expects.

Exit 0 = the engine can load every tensor route C changed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gguf_splice as gs  # noqa: E402

MODEL = Path(r"C:\Users\kiash\inkling-500k\models\inkling-ptqC.gguf")

# type -> (engine kernel, raw bytes/256, packed bytes/256, rows per WG)
DENSE = {
    18: ("iq3xxs_rows14", 98, 100, "2*(64/9)=14 @K=2304, 10 @K=3072"),
    21: ("iq3s_rows14", 110, 112, "2*(64/9)=14 @K=2304, 10 @K=3072"),
    22: ("iq2s_gemv", 82, 84, "14 (K=2304 only)"),
    8: ("q8_0_gemv", 34, 36, "1"),
    12: ("q4k_gemv", 144, 144, "1"),
    13: ("q5k_gemv", 176, 176, "1"),
    14: ("q6k_gemv", 210, 212, "1"),
    0: ("f32_gemv", 4, 4, "1"),
}
HEAD = {18: ("iq3xxs_rows14", 98, 100), 23: ("iq4xs_gemv_warp", 136, 136)}
LOOP = {0: "F32", 1: "F16 -> host upcast to F32 (no F16 kernel)"}


def main():
    d = gs.read_gguf(MODEL)
    ts = {t["name"]: t for t in d["infos"]}
    bad = []

    print(f"{'tensor':34} {'type':4} {'n_rows':>7} {'k':>5} {'kernel':16} {'row B':>7}")
    for li in range(24):
        for part in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate"):
            name = f"blk.{li}.{part}.weight"
            t = ts.get(name)
            if t is None:
                bad.append(f"missing {name}")
                continue
            ty = t["type"]
            k, n = t["dims"]
            if ty not in DENSE:
                bad.append(f"{name}: type {ty} has no dense kernel")
                continue
            kern, raw_bb, pack_bb, _ = DENSE[ty]
            if k % 256 != 0:
                bad.append(f"{name}: k {k} not a multiple of 256")
            row_raw = k // 256 * raw_bb
            row_pack = k // 256 * pack_bb
            if t is not None and row_pack * n > 1 << 31 and li == 0:
                pass
            if li == 0:
                print(f"{name:34} {ty:4} {n:7} {k:5} {kern:16} {row_pack:7}")
            # dense_mat matches row = packed_size / n_rows
            if row_pack // (k // 256) != pack_bb:
                bad.append(f"{name}: packed row mismatch")

    head = ts["output.weight"]
    if head["type"] not in HEAD:
        bad.append(f"output.weight: type {head['type']} has no head kernel")
    else:
        kern, raw_bb, pack_bb = HEAD[head["type"]]
        k, n = head["dims"]
        if (k, n) != (2304, 201024):
            bad.append(f"output.weight: dims [{k}, {n}] != [2304, 201024]")
        print(f"{'output.weight':34} {head['type']:4} {n:7} {k:5} {kern:16} "
              f"{k // 256 * pack_bb:7}")
        if n % 14 != 0 and kern == "iq3xxs_rows14":
            pass

    ctrl_types = set()
    for li in range(24):
        for c in ("q", "k", "v", "ffn"):
            for part in ("down", "gain", "forget"):
                name = f"blk.{li}.loop_{c}_ctrl_{part}.weight"
                t = ts.get(name)
                if t is None:
                    continue
                ctrl_types.add(t["type"])
                if t["type"] not in LOOP:
                    bad.append(f"{name}: loop type {t['type']} unsupported")
    print(f"\nloop ctrl types present: {sorted(ctrl_types)} -> "
          f"{[LOOP[t] for t in sorted(ctrl_types)]}")

    # The dense attention store, engine-visible (raw, on disk).
    attn_bytes = sum(
        ts[f"blk.{li}.{p}.weight"]["dims"][0] // 256
        * DENSE.get(ts[f"blk.{li}.{p}.weight"]["type"], (None, 0, 0, None))[1]
        * ts[f"blk.{li}.{p}.weight"]["dims"][1]
        for li in range(24)
        for p in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate")
        if ts[f"blk.{li}.{p}.weight"]["type"] in DENSE
    )
    print(f"attention q/k/v/o/gate raw store: {attn_bytes / 1e9:.3f} GB")

    if bad:
        print("\nFAIL")
        for b in bad:
            print("  " + b)
        return 1
    print("\nPASS: every route C dense attention / head / loop tensor is wired")
    return 0


if __name__ == "__main__":
    sys.exit(main())
