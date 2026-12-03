"""Inspect a GGUF over HTTP Range: header, metadata, every tensor, bytes, active bytes/token.

CPU only, no GPU, no full download. Fetches only the front of the file (default 64 MiB,
lazily more if a header is unusually large), parses the GGUF header and tensor infos, and
reports per-tensor name/type/dims/offset plus a class census in bytes and bits/weight.

Usage:
    python scripts/ora-gguf-inspect.py --url <resolve-url> [--bytes 67108864] [--json out.json]
    python scripts/ora-gguf-inspect.py models/foo.gguf              # local file also works

The tensor visit model is read from GGUF metadata when present (loop.start/end/count,
expert_used_count), so bytes/token is computed for the file's own architecture rather than
for a hard-coded guess.
"""

import argparse
import collections
import json
import struct
import sys
import urllib.request

# ggml type id -> (name, weights per block, bytes per block).
# 40/42 are the 2026 additions (NVFP4, Q2_0) used by the Inkling ecosystem.
BLOCK = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
    41: ("Q4_0_4_4", 32, 18), 42: ("Q2_0", 64, 18),
}

SCALAR = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
          5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1), 10: ("<Q", 8), 11: ("<q", 8),
          12: ("<d", 8)}


class RangeFile:
    """Seekable-ish read-only view of a remote file backed by HTTP Range requests."""

    def __init__(self, url, window):
        self.url = url
        self.window = window
        self.pos = 0
        self.buf = b""
        self.base = 0
        self.total = None
        self.requests = 0
        self.fetched = 0

    def _get(self, start, length):
        req = urllib.request.Request(self.url, headers={
            "Range": f"bytes={start}-{start + length - 1}",
            "User-Agent": "ora-gguf-inspect/1.0",
        })
        with urllib.request.urlopen(req, timeout=120) as r:
            self.requests += 1
            if self.total is None:
                cr = r.headers.get("Content-Range")
                if cr:  # e.g. "bytes 0-67108863/7764270688"
                    try:
                        self.total = int(cr.rsplit("/", 1)[1])
                    except ValueError:
                        pass
                elif r.status == 200:
                    self.total = int(r.headers.get("Content-Length", 0)) or None
            data = r.read()
        self.fetched += len(data)
        return data

    def read(self, n):
        end = self.pos + n
        if end > self.base + len(self.buf):
            # Grow the window so ordinary header parsing never re-requests.
            want = max(self.window, end - self.base)
            self.buf = self._get(0, want)
            self.base = 0
        out = self.buf[self.pos - self.base:end - self.base]
        if len(out) != n:
            raise SystemExit(f"short read at {self.pos}: wanted {n}, got {len(out)} "
                             f"(window {len(self.buf)} bytes; raise --bytes)")
        self.pos = end
        return out

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def skip(self, t):
        if t in SCALAR:
            self.read(SCALAR[t][1])
        elif t == 8:
            self.string()
        elif t == 9:
            et, n = self.u32(), self.u64()
            for _ in range(n):
                self.skip(et)
        else:
            raise ValueError(f"unknown metadata type {t}")


def read_meta_value(r, t):
    if t in SCALAR:
        fmt, size = SCALAR[t]
        v = struct.unpack(fmt, r.read(size))[0]
        return bool(v) if t == 7 else v
    if t == 8:
        return r.string()
    if t == 9:
        et, n = r.u32(), r.u64()
        return [read_meta_value(r, et) for _ in range(n)]
    raise ValueError(f"unknown metadata type {t}")


def n_elements(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def nbytes(n, tt):
    if tt not in BLOCK:
        raise ValueError(f"unhandled ggml type {tt}")
    _, w, b = BLOCK[tt]
    if n % w:
        # Some tensors are padded per-row; report the floor and flag it.
        return (n // w) * b
    return n // w * b


def parse(r):
    magic = r.read(4)
    if magic != b"GGUF":
        raise SystemExit(f"not a GGUF file (magic {magic!r})")
    version = r.u32()
    n_tensors = r.u64()
    n_kv = r.u64()
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        t = r.u32()
        meta[key] = read_meta_value(r, t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        off = r.u64()
        tensors.append({"name": name, "dims": dims, "type": tt, "offset": off})
    header_end = r.pos
    align = meta.get("general.alignment", 32) or 32
    data_start = (header_end + align - 1) // align * align
    return version, meta, tensors, header_end, data_start, align


def layer_of(name):
    if name.startswith("blk."):
        try:
            return int(name.split(".")[1])
        except ValueError:
            return None
    return None


def klass(name):
    """Coarse class, finer than ptq_census: split experts gate/up/down and attn q/k/v/o."""
    n = name
    if n in ("output.weight",):
        return "head"
    if n in ("token_embd.weight", "output_norm.weight"):
        return "embed"
    if "exps" in n or ".ffn_gate_exps" in n:
        for k in ("gate_up_exps", "down_exps", "gate_exps", "up_exps"):
            if k in n:
                return "experts." + ("gate_up" if k == "gate_up_exps"
                                     else k.replace("_exps", ""))
        return "experts.other"
    for k in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv",
              "attn_gate", "attn_q_norm", "attn_k_norm"):
        if k in n:
            return "attn." + k.replace("attn_", "")
    if "loop" in n or "control" in n:
        return "control"
    if ".ffn_" in n and "exps" not in n:
        return "dense_ffn"
    if "norm" in n:
        return "norm"
    return "other"


def visits(n, loop):
    """How many times per token a tensor's bytes are read."""
    l = layer_of(n)
    if l is None:
        return 1
    ls, le, lc = loop
    return lc if (ls <= l < le) else 1  # le is exclusive: loop.end=18 -> layers 6..17


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", help="local .gguf path")
    ap.add_argument("--url", help="HTTP(S) URL, e.g. the HF /resolve/main/ URL")
    ap.add_argument("--bytes", type=int, default=64 * 1024 * 1024)
    ap.add_argument("--json", help="write full tensor table + census here")
    ap.add_argument("--limit", type=int, default=0, help="print at most N tensor rows")
    args = ap.parse_args()

    if not args.target and not args.url:
        raise SystemExit("need a local path or --url")

    if args.target:
        f = open(args.target, "rb")
        class R:
            pos = 0
            def read(self, n):
                self.pos += n
                return f.read(n)
            def u32(self): return struct.unpack("<I", self.read(4))[0]
            def u64(self): return struct.unpack("<Q", self.read(8))[0]
            def string(self): return self.read(self.u64()).decode("utf-8", "replace")
        r = R()
        total_size = None
        label = args.target
    else:
        r = RangeFile(args.url, args.bytes)
        label = args.url
        total_size = None

    version, meta, tensors, header_end, data_start, align = parse(r)
    total_size = getattr(r, "total", None)

    for t in tensors:
        t["bytes"] = nbytes(n_elements(t["dims"]), t["type"])
        t["params"] = n_elements(t["dims"])
        t["class"] = klass(t["name"])
        t["type_name"] = BLOCK.get(t["type"], (f"?{t['type']}", 1, 0))[0]

    arch = meta.get("general.architecture", "llama")
    M = lambda k: meta.get(f"{arch}.{k}")

    def first(*keys):
        for k in keys:
            v = M(k)
            if v is not None:
                return v
        return None

    n_layers = first("block_count") or 0
    loop_start = first("loop.start", "loop_start") or 6
    loop_end = first("loop.end", "loop_end") or 18
    loop_count = first("loop.count", "loop_count") or 3
    used = first("expert_used_count") or 8
    n_expert = first("expert_count") or 128
    loop = (loop_start, loop_end, loop_count)

    stored = collections.defaultdict(float)
    stored_p = collections.defaultdict(int)
    active = collections.defaultdict(float)
    active_p = collections.defaultdict(int)
    types = collections.defaultdict(lambda: [0, 0.0])

    for t in tensors:
        c, b, p = t["class"], t["bytes"], t["params"]
        stored[c] += b
        stored_p[c] += p
        types[t["type_name"]][0] += p
        types[t["type_name"]][1] += b
        v = visits(t["name"], loop)
        if c.startswith("experts."):
            af = used / n_expert
            active[c] += b * af * v
            active_p[c] += p * af * v
        elif c == "embed":
            continue  # token_embd is a lookup, not a stream; output_norm is tiny
        else:
            active[c] += b * v
            active_p[c] += p * v

    tot_s = sum(stored.values())
    tot_s_p = sum(stored_p.values())
    tot_a = sum(active.values())
    tot_a_p = sum(active_p.values())

    out = []
    out.append(f"target: {label}")
    if total_size:
        out.append(f"remote size: {total_size/1e9:.3f} GB ({total_size} bytes)")
    out.append(f"gguf v{version}  tensors={len(tensors)}  kv={len(meta)}  align={align}  "
               f"header_end={header_end}  data_start={data_start}")
    if getattr(r, "requests", 0):
        out.append(f"range: {r.requests} request(s), {r.fetched/2**20:.1f} MiB pulled")
    out.append(f"params: {tot_s_p/1e9:.2f}B stored, {tot_a_p/1e9:.3f}B token-active")
    out.append(f"file bpw (weights): {8*tot_s/tot_s_p:.3f}   "
               f"active bpw: {8*tot_a/tot_a_p:.3f}")
    out.append("")
    out.append("architecture:")
    for k in sorted(meta):
        if any(s in k for s in ("block_count", "loop", "expert", "embedding_length",
                                "head_count", "context_length", "attention.", "feed_forward",
                                "rope", "arch")):
            v = meta[k]
            if isinstance(v, list) and len(v) > 8:
                v = f"[{len(v)} items] {v[:8]}..."
            out.append(f"  {k} = {v}")
    out.append("")
    hdr = (f"{'class':22s} {'params B':>9s} {'store MB':>9s} {'bpw':>6s} "
           f"{'MB/token':>9s} {'share':>7s}")
    out.append(hdr)
    order = (["attn." + k for k in ("q", "k", "v", "output", "qkv", "gate",
                                   "q_norm", "k_norm")]
             + ["control", "dense_ffn", "norm"]
             + ["experts." + k for k in ("gate", "up", "gate_up", "down", "other")]
             + ["head", "embed", "other"])
    for c in order:
        if c not in stored:
            continue
        out.append(f"{c:22s} {stored_p[c]/1e9:9.2f} {stored[c]/2**20:9.1f} "
                   f"{8*stored[c]/stored_p[c] if stored_p[c] else 0:6.2f} "
                   f"{active[c]/2**20:9.1f} "
                   f"{100*active[c]/tot_a if tot_a else 0:6.1f}%")
    out.append(f"{'TOTAL':22s} {tot_s_p/1e9:9.2f} {tot_s/2**20:9.1f} "
               f"{8*tot_s/tot_s_p:6.2f} {tot_a/2**20:9.1f}  100.0%")
    out.append("")
    out.append(f"visit model: loop layers {loop_start}-{loop_end} x{loop_count}, "
               f"experts {used}/{n_expert}")
    out.append(f"ACTIVE bytes/token = {tot_a/1e9:.3f} GB")
    out.append("")
    out.append("type histogram:")
    for tn, (p, b) in sorted(types.items(), key=lambda kv: -kv[1][1]):
        out.append(f"  {tn:10s} params={p/1e9:7.3f}B bytes={b/2**20:8.1f} MiB "
                   f"eff_bpw={8*b/p if p else 0:5.2f}")
    text = "\n".join(out)
    print(text)

    if args.json:
        # The tokenizer tables (merges ~10 MB, tokens ~5 MB per file) are irrelevant to a
        # tensor census and would bloat the repo by ~60 MB. Record that they were dropped.
        omit = [k for k in meta if k.startswith("tokenizer.")]
        kept = {k: (v.hex() if isinstance(v, bytes) else v)
                for k, v in meta.items() if not k.startswith("tokenizer.")}
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({
                "target": label, "version": version, "header_end": header_end,
                "data_start": data_start, "align": align,
                "remote_size": total_size,
                "metadata": kept,
                "metadata_omitted": omit,
                "tensors": tensors,
                "census": {c: {"params": stored_p[c], "store_bytes": stored[c],
                               "bpw": 8 * stored[c] / stored_p[c] if stored_p[c] else 0,
                               "active_bytes": active[c], "active_params": active_p[c]}
                           for c in stored},
                "totals": {"store_bytes": tot_s, "params": tot_s_p,
                           "active_bytes": tot_a, "active_params": tot_a_p,
                           "file_bpw": 8 * tot_s / tot_s_p,
                           "active_bpw": 8 * tot_a / tot_a_p},
                "visit_model": {"loop_start": loop_start, "loop_end": loop_end,
                                "loop_count": loop_count, "used": used,
                                "n_expert": n_expert},
            }, fh, indent=1)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
