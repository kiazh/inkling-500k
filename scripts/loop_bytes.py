import struct, sys, collections, os, json

path = sys.argv[1]
f = open(path, "rb")
assert f.read(4) == b"GGUF"
ver = struct.unpack("<I", f.read(4))[0]
n_tensors = struct.unpack("<Q", f.read(8))[0]
n_kv = struct.unpack("<Q", f.read(8))[0]

types = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
         7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def rd_str():
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

def rd_val(t):
    if t == 8: return rd_str()
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return [rd_val(et) for _ in range(n)]
    fmt = types[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

meta = {}
for _ in range(n_kv):
    k = rd_str(); t = struct.unpack("<I", f.read(4))[0]; meta[k] = rd_val(t)

tens = []
for _ in range(n_tensors):
    name = rd_str()
    nd = struct.unpack("<I", f.read(4))[0]
    dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
    t = struct.unpack("<I", f.read(4))[0]
    off = struct.unpack("<Q", f.read(8))[0]
    tens.append((name, dims, t, off))

pos = f.tell(); pos = (pos + 31) // 32 * 32
tens.sort(key=lambda x: x[3])
fsize = os.path.getsize(path)
sizes = {}
for i, (name, dims, t, off) in enumerate(tens):
    nxt = tens[i + 1][3] if i + 1 < len(tens) else None
    sizes[name] = (nxt - off) if nxt is not None else (fsize - pos - off)

core_start = meta["inkling2_loop.loop.start"]
core_end = meta["inkling2_loop.loop.end"]
n_passes = meta["inkling2_loop.loop.count"]
n_layer = meta["inkling2_loop.block_count"]
n_exp = meta["inkling2_loop.expert_count"]
n_used = meta["inkling2_loop.expert_used_count"]

layer_cat = collections.defaultdict(lambda: collections.Counter())
layer_tot = collections.Counter()
global_bytes = 0
for name, dims, t, off in tens:
    sz = sizes[name]
    if name.startswith("blk."):
        il = int(name.split(".")[1]); rest = name.split(".", 2)[2]
        if "exps" in rest: c = "exps"
        elif rest.startswith("ffn_gate_inp") or rest.startswith("exp_probs") or rest.startswith("ffn_norm"): c = "ffn_dense"
        elif rest.startswith("loop_"): c = "loop_ctrl"
        else: c = "attn"
        layer_cat[il][c] += sz; layer_tot[il] += sz
    else:
        global_bytes += sz

visits = [1 if (il < core_start or il >= core_end) else n_passes for il in range(n_layer)]
MB = 1e6
MiB = 2**20

def active(il):
    c = layer_cat[il]
    return c["attn"] + c["exps"] * n_used / n_exp + c["ffn_dense"] + c["loop_ctrl"]

# output head: output.weight only (token_embd is a row lookup)
out_head = sizes["output.weight"]

lines = []
def p(s=""):
    print(s); lines.append(s)

p("Inkling 2 Mini loop byte accounting from GGUF tensor offsets")
p("=" * 64)
p(f"file: {os.path.basename(path)}")
p(f"loop.start={core_start} loop.end={core_end} loop.count={n_passes} block={meta['inkling2_loop.attn_res.block_size']}")
p(f"physical layers={n_layer} experts={n_exp} used={n_used} visits={sum(visits)}")
p()
p("layer  visits   total_MiB  attn_MiB  exps_all_MiB  exps_act_MiB  ffn_MiB  loop_MiB  active_MiB")
for il in range(n_layer):
    c = layer_cat[il]
    p(f"{il:5d} {visits[il]:6d} {layer_tot[il]/MiB:11.3f} {c['attn']/MiB:9.3f} {c['exps']/MiB:13.3f} "
      f"{c['exps']*n_used/n_exp/MiB:12.3f} {c['ffn_dense']/MiB:8.3f} {c['loop_ctrl']/MiB:9.3f} {active(il)/MiB:11.3f}")

p()
cat_tot = collections.Counter()
cat_act = collections.Counter()
for il in range(n_layer):
    c = layer_cat[il]
    cat_tot["attn"] += c["attn"] * visits[il]
    cat_tot["exps"] += c["exps"] * visits[il]
    cat_act["exps"] += c["exps"] * n_used / n_exp * visits[il]
    cat_tot["ffn_dense"] += c["ffn_dense"] * visits[il]
    cat_tot["loop_ctrl"] += c["loop_ctrl"] * visits[il]
    cat_tot["total"] += layer_tot[il] * visits[il]

p("Per-token weight traffic (visits applied):")
p(f"  attention          {cat_tot['attn']/MiB:10.2f} MiB  {cat_tot['attn']/MB:8.2f} MB")
p(f"  experts (all)      {cat_tot['exps']/MiB:10.2f} MiB  (reference, not read)")
p(f"  experts (8/128)    {cat_act['exps']/MiB:10.2f} MiB  {cat_act['exps']/MB:8.2f} MB")
p(f"  ffn dense          {cat_tot['ffn_dense']/MiB:10.2f} MiB  {cat_tot['ffn_dense']/MB:8.2f} MB")
p(f"  loop control       {cat_tot['loop_ctrl']/MiB:10.2f} MiB  {cat_tot['loop_ctrl']/MB:8.2f} MB")
p(f"  output head        {out_head/MiB:10.2f} MiB  {out_head/MB:8.2f} MB")
weights = cat_tot['attn'] + cat_act['exps'] + cat_tot['ffn_dense'] + cat_tot['loop_ctrl'] + out_head
p(f"  weight total       {weights/MiB:10.2f} MiB  {weights/MB:8.2f} MB")
p(f"  global tensors     {global_bytes/MiB:10.2f} MiB (embd+head+norm; head counted above)")

kv_global = 8 * 500000 * 8 * 128 * 2 * 18 / 32
kv_swa = 40 * 1024 * 8 * 128 * 2 * 18 / 32
p()
p("KV traffic at 500K (q4_0, 18 bytes per 32 values):")
p(f"  8 global visits  {kv_global/MB:8.3f} MB")
p(f"  40 SWA visits    {kv_swa/MB:8.3f} MB")
p(f"  KV total         {(kv_global+kv_swa)/MB:8.3f} MB")
p(f"  weights + KV     {(weights+kv_global+kv_swa)/MB:8.3f} MB")
p(f"  at 255 GB/s      {(weights+kv_global+kv_swa)/255e9*1e3:8.2f} ms = {255e9/(weights+kv_global+kv_swa):.2f} tok/s")

p()
p("One core pass (12 layers, 8/128 experts):")
one_pass = sum(active(il) for il in range(core_start, core_end))
p(f"  {one_pass/MiB:8.2f} MiB = {one_pass/MB:.2f} MB")
p("Two core passes (hypothetical wavefront removing 2 of 3 visits):")
p(f"  {2*one_pass/MB:8.2f} MB")
p("Hypothetical totals:")
for k, label in ((1, "one pass removed"), (2, "two passes removed (single-pass core)")):
    tot = (weights + kv_global + kv_swa) - k * one_pass
    p(f"  {label:42s} {tot/MB:8.2f} MB  {tot/255e9*1e3:6.2f} ms  {255e9/tot:5.1f} tok/s")

p()
p("Reuse distance for a core layer (between end of visit p and start of visit p+1):")
p("  always 11 intervening core layer visits")
for il in (core_start, 11, 12, core_end - 1):
    others = [j for j in range(core_start, core_end) if j != il]
    wgap = sum(active(j) for j in others)
    glob = sum(1 for j in others if not meta["inkling2_loop.attention.sliding_window_pattern"][j])
    kvgap = glob * 500000 * 8 * 128 * 2 * 18 / 32 + (len(others) - glob) * 1024 * 8 * 128 * 2 * 18 / 32
    p(f"  layer {il:2d}: weights {wgap/MB:7.2f} MB + KV {kvgap/MB:7.2f} MB = {(wgap+kvgap)/MB:7.2f} MB total gap traffic")

p()
p("Cache geometry:")
p(f"  Infinity Cache (handoff figure) 96 MB")
p(f"  one core layer active set {one_pass/(core_end-core_start)/MB:.2f} MB -> fits")
p(f"  two adjacent core layers  {2*one_pass/(core_end-core_start)/MB:.2f} MB -> does not fit")
p(f"  core active one pass      {one_pass/MB:.2f} MB -> does not fit ({one_pass/MB/96:.1f}x)")

p()
p("Visit-weighted expert bytes by section:")
for label, rng in (("prelude 0-5", range(0, core_start)), ("core 6-17", range(core_start, core_end)), ("postlude 18-23", range(core_end, n_layer))):
    allb = sum(layer_cat[il]["exps"] for il in rng)
    actb = allb * n_used / n_exp
    v = 1 if label != "core 6-17" else n_passes
    p(f"  {label:15s} all={allb/MB:7.2f} MB  active/visit={actb/MB:6.2f} MB  visits={v}  per-token={v*actb/MB:6.2f} MB")

with open(sys.argv[2], "w") as o:
    o.write("\n".join(lines) + "\n")
