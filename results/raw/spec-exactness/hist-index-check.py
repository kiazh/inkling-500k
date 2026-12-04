#!/usr/bin/env python3
"""CPU replica of serve-500k's SpecHist stack, the visit schedule, and the
3-tap conv taps at layer 6 pass 0.

No GPU. Every index below is copied from the Rust it mirrors:

  SpecHist::new    serve-500k.rs 4006-4078   (7 rows/site: 3 pre-pass + 4 batch)
  snapshot         4080-4095                 slot 2,1,0 -> stack 0,1,2
  restore          4097-4109                 stack 0,1,2 -> slot 2,1,0
  capture          4111-4119                 acts -> stack 3..6, 4 rows
  repair           4121-4132                 stack 3+A-lag -> slot lag
  conv_rows.comp   t=0: hist0,hist1,hist2
                   t=1: x0,hist0,hist1
                   t=2: x1,x0,hist0
                   t=3: x2,x1,x0

The tags are (pass, token): a row's value is 100*pass + token + 1, so a stack
row names the pass it came from. K/V rows are 1024 words, post/FFN 2304.

Checks:
  C1  capture copy lengths and offsets (k/v vs post/ffn)
  C2  repair copy lengths and offsets
  C3  which pass the layer-site slot 0..2 holds after one full pass, A=3:
      current caps (every pass captures) vs the pass-0-only caps
  C4  the 3-tap conv history the m=4 batch uses for rows 0..3 at layer 6
  C5  the m=1 reference taps with INKLING_PASS0_HIST off vs on
  C6  which tap differs between the two arms at rows 0..3
"""
import sys

NKV_ROWS = 1024
PASSES = 3
TOKENS = 4
A = 3  # full acceptance, --spec-exact oracle


def make_visits():
    v = []
    for il in range(6):
        v.append(dict(il=il, pass_=0, slot=il, shared=False))
    for p in range(PASSES):
        for il in range(6, 18):
            shared = p > 0 and il in (11, 17)
            slot = il if (p == 0 or shared) else 24 + (p - 1) * 12 + (il - 6)
            v.append(dict(il=il, pass_=p, slot=slot, shared=shared))
    for il in range(18, 24):
        v.append(dict(il=il, pass_=0, slot=il, shared=False))
    return v


class Site:
    def __init__(self, name, rows):
        self.name, self.rows = name, rows
        self.stack = 0  # byte offset, set in build
        self.words = [0] * (7 * rows)

    def put(self, row, tag):
        for i in range(self.rows):
            self.words[row * self.rows + i] = tag

    def get(self, row):
        return self.words[row * self.rows]

    def copy(self, src_row, dst_row):
        s, n = src_row * self.rows, self.rows
        self.words[dst_row * self.rows:dst_row * self.rows + n] = \
            self.words[s:s + n]


def build():
    sites, layer, slot, shared = [], [None] * 24, [None] * 24, [None] * 2
    for li in range(24):
        layer[li] = []
        for kind, rows in (("k", NKV_ROWS), ("v", NKV_ROWS), ("p", 2304), ("f", 2304)):
            layer[li].append(len(sites))
            sites.append(Site(f"L{li}.{kind}", rows))
    # chain.slots is 24 entries: idx 0..11 = pass 1, 12..23 = pass 2; the two
    # shared layers (11,17) have no slot.
    for idx in range(24):
        il = 6 + idx % 12
        if il in (11, 17):
            slot[idx] = None
            continue
        slot[idx] = []
        for kind, rows in (("k", NKV_ROWS), ("v", NKV_ROWS), ("p", 2304), ("f", 2304)):
            slot[idx].append(len(sites))
            sites.append(Site(f"S{idx}.{kind}", rows))
    for k in range(2):
        shared[k] = []
        for kind, rows in (("k", NKV_ROWS), ("v", NKV_ROWS), ("p", 2304), ("f", 2304)):
            shared[k].append(len(sites))
            sites.append(Site(f"X{k}.{kind}", rows))
    off = 0
    for s in sites:
        s.stack = off
        off += 7 * s.rows * 4
    return sites, layer, slot, shared, off


def caps_for(visits, layer, slot, shared, pass0_only):
    caps = [[] for _ in visits]
    for vi, v in enumerate(visits):
        li, li_sites = v["il"], layer[v["il"]]
        # pass-0-only: what the patch changes
        if not pass0_only or v["pass_"] == 0:
            caps[vi] += [li_sites[2], li_sites[3]]
            if not v["shared"]:
                caps[vi] += [li_sites[0], li_sites[1]]
        if not v["shared"] and v["slot"] != li:
            si = v["slot"] - 24
            caps[vi] += [x for x in slot[si] if x is not None]
        elif v["shared"]:
            shi = 0 if li == 11 else 1
            if v["pass_"] == 2:
                caps[vi] += [shared[shi][2], shared[shi][3]]
        elif li in (11, 17) and v["pass_"] == 0:
            shi = 0 if li == 11 else 1
            caps[vi] += [shared[shi][0], shared[shi][1]]
    return caps


def run_pass(sites, visits, caps, tag_prefix, batch_tag_of, log):
    """One m=4 verify pass: each visit captures 4 batch rows (pass-0-only caps
    means passes 1/2 do not touch the layer-site k/v).  The tags written are
    batch_tag(pass, token) for the visit's own pass."""
    for vi, v in enumerate(visits):
        t = batch_tag_of(v["pass_"], vi)
        for si in caps[vi]:
            s = sites[si]
            for r in range(TOKENS):
                s.put(3 + r, t[r])
                log.append(("capture", vi, v["il"], v["pass_"], s.name, 3 + r,
                            s.stack + (3 + r) * s.rows * 4, 0, s.rows * 4))


def repair(sites, a, log):
    for s in sites:
        for lag in range(3):
            row = 3 + a - lag
            log.append(("repair", -1, -1, -1, s.name, row,
                        s.stack + row * s.rows * 4, lag * s.rows * 4, s.rows * 4))
        for lag in range(3):
            s.copy(3 + a - lag, lag)


def main():
    sites, layer, slot, shared, arena_bytes = build()
    visits = make_visits()
    log = []
    batch_tag_of = lambda p, vi: [100 * p + r + 1 for r in range(TOKENS)]

    print(f"sites {len(sites)} arena {arena_bytes} B "
          f"({arena_bytes/1e6:.2f} MB), 7 rows/site")
    print(f"visits {len(visits)}, visit 6 = layer {visits[6]['il']} "
          f"pass {visits[6]['pass_']} slot {visits[6]['slot']}")

    # ---- C1 / C2: lengths and offsets, layer 6, 4-row capture / 3-row repair
    s6 = [sites[i] for i in layer[6]]
    print("\nC1 layer 6 site table (stack base, row bytes, 4-row capture):")
    for s in s6:
        print(f"  {s.name:6} rows {s.rows:4} row_bytes {s.rows*4:5} "
              f"stack {s.stack:6} capture src 0 dst {s.stack + 3*s.rows*4:6} "
              f"len {TOKENS*s.rows*4:5}   repair dst 0/ {s.rows*4}/ {2*s.rows*4} "
              f"len {s.rows*4}")
    print("\nC2 repair offsets for A=3: stack 6,5,4 -> slot 0,1,2")
    for lag in range(3):
        print(f"  lag {lag}: stack row {3+A-lag} @ {s6[0].stack + (3+A-lag)*s6[0].rows*4}"
              f" -> slot {lag} @ {lag*s6[0].rows*4}; len {s6[0].rows*4} (k/v)")
    print(f"  post/ffn: len 2304*4 = 9216 B/row; "
          f"capture {TOKENS*2304*4} B; repair {2304*4} B")

    # ---- C3: which pass ends up in the layer-site slot 0..2 after one pass
    for pass0_only in (False, True):
        sites2, layer2, slot2, shared2, _ = build()
        caps = caps_for(visits, layer2, slot2, shared2, pass0_only)
        run_pass(sites2, visits, caps, "p", batch_tag_of, [])
        repair(sites2, A, [])
        tags = [sites2[i].get(lag) for lag in range(3)
                for i in [layer2[6][0]]]
        print(f"\nC3 caps pass0_only={pass0_only}: L6.hist_k slots after repair(3) "
              f"= {tags}  (expected 100*pass+token)")
        print(f"    L6.k stack rows 3..6 = "
              f"{[sites2[layer2[6][0]].get(r) for r in range(3, 7)]}")

    # ---- C4: the batch taps at visit 6
    print("\nC4 m=4 batch conv taps at visit 6 (row: h0,h1,h2):")
    for t in range(TOKENS):
        h = []
        for k in range(1, 4):
            if t - k >= 0:
                h.append(f"x[{t-k}]")
            else:
                h.append(f"hist[{k-t-1}]")
        print(f"  row {t}: {', '.join(h)}")

    # ---- C5 / C6: reference taps, pass-0-history off vs on
    # S0 is the pass-start history [P(last),P(last-1),P(last-2)] from repair.
    S0 = ["P(prev3)", "P(prev2)", "P(prev1)"]
    for pass0_on in (False, True):
        print(f"\nC5 m=1 reference history taps, INKLING_PASS0_HIST="
              f"{'on' if pass0_on else 'off'}:")
        for t in range(TOKENS):
            if pass0_on:
                h = [f"P{t}(row{t-1})" if t >= 1 else S0[0],
                     S0[0] if t >= 1 else S0[1],
                     S0[1] if t >= 1 else S0[2]]
                # row 0 taps S0; row t>=1 has its own pass-0 rows, preceded by S0
                if t >= 2:
                    h = [f"P{t}(r{t-1})", f"P{t}(r{t-2})", S0[0]]
                if t == 1:
                    h = ["P1(r0)", S0[0], S0[1]]
                if t == 3:
                    h = ["P3(r2)", "P3(r1)", "P3(r0)"]
                # the model-correct taps are the batch's: P0(r{t-1}),...
                h = [f"P0(r{t-k})" if t-k >= 0 else S0[k-t-1] for k in (1, 2, 3)]
            else:
                # l.hist_* is left at pass 2 after each reference token, so every
                # row >= 1 starts from the pass-2 state
                h = [f"P2(r{t-k})" if t-k >= 0 else S0[k-t-1] for k in (1, 2, 3)]
            print(f"  row {t}: {', '.join(h)}")

    print("\nC6 tap that differs between the arms, per row:")
    for t in range(TOKENS):
        ref = [f"P2(r{t-k})" if t-k >= 0 else S0[k-t-1] for k in (1, 2, 3)]
        spec = [f"P0(r{t-k})" if t-k >= 0 else S0[k-t-1] for k in (1, 2, 3)]
        diff = [i for i in range(3) if ref[i] != spec[i]]
        print(f"  row {t}: {'none -- exact' if not diff else 'taps ' + str(diff)}")

    print("\nVerdict: the capture/repair lengths are right (4096/9216 B per row; "
          "4-row capture 16384/36864 B); the defect is WHICH PASS's rows the "
          "layer sites capture: caps[vi] pushes the layer sites on every pass, so "
          "the pass-1/2 captures overwrite the pass-0 rows and repair(3) hands "
          "pass 0 the pass-2 history.  With the m=1 reference default (PASS0_HIST "
          "off) the reference itself uses the pass-2 tap for rows 1..3 while the "
          "m=4 batch uses the pass-0 rows -> row 0 exact, rows 1..3 differ.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
