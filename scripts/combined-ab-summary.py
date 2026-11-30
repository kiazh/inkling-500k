import json, glob, os, statistics, re, sys

raw = sys.argv[1] if len(sys.argv) > 1 else r'C:\Users\kiash\inkling-500k\results\raw\combined-ab'

def load(arm, rep):
    p = os.path.join(raw, f'{arm}-{rep}.jsonl')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.loads(f.readline())

def hashes(name):
    p = os.path.join(raw, f'{name}.err')
    out = []
    if os.path.exists(p):
        for line in open(p, encoding='utf-8', errors='replace'):
            m = re.search(r'logits-hash step (\d+) ([0-9a-f]+) argmax (\d+)', line)
            if m:
                out.append((int(m.group(1)), m.group(2), int(m.group(3))))
    return out

rows = {}
for arm in ('before', 'after'):
    for rep in (1, 2, 3):
        d = load(arm, rep)
        if d:
            rows[(arm, rep)] = d
for arm in ('before', 'after'):
    ds = [rows[(arm, r)] for r in (1, 2, 3) if (arm, r) in rows]
    if not ds:
        print(f'{arm}: no runs'); continue
    p50 = statistics.median(d['p50_ms'] for d in ds)
    toks = statistics.median(d['tok_s'] for d in ds)
    cold = statistics.median(d['cold_mb'] / d['answer_tokens'] for d in ds)
    ttft = statistics.median(d['ttft_ms'] for d in ds)
    mean = statistics.median(d['decode_s'] * 1000 / max(1, d['answer_tokens'] - 1) for d in ds)
    print(f'{arm}: n={len(ds)} p50_med={p50:.2f} ms mean_med={mean:.2f} ms tok/s_med={toks:.2f} cold={cold:.2f} MB/tok TTFT_med={ttft:.0f} ms')
    for r in (1, 2, 3):
        if (arm, r) in rows:
            d = rows[(arm, r)]
            print(f'   {arm}-{r}: p50 {d["p50_ms"]:.2f} tok/s {d["tok_s"]:.2f} cold {d["cold_mb"]/d["answer_tokens"]:.2f} ids {d["answer_ids"][:6]}')

if ('before', 1) in rows and ('after', 1) in rows:
    a = rows[('before', 1)]['answer_ids']
    b = rows[('after', 1)]['answer_ids']
    n = min(len(a), len(b))
    same = next((i for i in range(n) if a[i] != b[i]), n)
    print(f'answer_ids: common prefix {same}/{n}; before {a[:8]} after {b[:8]}')
    hb, ha = hashes('before-1'), hashes('after-1')
    if hb and ha:
        m = min(len(hb), len(ha))
        d = next((i for i in range(m) if hb[i][1] != ha[i][1]), m)
        print(f'logits-hash: common prefix {d}/{m}; first before {hb[0] if hb else None} after {ha[0] if ha else None}')
    else:
        print(f'logits-hash lines: before {len(hb)} after {len(ha)}')

if ('before', 1) in rows and ('after', 1) in rows:
    pb = statistics.median(rows[('before', r)]['p50_ms'] for r in (1, 2, 3) if ('before', r) in rows)
    pa = statistics.median(rows[('after', r)]['p50_ms'] for r in (1, 2, 3) if ('after', r) in rows)
    print(f'measured delta: {pa - pb:+.2f} ms p50 ({(pa/pb-1)*100:+.2f}%)')
    print(f'implied efficiency at 8.35 GB/token: before {8.35/(pb/1000)/320*100:.1f}%  after {8.35/(pa/1000)/320*100:.1f}%')

for name, pat in [('count-before', r'visit-bench baseline.*dispatch ([\d.]+)/tok.*barrier ([\d.]+)/tok.*copy ([\d.]+)/tok'),
                  ('count-after', r'count-commands/token.*dispatch (\d+).*barrier (\d+).*skipped-empty (\d+).*copy (\d+)')]:
    p = os.path.join(raw, name + '.err')
    if os.path.exists(p):
        for line in open(p, encoding='utf-8', errors='replace'):
            m = re.search(pat, line)
            if m:
                print(f'{name}: ' + ' '.join(m.groups()))
