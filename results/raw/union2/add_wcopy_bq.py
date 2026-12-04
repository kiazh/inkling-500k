import re, pathlib
for name in [r'rust-engine/src/bin/prefill-chain.rs', r'rust-engine/src/bin/serve-500k.rs']:
    p = pathlib.Path(name)
    s = p.read_text(encoding='utf-8')
    out, n = [], 0
    for m in re.finditer(r'WCopyPush \{[^}]*\}', s):
        blk = m.group(0)
        if 'bq:' in blk:
            continue
        new = blk[:-1].rstrip() + ' bq: 64 }'
        out.append((m.start(), m.end(), new))
    for a, b, new in reversed(out):
        s = s[:a] + new + s[b:]
        n += 1
    p.write_text(s, encoding='utf-8')
    print(name, 'initializers updated:', n)
