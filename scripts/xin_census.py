import os, re, hashlib, sys
import numpy as np

root = 'results/raw'
items = {}
for dirpath, dirs, files in os.walk(root):
    if 'xin.bin' not in files:
        continue
    rel = os.path.relpath(dirpath, root).replace('\\', '/')
    m = re.search(r'l(\d+)$', rel)
    if not m:
        continue
    layer = int(m.group(1))
    p = os.path.join(dirpath, 'xin.bin')
    b = open(p, 'rb').read()
    h = hashlib.sha256(b).hexdigest()[:12]
    items.setdefault(layer, []).append((rel, h, b))

for layer in sorted(items):
    print(f'layer {layer}: {len(items[layer])} files')
    for rel, h, b in items[layer]:
        v = np.frombuffer(b, dtype='<f4')
        print(f'   {rel:28s} {h} rms={np.sqrt((v*v).mean()):.4f} max={np.abs(v).max():.3f}')
