import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gguf_splice import read_gguf, TYPES

p = 'models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf'
info = read_gguf(p)
print('tensors', len(info['infos']))
n = 0
for e in info['infos']:
    if 'exps' in e['name']:
        n += 1
        print(f"{e['name']:45s} {TYPES[e['type']][0]:8s} dims={e['dims']}")
print('n expert tensors:', n)
print()
for e in info['infos']:
    print(f"{e['name']:45s} {TYPES[e['type']][0]:8s} dims={e['dims']}")
