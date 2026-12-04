import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from gguf_splice import read_gguf, TYPES

info = read_gguf('models/Inkling-2-Mini-UD-IQ2_XXS.gguf')
n = 0
for e in info['infos']:
    if 'exps' in e['name']:
        n += 1
        print(f"{e['name']:45s} {TYPES[e['type']][0]:8s} dims={e['dims']}")
print('n expert tensors:', n)
