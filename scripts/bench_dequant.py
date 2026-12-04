import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from gguf_splice import read_gguf
from iq_dequant import dequant, row_bytes

P = 'models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf'
pi = read_gguf(P)
pm = {e['name']: e for e in pi['infos']}
f = open(P, 'rb')
e = pm['blk.0.ffn_gate_up_exps.weight']
k, nn = e['dims'][0], e['dims'][1]
rb = row_bytes(8, k)
# one expert, all 2304 rows
t0 = time.time()
f.seek(pi['data_offset'] + e['off'] + 0 * nn * rb)
raw = f.read(nn * rb)
t1 = time.time()
W = dequant(raw, 8, nn, k)
t2 = time.time()
X = np.random.default_rng(0).standard_normal((8, k)).astype(np.float32)
Y = W @ X.T
t3 = time.time()
print(f'read {len(raw)/1e6:.1f} MB {t1-t0:.3f}s  dequant {t2-t1:.3f}s  gemm {t3-t2:.3f}s  '
      f'array {W.nbytes/1e6:.0f} MB')

# IQ2_XXS 64 rows of one expert
Q = 'models/Inkling-2-Mini-UD-IQ2_XXS.gguf'
qi = read_gguf(Q)
qm = {x['name']: x for x in qi['infos']}
qf = open(Q, 'rb')
e = qm['blk.5.ffn_gate_up_exps.weight']
k, nn = e['dims'][0], e['dims'][1]
rb = row_bytes(16, k)
t0 = time.time()
qf.seek(qi['data_offset'] + e['off'] + 0 * nn * rb)
raw = qf.read(64 * rb)
W = dequant(raw, 16, 64, k)
t1 = time.time()
print(f'IQ2_XXS read {len(raw)/1e6:.2f} MB + dequant 64 rows {t1-t0:.3f}s ({W.nbytes/1e6:.0f} MB)')
f.close(); qf.close()
