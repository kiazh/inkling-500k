"""Sanity-check the expert dequantizers against the Q8_0 parent on single rows."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from gguf_splice import read_gguf, TYPES
from iq_dequant import dequant, row_bytes

Q = 'models/Inkling-2-Mini-UD-IQ2_XXS.gguf'
P = 'models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf'
qi = read_gguf(Q)
pi = read_gguf(P)
qmap = {e['name']: e for e in qi['infos']}
pmap = {e['name']: e for e in pi['infos']}
qf = open(Q, 'rb')
pf = open(P, 'rb')
dev = 0


def read_row(f, base, e, rowbytes, n, k):
    f.seek(base + (n * k) * 0 + (e * n + rowbytes[1]) * 0)  # unused
    # explicit below


def get_row(f, info_off, dims, tt, e, n, base):
    k, nn = dims[0], dims[1]
    rb = row_bytes(tt, k)
    off = base + (e * nn + n) * rb
    f.seek(off)
    return f.read(rb), k


def quant_row(f, info, e, n, base):
    dims, tt = info['dims'], info['type']
    k, nn = dims[0], dims[1]
    rb = row_bytes(tt, k)
    f.seek(base + info['off'] + (e * nn + n) * rb)
    raw = f.read(rb)
    return dequant(raw, tt, 1, k)[0]


for name in ['blk.0.ffn_gate_up_exps.weight', 'blk.0.ffn_down_exps.weight',
             'blk.5.ffn_gate_up_exps.weight', 'blk.5.ffn_down_exps.weight',
             'blk.9.ffn_gate_up_exps.weight', 'blk.16.ffn_gate_up_exps.weight',
             'blk.20.ffn_gate_up_exps.weight', 'blk.23.ffn_gate_up_exps.weight']:
    e = qmap[name]
    p = pmap[name]
    k, nn = e['dims'][0], e['dims'][1]
    for ex in [0, 7, 63]:
        wq = quant_row(qf, e, ex, 0, qi['data_offset'])
        wp = quant_row(pf, p, ex, 0, pi['data_offset'])
        sname = name.replace('.weight', '.scale')
        s = 1.0
        if sname in qmap:
            qf.seek(qi['data_offset'] + qmap[sname]['off'] + ex * 4)
            s = float(np.frombuffer(qf.read(4), dtype='<f4')[0])
        wqe = wq * s
        corr = float(np.corrcoef(wqe, wp)[0, 1])
        slope = float((wqe @ wp) / (wqe @ wqe))
        rms_q = float(np.sqrt((wqe ** 2).mean()))
        rms_p = float(np.sqrt((wp ** 2).mean()))
        print(f'{name:38s} e{ex:3d} {TYPES[e["type"]][0]:8s} s={s:.3e} '
              f'rms {rms_q:.2e}/{rms_p:.2e} corr={corr:.4f} slope={slope:.4f}')
qf.close(); pf.close()
