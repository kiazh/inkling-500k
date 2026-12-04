import re
p = r'rust-engine/src/bin/serve-500k.rs'
s = open(p, encoding='utf-8').read()
pat = re.compile(r'(fn (snapshot|restore|capture|repair)\(&self.*?\n)(        \}\n)', re.S)
count = 0
def repl(m):
    global count
    head, name, close = m.group(1), m.group(2), m.group(3)
    if 'gpu.barrier(cmd);' in head.split('fn ' + name)[-1][-40:]:
        return m.group(0)
    count += 1
    return head + '            gpu.barrier(cmd);\n' + close
s2 = pat.sub(repl, s)
open(p, 'w', encoding='utf-8').write(s2)
print('barriers added:', count)
