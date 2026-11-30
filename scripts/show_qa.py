import re, sys
path = sys.argv[1]
ids = sys.argv[2:]
s = open(path, encoding='utf-8').read()
for qid in ids:
    i = s.find('## ' + qid)
    if i < 0:
        print('missing', qid); continue
    j = s.find('## ', i + 3)
    t = s[i:j if j > 0 else len(s)]
    head = t.splitlines()[0]
    m = re.search(r'```\n(.*?)\n```', t, re.S)
    body = (m.group(1) if m else '').replace('\n', ' ')
    print('===', head)
    print(body[:500])
    print()
