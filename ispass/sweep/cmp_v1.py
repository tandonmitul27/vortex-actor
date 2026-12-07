# every v2 run vs v1: cycles must be identical (the v2 counters only observe); prints DIFF lines and a tally
import re
def load(p):
    d = {}
    for ln in open(p):
        x = ln.split()
        if len(x) > 4 and x[0].startswith('build'):
            c = re.search(r'cycles=(\d+)', ln)
            d[tuple(x[:4])] = (x[4], c.group(1) if c else None)
    return d
v1 = load('../ispass_final/runs.txt'); v2 = load('runs.txt')
same = diff = new = 0
for k, (st, c) in v2.items():
    k1 = (('build_b4c64',) + k[1:]) if k[0] == 'build_b4c64m' else k
    o = v1.get(k1)
    if st != 'PASS' or not o or o[0] != 'PASS': new += 1; continue
    if c == o[1]: same += 1
    else: diff += 1; print('DIFF', *k, 'v2', c, 'v1', o[1])
print(f'v2 runs {len(v2)}: identical {same}, DIFF {diff}, no v1 PASS to compare {new}')
