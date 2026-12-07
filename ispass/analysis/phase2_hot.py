# T4: how concentrated atomics are: the hottest line's share of all atomics (L1 = every atomic issued), its structure,
# and its atomics per 1000 cycles; thread/warp/CTA senders, global counters, large input
import csv, collections, statistics as st
SIZES = {"histogram": "m4096", "index gather": "m4096", "PageRank push": "l64", "PageRank pull": "l64",
         "random permutation": "l4096", "topological sort": "l256"}
AB = {'hs': 'histogram', 'ig': 'index gather', 'ps': 'PageRank push', 'pl': 'PageRank pull',
      'rp': 'random permutation', 'ts': 'topological sort'}
keep = lambda rid: (lambda m, a, d, z: z == SIZES[AB[a]] and d[5] == '1')(*rid.split('/'))
tot = collections.Counter()
for x in csv.DictReader(open('../share/main_sweep/memory.csv')):
    if x['phase'] == 'all' and x['level'] == 'l1' and keep(x['run_id']):
        tot[x['run_id']] += int(x['in_amo'])
top, top3 = {}, collections.Counter()
for x in csv.DictReader(open('../share/main_sweep/hot_atomics.csv')):
    if x['level'] != 'l1' or not keep(x['run_id']):
        continue
    r = int(x['rank'])
    if r == 1:
        top[x['run_id']] = (int(x['atomics']), x['structure'])
    if r <= 4:
        top3[x['run_id']] += int(x['atomics'])
cyc = {x['run_id']: int(x['cycles']) for x in csv.DictReader(open('../share/main_sweep/runs.csv'))}
T = ['SPSC', 'MPSC-actor', 'MPSC-warp', 'MPSC-CTA']
S = ['thread', 'warp', 'CTA']
rows = []
for m in ('1x4x4', '1x4x16', '4x4x16'):
    for o in '0123':
        for s in '012':
            rids = [r for r in tot if r.startswith(m + '/') and r.split('/')[2][1] == o and r.split('/')[2][3] == s]
            sh = [top[r][0] / tot[r] for r in rids if tot[r]]
            rate = [1000 * top[r][0] / cyc[r] for r in rids if r in top]
            struct = collections.Counter(top[r][1] for r in rids if r in top).most_common(1)[0][0]
            rows.append([m, T[int(o)], S[int(s)], round(st.mean(sh), 3), round(min(sh), 3), round(max(sh), 3), struct,
                         round(st.mean(rate), 2), round(max(rate), 2)])
with open('phase2/P2_T4_hot_lines.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['machine', 'topology', 'sender', 'top_line_share_mean', 'share_min_app', 'share_max_app',
                'top_line_structure', 'top_line_atomics_per_kcycle_mean', 'per_kcycle_max_app'])
    w.writerows(rows)
for r in rows:
    print('%-7s %-10s %-6s top-line share %.3f (%.3f-%.3f) %-8s %6.2f /kcyc (max %.2f)' % tuple(r))
