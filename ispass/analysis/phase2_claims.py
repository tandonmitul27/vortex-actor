# T3: claim atomics per app message (atomics on queue tail/head counters arriving at L1) vs the prediction
# from how many distinct destination queues a sending warp (16 lanes) or CTA (256 staged messages) hits
import csv, collections, statistics as st
SIZES = {"histogram": "m4096", "index gather": "m4096", "PageRank push": "l64", "PageRank pull": "l64",
         "random permutation": "l4096", "topological sort": "l256"}
AB = {'hs': 'histogram', 'ig': 'index gather', 'ps': 'PageRank push', 'pl': 'PageRank pull',
      'rp': 'random permutation', 'ts': 'topological sort'}
GEO = {"1x4x4": (1, 4, 4), "1x4x16": (1, 4, 16), "4x4x16": (4, 4, 16)}


def queues(m, o):
    c, w, t = GEO[m]
    n = c * w * t
    return {"1": n, "2": n // t, "3": c}[o]


def predicted(m, o, s, cta=None):
    """claims per message if every lane sends at once to a uniform random queue; a CTA flush batches cta messages"""
    c, w, t = GEO[m]
    cta = cta or w * t
    if o == "0":
        return 0.0
    q = queues(m, o)
    k = {"0": 1, "1": t, "2": cta}[s]
    return q * (1 - (1 - 1 / q) ** k) / k


msgs = collections.defaultdict(list)
for x in csv.DictReader(open('../share/main_sweep/runs.csv')):
    if x['design'][5] in '12':
        msgs[(x['machine'], x['app'], x['size'])].append(int(x['messages_published']))
am = {k: st.median(v) for k, v in msgs.items()}
amo = collections.Counter()
for x in csv.DictReader(open('../share/main_sweep/memory.csv')):
    if x['phase'] != 'all' or x['level'] != 'l1' or x['structure_group'] != 'index':
        continue
    m, a, d, z = x['run_id'].split('/')
    if z != SIZES[AB[a]] or d[5] != '1':
        continue
    amo[(m, AB[a], d[1], d[3])] += int(x['in_amo'])

T = ['SPSC', 'MPSC-actor', 'MPSC-warp', 'MPSC-CTA']
S = ['thread', 'warp', 'CTA']
rows = []
for m in GEO:
    for o in '0123':
        for s in '012':
            v = [amo[(m, a, o, s)] / am[(m, a, SIZES[a])] for a in SIZES]
            rows.append([m, T[int(o)], S[int(s)], queues(m, o) if o != '0' else '', round(predicted(m, o, s), 3),
                         round(predicted(m, o, s, 256), 3) if s == '2' else '',
                         round(st.mean(v), 3), round(min(v), 3), round(max(v), 3)])
with open('phase2/P2_T3_claims.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['machine', 'topology', 'sender', 'destination_queues', 'predicted_claims_per_msg',
                'roadmap_prediction_256_batch',
                'measured_mean', 'measured_min_app', 'measured_max_app'])
    w.writerows(rows)
for r in rows:
    print('%-7s %-10s %-6s Q=%-4s pred %.3f (256: %5s) meas %.3f (%.3f-%.3f)' % tuple(r))
