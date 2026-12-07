# T1/T2: warp-cycles and instructions per app message, by runtime step, per topology and machine
# (thread senders, global counters, large input; mean over the 6 apps)
import csv, collections, statistics as st
SIZES = {"histogram": "m4096", "index gather": "m4096", "PageRank push": "l64", "PageRank pull": "l64",
         "random permutation": "l4096", "topological sort": "l256"}
AB = {'hs': 'histogram', 'ig': 'index gather', 'ps': 'PageRank push', 'pl': 'PageRank pull',
      'rp': 'random permutation', 'ts': 'topological sort'}
S = ['issue', 'scrb', 'head', 'fetch', 'wait', 'idle']
STEPS = ['main', 'claim', 'publish', 'recv', 'handler', 'term', 'done', 'loop', 'other']


def load(sender='0', term='1'):
    msgs = collections.defaultdict(list)
    for x in csv.DictReader(open('../share/main_sweep/runs.csv')):
        if x['design'][5] in '12':
            msgs[(x['machine'], x['app'], x['size'])].append(int(x['messages_published']))
    am = {k: st.median(v) for k, v in msgs.items()}
    cyc = collections.defaultdict(collections.Counter)
    ins = collections.defaultdict(collections.Counter)
    state = collections.defaultdict(collections.Counter)
    for x in csv.DictReader(open('../share/main_sweep/steps.csv')):
        if x['phase'] != 'all':
            continue
        m, a, d, z = x['run_id'].split('/')
        app = AB[a]
        if z != SIZES[app] or d[3] != sender or d[5] != term:
            continue
        n = am[(m, app, z)]
        cyc[(m, app, d[1])][x['step']] += sum(int(x[s + '_cycles']) for s in S) / n
        ins[(m, app, d[1])][x['step']] += int(x['warp_instructions']) / n
        for s in S:
            state[(m, app, d[1], x['step'])][s] += int(x[s + '_cycles']) / n
    return cyc, ins, state


if __name__ == '__main__':
    cyc, ins, _ = load()
    T = ['SPSC', 'MPSC-actor', 'MPSC-warp', 'MPSC-CTA']
    for o in '0123':
        print(T[int(o)])
        for m in ('1x4x4', '1x4x16', '4x4x16'):
            c = {s: st.mean(cyc[(m, a, o)][s] for a in SIZES) for s in STEPS}
            i = {s: st.mean(ins[(m, a, o)][s] for a in SIZES) for s in STEPS}
            print('  %-7s warp-cyc/msg %7.0f | ' % (m, sum(c.values())) + ' '.join('%s %.0f' % (s, c[s]) for s in STEPS if c[s] >= 1))
            print('  %-7s instr/msg    %7.1f | ' % ('', sum(i.values())) + ' '.join('%s %.1f' % (s, i[s]) for s in STEPS if i[s] >= 0.1))
