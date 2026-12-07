# sanity of the v2 counters in one run dir: messages balance, samples pair, per-warp states sum to the per-PC states
import gzip, json, sys, collections
def check(d):
    j = json.load(gzip.open(d + '/S.stats.json.gz'))
    pub = sum(c['msgs'][b][0] for c in j['cores'] for b in range(6)); rel = sum(c['msgs'][b][1] for c in j['cores'] for b in range(6))
    tl = j['timeline']['msgs']; tpub = sum(w[0] for w in tl); trel = sum(w[1] for w in tl)
    occ = 0; mx = 0
    for w in tl: occ += w[0] - w[1]; mx = max(mx, occ)
    ev = collections.defaultdict(list)
    for k, a, t in j['msg_samples']: ev[a].append((t, k))
    bad = 0; lat = []
    for a, es in ev.items():
        es.sort()
        for i, (t, k) in enumerate(es):
            if k != (3 if i % 2 == 0 else 4): bad += 1
        lat += [es[i + 1][0] - es[i][0] for i in range(0, len(es) - 1, 2)]
    F = j['pc_fields']; ws = 0; ps = 0
    for c in j['cores']:
        ws += sum(sum(w) for bank in c['warps'] for w in bank)
        ps += sum(r[F.index(s)] for r in c['pcs'].values() for s in ('issue', 'scrb', 'head', 'fetch', 'wait', 'idle'))
    st = {lv: [sum(x) for x in zip(*j['stalls'][lv])] for lv in j['stalls']}
    lat.sort()
    print(d.split('ispass_v2/')[-1], f"pub={pub} rel={rel} tl={tpub}/{trel} maxq={mx} samples={len(j['msg_samples'])} badorder={bad}",
          f"lat_mean={sum(lat)/max(1,len(lat)):.0f} p50={lat[len(lat)//2] if lat else 0} p99={lat[int(len(lat)*.99)] if lat else 0}",
          f"warps==pcs:{ws==ps} stalls={st} amo_top_l2={j['amo_lines']['l2'][:1]}")
for d in sys.argv[1:]: check(d)
