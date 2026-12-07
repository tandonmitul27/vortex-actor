#!/usr/bin/env python3
"""X3/X4 metrics per run dir: cycles, mean queued messages, queued-time p50/p99, cycles from the last release to the end."""
import gzip, json, sys
def m(d):
    s = json.load(gzip.open(d + "/S.stats.json.gz"))
    tl = s["timeline"]; win = tl.get("window") or tl.get("win")
    q = qs = 0; last = 0
    for i, w in enumerate(tl["msgs"]):
        q += w[0] - w[1]; qs += q
        if w[1] > 0: last = i + 1
    ev = {}
    lat = []
    for k, a, t in s["msg_samples"]:
        ev.setdefault(a, []).append((t, k))
    for es in ev.values():
        es.sort()
        lat += [es[i + 1][0] - es[i][0] for i in range(len(es) - 1) if es[i][1] == 3 and es[i + 1][1] == 4]
    lat.sort(); n = len(lat)
    cyc = s["cores"][0]["cycles"]
    tail = cyc - last * win if win else -1
    return cyc, qs / max(1, len(tl["msgs"])), lat[n // 2] if n else 0, lat[99 * n // 100] if n else 0, tail
for d in sys.argv[1:]:
    c, q, p50, p99, tail = m(d)
    print("%-62s cyc %11d  queued %8.1f  wait p50 %7d p99 %8d  tail %8d" % (d.split("ispass_v2/")[-1], c, q, p50, p99, tail))
