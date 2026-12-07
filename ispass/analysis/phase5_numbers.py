#!/usr/bin/env python3
"""Phase 5 (D1-D5) numbers: Little's law, queue length vs input, queued-time tails, time profile, imbalance."""
import csv, collections as C, statistics as st
from phase2_topo_steps import SIZES, AB

SH = "../share/main_sweep/"
TOPO = ["SPSC", "MPSC-actor", "MPSC-warp", "MPSC-CTA"]
MACH = ["1x4x4", "1x4x16", "4x4x16"]
ACT = {"1x4x4": 16, "1x4x16": 64, "4x4x16": 256}
SZ = {"hs": ["m16", "m256", "m4096"], "ig": ["m16", "m256", "m4096"], "ps": ["l4", "l16", "l64"],
      "pl": ["l4", "l16", "l64"], "rp": ["l16", "l256", "l4096"], "ts": ["l4", "l16", "l256"]}
REPLY = {"ig", "pl", "rp"}
runs = {x["run_id"]: x for x in csv.DictReader(open(SH + "runs.csv"))}

# D1 Little's law over all runs with >= 50 samples: L = lambda * W, lambda = messages / launch cycles
rat = C.defaultdict(list)
for r, x in runs.items():
    if int(x["msg_samples"]) < 50 or float(x["queued_msgs_mean"]) <= 0:
        continue
    pred = int(x["messages_published"]) / int(x["launch_cycles"]) * float(x["msg_queued_mean"])
    rat[x["topology"]].append(pred / float(x["queued_msgs_mean"]))
    rat["all"].append(pred / float(x["queued_msgs_mean"]))
print("D1 Little's law: (messages/cycle x mean queued time) / mean queue length: median [p10-p90] n")
for k, v in rat.items():
    v.sort()
    print("  %-11s %.2f [%.2f-%.2f] n=%d" % (k, st.median(v), v[len(v) // 10], v[9 * len(v) // 10], len(v)))

# D2 queue length per actor and queued time vs size, MPSC-actor thread global
print("\nD2 MPSC-actor: messages queued per actor (mean) | mean queued cycles, small/mid/large")
for m in MACH:
    for a in SZ:
        xs = [runs["%s/%s/o1s0e1/%s" % (m, a, z)] for z in SZ[a]]
        print("  %-7s %-3s %-5s len/actor %s | queued %s" % (m, a, "reply" if a in REPLY else "push",
              " ".join("%6.2f" % (float(x["queued_msgs_mean"]) / ACT[m]) for x in xs),
              " ".join("%8.0f" % float(x["msg_queued_mean"]) for x in xs)))

# D3 tails: p99/p50 and p50 by topology, 4x4x16 large, thread global
print("\nD3 queued-time p50, p99/p50, max/p50; 4x4x16 large, thread senders, global counters")
for o in "0123":
    v = [runs["4x4x16/%s/o%ss0e1/%s" % (a, o, SZ[a][2])] for a in SZ]
    print("  %-10s p50 %s | p99/p50 %s | max/p50 med %.0f" % (TOPO[int(o)], " ".join("%6.0f" % float(x["msg_queued_p50"]) for x in v),
          " ".join("%5.1f" % (float(x["msg_queued_p99"]) / max(float(x["msg_queued_p50"]), 1)) for x in v),
          st.median(float(x["msg_queued_max"]) / max(float(x["msg_queued_p50"]), 1) for x in v)))

# D4 time profile: release-rate steadiness over the messaging bins, MPSC-actor 4x4x16
print("\nD4 timeline, 4x4x16 MPSC-actor thread global: CV of messages released per bin over bins 5-90 | peak queue bin")
FN = {"hs": "histogram", "ig": "index_gather", "ps": "PageRank_push", "pl": "PageRank_pull", "rp": "random_permutation", "ts": "topological_sort"}
for a in SZ:
    for z in (SZ[a][0], SZ[a][2]):
        rid = "4x4x16/%s/o1s0e1/%s" % (a, z)
        rel, q = [], []
        for x in csv.DictReader(open(SH + "timeline/4x4x16_%s.csv" % FN[a])):
            if x["run_id"] == rid:
                rel.append(int(x["messages_released"])); q.append(int(x["queued_msgs_end"]))
        mid = rel[5:90]
        print("  %-3s %-6s bins %d  CV %.2f  queue peak at bin %d (peak %d, mean %.0f)" % (a, z, len(rel), st.pstdev(mid) / max(st.mean(mid), 1),
              q.index(max(q)), max(q), st.mean(q)))

# D5 imbalance: spread of per-warp done() times / cycles, MPSC-actor thread global
ev = C.defaultdict(list)
for x in csv.DictReader(open(SH + "events.csv")):
    if x["event"] == "done" and "/o1s0e1/" in x["run_id"]:
        ev[x["run_id"]].append(int(x["cycle"]))
print("\nD5 done() spread (last - first) / kernel cycles, MPSC-actor thread global, small/mid/large")
for m in MACH:
    print("  %-7s " % m + "  ".join("%s %s" % (a, "/".join("%.0f%%" % (100 * (max(ev[r]) - min(ev[r])) / int(runs[r]["cycles"])) for r in
                                                        ["%s/%s/o1s0e1/%s" % (m, a, z) for z in SZ[a]])) for a in SZ))
