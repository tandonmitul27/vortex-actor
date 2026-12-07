#!/usr/bin/env python3
"""Phase 6 (X1-X2) numbers: weak scaling across the machines, input-size scaling."""
import csv, collections as C, statistics as st, math

SH = "../share/main_sweep/"
TOPO = ["SPSC", "MPSC-actor", "MPSC-warp", "MPSC-CTA"]
SEND = ["thread", "warp", "CTA"]
SZ = {"hs": ["m16", "m256", "m4096"], "ig": ["m16", "m256", "m4096"], "ps": ["l4", "l16", "l64"],
      "pl": ["l4", "l16", "l64"], "rp": ["l16", "l256", "l4096"], "ts": ["l4", "l16", "l256"]}
REPLY = {"ig", "pl", "rp"}
runs = {x["run_id"]: x for x in csv.DictReader(open(SH + "runs.csv"))}
cyc = lambda m, a, d, z: int(runs["%s/%s/%s/%s" % (m, a, d, z)]["cycles"])
gm = lambda v: math.exp(st.mean(math.log(x) for x in v))

print("X1 weak scaling: cycles ratio, geomean over apps (range); step A = 1x4x4->1x4x16 (4->16 lanes), B = 1x4x16->4x4x16 (1->4 cores)")
for si, zn in enumerate(("small", "mid", "large")):
    print(" input", zn)
    for o in "0123":
        for s in "012":
            d = "o%ss%se1" % (o, s)
            A = [cyc("1x4x16", a, d, SZ[a][si]) / cyc("1x4x4", a, d, SZ[a][si]) for a in SZ]
            B = [cyc("4x4x16", a, d, SZ[a][si]) / cyc("1x4x16", a, d, SZ[a][si]) for a in SZ]
            print("  %-10s %-6s A %.2f (%.2f-%.2f)  B %.2f (%.2f-%.2f)  total %.2f" % (TOPO[int(o)], SEND[int(s)], gm(A), min(A), max(A), gm(B), min(B), max(B), gm(A) * gm(B)))

# messages are the same per actor; cycles per message (all designs use the same count)
msgs = C.defaultdict(list)
for x in runs.values():
    if x["design"][5] in "12":
        msgs[(x["machine"], x["app"], x["size"])].append(int(x["messages_published"]))
am = {k: st.median(v) for k, v in msgs.items()}
AB = {"hs": "histogram", "ig": "index gather", "ps": "PageRank push", "pl": "PageRank pull", "rp": "random permutation", "ts": "topological sort"}
print("\nX2 input scaling: cycles per message small/mid/large, MPSC-actor thread global; and per-actor messages")
for m in ("1x4x4", "1x4x16", "4x4x16"):
    for a in SZ:
        v = [cyc(m, a, "o1s0e1", z) / am[(m, AB[a], z)] for z in SZ[a]]
        n = [am[(m, AB[a], z)] / {"1x4x4": 16, "1x4x16": 64, "4x4x16": 256}[m] for z in SZ[a]]
        print("  %-7s %-3s %-5s cyc/msg %s  mid/small %.2f large/mid %.2f  msgs/actor %s" % (m, a, "reply" if a in REPLY else "push",
              " ".join("%7.1f" % x for x in v), v[1] / v[0], v[2] / v[1], " ".join("%6.0f" % x for x in n)))
# X2 with the termination wait removed: messaging-phase cycles per message
print("\nX2b messaging-phase cycles per message small/mid/large (4x4x16, MPSC-actor thread global)")
for a in SZ:
    v = [int(runs["4x4x16/%s/o1s0e1/%s" % (a, z)]["cycles_messaging"]) / am[("4x4x16", AB[a], z)] for z in SZ[a]]
    print("  %-3s %s" % (a, " ".join("%7.2f" % x for x in v)))
