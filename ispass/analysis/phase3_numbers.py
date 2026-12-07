#!/usr/bin/env python3
"""Phase 3 (W1-W5) numbers: step shares, warp states per step, instructions per message, useful share, phases."""
import csv, collections as C, statistics as st
from phase2_topo_steps import load, SIZES, AB, S, STEPS

TOPO = ["SPSC", "MPSC-actor", "MPSC-warp", "MPSC-CTA"]
SZ = {"histogram": ["m16", "m256", "m4096"], "index gather": ["m16", "m256", "m4096"], "PageRank push": ["l4", "l16", "l64"],
      "PageRank pull": ["l4", "l16", "l64"], "random permutation": ["l16", "l256", "l4096"], "topological sort": ["l4", "l16", "l256"]}

cyc, ins, state = load()
M = "4x4x16"
print("W1 step shares (%%), %s, thread senders, global counters, large input" % M)
for a in SIZES:
    for o in "0123":
        c = cyc[(M, a, o)]; t = sum(c.values())
        print("  %-18s %-10s %7.0f wc/msg | " % (a, TOPO[int(o)], t) + " ".join("%s %d" % (s, round(100 * c[s] / t)) for s in STEPS if c[s] / t >= .005))

print("\nW2 state split per step (%%), mean over apps, %s" % M)
for o in "0123":
    for s in STEPS:
        tot = C.Counter()
        for a in SIZES:
            for k in S:
                tot[k] += state[(M, a, o, s)][k]
        t = sum(tot.values())
        if t / sum(sum(cyc[(M, a, o)].values()) for a in SIZES) < .03:
            continue
        print("  %-10s %-8s " % (TOPO[int(o)], s) + " ".join("%s %d" % (k, round(100 * tot[k] / t)) for k in S))

# W2b: fetch-cycles per warp instruction per step (all runs, all designs)
fpi = C.defaultdict(list)
for x in csv.DictReader(open("../share/main_sweep/steps.csv")):
    if x["phase"] == "all" and int(x["warp_instructions"]) > 1000:
        fpi[x["step"]].append(int(x["fetch_cycles"]) / int(x["warp_instructions"]))
print("\nW2b fetch warp-cycles per warp instruction, by step, all 1944 runs: median [p10-p90]")
for s in STEPS:
    v = sorted(fpi[s])
    if v:
        print("  %-8s %.2f [%.2f-%.2f]" % (s, st.median(v), v[len(v) // 10], v[9 * len(v) // 10]))

# W3: instructions per message by step, per size (thread senders, global counters)
msgs = C.defaultdict(list)
runs = list(csv.DictReader(open("../share/main_sweep/runs.csv")))
for x in runs:
    if x["design"][5] in "12":
        msgs[(x["machine"], x["app"], x["size"])].append(int(x["messages_published"]))
am = {k: st.median(v) for k, v in msgs.items()}
ins3 = C.defaultdict(C.Counter)
for x in csv.DictReader(open("../share/main_sweep/steps.csv")):
    if x["phase"] != "all":
        continue
    m, a, d, z = x["run_id"].split("/")
    if d[3] != "0" or d[5] != "1":
        continue
    ins3[(m, AB[a], d[1], z)][x["step"]] += int(x["warp_instructions"]) / am[(m, AB[a], z)]
print("\nW3 warp instructions per message (total; recv), small/mid/large, mean over apps")
for m in ("1x4x4", "1x4x16", "4x4x16"):
    for o in "0123":
        tot = [st.mean(sum(ins3[(m, a, o, SZ[a][i])].values()) for a in SZ) for i in range(3)]
        rv = [st.mean(ins3[(m, a, o, SZ[a][i])]["recv"] for a in SZ) for i in range(3)]
        print("  %-7s %-10s total %s | recv %s" % (m, TOPO[int(o)], " ".join("%7.1f" % v for v in tot), " ".join("%7.1f" % v for v in rv)))

# W4: handler + main share per app, MPSC-actor thread global, large
print("\nW4 useful share (handler + main + done) of warp-cycles, MPSC-actor, thread senders, global counters, large")
for a in SIZES:
    print("  %-18s " % a + " ".join("%s %d%%" % (m, round(100 * sum(cyc[(m, a, '1')][s] for s in ('handler', 'main', 'done')) / sum(cyc[(m, a, '1')].values())))
                                     for m in ("1x4x4", "1x4x16", "4x4x16")))

# W5: phase split of launch cycles, MPSC-actor thread global
PH = ["start_up", "messaging", "finishing", "drain", "termination"]
print("\nW5 phase split (%% of launch cycles), MPSC-actor, thread senders, global counters, %s" % M)
for x in runs:
    if x["machine"] == M and x["design"] == "o1s0e1":
        L = int(x["launch_cycles"])
        print("  %-18s %-6s " % (x["app"], x["size"]) + " ".join("%s %d" % (p, round(100 * int(x["cycles_" + p]) / L)) for p in PH) +
              " host %d" % round(100 * (L - sum(int(x["cycles_" + p]) for p in PH)) / L))
