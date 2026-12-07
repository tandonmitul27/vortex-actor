#!/usr/bin/env python3
"""Phase 4 (M1-M5) numbers: hit rates, requests per message by structure, bandwidth use, contention, hot-line load."""
import csv, collections as C, statistics as st
from phase2_topo_steps import SIZES, AB

SH = "../share/main_sweep/"
TOPO = ["SPSC", "MPSC-actor", "MPSC-warp", "MPSC-CTA"]
GR = ["queue", "index", "term", "app", "stack", "other"]
LARGE = set(SIZES.values())
runs = {x["run_id"]: x for x in csv.DictReader(open(SH + "runs.csv"))}
msgs = C.defaultdict(list)
for x in runs.values():
    if x["design"][5] in "12":
        msgs[(x["machine"], x["app"], x["size"])].append(int(x["messages_published"]))
am = {k: st.median(v) for k, v in msgs.items()}


def sel(r, sender="0"):
    m, a, d, z = r.split("/")
    return z in LARGE and d[3] == sender and d[5] == "1"


def nmsg(r):
    m, a, d, z = r.split("/")
    return am[(m, AB[a], z)]


mem = C.defaultdict(C.Counter)  # (run, level, group) -> in/out
for x in csv.DictReader(open(SH + "memory.csv")):
    if x["phase"] != "all" or not sel(x["run_id"]):
        continue
    k = (x["run_id"], x["level"], x["structure_group"])
    for f in ("in_rd", "in_wr", "in_amo", "out_rd", "out_wr", "out_amo"):
        mem[k][f] += int(x[f])

def runs_of(m, o):
    return ["%s/%s/o%ss0e1/%s" % (m, a, o, SIZES[AB[a]]) for a in AB]

M = "4x4x16"
print("M1 hit rates (served here / arriving), %s, mean over apps: L1 reads | L2 all requests" % M)
for o in "0123":
    out = []
    for g in GR:
        l1 = [mem[(r, "l1", g)] for r in runs_of(M, o)]
        l2 = [mem[(r, "l2", g)] for r in runs_of(M, o)]
        h1 = [1 - c["out_rd"] / c["in_rd"] for c in l1 if c["in_rd"] > 100]
        i2 = [c["in_rd"] + c["in_wr"] + c["in_amo"] for c in l2]
        h2 = [1 - (c["out_rd"] + c["out_wr"] + c["out_amo"]) / n for c, n in zip(l2, i2) if n > 100]
        out.append("%s %s/%s" % (g, "%.2f" % st.mean(h1) if h1 else "-", "%.2f" % st.mean(h2) if h2 else "-"))
    print("  %-10s " % TOPO[int(o)] + "  ".join(out))
print("  L1 write and atomic pass-through (out/in), all groups:",
      ["%.2f" % (sum(mem[(r, 'l1', g)]['out_wr'] + mem[(r, 'l1', g)]['out_amo'] for r in runs_of(M, '1') for g in GR) /
                 sum(mem[(r, 'l1', g)]['in_wr'] + mem[(r, 'l1', g)]['in_amo'] for r in runs_of(M, '1') for g in GR))])

print("\nM2 requests per message arriving at L2 | at DRAM, by group, mean over apps")
for m in ("1x4x4", "1x4x16", "4x4x16"):
    for o in "0123":
        l2 = {g: st.mean(sum(mem[(r, "l2", g)][f] for f in ("in_rd", "in_wr", "in_amo")) / nmsg(r) for r in runs_of(m, o)) for g in GR}
        dr = {g: st.mean(sum(mem[(r, "dram", g)][f] for f in ("in_rd", "in_wr", "in_amo")) / nmsg(r) for r in runs_of(m, o)) for g in GR}
        print("  %-7s %-10s L2 %6.1f (%s) | DRAM %6.2f (%s)" % (m, TOPO[int(o)], sum(l2.values()), " ".join("%s %.1f" % (g, v) for g, v in l2.items() if v >= .05),
              sum(dr.values()), " ".join("%s %.2f" % (g, v) for g, v in dr.items() if v >= .005)))

cache = {(x["run_id"], x["level"]): x for x in csv.DictReader(open(SH + "caches.csv"))}
cont = C.defaultdict(C.Counter)
for x in csv.DictReader(open(SH + "contention.csv")):
    if x["phase"] == "all":
        continue
    for f in ("mshr_full_cycles", "bank_conflicts", "dram_wait_cycles"):
        cont[(x["run_id"], x["level"])][f] += int(x[f])
print("\nM3 load: L2 requests/cycle, DRAM requests/cycle, DRAM bytes/cycle; mean DRAM wait per DRAM request; L2 bank conflicts per L2 request")
for m in ("1x4x4", "1x4x16", "4x4x16"):
    for o in "0123":
        v = C.defaultdict(list)
        for r in runs_of(m, o):
            cyc = int(runs[r]["cycles"])
            l2 = sum(sum(mem[(r, "l2", g)][f] for f in ("in_rd", "in_wr", "in_amo")) for g in GR)
            dr = sum(sum(mem[(r, "dram", g)][f] for f in ("in_rd", "in_wr", "in_amo")) for g in GR)
            v["l2pc"].append(l2 / cyc); v["drpc"].append(dr / cyc); v["drB"].append(dr * 64 / cyc)
            v["dwait"].append(cont[(r, "dram")]["dram_wait_cycles"] / max(dr, 1))
            v["l2bc"].append(cont[(r, "l2")]["bank_conflicts"] / max(l2, 1))
            v["l1mshr"].append(cont[(r, "l1")]["mshr_full_cycles"] / cyc)
            v["l2mshr"].append(cont[(r, "l2")]["mshr_full_cycles"] / cyc)
        print("  %-7s %-10s " % (m, TOPO[int(o)]) + " ".join("%s %.3f" % (k, st.mean(x)) for k, x in v.items()))

print("\nM4 contention per message: L1 bank conflicts, L2 bank conflicts, L1 MSHR-full cycles, L2 MSHR-full cycles, DRAM wait cycles")
for m in ("1x4x4", "1x4x16", "4x4x16"):
    for o in "0123":
        rs = runs_of(m, o)
        f = lambda lv, k: st.mean(cont[(r, lv)][k] / nmsg(r) for r in rs)
        print("  %-7s %-10s l1bc %.2f l2bc %.2f l1mshr %.2f l2mshr %.2f dramwait %.2f" % (m, TOPO[int(o)], f("l1", "bank_conflicts"), f("l2", "bank_conflicts"),
              f("l1", "mshr_full_cycles"), f("l2", "mshr_full_cycles"), f("dram", "dram_wait_cycles")))

print("\nM5 hottest L2 atomic line: atomics per 1000 cycles, and bank-busy bound (x ~7 cycles per store-bearing atomic)")
hot = {}
for x in csv.DictReader(open(SH + "hot_atomics.csv")):
    if x["level"] == "l2" and x["rank"] == "1":
        hot[x["run_id"]] = (int(x["atomics"]), x["structure"], x["structure_group"])
for m in ("1x4x16", "4x4x16"):
    for o in "0123":
        for s in "012":
            rs = ["%s/%s/o%ss%se1/%s" % (m, a, o, s, SIZES[AB[a]]) for a in AB]
            rate = [1000 * hot[r][0] / int(runs[r]["cycles"]) for r in rs if r in hot]
            print("  %-7s %-10s %-6s per1000 %5.1f (max %5.1f) bank-busy<= %4.1f%% (max %4.1f%%) groups %s" % (m, TOPO[int(o)], ["thread", "warp", "CTA"][int(s)],
                  st.mean(rate), max(rate), 0.7 * st.mean(rate), 0.7 * max(rate), sorted({hot[r][2] for r in rs if r in hot})))
