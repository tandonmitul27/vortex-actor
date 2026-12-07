#!/usr/bin/env python3
"""Phase 7 (C1-C2) numbers: per-motif best designs and sensitivity; a linear cost model per machine."""
import csv, collections as C, statistics as st, math
import numpy as np

SH = "../share/main_sweep/"
TOPO = ["SPSC", "MPSC-actor", "MPSC-warp", "MPSC-CTA"]
SEND = ["thread", "warp", "CTA"]
TERM = ["markers", "global", "per-CTA"]
MACH = ["1x4x4", "1x4x16", "4x4x16"]
runs = {x["run_id"]: x for x in csv.DictReader(open(SH + "runs.csv"))}
name = lambda d: "%s/%s/%s" % (TOPO[int(d[1])], SEND[int(d[3])], TERM[int(d[5])])
gm = lambda v: math.exp(st.mean(math.log(x) for x in v))

# C1: per motif, slowdown of each design vs the fastest, geomean over apps x sizes x machines
cell = C.defaultdict(dict)
for r, x in runs.items():
    cell[(x["machine"], x["app"], x["size"])][x["design"]] = int(x["cycles"])
motif = {x["app"]: x["motif"] for x in runs.values()}
print("C1 per motif: geomean slowdown vs the fastest design of the cell; top 3, and key contrasts")
for mo in ("Move-Updates-to-Data", "Move-Fetches-to-Data", "Move-Continuations-to-Data"):
    sl = C.defaultdict(list)
    for (m, a, z), v in cell.items():
        if motif[a] != mo:
            continue
        b = min(v.values())
        for d, c in v.items():
            sl[d].append(c / b)
    g = {d: gm(v) for d, v in sl.items()}
    top = sorted(g, key=g.get)[:3]
    mp = [d for d in g if d[1] != "0"]
    print("  %-27s top: %s | MPSC spread (worst/best geomean) %.2f | MPSC-warp/actor (thread,global) %.2f | warp/thread senders on MPSC-actor %.2f | markers/global %.2f | SPSC-thread %.1f" % (
        mo, ", ".join("%s %.3f" % (name(d), g[d]) for d in top), max(g[d] for d in mp) / min(g[d] for d in mp),
        g["o2s0e1"] / g["o1s0e1"], g["o1s1e1"] / g["o1s0e1"], g["o1s0e0"] / g["o1s0e1"], g["o0s0e1"] / g["o1s0e1"]))

# C2: cycles per message ~ a*counter atomics + b*queue polls + c*other L2 requests + d*warp instructions, per machine
msgs = C.defaultdict(list)
for x in runs.values():
    if x["design"][5] in "12":
        msgs[(x["machine"], x["app"], x["size"])].append(int(x["messages_published"]))
am = {k: st.median(v) for k, v in msgs.items()}
l2 = C.defaultdict(C.Counter)
for x in csv.DictReader(open(SH + "memory.csv")):
    if x["phase"] == "all" and x["level"] == "l2":
        k = x["run_id"]
        amo, tot = int(x["in_amo"]), int(x["in_rd"]) + int(x["in_wr"]) + int(x["in_amo"])
        if x["structure_group"] == "queue":
            l2[k]["poll"] += amo
            l2[k]["other"] += tot - amo
        elif x["structure_group"] in ("index", "term"):
            l2[k]["atomic"] += amo
            l2[k]["other"] += tot - amo
        else:
            l2[k]["other"] += tot
FEAT = ["atomic", "poll", "other", "instr"]
print("\nC2 linear model per machine, cycles per message = sum coef * per-message counts (no intercept), fit on log-free values")
for m in MACH:
    X, y, rep = [], [], []
    for r, x in runs.items():
        if x["machine"] != m:
            continue
        n = am[(m, x["app"], x["size"])]
        X.append([l2[r]["atomic"] / n, l2[r]["poll"] / n, l2[r]["other"] / n, int(x["warp_instructions"]) / n])
        y.append(int(x["cycles"]) / n)
        rep.append(x["app"] in ("index gather", "PageRank pull", "random permutation"))
    X, y, rep = np.array(X), np.array(y), np.array(rep)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    p = X @ coef
    r2 = lambda mask: 1 - ((y[mask] - p[mask]) ** 2).sum() / ((y[mask] - y[mask].mean()) ** 2).sum()
    lr2 = lambda mask: 1 - ((np.log(y[mask]) - np.log(np.maximum(p[mask], 1))) ** 2).sum() / ((np.log(y[mask]) - np.log(y[mask]).mean()) ** 2).sum()
    allm = np.ones(len(y), bool)
    # instructions alone
    ci, *_ = np.linalg.lstsq(X[:, 3:], y, rcond=None)
    pi = X[:, 3:] @ ci
    r2i = 1 - ((y - pi) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print("  %-7s coef %s | R2 all %.3f push %.3f reply %.3f | log-R2 all %.3f | instr-only R2 %.3f (coef %.3f) | median |err| %.0f%%" % (
        m, " ".join("%s %.3f" % (f, c) for f, c in zip(FEAT, coef)), r2(allm), r2(~rep), r2(rep), lr2(allm), r2i, ci[0],
        100 * np.median(np.abs(p - y) / y)))

print("\nC2b instructions only, per machine: issue rate, median |err|, R2 on MPSC designs only, log-R2")
for m in MACH:
    rs = [(r, x) for r, x in runs.items() if x["machine"] == m]
    ins = np.array([int(x["warp_instructions"]) for r, x in rs], float)
    cy = np.array([int(x["cycles"]) for r, x in rs], float)
    mp = np.array([x["design"][1] != "0" for r, x in rs])
    k = (ins * cy).sum() / (ins * ins).sum()
    p = k * ins
    e = np.abs(p - cy) / cy
    r2 = lambda msk: 1 - ((cy[msk] - p[msk]) ** 2).sum() / ((cy[msk] - cy[msk].mean()) ** 2).sum()
    lr = 1 - ((np.log(cy) - np.log(p)) ** 2).sum() / ((np.log(cy) - np.log(cy).mean()) ** 2).sum()
    lrm = 1 - ((np.log(cy[mp]) - np.log(p[mp])) ** 2).sum() / ((np.log(cy[mp]) - np.log(cy[mp]).mean()) ** 2).sum()
    print("  %-7s warp instr per cycle per core %.3f | median |err| %.0f%% p90 %.0f%% | R2 MPSC %.3f | log-R2 all %.3f MPSC %.3f" % (
        m, 1 / k / int(rs[0][1]["cores"]), 100 * np.median(e), 100 * np.percentile(e, 90), r2(mp), lr, lrm))
