#!/usr/bin/env python3
"""Phase 4 (memory system) figures: M1 hit rates, M2 requests per message, M3/M4 load and contention, M5 hot line."""

import collections as C
import csv
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase2_topo_steps import SIZES, AB
from phase2_figs import CAT, INK2, SURF, clean, head, TOPO, ACT, MACH

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase4")
os.makedirs(OUT, exist_ok=True)
SH = os.path.join(H, "..", "share", "main_sweep")
M = "4x4x16"
GR = ["queue", "index", "term", "app", "stack", "other"]
GNAME = {"queue": "queue slots", "index": "head/tail counters", "term": "termination", "app": "app data",
         "stack": "stack (frames, spills)", "other": "other"}
F3 = ("in_rd", "in_wr", "in_amo")
OUTF = ("out_rd", "out_wr", "out_amo")


def save(fig, name, header, rows):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


runs = {x["run_id"]: x for x in csv.DictReader(open(os.path.join(SH, "runs.csv")))}
msgs = C.defaultdict(list)
for x in runs.values():
    if x["design"][5] in "12":
        msgs[(x["machine"], x["app"], x["size"])].append(int(x["messages_published"]))
am = {k: st.median(v) for k, v in msgs.items()}


def rid(m, a, o, s="0"):
    return "%s/%s/o%ss%se1/%s" % (m, a, o, s, SIZES[AB[a]])


def nmsg(r):
    m, a, d, z = r.split("/")
    return am[(m, AB[a], z)]


want = {rid(m, a, o) for m in MACH for a in AB for o in "0123"}
mem = C.defaultdict(C.Counter)
for x in csv.DictReader(open(os.path.join(SH, "memory.csv"))):
    if x["phase"] == "all" and x["run_id"] in want:
        for f in F3 + OUTF:
            mem[(x["run_id"], x["level"], x["structure_group"])][f] += int(x[f])
cache = {(x["run_id"], x["level"]): x for x in csv.DictReader(open(os.path.join(SH, "caches.csv")))}
cont = C.defaultdict(C.Counter)
for x in csv.DictReader(open(os.path.join(SH, "contention.csv"))):
    if x["run_id"] in want:
        for f in ("mshr_full_cycles", "bank_conflicts"):
            cont[(x["run_id"], x["level"])][f] += int(x[f])

# M1: hit rates by structure, 4x4x16
fig, axes = plt.subplots(1, 2, figsize=(13, 3.4), gridspec_kw={"width_ratios": [3, 5]})
rows = []
for ax, lv, groups, kind in ((axes[0], "l1", ["app", "stack", "other"], "reads"),
                             (axes[1], "l2", ["queue", "index", "term", "app", "stack"], "all requests")):
    for j, o in enumerate("0123"):
        for i, g in enumerate(groups):
            hs = []
            for a in AB:
                c = mem[(rid(M, a, o), lv, g)]
                n = c["in_rd"] if lv == "l1" else sum(c[f] for f in F3)
                if n > 100:
                    hs.append(1 - (c["out_rd"] if lv == "l1" else sum(c[f] for f in OUTF)) / n)
            v = 100 * st.mean(hs)
            ax.bar(i * 5 + j, v, color=CAT[j], width=0.85, label=TOPO[j] if i == 0 else None)
            rows.append([lv, kind, g, TOPO[j], round(v, 1)])
    ax.set_xticks([i * 5 + 1.5 for i in range(len(groups))])
    ax.set_xticklabels([GNAME[g] for g in groups])
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%d%%" % v))
    ax.set_title("L1 hit rate, %s" % kind if lv == "l1" else "L2 hit rate, %s" % kind, fontsize=9)
    clean(ax)
head(fig, "Hit rates: SPSC loses L2 hits on its queues; stacks miss L2 on 4 cores",
     "Share of requests served at each level, by data structure; mean over the 6 apps. %s (%d actors), thread senders, "
     "global counters, large input.\nThe L1 forwards every write and atomic (write-through); queue polls are L2 "
     "atomics, so the L1 never serves queue traffic." % (M, ACT[M]), axes[0], ncol=4, lift=0.2)
save(fig, "P4_M1_hit_rates", ["level", "requests", "structure", "topology", "hit_rate_pct"], rows)

# M2: L2 and DRAM requests per message by structure (MPSC topologies; SPSC totals as text)
fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), sharey="row")
rows = []
for r_, (lv, lname) in enumerate((("l2", "L2"), ("dram", "DRAM"))):
    for k, m in enumerate(MACH):
        ax = axes[r_][k]
        for o in "0123":
            per = {g: st.mean(sum(mem[(rid(m, a, o), lv, g)][f] for f in F3) / nmsg(rid(m, a, o)) for a in AB) for g in GR}
            rows += [[lname, m, TOPO[int(o)], g, round(v, 3)] for g, v in per.items()]
            if o == "0":
                spsc = sum(per.values())
                continue
            bottom = 0
            for g, col in zip(GR, CAT):
                ax.bar(int(o) - 1, per[g], bottom=bottom, color=col, width=0.7, edgecolor=SURF, linewidth=1.2,
                       label=GNAME[g] if o == "1" else None)
                bottom += per[g]
            ax.text(int(o) - 1, bottom, "%.1f" % bottom if lv == "l2" else "%.2f" % bottom, ha="center",
                    va="bottom", fontsize=7.5)
        sp = ("SPSC total: %.1f" if lv == "l2" else "SPSC total: %.2f") % spsc
        ax.set_title(("%s (%d actors)\n" % (m, ACT[m]) if r_ == 0 else "") + sp, fontsize=9)
        ax.set_xticks(range(3))
        ax.set_xticklabels(TOPO[1:])
        if k == 0:
            ax.set_ylabel("%s requests per message" % lname)
        clean(ax)
head(fig, "Memory traffic per message: stack traffic matches the queues at L2 and lead DRAM on 4 cores",
     "Requests arriving at L2 and at DRAM per message, by data structure; MPSC topologies (SPSC total above each panel); "
     "mean over the 6 apps.\nThread senders, global counters, large input.", axes[0][0], lift=0.3)
save(fig, "P4_M2_requests_per_message", ["level", "machine", "topology", "structure", "requests_per_message"], rows)

# M3/M4: load and contention
fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
rows = []
for j, o in enumerate("0123"):
    for k, m in enumerate(MACH):
        rs = [rid(m, a, o) for a in AB]
        l2 = [sum(sum(mem[(r, "l2", g)][f] for f in F3) for g in GR) for r in rs]
        bc = st.mean(cont[(r, "l2")]["bank_conflicts"] / max(n, 1) for r, n in zip(rs, l2)) * 100
        ms = st.mean(cont[(r, "l1")]["mshr_full_cycles"] / nmsg(r) for r in rs)
        dl = st.mean(int(cache[(r, "dram")]["mem_latency"]) / max(int(cache[(r, "dram")]["reads"]), 1) for r in rs)
        x = k * 5 + j
        axes[0].bar(x, bc, color=CAT[j], width=0.85, label=TOPO[j] if k == 0 else None)
        axes[1].bar(x, max(ms, 0.01), color=CAT[j], width=0.85)
        axes[2].bar(x, dl, color=CAT[j], width=0.85)
        rows.append([m, TOPO[j], round(bc, 1), round(ms, 2), round(dl, 1)])
for ax, t in zip(axes, ("L2 requests that lost a bank port (%)", "L1 MSHR-full cycles per message (log)",
                        "DRAM read latency (cycles)")):
    ax.set_xticks([k * 5 + 1.5 for k in range(3)])
    ax.set_xticklabels(["%s\n%d actors" % (m, ACT[m]) for m in MACH], fontsize=7.5)
    ax.set_title(t, fontsize=9)
    clean(ax)
axes[1].set_yscale("log")
axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g" % v))
head(fig, "Contention: L2 bank ports are the busy resource; DRAM is not saturated",
     "Mean over the 6 apps; thread senders, global counters, large input. L2 MSHRs never fill. On 256 actors DRAM "
     "serves about one request every 9 cycles for every topology.", axes[0], ncol=4, lift=0.2)
save(fig, "P4_M3_M4_contention", ["machine", "topology", "l2_bank_conflict_pct", "l1_mshr_full_cycles_per_message",
                                  "dram_read_latency_cycles"], rows)

# M5: hottest L2 atomic line, share of its bank's time (upper bound)
hot = {}
for x in csv.DictReader(open(os.path.join(SH, "hot_atomics.csv"))):
    if x["level"] == "l2" and x["rank"] == "1":
        hot[x["run_id"]] = int(x["atomics"])
fig, ax = plt.subplots(figsize=(9, 3.2))
rows = []
for j, o in enumerate("123"):
    for s in "012":
        rs = [rid(M, a, o, s) for a in AB]
        b = [0.7 * 1000 * hot[r] / int(runs[r]["cycles"]) for r in rs if r in hot]
        x = j * 4 + int(s)
        ax.bar(x, st.mean(b), color=CAT[int(s)], width=0.85, label=["thread", "warp", "CTA"][int(s)] + " senders"
               if j == 0 else None)
        ax.plot([x, x], [min(b), max(b)], color=INK2, lw=1)
        rows.append([TOPO[int(o)], ["thread", "warp", "CTA"][int(s)], round(st.mean(b), 2), round(max(b), 2)])
ax.set_xticks([j * 4 + 1 for j in range(3)])
ax.set_xticklabels(TOPO[1:])
ax.set_ylim(0, 50)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%d%%" % v))
ax.set_ylabel("share of the bank's cycles\n(upper bound)")
clean(ax)
head(fig, "The hottest atomic line is not saturated",
     "Atomics on the hottest L2 line (a mailbox's tail counters) x ~7 cycles each (a writing atomic holds its L2 bank "
     "until written back),\nas a share of run cycles; bar = mean, line = range over the 6 apps. %s (%d actors), "
     "global counters, large input." % (M, ACT[M]), ax, ncol=3)
save(fig, "P4_M5_hot_line", ["topology", "sender", "bank_busy_pct_mean", "bank_busy_pct_max"], rows)
print("ok")
