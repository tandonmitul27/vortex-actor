#!/usr/bin/env python3
"""Phase 6 (scaling) figures: X1 weak scaling over the two machine steps, X2 input-size scaling."""

import collections as C
import csv
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase2_figs import CAT, INK2, clean, head, TOPO, ACT

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase6")
os.makedirs(OUT, exist_ok=True)
SH = os.path.join(H, "..", "share", "main_sweep")
SEND = ["thread", "warp", "CTA"]
APPS = [("hs", "histogram"), ("ig", "index gather"), ("ps", "PageRank push"), ("pl", "PageRank pull"),
        ("rp", "random permutation"), ("ts", "topological sort")]
SZ = {"hs": ["m16", "m256", "m4096"], "ig": ["m16", "m256", "m4096"], "ps": ["l4", "l16", "l64"],
      "pl": ["l4", "l16", "l64"], "rp": ["l16", "l256", "l4096"], "ts": ["l4", "l16", "l256"]}


def save(fig, name, header, rows):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


runs = {x["run_id"]: x for x in csv.DictReader(open(os.path.join(SH, "runs.csv")))}
cyc = lambda m, a, d, z, k="cycles": int(runs["%s/%s/%s/%s" % (m, a, d, z)][k])
gm = lambda v: math.exp(st.mean(math.log(x) for x in v))

# X1: cycles ratio for the two machine steps, per topology x sender, large input
STEPS = [("1x4x4", "1x4x16", "4 → 16 lanes (one core, 4x actors)"), ("1x4x16", "4x4x16", "1 → 4 cores (4x actors)")]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
rows = []
for ax, o in zip(axes, "0123"):
    for s in "012":
        d = "o%ss%se1" % (o, s)
        for k, (m0, m1, name) in enumerate(STEPS):
            r = [cyc(m1, a, d, SZ[a][2]) / cyc(m0, a, d, SZ[a][2]) for a, _ in APPS]
            x = int(s) * 3 + k
            ax.bar(x, gm(r), color=CAT[k], width=0.9, label=name if s == "0" else None)
            ax.plot([x, x], [min(r), max(r)], color=INK2, lw=1)
            ax.text(x, max(r) * 1.04, "%.2f" % gm(r), ha="center", va="bottom", fontsize=6.5)
            rows.append([TOPO[int(o)], SEND[int(s)], name, round(gm(r), 3), round(min(r), 3), round(max(r), 3)])
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_ylim(0.8, 5)
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks([1, 1.5, 2, 3, 4])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g×" % v))
    ax.set_xticks([int(s) * 3 + 0.5 for s in "012"])
    ax.set_xticklabels(["%s\nsenders" % s for s in SEND], fontsize=7.5)
    ax.set_title(TOPO[int(o)], fontsize=9)
    clean(ax)
axes[0].set_ylabel("cycles, larger ÷ smaller machine\n(1× = perfect weak scaling, log)")
head(fig, "Weak scaling: shared queues stay within 1.1-1.5x per step; SPSC with thread senders grows ~4x per step",
     "Each machine step multiplies the actors by 4 with the same input per actor. Bar = geometric mean over the 6 apps, "
     "line = range. Global counters, large input.", axes[0], ncol=2, lift=0.2)
save(fig, "P6_X1_weak_scaling", ["topology", "sender", "step", "cycles_ratio_geomean", "min", "max"], rows)

# X2: cycles per message vs input size, normalized to the large input (4x4x16), total and messaging phase only
msgs = C.defaultdict(list)
for x in runs.values():
    if x["design"][5] in "12":
        msgs[(x["machine"], x["app"], x["size"])].append(int(x["messages_published"]))
am = {k: st.median(v) for k, v in msgs.items()}
M = "4x4x16"
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
rows = []
for ax, (k, title) in zip(axes, (("cycles", "whole kernel"), ("cycles_messaging", "messaging phase only"))):
    for i, (a, name) in enumerate(APPS):
        v = [cyc(M, a, "o1s0e1", z, k) / am[(M, name, z)] for z in SZ[a]]
        ax.plot(range(3), [x / v[2] for x in v], color=CAT[i], lw=2, marker="o", ms=5, label=name)
        rows += [[title, name, z, round(x, 2), round(x / v[2], 3)] for z, x in zip(SZ[a], v)]
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["small", "mid", "large"])
    ax.set_title(title, fontsize=9)
    clean(ax)
axes[0].set_ylabel("cycles per message\n÷ the large input's")
head(fig, "Input size: small inputs cost up to 3.5x per message, from the run's tail, not from messaging",
     "Cycles per message relative to the large input. %s (%d actors), MPSC-actor, thread senders, global counters. "
     "The other two machines look the same.\nThe tail is the termination wait (histogram, index gather, random permutation) "
     "and dependency chains (topological sort)." % (M, ACT[M]), axes[0], ncol=6, lift=0.2)
save(fig, "P6_X2_input_scaling", ["cycles", "app", "size", "cycles_per_message", "vs_large"], rows)
print("ok")
