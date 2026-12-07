#!/usr/bin/env python3
"""L1: cycles of every design / the fastest design of the same machine x app x size (same work, so = cycles per app message ratio)."""

import csv
import collections
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

H = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(H, "..", "share", "main_sweep", "runs.csv")
APPS = ["histogram", "PageRank push", "index gather", "PageRank pull", "random permutation", "topological sort"]
SIZES = {"histogram": ["m16", "m256", "m4096"], "index gather": ["m16", "m256", "m4096"],
         "PageRank push": ["l4", "l16", "l64"], "PageRank pull": ["l4", "l16", "l64"],
         "random permutation": ["l16", "l256", "l4096"], "topological sort": ["l4", "l16", "l256"]}
MACH = ["1x4x4", "1x4x16", "4x4x16"]
TOPO = ["SPSC", "MPSC-actor", "MPSC-warp", "MPSC-CTA"]
SEND = ["thread", "warp", "CTA"]
TERM = ["markers", "global ctr", "CTA ctr"]
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, MUTED = "#1f1f1e", "#6b6a66"

cyc = {}
for x in csv.DictReader(open(RUNS)):
    cyc[(x["machine"], x["app"], x["size"], x["design"])] = int(x["cycles"])
designs = ["o%ds%de%d" % (o, s, e) for o in range(4) for s in range(3) for e in range(3)]

ratio, spread = {}, []
for m in MACH:
    for a in APPS:
        for z in SIZES[a]:
            vals = {d: cyc[(m, a, z, d)] for d in designs}
            best = min(vals.values())
            for d, v in vals.items():
                ratio[(m, a, z, d)] = v / best
            worst = max(vals, key=vals.get)
            spread.append([m, a, z, round(vals[worst] / best, 2), min(vals, key=vals.get), worst])

with open(os.path.join(H, "phase1", "l1_spread.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["machine", "app", "size", "slowest_over_fastest", "fastest_design", "slowest_design"])
    w.writerows(spread)

vmax = max(ratio.values())
cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE)
norm = LogNorm(vmin=1, vmax=vmax)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(15, 10.5), sharey=True, gridspec_kw={"wspace": 0.04})
for ax, m in zip(axes, MACH):
    cols = [(a, z) for a in APPS for z in SIZES[a]]
    grid = [[ratio[(m, a, z, d)] for a, z in cols] for d in designs]
    ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    # white gaps between apps and between topologies
    for i in range(1, len(APPS)):
        ax.axvline(3 * i - 0.5, color="white", lw=2.5)
    for i in range(1, 4):
        ax.axhline(9 * i - 0.5, color="white", lw=2.5)
    # numbers only where they say something: the fastest (1.0) is marked, the slow ones labelled
    for r, d in enumerate(designs):
        for c, (a, z) in enumerate(cols):
            v = ratio[(m, a, z, d)]
            if v == 1.0:
                ax.text(c, r, "●", ha="center", va="center", fontsize=6, color=INK)
            elif v >= 2:
                ax.text(c, r, "%.0f" % v if v >= 10 else "%.1f" % v, ha="center", va="center", fontsize=5.2,
                        color="white" if norm(v) > 0.45 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(["S", "M", "L"] * len(APPS))
    ax.tick_params(length=0)
    for i, a in enumerate(APPS):
        ax.text(3 * i + 1, -0.9, a.replace(" ", "\n", 1) if " " in a else a + "\n",
                ha="center", va="bottom", fontsize=7, color=INK, linespacing=1.1)
    ax.set_title("%s  (%d actors)" % (m, eval(m.replace("x", "*"))), fontsize=9, pad=30, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_yticks(range(len(designs)))
axes[0].set_yticklabels(["%s · %s · %s" % (TOPO[int(d[1])], SEND[int(d[3])], TERM[int(d[5])]) for d in designs])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, fraction=0.015, pad=0.01)
ticks = [t for t in (1, 1.5, 2, 3, 5, 10, 20, 50, 100, 200) if t <= vmax]
cb.set_ticks(ticks)
cb.set_ticklabels([str(t) for t in ticks])
cb.set_label("cycles / fastest design's cycles (same machine, app and size)")
cb.outline.set_visible(False)
fig.suptitle("Slowdown of each design versus the fastest design for the same app, input size (S/M/L) and machine. "
             "● = fastest; numbers shown where ≥ 2×", fontsize=9, x=0.45, y=0.995, color=INK)
fig.savefig(os.path.join(H, "phase1", "L1_heatmap.png"), dpi=170, bbox_inches="tight", facecolor="white")
print("vmax %.1f" % vmax)
