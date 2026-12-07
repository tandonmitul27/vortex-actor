#!/usr/bin/env python3
"""Phase 7 (synthesis) figures: C1 design sensitivity per motif, C2 instruction-count cost model."""

import collections as C
import csv
import math
import os
import statistics as st

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase2_figs import CAT, INK2, clean, head, TOPO

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase7")
os.makedirs(OUT, exist_ok=True)
SH = os.path.join(H, "..", "share", "main_sweep")
MACH = ["1x4x4", "1x4x16", "4x4x16"]
MOTIFS = ["Move-Updates-to-Data", "Move-Fetches-to-Data", "Move-Continuations-to-Data"]
MAPPS = {"Move-Updates-to-Data": "histogram, PageRank push", "Move-Fetches-to-Data": "index gather, PageRank pull",
         "Move-Continuations-to-Data": "random permutation, topological sort"}


def save(fig, name, header, rows):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


runs = {x["run_id"]: x for x in csv.DictReader(open(os.path.join(SH, "runs.csv")))}
gm = lambda v: math.exp(st.mean(math.log(x) for x in v))

# C1: slowdown of single changes from the robust design, per motif (geomean over apps x sizes x machines)
cell = C.defaultdict(dict)
for x in runs.values():
    cell[(x["machine"], x["app"], x["size"])][x["design"]] = int(x["cycles"])
motif = {x["app"]: x["motif"] for x in runs.values()}
CH = [("o1s0e2", "per-CTA counters"), ("o2s0e1", "MPSC-warp queues"), ("o3s0e1", "MPSC-CTA queues"),
      ("o1s0e0", "done markers"), ("o1s2e1", "CTA senders"), ("o1s1e1", "warp senders"), ("o0s0e1", "SPSC queues")]
fig, ax = plt.subplots(figsize=(12, 3.6))
rows = []
for j, mo in enumerate(MOTIFS):
    for i, (d, name) in enumerate(CH):
        v = gm([c[d] / c["o1s0e1"] for (m, a, z), c in cell.items() if motif[a] == mo])
        x = i * 4 + j
        ax.bar(x, v, color=CAT[j], width=0.9, label="%s (%s)" % (mo, MAPPS[mo]) if i == 0 else None)
        ax.text(x, v * 1.05, "%.2f" % v if v < 10 else "%.0f" % v, ha="center", va="bottom", fontsize=6.5)
        rows.append([mo, name, round(v, 3)])
ax.set_yscale("log")
ax.set_ylim(0.8, 40)
ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_yticks([1, 2, 5, 10, 20])
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g×" % v))
ax.axhline(1, color=INK2, lw=0.8, ls="--")
ax.set_xticks([i * 4 + 1 for i in range(len(CH))])
ax.set_xticklabels([n for _, n in CH], fontsize=8)
ax.set_ylabel("cycles ÷ MPSC-actor, thread senders,\nglobal counters (log)")
clean(ax)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.text(0.06, 1.06, "The three motifs respond to the design in the same way", fontsize=12, fontweight="bold")
fig.text(0.06, 1.0, "Cycles after one change from MPSC-actor queues + thread senders + global counters; geometric mean "
         "over the motif's 2 apps, 3 inputs and 3 machines.", fontsize=8.5, color=INK2, va="top")
save(fig, "P7_C1_motifs", ["motif", "change", "cycles_ratio_geomean"], rows)

# C2: cycles predicted from warp instructions alone, one issue rate per machine
fig, ax = plt.subplots(figsize=(6.4, 5))
rows = []
for k, m in enumerate(MACH):
    rs = [x for x in runs.values() if x["machine"] == m]
    ins = np.array([int(x["warp_instructions"]) for x in rs], float)
    cy = np.array([int(x["cycles"]) for x in rs], float)
    rate = (ins * ins).sum() / (ins * cy).sum()
    err = np.abs(ins / rate - cy) / cy
    ax.scatter(ins / rate, cy, s=6, color=CAT[k], alpha=0.5, lw=0,
               label="%s: %.2f warp instructions per cycle per core, median error %.0f%%"
               % (m, rate / int(rs[0]["cores"]), 100 * np.median(err)))
    rows += [[x["run_id"], int(x["warp_instructions"]), int(x["cycles"]), round(i / rate)] for x, i in zip(rs, ins)]
lim = [1e4, 3e9]
ax.plot(lim, lim, color=INK2, lw=1, ls="--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("cycles predicted from warp instructions alone")
ax.set_ylabel("measured kernel cycles")
clean(ax)
ax.grid(axis="x", color="#e4e3df", lw=0.6)
ax.legend(frameon=False, fontsize=7.5, loc="lower right", markerscale=3)
fig.text(0.06, 1.04, "Cycles follow instruction count", fontsize=12, fontweight="bold")
fig.text(0.06, 1.0, "All 1944 runs. Each core issues ~0.3 warp instructions per cycle in every design, so the "
         "design's cost\nis the instructions it executes (R² 0.98-0.99 on the MPSC designs alone).", fontsize=8.5,
         color=INK2, va="top")
save(fig, "P7_C2_cost_model", ["run_id", "warp_instructions", "cycles", "predicted_cycles"], rows)
print("ok")
