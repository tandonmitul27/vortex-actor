#!/usr/bin/env python3
"""L2: share of the variance of log(cycles) over the 36 designs explained by each axis and interaction
(full 4 x 3 x 3 factorial, one run per cell, per machine x app x size)."""

import csv
import collections
import itertools
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase1")
MACH = ["1x4x4", "1x4x16", "4x4x16"]
SIZE_IDX = {"m16": 0, "m256": 1, "m4096": 2, "l4": 0, "l16": 1, "l64": 2}
SIZES = {"histogram": ["m16", "m256", "m4096"], "index gather": ["m16", "m256", "m4096"],
         "PageRank push": ["l4", "l16", "l64"], "PageRank pull": ["l4", "l16", "l64"],
         "random permutation": ["l16", "l256", "l4096"], "topological sort": ["l4", "l16", "l256"]}
TERMS = ["topology", "sender", "termination", "topology x sender", "topology x termination",
         "sender x termination", "all three"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

y = collections.defaultdict(dict)
for x in csv.DictReader(open(os.path.join(H, "..", "share", "main_sweep", "runs.csv"))):
    d = x["design"]
    y[(x["machine"], x["app"], x["size"])][(int(d[1]), int(d[3]), int(d[5]))] = math.log(int(x["cycles"]))


def anova(v):
    """sums of squares of a full three-factor design with one observation per cell"""
    g = statistics.mean(v.values())
    lv = [sorted({k[i] for k in v}) for i in range(3)]

    def mean_over(fix):
        acc = collections.defaultdict(list)
        for k, val in v.items():
            acc[tuple(k[i] for i in fix)].append(val)
        return {kk: statistics.mean(vv) for kk, vv in acc.items()}

    m1 = [mean_over((i,)) for i in range(3)]
    m2 = {p: mean_over(p) for p in ((0, 1), (0, 2), (1, 2))}
    ss = collections.OrderedDict()
    for i, name in enumerate(TERMS[:3]):
        ss[name] = sum((m1[i][(k[i],)] - g) ** 2 for k in v)
    for (i, j), name in zip(((0, 1), (0, 2), (1, 2)), TERMS[3:6]):
        ss[name] = sum((m2[(i, j)][(k[i], k[j])] - m1[i][(k[i],)] - m1[j][(k[j],)] + g) ** 2 for k in v)
    tot = sum((val - g) ** 2 for val in v.values())
    ss["all three"] = tot - sum(ss.values())
    return {k: s / tot for k, s in ss.items()}


rows, agg = [], collections.defaultdict(list)
for (m, a, z), v in sorted(y.items()):
    sh = anova(v)
    si = SIZES[a].index(z)
    rows.append([m, a, z] + [round(sh[t], 4) for t in TERMS])
    agg[(m, si)].append(sh)

with open(os.path.join(OUT, "L2_variance.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["machine", "app", "size"] + ["share_" + t.replace(" ", "_") for t in TERMS])
    w.writerows(rows)

# figure: mean share over the 6 apps, one bar per machine x input size
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
fig, ax = plt.subplots(figsize=(10, 4))
labels, xs = [], []
for i, (m, si) in enumerate(itertools.product(MACH, range(3))):
    xs.append(i + (i // 3) * 0.6)
    labels.append(["small", "mid", "large"][si])
    bottom = 0
    for t, c in zip(TERMS, CAT):
        val = statistics.mean(s[t] for s in agg[(m, si)])
        ax.bar(xs[-1], val, bottom=bottom, color=c, width=0.8, edgecolor=SURF, linewidth=1.5,
               label=t if i == 0 else None)
        if val >= 0.06:
            ax.text(xs[-1], bottom + val / 2, "%d%%" % round(100 * val), ha="center", va="center", fontsize=7,
                    color="white" if c in ("#2a78d6", "#008300", "#6250d6", "#eb6834") else INK)
        bottom += val
ax.set_xticks(xs)
ax.set_xticklabels(labels)
for j, m in enumerate(MACH):
    ax.text(xs[3 * j + 1], -0.13, "%s (%d actors)" % (m, {"1x4x4": 16, "1x4x16": 64, "4x4x16": 256}[m]),
            ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=8.5)
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%d%%" % (v * 100)))
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(length=0)
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
fig.text(0.06, 1.04, "What decides the cost: share of the variation across the 36 designs", fontsize=12,
         fontweight="bold")
fig.text(0.06, 0.98, "Variance of log(cycles) over the 4 topologies x 3 senders x 3 terminations, split by axis and "
         "interaction; mean over the 6 apps.", fontsize=8.5, color=INK2)
fig.savefig(os.path.join(OUT, "F6_what_decides_cost.png"), dpi=180, bbox_inches="tight")

for (m, si), lst in sorted(agg.items()):
    print(m, ["small", "mid", "large"][si], {t[:14]: round(statistics.mean(s[t] for s in lst), 3) for t in TERMS})
