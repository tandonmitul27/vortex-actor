#!/usr/bin/env python3
"""Focused landscape figures: one question per figure, everything else held at a stated setting.

Metric: cycles per app message = cycles / the app's message count (P0.3: the count of the counter-terminated
designs, the same for every design of a machine x app x size), so every bar divides the same work.
"""

import csv
import collections
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase1")
APPS = ["histogram", "PageRank push", "index gather", "PageRank pull", "random permutation", "topological sort"]
SHORT = {"histogram": "histo-\ngram", "PageRank push": "PageRank\npush", "index gather": "index\ngather",
         "PageRank pull": "PageRank\npull", "random permutation": "random\npermutation", "topological sort": "topological\nsort"}
SIZES = {"histogram": ["m16", "m256", "m4096"], "index gather": ["m16", "m256", "m4096"],
         "PageRank push": ["l4", "l16", "l64"], "PageRank pull": ["l4", "l16", "l64"],
         "random permutation": ["l16", "l256", "l4096"], "topological sort": ["l4", "l16", "l256"]}
MACH = ["1x4x4", "1x4x16", "4x4x16"]
ACTORS = {"1x4x4": 16, "1x4x16": 64, "4x4x16": 256}
TOPO = ["SPSC", "MPSC-actor", "MPSC-warp", "MPSC-CTA"]
SEND = ["thread", "warp", "CTA"]
TERM = ["done markers", "global counters", "per-CTA counters"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, fixed order
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})

cyc, msgs = {}, collections.defaultdict(list)
for x in csv.DictReader(open(os.path.join(H, "..", "share", "main_sweep", "runs.csv"))):
    k = (x["machine"], x["app"], x["size"])
    cyc[k + (x["design"],)] = int(x["cycles"])
    if x["design"][5] in "12":
        msgs[k].append(int(x["messages_published"]))
app_msgs = {k: statistics.median(v) for k, v in msgs.items()}


def cpm(m, a, z, o, s, e):
    return cyc[(m, a, z, "o%ds%de%d" % (o, s, e))] / app_msgs[(m, a, z)]


def size_of(a, i):
    return SIZES[a][i]


def style(ax, logy=True):
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def bars(ax, series, labels, colors):
    """series: list (one per bar group member) of lists over APPS."""
    n = len(series)
    w = 0.8 / n
    for i, (vals, lab, col) in enumerate(zip(series, labels, colors)):
        xs = [j - 0.4 + w * (i + 0.5) for j in range(len(APPS))]
        ax.bar(xs, vals, width=w * 0.86, color=col, label=lab, linewidth=0)
    ax.set_xticks(range(len(APPS)))
    ax.set_xticklabels([SHORT[a] for a in APPS], fontsize=7)
    ax.set_xlim(-0.55, len(APPS) - 0.45)


def save(fig, name, title, sub, ax0):
    top = max(a.get_position().y1 for a in fig.axes)
    fig.text(0.06, top + 0.20, title, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.06, top + 0.15, sub, ha="left", fontsize=8.5, color=INK2)
    h, l = ax0.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=len(l), loc="lower left", bbox_to_anchor=(0.055, top + 0.06), fontsize=8.5)
    fig.savefig(os.path.join(OUT, name), dpi=180, bbox_inches="tight")
    plt.close(fig)


def table(name, head, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


os.makedirs(OUT, exist_ok=True)
L = 2  # large size index

# F1 topology
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8), sharey=True)
rows = []
for ax, m in zip(axes, MACH):
    ser = [[cpm(m, a, size_of(a, L), o, 0, 1) for a in APPS] for o in range(4)]
    bars(ax, ser, TOPO, CAT)
    style(ax)
    ax.set_title("%s (%d actors)" % (m, ACTORS[m]), fontsize=9)
    rows += [[m, a, TOPO[o], round(ser[o][j], 1)] for o in range(4) for j, a in enumerate(APPS)]
axes[0].set_ylabel("cycles per message (log)")
save(fig, "F1_topology.png", "Queue topology",
     "Thread senders, global-counter termination, large input. Lower is better.", axes[0])
table("F1_topology.csv", ["machine", "app", "topology", "cycles_per_message"], rows)

# F2 sender, one figure per machine
for m in MACH:
    fig, axes = plt.subplots(1, 4, figsize=(19, 3.8), sharey=True)
    rows = []
    for ax, o in zip(axes, range(4)):
        ser = [[cpm(m, a, size_of(a, L), o, s, 1) for a in APPS] for s in range(3)]
        bars(ax, ser, ["%s senders" % s for s in SEND], CAT[:3])
        style(ax)
        ax.set_title(TOPO[o], fontsize=9)
        rows += [[m, TOPO[o], a, SEND[s], round(ser[s][j], 1)] for s in range(3) for j, a in enumerate(APPS)]
    axes[0].set_ylabel("cycles per message (log)")
    save(fig, "F2_sender_%s.png" % m, "Sender granularity, %s (%d actors)" % (m, ACTORS[m]),
         "One panel per queue topology. Global-counter termination, large input. Lower is better.", axes[0])
    table("F2_sender_%s.csv" % m, ["machine", "topology", "app", "sender", "cycles_per_message"], rows)

# F3 termination: small and large input
fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharey="row")
rows = []
for r, (zi, zname) in enumerate(((0, "small input"), (L, "large input"))):
    for ax, m in zip(axes[r], MACH):
        ser = [[cpm(m, a, size_of(a, zi), 1, 0, e) for a in APPS] for e in range(3)]
        bars(ax, ser, TERM, CAT[:3])
        style(ax)
        ax.set_title("%s (%d actors), %s" % (m, ACTORS[m], zname), fontsize=9)
        rows += [[m, zname, a, TERM[e], round(ser[e][j], 1)] for e in range(3) for j, a in enumerate(APPS)]
    axes[r][0].set_ylabel("cycles per message (log)")
fig.subplots_adjust(hspace=0.45)
save(fig, "F3_termination.png", "Termination detection",
     "MPSC-actor queues, thread senders. Cycles per app message (done markers are not counted as messages). Lower is better.", axes[0][0])
table("F3_termination.csv", ["machine", "input", "app", "termination", "cycles_per_message"], rows)

# F4 scaling with actors, F5 scaling with input size
for name, title, sub, xs, xl, get, ylab in (
        ("F4_actors", "Scaling with actors (the input per actor is fixed)",
         "Thread senders, global-counter termination, large input. Cycles per message x actors = the time each actor "
         "spends per message it handles; flat = perfect weak scaling.",
         MACH, ["16", "64", "256"], lambda a, x, o: cpm(x, a, size_of(a, L), o, 0, 1) * ACTORS[x],
         "cycles per message per actor (log)"),
        ("F5_input", "Scaling with input size, 4x4x16 (256 actors)",
         "Thread senders, global-counter termination. Input per actor: small, mid, large (x16 each step).",
         [0, 1, 2], ["small", "mid", "large"], lambda a, x, o: cpm("4x4x16", a, size_of(a, x), o, 0, 1),
         "cycles per message (log)")):
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.4), sharey=True)
    rows = []
    for ax, a in zip(axes, APPS):
        for o in range(4):
            ys = [get(a, x, o) for x in xs]
            ax.plot(range(3), ys, color=CAT[o], lw=2, marker="o", ms=4.5, label=TOPO[o])
            rows += [[a, TOPO[o], lab, round(y, 1)] for lab, y in zip(xl, ys)]
        style(ax)
        ax.set_xticks(range(3))
        ax.set_xticklabels(xl)
        ax.set_xlim(-0.3, 2.3)
        ax.set_title(a, fontsize=9)
    axes[0].set_ylabel(ylab)
    if name == "F4_actors":
        fig.text(0.5, -0.04, "actors", ha="center", color=INK2)
    save(fig, name + ".png", title, sub, axes[0])
    table(name + ".csv", ["app", "topology", "x", ylab.replace(" (log)", "").replace(" ", "_")], rows)
print("done")
