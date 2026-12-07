#!/usr/bin/env python3
"""Phase 2b (sender) figures: S1 where warp/CTA senders spend their time, S3 what they buy SPSC."""

import csv
import collections
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase2_topo_steps import load, SIZES
from phase2_figs import GROUPS, CAT, INK, INK2, SURF, clean, head, TOPO, ACT

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase2")
SEND = ["thread", "warp", "CTA"]

# S1: warp-cycles per message by step, per sender, for the three MPSC topologies
data = {s: load(sender=s) for s in "012"}
rows = []
for m in ("1x4x16", "4x4x16"):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, o in zip(axes, "123"):
        for j, s in enumerate("012"):
            cyc = data[s][0]
            bottom = 0
            for (name, steps), c in zip(GROUPS, CAT):
                v = st.mean(sum(cyc[(m, a, o)][k] for k in steps) for a in SIZES)
                ax.bar(j, v, bottom=bottom, color=c, width=0.65, edgecolor=SURF, linewidth=1.2,
                       label=name if j == 0 else None)
                rows.append([m, TOPO[int(o)], SEND[j], name, round(v, 1)])
                bottom += v
            ax.text(j, bottom, "%d" % round(bottom), ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["%s\nsenders" % s for s in SEND], fontsize=7.5)
        ax.set_title(TOPO[int(o)], fontsize=9)
        clean(ax)
    axes[0].set_ylabel("warp-cycles per message")
    head(fig, "Where warp and CTA senders lose: the claim step, %s (%d actors)" % (m, ACT[m]),
         "Warp-cycles per message by runtime step (mean over the 6 apps). Global counters, large input.\n"
         "A warp sender loops once per distinct destination queue (~99 warp instructions per pass); a thread sender claims "
         "all lanes with one atomic instruction.", axes[0])
    fig.savefig(os.path.join(OUT, "P2_S1_sender_steps_%s.png" % m), dpi=180, bbox_inches="tight")
    plt.close(fig)
with open(os.path.join(OUT, "P2_S1_sender_steps.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["machine", "topology", "sender", "step", "warp_cycles_per_message"])
    w.writerows(rows)

# S3: SPSC: what warp and CTA senders buy (fewer queues per receiver)
runs = {x["run_id"]: x for x in csv.DictReader(open(os.path.join(H, "..", "share", "main_sweep", "runs.csv")))}
L = {"hs": "m4096", "ig": "m4096", "ps": "l64", "pl": "l64", "rp": "l4096", "ts": "l256"}
am = {(x["machine"], r.split("/")[1], x["size"]): int(x["messages_published"]) for r, x in runs.items()
      if x["design"] == "o1s0e1"}
polls = collections.Counter()
for x in csv.DictReader(open(os.path.join(H, "..", "share", "main_sweep", "memory.csv"))):
    m, a, d, z = x["run_id"].split("/")
    if x["phase"] == "all" and x["level"] == "l1" and x["structure_group"] == "queue" and z == L[a] \
            and d[1] == "0" and d[5] == "1":
        polls[(m, d[3], a)] += int(x["in_amo"]) / am[(m, a, z)]
MACH = ["1x4x4", "1x4x16", "4x4x16"]
panels = [("cycles per message", lambda m, s: st.mean(int(runs["%s/%s/o0s%se1/%s" % (m, a, s, L[a])]["cycles"]) /
                                                         am[(m, a, L[a])] for a in L)),
          ("L2 polls per message", lambda m, s: st.mean(polls[(m, s, a)] for a in L)),
          ("queue footprint (MB)", lambda m, s: st.mean(int(runs["%s/%s/o0s%se1/%s" % (m, a, s, L[a])]
                                                            ["footprint_queue_bytes"]) / 2 ** 20 for a in L))]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
rows = []
for ax, (name, f) in zip(axes, panels):
    for j, s in enumerate("012"):
        ys = [f(m, s) for m in MACH]
        ax.plot(range(3), ys, color=CAT[j], lw=2, marker="o", ms=5, label="%s senders" % SEND[j])
        rows += [[name, SEND[j], m, round(y, 2)] for m, y in zip(MACH, ys)]
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g" % v))
    ax.set_xticks(range(3))
    ax.set_xticklabels(["%s\n%d actors" % (m, ACT[m]) for m in MACH], fontsize=7.5)
    ax.set_title(name + " (log)", fontsize=9)
    clean(ax)
head(fig, "SPSC: warp and CTA senders help because they cut the number of queues",
     "With warp (CTA) senders an SPSC queue belongs to a (sending warp (CTA), receiver) pair, so each receiver polls "
     "N/T (cores) queues instead of N.\nGlobal counters, large input; mean over the 6 apps.", axes[0], ncol=3)
fig.savefig(os.path.join(OUT, "P2_S3_spsc_senders.png"), dpi=180, bbox_inches="tight")
plt.close(fig)
with open(os.path.join(OUT, "P2_S3_spsc_senders.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["panel", "sender", "machine", "value"])
    w.writerows(rows)
print("ok")
