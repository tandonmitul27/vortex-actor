#!/usr/bin/env python3
"""Phase 2c (termination) figure."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase2_figs import CAT, INK2, SURF, clean, head, ACT

H = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(H, "phase2", "P2_K_termination.csv"))))
MACH = ["1x4x4", "1x4x16", "4x4x16"]
SIZES = ["small", "mid", "large"]
TERM = ["done markers", "global counters", "per-CTA counters"]
get = lambda m, z, t, k: float(next(r for r in rows if r["machine"] == m and r["input"] == z and r["termination"] == t)[k])
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
ax = axes[0]
for j, z in enumerate(SIZES):
    ax.bar([i + (j - 1) * 0.27 for i in range(3)], [get(m, z, "done markers", "cycles_vs_global_counters") for m in MACH],
           width=0.24, color=CAT[j], label="%s input" % z)
ax.axhline(1, color=INK2, lw=0.8)
ax.set_xticks(range(3))
ax.set_xticklabels(["%s\n%d actors" % (m, ACT[m]) for m in MACH], fontsize=7.5)
ax.set_title("Done markers: cycles vs global counters", fontsize=9)
ax.set_ylabel("cycles / global-counter cycles")
clean(ax)
ax = axes[1]
for j, t in enumerate(TERM):
    for k, z in enumerate(("small", "mid")):
        ax.plot(range(3), [get(m, z, t, "cycles_after_last_message") / 1000 for m in MACH], color=CAT[j + 3 if j else 3],
                lw=2 if k == 0 else 1.5, ls="-" if k == 0 else "--", marker="o", ms=5 if k == 0 else 4,
                label="%s, %s input" % (t, z))
ax.set_ylim(0, 175)
ax.set_xticks(range(3))
ax.set_xticklabels(["%s\n%d actors" % (m, ACT[m]) for m in MACH], fontsize=7.5)
ax.set_title("Detection delay: last message to kernel end", fontsize=9)
ax.set_ylabel("thousand cycles")
clean(ax)
ax = axes[2]
for j, t in enumerate(TERM[1:]):
    ax.plot(range(3), [get("4x4x16", z, t, "term_l2_requests_per_msg") for z in SIZES], color=CAT[4 + j], lw=2,
            marker="o", ms=5, label="%s, all phases" % t)
    ax.plot(range(3), [get("4x4x16", z, t, "term_l2_requests_per_msg_in_messaging") for z in SIZES], color=CAT[4 + j],
            lw=1.5, ls="--", marker="o", ms=4, label="%s, messaging phase" % t)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g" % v))
ax.set_xticks(range(3))
ax.set_xticklabels(SIZES)
ax.set_title("Termination traffic at L2 per message, 4x4x16", fontsize=9)
ax.legend(frameon=False, fontsize=7)
clean(ax)
h1, l1 = axes[0].get_legend_handles_labels()
h2, l2 = axes[1].get_legend_handles_labels()
axes[0].legend(h1, l1, frameon=False, fontsize=7.5, loc="upper left")
axes[1].legend(h2, l2, frameon=False, fontsize=6.5, loc="upper left", ncol=2)
top = max(a.get_position().y1 for a in fig.axes)
hin = fig.get_figheight()
fig.text(0.06, top + 0.75 / hin, "Termination: markers cost messages, counters cost a fixed ~100k-cycle wait", fontsize=12,
         fontweight="bold", va="bottom")
fig.text(0.06, top + 0.68 / hin, "MPSC-actor queues, thread senders; mean over the 6 apps. Done markers send N² extra messages. Counters are checked "
         "only after 16 idle passes,\nso detection waits ~85-117k cycles after the last message (20-24% of a small-input "
         "run; the delay is below the timeline's resolution at the large input).", fontsize=8.5, color=INK2, va="top")
fig.savefig(os.path.join(H, "phase2", "P2_K_termination.png"), dpi=180, bbox_inches="tight")
print("ok")
