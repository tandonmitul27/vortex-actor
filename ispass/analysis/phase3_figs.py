#!/usr/bin/env python3
"""Phase 3 (where the time goes) figures: W1 step shares, W2 warp states and the fetch cost, W3 instructions per
message, W4 useful share, W5 phases."""

import collections as C
import csv
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase2_topo_steps import load, SIZES, AB, S, STEPS
from phase2_figs import GROUPS, CAT, INK2, SURF, clean, head, TOPO, ACT, MACH

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase3")
os.makedirs(OUT, exist_ok=True)
SHARE = os.path.join(H, "..", "share", "main_sweep")
M = "4x4x16"
SZ = {"histogram": ["m16", "m256", "m4096"], "index gather": ["m16", "m256", "m4096"],
      "PageRank push": ["l4", "l16", "l64"], "PageRank pull": ["l4", "l16", "l64"],
      "random permutation": ["l16", "l256", "l4096"], "topological sort": ["l4", "l16", "l256"]}
STATES = [("issue", "issuing"), ("scrb", "operand not ready (memory, atomics)"), ("head", "ready, unit busy"),
          ("fetch", "fetching the instruction"), ("wait", "held by a branch or barrier"),
          ("idle", "another warp scheduled")]


def save(fig, name, header, rows):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


cyc, ins, state = load()

# W1: share of warp-cycles by step, per app and topology
fig, axes = plt.subplots(1, 6, figsize=(16, 3.8), sharey=True)
rows = []
for ax, a in zip(axes, SIZES):
    for j, o in enumerate("0123"):
        c = cyc[(M, a, o)]
        tot = sum(c.values())
        bottom = 0
        for (name, steps), col in zip(GROUPS, CAT):
            v = 100 * sum(c[s] for s in steps) / tot
            ax.bar(j, v, bottom=bottom, color=col, width=0.7, edgecolor=SURF, linewidth=1.2,
                   label=name if j == 0 else None)
            rows.append([a, TOPO[j], name, round(v, 1), round(tot)])
            bottom += v
        ax.text(j, 101, "%d" % round(tot), ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["SPSC", "MPSC-\nactor", "MPSC-\nwarp", "MPSC-\nCTA"], fontsize=7)
    ax.set_title(a, fontsize=9, pad=14)
    ax.set_ylim(0, 100)
    clean(ax)
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%d%%" % v))
axes[0].set_ylabel("share of warp-cycles")
head(fig, "Where the time goes: receiving dominates every topology",
     "Share of warp-cycles by runtime step; the number above each bar is warp-cycles per message. "
     "%s (%d actors), thread senders, global counters, large input." % (M, ACT[M]), axes[0], lift=0.35)
save(fig, "P3_W1_step_shares", ["app", "topology", "step", "share_pct", "warp_cycles_per_message"], rows)

# W2: warp-state split per step, per MPSC topology
SH = ["main", "claim", "publish", "recv", "handler", "loop"]
NAMES = {"main": "app main body", "claim": "claim a slot", "publish": "publish", "recv": "receive",
         "handler": "handler", "loop": "receive loop"}
fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
rows = []
for ax, o in zip(axes, "123"):
    for i, s in enumerate(SH):
        tot = C.Counter()
        for a in SIZES:
            for k in S:
                tot[k] += state[(M, a, o, s)][k]
        t = sum(tot.values())
        left = 0
        for (k, name), col in zip(STATES, CAT):
            v = 100 * tot[k] / t
            ax.barh(i, v, left=left, color=col, height=0.7, edgecolor=SURF, linewidth=1.2,
                    label=name if i == 0 else None)
            if v >= 8:
                ax.text(left + v / 2, i, "%d" % round(v), ha="center", va="center", fontsize=7,
                        color="white" if col in ("#2a78d6", "#eb6834", "#008300") else "#0b0b0b")
            rows.append([TOPO[int(o)], s, k, round(v, 1)])
            left += v
    ax.set_yticks(range(len(SH)))
    ax.set_yticklabels([NAMES[s] for s in SH])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%d%%" % v))
    ax.set_title(TOPO[int(o)], fontsize=9)
    clean(ax)
    ax.grid(False)
head(fig, "Why each step is slow: memory waits and instruction fetch, in every step",
     "Share of each step's warp-cycles by warp state; mean over the 6 apps. "
     "%s (%d actors), thread senders, global counters, large input." % (M, ACT[M]), axes[0], ncol=3, lift=0.2)
save(fig, "P3_W2_states_per_step", ["topology", "step", "state", "share_pct"], rows)

# W2b: fetch warp-cycles per warp instruction, by step, over all runs
fpi = C.defaultdict(list)
for x in csv.DictReader(open(os.path.join(SHARE, "steps.csv"))):
    if x["phase"] == "all" and int(x["warp_instructions"]) > 1000:
        fpi[x["step"]].append(int(x["fetch_cycles"]) / int(x["warp_instructions"]))
SB = ["main", "claim", "publish", "recv", "handler", "loop"]
fig, ax = plt.subplots(figsize=(7, 3.2))
rows = []
for i, s in enumerate(SB):
    v = sorted(fpi[s])
    med, lo, hi = st.median(v), v[len(v) // 10], v[9 * len(v) // 10]
    ax.plot([i, i], [lo, hi], color=CAT[0], lw=2, solid_capstyle="round")
    ax.plot(i, med, "o", color=CAT[0], ms=8, mec=SURF, mew=2)
    ax.text(i + 0.12, med, "%.1f" % med, va="center", fontsize=7.5)
    rows.append([s, len(v), round(med, 2), round(lo, 2), round(hi, 2)])
ax.axhline(6, color=CAT[1], lw=1.2, ls="--")
ax.text(len(SB) - 0.5, 6.15, "instruction-cache hit latency (6 cycles)", ha="right", va="bottom", fontsize=7.5,
        color=INK2)
ax.set_xticks(range(len(SB)))
ax.set_xticklabels([NAMES[s] for s in SB])
ax.set_ylim(0, 8)
ax.set_ylabel("fetch warp-cycles per\nwarp instruction")
clean(ax)
fig.text(0.06, 1.1, "The fetch state is a fixed cost per instruction", fontsize=12, fontweight="bold")
fig.text(0.06, 1.0, "simx holds a warp from fetch until decode, so each instruction waits about one instruction-cache "
         "hit.\nMedian (dot) and 10th-90th percentile (bar) over all 1944 runs.", fontsize=8.5, color=INK2, va="top")
save(fig, "P3_W2_fetch_per_instruction", ["step", "runs", "median", "p10", "p90"], rows)

# W3: instructions per message, total by size, and the split by phase (MPSC-actor)
runs = {x["run_id"]: x for x in csv.DictReader(open(os.path.join(SHARE, "runs.csv")))}
msgs = C.defaultdict(list)
for x in runs.values():
    if x["design"][5] in "12":
        msgs[(x["machine"], x["app"], x["size"])].append(int(x["messages_published"]))
am = {k: st.median(v) for k, v in msgs.items()}
tot = C.Counter()
byph = C.Counter()
for x in csv.DictReader(open(os.path.join(SHARE, "steps.csv"))):
    m, a, d, z = x["run_id"].split("/")
    if d[3] != "0" or d[5] != "1":
        continue
    n = int(x["warp_instructions"]) / am[(m, AB[a], z)]
    if x["phase"] == "all":
        tot[(m, AB[a], d[1], z)] += n
    elif m == M and d[1] == "1":
        byph[(AB[a], z, "messaging" if x["phase"] in ("messaging", "start-up") else "finishing, drain, termination")] += n
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
rows = []
ax = axes[0]
for j, o in enumerate("0123"):
    ys = [st.mean(tot[(M, a, o, SZ[a][i])] for a in SZ) for i in range(3)]
    ax.plot(range(3), ys, color=CAT[j], lw=2, marker="o", ms=5, label=TOPO[j])
    rows += [["total", TOPO[j], "", ["small", "mid", "large"][i], round(y, 1)] for i, y in enumerate(ys)]
ax.set_yscale("log")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g" % v))
ax.set_xticks(range(3))
ax.set_xticklabels(["small", "mid", "large"])
ax.set_title("all phases, per topology (mean over apps, log)", fontsize=9)
ax.set_ylabel("warp instructions per message")
clean(ax)
ax.legend(frameon=False, fontsize=7.5)
ax = axes[1]
PHC = [("messaging", CAT[0]), ("finishing, drain, termination", CAT[3])]
for i, a in enumerate(SZ):
    for k, z in enumerate((SZ[a][0], SZ[a][2])):
        x = i * 3 + k
        bottom = 0
        for p, col in PHC:
            v = byph[(a, z, p)]
            ax.bar(x, v, bottom=bottom, color=col, width=0.85, edgecolor=SURF, linewidth=1.2,
                   label=p if x == 0 else None)
            rows.append(["MPSC-actor by phase", a, p, ["small", "large"][k], round(v, 1)])
            bottom += v
        ax.text(x, -4, ["S", "L"][k], ha="center", va="top", fontsize=7, color=INK2)
ax.set_xticks([i * 3 + 0.5 for i in range(6)])
ax.set_xticklabels([a.replace(" ", "\n", 1) for a in SZ], fontsize=7)
ax.tick_params(axis="x", pad=12)
ax.set_title("MPSC-actor by phase, small (S) vs large (L) input", fontsize=9)
ax.legend(frameon=False, fontsize=7.5)
clean(ax)
fig.text(0.06, 1.17, "Instructions per message fall with input size mostly because the wait for termination is a fixed cost",
         fontsize=12, fontweight="bold")
fig.text(0.06, 1.08, "During messaging, a message costs within 20%% at small and large input (topological sort: 61 vs 42); at the small "
         "input, actors\nkeep polling empty queues until termination is detected (~100k cycles with counters). %s (%d actors), thread senders, "
         "global counters." % (M, ACT[M]), fontsize=8.5, color=INK2, va="top")
save(fig, "P3_W3_instructions_per_message", ["panel", "series", "phase", "size", "warp_instructions_per_message"], rows)

# W4: useful work (app main body + handler) share per app and machine, MPSC-actor
fig, ax = plt.subplots(figsize=(9, 3.2))
rows = []
for i, a in enumerate(SIZES):
    for j, m in enumerate(MACH):
        c = cyc[(m, a, "1")]
        v = 100 * sum(c[s] for s in ("main", "done", "handler")) / sum(c.values())
        ax.bar(i * 4 + j, v, color=CAT[j], width=0.85, label="%s (%d actors)" % (m, ACT[m]) if i == 0 else None)
        rows.append([a, m, round(v, 1)])
    ax.text(i * 4 + 1, v + 6, "%d%%" % round(v), ha="center", fontsize=7.5, color=INK2)
ax.set_xticks([i * 4 + 1 for i in range(6)])
ax.set_xticklabels(list(SIZES))
ax.set_ylim(0, 60)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%d%%" % v))
ax.set_ylabel("app main body + handler\nshare of warp-cycles")
clean(ax)
head(fig, "Useful work is 16-50% of the time, set by the app, not the machine",
     "Share of warp-cycles in the app's own code (main body and handler); the rest is messaging runtime.\n"
     "MPSC-actor, thread senders, global counters, large input.", ax, ncol=3)
save(fig, "P3_W4_useful_share", ["app", "machine", "useful_share_pct"], rows)

# W5: phase split per app and size
PH = [("start_up", "start-up"), ("messaging", "messaging"), ("finishing", "finishing"), ("drain", "drain"),
      ("termination", "termination")]
fig, ax = plt.subplots(figsize=(12, 3.6))
rows = []
for i, a in enumerate(SZ):
    for k, z in enumerate(SZ[a]):
        x = runs["%s/%s/o1s0e1/%s" % (M, [b for b in AB if AB[b] == a][0], z)]
        L = int(x["launch_cycles"])
        bottom = 0
        for (p, name), col in zip(PH, CAT[:2] + [CAT[3], CAT[4], CAT[5]]):
            v = 100 * int(x["cycles_" + p]) / L
            ax.bar(i * 4 + k, v, bottom=bottom, color=col, width=0.85, edgecolor=SURF, linewidth=1.2,
                   label=name if i == 0 and k == 0 else None)
            rows.append([a, z, name, round(v, 1)])
            bottom += v
        ax.text(i * 4 + k, -3, z, ha="center", va="top", fontsize=6.5, color=INK2)
ax.set_xticks([i * 4 + 1 for i in range(6)])
ax.set_xticklabels(list(SZ))
ax.tick_params(axis="x", pad=12)
ax.set_ylim(0, 100)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%d%%" % v))
ax.set_ylabel("share of kernel launch cycles")
clean(ax)
head(fig, "Phases: messaging dominates at large inputs; the tail matters at small ones",
     "Share of launch cycles by phase, per app and input size. %s (%d actors), MPSC-actor, thread senders, "
     "global counters." % (M, ACT[M]), ax, ncol=5)
save(fig, "P3_W5_phases", ["app", "size", "phase", "share_pct"], rows)
print("ok")
