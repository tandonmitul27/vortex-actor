#!/usr/bin/env python3
"""Phase 5 (queueing and dynamics) figures: D1 Little's law, D2 queue length, D3 queued-time tails, D4 time profile,
D5 imbalance."""

import collections as C
import csv
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase2_figs import CAT, INK2, SURF, clean, head, TOPO, ACT, MACH

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase5")
os.makedirs(OUT, exist_ok=True)
SH = os.path.join(H, "..", "share", "main_sweep")
M = "4x4x16"
APPS = [("hs", "histogram"), ("ig", "index gather"), ("ps", "PageRank push"), ("pl", "PageRank pull"),
        ("rp", "random permutation"), ("ts", "topological sort")]
SZ = {"hs": ["m16", "m256", "m4096"], "ig": ["m16", "m256", "m4096"], "ps": ["l4", "l16", "l64"],
      "pl": ["l4", "l16", "l64"], "rp": ["l16", "l256", "l4096"], "ts": ["l4", "l16", "l256"]}
REPLY = {"ig", "pl", "rp"}
WARPS = {"1x4x4": 4, "1x4x16": 4, "4x4x16": 16}


def save(fig, name, header, rows):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


runs = {x["run_id"]: x for x in csv.DictReader(open(os.path.join(SH, "runs.csv")))}

# D1: Little's law, every run with >= 50 sampled messages
fig, ax = plt.subplots(figsize=(6, 4.6))
rows = []
for j, t in enumerate(TOPO):
    xs, ys = [], []
    for r, x in runs.items():
        if x["topology"] != t or int(x["msg_samples"]) < 50 or float(x["queued_msgs_mean"]) <= 0:
            continue
        pred = int(x["messages_published"]) / int(x["launch_cycles"]) * float(x["msg_queued_mean"])
        xs.append(float(x["queued_msgs_mean"]))
        ys.append(pred)
        rows.append([r, t, x["queued_msgs_mean"], round(pred, 2)])
    ax.scatter(xs, ys, s=7, color=CAT[j], alpha=0.6, lw=0, label=t)
ax.plot([0.5, 3e5], [0.5, 3e5], color=INK2, lw=1, ls="--")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("messages in queues, measured (mean over the run)")
ax.set_ylabel("arrival rate x mean queued time")
clean(ax)
ax.grid(axis="x", color="#e4e3df", lw=0.6)
head(fig, "Little's law holds: the queue counters agree",
     "One dot per run (1848 runs with >= 50 sampled messages); dashed line = equality.\n"
     "Median ratio 0.98, 10th-90th percentile 0.85-1.02.", ax, ncol=4)
save(fig, "P5_D1_littles_law", ["run_id", "topology", "queued_msgs_mean", "rate_x_queued_time"], rows)

# D2: messages queued per actor vs input size (MPSC-actor), and per topology (large input)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
rows = []
ax = axes[0]
for i, (a, name) in enumerate(APPS):
    ys = [float(runs["%s/%s/o1s0e1/%s" % (M, a, z)]["queued_msgs_mean"]) / ACT[M] for z in SZ[a]]
    ax.plot(range(3), ys, color=CAT[i], lw=2, marker="o", ms=5, ls="-" if a in REPLY else "--",
            label=name + (" (replies)" if a in REPLY else ""))
    rows += [["by size, MPSC-actor", name, z, round(y, 3)] for z, y in zip(SZ[a], ys)]
ax.set_xticks(range(3))
ax.set_xticklabels(["small", "mid", "large"])
ax.set_ylabel("messages queued per actor (mean)")
ax.set_title("MPSC-actor, by input size", fontsize=9)
ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
ax.set_ylim(0, 2)
clean(ax)
ax = axes[1]
for j, o in enumerate("0123"):
    v = [float(runs["%s/%s/o%ss0e1/%s" % (M, a, o, SZ[a][2])]["queued_msgs_mean"]) / ACT[M] for a, _ in APPS]
    ax.bar(j, st.mean(v), color=CAT[j], width=0.7)
    ax.text(j, st.mean(v), "%.1f" % st.mean(v), ha="center", va="bottom", fontsize=7.5)
    rows.append(["by topology, large", TOPO[j], "", round(st.mean(v), 3)])
ax.set_xticks(range(4))
ax.set_xticklabels(TOPO)
ax.set_title("per topology, large input (mean over apps)", fontsize=9)
clean(ax)
fig.text(0.06, 1.12, "Queues are nearly empty, except per-warp and per-CTA queues", fontsize=12, fontweight="bold")
fig.text(0.06, 1.03, "Mean messages sitting in queues, per actor. Apps whose handlers reply keep about 2x more queued "
         "than push apps; neither grows with the input from mid to large.\n%s (%d actors), thread senders, global "
         "counters." % (M, ACT[M]), fontsize=8.5, color=INK2, va="top")
save(fig, "P5_D2_queue_length", ["panel", "series", "size", "queued_msgs_per_actor"], rows)

# D3: queued time percentiles per topology (geometric mean over apps)
fig, ax = plt.subplots(figsize=(8, 3.4))
rows = []
PCT = [("msg_queued_p50", "median", "o"), ("msg_queued_p90", "90th pct", "s"), ("msg_queued_p99", "99th pct", "^"),
       ("msg_queued_max", "max", "x")]
for j, o in enumerate("0123"):
    xs = [runs["%s/%s/o%ss0e1/%s" % (M, a, o, SZ[a][2])] for a, _ in APPS]
    for k, (col, name, mk) in enumerate(PCT):
        g = math.exp(st.mean(math.log(max(float(x[col]), 1)) for x in xs))
        ax.plot(j + (k - 1.5) * 0.12, g, mk, color=CAT[k], ms=7, label=name if j == 0 else None)
        rows.append([TOPO[j], name, round(g)])
    p50 = math.exp(st.mean(math.log(float(x["msg_queued_p50"])) for x in xs))
    p99 = math.exp(st.mean(math.log(float(x["msg_queued_p99"])) for x in xs))
    ax.text(j + 0.32, p50, "p99/p50 = %.1f" % (p99 / p50), va="center", fontsize=7.5, color=INK2)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g" % v))
ax.set_xticks(range(4))
ax.set_xticklabels(TOPO)
ax.set_xlim(-0.5, 3.9)
ax.set_ylabel("cycles in queue (log)")
clean(ax)
head(fig, "Queued time: SPSC waits long but evenly; group queues have long tails",
     "Time a sampled message sits in its queue (publish to release), geometric mean over the 6 apps.\n"
     "%s (%d actors), thread senders, global counters, large input." % (M, ACT[M]), ax, ncol=4)
save(fig, "P5_D3_queued_time", ["topology", "percentile", "cycles"], rows)

# D4: time profile, MPSC-actor 4x4x16: release rate and queued messages over the run, small vs large input
FN = {"hs": "histogram", "ig": "index_gather", "ps": "PageRank_push", "pl": "PageRank_pull",
      "rp": "random_permutation", "ts": "topological_sort"}
fig, axes = plt.subplots(2, 6, figsize=(16, 5), sharex=True)
rows = []
for i, (a, name) in enumerate(APPS):
    for k, z in enumerate((SZ[a][0], SZ[a][2])):
        rid = "%s/%s/o1s0e1/%s" % (M, a, z)
        tl = [x for x in csv.DictReader(open(os.path.join(SH, "timeline", "%s_%s.csv" % (M, FN[a]))))
              if x["run_id"] == rid]
        t0, t1 = int(tl[0]["cycle_from"]), int(tl[-1]["cycle_to"])
        xs = [100 * ((int(x["cycle_from"]) + int(x["cycle_to"])) / 2 - t0) / (t1 - t0) for x in tl]
        rate = [1000 * int(x["messages_released"]) / max(int(x["cycle_to"]) - int(x["cycle_from"]), 1) for x in tl]
        q = [int(x["queued_msgs_end"]) / ACT[M] for x in tl]
        lab = ["small (%s)" % z, "large (%s)" % z][k]
        axes[0][i].plot(xs, rate, color=CAT[k], lw=1.4, label=["small input", "large input"][k])
        axes[1][i].plot(xs, q, color=CAT[k], lw=1.4)
        rows += [[name, z, round(x_, 1), round(r_, 2), round(q_, 3)] for x_, r_, q_ in zip(xs, rate, q)]
    axes[0][i].set_title(name, fontsize=9)
    for r_ in range(2):
        clean(axes[r_][i])
    axes[1][i].set_xlabel("% of the run")
axes[0][0].set_ylabel("messages released\nper 1000 cycles")
axes[1][0].set_ylabel("messages queued\nper actor")
head(fig, "Time profile: steady at large inputs; small inputs end with a long wait for termination",
     "Each run cut into ~100 equal time bins. %s (%d actors), MPSC-actor, thread senders, global counters."
     % (M, ACT[M]), axes[0][0], ncol=2)
save(fig, "P5_D4_time_profile", ["app", "size", "time_pct", "released_per_1000_cycles", "queued_per_actor"], rows)

# D5: imbalance: spread of done() times within each round, share of kernel cycles
ev = C.defaultdict(lambda: C.defaultdict(list))
for x in csv.DictReader(open(os.path.join(SH, "events.csv"))):
    if "/o1s0e1/" in x["run_id"]:
        ev[x["run_id"]][x["event"]].append(int(x["cycle"]))


def spread(r, m):
    d = sorted(ev[r]["done"])
    re_ = sorted(ev[r]["round_end"])
    bounds = [max(re_[i:i + WARPS[m]]) for i in range(0, len(re_), WARPS[m])] + [float("inf")]
    tot, lo = 0, 0
    for b in bounds:
        g = [t for t in d if lo <= t < b]
        if g:
            tot += max(g) - min(g)
        lo = b
    return 100 * tot / int(runs[r]["cycles"])


fig, axes = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
rows = []
for ax, m in zip(axes, MACH):
    for i, (a, name) in enumerate(APPS):
        for k, z in enumerate(SZ[a]):
            v = spread("%s/%s/o1s0e1/%s" % (m, a, z), m)
            ax.bar(i * 4 + k, v, color=CAT[k], width=0.85, label=["small", "mid", "large"][k] + " input" if i == 0 else None)
            rows.append([m, name, z, round(v, 1)])
    ax.set_xticks([i * 4 + 1 for i in range(6)])
    ax.set_xticklabels([n.replace(" ", "\n", 1) for _, n in APPS], fontsize=7)
    ax.set_title("%s (%d actors)" % (m, ACT[m]), fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%d%%" % v))
    clean(ax)
axes[0].set_ylabel("first-to-last done() time\n(share of kernel cycles)")
head(fig, "Imbalance: actors finish together at large inputs, except PageRank",
     "Time from the first to the last warp's done() call, summed over rounds for PageRank (3 rounds), as a share of "
     "kernel cycles.\nMPSC-actor, thread senders, global counters. Destinations are uniform.", axes[0], ncol=3, lift=0.2)
save(fig, "P5_D5_imbalance", ["machine", "app", "size", "done_spread_pct"], rows)
print("ok")
