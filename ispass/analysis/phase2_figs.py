#!/usr/bin/env python3
"""Phase 2 (topology) figures."""

import csv
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase2_topo_steps import load, SIZES

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(H, "phase2")
MACH = ["1x4x4", "1x4x16", "4x4x16"]
ACT = {"1x4x4": 16, "1x4x16": 64, "4x4x16": 256}
TOPO = ["SPSC", "MPSC-actor", "MPSC-warp", "MPSC-CTA"]
GROUPS = [("app main body", ("main", "done")), ("claim a slot", ("claim",)), ("publish", ("publish",)),
          ("receive", ("recv",)), ("handler", ("handler",)), ("loop, termination, other", ("loop", "term", "other"))]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
os.makedirs(OUT, exist_ok=True)


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def head(fig, title, sub, ax0, ncol=6, lift=0):
    hin = fig.get_figheight()  # offsets in inches, so small and large figures get the same spacing
    top = max(a.get_position().y1 for a in fig.axes) + lift / hin  # lift: room for panel titles
    fig.text(0.06, top + 0.95 / hin, title, fontsize=12, fontweight="bold", va="bottom")
    fig.text(0.06, top + 0.88 / hin, sub, fontsize=8.5, color=INK2, va="top")
    h, l = ax0.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=ncol, loc="lower left", bbox_to_anchor=(0.055, top + 0.12 / hin), fontsize=8.5)


def main():
    # P2_T1: where each topology's time per message goes
    cyc, ins, _ = load()
    fig = plt.figure(figsize=(16, 4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1], wspace=0.25)
    rows = []
    ax0 = None
    for k, o in enumerate("0123"):
        ax = fig.add_subplot(gs[0, k], sharey=None if k < 2 else ax0)
        if k == 1:
            ax0 = ax
        for j, m in enumerate(MACH):
            bottom = 0
            for (name, steps), c in zip(GROUPS, CAT):
                v = st.mean(sum(cyc[(m, a, o)][s] for s in steps) for a in SIZES)
                ax.bar(j, v, bottom=bottom, color=c, width=0.7, edgecolor=SURF, linewidth=1.2,
                       label=name if j == 0 else None)
                rows.append([TOPO[int(o)], m, name, round(v, 1)])
                bottom += v
            ax.text(j, bottom, "%d" % round(bottom), ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["%s\n%d actors" % (m, ACT[m]) for m in MACH], fontsize=7.5)
        ax.set_title(TOPO[int(o)] + ("  (own scale)" if o == "0" else ""), fontsize=9)
        clean(ax)
        if k == 0:
            ax.set_ylabel("warp-cycles per message")
            first = ax
    for ax in fig.axes[2:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    head(fig, "Where each topology's time per message goes",
         "Warp-cycles per message by runtime step (mean over the 6 apps). Thread senders, global counters, large input. "
         "SPSC is on its own scale: its receive step is 10-40x the others'.", first)
    fig.savefig(os.path.join(OUT, "P2_T1_steps_by_topology.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, "P2_T1_steps_by_topology.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topology", "machine", "step", "warp_cycles_per_message"])
        w.writerows(rows)

    # P2_T2: SPSC receive instructions per message vs queues each receiving warp scans per lane (N / T)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    rows = []
    for o, c in zip("0123", CAT[:4]):
        xs, ys = [], []
        for m in MACH:
            n, t = ACT[m], int(m.split("x")[2])
            xs.append(n / t)
            ys.append(st.mean(ins[(m, a, o)]["recv"] for a in SIZES))
            rows.append([TOPO[int(o)], m, n / t, round(ys[-1], 1)])
        ax.plot(range(3), ys, color=c, lw=2, marker="o", ms=5, label=TOPO[int(o)])
    ax.set_yscale("log")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["1x4x4\nN/T = 4", "1x4x16\nN/T = 4", "4x4x16\nN/T = 16"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g" % v))
    clean(ax)
    ax.set_ylabel("receive instructions per message (log)")
    head(fig, "SPSC receive cost follows the queues to scan",
         "Warp instructions in the receive step per message. N = actors, T = lanes per warp: a receiving warp scans\n"
         "N queues per lane, T lanes at a time, so its work per message grows with N/T.", ax, ncol=4)
    fig.savefig(os.path.join(OUT, "P2_T2_receive_instructions.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, "P2_T2_receive_instructions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topology", "machine", "actors_per_lane", "recv_instructions_per_message"])
        w.writerows(rows)
    print("ok")

    # P2_T3: claim atomics per message, measured vs predicted
    rows = list(csv.DictReader(open(os.path.join(OUT, "P2_T3_claims.csv"))))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    SEND = ["thread", "warp", "CTA"]
    for ax, m in zip(axes, MACH):
        for i, t in enumerate(TOPO[1:]):
            for j, s in enumerate(SEND):
                r = next(x for x in rows if x["machine"] == m and x["topology"] == t and x["sender"] == s)
                x = i + (j - 1) * 0.27
                ax.bar(x, float(r["measured_mean"]), width=0.24, color=CAT[j], label="%s senders (measured)" % s if i == 0 else None)
                ax.plot([x, x], [float(r["measured_min_app"]), float(r["measured_max_app"])], color=INK2, lw=1)
                ax.plot([x - 0.1, x + 0.1], [float(r["predicted_claims_per_msg"])] * 2, color=INK, lw=2,
                        label="predicted" if (i, j) == (0, 0) else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels(TOPO[1:])
        ax.set_title("%s (%d actors)" % (m, ACT[m]), fontsize=9)
        clean(ax)
    axes[0].set_ylabel("claim atomics per message")
    head(fig, "Slot-claim atomics per message: measured vs predicted",
         "Bars: mean over apps (thin line: range over apps). Black dash: predicted if all lanes of a warp (or all threads of a CTA) "
         "send at once\nto uniformly random queues. SPSC needs no claim atomics (0, not shown). Global counters, large input.",
         axes[0], ncol=4)
    fig.savefig(os.path.join(OUT, "P2_T3_claims.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("T3 ok")

    # P2_T4: why SPSC stops scaling: L2 polls per message, queue footprint, queue DRAM traffic (thread senders)
    L = {"hs": "m4096", "ig": "m4096", "ps": "l64", "pl": "l64", "rp": "l4096", "ts": "l256"}
    runs = {x["run_id"]: x for x in csv.DictReader(open(os.path.join(H, "..", "share", "main_sweep", "runs.csv")))}
    am = {}
    for r, x in runs.items():
        if x["design"] == "o1s0e1":
            am[(x["machine"], r.split("/")[1], x["size"])] = int(x["messages_published"])
    polls, dram = {}, {}
    for x in csv.DictReader(open(os.path.join(H, "..", "share", "main_sweep", "memory.csv"))):
        m, a, d, z = x["run_id"].split("/")
        if x["phase"] != "all" or x["structure_group"] != "queue" or z != L[a] or d[2:] != "s0e1":
            continue
        k = (m, d[1], a)
        if x["level"] == "l1":
            polls[k] = polls.get(k, 0) + int(x["in_amo"]) / am[(m, a, z)]
        if x["level"] == "dram":
            dram[k] = dram.get(k, 0) + (int(x["in_rd"]) + int(x["in_wr"])) / am[(m, a, z)]
    foot = {(r.split("/")[0], r.split("/")[2][1], r.split("/")[1]): int(x["footprint_queue_bytes"]) / 2 ** 20
            for r, x in runs.items() if r.split("/")[3] == L[r.split("/")[1]] and r.split("/")[2][2:] == "s0e1"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    rows = []
    for ax, (name, data, ylab) in zip(axes, (("L2 polls per message", polls, "queue polls reaching L2 per message"),
                                            ("Queue memory", foot, "queue footprint (MB)"),
                                            ("Queue traffic to DRAM", dram, "queue DRAM requests per message"))):
        for o, c in zip("0123", CAT[:4]):
            ys = [st.mean(data.get((m, o, a), 0) for a in L) for m in MACH]  # rows with no traffic are left out of memory.csv
            ax.plot(range(3), ys, color=c, lw=2, marker="o", ms=5, label=TOPO[int(o)])
            rows += [[name, TOPO[int(o)], m, round(y, 3)] for m, y in zip(MACH, ys)]
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "%g" % v))
        ax.set_xticks(range(3))
        ax.set_xticklabels(["%s\n%d actors" % (m, ACT[m]) for m in MACH], fontsize=7.5)
        ax.set_title(name, fontsize=9)
        ax.set_ylabel(ylab + " (log)", fontsize=7.5)
        clean(ax)
    head(fig, "Why SPSC stops scaling: every receiver polls every queue",
         "A poll is a load-reserved read that goes to L2 (L1 is not coherent). Thread senders, global counters, large input; "
         "mean over the 6 apps.", axes[0], ncol=4)
    fig.savefig(os.path.join(OUT, "P2_T4_why_spsc_fails.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    with open(os.path.join(OUT, "P2_T4_why_spsc_fails.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "topology", "machine", "value"])
        w.writerows(rows)

    # P2_T5: the hottest atomic line (a queue's tail counter line), atomics per 1000 cycles
    hot = list(csv.DictReader(open(os.path.join(OUT, "P2_T4_hot_lines.csv"))))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for ax, m in zip(axes, MACH):
        for i, t in enumerate(TOPO[1:]):
            for j, s in enumerate(SEND):
                r = next(x for x in hot if x["machine"] == m and x["topology"] == t and x["sender"] == s)
                ax.bar(i + (j - 1) * 0.27, float(r["top_line_atomics_per_kcycle_mean"]), width=0.24, color=CAT[j],
                       label="%s senders" % s if i == 0 else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels(TOPO[1:])
        ax.set_title("%s (%d actors)" % (m, ACT[m]), fontsize=9)
        clean(ax)
    axes[0].set_ylabel("atomics per 1000 cycles\non the hottest line")
    head(fig, "The hottest cache line: a queue's tail counters",
         "Tail counters are packed 16 per 64-byte line, so all per-warp or per-CTA queues of a mailbox share one line;\n"
         "per-actor queues spread over actors/16 lines. Mean over apps; global counters, large input.", axes[0], ncol=3)
    fig.savefig(os.path.join(OUT, "P2_T5_hot_line.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("T4 T5 ok")


if __name__ == "__main__":
    main()
