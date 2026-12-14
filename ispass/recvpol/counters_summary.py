#!/usr/bin/env python3
"""Summary of the receive-policy counter runs (counters.sh), one row per run.

  counters_summary.py [<counters dir>]      default: $R/counters (R = ~/ispass_results/recvpol)

Per run, from S.stats.json.gz and the kernel's line table (ispass/tools/fgc_map.py's steps):
  cycles        kernel cycles
  recv% ...     share of all warp-cycles in each runtime step: recv (polling and taking messages),
                send (claim + publish: reserving a slot and writing the message), handler (the app's
                message handlers), main (the app's main body), loop/term/other (the actor loop,
                termination checks, the rest)
  polls/msg     queue reads in recv (LR requests at the L1) per message delivered
  recv simt%    active lanes per issued recv instruction (lanes left idle by divergence)
  drain%        share of the kernel's cycles after the main bodies finished sending (phases
                finish + drain + term of fgc_phase.py)
  wait p50/p99  cycles a sampled message spent in its queue, from publish to release, per mailbox
                (ring0 = mailbox 0, ring1 = mailbox 1: for index gather, requests and replies)
Writes counters.csv next to the counter folders and prints the table.
"""
import csv
import gzip
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import fgc_map  # noqa: E402

POLICY = {0: "interleave", 1: "drain", 2: "block", 3: "block_warp"}
MACHINE = {"build_b1c64": "1x4x4", "build_b1c16t64": "1x4x16", "build_b4c64": "4x4x16"}
STATES = ("issue", "scrb", "head", "fetch", "wait", "idle")


def pct(v, q):
    if not v:
        return ""
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def summarize(run_dir):
    d = json.load(gzip.open(os.path.join(run_dir, "S.stats.json.gz"), "rt"))
    elf = os.path.join(run_dir, "kernel.elf")
    # the step tags come from the runtime source the kernel was built from (copied by counters.sh)
    live = os.path.realpath(os.path.join(HERE, "..", "..", "tests", "regression", "fgc_common", "fgc_actor.h"))
    fgc_map.SRC_MAP[live] = os.path.join(run_dir, "src", "fgc_actor.h")
    F = d["pc_fields"]
    threads = d["config"]["threads"]
    pcs = sorted({int(pc, 16) for c in d["cores"] for pc in c["pcs"]} | {int(pc, 16) for pc in d["l1"]["by_pc"]} - {0})
    frames = fgc_map.symbolize(elf, pcs)
    step = {pc: fgc_map.step_of(frames.get(pc, [])) for pc in pcs}

    acc = defaultdict(lambda: defaultdict(int))
    for c in d["cores"]:
        for pc_hex, row in c["pcs"].items():
            s = step.get(int(pc_hex, 16), "other")
            for i, f in enumerate(F):
                acc[s][f] += row[i]
    wc = {s: sum(g[f] for f in STATES) for s, g in acc.items()}
    total = sum(wc.values())
    share = lambda *names: 100.0 * sum(wc.get(n, 0) for n in names) / total if total else 0.0

    msgs = sum(ph[1] for c in d["cores"] for ph in c["msgs"])          # released (delivered) messages
    lr = sum(v["in"][3] for pc, v in d["l1"]["by_pc"].items() if step.get(int(pc, 16)) == "recv")
    recv = acc.get("recv", {})
    simt = 100.0 * recv["lanes"] / (recv["issue"] * threads) if recv.get("issue") else 0.0

    b = d["phase_bounds"]                                                # start | msg | finish | drain | term
    cycles = int(open(os.path.join(run_dir, "S.log")).read().split("KERNEL: cycles=")[1].split()[0])
    drain = 100.0 * max(0, cycles - b[1]) / cycles if cycles else 0.0

    # queue wait: pair each sampled slot's publish (kind 3) with its next release (kind 4)
    rings = [(t["name"], t["base"], t["base"] + t["size"]) for t in d["tags"] if t["name"].startswith("ring")]
    ring_of = lambda a: next((n for n, lo, hi in rings if lo <= a < hi), "?")
    pending, waits = {}, defaultdict(list)
    for kind, addr, cyc in sorted(d["msg_samples"], key=lambda s: s[2]):
        if kind == 3:
            pending[addr] = cyc
        elif kind == 4 and addr in pending:
            waits[ring_of(addr)].append(cyc - pending.pop(addr))
    return {"cycles": cycles, "recv%": share("recv"), "send%": share("claim", "publish"),
            "handler%": share("handler"), "main%": share("main"), "loop%": share("loop"),
            "term%": share("term", "done"), "other%": share("other"),
            "polls/msg": lr / msgs if msgs else 0.0, "recv simt%": simt, "drain%": drain, "msgs": msgs,
            "waits": {r: (statistics.median(v), pct(v, 0.99), len(v)) for r, v in sorted(waits.items())}}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.environ.get("R", os.path.expanduser("~/ispass_results/recvpol")), "counters")
    rows = []
    for dirpath, _, files in os.walk(root):
        if "S.stats.json.gz" not in files:
            continue
        tree, app, dp, label = os.path.relpath(dirpath, root).split(os.sep)
        design, pol = dp.rsplit("_p", 1)
        s = summarize(dirpath)
        w = s.pop("waits")
        row = {"machine": MACHINE.get(tree, tree), "app": app, "design": design, "label": label,
               "policy": POLICY[int(pol)], **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()}}
        for r, (p50, p99, n) in w.items():
            row[f"{r} wait p50"], row[f"{r} wait p99"] = int(p50), int(p99)
        rows.append(row)
    order = {p: i for i, p in enumerate(POLICY.values())}
    rows.sort(key=lambda r: (r["machine"], r["app"], r["design"], r["label"], order[r["policy"]]))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(root, "counters.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    show = ["app", "design", "label", "policy", "cycles", "recv%", "send%", "handler%", "main%", "polls/msg",
            "recv simt%", "drain%", "ring0 wait p50", "ring0 wait p99", "ring1 wait p50", "ring1 wait p99"]
    print(" ".join(f"{k[:11]:>11}" for k in show))
    for r in rows:
        print(" ".join(f"{str(r.get(k, ''))[:11]:>11}" for k in show))


if __name__ == "__main__":
    main()
