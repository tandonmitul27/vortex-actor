#!/usr/bin/env python3
"""Stage-1 study analysis: one row per run, then the report.

  fgc_study.py collect <results dir> [-j N]   per run: <tree>/<app>/<design>/<S|L>.ana.json
  fgc_study.py report  <results dir>          writes report.md and runs.csv

A run's row: kernel cycles; warp-cycles per actor step (from the per-PC
counters and the // @step tags, via fgc_map); the six warp states; SIMT
efficiency; requests arriving at L2 and at DRAM per buffer group. Collection is
incremental: a run with an .ana.json is not read again.
"""

import argparse
import csv
import gzip
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgc_map  # noqa: E402

STATES = ["issue", "scrb", "head", "fetch", "wait", "idle"]
STEPS = ["main", "claim", "publish", "recv", "handler", "term", "done", "loop", "other"]
GROUPS = ["queue", "index", "term", "app", "stack", "other"]
PHASES = ["start", "msg", "finish", "drain", "term"]  # phase banks of the simulator, in order
APPS = ["fgc_hs", "fgc_ps", "fgc_ig", "fgc_pl", "fgc_rp", "fgc_ts"]
NAMES = {"fgc_hs": "histogram", "fgc_ps": "PageRank push", "fgc_ig": "index gather",
         "fgc_pl": "PageRank pull", "fgc_rp": "random permutation", "fgc_ts": "topological sort"}
TOPO = {"0": "SPSC", "1": "MPSC-actor", "2": "MPSC-warp", "3": "MPSC-CTA"}
SENDER = {"0": "thread", "1": "warp", "2": "CTA"}
TERM = {"0": "done markers", "1": "global counters", "2": "per-CTA counters"}
OBJDUMP = os.path.expanduser("~/tools_v3/llvm-vortex/bin/llvm-objdump")
TREES = ["build_b1c64", "build_b4c64", "build_b16c64"]
MACH = {"build_b1c64": "1c, 16 actors", "build_b4c64": "4c, 256 actors", "build_b16c64": "16c, 1024 actors"}


def group_of(tag):
    if tag.startswith("ring"):
        return "queue"
    if tag.startswith("tail") or tag.startswith("head"):
        return "index"
    if tag == "term":
        return "term"
    if tag == "stack":
        return "stack"
    if tag in ("untagged", "time"):
        return "other"
    return "app"


def step_name(s):
    # "process" is the call into the handler; count it with the handler
    return "handler" if s == "process" else (s if s in STEPS else "other")


def analyse(run):
    """run = (dir, size) -> row dict; writes <size>.ana.json."""
    d, z = run
    out = os.path.join(d, z + ".ana.json")
    log = open(os.path.join(d, z + ".log")).read()
    m = re.search(r"KERNEL: cycles=(\d+)", log)
    row = {"cycles": int(m.group(1)) if m else None, "pass": "PASSED" in log}
    st = os.path.join(d, z + ".stats.json.gz")
    if row["pass"] and os.path.exists(st):
        s = json.load(gzip.open(st))
        pcs = sorted({int(pc, 16) for c in s["cores"] for pc in c["pcs"]}
                     | {int(pc, 16) for lv in ("l2", "dram") for pc in s[lv]["by_pc"]} - {0})
        frames = pin_sources(fgc_map.symbolize(os.path.join(d, "kernel.elf"), pcs), d)
        row.update(summary(s, [c["pcs"] for c in s["cores"]], s, frames))
        mpcs = message_pcs(os.path.join(d, "kernel.elf"), frames)
        row["msgs"] = messages(s, [c["pcs"] for c in s["cores"]], mpcs)
        if s.get("phase_bounds"):
            # per phase (the host bank, uploads and readback, is left out)
            ends = s["phase_bounds"] + [s["launch_end"]]
            starts = [0] + s["phase_bounds"]
            row["phases"] = {}
            for i, name in enumerate(PHASES):
                p = s["phases"][i]
                r = summary(s, p["cores"], p, frames)
                r["cycles"] = max(0, ends[i] - starts[i])
                r["msgs"] = messages(s, p["cores"], mpcs)
                row["phases"][name] = r
    json.dump(row, open(out, "w"))
    return row


def pin_sources(frames, d):
    """Source lines are looked up in the copy of the runtime saved with the
    run (a src/ folder in the run's directory or a parent), since the tree's
    copy may have changed since the binary was built."""
    while d != os.path.dirname(d) and not os.path.isdir(os.path.join(d, "src")):
        d = os.path.dirname(d)
    src = os.path.join(d, "src")
    if not os.path.isdir(src):
        return frames
    saved = set(os.listdir(src))
    pin = lambda path: os.path.join(src, os.path.basename(path)) if os.path.basename(path) in saved else path
    return {pc: [(pin(path), line) for path, line in fr] for pc, fr in frames.items()}


def message_pcs(elf, frames):
    """The stores of the per-message increment in deliver() (fgc_actor.h,
    "++unpub_"), one per inlined copy: their active lanes count the messages
    handled."""
    line = None
    for path, _ in (f[0] for f in frames.values() if f):
        if path.endswith("fgc_actor.h"):
            for n, text in enumerate(open(path), 1):
                if "++unpub_[mb];" in text:
                    line = n
            break
    out = subprocess.run([OBJDUMP, "-d", "--no-show-raw-insn", elf], capture_output=True, text=True).stdout
    store = {int(m.group(1), 16) for m in re.finditer(r"^\s*([0-9a-f]+):\s+s[bhwd]\s", out, re.M)}
    return {pc for pc, f in frames.items()
            if pc in store and f and f[0][0].endswith("fgc_actor.h") and f[0][1] == line}


def messages(s, cores, mpcs):
    L = s["pc_fields"].index("lanes")
    return sum(r[L] for pcs in cores for pc, r in pcs.items() if int(pc, 16) in mpcs)


def summary(s, cores, mem, frames):
    """warp-cycles per step and state, SIMT, instructions, L2/DRAM per group"""
    F = s["pc_fields"]
    threads = s["config"]["threads"]
    steps = defaultdict(int)
    states = defaultdict(int)
    lanes = issue = commits = 0
    for pcs in cores:
        for pc_hex, r in pcs.items():
            w = sum(r[F.index(k)] for k in STATES)
            steps[step_name(fgc_map.step_of(frames.get(int(pc_hex, 16), [])))] += w
            for k in STATES:
                states[k] += r[F.index(k)]
            lanes += r[F.index("lanes")]
            issue += r[F.index("issue")]
            commits += r[F.index("commits")]
    row = {"steps": dict(steps), "states": dict(states),
           "simt": lanes / (issue * threads) if issue else 0.0, "instrs": commits}
    for lv in ("l2", "dram"):
        g = defaultdict(lambda: [0, 0, 0])  # rd, wr, amo arriving at this level
        for t, f in mem[lv]["by_tag"].items():
            fi = f["in"]
            acc = g[group_of(t)]
            acc[0] += fi[0]
            acc[1] += fi[1]
            acc[2] += fi[3]
        row[lv] = dict(g)
    return row


def runs_of(root):
    for tree in TREES:
        for app in APPS:
            base = os.path.join(root, tree, app)
            if not os.path.isdir(base):
                continue
            for des in sorted(os.listdir(base)):
                for z in "SL":
                    d = os.path.join(base, des)
                    if os.path.exists(os.path.join(d, z + ".done")):
                        yield tree, app, des, z, d


def collect(root, jobs):
    todo = [(d, z) for _, _, _, z, d in runs_of(root) if not os.path.exists(os.path.join(d, z + ".ana.json"))]
    with ProcessPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(analyse, todo, chunksize=4)):
            pass
    print("analysed %d new runs" % len(todo))


def load(root):
    rows = []
    for tree, app, des, z, d in runs_of(root):
        p = os.path.join(d, z + ".ana.json")
        if os.path.exists(p):
            r = json.load(open(p))
            r.update(tree=tree, app=app, design=des, size=z)
            rows.append(r)
    return rows


def label(des):
    return "%s / %s / %s" % (TOPO[des[1]], SENDER[des[3]], TERM[des[5]])


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def report(root):
    rows = load(root)
    by = {(r["tree"], r["app"], r["design"], r["size"]): r for r in rows}
    designs = sorted({r["design"] for r in rows})
    o = ["# ISPASS stage 1: buffer designs across the six applications", "",
         "Kernel cycles from the per-core counters; every run checks its result on the host. "
         "A design is topology / sender granularity / termination detection. "
         "\"x\" = failed or not feasible, blank = not finished.", ""]

    # 1. best design and spread per app, machine, size
    o += ["## 1. Best and worst design per application", "",
          "| machine | size | app | designs run | best design | best cycles | worst design | worst / best | default* / best |",
          "|---|---|---|---|---|---|---|---|---|"]
    for tree in TREES:
        for z in "SL":
            for app in APPS:
                cs = {des: by[(tree, app, des, z)]["cycles"] for des in designs
                      if (tree, app, des, z) in by and by[(tree, app, des, z)]["pass"]}
                if len(cs) < 2:
                    continue
                b = min(cs, key=cs.get)
                w = max(cs, key=cs.get)
                dflt = cs.get("o1s0e1")
                o.append("| %s | %s | %s | %d/36 | %s | %d | %s | %.1fx | %s |" % (
                    MACH[tree], z, NAMES[app], len(cs), label(b), cs[b], label(w), cs[w] / cs[b],
                    "%.2fx" % (dflt / cs[b]) if dflt else "-"))
    o += ["", "*default = MPSC-actor / thread / global counters.", ""]

    # 2. one axis at a time: geometric mean over the other two axes and the apps
    o += ["## 2. Each choice on its own", "",
          "Cycles relative to the best option of that axis, geometric mean over the six "
          "applications and every setting of the other two axes (only points where all options ran).", ""]
    for axis, pos, names in (("topology", 1, TOPO), ("sender", 3, SENDER), ("termination", 5, TERM)):
        o += ["### %s" % axis, "", "| machine | size | " + " | ".join(names.values()) + " |",
              "|---|---|" + "---|" * len(names)]
        for tree in TREES:
            for z in "SL":
                ratios = defaultdict(list)
                for app in APPS:
                    others = {des[:pos] + "_" + des[pos + 1:] for des in designs}
                    for oth in others:
                        cs = {}
                        for k in names:
                            des = oth[:pos] + k + oth[pos + 1:]
                            r = by.get((tree, app, des, z))
                            if r and r["pass"]:
                                cs[k] = r["cycles"]
                        if len(cs) == len(names):
                            best = min(cs.values())
                            for k, c in cs.items():
                                ratios[k].append(c / best)
                if ratios:
                    o.append("| %s | %s | " % (MACH[tree], z) + " | ".join(
                        "%.2fx (%d)" % (gmean(ratios[k]), len(ratios[k])) for k in names) + " |")
        o.append("")

    # 3. where the cycles go: best and default design per app (largest machine finished)
    o += ["## 3. Where the warp-cycles go", "",
          "Share of all warp-cycles per actor step (main = the application's sending body, "
          "handler = message handlers, claim/publish = sending, recv = polling and taking messages, "
          "term/done = termination, loop = actor loop control). Per application: the best, the default "
          "and the worst design run so far; every design is in runs.csv.", ""]
    for tree in TREES:
        for z in "SL":
            sec = []
            for app in APPS:
                cs = {des: by[(tree, app, des, z)]["cycles"] for des in designs
                      if by.get((tree, app, des, z), {}).get("steps")}
                if not cs:
                    continue
                pick = sorted({min(cs, key=cs.get), max(cs, key=cs.get)} | ({"o1s0e1"} & set(cs)), key=cs.get)
                for des in pick:
                    r = by[(tree, app, des, z)]
                    tot = sum(r["steps"].values())
                    sec.append("| %s | %s | %d | " % (NAMES[app], label(des), r["cycles"]) + " | ".join(
                        "%.0f" % (100.0 * r["steps"].get(k, 0) / tot) for k in STEPS) + " | %.0f |" % (100 * r["simt"]))
            if sec:
                o += ["### %s, size %s" % (MACH[tree], z), "",
                      "| app | design | cycles | " + " | ".join(STEPS) + " | SIMT % |",
                      "|---|---|---|" + "---|" * (len(STEPS) + 1)] + sec + [""]

    open(os.path.join(root, "report.md"), "w").write("\n".join(o) + "\n")

    # every run, every number, for plotting
    with open(os.path.join(root, "runs.csv"), "w", newline="") as f:
        cols = (["machine", "app", "topology", "sender", "termination", "size", "pass", "cycles", "instrs", "simt"]
                + ["step_" + k for k in STEPS] + ["state_" + k for k in STATES]
                + ["%s_%s_%s" % (lv, g, k) for lv in ("l2", "dram") for g in GROUPS for k in ("rd", "wr", "amo")])
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            des = r["design"]
            line = [r["tree"][6:], r["app"][4:], TOPO[des[1]], SENDER[des[3]], TERM[des[5]], r["size"],
                    int(r["pass"]), r["cycles"], r.get("instrs"), "%.3f" % r.get("simt", 0)]
            line += [r.get("steps", {}).get(k, 0) for k in STEPS] + [r.get("states", {}).get(k, 0) for k in STATES]
            line += [r.get(lv, {}).get(g, [0, 0, 0])[i] for lv in ("l2", "dram") for g in GROUPS for i in range(3)]
            w.writerow(line)
    print("wrote report.md and runs.csv (%d runs)" % len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "report"])
    ap.add_argument("root")
    ap.add_argument("-j", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.root, a.j)
    else:
        report(a.root)


if __name__ == "__main__":
    main()
