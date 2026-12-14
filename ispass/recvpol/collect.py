#!/usr/bin/env python3
"""Tables of the receive-policy study from $R/runs.txt (default ~/ispass_results/recvpol).

Writes, next to runs.txt:
  runs.csv     one row per run: machine, app, design, policy, size, q, status, cycles, wall_s
  compare.csv  one row per (machine, app, design, size, q): the cycles of each receive policy and
               their ratios to interleave, the default (below 1: faster); block_warp is empty where
               it was not run (MPSC-warp and MPSC-CTA build the same kernel as block)
and prints compare.csv as a table. The policies (FGC_RECV_POLICY, see README.md):
  0 interleave  every pass receives up to R messages (the sweep's runtime)
  1 drain       every pass receives until the mailbox is empty
  2 block       a pass receives only when the actor cannot send or has nothing left to send
  3 block_warp  as block, but the whole warp receives when any of its lanes would
"""
import csv
import os
import re
import sys

R = os.environ.get("R", os.path.expanduser("~/ispass_results/recvpol"))
MACHINE = {"build_b1c64": "1x4x4", "build_b1c16t64": "1x4x16", "build_b4c64": "4x4x16"}
POLICY = {0: "interleave", 1: "drain", 2: "block", 3: "block_warp"}
LINE = re.compile(r"^(\S+) (\S+) (\S+) (\d) (\S+) (\S+) cycles=(\S+) wall=(\d+)s \[(.*)\]$")


def main():
    rows = []
    with open(os.path.join(R, "runs.txt")) as f:
        for line in f:
            m = LINE.match(line.strip())
            if not m:
                print("skipped:", line.strip(), file=sys.stderr)
                continue
            tree, app, design, pol, label, status, cyc, wall, _ = m.groups()
            size, q = label.rsplit("_q", 1)
            rows.append({"machine": MACHINE.get(tree, tree), "app": app, "design": design,
                         "policy": int(pol), "policy_name": POLICY[int(pol)], "size": size, "q": int(q), "status": status,
                         "cycles": int(cyc) if cyc.isdigit() else None, "wall_s": int(wall)})
    with open(os.path.join(R, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    cells = {}
    for r in rows:
        key = (r["machine"], r["app"], r["design"], r["size"], r["q"])
        cells.setdefault(key, {})[r["policy"]] = r["cycles"] if r["status"] == "PASS" else None

    def ratio(a, b):
        return f"{a / b:.3f}" if a and b else ""

    out = []
    for key in sorted(cells):
        c = cells[key]
        inter, drain, block, bwarp = c.get(0), c.get(1), c.get(2), c.get(3)
        out.append(list(key) + [inter or "", drain or "", block or "", bwarp or "",
                                ratio(drain, inter), ratio(block, inter), ratio(block, drain),
                                ratio(bwarp, inter), ratio(bwarp, drain), ratio(bwarp, block)])
    head = ["machine", "app", "design", "size", "q",
            "cycles_interleave", "cycles_drain", "cycles_block", "cycles_block_warp",
            "drain/interleave", "block/interleave", "block/drain",
            "block_warp/interleave", "block_warp/drain", "block_warp/block"]
    with open(os.path.join(R, "compare.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(out)
    head = head[:5] + ["interleave", "drain", "block", "block_warp", "dr/int", "bl/int", "bl/dr", "bw/int", "bw/dr", "bw/bl"]
    fmt = "{:<7} {:<7} {:<7} {:<6} {:>4} {:>10} {:>10} {:>10} {:>10} {:>6} {:>6} {:>6} {:>6} {:>6} {:>6}"
    print(fmt.format(*head))
    for o in out:
        print(fmt.format(*map(str, o)))
    bad = [r for r in rows if r["status"] != "PASS"]
    print(f"\n{len(rows)} runs, {len(bad)} not PASS" + ("".join(
        f"\n  {r['machine']} {r['app']} {r['design']} p{r['policy']} {r['size']}_q{r['q']}: {r['status']}" for r in bad)))


if __name__ == "__main__":
    main()
