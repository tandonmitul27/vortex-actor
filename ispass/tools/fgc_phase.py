#!/usr/bin/env python3
"""Phase boundaries for the per-phase counters (see sim/simx/fgc_stats.h).

  fgc_phase.py prep <kernel.elf> <dir>          writes <dir>/groups.txt (VORTEX_FGC_PCGROUPS)
                                                and <dir>/events.txt (VORTEX_FGC_EVENTS)
  fgc_phase.py bounds <stats.json[.gz]> <elf>   prints "t1 t2 t3 t4" for VORTEX_FGC_PHASES

Phases of a launch, all from events of the run:
  start-up     until the first message is claimed or published
  messaging    until the first actor of the final round calls done()
  finishing    until the last actor calls done(): actors end their own sends
  drain        until the last handler instruction issues
  termination  until the launch ends
Iterative apps run rounds (run() once per round, then the "update" step);
cores can be in different rounds, so the earlier rounds count as messaging.
Events: kind 1 = an actor's done() for its own work (not the done() the
termination step calls for the next mailbox), kind 2 = a warp leaving a round
(the first instruction of "update"), kind 3 = the store that sets a queue
slot's sequence word full (publish), kind 4 = the store that sets it free
again (release); the simulator counts kinds 3 and 4 per lane instead of
logging them.
"""

import gzip
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgc_map  # noqa: E402

# timeline group of each step; group 0 = everything else
GROUPS = ["other", "main", "claim", "publish", "recv", "handler", "term", "done", "loop"]
OBJDUMP = os.path.expanduser("~/tools_v3/llvm-vortex/bin/llvm-objdump")


def step(frames):
    s = fgc_map.step_of(frames)
    return "handler" if s == "process" else s


def text_insns(elf):
    """[(pc, mnemonic)] of the kernel's text."""
    out = subprocess.run([OBJDUMP, "-d", "--no-show-raw-insn", elf], capture_output=True, text=True).stdout
    return [(int(m.group(1), 16), m.group(2)) for m in re.finditer(r"^\s*([0-9a-f]+):\s+(\S+)", out, re.M)]


def text_pcs(elf):
    return [pc for pc, _ in text_insns(elf)]


# the runtime's stores of a slot's sequence word: full (publish) and free (release)
SEQ_STORE = {3: re.compile(r"&slot->seq\)\s*=\s*lap \+ 1;"), 4: re.compile(r"&slot->seq\)\s*=\s*lap \+ 2;")}


def seq_store_kind(frame, mnemonic, cache={}):
    """3 or 4 when the instruction is a store on a runtime line that sets a
    slot's sequence word, else 0."""
    path, line = frame
    if os.path.basename(path) != "fgc_actor.h" or not mnemonic.startswith(("sw", "sd")):
        return 0
    if path not in cache:
        with open(path) as f:
            cache[path] = f.read().splitlines()
    text = cache[path][line - 1] if 0 < line <= len(cache[path]) else ""
    for kind, pat in SEQ_STORE.items():
        if pat.search(text):
            return kind
    return 0


def prep(elf, d):
    insns = text_insns(elf)
    pcs = [pc for pc, _ in insns]
    frames = fgc_map.symbolize(elf, pcs)
    steps = [step(frames.get(pc, [])) for pc in pcs]
    with open(os.path.join(d, "groups.txt"), "w") as f:
        for pc, s in zip(pcs, steps):
            f.write("%x %d\n" % (pc, GROUPS.index(s) if s in GROUPS else 0))
    with open(os.path.join(d, "events.txt"), "w") as f:
        for i, (pc, s) in enumerate(zip(pcs, steps)):
            if i and steps[i - 1] == s:
                continue  # only the first instruction of each region
            if s == "done":
                # the termination step's done() for the next mailbox is not an actor's own
                callers = [fgc_map.step_of([fr]) for fr in frames.get(pc, [])[1:]]
                if "term" not in callers:
                    f.write("%x 1\n" % pc)
            elif s == "update":
                f.write("%x 2\n" % pc)
        for pc, mnem in insns:
            fr = frames.get(pc, [])
            kind = seq_store_kind(fr[0], mnem) if fr else 0
            if kind:
                f.write("%x %d\n" % (pc, kind))


def bounds(stats, elf):
    s = json.load(gzip.open(stats) if stats.endswith(".gz") else open(stats))
    F = s["pc_fields"]
    first, last = F.index("first"), F.index("last")
    rows = {}
    for c in s["cores"]:
        for pc_hex, r in c["pcs"].items():
            if r[first] >= 0:
                pc = int(pc_hex, 16)
                lo, hi = rows.get(pc, (r[first], r[last]))
                rows[pc] = (min(lo, r[first]), max(hi, r[last]))
    frames = fgc_map.symbolize(elf, sorted(rows))
    t1 = min(lo for pc, (lo, hi) in rows.items() if step(frames.get(pc, [])) in ("claim", "publish"))
    t4 = max(hi for pc, (lo, hi) in rows.items() if step(frames.get(pc, [])) == "handler") + 1
    warps = s["config"]["warps"]
    firsts, lasts = [], []
    for ev in s.get("events", []):
        leaves = sorted(c for k, c in ev if k == 2)
        rounds = len(leaves) // warps
        # this core's final round starts when its warps have left every earlier round
        start = leaves[warps * (rounds - 1) - 1] if rounds > 1 else 0
        dones = sorted(c for k, c in ev if k == 1 and c >= start)
        if dones:
            firsts.append(dones[0])
            lasts.append(dones[-1])
    if firsts:
        t2 = max(t1, min(firsts))
        t3 = min(t4, max(lasts) + 1)
    else:
        sys.stderr.write("no done() events: finishing and drain left empty\n")
        t2 = t3 = t4
    print(t1, t2, t3, t4)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2], sys.argv[3])
    else:
        bounds(sys.argv[2], sys.argv[3])
