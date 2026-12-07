# K1-K4: termination detection costs (MPSC-actor, thread senders unless said), per machine x input size x scheme
import csv, collections, statistics as st
SZ = {"hs": ["m16", "m256", "m4096"], "ig": ["m16", "m256", "m4096"], "ps": ["l4", "l16", "l64"],
      "pl": ["l4", "l16", "l64"], "rp": ["l16", "l256", "l4096"], "ts": ["l4", "l16", "l256"]}
MACH = ["1x4x4", "1x4x16", "4x4x16"]
TERM = ["done markers", "global counters", "per-CTA counters"]
R = "../share/main_sweep/"
runs = {x["run_id"]: x for x in csv.DictReader(open(R + "runs.csv"))}
am = collections.defaultdict(list)
for r, x in runs.items():
    if x["design"][5] in "12":
        am[(x["machine"], r.split("/")[1], x["size"])].append(int(x["messages_published"]))
am = {k: st.median(v) for k, v in am.items()}
term = collections.defaultdict(lambda: collections.Counter())   # (run, phase) -> l2 in requests on term structures
for x in csv.DictReader(open(R + "memory.csv")):
    if x["structure_group"] == "term" and x["level"] == "l2":
        term[(x["run_id"], x["phase"])]["req"] += int(x["in_rd"]) + int(x["in_wr"]) + int(x["in_amo"])
        term[(x["run_id"], x["phase"])]["amo"] += int(x["in_amo"])
best_term_rank = {}
for x in csv.DictReader(open(R + "hot_atomics.csv")):
    if x["level"] == "l2" and x["structure_group"] == "term":
        best_term_rank[x["run_id"]] = min(best_term_rank.get(x["run_id"], 99), int(x["rank"]))


# detection delay: kernel end - end of the last timeline bin that released a message (resolution: one bin,
# ~1% of the run, so large inputs read 0)
FN = {"hs": "histogram", "ig": "index_gather", "ps": "PageRank_push", "pl": "PageRank_pull",
      "rp": "random_permutation", "ts": "topological_sort"}
tl = collections.defaultdict(list)
for m in MACH:
    for a in FN:
        for x in csv.DictReader(open(R + "timeline/%s_%s.csv" % (m, FN[a]))):
            if "/o1s0e" in x["run_id"]:
                tl[x["run_id"]].append(x)


def delay(r):
    b = tl[r]
    last = max(i for i, x in enumerate(b) if int(x["messages_released"]) > 0)
    end = int(b[-1]["cycle_to"])
    return end - int(b[last]["cycle_to"]), (end - int(b[last]["cycle_to"])) / (end - int(b[0]["cycle_from"]))


def rid(m, a, des, si):
    return "%s/%s/%s/%s" % (m, a, des, SZ[a][si])


rows = []
for m in MACH:
    for si, zn in enumerate(("small", "mid", "large")):
        for e in "012":
            des = "o1s0e" + e
            rr = [rid(m, a, des, si) for a in SZ]
            ref = [rid(m, a, "o1s0e1", si) for a in SZ]
            slow = st.mean(int(runs[r]["cycles"]) / int(runs[q]["cycles"]) for r, q in zip(rr, ref))
            tshare = st.mean(int(runs[r]["cycles_termination"]) / int(runs[r]["launch_cycles"]) for r in rr)
            fshare = st.mean(int(runs[r]["cycles_finishing"]) / int(runs[r]["launch_cycles"]) for r in rr)
            tcyc = st.mean(int(runs[r]["cycles_termination"]) for r in rr)
            treq = st.mean(term[(r, "all")]["req"] / am[(m, r.split("/")[1], r.split("/")[3])] for r in rr)
            tmsg = st.mean(term[(r, "messaging")]["req"] / am[(m, r.split("/")[1], r.split("/")[3])] for r in rr)
            rank = [best_term_rank.get(r, 99) for r in rr]
            dl = [delay(r) for r in rr]
            rows.append([m, zn, TERM[int(e)], round(slow, 3), round(tshare, 4), round(fshare, 4), round(tcyc),
                         round(treq, 4), round(tmsg, 4), min(rank), sorted(rank)[len(rank) // 2],
                         round(st.mean(d[0] for d in dl)), round(st.mean(d[1] for d in dl), 4)])
with open("phase2/P2_K_termination.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["machine", "input", "termination", "cycles_vs_global_counters", "termination_phase_share",
                "finishing_phase_share", "termination_phase_cycles", "term_l2_requests_per_msg",
                "term_l2_requests_per_msg_in_messaging", "best_term_line_rank_min", "best_term_line_rank_median",
                "cycles_after_last_message", "share_after_last_message"])
    w.writerows(rows)
for r in rows:
    print("%-7s %-5s %-16s x%.2f  term %.3f fin %.3f  term-cyc %8d  term-req/msg %.4f (msg phase %.4f)  term rank %s/%s  after-last %d (%.3f)" % tuple(r))
