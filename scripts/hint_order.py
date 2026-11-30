#!/usr/bin/env python3
"""Do the KV schedule hints still work when the runtime's call order is not the planned one?

The replay tool sends each region's government call and then its regional call, in county order, and the
hints use those planned positions. The runtime does not call in that order:
  - every government call of a cycle becomes ready at once (after the global forecast barrier), so all
    of them go first and the regional calls follow ("grouped");
  - a scheduler may also reorder the regions: LRCF serves the region with the longest simulation first,
    so roughly by county size, and estimate noise can swap neighbours from one cycle to the next.
A prompt depends only on its own region's history, so a recorded trace can be replayed in any order
within a cycle. This script does that, through scripts/kv_sim.simulate, and compares three hint kinds:
  planned   the runtime's hints before this change: positions of the county-order, interleaved plan
  observed  seq = the call's actual position in its cycle; next = the same position in the next cycle
            (the order is assumed to repeat); what the runtime can compute at dispatch time
  exact     seq as observed; next = the conversation's true position in the next cycle (upper bound)
with LRU and the oracle (Belady) as references. Output: outputs/kv_sim/hint_order.csv.

    python scripts/hint_order.py --jobs 6
"""
import argparse
import gzip
import os
import pickle
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import pandas as pd                                   # noqa: E402

from kv_sim import SCALE, prepare, simulate          # noqa: E402
from runtime.kv.hints import Hint                     # noqa: E402

AGENTS = {"38093": 17690, "26041": 35874, "01031": 48113, "13013": 76182, "19169": 84808, "17037": 93295,
          "42013": 118769, "37133": 167212, "53035": 259284, "34015": 276374}
TRACES = [  # (label, replay folder, KV pool tokens)
    ("30 regions, full", "outputs/replay_scale/full_n30", 96496),
    ("30 regions, chunked", "outputs/replay_scale/chunked_n30", 48000),
    ("100 regions, full", "outputs/replay_scale/full_n100", 192000),
    ("100 regions, chunked (mark 800)", "outputs/replay_c3/kvD_r100_sched_g8_h800_chunked_cacheon", 96496),
]
ARRIVALS = {  # label -> (region order rule, layout)
    "replay order (county, interleaved)": ("county", "interleaved"),
    "runtime FIFO (county, grouped)": ("county", "grouped"),
    "runtime LRCF (by size, grouped)": ("size", "grouped"),
    "LRCF with noise (30% swaps)": ("size_noise", "grouped"),
    "random order each cycle": ("shuffle", "grouped"),
}
HINTS = ["planned", "observed", "exact"]


def orders(regions, rule, cycles, seed=0):
    rng = random.Random(seed)
    size = sorted(regions, key=lambda r: (-AGENTS[r.split("-")[0]], regions.index(r)))
    out = {}
    for k in cycles:
        if rule == "county":
            o = list(regions)
        elif rule == "size":
            o = list(size)
        elif rule == "size_noise":
            o = list(size)
            for i in range(len(o) - 1):
                if rng.random() < 0.3:
                    o[i], o[i + 1] = o[i + 1], o[i]
        elif rule == "shuffle":
            o = list(regions)
            rng.shuffle(o)
        else:
            raise ValueError(rule)
        out[k] = o
    return out


def stream(reqs, rule, layout, hints, seed=0):
    base = [r for r in reqs if not r["prewarm"]]
    cycles = sorted({r["cycle"] for r in base})
    regions = list(dict.fromkeys(r["region"] for r in base if r["cycle"] == cycles[0]))
    n = 2 * len(regions)
    by_key = {(r["cycle"], r["region"], r["role"]): r for r in base}
    ords = orders(regions, rule, cycles, seed)
    calls, idx = {}, {}
    for k in cycles:
        o = ords[k]
        calls[k] = ([(g, role) for g in o for role in ("gov", "regional")] if layout == "interleaved" else
                    [(g, "gov") for g in o] + [(g, "regional") for g in o])
        idx[k] = {c: i for i, c in enumerate(calls[k])}

    def planned(k, g, role):
        return SCALE * (k * n + 2 * regions.index(g) + (role == "regional"))
    out = []
    for k in cycles:
        for g, role in calls[k]:
            r = by_key.get((k, g, role))
            if r is None:
                continue
            has_next = (k + 1, g, role) in by_key
            if hints == "planned":
                seq, nxt = planned(k, g, role), planned(k + 1, g, role) if has_next else -1
            else:
                seq = SCALE * (k * n + idx[k][(g, role)])
                j = idx[k][(g, role)] if hints == "observed" else idx.get(k + 1, {}).get((g, role))
                nxt = SCALE * ((k + 1) * n + j) if has_next and j is not None else -1
            for _ in range(r.get("attempts", 1) or 1):
                out.append((r, Hint(f"{g}/{role}", seq, nxt, r["keep"])))
    return out


def run(job):
    label, path, pool, arrival, conc = job
    rule, layout = ARRIVALS[arrival]
    reqs = pickle.load(gzip.open(os.path.join(REPO, path, "tokens.pkl.gz"), "rb"))
    rows = []
    grace = 2 * conc if conc > 1 else 0
    hs = None
    for pol, hint in [("lru", "planned"), ("oracle", "planned")] + [("sched", h) for h in HINTS]:
        st = stream(reqs, rule, layout, hint)
        hs = hs or prepare(st)                       # the same requests in the same order for every hint kind
        res = simulate(st, pol, pool, hashes=hs, concurrency=conc, grace=grace if pol == "sched" else 0)
        rows.append({"trace": label, "pool_tokens": pool, "arrival": arrival, "concurrency": conc, "grace": grace,
                     "policy": pol if pol != "sched" else f"ours, {hint} hints",
                     "computed_tokens": res["computed_tokens"], "prompt_tokens": res["prompt_tokens"],
                     "block_hit_rate": res["block_hit_rate"]})
    print(f"[hint_order] {label} | {arrival} | {conc} in flight: "
          + ", ".join(f"{r['policy']} {r['computed_tokens'] / 1e3:,.0f}k" for r in rows), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--concurrency", default="1,4")
    ap.add_argument("--traces", default="", help="trace labels separated by ';' (default: all)")
    ap.add_argument("--out", default=os.path.join(REPO, "outputs", "kv_sim", "hint_order.csv"))
    a = ap.parse_args()
    traces = [t for t in TRACES if not a.traces or t[0] in a.traces.split(";")]
    jobs = [(lab, p, pool, arr, int(c)) for lab, p, pool in traces for arr in ARRIVALS
            for c in a.concurrency.split(",")]
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as p:
            rows = [r for rs in p.imap_unordered(run, jobs) for r in rs]
    else:
        rows = [r for j in jobs for r in run(j)]
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
