#!/usr/bin/env python3
"""Trace-driven KV-cache simulator (CONTEXT_KV_PLAN.md M5, E5, E8, E11).

Replays the exact request stream of a replay (requests.jsonl.gz from scripts/llm_replay.py: messages,
replies, schedule hints) through a model of vLLM 0.8.5's prefix cache (runtime/kv/blockcache.py) under
different eviction policies, KV pool sizes, call orders and idle-time warm-up. Prompts are tokenized
with the model's own tokenizer and chat template, so block hashes behave as in vLLM.

Policies
  lru        vLLM / SGLang default (validated against the server's own counters: --validate)
  sched      ours: exact next call from the schedule + reusable-prefix classification (vLLM plugin)
  conv       KVFlow-like: exact next call per conversation, whole request kept (vLLM plugin)
  learned    CacheScout-like: learned period per conversation              (approximation)
  pin        Continuum-like: TTL pinning within 60 % of the pool           (approximation)
  mortis     Mortis-like bands, learned P and time-to-use, 60 % retention  (approximation)
  oracle     Belady with the real future: upper bound for eviction
  <p>+host   any of the above with a host-memory tier of --host-tokens (SGLang HiCache-like): blocks
             evicted from the GPU are kept in host memory and loaded instead of recomputed
Transforms
  --order serpentine   reverse the region order on odd cycles (prompts do not depend on the order)
  --prewarm all|budget insert warm-up calls after each cycle for the next cycle's prefixes
  --concurrency N      N calls in flight per server, in the order the replay's workers send them (blocks of
                       calls in flight are held); 'replay' = the trace's own (the default with --validate)
  --grace G|auto       sched/conv: a planned call may arrive G calls late (the plugin's KV_GRACE); auto = 2N

Examples
  python scripts/kv_sim.py outputs/replay/X_full_cacheon --policies lru,sched,oracle --pools 32000,96496
  python scripts/kv_sim.py outputs/replay/X_* --validate          # LRU vs the server's measured hit rate
Output: CSV rows (one per trace x policy x pool x order x prewarm) to --out, and a printed table.
"""
import argparse
import glob
import gzip
import json
import os
import pickle
import sys
import time
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import pandas as pd                                                       # noqa: E402

from runtime.kv.blockcache import BlockCache, PoolFull                   # noqa: E402
from runtime.kv.hints import IM_START, Hint                               # noqa: E402
from runtime.kv.queues import LRUQueue, ScheduleQueue                    # noqa: E402
from runtime.kv.simqueues import (LearnedQueue, MortisQueue, OracleQueue, PinQueue,   # noqa: E402
                                  future_index)
from runtime.server_metrics import load, per_interval                    # noqa: E402

IM_END = 151645
BS = 16
SCALE = 4                       # runtime.kv.hints.Planner.SCALE


# ------------------------------------------------------------------------------------------------------
def tokenize_trace(replay_dir, model):
    """requests.jsonl.gz -> list of dicts with token ids (cached next to the trace as tokens.pkl.gz)."""
    cache = os.path.join(replay_dir, "tokens.pkl.gz")
    src = os.path.join(replay_dir, "requests.jsonl.gz")
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(src):
        return pickle.load(gzip.open(cache, "rb"))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    out = []
    for line in gzip.open(src, "rt"):
        r = json.loads(line)
        if r["prewarm"]:
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            outp = [0]
        else:
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
            outp = tok.encode(r["reply"] or "", add_special_tokens=False) + [IM_END]
        ids = tok.encode(text, add_special_tokens=False)
        out.append({"cycle": r["cycle"], "region": r["region"], "role": r["role"], "prewarm": r["prewarm"],
                    "server": r["server"], "keep": r["keep"], "attempts": r.get("attempts", 1),
                    "prompt_tokens_server": r.get("prompt_tokens"), "prompt": ids, "output": outp,
                    "i": r.get("i"), "conv": r.get("conv"), "seq": r.get("seq"), "next": r.get("next")})
    pickle.dump(out, gzip.open(cache, "wb"))
    return out


def schedule(reqs, order="fifo", prewarm="off", budget_tokens=None, workers=1):
    """Arrange the (non-prewarm) requests of a trace in burst order, attach planned positions, and insert
    idle-time warm-up calls. Returns a list of (req, Hint) in arrival order.
    workers > 1: the arrival order of scripts/llm_replay.py with that many calls in flight. Each worker takes
    the next region and makes its government call, then its regional call, so a cycle arrives in groups:
    the government calls of `workers` regions, then their regional calls. The hints keep the planned
    positions (as the replay sends them), so positions arrive out of order."""
    base = [r for r in reqs if not r["prewarm"]]
    cycles = sorted({r["cycle"] for r in base})
    regions = []
    for r in base:
        if r["cycle"] == cycles[0] and r["region"] not in regions:
            regions.append(r["region"])
    n = 2 * len(regions)

    def reg_order(k):
        return list(reversed(regions)) if (order == "serpentine" and k % 2 == 1) else list(regions)

    def pos(k, region, role):
        return SCALE * (k * n + 2 * reg_order(k).index(region) + (role == "regional"))
    by_key = {(r["cycle"], r["region"], r["role"]): r for r in base}
    out = []
    for k in cycles:
        ro = reg_order(k)
        for g in range(0, len(ro), max(1, workers)):
            group = ro[g:g + max(1, workers)]
            calls = [(region, role) for region in group for role in ("gov", "regional")] if workers <= 1 else \
                [(region, role) for role in ("gov", "regional") for region in group]
            for region, role in calls:
                r = by_key.get((k, region, role))
                if r is None:
                    continue
                nxt = pos(k + 1, region, role) if (k + 1, region, role) in by_key else -1
                for _ in range(r.get("attempts", 1) or 1):
                    out.append((r, Hint(f"{region}/{role}", pos(k, region, role), nxt, r["keep"])))
        if prewarm != "off" and k + 1 in cycles:
            used = 0
            for region in reg_order(k + 1):
                for role in ("gov", "regional"):
                    nr = by_key.get((k + 1, region, role))
                    if nr is None:
                        continue
                    starts = [i for i, t in enumerate(nr["prompt"]) if t == IM_START]
                    if len(starts) < 3:          # system + this week's user + generation prompt: no history
                        continue
                    prefix = nr["prompt"][:starts[-2]]
                    if prewarm == "budget" and budget_tokens and used + len(prefix) > budget_tokens:
                        continue
                    used += len(prefix)
                    pr = {"cycle": k, "region": region, "role": role, "prewarm": True, "prompt": prefix,
                          "output": [0], "keep": -1}
                    out.append((pr, Hint(f"{region}/{role}", SCALE * ((k + 1) * n) - 1, pos(k + 1, region, role), -1)))
    return out


def recorded_stream(reqs):
    """The requests in the order the replay recorded them, with the hints it sent (runs made with
    --call-layout grouped, --burst-order size or --hint-order observed, which schedule() does not rebuild).
    The record order is the completion order, which is the arrival order with one call in flight."""
    if any(r.get("seq") is None or r.get("i") is None for r in reqs):
        raise ValueError("trace has no recorded order and hints: tokenize it again with this version")
    out = []
    for r in sorted(reqs, key=lambda r: r["i"]):
        for _ in range(1 if r["prewarm"] else (r.get("attempts", 1) or 1)):
            out.append((r, Hint(r["conv"], r["seq"], r["next"], r["keep"])))
    return out


def make_queue_factory(policy, pool_blocks, future=None, grace=0):
    if policy == "lru":
        return LRUQueue
    if policy in ("sched", "conv"):
        return lambda b: ScheduleQueue(b, mode=policy, grace=grace * SCALE)
    if policy == "learned":
        return LearnedQueue
    if policy == "pin":
        return lambda b: PinQueue(b, pool_blocks=pool_blocks)
    if policy == "mortis":
        return lambda b: MortisQueue(b, pool_blocks=pool_blocks)
    if policy == "oracle":
        return lambda b: OracleQueue(b, future=future)
    raise ValueError(policy)


def prepare(stream):
    """Block hashes of every request in a stream, computed once and shared by all policies and pools."""
    bc0 = BlockCache(1, LRUQueue)
    out = []
    for r, _ in stream:
        n_comp = len(r["prompt"]) + max(0, len(r["output"]) - 1)
        full = n_comp // BS
        out.append((bc0.lookup_hashes(r["prompt"]), bc0.hashes((r["prompt"] + r["output"])[:full * BS])))
    return out


def server_of(r, servers, affinity, regions):
    if servers == 1:
        return 0
    i = regions.index(r["region"])
    if affinity == "recorded" and r.get("server") is not None:
        return int(r["server"]) % servers                                  # where the replay sent it
    if affinity in ("sticky", "recorded"):
        return i % servers
    return zlib.crc32(f"{r['cycle']}|{r['region']}".encode()) % servers   # any free server: spread at random


def simulate(stream, policy, pool_tokens, host_tokens=0, hashes=None, servers=1, affinity="sticky", concurrency=1,
             grace=0):
    """concurrency: calls in flight per server, as scripts/llm_replay.py runs them. Each of `concurrency`
    workers takes the next region and makes its government call, then its regional call; a call's blocks
    stay held (not evictable) until it finishes. In-flight calls finish oldest first; the regional call of
    a region waits for that region's government call; every cycle ends with all calls finished (barrier);
    prewarm calls run one at a time. concurrency=1 is the one-call-at-a-time model.
    grace: calls a planned call may arrive late for sched/conv (the plugin's KV_GRACE)."""
    base, _, host = policy.partition("+")
    pool_blocks = pool_tokens // BS
    hashes = hashes or prepare(stream)
    regions = list(dict.fromkeys(r["region"] for r, _ in stream))
    route = [server_of(r, servers, affinity, regions) for r, _ in stream]
    caches = []
    for s_i in range(servers):
        future = None
        if base == "oracle":
            future = future_index([lk if route[i] == s_i else [] for i, (lk, _) in enumerate(hashes)])
        caches.append(BlockCache(pool_blocks + 1, make_queue_factory(base, pool_blocks, future, grace),
                                 host_blocks=(host_tokens // BS) if host else 0))
    inflight = [dict() for _ in range(servers)]        # per server: region -> held blocks, oldest first

    def drain():
        for s_i, fl in enumerate(inflight):
            for blocks in fl.values():
                caches[s_i].finish(blocks)
            fl.clear()
    rows, phase = [], None
    for i, ((r, h), (lk, fh)) in enumerate(zip(stream, hashes)):
        s = route[i]
        if (r["cycle"], r["prewarm"]) != phase:
            drain()
            phase = (r["cycle"], r["prewarm"])
        fl = inflight[s]
        if r["region"] in fl:                                   # same worker: the previous call has finished
            caches[s].finish(fl.pop(r["region"]))
        elif len(fl) >= (1 if r["prewarm"] else concurrency):
            caches[s].finish(fl.pop(next(iter(fl))))
        while True:
            try:
                res, blocks = caches[s].start(r["prompt"], r["output"], h, i, lookup=lk, full_hashes=fh)
                break
            except PoolFull:
                if not fl:                                      # nothing to wait for: the pool is too small
                    raise
                caches[s].finish(fl.pop(next(iter(fl))))        # wait for the oldest call in flight
        fl[r["region"]] = blocks
        rows.append({"cycle": r["cycle"], "prewarm": r["prewarm"], **res})
    drain()
    df = pd.DataFrame(rows)
    burst, warm = df[~df.prewarm], df[df.prewarm]
    per_cycle = burst.groupby("cycle")[["prompt_tokens", "computed_tokens", "queries", "hits"]].sum()
    return {"prompt_tokens": int(burst.prompt_tokens.sum()), "computed_tokens": int(burst.computed_tokens.sum()),
            "gpu_hit_tokens": int(burst.gpu_hit_tokens.sum()), "host_hit_tokens": int(burst.host_hit_tokens.sum()),
            "output_tokens": int(burst.output_tokens.sum()), "calls": int(len(burst)),
            "block_hit_rate": float(burst.hits.sum() / max(1, burst.queries.sum())),
            "token_hit_rate": float(1 - burst.computed_tokens.sum() / max(1, burst.prompt_tokens.sum())),
            "prewarm_calls": int(len(warm)), "prewarm_computed_tokens": int(warm.computed_tokens.sum()),
            "evictions": sum(c.evictions for c in caches),
            "per_cycle_computed": per_cycle["computed_tokens"].tolist(),
            "per_cycle_block_hit": (per_cycle["hits"] / per_cycle["queries"].clip(lower=1)).round(4).tolist()}


def measured(replay_dir):
    """The server's own per-cycle block hit rate and pool size for a replay (llm_metrics.jsonl, log)."""
    snaps = load(os.path.join(replay_dir, "llm_metrics.jsonl"))
    iv = [x for x in per_interval(snaps) if str(x["at"]).startswith("cycle")]
    s = json.load(open(os.path.join(replay_dir, "summary.json")))
    return {"pool": s["args"].get("kv_pool_tokens"), "per_cycle": [x["hit_rate"] for x in iv],
            "srv_hit_rate": s.get("srv_hit_rate"), "kv_policy": s.get("kv_policy", "stock"),
            "order": s["args"].get("burst_order", "fifo"), "prewarm": s.get("prewarm", "off"),
            "concurrency": int(s["args"].get("concurrency") or 1), "servers": int(s.get("servers") or 1),
            "grace": int(s.get("kv_grace") or 0),
            "recorded_order": (s["args"].get("call_layout", "interleaved") != "interleaved"
                               or s["args"].get("hint_order", "planned") != "planned"
                               or s["args"].get("burst_order", "fifo") not in ("fifo", "serpentine"))}


_TRACES = {}


def _job(args):
    """One (trace, order, prewarm) stream x a list of (policy, pool, servers, affinity) settings."""
    d, order, prewarm, budget, settings, host_tokens, concurrency, grace = args
    reqs = _TRACES.get(d) or pickle.load(gzip.open(os.path.join(d, "tokens.pkl.gz"), "rb"))
    out = []
    streams = {}
    for policy, pool, servers, affinity in settings:
        key = (pool, servers) if prewarm == "budget" else None
        if key not in streams:
            st = schedule(reqs, order, prewarm, budget_tokens=budget * pool / servers, workers=concurrency)
            streams[key] = (st, prepare(st))
        st, hs = streams[key]
        res = simulate(st, policy, pool, host_tokens, hs, servers, affinity, concurrency, grace)
        out.append({"replay": os.path.basename(d.rstrip("/")), "policy": policy, "pool_tokens": pool,
                    "servers": servers, "affinity": affinity, "order": order, "prewarm": prewarm,
                    "concurrency": concurrency, "grace": grace, **res})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replays", nargs="+")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--policies", default="lru,sched,conv,learned,pin,mortis,oracle")
    ap.add_argument("--pools", default="", help="KV pool sizes in tokens, per server (default: the replay's own)")
    ap.add_argument("--host-tokens", type=int, default=1_000_000)
    ap.add_argument("--orders", default="fifo")
    ap.add_argument("--prewarms", default="off")
    ap.add_argument("--prewarm-budget", type=float, default=0.6)
    ap.add_argument("--servers", default="1", help="e.g. 1,2 (each with --pools tokens)")
    ap.add_argument("--affinities", default="sticky", help="sticky,off (with more than one server)")
    ap.add_argument("--concurrency", default=None,
                    help="calls in flight per server, as the replay's --concurrency; 'replay' = each trace's own "
                    "(default: 1, and the trace's own with --validate)")
    ap.add_argument("--grace", default="0", help="calls a planned call may arrive late (sched/conv; the plugin's "
                    "KV_GRACE); 'auto' = 2 x concurrency")
    ap.add_argument("--validate", action="store_true", help="simulate the replay as it ran and compare with the server")
    ap.add_argument("--tokens-only", action="store_true", help="only tokenize (writes tokens.pkl.gz)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=None, help="CSV file to append rows to")
    a = ap.parse_args()

    dirs = sorted({p.rstrip("/") for pat in a.replays for p in glob.glob(pat)
                   if os.path.exists(os.path.join(p, "summary.json"))})           # finished replays only
    if a.tokens_only:
        for d in dirs:
            if os.path.exists(os.path.join(d, "requests.jsonl.gz")):
                t0 = time.time()
                tokenize_trace(d, a.model)
                print(f"[kv_sim] tokenized {d} in {time.time() - t0:.0f}s", flush=True)
        return
    rows, jobs = [], []
    for d in dirs:
        has_tokens = os.path.exists(os.path.join(d, "tokens.pkl.gz"))
        if not has_tokens and not os.path.exists(os.path.join(d, "requests.jsonl.gz")):
            print(f"[kv_sim] skip {d}: no trace")
            continue
        if has_tokens:
            reqs = pickle.load(gzip.open(os.path.join(d, "tokens.pkl.gz"), "rb"))
        else:
            try:
                reqs = tokenize_trace(d, a.model)
            except ImportError:
                print(f"[kv_sim] skip {d}: not tokenized and transformers is not installed here (--tokens-only "
                      f"on a machine with the tokenizer)")
                continue
        srv_pt = [r["prompt_tokens_server"] for r in reqs if not r["prewarm"] and r["prompt_tokens_server"]]
        sim_pt = [len(r["prompt"]) * (r.get("attempts") or 1) for r in reqs
                  if not r["prewarm"] and r["prompt_tokens_server"]]
        tok_match = sum(x == y for x, y in zip(srv_pt, sim_pt)) / max(1, len(srv_pt))
        if tok_match < 0.99:
            print(f"[kv_sim] skip {d}: its trace does not reproduce the prompts sent ({tok_match:.1%} of calls match)")
            continue
        meas = measured(d)
        if a.validate:
            pol = "lru" if meas["kv_policy"] in ("stock", "lru") else meas["kv_policy"]
            conc = meas["concurrency"] if a.concurrency in (None, "replay") else int(a.concurrency)
            if meas["recorded_order"]:
                if conc > 1:
                    print(f"[kv_sim] skip {d}: recorded order with {conc} calls in flight is not the arrival order")
                    continue
                stream = recorded_stream(reqs)
            else:
                stream = schedule(reqs, meas["order"], meas["prewarm"], budget_tokens=a.prewarm_budget * meas["pool"],
                                  workers=conc)
            res = simulate(stream, pol, meas["pool"], servers=meas["servers"], affinity="recorded",
                           concurrency=conc, grace=meas["grace"])
            m = [x for x in meas["per_cycle"] if x is not None]
            sim = res["per_cycle_block_hit"][:len(m)]
            row = {"replay": os.path.basename(d), "policy": pol, "pool_tokens": meas["pool"], "order": meas["order"],
                   "prewarm": meas["prewarm"], "servers": meas["servers"], "concurrency": conc,
                   "grace": meas["grace"],
                   "token_match": tok_match, **res,
                   "measured_srv_hit": meas["srv_hit_rate"] if meas["srv_hit_rate"] is not None else
                   (sum(m) / len(m) if m else None),
                   "max_cycle_abs_err": max((abs(x - y) for x, y in zip(m, sim)), default=None)}
            rows.append(row)
            print(f"[kv_sim] validate {row['replay']} ({pol}, pool {meas['pool']}): simulated block hit "
                  f"{res['block_hit_rate']:.2%}, measured {row['measured_srv_hit'] or 0:.2%}, "
                  f"max cycle error {row['max_cycle_abs_err']}", flush=True)
            continue
        pools = [int(p) for p in a.pools.split(",")] if a.pools else [meas["pool"]]
        settings = [(p, pool, int(sv), af) for p in a.policies.split(",") for pool in pools
                    for sv in a.servers.split(",") for af in (a.affinities.split(",") if int(sv) > 1 else ["-"])]
        for o in a.orders.split(","):
            for w in a.prewarms.split(","):
                conc = meas["concurrency"] if a.concurrency == "replay" else int(a.concurrency or 1)
                for chunk in [settings[i::max(1, a.jobs)] for i in range(max(1, a.jobs))]:
                    if chunk:
                        grace = 2 * conc if a.grace == "auto" else int(a.grace)
                        jobs.append((d, o, w, a.prewarm_budget, chunk, a.host_tokens, conc, grace))
    if jobs:
        if a.jobs > 1:
            from multiprocessing import Pool
            with Pool(a.jobs) as pool:
                for res in pool.imap_unordered(_job, jobs):
                    rows.extend(res)
                    for r in res:
                        print(f"[kv_sim] {r['replay']} {r['policy']} pool={r['pool_tokens']} x{r['servers']} "
                              f"{r['affinity']} {r['order']} prewarm={r['prewarm']}: computed {r['computed_tokens']:,} "
                              f"of {r['prompt_tokens']:,} (block hit {r['block_hit_rate']:.1%})", flush=True)
        else:
            for j in jobs:
                for r in _job(j):
                    rows.append(r)
                    print(f"[kv_sim] {r['replay']} {r['policy']} pool={r['pool_tokens']} {r['order']} "
                          f"prewarm={r['prewarm']}: computed {r['computed_tokens']:,} of {r['prompt_tokens']:,} "
                          f"(block hit {r['block_hit_rate']:.1%})", flush=True)
    if a.out and rows:
        df = pd.DataFrame(rows)
        df.to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)


if __name__ == "__main__":
    main()
