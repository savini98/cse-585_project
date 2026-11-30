#!/usr/bin/env python3
"""Replay the LLM workload of a finished runtime run, without the ABM (CONTEXT_KV_PLAN.md §7.1, M3).

Each cycle, every region makes the government call and then the regional call, with the same prompts
the runtime builds, under any context policy. Forecasts, case counts and states come from the run, so
the workload is identical across replays; only the LLM side changes. Needs one LLM server (or none,
with --backend fake), not the GPU forecasting or the CPU simulation.

Inputs come from the run's llm_inputs.jsonl (runs made with this branch: exact). For older runs such as
baselines/fifo_strict_10cty_w30 they are rebuilt from decisions_/stages_/epi_ files (approximate:
cycle 0's "cases last 7 days" is not in the outputs and is taken from the first simulated week).

Scaling: --regions N clones the run's counties (ids <fips>-<copy>, numbers scaled by 3 % per copy, so
clones do not share prompts); --cycles M repeats the run's cycles with advancing dates.

Inputs to the agents (CONTEXT_KV_PLAN.md §7.5):
  --directive recorded   regional calls get the run's directive (default: same input for every policy)
  --directive own        regional calls get this replay's government directive
  --history own          histories hold this replay's replies (default)
  --history reference    histories hold the replies of --reference (teacher forcing for E4)

KV-cache management (CONTEXT_KV_PLAN.md §5.4-5.6, runtime/kv/):
  --kv-hints             send each request's schedule hint (conversation, planned position, next call,
                         reusable prefix) as its request_id; a server with the KV plugin evicts by it
  --prewarm all|budget   after each cycle's burst (the idle time of the real runtime), re-send the prefix
                         that each conversation's next call starts with, in next-call order, so it is
                         cached when the burst starts; "budget" stops at --prewarm-budget x KV pool
Every request is written to requests.jsonl.gz (messages, reply, hint) for the simulator (scripts/kv_sim.py).
--backend recorded --recorded DIR reproduces an earlier replay's request stream from its replies, without
a GPU (to get traces of replays made before requests.jsonl.gz existed).

Examples:
  python scripts/llm_replay.py baselines/fifo_strict_10cty_w30 --backend fake --context full --tag fake_full
  python scripts/llm_replay.py <run> --ports 8000 --context chunked --regions 100 --cycles 22 --tag c100
Output: outputs/replay/<tag>/ calls.csv, cycles.csv, decisions.csv, replies.jsonl, summary.json,
        requests.jsonl.gz, context_<region>.json, context_events.jsonl, llm_metrics.jsonl
"""
import argparse
import copy
import datetime as dt
import gzip
import json
import os
import sys
import threading
import time
from collections import defaultdict, deque

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import pandas as pd                                                                 # noqa: E402

from runtime.context import POLICIES, ContextManager                               # noqa: E402
from runtime.context.budget import MODELS, pool_tokens_estimate, resolve_marks     # noqa: E402
from runtime.context.builder import LAYOUTS                                        # noqa: E402
from runtime.gov_agent import (GovernmentAgent, directive_user_prompt, gov_system_prompt,  # noqa: E402
                               rule_choice)
from runtime.kv.hints import Hint, Planner                                         # noqa: E402
from runtime.llm_client import LLMClient, reset_prefix_cache, scrape_metrics       # noqa: E402
from runtime.llm_fake import FakeLLM                                               # noqa: E402
from runtime.names import NAMES                                                    # noqa: E402
from runtime.regional_agent import REG_SYSTEM, RegionalAgent, regional_user_prompt  # noqa: E402
from runtime.server_metrics import burst_hit_rate, per_interval                    # noqa: E402

DAY0 = dt.date(2020, 10, 12)
GOV_REPLY_TOKENS, REG_REPLY_TOKENS = 160, 40
ROLES = ("gov", "regional")


# ------------------------------------------------------------------------------------------------------
class Source:
    """The LLM inputs of every (cycle, county) of a finished run."""

    def __init__(self, run_dir):
        s = json.load(open(os.path.join(run_dir, "summary.json")))
        cfg = s["config"]
        self.first_day, self.period = cfg["first_day"], cfg["period"]
        self.horizon, self.tol = cfg["forecast_days"], cfg["gov_tol"]
        self.counties = list(s["counties"])
        self.n_cycles = s["cycles"]
        self.run_dir = run_dir
        self._trace_start = None
        self.gov, self.reg = {}, {}
        path = os.path.join(run_dir, "llm_inputs.jsonl")
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                inp = r["inputs"]
                if r["kind"] == "GOV_DIRECTIVE":
                    inp["cf"] = {int(k): v for k, v in inp["cf"].items()}
                    self.gov[(r["cycle"], r["county"])] = inp
                else:
                    self.reg[(r["cycle"], r["county"])] = inp
            self.exact = True
        else:
            self._rebuild(run_dir)
            self.exact = False

    def trace_start(self):
        """{(cycle, county): start time of the run's GOV_DIRECTIVE call} from trace.csv (--burst-order trace)."""
        if self._trace_start is None:
            path = os.path.join(self.run_dir, "trace.csv")
            if not os.path.exists(path):
                raise SystemExit(f"--burst-order trace needs {path}")
            t = pd.read_csv(path, dtype={"county": str})
            t = t[t.kind == "GOV_DIRECTIVE"]
            self._trace_start = {(int(c), f): float(st) for c, f, st in zip(t.cycle, t.county, t.start)}
        return self._trace_start

    def _rebuild(self, run_dir):
        for f in self.counties:
            dec = json.load(open(os.path.join(run_dir, f"decisions_{f}.json")))
            st = pd.read_csv(os.path.join(run_dir, f"stages_{f}.csv"))
            epi = pd.read_csv(os.path.join(run_dir, f"epi_{f}.csv"))
            cases = dict(zip(epi["day"].astype(int), epi["cases"].astype(float)))
            for d in dec:
                k, t = d["cycle"], d["t"]
                row = st[st["t"] == t].iloc[0]
                sc = {c: float(row[c]) for c in st.columns if c != "t"}
                window = [cases.get(x) for x in range(t - 7, t)]
                if any(v is None for v in window):          # cycle 0: days before first_day are not saved
                    window = [cases.get(x, 0.0) for x in range(t, t + 7)]
                self.gov[(k, f)] = {"fips": f, "name": NAMES.get(f, f), "n_agents": int(round(sum(sc.values()))),
                                    "cf": {int(c): {"total_mean": v} for c, v in d["cf_totals"].items()},
                                    "horizon": self.horizon, "rank": None, "n_regions": None,
                                    "date": str(DAY0 + dt.timedelta(days=t))}
                prev = (self._factual(f, t) if k == 0 else
                        {"school_closed": dec[k - 1]["school_closed"], "work_closed": dec[k - 1]["work_closed"]})
                self.reg[(k, f)] = {"fips": f, "directive": d["directive"], "stage_counts": sc,
                                    "last_week_cases": float(sum(window)), "previous": prev}

    @staticmethod
    def _factual(fips, t):
        df = pd.read_csv(os.path.join(REPO, f"populations/pop{fips}/intervention.csv"))
        r = df[df["t"] == t - 1].iloc[0]
        return {"school_closed": bool(r["school_intervention"]), "work_closed": bool(r["occ_intervention"])}


class Workload:
    """N regions x M cycles built from a Source (clones and repeated cycles when N, M exceed it)."""

    def __init__(self, src, n_regions, n_cycles):
        self.src = src
        n = len(src.counties)
        self.regions = []                                   # (region id, source fips, copy)
        for i in range(n_regions):
            f, c = src.counties[i % n], i // n
            self.regions.append((f if c == 0 else f"{f}-{c}", f, c))
        self.n_cycles = n_cycles
        self.synthetic_cycles = n_cycles > src.n_cycles

    def day(self, k):
        return self.src.first_day + k * self.src.period

    def _scale(self, k, c):
        """Numbers are scaled 3 % per clone and 5 % per repeat of the source cycles, so that neither clones
        nor repeated cycles produce word-for-word identical prompts (which would hit the cache unrealistically)."""
        return (1.0 + 0.03 * c) * (1.0 + 0.05 * (k // self.src.n_cycles))

    def gov_inputs(self, k):
        """All regions' government inputs for cycle k, with ranks recomputed over the N regions."""
        out = []
        for rid, f, c in self.regions:
            g = copy.deepcopy(self.src.gov[(k % self.src.n_cycles, f)])
            scale = self._scale(k, c)
            g.update(fips=rid, name=g["name"] + (f" #{c}" if c else ""),
                     cf={cf: {"total_mean": v["total_mean"] * scale} for cf, v in g["cf"].items()},
                     date=str(DAY0 + dt.timedelta(days=self.day(k))))
            out.append(g)
        per = [g["cf"][1]["total_mean"] / g["n_agents"] for g in out]
        ranked = sorted(range(len(out)), key=lambda i: -per[i])
        for pos, i in enumerate(ranked):
            out[i]["rank"], out[i]["n_regions"] = pos + 1, len(out)
        return out

    def reg_inputs(self, k, i):
        rid, f, c = self.regions[i]
        r = copy.deepcopy(self.src.reg[(k % self.src.n_cycles, f)])
        r["fips"] = rid
        r["last_week_cases"] *= self._scale(k, c)
        rep = k // self.src.n_cycles
        if rep:                                   # the agent counts are printed as integers: shift them too
            r["stage_counts"] = {s: v * (1.0 + 0.01 * rep) for s, v in r["stage_counts"].items()}
        return r


def bulletin_text(g_inputs, date):
    """One line per region, identical for every region in the cycle (the optional state bulletin)."""
    rows = [f"{g['name']}: {1e5 * g['cf'][1]['total_mean'] / g['n_agents']:.0f}" for g in g_inputs]
    return (f"State bulletin, week of {date} - forecast cases per 100k if all open, by county: "
            + "; ".join(rows) + ".")


class RecordedLLM:
    """Returns the replies (and prompt token counts) of an earlier replay instead of calling a model, so a
    replay with the same arguments rebuilds that run's exact request stream. With `tokenizer` (a model name;
    needs transformers) prompt tokens are counted exactly instead, for replays whose prompts differ from the
    recorded ones (other context settings fed with the recorded replies)."""

    def __init__(self, ref_dir, tokenizer=None):
        self.tok = None
        if tokenizer:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(tokenizer)
        self.replies = {}
        for line in open(os.path.join(ref_dir, "replies.jsonl")):
            r = json.loads(line)
            self.replies[(r["cycle"], r["region"], r["role"])] = r["reply"]
        calls = pd.read_csv(os.path.join(ref_dir, "calls.csv"), dtype={"region": str})
        self.prompt_tokens = {(int(c.cycle), c.region, "gov" if c.kind == "GOV_DIRECTIVE" else "regional"):
                              (None if pd.isna(c.prompt_tokens) else int(c.prompt_tokens))
                              for c in calls.itertuples()}
        self.local = threading.local()

    def chat_messages(self, messages, max_tokens=256, temperature=0.0, seed=0, hint=None, extra=None):
        key = getattr(self.local, "key", None)
        n = None
        if self.tok is not None:
            gen = not (extra or {}).get("add_generation_prompt") is False
            n = len(self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=gen))
        if key is None or key not in self.replies:     # warm-up calls and anything unrecorded
            return {"text": "", "prompt_tokens": n, "completion_tokens": 0, "cached_tokens": None, "llm_s": 0.0}
        return {"text": self.replies[key], "prompt_tokens": n if self.tok is not None else self.prompt_tokens.get(key),
                "completion_tokens": None, "cached_tokens": None, "llm_s": 0.0}

    def chat(self, system, user, **kw):
        return self.chat_messages([{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)


# ------------------------------------------------------------------------------------------------------
class Replay:
    def __init__(self, a, wl, llms, ctx, outdir, reference=None):
        self.a, self.wl, self.llms, self.ctx, self.out = a, wl, llms, ctx, outdir
        self.tol = wl.src.tol
        self.agents = [(GovernmentAgent(llm, tol_per_100k=self.tol), RegionalAgent(llm)) for llm in llms]
        self.lock = threading.Lock()
        self.calls, self.decisions, self.replies, self.directives = [], {}, {}, {}
        self.ref = reference                         # {"decisions": {(k, rid): (s, w)}, "replies": {...}}
        self.plan = Planner(2 * len(wl.regions))
        self.seen = defaultdict(dict)        # cycle -> {(region index, role): position as called}
        self.prewarms = []
        self.dump = None if a.no_dump else gzip.open(os.path.join(outdir, "requests.jsonl.gz"), "wt")
        self.n_req = 0

    # planned call positions (the schedule the KV hints carry)
    def order(self, k):
        order = list(range(len(self.wl.regions)))
        if self.a.burst_order == "serpentine" and k % 2 == 1:
            order.reverse()
        elif self.a.burst_order == "size":         # largest county first, as LRCF orders by simulation time
            order.sort(key=lambda i: (-self.wl.src.gov[(0, self.wl.regions[i][1])]["n_agents"], i))
        elif self.a.burst_order == "trace":        # the run's own call order: its GOV_DIRECTIVE start times
            st, kc = self.wl.src.trace_start(), k % self.wl.src.n_cycles
            order.sort(key=lambda i: (st.get((kc, self.wl.regions[i][1]), float("inf")), i))
        return order

    def pos(self, k, i, role):
        if not hasattr(self, "_pos_cache") or self._pos_cache[0] != k:
            self._pos_cache = (k, {j: p for p, j in enumerate(self.order(k))})
        return 2 * self._pos_cache[1][i] + ROLES.index(role)

    def call_pos(self, k, i, role):
        """--hint-order observed: this call's position in the order calls are actually made (assigned when
        it is made); planned: pos()."""
        if self.a.hint_order != "observed":
            return self.pos(k, i, role)
        with self.lock:
            return self.seen[k].setdefault((i, role), len(self.seen[k]))

    def next_pos(self, k, i, role):
        """Predicted position of (i, role)'s call in cycle k: observed = where it was in cycle k-1."""
        if self.a.hint_order == "observed" and (i, role) in self.seen.get(k - 1, {}):
            return self.seen[k - 1][(i, role)]
        p = {j: q for q, j in enumerate(self.order(k))}[i]
        return 2 * p + ROLES.index(role)

    def hint(self, k, i, role, keep):
        rid = self.wl.regions[i][0]
        seq = self.plan.seq(k, self.call_pos(k, i, role))
        nxt = self.plan.seq(k + 1, self.next_pos(k + 1, i, role)) if k + 1 < self.wl.n_cycles else -1
        return Hint(f"{rid}/{role}", seq, nxt, keep)

    def _server(self, i, worker_srv):
        return i % len(self.llms) if self.a.affinity == "sticky" else worker_srv

    def _record_request(self, rec):
        if self.dump is not None:
            with self.lock:
                rec["i"] = self.n_req
                self.n_req += 1
                self.dump.write(json.dumps(rec) + "\n")

    def _call(self, k, i, srv, kind, role, system, user, reply_tokens, fn):
        rid = self.wl.regions[i][0]
        with self.lock:
            msgs, info = self.ctx.build(rid, role, system, user, reply_tokens)
        h = self.hint(k, i, role, info["keep_msgs"])
        kw = {"hint": h} if self.a.kv_hints else {}
        llm = self.llms[srv]
        if isinstance(llm, RecordedLLM):
            llm.local.key = (k, rid, role)
        t0 = time.time()
        out = fn(msgs, **kw)
        t1 = time.time()
        rec = {"cycle": k, "region": rid, "kind": kind, "server": srv, "start": t0, "end": t1,
               "prompt_tokens": out.get("prompt_tokens"), "cached_tokens": out.get("cached_tokens"),
               "completion_tokens": out.get("completion_tokens"), "llm_s": out.get("llm_s"),
               "attempts": out.get("attempts", 1), "keep_msgs": info["keep_msgs"], "seq": h.seq,
               **{key: v for key, v in info.items() if key != "keep_msgs"}}
        reply = out.get("raw", out.get("text"))
        self._record_request({"cycle": k, "region": rid, "role": role, "server": srv, "prewarm": False,
                              "conv": h.conv, "seq": h.seq, "next": h.next, "keep": h.keep,
                              "attempts": out.get("attempts", 1), "start": t0, "end": t1,
                              "prompt_tokens": out.get("prompt_tokens"), "messages": msgs, "reply": reply})
        return msgs, out, rec

    def chain(self, k, i, srv, g_in):
        """One region's government call, then its regional call."""
        self.reg_call(k, i, srv, g_in, self.gov_call(k, i, srv, g_in))

    def gov_call(self, k, i, srv, g_in):
        rid = self.wl.regions[i][0]
        gov, _ = self.agents[srv]
        user = directive_user_prompt(**g_in, tol=self.tol)
        msgs, out, rec = self._call(k, i, srv, "GOV_DIRECTIVE", "gov", gov_system_prompt(self.tol), user,
                                    GOV_REPLY_TOKENS, gov.directive_messages)
        g_reply = out["text"] if self.a.history == "own" else self.ref["replies"][(k, rid, "gov")]
        per100k = 1e5 * g_in["cf"][1]["total_mean"] / g_in["n_agents"]
        with self.lock:
            self.ctx.record(rid, "gov", k, msgs, g_reply,
                            {"t": self.wl.day(k), "date": g_in["date"], "per100k_all_open": per100k,
                             "rule_cf": rule_choice(g_in["cf"], g_in["n_agents"], self.tol)}, out.get("prompt_tokens"))
            self.calls.append(rec)
            self.replies[(k, rid, "gov")] = out["text"]
        return out

    def reg_call(self, k, i, srv, g_in, g_out):
        rid = self.wl.regions[i][0]
        _, reg = self.agents[srv]
        r_in = self.wl.reg_inputs(k, i)
        if self.a.directive == "own":
            r_in["directive"] = g_out["directive"]
        if k > 0:
            prev = self.decisions[(k - 1, rid)] if self.a.history == "own" else self.ref["decisions"][(k - 1, rid)]
            r_in["previous"] = {"school_closed": bool(prev[0]), "work_closed": bool(prev[1])}
        msgs, out, rec = self._call(k, i, srv, "REGIONAL", "regional", REG_SYSTEM, regional_user_prompt(**r_in),
                                    REG_REPLY_TOKENS, lambda m, **kw: reg.interpret_messages(m, r_in["previous"], **kw))
        p = out["params"]
        own_reply = json.dumps(p) if out["fallback"] else out["raw"]
        r_reply = own_reply if self.a.history == "own" else self.ref["replies"][(k, rid, "regional")]
        with self.lock:
            self.ctx.record(rid, "regional", k, msgs, r_reply,
                            {"t": self.wl.day(k), "date": g_in["date"], "cases_last_week": r_in["last_week_cases"],
                             "school_closed": p["school_closed"], "work_closed": p["work_closed"],
                             "fallback": out["fallback"]},
                            out.get("prompt_tokens") if out["attempts"] == 1 else None)
            self.ctx.update_meta(rid, "gov", k, ordered=[int(p["school_closed"]), int(p["work_closed"])])
            rec["fallback"] = out["fallback"]
            self.calls.append(rec)
            self.decisions[(k, rid)] = (int(p["school_closed"]), int(p["work_closed"]))
            self.replies[(k, rid, "regional")] = own_reply
            self.directives[(k, rid)] = r_in["directive"]

    def run_cycle(self, k):
        """Cycle k's calls. --call-layout interleaved: each worker makes a region's government call, then its
        regional call (the replay's original order); grouped: every government call of the cycle first, then
        every regional call, as the runtime makes them (all government calls become ready at the barrier)."""
        g_inputs = self.wl.gov_inputs(k)
        if self.a.state_bulletin != "off":
            self.ctx.set_bulletin(bulletin_text(g_inputs, g_inputs[0]["date"]), len(g_inputs))
        order = self.order(k)
        S = len(self.llms)
        g_out = {}
        if self.a.call_layout == "grouped":
            phases = [lambda i, srv: g_out.__setitem__(i, self.gov_call(k, i, srv, g_inputs[i])),
                      lambda i, srv: self.reg_call(k, i, srv, g_inputs[i], g_out[i])]
        else:
            phases = [lambda i, srv: self.chain(k, i, srv, g_inputs[i])]
        t0 = time.time()
        for n_phase, fn in enumerate(phases):
            if self.a.affinity == "sticky":
                queues = {s: deque(i for i in order if i % S == s) for s in range(S)}
            else:
                shared = deque(order)
                queues = {s: shared for s in range(S)}
            qlock, errors = threading.Lock(), []

            def worker(s, queues=queues, qlock=qlock, errors=errors, fn=fn):
                while not errors:
                    with qlock:
                        if not queues[s]:
                            return
                        i = queues[s].popleft()
                    try:
                        fn(i, self._server(i, s))
                    except Exception as e:          # surface in the main thread
                        errors.append(e)
                        return

            threads = [threading.Thread(target=worker, args=(s,)) for s in range(S) for _ in range(self.a.concurrency)]
            if n_phase == 0 and self.a.fanout == "warm" and self.a.concurrency > 1:
                # warm, then fan out: one call per server alone first, so the shared system prefixes are cached
                # before the concurrent calls (which cannot share a prefix that is still being computed)
                for s_i in range(S):
                    with qlock:
                        i = queues[s_i].popleft() if queues[s_i] else None
                    if i is not None:
                        fn(i, self._server(i, s_i))
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if errors:
                raise errors[0]
        return t0, time.time()

    def prewarm(self, k, pool_tokens):
        """Idle time after cycle k: send each conversation's next prefix, in cycle k+1's call order."""
        S = len(self.llms)
        budget = (self.a.prewarm_budget * pool_tokens) if (self.a.prewarm == "budget" and pool_tokens) else None
        used = [0.0] * S
        sent = tokens = 0
        t0 = time.time()
        calls = sorted(((i, role) for i in self.order(k + 1) for role in ROLES),
                       key=lambda c: self.next_pos(k + 1, *c))              # cycle k+1's predicted call order
        for i, role in calls:
            rid = self.wl.regions[i][0]
            srv = i % S
            system = gov_system_prompt(self.tol) if role == "gov" else REG_SYSTEM
            with self.lock:
                msgs = self.ctx.prefix_messages(rid, role, system)
            if not msgs:
                continue
            est = self.ctx.counter.count_messages(msgs)
            if budget is not None and used[srv] + est > budget:
                continue
            used[srv] += est
            h = Hint(f"{rid}/{role}", self.plan.idle_seq(k), self.plan.seq(k + 1, self.next_pos(k + 1, i, role)),
                     -1)
            llm = self.llms[srv]
            if isinstance(llm, RecordedLLM):
                llm.local.key = None
            ts = time.time()
            out = llm.chat_messages(msgs, max_tokens=1, hint=h if self.a.kv_hints else None,
                                    extra={"add_generation_prompt": False})
            sent += 1
            tokens += out.get("prompt_tokens") or 0
            self._record_request({"cycle": k, "region": rid, "role": role, "server": srv, "prewarm": True,
                                  "conv": h.conv, "seq": h.seq, "next": h.next, "keep": -1, "attempts": 1,
                                  "start": ts, "end": time.time(), "prompt_tokens": out.get("prompt_tokens"),
                                  "messages": msgs, "reply": ""})
        rec = {"cycle": k, "prewarm_calls": sent, "prewarm_prompt_tokens": tokens, "prewarm_s": time.time() - t0}
        self.prewarms.append(rec)
        return rec


# ------------------------------------------------------------------------------------------------------
def load_reference(ref_dir):
    dec = pd.read_csv(os.path.join(ref_dir, "decisions.csv"), dtype={"region": str})
    replies = {}
    for line in open(os.path.join(ref_dir, "replies.jsonl")):
        r = json.loads(line)
        replies[(r["cycle"], r["region"], r["role"])] = r["reply"]
    return {"decisions": {(int(r.cycle), r.region): (int(r.school_closed), int(r.work_closed))
                          for r in dec.itertuples()}, "replies": replies}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a runtime output folder (with summary.json)")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "fake", "recorded"])
    ap.add_argument("--recorded", default=None, help="recorded backend: the replay folder to reproduce")
    ap.add_argument("--recorded-tokenizer", default=None,
                    help="recorded backend: count prompt tokens with this model's tokenizer (needs transformers)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ports", default="8000", help="one vLLM server per port")
    ap.add_argument("--servers", type=int, default=1, help="fake/recorded backend: number of servers")
    ap.add_argument("--fake-capacity", type=int, default=0, help="fake backend: KV pool tokens (0 = unbounded)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--regions", type=int, default=0, help="0 = the run's counties")
    ap.add_argument("--cycles", type=int, default=0, help="0 = the run's cycles")
    ap.add_argument("--context", default="none", choices=POLICIES)
    ap.add_argument("--ctx-window", type=int, default=4)
    ap.add_argument("--ctx-high", default="auto")
    ap.add_argument("--ctx-high-floor", type=int, default=0,
                    help="with --ctx-high auto: high mark at least this many tokens (about 3 turns suits "
                         "schedule-aware eviction; 0 = off)")
    ap.add_argument("--ctx-low", default="auto")
    ap.add_argument("--ctx-retention", type=float, default=0.6)
    ap.add_argument("--ctx-summary", default="template", choices=["template", "llm"])
    ap.add_argument("--ctx-layout", default="turns", choices=LAYOUTS)
    ap.add_argument("--state-bulletin", default="off", choices=["off", "first", "last", "auto"])
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--kv-pool-tokens", type=int, default=0, help="KV pool per server (vLLM start-up log)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.30)
    ap.add_argument("--affinity", default="off", choices=["off", "sticky"])
    ap.add_argument("--burst-order", default="fifo", choices=["fifo", "serpentine", "size", "trace"],
                    help="size: largest county first (as the runtime's LRCF scheduler orders the regions); "
                         "trace: the input run's own order (its GOV_DIRECTIVE start times in trace.csv)")
    ap.add_argument("--call-layout", default="interleaved", choices=["interleaved", "grouped"],
                    help="grouped: every government call of a cycle, then every regional call (the runtime's order)")
    ap.add_argument("--hint-order", default="planned", choices=["planned", "observed"],
                    help="KV hint positions: the planned order (interleaved, --burst-order), or the order calls are "
                         "actually made in, the next cycle predicted to repeat it (as the runtime does)")
    ap.add_argument("--concurrency", type=int, default=1, help="calls in flight per server")
    ap.add_argument("--gap", type=float, default=0.0, help="idle seconds between cycles (the CPU stage)")
    ap.add_argument("--fanout", default="all", choices=["all", "warm"],
                    help="warm: with --concurrency > 1, run one chain alone before fanning out")
    ap.add_argument("--kv-hints", action="store_true", help="send schedule hints as request ids")
    ap.add_argument("--kv-policy", default="lru", help="label only: the eviction policy the server runs")
    ap.add_argument("--kv-grace", type=int, default=0, help="label only: the server's KV_GRACE (calls)")
    ap.add_argument("--prewarm", default="off", choices=["off", "all", "budget"])
    ap.add_argument("--prewarm-budget", type=float, default=0.6, help="share of the KV pool for warm-up")
    ap.add_argument("--directive", default="recorded", choices=["recorded", "own"])
    ap.add_argument("--history", default="own", choices=["own", "reference"])
    ap.add_argument("--reference", default=None, help="a previous replay folder (teacher forcing, agreement)")
    ap.add_argument("--no-reset-cache", action="store_true",
                    help="vllm: do not empty the servers' prefix caches first (results then depend on earlier runs)")
    ap.add_argument("--no-dump", action="store_true", help="do not write requests.jsonl.gz")
    ap.add_argument("--out", default=os.path.join(REPO, "outputs", "replay"))
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    src = Source(a.run)
    wl = Workload(src, a.regions or len(src.counties), a.cycles or src.n_cycles)
    if a.backend == "fake":
        llms = [FakeLLM(capacity_tokens=a.fake_capacity or None) for _ in range(a.servers)]
        urls = []
    elif a.backend == "recorded":
        if not a.recorded:
            raise SystemExit("--backend recorded needs --recorded <replay folder>")
        rec = RecordedLLM(a.recorded, tokenizer=a.recorded_tokenizer)
        llms, urls = [rec] * a.servers, []
    else:
        ports = [int(p) for p in a.ports.split(",")]
        llms = [LLMClient(f"http://{a.host}:{p}/v1", a.model) for p in ports]
        urls = [f"http://{a.host}:{p}" for p in ports]
        for llm in llms:
            llm.wait_ready()
        if not a.no_reset_cache:
            for u in urls:
                if not reset_prefix_cache(u):
                    raise SystemExit(f"could not reset the prefix cache of {u}: start vLLM with "
                                     "VLLM_SERVER_DEV_MODE=1, restart it between replays, or pass --no-reset-cache")
    n_srv = len(llms)
    pool = a.kv_pool_tokens or (a.fake_capacity if a.backend == "fake" else 0) or \
        (pool_tokens_estimate(a.model, mem_util=a.gpu_mem_util) if a.model in MODELS else 0)
    high, low = resolve_marks("chunked" if a.context == "stubbed" else a.context, a.ctx_high, a.ctx_low, pool,
                              len(wl.regions), n_srv, a.affinity == "sticky", a.max_model_len,
                              retention=a.ctx_retention, in_flight=a.concurrency, floor=a.ctx_high_floor)
    if a.history == "reference" and not a.reference:
        raise SystemExit("--history reference needs --reference")
    reference = load_reference(a.reference) if a.reference else None

    outdir = os.path.join(a.out, a.tag)
    os.makedirs(outdir, exist_ok=True)
    for stale in ("context_events.jsonl",):
        if os.path.exists(os.path.join(outdir, stale)):
            os.remove(os.path.join(outdir, stale))
    # 5 % margin: the fit counts tokens from characters, which ran 1-2 % short on long prompts (a 154-cycle full
    # history reached 8065 real tokens against an 8192 limit); weekly runs peak at 6.8k and are not affected
    ctx = ContextManager(a.context, window=a.ctx_window, high=high, low=low, max_model_len=a.max_model_len,
                         margin=max(64, a.max_model_len // 20),
                         events_path=os.path.join(outdir, "context_events.jsonl"), summarizer=a.ctx_summary,
                         layout=a.ctx_layout, bulletin=a.state_bulletin,
                         summary_llm=llms[0] if a.ctx_summary == "llm" else None)
    rp = Replay(a, wl, llms, ctx, outdir, reference)
    print(f"[replay] {a.run} -> {outdir}: {len(wl.regions)} regions x {wl.n_cycles} cycles, context={a.context} "
          f"(high={high}, low={low}, pool={pool}), backend={a.backend} x{n_srv}, affinity={a.affinity}, "
          f"concurrency={a.concurrency}, kv={a.kv_policy}{' +hints' if a.kv_hints else ''}, prewarm={a.prewarm}, "
          f"order={a.burst_order}, inputs {'exact' if src.exact else 'rebuilt'}", flush=True)

    cycles, snaps = [], []
    with open(os.path.join(outdir, "llm_metrics.jsonl"), "w") as mf:
        def scrape(label):
            if urls:
                rec = {"at": label, "time": time.time(),
                       **{f"server{i}": scrape_metrics(u) for i, u in enumerate(urls)}}
                snaps.append(rec)
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
        scrape("start")
        t_run = time.time()
        for k in range(wl.n_cycles):
            n_before = len(rp.calls)
            t0, t1 = rp.run_cycle(k)
            sub = rp.calls[n_before:]
            prompt = sum(c["prompt_tokens"] or 0 for c in sub)
            cached = sum(c["cached_tokens"] or 0 for c in sub)
            cycles.append({"cycle": k, "llm_stage_s": t1 - t0, "calls": len(sub), "prompt_tokens": prompt,
                           "cached_tokens": cached, "prefill_tokens": prompt - cached,
                           "hit_rate": cached / prompt if prompt else None,
                           "modelled_llm_s": sum(c["llm_s"] or 0 for c in sub),
                           "max_prompt_tokens": max(c["prompt_tokens"] or 0 for c in sub),
                           "compactions_total": ctx.stats["compactions"]})
            scrape(f"cycle{k}")
            iv = per_interval(snaps)
            cycles[-1]["srv_hit_rate"] = iv[-1]["hit_rate"] if iv and iv[-1]["at"] == f"cycle{k}" else None
            srv = cycles[-1]["srv_hit_rate"]
            msg = ""
            if a.prewarm != "off" and k < wl.n_cycles - 1:
                pw = rp.prewarm(k, pool)
                scrape(f"prewarm{k}")
                cycles[-1].update({key: v for key, v in pw.items() if key != "cycle"})
                msg = f", prewarm {pw['prewarm_calls']} calls {pw['prewarm_s']:.1f}s"
            print(f"[replay] cycle {k}: {t1 - t0:.2f}s, prompt {prompt}, cached {cached} "
                  f"({cycles[-1]['hit_rate'] or 0:.1%})"
                  + (f", server hit rate {srv:.1%}" if srv is not None else "")
                  + f", max prompt {cycles[-1]['max_prompt_tokens']}" + msg, flush=True)
            if a.gap and k < wl.n_cycles - 1:
                time.sleep(a.gap)
        total = time.time() - t_run
    if rp.dump is not None:
        rp.dump.close()

    calls = pd.DataFrame(rp.calls)
    calls["start"] -= t_run
    calls["end"] -= t_run
    calls.to_csv(os.path.join(outdir, "calls.csv"), index=False)
    cyc = pd.DataFrame(cycles)
    cyc.to_csv(os.path.join(outdir, "cycles.csv"), index=False)
    dec = pd.DataFrame([{"cycle": k, "region": rid, "school_closed": s, "work_closed": w,
                         "directive": rp.directives[(k, rid)]} for (k, rid), (s, w) in sorted(rp.decisions.items())])
    dec.to_csv(os.path.join(outdir, "decisions.csv"), index=False)
    with open(os.path.join(outdir, "replies.jsonl"), "w") as fh:
        for (k, rid, role), reply in sorted(rp.replies.items()):
            fh.write(json.dumps({"cycle": k, "region": rid, "role": role, "reply": reply}) + "\n")
    ctx.dump(outdir)

    prompt, cached = int(calls["prompt_tokens"].fillna(0).sum()), int(calls["cached_tokens"].fillna(0).sum())
    fb = calls["fallback"].astype("boolean").fillna(False) if "fallback" in calls else pd.Series([], dtype=bool)
    summary = {"run": os.path.abspath(a.run), "inputs_exact": src.exact, "synthetic_cycles": wl.synthetic_cycles,
               "regions": len(wl.regions), "cycles": wl.n_cycles, "servers": n_srv, "backend": a.backend,
               "kv_policy": a.kv_policy, "kv_grace": a.kv_grace, "kv_hints": a.kv_hints, "prewarm": a.prewarm,
               "total_s": total, "mean_llm_stage_s": float(cyc["llm_stage_s"].mean()),
               "sum_llm_stage_s": float(cyc["llm_stage_s"].sum()),
               "prompt_tokens": prompt, "cached_tokens": cached, "prefill_tokens": prompt - cached,
               "cached_tokens_reported": bool(calls["cached_tokens"].notna().any()),
               "hit_rate": cached / prompt if prompt else None,
               # the server's prefix-cache counters over the bursts only (warm-up calls excluded)
               "srv_hit_rate": burst_hit_rate(snaps),
               "max_prompt_tokens": int(calls["prompt_tokens"].max()) if calls["prompt_tokens"].notna().any() else None,
               # a cold start should have no cached tokens on the very first call
               "first_call_cached_tokens": rp.calls[0].get("cached_tokens") if rp.calls else None,
               "fallbacks": int(fb.sum()),
               "prewarm_calls": sum(p["prewarm_calls"] for p in rp.prewarms),
               "prewarm_prompt_tokens": sum(p["prewarm_prompt_tokens"] for p in rp.prewarms),
               "prewarm_s": sum(p["prewarm_s"] for p in rp.prewarms),
               "context": ctx.summary(), "args": vars(a)}
    if reference:
        same = [rp.decisions[key] == reference["decisions"].get(key) for key in rp.decisions]
        summary["agreement_vs_reference"] = sum(same) / len(same)
    if a.backend == "fake":
        summary["fake_cache"] = [{"resident_tokens": m.cache.resident_tokens(), "evictions": m.cache.evictions}
                                 for m in llms]
    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=2, default=str)
    print(f"[replay] done in {total:.1f}s: prompt {prompt}, prefill {prompt - cached}, hit rate "
          f"{(summary['hit_rate'] or 0):.1%}, compactions {ctx.stats['compactions']}"
          + (f", agreement {summary['agreement_vs_reference']:.1%}" if reference else ""), flush=True)


if __name__ == "__main__":
    main()
