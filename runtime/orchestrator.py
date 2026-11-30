"""Orchestrator: builds the per-cycle task DAG, dispatches ready tasks through the scheduler to the
worker pool, applies results to county state, and writes the event trace.

Dependencies (per cycle k, county c):
  GOV_FORECAST(k,c)  <- SIM(k-1,c)            [pipelined]   or all SIM(k-1,*) [strict]
  GOV_DIRECTIVE(k,c) <- all GOV_FORECAST(k,*)  (one government decides for all regions together)
  REGIONAL(k,c)      <- GOV_DIRECTIVE(k,c)
  SIM(k,c)           <- REGIONAL(k,c)

Context (runtime.context, CONTEXT_KV_PLAN.md): with --context none (default) the LLM payloads are the
original stateless ones. Otherwise the orchestrator keeps one conversation per (county, role), sends
the full message list in the payload, and records each reply after the task completes.

KV-cache management (runtime/kv, all opt-in):
  kv_hints      each LLM payload carries its schedule hint (conversation, planned position, next call,
                reusable prefix), sent as the request id; the eviction plugin on the server uses it
  ctx_prewarm   when a cycle's LLM work is done (the CPU stage follows, the LLM servers are idle), send
                each conversation's next prefix ("all") or only those that just compacted ("compacted")
                from a background thread, so the next cycle's calls find it cached
  llm_concurrency  LLM tasks run on N threads of this process instead of occupying the GPU workers. A
                scheduler that hands out these "llm" workers itself says so with `llm_resource = True`
                (fifo, sequential); for any other scheduler the orchestrator gives the ready LLM tasks
                to free LLM threads in planned call order, so every strategy works with this option.
Experiment options: directive_style "mixed" (history-dependent directives with ground truth,
runtime/directives.py) or "rule" (the same targets stated explicitly), state_bulletin (one shared line
per county in the government prompts).
The context manager and the LLM clients come from the run config (llm_ports, llm_model); tests inject
their own with attach().
"""
import datetime as dt
import json
import os
import threading
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from .profiler import Profiler
from .tasks import GOV_DIRECTIVE, GOV_FORECAST, REGIONAL, SIM, Task, tid
# context and KV-cache management (kept below the original imports)
from .cf import CF_LEVERS  # noqa: E402,I100
from .context import manager_from_cfg  # noqa: E402
from .directives import styled_directive  # noqa: E402
from .gov_agent import directive_user_prompt, gov_system_prompt, rule_choice  # noqa: E402
from .kv.hints import Hint, Planner  # noqa: E402
from .llm_client import LLMClient, scrape_metrics  # noqa: E402
from .regional_agent import REG_SYSTEM, regional_user_prompt  # noqa: E402
from .tasks import LLM_KINDS  # noqa: E402

DAY0 = dt.date(2020, 10, 12)          # simulation day 0 (start of the 14-day burn-in)
GOV_REPLY_TOKENS, REG_REPLY_TOKENS = 160, 40    # max_tokens of the two LLM calls (gov_agent, regional_agent)
LLM_TRACE_KEYS = ("prompt_tokens", "completion_tokens", "cached_tokens", "llm_s", "fallback", "attempts",
                  "llm_server")


class Orchestrator:
    def __init__(self, cfg, scheduler, pool, counties, outdir, names, profiler=None):
        self.cfg = cfg
        self.sched = scheduler
        # every strategy is profiled the same way; the profiler only observes
        self.profiler = profiler or Profiler(cfg, n_agents={f: c.n_agents for f, c in counties.items()})
        self.sched.profiler = self.profiler
        self.pool = pool
        self.counties = counties          # fips -> CountyState
        self.out = outdir
        self.names = names
        self.burn_in = cfg["burn_in"]
        self.forecasts = {}               # (k, fips) -> forecast out
        self.directives = {}              # (k, fips) -> directive out
        self.regional = {}                # (k, fips) -> regional out
        self.tasks = {}
        self.trace = []
        # one client per LLM server (idle-time warm-up, LLM-written summaries); none in tests
        clients = [LLMClient(f"http://127.0.0.1:{p}/v1", cfg["llm_model"]) for p in cfg.get("llm_ports", [])]
        self.ctx = manager_from_cfg(cfg, outdir, summary_llm=clients[0] if clients and
                                    cfg.get("ctx_summary") == "llm" else None)
        self.ctx_sent = {}                # tid -> (messages, meta) for LLM tasks under a context policy
        self.ctx_info = {}                # tid -> context fields for the trace
        n_srv = max(1, int(cfg.get("n_llm_servers", 1)))
        self.server_of = ({f: i % n_srv for i, f in enumerate(counties)}
                          if cfg.get("llm_affinity", "off") == "sticky" else {})
        self.metrics_urls = list(cfg.get("llm_metrics_urls") or [])
        self.n_srv = n_srv
        self.kv_hints = bool(cfg.get("kv_hints", False))
        self.prewarm_mode = cfg.get("ctx_prewarm", "off")
        self.llm_clients = clients if self.prewarm_mode != "off" else []   # for idle-time warm-up calls
        self.style = cfg.get("directive_style", "explicit")
        self.bulletin_on = cfg.get("state_bulletin", "off") != "off"
        self.plan = Planner(2 * len(counties))
        self.llm_order = {}                           # cycle -> counties in planned LLM call order
        self.hint_order = cfg.get("kv_hint_order", "observed")   # see _call_pos
        self.llm_pos = defaultdict(dict)              # cycle -> {(fips, role): position in dispatch order}
        self.compacted = defaultdict(set)             # cycle -> {(fips, role)} that compacted
        self.directive_info = {}                      # (k, fips) -> styled directive and its ground truth
        self.prewarm_log, self.prewarm_threads = [], []
        self._bulletin_cycle = None
        os.makedirs(os.path.join(outdir, "ckpt"), exist_ok=True)

    def attach(self, ctx=None, llm_clients=None):
        """Replace the context manager and/or the warm-up clients built from the config (tests)."""
        if ctx is not None:
            self.ctx = ctx
        if llm_clients is not None:
            self.llm_clients = list(llm_clients)
        return self

    # ---------------------------------------------------------------------------------------------
    def day_t(self, k):
        return self.cfg["first_day"] + k * self.cfg["period"]

    def factual_closures(self, fips, t):
        df = pd.read_csv(f"populations/pop{fips}/intervention.csv")
        r = df[df["t"] == t - 1].iloc[0]
        return {"school_closed": bool(r["school_intervention"]), "work_closed": bool(r["occ_intervention"])}

    # ---------------------------------------------------------------------------------------------
    def setup(self):
        """Untimed: load every county on every worker, run the world to first_day (factual
        closures), and the government's bootstrap calibration on cases up to first_day. Warm-up and
        bootstrap are cached so every strategy starts from the identical state."""
        cfg, t0 = self.cfg, self.cfg["first_day"]
        cache = cfg["cache_dir"]
        os.makedirs(cache, exist_ok=True)
        timing = {}
        s = time.time()
        for kind in ("gpu", "cpu"):
            for fips in self.counties:
                self.pool.run_on_all(kind, lambda w: (f"PRELOAD:{fips}:{w}", "PRELOAD", {"fips": fips}))
        timing["preload_s"] = time.time() - s

        s = time.time()
        todo = []
        for fips, c in self.counties.items():
            ck = os.path.join(cache, f"worlds_{fips}_t{t0}_w{cfg['n_worlds']}_s{cfg['seed']}.pt")
            meta = ck.replace(".pt", ".json")
            if os.path.exists(ck) and os.path.exists(meta):
                self._apply_warmup(c, json.load(open(meta)))
            else:
                todo.append((fips, ck, meta))
        self._fanout("cpu", [(f"WARMUP:{f}", "WARMUP", {"fips": f, "truth_params": self.counties[f].truth_params.tolist(),
                                                        "t_end": t0, "ckpt_out": ck, "n_worlds": cfg["n_worlds"]},
                              (f, meta))
                             for f, ck, meta in todo], self._warmup_done)
        timing["warmup_s"] = time.time() - s

        s = time.time()
        todo = []
        for fips, c in self.counties.items():
            path = os.path.join(cache, f"bootstrap_{fips}_t{t0}_e{cfg['bootstrap_epochs']}_s{cfg['seed']}.json")
            if os.path.exists(path):
                c.gov_params = np.array(json.load(open(path))["params"])
            else:
                todo.append((fips, path))
        self._fanout("gpu", [(f"BOOTSTRAP:{f}", "BOOTSTRAP",
                              {"fips": f, "cases": self.counties[f].cases_upto(t0, self.burn_in).tolist(),
                               "t": t0, "epochs": cfg["bootstrap_epochs"]}, (f, p)) for f, p in todo],
                     self._bootstrap_done)
        timing["bootstrap_s"] = time.time() - s
        return timing

    def _apply_warmup(self, c, out):
        c.t = out["t_end"]
        c.ckpt_path = out["ckpt"]
        c.world_cases.update({int(k): v for k, v in out["daily_cases"].items()})
        c.world_cases_sd.update({int(k): v for k, v in out.get("daily_cases_sd", {}).items()})
        c.stage_counts.append({"t": c.t, **out["stage_counts"]})

    def _warmup_done(self, ctx, out):
        fips, meta = ctx
        json.dump(out, open(meta, "w"))
        self._apply_warmup(self.counties[fips], out)

    def _bootstrap_done(self, ctx, out):
        fips, path = ctx
        json.dump(out, open(path, "w"))
        self.counties[fips].gov_params = np.array(out["params"])

    def _fanout(self, kind, jobs, done):
        """Setup helper: run (tid, kind, payload, ctx) jobs on all free workers of `kind`."""
        jobs = list(jobs)
        ctx_of = {}
        while jobs or ctx_of:
            for w in self.pool.free(kind):
                if not jobs:
                    break
                t_id, k, p, ctx = jobs.pop(0)
                ctx_of[t_id] = ctx
                self.pool.send(w, t_id, k, p)
            r = self.pool.recv()
            done(ctx_of.pop(r["tid"]), r["out"])

    # ---------------------------------------------------------------------------------------------
    def build_dag(self):
        order = 0
        F = list(self.counties)
        serpentine = self.cfg.get("burst_order", "fifo") == "serpentine"
        for k in range(self.cfg["cycles"]):
            for kind in (GOV_FORECAST, GOV_DIRECTIVE, REGIONAL, SIM):
                # serpentine: LLM calls in reverse county order on odd cycles, so the counties served
                # last (most recently cached) come first next time (helps an LRU cache under pressure)
                rev = serpentine and k % 2 == 1 and kind in (GOV_DIRECTIVE, REGIONAL)
                if kind == GOV_DIRECTIVE:
                    self.llm_order[k] = F[::-1] if rev else list(F)
                for f in (F[::-1] if rev else F):
                    if kind == GOV_FORECAST:
                        if k == 0:
                            deps = []
                        elif self.cfg["mode"] == "pipelined":
                            deps = [tid(SIM, k - 1, f)]
                        else:
                            deps = [tid(SIM, k - 1, g) for g in F]
                    elif kind == GOV_DIRECTIVE:
                        deps = [tid(GOV_FORECAST, k, g) for g in F]
                    elif kind == REGIONAL:
                        deps = [tid(GOV_DIRECTIVE, k, f)]
                    else:
                        deps = [tid(REGIONAL, k, f)]
                    t = Task(tid(kind, k, f), kind, f, k, deps, order=order)
                    if kind in LLM_KINDS and self.cfg.get("llm_concurrency", 0) > 0:
                        t.res = "llm"
                    t.build = self._builder(kind, k, f)
                    self.tasks[t.tid] = t
                    order += 1

    def _builder(self, kind, k, f):
        c = self.counties[f]
        cfg = self.cfg

        def gov_forecast():
            t = self.day_t(k)
            assert c.t == t, (f, c.t, t)
            return {"fips": f, "cases": c.cases_upto(t, self.burn_in).tolist(), "t": t,
                    "epochs": cfg["epochs"], "init_params": c.gov_params.tolist(), "ckpt": c.ckpt_path,
                    "horizon": cfg["forecast_days"], "iters": cfg["cf_iters"]}

        def gov_directive():
            per100k = {g: self.forecasts[(k, g)]["cf"][1]["total_mean"] / self.counties[g].n_agents
                       for g in self.counties}
            ranked = sorted(per100k, key=lambda g: -per100k[g])
            p = {"fips": f, "name": self.names.get(f, f), "n_agents": c.n_agents,
                 "cf": self.forecasts[(k, f)]["cf"], "horizon": cfg["forecast_days"],
                 "rank": ranked.index(f) + 1, "n_regions": len(ranked),
                 "date": str(DAY0 + dt.timedelta(days=self.day_t(k)))}
            self._log_llm_inputs(GOV_DIRECTIVE, k, f, p)
            if self.bulletin_on and self._bulletin_cycle != k:
                self._bulletin_cycle = k
                rows = "; ".join(f"{self.names.get(g, g)}: {1e5 * per100k[g]:.0f}" for g in self.counties)
                self.ctx.set_bulletin(f"State bulletin, week of {p['date']} - forecast cases per 100k if all "
                                      f"open, by county: {rows}.", len(self.counties))
            if self.ctx.active or self.kv_hints or self.bulletin_on:
                user = directive_user_prompt(**p, tol=cfg["gov_tol"])
                meta = {"t": self.day_t(k), "date": p["date"], "per100k_all_open": 1e5 * per100k[f],
                        "rule_cf": rule_choice(p["cf"], c.n_agents, cfg["gov_tol"])}
                p = self._with_context(GOV_DIRECTIVE, k, f, "gov", gov_system_prompt(cfg["gov_tol"]), user,
                                       GOV_REPLY_TOKENS, meta, {})
            return self._route(f, p)

        def regional():
            t = self.day_t(k)
            prev = (self.regional[(k - 1, f)]["params"] if k > 0 else self.factual_closures(f, t))
            last = sum(c.world_cases.get(d, 0.0) for d in range(t - 7, t))
            sc = {s: v for s, v in c.stage_counts[-1].items() if s != "t"}
            p = {"fips": f, "directive": self.directives[(k, f)]["directive"], "stage_counts": sc,
                 "last_week_cases": last, "previous": prev}
            if self.style != "explicit":
                p["directive"] = self._styled(k, f, last)
            self._log_llm_inputs(REGIONAL, k, f, p)
            if self.ctx.active or self.kv_hints or self.style != "explicit":
                meta = {"t": t, "date": str(DAY0 + dt.timedelta(days=t)), "cases_last_week": last}
                p = self._with_context(REGIONAL, k, f, "regional", REG_SYSTEM, regional_user_prompt(**p),
                                       REG_REPLY_TOKENS, meta, {"previous": prev})
            return self._route(f, p)

        def sim():
            t = self.day_t(k)
            p = self.regional[(k, f)]["params"]
            return {"fips": f, "truth_params": c.truth_params.tolist(), "ckpt_in": c.ckpt_path, "t": t,
                    "period": cfg["period"], "school_closed": p["school_closed"], "work_closed": p["work_closed"],
                    "ckpt_out": os.path.join(self.out, "ckpt", f"{f}_t{t + cfg['period']}.pt"),
                    "n_worlds": cfg["n_worlds"]}

        return {GOV_FORECAST: gov_forecast, GOV_DIRECTIVE: gov_directive, REGIONAL: regional, SIM: sim}[kind]

    # -- context and LLM routing ------------------------------------------------------------------
    def _with_context(self, kind, k, f, role, system, user, reply_tokens, meta, extra):
        """Payload with the full message list for this county's `role` thread."""
        msgs, info = self.ctx.build(f, role, system, user, reply_tokens)
        t_id = tid(kind, k, f)
        self.ctx_sent[t_id] = (msgs, meta)
        self.ctx_info[t_id] = info
        p = {"messages": msgs, **extra}
        self._call_pos(k, f, role)                    # dispatch order (also orders the idle-time warm-up)
        if self.kv_hints:
            h = self._hint(k, f, role, info.get("keep_msgs", -1))
            p["kv_hint"] = [h.conv, h.seq, h.next, h.keep]
        return p

    def _pos(self, k, f, role):
        """Planned position: county order, each county's government call followed by its regional call."""
        return 2 * self.llm_order[k].index(f) + (role == "regional")

    def _call_pos(self, k, f, role):
        """Position of this call in cycle k. "observed": the order calls are actually dispatched in (all
        government calls of a cycle become ready together, so they go first; a scheduler may also reorder
        the counties); "planned": _pos. Called when the task is built, i.e. dispatched."""
        if self.hint_order == "planned":
            return self._pos(k, f, role)
        pos = self.llm_pos[k]
        return pos.setdefault((f, role), len(pos))

    def _next_pos(self, k, f, role):
        """Predicted position of (f, role)'s call in cycle k: where it was in cycle k-1 ("observed"; the
        order is assumed to repeat), else the planned position."""
        prev = self.llm_pos.get(k - 1, {})
        if self.hint_order == "observed" and (f, role) in prev:
            return prev[(f, role)]
        return self._pos(k, f, role)

    def _hint(self, k, f, role, keep):
        seq = self.plan.seq(k, self._call_pos(k, f, role))
        nxt = self.plan.seq(k + 1, self._next_pos(k + 1, f, role)) if (k + 1) in self.llm_order else -1
        return Hint(f"{f}/{role}", seq, nxt, keep)

    def _styled(self, k, f, last_week_cases):
        """History-dependent phrasing of the government's target (the policy rule's choice)."""
        c = self.counties[f]
        target = CF_LEVERS[rule_choice(self.forecasts[(k, f)]["cf"], c.n_agents, self.cfg["gov_tol"])]
        hist = [(bool(self.regional[(j, f)]["params"]["school_closed"]),
                 bool(self.regional[(j, f)]["params"]["work_closed"])) for j in range(k)]
        cases = [sum(c.world_cases.get(d, 0.0) for d in range(self.day_t(j) - 7, self.day_t(j))) for j in range(k)]
        d = styled_directive((bool(target[0]), bool(target[1])), hist, cases + [last_week_cases],
                             self.cfg["seed"], k, f, "explicit" if self.style == "rule" else self.style)
        self.directive_info[(k, f)] = d
        return d["text"]

    def _prewarm(self, k):
        """Idle-time warm-up after cycle k's LLM work: next prefixes in cycle k+1's predicted call order.
        Each warm-up call says its prefix is next used by the cycle k+1 call (idle position, then next)."""
        if self.prewarm_mode == "off" or not self.llm_clients or (k + 1) not in self.llm_order:
            return
        systems = {"gov": gov_system_prompt(self.cfg["gov_tol"]), "regional": REG_SYSTEM}
        calls = sorted(((f, role) for f in self.llm_order[k + 1] for role in systems),
                       key=lambda c: self._next_pos(k + 1, *c))
        jobs = []
        for f, role in calls:
            if self.prewarm_mode == "compacted" and (f, role) not in self.compacted[k]:
                continue
            msgs = self.ctx.prefix_messages(f, role, systems[role])
            if not msgs:
                continue
            srv = self.server_of.get(f, list(self.counties).index(f) % self.n_srv)
            h = Hint(f"{f}/{role}", self.plan.idle_seq(k), self.plan.seq(k + 1, self._next_pos(k + 1, f, role)), -1)
            jobs.append((f, role, srv, msgs, h))

        def run():
            for f, role, srv, msgs, h in jobs:
                t0 = time.time()
                out = self.llm_clients[srv % len(self.llm_clients)].chat_messages(
                    msgs, max_tokens=1, hint=h if self.kv_hints else None, extra={"add_generation_prompt": False})
                self.prewarm_log.append({"cycle": k, "county": f, "role": role, "server": srv, "start": t0,
                                         "end": time.time(), "prompt_tokens": out.get("prompt_tokens")})
        th = threading.Thread(target=run, daemon=True)
        th.start()
        self.prewarm_threads.append(th)

    def _llm_fallback(self, assigned, ready, free):
        """--llm-concurrency with a scheduler written for GPU and CPU workers only (no `llm_resource`):
        free LLM threads take the ready LLM tasks in planned call order (creation order). Schedulers that
        hand out the "llm" workers themselves (llm_resource = True) are left alone."""
        assigned = list(assigned)
        if "llm" not in free or getattr(self.sched, "llm_resource", False):
            return assigned
        used = {w for _, w in assigned}
        taken = {t.tid for t, _ in assigned}
        ws = [w for w in free["llm"] if w not in used]
        todo = sorted((t for t in ready if t.resource == "llm" and t.tid not in taken), key=lambda t: t.order)
        for t, w in zip(todo, ws):
            t.assigned_by = "llm-order"
            assigned.append((t, w))
        return assigned

    def _route(self, f, p):
        if f in self.server_of:
            p["llm_server"] = self.server_of[f]
        return p

    def _log_llm_inputs(self, kind, k, f, p):
        """Inputs of every LLM task, so the LLM workload can be replayed without the ABM
        (scripts/llm_replay.py)."""
        with open(os.path.join(self.out, "llm_inputs.jsonl"), "a") as fh:
            fh.write(json.dumps({"kind": kind, "cycle": k, "county": f, "inputs": p}, default=float) + "\n")

    def _record_context(self, task, out):
        if not self.ctx.active:
            return
        k, f = task.cycle, task.county
        msgs, meta = self.ctx_sent.pop(task.tid)
        if task.kind == GOV_DIRECTIVE:
            rec = self.ctx.record(f, "gov", k, msgs, out["text"], meta, out.get("prompt_tokens"))
            role = "gov"
        else:
            rp = out["params"]
            # a failed parse is stored as the settings actually applied, not the malformed text
            reply = json.dumps(rp) if out["fallback"] else out["raw"]
            exact = out.get("prompt_tokens") if out.get("attempts") == 1 else None
            rec = self.ctx.record(f, "regional", k, msgs, reply,
                                  {**meta, "school_closed": bool(rp["school_closed"]),
                                   "work_closed": bool(rp["work_closed"]), "fallback": bool(out["fallback"])}, exact)
            self.ctx.update_meta(f, "gov", k, ordered=[int(rp["school_closed"]), int(rp["work_closed"])])
            role = "regional"
        if rec:
            self.compacted[k].add((f, role))

    def _scrape(self, label, fh):
        if not self.metrics_urls:
            return
        rec = {"at": label, "time": time.time()}
        for i, url in enumerate(self.metrics_urls):
            rec[f"server{i}"] = scrape_metrics(url)
        fh.write(json.dumps(rec) + "\n")
        fh.flush()

    def _apply(self, task, out):
        k, f, c = task.cycle, task.county, self.counties[task.county]
        if task.kind == GOV_FORECAST:
            self.forecasts[(k, f)] = out
            c.gov_params = np.array(out["params"])
        elif task.kind == GOV_DIRECTIVE:
            self.directives[(k, f)] = out
            if task.tid in self.ctx_sent and not self.ctx.active:
                self.ctx_sent.pop(task.tid)
            self._record_context(task, out)
        elif task.kind == REGIONAL:
            self.regional[(k, f)] = out
            if task.tid in self.ctx_sent and not self.ctx.active:
                self.ctx_sent.pop(task.tid)
            self._record_context(task, out)
        elif task.kind == SIM:
            old = c.ckpt_path
            c.t = out["t_end"]
            c.ckpt_path = out["ckpt"]
            # the previous world checkpoint is no longer needed (its forecast and step are done); the
            # cached warm-up checkpoint is kept for later runs
            if old and os.path.abspath(old).startswith(os.path.abspath(os.path.join(self.out, "ckpt"))):
                os.remove(old)
            c.world_cases.update({int(d): v for d, v in out["daily_cases"].items()})
            c.world_cases_sd.update({int(d): v for d, v in out["daily_cases_sd"].items()})
            c.stage_counts.append({"t": c.t, **out["stage_counts"]})
            rp = self.regional[(k, f)]["params"]
            rule_cf = rule_choice(self.forecasts[(k, f)]["cf"], c.n_agents, self.cfg["gov_tol"])
            agent_cf = {v: kk for kk, v in CF_LEVERS.items()}[(int(rp["school_closed"]), int(rp["work_closed"]))]
            dec = {"cycle": k, "t": self.day_t(k), **rp, "rule_cf": rule_cf, "agent_cf": agent_cf,
                   "consistent": rule_cf == agent_cf,
                   "fallback": self.regional[(k, f)]["fallback"],
                   "directive": self.directives[(k, f)]["directive"],
                   "cf_totals": {cf: v["total_mean"] for cf, v in self.forecasts[(k, f)]["cf"].items()}}
            d = self.directive_info.get((k, f))
            if d is not None:
                dec.update({"directive_style": d["style"], "directive_depth": d["depth"],
                            "styled_directive": d["text"],
                            "directive_correct": (bool(rp["school_closed"]), bool(rp["work_closed"])) == tuple(d["truth"])})
            c.decisions.append(dec)

    # ---------------------------------------------------------------------------------------------
    def run(self):
        self.build_dag()
        self.sched.tasks = self.tasks
        t_start = time.time()
        running = 0
        trace_f = open(os.path.join(self.out, "trace.jsonl"), "w")
        metrics_f = open(os.path.join(self.out, "llm_metrics.jsonl"), "w")
        self._scrape("start", metrics_f)
        while not all(t.done for t in self.tasks.values()):
            now = time.time()
            ready = []
            for t in self.tasks.values():
                if not t.dispatched and all(self.tasks[d].done for d in t.deps):
                    if t.ready_time is None:
                        t.ready_time = now
                    t.est_time = self.profiler.predict(t)
                    ready.append(t)
            free = {"gpu": self.pool.free("gpu"), "cpu": self.pool.free("cpu")}
            if self.cfg.get("llm_concurrency", 0) > 0:
                free["llm"] = self.pool.free("llm")
            for task, w in self._llm_fallback(self.sched.assign(ready, free, running), ready, free):
                task.dispatched = True
                task.dispatch_time = time.time()
                self.pool.send(w, task.tid, task.kind, task.build())
                running += 1
            if running == 0:
                raise RuntimeError("deadlock: nothing running and nothing assigned")
            r = self.pool.recv()
            running -= 1
            task = self.tasks[r["tid"]]
            task.done = True
            self._apply(task, r["out"])
            self.profiler.observe(task, r)
            self.sched.on_complete(task, r)
            rec = {"tid": task.tid, "kind": task.kind, "county": task.county, "cycle": task.cycle,
                   "worker": r["wid"], "resource": task.resource,
                   "ready": task.ready_time - t_start, "dispatch": task.dispatch_time - t_start,
                   "start": r["start"] - t_start, "end": r["end"] - t_start,
                   "peak_gpu_bytes": r["peak_gpu_bytes"], "est_s": task.est_time,
                   "priority_s": getattr(task, "priority", None),
                   "assigned_by": getattr(task, "assigned_by", self.sched.name)}
            rec.update({k: v for k, v in (r["out"] or {}).items()
                        if k in ("calib_s", "cf_s", "sim_s", "loss_first", "loss_last") + LLM_TRACE_KEYS})
            rec.update(self.ctx_info.pop(task.tid, {}))
            self.trace.append(rec)
            trace_f.write(json.dumps(rec) + "\n")
            trace_f.flush()
            # end of this cycle's LLM work: snapshot the servers' cache counters
            if task.kind == REGIONAL and all(self.tasks[tid(REGIONAL, task.cycle, g)].done for g in self.counties):
                self._scrape(f"cycle{task.cycle}", metrics_f)
                self._prewarm(task.cycle)
        self._finish_llm(metrics_f, t_start)
        trace_f.close()
        self.profiler.save(self.out)
        self.sched.save(self.out)
        return time.time() - t_start

    def _finish_llm(self, metrics_f, t_start):
        """End of the run: wait for warm-up calls, last cache snapshot, warm-up log, context dump."""
        for th in self.prewarm_threads:
            th.join()
        self._scrape("end", metrics_f)
        metrics_f.close()
        if self.prewarm_log:
            with open(os.path.join(self.out, "prewarm.jsonl"), "w") as fh:
                for r in self.prewarm_log:
                    fh.write(json.dumps({**r, "start": r["start"] - t_start, "end": r["end"] - t_start}) + "\n")
        self.ctx.dump(self.out)
