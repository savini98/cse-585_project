"""Orchestrator: builds the per-cycle task DAG, dispatches ready tasks through the scheduler to the
worker pool, applies results to county state, and writes the event trace.

Dependencies (per cycle k, county c):
  GOV_FORECAST(k,c)  <- SIM(k-1,c)            [pipelined]   or all SIM(k-1,*) [strict]
  GOV_DIRECTIVE(k,c) <- all GOV_FORECAST(k,*)  (one government decides for all regions together)
  REGIONAL(k,c)      <- GOV_DIRECTIVE(k,c)
  SIM(k,c)           <- REGIONAL(k,c)
"""
import datetime as dt
import json
import os
import time

import numpy as np
import pandas as pd

from .profiler import Profiler
from .tasks import GOV_DIRECTIVE, GOV_FORECAST, REGIONAL, SIM, Task, tid

DAY0 = dt.date(2020, 10, 12)          # simulation day 0 (start of the 14-day burn-in)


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
        os.makedirs(os.path.join(outdir, "ckpt"), exist_ok=True)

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
        for k in range(self.cfg["cycles"]):
            for kind in (GOV_FORECAST, GOV_DIRECTIVE, REGIONAL, SIM):
                for f in F:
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
            return {"fips": f, "name": self.names.get(f, f), "n_agents": c.n_agents,
                    "cf": self.forecasts[(k, f)]["cf"], "horizon": cfg["forecast_days"],
                    "rank": ranked.index(f) + 1, "n_regions": len(ranked),
                    "date": str(DAY0 + dt.timedelta(days=self.day_t(k)))}

        def regional():
            t = self.day_t(k)
            prev = (self.regional[(k - 1, f)]["params"] if k > 0 else self.factual_closures(f, t))
            last = sum(c.world_cases.get(d, 0.0) for d in range(t - 7, t))
            sc = {s: v for s, v in c.stage_counts[-1].items() if s != "t"}
            return {"fips": f, "directive": self.directives[(k, f)]["directive"], "stage_counts": sc,
                    "last_week_cases": last, "previous": prev}

        def sim():
            t = self.day_t(k)
            p = self.regional[(k, f)]["params"]
            return {"fips": f, "truth_params": c.truth_params.tolist(), "ckpt_in": c.ckpt_path, "t": t,
                    "period": cfg["period"], "school_closed": p["school_closed"], "work_closed": p["work_closed"],
                    "ckpt_out": os.path.join(self.out, "ckpt", f"{f}_t{t + cfg['period']}.pt"),
                    "n_worlds": cfg["n_worlds"]}

        return {GOV_FORECAST: gov_forecast, GOV_DIRECTIVE: gov_directive, REGIONAL: regional, SIM: sim}[kind]

    def _apply(self, task, out):
        k, f, c = task.cycle, task.county, self.counties[task.county]
        if task.kind == GOV_FORECAST:
            self.forecasts[(k, f)] = out
            c.gov_params = np.array(out["params"])
        elif task.kind == GOV_DIRECTIVE:
            self.directives[(k, f)] = out
        elif task.kind == REGIONAL:
            self.regional[(k, f)] = out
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
            from .forecaster import CF_LEVERS
            from .gov_agent import rule_choice
            rp = self.regional[(k, f)]["params"]
            rule_cf = rule_choice(self.forecasts[(k, f)]["cf"], c.n_agents, self.cfg["gov_tol"])
            agent_cf = {v: kk for kk, v in CF_LEVERS.items()}[(int(rp["school_closed"]), int(rp["work_closed"]))]
            c.decisions.append({"cycle": k, "t": self.day_t(k), **rp, "rule_cf": rule_cf, "agent_cf": agent_cf,
                                "consistent": rule_cf == agent_cf,
                                "fallback": self.regional[(k, f)]["fallback"],
                                "directive": self.directives[(k, f)]["directive"],
                                "cf_totals": {cf: v["total_mean"] for cf, v in self.forecasts[(k, f)]["cf"].items()}})

    # ---------------------------------------------------------------------------------------------
    def run(self):
        self.build_dag()
        self.sched.tasks = self.tasks
        t_start = time.time()
        running = 0
        trace_f = open(os.path.join(self.out, "trace.jsonl"), "w")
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
            for task, w in self.sched.assign(ready, free, running):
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
                        if k in ("calib_s", "cf_s", "sim_s", "llm_s", "prompt_tokens", "completion_tokens",
                                 "loss_first", "loss_last", "fallback", "attempts")})
            self.trace.append(rec)
            trace_f.write(json.dumps(rec) + "\n")
            trace_f.flush()
        trace_f.close()
        self.profiler.save(self.out)
        self.sched.save(self.out)
        return time.time() - t_start
