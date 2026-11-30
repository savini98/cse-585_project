"""Online task-time profiler: an exponential moving average (EMA) of each region's wall time per
simulated day, per stage, learned from completed tasks while the runtime runs.

Cost model per county c (seconds of wall time on the worker):

  GOV_FORECAST (GPU)  rate[c, calib] * epochs * t                (calibration re-simulates days [0, t)
                    + rate[c, cf]    * n_cf * iters * horizon      each epoch, fwd + bwd; CF runs are
                    + overhead[c, GOV_FORECAST]                     no-grad forward runs)
  SIM          (CPU)  rate[c, sim]   * n_worlds * period
                    + overhead[c, SIM]
  GOV_DIRECTIVE, REGIONAL (GPU, LLM): no day scaling, overhead[c, kind] = EMA of the task wall time.

A "day" is one simulated day of one run: one calibration epoch, one CF run, or one world. Dividing by
these units keeps the rates comparable across cycles (calibration grows with t) and settings (epochs,
worlds, period). The rate for a component comes from the timer inside the task (calib_s, cf_s, sim_s);
the overhead is the rest of the task's wall time (checkpoint load/save, setup).

Each EMA starts at its first observation, then  ema <- alpha * x + (1 - alpha) * ema.
Before a county has been observed, its estimate falls back to the mean over the counties seen so far
(scaled by agent count for the CPU SIM, whose cost grows with county size; GPU forecast time barely
depends on size). With nothing observed at all, predict() returns None. A profile saved by an earlier
run can warm-start the estimates (load()).

The profiler only observes; it never changes what runs. Schedulers read Task.est_time (set by the
orchestrator from predict() when a task is ready) or query the profiler directly.
"""
import json
import os

import pandas as pd

from .tasks import GOV_FORECAST, RESOURCE_OF, SIM

N_CF = 4                                   # CF1-4 per forecast (Forecaster.counterfactuals default)
COMPONENTS = {GOV_FORECAST: ("calib", "cf"), SIM: ("sim",)}
COMPONENT_RESOURCE = {"calib": "gpu", "cf": "gpu", "sim": "cpu"}
SCALE_BY_AGENTS = {"sim"}                  # cold-start fallback scales these rates by county size


class EMA:
    __slots__ = ("alpha", "value", "n", "last")

    def __init__(self, alpha, value=None, n=0, last=None):
        self.alpha, self.value, self.n, self.last = alpha, value, n, last

    def update(self, x):
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        self.n += 1
        self.last = x
        return self.value

    def to_dict(self):
        return {"value": self.value, "n": self.n, "last": self.last}


class Profiler:
    def __init__(self, cfg, alpha=0.5, n_agents=None):
        assert 0 < alpha <= 1, alpha
        self.cfg = cfg
        self.alpha = alpha
        self.n_agents = dict(n_agents or {})
        self.rate = {}                     # (county, component) -> EMA of seconds per day
        self.overhead = {}                 # (county, kind) -> EMA of seconds per task
        self.history = []                  # one row per observation

    # -- work units --------------------------------------------------------------------------------
    def day_t(self, cycle):
        return self.cfg["first_day"] + cycle * self.cfg["period"]

    def planned_days(self, task):
        """{component: days} a task will simulate, from the run config (before it runs)."""
        cfg, t = self.cfg, self.day_t(task.cycle)
        if task.kind == GOV_FORECAST:
            return {"calib": cfg["epochs"] * t, "cf": N_CF * cfg["cf_iters"] * cfg["forecast_days"]}
        if task.kind == SIM:
            return {"sim": cfg["n_worlds"] * cfg["period"]}
        return {}

    def observed_days(self, task, out):
        """{component: (days, seconds)} a finished task actually simulated (horizon/period as clipped
        at the end of the simulation, and the sub-timers measured inside the task)."""
        t = self.day_t(task.cycle)
        if task.kind == GOV_FORECAST:
            return {"calib": (out["epochs"] * t, out["calib_s"]),
                    "cf": (len(out["cf"]) * out["iters"] * out["horizon"], out["cf_s"])}
        if task.kind == SIM:
            return {"sim": (out["n_worlds"] * (out["t_end"] - t), out["sim_s"])}
        return {}

    # -- learning ----------------------------------------------------------------------------------
    def observe(self, task, result):
        """Update the EMAs from a finished task (`result` as returned by ResourcePool.recv)."""
        c, kind = task.county, task.kind
        wall = result["end"] - result["start"]
        base = {"cycle": task.cycle, "county": c, "kind": kind, "resource": task.resource,
                "worker": result["wid"], "est_s": getattr(task, "est_time", None), "wall_s": wall}
        covered = 0.0
        for comp, (days, sec) in self.observed_days(task, result["out"] or {}).items():
            covered += sec
            if days <= 0:
                continue
            ema = self.rate.setdefault((c, comp), EMA(self.alpha))
            ema.update(sec / days)
            self.history.append({**base, "component": comp, "days": days, "seconds": sec,
                                 "obs": sec / days, "ema": ema.value})
        oh = max(wall - covered, 0.0)
        ema = self.overhead.setdefault((c, kind), EMA(self.alpha))
        ema.update(oh)
        self.history.append({**base, "component": "overhead", "days": None, "seconds": oh,
                             "obs": oh, "ema": ema.value})

    # -- estimates ---------------------------------------------------------------------------------
    def rate_of(self, county, comp):
        """EMA seconds per simulated day for (county, component); cold-start fallback, else None."""
        e = self.rate.get((county, comp))
        if e is not None:
            return e.value
        seen = {c: e.value for (c, k), e in self.rate.items() if k == comp}
        if not seen:
            return None
        if comp in SCALE_BY_AGENTS and county in self.n_agents and all(c in self.n_agents for c in seen):
            per_agent = sum(v / self.n_agents[c] for c, v in seen.items()) / len(seen)
            return per_agent * self.n_agents[county]
        return sum(seen.values()) / len(seen)

    def overhead_of(self, county, kind):
        e = self.overhead.get((county, kind))
        if e is not None:
            return e.value
        seen = [e.value for (c, k), e in self.overhead.items() if k == kind]
        return sum(seen) / len(seen) if seen else None

    def predict(self, task):
        """Estimated wall seconds of `task`, or None if nothing comparable has been observed."""
        total = 0.0
        days = self.planned_days(task)
        for comp, d in days.items():
            r = self.rate_of(task.county, comp)
            if r is None:
                return None
            total += r * d
        oh = self.overhead_of(task.county, task.kind)
        if oh is None:
            if not days:
                return None
            oh = 0.0
        return total + oh

    def per_day(self, county):
        """Current per-day rates for one region: GPU calibration (s per epoch-day), GPU CF
        (s per run-day), CPU SIM (s per world-day); None where not yet known."""
        return {f"{COMPONENT_RESOURCE[comp]}_{comp}_s_per_day": self.rate_of(county, comp)
                for comp in COMPONENT_RESOURCE}

    # -- persistence -------------------------------------------------------------------------------
    def table(self):
        rows = [{"county": c, "component": comp, "resource": COMPONENT_RESOURCE[comp],
                 "unit": "s/day", **e.to_dict()} for (c, comp), e in sorted(self.rate.items())]
        rows += [{"county": c, "component": f"overhead:{kind}", "resource": RESOURCE_OF[kind],
                  "unit": "s/task", **e.to_dict()} for (c, kind), e in sorted(self.overhead.items())]
        return pd.DataFrame(rows)

    def save(self, outdir):
        """profile.json (final EMAs; loadable by load()) and profile_history.csv (every update)."""
        state = {"alpha": self.alpha,
                 "rate": {f"{c}|{k}": e.to_dict() for (c, k), e in sorted(self.rate.items())},
                 "overhead": {f"{c}|{k}": e.to_dict() for (c, k), e in sorted(self.overhead.items())}}
        json.dump(state, open(os.path.join(outdir, "profile.json"), "w"), indent=2)
        pd.DataFrame(self.history).to_csv(os.path.join(outdir, "profile_history.csv"), index=False)

    def load(self, path):
        """Warm-start the EMAs from a profile.json written by an earlier run (this run's alpha)."""
        state = json.load(open(path))
        for name, store in (("rate", self.rate), ("overhead", self.overhead)):
            for key, d in state[name].items():
                c, k = key.split("|", 1)
                store[(c, k)] = EMA(self.alpha, d["value"], d["n"], d["last"])
        return self
