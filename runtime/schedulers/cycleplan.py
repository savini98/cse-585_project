"""Whole-cycle plan scheduler ("cycleplan"): plan one week's simulations and the next week's forecasts
together, solved in the background before the barrier.

The barrier of week k is the moment all forecasts of week k are done (the instructions need all of
them). From there to the next barrier every county runs
    instruction (GPU, short) -> county agent (GPU, short) -> simulation (CPU) -> next forecast (GPU)
One MILP plans the simulations of week k and the forecasts of week k+1 together and minimises the
time until the last of them ends. The two short language-model steps are not planned one by one:
they run first on the GPUs, in the planned order of their county's simulation, and the plan counts
their estimated time as a delay. In the last week there is no next forecast; the plan covers the
simulations only.

When the plan is solved
- Early: as soon as every forecast of week k has started (none left waiting), the plan of week k is
  solved as if the barrier were now (all workers free, all language-model steps still to do). The
  solve runs in a separate process while the last forecasts finish, so the plan is usually ready at
  the barrier. Time limit = min(plan_time_limit, estimated time until the barrier - margin), at
  least min_time_limit.
- At the barrier, only if no early plan was possible (e.g. missing estimates): solve then, with
  resolve_time_limit.
- Re-solve, with resolve_time_limit, from the live state, when a simulation of week k or a forecast
  of week k+1 finishes more than `surprise` (20 %) away from its estimate.
The main loop never waits for a solve: until a plan is ready, and for every task no plan covers (the
forecasts of week 0), the LRCF rule decides (runtime/schedulers/lrcf.py). A solve that finds no
assignment leaves the decisions to LRCF.

Model (two-stage flexible flow shop on identical workers, big-M disjunctive form)
    s_o  start of op o (simulation or forecast),  p_o its estimated time (profiler)
    y_om = 1 if op o runs on worker m of its type,  z_ab = 1 if a before b (same type)
    min C + eps * sum_o s_o                      (eps: start everything as early as possible)
    sum_m y_om = 1
    s_o >= release_o                             (language-model steps / running simulation)
    s_o >= r_m - H (1 - y_om)                    (worker m busy until r_m)
    s_f >= s_s + p_s                             (forecast after its county's simulation)
    same worker m: s_b >= s_a + p_a - H (1 - z_ab) - H (2 - y_am - y_bm), and the reverse
    C >= s_o + p_o
The solver (HiGHS via scipy) usually stops at the time limit with a good assignment but a weak proof
(the big-M bound is loose); the assignment is used anyway. Only the planned order is used for
dispatching: when a worker is free it takes the ready task planned to start first.

Every solve is logged (plan_solves.csv): week, early or not, size, time limit, solve time, status,
planned C, gap. Each task's trace record says "plan" or "lrcf".
"""
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ..tasks import GOV_DIRECTIVE, GOV_FORECAST, REGIONAL, SIM, tid
from .lrcf import LRCFScheduler

LANG = (GOV_DIRECTIVE, REGIONAL)


class CyclePlanScheduler(LRCFScheduler):
    name = "cycleplan"
    plan_time_limit = 20.0     # s, most an early solve may take (--plan-time-limit)
    min_time_limit = 1.0       # s, least an early solve gets
    margin = 2.0               # s, an early solve should end this long before the estimated barrier
    resolve_time_limit = 2.0   # s, barrier solves and re-solves (--plan-resolve-limit)
    mip_rel_gap = 0.01         # stop once proven within 1 % (rarely reached; --milp-gap)
    surprise = 0.2             # re-solve when a planned task's time is off its estimate by > 20 %
    background = True          # solve in a separate process; False = solve inline (replay tests)
    charge_solve = True        # inline only: a plan is usable `solve time` after its solve started
    clock = staticmethod(time.time)

    def __init__(self):
        super().__init__()
        self.running = {}          # wid -> (task, dispatch time)
        self.workers = {"gpu": set(), "cpu": set()}
        self.plan = {}             # tid -> planned start (only the order is used)
        self.solved = set()        # weeks with a plan solved or being solved
        self.jobs = []             # solves in flight: dict(week, early, future | result, usable_at, log)
        self.need_resolve = False
        self.solves = []
        self._pool = None
        self.broken = False        # the solver process failed: no more solves, LRCF decides

    # -- background process --------------------------------------------------------------------------
    def _executor(self):
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            self._pool.submit(int, 0)              # start the process (imports scipy) right away
        return self._pool

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    # -- helpers -------------------------------------------------------------------------------------
    def n_cycles(self):
        return 1 + max(t.cycle for t in self.tasks.values())

    def counties(self):
        return sorted({t.county for t in self.tasks.values()})

    def est(self, t):
        return t.est_time if t.est_time is not None else self.profiler.predict(t)

    def left(self, t, now):
        """Estimated time left of a dispatched, unfinished task (0 if done or unknown)."""
        if t.done:
            return 0.0
        for rt, t0 in self.running.values():
            if rt.tid == t.tid:
                return max((self.est(t) or 0.0) - (now - t0), 0.0)
        return 0.0

    def barrier_cycle(self):
        """Smallest week whose forecasts are all done but whose simulations are not."""
        for k in range(self.n_cycles()):
            ts = [t for t in self.tasks.values() if t.cycle == k]
            if all(t.done for t in ts if t.kind == GOV_FORECAST) and not all(t.done for t in ts if t.kind == SIM):
                return k
        return None

    # -- build the problem of week k (main process, cheap) -------------------------------------------
    def build(self, k, now, early):
        """ops + worker release times for week k, or None if an estimate is missing. early: plan as
        if the barrier were now (all workers free, every language-model step of week k to do)."""
        T = self.tasks
        ops, idx, lang_left, sim_left = [], {}, 0.0, {}
        for f in self.counties():
            lang = 0.0
            for kind in LANG:
                t = T[tid(kind, k, f)]
                if t.done:
                    continue
                e = self.est(t) or 0.0
                if t.dispatched and not early:
                    lang += self.left(t, now)
                else:
                    lang += e
                    lang_left += e
            s = T[tid(SIM, k, f)]
            if s.dispatched and not early:
                sim_left[s.tid] = self.left(s, now)
                continue
            e = self.est(s)
            if e is None:
                return None
            idx[s.tid] = len(ops)
            ops.append({"tid": s.tid, "res": "cpu", "p": e, "rel": lang, "after": []})
        if k + 1 < self.n_cycles():
            for f in self.counties():
                t = T[tid(GOV_FORECAST, k + 1, f)]
                if t.dispatched:
                    continue
                e = self.est(t)
                if e is None:
                    return None
                rel = max([sim_left[d] for d in t.deps if d in sim_left] + [0.0])
                ops.append({"tid": t.tid, "res": "gpu", "p": e, "rel": rel,
                            "after": [idx[d] for d in t.deps if d in idx]})
        machines = {}
        for res in ("gpu", "cpu"):
            r = []
            for w in sorted(self.workers[res]):
                if w in self.running and not early:
                    rt, t0 = self.running[w]
                    r.append(max((self.est(rt) or 0.0) - (now - t0), 0.0))
                else:
                    r.append(0.0)
            if res == "gpu":                     # language-model steps go first on the GPUs
                r = [x + lang_left / max(len(r), 1) for x in r]
            machines[res] = r
        return {"ops": ops, "machines": machines}

    def early_limit(self, k, now):
        """Time limit of an early solve: the estimated time until the barrier minus the margin."""
        left = max([self.left(t, now) for t in self.tasks.values()
                    if t.cycle == k and t.kind == GOV_FORECAST and not t.done] + [0.0])
        return min(self.plan_time_limit, max(self.min_time_limit, left - self.margin))

    def start(self, k, now, early):
        if self.broken:
            return
        prob = self.build(k, now, early)
        log = {"time": now, "week": k, "early": early}
        if prob is None:
            self.solves.append({**log, "status": "no_estimate"})
            return
        limit = self.early_limit(k, now) if early else self.resolve_time_limit
        log.update({"n_ops": len(prob["ops"]), "time_limit": limit})
        self.solved.add(k)
        job = {"week": k, "early": early, "ops": prob["ops"], "log": log}
        if self.background:
            try:
                job["future"] = self._executor().submit(solve_plan, prob, limit, self.mip_rel_gap)
            except Exception as e:                     # solver process gone: LRCF decides from now on
                self.solves.append({**log, "status": "error", "message": repr(e)})
                self.solved.add(k)
                self.close()
                self.broken = True
                return
        else:
            job["result"] = solve_plan(prob, limit, self.mip_rel_gap)
            job["usable_at"] = now + (job["result"]["solve_s"] if self.charge_solve else 0.0)
        self.jobs.append(job)

    def collect(self, now):
        """Adopt every finished solve."""
        for job in list(self.jobs):
            if self.background:
                if not job["future"].done():
                    continue
                try:
                    res = job["future"].result()
                except Exception as e:                 # solver process failed: LRCF decides
                    res = {"status": "error", "message": repr(e), "starts": None}
            elif now < job["usable_at"]:
                continue
            else:
                res = job["result"]
            self.jobs.remove(job)
            self.solves.append({**job["log"], "adopted": now, **{k: v for k, v in res.items() if k != "starts"}})
            if res.get("starts") is None:
                self.solved.discard(job["week"])       # no assignment: allow a solve at the barrier
                continue
            k = job["week"]
            for op, s in zip(job["ops"], res["starts"]):
                self.plan[op["tid"]] = s
            for f in self.counties():                  # language steps follow their simulation
                key = self.plan.get(tid(SIM, k, f), -1.0)
                for kind in LANG:
                    self.plan[tid(kind, k, f)] = key

    # -- decisions -----------------------------------------------------------------------------------
    def assign(self, ready, free, busy_count):
        for res in ("gpu", "cpu"):
            self.workers[res].update(free[res])
        if self.background and not self.broken:
            self._executor()
        now = self.clock()
        self.collect(now)
        kb = self.barrier_cycle()
        busy_week = {j["week"] for j in self.jobs}
        if kb is not None and ((kb not in self.solved) or self.need_resolve) and kb not in busy_week:
            self.need_resolve = False
            self.start(kb, now, early=False)
            self.collect(now)

        rank = self.ranker()
        out = []
        for res in ("gpu", "cpu"):
            ws = list(free[res])
            q = [t for t in ready if t.resource == res]
            if not ws or not q:
                continue

            def key(t):
                if t.tid in self.plan:
                    return (0, 0 if t.kind in LANG else 1, self.plan[t.tid], t.order)
                return (1, 0, -rank(t), t.order)
            q.sort(key=key)
            for t, w in zip(q, ws):
                t.assigned_by = "plan" if t.tid in self.plan else "lrcf"
                t.priority = rank(t)
                self.running[w] = (t, now)
                out.append((t, w))
        self.check_early(now, {t.tid for t, _ in out})
        return out

    def check_early(self, now, sent):
        """Start week k's solve once all of its forecasts have started (none left waiting)."""
        for k in range(self.n_cycles()):
            fc = [t for t in self.tasks.values() if t.cycle == k and t.kind == GOV_FORECAST]
            if k not in self.solved and all(t.dispatched or t.tid in sent for t in fc) \
                    and not all(t.done for t in fc):
                self.start(k, now, early=True)

    def on_complete(self, task, result):
        super().on_complete(task, result)
        self.running.pop(result["wid"], None)
        # surprises count only for tasks the plan in use schedules: the barrier week's simulations
        # and the next week's forecasts
        kb = self.barrier_cycle()
        planned = kb is not None and ((task.kind == SIM and task.cycle == kb) or
                                      (task.kind == GOV_FORECAST and task.cycle == kb + 1))
        if planned and task.est_time:
            actual = result["end"] - result["start"]
            if abs(actual - task.est_time) > self.surprise * task.est_time:
                self.need_resolve = True

    def save(self, outdir):
        pd.DataFrame(self.solves).to_csv(os.path.join(outdir, "plan_solves.csv"), index=False)
        self.close()


def solve_plan(prob, time_limit, mip_rel_gap):
    """Solve one week's plan (runs in the solver process). Returns planned starts (None if the solver
    found no assignment), status, solve time, planned C, gap."""
    ops, machines = prob["ops"], prob["machines"]
    n = len(ops)
    if n == 0:
        return {"status": "empty", "starts": [], "solve_s": 0.0}
    n_m = {res: len(r) for res, r in machines.items()}
    nv = n
    y = {}
    for o, op in enumerate(ops):
        for m in range(n_m[op["res"]]):
            y[(o, m)] = nv
            nv += 1
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if ops[a]["res"] == ops[b]["res"]]
    z = {}
    for pr in pairs:
        z[pr] = nv
        nv += 1
    C = nv
    nv += 1
    H = max([op["rel"] for op in ops] + [x for r in machines.values() for x in r]) + sum(op["p"] for op in ops)

    rows, lo = [], []

    def ge(coefs, bound):                     # sum coefs * x >= bound
        rows.append(coefs)
        lo.append(bound)

    eq_rows = []
    for o, op in enumerate(ops):
        eq_rows.append({y[(o, m)]: 1.0 for m in range(n_m[op["res"]])})
        for m, rm in enumerate(machines[op["res"]]):
            if rm > 0:
                ge({o: 1.0, y[(o, m)]: -H}, rm - H)                       # s_o >= r_m - H(1 - y_om)
        for a in op["after"]:
            ge({o: 1.0, a: -1.0}, ops[a]["p"])                             # s_o >= s_a + p_a
        ge({C: 1.0, o: -1.0}, op["p"])                                     # C >= s_o + p_o
    for (a, b) in pairs:
        for m in range(n_m[ops[a]["res"]]):
            ya, yb = y[(a, m)], y[(b, m)]
            ge({b: 1.0, a: -1.0, z[(a, b)]: -H, ya: -H, yb: -H}, ops[a]["p"] - 3 * H)   # a before b
            ge({a: 1.0, b: -1.0, z[(a, b)]: H, ya: -H, yb: -H}, ops[b]["p"] - 2 * H)    # b before a

    def matrix(rs):
        A = lil_matrix((len(rs), nv))
        for i, coefs in enumerate(rs):
            for j, v in coefs.items():
                A[i, j] += v
        return A.tocsr()

    c = np.zeros(nv)
    c[C] = 1.0
    c[:n] = 0.01 / n
    lb = np.zeros(nv)
    lb[:n] = [op["rel"] for op in ops]
    ub = np.full(nv, np.inf)
    ub[n:C] = 1.0
    integrality = np.zeros(nv)
    integrality[n:C] = 1
    t0 = time.time()
    sol = milp(c, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=[LinearConstraint(matrix(rows), lo, np.inf),
                            LinearConstraint(matrix(eq_rows), 1, 1)],
               options={"time_limit": time_limit, "mip_rel_gap": mip_rel_gap, "disp": False})
    out = {"status": int(sol.status), "message": sol.message, "solve_s": time.time() - t0,
           "n_vars": nv, "n_rows": len(rows) + len(eq_rows), "gap": getattr(sol, "mip_gap", None),
           "starts": None, "C": None}
    if sol.x is not None:
        out["starts"] = [float(v) for v in sol.x[:n]]
        out["C"] = float(sol.x[C])
    return out
