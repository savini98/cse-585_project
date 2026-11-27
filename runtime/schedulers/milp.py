"""Rolling MILP makespan scheduler for the CPU simulation slots, with an LRCF fallback.

Every time a CPU worker is free and more SIM tasks are ready than there are free workers, the
assignment is recomputed from the current profiler estimates (moving averages, which change after
every finished task):

    p_i  estimated duration of ready (pending) task i            (Task.est_time, from the profiler)
    r_s  estimated remaining time of the task on CPU slot s       (its estimate - time since dispatch,
                                                                    >= 0; 0 for a free slot)
    x_is in {0, 1}: pending task i runs on slot s
    M    time until all running and pending tasks finish

    min M   s.t.   sum_s x_is = 1                  for every pending task i
                   r_s + sum_i p_i x_is <= M       for every CPU slot s

(P||Cmax with slot release times, solved by HiGHS through scipy.optimize.milp.) Only the first task
of each free slot is dispatched now; the rest is re-planned at the next event with new estimates.
Within a slot the order does not change M, so the slot's highest LRCF-priority task goes first. A free
slot the solution leaves empty gets the highest-priority remaining task (moving a task onto an idle
slot cannot raise M), so no worker idles while a task of its type is ready.

The solve is time-bounded (time_limit, default 10 s, --milp-time-limit) and stops early once its
assignment is proven within mip_rel_gap of optimal (default 1 %, --milp-gap; the estimates are only
accurate to ~5-10 %, so a tighter proof buys nothing). The problem is NP-hard, so for many regions the
solver may hit the limit before proving optimality; it then returns the best assignment found so far.
Any assignment the solver returns (optimal or not) is used only if its predicted makespan M is no worse
than that of the LRCF plan from the same estimates (list_makespan); otherwise, or if the solver found no
assignment, or if some estimate is still unknown (cold start), this decision uses LRCF
(runtime/schedulers/lrcf.py). So the MILP can only improve on LRCF's predicted makespan. With no more
ready tasks than free workers every ready task is dispatched at once, so no solve is needed.

GPU tasks use LRCF by default. The makespan objective ignores what a task unlocks: the regional LLM
calls should finish in the order of the CPU simulations they release (LRCF's chain priority), not
all as early as possible, and a solve (10-100 ms) costs about as much as an LLM call (0.15-0.6 s).
With milp_gpu (--milp-gpu) the MILP is also used on the GPUs when every ready GPU task is a
GOV_FORECAST: in strict mode all forecasts feed one global directive step, so finishing them all
early is the right goal there. Any other GPU queue stays on LRCF.

Every solve is logged (milp_solves.csv in the run folder): pending/slot counts, status, solve time,
M, and whether the LRCF fallback was used. Each task's trace record says which rule assigned it.
"""
import heapq
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from ..tasks import GOV_FORECAST
from .lrcf import LRCFScheduler


class MILPScheduler(LRCFScheduler):
    name = "milp"
    milp_gpu = False           # also solve for the GPUs when only forecasts are ready (--milp-gpu)
    time_limit = 10.0          # s per solve; then the best assignment found so far is used (see _solve)
    mip_rel_gap = 0.01         # stop once within 1 % of optimal (estimates are only ~5-10 % accurate)
    clock = staticmethod(time.time)   # same clock as the worker timestamps (replaced in tests)

    def __init__(self):
        super().__init__()
        self.running = {}      # wid -> (task, dispatch time)
        self.solves = []

    # -- rolling decision ----------------------------------------------------------------------------
    def use_milp(self, res, queue, ws):
        if len(queue) <= len(ws):
            return False
        if res == "cpu":
            return True
        # GPU (opt-in): only a pure forecast queue, where finishing all ready tasks early is the right goal
        return self.milp_gpu and all(t.kind == GOV_FORECAST for t in queue)

    def pick(self, res, queue, ws, rank):
        pairs = None
        if self.use_milp(res, queue, ws):
            pairs = self._solve(res, queue, ws, rank)
        if pairs is None:
            pairs = super().pick(res, queue, ws, rank)
        now = self.clock()
        for task, w in pairs:
            self.running[w] = (task, now)
        return pairs

    def on_complete(self, task, result):
        super().on_complete(task, result)
        self.running.pop(result["wid"], None)

    def _solve(self, res, queue, ws, rank):
        now = self.clock()
        busy = [(w, t, t0) for w, (t, t0) in sorted(self.running.items()) if t.resource == res]
        slots = list(ws) + [w for w, _, _ in busy]
        log = {"time": now, "resource": res, "n_pending": len(queue), "n_free": len(ws), "n_busy": len(busy)}
        p = [t.est_time for t in queue]
        r = [0.0] * len(ws) + [None if t.est_time is None else max(t.est_time - (now - t0), 0.0)
                               for _, t, t0 in busy]
        if any(v is None for v in p + r):
            self.solves.append({**log, "status": "no_estimate", "fallback": True})
            return None

        n, S = len(queue), len(slots)
        nv = n * S + 1                                   # x[i, s] at i * S + s, then M
        c = np.zeros(nv)
        c[-1] = 1.0
        A_one = np.zeros((n, nv))
        for i in range(n):
            A_one[i, i * S:(i + 1) * S] = 1.0
        A_load = np.zeros((S, nv))
        for s in range(S):
            A_load[s, s:n * S:S] = p
            A_load[s, -1] = -1.0
        integrality = np.r_[np.ones(n * S), 0]
        ub = np.r_[np.ones(n * S), np.inf]
        t0 = time.time()
        sol = milp(c, integrality=integrality, bounds=Bounds(0, ub),
                   constraints=[LinearConstraint(A_one, 1, 1), LinearConstraint(A_load, -np.inf, -np.array(r))],
                   options={"time_limit": self.time_limit, "mip_rel_gap": self.mip_rel_gap, "disp": False})
        solve_s = time.time() - t0
        x = sol.x[:-1].reshape(n, S) > 0.5 if sol.x is not None else None
        M = max(r[s] + sum(p[i] for i in range(n) if x[i, s]) for s in range(S)) if x is not None else None
        M_lrcf = list_makespan(p, r)                     # LRCF plan (queue order) from the same estimates
        log.update({"solve_s": solve_s, "status": int(sol.status), "optimal": sol.status == 0,
                    "message": sol.message, "M": M, "M_lrcf": M_lrcf,
                    "lower_bound": max(max(p), max(r), (sum(p) + sum(r)) / S)})
        # use the solver's assignment (optimal, or the best found by the time limit) unless it is
        # predicted to be worse than the LRCF plan; no assignment at all -> LRCF
        if M is None or M > M_lrcf + 1e-9:
            self.solves.append({**log, "fallback": True})
            return None
        self.solves.append({**log, "fallback": False})

        pairs, used = [], set()
        for s, w in enumerate(ws):                       # free slots: first = highest priority
            mine = [i for i in range(n) if x[i, s]]
            if mine:
                i = min(mine, key=lambda i: (-rank(queue[i]), queue[i].ready_time, queue[i].order))
                pairs.append((i, w))
                used.add(i)
        left = [i for i in range(n) if i not in used]    # queue is in priority order
        filled = {w for _, w in pairs}
        for w, i in zip([w for w in ws if w not in filled], left):
            pairs.append((i, w))
        for i, _ in pairs:
            queue[i].assigned_by = "milp"
        return [(queue[i], w) for i, w in pairs]

    # -- output --------------------------------------------------------------------------------------
    def save(self, outdir):
        pd.DataFrame(self.solves).to_csv(os.path.join(outdir, "milp_solves.csv"), index=False)


def list_makespan(p, r):
    """Predicted finish time of list scheduling: tasks in the given order (LRCF priority), each to the
    slot that frees first; slots start busy for r_s."""
    free_at = list(r)
    heapq.heapify(free_at)
    for d in p:
        heapq.heappush(free_at, heapq.heappop(free_at) + d)
    return max(free_at)
