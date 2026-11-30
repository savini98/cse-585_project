"""Longest-remaining-chain-first (LRCF) list scheduling with profiled task times.

Whenever workers of a resource type are free, the ready tasks of that type are ranked by priority
(longest first) and handed out in that order to the free workers ordered by when they were freed
(the worker that became free first gets the longest task). Busy workers are never preempted and no
worker is held idle while a task of its type is ready.

Priority of a task = its estimated time + the longest estimated chain of tasks that depend on it,
to the end of the run (critical-path rank over the task DAG):
    rank(t) = est(t) + max(rank(s) for s in successors(t), default 0)
Estimates come from the profiler (runtime/profiler.py: EMA per simulated day per county and stage).
In strict mode this orders each stage as follows:
  - GOV_FORECAST: every forecast feeds the same global directive step, so the order is by forecast
    time (longest processing time first on the GPUs).
  - GOV_DIRECTIVE / REGIONAL: by directive + regional + SIM of the county, so the county with the
    longest CPU simulation gets its LLM calls first and its SIM starts first.
  - SIM: every SIM feeds the next cycle's forecasts, so the order is by SIM time (LPT on the CPUs).
In pipelined mode a county's chain runs through its own next-cycle tasks.

Tasks with no estimate yet (nothing comparable observed) count as 0, and ties are broken by ready
time and creation order, so with no profile at all the schedule equals FIFO.

LPTScheduler ("lpt") is the same without the chain: priority = the task's own estimated time.
"""
import math

from .base import Scheduler


class LRCFScheduler(Scheduler):
    name = "lrcf"
    use_chain = True

    def __init__(self):
        self.freed_at = {}         # wid -> time (s, epoch) the worker last finished a task
        self._succ = None

    # -- DAG -----------------------------------------------------------------------------------------
    def _successors(self):
        if self._succ is None:
            succ = {t: [] for t in self.tasks}
            for task in self.tasks.values():
                for d in task.deps:
                    succ[d].append(task.tid)
            self._succ = succ
        return self._succ

    def _est(self, task):
        if task.est_time is not None:            # ready tasks: set by the orchestrator
            return task.est_time
        e = self.profiler.predict(task) if self.profiler is not None else None
        return 0.0 if e is None else e

    def ranker(self):
        """rank(task) in seconds, memoised for one scheduling decision."""
        memo = {}
        succ = self._successors() if self.use_chain else None

        def rank(task):
            r = memo.get(task.tid)
            if r is None:
                r = self._est(task)
                if self.use_chain:
                    r += max((rank(self.tasks[s]) for s in succ[task.tid]), default=0.0)
                memo[task.tid] = r
            return r
        return rank

    # -- scheduling ----------------------------------------------------------------------------------
    def assign(self, ready, free, busy_count):
        rank = self.ranker()
        out = []
        for res in ("gpu", "cpu"):
            # freed first -> first; never-used workers first, in pool order
            ws = [w for _, _, w in sorted((self.freed_at.get(w, -math.inf), i, w) for i, w in enumerate(free[res]))]
            queue = sorted((t for t in ready if t.resource == res),
                           key=lambda t: (-rank(t), t.ready_time, t.order))
            if not ws or not queue:
                continue
            for task, w in self.pick(res, queue, ws, rank):
                task.priority = rank(task)
                out.append((task, w))
        return out

    def pick(self, res, queue, ws, rank):
        """(task, worker) pairs for one resource type. queue: ready tasks, longest chain first;
        ws: free workers, freed first."""
        pairs = list(zip(queue, ws))
        for task, _ in pairs:
            task.assigned_by = "lrcf" if self.use_chain else "lpt"
        return pairs

    def on_complete(self, task, result):
        self.freed_at[result["wid"]] = result["end"]


class LPTScheduler(LRCFScheduler):
    """Longest processing time first: priority = the task's own estimated time (no chain)."""
    name = "lpt"
    use_chain = False
