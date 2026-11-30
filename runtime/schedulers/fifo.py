"""Baseline 1: FIFO per resource type. The task that became ready first gets the first free worker
of its type (ties broken by a random county order, fixed per run by --seed); no task-time knowledge,
no reordering."""
import numpy as np

from .base import Scheduler


class FIFOScheduler(Scheduler):
    name = "fifo"
    seed = 42              # set from --seed by run_runtime.py

    def __init__(self):
        self.pos = None    # county -> position in the random order

    def assign(self, ready, free, busy_count):
        if self.pos is None:
            counties = sorted({t.county for t in self.tasks.values()})
            perm = np.random.default_rng(self.seed).permutation(len(counties))
            self.pos = {c: int(i) for c, i in zip(counties, perm)}
        out = []
        for res in free:                       # "gpu", "cpu" (and "llm" with --llm-concurrency)
            ws = list(free[res])
            queue = sorted((t for t in ready if t.resource == res),
                           key=lambda t: (t.ready_time, self.pos[t.county], t.order))
            for task, w in zip(queue, ws):
                out.append((task, w))
        return out

    llm_resource = True                        # hands out the "llm" workers itself (--llm-concurrency)
