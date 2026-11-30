"""Baseline 1: FIFO per resource type. The task that became ready first gets the first free worker
of its type (ties broken by creation order); no task-time knowledge, no reordering."""
from .base import Scheduler


class FIFOScheduler(Scheduler):
    name = "fifo"

    def assign(self, ready, free, busy_count):
        out = []
        for res in free:                       # "gpu", "cpu" (and "llm" with --llm-concurrency)
            ws = list(free[res])
            queue = sorted((t for t in ready if t.resource == res), key=lambda t: (t.ready_time, t.order))
            for task, w in zip(queue, ws):
                out.append((task, w))
        return out

    llm_resource = True                        # hands out the "llm" workers itself (--llm-concurrency)
