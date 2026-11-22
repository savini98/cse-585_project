"""Baseline 0: one task at a time in the whole system, in creation order (no concurrency at all)."""
from .base import Scheduler


class SequentialScheduler(Scheduler):
    name = "sequential"

    def assign(self, ready, free, busy_count):
        if busy_count or not ready:
            return []
        task = min(ready, key=lambda t: t.order)
        ws = free[task.resource]
        return [(task, ws[0])] if ws else []
