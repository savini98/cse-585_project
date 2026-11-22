"""Scheduler interface: given the ready tasks and the free workers, decide which task runs where."""


class Scheduler:
    name = "base"

    def assign(self, ready, free, busy_count):
        """ready: list[Task] (dependencies met, not dispatched); free: {"gpu": [wid], "cpu": [wid]};
        busy_count: number of tasks currently running. Returns list[(Task, wid)]."""
        raise NotImplementedError

    def on_complete(self, task, result):
        """Hook for profiling-based strategies (moving-average task times)."""
