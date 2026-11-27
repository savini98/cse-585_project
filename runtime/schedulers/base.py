"""Scheduler interface: given the ready tasks and the free workers, decide which task runs where."""


class Scheduler:
    name = "base"
    profiler = None        # runtime.profiler.Profiler, set by the Orchestrator; ready tasks carry est_time
    tasks = None           # tid -> Task, the full DAG of the run, set by the Orchestrator before run

    def assign(self, ready, free, busy_count):
        """ready: list[Task] (dependencies met, not dispatched); free: {"gpu": [wid], "cpu": [wid]};
        busy_count: number of tasks currently running. Returns list[(Task, wid)]."""
        raise NotImplementedError

    def on_complete(self, task, result):
        """Hook for profiling-based strategies (moving-average task times)."""

    def save(self, outdir):
        """Hook: write strategy-specific logs to the run folder at the end of the run."""

    def close(self):
        """Hook: stop helper processes (called by run_runtime.py at the end, also after an error)."""
