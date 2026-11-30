"""Per-county conversation threads. One thread per (county, role); role is "gov" (the government's
conversation about this county) or "regional" (the county's own agent).

A cycle appends one Turn: the user message sent that cycle and the assistant reply. Turns that a
policy compacts move from `turns` to `folded`; the thread's `summary` then describes all folded turns.
The store is owned by the orchestrator (workers are stateless) and dumped to the run folder.
"""
import json
import os
from dataclasses import asdict, dataclass, field


@dataclass
class Turn:
    cycle: int
    user: str
    assistant: str
    meta: dict = field(default_factory=dict)
    tokens: int = 0                   # estimated at append time (user + reply + template overhead)


@dataclass
class Thread:
    fips: str
    role: str
    turns: list = field(default_factory=list)       # live turns, oldest first
    folded: list = field(default_factory=list)      # turns compacted into the summary, oldest first
    summary: str = None
    compactions: list = field(default_factory=list)
    stubs: dict = field(default_factory=dict)       # cycle -> stub text replacing that turn's user message

    def find(self, cycle):
        for t in reversed(self.turns):
            if t.cycle == cycle:
                return t
        for t in reversed(self.folded):
            if t.cycle == cycle:
                return t
        return None


class ContextStore:
    def __init__(self):
        self.threads = {}

    def thread(self, fips, role):
        key = (fips, role)
        if key not in self.threads:
            self.threads[key] = Thread(fips, role)
        return self.threads[key]

    def counties(self):
        return sorted({f for f, _ in self.threads})

    def dump(self, outdir):
        """context_<fips>.json: per role, the summary, live turns, folded turns and compaction log."""
        for fips in self.counties():
            d = {}
            for (f, role), th in self.threads.items():
                if f == fips:
                    d[role] = {"summary": th.summary, "turns": [asdict(t) for t in th.turns],
                               "folded": [asdict(t) for t in th.folded], "compactions": th.compactions,
                               "stubs": {str(k): v for k, v in th.stubs.items()}}
            with open(os.path.join(outdir, f"context_{fips}.json"), "w") as fh:
                json.dump(d, fh, indent=2)
