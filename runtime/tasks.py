"""Task DAG nodes. A task's payload is built in the orchestrator at dispatch time (from results of
its dependencies), then executed by a worker of the matching resource type."""
from dataclasses import dataclass, field
from typing import Callable, Optional

GOV_FORECAST = "GOV_FORECAST"     # GPU: calibration + CF1-4
GOV_DIRECTIVE = "GOV_DIRECTIVE"   # GPU (LLM): CF table -> natural-language directive
REGIONAL = "REGIONAL"             # GPU (LLM): directive -> sim parameters (JSON)
SIM = "SIM"                       # CPU: forward simulation of the county for one period

RESOURCE_OF = {GOV_FORECAST: "gpu", GOV_DIRECTIVE: "gpu", REGIONAL: "gpu", SIM: "cpu"}
LLM_KINDS = (GOV_DIRECTIVE, REGIONAL)


@dataclass
class Task:
    tid: str
    kind: str
    county: Optional[str]
    cycle: int
    deps: list
    build: Callable[[], dict] = field(repr=False, default=None)   # -> payload sent to the worker
    order: int = 0                       # creation order (deterministic tie-break)
    ready_time: Optional[float] = None
    est_time: Optional[float] = None     # profiler estimate (s), refreshed while ready; fixed at dispatch
    dispatched: bool = False
    done: bool = False
    res: Optional[str] = None            # resource override ("llm" with --llm-concurrency)

    @property
    def resource(self):
        return self.res or RESOURCE_OF[self.kind]


def tid(kind, cycle, county=None):
    return f"{kind}:{cycle}:{county or '*'}"
