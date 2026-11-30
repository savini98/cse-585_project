"""Every scheduling strategy with the context/KV features, on the fake pool (no GPU, no torch).

CLAUDE.md: epidemic outputs must be identical across strategies for the same seed. This must hold in
strict and pipelined mode, for each context setting: stateless prompts, chunked history with KV hints
and idle-time prewarm, and LLM tasks on their own threads (--llm-concurrency).

The strategies are whatever runtime.schedulers.STRATEGIES holds, so a merged scheduling branch is
covered without changes here. `GpuCpuOnly` stands for a strategy written for GPU and CPU workers only
(longest-first by creation order, no `llm_resource`): with --llm-concurrency the orchestrator then
hands the LLM tasks to the LLM threads itself.
"""
import pytest

from runtime.schedulers import STRATEGIES
from runtime.schedulers.base import Scheduler
from test_runtime_context import COUNTIES, FakeLLMPool, _run


class GpuCpuOnly(Scheduler):
    name = "gpu_cpu_only"

    def assign(self, ready, free, busy_count):
        out = []
        for res in ("gpu", "cpu"):
            queue = sorted((t for t in ready if t.resource == res), key=lambda t: -t.order)
            out += list(zip(queue, free[res]))
        return out


CHUNKED = dict(context="chunked", ctx_high=500, ctx_low=250, kv_hints=True)
SETTINGS = {
    "stateless": dict(),
    "chunked_hints_prewarm": dict(warm_clients=True, ctx_prewarm="all", **CHUNKED),
    "llm_threads": dict(llm_concurrency=3, **CHUNKED),
}


@pytest.fixture
def strategies(monkeypatch):
    monkeypatch.setitem(STRATEGIES, GpuCpuOnly.name, GpuCpuOnly)
    return list(STRATEGIES)


@pytest.mark.parametrize("mode", ["strict", "pipelined"])
@pytest.mark.parametrize("setting", list(SETTINGS))
def test_every_strategy_gives_the_same_outputs(tmp_path, strategies, setting, mode):
    fps = {}
    for s in strategies:
        over = dict(SETTINGS[setting])
        if setting == "llm_threads":
            over["pool"] = FakeLLMPool()
        r = _run(tmp_path, f"{setting}_{mode}_{s}", strategy=s, mode=mode, **over)
        assert len(r["trace"]) == 4 * 4 * len(COUNTIES)          # 4 cycles x 4 task kinds x counties
        if setting == "llm_threads":
            sent = r["pool"].sent
            assert all(w.startswith("llm") for _, kind, w, _ in sent if kind in ("GOV_DIRECTIVE", "REGIONAL"))
        fps[s] = r["fp"]
    ref = fps["fifo"]
    assert all(fp == ref for fp in fps.values()), [s for s, fp in fps.items() if fp != ref]


def test_llm_tasks_of_a_gpu_cpu_only_strategy_go_in_planned_order(tmp_path, strategies):
    r = _run(tmp_path, "order", pool=FakeLLMPool(n_llm=1), strategy=GpuCpuOnly.name, llm_concurrency=1)
    llm = [(t, k) for t, k, _, _ in r["pool"].sent if k in ("GOV_DIRECTIVE", "REGIONAL")]
    tasks = r["orch"].tasks
    orders = [tasks[t].order for t, _ in llm]
    for k in range(4):                                  # within a cycle: creation (planned call) order
        cyc = [o for (t, _), o in zip(llm, orders) if tasks[t].cycle == k]
        gov = [o for (t, kind), o in zip(llm, orders) if tasks[t].cycle == k and kind == "GOV_DIRECTIVE"]
        assert gov == sorted(gov) and len(cyc) == 2 * len(COUNTIES)
    assert all(getattr(tasks[t], "assigned_by", None) == "llm-order" for t, _ in llm)
