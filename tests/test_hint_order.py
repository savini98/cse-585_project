"""KV schedule hints in the runtime follow the order its LLM calls are actually dispatched in.

In the runtime every government call of a cycle becomes ready at the barrier, so all of them go before the
regional calls, and a scheduler may reorder the counties. The planned county-order positions (each
county's government call, then its regional call) therefore do not match the arrival order; simulated,
that costs 15-58 % more recomputation than the oracle (scripts/hint_order.py, CONTEXT_KV_RESULTS.md §5.5).
kv_hint_order "observed" (default) numbers calls in dispatch order and predicts the next cycle's position
from this cycle's; "planned" keeps the old positions.
"""
from runtime.kv.hints import Planner
from runtime.schedulers import STRATEGIES
from runtime.schedulers.base import Scheduler
from test_runtime_context import COUNTIES, _run

CH = dict(context="chunked", ctx_high=500, ctx_low=250, kv_hints=True)
N = len(COUNTIES)


def _llm_sends(r):
    return [(t, p["kv_hint"]) for t, kind, _, p in r["pool"].sent if kind in ("GOV_DIRECTIVE", "REGIONAL")]


def _next_is_exact(r):
    tasks, sends = r["orch"].tasks, _llm_sends(r)
    seq_of = {(tasks[t].cycle, h[0]): h[1] for t, h in sends}
    for t, h in sends:
        k = tasks[t].cycle
        assert h[2] == (seq_of[(k + 1, h[0])] if k < 3 else -1), (t, h)


class ReverseCounties(Scheduler):
    """Serves the most recently created ready task first: the counties in reverse order every cycle."""
    name = "reverse_counties"
    llm_resource = True

    def assign(self, ready, free, busy_count):
        out = []
        for res in free:
            out += list(zip(sorted((t for t in ready if t.resource == res), key=lambda t: -t.order), free[res]))
        return out


def test_observed_hints_follow_the_dispatch_order(tmp_path):
    r = _run(tmp_path, "obs", **CH)
    tasks, sends = r["orch"].tasks, _llm_sends(r)
    seqs = [h[1] for _, h in sends]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    for k in range(4):                     # the runtime's real order: all government calls, then regional
        kinds = [tasks[t].kind for t, _ in sends if tasks[t].cycle == k]
        assert kinds == ["GOV_DIRECTIVE"] * N + ["REGIONAL"] * N
    _next_is_exact(r)


def test_observed_hints_follow_a_scheduler_that_reorders_the_counties(tmp_path, monkeypatch):
    monkeypatch.setitem(STRATEGIES, ReverseCounties.name, ReverseCounties)
    r = _run(tmp_path, "rev", strategy=ReverseCounties.name, **CH)
    tasks, sends = r["orch"].tasks, _llm_sends(r)
    gov0 = [tasks[t].county for t, _ in sends if tasks[t].cycle == 0 and tasks[t].kind == "GOV_DIRECTIVE"]
    assert gov0 == list(COUNTIES)[::-1]
    _next_is_exact(r)


def test_planned_hints_are_the_county_order_plan(tmp_path):
    r = _run(tmp_path, "plan", kv_hint_order="planned", **CH)
    orch, F = r["orch"], list(COUNTIES)
    for t, h in _llm_sends(r):
        task = orch.tasks[t]
        assert h[1] == orch.plan.seq(task.cycle, 2 * F.index(task.county) + (task.kind == "REGIONAL"))


def test_prewarm_hints_point_to_the_next_cycle_call(tmp_path):
    r = _run(tmp_path, "warm", warm_clients=True, ctx_prewarm="all", **CH)
    tasks, orch = r["orch"].tasks, r["orch"]
    seq_of = {(tasks[t].cycle, h[0]): h[1] for t, h in _llm_sends(r)}
    n_warm = 0
    for s, llm in enumerate(r["pool"].llms):                       # warm-up calls per server, in send order
        by_cycle = {}
        for h in (c["hint"] for c in llm.calls):
            if h is None or h.seq % Planner.SCALE != Planner.SCALE - 1:
                continue
            k1 = (h.seq + 1) // (Planner.SCALE * orch.plan.n)      # the cycle the warmed prefix is for
            assert h.next == seq_of[(k1, h.conv)]
            by_cycle.setdefault(k1, []).append(h.next)
            n_warm += 1
        assert all(nx == sorted(nx) for nx in by_cycle.values())   # warmed in the predicted call order
    assert n_warm
