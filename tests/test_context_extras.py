"""Context-layer additions: keep prediction (KV hints), warm-up prefixes, stubbed policy, LLM summaries,
layouts, state bulletin, history-dependent directives, and the simulator's stream builder."""
import json
import os
import sys

import pytest

from runtime.context import ContextManager
from runtime.context.summarizer import LLMSummarizer
from runtime.directives import candidates, styled_directive, target_walk
from runtime.llm_fake import FakeLLM, render_chatml
from runtime.server_metrics import burst_hit_rate

SYS = "You are a county health department's simulation operator. Reply with JSON."


def _user(k):
    return f"Week {k}: cases {100 + 7 * k}. State directive: \"keep schools open\"."


def _drive(ctx, n, fips="01031", role="regional"):
    """n cycles; returns the messages and info of every build."""
    out = []
    for k in range(n):
        msgs, info = ctx.build(fips, role, SYS, _user(k), 40)
        out.append((msgs, info))
        ctx.record(fips, role, k, msgs, '{"school_closed": false, "work_closed": false}',
                   {"date": f"2020-11-{k + 1:02d}", "cases_last_week": 100 + 7 * k, "school_closed": False,
                    "work_closed": False})
    return out


def _is_prefix(a, b):
    return render_chatml(b)[:-len("<|im_start|>assistant\n")].startswith(
        render_chatml(a)[:-len("<|im_start|>assistant\n")].rsplit("<|im_start|>user", 1)[0])


@pytest.mark.parametrize("policy,kw", [("none", {}), ("full", {}), ("window", {"window": 3}),
                                       ("summary", {"window": 3}), ("chunked", {"high": 220, "low": 110}),
                                       ("stubbed", {"high": 220, "low": 110})])
def test_keep_prediction_matches_the_next_prompt(policy, kw):
    """keep_msgs must never promise more than the next prompt actually reuses."""
    ctx = ContextManager(policy, **kw)
    runs = _drive(ctx, 12)
    for (m0, i0), (m1, _) in zip(runs, runs[1:]):
        keep = i0["keep_msgs"]
        if keep < 0:          # everything incl. the reply: the next prompt starts with all of m0 but its new turn
            assert m1[:len(m0)][:-1] == m0[:-1] and m1[len(m0) - 1]["content"] == m0[-1]["content"]
        else:
            assert m1[:keep] == m0[:keep]


def test_prefix_messages_are_the_start_of_the_next_prompt():
    ctx = ContextManager("chunked", high=300, low=150)
    runs = _drive(ctx, 6)
    pre = ctx.prefix_messages("01031", "regional", SYS)
    nxt, _ = ctx.build("01031", "regional", SYS, _user(6), 40)
    assert pre == nxt[:-1]
    assert ContextManager("none").prefix_messages("01031", "regional", SYS) is None
    assert runs


def test_stubbed_keeps_turns_in_place_and_bounds_the_prompt():
    ctx = ContextManager("stubbed", high=260, low=130)
    _drive(ctx, 16)
    th = ctx.store.thread("01031", "regional")
    assert th.stubs, "turns past the high mark become stubs"
    assert all(v.startswith("[2020-11-") for v in th.stubs.values())
    msgs, info = ctx.build("01031", "regional", SYS, _user(16), 40)
    stub_msgs = [m for m in msgs if m["role"] == "user" and "details dropped" in m["content"]]
    assert stub_msgs and info["ctx_tokens_est"] < 600
    # replies (the decisions) stay verbatim next to their stubs
    assert sum(m["role"] == "assistant" for m in msgs) == len(th.turns)


def test_llm_summarizer_is_called_once_per_new_input_and_counted():
    llm = FakeLLM()
    s = LLMSummarizer(llm, budget_tokens=60)
    ctx = ContextManager("chunked", high=300, low=150)
    ctx.summarizer = s
    _drive(ctx, 10)
    assert s.stats["calls"] >= 1 and s.stats["prompt_tokens"] > 0
    th = ctx.store.thread("01031", "regional")
    assert th.summary.startswith("Summary of ")
    n = s.stats["calls"]
    s.summarize("regional", th.folded[:1])
    s.summarize("regional", th.folded[:1])
    assert s.stats["calls"] == n + 1                       # memoized


def test_inline_layout_and_bulletin():
    ctx = ContextManager("full", layout="inline")
    runs = _drive(ctx, 3)
    msgs, info = runs[-1]
    assert len(msgs) == 2 and "Earlier weeks" in msgs[1]["content"] and info["keep_msgs"] == 0
    for pos in ("first", "last"):
        c = ContextManager("full", bulletin=pos)
        c.set_bulletin("State bulletin: A 10; B 20.", 2)
        m, _ = c.build("01031", "gov", SYS, "this week", 160)
        assert ("State bulletin" in m[0]["content"]) == (pos == "first")
        assert ("State bulletin" in m[-1]["content"]) == (pos == "last")
        c.record("01031", "gov", 0, m, "DIRECTIVE: ok", {"date": "x", "per100k_all_open": 1.0})
        assert "State bulletin" not in c.store.thread("01031", "gov").turns[0].user     # history stays clean
    auto = ContextManager("full", bulletin="auto")
    auto.set_bulletin("x " * 400, 30)                      # long bulletin, no history yet: share it first
    assert auto.bulletin_pos == "first"


def test_directive_candidates_resolve_to_the_target():
    hist = [(False, False), (True, False), (True, False), (False, True)]
    cases = [10, 12, 15, 20]
    c = {st: depth for st, _, depth in candidates((True, False), hist, cases)}
    assert c["revert"] == 2                       # (True, False) was in force before the change to (False, True)
    assert c["explicit"] == 0 and c.get("ago") in (2, 3)
    c2 = {st: depth for st, _, depth in candidates((False, True), hist, cases)}
    assert c2["continue"] == 1
    c3 = {st: depth for st, _, depth in candidates((False, True), hist, [10, 12, 15, 20])}
    assert c3["conditional"] == 2                 # cases rose twice -> workplaces closed
    d1 = styled_directive((True, False), hist, cases, 7, 4, "01031")
    assert d1 == styled_directive((True, False), hist, cases, 7, 4, "01031")      # deterministic
    assert d1["truth"] == (True, False)
    w = target_walk(22, 7, "01031")
    assert len(w) == 22 and len(set(w)) > 1


def test_revert_points_to_the_settings_before_the_last_change():
    hist = [(False, False), (False, False), (True, True), (True, True)]
    c = {st: depth for st, _, depth in candidates((False, False), hist, [1, 1, 1, 1])}
    assert c["revert"] == 3


def test_burst_hit_rate_ignores_warmup_intervals():
    def snap(at, h, q):
        return {"at": at, "server0": {"vllm:gpu_prefix_cache_hits_total": h, "vllm:gpu_prefix_cache_queries_total": q}}
    snaps = [snap("start", 0, 0), snap("cycle0", 10, 100), snap("prewarm0", 10, 200), snap("cycle1", 60, 300)]
    assert burst_hit_rate(snaps) == pytest.approx(60 / 200)


def test_simulator_stream_order_and_prewarm():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import kv_sim
    S = 151644

    def req(k, region, role, hist_len):
        return {"cycle": k, "region": region, "role": role, "prewarm": False, "keep": -1, "attempts": 1,
                "prompt": [S, 1, 2] + [S, 5] * hist_len + [S, 9, k] + [S, 7], "output": [3, 151645]}
    reqs = [req(k, r, role, k) for k in range(3) for r in ("A", "B", "C") for role in ("gov", "regional")]
    st = kv_sim.schedule(reqs, "serpentine", "all")
    order = [(r["cycle"], r["region"], r["role"], r["prewarm"]) for r, _ in st]
    assert order[:6] == [(0, "A", "gov", False), (0, "A", "regional", False), (0, "B", "gov", False),
                         (0, "B", "regional", False), (0, "C", "gov", False), (0, "C", "regional", False)]
    burst1 = [o for o in order if o[0] == 1 and not o[3]]
    assert [o[1] for o in burst1][::2] == ["C", "B", "A"]                    # reversed on odd cycles
    warm = [(r, h) for r, h in st if r["prewarm"]]
    assert warm and all(h.next > h.seq for _, h in warm)
    res = kv_sim.simulate(st, "sched", 4096)
    assert res["calls"] == len(reqs) and res["prewarm_calls"] == len(warm)
    assert json.dumps(res)
