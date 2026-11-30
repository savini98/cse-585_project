"""Context layer tests. No GPU, torch or LLM server needed:  python -m pytest tests/

The golden tests pin the stateless path (--context none) to the exact request bodies the runtime sent
before the context layer existed (tests/golden_requests.json, generated from epi-abm 36825ca)."""
import json
import os

import pytest

from runtime.context import ContextManager, TemplateSummarizer, TokenCounter, Turn, fit, render
from runtime.context.budget import MODELS, auto_marks, conversations_per_server, kv_bytes_per_token
from runtime.context.policies import Chunked, make_policy
from runtime.context.store import Thread
from runtime.gov_agent import GOV_SYSTEM, directive_user_prompt, gov_system_prompt
from runtime.llm_fake import FakeLLM, PrefixCacheModel, render_chatml
from runtime.regional_agent import REG_SYSTEM, regional_user_prompt
from runtime.resources import run_llm_task

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = json.load(open(os.path.join(HERE, "golden_requests.json")))


# --- the stateless path is byte-identical to the original ---------------------------------------------
def _gov_inputs():
    gi = dict(GOLDEN["inputs"]["gov"])
    tol = gi.pop("tol")
    gi["cf"] = {int(k): v for k, v in gi["cf"].items()}
    return gi, tol


def test_prompt_functions_match_original_text():
    gi, tol = _gov_inputs()
    assert gov_system_prompt(tol) == GOLDEN["gov_body"]["messages"][0]["content"]
    assert directive_user_prompt(**gi, tol=tol) == GOLDEN["gov_body"]["messages"][1]["content"]
    assert REG_SYSTEM == GOLDEN["regional_body"]["messages"][0]["content"]
    assert regional_user_prompt(**GOLDEN["inputs"]["regional"]) == GOLDEN["regional_body"]["messages"][1]["content"]


def test_none_policy_renders_the_original_two_messages():
    gi, tol = _gov_inputs()
    cm = ContextManager("none")
    msgs, info = cm.build("01031", "gov", gov_system_prompt(tol), directive_user_prompt(**gi, tol=tol), 160)
    assert msgs == GOLDEN["gov_body"]["messages"]
    assert info["ctx_turns"] == 0 and info["ctx_dropped"] == 0
    assert cm.record("01031", "gov", 0, msgs, "x", {}) is None          # keeps nothing
    assert not cm.store.threads


def test_request_bodies_identical_through_worker_dispatch(monkeypatch):
    """run_llm_task with the original keyword payloads sends exactly the original JSON bodies."""
    requests = pytest.importorskip("requests")
    from runtime.gov_agent import GovernmentAgent
    from runtime.llm_client import LLMClient
    from runtime.regional_agent import RegionalAgent

    bodies, replies = [], iter(["DIRECTIVE: x", '{"school_closed": true, "work_closed": false}'])

    class Resp:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": self.text}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    def post(url, timeout, json):
        bodies.append(json)
        return Resp(next(replies))

    monkeypatch.setattr(requests, "post", post)
    gi, tol = _gov_inputs()
    llm = LLMClient("http://h/v1", "Qwen/Qwen2.5-7B-Instruct")
    agents = (GovernmentAgent(llm, tol_per_100k=tol), RegionalAgent(llm))
    run_llm_task("GOV_DIRECTIVE", gi, lambda srv: agents)
    run_llm_task("REGIONAL", GOLDEN["inputs"]["regional"], lambda srv: agents)
    assert json.dumps(bodies[0]) == json.dumps(GOLDEN["gov_body"])      # same keys, order and values
    assert json.dumps(bodies[1]) == json.dumps(GOLDEN["regional_body"])


# --- prefix stability ---------------------------------------------------------------------------------
def _drive(policy, cycles, **kw):
    """Run one regional thread for `cycles` cycles; return the rendered prompt text of each cycle."""
    cm = ContextManager(policy, **kw)
    llm = FakeLLM()
    prompts = []
    prev = {"school_closed": False, "work_closed": False}
    for k in range(cycles):
        user = regional_user_prompt("01031", f"Week {k}: keep schools open and workplaces open.",
                                    {"S": 1000 - k, "I": 10 + k}, 20.0 + k, prev)
        msgs, _ = cm.build("01031", "regional", REG_SYSTEM, user, 40)
        out = llm.chat_messages(msgs, max_tokens=40)
        prompts.append(render_chatml(msgs))
        cm.record("01031", "regional", k, msgs, out["text"],
                  {"date": f"d{k}", "cases_last_week": 20.0 + k, "school_closed": False, "work_closed": False},
                  out["prompt_tokens"])
    return cm, llm, prompts


def test_full_history_is_append_only():
    _, llm, prompts = _drive("full", 8)
    for a, b in zip(prompts, prompts[1:]):
        assert b.startswith(a)                       # cycle k's prompt is a prefix of cycle k+1's
    later = llm.calls[-1]
    assert later["cached_tokens"] / later["prompt_tokens"] > 0.8


def test_window_breaks_the_prefix_once_full():
    _, llm, prompts = _drive("window", 8, window=2)
    assert prompts[1].startswith(prompts[0]) and prompts[2].startswith(prompts[1])
    assert not prompts[4].startswith(prompts[3])     # the oldest turn left the window
    assert llm.calls[-1]["cached_tokens"] / llm.calls[-1]["prompt_tokens"] < 0.5


def test_rolling_summary_changes_every_cycle_after_the_window():
    _, _, prompts = _drive("summary", 8, window=2)
    assert all(not b.startswith(a) for a, b in zip(prompts[3:], prompts[4:]))


def test_chunked_bounds_history_and_keeps_prefix_between_compactions():
    cm, llm, prompts = _drive("chunked", 30, high=600, low=300)
    th = cm.store.thread("01031", "regional")
    assert th.compactions, "should have compacted"
    compacted_at = {c["at_cycle"] for c in th.compactions}
    for k in range(1, 30):
        if (k - 1) not in compacted_at:              # no compaction after cycle k-1's reply
            assert prompts[k].startswith(prompts[k - 1]), k
    for c in th.compactions:
        assert c["tokens_after"] <= 300 < c["tokens_before"]
    # every turn is either live or folded, in order
    assert [t.cycle for t in th.folded + th.turns] == list(range(30))
    assert "Summary of the" in prompts[-1]
    # bounded: the prompt never grows past the high mark plus one turn and the fixed parts
    assert max(c["prompt_tokens"] for c in llm.calls) < 600 + 400
    # most cycles still reuse the cached prefix
    hit = sum(c["cached_tokens"] for c in llm.calls) / sum(c["prompt_tokens"] for c in llm.calls)
    assert hit > 0.6


def test_chunked_rejects_bad_marks():
    with pytest.raises(ValueError):
        Chunked(high=100, low=100)
    with pytest.raises(ValueError):
        make_policy("chunked")


# --- summarizer ----------------------------------------------------------------------------------------
def _turns(n, role):
    out = []
    for k in range(n):
        meta = {"date": f"2020-{11 + k // 4:02d}-{1 + 7 * (k % 4):02d}"}
        if role == "regional":
            meta.update(cases_last_week=100 + 10 * k, school_closed=k % 3 == 0, work_closed=False)
        else:
            meta.update(per100k_all_open=200 + k, ordered=[int(k % 3 == 0), 0])
        out.append(Turn(k, "u", "a", meta))
    return out


def test_summary_is_deterministic_and_bounded():
    s = TemplateSummarizer(max_detail=4)
    a = s.summarize("regional", _turns(10, "regional"))
    assert a == s.summarize("regional", _turns(10, "regional"))
    assert "First 6 weeks" in a and "The last 4 of them" in a
    assert "weeks 1-2" in a or "week 1" in a
    long = s.summarize("regional", _turns(200, "regional"))
    assert len(long) < 2 * len(a)                    # bounded however many weeks are folded
    g = s.summarize("gov", _turns(5, "gov"))
    assert "Directives issued" in g and "for this county" in g


# --- builder, tokens, budget ---------------------------------------------------------------------------
def test_fit_drops_oldest_pairs_only_when_needed():
    turns = [Turn(k, "u" * 400, "a" * 40) for k in range(10)]
    msgs = render("sys", None, turns, "now")
    tc = TokenCounter(chars_per_token=4)
    same, dropped, _ = fit(msgs, tc, 10_000)
    assert dropped == 0 and same == msgs
    cut, dropped, est = fit(msgs, tc, 600)
    assert dropped > 0 and est <= 600
    assert cut[0]["content"] == "sys" and cut[-1]["content"] == "now"
    assert cut[1:] == msgs[1 + 2 * dropped:]


def test_overflow_is_counted():
    cm = ContextManager("full", max_model_len=300)
    for k in range(10):
        msgs, info = cm.build("x", "regional", "sys", "u" * 200, 40)
        cm.record("x", "regional", k, msgs, "a" * 50, {})
    assert cm.stats["overflow_calls"] > 0 and info["ctx_dropped"] > 0


def test_token_counter_learns_ratio():
    tc = TokenCounter(chars_per_token=3.6, min_observed_tokens=10)
    msgs = [{"role": "system", "content": "x" * 400}, {"role": "user", "content": "y" * 400}]
    tc.observe(msgs, 100 + 2 * 5 + 3)                # 800 chars -> 100 content tokens
    assert tc.ratio == pytest.approx(8.0)


def test_kv_budget_numbers():
    assert kv_bytes_per_token(**MODELS["Qwen/Qwen2.5-7B-Instruct"]) == 57_344
    assert conversations_per_server(10, 2, sticky=True) == 10
    assert conversations_per_server(10, 2, sticky=False) == 20
    high, low = auto_marks(120_000, 10, hard_cap=7_968, retention=0.6)
    assert high == 7_200 and low == 3_600
    assert auto_marks(120_000, 1, hard_cap=7_968)[0] == 7_968    # capped by the context length
    # floor: 100 regions x 2 roles on a 96k pool gives a ~285-token mark; the floor lifts it, the cap still holds
    assert auto_marks(96_496, 200, hard_cap=7_968, in_flight=4)[0] == 283
    assert auto_marks(96_496, 200, hard_cap=7_968, in_flight=4, floor=800) == (800, 400)
    assert auto_marks(96_496, 200, hard_cap=7_968, floor=10_000)[0] == 7_968
    assert auto_marks(120_000, 10, hard_cap=7_968, floor=800)[0] == 7_200       # floor below the mark: no change


def test_prefix_cache_model_lru():
    pc = PrefixCacheModel(capacity_tokens=64)
    a, b = "a" * 4 * 64, "b" * 4 * 64
    assert pc.lookup_and_insert(a)[1] == 0
    assert pc.lookup_and_insert(a)[1] == 63          # all but the last token
    pc.lookup_and_insert(b)                          # evicts a
    assert pc.lookup_and_insert(a)[1] == 0


def test_server_metrics_hit_rate_from_counters():
    from runtime.llm_client import parse_prometheus
    from runtime.server_metrics import overall_hit_rate, per_interval
    text = ('vllm:gpu_prefix_cache_queries_total{model_name="q"} 329.0\n'
            'vllm:gpu_prefix_cache_queries_created{model_name="q"} 1795524675.35\n'
            'vllm:gpu_prefix_cache_hits_total{model_name="q"} 108.0\n')
    m = parse_prometheus(text)
    assert "vllm:gpu_prefix_cache_queries_created" not in m                # timestamps dropped
    snaps = [{"at": "start", "server0": {"vllm:gpu_prefix_cache_queries_total": 0.0,
                                         "vllm:gpu_prefix_cache_hits_total": 0.0}},
             {"at": "cycle0", "server0": m},
             {"at": "cycle1", "server0": None},                              # a failed scrape is skipped
             {"at": "cycle2", "server0": {"vllm:gpu_prefix_cache_queries_total": 657.0,
                                          "vllm:gpu_prefix_cache_hits_total": 258.0}}]
    rows = per_interval(snaps)
    assert [r["at"] for r in rows] == ["cycle0", "cycle2"]
    assert rows[0]["hit_rate"] == pytest.approx(108 / 329)
    assert rows[1]["hit_rate"] == pytest.approx(150 / 328)
    assert overall_hit_rate(snaps) == pytest.approx(258 / 657)
    assert overall_hit_rate([]) is None


def test_thread_find_and_update_meta():
    cm = ContextManager("full")
    msgs, _ = cm.build("x", "gov", GOV_SYSTEM, "u", 160)
    cm.record("x", "gov", 3, msgs, "r", {"rule_cf": 2})
    cm.update_meta("x", "gov", 3, ordered=[1, 0])
    assert cm.store.thread("x", "gov").find(3).meta == {"rule_cf": 2, "ordered": [1, 0]}
    assert isinstance(cm.store.thread("x", "gov"), Thread)
