"""End-to-end runtime tests without GPU or ABM: the real orchestrator, DAG, FIFO scheduler, agents,
context layer and metrics, with a fake worker pool. Forecasts and simulations are deterministic
stand-ins; LLM calls go to FakeLLM (one per server, each with its own prefix cache).

FakeLLM's replies depend only on the current turn, so every context policy must give the same decisions
and epidemic outputs here: any difference is a plumbing bug."""
import collections
import json
import os
import time

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from runtime.context import manager_from_cfg                     # noqa: E402
from runtime.county import CountyState                           # noqa: E402
from runtime.gov_agent import GovernmentAgent                    # noqa: E402
from runtime.llm_fake import FakeLLM                             # noqa: E402
from runtime.metrics import epi_fingerprint, summarize           # noqa: E402
from runtime.orchestrator import Orchestrator                    # noqa: E402
from runtime.regional_agent import RegionalAgent                 # noqa: E402
from runtime.resources import run_llm_task                       # noqa: E402
from runtime.schedulers import STRATEGIES                        # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COUNTIES = {"01031": 48113, "13013": 76182, "17037": 93295}       # populations/ has their intervention.csv
NAMES = {"01031": "Coffee County, AL", "13013": "Barrow County, GA", "17037": "DeKalb County, IL"}


class FakePool:
    """Same interface as runtime.resources.ResourcePool; executes each task when it is sent."""

    def __init__(self, n_gpu=2, n_cpu=2, tol=50.0):
        self.kind = {**{f"gpu{i}": "gpu" for i in range(n_gpu)}, **{f"cpu{i}": "cpu" for i in range(n_cpu)}}
        self.busy = set()
        self.results = collections.deque()
        self.llms = [FakeLLM() for _ in range(n_gpu)]
        self.agents = [(GovernmentAgent(llm, tol_per_100k=tol), RegionalAgent(llm)) for llm in self.llms]
        self.sent = []

    def free(self, kind):
        return [w for w, k in self.kind.items() if k == kind and w not in self.busy]

    def send(self, wid, t_id, kind, payload):
        self.busy.add(wid)
        self.sent.append((t_id, kind, wid, payload))
        start = time.time()
        own = int(wid[3:])
        if kind == "GOV_FORECAST":
            # cases per 100k above the best option; the pattern makes the rule pick each CF in turn
            gaps = [(0, 0, 0, 0), (80, 0, 60, 0), (80, 60, 0, 0), (200, 150, 120, 0)][
                (int(payload["fips"]) // 7 + payload["t"] // 7) % 4]
            n = COUNTIES[payload["fips"]]
            out = {"params": [1.0] * 28,
                   "cf": {cf: {"total_mean": (100 + g) * n / 1e5} for cf, g in zip((1, 2, 3, 4), gaps)},
                   # the timing fields the real forecast returns (read by runtime.profiler)
                   "epochs": payload["epochs"], "calib_s": 0.0, "cf_s": 0.0,
                   "horizon": payload["horizon"], "iters": payload["iters"]}
        elif kind in ("GOV_DIRECTIVE", "REGIONAL"):
            out = run_llm_task(kind, payload, lambda srv: self.agents[own if srv is None else srv])
        elif kind == "SIM":
            t, n = payload["t"], payload["period"]
            open(payload["ckpt_out"], "w").close()
            bump = 0 if payload["school_closed"] else 5
            out = {"t_end": t + n, "ckpt": payload["ckpt_out"],
                   "daily_cases": {t + j: 10.0 + j + bump for j in range(n)},
                   "daily_cases_sd": {t + j: 1.0 for j in range(n)},
                   "stage_counts": {"S": 1000.0 - t, "E": 5.0, "I": 3.0, "R": float(t), "V": 0.0},
                   "n_worlds": payload.get("n_worlds", 1), "sim_s": 0.0}
        else:
            raise ValueError(kind)
        self.results.append({"tid": t_id, "wid": wid, "start": start, "end": time.time(), "out": out,
                             "error": None, "peak_gpu_bytes": 0})

    def recv(self):
        r = self.results.popleft()
        self.busy.discard(r["wid"])
        return r


def _cfg(tmp, **over):
    cfg = {"strategy": "fifo", "mode": "strict", "cycles": 4, "period": 7, "first_day": 42, "forecast_days": 14,
           "cf_iters": 1, "epochs": 1, "bootstrap_epochs": 1, "seed": 42, "burn_in": 14,
           "cache_dir": str(tmp / "cache"), "gov_tol": 50.0, "n_worlds": 2, "context": "none",
           "ctx_window": 2, "ctx_high": None, "ctx_low": None, "n_llm_servers": 2, "llm_affinity": "off",
           "burst_order": "fifo", "max_model_len": 8192, "llm_metrics_urls": []}
    cfg.update(over)
    return cfg


def _run(tmp, name, pool=None, warm_clients=False, **over):
    os.chdir(REPO)                                      # factual_closures reads populations/
    outdir = tmp / name
    outdir.mkdir()
    cfg = _cfg(tmp, **over)
    counties = {}
    for f, n in COUNTIES.items():
        c = CountyState(f, n, np.zeros(28), np.ones(60))
        c.t, c.gov_params = cfg["first_day"], np.ones(28)
        c.world_cases = {d: 10.0 for d in range(28, 42)}
        c.stage_counts = [{"t": 42, "S": 1000.0, "E": 5.0, "I": 3.0, "R": 2.0, "V": 0.0}]
        counties[f] = c
    pool = pool or FakePool()
    ctx = manager_from_cfg(cfg, str(outdir))
    orch = Orchestrator(cfg, STRATEGIES[cfg["strategy"]](), pool, counties, str(outdir), NAMES, ctx=ctx,
                        llm_clients=pool.llms if warm_clients else None)
    total = orch.run()
    summary, cycles, _ = summarize(orch.trace, {"gpu": 2, "cpu": 2}, total, {}, counties, str(outdir), cfg,
                                   context=ctx.summary())
    return {"dir": str(outdir), "pool": pool, "orch": orch, "summary": summary, "cycles": cycles,
            "trace": pd.DataFrame(orch.trace), "fp": epi_fingerprint(str(outdir), list(COUNTIES))}


@pytest.fixture(autouse=True)
def _restore_cwd():
    cwd = os.getcwd()
    yield
    os.chdir(cwd)


def test_stateless_payloads_are_the_original_keyword_form(tmp_path):
    r = _run(tmp_path, "none")
    llm_payloads = [p for _, kind, _, p in r["pool"].sent if kind in ("GOV_DIRECTIVE", "REGIONAL")]
    assert len(llm_payloads) == 2 * 4 * len(COUNTIES)
    assert all("messages" not in p and "llm_server" not in p for p in llm_payloads)
    assert not any(f.startswith("context_") for f in os.listdir(r["dir"]))
    assert r["summary"]["context"]["policy"] == "none"
    assert r["summary"]["regional_fallbacks"] == 0
    # the fake forecasts make the rule choose every option somewhere, and FakeLLM follows the rule
    decisions = {tuple(d) for f in r["fp"].values() for d in f["decisions"]}
    assert len(decisions) == 4
    assert r["summary"]["decision_consistency"] == 1.0
    # every LLM call was logged for replay
    lines = open(os.path.join(r["dir"], "llm_inputs.jsonl")).read().splitlines()
    assert len(lines) == len(llm_payloads)


@pytest.mark.parametrize("policy,extra", [("full", {}), ("window", {}), ("summary", {}),
                                          ("chunked", {"ctx_high": 700, "ctx_low": 350})])
def test_context_policies_do_not_change_outputs_under_a_history_blind_llm(tmp_path, policy, extra):
    ref = _run(tmp_path, "none")
    r = _run(tmp_path, policy, context=policy, **extra)
    assert r["fp"] == ref["fp"]
    assert r["summary"]["context"]["policy"] == policy
    ctx = json.load(open(os.path.join(r["dir"], "context_01031.json")))
    for role in ("gov", "regional"):
        assert len(ctx[role]["turns"]) + len(ctx[role]["folded"]) == 4


def test_full_history_grows_and_is_reused(tmp_path):
    r = _run(tmp_path, "full", context="full")
    tr = r["trace"]
    reg = tr[(tr.kind == "REGIONAL") & (tr.county == "17037")].sort_values("cycle")
    assert list(reg["ctx_turns"]) == [0, 1, 2, 3]
    assert reg["prompt_tokens"].is_monotonic_increasing
    assert (reg["cached_tokens"].iloc[1:] > 0).all()
    assert r["summary"]["llm_cached_tokens_reported"] is True
    assert 0 < r["summary"]["llm_token_hit_rate"] < 1
    assert "llm_stage_s" in r["cycles"] and (r["cycles"]["llm_stage_s"] > 0).all()


def test_chunked_compacts_and_logs(tmp_path):
    r = _run(tmp_path, "chunked", context="chunked", ctx_high=500, ctx_low=250)
    s = r["summary"]["context"]
    assert s["compactions"] > 0 and s["high"] == 500 and s["low"] == 250
    events = [json.loads(x) for x in open(os.path.join(r["dir"], "context_events.jsonl"))]
    assert any(e["event"] == "compaction" for e in events)
    ctx = json.load(open(os.path.join(r["dir"], "context_13013.json")))
    assert any(ctx[role]["summary"] for role in ("gov", "regional"))


def test_sticky_affinity_pins_each_county_to_one_server(tmp_path):
    r = _run(tmp_path, "sticky", context="full", llm_affinity="sticky")
    tr = r["trace"]
    llm = tr[tr.kind.isin(["GOV_DIRECTIVE", "REGIONAL"])]
    per_county = llm.groupby("county")["llm_server"].nunique()
    assert (per_county == 1).all()
    assert set(llm["llm_server"]) == {0, 1}
    ref = _run(tmp_path, "nosticky", context="full")
    assert r["fp"] == ref["fp"]
    assert r["summary"]["llm_token_hit_rate"] >= ref["summary"]["llm_token_hit_rate"]


def test_serpentine_reverses_llm_order_on_odd_cycles(tmp_path):
    r = _run(tmp_path, "serp", burst_order="serpentine", strategy="sequential")
    order = [(t_id.split(":")[1], t_id.split(":")[2]) for t_id, kind, _, _ in r["pool"].sent
             if kind == "GOV_DIRECTIVE"]
    by_cycle = collections.defaultdict(list)
    for k, f in order:
        by_cycle[int(k)].append(f)
    assert by_cycle[0] == list(COUNTIES) and by_cycle[1] == list(COUNTIES)[::-1]
    assert r["fp"] == _run(tmp_path, "seq", strategy="sequential")["fp"]


class FakeLLMPool(FakePool):
    """FakePool with --llm-concurrency: LLM tasks go to "llm" workers."""

    def __init__(self, n_llm=3, **kw):
        super().__init__(**kw)
        self.kind.update({f"llm{i}": "llm" for i in range(n_llm)})

    def send(self, wid, t_id, kind, payload):
        if wid.startswith("llm"):
            wid_own = f"gpu{int(wid[3:]) % 2}"
            self.busy.add(wid)
            self.sent.append((t_id, kind, wid, payload))
            out = run_llm_task(kind, payload, lambda srv: self.agents[int(wid_own[3:]) if srv is None else srv])
            self.results.append({"tid": t_id, "wid": wid, "start": time.time(), "end": time.time(), "out": out,
                                 "error": None, "peak_gpu_bytes": 0})
            return
        super().send(wid, t_id, kind, payload)


def test_kv_hints_prewarm_styles_and_llm_resource(tmp_path):
    ref = _run(tmp_path, "ref", context="chunked", ctx_high=500, ctx_low=250)
    # hints and idle-time warm-up must not change any output
    r = _run(tmp_path, "kv", warm_clients=True, context="chunked", ctx_high=500, ctx_low=250, kv_hints=True,
             ctx_prewarm="all")
    assert r["fp"] == ref["fp"]
    hints = [p["kv_hint"] for _, kind, _, p in r["pool"].sent if kind in ("GOV_DIRECTIVE", "REGIONAL")]
    assert len(hints) == 2 * 4 * len(COUNTIES)
    assert len({h[1] for h in hints}) == len(hints)                       # one planned position per call
    last = r["orch"].plan.seq(3, 0)
    assert all(h[2] == -1 for h in hints if h[1] >= last)                # last cycle: no next call
    assert all(h[2] > h[1] for h in hints if h[1] < last)
    warm = [json.loads(x) for x in open(os.path.join(r["dir"], "prewarm.jsonl"))]
    assert warm and {w["cycle"] for w in warm} == {0, 1, 2}
    # stateless prompts with hints: same outputs, payloads carry messages + hint
    r0 = _run(tmp_path, "nonehints", kv_hints=True)
    assert r0["fp"] == _run(tmp_path, "none_ref")["fp"]
    # history-dependent directives are logged with their ground truth
    r = _run(tmp_path, "styled", context="full", directive_style="mixed")
    decs = json.load(open(os.path.join(r["dir"], "decisions_01031.json")))
    assert all("directive_style" in d for d in decs)
    # LLM tasks on their own resource
    r2 = _run(tmp_path, "llmres", pool=FakeLLMPool(), llm_concurrency=3)
    assert all(w.startswith("llm") for _, kind, w, _ in r2["pool"].sent if kind in ("GOV_DIRECTIVE", "REGIONAL"))
    assert r2["fp"] == r0["fp"]
