"""scripts/llm_replay.py with the fake backend on the committed baseline run (inputs rebuilt from its
decisions_/stages_/epi_ files)."""
import importlib.util
import json
import os
import sys

import pytest

pytest.importorskip("pandas")
pytest.importorskip("requests")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(REPO, "baselines", "fifo_strict_10cty_w30")


def _replay(tmp_path, monkeypatch, *args):
    spec = importlib.util.spec_from_file_location("llm_replay", os.path.join(REPO, "scripts", "llm_replay.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tag = args[args.index("--tag") + 1]
    monkeypatch.setattr(sys, "argv", ["llm_replay.py", RUN, "--backend", "fake", "--out", str(tmp_path), *args])
    mod.main()
    out = tmp_path / tag
    return out, json.load(open(out / "summary.json"))


@pytest.mark.skipif(not os.path.exists(RUN), reason="committed baseline not present")
def test_replay_scales_and_teacher_forces(tmp_path, monkeypatch):
    common = ["--servers", "2", "--affinity", "sticky", "--regions", "20", "--cycles", "6"]
    ref_dir, ref = _replay(tmp_path, monkeypatch, *common, "--context", "full", "--tag", "full")
    assert ref["regions"] == 20 and ref["cycles"] == 6 and ref["synthetic_cycles"] is True
    assert ref["inputs_exact"] is False                 # the committed run predates llm_inputs.jsonl
    for f in ("calls.csv", "cycles.csv", "decisions.csv", "replies.jsonl", "context_01031.json",
              "context_01031-1.json"):
        assert (ref_dir / f).exists(), f
    assert len(open(ref_dir / "calls.csv").read().splitlines()) == 1 + 20 * 6 * 2
    # repeated source cycles must not produce word-for-word repeated prompts
    _, none = _replay(tmp_path, monkeypatch, "--regions", "10", "--cycles", "8", "--context", "none", "--tag", "none8")
    ctx = json.load(open(tmp_path / "none8" / "summary.json"))
    assert ctx["regions"] == 10
    spec = importlib.util.spec_from_file_location("llm_replay2", os.path.join(REPO, "scripts", "llm_replay.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    wl = mod.Workload(mod.Source(RUN), 10, 8)
    from runtime.regional_agent import regional_user_prompt
    from runtime.gov_agent import directive_user_prompt
    for i in range(10):
        assert regional_user_prompt(**wl.reg_inputs(0, i)) != regional_user_prompt(**wl.reg_inputs(4, i))
    g0, g4 = wl.gov_inputs(0)[0], wl.gov_inputs(4)[0]
    assert directive_user_prompt(**g0, tol=50) != directive_user_prompt(**g4, tol=50)

    _, ch = _replay(tmp_path, monkeypatch, *common, "--context", "chunked", "--ctx-high", "600",
                    "--history", "reference", "--reference", str(ref_dir), "--tag", "chunked")
    assert ch["context"]["compactions"] > 0
    assert ch["max_prompt_tokens"] < ref["max_prompt_tokens"]
    assert ch["agreement_vs_reference"] == 1.0          # FakeLLM ignores history


def _requests(out):
    import gzip
    return [json.loads(x) for x in gzip.open(out / "requests.jsonl.gz", "rt")]


@pytest.mark.skipif(not os.path.exists(RUN), reason="committed baseline not present")
def test_runtime_call_order_and_observed_hints(tmp_path, monkeypatch):
    common = ["--regions", "12", "--cycles", "4", "--context", "full", "--kv-hints", "--prewarm", "all",
              "--fake-capacity", "30000"]
    # default: each region's government call then its regional call, county order, planned hints (unchanged)
    out, _ = _replay(tmp_path, monkeypatch, *common, "--tag", "planned")
    reqs = _requests(out)
    calls = [r for r in reqs if not r["prewarm"]]
    assert [r["role"] for r in calls[:4]] == ["gov", "regional", "gov", "regional"]
    assert [r["seq"] for r in calls] == [4 * i for i in range(len(calls))]
    # the runtime's order: every government call, then every regional call; regions largest first
    out, _ = _replay(tmp_path, monkeypatch, *common, "--call-layout", "grouped", "--burst-order", "size",
                     "--hint-order", "observed", "--tag", "observed")
    reqs = _requests(out)
    calls = [r for r in reqs if not r["prewarm"]]
    c0 = [r for r in calls if r["cycle"] == 0]
    assert [r["role"] for r in c0] == ["gov"] * 12 + ["regional"] * 12
    assert c0[0]["region"].split("-")[0] == "34015"                 # the largest county first
    seqs = [r["seq"] for r in calls]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    seq_of = {(r["cycle"], r["conv"]): r["seq"] for r in calls}
    assert all(r["next"] == seq_of.get((r["cycle"] + 1, r["conv"]), -1) for r in calls)
    warm = [r for r in reqs if r["prewarm"]]
    assert warm and all(r["next"] == seq_of[(r["cycle"] + 1, r["conv"])] for r in warm)
