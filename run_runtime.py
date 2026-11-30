#!/usr/bin/env python3
"""Run the periodically synced government -> regional -> CPU-simulation runtime with one scheduling
strategy, and aggregate its metrics.

  .venv/bin/python run_runtime.py --strategy fifo --counties 01031,13013,17037 --gpus 0 \
      --llm-ports 8000 --cpu-workers 2 --cpu-threads 8 --tag smoke

vLLM servers (one per GPU, port 8000+i) must already be running; see scripts/runtime_job.sbatch.
Output: outputs/runtime/<strategy>_<mode>_<tag>/
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import yaml

REPO = os.path.dirname(os.path.abspath(__file__))
os.chdir(REPO)
sys.path.insert(0, REPO)

from runtime.context import POLICIES                       # noqa: E402
from runtime.context.budget import MODELS, pool_tokens_estimate                    # noqa: E402
from runtime.context.budget import resolve_marks as resolve_marks_for              # noqa: E402
from runtime.county import CountyState                     # noqa: E402
from runtime.metrics import summarize                      # noqa: E402
from runtime.orchestrator import Orchestrator              # noqa: E402
from runtime.profiler import Profiler                      # noqa: E402
from runtime.resources import ResourcePool                 # noqa: E402
from runtime.schedulers import STRATEGIES                  # noqa: E402

NAMES = {"01031": "Coffee County, AL", "13013": "Barrow County, GA", "17037": "DeKalb County, IL",
         "38093": "Stutsman County, ND", "26041": "Delta County, MI", "19169": "Story County, IA",
         "42013": "Blair County, PA", "37133": "Onslow County, NC", "53035": "Kitsap County, WA",
         "34015": "Gloucester County, NJ",
         # 15/20-county sets (data symlinked from COVID-ABM)
         "46035": "Davison County, SD", "21073": "Franklin County, KY", "55089": "Ozaukee County, WI",
         "45013": "Beaufort County, SC", "24021": "Frederick County, MD", "39031": "Coshocton County, OH",
         "56025": "Natrona County, WY", "06057": "Nevada County, CA", "41043": "Linn County, OR",
         "05143": "Washington County, AR"}


def truth_params(fips):
    """The county's true parameters for the world simulation (26 weekly R_t, i0, k):
    data/truth_params/<fips>.txt if present, else reference_results/<fips>/config_<fips>.yaml."""
    p = f"data/truth_params/{fips}.txt"
    if os.path.exists(p):
        return np.loadtxt(p)
    ref = f"reference_results/{fips}/config_{fips}.yaml"
    if os.path.exists(ref):
        e = yaml.safe_load(open(ref))["epidemic"]
        return np.r_[np.asarray(e["R_T"], float), float(e["INITIAL_INFECTED"]), float(e["K"])]
    raise FileNotFoundError(f"no true parameters for {fips} ({p} or {ref})")


def make_configs(outdir):
    src = open("config.yaml").read()
    paths = {}
    for dev in ("cpu", "cuda"):
        txt = re.sub(r"(?m)^  device: .*$", f"  device: {dev}", src)
        paths[dev] = os.path.abspath(os.path.join(outdir, f"config_{dev}.yaml"))
        open(paths[dev], "w").write(txt)
    return paths


def resolve_marks(a, n_counties, n_servers, n_gpu_workers):
    """--ctx-high/--ctx-low: integers, or `auto` = from the KV pool (CONTEXT_KV_PLAN.md §5.5)."""
    pool = a.kv_pool_tokens or (pool_tokens_estimate(a.llm_model, mem_util=a.gpu_mem_util)
                                if a.llm_model in MODELS else None)
    try:
        # each GPU worker has at most one LLM call in flight, and all of them may hit the same server
        high, low = resolve_marks_for(a.context, a.ctx_high, a.ctx_low, pool, n_counties, n_servers,
                                      a.llm_affinity == "sticky", a.max_model_len, retention=a.ctx_retention,
                                      in_flight=a.llm_concurrency or n_gpu_workers,
                                      floor=a.ctx_high_floor)
    except ValueError as e:
        raise SystemExit(str(e))
    return high, low, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="fifo", choices=sorted(STRATEGIES))
    ap.add_argument("--mode", default="strict", choices=["strict", "pipelined"])
    ap.add_argument("--counties", default="01031,13013,17037")
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--period", type=int, default=7)
    ap.add_argument("--first-day", type=int, default=42, help="simulation day of the first decision")
    ap.add_argument("--forecast-days", type=int, default=14)
    ap.add_argument("--cf-iters", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bootstrap-epochs", type=int, default=100)
    ap.add_argument("--world-iters", type=int, default=30, help="parallel world realisations per county")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--llm-ports", default="8000")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--gov-tol", type=float, default=50.0, help="cases per 100k tolerance in the policy rule")
    ap.add_argument("--profile-alpha", type=float, default=0.5,
                    help="EMA weight of the newest observation in the task-time profiler (0 < alpha <= 1)")
    ap.add_argument("--profile-init", default=None,
                    help="warm-start the profiler from an earlier run's profile.json")
    ap.add_argument("--milp-time-limit", type=float, default=10.0,
                    help="milp strategy: seconds per rolling solve; then the best assignment found is used "
                         "if it is predicted to beat LRCF, else LRCF")
    ap.add_argument("--milp-gap", type=float, default=0.01,
                    help="milp strategy: stop a solve once proven within this relative gap of optimal")
    ap.add_argument("--milp-gpu", action="store_true",
                    help="milp strategy: also solve for the GPUs when every ready GPU task is a forecast")
    ap.add_argument("--plan-time-limit", type=float, default=20.0,
                    help="cycleplan strategy: most seconds an early (before-the-barrier) solve may take; "
                         "the actual limit is min(this, estimated time until the barrier - 2 s)")
    ap.add_argument("--plan-late-limit", type=float, default=2.0,
                    help="cycleplan strategy: seconds per late solve (after the barrier, when no early "
                         "plan was possible, e.g. no estimates yet)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="run")
    # context and KV-cache management (CONTEXT_KV_PLAN.md); defaults = the original stateless runtime
    ap.add_argument("--context", default="none", choices=POLICIES, help="what history the LLM prompts carry")
    ap.add_argument("--ctx-window", type=int, default=4, help="turns kept by window/summary")
    ap.add_argument("--ctx-high", default="auto", help="chunked: compact above this many tokens (int or auto)")
    ap.add_argument("--ctx-high-floor", type=int, default=0,
                    help="with --ctx-high auto: high mark at least this many tokens (0 = off; ~3 turns with "
                         "--kv-hints and schedule-aware eviction)")
    ap.add_argument("--ctx-low", default="auto", help="chunked: compact down to this many tokens (int or auto)")
    ap.add_argument("--ctx-retention", type=float, default=0.6, help="auto marks: share of the KV pool for histories")
    ap.add_argument("--ctx-summary", default="template", choices=["template", "llm"])
    ap.add_argument("--ctx-layout", default="turns", choices=["turns", "inline"],
                    help="inline: history as text after this week's turn (the layout without re-ordering)")
    ap.add_argument("--ctx-prewarm", default="off", choices=["off", "compacted", "all"],
                    help="warm the next prefixes while the LLM is idle (after each cycle's LLM work)")
    ap.add_argument("--kv-hints", action="store_true",
                    help="send schedule hints as request ids (for the KV eviction plugin on the server)")
    ap.add_argument("--kv-hint-order", default="observed", choices=["observed", "planned"],
                    help="hint positions: the order calls are actually dispatched in, the next cycle predicted "
                         "to repeat it (observed), or the county-order plan used before (planned)")
    ap.add_argument("--llm-concurrency", type=int, default=0,
                    help="N > 0: LLM tasks run on N threads instead of the GPU workers (0 = as before)")
    ap.add_argument("--directive-style", default="explicit", choices=["explicit", "mixed", "rule"],
                    help="mixed: history-dependent phrasings of the government's target, with ground truth; "
                         "rule: the same target (the policy rule's choice) stated explicitly every cycle, the "
                         "all-correct counterpart of mixed")
    ap.add_argument("--state-bulletin", default="off", choices=["off", "first", "last", "auto"])
    ap.add_argument("--llm-affinity", default="off", choices=["off", "sticky"],
                    help="sticky: each county's LLM calls always go to the same server")
    ap.add_argument("--burst-order", default="fifo", choices=["fifo", "serpentine"],
                    help="serpentine: reverse the county order of LLM calls on odd cycles")
    ap.add_argument("--max-model-len", type=int, default=8192, help="must match the server's --max-model-len")
    ap.add_argument("--kv-pool-tokens", type=int, default=0, help="KV pool per server (from the vLLM log)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.30, help="vLLM --gpu-memory-utilization (estimates)")
    ap.add_argument("--no-llm-metrics", action="store_true", help="do not scrape the servers' /metrics")
    a = ap.parse_args()

    fips_list = [f.strip() for f in a.counties.split(",") if f.strip()]
    outdir = os.path.join("outputs", "runtime", f"{a.strategy}_{a.mode}_{a.tag}")
    os.makedirs(outdir, exist_ok=True)
    cfgfiles = make_configs(outdir)
    ports = [int(p) for p in a.llm_ports.split(",")]
    high, low, kv_pool = resolve_marks(a, len(fips_list), len(ports), len(a.gpus.split(",")))
    cfg = {"strategy": a.strategy, "mode": a.mode, "cycles": a.cycles, "period": a.period,
           "first_day": a.first_day, "forecast_days": a.forecast_days, "cf_iters": a.cf_iters,
           "epochs": a.epochs, "bootstrap_epochs": a.bootstrap_epochs, "seed": a.seed, "burn_in": 14,
           "cache_dir": os.path.join("outputs", "runtime", "_cache"), "gov_tol": a.gov_tol,
           "n_worlds": a.world_iters, "profile_alpha": a.profile_alpha, "profile_init": a.profile_init,
           "milp_time_limit": a.milp_time_limit, "milp_gap": a.milp_gap, "milp_gpu": a.milp_gpu,
           "plan_time_limit": a.plan_time_limit, "plan_late_limit": a.plan_late_limit}
    spec = {"gpus": [int(g) for g in a.gpus.split(",")], "llm_ports": [int(p) for p in a.llm_ports.split(",")],
            "llm_model": a.llm_model, "cpu_workers": a.cpu_workers, "cpu_threads": a.cpu_threads,
            "config_gpu": cfgfiles["cuda"], "config_cpu": cfgfiles["cpu"], "seed": a.seed, "gov_tol": a.gov_tol}
    # context and KV-cache management (kept apart from the lines above, which other branches extend)
    cfg.update({"context": a.context, "ctx_window": a.ctx_window, "ctx_high": high, "ctx_low": low,
                "ctx_summary": a.ctx_summary, "llm_affinity": a.llm_affinity, "burst_order": a.burst_order,
                "n_llm_servers": len(ports), "max_model_len": a.max_model_len, "kv_pool_tokens": kv_pool,
                "ctx_layout": a.ctx_layout, "ctx_prewarm": a.ctx_prewarm, "kv_hints": a.kv_hints,
                "kv_hint_order": a.kv_hint_order,
                "llm_concurrency": a.llm_concurrency, "directive_style": a.directive_style,
                "state_bulletin": a.state_bulletin, "llm_ports": ports, "llm_model": a.llm_model,
                "llm_metrics_urls": [] if a.no_llm_metrics else [f"http://127.0.0.1:{p}" for p in ports]})
    spec["llm_threads"] = a.llm_concurrency
    assert len(spec["llm_ports"]) == len(spec["gpus"]), "one vLLM port per GPU"
    json.dump({"cfg": cfg, "spec": spec, "argv": sys.argv}, open(os.path.join(outdir, "run_config.json"), "w"),
              indent=2)

    counties = {}
    for f in fips_list:
        obs = pd.read_csv(f"data/processed_data/{f}/202010-202104/daily_data.csv")["cases_singular"].values
        n = len(pd.read_pickle(f"populations/pop{f}/age.pickle"))
        counties[f] = CountyState(f, n, truth_params(f), obs)

    for stale in ("llm_inputs.jsonl", "context_events.jsonl"):        # appended to during the run
        if os.path.exists(os.path.join(outdir, stale)):
            os.remove(os.path.join(outdir, stale))
    print(f"[runtime] context={a.context} (high={high}, low={low}, KV pool={kv_pool}) "
          f"affinity={a.llm_affinity} kv_hints={a.kv_hints} llm_concurrency={a.llm_concurrency}", flush=True)

    print(f"[runtime] {a.strategy}/{a.mode} counties={fips_list} gpus={spec['gpus']} "
          f"cpu={a.cpu_workers}x{a.cpu_threads} -> {outdir}", flush=True)
    pool = ResourcePool(spec)
    sched = None
    try:
        prof = Profiler(cfg, alpha=a.profile_alpha, n_agents={f: c.n_agents for f, c in counties.items()})
        if a.profile_init:
            prof.load(a.profile_init)
        sched = STRATEGIES[a.strategy]()
        sched.seed = a.seed
        if hasattr(sched, "time_limit"):
            sched.time_limit = a.milp_time_limit
            sched.milp_gpu = a.milp_gpu
            sched.mip_rel_gap = a.milp_gap
        if hasattr(sched, "plan_time_limit"):
            sched.plan_time_limit = a.plan_time_limit
            sched.late_time_limit = a.plan_late_limit
            sched.mip_rel_gap = a.milp_gap
        orch = Orchestrator(cfg, sched, pool, counties, outdir, NAMES, profiler=prof)
        t0 = time.time()
        setup = orch.setup()
        print(f"[runtime] setup {time.time() - t0:.1f}s {setup}", flush=True)
        total = orch.run()
        summary, cycles, by_kind = summarize(orch.trace, {"gpu": len(spec["gpus"]), "cpu": a.cpu_workers},
                                             total, setup, counties, outdir, cfg, context=orch.ctx.summary())
    finally:
        if sched is not None:
            sched.close()
        pool.shutdown()
    print(cycles.round(2).to_string(index=False))
    print(by_kind.to_string())
    print("[profile] per-day rates (EMA): gpu_calib s/epoch-day, gpu_cf s/run-day, cpu_sim s/world-day")
    print(pd.DataFrame({f: prof.per_day(f) for f in fips_list}).T.to_string(float_format="{:.4g}".format))
    print(f"[runtime] total {total:.1f}s, mean cycle {summary['mean_cycle_makespan_s']:.1f}s, "
          f"util {summary['utilization']} -> {outdir}", flush=True)


if __name__ == "__main__":
    main()
