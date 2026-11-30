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
    a = ap.parse_args()

    fips_list = [f.strip() for f in a.counties.split(",") if f.strip()]
    outdir = os.path.join("outputs", "runtime", f"{a.strategy}_{a.mode}_{a.tag}")
    os.makedirs(outdir, exist_ok=True)
    cfgfiles = make_configs(outdir)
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
    assert len(spec["llm_ports"]) == len(spec["gpus"]), "one vLLM port per GPU"
    json.dump({"cfg": cfg, "spec": spec, "argv": sys.argv}, open(os.path.join(outdir, "run_config.json"), "w"),
              indent=2)

    counties = {}
    for f in fips_list:
        obs = pd.read_csv(f"data/processed_data/{f}/202010-202104/daily_data.csv")["cases_singular"].values
        n = len(pd.read_pickle(f"populations/pop{f}/age.pickle"))
        counties[f] = CountyState(f, n, truth_params(f), obs)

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
                                             total, setup, counties, outdir, cfg)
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
