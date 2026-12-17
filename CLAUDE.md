# CLAUDE.md — CSE 585 project: runtime for periodically synced LLM-agent epidemic simulation

Project (mid-semester deck, `CSE585 Mid-semester Presentation.pptx`): *Scalable Epidemic Simulation with LLM
Agents — scheduling and context management under limited compute.* Goal: minimise **per-cycle (per-day)
simulation wall time** for many regions within a fixed CPU/GPU budget, then compare against baselines.

This file is the working plan + conventions. The epidemic model itself is documented in `README_EPI.md`
(do not duplicate it here). Status markers: `[ ]` todo, `[~]` in progress, `[x]` done.

Context and KV-cache management evaluation (arms, metrics, how to run): `CLAUDE-context-kv.md`.

---

## 1. Runtime flow (one sync cycle)

```
            day t (barrier: all counties at the same day)
                 │
   ┌─────────────▼──────────────┐   GPU task per county
   │ GovernmentAgent            │   forecast = (re)calibrate on observed cases ≤ t
   │  forecast(county, t)       │            + 4 CF forward runs over [t, t+P):
   │                            │              CF1 all open, CF2 school closed/work open,
   │                            │              CF3 school open/work closed, CF4 all closed
   │  → NL instruction          │   ranks the 4 CFs, writes a natural-language directive
   └─────────────┬──────────────┘
                 │ text
   ┌─────────────▼──────────────┐   GPU task (LLM call)
   │ RegionalAgent (one/county) │   NL directive + county state → validated params JSON
   │  interpret(instr, state)   │   {school_closed, work_closed, ...}
   └─────────────┬──────────────┘
                 │ params
   ┌─────────────▼──────────────┐   CPU task (1 per county, uses N cores)
   │ CPUForwardSim              │   advance the county ABM from t to t+P with those params,
   │  step(county, params, P)   │   checkpoint state, return S,E,I,R,V + cases
   └─────────────┬──────────────┘
                 ▼
            barrier → t += P → next cycle
```

There is **one government agent** for all regions, so a cycle runs in stages with barriers between them:
(1) government forecasting for every county, (2) the government sends directives to all regions, then the regional
LLM calls run, (3) the CPU forward simulations run. CPU simulations never overlap with government forecasting:
they need the directives, and the next forecast needs their results. The only possible overlap is between regional calls
(GPU) and CPU simulations of different counties inside stages 2→3. The scheduler decides which ready task gets
which free GPU/CPU inside each stage. That decision is the research object.

**Dependency (confirmed 2026-11-21):** a county's forecast for cycle k+1 needs only *that county's*
simulation result from cycle k. Only the government's final directive step (cheap) needs all counties. So
two runtime modes exist:
- `strict` — the stage barriers above (baseline mode).
- `pipelined` — county A's forecast for cycle k+1 starts as soon as A's simulation for cycle k is done; the
  directive step is the only global barrier. A county's own simulation never overlaps its own forecast.

### Counties

Smoke set (3): **01031** Coffee AL (48,113 agents), **13013** Barrow GA (76,182), **17037** DeKalb IL (93,295).

Main set (10) = smoke set + 7, sized 17.7k–276k (~15×, with 2 large ones), all with P0 networks/populations/cases
copied from `~/COVID-ABM/epi-diff-abm-dev`:

| FIPS | county | agents | networks |
|---|---|---|---|
| 38093 | Stutsman ND | 17,690 | 0.25 GB |
| 26041 | Delta MI | 35,874 | 0.45 GB |
| 01031 | Coffee AL | 48,113 | 0.24 GB (npz) |
| 13013 | Barrow GA | 76,182 | 1.1 GB |
| 19169 | Story IA | 84,808 | 1.1 GB |
| 17037 | DeKalb IL | 93,295 | 1.3 GB |
| 42013 | Blair PA | 118,769 | 1.7 GB |
| 37133 | Onslow NC | 167,212 | 2.2 GB |
| 53035 | Kitsap WA | 259,284 | 3.6 GB (large) |
| 34015 | Gloucester NJ | 276,374 | 4.1 GB (large) |

Later: **20 and 30 counties** (more from the ~150 COVID-ABM counties with P0 networks; the list with agent counts can be
regenerated from `~/COVID-ABM/epi-diff-abm-dev/data/networks/covid_output_p0/*/P0_BUILD.txt`). Above
~30 counties, symlink networks from Turbo instead of copying (home quota 80 GB).

## 2. Code layout (built 2026-11-21; profiler, lrcf, milp 2026-11-26; cycleplan 2026-11-27)

```
runtime/
  county.py          CountyState: fips, day t, calibrated params, sim checkpoint path, history of decisions
  sim_engine.py      CountySimulator — one county's runner on one device; run(state, start_step, n) + checkpoints
  forward_sim.py     CPUForwardSim — world step [t, t+P) with the regional closures and the TRUE params
  forecaster.py      GPU calibration (warm start, loss cut at day t) + CF1–4 forward runs (device=cuda)
  gov_agent.py       GovernmentAgent — calls forecaster, turns CF outcomes into an NL directive
  regional_agent.py  RegionalAgent — LLM prompt -> JSON params (schema-validated, retry once, fallback = keep)
  llm_client.py      thin client to a local vLLM OpenAI-compatible server (one resident model)
  tasks.py           Task(kind ∈ {GOV, REGIONAL, SIM}, county, cycle, deps, est_time)
  resources.py       ResourcePool(n_gpu, n_cpu_workers); GPU/CPU worker processes
  schedulers/
    base.py          Scheduler.pick(ready_tasks, free_resources) -> assignments
    sequential.py    baseline 0: one task at a time, county order
    fifo.py          baseline 1: FIFO by ready time per resource type (ties: random county order)
    lrcf.py          lrcf: ready task with the longest remaining chain (est + longest dependent chain, profiled)
                     -> the worker freed first; lpt: same by own est only. No estimates -> FIFO order
    milp.py          rolling min-makespan MILP (HiGHS via scipy) for the CPU slots, re-solved with current
                     estimates whenever ready SIMs > free CPU workers; stops at --milp-gap (1 %) or
                     --milp-time-limit (10 s); uses the best assignment found unless the LRCF plan is predicted
                     faster (then LRCF); --milp-gpu: also when only forecasts are ready. milp_solves.csv
    cycleplan.py     whole-cycle plan (pipelined mode): one MILP plans week k's SIMs + week k+1's forecasts
                     (min time to the next barrier), solved in a background process as soon as week k's last
                     forecasts have started (limit min(--plan-time-limit 20 s, time to barrier - 2 s));
                     one plan per week, no re-solve; LRCF until a plan is ready. plan_solves.csv
  profiler.py        EMA wall time per simulated day per (county, stage): GPU calib s/epoch-day, GPU CF s/run-day,
                     CPU SIM s/world-day, + per-task overhead (LLM tasks: per-task EMA). Orchestrator sets
                     Task.est_time for ready tasks; writes profile.json + profile_history.csv; summary has
                     estimate_error. --profile-alpha (0.5), --profile-init <earlier profile.json> to warm-start
  orchestrator.py    cycle loop: build task DAG, dispatch via scheduler, barrier, event trace
  metrics.py         aggregate the trace -> per-cycle makespan, queue wait, utilisation, peak GPU mem
  context/           (context-kv branch) per-county conversation threads, context policies, compaction,
                     prompt builder, KV budget; pure Python
  kv/                (context-kv) KV-cache management: schedule hints, eviction queues, vLLM patch, and a
                     vLLM-equivalent block-cache model for the simulator; pure Python
  directives.py      (context-kv) history-dependent directive styles + ground truth (opt-in)
  llm_fake.py        fake LLM with a simulated prefix cache (tests, dry runs)
  cf.py, names.py    CF names/levers and county names (torch-free)
kvplugin/sitecustomize.py   loads runtime.kv's eviction policy into vLLM when KV_POLICY is set (PYTHONPATH=kvplugin)
run_runtime.py       CLI: --strategy {sequential,fifo,...} --counties ... --cycles --period --gpus --cpus
scripts/runtime_job.sbatch   2-GPU job: MPS + one vLLM per GPU, then each strategy; scripts/compare_runs.py
scripts/pkl_to_npz_networks.py   networkx .pkl -> .npz edge lists (verified identical; 34015 init 393 s -> seconds)
scripts/llm_replay.py, scripts/replay_job.sbatch   LLM-only replay of a run (1 GPU), for the context/KV study
scripts/kv_sim.py, directive_suite.py, plot_context.py   KV simulator, directive suite, figures (context/KV study)
scripts/w4_synth.py  synthetic periodic workload (W4) through the KV simulator (CPU)
scripts/hint_order.py  KV hints under the runtime's real call orders (FIFO grouped, LRCF) through the simulator (CPU)
scripts/context_kv_eval.sh, context_kv_metrics.py   the context/KV evaluation (CLAUDE-context-kv.md) and its metrics
scripts/context_kv_eval_2gpu_16k.sh, plot_context_kv_16k.py   its memory-short run (16k tokens per server) and per-week figures
smoke_tests_3090/    context/KV smoke tests on one RTX 3090 (clarity3): results, figures, tables, run scripts
tests/               python -m pytest tests/  (no GPU/torch; golden request bodies, context layer, fake-pool runtime)
outputs/runtime/<strategy>_<mode>_<tag>/   trace.jsonl/csv, cycles.csv, summary.json, epi_/stages_/decisions_<fips>
outputs/runtime/_cache/   world warm-up checkpoints + government bootstrap calibrations (shared by all strategies)
```

Rules
- Strategies differ **only** in the scheduler; agents, sim, inputs, seeds and hardware are identical across
  strategies (matched comparison, deck slide 5).
- Every task logs `submit, start, end, resource, kind, county, cycle, peak_gpu_mem` to `trace.jsonl`.
- Epidemic outputs must be **identical** across strategies for the same seed (scheduling must not change
  results). This is a correctness check run after every new strategy.
- Model code (`abm_nets.py`, `covid_abm/`, `agent_torch/`) is changed only where the runtime needs a hook
  (resume from checkpoint, loss cutoff at day t, CF window). Keep such edits small and listed in §6.

## 3. Phase 1 plan — set up and get baseline scores

- [x] **P1.1 Copy counties**: all 9 copied (populations, cases, P0 networks), networks converted to `.npz`
      (verified identical, `.pkl` deleted; networks are gitignored, 4.3 GB, source COVID-ABM `covid_output_p0`).
- [x] **P1.2 Environment**: `.venv` (py3.11, requirements.txt); `.venv-llm` -> Turbo `cse585/venv-llm` (vLLM 0.34);
      Qwen2.5-7B-Instruct in `HF_HOME=/nfs/turbo/coe-alrodri/pkbiswas/cse585/hf_cache`.
- [x] **P1.3 CPUForwardSim** + checkpoints: chained 14+7 == one-shot 21 days, bit-identical (cases + stages).
- [x] **P1.4 Forecaster**: warm-start calibration (simulates [0, t) only) + CF1–4 from the world checkpoint.
- [x] **P1.5 Agents**: government directive (LLM, rule pre-evaluated in the table) and regional JSON (LLM).
- [x] **P1.6 Runtime**: tasks, pool, orchestrator (strict/pipelined), Sequential + FIFO, metrics, compare script.
- [x] **P1.7 Smoke** (session GPU, 1 GPU + 2×3 CPU, 2 cycles, 5 epochs, 3 CF iters): 3 counties, Sequential
      22.3 s/cycle, FIFO 21.6 s/cycle; epi outputs identical; decision consistency 6/6; 0 fallbacks.
- [x] **P1.7c** True parameters for all 10 counties in `data/truth_params/<fips>.txt` (copied from COVID-ABM
      `results/<fips>/Nature/cft_poisson_lam25/calibration/`, same window and recipe; see README there).
- [x] **P1.8 Baseline run**: **FIFO only** (user 2026-11-21; no Sequential run) on the **10-county set**, strict,
      4 weekly cycles, 30 worlds, **2 GPUs + 2 CPU workers × 8 threads** → `outputs/runtime/fifo_strict_baseline10_w30/`,
      copied to `baselines/fifo_strict_10cty_w30/`. Job 28215373 (2026-11-22).

### THE BASELINE: FIFO, 30 worlds, 2×8 CPU (job 28215373, 2026-11-22) — saved in `baselines/fifo_strict_10cty_w30/`

Mean cycle **284.2 s** (274.7 / 283.5 / 279.4 / 299.1), total 1137 s, GPU util 0.44, CPU util 0.48.
Forecast stage 109→145 s + CPU stage 145–163 s per cycle (stages strictly sequential). SIM tasks (8 threads)
range 5.9 s (38093) to 65.4 s (34015); total SIM work 253–289 s/cycle, so 2 workers need ≥ 136 s/cycle on
average (lower bound max(longest, total/2)); FIFO takes 156 s. Forecast 20.6–30.7 s per county; queue wait
forecast 45 / 109 s, SIM 31 / 96 s (mean / max). Peak ABM GPU 21.0 GB, 0 fallbacks, decision consistency 0.875.
All comparisons go against this run; tables + figures in `baselines/fifo_strict_10cty_w30/results/`.

## 3b. Phase 2 plan — proposed strategies and scaling

Expected benefits (analysis 2026-11-21), to be tested, not assumed:
- Within a strict stage the problem is P||Cmax. FIFO (list scheduling) ≤ 2× optimal, longest-first ≤ 4/3×.
  Gains are largest when task times differ a lot (county size) and #tasks/GPU is moderate. Expect ~5–20 %
  per stage. Near zero for 3 counties on 2 GPUs, and shrinking when #counties ≫ #GPUs.
- MILP over LRCF is small on plain makespan. Its value is extra constraints: GPU memory (forecasting +
  vLLM on 80 GB), tasks that need GPU and CPU together. Formulate it with those.
- Strict barriers cap utilisation at ~50 %. **Pipelining across cycles is the main lever** (up to ~2× when
  GPU and CPU work are comparable). Profiling + scheduling decide the order in which pipelined tasks run.
- Calibration cost grows with t (window up to day t). Over long horizons the GPU stage dominates more and more.
  A sliding-window calibration (warm start from a checkpoint at t−W) is an algorithmic option, kept separate.
- KV/context management mainly shows up in **peak GPU memory / regions supported**, not in makespan at
  this scale. It shows up in runtime only with many regions and long histories.

Replay findings (2026-11-26/27; the FIFO baseline's measured task times replayed through the real
orchestrator loop on a simulated clock; details and tables in `CLAUDE_david.md` §6):
- Pipelined mode, warm profile, 4 weeks: FIFO 837 s, LRCF 835 s, step-by-step MILP (`milp`) 830–837 s,
  whole-cycle plan (`cycleplan`) **753 s (10 % faster than LRCF)**. Only planning a week's simulations
  and the next forecasts together helps: the plan starts short simulations first so their counties'
  forecasts use the GPUs while the big simulations run. Balancing one step at a time (LRCF or MILP) is
  already within 1–2 % of the best for that step.
- The plan must be ready at the barrier (solved at the barrier: only 1 % gain), hence the early
  background solve. Estimate errors are not the limit (perfect estimates give about the same).
- Strict mode: LRCF 5–8 % faster than FIFO; the plan adds nothing (no overlap to exploit).

Experiments (10 → 20 → 30 counties; 4 → more cycles):
- [x] FIFO (strict) — Phase 1 baseline (job 28215373); Sequential not run (user 2026-11-21)
- [ ] FIFO (pipelined), real run — the fair baseline for the pipelined strategies
- [~] LRCF with profiled times — code + replay done, real run pending
- [~] Step-by-step MILP (`milp`, `--milp-gpu`) — code + replay done (no gain over LRCF), real run pending
- [~] Whole-cycle plan (`cycleplan`, pipelined) — code + replay + real-time solver check done, real run pending
- [ ] MILP with memory/multi-resource constraints
- [~] + KV-cache / context management (peak GPU memory, regions supported, decision consistency):
      the evaluation is `CLAUDE-context-kv.md` (branch `context-kv`)
- [ ] Correctness: identical epi outputs across all strategies for the same seed

## 4. Metrics (deck "success measures")

| metric | definition |
|---|---|
| cycle makespan | wall time from barrier k to barrier k+1 (headline: mean over cycles, "per-day runtime") |
| speedup | Sequential makespan / strategy makespan |
| queue wait | task start − task ready, by kind |
| utilisation | busy time / (makespan × units), GPU and CPU separately |
| peak GPU memory | max over GPU tasks (torch.cuda.max_memory_allocated + vLLM reservation) |
| regions supported | max counties with makespan ≤ a target, at fixed budget (later, needs more counties) |
| decision consistency | (later, KV/summary phase) same params with full vs summarised context |
| epi outputs | per county daily cases / S,E,I,R,V; must match across strategies |

## 5. Decisions (fill in when confirmed)

Confirmed 2026-11-21:
- LLM: **Qwen2.5-7B-Instruct via vLLM** (one resident OpenAI-compatible server on the GPU), used by the
  regional agents (and the government agent's directive text).
- Cycle: **weekly (P = 7 days), 4 cycles**, first decision at day 42 (after 4 observed weeks) → 28 sim days.
- Per-cycle calibration: **warm start from the previous cycle, 25 epochs, loss on reported cases < t**
  (observed before day 42, world-simulated after), then CF1–4 over the next 14 days, 5 iterations each.
  Cycle 0 starts from a 100-epoch bootstrap calibration at day 42 (setup, untimed, cached).
- Policy rule (placeholder, `--gov-tol`): acceptable = within 50 cases/100k of the best CF over 14 days;
  choose the fewest closures among acceptable.
- LLM serving: one vLLM per GPU under MPS, `--gpu-memory-utilization 0.30`, prefix caching **off** for the
  baselines (KV reuse is a Phase 2 strategy).
- Baseline budget (deck slide 3): **2 GPUs + 2×8 CPU cores**, one sbatch job on lh2200 (within the GPU
  limit; the ondemand GPU is not used for runs).
- **CPU split is fixed at 2×8 for every run and every strategy (user 2026-11-22)**: exactly **2 CPU worker
  processes, each with 8 torch threads** (`--cpu-workers 2 --cpu-threads 8`; these are the `run_runtime.py`
  defaults and what `scripts/runtime_job.sbatch` passes; each worker calls `torch.set_num_threads(8)` in
  `runtime/resources.py`). So at most 2 county SIM tasks run at once, one per worker. The sbatch job asks
  for 18 cores (16 for the SIM workers + 2 for the GPU workers / orchestrator). Do not change the split
  or try other splits without the user's instruction.
- **Runs use pipelined mode (user 2026-11-27).** Strict mode is kept only as the reference the Phase 1
  baseline was measured in; new strategies are tested and reported in pipelined mode.
- The vLLM server stays resident on the GPUs, which forecasting also uses. GPU/CPU workers are persistent processes (networks loaded and model compiled once, not per task).

## 6. Changes to model code (all default to the old behaviour)

- `agent_torch/core/runner.py` `step(num_steps, start_step=0)`: absolute day of the first step (resume).
- `agent_torch/core/runner.py` `runner.record_trajectory` (default True): skip per-substep CPU state copies.
- `covid_abm/substeps/new_transmission/transition.py` `forward`: `simulation_metadata.RUNTIME_SCHEDULE`
  {t: (school, occ)} replaces the observed closures on those days (CF 7 keeps it; CF 1–4 override it).

## 6b. Findings that shape the design (2026-11-21)

- **GPUs on lh2200 are Exclusive_Process**: vLLM and an ABM worker cannot share a GPU without **CUDA MPS**.
  `nvidia-cuda-mps-control -d` works as a user; the pipe dir must be a short path (`/tmp/mps_*`).
- **CPU forward sim is cheap**: 0.055 s/day for 01031, 0.35 s/day for 34015 (4 threads); a 7-day step is
  0.4–2.5 s. The `README_EPI.md` "3 min per iteration" was eval_net overhead, not the simulation itself.
- **GPU forecasting dominates**: calibration ≈ 25 ms per simulated day per epoch (01031, fwd+bwd), so 25
  epochs at t=70 ≈ 45 s; CF1–4 × 5 iters × 14 days ≈ 6 s; LLM calls 0.15–0.6 s.
  → In strict mode the CPU stage is ~5 % of a cycle, so pipelining across cycles gains little unless the CPU
  work grows (e.g. an ensemble of world realisations). Scheduling benefit sits on the GPU side.
- Government prompt: a 7B model did not apply the threshold rule from raw numbers (kept all open while
  claiming a reduction); the table now marks each option acceptable / not acceptable and the LLM picks the
  least restrictive acceptable one and writes the directive. `rule_cf` vs `agent_cf` is logged per decision.
- World "truth" = `data/truth_params/<fips>.txt` (COVID-ABM H2 calibrations). The government's calibration uses
  the world's own reported cases after first_day (observed data before).
- **Why the CPU step is cheap** (profiled 34015: 276k agents, 1.43M contact edges/day, 0.29 s/day on 4
  threads): a day is vectorised gather (`index_select`, ~60 %) + `scatter_add` + one `bernoulli` per agent,
  with no per-agent Python loop. The `README_EPI.md` own `run.sh` (7 days, CPU) takes 12 s in total here, not 3 min. Per cycle the
  CPU step simulates 7 days while the forecaster simulates ~1,300 (calibration, with backward) + 280 (CFs), so
  the GPU dominates even though it is ~16× faster per simulated day. The CPU becomes a bottleneck with an
  ensemble world step (e.g. 30 runs), much larger regions, or many counties per CPU worker.
- **GPU forecast time barely depends on county size**: 34015 (276k agents) calibrates at 1.24 s/epoch (t=70,
  peak 10 GB) vs ~1.7 s for 01031 (48k); CF1–4 4.7 s vs 6.4 s. The GPU is kernel-launch bound at these sizes,
  so forecast tasks are near-uniform and longest-first has little to reorder. Heterogeneity has to come from
  elsewhere (different epochs/horizons per county, LLM context length, more counties than GPUs, mixed GPUs).
- Regional world simulation: **30 parallel worlds** per county (user 2026-11-21, `--world-iters 30`, default).
  **Every run uses 30 worlds (user 2026-11-22); no 1-world runs.**
  World i continues its own trajectory with random stream i; reported cases = ensemble mean (sd kept);
  government CF forecasts start from world 0. Compact world checkpoint = disease_stage, infected_time,
  next_stage_time + daily_infected/daily_deaths (all other state tensors never change; verified). Chained ==
  one-shot for every world. Cost per SIM task (7 days, 30 worlds, 8 threads): 12 s 01031, 65 s 34015; checkpoints
  19 MB / 108 MB, previous one deleted after each step.

## 7. Environment and conventions

- Cluster: Great Lakes, lab node lh2200 (4× A100-80GB, shared). The ondemand session holds 1 GPU.
  Batch GPU jobs: at most 2 at once unless the user says otherwise; never take the 4th GPU.
- Confirm the plan and open decisions with the user before new runs or engine edits; show smoke results first.
- `results/`, `result_graphs/`, `outputs/` are not committed. Do not commit unless asked.
- Python: use `.venv/bin/python` (the system python has no pandas/torch-compatible stack).
