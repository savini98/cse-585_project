# CLAUDE_david.md — profiler, LRCF, MILP and whole-cycle plan schedulers (2026-11-26, plan 2026-11-27)

This adds an online task-time **profiler** and three scheduling strategies to the runtime: **LRCF**, its
simpler variant **LPT**, a rolling **MILP** that uses LRCF as a safety net, and a **whole-cycle plan**
(`cycleplan`) that plans one week's simulations and the next week's forecasts together. This file explains how
each algorithm works, how to run it, what it writes, and what the offline tests showed. No real GPU run
of the new strategies has been made yet.

No new dependencies: the MILP uses `scipy.optimize.milp` (the HiGHS solver), and SciPy is already in
`requirements.txt`.

Contents
1. Profiler: moving-average time per simulated day
2. LRCF and LPT schedulers
3. Rolling MILP scheduler
3b. Whole-cycle plan scheduler (`cycleplan`)
4. How to run: flags and examples
5. New outputs
6. Offline test results (baseline replay)
7. Files changed
8. Caveats and next steps

---

## 1. Profiler: moving-average time per simulated day

File: `runtime/profiler.py`. It learns, while the runtime runs, how long each region's tasks take, and
predicts how long the next ones will take. It only observes; it never changes what runs, so FIFO and
Sequential behave exactly as before.

### What is measured

Every task's wall time is split into parts that scale with the number of simulated days, plus a fixed
part. Each part keeps its own moving average **per county**:

| task | resource | per-day part(s) | "days" it divides by | fixed part |
|---|---|---|---|---|
| `GOV_FORECAST` | GPU | calibration | `epochs × t` (each epoch re-simulates days [0, t), forward + backward) | rest of the task (checkpoint load, setup) |
| | | counterfactual runs | `4 CFs × cf_iters × horizon` (no-grad forward runs) | |
| `SIM` | CPU | world simulation | `n_worlds × period` | rest of the task (checkpoint I/O) |
| `GOV_DIRECTIVE`, `REGIONAL` | GPU (LLM) | none | — | the whole task time |

A "day" is one simulated day of one run (one calibration epoch, one CF run, or one world). The
per-day parts come from the timers already inside the tasks (`calib_s`, `cf_s`, `sim_s`); the fixed part
is the task's wall time minus those.

**Why divide by days?** Calibration gets longer every cycle because it covers [0, t) and t grows. Its
time *per epoch-day* stays steady, so a per-day average predicts the next cycle correctly, while a plain
average of task times would always lag behind.

### Moving average

Each value is an exponential moving average (EMA):

```
first observation:  ema = x
afterwards:         ema = alpha * x + (1 - alpha) * ema        (alpha = --profile-alpha, default 0.5)
```
Higher alpha reacts faster to change; lower alpha smooths noise more.

### Prediction

```
GOV_FORECAST:  rate_calib[c] * epochs * t  +  rate_cf[c] * 4 * cf_iters * horizon  +  fixed[c, GOV_FORECAST]
SIM:           rate_sim[c] * n_worlds * period                                    +  fixed[c, SIM]
LLM tasks:     fixed[c, kind]
```

**Regions not measured yet** borrow from the regions measured so far:
- GPU rates: plain mean over the measured counties (GPU time depends little on county size).
- CPU SIM rate: mean rate *per agent* × this county's agent count (CPU time grows with county size).

If nothing of that kind has been measured at all (the very first tasks of a run), the estimate is
`None`. Schedulers treat that as 0, which makes them fall back to FIFO order.

**Warm start.** `--profile-init <earlier run>/profile.json` starts the estimates from an earlier run, so
cycle 0 already has estimates. Without it, only the first task of each type is unestimated.

### How it is wired in

- The orchestrator owns one profiler for every strategy (`runtime/orchestrator.py`).
- Before each scheduling decision it sets `task.est_time = profiler.predict(task)` on every ready task.
  The value at dispatch is what gets logged.
- After each finished task it calls `profiler.observe(task, result)`, then the scheduler's
  `on_complete`.
- Schedulers can read `task.est_time`, or call `self.profiler.predict(task)` /
  `self.profiler.per_day(county)` for any task.

---

## 2. LRCF and LPT schedulers

File: `runtime/schedulers/lrcf.py`. Strategies `lrcf` and `lpt`.

### The rule

Whenever workers of a type (GPU or CPU) are free:
1. Rank the ready tasks of that type by **priority**, longest first.
2. Rank the free workers by **when they became free**, earliest first.
3. Hand task 1 to worker 1, task 2 to worker 2, and so on.

So the most time-consuming task goes to the worker that freed up first. Running tasks are never
interrupted, and no worker is left idle while a task of its type is ready. Ties are broken by ready time,
then creation order. With no estimates at all, this is exactly FIFO.

### Priority: `lrcf` vs `lpt`

- **`lpt`** (longest processing time first): priority = the task's own estimated time.
- **`lrcf`** (longest remaining chain first): priority = the task's own estimate **plus the longest
  chain of tasks that depend on it**, to the end of the run:
  ```
  rank(task) = est(task) + max(rank(s) for s in successors(task), default 0)
  ```
  All estimates come from the profiler, GPU and CPU alike.

### What this means per stage (strict mode)

| task | its chain | so it is ordered by |
|---|---|---|
| `GOV_FORECAST` | every forecast feeds every county's directive (one government decides for all), so the chain after it is the same for all | its own GPU estimate (longest forecast first) |
| `GOV_DIRECTIVE` | directive (GPU) → regional (GPU) → SIM (CPU) → next cycle (same for all) | directive + regional + **SIM** estimate |
| `REGIONAL` | regional (GPU) → SIM (CPU) → next cycle | regional + **SIM** estimate |
| `SIM` | → next cycle's forecasts (same for all) | its own CPU estimate (longest SIM first) |

The LLM calls are all about the same length (directive ≈ 0.5–0.6 s, regional ≈ 0.2 s), so in practice
the **SIM estimate decides** the order of the LLM calls: the county with the longest CPU simulation gets
its LLM calls first, so its SIM starts first. That is the main reason `lrcf` beats `lpt`: ranking LLM
calls by their own (nearly equal) times does nothing useful.

Forecast times are *not* uniform (22–33 s across the 10 counties in the baseline, about a 45 % spread),
so ordering forecasts by their profiled estimates also matters.

In **pipelined** mode a county's chain also runs through its own next-cycle forecast, so a regional
call's priority is regional + SIM + that county's next forecast + the shared rest.

**Limitation:** only *ready* tasks are ranked. If a lower-priority task is the only one ready when a
worker frees up, it starts; the scheduler never holds a worker idle for a task that is not ready yet.

---

## 3. Rolling MILP scheduler

File: `runtime/schedulers/milp.py`. Strategy `milp`. It is a subclass of LRCF, so falling back to LRCF is
just calling the parent class.

### The model (CPU slots)

Solved with HiGHS through `scipy.optimize.milp`:

```
p_i   estimated duration of ready SIM task i                   (profiler estimate)
r_s   estimated remaining time on CPU slot s                   (estimate - time since dispatch, >= 0;
                                                                0 for a free slot)
x_is  1 if pending task i runs on slot s, else 0
M     time until all running and pending tasks finish

minimize M
subject to   sum_s x_is = 1                 for every pending task i
             r_s + sum_i p_i * x_is <= M    for every CPU slot s
```

### Rolling: re-solved at every decision

All estimates change whenever a task finishes, so the assignment is recomputed every time a CPU worker
is free **and** more SIMs are ready than there are free workers:

1. Build the model from the **current** estimates and the time each busy worker has already run.
2. Solve, bounded by a time limit and an optimality gap (below).
3. Dispatch only to the free workers: each gets the highest-priority (LRCF rank) task the solver put on
   it. Order within a slot does not change M, so this choice is free.
4. A free worker the solution left empty still gets the highest-priority remaining task (moving a task
   onto an idle worker cannot increase M), so no worker idles while work is waiting.
5. Everything else is re-planned at the next event with new estimates.

If no more SIMs are ready than there are free workers, every ready SIM starts at once and no solve is
needed.

### Time limit, gap, and when LRCF is used instead

This assignment problem is NP-hard, so with many regions the solver can find a good assignment long
before it can *prove* that assignment optimal. The solve therefore stops at whichever comes first:
- it has an assignment **proven within `--milp-gap` of optimal** (default 1 %). The estimates are only
  accurate to about 5–10 %, so a tighter proof buys nothing; or
- **`--milp-time-limit`** seconds have passed (default 10). It then returns the best assignment found so
  far, even though optimality is not proven.

An assignment found before the limit is not guaranteed to be good; early on it can be worse than plain
longest-first. So whatever the solver returns (optimal or not) is compared with the **LRCF plan**: the
predicted finish time M of assigning the same pending tasks in LRCF order, each to the slot that frees
first, using the same estimates. For that one decision:
- the solver's assignment is used if its predicted M is **no worse** than the LRCF plan's;
- **LRCF** is used if the solver's assignment is worse, if the solver found no assignment at all within
  the limit, or if some estimate is still unknown (start of a run without a warm start).

So the MILP can only improve on LRCF's predicted makespan, never make it worse.

Note: each solve blocks the dispatch loop while it runs (no other task is dispatched until it returns).
If a solve uses the whole limit, that time is lost for every waiting worker, so a smaller limit (for
example 1–2 s) may be better at large scale. `milp_solves.csv` shows how long the solves really take.

### GPU: LRCF by default, MILP opt-in for forecasts

The makespan objective only asks when the currently ready tasks finish. It cannot see what a task
unlocks:
- Regional LLM calls should finish **in the order of the CPU simulations they unlock** (LRCF's chain
  priority), not all as early as possible. A makespan MILP would order them arbitrarily.
- A solve (about 10–100 ms) costs about as much as an LLM call (0.15–0.6 s).

Forecasts are the one GPU case where the model fits: in strict mode they all feed one global directive
step, so finishing all of them early is the right goal. `--milp-gpu` turns the MILP on for the GPUs
**only when every ready GPU task is a forecast**; any other GPU queue stays on LRCF.

Taking downstream work into account properly would need order-within-slot variables (a job-shop style
model). That fits the planned MILP with GPU-memory constraints (CLAUDE.md §3b).

---

## 3b. Whole-cycle plan scheduler (`cycleplan`)

File: `runtime/schedulers/cycleplan.py`. Meant for **pipelined mode**: there, the only point where all
counties line up is "all forecasts of the week are done" (the instructions need all of them). This
scheduler plans everything from one such point to the next in a single solve.

### Why
The step-by-step MILP (section 3) balances one step at a time, so it cannot see that the order of the
simulations on the CPU decides when each county's next forecast can start on a GPU. In the replay it
was no better than LRCF. Planning the simulations and the next forecasts together is what helps:
the plan usually starts the **short** simulations first, so their counties' forecasts can use the
GPUs while the big simulations are still running (the opposite of LRCF's longest first).

### The model (one week)
From the barrier of week k to the barrier of week k+1, each county runs: instruction (GPU, short) →
county agent (GPU, short) → simulation of week k (CPU) → forecast of week k+1 (GPU).

- s_o: start of each simulation and forecast; p_o: its estimate (profiler).
- y_om = 1 if task o runs on worker m of its type; z_ab = 1 if a runs before b.
- Minimise C (time until the last task ends) + a tiny term that starts everything as early as possible.
- Each task on one worker; a worker runs one task at a time; a county's forecast starts after its
  simulation ends; C ≥ every end.
- The two short language-model steps are not planned one by one: they run first on the GPUs, in the
  planned order of their county's simulation, and the plan counts their estimated time as a delay.
- Last week: no next forecast, so the plan covers the simulations only.

The solver (HiGHS through SciPy) finds a good plan quickly but can rarely prove it is the best (the
proof for this kind of model is weak), so it usually runs to its time limit. Its best plan is used
anyway. Only the planned **order** is used: a free worker takes the ready task planned to start first.

### When it is solved
- **Early, in the background (normal case).** As soon as every forecast of week k has started (none
  left waiting), the plan of week k is solved as if the barrier were now. It runs in a separate solver
  process while the last forecasts finish, so it is ready at the barrier. Time limit =
  min(`--plan-time-limit`, estimated time until the barrier − 2 s), at least 1 s. The plan only uses
  estimates for those last forecasts' finish times, which barely matter: the plan decides the order
  after the barrier, not when the barrier happens.
- **Late**, only if no early plan was possible: with a cold start no simulation has run when week 0's
  last forecasts start, so there are no simulation estimates yet (rarer: the early solve found no
  plan). Then a solve is tried at every task finish after the barrier until one works (cold start: once
  the first simulations have finished), with `--plan-late-limit`.
- **No re-solve.** One plan per week. When a task finishes, only its own county's estimate changes, and
  that is used next week; a worker freed early or late simply takes the next task in the planned order.
  An earlier version re-solved when a task was more than 20 % off its estimate; in the replay that
  changed nothing (warm: never triggered; cold: 8 re-solves, same total time), so it was removed.

The main loop never waits for the solver. Until a plan is ready, for week 0's forecasts (no plan covers
them), and if the solver finds nothing or its process fails, LRCF decides.

### Cold start
With no profile, the first week has no simulation estimates, so the first plan starts in week 1 (LRCF
before that). Use `--profile-init` to plan from week 0.

---

## 4. How to run: flags and examples

### New flags of `run_runtime.py`

| flag | default | meaning |
|---|---|---|
| `--strategy` | `fifo` | now one of `sequential`, `fifo`, `lpt`, `lrcf`, `milp`, `cycleplan` |
| `--profile-alpha` | `0.5` | EMA weight of the newest observation (0 < alpha ≤ 1) |
| `--profile-init` | none | warm-start the profiler from an earlier run's `profile.json` |
| `--milp-time-limit` | `10.0` | `milp` only: max seconds per rolling solve; then the best assignment found is used if it is predicted to beat LRCF, otherwise LRCF |
| `--milp-gap` | `0.01` | `milp` only: stop a solve once its assignment is proven within this relative gap of optimal |
| `--milp-gpu` | off | `milp` only: also solve for the GPUs when every ready GPU task is a forecast |
| `--plan-time-limit` | `20.0` | `cycleplan` only: most seconds an early solve may take; the actual limit is min(this, estimated time until the barrier − 2 s), at least 1 s |
| `--plan-late-limit` | `2.0` | `cycleplan` only: seconds per late solve (after the barrier, when no early plan was possible, e.g. no estimates yet) |

`cycleplan` also uses `--milp-gap` (stop early once proven within this gap; rarely reached).

All other flags are unchanged. The new values are recorded in `run_config.json`.

### Examples

vLLM servers must already be running (one per GPU), as in `scripts/runtime_job.sbatch`. Use the
project's Python environment (`.venv/bin/python` per CLAUDE.md §7, or your own).

```bash
C10=38093,26041,01031,13013,19169,17037,42013,37133,53035,34015

# FIFO run (also writes profile.json for warm starts)
python run_runtime.py --strategy fifo --counties $C10 --gpus 0,1 --llm-ports 8000,8001 \
    --cpu-workers 2 --cpu-threads 8 --tag p10

# LRCF, warm-started from that run
python run_runtime.py --strategy lrcf --counties $C10 --gpus 0,1 --llm-ports 8000,8001 \
    --cpu-workers 2 --cpu-threads 8 --tag p10 \
    --profile-init outputs/runtime/fifo_strict_p10/profile.json

# rolling MILP for the CPU slots (10 s limit, 1 % gap), plus forecast-only GPU solves
python run_runtime.py --strategy milp --milp-time-limit 10 --milp-gap 0.01 --milp-gpu \
    --counties $C10 --gpus 0,1 --llm-ports 8000,8001 --cpu-workers 2 --cpu-threads 8 --tag p10 \
    --profile-init outputs/runtime/fifo_strict_p10/profile.json

# whole-cycle plan, pipelined mode (the setting it is made for), warm-started
python run_runtime.py --strategy cycleplan --mode pipelined \
    --counties $C10 --gpus 0,1 --llm-ports 8000,8001 --cpu-workers 2 --cpu-threads 8 --tag p10 \
    --profile-init outputs/runtime/fifo_pipelined_p10/profile.json

# pipelined mode for the others: add --mode pipelined
```

Keep `--cpu-workers 2 --cpu-threads 8` (CLAUDE.md §5: the CPU split is fixed for every run).

**Through the batch script:** `STRATEGIES="fifo lrcf milp" TAG=p10 sbatch scripts/runtime_job.sbatch`.
The script itself was not changed (account, node and environment paths are as before). Pass the new
flags through its `EXTRA` variable, e.g.
`EXTRA="--profile-init outputs/runtime/fifo_strict_p10/profile.json"`.

**Warm-start note:** the saved baseline (`baselines/fifo_strict_10cty_w30/`) was made before the profiler
existed, so it has no `profile.json`. A warm start needs one run with the new code first (any strategy).

---

## 5. New outputs

In `outputs/runtime/<strategy>_<mode>_<tag>/`:

| file / field | content |
|---|---|
| `profile.json` | final moving averages per (county, part); loadable with `--profile-init` |
| `profile_history.csv` | one row per update: cycle, county, kind, part, days, seconds, observed rate, EMA after the update, estimate at dispatch |
| `milp_solves.csv` | `milp` only: one row per solve — resource, pending / free / busy counts, solver status, `optimal` (proven within the gap), solve time, `M` (solver's predicted finish time), `M_lrcf` (LRCF plan's), a lower bound on M, and `fallback` (LRCF used) |
| `plan_solves.csv` | `cycleplan` only: one row per solve — week, early or not, number of tasks, time limit, solve time, solver status, planned C, gap, when the plan was adopted |
| `trace.jsonl` / `trace.csv`, new columns | `est_s` (estimate at dispatch), `priority_s` (LRCF rank), `assigned_by` (`lrcf`, `lpt`, `milp`, `plan`, or the strategy name) |
| `summary.json`, new key `estimate_error` | per task type: count, mean absolute % error and mean absolute error (s) of `est_s` vs the measured duration |

`run_runtime.py` also prints a per-county table of the current rates at the end of a run:
`gpu_calib_s_per_day` (s per epoch-day), `gpu_cf_s_per_day` (s per run-day), `cpu_sim_s_per_day`
(s per world-day).

---

## 6. Offline test results (baseline replay)

No real GPU run of the new code has been made. These checks drive the real `Orchestrator.run` loop with
a fake worker pool on a CPU (test scripts are not part of the repo).

### Profiler
Synthetic task times from a known per-day cost model: the profiler recovered every rate and fixed part
exactly; a region not yet measured got the CPU rate predicted from its size; with 10 % random noise, the
rates stayed within a few percent and estimates after the first cycle were off by about 6–10 %.

### Schedulers
The FIFO baseline's measured task times (10 counties, 4 weekly cycles, 2 GPU + 2 CPU workers, from
`baselines/fifo_strict_10cty_w30/trace.csv`) were replayed with a simulated clock. The FIFO replay gives
1136.6 s total, matching the real baseline job's 1137 s. "Warm" = profiler started from an earlier run.
MILP rows use the defaults (10 s limit, 1 % gap).

| mode | fifo | lpt | lrcf | milp | lrcf (warm) | milp (warm) | milp + gpu (warm) |
|---|---|---|---|---|---|---|---|
| strict, total (s) | 1136.6 | 1086.0 | 1079.1 | 1080.3 | 1045.8 | 1046.1 | 1043.1 |
| strict, vs FIFO | — | 4.5 % faster | 5.1 % faster | 5.0 % faster | 8.0 % faster | 8.0 % faster | 8.2 % faster |
| pipelined, total (s) | 836.8 | 835.5 | 830.2 | 831.0 | 834.9 | 837.0 | 830.4 |

What this shows:
- In strict mode, LRCF saves 5 % (8 % with a warm start). Without a warm start, cycle 0 runs in FIFO
  order because no SIM has been measured yet.
- MILP is within 0.3 % of LRCF everywhere. Individual solves often found plans 1–2.5 s shorter than the
  LRCF plan, but with 2 CPU workers and 10 SIMs longest-first is already close to optimal (each solve's M
  was within about 1 s of the lower bound), and only the first task of each plan is committed before
  re-planning. CLAUDE.md §3b predicted this; the MILP's value should come from extra constraints (GPU
  memory, tasks that need a GPU and a CPU together) or many more counties per worker.
- Pipelined mode gains almost nothing from reordering: pipelining already removes most idle time.
- MILP solves took 16–77 ms here (28 per run, 48–60 with `--milp-gpu`). The replay's clock does not
  count solve time; in a real run it adds a little to the makespan.

### Whole-cycle plan (`cycleplan`), pipelined mode
Same replay, pipelined mode, total time for 4 weeks. The solve runs inline on the replay's clock, and
a plan counts as usable only once its solve time has passed (as if solved in the background).

| ordering | warm start | cold start |
|---|---|---|
| FIFO | 836.8 s | 836.8 s |
| LRCF, all four steps | 834.9 s | 830.2 s |
| step-by-step MILP (`milp`, `milp --milp-gpu`) | 837.0 / 830.4 s | 831.0 / 830.1 s |
| whole-cycle plan solved **at** the barrier, 10 s | 825.0 s (1 % faster than LRCF) | 832.6 s |
| `cycleplan`, early solve, limit up to 10 s | 770.9 s (7.7 % faster) | 778.4 s (6.2 % faster) |
| `cycleplan`, early solve, limit up to 20 s (default) | **752.6 s (9.9 % faster)** | 778.7 s (6.2 % faster) |
| upper limit: plan available instantly at the barrier | 762.2 s | 783.0 s |

What this shows:
- The gain needs the plan to be ready at the barrier. Solved at the barrier, the first seconds of the
  week (which simulations start first) are decided by LRCF before the plan arrives, and the gain is lost.
- Early solves started 23–34 s before the barrier, so a 20 s limit fits. The solver used its whole limit
  every time.
- With perfect knowledge of every task time the result was about the same, so estimate errors are not
  what limits it.
- Against the measured strict FIFO baseline (1137 s): pipelining alone gives 837 s, and `cycleplan`
  brings it to 753 s.
- In strict mode the plan gains nothing (±2 %): each step waits for every county, so there is nothing
  to overlap.
- **Real-time check of the background solver.** The same replay run in real time (each task really
  takes its baseline time) with the real solver process: 752.6 s, the same as above. The main loop's
  longest scheduling decision took 9 ms (it never waits for the solver), each week's plan was ready
  6–14 s before its barrier, and the solver process was shut down at the end.
- **Cold-start numbers are pessimistic.** The replay gives every county the same size, so a simulation
  not yet measured is guessed as the plain average of the measured ones instead of being scaled by
  county size (e.g. the smallest county was guessed at 70 s and took 6 s). The real program passes the
  true sizes. Warm-start numbers are not affected.
- Removing the re-solve rule left both totals unchanged (752.6 s warm, 778.7 s cold).

### Time limit and fallback checks
- **Time limit forced to almost zero:** the solver found no assignment in any of the 28 decisions, all
  fell back, and the schedule was exactly LRCF's.
- **1,000 pending tasks on 2 workers, 1 s limit:** the solve timed out without proving optimality; its
  best assignment (M = 17769.65 s) beat the LRCF plan (17769.70 s), so it was used.
- **200 pending tasks, 1 % gap:** the solver stopped "within 1 %" with a plan worse than LRCF's
  (3359.75 vs 3343.41 s), so LRCF was used. This is why the comparison with the LRCF plan is there.
- **20–60 pending tasks:** solved within the gap in 0.04–0.06 s.

---

## 7. Files changed

| file | change |
|---|---|
| `runtime/profiler.py` | **new**: the profiler (section 1) |
| `runtime/schedulers/lrcf.py` | **new**: `LRCFScheduler` (`lrcf`) and `LPTScheduler` (`lpt`) (section 2) |
| `runtime/schedulers/milp.py` | **new**: `MILPScheduler` (`milp`) (section 3) |
| `runtime/schedulers/cycleplan.py` | **new**: `CyclePlanScheduler` (`cycleplan`) (section 3b) |
| `runtime/schedulers/__init__.py` | registers `lpt`, `lrcf`, `milp`, `cycleplan` |
| `runtime/schedulers/base.py` | `profiler` and `tasks` (full DAG) attributes; `save(outdir)` and `close()` hooks |
| `runtime/tasks.py` | `Task.est_time` field |
| `runtime/orchestrator.py` | owns the profiler; sets `est_time` on ready tasks; passes the DAG to the scheduler; calls `observe` / `save`; new trace columns |
| `runtime/metrics.py` | `estimate_error` in `summary.json` |
| `run_runtime.py` | the new flags; builds the profiler; prints the per-day table; calls the scheduler's `close()` at the end |
| `CLAUDE.md` | §2 code layout updated for profiler, lrcf, milp; removed a stale `TaskResult` mention |
| `CLAUDE_david.md` | this file |

---

## 8. Caveats and next steps

- **Real run needed.** The replay reuses durations measured under FIFO and does not model tasks
  slowing each other down on a shared GPU (vLLM and forecasting under MPS). Confirm the gains with a real
  job.
- **Correctness check.** CLAUDE.md requires identical epidemic outputs across strategies for the same
  seed. Run that check for `lrcf` and `milp`.
- **First forecast per worker.** It may include `torch.compile` compile time, which inflates that first
  measurement. With alpha = 0.5 its weight halves each cycle; a lower alpha or a warm start avoids it.
- **Shortened horizons.** Estimates use the configured `forecast_days` / `period`. If the simulation's
  last day cuts a horizon short, that task is slightly overestimated (the measurements themselves use the
  actual shortened lengths).
- **`cycleplan` solver process.** It takes one CPU core while solving (up to 20 s per week). The job's
  18 cores are 16 for the simulation workers and 2 for the GPU workers and the orchestrator, so the
  solver shares one of those two.
- **`cycleplan` at 20–30 counties.** The model grows with the square of the number of counties; the
  solver will still stop at its limit, but plan quality at that size is untested.
- **Possible next steps:** a small script that builds a `profile.json` from the baseline's `trace.csv`
  (warm start without a new run); the MILP with GPU-memory and GPU + CPU constraints.
