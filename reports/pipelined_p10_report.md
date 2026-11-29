# Pipelined scheduling strategies vs the FIFO baseline: real runs, 10 counties (2026-11-27)

First real GPU runs of the `milp` branch strategies (`lrcf`, `milp`, `cycleplan`; `CLAUDE_david.md`).
No code was changed; everything ran through `scripts/runtime_job.sbatch`.

**Setup** (identical to the baseline job 28215373 except the mode): 10 counties (`counties_10.txt`), 4 weekly
cycles from day 42 (28 simulated days), 30 worlds per county, 25-epoch warm-start calibration + CF1–4 × 5 iters
× 14 days, Qwen2.5-7B-Instruct (one vLLM per GPU, MPS), 2× A100-80GB on lh2200, 2 CPU workers × 8 threads,
seed 42, **pipelined mode**.

| job | runs | output folders (`outputs/runtime/`) |
|---|---|---|
| A 28255466 (cold start) | lrcf, milp, cycleplan | `<strategy>_pipelined_p10` |
| B 28255467 (warm start, `--profile-init` with a task-time profile from a prior run) | lrcf, milp, cycleplan | `<strategy>_pipelined_p10warm` |

Each folder has `results/` (tables + figures from `scripts/plot_results.py`). The combined table is
`outputs/runtime/comparison_pipelined_p10.csv`.

## 1. Headline results

"vs FIFO baseline" = reduction in total time relative to the FIFO baseline (1136.8 s).

| run | total (s) | mean cycle (s) | cycles 0 / 1 / 2 / 3 (s) | mean of cycles 1–3 (s) | vs FIFO baseline | GPU util | CPU util |
|---|---|---|---|---|---|---|---|
| **FIFO (baseline)** | 1136.8 | 284.2 | 274.7 / 283.5 / 279.4 / 299.1 | 287.4 | — | 0.45 | 0.48 |
| LRCF, cold | 910.4 | 227.6 | 263.3 / 216.8 / 214.2 / 216.1 | 215.7 | 19.9 % faster | 0.64 | 0.63 |
| MILP, cold | 915.4 | 228.8 | 268.3 / 215.1 / 213.7 / 218.3 | 215.7 | 19.5 % faster | 0.63 | 0.63 |
| cycleplan, cold | 851.6 | 212.9 | 261.9 / 223.1 / 189.1 / 177.6 | 196.6 | 25.1 % faster | 0.71 | 0.68 |
| LRCF, warm | 910.3 | 227.6 | 267.8 / 211.0 / 217.3 / 214.2 | 214.2 | 19.9 % faster | 0.64 | 0.62 |
| MILP, warm | 915.2 | 228.8 | 263.4 / 216.2 / 218.8 / 216.9 | 217.3 | 19.5 % faster | 0.64 | 0.63 |
| **cycleplan, warm** | **844.8** | **211.2** | 267.5 / 219.1 / 181.3 / 176.9 | 192.5 | **25.7 % faster** | 0.73 | 0.69 |

**Correctness:** epidemic outputs (decisions + world cases, `epi_fingerprint`) are **identical** across all
6 new runs and the FIFO baseline. There were 0 regional fallbacks, and peak ABM GPU memory was 21.0–21.1 GB in every run.

## 2. Real runs vs David's offline replay (`CLAUDE_david.md` §6, pipelined)

| run | replay total (s) | real total (s) | real − replay |
|---|---|---|---|
| LRCF cold / warm | 830.2 / 834.9 | 910.4 / 910.3 | +80 / +75 s (+9.7 / +9.0 %) |
| MILP cold / warm | 831.0 / 837.0 | 915.4 / 915.2 | +84 / +78 s (+10.2 / +9.3 %) |
| cycleplan cold / warm | 778.7 / 752.6 | 851.6 / 844.8 | +73 / +92 s (+9.4 / +12.3 %) |

The replay predicted LRCF ≈ MILP and cycleplan 7–10 % faster than LRCF. In the real runs:
- LRCF and MILP are within 0.6 % of each other.
- cycleplan is 6–7 % faster than LRCF, as predicted, but every real total is 9–12 % above its replay.

## 3. Why (from the traces)

| run | forecast task mean (s) | SIM task mean (s) | forecast wait mean (s) | SIM wait mean (s) |
|---|---|---|---|---|
| FIFO (baseline) | 24.6 | 27.2 | 45.2 | 31.0 |
| LRCF cold / warm | 28.4 / 28.5 | 28.5 / 28.3 | 27.9 / 30.5 | 81.4 / 80.8 |
| MILP cold / warm | 28.2 / 28.5 | 28.7 / 28.7 | 27.7 / 30.1 | 81.1 / 82.5 |
| cycleplan cold / warm | 29.7 / 30.3 | 29.0 / 29.0 | 19.5 / 22.7 | 55.2 / 49.3 |

1. **LRCF/MILP run the longest simulations first** (53035, 34015, 37133, …). Their counties' next
   forecasts can start only after those finish, so the GPUs wait at the start of each week. Mean SIM queue wait
   is 81 s (31 s in the FIFO baseline, 49–55 s for cycleplan). Warm starting changes nothing because the order is the same either way.
2. **The step-by-step MILP behaves exactly like LRCF.** There were 28 CPU solves per run, all optimal, each taking at most 0.06 s.
   LRCF was used instead in 1 solve per run. The MILP's predicted finish was 0.5–1.3 s better per decision, but this made no
   difference to the total.
3. **cycleplan works as designed.**
   - Its plans start short simulations first and mix in mid-size ones, so those counties' next forecasts fill
     the GPUs while the big simulations run. Warm, 130 of 160 tasks were placed by
     the plan and 30 by LRCF (week 0 forecasts).
   - The early background solve was ready for every week, except cold week 0. That week had no
     simulation estimates yet, so it got a 2 s late solve. Early solves used their full ~20 s limit, and the
     gaps were still 19–45 % (not proven optimal).
   - It gives the best steady weeks (cycles 2–3: 177–189 s vs 214–219 s for LRCF/MILP). Week 1 is about the same (219–223 s vs 211–217 s).
4. **The replay assumed strict-mode task times.** In pipelined mode forecasts run while CPU simulations run.
   The mean forecast task grows from 24.6 s (strict) to 28–30 s (+15–23 %), probably from CPU contention (16
   simulation threads + GPU workers + orchestrator on 18 cores) or MPS. The replay did not model this. That explains
   most of the 75–92 s gap.
5. **Cycle 0 is about the same everywhere (262–268 s).** It is dominated by the first forecasts. For the cold runs
   there is no simulation estimate yet, and the first forecast per worker includes `torch.compile`.

## 4. Takeaways

- **Pipelining is the big win:** 20–26 % less total time than the FIFO baseline (1137 → 845–915 s), with identical
  epidemic outputs. GPU utilisation goes from 0.45 to 0.63–0.73.
- **Among pipelined orderings**, the warm cycleplan run is best (844.8 s, 25.7 % faster than the baseline).
  - LRCF and MILP are 7–8 % slower than cycleplan: longest-first works against pipelining.
  - These are single runs. The run-to-run spread is unknown, and a 1–2 % difference may be within noise.
- Warm start helps only cycleplan (851.6 → 844.8 s). It has no effect on LRCF/MILP.

## 5. Suggested next checks (not run)

- Repeat runs (same seed) to measure the run-to-run spread before claiming 1–2 % differences.
- Re-fit the replay with pipelined-mode task times (from these traces) and check whether it then matches the real runs.
