# Baselines

Saved metric results of baseline runs (copied from `outputs/runtime/`, which is not committed).
Each folder: `summary.json` (headline metrics + config), `cycles.csv` (per-cycle makespan), `trace.csv`
(every task: ready/start/end, worker, kind, county), `run_config.json`, per-county `decisions_`, `epi_`
(world cases, mean ± sd over worlds), `stages_` (S/E/I/R/V counts), the job log, and `results/` (tables +
figures from `scripts/plot_results.py <folder>`).

Setup: 10 counties (`counties_10.txt`), strict stages, 4 weekly cycles from day 42, **30 world realisations
per county**, government forecast = 25-epoch warm-start calibration + CF1–4 × 5 iterations × 14 days,
Qwen2.5-7B-Instruct (one vLLM per GPU, MPS, prefix caching off), 2× A100-80GB + **2 CPU workers × 8 threads**
(`--cpu-workers 2 --cpu-threads 8`), seed 42.

| | **fifo_strict_10cty_w30 (THE BASELINE)** |
|---|---|
| job | 28215373 (2026-11-22) |
| mean cycle makespan | **284.2 s** |
| cycle makespans | 274.7 / 283.5 / 279.4 / 299.1 s |
| total, 4 cycles | 1137 s |
| GPU / CPU utilisation | 0.44 / 0.48 |
| forecast stage per cycle | 109 → 145 s |
| CPU sim stage per cycle | 145 – 163 s (lower bound 136 s mean) |
| SIM task time | 5.9 s (38093) … 65.4 s (34015) |
| forecast task time | 20.6 s (38093) … 30.7 s (34015) |
| forecast wait mean / max | 45 / 109 s |
| SIM wait mean / max | 31 / 96 s |
| peak GPU memory, ABM worker | 21.0 GB |
| LLM tokens prompt / completion | 21,758 / 2,522 |
| regional fallbacks | 0 |
| decision consistency | 0.875 |

Setup time (untimed): preload 147 s; 30-world warm-up and bootstrap calibrations from cache.
