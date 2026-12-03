# CSE 585 project report: scheduling and memory for LLM-agent epidemic simulation

Two sets of experiments:

- **Set A (scheduling):** which ready task runs on which GPU or CPU worker, and when. Measured as wall time.
- **Set B (memory):** how much past conversation each LLM prompt carries, and how the vLLM server keeps and
  evicts its KV cache. Measured by replaying the LLM calls.

Both sets use the same runtime (`CLAUDE.md` §1): every weekly cycle, the government agent forecasts each county
on the GPU and writes a directive, each regional agent turns the directive into closure settings (LLM), and the
county's world simulation (30 worlds) advances one week on a CPU worker.

**Common setup:** 2× A100-80GB on lh2200, 2 CPU workers × 8 threads, Qwen2.5-7B-Instruct with one vLLM server
per GPU (MPS), 30 worlds per county, 25-epoch warm-start calibration + CF1–4 × 5 iterations × 14 days, seed 42,
first decision at day 42, weekly cycles. Counties: the 10-county set in `CLAUDE.md` §1. The 15- and 20-county sets
add 5 and 10 counties of similar size from other states (`run_runtime.py` NAMES).

---

## Set A: scheduling

### Methods

| method | mode | how it picks the next task |
|---|---|---|
| **Baseline (FIFO)** | strict (barrier after each stage) | first ready, first served |
| **LRCF** | pipelined | longest remaining chain first, from profiled task times |
| **MILP** | pipelined | re-solves a min-makespan MILP for the CPU slots whenever more simulations are ready than free workers |
| **Cycleplan** (ours) | pipelined | one MILP per week plans that week's simulations and the next week's forecasts together, solved in the background before the barrier |

In pipelined mode a county's next forecast starts as soon as its own simulation is done. The only global
barrier is the government's directive step. All runs start cold (no earlier task-time profile).

Two ablations:
- **Horizon:** 10 counties, 4 / 8 / 12 weekly cycles (28 / 56 / 84 days).
- **Counties:** 4 cycles (28 days), 10 / 15 / 20 counties.

Figures: `plots/compare_p10_cycle/` (horizon) and `plots/compare_p_counties/` (counties). Tables:
`comparison.csv` in each folder.

### Results

**Horizon (10 counties)**

| horizon | method | total (s) | mean cycle (s) | less than baseline | GPU util | CPU util |
|---|---|---|---|---|---|---|
| 28 d | Baseline (FIFO) | 1136.8 | 284.2 | – | 0.44 | 0.48 |
| | LRCF | 910.4 | 227.6 | 19.9 % | 0.64 | 0.63 |
| | MILP | 915.4 | 228.8 | 19.5 % | 0.63 | 0.63 |
| | **Cycleplan** | **851.6** | **212.9** | **25.1 %** | 0.71 | 0.68 |
| 56 d | Baseline (FIFO) | 2491.2 | 311.4 | – | 0.50 | 0.43 |
| | LRCF | 1997.3 | 249.7 | 19.8 % | 0.71 | 0.58 |
| | MILP | 1984.4 | 248.0 | 20.3 % | 0.72 | 0.59 |
| | **Cycleplan** | **1806.7** | **225.8** | **27.5 %** | 0.84 | 0.65 |
| 84 d | Baseline (FIFO) | 4135.2 | 344.6 | – | 0.53 | 0.40 |
| | LRCF | 3326.2 | 277.2 | 19.6 % | 0.75 | 0.53 |
| | MILP | 3299.4 | 274.9 | 20.2 % | 0.75 | 0.54 |
| | **Cycleplan** | **2978.1** | **248.2** | **28.0 %** | 0.89 | 0.60 |

**Counties (28 days)**

| counties | method | total (s) | mean cycle (s) | less than baseline | GPU util | CPU util |
|---|---|---|---|---|---|---|
| 10 | Baseline (FIFO) | 1136.8 | 284.2 | – | 0.44 | 0.48 |
| | LRCF | 910.4 | 227.6 | 19.9 % | 0.64 | 0.63 |
| | MILP | 915.4 | 228.8 | 19.5 % | 0.63 | 0.63 |
| | **Cycleplan** | **851.6** | **212.9** | **25.1 %** | 0.71 | 0.68 |
| 15 | Baseline (FIFO) | 1638.0 | 409.5 | – | 0.46 | 0.51 |
| | LRCF | 1353.1 | 338.3 | 17.4 % | 0.66 | 0.65 |
| | MILP | 1343.8 | 335.9 | 18.0 % | 0.66 | 0.64 |
| | **Cycleplan** | **1265.2** | **316.3** | **22.8 %** | 0.74 | 0.70 |
| 20 | Baseline (FIFO) | 2254.8 | 563.7 | – | 0.45 | 0.49 |
| | LRCF | 1726.0 | 431.5 | 23.5 % | 0.70 | 0.67 |
| | MILP | 1741.8 | 435.4 | 22.8 % | 0.70 | 0.67 |
| | **Cycleplan** | **1633.6** | **408.4** | **27.6 %** | 0.76 | 0.71 |

**Cycleplan vs the other pipelined methods (total time):** 6.5 / 9.5 / 10.5 % less than LRCF at 28 / 56 / 84
days, and 6.5 / 6.5 / 5.4 % less at 10 / 15 / 20 counties. MILP and LRCF are within 1 % of each other everywhere.

**Correctness:** in every run the epidemic outputs (decisions and world cases) are identical to the baseline's,
and peak ABM GPU memory is the same across methods at each size (21–36 GB).

### What the results claim

1. **The pipelined methods cut wall time by 17–28 % against the strict FIFO baseline, without changing the
   epidemic results.** GPU utilisation rises from 0.44–0.53 to 0.63–0.89. This gain combines pipelining and
   the task order. The baseline is strict FIFO, so the two are not separated here.
2. **Cycleplan is the best method at every horizon and county count** (22.8–28.0 % less than the baseline).
   All three pipelined methods share the same mode, so the 5–11 % between Cycleplan and LRCF/MILP comes from
   the order alone. Cycleplan starts short simulations first, so those counties' next forecasts use the GPUs
   while the big simulations still run. LRCF and MILP run the longest simulations first, which leaves the GPUs
   waiting at the start of each week (mean simulation queue wait 79–181 s vs 42–125 s for Cycleplan).
3. **Cycleplan's lead grows with the horizon** (6.5 → 9.5 → 10.5 % over LRCF). Calibration covers [0, t), so
   forecasts get longer every week. The baseline's mean cycle grows 284 → 311 → 345 s, Cycleplan's 213 → 226 → 248 s.
   The GPU stage dominates more and more, and planning forecasts together with simulations matters more.
   At 84 days Cycleplan keeps the GPUs 89 % busy.
4. **Against county count the lead stays at 5–7 %.** Cycle time grows about linearly with counties for every
   method (baseline ≈ 28 s per added county, Cycleplan ≈ 20 s), so the saving in seconds per cycle grows
   (71 → 93 → 155 s).
5. **A step-by-step MILP gives nothing over LRCF.** It balances each decision slightly better, but the total
   is the same within 1 %. The gain only appears when the whole week is planned at once.

Caveat: one run per setting; the run-to-run spread is not measured, so differences of 1–2 % (LRCF vs MILP) are
not claims.

---

## Set B: memory (context and KV cache)

### Methods

Full description and the metric definitions: `CLAUDE-context-kv.md` (copied to `plots/context_kv_16k/PLAN.md`).

| arm | context in each prompt | KV cache | |
|---|---|---|---|
| 1 | `none`: this week only | stock vLLM (prefix caching, LRU eviction) | baseline |
| 2 | `full`: every past week | stock vLLM | baseline |
| 3 | `chunked`: full until a size limit, then old weeks folded into a short summary; the limit is set from the server's KV memory so all histories fit | stock vLLM | baseline |
| 4 | `chunked` | **ours**: each request tells the server when that conversation is next called; the server evicts what is needed furthest in the future and warms up the next cycle's prompts between cycles | our method |

Each arm replays the LLM calls (government directives + regional agents) of a Set A run without the epidemic
model, on 2 GPUs with one vLLM 0.8.5 server each and 16k tokens of KV memory per server (1000 blocks of 16
tokens, 0.92 GB; 1.84 GB for both servers). Each county always goes to the same server, and calls are sent in
the input run's own order. Input runs: the Baseline (FIFO) and the Cycleplan runs from both Set A ablations
(10 runs × 4 arms = 40 jobs). No arm had a failed agent answer.

Metrics: LLM time per cycle, cache hit rate (vLLM's own counters, cycle calls only), KV memory needed (busiest
cycle's prompt + answer tokens × 57,344 bytes), and arm 4's warm-up time (between cycles, not part of its
LLM time).

Figures: `plots/context_kv_16k/` (one figure per metric and ablation, Baseline left, Cycleplan right). Tables:
`plots/context_kv_16k/context_kv_metrics.csv` and `context_kv_per_cycle.csv`.

### Results (Baseline (FIFO) input runs; Cycleplan input runs are within about 1 point, except where noted)

**Horizon (10 counties)**

| horizon | arm | LLM time per cycle (s) | cache hit rate | KV memory needed (GB) | warm-up (s) |
|---|---|---|---|---|---|
| 28 d | 1 none | 4.02 | 41.3 % | 0.35 | – |
| | 2 full | 4.12 | 68.6 % | 1.08 | – |
| | 3 chunked | 4.11 | 68.6 % | 1.08 | – |
| | 4 chunked + ours | 4.12 | 68.9 % | 1.08 | 1.1 |
| 56 d | 1 none | 3.77 | 43.6 % | 0.35 | – |
| | 2 full | 4.12 | 78.5 % | 2.05 | – |
| | 3 chunked | 4.20 | 65.2 % | 1.15 | – |
| | 4 chunked + ours | 4.17 | 74.7 % | 1.15 | 3.1 |
| 84 d | 1 none | 3.71 | 44.2 % | 0.35 | – |
| | 2 full | 4.46 | 40.1 % (Cycleplan 51.4 %) | 3.02 | – |
| | 3 chunked | 4.06 | 65.7 % | 1.29 | – |
| | 4 chunked + ours | 4.09 | 76.7 % | 1.28 | 5.1 |

**Counties (28 days)**

| counties | arm | LLM time per cycle (s) | cache hit rate | KV memory needed (GB) | warm-up (s) |
|---|---|---|---|---|---|
| 10 | 1 / 2 / 3 / 4 | 4.02 / 4.12 / 4.11 / 4.12 | 41.3 / 68.6 / 68.6 / 68.9 % | 0.35 / 1.08 / 1.08 / 1.08 | 1.1 |
| 15 | 1 / 2 / 3 / 4 | 6.02 / 5.68 / 5.63 / 5.60 | 41.8 / 68.7 / 58.2 / 65.6 % | 0.52 / 1.61 / 1.24 / 1.24 | 1.9 |
| 20 | 1 / 2 / 3 / 4 | 7.56 / 7.55 / 7.54 / 7.50 | 42.2 / 64.3 / 47.4 / 63.7 % | 0.70 / 2.16 / 1.56 / 1.56 | 2.8 |

### What the results claim

1. **Keeping conversation history raises the cache hit rate from about 42 % to 64–79 %, but only while the
   history fits in KV memory.** Each prompt starts with the previous weeks' conversation, which the server
   already holds. Full history rises from 68.6 % at 28 days to 78.5 % at 56 days, then falls to 40.1 % at 84
   days, below no history at all (44.2 %). At 84 days it needs 3.02 GB against the servers' 1.84 GB, so stock
   vLLM evicts a county's history before that county's next call and recomputes it.
2. **Chunked history keeps memory under the limit, but on stock vLLM its summaries cost hits.** It needs
   1.08–1.56 GB in every setting, and its hit rate holds at 65–66 % over the horizons (25 points above full
   history at 84 days, with 57 % less memory). Where full history still fits, chunked is 10–13 points lower
   (65.2 vs 78.5 % at 56 days; 58.2 vs 68.7 % at 15 counties): each fold rewrites the start of the prompt, so the
   server recomputes it. With more counties each conversation gets a smaller share of the memory, so the limit
   drops (largest prompt 1213 → 917 → 711 tokens at 10 / 15 / 20 counties), folds become frequent (10 → 35 → 80),
   and the hit rate falls from 68.6 to 58.2 to 47.4 %.
3. **Our KV management wins back most of that loss at the same memory.** With the same chunked prompts it
   reaches 74.7 / 76.7 % at 56 / 84 days and 65.6 / 63.7 % at 15 / 20 counties: 7–16 points above stock vLLM, the
   gain growing as memory gets tighter. At 84 days it is the best arm, 37 points above full history with 58 %
   less memory. At 15 and 20 counties it is within 1–3 points of full history with 23–28 % less memory. Its
   warm-up costs 1–5 s per run, outside the LLM time.
4. **The scheduler that produced the calls changes almost none of this.** Baseline (FIFO) and Cycleplan inputs
   give the same results within about 1 point. The one exception is full history at 84 days (40.1 vs 51.4 %):
   when memory overflows, which history LRU evicts depends on the call order. Our method gives the same result
   for both inputs (76.7 / 76.6 %), so the memory methods and Set A's scheduling can be used together.
5. **None of the arms changes LLM time per cycle much at this scale.** All four are within 0.8 s of each
   other (3.7–4.5 s at 10 counties, 5.6–6.0 s at 15, 7.5 s at 20). Full history at 84 days is the slowest (4.46 s vs 4.06–4.09 s
   for chunked), the cost of recomputing evicted histories. Prompts are at most 3.5k tokens (full, 84 days) and
   usually about 1.2k, so generating the answer dominates each call. LLM time is also small next to the
   213–564 s cycle, so the memory work does not change Set A's wall times. One run stands out: Cycleplan input,
   28 days, arm 4 at 5.42 s per cycle. Its first week took 9.5 s on fresh servers (4.7 s in the other runs);
   weeks 2–4 took 4.0–4.1 s, the same as the other arms, and the FIFO input with the same arm took 4.12 s.

Limits:
- Arm 4's gain comes from its eviction order and its warm-up (re-sending the newly summarised prompts between
  cycles) together. No arm runs one without the other, so their shares are not separated.
- One KV memory size (16k tokens per server) and one run per setting.
