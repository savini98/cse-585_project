# Context and KV-cache management: memory-short run

What was run (branch `milp-context-kv`): the four arms with 16k tokens of KV memory per server, on 10 input runs.

## What is being compared

Each region has two LLM conversations, called once per weekly cycle: the government's directive for the
region, and the regional agent that turns it into settings.

Context (how much past conversation goes into each prompt):
- `none`: only this week; no history. How the agents work today.
- `full`: every past week. The prompt grows every week.
- `chunked` (ours): like `full` until a size limit, then the oldest weeks are folded into a short summary
  written by code. The limit is set from the server's KV memory so all histories fit.

KV cache (what vLLM keeps in GPU memory to reuse instead of recomputing):
- stock vLLM: prefix caching on. When memory is full it evicts what was used longest ago.
- ours (`sched`): a vLLM plugin (`kvplugin/`, `runtime/kv/`). Each request tells the server when that
  conversation is called next, and the server evicts what is needed furthest in the future. Between cycles
  it warms up the next cycle's prompts.

## Arms

| Arm | Context | KV cache | |
|---|---|---|---|
| 1 | `none` | stock vLLM | baseline |
| 2 | `full` | stock vLLM | baseline |
| 3 | `chunked` | stock vLLM | baseline |
| 4 | `chunked` | ours | our method |

Every arm is run on these 10 input runs (already on the cluster): the Baseline (FIFO strict) and the Cycleplan
(pipelined) run of each Set A setting.

| Input runs (FIFO / Cycleplan) | Counties | Weekly cycles |
|---|---|---|
| `baselines/fifo_strict_10cty_w30` / `outputs/runtime/cycleplan_pipelined_p10` | 10 | 4 |
| `outputs/runtime/fifo_strict_p10h56` / `outputs/runtime/cycleplan_pipelined_p10h56` | 10 | 8 |
| `outputs/runtime/fifo_strict_p10h84` / `outputs/runtime/cycleplan_pipelined_p10h84` | 10 | 12 |
| `outputs/runtime/fifo_strict_p15` / `outputs/runtime/cycleplan_pipelined_p15` | 15 | 4 |
| `outputs/runtime/fifo_strict_p20` / `outputs/runtime/cycleplan_pipelined_p20` | 20 | 4 |

Kept the same in every arm:
- model: Qwen2.5-7B-Instruct;
- inputs: the input run's own forecasts, cases and directives, called in the run's own order;
- 2 GPUs, one vLLM server each; each county always on the same server;
- KV memory: 16k tokens per server (1000 blocks of 16 tokens, 0.9 GB);
- prefix caching on;
- temperature 0;
- fresh vLLM servers with empty caches.

## Metrics

| Metric | Meaning |
|---|---|
| LLM time per cycle (s) | Time for all LLM calls of one weekly cycle. |
| Cache hit rate (%) | Share of prompt tokens reused from GPU memory instead of recomputed (vLLM's own counters). |
| KV memory needed (GB) | GPU memory the histories need so nothing is recomputed: at the busiest cycle, the sum of every call's prompt and answer tokens, × 57,344 bytes per token. |

Also report arm 4's warm-up time: it runs between cycles, so it is not in its LLM time. An arm counts only if
`fallbacks` is 0 (no failed agent answers).

## How to run

1. Switch to the branch: `git checkout milp-context-kv`.

2. Use vLLM **0.8.5** (the plugin needs it):
   ```
   export VLLM_BIN=/nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085/bin/vllm
   ```
   If that install does not exist:
   ```
   module load python/3.11.5
   python -m venv /nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085
   /nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085/bin/pip install vllm==0.8.5
   ```

3. Run, in the same terminal:
   ```
   bash scripts/context_kv_eval_2gpu_16k.sh    # RUNS_DIR=<folder> if the input runs are not in outputs/runtime;
                                               # RUNS="<run dirs>" to replay a subset
   ```
   - The script first checks, without a GPU, that every input run can be replayed. If one cannot be, it stops before submitting anything.
   - It then submits one 2-GPU job per input run and arm (40 jobs), one after another. It took about 2 h 5 min in total (2026-12-02).
   - Job logs are in `outputs/logs/replay_<job id>.out`. Each log must say "KV pool per server 16000 tokens".
   - If an arm 4 log says "the KV plugin did not load", the plugin is not working with this vLLM version.

4. When all jobs are done, make the table and figures:
   ```
   .venv/bin/python scripts/context_kv_metrics.py outputs/replay_2gpu_16k
   .venv/bin/python scripts/plot_context_kv.py outputs/replay_2gpu_16k plots/context_kv_16k
   ```
   The first writes `outputs/replay_2gpu_16k/context_kv_metrics.csv`. The second writes `plots/context_kv_16k/`:
   LLM time, cache hit rate, KV memory needed and arm 4's warm-up, by horizon and by county count (Baseline
   left, Cycleplan right), the tables, and a copy of this file as `PLAN.md`. Results and claims: `REPORT.md` Set B.

## Outputs and what to send back

One folder per input run and arm: `outputs/replay_2gpu_16k/<input run>_arm<N>_<context>_cacheon/`.

Figures and tables: `plots/context_kv_16k/` (committed). Job logs: `outputs/logs/replay_<job id>.out` (28289335–28289374).
