# Context and KV-cache management: evaluation

What to run for the context and KV-cache part of the project (branch `context-kv`).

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

Every arm is run on each of these input runs (the team's FIFO runs, already on the cluster):

| Input run | Counties | Weekly cycles |
|---|---|---|
| `baselines/fifo_strict_10cty_w30` | 10 | 4 |
| `outputs/runtime/fifo_strict_p10h56` | 10 | 8 |
| `outputs/runtime/fifo_strict_p10h84` | 10 | 12 |
| `outputs/runtime/fifo_strict_p15` | 15 | 4 |
| `outputs/runtime/fifo_strict_p20` | 20 | 4 |

Kept the same in every arm:
- model: Qwen2.5-7B-Instruct;
- inputs: the input run's own forecasts, cases and directives;
- KV memory: 32k tokens (1.8 GB);
- prefix caching on;
- temperature 0;
- a fresh vLLM server with an empty cache.

## Metrics

| Metric | Meaning |
|---|---|
| LLM time per cycle (s) | Time for all LLM calls of one weekly cycle. |
| Cache hit rate (%) | Share of prompt tokens reused from GPU memory instead of recomputed (vLLM's own counters). |
| KV memory needed (GB) | GPU memory the histories need so nothing is recomputed: at the busiest cycle, the sum of every call's prompt and answer tokens, × 57,344 bytes per token. |

Also report arm 4's warm-up time: it runs between cycles, so it is not in its LLM time. An arm counts only if
`fallbacks` is 0 (no failed agent answers).

## How to run

1. Switch to the branch: `git checkout context-kv`.

2. Check the vLLM version. The plugin needs **0.8.5**:
   ```
   .venv-llm/bin/python -c "import vllm; print(vllm.__version__)"
   ```
   If it is not 0.8.5, install it once and use it for every arm:
   ```
   module load python/3.11.5
   python -m venv /nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085
   /nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085/bin/pip install vllm==0.8.5
   export VLLM_BIN=/nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085/bin/vllm
   ```
   Run step 3 in the same terminal, so the jobs pick up `VLLM_BIN`. In a new terminal, run the `export`
   line again first.

3. Run everything:
   ```
   bash scripts/context_kv_eval.sh        # RUNS_DIR=<folder> if the input runs are not in outputs/runtime
   ```
   - The script first checks, without a GPU, that every input run can be replayed. If one cannot be, it stops before submitting anything.
   - It then submits one 1-GPU job per input run and arm (20 jobs), one after another. Each job replays the run's LLM calls (`scripts/llm_replay.py`) without the epidemic model.
   - Expect roughly 2 hours in total.
   - Job logs are in `outputs/logs/replay_<job id>.out`. Every log prints the vLLM version it used.
   - If an arm 4 log says "the KV plugin did not load", the plugin is not working with this vLLM version.

4. Make the metrics table:
   ```
   .venv/bin/python scripts/context_kv_metrics.py
   ```
   It writes `outputs/replay/context_kv_metrics.csv`.

## Outputs and what to send back

One folder per input run and arm: `outputs/replay/<input run>_arm<N>_<context>_cacheon/`. For example,
`fifo_strict_p10h84_arm4_chunked_cacheon` is arm 4 on the 12-cycle run.

Send back one archive:

```
tar -czf context_kv_results.tgz outputs/replay/context_kv_metrics.csv outputs/replay/fifo_strict_*_arm* \
    outputs/logs/replay_*.out
```
