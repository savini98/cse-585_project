# Context and KV-cache management: memory-short run

What to run on branch `context-kv-16k`: the four arms with 16k tokens of KV memory per server.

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

Every arm is run on these two input runs (already on the cluster):

| Input run | Counties | Weekly cycles |
|---|---|---|
| `outputs/runtime/fifo_strict_p10h84` | 10 | 12 |
| `outputs/runtime/cycleplan_pipelined_p10h84` | 10 | 12 |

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

1. Switch to the branch: `git checkout context-kv-16k`.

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
   bash scripts/context_kv_eval_2gpu_16k.sh    # RUNS_DIR=<folder> if the input runs are not in outputs/runtime
   ```
   - The script first checks, without a GPU, that both input runs can be replayed. If one cannot be, it stops before submitting anything.
   - It then submits one 2-GPU job per input run and arm (8 jobs), one after another. Expect about 40 minutes in total.
   - Job logs are in `outputs/logs/replay_<job id>.out`. Each log must say "KV pool per server 16000 tokens".
   - If an arm 4 log says "the KV plugin did not load", the plugin is not working with this vLLM version.

4. When all jobs are done, make the table and figures:
   ```
   .venv/bin/python scripts/context_kv_metrics.py outputs/replay_2gpu_16k
   .venv/bin/python scripts/plot_context_kv_16k.py
   ```
   The first writes `outputs/replay_2gpu_16k/context_kv_metrics.csv`. The second writes `plots/context_kv_16k/`:
   cache hit rate and LLM time for each week, 32k (the earlier runs) next to 16k, and the tables.

## Outputs and what to send back

One folder per input run and arm: `outputs/replay_2gpu_16k/<input run>_arm<N>_<context>_cacheon/`.

Send back `plots/context_kv_16k/` (or commit it, as was done for `plots/context_kv/`) and the job logs.
