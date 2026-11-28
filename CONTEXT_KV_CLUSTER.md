# Running the context/KV work on the A100 cluster (lh2200)

Branch `context-kv`. What it adds, the design and the clarity3 results are in `CONTEXT_KV_PLAN.md` and
`CONTEXT_KV_RESULTS.md`. This page is only what to run on Great Lakes, in order.

**Defaults are unchanged.** With no new flags, `run_runtime.py` and both sbatch scripts behave exactly as on
`epi-abm`: same requests, same epidemic outputs. Everything below is opt-in.

## 0. Before anything

```
.venv/bin/python -m pytest tests/                        # 61 tests, no GPU, a few seconds
.venv-llm/bin/python -c "import vllm; print(vllm.__version__)"
```

The KV eviction plugin (`KV_POLICY=...`) was built and tested on **vLLM 0.8.5** (V1 engine). On another version
the job checks that the plugin loaded and stops with "the KV plugin did not load" if it did not. Context
policies (`--context ...`) need no plugin and work with any vLLM.

**If the version above is not 0.8.5**, install 0.8.5 once next to the team's environment (about 10 GB, on
Turbo because of the home quota):

```
module load python/3.11.5
python -m venv /nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085
/nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085/bin/pip install vllm==0.8.5
export VLLM_BIN=/nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085/bin/vllm
```

With `VLLM_BIN` exported, `sbatch` passes it to every job below, and the jobs serve with that vLLM. Every job
log prints the vLLM version it used. Rules:
- **E1 (§1) uses the team's vLLM**, because it must reproduce the baseline's LLM outputs exactly. Its
  command starts with `env -u VLLM_BIN` for that.
- **§2–§4 all use the same `VLLM_BIN`**, stock runs included, so stock and ours are compared on one vLLM.
- In §4, also run the stock line `COUNTIES=$C TAG=ctx_e1v sbatch scripts/runtime_job.sbatch` with
  `VLLM_BIN` set, and compare the context runs against `fifo_strict_ctx_e1v` instead of `fifo_strict_ctx_e1`.

## 1. E1: default flags reproduce the baseline (2 GPUs, about 25 min)

```
env -u VLLM_BIN COUNTIES=$(paste -sd, counties_10.txt) STRATEGIES=fifo TAG=ctx_e1 sbatch scripts/runtime_job.sbatch
.venv/bin/python scripts/compare_runs.py baselines/fifo_strict_10cty_w30 outputs/runtime/fifo_strict_ctx_e1
```

Pass: the epidemic outputs (decisions and daily cases) are identical; the makespan is within noise of 284 s.

## 2. M0: the plugin on this vLLM (1 GPU, about 10 min)

```
POLICIES=full REGIONS=10 CYCLES=6 NUM_BLOCKS=600 TAG=m0_stock sbatch scripts/replay_job.sbatch
POLICIES=full REGIONS=10 CYCLES=6 NUM_BLOCKS=600 KV_POLICY=lru TAG=m0_lru sbatch scripts/replay_job.sbatch
POLICIES=full REGIONS=10 CYCLES=6 NUM_BLOCKS=600 KV_POLICY=sched TAG=m0_sched sbatch scripts/replay_job.sbatch
```

Pass: `m0_lru` has exactly the hit rate of `m0_stock` (`outputs/replay/<tag>_full_cacheon/summary.json`,
`srv_hit_rate`); `m0_sched` is higher (clarity3: 18.5% and 52.6%). If the plugin does not load, skip every
`KV_POLICY` run below and send the vLLM log.

## 3. LLM replays at scale (1 GPU each; the headline numbers)

The pools are pinned to clarity3's (`NUM_BLOCKS` × 16 tokens) so the results are comparable. Each line is one job.

```
# 10 regions x 22 cycles, 32k-token pool
P="REGIONS=10 CYCLES=22 NUM_BLOCKS=2000"
env $P POLICIES="none full chunked" TAG=a_stock sbatch scripts/replay_job.sbatch
env $P POLICIES="full" KV_POLICY=sched TAG=a_sched sbatch scripts/replay_job.sbatch
env $P POLICIES="full chunked" KV_POLICY=sched EXTRA="--prewarm budget" TAG=a_sched_warm sbatch scripts/replay_job.sbatch
# 30 regions, 96k pool
P="REGIONS=30 CYCLES=22 NUM_BLOCKS=6031"
env $P POLICIES="none full chunked" TAG=b_stock sbatch scripts/replay_job.sbatch
env $P POLICIES="full chunked" KV_POLICY=sched EXTRA="--prewarm budget" TAG=b_sched_warm sbatch scripts/replay_job.sbatch
# 100 regions, 4 calls in flight (KV_GRACE = 2 x calls in flight)
P="REGIONS=100 CYCLES=22 NUM_BLOCKS=6031"
env $P POLICIES="none full chunked" EXTRA="--concurrency 4" TAG=d_stock sbatch --time=05:00:00 scripts/replay_job.sbatch
env $P POLICIES="full chunked" KV_POLICY=sched KV_GRACE=8 EXTRA="--concurrency 4 --prewarm budget" \
    TAG=d_sched_warm sbatch --time=05:00:00 scripts/replay_job.sbatch
env $P POLICIES="chunked" KV_POLICY=sched KV_GRACE=8 EXTRA="--concurrency 4 --ctx-high-floor 800" \
    TAG=d_sched_h800 sbatch --time=03:00:00 scripts/replay_job.sbatch
```

On the 3090 the 100-region jobs took 15–50 min per policy; the A100 should be faster.

## 4. End to end with history (2 GPUs, after E1 passes)

```
C=$(paste -sd, counties_10.txt)
COUNTIES=$C PREFIX_CACHE=on TAG=ctx_full EXTRA="--context full --llm-affinity sticky" sbatch scripts/runtime_job.sbatch
COUNTIES=$C PREFIX_CACHE=on KV_POLICY=sched TAG=ctx_ours \
    EXTRA="--context chunked --llm-affinity sticky --kv-hints --ctx-prewarm all" sbatch scripts/runtime_job.sbatch
.venv/bin/python scripts/compare_runs.py outputs/runtime/fifo_strict_ctx_e1 outputs/runtime/fifo_strict_ctx_*
```

The team reports new strategies in pipelined mode: add `MODE=pipelined` (and compare against a FIFO
pipelined run with the same flags). Once the scheduling branch (`milp`) is merged, add
`STRATEGIES="fifo lrcf cycleplan"`; the context flags are independent of the strategy. With `--kv-hints` the
hints follow the order calls are actually dispatched in (`--kv-hint-order observed`, the default), so they
stay right whatever order a strategy produces (results §5.5).

## Merging with the scheduling branch

This branch does not contain the scheduling work, but merges with it cleanly (checked against `milp` at
f7abfc5): `git merge origin/milp` has no conflicts and changes none of its files, and all tests pass
on the result (they need scipy, which `requirements.txt` already pins). `tests/test_strategies_with_context.py`
runs every strategy in `STRATEGIES`, so after the merge it checks lrcf, lpt, milp and cycleplan too:
identical epidemic outputs with stateless prompts, chunked history with hints and prewarm, and LLM threads,
in strict and pipelined mode. With `--llm-concurrency`, strategies that only hand out GPU and CPU workers
get their LLM tasks dispatched by the orchestrator in planned call order (a strategy can take this over
by setting `llm_resource = True` and handling the "llm" workers in `assign`).

## What to send back

The folders `outputs/replay/<tag>_*` (summary.json, cycles.csv, requests.jsonl.gz; 1–11 MB each),
`outputs/runtime/<run>/` without `ckpt/`, the job logs `outputs/logs/*.out` (small; each records the vLLM
version it used), and the vLLM logs of failed jobs.
