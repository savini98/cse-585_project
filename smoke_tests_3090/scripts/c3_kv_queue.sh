#!/bin/bash
# The context/KV experiment queue on clarity3 (one RTX 3090, Qwen2.5-7B-Instruct, vLLM 0.8.5).
# CONTEXT_KV_PLAN.md §7.4 and §10.6. Each block starts its own vLLM server (smoke_tests_3090/scripts/replay_local.sh).
# Run from the repository root:  setsid nohup bash smoke_tests_3090/scripts/c3_kv_queue.sh [phases] > outputs/logs/q.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
export VLLM=${VLLM:-~/miniconda3/envs/vllm_env/bin/vllm} PY=${PY:-.venv/bin/python}
export RUN=${RUN:-baselines/fifo_strict_10cty_w30}
PHASES="${1:-A B C D E F G}"
r() {   # r <env assignments...>: one server start, one or more replays
  env "$@" bash smoke_tests_3090/scripts/replay_local.sh || echo "[queue] FAILED: $*"
}
has() { [[ " $PHASES " == *" $1 "* ]]; }
echo "[queue] start $(date) phases: $PHASES"

if has A; then  # RQ2 on the real server: eviction policy, order, idle warm-up (10 regions, 32k-token pool)
  P="REGIONS=10 CYCLES=22 NUM_BLOCKS=2000"
  r $P POLICIES="full chunked stubbed none window" TAG=kvA_p32_stock
  r $P POLICIES="full chunked stubbed" KV_POLICY=sched TAG=kvA_p32_sched
  r $P POLICIES="full" KV_POLICY=conv TAG=kvA_p32_conv
  r $P POLICIES="full" EXTRA="--burst-order serpentine" TAG=kvA_p32_stock_serp
  r $P POLICIES="full chunked" EXTRA="--prewarm budget" TAG=kvA_p32_stock_warm
  r $P POLICIES="full chunked" KV_POLICY=sched EXTRA="--prewarm budget" TAG=kvA_p32_sched_warm
  # the 30-region cliff at the full pool (stock LRU was measured on 2026-11-24)
  r REGIONS=30 CYCLES=22 POLICIES="full chunked" KV_POLICY=sched TAG=kvA_r30_sched
  r REGIONS=30 CYCLES=22 POLICIES="full" KV_POLICY=sched EXTRA="--prewarm budget" TAG=kvA_r30_sched_warm
fi

if has B; then  # RQ4: history-dependent directives (regional calls only, teacher-forced)
  S="SCRIPT=scripts/directive_suite.py REGIONS=20 CYCLES=22"
  r $S POLICIES="none full window summary chunked stubbed" TAG=ds
  r $S POLICIES="summary chunked" EXTRA="--ctx-summary llm" TAG=ds_llmsum
  r $S POLICIES="full chunked window" EXTRA="--history own" TAG=ds_own
fi

if has C; then  # RQ3: KV pool sweep (10 regions x 22 weekly cycles)
  for nb in 1000 4000; do
    r REGIONS=10 CYCLES=22 NUM_BLOCKS=$nb POLICIES="none full window summary chunked stubbed" TAG=kvC_b${nb}_stock
    r REGIONS=10 CYCLES=22 NUM_BLOCKS=$nb POLICIES="full chunked" KV_POLICY=sched EXTRA="--prewarm budget" \
      TAG=kvC_b${nb}_sched_warm
  done
  r REGIONS=10 CYCLES=22 NUM_BLOCKS=2000 POLICIES="summary" TAG=kvC_b2000_stock
fi

if has D; then  # E6: 100 regions (4 calls in flight)
  D="REGIONS=100 CYCLES=22"
  r $D POLICIES="none full chunked" EXTRA="--concurrency 4" TAG=kvD_r100_stock
  r $D POLICIES="full chunked" KV_POLICY=sched EXTRA="--concurrency 4 --prewarm budget" TAG=kvD_r100_sched_warm
fi

if has E; then  # horizon: daily cycles (154), where full history reaches the context limit
  r REGIONS=10 CYCLES=154 POLICIES="full chunked stubbed" EXTRA="--concurrency 4" TAG=kvE_daily
fi

if has F; then  # E7: calls in flight
  for c in 1 4 8 16; do
    r REGIONS=30 CYCLES=8 POLICIES="chunked" EXTRA="--concurrency $c" TAG=kvF_c$c
  done
fi

if has G; then  # layout, state bulletin, LLM-written summaries
  r REGIONS=10 CYCLES=22 POLICIES="full" EXTRA="--ctx-layout inline" TAG=kvG_inline
  for b in off first last auto; do
    r REGIONS=30 CYCLES=8 POLICIES="none chunked" EXTRA="--state-bulletin $b" TAG=kvG_bul_$b
  done
  r REGIONS=10 CYCLES=22 POLICIES="summary chunked" EXTRA="--ctx-summary llm" TAG=kvG_llmsum
fi
echo "[queue] QUEUE_DONE $(date)"
