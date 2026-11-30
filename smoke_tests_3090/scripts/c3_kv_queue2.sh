#!/bin/bash
# Second clarity3 queue (after smoke_tests_3090/scripts/c3_kv_queue.sh): stock-LRU 30-region baselines with the current
# workload, the end-to-end runtime runs (E1, E2, E4, E9) and, if PHASES has H, the model-size / two-server
# runs. Run from the repository root.
set -uo pipefail
cd "$(dirname "$0")/../.."
export VLLM=${VLLM:-~/miniconda3/envs/vllm_env/bin/vllm} PY=${PY:-.venv/bin/python}
export RUN=${RUN:-baselines/fifo_strict_10cty_w30}
PHASES="${1:-A2 F2 I}"
has() { [[ " $PHASES " == *" $1 "* ]]; }
r() { env "$@" bash smoke_tests_3090/scripts/replay_local.sh || echo "[queue2] FAILED: $*"; }
rt() { env "$@" bash smoke_tests_3090/scripts/runtime_local.sh || echo "[queue2] FAILED: $*"; }
echo "[queue2] start $(date) phases: $PHASES"
if has A2; then
  r REGIONS=30 CYCLES=22 POLICIES="full chunked" TAG=kvA_r30_stock
  r REGIONS=30 CYCLES=22 POLICIES="full" EXTRA="--burst-order serpentine" TAG=kvA_r30_stock_serp
fi
if has F2; then   # warm, then fan out (8 calls in flight, stateless prompts: the shared system prefix matters most)
  r REGIONS=30 CYCLES=8 POLICIES="none chunked" EXTRA="--concurrency 8" TAG=kvF2_fan_all
  r REGIONS=30 CYCLES=8 POLICIES="none chunked" EXTRA="--concurrency 8 --fanout warm" TAG=kvF2_fan_warm
fi
if has I; then   # end to end, county 01031 (the only county whose networks are on this machine), 30 worlds
  C="--counties 01031"
  # both codes share the untimed warm-up/bootstrap checkpoints, so only the timed cycles are compared
  mkdir -p outputs/runtime/_cache $HOME/repos/cse585-epiabm-base/outputs/runtime
  [ -e $HOME/repos/cse585-epiabm-base/outputs/runtime/_cache ] || \
    ln -s $(pwd)/outputs/runtime/_cache $HOME/repos/cse585-epiabm-base/outputs/runtime/_cache
  # E1: the epi-abm code and this branch with default flags must give identical outputs
  rt CODE=$HOME/repos/cse585-epiabm-base RT_PY=$(pwd)/.venv-abm/bin/python PASS_POOL=0 TAG=e1_base ARGS="$C --cycles 4"
  rt TAG=e1_ctxkv ARGS="$C --cycles 4"
  # E2/E9: history without and with caching; our full method
  rt TAG=e9_full_off ARGS="$C --cycles 8 --context full"
  rt PREFIX_CACHE=on TAG=e9_full_on ARGS="$C --cycles 8 --context full"
  rt PREFIX_CACHE=on KV_POLICY=sched TAG=e9_chunked_kv ARGS="$C --cycles 8 --context chunked --kv-hints --ctx-prewarm all"
  # E4 end to end: history-dependent directives change decisions, and so cases
  for pol in full window chunked none; do
    rt PREFIX_CACHE=on TAG=e4_mixed_$pol ARGS="$C --cycles 8 --context $pol --directive-style mixed"
  done
fi
echo "[queue2] QUEUE_DONE $(date)"
