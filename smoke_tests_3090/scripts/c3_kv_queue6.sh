#!/bin/bash
# Sixth clarity3 queue: the grace window for calls that arrive out of planned order when several are in
# flight (KV_GRACE, CONTEXT_KV_RESULTS.md §5.3). Matched to the 100-region runs measured without it
# (kvD_r100_sched_h800 from queue 4, kvD_r100_sched_warm from queue 1); only KV_GRACE differs.
# Simulated: chunked at mark 800 1,631k -> 1,567k tokens computed; full + prewarm 9,363k -> 8,859k.
# Then two timing repeats of the headline 10-region comparison (the plan asked for repeats; one run each so far).
# Run from the repository root.
set -uo pipefail
cd "$(dirname "$0")/../.."
export VLLM=${VLLM:-~/miniconda3/envs/vllm_env/bin/vllm} PY=${PY:-.venv/bin/python}
export RUN=${RUN:-baselines/fifo_strict_10cty_w30}
r() { env "$@" bash smoke_tests_3090/scripts/replay_local.sh || echo "[queue6] FAILED: $*"; }
echo "[queue6] start $(date)"
D="REGIONS=100 CYCLES=22 KV_POLICY=sched KV_GRACE=8"
r $D POLICIES=chunked EXTRA="--concurrency 4 --ctx-high-floor 800" TAG=kvD_r100_sched_g8_h800
r $D POLICIES=full EXTRA="--concurrency 4 --prewarm budget" TAG=kvD_r100_sched_warm_g8
# timing repeats of the headline real-server comparison (10 regions, 32k pool; queue 1 section A), twice more
P="REGIONS=10 CYCLES=22 NUM_BLOCKS=2000"
for rep in 1 2; do
  r $P POLICIES="full chunked" TAG=kvA_p32_stock_rep$rep
  r $P POLICIES="full" KV_POLICY=sched TAG=kvA_p32_sched_rep$rep
  r $P POLICIES="chunked" KV_POLICY=sched EXTRA="--prewarm budget" TAG=kvA_p32_sched_warm_rep$rep
done
echo "[queue6] QUEUE_DONE $(date)"
