#!/bin/bash
# Fourth clarity3 queue: the daily-horizon runs (E8) again, after the context fit got a 5 % margin (the first
# attempt stopped at day 27 when a full-history prompt passed the 8192-token limit), each policy separately
# so one failure does not stop the others. Run from the repository root.
set -uo pipefail
cd "$(dirname "$0")/../.."
export VLLM=${VLLM:-~/miniconda3/envs/vllm_env/bin/vllm} PY=${PY:-.venv/bin/python}
export RUN=${RUN:-baselines/fifo_strict_10cty_w30}
r() { env "$@" bash smoke_tests_3090/scripts/replay_local.sh || echo "[queue4] FAILED: $*"; }
rt() { env "$@" bash smoke_tests_3090/scripts/runtime_local.sh || echo "[queue4] FAILED: $*"; }
echo "[queue4] start $(date)"
mv outputs/replay/kvE_daily_full_cacheon outputs/replay/kvE_daily_full_cacheon_overflow 2>/dev/null
for pol in chunked stubbed full; do
  r REGIONS=10 CYCLES=154 POLICIES="$pol" EXTRA="--concurrency 4" TAG=kvE_daily
done
r REGIONS=10 CYCLES=154 POLICIES="chunked" KV_POLICY=sched EXTRA="--concurrency 4 --prewarm budget" \
  TAG=kvE_daily_sched_warm
# chunk-size floor at 100 regions (simulated: -27 % tokens computed with schedule-aware eviction), no prewarm
# so the eviction effect is isolated; the matched run without the floor
D="REGIONS=100 CYCLES=22 POLICIES=chunked KV_POLICY=sched"
r $D EXTRA="--concurrency 4" TAG=kvD_r100_sched
r $D EXTRA="--concurrency 4 --ctx-high-floor 800" TAG=kvD_r100_sched_h800
r REGIONS=100 CYCLES=22 POLICIES=chunked EXTRA="--concurrency 4 --ctx-high-floor 800" TAG=kvD_r100_stock_h800
# E4 counterpart: the mixed-style runs' targets stated explicitly (all decisions correct), to measure what the
# wrong look-back answers cost in cases
rt PREFIX_CACHE=on TAG=e4_rule_full ARGS="--counties 01031 --cycles 8 --context full --directive-style rule"
echo "[queue4] QUEUE_DONE $(date)"
