#!/bin/bash
# Eighth clarity3 queue: KV hints that follow the runtime's real call order (CONTEXT_KV_RESULTS.md §5.5).
# The replay makes its calls as the runtime does: every government call of a cycle, then every regional call
# (--call-layout grouped), with the regions largest first, as LRCF orders them (--burst-order size). Only the
# eviction and the hints differ: stock LRU; ours with the planned hints the runtime sent before (county order,
# interleaved); ours with observed hints (dispatch order, next cycle predicted to repeat it).
# Simulated (scripts/hint_order.py, 30 regions, full history, 96k pool, LRCF order): LRU 2,882k tokens computed,
# planned hints 2,403k, observed hints 1,526k (oracle 1,525k).
# Run from the repository root.
set -uo pipefail
cd "$(dirname "$0")/../.."
export VLLM=${VLLM:-~/miniconda3/envs/vllm_env/bin/vllm} PY=${PY:-.venv/bin/python}
export RUN=${RUN:-baselines/fifo_strict_10cty_w30}
r() { env "$@" bash smoke_tests_3090/scripts/replay_local.sh || echo "[queue8] FAILED: $*"; }
echo "[queue8] start $(date)"
L="--call-layout grouped --burst-order size"
D="REGIONS=30 CYCLES=22 POLICIES=full"
r $D EXTRA="$L" TAG=kvI_lrcf_stock
r $D KV_POLICY=sched EXTRA="$L --hint-order planned" TAG=kvI_lrcf_sched_planned
r $D KV_POLICY=sched EXTRA="$L --hint-order observed" TAG=kvI_lrcf_sched_observed
echo "[queue8] QUEUE_DONE $(date)"
