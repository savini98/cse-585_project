#!/bin/bash
# Third clarity3 queue: two servers on one GPU (affinity, E7) with Qwen2.5-1.5B-Instruct, then model-size
# sensitivity (E10) with Qwen2.5-14B-Instruct-AWQ. Each model is downloaded first and deleted afterwards,
# because the disk is nearly full. Run from the repository root.
set -uo pipefail
cd "$(dirname "$0")/../.."
export VLLM=${VLLM:-~/miniconda3/envs/vllm_env/bin/vllm} PY=${PY:-.venv/bin/python}
export RUN=${RUN:-baselines/fifo_strict_10cty_w30}
HF=~/miniconda3/envs/vllm_env/bin/huggingface-cli
r() { env "$@" bash smoke_tests_3090/scripts/replay_local.sh || echo "[queue3] FAILED: $*"; }
echo "[queue3] start $(date)"
# --- H1: two servers, sticky affinity vs any free server (1.5B model, 64k-token pool per server)
M=Qwen/Qwen2.5-1.5B-Instruct
$HF download $M > /dev/null && echo "[queue3] downloaded $M"
H="MODEL=$M NSERVERS=2 GPU_MEM_UTIL=0.40 NUM_BLOCKS=4000 REGIONS=30 CYCLES=22"
r $H POLICIES="full chunked" TAG=kvH_2srv_off
r $H POLICIES="full chunked" EXTRA="--affinity sticky" TAG=kvH_2srv_sticky
r $H POLICIES="full chunked" KV_POLICY=sched EXTRA="--affinity sticky" TAG=kvH_2srv_sticky_sched
# --- E10 points for the small model: one server, 10 regions, cache on and off
r MODEL=$M GPU_MEM_UTIL=0.40 REGIONS=10 CYCLES=22 POLICIES="none full chunked" TAG=kvE10_1p5b
r MODEL=$M GPU_MEM_UTIL=0.40 REGIONS=10 CYCLES=22 POLICIES="full" PREFIX_CACHE=off TAG=kvE10_1p5b
# RQ4 by model size: does a model other than the 7B use the history for history-dependent directives?
r MODEL=$M GPU_MEM_UTIL=0.40 SCRIPT=scripts/directive_suite.py REGIONS=20 CYCLES=22 \
  POLICIES="none full window chunked" TAG=ds_1p5b
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct
# --- E10: 14B (AWQ) on one server
M=Qwen/Qwen2.5-14B-Instruct-AWQ
if [ "$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)" -gt 13 ]; then
  $HF download $M > /dev/null && echo "[queue3] downloaded $M"
  r MODEL=$M GPU_MEM_UTIL=0.92 REGIONS=10 CYCLES=22 POLICIES="none full chunked" TAG=kvE10_14b
  r MODEL=$M GPU_MEM_UTIL=0.92 REGIONS=10 CYCLES=22 POLICIES="full" PREFIX_CACHE=off TAG=kvE10_14b
  r MODEL=$M GPU_MEM_UTIL=0.92 SCRIPT=scripts/directive_suite.py REGIONS=20 CYCLES=22 \
    POLICIES="none full window chunked" TAG=ds_14b
  rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-14B-Instruct-AWQ
else
  echo "[queue3] not enough disk for the 14B model; skipped"
fi
echo "[queue3] QUEUE_DONE $(date)"
