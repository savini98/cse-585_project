#!/bin/bash
# Seventh clarity3 queue: schedule-aware eviction with the 14B model (E10). Its KV pool (57k tokens; 197 KB per
# token) cannot hold 10 regions' full histories, so LRU keeps only 38% of the prefix. Matched to the LRU runs of
# queue 5 (kvE10_14b_*); only KV_POLICY (and prewarm) differ.
# Simulated on the queue-5 trace: full history 681k -> 226k tokens computed (oracle 225k).
# The model goes to RAM-backed /dev/shm (the disk is nearly full) and is deleted at the end.
# Run from the repository root.
set -uo pipefail
cd "$(dirname "$0")/../.."
export VLLM=${VLLM:-~/miniconda3/envs/vllm_env/bin/vllm} PY=${PY:-.venv/bin/python}
export RUN=${RUN:-baselines/fifo_strict_10cty_w30}
HF=~/miniconda3/envs/vllm_env/bin/huggingface-cli
SHM=/dev/shm/$USER-models
export HF_HOME=$SHM/hf_home
mkdir -p "$SHM"
trap 'rm -rf "$SHM"' EXIT
r() { env "$@" bash smoke_tests_3090/scripts/replay_local.sh || echo "[queue7] FAILED: $*"; }
get() { $HF download "$1" --local-dir "$SHM/$(basename "$1")" > /dev/null && echo "[queue7] downloaded $1"; }
echo "[queue7] start $(date)"
get Qwen/Qwen2.5-14B-Instruct-AWQ
M=$SHM/Qwen2.5-14B-Instruct-AWQ
r MODEL=$M GPU_MEM_UTIL=0.92 REGIONS=10 CYCLES=22 POLICIES="full" KV_POLICY=sched TAG=kvE10_14b_sched
r MODEL=$M GPU_MEM_UTIL=0.92 REGIONS=10 CYCLES=22 POLICIES="full chunked" KV_POLICY=sched EXTRA="--prewarm budget" \
  TAG=kvE10_14b_sched_warm
echo "[queue7] QUEUE_DONE $(date)"
