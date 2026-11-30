#!/bin/bash
# Fifth clarity3 queue: what queue 3 could not run.
#   H: two servers on one GPU (E7), after the launcher's fix (vLLM 0.8.5 counts the first server's memory
#      against the second's share, so the second needs the cumulative share);
#   E10: Qwen2.5-14B-Instruct-AWQ, skipped in queue 3 for lack of disk.
# Both models go to RAM-backed /dev/shm instead of the nearly full disk and are deleted at the end.
# Run from the repository root.
set -uo pipefail
cd "$(dirname "$0")/../.."
export VLLM=${VLLM:-~/miniconda3/envs/vllm_env/bin/vllm} PY=${PY:-.venv/bin/python}
export RUN=${RUN:-baselines/fifo_strict_10cty_w30}
HF=~/miniconda3/envs/vllm_env/bin/huggingface-cli
SHM=/dev/shm/$USER-models
export HF_HOME=$SHM/hf_home              # download caches (incl. the xet chunk cache) also stay in RAM
mkdir -p "$SHM"
trap 'rm -rf "$SHM"' EXIT
r() { env "$@" bash smoke_tests_3090/scripts/replay_local.sh || echo "[queue5] FAILED: $*"; }
get() { $HF download "$1" --local-dir "$SHM/$(basename "$1")" > /dev/null && echo "[queue5] downloaded $1"; }
echo "[queue5] start $(date)"
# --- H: two servers, sticky affinity vs any free server (1.5B model, 64k-token pool per server)
get Qwen/Qwen2.5-1.5B-Instruct
M=$SHM/Qwen2.5-1.5B-Instruct
H="MODEL=$M NSERVERS=2 GPU_MEM_UTIL=0.40 NUM_BLOCKS=4000 REGIONS=30 CYCLES=22"
r $H POLICIES="full chunked" TAG=kvH_2srv_off
r $H POLICIES="full chunked" EXTRA="--affinity sticky" TAG=kvH_2srv_sticky
r $H POLICIES="full chunked" KV_POLICY=sched EXTRA="--affinity sticky" TAG=kvH_2srv_sticky_sched
rm -rf "$M"
# --- E10: 14B (AWQ) on one server
get Qwen/Qwen2.5-14B-Instruct-AWQ
M=$SHM/Qwen2.5-14B-Instruct-AWQ
r MODEL=$M GPU_MEM_UTIL=0.92 REGIONS=10 CYCLES=22 POLICIES="none full chunked" TAG=kvE10_14b
r MODEL=$M GPU_MEM_UTIL=0.92 REGIONS=10 CYCLES=22 POLICIES="full" PREFIX_CACHE=off TAG=kvE10_14b
r MODEL=$M GPU_MEM_UTIL=0.92 SCRIPT=scripts/directive_suite.py REGIONS=20 CYCLES=22 \
  POLICIES="none full window chunked" TAG=ds_14b
echo "[queue5] QUEUE_DONE $(date)"
