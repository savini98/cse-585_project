#!/bin/bash
# End-to-end runtime runs on a single-GPU machine without Slurm or MPS (clarity3): one vLLM server and the
# runtime's GPU forecasting worker share the GPU (vLLM gets GPU_MEM_UTIL of it), CPU workers as usual.
#   CODE=~/repos/cse585-epiabm-base RT_PY=.venv-abm/bin/python TAG=e1_base ARGS="--counties 01031" \
#     bash smoke_tests_3090/scripts/runtime_local.sh
# PREFIX_CACHE on|off, KV_POLICY (eviction plugin), KV_GRACE (calls; 2 x LLM calls in flight), GPU_MEM_UTIL,
# ARGS (extra run_runtime.py arguments).
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
VLLM="${VLLM:-$HOME/miniconda3/envs/vllm_env/bin/vllm}"
RT_PY="${RT_PY:-$REPO/.venv-abm/bin/python}"
CODE="${CODE:-$REPO}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PREFIX_CACHE="${PREFIX_CACHE:-off}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.70}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
PORT="${PORT:-8000}"
TAG="${TAG:-local}"
ARGS="${ARGS:-}"
KV_POLICY="${KV_POLICY:-}"
LOG="$REPO/outputs/logs/vllm_rt_${TAG}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$REPO/outputs/logs"
if [ "$PREFIX_CACHE" = "on" ]; then
  CACHE_ARGS="--enable-prefix-caching --enable-prompt-tokens-details"
else
  CACHE_ARGS="--no-enable-prefix-caching --enable-prompt-tokens-details"
fi
KV_ENV=()
if [ -n "$KV_POLICY" ]; then
  KV_ENV=(PYTHONPATH="$REPO/kvplugin" KV_POLICY="$KV_POLICY" KV_GRACE="${KV_GRACE:-0}"
          KV_STATS="$REPO/outputs/logs/kvstats_rt_${TAG}.jsonl")
fi
env CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 "${KV_ENV[@]}" "$VLLM" serve "$MODEL" --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" --seed 0 $CACHE_ARGS \
    --disable-log-requests --enforce-eager > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT
until curl -s "localhost:$PORT/v1/models" >/dev/null; do
  if ! kill -0 $SERVER 2>/dev/null; then echo "[runtime_local] vLLM exited; see $LOG"; tail -20 "$LOG"; exit 1; fi
  sleep 5
done
KV_POOL=$(grep -ohE 'GPU KV cache size: [0-9,]+' "$LOG" | grep -oE '[0-9,]+$' | tr -d , | head -1 || true)
echo "[runtime_local] vLLM ready $(date), KV pool ${KV_POOL:-?}, cache $PREFIX_CACHE, policy ${KV_POLICY:-stock}, code $CODE"
# the context-kv code takes the measured pool for its budget (the older code has no such flag: PASS_POOL=0)
if [ "${PASS_POOL:-1}" = 1 ] && [ -n "$KV_POOL" ]; then
  ARGS="$ARGS --kv-pool-tokens $KV_POOL --gpu-mem-util $GPU_MEM_UTIL --max-model-len $MAX_MODEL_LEN"
fi
cd "$CODE"
"$RT_PY" run_runtime.py --strategy fifo --mode strict --gpus 0 --llm-ports "$PORT" --llm-model "$MODEL" \
    --cpu-workers 2 --cpu-threads 8 --tag "$TAG" $ARGS
