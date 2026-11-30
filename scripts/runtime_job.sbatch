#!/bin/bash
# Baseline runtime job on lh2200: 2 GPUs + 2 CPU workers x 8 threads (16 cores; budget fixed by the deck). One vLLM server per GPU, then each strategy in turn
# on the same hardware, model and inputs.
#   COUNTIES=01031,13013,17037 STRATEGIES="sequential fifo" TAG=smoke3 sbatch scripts/runtime_job.sbatch
#SBATCH --job-name=cse585_runtime
#SBATCH --account=alrodri
#SBATCH --partition=alrodri-a100
#SBATCH --nodelist=lh2200
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=18
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/runtime_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load python/3.11.5
export HF_HOME=/nfs/turbo/coe-alrodri/pkbiswas/cse585/hf_cache
COUNTIES="${COUNTIES:-01031,13013,17037}"
STRATEGIES="${STRATEGIES:-fifo}"
MODE="${MODE:-strict}"
TAG="${TAG:-baseline}"
EXTRA="${EXTRA:-}"
# Context/KV study (CONTEXT_KV_PLAN.md). Defaults reproduce the baseline servers exactly.
#   PREFIX_CACHE=on   automatic prefix caching + cached-token counts in each response's usage
#   LLM_ARGS="..."    extra vllm serve flags (e.g. a smaller --gpu-memory-utilization for the memory sweep)
#   e.g. PREFIX_CACHE=on EXTRA="--context chunked --llm-affinity sticky" TAG=ctx10 sbatch scripts/runtime_job.sbatch
PREFIX_CACHE="${PREFIX_CACHE:-off}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.30}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
LLM_ARGS="${LLM_ARGS:-}"
KV_POLICY="${KV_POLICY:-}"        # lru|sched|conv: KV eviction plugin (runtime/kv/vllm_patch.py); add --kv-hints to EXTRA
KV_GRACE="${KV_GRACE:-0}"         # sched/conv: calls a planned call may arrive late; use 2 x --llm-concurrency
VLLM_BIN="${VLLM_BIN:-.venv-llm/bin/vllm}"   # another vLLM install, e.g. 0.8.5 for the KV plugin (CONTEXT_KV_CLUSTER.md)
KV_ENV=()
if [ -n "$KV_POLICY" ]; then
  KV_ENV=(PYTHONPATH="$(pwd)/kvplugin" KV_POLICY="$KV_POLICY" KV_GRACE="$KV_GRACE")
fi
if [ "$PREFIX_CACHE" = "on" ]; then
  CACHE_ARGS="--enable-prefix-caching --enable-prompt-tokens-details"
else
  CACHE_ARGS="--no-enable-prefix-caching"
fi

# lh2200 GPUs are Exclusive_Process: one process per GPU. CUDA MPS lets vLLM and the forecasting worker
# share each GPU (the MPS pipe path must be short: unix-socket length limit).
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_${SLURM_JOB_ID}_pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_${SLURM_JOB_ID}_log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d

# GPUs are renumbered 0,1 inside the job
for i in 0 1; do
  env CUDA_VISIBLE_DEVICES=$i ${KV_ENV[@]+"${KV_ENV[@]}"} "$VLLM_BIN" serve Qwen/Qwen2.5-7B-Instruct --port $((8000 + i)) \
      --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" --seed 0 $CACHE_ARGS $LLM_ARGS \
      > outputs/logs/vllm_${SLURM_JOB_ID}_gpu$i.log 2>&1 &
done
trap 'kill $(jobs -p) 2>/dev/null || true; echo quit | nvidia-cuda-mps-control || true' EXIT
for p in 8000 8001; do
  until curl -s localhost:$p/v1/models >/dev/null; do sleep 10; done
done
echo "[job] vLLM ready $(date); vLLM $("$(dirname "$VLLM_BIN")/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown) ($VLLM_BIN)"
if [ -n "$KV_POLICY" ] && ! grep -q "eviction policy" outputs/logs/vllm_${SLURM_JOB_ID}_gpu0.log; then
  echo "[job] the KV plugin did not load into this vLLM version (see the vLLM log); stopping"; exit 3
fi
# KV pool per server, as vLLM reports it at start-up ("GPU KV cache size: N tokens"); smallest of the two
KV_POOL=$(grep -ohE 'GPU KV cache size: [0-9,]+' outputs/logs/vllm_${SLURM_JOB_ID}_gpu*.log 2>/dev/null \
          | grep -oE '[0-9,]+$' | tr -d , | sort -n | head -1 || true)
echo "[job] KV pool per server: ${KV_POOL:-unknown} tokens (prefix cache $PREFIX_CACHE)"
POOL_ARG=""
[ -n "$KV_POOL" ] && POOL_ARG="--kv-pool-tokens $KV_POOL"

for s in $STRATEGIES; do
  .venv/bin/python run_runtime.py --strategy "$s" --mode "$MODE" --counties "$COUNTIES" \
      --gpus 0,1 --llm-ports 8000,8001 --cpu-workers 2 --cpu-threads 8 --tag "$TAG" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" $POOL_ARG $EXTRA
done
.venv/bin/python scripts/compare_runs.py outputs/runtime/*_${MODE}_${TAG}
