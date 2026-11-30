#!/bin/bash
# LLM-only replays for the context/KV study (CONTEXT_KV_PLAN.md, M3/E2-E8): one GPU, one vLLM server, no
# ABM. Each context policy replays the same workload; the prefix cache is emptied before every replay.
#   RUN=baselines/fifo_strict_10cty_w30 REGIONS=100 CYCLES=22 TAG=r100 sbatch scripts/replay_job.sbatch
#   POLICIES="none full chunked" PREFIX_CACHE=off TAG=nocache sbatch scripts/replay_job.sbatch
#SBATCH --job-name=cse585_replay
#SBATCH --account=alrodri
#SBATCH --partition=alrodri-a100
#SBATCH --nodelist=lh2200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/logs/replay_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load python/3.11.5
export HF_HOME=/nfs/turbo/coe-alrodri/pkbiswas/cse585/hf_cache
RUN="${RUN:-baselines/fifo_strict_10cty_w30}"
REGIONS="${REGIONS:-0}"                 # 0 = the run's counties
CYCLES="${CYCLES:-0}"                   # 0 = the run's cycles
POLICIES="${POLICIES:-none full window summary chunked}"
PREFIX_CACHE="${PREFIX_CACHE:-on}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.30}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
TAG="${TAG:-replay}"
EXTRA="${EXTRA:-}"                      # more llm_replay.py flags, e.g. "--concurrency 8 --burst-order serpentine"
LLM_ARGS="${LLM_ARGS:---disable-log-requests}"
KV_POLICY="${KV_POLICY:-}"              # lru|sched|conv: KV eviction plugin (runtime/kv/vllm_patch.py)
KV_GRACE="${KV_GRACE:-0}"               # sched/conv: calls a planned call may arrive late; use 2 x --concurrency
NUM_BLOCKS="${NUM_BLOCKS:-}"            # fixed KV pool (16-token blocks) for memory-pressure runs
VLLM_BIN="${VLLM_BIN:-.venv-llm/bin/vllm}"   # another vLLM install, e.g. 0.8.5 for the KV plugin (CONTEXT_KV_CLUSTER.md)
mkdir -p outputs/logs
KV_ENV=()
KV_LABEL=stock
if [ -n "$KV_POLICY" ]; then
  KV_ENV=(PYTHONPATH="$(pwd)/kvplugin" KV_POLICY="$KV_POLICY" KV_GRACE="$KV_GRACE"
          KV_STATS="$(pwd)/outputs/logs/kvstats_${SLURM_JOB_ID}.jsonl")
  KV_LABEL="$KV_POLICY"
  EXTRA="--kv-hints $EXTRA"
fi
[ -n "$NUM_BLOCKS" ] && LLM_ARGS="--num-gpu-blocks-override $NUM_BLOCKS $LLM_ARGS"

if [ "$PREFIX_CACHE" = "on" ]; then
  CACHE_ARGS="--enable-prefix-caching --enable-prompt-tokens-details"
else
  CACHE_ARGS="--no-enable-prefix-caching --enable-prompt-tokens-details"
fi
# dev mode exposes POST /reset_prefix_cache, used to start every replay with an empty cache
env VLLM_SERVER_DEV_MODE=1 ${KV_ENV[@]+"${KV_ENV[@]}"} "$VLLM_BIN" serve Qwen/Qwen2.5-7B-Instruct --port 8000 \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" --seed 0 $CACHE_ARGS $LLM_ARGS \
    > outputs/logs/vllm_replay_${SLURM_JOB_ID}.log 2>&1 &
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
until curl -s localhost:8000/v1/models >/dev/null; do sleep 10; done
KV_POOL=$(grep -ohE 'GPU KV cache size: [0-9,]+' outputs/logs/vllm_replay_${SLURM_JOB_ID}.log 2>/dev/null \
          | grep -oE '[0-9,]+$' | tr -d , | head -1 || true)
echo "[job] vLLM ready $(date); KV pool ${KV_POOL:-unknown} tokens; prefix cache $PREFIX_CACHE; KV policy $KV_LABEL"
echo "[job] vLLM $("$(dirname "$VLLM_BIN")/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown) ($VLLM_BIN)"
if [ -n "$KV_POLICY" ] && ! grep -q "eviction policy" outputs/logs/vllm_replay_${SLURM_JOB_ID}.log; then
  echo "[job] the KV plugin did not load into this vLLM version (see the log); stopping"; exit 3
fi
POOL_ARG=""
[ -n "$KV_POOL" ] && POOL_ARG="--kv-pool-tokens $KV_POOL"

for pol in $POLICIES; do
  .venv/bin/python scripts/llm_replay.py "$RUN" --ports 8000 --regions "$REGIONS" --cycles "$CYCLES" \
      --context "$pol" --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" $POOL_ARG $EXTRA \
      --kv-policy "$KV_LABEL" --kv-grace "$KV_GRACE" --tag "${TAG}_${pol}_cache${PREFIX_CACHE}"
done
