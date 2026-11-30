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
NGPU="${NGPU:-1}"                       # servers, one per GPU (ports 8000..); submit with --gres=gpu:$NGPU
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
# server 0 logs to vllm_replay_<job>.log (as with one GPU), server i > 0 to vllm_replay_<job>_gpu<i>.log
PORTS=""
for ((i = 0; i < NGPU; i++)); do
  LOG=outputs/logs/vllm_replay_${SLURM_JOB_ID}.log; [ "$i" -gt 0 ] && LOG=outputs/logs/vllm_replay_${SLURM_JOB_ID}_gpu$i.log
  env CUDA_VISIBLE_DEVICES=$i VLLM_SERVER_DEV_MODE=1 ${KV_ENV[@]+"${KV_ENV[@]}"} "$VLLM_BIN" serve Qwen/Qwen2.5-7B-Instruct \
      --port $((8000 + i)) --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" --seed 0 \
      $CACHE_ARGS $LLM_ARGS > "$LOG" 2>&1 &
  PIDS[$i]=$!
  PORTS="${PORTS:+$PORTS,}$((8000 + i))"
done
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
for ((i = 0; i < NGPU; i++)); do
  until curl -s localhost:$((8000 + i))/v1/models >/dev/null; do
    kill -0 "${PIDS[$i]}" 2>/dev/null || { echo "[job] vLLM server $i exited during start-up (see its log); stopping"; exit 4; }
    sleep 10
  done
done
KV_POOL=$(grep -ohE 'GPU KV cache size: [0-9,]+' outputs/logs/vllm_replay_${SLURM_JOB_ID}.log 2>/dev/null \
          | grep -oE '[0-9,]+$' | tr -d , | head -1 || true)
echo "[job] $NGPU vLLM server(s) ready $(date) on ports $PORTS; KV pool per server ${KV_POOL:-unknown} tokens; prefix cache $PREFIX_CACHE; KV policy $KV_LABEL"
echo "[job] vLLM $("$(dirname "$VLLM_BIN")/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown) ($VLLM_BIN)"
if [ -n "$KV_POLICY" ]; then
  for f in outputs/logs/vllm_replay_${SLURM_JOB_ID}.log outputs/logs/vllm_replay_${SLURM_JOB_ID}_gpu*.log; do
    [ -f "$f" ] || continue
    grep -q "eviction policy" "$f" || { echo "[job] the KV plugin did not load into this vLLM version ($f); stopping"; exit 3; }
  done
fi
POOL_ARG=""
[ -n "$KV_POOL" ] && POOL_ARG="--kv-pool-tokens $KV_POOL"

for pol in $POLICIES; do
  .venv/bin/python scripts/llm_replay.py "$RUN" --ports "$PORTS" --regions "$REGIONS" --cycles "$CYCLES" \
      --context "$pol" --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" $POOL_ARG $EXTRA \
      --kv-policy "$KV_LABEL" --kv-grace "$KV_GRACE" --tag "${TAG}_${pol}_cache${PREFIX_CACHE}"
done
