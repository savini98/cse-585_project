#!/bin/bash
# LLM-only replays on a single-GPU machine without Slurm (e.g. clarity3): start one vLLM server, replay
# each context policy against it (prefix cache emptied before each), stop the server. Same steps as
# scripts/replay_job.sbatch.
#   VLLM=~/miniconda3/envs/vllm_env/bin/vllm PY=.venv/bin/python GPU_MEM_UTIL=0.90 \
#     RUN=baselines/fifo_strict_10cty_w30 REGIONS=30 CYCLES=22 TAG=c3_r30 bash smoke_tests_3090/scripts/replay_local.sh
# KV_POLICY=lru|sched|conv loads the eviction plugin into vLLM (kvplugin/, runtime/kv/vllm_patch.py) and
# passes --kv-hints to the replay; KV_GRACE (calls, default 0) lets planned calls arrive that many positions
# late (use 2 x --concurrency); NUM_BLOCKS fixes the KV pool (--num-gpu-blocks-override, 16 tokens each).
# SCRIPT=scripts/directive_suite.py runs the directive suite instead of the replay (same arguments).
# NSERVERS=2 starts that many servers on the one GPU (ports PORT, PORT+1, ...), each with GPU_MEM_UTIL.
set -euo pipefail
cd "$(dirname "$0")/../.."
VLLM="${VLLM:-.venv-llm/bin/vllm}"
PY="${PY:-.venv/bin/python}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
RUN="${RUN:-baselines/fifo_strict_10cty_w30}"
REGIONS="${REGIONS:-0}"
CYCLES="${CYCLES:-0}"
POLICIES="${POLICIES:-none full window summary chunked}"
PREFIX_CACHE="${PREFIX_CACHE:-on}"
GPU="${GPU:-0}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
PORT="${PORT:-8000}"
TAG="${TAG:-local}"
NSERVERS="${NSERVERS:-1}"
EXTRA="${EXTRA:-}"
LLM_ARGS="${LLM_ARGS:---disable-log-requests}"
SCRIPT="${SCRIPT:-scripts/llm_replay.py}"
KV_POLICY="${KV_POLICY:-}"
NUM_BLOCKS="${NUM_BLOCKS:-}"
mkdir -p outputs/logs
LOG="outputs/logs/vllm_${TAG}_cache${PREFIX_CACHE}_$(date +%Y%m%d_%H%M%S).log"

# refuse to start on a GPU that is not free enough (another user's job, a leftover server)
free_mib=$(nvidia-smi --id="$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
total_mib=$(nvidia-smi --id="$GPU" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
need_mib=$(awk -v u="$GPU_MEM_UTIL" -v t="$total_mib" -v n="$NSERVERS" 'BEGIN{printf "%d", n * u * t}')
if [ "$free_mib" -lt "$need_mib" ]; then
  echo "[replay_local] GPU $GPU has ${free_mib} MiB free, needs ${need_mib} MiB (GPU_MEM_UTIL=$GPU_MEM_UTIL); not starting"
  exit 2
fi

if [ "$PREFIX_CACHE" = "on" ]; then
  CACHE_ARGS="--enable-prefix-caching --enable-prompt-tokens-details"
else
  CACHE_ARGS="--no-enable-prefix-caching --enable-prompt-tokens-details"
fi
KV_ENV=()
KV_LABEL=stock
if [ -n "$KV_POLICY" ]; then
  KV_ENV=(PYTHONPATH="$(pwd)/kvplugin" KV_POLICY="$KV_POLICY" KV_GRACE="${KV_GRACE:-0}"
          KV_STATS="$(pwd)/outputs/logs/kvstats_${TAG}.jsonl")
  KV_LABEL="$KV_POLICY"
  EXTRA="--kv-hints $EXTRA"
fi
[ -n "$NUM_BLOCKS" ] && LLM_ARGS="--num-gpu-blocks-override $NUM_BLOCKS $LLM_ARGS"
SERVERS=()
PORTS=""
BASELOG="$LOG"
for ((i = 0; i < NSERVERS; i++)); do
  P=$((PORT + i))
  LOGI="${BASELOG%.log}_s$i.log"
  [ "$NSERVERS" = 1 ] && LOGI="$LOG"
  # vLLM 0.8.5 counts every process's GPU memory (the servers started before this one included) against
  # --gpu-memory-utilization, so server i gets the cumulative share (i+1) x GPU_MEM_UTIL
  UTIL_I=$(awk -v u="$GPU_MEM_UTIL" -v i="$i" 'BEGIN{printf "%.3f", u * (i + 1)}')
  env CUDA_VISIBLE_DEVICES=$GPU VLLM_SERVER_DEV_MODE=1 "${KV_ENV[@]}" "$VLLM" serve "$MODEL" --port "$P" \
      --gpu-memory-utilization "$UTIL_I" --max-model-len "$MAX_MODEL_LEN" --seed 0 $CACHE_ARGS $LLM_ARGS \
      > "$LOGI" 2>&1 &
  SERVERS+=($!)
  PORTS="${PORTS:+$PORTS,}$P"
  trap 'for s in "${SERVERS[@]}"; do kill $s 2>/dev/null || true; done; wait 2>/dev/null || true' EXIT
  # start the servers one after another (each profiles the free memory at start-up)
  until curl -s "localhost:$P/v1/models" >/dev/null; do
    if ! kill -0 ${SERVERS[$i]} 2>/dev/null; then
      echo "[replay_local] vLLM exited during start-up; last lines of $LOGI:"; tail -20 "$LOGI"; exit 1
    fi
    sleep 5
  done
  LOG="$LOGI"
done
KV_POOL=$(grep -ohE 'GPU KV cache size: [0-9,]+' "$LOG" 2>/dev/null | grep -oE '[0-9,]+$' | tr -d , | head -1 || true)
echo "[replay_local] $NSERVERS vLLM server(s) ready $(date) on $PORTS; KV pool ${KV_POOL:-unknown} tokens each; prefix cache $PREFIX_CACHE; KV policy $KV_LABEL; log $LOG"
if [ -n "$KV_POLICY" ] && ! grep -q "kvpolicy: eviction policy" "$LOG"; then
  echo "[replay_local] KV_POLICY=$KV_POLICY but the plugin did not report itself in $LOG; stopping"; exit 3
fi
POOL_ARG=""
[ -n "$KV_POOL" ] && POOL_ARG="--kv-pool-tokens $KV_POOL"

for pol in $POLICIES; do
  "$PY" "$SCRIPT" "$RUN" --ports "$PORTS" --model "$MODEL" --regions "$REGIONS" --cycles "$CYCLES" \
      --context "$pol" --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" $POOL_ARG $EXTRA \
      --kv-policy "$KV_LABEL" --kv-grace "${KV_GRACE:-0}" --tag "${TAG}_${pol}_cache${PREFIX_CACHE}"
done
[ "$SCRIPT" = scripts/llm_replay.py ] && "$PY" scripts/summarize_replays.py outputs/replay/${TAG}_* || true
