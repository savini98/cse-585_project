#!/bin/bash
# Context/KV evaluation (CLAUDE-context-kv.md) on the baseline's GPU layout: 2 GPUs, one vLLM server each, each
# server with its own 32k-token KV memory (NUM_BLOCKS=2000 x 16 tokens, as in context_kv_eval.sh). Same four arms
# and metrics as context_kv_eval.sh, with two changes so FIFO and Cycleplan runs can be told apart:
#   --affinity sticky     each county always on the same server (its history stays in one cache)
#   --burst-order trace   calls in the input run's own order (its GOV_DIRECTIVE start times, trace.csv)
# Input runs: Baseline (FIFO strict) and Cycleplan (pipelined), horizon ablation first (10 counties, 4/8/12 weekly
# cycles), then the county ablation (20, 15 counties, 4 cycles). One 2-GPU job per run and arm, one after another.
#   VLLM_BIN=/nfs/turbo/coe-alrodri/pkbiswas/cse585/venv-vllm085/bin/vllm bash scripts/context_kv_eval_2gpu.sh
#   then: .venv/bin/python scripts/context_kv_metrics.py outputs/replay_2gpu
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VLLM_BIN:?set VLLM_BIN to the vLLM 0.8.5 install}"
export VLLM_BIN
PY=${PY:-.venv/bin/python}
D=${RUNS_DIR:-outputs/runtime}
OUT=outputs/replay_2gpu
RUNS="baselines/fifo_strict_10cty_w30 $D/cycleplan_pipelined_p10
      $D/fifo_strict_p10h56 $D/cycleplan_pipelined_p10h56
      $D/fifo_strict_p10h84 $D/cycleplan_pipelined_p10h84
      $D/fifo_strict_p20 $D/cycleplan_pipelined_p20
      $D/fifo_strict_p15 $D/cycleplan_pipelined_p15"
COMMON="--affinity sticky --burst-order trace --out $OUT"

# Check first, without a GPU: every run exists and can be replayed this way (fake LLM, 2 servers, a few seconds).
for r in $RUNS; do
  [ -f "$r/summary.json" ] && [ -f "$r/trace.csv" ] || { echo "missing run or trace: $r"; exit 1; }
  "$PY" scripts/llm_replay.py "$r" --backend fake --servers 2 --context full --no-dump $COMMON \
      --out outputs/replay_check --tag "$(basename "$r")" > /dev/null || { echo "cannot replay $r; nothing submitted"; exit 1; }
  echo "ok: $r"
done

dep=""
arm() {  # arm <run> <arm name> <context policy> [sched]
  local r=$1 name=$2 ctx=$3 kv=${4:-} extra="$COMMON"
  [ -n "$kv" ] && extra="$extra --prewarm budget"
  local j
  j=$(NGPU=2 RUN=$r NUM_BLOCKS=2000 POLICIES=$ctx KV_POLICY=$kv EXTRA="$extra" TAG="$(basename "$r")_$name" \
      sbatch --parsable --gres=gpu:2 --job-name=cse585_replay2 $dep scripts/replay_job.sbatch)
  echo "$(basename "$r") $name: job $j"
  dep="--dependency=afterany:$j"
}
for r in $RUNS; do
  arm "$r" arm1 none             # baseline: no history, stock vLLM
  arm "$r" arm2 full             # baseline: full history, stock vLLM
  arm "$r" arm3 chunked          # baseline: chunked history, stock vLLM
  arm "$r" arm4 chunked sched    # our method: chunked history + our KV-cache management
done
echo "submitted; when all jobs are done: $PY scripts/context_kv_metrics.py $OUT"
