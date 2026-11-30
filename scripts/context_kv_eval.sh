#!/bin/bash
# Context/KV evaluation (CLAUDE-context-kv.md): the four arms, replayed on each input run (the team's FIFO runs:
# 10 counties at 4/8/12 weekly cycles; 10/15/20 counties at 4 cycles), with the KV memory fixed at 32k tokens
# (1.8 GB). One 1-GPU job per run and arm, each on a fresh vLLM server. Jobs run one after another, so they never
# share lh2200 (overlap would distort the timings).
#   bash scripts/context_kv_eval.sh
#   RUNS_DIR=/path/to/outputs/runtime bash scripts/context_kv_eval.sh    # if the runs are not in outputs/runtime
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
D=${RUNS_DIR:-outputs/runtime}
RUNS="baselines/fifo_strict_10cty_w30 $D/fifo_strict_p10h56 $D/fifo_strict_p10h84 $D/fifo_strict_p15 $D/fifo_strict_p20"

# Check first, without a GPU: every run exists and can be replayed (fake LLM, a few seconds).
for r in $RUNS; do
  [ -f "$r/summary.json" ] || { echo "missing run: $r"; exit 1; }
  "$PY" scripts/llm_replay.py "$r" --backend fake --context full --no-dump --out outputs/replay_check \
      --tag "$(basename "$r")" > /dev/null || { echo "cannot replay $r (error above); nothing submitted"; exit 1; }
  echo "ok: $r"
done

dep=""
arm() {  # arm <run> <arm name> <context policy> [sched]
  local r=$1 name=$2 ctx=$3 kv=${4:-} extra=""
  [ -n "$kv" ] && extra="--prewarm budget"
  local j
  j=$(RUN=$r NUM_BLOCKS=2000 POLICIES=$ctx KV_POLICY=$kv EXTRA="$extra" TAG="$(basename "$r")_$name" \
      sbatch --parsable $dep scripts/replay_job.sbatch)
  echo "$(basename "$r") $name: job $j"
  dep="--dependency=afterany:$j"
}
for r in $RUNS; do
  arm "$r" arm1 none             # baseline: no history, stock vLLM
  arm "$r" arm2 full             # baseline: full history, stock vLLM
  arm "$r" arm3 chunked          # baseline: chunked history, stock vLLM
  arm "$r" arm4 chunked sched    # our method: chunked history + our KV-cache management
done
echo "submitted; when all jobs are done: $PY scripts/context_kv_metrics.py"
