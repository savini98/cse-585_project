#!/bin/bash
# Horizon ablation: same setup as the p10 runs (10 counties, 30 worlds, 2 GPUs + 2 CPU workers x 8 threads,
# seed 42, cold start), with the horizon doubled (8 weekly cycles = 56 days) and tripled (12 cycles = 84 days).
# Per horizon: lrcf, milp, cycleplan (pipelined), then the FIFO baseline (strict). Jobs run one after another,
# so they never share lh2200 (overlap would distort the timings).
#   bash scripts/horizon_ablation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
COUNTIES=38093,26041,01031,13013,19169,17037,42013,37133,53035,34015
dep=""
for h in 8:56:04:00:00 12:84:06:00:00; do
  IFS=: read -r cyc days hh mm ss <<< "$h"
  j=$(COUNTIES=$COUNTIES STRATEGIES="lrcf milp cycleplan" MODE=pipelined TAG=p10h$days EXTRA="--cycles $cyc" \
      sbatch --parsable --time=$hh:$mm:$ss $dep scripts/runtime_job.sbatch)
  echo "${days} days, lrcf/milp/cycleplan: $j"; dep="--dependency=afterany:$j"
  j=$(COUNTIES=$COUNTIES STRATEGIES="fifo" MODE=strict TAG=p10h$days EXTRA="--cycles $cyc" \
      sbatch --parsable --time=$hh:$mm:$ss $dep scripts/runtime_job.sbatch)
  echo "${days} days, FIFO baseline: $j"; dep="--dependency=afterany:$j"
done
