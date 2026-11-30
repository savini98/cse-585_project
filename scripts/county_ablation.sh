#!/bin/bash
# County ablation: same setup as the p10 runs (28 days = 4 weekly cycles, 30 worlds, 2 GPUs + 2 CPU workers x 8
# threads, seed 42, cold start) with 20 and then 15 counties. The 10 extra counties are the closest-size match to
# each of the 10 (other states); their populations, cases, true parameters and networks (.npz) are symlinks to
# COVID-ABM data. 15 = the 10 + 46035, 21073, 55089, 45013, 24021; 20 = 15 + 39031, 56025, 06057, 41043, 05143.
# Per set: lrcf, milp, cycleplan (pipelined), then the FIFO baseline (strict). Jobs run one after another.
#   bash scripts/county_ablation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# sorted by size, small -> large
C20=38093,46035,39031,26041,01031,21073,13013,56025,19169,55089,06057,17037,42013,41043,45013,37133,05143,24021,53035,34015
C15=38093,46035,26041,01031,21073,13013,19169,55089,17037,42013,45013,37133,24021,53035,34015
dep=""
for s in "20:$C20:05:00:00:02:00:00" "15:$C15:04:00:00:01:30:00"; do
  IFS=: read -r n counties mh mm ms bh bm bs <<< "$s"
  j=$(COUNTIES=$counties STRATEGIES="lrcf milp cycleplan" MODE=pipelined TAG=p$n \
      sbatch --parsable --time=$mh:$mm:$ms $dep scripts/runtime_job.sbatch)
  echo "$n counties, lrcf/milp/cycleplan: $j"; dep="--dependency=afterany:$j"
  j=$(COUNTIES=$counties STRATEGIES="fifo" MODE=strict TAG=p$n \
      sbatch --parsable --time=$bh:$bm:$bs $dep scripts/runtime_job.sbatch)
  echo "$n counties, FIFO baseline: $j"; dep="--dependency=afterany:$j"
done
