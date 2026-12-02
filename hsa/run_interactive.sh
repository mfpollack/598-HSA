#!/bin/bash
# the interactive A40/A100 partitions allow one job per user at a time, so submit the jobs one after another
# usage (on the Delta login node, from 598-HSA/hsa): nohup ./run_interactive.sh 10 8 14 9 12 15 > ~/runq.log 2>&1 &
cd "$(dirname "$0")"
for n in "$@"; do
  j=$(sbatch --parsable --partition=gpuA40x4-interactive spec_j$n.sbatch)
  echo "$(date +%H:%M) submitted j$n as $j"
  while squeue -h -j $j | grep -q .; do sleep 60; done
  echo "$(date +%H:%M) j$n $(sacct -j $j -X -n -o State,Elapsed)"
done
echo "$(date +%H:%M) all done"
