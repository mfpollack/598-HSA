#!/bin/bash
#SBATCH --job-name=spec_j11
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:28:00
#SBATCH --output=results/slurm-spec_j11-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j11.sbatch  (order and minutes in RUNS_DEEP.md)
source ~/classes/598/env.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJ/598-HSA
export TORCHINDUCTOR_CACHE_DIR=/work/nvme/bikd/$USER/598/inductor_cache
cd $PROJ/598-HSA/hsa
mkdir -p results
P=data/spec_prompts.jsonl
SPEC_CSV=$PROJ/598-HSA/results/tunable/tunableop_a40_spec.csv

echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv
# read only: the truncated and self drafts reuse the 1B and 7B GEMM shapes spec_j1 already tuned
test -f $SPEC_CSV || { echo "missing $SPEC_CSV, run spec_j1 first"; exit 1; }
export OLMO_TUNABLE_CSV=$SPEC_CSV

echo "=== draft cost (graph, full) + end-to-end gamma 1-4, 8 prompts, truncated 1B and self drafts $(date)"
python spec_deep.py cost --prompts $P --per-domain 1 --levels graph,full --gammas 1,2,3,4
echo "done $(date)"
