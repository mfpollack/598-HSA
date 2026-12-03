#!/bin/bash
#SBATCH --job-name=spec_j7
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:32:00
#SBATCH --output=results/slurm-spec_j7-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j7.sbatch  (order and minutes in README.md)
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
# the APE csv plus the shapes spec_j1 tuned; without it TunableOp would tune every new shape here
test -f $SPEC_CSV || { echo "missing $SPEC_CSV, run spec_j1 first"; exit 1; }
export OLMO_TUNABLE_CSV=$SPEC_CSV

echo "=== draft ladder x gamma 1-4 x 24 more prompts (4th-6th of each domain) $(date)"
python spec_bench.py --prompts $P --per-domain 3 --prompt-offset 3 --draft-level eager,fused,graph,full \
    --gammas 1,2,3,4 --repeats 1 --energy --tag ladder_more
echo "done $(date)"
