#!/bin/bash
#SBATCH --job-name=spec_j17
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:50:00
#SBATCH --output=results/slurm-spec_j17-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j17.sbatch  (RUNS_DEEP.md)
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
# read only: training GEMMs are untuned shapes and use the default kernels
test -f $SPEC_CSV || { echo "missing $SPEC_CSV, run spec_j1 first"; exit 1; }
export OLMO_TUNABLE_CSV=$SPEC_CSV

J2=results/spec_accept_24795768.json
test -f $J2 || { echo "missing $J2 (J2 continuations)"; exit 1; }
test -f data/distill_prompts.jsonl || { echo "missing data/distill_prompts.jsonl"; exit 1; }
echo "=== distill the 8-layer 1B cut: generate, train 1600 steps (eval every 200), cost + end to end gamma 1-4 $(date)"
python spec_distill.py train --continuations $J2 --prompts $P --layers 8 --steps 1600 --eval-every 200 \
    --save-dir /work/nvme/bikd/$USER/598/distill/$SLURM_JOB_ID
echo "done $(date)"
