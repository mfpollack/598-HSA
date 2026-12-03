#!/bin/bash
#SBATCH --job-name=spec_j21
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-spec_j21-%j.out

# J16's A100 draft ladder again on 24 prompts (3 per domain, the J4 ones), gamma 2/4. No tuning: reads J16's csv.
source ~/classes/598/env.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJ/598-HSA
export TORCHINDUCTOR_CACHE_DIR=/work/nvme/bikd/$USER/598/inductor_cache
cd $PROJ/598-HSA/hsa
mkdir -p results
P=data/spec_prompts.jsonl
A100_CSV=$PROJ/598-HSA/results/tunable/tunableop_a100_spec.csv

echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv
# read only (tuning stays off without OLMO_TUNABLE_TUNE)
test -f $A100_CSV || { echo "missing $A100_CSV, run spec_j16 first"; exit 1; }
export OLMO_TUNABLE_CSV=$A100_CSV

echo "=== draft ladder x gamma 2/4 x 24 prompts $(date)"
python spec_bench.py --prompts $P --per-domain 3 --draft-level eager,fused,graph,full --gammas 2,4 \
    --repeats 1 --energy --tag a100_ladder24
echo "done $(date)"
