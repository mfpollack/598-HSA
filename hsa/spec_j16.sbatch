#!/bin/bash
#SBATCH --job-name=spec_j16
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA100x4-interactive
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-spec_j16-%j.out

# same draft ladder on an A100 (timing and NVML energy only, no ncu counters)
source ~/classes/598/env.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJ/598-HSA
export TORCHINDUCTOR_CACHE_DIR=/work/nvme/bikd/$USER/598/inductor_cache
cd $PROJ/598-HSA/hsa
mkdir -p results
P=data/spec_prompts.jsonl
# the A40 csv's picks don't carry over, so tune the decode/verify/draft shapes for this GPU into its own csv
A100_CSV=$PROJ/598-HSA/results/tunable/tunableop_a100_spec.csv

echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv

echo "=== tune decode/verify/draft shapes on the A100 $(date)"
rm -f $A100_CSV
OLMO_TUNABLE_CSV=$A100_CSV OLMO_TUNABLE_TUNE=1 python spec_tune.py --batches 1,8 || { echo "tuning failed"; exit 1; }
export OLMO_TUNABLE_CSV=$A100_CSV

echo "=== per-step cost, batch 1/8, context 512/2048, energy per phase $(date)"
python spec_cost.py --batches 1,8 --contexts 512,2048 --rows 1,3,5 || exit 1
echo "=== draft ladder x gamma 2/4 x 8 prompts $(date)"
python spec_bench.py --prompts $P --per-domain 1 --draft-level eager,fused,graph,full --gammas 2,4 \
    --repeats 1 --energy --tag a100_ladder
echo "done $(date)"
