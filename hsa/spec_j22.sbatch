#!/bin/bash
#SBATCH --job-name=spec_j22
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:20:00
#SBATCH --output=results/slurm-spec_j22-%j.out

# J14 again with 24 end-to-end prompts (3 per domain) instead of 8. submit from 598-HSA/hsa (README.md)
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
# read only: the Instruct 1B has the same GEMM shapes as the base 1B
test -f $SPEC_CSV || { echo "missing $SPEC_CSV, run spec_j1 first"; exit 1; }
export OLMO_TUNABLE_CSV=$SPEC_CSV

J2=results/spec_accept_24795768.json
test -f $J2 || { echo "missing $J2 (J2 continuations)"; exit 1; }
echo "=== base vs instruct 1B: teacher forcing (120 prompts), cost + end to end gamma 2/4, 24 prompts $(date)"
python spec_align.py --continuations $J2 --prompts $P --per-domain 3 --gammas 2,4 --tag e2e24
echo "done $(date)"
