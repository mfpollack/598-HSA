#!/bin/bash
#SBATCH --job-name=spec_j13
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm-spec_j13-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j13.sbatch  (order and minutes in RUNS_DEEP.md)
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

# --adaptive picked from the offline J10 table (best global setting 7:0.45, plus two neighbours)
echo "=== adaptive gamma, 8 prompts $(date)"
python spec_deep.py adaptive --prompts $P --per-domain 1 --fixed 3,4 --adaptive 7:0.45,7:0.35,6:0.45
echo "done $(date)"
