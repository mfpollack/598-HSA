#!/bin/bash
#SBATCH --job-name=spec_j20
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:40:00
#SBATCH --output=results/slurm-spec_j20-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j20.sbatch  (README.md)
# another checkpoint:  sbatch --export=ALL,STUDENT=/path/kd_8layers.pt,STUDENT_LAYERS=8 spec_j20.sbatch
source ~/classes/598/env.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJ/598-HSA
export TORCHINDUCTOR_CACHE_DIR=/work/nvme/bikd/$USER/598/inductor_cache
cd $PROJ/598-HSA/hsa
mkdir -p results
P=data/spec_prompts.jsonl
SPEC_CSV=$PROJ/598-HSA/results/tunable/tunableop_a40_spec.csv
STUDENT=${STUDENT:-/work/nvme/bikd/$USER/598/distill/24848634/kd_8layers.pt}
STUDENT_LAYERS=${STUDENT_LAYERS:-8}

echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv
# read only: the 1B and its cuts have the GEMM shapes spec_j1 already tuned
test -f $SPEC_CSV || { echo "missing $SPEC_CSV, run spec_j1 first"; exit 1; }
export OLMO_TUNABLE_CSV=$SPEC_CSV
test -f $STUDENT || { echo "missing $STUDENT"; exit 1; }

echo "=== recipe: whole 1B + $STUDENT ($STUDENT_LAYERS layers), full level, gamma 2/4 + adaptive 7:0.45, greedy + T 0.7/1.0, 24 prompts $(date)"
python spec_recipe.py --prompts $P --per-domain 3 --level full --fixed 2,4 --adaptive 7:0.45 --temps 0.7,1.0 \
    --student $STUDENT --student-layers $STUDENT_LAYERS --tag recipe
echo "done $(date)"
