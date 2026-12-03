#!/bin/bash
#SBATCH --job-name=spec_j18d
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:45:00
#SBATCH --output=results/slurm-spec_j18d-%j.out

# submit from 598-HSA/hsa:  ./run_interactive.sh 18d  (README.md, distillation v2)
source ~/classes/598/env.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJ/598-HSA
export TORCHINDUCTOR_CACHE_DIR=/work/nvme/bikd/$USER/598/inductor_cache
cd $PROJ/598-HSA/hsa
mkdir -p results
P=data/spec_prompts.jsonl
SPEC_CSV=$PROJ/598-HSA/results/tunable/tunableop_a40_spec.csv
D=/work/nvme/bikd/$USER/598/distill_data

echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv
# read only: training GEMMs are untuned shapes and use the default kernels
test -f $SPEC_CSV || { echo "missing $SPEC_CSV, run spec_j1 first"; exit 1; }
export OLMO_TUNABLE_CSV=$SPEC_CSV

J2=results/spec_accept_24795768.json
test -f $J2 || { echo "missing $J2 (J2 continuations)"; exit 1; }
for s in web code fiction; do test -f $D/$s.npy || { echo "missing $D/$s.npy (distill_data.py)"; exit 1; }; done
echo "=== distill the whole 1B (16 layers) on the general mix, 500 steps of 8 x 512 (2.05M tokens), lm_head trains, lower lr; cost + end to end gamma 1-4 x 24 prompts $(date)"
python spec_distill2.py --name general --layers 16 --data web:0.7,code:0.15,fiction:0.15 --data-dir $D --tokens 2048000 --micro 4 --lr 3e-5 --train-lm-head --head-lr 1e-5 \
    --eval-every 50 --continuations $J2 --prompts $P --save-dir /work/nvme/bikd/$USER/598/distill/$SLURM_JOB_ID
echo "done $(date)"
