#!/bin/bash
#SBATCH --job-name=spec_j5
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:25:00
#SBATCH --output=results/slurm-spec_j5-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j5.sbatch  (order and minutes in README.md)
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

echo "=== prompt lookup $(date)"
python spec_bench.py --prompts $P --per-domain 2 --draft-kind lookup --gammas 1,2,4 --repeats 1 --energy --tag lookup
echo "=== oracle draft: real graphed draft cost, controlled acceptance $(date)"
python spec_bench.py --draft-kind oracle --draft-level graph --alpha 0,0.2,0.4,0.6,0.8,1 --gammas 1,2,3,4 \
    --repeats 2 --energy --tag oracle
echo "=== lockstep batch $(date)"
python spec_bench.py --batch 1,2,4,8 --draft-level graph --gammas 1,2,3 --repeats 2 --energy --tag batch
echo "=== 4096-token prompt $(date)"
python spec_bench.py --prompt 4096 --draft-level graph,full --gammas 1,2,3 --repeats 2 --energy --tag long
echo "done $(date)"
