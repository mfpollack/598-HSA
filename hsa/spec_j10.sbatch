#!/bin/bash
#SBATCH --job-name=spec_j10
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:10:00
#SBATCH --output=results/slurm-spec_j10-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j10.sbatch  (order and minutes in RUNS_DEEP.md)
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

J2=results/spec_accept_24795768.json
test -f $J2 || { echo "missing $J2 (J2 continuations)"; exit 1; }
echo "=== tests $(date)"
(cd $PROJ/598-HSA && python -m pytest -q tests/test_spec_deep.py) || { echo "tests failed"; exit 1; }
echo "=== teacher-forced acceptance, confidence, token types: truncated 1B + self drafts, 120 prompts $(date)"
python spec_deep.py accept --continuations $J2
echo "done $(date)"
