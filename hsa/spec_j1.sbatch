#!/bin/bash
#SBATCH --job-name=spec_j1
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:25:00
#SBATCH --output=results/slurm-spec_j1-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j1.sbatch  (order and minutes in README.md)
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
APE_CSV=$PROJ/598-HSA/results/tunable/tunableop_a40.csv
test -f $APE_CSV || { echo "missing $APE_CSV"; exit 1; }

echo "=== gpu tests $(date)"
(cd $PROJ/598-HSA && python -m pytest -q tests/test_speculative.py tests/test_spec_study.py tests/test_fast_decode.py \
    tests/test_kernels.py) || { echo "tests failed"; exit 1; }

echo "=== tune the new GEMM shapes into $SPEC_CSV $(date)"
# start from a copy so the APE shapes are read, not retuned; the APE csv is never written
cp $APE_CSV $SPEC_CSV
OLMO_TUNABLE_CSV=$SPEC_CSV OLMO_TUNABLE_TUNE=1 python spec_tune.py || { echo "tuning failed"; rm -f $SPEC_CSV; exit 1; }
echo "csv lines: ape $(wc -l < $APE_CSV), spec $(wc -l < $SPEC_CSV)"
[ $(wc -l < $SPEC_CSV) -gt $(wc -l < $APE_CSV) ] || { echo "no new shapes written"; exit 1; }
export OLMO_TUNABLE_CSV=$SPEC_CSV

# 16-token smoke runs of every new path; outputs go to results/smoke_<job>
S=results/smoke_$SLURM_JOB_ID
echo "=== smoke: acceptance $(date)"
python spec_accept.py --prompts $P --per-domain 1 --new-tokens 16 --out-dir $S || exit 1
echo "=== smoke: cost + energy $(date)"
python spec_cost.py --batches 1,8 --contexts 512,4096 --rows 1,4 --calls 5 --trials 1 --energy-rows 3 \
    --min-seconds 1 --idle-seconds 1 --energy-trials 1 --out-dir $S || exit 1
echo "=== smoke: ladder, oracle, lockstep batch, draft context cap, energy split $(date)"
python spec_bench.py --prompts $P --per-domain 1 --draft-kind oracle --alpha 0.6 --draft-level eager,fused,graph,full \
    --batch 1,2 --draft-ctx 64 --gammas 2 --new 16 --repeats 1 --draft-steps 8 --energy --tag smoke --out-dir $S || exit 1
echo "=== smoke: real draft at 4096 context $(date)"
python spec_bench.py --prompt 4096 --draft-level full --gammas 2 --new 16 --repeats 1 --draft-steps 8 --tag smoke_long \
    --out-dir $S || exit 1
echo "=== smoke: prompt lookup $(date)"
python spec_bench.py --draft-kind lookup --gammas 2 --new 16 --repeats 1 --tag smoke_lookup --out-dir $S || exit 1
echo "done $(date)"
