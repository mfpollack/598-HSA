#!/bin/bash
#SBATCH --job-name=olmo-chunked
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:12:00
#SBATCH --output=results/slurm-chunked-%j.out

# submit from 598-HSA/hsa:  sbatch chunked.sbatch
source ~/classes/598/env.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJ/598-HSA
export TORCHINDUCTOR_CACHE_DIR=/work/nvme/bikd/$USER/598/inductor_cache
cd $PROJ/598-HSA/hsa
mkdir -p results

echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv
# without the csv TunableOp would tune (and rewrite the csv for) every new chunk shape
test -f $PROJ/598-HSA/results/tunable/tunableop_a40.csv || { echo "missing tunableop_a40.csv"; exit 1; }

echo "=== chunked tests $(date)"
(cd $PROJ/598-HSA && python -m pytest -q tests/test_chunked.py) || { echo "chunked tests failed"; exit 1; }
echo "=== chunked_bench $(date)"
python chunked_bench.py $BENCH_ARGS
echo "done $(date)"
