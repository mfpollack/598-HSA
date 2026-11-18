#!/bin/bash
#SBATCH --job-name=olmo-spec
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:12:00
#SBATCH --output=results/slurm-spec-%j.out

# submit from 598-HSA/hsa:  sbatch spec.sbatch
source ~/classes/598/env.sh
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH=$PROJ/598-HSA
export TORCHINDUCTOR_CACHE_DIR=/work/nvme/bikd/$USER/598/inductor_cache
cd $PROJ/598-HSA/hsa
mkdir -p results

echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,driver_version,clocks.sm,temperature.gpu --format=csv
echo "=== gpu tests $(date)"
python -m pytest -q ../tests/test_speculative.py ../tests/test_fast_decode.py || { echo "tests failed, not benchmarking"; exit 1; }
echo "=== spec_bench $(date)"
python spec_bench.py --energy
echo "done $(date)"
