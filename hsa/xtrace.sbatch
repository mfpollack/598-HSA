#!/bin/bash
#SBATCH --job-name=olmo-xtrace
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:06:00
#SBATCH --output=results/slurm-xtrace-%j.out

# Xtrace (gwatch) lives in its own python 3.12 env, separate from the project venv
module load miniforge3-python
source activate /work/nvme/bikd/$USER/598/xtrace-env 2>/dev/null || conda activate /work/nvme/bikd/$USER/598/xtrace-env
export PYTHONUNBUFFERED=1
cd ~/classes/598/598-HSA/hsa
echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
python xtrace_try.py
echo "done $(date)"
