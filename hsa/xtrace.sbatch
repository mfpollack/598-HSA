#!/bin/bash
#SBATCH --job-name=olmo-xtrace
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:08:00
#SBATCH --output=results/slurm-xtrace-%j.out

# Xtrace (gwatch) lives in its own python 3.12 env, separate from the project venv.
# gwatch-patched is a copy of the installed package with the hardcoded /var/gwatch
# (needs root) replaced by /tmp/gwatch, same length, in its .so files.
module load miniforge3-python
source activate /work/nvme/bikd/$USER/598/xtrace-env 2>/dev/null || conda activate /work/nvme/bikd/$USER/598/xtrace-env
export PYTHONPATH=/work/nvme/bikd/$USER/598/gwatch-patched
# same as what `gwatch profile -- cmd` does: preload the launch hijack so it sees every kernel launch
GW=$PYTHONPATH/gwatch
export GW_OUTPUT_PATH=~/classes/598/598-HSA/hsa/results
export PYTHONUNBUFFERED=1
cd ~/classes/598/598-HSA/hsa
echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
LD_PRELOAD=$GW/libgwatch_capsule_hijack.so:$GW/libgwatch_dark_cuda.so python xtrace_run.py
ls -la /tmp/gwatch 2>&1 | head
echo "done $(date)"
