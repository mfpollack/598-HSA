#!/bin/bash
#SBATCH --job-name=spec_j8
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:12:00
#SBATCH --output=results/slurm-spec_j8-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j8.sbatch  (order and minutes in README.md)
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
OUT=results/spec_nsys_$SLURM_JOB_ID
RAW=$RUNS/spec_nsys/$SLURM_JOB_ID
mkdir -p $OUT $RAW

# like the J6 nsys step, but kernels inside CUDA graph replays are traced one by one
echo "=== nsys: spec loop at each draft level, gamma 2, 64 tokens, graph nodes traced $(date)"
nsys --version
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    --output=$RAW/spec --force-overwrite=true \
    python spec_prof.py --tool nsys
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum \
    --format csv --timeunit usec --force-overwrite true --output $OUT/nsys $RAW/spec.nsys-rep
nsys stats --report cuda_gpu_trace,nvtx_gpu_proj_trace \
    --format csv --timeunit nsec --force-overwrite true --output $RAW/nsys $RAW/spec.nsys-rep
python -m profiling.nsys_gaps $RAW/nsys_cuda_gpu_trace.csv $RAW/nsys_nvtx_gpu_proj_trace.csv --out $OUT
python spec_prof.py --nsys-summary $RAW/nsys_nvtx_gpu_proj_trace.csv --kernels $RAW/nsys_cuda_gpu_trace.csv --out $OUT
echo "done $(date)"
