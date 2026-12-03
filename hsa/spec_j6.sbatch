#!/bin/bash
#SBATCH --job-name=spec_j6
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:25:00
#SBATCH --output=results/slurm-spec_j6-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j6.sbatch  (order and minutes in README.md)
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
OUT=results/spec_prof_$SLURM_JOB_ID
RAW=$RUNS/spec_prof/$SLURM_JOB_ID
mkdir -p $OUT $RAW

echo "=== ncu: draft layer 8 + lm_head per level, target layer 3 + lm_head (step, verify k=2,4,8) $(date)"
ncu --version | tail -1
ncu --profile-from-start off --nvtx --clock-control none \
    --section SpeedOfLight --section LaunchStats \
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__block_size \
    --export $RAW/spec --force-overwrite \
    python spec_prof.py --tool ncu
ncu --import $RAW/spec.ncu-rep --csv --page raw --print-units base > $RAW/ncu_raw.csv
ncu --import $RAW/spec.ncu-rep --csv --page raw --print-units base --print-nvtx-rename kernel > $RAW/ncu_raw_nvtx.csv
python spec_prof.py --ncu-summary $RAW/ncu_raw.csv $RAW/ncu_raw_nvtx.csv --out $OUT

echo "=== nsys: spec loop at each draft level, gamma 2, 64 tokens $(date)"
nsys --version
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    --output=$RAW/spec --force-overwrite=true \
    python spec_prof.py --tool nsys
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum \
    --format csv --timeunit usec --force-overwrite true --output $OUT/nsys $RAW/spec.nsys-rep
nsys stats --report cuda_gpu_trace,nvtx_gpu_proj_trace \
    --format csv --timeunit nsec --force-overwrite true --output $RAW/nsys $RAW/spec.nsys-rep
python -m profiling.nsys_gaps $RAW/nsys_cuda_gpu_trace.csv $RAW/nsys_nvtx_gpu_proj_trace.csv --out $OUT
python spec_prof.py --nsys-summary $RAW/nsys_nvtx_gpu_proj_trace.csv --out $OUT
echo "done $(date)"
