#!/bin/bash
#SBATCH --job-name=spec_j9
#SBATCH --account=bikd-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --tasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=00:15:00
#SBATCH --output=results/slurm-spec_j9-%j.out

# submit from 598-HSA/hsa:  sbatch spec_j9.sbatch  (order and minutes in README.md)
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
# the 7 J4 prompts that split from plain decode
IDS=conversation-00,summarization-02,qa-00,qa-01,qa-02,math-00,fiction-01
TIE="--gammas 2,4 --repeats 1 --log-margins"

echo "=== top-2 logit gaps, full draft, 7 prompts $(date)"
python spec_bench.py --prompts $P --prompt-ids $IDS --draft-level full $TIE --tag ties_full
echo "=== oracle draft (alpha 0.8), 7 prompts $(date)"
python spec_bench.py --prompts $P --prompt-ids $IDS --draft-kind oracle --draft-level full --alpha 0.8 $TIE \
    --tag ties_oracle
echo "=== full and oracle draft, Sherlock 512 $(date)"
python spec_bench.py --draft-level full $TIE --tag ties_full_text
python spec_bench.py --draft-kind oracle --draft-level full --alpha 0.8 $TIE --tag ties_oracle_text
echo "done $(date)"
