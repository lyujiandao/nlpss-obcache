#!/bin/bash
#SBATCH --job-name=kl-replay
#SBATCH --partition=interactive_gpu
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Teacher-forced next-token KL / NLL replay of A's sampled Full trajectories (scripts/run_kl_replay.py).
# Submit from the repository root, e.g.
#   OUT=results/q4b_kl_replay_pilot ROWS=33,67,89 SMOKE=1 sbatch scripts/slurm_kl_replay.sbatch
# RESUME=1 with the same OUT continues an interrupted run (finished rows are skipped).
set -euo pipefail

MODEL_ID=${MODEL_ID:-Qwen/Qwen3-4B}
OUT=${OUT:?set OUT to a new results directory}
ROWS=${ROWS:?set ROWS, e.g. 33,67,89}
SMOKE=${SMOKE:-0}          # 1: first run a short replay with tiny budgets (separate output dir)
RESUME=${RESUME:-0}
REPLAY_ARGS=${REPLAY_ARGS:-}   # e.g. "--window 2048 --variants obcache:512:384 beacon_validated:512:384"
FULL_RECORDS="results/q4b_diag_level5_sample_full_obcache_b512/records.jsonl
results/q4b_dev_sample_full_rest20/records.jsonl
results/q4b_sample_full_r030-059/records.jsonl
results/q4b_sample_full_r060-099/records.jsonl"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate obcache
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

hostname; echo "job $SLURM_JOB_ID"; nvidia-smi -L
python scripts/check_beacon_obcache.py
MODEL=$(python -c "from huggingface_hub import snapshot_download;print(snapshot_download('$MODEL_ID',local_files_only=True))")
echo "model snapshot: $MODEL"

if [ "$SMOKE" = "1" ]; then
  python scripts/run_kl_replay.py --model "$MODEL" --rows "${ROWS%%,*}" --full-records $FULL_RECORDS \
    --variants obcache:64:48 beacon_validated:64:48 --window 64 --output "${OUT}_smoke"
fi
EXTRA=""
[ "$RESUME" = "1" ] && EXTRA="--resume"
python scripts/run_kl_replay.py --model "$MODEL" --rows "$ROWS" --full-records $FULL_RECORDS \
  --output "$OUT" $EXTRA $REPLAY_ARGS
