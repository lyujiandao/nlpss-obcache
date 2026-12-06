#!/bin/bash
#SBATCH --job-name=obcache-baseline
#SBATCH --partition=interactive_gpu
#SBATCH --gres=gpu:3g.40gb:1   # Dec 2026: interactive_gpu nodes only offer 3g.40gb (guide says 2g.20gb)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8000M      # partition MaxMemPerCPU=2000M; weights load straight to GPU
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repository root (logs/ must exist), e.g.
#   OUT=results/qwen3_4b_baseline_smoke TASKS=3 MAX_NEW=8192 sbatch scripts/slurm_math500_baseline.sbatch
# Re-submitting with RESUME=1 and the same OUT continues an interrupted run.
# NOTE: defaults below are NOT the team settings (e.g. DECODING defaults to greedy so
# older commands keep their meaning). Always pass the settings in
# reports/A_baseline_接口说明.md explicitly.
set -euo pipefail

MODEL_ID=${MODEL_ID:-Qwen/Qwen3-4B}
OUT=${OUT:?set OUT to a new results directory}
TASKS=${TASKS:-3}
OFFSET=${OFFSET:-0}
MAX_NEW=${MAX_NEW:-8192}
DECODE_MAX=${DECODE_MAX:-1024}
DECODE_MIN=${DECODE_MIN:-768}
THINKING=${THINKING:-on}
METHODS=${METHODS:-"full obcache"}
RESUME=${RESUME:-0}
ROWS=${ROWS:-}                 # e.g. "1,9,11"; overrides TASKS/OFFSET
DECODING=${DECODING:-greedy}  # greedy | sample (Qwen3-recommended T=0.6, top_p=0.95, top_k=20, min_p=0)
SEED=${SEED:-42}
RUNNER_ARGS=${RUNNER_ARGS:-}      # extra runner flags, e.g. "--ridge 0.1 --update-states 4"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate obcache
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

hostname; echo "job $SLURM_JOB_ID"; nvidia-smi -L
python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch cannot access CUDA"
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")
PY
python scripts/check_math500_grading.py
python scripts/check_beacon_obcache.py

MODEL=$(python -c "from huggingface_hub import snapshot_download;print(snapshot_download('$MODEL_ID',local_files_only=True))")
echo "model snapshot: $MODEL"
EXTRA=""
[ "$RESUME" = "1" ] && EXTRA="--resume"
[ -n "$ROWS" ] && EXTRA="$EXTRA --rows $ROWS"
python scripts/run_beacon_math500.py --model "$MODEL" --tasks "$TASKS" --offset "$OFFSET" \
  --max-new-tokens "$MAX_NEW" --decode-max "$DECODE_MAX" --decode-min "$DECODE_MIN" \
  --thinking "$THINKING" --decoding "$DECODING" --seed "$SEED" --methods $METHODS --output "$OUT" $EXTRA $RUNNER_ARGS
