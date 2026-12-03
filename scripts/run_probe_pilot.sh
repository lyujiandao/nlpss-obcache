#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PROBE_PYTHON:-/home/ZijiLyu/miniconda3/envs/obcache/bin/python}"
MODEL_PATH="${PROBE_MODEL:-/home/ZijiLyu/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca}"
export PYTHONPATH=".:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
RESULT_DIR="results/probe_guided_qwen06b_pilot"
if [[ -e "$RESULT_DIR/records.jsonl" ]]; then
    echo "Existing results found. Preserve them and choose a new --output directory for another run."
    exit 1
fi
mkdir -p "$RESULT_DIR"
"$PYTHON_BIN" scripts/check_probe_compensation.py > "$RESULT_DIR/numerical_run.log" 2>&1
"$PYTHON_BIN" scripts/run_probe_pilot.py --model "$MODEL_PATH" --tasks 8 --prompt-version v1 > "$RESULT_DIR/run.log" 2>&1
