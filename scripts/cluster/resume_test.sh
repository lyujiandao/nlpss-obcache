#!/bin/bash
# CPU-only logic test of --resume on the login node (tiny model, 3 new tokens).
set -u
cd ~/nlpss-obcache
source ~/miniconda3/etc/profile.d/conda.sh; conda activate obcache
export PYTHONPATH=$HOME/nlpss-obcache HF_HUB_OFFLINE=1 SLURM_CPUS_PER_TASK=2 CUDA_VISIBLE_DEVICES=
M=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
O=tmp/resume_test; rm -rf $O
R="python scripts/run_beacon_math500.py --model $M --device cpu --dtype float32 --max-new-tokens 3 --methods full obcache --output $O"
echo "== phase1: tasks=1"; $R --tasks 1 2>&1 | grep -E "^[0-9]+ (full|obcache)|Error"
echo "== phase2: rerun without --resume must refuse"; $R --tasks 2 2>&1 | grep -E "FileExistsError" | head -1
echo "== phase3: --resume with changed max-new-tokens must refuse"; python scripts/run_beacon_math500.py --model $M --device cpu --dtype float32 --max-new-tokens 4 --methods full obcache --output $O --tasks 2 --resume 2>&1 | grep -E "mismatch" | head -1
echo "== phase4: --resume tasks=2 must only run row 1"; $R --tasks 2 --resume 2>&1 | grep -E "resuming|^[0-9]+ (full|obcache)|Error"
python - <<'PY'
import json
rs=[json.loads(x) for x in open("tmp/resume_test/records.jsonl")]
keys=[(r["task"],r["method"]) for r in rs]
print("records:",keys); assert keys==[(0,"full"),(0,"obcache"),(1,"full"),(1,"obcache")], "unexpected"
print("RESUME_TEST_PASSED")
PY
