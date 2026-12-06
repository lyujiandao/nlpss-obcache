#!/bin/bash
# CPU logic checks on the login node (Qwen3-0.6B, a few tokens). No GPU.
cd ~/nlpss-obcache
source ~/miniconda3/etc/profile.d/conda.sh; conda activate obcache
export PYTHONPATH=$HOME/nlpss-obcache HF_HUB_OFFLINE=1 SLURM_CPUS_PER_TASK=2 CUDA_VISIBLE_DEVICES=
M=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
rm -rf tmp/greedy_check tmp/sample_a tmp/sample_b
R="python scripts/run_beacon_math500.py --model $M --device cpu --dtype float32 --methods full obcache"
$R --tasks 1 --max-new-tokens 3 --output tmp/greedy_check >/dev/null 2>&1
$R --rows 1,9 --max-new-tokens 12 --decoding sample --output tmp/sample_a >/dev/null 2>&1
$R --rows 1,9 --max-new-tokens 12 --decoding sample --output tmp/sample_b >/dev/null 2>&1
python - <<'PY'
import json,torch,argparse
load=lambda d:[json.loads(x) for x in open(f"tmp/{d}/records.jsonl")]
old,new=load("resume_test")[:2],load("greedy_check")
assert [r["text"] for r in old]==[r["text"] for r in new]; print("greedy output unchanged vs pre-edit run:",repr(new[0]["text"]))
a,b=load("sample_a"),load("sample_b")
assert [(r["task"],r["method"],r["seed"]) for r in a]==[(1,"full",43),(1,"obcache",43),(9,"full",51),(9,"obcache",51)]
assert [r["text"] for r in a]==[r["text"] for r in b]; print("same seed reproduces sampled text; seeds per row shared across methods")
print("sampled row1 full:",repr(a[0]["text"]))
c=json.load(open("tmp/sample_a/config.json")); print({k:c[k] for k in ["decoding","temperature","top_p","top_k","min_p","seed","row_ids","seed_scheme"]})
g=json.load(open("tmp/greedy_check/config.json")); print("greedy config sampling knobs:",{k:g[k] for k in ["decoding","temperature","top_p","top_k"]})
from scripts.run_beacon_math500 import next_token
args=argparse.Namespace(decoding="sample",temperature=0.6,top_p=0.95,top_k=20,min_p=0.0)
torch.manual_seed(0); logits=torch.randn(1,1000)*3
gen=torch.Generator().manual_seed(1)
draws={int(next_token(logits,args,gen)) for _ in range(3000)}
top20=set(torch.topk(logits,20).indices[0].tolist())
p=(logits/0.6).softmax(-1)[0]; order=p.argsort(descending=True); cum=p[order].cumsum(0)
nucleus=set(order[:int((cum<0.95).sum())+1].tolist())
assert draws<=top20 and draws<=nucleus, "sample outside top-k/top-p"
print(f"filter check: {len(draws)} distinct draws, all within top-20 and 0.95 nucleus (size {len(top20&nucleus)})")
print("SAMPLING_TESTS_PASSED")
PY
