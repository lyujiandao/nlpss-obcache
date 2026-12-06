cd ~/nlpss-obcache; source ~/miniconda3/etc/profile.d/conda.sh; conda activate obcache
export PYTHONPATH=$HOME/nlpss-obcache CUDA_VISIBLE_DEVICES=
python - <<'PY'
import torch,argparse
from scripts.run_beacon_math500 import next_token
args=argparse.Namespace(decoding="sample",temperature=0.6,top_p=0.95,top_k=20,min_p=0.0)
torch.manual_seed(0); logits=torch.randn(1,1000)*0.3   # flat: 0.95 nucleus >> 20, so top-k binds
p=(logits/0.6).softmax(-1)[0]; order=p.argsort(descending=True)
print("nucleus size without top-k:",int((p[order].cumsum(0)<0.95).sum())+1)
gen=torch.Generator().manual_seed(1)
n=20000; counts=torch.zeros(1000)
for _ in range(n): counts[int(next_token(logits,args,gen))]+=1
top20=torch.topk(logits,20).indices[0]
assert set(counts.nonzero().flatten().tolist())<=set(top20.tolist())
# Expected: top-20 renormalised, then 0.95 nucleus within those 20.
q=(logits[0,top20]/0.6).softmax(-1); qs,qi=q.sort(descending=True); keep=(qs.cumsum(0)-qs)<=0.95
expected=torch.zeros(1000); expected[top20[qi[keep]]]=qs[keep]/qs[keep].sum()
tv=0.5*(counts/n-expected).abs().sum()
print(f"distinct draws {int((counts>0).sum())} (<=20), total-variation vs expected {tv:.4f}")
assert tv<0.03; print("FILTER_TEST_PASSED")
PY
