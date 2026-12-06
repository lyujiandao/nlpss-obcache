"""Checks for online FPS, repeated decode eviction, unchanged prefix and GQA fitting."""
import json
import sys
from pathlib import Path
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from kvpress import BeaconOBCachePress
from kvpress.presses.beacon_obcache_press import BeaconQueryBank,per_head_fps,fit_values


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    checks=[]
    q=torch.randn(1,4,40,8)
    positions=torch.arange(40)[None,None,:].expand(1,4,-1)
    sampled,chosen=per_head_fps(q,positions,8)
    # Independent full similarity-matrix FPS reference, matching the official rule.
    norm=torch.nn.functional.normalize(q.float(),dim=-1)
    sim=norm@norm.transpose(-1,-2)
    index=sim.mean(-1).argmin(-1)
    maximum=torch.full(q.shape[:3],-torch.inf)
    used=torch.zeros_like(maximum,dtype=torch.bool)
    selected=[]
    for _ in range(8):
        selected.append(index)
        maximum=torch.maximum(maximum,sim.gather(2,index[...,None,None].expand(-1,-1,1,40)).squeeze(2))
        used.scatter_(2,index[...,None],True)
        index=maximum.masked_fill(used,torch.inf).argmin(-1)
    assert torch.equal(chosen,torch.stack(selected,-1).sort(-1).values)
    checks.append("per-head FPS matches independent full-matrix reference")
    bank=BeaconQueryBank(8,8)
    bank.update(q[:,:,:16],torch.arange(16)[None,:])
    for i in range(16,40):
        bank.update(q[:,:,i:i+1],torch.tensor([[i]]))
        assert bank.buffer.shape[2]<=16 and bank.recent.shape[2]<=8
    assert bank.fps_updates>0
    checks.append("continual query pool stays bounded and refreshes")
    config=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8)
    config._attn_implementation="eager"
    model=Qwen3ForCausalLM(config).eval()
    with torch.inference_mode():
        observation,aligned,sources=bank.observation(39,model.model.rotary_emb)
    assert torch.equal(sources[:,:,:8],bank.positions[:,:,:8])
    assert bool((aligned[:,:,:8]==39).all())
    assert torch.equal(aligned[:,:,8:],bank.recent_positions)
    checks.append("beacons retain continual-FPS prefix and align to current RoPE position")
    # Perturb validation queries (including duplicated source tokens), while
    # forcing acceptance: their values must not influence the fitted correction.
    keys,values=torch.randn(1,2,32,8),torch.randn(1,2,32,8)
    probes=torch.randn(1,4,8,8)
    source_ids=torch.tensor([0,1,0,1,2,3,2,3])[None,None,:].expand(1,4,-1)
    qp=torch.full_like(source_ids,31)
    kp=torch.arange(32)[None,None,:].expand(1,2,-1)
    keep=torch.cat([torch.arange(24),torch.arange(24,32,2)])[None,None,:].expand(1,2,-1)
    _,candidate,*_=fit_values(probes,qp,source_ids,keys,values,kp,keep,24,0.01,4,False)
    changed=probes.clone()
    changed[source_ids%2==1]=torch.randn_like(changed[source_ids%2==1])*5
    _,other,*_=fit_values(changed,qp,source_ids,keys,values,kp,keep,24,0.01,4,False)
    assert torch.equal(candidate,other)
    checks.append("changing held-out queries does not change fitted values, even with duplicated sources")
    ids=torch.arange(24)[None,:]
    first_indices=[]
    for method in ["obcache","recent","beacon_always","beacon_validated"]:
        press=BeaconOBCachePress(method=method,decode_max=16,decode_min=12,
            protected_recent=4,beacon_count=8,recent_count=8)
        with torch.inference_mode(),press(model):
            output=model(ids,use_cache=True)
            cache=output.past_key_values
            prefix=[(x.keys.clone(),x.values.clone()) for x in cache.layers]
            for pos in range(24,64):
                press.position=pos
                output=model(torch.tensor([[pos%64]]),past_key_values=cache,
                    position_ids=torch.tensor([[pos]]),use_cache=True)
                assert torch.isfinite(output.logits).all()
                for idx,entry in enumerate(cache.layers):
                    assert torch.equal(entry.keys[:,:,:24],prefix[idx][0])
                    assert torch.equal(entry.values[:,:,:24],prefix[idx][1])
                    assert entry.keys.shape[2]<24+16
                    assert torch.equal(press.key_positions[idx][:,:,-1],torch.full((1,2),pos))
            assert len(press.events)>=4
            first_indices.append(press.events[0]["index_sha256"])
            if method!="obcache":
                assert press.future_errors
            if method in {"recent","beacon_validated"}:
                for event in press.events:
                    assert all(d["final"]<=d["before"] for d in event["diagnostics"] if not d.get("skipped"))
        assert not press.shadows
    assert len(set(first_indices))==1
    checks.extend(["all four compressed methods share first OBCache selection",
        "full prompt keys and values remain exactly unchanged",
        "multiple evictions followed by finite Qwen3 decoding",
        "absolute key positions remain correct after repeated eviction",
        "validated updates cannot increase selection-validation MSE",
        "independent next-query diagnostics execute and shadows are released"])
    # Write only when asked, so re-running checks never touches archived results.
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        root.mkdir(parents=True,exist_ok=True)
        (root/"checks.json").write_text(json.dumps(dict(passed=checks),indent=2))
    print(f"{len(checks)} checks passed")


if __name__=="__main__":
    main()
