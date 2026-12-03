"""Beacon-style query construction + OBCache selection + value-only matching.

Algorithm provenance: aiha-lab/BeaconKV, beaconkv/compression.py (Continual FPS,
per-head pre-RoPE queries, current-position beacon alignment). Independently
implemented; BeaconKV's attention-max eviction rule is deliberately NOT used.
"""
import hashlib
import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import rotate_half

from kvpress.presses.obcache_press import OBCacheSnapKVPress
from kvpress.utils import get_prerope_query_states


def per_head_fps(queries, positions, count):
    """Cosine FPS, initialized by lowest mean similarity, independently per head."""
    if queries.shape[2] <= count:
        return queries.clone(), positions.clone()
    normalized = F.normalize(queries.float(), dim=-1)
    first = (normalized * normalized.mean(2, keepdim=True)).sum(-1).argmin(-1)
    chosen = []
    similarity = torch.full(queries.shape[:3], -torch.inf, device=queries.device)
    used = torch.zeros_like(similarity, dtype=torch.bool)
    index = first
    for _ in range(count):
        chosen.append(index)
        point = normalized.gather(2, index[..., None, None].expand(-1,-1,1,queries.shape[-1]))
        similarity = torch.maximum(similarity, (normalized * point).sum(-1))
        used.scatter_(2, index[..., None], True)
        index = similarity.masked_fill(used, torch.inf).argmin(-1)
    indices = torch.stack(chosen, -1).sort(-1).values
    return (queries.gather(2, indices[..., None].expand(-1,-1,-1,queries.shape[-1])).clone(),
            positions.gather(2, indices).clone())


class BeaconQueryBank:
    """Bounded online pre-RoPE buffer, plus a separate recent-query window."""
    def __init__(self, beacon_count=16, recent_count=16):
        self.beacon_count, self.recent_count = beacon_count, recent_count
        self.buffer = self.positions = self.recent = self.recent_positions = None
        self.fps_updates = 0

    def update(self, queries, absolute_positions):
        positions = absolute_positions[:,None,:].expand(queries.shape[:3])
        if self.buffer is None:
            self.buffer, self.positions = per_head_fps(queries, positions, self.beacon_count)
            self.recent = queries[:,:,-self.recent_count:].clone()
            self.recent_positions = positions[:,:,-self.recent_count:].clone()
            return
        # Streaming chunks are handled token by token, making updates chunk-invariant.
        for t in range(queries.shape[2]):
            if self.buffer.shape[2] >= self.beacon_count + self.recent_count:
                self.buffer,self.positions = per_head_fps(self.buffer,self.positions,self.beacon_count)
                self.fps_updates += 1
            self.buffer = torch.cat([self.buffer, queries[:,:,t:t+1]],2)
            self.positions = torch.cat([self.positions,positions[:,:,t:t+1]],2)
            self.recent = torch.cat([self.recent,queries[:,:,t:t+1]],2)[:,:,-self.recent_count:]
            self.recent_positions = torch.cat([self.recent_positions,positions[:,:,t:t+1]],2)[:,:,-self.recent_count:]

    def observation(self, current_position, rotary):
        # Keep the established beacon prefix; recent arrivals become beacons only
        # on the next fill-and-compress update, matching Continual FPS timing.
        beacons = self.buffer[:,:,:self.beacon_count]
        source_positions = self.positions[:,:,:self.beacon_count]
        pre = torch.cat([beacons,self.recent],2)
        sources = torch.cat([source_positions,self.recent_positions],2)
        aligned = torch.cat([torch.full_like(source_positions,current_position),self.recent_positions],2)
        return rotate_queries(pre,aligned,rotary), aligned, sources

    def bytes(self):
        return sum(t.numel()*t.element_size() for t in
                   [self.buffer,self.positions,self.recent,self.recent_positions] if t is not None)


def rotate_queries(queries, positions, rotary):
    b,h,n,d = queries.shape
    # RoPE is evaluated at each head's independently selected absolute positions.
    cos,sin = rotary(queries.reshape(b*h,n,d),positions.reshape(b*h,n))
    cos,sin = cos.reshape(b,h,n,d),sin.reshape(b,h,n,d)
    return queries*cos + rotate_half(queries)*sin


def attention_weights(q,k,key_positions,query_positions):
    groups = q.shape[1]//k.shape[1]
    keys = k.repeat_interleave(groups,1)
    positions = key_positions.repeat_interleave(groups,1)
    logits = q.float() @ keys.float().transpose(-1,-2) / math.sqrt(q.shape[-1])
    mask = positions.unsqueeze(-2) > query_positions.unsqueeze(-1)
    logits = logits.masked_fill(mask,-torch.inf)
    weights = torch.nan_to_num(logits.softmax(-1))
    return weights,logits


def output_error(q,k,v,positions,query_positions,reference):
    weights,_ = attention_weights(q,k,positions,query_positions)
    result = weights @ v.repeat_interleave(q.shape[1]//v.shape[1],1).float()
    return float((result-reference).square().mean())


def fit_values(q,query_positions,sources,keys,values,key_positions,indices,
               prefix_length,ridge,update_states,validate):
    """Fit shared GQA values; source-token parity prevents fit/validation leakage."""
    d = keys.shape[-1]
    gather = indices[...,None].expand(-1,-1,-1,d)
    compact_k = keys.gather(2,gather).contiguous()
    baseline_v = values.gather(2,gather).contiguous()
    compact_v = baseline_v.clone()
    compact_positions = key_positions.gather(2,indices)
    full_a,_ = attention_weights(q,keys,key_positions,query_positions)
    compact_a,_ = attention_weights(q,compact_k,compact_positions,query_positions)
    group_count = q.shape[1]//keys.shape[1]
    target = full_a @ values.repeat_interleave(group_count,1).float()
    before_output = compact_a @ baseline_v.repeat_interleave(group_count,1).float()
    records = []
    for batch in range(keys.shape[0]):
        for head in range(keys.shape[1]):
            h = slice(head*group_count,(head+1)*group_count)
            a = compact_a[batch,h].reshape(-1,indices.shape[-1])
            residual = (target-before_output)[batch,h].reshape(-1,d)
            role = (sources[batch,h].reshape(-1)%2).bool()
            fit,validation = ~role,role
            allowed = compact_positions[batch,head] >= prefix_length
            count = min(update_states,int(allowed.sum()))
            if not fit.any() or not validation.any() or count == 0:
                records.append(dict(accepted=False,skipped=True))
                continue
            importance = a[fit].square().sum(0).masked_fill(~allowed,-torch.inf)
            subset = importance.topk(count).indices
            design = a[fit][:,subset]
            delta = torch.linalg.solve(design.T@design+ridge*torch.eye(count,device=q.device),
                                       design.T@residual[fit])
            candidate = baseline_v[batch,head].clone()
            candidate[subset] = (candidate[subset].float()+delta).to(candidate.dtype)
            reference = target[batch,h].reshape(-1,d)[validation]
            before = (reference-before_output[batch,h].reshape(-1,d)[validation]).square().mean()
            after = (reference-a[validation]@candidate.float()).square().mean()
            accepted = bool(torch.isfinite(candidate).all() and torch.isfinite(after)) and (not validate or bool(after<before))
            if accepted:
                compact_v[batch,head] = candidate
            records.append(dict(accepted=accepted,skipped=False,before=float(before),
                candidate=float(after),final=float(after if accepted else before),
                fit_rows=int(fit.sum()),validation_rows=int(validation.sum())))
    return compact_k,compact_v,baseline_v,compact_positions,records


@dataclass
class BeaconOBCachePress:
    """Single-sequence Qwen3 decode controller; fresh instance per generation.

    Preserves the full prompt. OBCache-K chooses generated KV entries; beacon
    queries only affect value compensation. Absolute key positions survive eviction.
    """
    method: str = "beacon_validated"
    decode_max: int = 128
    decode_min: int = 96
    protected_recent: int = 16
    beacon_count: int = 16
    recent_count: int = 16
    ridge: float = 0.01
    update_states: int = 8
    future_diagnostics: bool = True
    events: list = field(default_factory=list,init=False)
    future_errors: list = field(default_factory=list,init=False)

    def __post_init__(self):
        if self.method not in {"full","obcache","recent","beacon_always","beacon_validated"}:
            raise ValueError("Unknown method")
        if not 0 < self.protected_recent < self.decode_min < self.decode_max:
            raise ValueError("Require protected_recent < decode_min < decode_max")
        if self.recent_count < self.protected_recent or self.beacon_count < 2 or self.ridge <= 0 or self.update_states < 1:
            raise ValueError("Invalid query or compensation configuration")
        self.banks,self.key_positions,self.shadows = {},{},{}
        self.prefix_length = None
        self.position = None
        self.scorer = OBCacheSnapKVPress(pruning_score="obcache-k",use_triton=False,
            gqa_aggregation="pre_redc",window_size=self.protected_recent)

    def _future(self,layer,q,query_positions):
        shadow = self.shadows.pop(layer,None)
        if shadow is None:
            return
        k,v,p,ck,bv,cv,cp,event = shadow
        a,_ = attention_weights(q,k,p,query_positions)
        reference = a @ v.repeat_interleave(q.shape[1]//v.shape[1],1).float()
        before = output_error(q,ck,bv,cp,query_positions,reference)
        after = output_error(q,ck,cv,cp,query_positions,reference)
        self.future_errors.append(dict(layer=layer,event=event,before=before,after=after,
            reference_energy=float(reference.square().mean()),query_position=self.position))

    def _hook(self,module,inputs,kwargs,output):
        if self.method == "full":
            return output
        hidden = kwargs["hidden_states"]
        cache = kwargs.get("past_key_values")
        if cache is None:
            raise ValueError("DynamicCache required")
        layer = module.layer_idx
        entry = cache.layers[layer]
        keys,values = entry.keys,entry.values
        if keys.shape[0] != 1:
            raise ValueError("Initial implementation supports batch size 1")
        pre = get_prerope_query_states(module,hidden).detach()
        if layer not in self.banks:
            if hidden.shape[1] != keys.shape[2]:
                raise ValueError("Start controller with a fresh, complete prefill")
            self.prefix_length = hidden.shape[1]
            pos = torch.arange(hidden.shape[1],device=keys.device)[None,:]
            self.key_positions[layer] = pos[:,None,:].expand(keys.shape[:3]).clone()
            self.banks[layer] = BeaconQueryBank(self.beacon_count,
                self.beacon_count+self.recent_count if self.method=="recent" else self.recent_count)
        else:
            if hidden.shape[1] != 1 or self.position is None:
                raise ValueError("Decode one token at a time with explicit absolute position")
            pos = torch.tensor([[self.position]],device=keys.device)
            self.key_positions[layer] = torch.cat([self.key_positions[layer],
                pos[:,None,:].expand(keys.shape[0],keys.shape[1],1)],2)
            qpos = pos[:,None,:].expand(pre.shape[:3])
            self._future(layer,rotate_queries(pre,qpos,self.rotary),qpos)
        bank = self.banks[layer]
        bank.update(pre,pos)
        if keys.shape[2]-self.prefix_length < self.decode_max:
            return output
        current = int(pos[0,-1])
        key_pos = self.key_positions[layer]
        recent_q = rotate_queries(bank.recent[:,:,-self.protected_recent:],
            bank.recent_positions[:,:,-self.protected_recent:],self.rotary)
        a,logits = attention_weights(recent_q,keys,key_pos,
            bank.recent_positions[:,:,-self.protected_recent:])
        scores = self.scorer.score_from_attention(a.to(keys.dtype),logits.to(keys.dtype),values,
            keys.shape[1],pre.shape[1]//keys.shape[1],self.protected_recent,True)
        p = self.prefix_length
        middle_count = self.decode_min-self.protected_recent
        middle = scores[:,:,p:-self.protected_recent].topk(middle_count,dim=-1).indices+p
        prefix = torch.arange(p,device=keys.device)[None,None,:].expand(keys.shape[0],keys.shape[1],-1)
        recent = torch.arange(keys.shape[2]-self.protected_recent,keys.shape[2],device=keys.device)[None,None,:].expand(keys.shape[0],keys.shape[1],-1)
        indices = torch.cat([prefix,middle.sort(-1).values,recent],-1)
        digest = hashlib.sha256(indices.cpu().numpy().tobytes()).hexdigest()
        if self.method == "obcache":
            gather = indices[...,None].expand(-1,-1,-1,keys.shape[-1])
            ck,cv = keys.gather(2,gather).contiguous(),values.gather(2,gather).contiguous()
            cp = key_pos.gather(2,indices)
            diagnostics=[]
        else:
            if self.method == "recent":
                qpos = bank.recent_positions
                sources = qpos
                q = rotate_queries(bank.recent,qpos,self.rotary)
            else:
                q,qpos,sources = bank.observation(current,self.rotary)
            ck,cv,bv,cp,diagnostics = fit_values(q,qpos,sources,keys,values,key_pos,indices,
                p,self.ridge,self.update_states,self.method!="beacon_always")
            if self.future_diagnostics:
                self.shadows[layer] = (keys.clone(),values.clone(),key_pos.clone(),
                    ck.clone(),bv.clone(),cv.clone(),cp.clone(),len(self.events))
        self.events.append(dict(layer=layer,absolute_position=current,before_tokens=keys.shape[2],
            after_tokens=ck.shape[2],prefix_tokens=p,index_sha256=digest,
            query_pool_bytes=bank.bytes(),fps_updates=bank.fps_updates,diagnostics=diagnostics))
        entry.keys,entry.values = ck,cv
        self.key_positions[layer] = cp
        return output

    @contextmanager
    def __call__(self,model):
        if self.banks or self.events:
            raise ValueError("Use a fresh controller for every generation")
        self.rotary = model.model.rotary_emb
        handles=[]
        try:
            if self.method != "full":
                for layer in model.model.layers:
                    handles.append(layer.self_attn.register_forward_hook(self._hook,with_kwargs=True))
            yield self
        finally:
            for handle in handles:
                handle.remove()
            self.shadows.clear()
