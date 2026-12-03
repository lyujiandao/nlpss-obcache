"""Historical-query attention matching; values only, shared GQA corrections."""
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import rotate_half

from kvpress.presses.obcache_press import OBCacheSnapKVPress
from kvpress.utils import get_prerope_query_states


def select_probes(queries, budget, mode="historical_recent"):
    """Deterministic cosine farthest-first history plus recent queries."""
    n = queries.shape[-2]
    budget = min(budget, n)
    if mode == "recent":
        return torch.arange(n - budget, n, device=queries.device)
    recent = max(1, budget // 2)
    end = n - recent
    features = F.normalize(queries.float().mean((0, 1))[:end], dim=-1)
    chosen = []
    if budget > recent:
        chosen = [0]
        distance = 1 - features @ features[0]
        for _ in range(budget - recent - 1):
            distance[chosen] = -1
            idx = int(distance.argmax())
            chosen.append(idx)
            distance = torch.minimum(distance, 1 - features @ features[idx])
    return torch.tensor(sorted(chosen) + list(range(end, n)), device=queries.device)


def compensate(queries, keys, values, indices, positions, fit_rows, val_rows,
               ridge=0.01, update_states=8, validate=True):
    """Fit one correction per KV head across all its query heads.

    Causal masks use original token positions, including after eviction.
    Validation is independent of fitting; no finite validation improvement means fallback.
    """
    b, hkv, _, d = keys.shape
    groups = queries.shape[1] // hkv
    kept_k = keys.gather(2, indices[..., None].expand(-1, -1, -1, d))
    kept_v = values.gather(2, indices[..., None].expand(-1, -1, -1, d)).clone()
    metrics = []
    for batch in range(b):
        for head in range(hkv):
            q = queries[batch, head * groups:(head + 1) * groups].float()
            logits = q @ keys[batch, head].float().T / math.sqrt(d)
            mask = torch.arange(keys.shape[2], device=q.device)[None, :] > positions[:, None]
            full_a = logits.masked_fill(mask, -torch.inf).softmax(-1)
            keep = indices[batch, head]
            reduced_logits = logits[..., keep]
            reduced_mask = keep[None, :] > positions[:, None]
            # Early historical queries may have no surviving causal key; exclude them.
            valid = (~reduced_mask).any(-1)
            a = reduced_logits.masked_fill(reduced_mask, -torch.inf).softmax(-1)
            a = torch.nan_to_num(a)
            original = full_a @ values[batch, head].float()
            evicted = a @ kept_v[batch, head].float()
            fit = fit_rows[valid[fit_rows]]
            val = val_rows[valid[val_rows]]
            if len(fit) == 0 or len(val) == 0:
                metrics.append(dict(accepted=False, skipped=True))
                continue
            af = a[:, fit].reshape(-1, len(keep))
            residual = (original - evicted)[:, fit].reshape(-1, d)
            subset = af.square().sum(0).topk(min(update_states, len(keep))).indices
            design = af[:, subset]
            delta = torch.linalg.solve(design.T @ design + ridge * torch.eye(len(subset), device=q.device), design.T @ residual)
            # Validate the actual storage-dtype update rather than ideal float32 values.
            candidate = kept_v[batch, head].clone()
            candidate[subset] = (candidate[subset].float() + delta).to(candidate.dtype)
            before = (original[:, val] - evicted[:, val]).square().mean()
            after = (original[:, val] - a[:, val] @ candidate.float()).square().mean()
            finite = bool(torch.isfinite(candidate).all() and torch.isfinite(after))
            accepted = finite and (not validate or bool(after < before))
            if accepted:
                kept_v[batch, head] = candidate
            metrics.append(dict(accepted=accepted, skipped=False, before=float(before),
                                candidate=float(after), final=float(after if accepted else before),
                                fit_rows=len(fit), validation_rows=len(val)))
    return kept_k.contiguous(), kept_v.contiguous(), metrics


@dataclass
class ProbeGuidedOBCachePress(OBCacheSnapKVPress):
    """Prefill integration. Decode-time repeated eviction is not implemented here."""
    probe_budget: int = 32
    probe_mode: str = "historical_recent"
    ridge: float = 0.01
    update_states: int = 8
    validate_compensation: bool = True
    diagnostics: list = field(default_factory=list, init=False)

    def __post_init__(self):
        super().__post_init__()
        if self.probe_budget < 4 or self.ridge <= 0 or self.update_states < 1:
            raise ValueError("Require >=4 probes, positive ridge and update_states")
        if self.probe_mode not in {"recent", "historical_recent"}:
            raise ValueError("Unknown probe mode")

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        if self.compression_ratio == 0:
            return keys, values
        scores = self.score(module, hidden_states, keys, values, attentions, kwargs)
        count = max(1, int(keys.shape[2] * (1 - self.compression_ratio)))
        indices = scores.topk(count, dim=-1).indices
        queries = get_prerope_query_states(module, hidden_states)
        cos, sin = kwargs["position_embeddings"]
        queries = queries * cos.unsqueeze(1) + rotate_half(queries) * sin.unsqueeze(1)
        positions = select_probes(queries, self.probe_budget, self.probe_mode)
        rows = torch.arange(len(positions), device=keys.device)
        k, v, records = compensate(queries[:, :, positions], keys, values, indices,
                                  positions, rows[::2], rows[1::2], self.ridge,
                                  self.update_states, self.validate_compensation)
        self.diagnostics.extend(dict(layer=module.layer_idx, **r) for r in records)
        return k, v

    def forward_hook(self, module, inputs, kwargs, output):
        # Transformers 5.x may omit cache_position from attention kwargs.
        # Limit this integration explicitly to a single, fresh prefill.
        cache = kwargs.get("past_key_values")
        hidden = kwargs.get("hidden_states")
        if cache is None or hidden is None or hidden.shape[1] <= self.window_size:
            return output
        entry = cache.layers[module.layer_idx]
        if entry.keys.shape[2] != hidden.shape[1]:
            return output
        adapted = dict(kwargs)
        adapted["cache_position"] = torch.arange(hidden.shape[1], device=hidden.device)
        return super().forward_hook(module, inputs, adapted, output)
