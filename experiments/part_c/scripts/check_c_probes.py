"""C-owned CPU checks for probe construction, split isolation, and acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from kvpress.presses.beacon_obcache_press import (
    BeaconQueryBank, BeaconOBCachePress, fit_values,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.manual_seed(671)
    torch.set_num_threads(2)
    checks = []
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=8)
    config._attn_implementation = 'eager'
    model = Qwen3ForCausalLM(config).eval()
    stream = torch.randn(1, 4, 200, 8)
    bank = BeaconQueryBank(16, 16)
    recent = BeaconQueryBank(16, 32)
    for pool in [bank, recent]:
        pool.update(stream[:, :, :48], torch.arange(48)[None])
    with torch.inference_mode():
        for pos in range(48, 200):
            for pool in [bank, recent]:
                pool.update(stream[:, :, pos:pos+1], torch.tensor([[pos]]))
                assert pool.buffer.shape[2] <= pool.beacon_count + pool.recent_count
                assert (pool.positions <= pos).all()
                assert (pool.recent_positions <= pos).all()
                assert pool.recent.shape[2] == pool.recent_count
                expected = stream[:, :, pos+1-pool.recent_count:pos+1]
                assert torch.equal(pool.recent, expected)
            q, aligned, sources = bank.observation(pos, model.model.rotary_emb)
            assert q.shape[2] == recent.recent.shape[2] == 32
            assert (aligned[:, :, :16] == pos).all()
            assert torch.equal(aligned[:, :, 16:], bank.recent_positions)
            assert torch.equal(sources[:, :, :16], bank.positions[:, :, :16])
            assert (sources <= pos).all()
            for h in range(4):
                fitting = set(sources[0, h][sources[0, h] % 2 == 0].tolist())
                validation = set(sources[0, h][sources[0, h] % 2 == 1].tolist())
                assert fitting.isdisjoint(validation)
    checks += ['online pools bounded; no future source positions',
               'recent windows exactly match the stream',
               '32 probes for both sources; history/current and recent/original RoPE positions',
               'source-token parity remains disjoint despite repeated sources']

    # Same frozen state: compare gate-on and gate-off candidates without generation drift.
    accepted = rejected = 0
    keep = torch.cat([torch.arange(8), torch.arange(8, 64, 2)])[None, None].expand(1, 2, -1)
    kp = torch.arange(64)[None, None].expand(1, 2, -1)
    src = torch.arange(16).repeat(2)[None, None].expand(1, 4, -1)
    qp = torch.full_like(src, 63)
    for seed in range(16):
        torch.manual_seed(seed)
        k, v = torch.randn(1, 2, 64, 8), torch.randn(1, 2, 64, 8)
        k0, v0 = k.clone(), v.clone()
        q = torch.randn(1, 4, 32, 8)
        common = (q, qp, src, k, v, kp, keep, 8, 0.01, 8)
        ck, cv, bv, cp, decisions = fit_values(*common, True)
        _, always, bv2, _, gate_off = fit_values(*common, False)
        assert torch.equal(k, k0) and torch.equal(v, v0)
        gather = keep[..., None].expand(-1, -1, -1, 8)
        assert torch.equal(ck, k.gather(2, gather))
        assert torch.equal(cp, kp.gather(2, keep))
        assert torch.equal(bv, v.gather(2, gather)) and torch.equal(bv, bv2)
        assert torch.equal(cv[:, :, :8], bv[:, :, :8])
        assert torch.isfinite(cv).all()
        for h, d in enumerate(decisions):
            assert not d['skipped'] and gate_off[h]['accepted']
            assert d['accepted'] == (d['candidate'] < d['before'])
            if d['accepted']:
                accepted += 1
                assert torch.equal(cv[0, h], always[0, h])
                assert d['final'] < d['before']
            else:
                rejected += 1
                assert torch.equal(cv[0, h], bv[0, h])
                assert d['final'] == d['before']
            assert int((cv[0, h] != bv[0, h]).any(-1).sum()) <= 8
        modified = q.clone()
        modified[src % 2 == 1] = torch.randn_like(modified[src % 2 == 1]) * 4
        _, other, _, _, _ = fit_values(modified, qp, src, k, v, kp, keep, 8, 0.01, 8, False)
        assert torch.equal(always, other), 'held-out queries changed the fitted candidate'
    # Deterministic boundary: zero values give zero error for both caches.
    # A strict validation gate must reject a tie; gate-off must accept it.
    zero_common = (q, qp, src, k, torch.zeros_like(v), kp, keep, 8, 0.01, 8)
    _, tied, tied_baseline, _, tied_decisions = fit_values(*zero_common, True)
    _, _, _, _, tied_off = fit_values(*zero_common, False)
    assert torch.equal(tied, tied_baseline)
    assert all(not d['skipped'] and not d['accepted'] and
               d['before'] == d['candidate'] == d['final'] == 0 for d in tied_decisions)
    assert all(d['accepted'] for d in tied_off)
    rejected += len(tied_decisions)
    # Inject a finite but deliberately bad solve result to test the gate itself.
    # The ordinary solver and fit isolation are covered above.
    def bad_finite(a, b):
        return torch.full_like(b, 1000.0)
    with patch('torch.linalg.solve', side_effect=bad_finite):
        _, bad_on, bad_baseline, _, bad_decisions = fit_values(*common, True)
        _, bad_off, _, _, bad_off_decisions = fit_values(*common, False)
    assert torch.equal(bad_on, bad_baseline)
    assert torch.isfinite(bad_off).all() and not torch.equal(bad_off, bad_baseline)
    assert all(not d['accepted'] and d['candidate'] > d['before'] and
               d['final'] == d['before'] for d in bad_decisions)
    assert all(d['accepted'] for d in bad_off_decisions)
    rejected += len(bad_decisions)
    checks += ['deterministic equal-error candidate is rejected by strict gate',
               'finite worsening candidate is rejected with exact fallback; gate-off accepts']
    assert accepted and rejected, 'both runtime paths must be exercised'
    checks += ['fixed-state K, positions, prompt V and cache size preserved',
               'both strict acceptance and exact baseline fallback exercised',
               'at most eight retained generated V entries change per KV head',
               'perturbing validation queries cannot change the fit']

    # Non-finite candidates are rejected even when the validation gate is disabled.
    original_solve = torch.linalg.solve
    def nonfinite(a, b):
        return torch.full_like(original_solve(a, b), float('inf'))
    for gate in [False, True]:
        with patch('torch.linalg.solve', side_effect=nonfinite):
            _, cv, bv, _, decisions = fit_values(*common, gate)
        assert torch.equal(cv, bv)
        assert all(not d['accepted'] for d in decisions)
    for source in [torch.zeros_like(src), torch.ones_like(src)]:
        _, cv, bv, _, decisions = fit_values(q, qp, source, k, v, kp, keep, 8, 0.01, 8, True)
        assert torch.equal(cv, bv) and all(d['skipped'] for d in decisions)
    checks += ['non-finite candidates fall back with either validation setting',
               'empty fitting or validation group skips without changing values']

    root = Path(__file__).resolve().parents[3]
    result = dict(status='passed', checks=checks, accepted_heads=accepted,
                  rejected_heads=rejected, device='cpu', torch=torch.__version__,
                  scope='synthetic functional checks; not Qwen3-4B experimental results',
                  source_sha256=hashlib.sha256((root/'kvpress/presses/beacon_obcache_press.py').read_bytes()).hexdigest())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
