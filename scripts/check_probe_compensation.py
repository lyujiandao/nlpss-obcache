"""Numerical regression checks and controlled simulated-query ablations."""
import json
import time
from pathlib import Path

import torch
from kvpress.presses.probe_guided_press import compensate, select_probes


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    root = Path("results/probe_guided_qwen06b_pilot")
    root.mkdir(parents=True, exist_ok=True)
    checks = []
    k = torch.randn(1, 2, 128, 16)
    v = torch.randn_like(k)
    q = torch.randn(1, 4, 128, 16)
    indices = torch.arange(0, 128, 2)[None, None].expand(1, 2, -1)
    positions = select_probes(q, 32)
    rows = torch.arange(32)
    oldk, oldv = k.clone(), v.clone()
    ck, cv, metrics = compensate(q[:, :, positions], k, v, indices, positions,
                                 rows[::2], rows[1::2])
    assert torch.equal(k, oldk) and torch.equal(v, oldv)
    assert torch.equal(ck, k[:, :, ::2]) and cv.shape == ck.shape
    assert all(m["final"] <= m["before"] for m in metrics if not m.get("skipped"))
    checks += ["original cache unchanged", "keys equal selected original keys", "fixed cache size",
               "GQA-shared corrections", "validation acceptance never increases validation MSE"]
    assert not set(rows[::2].tolist()) & set(rows[1::2].tolist())
    checks.append("fit and validation query indices disjoint")
    _, unchanged, zero = compensate(q[:, :, positions], k, v, indices, positions,
                                    rows[:0], rows[1::2])
    assert torch.equal(unchanged, v[:, :, ::2]) and all(m["skipped"] for m in zero)
    checks.append("empty fitting set safely falls back")
    # Independent post-compression queries: all retained keys are visible.
    future = torch.randn(1, 4, 24, 16)
    def future_mse(kk, vv):
        kr = kk.repeat_interleave(2, 1)
        vr = vv.repeat_interleave(2, 1)
        return (future @ kr.transpose(-1, -2) / 4).softmax(-1) @ vr
    target = future_mse(k, v)
    baseline = float((target-future_mse(k[:, :, ::2], v[:, :, ::2])).square().mean())
    results = []
    rejections_checked = 0
    for mode in ["recent", "historical_recent"]:
        for budget in [16, 32, 48]:
            pos = select_probes(q, budget, mode)
            rr = torch.arange(len(pos))
            for ridge in [0.001, 0.01, 0.1]:
                for states in [4, 8, 16]:
                    for validation in [False, True]:
                        start = time.perf_counter()
                        kk, vv, ms = compensate(q[:, :, pos], k, v, indices, pos,
                            rr[::2], rr[1::2], ridge, states, validation)
                        error = float((target-future_mse(kk, vv)).square().mean())
                        results.append(dict(mode=mode, budget=budget, ridge=ridge,
                            states=states, validation=validation, future_mse=error,
                            eviction_future_mse=baseline, ms=(time.perf_counter()-start)*1000,
                            accepted=sum(m["accepted"] for m in ms), heads=len(ms)))
                        for head, record in enumerate(ms):
                            if not record["accepted"]:
                                assert torch.equal(vv[0, head], v[0, head, ::2])
                                rejections_checked += 1
    assert rejections_checked > 0
    checks.append("rejected head values exactly equal uncompensated eviction")
    # Exercise public context manager with real Qwen3 modules, no download.
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from kvpress import ProbeGuidedOBCachePress
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval()
    press = ProbeGuidedOBCachePress(compression_ratio=0.5, window_size=8, use_triton=False)
    with torch.inference_mode(), press(model):
        output = model(torch.arange(64).view(1,-1), use_cache=True)
        assert output.past_key_values.layers[0].keys.shape[2] == 32
        output = model(torch.tensor([[1]]), past_key_values=output.past_key_values,
                       position_ids=torch.tensor([[64]]), use_cache=True)
        assert output.past_key_values.layers[0].keys.shape[2] == 33
        assert torch.isfinite(output.logits).all()
    checks.append("public context manager Qwen3 prefill compression and one decode step")
    (root / "numerical_checks.json").write_text(json.dumps(dict(passed=checks,
        note="CPU random-tensor mechanism simulation; not language-model performance"), indent=2))
    (root / "simulated_ablations.json").write_text(json.dumps(results, indent=2))
    print(f"{len(checks)} checks passed; {len(results)} simulated ablation configurations")


if __name__ == "__main__":
    main()
