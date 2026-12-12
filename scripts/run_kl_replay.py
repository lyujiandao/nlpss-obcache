"""Teacher-forced replay of A's sampled Full trajectories under KV eviction: next-token KL / NLL.

For each MATH-500 row, the text that Full generated (A's sampled Full run, seed 42+row) is
re-tokenized and fed token by token to Full and to every compressed variant, each with its own
cache and its own BeaconOBCachePress (the same code path used for generation). All variants
therefore read exactly the same token prefix. At every decode step the full-vocabulary
next-token distribution (softmax of the raw logits, T=1, before any top-k / top-p / min-p
filtering) of each variant is compared with Full's:
  * KL(P_full || P_variant)
  * NLL of the token Full actually generated next (and the increase over Full's NLL)
  * top-1 agreement with Full
Nothing is sampled for the variants, so results are deterministic given the reference text.

Reference check: during the Full pass the original sampler is re-run with the original seed at
every step. If every re-sampled token equals the re-tokenized reference token, the replayed
sequence is exactly the sequence Full originally generated (a re-run reproduces it), i.e.
re-tokenization introduced no error.

Eviction timing: the step that feeds the decode_max-th generated token triggers the first eviction
after its attention, so steps [0, decode_max) must give KL == 0 (checked), and the evaluation window
for a variant is steps [decode_max, decode_max + window).

Timing: each forward (including the press hook: scoring, eviction, value fitting) is synchronized
and timed separately. Because every variant processes the same tokens, time differences are pure
method overhead, not differences in output length. Shadow-cache diagnostics are off (they never
change the cache) so that timing reflects the method itself.
"""
import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvpress import BeaconOBCachePress
from scripts.run_beacon_math500 import PROMPT_TEMPLATE, expected_rounds, git_commit, next_token

RESUME_KEYS = ["model", "rows", "variants", "window", "steps", "full_records", "beacon_count", "recent_count",
               "protected_recent", "ridge", "update_states", "dtype", "temperature", "top_p", "top_k", "min_p", "seed"]


def parse_variant(spec):
    method, dmax, dmin = spec.split(":")
    return dict(name=f"{method}_b{dmax}", method=method, decode_max=int(dmax), decode_min=int(dmin))


def load_full_records(paths):
    full = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["method"] != "full":
                continue
            if r["task"] in full:
                raise ValueError(f"row {r['task']} appears twice in --full-records")
            full[r["task"]] = dict(r, source=str(path))
    return full


def bootstrap_mean_ci(x, reps=10000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(reps, len(x)))].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize(out, variants):
    """Aggregate per-row means; per budget, paired differences of each method vs obcache."""
    records = [json.loads(x) for x in (out / "records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    summary = dict(rows=len(records), reference_exact=sum(r["reference"]["exact"] for r in records),
                   all_checks_passed=sum(r["checks_passed"] for r in records), variants={}, paired={})
    for v in variants:
        rows = [r["variants"][v["name"]] for r in records if r["variants"][v["name"]]["window_steps"] > 0]
        if not rows:
            continue
        s = dict(rows=len(rows), window_steps=sum(x["window_steps"] for x in rows))
        for key in ["mean_kl", "mean_delta_nll", "top1_agree"]:
            vals = [x[key] for x in rows]
            s[key] = dict(mean=float(np.mean(vals)), median=float(np.median(vals)), ci95=bootstrap_mean_ci(vals))
        s["ms_per_step"] = float(np.mean([x["ms_per_step"] for x in rows]))
        summary["variants"][v["name"]] = s
    full_ms = float(np.mean([r["full_ms_per_step"] for r in records])) if records else None
    summary["full_ms_per_step"] = full_ms
    for v in variants:
        if v["method"] == "obcache":
            continue
        base = f"obcache_b{v['decode_max']}"
        if base not in summary["variants"] or v["name"] not in summary["variants"]:
            continue
        pairs = [(r["variants"][v["name"]], r["variants"][base]) for r in records
                 if r["variants"][v["name"]]["window_steps"] > 0]
        d = {}
        for key in ["mean_kl", "mean_delta_nll"]:
            diff = [a[key] - b[key] for a, b in pairs]
            d[key] = dict(mean_diff=float(np.mean(diff)), ci95=bootstrap_mean_ci(diff),
                          rows_lower=sum(x < 0 for x in diff), rows_higher=sum(x > 0 for x in diff),
                          relative_change=float(np.mean([a[key] for a, _ in pairs]) / np.mean([b[key] for _, b in pairs]) - 1)
                          if key == "mean_kl" else None)
        d["ms_per_step_overhead_vs_obcache"] = float(np.mean([a["ms_per_step"] - b["ms_per_step"] for a, b in pairs]))
        summary["paired"][f"{v['name']} - {base}"] = d
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows", required=True, help="comma-separated MATH-500 rows")
    parser.add_argument("--full-records", nargs="+", required=True, help="records.jsonl files of A's sampled Full runs")
    parser.add_argument("--variants", nargs="+", default=["obcache:512:384", "beacon_validated:512:384",
                                                          "obcache:1024:768", "beacon_validated:1024:768"],
                        help="method:decode_max:decode_min")
    parser.add_argument("--window", type=int, default=2048, help="evaluated steps after each variant's first eviction")
    parser.add_argument("--steps", type=int, default=None, help="replay steps per row (default: max decode_max + window)")
    # Press knobs: team settings.
    parser.add_argument("--beacon-count", type=int, default=16)
    parser.add_argument("--recent-count", type=int, default=16)
    parser.add_argument("--protected-recent", type=int, default=16)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--update-states", type=int, default=8)
    # Original sampling settings, used only to re-sample Full for the reference check.
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42, help="original seed scheme: seed + row")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.decoding = "sample"
    variants = [parse_variant(s) for s in args.variants]
    if len({v["name"] for v in variants}) != len(variants):
        raise ValueError("duplicate variant")
    if args.steps is None:
        args.steps = max(v["decode_max"] for v in variants) + args.window
    root = Path(__file__).resolve().parents[1]
    out = root / args.output
    if args.summarize_only:
        print(json.dumps(summarize(out, variants), indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "steps").mkdir(exist_ok=True)
    row_ids = [int(x) for x in args.rows.split(",")]
    tasks_all = [json.loads(x) for x in (root / "data/math500/test.jsonl").read_text(encoding="utf-8").splitlines()]
    full = load_full_records(args.full_records)
    missing = [r for r in row_ids if r not in full]
    if missing:
        raise ValueError(f"no Full record for rows {missing}")
    cuda = args.device.startswith("cuda")
    config = vars(args) | dict(
        purpose="teacher-forced next-token KL/NLL of compressed caches vs Full on Full's own sampled trajectory",
        distribution="softmax of raw logits (T=1), full vocabulary, before top-k/top-p/min-p",
        window_definition="steps [decode_max, decode_max+window) of each variant; step s feeds reference token s",
        future_diagnostics=False, prompt_protected=True, git_commit=git_commit(root),
        hostname=socket.gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        gpu=torch.cuda.get_device_name(0) if cuda else None, torch=torch.__version__,
        full_record_sources={r: full[r]["source"] for r in row_ids})
    done = set()
    if (out / "records.jsonl").exists():
        if not args.resume:
            raise FileExistsError("output exists; pass --resume or choose a new directory")
        old = json.loads((out / "config.json").read_text())
        mismatch = [k for k in RESUME_KEYS if old.get(k) != config.get(k)]
        if mismatch:
            raise ValueError(f"--resume config mismatch on {mismatch}")
        done = {json.loads(x)["task"] for x in (out / "records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
        print(f"resuming: {len(done)} rows already present", flush=True)
    else:
        (out / "config.json").write_text(json.dumps(config, indent=2))
    sources = [root / "kvpress/presses/beacon_obcache_press.py", root / "scripts/run_beacon_math500.py", Path(__file__)]
    (out / "code_sha256.json").write_text(json.dumps(
        {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2))

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=getattr(torch, args.dtype),
                                                 attn_implementation="eager", device_map=args.device).eval()
    num_layers = model.config.num_hidden_layers
    rotary = model.model.rotary_emb
    # One hook per layer dispatches to whichever variant's press is running this forward.
    active = [None]

    def dispatch(module, inputs, kwargs, output):
        press = active[0]
        return output if press is None else press._hook(module, inputs, kwargs, output)

    handles = [layer.self_attn.register_forward_hook(dispatch, with_kwargs=True) for layer in model.model.layers]
    dev = args.device

    def sync():
        if cuda:
            torch.cuda.synchronize()

    try:
        with torch.inference_mode(), (out / "records.jsonl").open("a", encoding="utf-8") as stream:
            for row in row_ids:
                if row in done:
                    continue
                task, ref = tasks_all[row], full[row]
                if ref["unique_id"] != task["unique_id"]:
                    raise ValueError(f"row {row}: Full record is for another problem")
                prompt = tokenizer.apply_chat_template([dict(role="user", content=PROMPT_TEMPLATE.format(problem=task["problem"]))],
                                                       tokenize=False, add_generation_prompt=True, enable_thinking=True)
                ids = tokenizer(prompt, return_tensors="pt").input_ids.to(dev)
                P = ids.shape[1]
                if P != ref["prompt_tokens"] or ref["seed"] != args.seed + row:
                    raise ValueError(f"row {row}: prompt tokens or seed differ from the Full record")
                ref_ids = tokenizer(ref["text"], add_special_tokens=False).input_ids
                expected_len = ref["generated_tokens"] - (1 if ref["stop_reason"] == "eos" else 0)
                tokenization = dict(retokenized_tokens=len(ref_ids), expected_tokens=expected_len,
                                    length_match=len(ref_ids) == expected_len,
                                    decode_roundtrip=tokenizer.decode(ref_ids, skip_special_tokens=True) == ref["text"])
                n_steps = min(len(ref_ids) - 1, args.steps)
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                states = []
                for v in [None] + variants:
                    press = None
                    if v is not None:
                        press = BeaconOBCachePress(method=v["method"], decode_max=v["decode_max"], decode_min=v["decode_min"],
                                                   protected_recent=args.protected_recent, beacon_count=args.beacon_count,
                                                   recent_count=args.recent_count, ridge=args.ridge,
                                                   update_states=args.update_states, future_diagnostics=False)
                        press.rotary = rotary
                    active[0] = press
                    result = model(ids, use_cache=True)
                    states.append(dict(press=press, cache=result.past_key_values))
                    if v is None:
                        prefill_logits = result.logits[:, -1]
                active[0] = None
                generator = torch.Generator(device=dev).manual_seed(args.seed + row)
                resampled = [int(next_token(prefill_logits, args, generator))]
                V = len(variants)
                kl = torch.zeros(n_steps, V, device=dev)
                nll = torch.zeros(n_steps, V + 1, device=dev)
                agree = torch.zeros(n_steps, V, dtype=torch.bool, device=dev)
                seconds = np.zeros((n_steps, V + 1))
                start_row = time.perf_counter()
                for s in range(n_steps):
                    token = torch.tensor([[ref_ids[s]]], device=dev)
                    position = torch.tensor([[P + s]], device=dev)
                    target = ref_ids[s + 1]
                    for i, st in enumerate(states):
                        press = st["press"]
                        if press is not None:
                            press.position = P + s
                        active[0] = press
                        sync()
                        t0 = time.perf_counter()
                        result = model(token, past_key_values=st["cache"], position_ids=position, use_cache=True)
                        sync()
                        seconds[s, i] = time.perf_counter() - t0
                        active[0] = None
                        st["cache"] = result.past_key_values
                        logits = result.logits[:, -1]
                        logp = torch.log_softmax(logits[0].float(), -1)
                        nll[s, i] = -logp[target]
                        if i == 0:
                            logp_full, p_full, top_full = logp, logp.exp(), logp.argmax()
                            resampled.append(int(next_token(logits, args, generator)))
                        else:
                            kl[s, i - 1] = (p_full * (logp_full - logp)).sum()
                            agree[s, i - 1] = logp.argmax() == top_full
                    del result, logits, logp
                row_seconds = time.perf_counter() - start_row
                peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
                kl, nll, agree = kl.cpu().numpy(), nll.cpu().numpy(), agree.cpu().numpy()
                match = [a == b for a, b in zip(resampled, ref_ids[:n_steps + 1])]
                reference = dict(tokenization, checked_tokens=len(match), resample_matches=int(sum(match)),
                                 first_mismatch=None if all(match) else match.index(False))
                reference["exact"] = bool(all(match) and tokenization["length_match"] and tokenization["decode_roundtrip"])
                full_len = [layer.keys.shape[2] for layer in states[0]["cache"].layers]
                checks = dict(full_cache=all(n == P + n_steps for n in full_len))
                per_variant = {}
                for i, v in enumerate(variants):
                    press, cache = states[i + 1]["press"], states[i + 1]["cache"]
                    dmax, dmin = v["decode_max"], v["decode_min"]
                    lens = [layer.keys.shape[2] for layer in cache.layers]
                    rounds = len(press.events) / num_layers
                    exp_rounds = expected_rounds(n_steps, dmax, dmin)
                    cache_ok = (all(n <= P + dmax - 1 for n in lens) and rounds == exp_rounds and
                                all(e["after_tokens"] == P + dmin and e["prefix_tokens"] == P for e in press.events))
                    pre = kl[:min(dmax, n_steps), i]
                    win = slice(dmax, min(dmax + args.window, n_steps))
                    w = kl[win, i]
                    diags = [d for e in press.events for d in e["diagnostics"]]
                    per_variant[v["name"]] = dict(
                        method=v["method"], decode_max=dmax, decode_min=dmin, window_steps=int(len(w)),
                        mean_kl=float(w.mean()) if len(w) else None,
                        mean_delta_nll=float((nll[win, i + 1] - nll[win, 0]).mean()) if len(w) else None,
                        mean_nll=float(nll[win, i + 1].mean()) if len(w) else None,
                        full_mean_nll=float(nll[win, 0].mean()) if len(w) else None,
                        top1_agree=float(agree[win, i].mean()) if len(w) else None,
                        pre_eviction_max_kl=float(np.abs(pre).max()) if len(pre) else 0.0,
                        eviction_rounds=rounds, expected_eviction_rounds=exp_rounds, cache_check_passed=bool(cache_ok),
                        fitted_heads=sum(not d["skipped"] for d in diags), accepted_heads=sum(d["accepted"] for d in diags),
                        ms_per_step=float(seconds[:, i + 1].mean() * 1000), window_ms_per_step=float(seconds[win, i + 1].mean() * 1000) if len(w) else None)
                    checks[f"{v['name']}_cache"] = bool(cache_ok)
                    # Before the first eviction the compressed cache equals Full's, so KL must vanish.
                    checks[f"{v['name']}_pre_eviction_kl_zero"] = bool(per_variant[v["name"]]["pre_eviction_max_kl"] < 1e-6)
                record = dict(task=row, unique_id=task["unique_id"], full_source=ref["source"],
                              full_generated_tokens=ref["generated_tokens"], full_stop_reason=ref["stop_reason"],
                              full_correct=ref["grading"]["correct"], prompt_tokens=P, replay_steps=n_steps,
                              reference=reference, checks=checks, checks_passed=all(checks.values()),
                              variants=per_variant, full_ms_per_step=float(seconds[:, 0].mean() * 1000),
                              row_seconds=row_seconds, peak_allocated_mib=peak)
                np.savez_compressed(out / "steps" / f"row_{row:03d}.npz", kl=kl, nll=nll, agree=agree,
                                    seconds=seconds.astype(np.float32), variants=np.array([v["name"] for v in variants]))
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                brief = " ".join(f"{k}:kl={x['mean_kl']:.4g},{x['ms_per_step']:.0f}ms" for k, x in per_variant.items()
                                 if x["mean_kl"] is not None)
                print(row, "steps", n_steps, "ref_exact", reference["exact"], "checks", record["checks_passed"],
                      f"full={record['full_ms_per_step']:.0f}ms", brief, f"{row_seconds:.0f}s", flush=True)
                if not record["checks_passed"]:
                    print("WARNING: checks failed for row", row, checks, flush=True)
                del states
                if cuda:
                    torch.cuda.empty_cache()
    finally:
        for h in handles:
            h.remove()
    print(json.dumps(summarize(out, variants), indent=2))


if __name__ == "__main__":
    main()
