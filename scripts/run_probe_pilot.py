"""Offline Qwen3-0.6B arithmetic pilot, not MATH-500 evaluation."""
import argparse
import copy
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from kvpress import OBCacheSnapKVPress, ProbeGuidedOBCachePress
from evaluation.answer_screening import screen_answer, summarize_screening


def extract_answer(text):
    return screen_answer(text)["answer"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="results/probe_guided_qwen06b_pilot")
    parser.add_argument("--tasks", type=int, default=8)
    parser.add_argument("--prompt-version", choices=["v1", "v2"], default="v2")
    args = parser.parse_args()
    out = Path(args.output)
    if (out / "records.jsonl").exists():
        raise FileExistsError("Existing records: select a new --output to preserve previous runs")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation="eager").to("cuda").eval()
    records = []
    config = dict(model=args.model, seed=42, dtype="float16", tasks=args.tasks,
                  retention=[0.25, 0.5, 0.75], probe_budget=32, max_new_tokens=96,
                  dataset="deterministic synthetic two-step arithmetic; NOT MATH-500",
                  torch=torch.__version__, device=torch.cuda.get_device_name(0))
    config["prompt_version"] = "v2_strict_final_line"
    config["prompt_template"] = (
        "Solve the problem below. Give a short explanation.\n"
        "End with exactly one final line in this format: FINAL: <integer>\n"
        "Replace <integer> with your answer. Do not put units, commas, markdown, "
        "or any other text on that final line. Do not write anything after it.\n"
        "Problem: {question}\n"
        "Remember: the last line must be FINAL: followed by the integer answer.")
    if args.prompt_version == "v1":
        config["prompt_version"] = "v1_original"
        config["prompt_template"] = "Solve the following problem. Explain briefly and end with FINAL: integer.\n{question}"
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    tasks = []
    for i in range(args.tasks):
        a, b, c = 12 + i * 3, 3 + i % 4, 7 + i
        question = f"A store has {a} boxes with {b} pencils each. It sells {c} pencils. How many pencils remain?"
        tasks.append(dict(id=i, question=question, answer=a*b-c))
    (out / "tasks.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    with torch.inference_mode(), (out / "records.jsonl").open("w", encoding="utf-8") as stream:
        for task in tasks:
            prompt = tokenizer.apply_chat_template([{"role":"user", "content":
                config["prompt_template"].format(question=task["question"])}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
            saved = {}
            hooks = []
            def capture(module, inputs, kwargs, output):
                saved[module.layer_idx] = dict(kwargs)
            for layer in model.model.layers:
                hooks.append(layer.self_attn.register_forward_hook(capture, with_kwargs=True))
            original = model(ids, use_cache=True)
            for hook in hooks:
                hook.remove()
            original_cache = original.past_key_values
            # All methods start from the same uncompressed prefill and same first token.
            first = original.logits[:, -1].argmax(-1).view(1, 1)
            cases = [("full", 1.0, None)]
            for retention in config["retention"]:
                base = dict(compression_ratio=1-retention, window_size=8,
                            pruning_score="obcache-k", use_triton=False)
                cases.append(("obcache", retention, OBCacheSnapKVPress(**base)))
                for name, mode, validation in [("recent", "recent", True),
                        ("history_always", "historical_recent", False),
                        ("history_validated", "historical_recent", True)]:
                    cases.append((name, retention, ProbeGuidedOBCachePress(**base,
                        probe_mode=mode, validate_compensation=validation)))
            for name, retention, press in cases:
                cache = copy.deepcopy(original_cache)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                memory_start = torch.cuda.memory_allocated()
                start = time.perf_counter()
                if press is not None:
                    for layer in model.model.layers:
                        idx = layer.self_attn.layer_idx
                        kw = saved[idx]
                        entry = cache.layers[idx]
                        entry.keys, entry.values = press.compress(layer.self_attn,
                            kw["hidden_states"], entry.keys, entry.values, None, kw)
                torch.cuda.synchronize()
                compression_ms = (time.perf_counter()-start)*1000
                extra_peak = torch.cuda.max_memory_allocated()-memory_start
                kv_tokens = cache.layers[0].keys.shape[2]
                tokens = [first.item()]
                token = first
                start = time.perf_counter()
                for step in range(config["max_new_tokens"]-1):
                    output = model(token, past_key_values=cache,
                        position_ids=torch.tensor([[ids.shape[1]+step]], device="cuda"), use_cache=True)
                    token = output.logits[:, -1].argmax(-1).view(1, 1)
                    tokens.append(token.item())
                    if token.item() == tokenizer.eos_token_id:
                        break
                torch.cuda.synchronize()
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                truncated = len(tokens) >= config["max_new_tokens"] and tokens[-1] != tokenizer.eos_token_id
                screening = screen_answer(text, truncated=truncated)
                predicted = screening["answer"]
                diagnostic = getattr(press, "diagnostics", [])
                record = dict(task=task["id"], method=name, retention=retention,
                    prompt_tokens=ids.shape[1], kept_tokens=kv_tokens, expected=task["answer"],
                    predicted=predicted, correct=(predicted==task["answer"] if screening["status"]=="parsed" else None), text=text,
                    screening=screening, generated_tokens=len(tokens), truncated=truncated,
                    compression_ms=compression_ms, compression_extra_peak_bytes=extra_peak,
                    decode_ms=(time.perf_counter()-start)*1000, diagnostics=diagnostic)
                records.append(record)
                stream.write(json.dumps(record)+"\n")
                stream.flush()
                print(task["id"], name, retention, record["correct"], flush=True)
                del cache, output
            del saved, original, original_cache
    summary = []
    screened_groups = {(r["method"],r["retention"]):r for r in summarize_screening(records)}
    for name, retention in sorted(set((r["method"],r["retention"]) for r in records)):
        rows = [r for r in records if r["method"]==name and r["retention"]==retention]
        diagnostics = [d for r in rows for d in r["diagnostics"] if not d.get("skipped")]
        summary.append(dict(method=name, retention=retention, n=len(rows),
            **{k:v for k,v in screened_groups[(name,retention)].items() if k not in {"method","retention","n"}},
            compression_ms=sum(r["compression_ms"] for r in rows)/len(rows),
            extra_peak_mib=sum(r["compression_extra_peak_bytes"] for r in rows)/len(rows)/2**20,
            validation_before=sum(d["before"] for d in diagnostics)/len(diagnostics) if diagnostics else None,
            validation_final=sum(d["final"] for d in diagnostics)/len(diagnostics) if diagnostics else None,
            acceptance=sum(d["accepted"] for d in diagnostics)/len(diagnostics) if diagnostics else None))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pending = [dict(task=r["task"],method=r["method"],retention=r["retention"],
                    text=r["text"],screening=r["screening"]) for r in records if r["correct"] is None]
    (out / "screening.json").write_text(json.dumps(dict(total=len(records),needs_review=pending,
        publication_status="needs_review" if pending else "ready"),indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
