"""MATH-500 decode-time runner; defaults to 3 fixed test rows, not a full benchmark.

Budget semantics (all compressed methods): the prompt KV is always kept in full.
Only *generated* KV is budgeted: when a layer holds decode_max generated entries,
it is cut to decode_min (which includes the 16 protected most-recent entries).
So the per-layer cache never exceeds prompt_tokens + decode_max - 1 after a step.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from kvpress import BeaconOBCachePress
from evaluation.math500_grading import grade_math
from scripts.compare_baselines import outcome_summary

PROMPT_TEMPLATE="Solve the following mathematics problem. Show your reasoning and put your final answer in \\boxed{{...}}.\n\n{problem}"
# Keys that must match before --resume may append to an existing run.
RESUME_KEYS=["model","offset","rows","max_new_tokens","decode_max","decode_min","thinking","dtype","prompt_template",
             "decoding","temperature","top_p","top_k","min_p","seed","beacon_count","recent_count",
             "protected_recent","ridge","update_states","diagnostic_shadow_caches"]


def expected_rounds(fed,decode_max,decode_min):
    """Eviction rounds implied by `fed` decode steps (cache grows by one per step)."""
    return 0 if fed<decode_max else 1+(fed-decode_max)//(decode_max-decode_min)


def next_token(logits,args,generator):
    """Greedy argmax, or Qwen3-recommended sampling (HF order: temperature, top-k, top-p, min-p)."""
    if args.decoding=="greedy":
        return logits.argmax(-1).view(1,1)
    x=logits.float()/args.temperature
    if args.top_k>0:
        kth=torch.topk(x,min(args.top_k,x.shape[-1]),dim=-1).values[...,-1:]
        x=x.masked_fill(x<kth,-torch.inf)
    if args.top_p<1:
        ordered,index=x.sort(-1,descending=True)
        probs=ordered.softmax(-1)
        # Keep the smallest prefix whose mass reaches top_p (the first token always stays).
        ordered=ordered.masked_fill(probs.cumsum(-1)-probs>args.top_p,-torch.inf)
        x=torch.full_like(x,-torch.inf).scatter(-1,index,ordered)
    if args.min_p>0:
        probs=x.softmax(-1)
        x=x.masked_fill(probs<args.min_p*probs.max(-1,keepdim=True).values,-torch.inf)
    return torch.multinomial(x.softmax(-1),1,generator=generator).view(1,1)


def split_thinking(text,thinking):
    """Grade only the text after </think>; an unclosed think block has no answer yet."""
    if "</think>" in text:
        return True,text.rsplit("</think>",1)[1]
    return False,("" if thinking else text)


def git_commit(root):
    try:
        return subprocess.run(["git","rev-parse","HEAD"],cwd=root,capture_output=True,text=True,timeout=10).stdout.strip() or None
    except Exception:
        return None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",required=True)
    parser.add_argument("--tasks",type=int,default=3)
    parser.add_argument("--offset",type=int,default=0,help="first MATH-500 row (for sharding across Slurm jobs)")
    parser.add_argument("--rows",default=None,help="explicit comma-separated MATH-500 rows; overrides --offset/--tasks")
    parser.add_argument("--decoding",choices=["greedy","sample"],default="greedy")
    parser.add_argument("--temperature",type=float,default=0.6)
    parser.add_argument("--top-p",type=float,default=0.95)
    parser.add_argument("--top-k",type=int,default=20)
    parser.add_argument("--min-p",type=float,default=0.0)
    parser.add_argument("--seed",type=int,default=42,help="sampling seed for a task = seed + row; identical across methods")
    # Press knobs (defaults = BeaconOBCachePress defaults, so old commands behave the same).
    parser.add_argument("--beacon-count",type=int,default=16,help="historical beacon probes (beacon_* methods)")
    parser.add_argument("--recent-count",type=int,default=16,help="recent probes; method 'recent' uses beacon+recent recent queries")
    parser.add_argument("--protected-recent",type=int,default=16,help="most recent KV always kept; also OBCache scoring window")
    parser.add_argument("--ridge",type=float,default=0.01)
    parser.add_argument("--update-states",type=int,default=8,help="retained generated values adjusted per KV head")
    parser.add_argument("--no-future-diagnostics",action="store_true",help="skip shadow caches used for next-query error")
    parser.add_argument("--max-new-tokens",type=int,default=384)
    parser.add_argument("--decode-max",type=int,default=128)
    parser.add_argument("--decode-min",type=int,default=96)
    parser.add_argument("--thinking",choices=["on","off"],default="on")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--dtype",choices=["float16","bfloat16","float32"],default="float16")
    parser.add_argument("--output",default="results/beacon_obcache_math500_smoke")
    parser.add_argument("--resume",action="store_true",help="append missing (task, method) pairs to an existing output")
    parser.add_argument("--methods",nargs="+",default=["full","obcache","recent","beacon_always","beacon_validated"])
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=root/args.output
    out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(x) for x in (root/"data/math500/test.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.rows:
        row_ids=[int(x) for x in args.rows.split(",")]
        args.offset,args.tasks=None,len(row_ids)
    else:
        row_ids=list(range(args.offset,args.offset+args.tasks))
    if not row_ids or max(row_ids)>=len(rows) or len(set(row_ids))!=len(row_ids): raise ValueError("Invalid rows / sample size / offset")
    tasks=[rows[i] for i in row_ids]
    if args.decoding=="greedy":
        # Sampling knobs are inert under greedy; store None so configs stay comparable.
        args.temperature=args.top_p=args.top_k=args.min_p=None
    thinking=args.thinking=="on"
    cuda=args.device.startswith("cuda")
    config=vars(args)|dict(dataset="HuggingFaceH4/MATH-500",selection=("explicit rows" if args.rows else "contiguous rows [offset, offset+tasks)")+", no filtering by answers",
        row_ids=row_ids,seed_scheme=None if args.decoding=="greedy" else "torch.Generator(device) seeded with seed+row, same for every method",
        thinking=thinking,prompt_protected=True,
        budget_scope="generated KV only; prompt KV fully retained; decode_min includes protected_recent",
        diagnostic_shadow_caches=not args.no_future_diagnostics,torch=torch.__version__,transformers=importlib.metadata.version("transformers"),
        math_verify=importlib.metadata.version("math-verify"),git_commit=git_commit(root),
        hostname=socket.gethostname(),slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        gpu=torch.cuda.get_device_name(0) if cuda else None,
        source=json.loads((root/"data/math500/source.json").read_text()),prompt_template=PROMPT_TEMPLATE)
    done=set()
    if (out/"records.jsonl").exists():
        if not args.resume:
            raise FileExistsError("Choose a new output directory (or pass --resume); existing records are preserved")
        old=json.loads((out/"config.json").read_text())
        mismatch=[k for k in RESUME_KEYS if old.get(k)!=config.get(k)]
        if mismatch: raise ValueError(f"--resume config mismatch on {mismatch}")
        done={(json.loads(x)["unique_id"],json.loads(x)["method"]) for x in (out/"records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
        print(f"resuming: {len(done)} records already present",flush=True)
    else:
        (out/"config.json").write_text(json.dumps(config,indent=2))
        (out/"tasks.json").write_text(json.dumps(tasks,indent=2))
    torch.manual_seed(42)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK",4)))
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    # device_map loads weights straight onto the GPU (small Slurm --mem is enough).
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        dtype=getattr(torch,args.dtype),attn_implementation="eager",device_map=args.device).eval()
    num_layers=model.config.num_hidden_layers
    eos=model.generation_config.eos_token_id
    eos_ids={tokenizer.eos_token_id}|set(eos if isinstance(eos,list) else [eos])
    eos_ids.discard(None)
    with torch.inference_mode(),(out/"records.jsonl").open("a",encoding="utf-8") as stream:
        for task_index,task in zip(row_ids,tasks):
            prompt=tokenizer.apply_chat_template([dict(role="user",content=PROMPT_TEMPLATE.format(problem=task["problem"]))],
                tokenize=False,add_generation_prompt=True,enable_thinking=thinking)
            ids=tokenizer(prompt,return_tensors="pt").input_ids.to(args.device)
            for method in args.methods:
                if (task["unique_id"],method) in done: continue
                press=BeaconOBCachePress(method=method,decode_max=args.decode_max,decode_min=args.decode_min,
                    protected_recent=args.protected_recent,beacon_count=args.beacon_count,recent_count=args.recent_count,
                    ridge=args.ridge,update_states=args.update_states,future_diagnostics=not args.no_future_diagnostics)
                if cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                task_seed=None if args.decoding=="greedy" else args.seed+task_index
                generator=None if task_seed is None else torch.Generator(device=args.device).manual_seed(task_seed)
                start=time.perf_counter()
                with press(model):
                    result=model(ids,use_cache=True)
                    cache=result.past_key_values
                    token=next_token(result.logits[:,-1],args,generator)
                    generated=[int(token)]
                    for step in range(args.max_new_tokens-1):
                        if int(token) in eos_ids: break
                        position=ids.shape[1]+step
                        press.position=position
                        result=model(token,past_key_values=cache,
                            position_ids=torch.tensor([[position]],device=args.device),use_cache=True)
                        token=next_token(result.logits[:,-1],args,generator)
                        generated.append(int(token))
                if cuda: torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                peak=torch.cuda.max_memory_allocated() if cuda else 0
                peak_reserved=torch.cuda.max_memory_reserved() if cuda else 0
                text=tokenizer.decode(generated,skip_special_tokens=True)
                stopped_by_eos=generated[-1] in eos_ids
                truncated=not stopped_by_eos and len(generated)==args.max_new_tokens
                thinking_closed,answer_text=split_thinking(text,thinking)
                # Grade only after inference; neither gold nor solution enters model/probe logic.
                grading=grade_math(answer_text,task["answer"],truncated)
                # Cache checks: the last generated token is never fed, so fed = len-1.
                prompt_tokens=ids.shape[1]
                fed=len(generated)-1
                layer_tokens=[layer.keys.shape[2] for layer in cache.layers]
                rounds=len(press.events)/num_layers
                if method=="full":
                    exp_rounds=0
                    cache_ok=all(n==prompt_tokens+fed for n in layer_tokens) and not press.events
                else:
                    exp_rounds=expected_rounds(fed,args.decode_max,args.decode_min)
                    cache_ok=(all(n<=prompt_tokens+args.decode_max-1 for n in layer_tokens)
                        and rounds==exp_rounds
                        and all(e["after_tokens"]==prompt_tokens+args.decode_min and e["prefix_tokens"]==prompt_tokens for e in press.events))
                record=dict(task=task_index,unique_id=task["unique_id"],method=method,decoding=args.decoding,seed=task_seed,
                    prompt_tokens=prompt_tokens,generated_tokens=len(generated),truncated=truncated,
                    stop_reason="eos" if stopped_by_eos else ("length" if truncated else "other"),
                    thinking_closed=thinking_closed,text=text,answer_text=answer_text,
                    gold=task["answer"],grading=grading,seconds=elapsed,
                    tokens_per_second=len(generated)/elapsed,
                    peak_allocated_mib=peak/2**20,peak_reserved_mib=peak_reserved/2**20,
                    events=press.events,future_errors=press.future_errors,
                    final_cache_tokens=layer_tokens[0],final_cache_tokens_per_layer=layer_tokens,
                    full_cache_tokens=prompt_tokens+fed,eviction_rounds=rounds,expected_eviction_rounds=exp_rounds,
                    cache_check_passed=cache_ok)
                stream.write(json.dumps(record)+"\n")
                stream.flush()
                print(task_index,method,"tokens",len(generated),"stop",record["stop_reason"],
                    "cache",layer_tokens[0],"/",prompt_tokens+fed,"rounds",rounds,"cache_ok",cache_ok,
                    grading["status"],grading["correct"],f"{elapsed:.0f}s",flush=True)
                if not cache_ok: print("WARNING: cache check failed for",task_index,method,flush=True)
                del result,cache,press
    records=[json.loads(x) for x in (out/"records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    pending=[dict(task=r["task"],method=r["method"],grading=r["grading"],text=r["text"]) for r in records if r["grading"]["status"]!="graded"]
    (out/"screening.json").write_text(json.dumps(dict(total=len(records),pending=pending),indent=2))
    summary=[]
    for method in args.methods:
        rr=[r for r in records if r["method"]==method]
        if not rr: continue
        # Wrong answers, truncations and missing answers stay separate; correct/n uses all tasks.
        summary.append(dict(method=method,**outcome_summary(rr),
            mean_generated_tokens=sum(r["generated_tokens"] for r in rr)/len(rr),
            cache_checks_passed=sum(r.get("cache_check_passed",False) for r in rr),
            layer_events=sum(len(r["events"]) for r in rr),total_seconds=sum(r["seconds"] for r in rr),
            peak_allocated_mib=max(r["peak_allocated_mib"] for r in rr)))
    (out/"baseline_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    sources=[root/"kvpress/presses/beacon_obcache_press.py",root/"evaluation/math500_grading.py",Path(__file__)]
    (out/"code_sha256.json").write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))


if __name__=="__main__":
    main()
