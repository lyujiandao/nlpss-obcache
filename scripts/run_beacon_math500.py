"""MATH-500 decode-time pilot; defaults to 3 fixed test rows, not a full benchmark."""
import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from kvpress import BeaconOBCachePress
from evaluation.math500_grading import grade_math


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",required=True)
    parser.add_argument("--tasks",type=int,default=3)
    parser.add_argument("--max-new-tokens",type=int,default=384)
    parser.add_argument("--decode-max",type=int,default=128)
    parser.add_argument("--decode-min",type=int,default=96)
    parser.add_argument("--output",default="results/beacon_obcache_math500_smoke")
    parser.add_argument("--methods",nargs="+",default=["full","obcache","recent","beacon_always","beacon_validated"])
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=root/args.output
    out.mkdir(parents=True,exist_ok=True)
    if (out/"records.jsonl").exists():
        raise FileExistsError("Choose a new output directory; existing records are preserved")
    tasks=[json.loads(x) for x in (root/"data/math500/test.jsonl").read_text().splitlines()][:args.tasks]
    if len(tasks)!=args.tasks: raise ValueError("Invalid sample size")
    config=vars(args)|dict(dataset="HuggingFaceH4/MATH-500",selection="first N rows, no filtering by answers",
        thinking=True,seed=42,dtype="float16",beacon_count=16,recent_count=16,
        protected_recent=16,ridge=0.01,update_states=8,prompt_protected=True,
        diagnostic_shadow_caches=True,torch=torch.__version__,math_verify=importlib.metadata.version("math-verify"),
        source=json.loads((root/"data/math500/source.json").read_text()))
    config["prompt_template"]="Solve the following mathematics problem. Show your reasoning and put your final answer in \\boxed{{...}}.\n\n{problem}"
    (out/"config.json").write_text(json.dumps(config,indent=2))
    (out/"tasks.json").write_text(json.dumps(tasks,indent=2))
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
        dtype=torch.float16,attn_implementation="eager").cuda().eval()
    records=[]
    with torch.inference_mode(),(out/"records.jsonl").open("w") as stream:
        for task_index,task in enumerate(tasks):
            prompt=tokenizer.apply_chat_template([dict(role="user",content=config["prompt_template"].format(problem=task["problem"]))],
                tokenize=False,add_generation_prompt=True,enable_thinking=True)
            ids=tokenizer(prompt,return_tensors="pt").input_ids.cuda()
            for method in args.methods:
                press=BeaconOBCachePress(method=method,decode_max=args.decode_max,decode_min=args.decode_min)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                with press(model):
                    result=model(ids,use_cache=True)
                    cache=result.past_key_values
                    token=result.logits[:,-1].argmax(-1).view(1,1)
                    generated=[int(token)]
                    eos=tokenizer.eos_token_id
                    for step in range(args.max_new_tokens-1):
                        if int(token)==eos: break
                        position=ids.shape[1]+step
                        press.position=position
                        result=model(token,past_key_values=cache,
                            position_ids=torch.tensor([[position]],device="cuda"),use_cache=True)
                        token=result.logits[:,-1].argmax(-1).view(1,1)
                        generated.append(int(token))
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
                peak=torch.cuda.max_memory_allocated()
                text=tokenizer.decode(generated,skip_special_tokens=True)
                truncated=generated[-1]!=eos and len(generated)==args.max_new_tokens
                # Grade only after inference; neither gold nor solution enters model/probe logic.
                grading=grade_math(text,task["answer"],truncated)
                record=dict(task=task_index,unique_id=task["unique_id"],method=method,
                    prompt_tokens=ids.shape[1],generated_tokens=len(generated),truncated=truncated,
                    text=text,gold=task["answer"],grading=grading,seconds=elapsed,
                    peak_allocated_mib=peak/2**20,events=press.events,future_errors=press.future_errors,
                    final_cache_tokens=cache.layers[0].keys.shape[2])
                stream.write(json.dumps(record)+"\n")
                stream.flush()
                records.append(record)
                print(task_index,method,"tokens",len(generated),"layer_events",len(press.events),
                    grading["status"],grading["correct"],flush=True)
                del result,cache,press
    pending=[dict(task=r["task"],method=r["method"],grading=r["grading"],text=r["text"]) for r in records if r["grading"]["status"]!="graded"]
    (out/"screening.json").write_text(json.dumps(dict(total=len(records),pending=pending),indent=2))
    sources=[root/"kvpress/presses/beacon_obcache_press.py",root/"evaluation/math500_grading.py",Path(__file__)]
    (out/"code_sha256.json").write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))


if __name__=="__main__":
    main()
