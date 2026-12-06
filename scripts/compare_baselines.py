"""Per-task comparison of runner outputs (e.g. Full vs OBCache) on the same rows.

Usage: python scripts/compare_baselines.py OUT.md SPEC1 SPEC2 [...]
SPEC = DIR, or DIRa+DIRb to merge disjoint rows, optionally ending in @method.
Outcomes are kept apart: a wrong final answer is not the same as a run that
hit the token limit without one. "Accuracy within budget" = correct / all
tasks (fixed denominator), i.e. every non-correct outcome counts as a failure.
"""
import json
import sys
from pathlib import Path


# Settings that must agree before runs on different rows are merged ("dirA+dirB").
MERGE_KEYS=["model","prompt_template","thinking","max_new_tokens","dtype","decoding","temperature","top_p","top_k",
            "min_p","seed","decode_max","decode_min","beacon_count","recent_count","protected_recent","ridge","update_states"]
# Settings that must agree between the columns of one comparison (budget and press knobs may differ).
SHARED_KEYS=["model","prompt_template","thinking","max_new_tokens","dtype","decoding","temperature","top_p","top_k","min_p","seed"]


def load(spec):
    """Load one run directory, or several joined by '+' (disjoint rows, identical settings).

    A trailing '@method' keeps only that method, e.g. 'dirA+dirB@full'.
    """
    spec,_,only=spec.partition("@")
    merged_config,merged=None,[]
    for directory in spec.split("+"):
        path=Path(directory)
        config=json.loads((path/"config.json").read_text(encoding="utf-8"))
        records=[json.loads(x) for x in (path/"records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        for record in records:
            record["_source"]=path.name  # which run directory this record came from
        if merged_config is None:
            merged_config=config
        else:
            diff=[k for k in MERGE_KEYS if config.get(k)!=merged_config.get(k)]
            if diff: raise ValueError(f"cannot merge {directory}: settings differ on {diff}")
        merged+=[r for r in records if not only or r["method"]==only]
    if only and not merged: raise ValueError(f"no '{only}' records in {spec}")
    keys=[(r["unique_id"],r["method"]) for r in merged]
    if len(keys)!=len(set(keys)): raise ValueError(f"duplicate (task, method) records in {spec}")
    return merged_config,merged


def label(config,method):
    decoding="" if config.get("decoding","greedy")=="greedy" else "/sample"
    if method=="full":
        return "Full"+decoding
    return f"{method}({config['decode_max']}->{config['decode_min']}){decoding}"


OUTCOMES={"correct":"正确","wrong_answer":"错误答案","truncated_no_answer":"截断无答案",
          "no_answer":"未截断无答案","truncated_other":"截断有答案待复核","other_review":"其他待复核"}


REVIEWS_PATH=Path(__file__).resolve().parents[1]/"results/manual_reviews.json"
# Human decisions (filled in by the grading owner) override needs_review for exactly one record:
# the same result directory, task and method. Raw grading stays untouched.
REVIEWS={(Path(x["source"]).name,x["unique_id"],x["method"]):x["decision"]
         for x in (json.loads(REVIEWS_PATH.read_text(encoding="utf-8")) if REVIEWS_PATH.exists() else [])
         if x.get("decision") in {"correct","wrong"}}


def outcome(record):
    grading=record["grading"]
    decision=REVIEWS.get((record.get("_source"),record["unique_id"],record["method"]))
    if decision and grading["correct"] is None:
        return "correct" if decision=="correct" else "wrong_answer"
    if grading["correct"] is True: return "correct"
    if grading["correct"] is False: return "wrong_answer"
    if record["truncated"]:
        return "truncated_no_answer" if grading["answer"] is None else "truncated_other"
    return "no_answer" if grading["answer"] is None else "other_review"


def outcome_summary(records):
    n=len(records)
    counts={k:sum(outcome(r)==k for r in records) for k in OUTCOMES}
    return dict(n=n,**counts,accuracy_within_budget=counts["correct"]/n if n else None)


def status(record):
    return OUTCOMES[outcome(record)]


def main():
    out,directories=sys.argv[1],sys.argv[2:]
    runs,configs={},[]
    for directory in directories:
        config,records=load(directory)
        configs.append(config)
        for method in dict.fromkeys(r["method"] for r in records):
            name=label(config,method)
            if name in runs: name+=f"[{Path(directory.split('@')[0].split('+')[0]).name}]"  # same method from two runs
            runs[name]={r["unique_id"]:r for r in records if r["method"]==method}
    names=list(runs)
    ids=sorted({uid for run in runs.values() for uid in run},key=lambda u:min(r[u]["task"] for r in runs.values() if u in r))
    common=[u for u in ids if all(u in runs[n] for n in names)]
    # Columns may legitimately differ in budget or press knobs; anything else is flagged.
    differ={k:[c.get(k) for c in configs] for k in SHARED_KEYS if len({json.dumps(c.get(k)) for c in configs})>1}
    warning=[f"> ⚠ 各列设置不一致（逐题比较不是同条件对照）：{k} = {v}" for k,v in differ.items()]
    lines=["# Baseline 逐题比较","",f"共同题目 {len(common)} / 全部 {len(ids)}；来源目录：{', '.join(directories)}","",*warning,*([""] if warning else []),
           "## 汇总（仅共同题目）","",
           "预算内正确率 = 正确 / 全部题数（分母固定）；错误答案、截断无答案、未截断无答案分开统计。",
           f"人工复核：已应用 {len(REVIEWS)} 条判定（results/manual_reviews.json）；未判定的条目保持待复核。","",
           "|方法|解码|n|正确|错误答案|截断无答案|未截断无答案|其他待复核|预算内正确率|触发删除题数|cache 检查通过|平均生成 token|总耗时 min|平均速度 tok/s|",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summary=[]
    for name in names:
        rr=[runs[name][u] for u in common]
        o=outcome_summary(rr)
        n=o["n"]
        decoding=rr[0].get("decoding","greedy")
        cache=sum(bool(r.get("cache_check_passed")) for r in rr)
        tokens=sum(r["generated_tokens"] for r in rr)
        seconds=sum(r["seconds"] for r in rr)
        evicted=sum(r.get("eviction_rounds",0)>0 for r in rr)
        summary.append(dict(method=name,decoding=decoding,**o,evicted_tasks=evicted,cache_checks_passed=cache,
                 mean_tokens=tokens/n,total_minutes=seconds/60,tokens_per_second=tokens/seconds))
        lines.append(f"|{name}|{decoding}|{n}|{o['correct']}|{o['wrong_answer']}|{o['truncated_no_answer']}|{o['no_answer']}|"
                     f"{o['truncated_other']+o['other_review']}|{o['accuracy_within_budget']:.3f}|{evicted}/{n}|{cache}/{n}|{tokens/n:.0f}|{seconds/60:.1f}|{tokens/seconds:.1f}|")
    lines+=["","## 逐题","","|行|unique_id|"+"|".join(f"{n} 状态|{n} token|{n} 删除轮|{n} s" for n in names)+"|",
            "|---|---|"+"---|"*(4*len(names))]
    for u in common:
        cells=[]
        for name in names:
            r=runs[name][u]
            cells+=[status(r),str(r["generated_tokens"]),f"{r.get('eviction_rounds',0):.0f}",f"{r['seconds']:.0f}"]
        task=runs[names[0]][u]["task"]
        lines.append(f"|{task}|{u}|"+"|".join(cells)+"|")
    if len(names)>=2:
        base=names[0]
        lines+=["","## 与第一列方法相比状态不同的题目",""]
        for name in names[1:]:
            changed=[(runs[base][u]["task"],u,status(runs[base][u]),status(runs[name][u])) for u in common if status(runs[base][u])!=status(runs[name][u])]
            lines.append(f"- {name}：{len(changed)} 题" + ("" if changed else "（无）"))
            lines+=[f"  - 行 {t} {u}：{a} → {b}" for t,u,a,b in changed]
    compressed=[n for n in names if not n.startswith("Full")]
    if compressed:
        lines+=["","## 补充分析：仅限触发删除的题目","",
                "主结果以上方全部题目为准。这里对每种压缩方法，只统计它实际触发删除的题目，并给出各方法在同一批题目上的正确数。",""]
        for name in compressed:
            subset=[u for u in common if runs[name][u].get("eviction_rounds",0)>0]
            if subset:
                cells=[f"{other} {outcome_summary([runs[other][u] for u in subset])['correct']}/{len(subset)}" for other in names]
                lines.append(f"- 以 {name} 触发删除的 {len(subset)} 题为准：" + "；".join(cells))
    Path(out).write_text("\n".join(lines)+"\n",encoding="utf-8")
    Path(out).with_suffix(".json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print("\n".join(lines[:6+len(names)]))


if __name__=="__main__":
    main()
