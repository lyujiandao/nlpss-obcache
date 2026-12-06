"""Read-only sanity checks for one runner output directory.

Usage: python scripts/check_run.py results/DIR [--rows 0-29]
Checks record count per method against the expected rows, duplicates, per-task
seeds, cache checks, stop reasons, eviction, unparsable lines, and lists every
setting that differs from the team settings. Prints outcome counts (with the
manual decisions in results/manual_reviews.json) and, for compensation methods,
acceptance and next-query error. Exits 1 if a hard check fails. Never writes.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_baselines import outcome_summary  # noqa: E402

# Team settings (reports/A_baseline_接口说明.md); budget and press knobs are reported, not enforced.
TEAM=dict(model_snapshot="1cfa9a7208912126459214e8b04321603b3df60c",thinking=True,decoding="sample",temperature=0.6,
          top_p=0.95,top_k=20,min_p=0.0,seed=42,max_new_tokens=16384,dtype="float16",diagnostic_shadow_caches=True)
SHOWN=["model","row_ids","methods","thinking","decoding","temperature","top_p","top_k","min_p","seed","max_new_tokens",
       "decode_max","decode_min","protected_recent","beacon_count","recent_count","ridge","update_states",
       "diagnostic_shadow_caches","dtype","slurm_job_id","git_commit"]


def parse_rows(text):
    rows=[]
    for part in text.split(","):
        first,_,last=part.partition("-")
        rows+=range(int(first),int(last or first)+1)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("dir")
    parser.add_argument("--rows",help="expected MATH-500 rows, e.g. 0-29 or 0,3 (default: rows in config.json)")
    args=parser.parse_args()
    out=Path(args.dir)
    config=json.loads((out/"config.json").read_text(encoding="utf-8"))
    failures,warnings=[],[]
    records=[]
    for number,line in enumerate((out/"records.jsonl").read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        try: records.append(json.loads(line))
        except json.JSONDecodeError: failures.append(f"records.jsonl line {number} is not valid JSON (interrupted write?)")
    for record in records:
        record["_source"]=out.name  # manual decisions apply per (directory, task, method)

    print("settings:",json.dumps({k:config.get(k) for k in SHOWN},ensure_ascii=False))
    snapshot=str(config.get("model","")).rstrip("/").split("/")[-1]
    if snapshot!=TEAM["model_snapshot"]: warnings.append(f"model snapshot {snapshot}, team uses {TEAM['model_snapshot']}")
    for key,value in TEAM.items():
        if key!="model_snapshot" and config.get(key)!=value:
            warnings.append(f"{key}={config.get(key)!r}, team setting {value!r}")
    code=out/"code_sha256.json"
    if code.exists(): print("code_sha256:",{k:v[:12] for k,v in json.loads(code.read_text()).items()})
    else: warnings.append("code_sha256.json missing (run not finished, or interrupted before the summary)")

    rows=(parse_rows(args.rows) if args.rows else config.get("row_ids")
          or list(range(config["offset"],config["offset"]+config["tasks"])))  # older configs lack row_ids
    keys=collections.Counter((r["unique_id"],r["method"]) for r in records)
    failures+=[f"duplicate record {k}" for k,n in keys.items() if n>1]
    for method in config["methods"]:
        rr=[r for r in records if r["method"]==method]
        got=sorted({r["task"] for r in rr})
        missing=sorted(set(rows)-set(got)); extra=sorted(set(got)-set(rows))
        if missing: failures.append(f"{method}: {len(missing)} rows missing {missing}")
        if extra: failures.append(f"{method}: rows outside the expected set {extra}")
        bad_cache=[r["task"] for r in rr if not r.get("cache_check_passed")]
        if bad_cache: failures.append(f"{method}: cache check failed on rows {bad_cache}")
        expected_seed=(lambda r:None) if config.get("decoding","greedy")=="greedy" else (lambda r:config["seed"]+r["task"])
        bad_seed=[r["task"] for r in rr if r.get("seed")!=expected_seed(r)]
        if bad_seed: failures.append(f"{method}: seed is not seed+row on rows {bad_seed}")
        evicted=[r["task"] for r in rr if r.get("eviction_rounds",0)>0]
        if method=="full" and evicted: failures.append(f"full evicted on rows {evicted}")
        stops=collections.Counter(r["stop_reason"] for r in rr)
        if stops.get("other"): failures.append(f"{method}: stop_reason 'other' on rows {[r['task'] for r in rr if r['stop_reason']=='other']}")
        if not rr:
            print(f"\n[{method}] no records yet"); continue
        o=outcome_summary(rr)
        print(f"\n[{method}] records {len(rr)}/{len(rows)}; stop {dict(stops)}; evicted {len(evicted)}/{len(rr)}; "
              f"cache_ok {len(rr)-len(bad_cache)}/{len(rr)}")
        print(f"  correct {o['correct']}  wrong {o['wrong_answer']}  truncated_no_answer {o['truncated_no_answer']}  "
              f"no_answer {o['no_answer']}  review {o['truncated_other']+o['other_review']}  "
              f"accuracy_within_budget {o['accuracy_within_budget']:.3f}")
        print(f"  truncated rows {[r['task'] for r in rr if r['truncated']]}; mean tokens "
              f"{sum(r['generated_tokens'] for r in rr)/len(rr):.0f}; total {sum(r['seconds'] for r in rr)/60:.1f} min; "
              f"peak allocated {max(r['peak_allocated_mib'] for r in rr):.0f} MiB")
        diagnostics=[d for r in rr for e in r["events"] for d in e["diagnostics"]]
        if diagnostics:
            fitted=[d for d in diagnostics if not d.get("skipped")]
            accepted=sum(bool(d["accepted"]) for d in fitted)
            print(f"  compensation: head-events {len(diagnostics)}, skipped {len(diagnostics)-len(fitted)}, "
                  f"accepted {accepted}/{len(fitted)}" + (f" ({accepted/len(fitted):.1%})" if fitted else ""))
            future=[f for r in rr for f in r.get("future_errors",[])]
            if future:
                better=sum(f["after"]<f["before"] for f in future)
                print(f"  next-query error (not used for acceptance): mean before {sum(f['before'] for f in future)/len(future):.3e}, "
                      f"after {sum(f['after'] for f in future)/len(future):.3e}, improved {better}/{len(future)}")

    print()
    for w in warnings: print("WARNING:",w)
    for f in failures: print("FAIL:",f)
    print("CHECK_FAILED" if failures else "CHECK_PASSED")
    sys.exit(1 if failures else 0)


if __name__=="__main__":
    main()
