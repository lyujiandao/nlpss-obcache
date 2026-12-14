"""Analyze only complete C main runs against the pinned published B reference."""
import argparse,collections,csv,hashlib,json,math,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_baselines import outcome
from experiments.part_c.scripts.run_c_experiments30 import EXPECTED,SNAPSHOT

def mean(xs):
 xs=list(xs);return sum(xs)/len(xs) if xs else None

def paired(xs):
 xs=list(xs);rng=random.Random(671)
 if not xs:return dict(n=0,mean=None,ci95=None)
 samples=sorted(sum(rng.choice(xs) for _ in xs)/len(xs) for _ in range(10000))
 return dict(n=len(xs),mean=mean(xs),ci95=[samples[249],samples[9749]],bootstrap_seed=671,bootstrap_replicates=10000)

def row_summary(r):
 p=r['prompt_tokens'];fed=r['generated_tokens']-1
 rounds=0 if fed<512 else 1+(fed-512)//128
 assert r['cache_check_passed'] and r['eviction_rounds']==rounds
 assert all(n==p+fed-128*rounds for n in r['final_cache_tokens_per_layer'])
 layers=len(r['final_cache_tokens_per_layer'])
 assert len(r['events'])==rounds*layers
 for e in r['events']:
  assert e['prefix_tokens']==p and e['before_tokens']==p+512 and e['after_tokens']==p+384
  assert e['absolute_position'] in range(p+511,p+fed,128)
 ds=[d for e in r['events'] for d in e['diagnostics']]
 fitted=[d for d in ds if not d.get('skipped')]
 for d in fitted:
  assert d['fit_rows']>0 and d['validation_rows']>0
  assert math.isfinite(d['before']) and math.isfinite(d['final'])
  assert d['final']==(d['candidate'] if d['accepted'] else d['before'])
  if r['method']=='recent':assert bool(d['accepted'])==(math.isfinite(d['candidate']) and d['candidate']<d['before'])
 fs=r['future_errors']
 expected={i for i,e in enumerate(r['events']) if e['absolute_position']<p+fed-1}
 assert {f['event'] for f in fs}==expected and len(fs)==len(expected)
 for f in fs:
  e=r['events'][f['event']]
  assert f['layer']==e['layer'] and f['query_position']==e['absolute_position']+1
  assert all(math.isfinite(f[k]) for k in ['before','after','reference_energy'])
 finite=[d for d in fitted if math.isfinite(d['candidate'])]
 return dict(task=r['task'],unique_id=r['unique_id'],method=r['method'],outcome=outcome(r),
  generated_tokens=r['generated_tokens'],seconds=r['seconds'],peak_mib=r['peak_allocated_mib'],
  fitted=len(fitted),accepted=sum(d['accepted'] for d in fitted),skipped=len(ds)-len(fitted),
  rejected=sum(not d['accepted'] for d in fitted),nonfinite_candidates=len(fitted)-len(finite),
  validation_before=mean(d['before'] for d in fitted),validation_candidate_finite=mean(d['candidate'] for d in finite),
  validation_final=mean(d['final'] for d in fitted),next_events=len(fs),next_better=sum(f['after']<f['before'] for f in fs),
  next_before=mean(f['before'] for f in fs),next_after=mean(f['after'] for f in fs))

def aggregate(rows):
 counts=dict(collections.Counter(r['outcome'] for r in rows));fitted=sum(r['fitted'] for r in rows)
 nqe=sum(r['next_events'] for r in rows)
 return dict(n=len(rows),outcomes=counts,accuracy=counts.get('correct',0)/len(rows),
  generated_tokens=sum(r['generated_tokens'] for r in rows),total_seconds=sum(r['seconds'] for r in rows),
  peak_mib=max(r['peak_mib'] for r in rows),fitted=fitted,accepted=sum(r['accepted'] for r in rows),
  rejected=sum(r['rejected'] for r in rows),skipped=sum(r['skipped'] for r in rows),
  acceptance=sum(r['accepted'] for r in rows)/fitted if fitted else None,
  nonfinite_candidates=sum(r['nonfinite_candidates'] for r in rows),next_events=nqe,
  validation_before_question_mean=mean(r['validation_before'] for r in rows if r['fitted']),
  validation_final_question_mean=mean(r['validation_final'] for r in rows if r['fitted']),
  validation_before_head_event_mean=sum((r['validation_before'] or 0)*r['fitted'] for r in rows)/fitted if fitted else None,
  validation_final_head_event_mean=sum((r['validation_final'] or 0)*r['fitted'] for r in rows)/fitted if fitted else None,
  next_before_question_mean=mean(r['next_before'] for r in rows if r['next_events']),
  next_after_question_mean=mean(r['next_after'] for r in rows if r['next_events']),
  next_before_event_mean=sum((r['next_before'] or 0)*r['next_events'] for r in rows)/nqe if nqe else None,
  next_after_event_mean=sum((r['next_after'] or 0)*r['next_events'] for r in rows)/nqe if nqe else None,
  within_method_next_delta=paired(r['next_after']-r['next_before'] for r in rows if r['next_events']))

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',default='experiments/part_c/results/initial_r000-029');a=p.parse_args()
 run=ROOT/a.run;ref=CROOT/'reference_b';out=CROOT/'analysis_r000-029';out.mkdir(parents=True,exist_ok=True)
 config=json.loads((run/'config.json').read_text());bc=json.loads((ref/'config.json').read_text())
 expected=dict(thinking=True,decoding='sample',temperature=.6,top_p=.95,top_k=20,min_p=0.,seed=42,max_new_tokens=16384,
  dtype='float16',decode_max=512,decode_min=384,protected_recent=16,beacon_count=16,recent_count=16,ridge=.01,update_states=8,diagnostic_shadow_caches=True)
 for k,v in expected.items():assert config[k]==v and bc[k]==v,(k,config.get(k),bc.get(k))
 for c in [config,bc]:assert Path(c['model']).name==SNAPSHOT
 assert config['source']==bc['source'] and config['prompt_template']==bc['prompt_template']
 hashes=json.loads((run/'code_sha256.json').read_text());bh=json.loads((ref/'code_sha256.json').read_text())
 for k,v in hashes.items():assert v==bh[k]==EXPECTED[k],k
 tasks=json.loads((run/'tasks.json').read_text());bt=json.loads((ref/'tasks.json').read_text());assert tasks==bt and len(tasks)==30
 records=[json.loads(x) for x in (run/'records.jsonl').read_text().splitlines() if x.strip()]
 assert len(records)==60
 assert {(r['task'],r['method']) for r in records}=={(i,m) for i in range(30) for m in ['recent','beacon_always']}
 crows=[]
 for r in records:
  assert r['seed']==42+r['task'] and r['unique_id']==tasks[r['task']]['unique_id']
  r['_source']=run.name;crows.append(row_summary(r))
 bs=json.loads((ref/'value_compensation_summary.json').read_text());assert bs['completed_pairs']==30
 brows=[]
 for i in range(30):
  b=bs['rows'][str(i)]['beacon_validated'];assert b['unique_id']==tasks[i]['unique_id']
  brows.append(dict(task=i,unique_id=b['unique_id'],method='beacon_validated',outcome=b['outcome'],generated_tokens=b['generated_tokens'],seconds=b['seconds'],peak_mib=b['peak_allocated_mib'],fitted=b['fitted'],accepted=b['accepted'],rejected=b['fitted']-b['accepted'],skipped=b['skipped'],nonfinite_candidates=b['validation_nonfinite'],validation_before=b['validation_mse']['before'],validation_candidate_finite=b['validation_mse']['candidate'],validation_final=b['validation_mse']['final'],next_events=b['next_query_events'],next_better=b['next_query_better'],next_before=b['next_query_mse']['before'],next_after=b['next_query_mse']['after']))
 allrows=brows+crows;by={m:sorted([r for r in allrows if r['method']==m],key=lambda r:r['task']) for m in ['beacon_validated','recent','beacon_always']}
 summaries={m:aggregate(rs) for m,rs in by.items()};comparisons={}
 for m in ['recent','beacon_always']:
  pairs=list(zip(by[m],by['beacon_validated']))
  comparisons[m+'_minus_beacon_validated']=dict(accuracy_delta=paired(int(x['outcome']=='correct')-int(b['outcome']=='correct') for x,b in pairs),
   next_error_delta=paired(x['next_after']-b['next_after'] for x,b in pairs if x['next_events'] and b['next_events']),
   next_compensation_gain_delta=paired((x['next_after']-x['next_before'])-(b['next_after']-b['next_before']) for x,b in pairs if x['next_events'] and b['next_events']))
 result=dict(status='complete_C_main',methods=summaries,comparisons=comparisons,
  reference=json.loads((ref/'provenance.json').read_text()),source_sha256=hashes,
  hardware=dict(C=config.get('gpu'),B=bc.get('gpu')),limitations=[
  'Thirty development questions, one seed; exploratory descriptive comparison.',
  'B diagnostics come from its published per-question summary; omitted raw traces were not independently verified.',
  'Generation trajectories differ by method; events and query states are not paired across natural runs.',
  'Hardware differs between C and B; runtime is not a controlled method-speed comparison, and sampled trajectories can differ across hardware.',
  'Validation MSE is used to select updates; next-real-query MSE is the independent diagnostic.',
  'Review cases remain pending for the grading owner; no manual labels were created by C.'])
 (out/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 with (out/'per_question.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 lines=['# C ablation results','', 'C generated recent and beacon_always; beacon_validated is the pinned B reference. All rows 0–29 remain in the denominator.','',
 '|Method|Correct / 30|Acceptance|Skipped|Next-query MSE before (question mean)|After (question mean)|',
 '|---|---:|---:|---:|---:|---:|']
 for m,s in summaries.items():lines.append(f"|{m}|{s['outcomes'].get('correct',0)}/30|{s['accepted']}/{s['fitted']}|{s['skipped']}|{s['next_before_question_mean']:.6g}|{s['next_after_question_mean']:.6g}|")
 lines+=['','Paired differences are method minus beacon_validated. Intervals are question-level percentile bootstrap intervals (10,000 resamples, seed 671), not evidence of equivalence.','']
 for m,c in comparisons.items():lines.append('- '+m+': '+json.dumps(c))
 lines+=['','## Limits','']+['- '+x for x in result['limitations']]
 (CROOT/'reports/C_Ablation_Results.md').write_text(chr(10).join(lines)+chr(10))
 print(json.dumps(dict(methods=summaries,comparisons=comparisons),indent=2,allow_nan=False))

if __name__=='__main__':main()
