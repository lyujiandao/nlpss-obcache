"""C100: preserve C30; validate and combine rows 0-99 against pinned B100."""
import sys,json,hashlib,csv,collections,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
CROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.part_c.scripts.analyze_c_results import row_summary,aggregate,paired,mean
from experiments.part_c.scripts.run_c_experiments30 import EXPECTED,SNAPSHOT
BASE=CROOT;OLD=BASE/'results/initial_r000-029';NEW=BASE/'results/extension_r030-099';REF=BASE/'reference_b100';OUT=BASE/'analysis_r000-099'
METHODS=['recent','beacon_always']
def read(p):return json.loads(p.read_text())
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def preflight():
 for f,h in EXPECTED.items():assert digest(ROOT/f)==h,('production changed',f)
 original=read(OLD/'config.json');bc=read(REF/'config.json')
 for k in ['thinking','decoding','temperature','top_p','top_k','min_p','seed','max_new_tokens','dtype','decode_max','decode_min','protected_recent','beacon_count','recent_count','ridge','update_states','diagnostic_shadow_caches','source','prompt_template','seed_scheme','torch','transformers','math_verify']:
  assert original[k]==bc[k],('B config mismatch',k)
 assert Path(original['model']).name==Path(bc['model']).name==SNAPSHOT
 assert read(OLD/'code_sha256.json')==read(REF/'code_sha256.json')
 prov=read(REF/'provenance.json')
 for f in prov['files']:assert digest(REF/f['file'])==f['sha256']
 tasks=[json.loads(x) for x in (ROOT/'data/math500/test.jsonl').read_text().splitlines()][:100]
 assert read(OLD/'tasks.json')==tasks[:30]
 b=read(REF/'summary_100.json');assert b['missing_rows']==[] and b['cumulative']['pairs']==100
 assert set(b['rows'])==set(map(str,range(100)))
 for i in range(100):
  r=b['rows'][str(i)]['beacon_validated'];assert r['unique_id']==tasks[i]['unique_id'] and r['seed']==42+i
 assert read(BASE/'provenance/c_probes.json')['status']=='passed'
 assert read(BASE/'analysis_r000-029/analysis.json')['status']=='complete_C_main'
 # Preserve historical hash keys while locating the relocated files.
 freeze={name:digest(path) for name,path in {'results/part_c/main/records.jsonl': OLD/'records.jsonl', 'results/part_c/main/tasks.json': OLD/'tasks.json', 'results/part_c/main/config.json': OLD/'config.json', 'results/part_c/main/code_sha256.json': OLD/'code_sha256.json', 'results/part_c/analysis/analysis.json': BASE/'analysis_r000-029/analysis.json', 'reports/C_Ablation_Results.md': BASE/'reports/C_Ablation_Results.md'}.items()}
 frozen=BASE/'provenance/initial_results_sha256.json'
 if frozen.exists():assert read(frozen)==freeze,'Original C30 artifacts changed'
 else:frozen.write_text(json.dumps(freeze,indent=2))
 return tasks,b,original

def bsummary(rows):
 fits=sum(r['fitted'] for r in rows);q=[r['next_query_mse'] for r in rows if r['next_query_mse'] is not None]
 return dict(n=len(rows),outcomes=dict(collections.Counter(r['outcome'] for r in rows)),accuracy=sum(r['outcome']=='correct' for r in rows)/len(rows),fitted=fits,accepted=sum(r['accepted'] for r in rows),acceptance=sum(r['accepted'] for r in rows)/fits if fits else None,skipped=sum(r['skipped'] for r in rows),next_before_question_mean=mean(r['before'] for r in q),next_after_question_mean=mean(r['after'] for r in q),within_method_next_delta=paired(r['after']-r['before'] for r in q))
def main():
 tasks,b,old=preflight()
 if '--preflight' in sys.argv:print('C100_PREFLIGHT_PASSED: frozen production, B100, C30 and row identities');return
 cfg=read(NEW/'config.json');allowed={'tasks','offset','rows','row_ids','output','resume'}
 assert set(cfg)==set(old)
 assert not [(k,old[k],cfg[k]) for k in old if k not in allowed and old[k]!=cfg[k]],'C configuration changed beyond dataset range/output'
 assert cfg['row_ids']==list(range(30,100)) and cfg['tasks']==70 and cfg['offset']==30
 assert read(NEW/'code_sha256.json')==read(OLD/'code_sha256.json')
 assert read(NEW/'tasks.json')==tasks[30:100]
 rows=[];seen=set()
 for path,ids in [(OLD,range(30)),(NEW,range(30,100))]:
  count=0
  with (path/'records.jsonl').open() as f:
   for line in f:
    if not line.strip():continue
    r=json.loads(line);i=r['task'];m=r['method'];key=(i,m)
    assert i in ids and m in METHODS and key not in seen
    assert r['seed']==42+i and r['unique_id']==tasks[i]['unique_id']
    s=row_summary(r)
    if m=='beacon_always':
     for e in r['events']:
      for d in e['diagnostics']:
       if not d.get('skipped'):assert bool(d['accepted'])==math.isfinite(d['candidate'])
    s['source']=str(path.relative_to(ROOT));rows.append(s);seen.add(key);count+=1
  assert count==2*len(ids),(path,count)
 assert seen=={(i,m) for i in range(100) for m in METHODS}
 periods={}
 for name,ids in [('all100',range(100)),('original30',range(30)),('new70',range(30,100))]:
  by={m:sorted([r for r in rows if r['method']==m and r['task'] in ids],key=lambda r:r['task']) for m in METHODS}
  br=[b['rows'][str(i)]['beacon_validated'] for i in ids]
  summaries={m:aggregate(rs) for m,rs in by.items()};summaries['beacon_validated']=bsummary(br)
  comparisons={}
  for m in METHODS:
   pairs=list(zip(by[m],br));assert all(x['unique_id']==y['unique_id'] for x,y in pairs)
   q=[(x,y['next_query_mse']) for x,y in pairs if x['next_events'] and y['next_query_mse'] is not None]
   comparisons[m+'_minus_beacon_validated']=dict(accuracy_delta=paired(int(x['outcome']=='correct')-int(y['outcome']=='correct') for x,y in pairs),next_error_delta=paired(x['next_after']-y['after'] for x,y in q),next_compensation_gain_delta=paired((x['next_after']-x['next_before'])-(y['after']-y['before']) for x,y in q))
  periods[name]=dict(methods=summaries,comparisons=comparisons)
 result=dict(status='complete_C_100',total_c_records=200,new_c_records=140,rows=list(range(100)),periods=periods,reference=read(REF/'provenance.json'),source_sha256=read(OLD/'code_sha256.json'),original_sha256=read(BASE/'provenance/initial_results_sha256.json'),limitations=['100 fixed contiguous questions; one seed per question; original30 and new70 reported separately.','B per-question summaries are published results; omitted raw B diagnostic traces were not independently verified.','B and C use different GPUs; do not infer controlled speed differences or exact cross-GPU reproducibility.','Natural trajectories differ by method; align by question, not by eviction events.','No grading labels, algorithm parameters, or generation limits changed.','100-question summary is only complete after all 200 C records and their cache/diagnostic checks pass.'])
 OUT.mkdir(exist_ok=True)
 with (OUT/'per_question_c.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 lines=['# C ablations: 100 questions','', 'C30 is reused unchanged; only rows 30-99 were generated in this extension. B100 is the pinned published reference.','']
 for name,p in periods.items():
  lines += ['## '+name,'','| Method | Correct / n | Accuracy | Accepted / fitted | Next MSE before | Next MSE after |','|---|---:|---:|---:|---:|---:|']
  for m,s in p['methods'].items():lines.append(f"| {m} | {s['outcomes'].get('correct',0)} / {s['n']} | {s['accuracy']:.2%} | {s['accepted']} / {s['fitted']} | {s['next_before_question_mean']:.8g} | {s['next_after_question_mean']:.8g} |")
  lines += ['', 'Question-level paired bootstrap: 10,000 resamples, seed 671.']
  for m,c in p['comparisons'].items():lines.append('- '+m+': '+json.dumps(c))
  lines.append('')
 lines += ['## Limits','']+['- '+x for x in result['limitations']]
 (BASE/'reports/C_Ablation_100_Results.md').write_text(chr(10).join(lines)+chr(10))
 tmp=OUT/'analysis.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(OUT/'analysis.json')
 print(json.dumps(result['periods']['all100'],indent=2,allow_nan=False));print('C100_ANALYSIS_VERIFIED')
if __name__=='__main__':main()
