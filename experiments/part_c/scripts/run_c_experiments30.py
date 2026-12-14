"""C-only initial launcher: 30 questions, original rows 0-29 (plus smoke mode).
Use the cs671 virtual environment. Main requires a successful smoke check.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
CROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = '1cfa9a7208912126459214e8b04321603b3df60c'
EXPECTED = {
 'kvpress/presses/beacon_obcache_press.py':'281249bab85fd9cf17e2e7ad4faa171fa098e541b761ffb6f3cfecc57b0c5646',
 'evaluation/math500_grading.py':'b6f706dca34d75e5595829499a7b6d47c9876211ffaa5a59e4f42dedf70c531d',
 'scripts/run_beacon_math500.py':'889dbe3cdc95e1defdaaabca77eb06c9d0fb9a6aa14771df31e462bcda63b6bb',
 'data/math500/test.jsonl':'35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132',
}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--phase',choices=['smoke','main'],required=True)
 p.add_argument('--model',type=Path,required=True)
 p.add_argument('--allow-shared-gpu',action='store_true',help='Only after the user authorizes sharing the GPU')
 a=p.parse_args()
 model=a.model.absolute()
 if model.name != SNAPSHOT or not (model/'config.json').is_file():
  raise SystemExit('Supply the verified team model snapshot directory.')
 provenance=json.loads((model/'model_provenance.json').read_text())
 assert provenance['verified'] and provenance['revision']==SNAPSHOT
 for name,size,kind,digest in provenance['files']:assert (model/name).stat().st_size==size
 for name,digest in EXPECTED.items():
  actual=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
  if actual != digest: raise SystemExit('Source/data differs from audited baseline: '+name)
 os.environ.update(PYTHONPATH=str(ROOT),TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',SLURM_CPUS_PER_TASK='4')
 output=CROOT/'results'/('smoke' if a.phase=='smoke' else 'initial_r000-029')
 output.mkdir(parents=True,exist_ok=True)
 lock=(CROOT/'results/.runner.lock').open('a')
 try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError: raise SystemExit('Another C runner holds the lock.')
 if not a.allow_shared_gpu:
  util=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True)
  jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
  if any(int(x.strip())>20 for x in util.splitlines() if x.strip()) or jobs.strip():
   raise SystemExit('GPU occupied; no experiment started. Wait for it to be free or obtain sharing authorization.')
 checks=CROOT/'provenance'
 checks.mkdir(parents=True,exist_ok=True)
 def run(cmd):
  print('RUN',json.dumps([str(x) for x in cmd]),flush=True)
  subprocess.run([str(x) for x in cmd],cwd=ROOT,check=True)
 previous=json.loads((checks/'c_probes.json').read_text()) if (checks/'c_probes.json').exists() else {}
 if previous.get('status')!='passed' or previous.get('source_sha256')!=EXPECTED['kvpress/presses/beacon_obcache_press.py'] or not (checks/'existing/checks.json').exists():
  run([sys.executable,'scripts/check_beacon_obcache.py',checks/'existing'])
  run([sys.executable,'experiments/part_c/scripts/check_c_probes.py','--output',checks/'c_probes.json'])
 if a.phase=='main':
  run([sys.executable,'scripts/check_run.py',CROOT/'results/smoke','--rows','0,3'])
 cmd=[sys.executable,'scripts/run_beacon_math500.py','--model',str(model),
  '--methods','recent','beacon_always','--decoding','sample','--temperature','0.6',
  '--top-p','0.95','--top-k','20','--min-p','0','--seed','42',
  '--thinking','on','--max-new-tokens','16384','--decode-max','512','--decode-min','384',
  '--protected-recent','16','--beacon-count','16','--recent-count','16','--ridge','0.01',
  '--update-states','8','--device','cuda:0','--dtype','float16','--resume',
  '--output',str(output)]
 cmd += ['--rows','0,3'] if a.phase=='smoke' else ['--offset','0','--tasks','30']
 manifest=dict(phase=a.phase,started_at=time.time(),command=cmd,source_sha256=EXPECTED,
  model_snapshot=SNAPSHOT,shared_gpu_authorized=a.allow_shared_gpu,
  scope='C only; B validated results reused; independent generation trajectories')
 # Keep each attempt, including resumed attempts, as a separate audit record.
 manifest_path=output/('launch_'+str(time.time_ns())+'.json')
 manifest_path.write_text(json.dumps(manifest,indent=2))
 run(cmd)
 run([sys.executable,'scripts/check_run.py',output,'--rows','0,3' if a.phase=='smoke' else '0-29'])
 print('C_PHASE_FINISHED',a.phase,flush=True)

if __name__=='__main__': main()
