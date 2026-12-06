#!/bin/bash
# usage: chain_resume.sh JOBID OUT EXPECTED_RECORDS NAME=VALUE...   (login node, no GPU)
# Waits for JOBID; if it hit the time limit with records missing, resubmits the
# same sbatch with RESUME=1 (up to 4 times). Logs to logs/chain_<JOBID>.log.
cd ~/nlpss-obcache; export PATH=/opt/mprov/cloack/slurm/current/bin:$PATH
job=$1; out=$2; expected=$3; shift 3
log(){ echo "$(date '+%F %T') $*"; }
count(){ python3 -c "import json,sys;rs=[json.loads(x) for x in open(sys.argv[1]+'/records.jsonl') if x.strip()];print(len(rs),sum(bool(r.get('cache_check_passed')) for r in rs))" "$out" 2>/dev/null || echo "0 0"; }
log "watching job $job -> $out (expect $expected records)"
for attempt in 1 2 3 4 5; do
  while squeue -h -j "$job" 2>/dev/null | grep -q .; do sleep 300; done; sleep 30
  st=$(sacct -n -X -j "$job" -o State | tr -d ' ' | head -1); read n ok < <(count)
  log "job $job ended: $st; records $n/$expected, cache_ok $ok"
  [ "$n" -ge "$expected" ] && { log "CHAIN_DONE"; exit 0; }
  case "$st" in TIMEOUT|PREEMPTED|NODE_FAIL|CANCELLED*) ;; *) log "STOP: ended $st with incomplete records"; exit 1;; esac
  python3 - "$out/records.jsonl" <<'PY'
import json,sys
p=sys.argv[1]; good=[]
for line in open(p):
    try: json.loads(line); good.append(line if line.endswith("\n") else line+"\n")
    except Exception: print("dropping unparsable line")
open(p,"w").writelines(good)
PY
  while true; do o=$(env "$@" RESUME=1 OUT="$out" sbatch scripts/slurm_math500_baseline.sbatch 2>&1); log "sbatch: $o"
    job=$(echo "$o" | grep -oE "[0-9]+$"); echo "$o" | grep -q "Submitted" && break; sleep 300; done
  echo "$job" > logs/chain_current_job
done
log "STOP: too many resume attempts"
