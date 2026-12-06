#!/bin/bash
# Runs on the login node (no GPU). Waits for the dev Full job; resumes it on
# time-limit; if all 30 records exist and every cache check passed, submits
# OBCache 512->384 on the same 30 rows (resuming that too on time-limit).
cd ~/nlpss-obcache
source /etc/profile >/dev/null 2>&1
export PATH=/opt/mprov/cloack/slurm/current/bin:$PATH
FULL_OUT=results/q4b_dev_r000-029_full
OB_OUT=results/q4b_dev_r000-029_obcache_b512
log(){ echo "$(date '+%F %T') $*"; }
wait_job(){ while squeue -h -j "$1" 2>/dev/null | grep -q .; do sleep 300; done; sleep 30; sacct -n -X -j "$1" -o State | tr -d ' ' | head -1; }
# Drops a half-written final line (job killed mid-write) so --resume can parse the file.
clean(){ python3 - "$1/records.jsonl" <<'PY'
import json,sys
p=sys.argv[1]; good=[]
for line in open(p):
    try: json.loads(line); good.append(line if line.endswith("\n") else line+"\n")
    except Exception: print("dropping unparsable line")
open(p,"w").writelines(good)
PY
}
# Prints "<records> <cache_ok>" for an output directory.
count(){ python3 -c "
import json,sys
rs=[json.loads(x) for x in open(sys.argv[1]+'/records.jsonl') if x.strip()]
print(len(rs),sum(bool(r.get('cache_check_passed')) for r in rs))" "$1" 2>/dev/null || echo "0 0"; }
submit(){ # submit, retrying while the 1-job-per-user limit is hit
  while true; do
    out=$(env "$@" sbatch scripts/slurm_math500_baseline.sbatch 2>&1); log "sbatch: $out"
    id=$(echo "$out" | grep -oE "Submitted batch job [0-9]+" | grep -oE "[0-9]+$")
    [ -n "$id" ] && { echo "$id" > logs/chain_current_job; return; }
    sleep 300
  done; }
run_until_done(){ # $1=jobid $2=out, rest=env for resubmission
  job=$1; out=$2; shift 2
  for attempt in 1 2 3 4; do
    st=$(wait_job "$job"); read n ok < <(count "$out"); log "job $job ended: $st; records $n/30, cache_ok $ok"
    [ "$n" -ge 30 ] && return 0
    case "$st" in TIMEOUT|PREEMPTED|NODE_FAIL|CANCELLED*) ;; *) log "STOP: job $job ended $st with incomplete records"; return 1;; esac
    clean "$out"; submit "$@" RESUME=1; job=$(cat logs/chain_current_job); log "resumed as job $job"
  done; log "STOP: too many resume attempts"; return 1; }

log "chain started; waiting for Full job 2558917"
COMMON="TASKS=30 OFFSET=0 MAX_NEW=16384"
run_until_done 2558917 $FULL_OUT OUT=$FULL_OUT $COMMON METHODS=full || exit 1
read n ok < <(count $FULL_OUT)
if [ "$n" -ne 30 ] || [ "$ok" -ne 30 ]; then log "STOP: Full checks failed ($n records, $ok cache_ok); OBCache not submitted"; exit 1; fi
log "Full OK; submitting OBCache 512->384"
submit OUT=$OB_OUT $COMMON METHODS=obcache DECODE_MAX=512 DECODE_MIN=384
run_until_done "$(cat logs/chain_current_job)" $OB_OUT OUT=$OB_OUT $COMMON METHODS=obcache DECODE_MAX=512 DECODE_MIN=384 || exit 1
log "CHAIN_DONE"
