#!/bin/bash
# Login node, no GPU. Sequential stages (1-job-per-user QOS) on MATH-500 rows 30-59,
# rows fixed before any result on them was seen (no filtering by answers or difficulty):
#   1) Full / sample
#   2) OBCache 1024->768 / sample
# OBCache 512->384 on these rows was dropped from A's chain on 2026-12-07 (it never started);
# another group member runs it. The first version of this chain submitted Full as job 2627961;
# this version takes over that running job (FULL_JOB) instead of submitting Full again.
# Same settings as the rows 0-29 sampled baselines (chain_sample.sh). Each stage: wait,
# resume on time limit, then require all records and cache checks.
cd ~/nlpss-obcache; export PATH=/opt/mprov/cloack/slurm/current/bin:$PATH
FULL_JOB=${FULL_JOB:-}
ROWS=$(seq -s, 30 59)
COMMON=(MODEL_ID=Qwen/Qwen3-4B DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on ROWS=$ROWS)
log(){ echo "$(date '+%F %T') $*"; }
count(){ python3 -c "import json,sys;rs=[json.loads(x) for x in open(sys.argv[1]+'/records.jsonl') if x.strip()];print(len(rs),sum(bool(r.get('cache_check_passed')) for r in rs))" "$1" 2>/dev/null || echo "0 0"; }
clean(){ python3 - "$1/records.jsonl" <<'PY'
import json,sys
p=sys.argv[1]; good=[]
for line in open(p):
    try: json.loads(line); good.append(line if line.endswith("\n") else line+"\n")
    except Exception: print("dropping unparsable line")
open(p,"w").writelines(good)
PY
}
submit(){ while true; do o=$(env "$@" sbatch scripts/slurm_math500_baseline.sbatch 2>&1); log "sbatch: $o"
  j=$(echo "$o" | grep -oE "Submitted batch job [0-9]+" | grep -oE "[0-9]+$"); [ -n "$j" ] && { echo "$j" > logs/chain_current_job; return; }; sleep 300; done; }
stage(){ # name out expected existing_job(or -) env...
  name=$1; out=$2; expected=$3; existing=$4; shift 4
  if [ "$existing" != "-" ]; then
    log "stage $name: taking over running job $existing -> $out"; echo "$existing" > logs/chain_current_job
  else
    [ -e "$out/records.jsonl" ] && { log "STOP: $out already exists"; exit 1; }
    log "stage $name: submit -> $out"; submit OUT="$out" "$@"
  fi
  for attempt in 1 2 3 4 5; do
    job=$(cat logs/chain_current_job)
    while squeue -h -j "$job" 2>/dev/null | grep -q .; do sleep 300; done; sleep 30
    st=$(sacct -n -X -j "$job" -o State | tr -d ' ' | head -1); read n ok < <(count "$out")
    log "stage $name job $job ended: $st; records $n/$expected, cache_ok $ok"
    if [ "$n" -ge "$expected" ]; then
      [ "$ok" -eq "$n" ] || { log "STOP: cache check failed in $name"; exit 1; }
      return 0; fi
    case "$st" in TIMEOUT|PREEMPTED|NODE_FAIL|CANCELLED*) ;; *) log "STOP: $name ended $st with incomplete records"; exit 1;; esac
    clean "$out"; log "resuming $name"; submit OUT="$out" "$@" RESUME=1
  done; log "STOP: too many resumes in $name"; exit 1; }
log "chain started"
stage full     results/q4b_sample_full_r030-059          30 "${FULL_JOB:--}" "${COMMON[@]}" DECODE_MAX=512  DECODE_MIN=384 METHODS=full
stage ob1024   results/q4b_sample_obcache_b1024_r030-059 30 -                  "${COMMON[@]}" DECODE_MAX=1024 DECODE_MIN=768 METHODS=obcache
log "CHAIN_DONE"
