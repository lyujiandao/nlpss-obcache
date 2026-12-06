#!/bin/bash
# Login node, no GPU. Three sequential stages (1-job-per-user QOS):
#   1) Full / sample, 20 dev rows not in the diagnostic subset
#   2) OBCache 512->384 / sample, same 20 rows
#   3) OBCache 1024->768 / sample, all 30 dev rows
# Each stage: submit, wait, resume on time limit, then require all records and cache checks.
cd ~/nlpss-obcache; export PATH=/opt/mprov/cloack/slurm/current/bin:$PATH
REST=0,2,3,4,5,6,7,8,10,13,14,16,17,18,19,20,21,27,28,29
ALL=$(seq -s, 0 29)
COMMON=(DECODING=sample SEED=42 MAX_NEW=16384 THINKING=on)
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
stage(){ # name out expected env...
  name=$1; out=$2; expected=$3; shift 3
  [ -e "$out/records.jsonl" ] && { log "STOP: $out already exists"; exit 1; }
  log "stage $name: submit -> $out"; submit OUT="$out" "$@"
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
stage full512rest results/q4b_dev_sample_full_rest20 20 "${COMMON[@]}" ROWS=$REST DECODE_MAX=512 DECODE_MIN=384 METHODS=full
stage ob512rest results/q4b_dev_sample_obcache_b512_rest20 20 "${COMMON[@]}" ROWS=$REST DECODE_MAX=512 DECODE_MIN=384 METHODS=obcache
stage ob1024all results/q4b_dev_sample_obcache_b1024_all30 30 "${COMMON[@]}" ROWS=$ALL DECODE_MAX=1024 DECODE_MIN=768 METHODS=obcache
log "CHAIN_DONE"
