#!/bin/bash
# Login node, no GPU. Runs scripts/slurm_kl_replay.sbatch for one share of rows and resubmits with
# RESUME=1 after a 4 h time limit until every row has a record (finished rows are never redone).
# Usage (from anywhere; run with nohup so it survives logout):
#   nohup bash scripts/cluster/chain_kl_replay.sh results/q4b_kl_replay_part1 "1,5,7" > logs/chain_kl_part1.log 2>&1 &
# Each person runs their own share on their own account (1 job per user); merge with scripts/merge_kl_replay.py.
OUT=${1:?OUT}; ROWS=${2:?ROWS}
cd ~/nlpss-obcache; export PATH=/opt/mprov/cloack/slurm/current/bin:$PATH
expected=$(echo "$ROWS" | tr ',' '\n' | grep -c .)
jobfile=logs/chain_kl_$(basename "$OUT").job
log(){ echo "$(date '+%F %T') $*"; }
count(){ python3 -c "import json,sys;rs=[json.loads(x) for x in open(sys.argv[1]+'/records.jsonl') if x.strip()];print(len(rs),sum(bool(r.get('checks_passed')) for r in rs))" "$1" 2>/dev/null || echo "0 0"; }
clean(){ python3 - "$1/records.jsonl" <<'PY'
import json,sys
p=sys.argv[1]; good=[]
try: lines=open(p).readlines()
except FileNotFoundError: sys.exit()
for line in lines:
    try: json.loads(line); good.append(line if line.endswith("\n") else line+"\n")
    except Exception: print("dropping unparsable line")
open(p,"w").writelines(good)
PY
}
submit(){ while true; do o=$(env "$@" sbatch scripts/slurm_kl_replay.sbatch 2>&1); log "sbatch: $o"
  j=$(echo "$o" | grep -oE "Submitted batch job [0-9]+" | grep -oE "[0-9]+$"); [ -n "$j" ] && { echo "$j" > "$jobfile"; return; }; sleep 300; done; }
[ -e "$OUT/records.jsonl" ] && { log "STOP: $OUT already exists (resume it by hand with RESUME=1)"; exit 1; }
log "chain started: $OUT, $expected rows"
submit OUT="$OUT" ROWS="$ROWS"
for attempt in 1 2 3 4 5 6; do
  job=$(cat "$jobfile")
  while squeue -h -j "$job" 2>/dev/null | grep -q .; do sleep 300; done; sleep 30
  st=$(sacct -n -X -j "$job" -o State | tr -d ' ' | head -1); read n ok < <(count "$OUT")
  log "job $job ended: $st; records $n/$expected, checks_passed $ok"
  if [ "$n" -ge "$expected" ]; then
    [ "$ok" -eq "$n" ] || log "NOTE: some rows failed checks; inspect records.jsonl"
    log "CHAIN_DONE"; exit 0; fi
  case "$st" in TIMEOUT|PREEMPTED|NODE_FAIL|CANCELLED*) ;; *) log "STOP: ended $st with incomplete records"; exit 1;; esac
  clean "$OUT"; log "resuming"; submit OUT="$OUT" ROWS="$ROWS" RESUME=1
done
log "STOP: too many resumes"; exit 1
