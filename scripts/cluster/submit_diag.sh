cd ~/nlpss-obcache || exit 1
export PATH=/opt/mprov/cloack/slurm/current/bin:$PATH
[ -n "$(squeue -h -u ean6)" ] && { echo "queue not empty, abort"; squeue -u ean6; exit 1; }
[ -e results/q4b_diag_level5_sample_full_obcache_b512/records.jsonl ] && { echo "output exists, abort"; exit 1; }
COMMON=(ROWS=1,9,11,12,15,22,23,24,25,26 DECODING=sample SEED=42 MAX_NEW=16384 DECODE_MAX=512 DECODE_MIN=384 "METHODS=full obcache")
o=$(env "${COMMON[@]}" OUT=results/q4b_diag_level5_sample_full_obcache_b512 sbatch --job-name=diag-sample scripts/slurm_math500_baseline.sbatch 2>&1); echo "$o"
job=$(echo "$o" | grep -oE "Submitted batch job [0-9]+" | grep -oE "[0-9]+$") || exit 1
echo "$job" > logs/chain_current_job
setsid nohup bash logs/chain_resume.sh "$job" results/q4b_diag_level5_sample_full_obcache_b512 20 "${COMMON[@]}" > logs/chain_$job.log 2>&1 < /dev/null &
sleep 2; cat logs/chain_$job.log; squeue -u ean6
