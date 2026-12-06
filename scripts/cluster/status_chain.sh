#!/bin/bash
# Latest chain log plus result lines of the job the chain is currently on.
cd ~/nlpss-obcache
cat "$(ls -t logs/chain_*.log | head -1)"
j=$(cat logs/chain_current_job 2>/dev/null)
logs/progress.sh "$j" | sed "s/^/job$j: /"
