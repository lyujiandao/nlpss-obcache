#!/bin/bash
# usage: progress.sh JOBID  -> prints state, then key log lines
st=$(squeue -h -j "$1" -o %T 2>/dev/null)
[ -z "$st" ] && st=$(sacct -n -X -j "$1" -o State 2>/dev/null | tr -d ' ')
echo "STATE $st"
f=$(ls ~/nlpss-obcache/logs/*-"$1".out 2>/dev/null | head -1)
[ -n "$f" ] && grep -E "^[0-9]+ (full|obcache|recent|beacon)|Traceback|Error|WARNING|CANCELLED|DUE TO|OutOfMemory" "$f" | grep -v BILLING
exit 0
