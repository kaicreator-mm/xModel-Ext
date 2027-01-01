#!/usr/bin/env bash
# R47.18 runner: A89 dev lock + A91 stress lock -> A90 D18 generation || A92 stress generation (two workers) -> score18.py
# usage: run18.sh <methods comma-separated>   (run after R47.17 is DONE or SKIPPED so the method list is final)
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py=~/venvs/mt-r39-dense-r1/bin/python
M=${1:-base,retrieval,L31_s47,L16_s47,readout_s47}
exec 9>gen.lock; flock -n 9 || { echo "another runner holds the lock" >&2; exit 2; }
filt() { grep -v -E 'Warning|rope_parameters|Loading weights|clean_up_tokenization|past_key_values|return forward_call'; }
[ -f dev_lock.json ]    || python3 -I dev18.py ~/.cache/mt-pruning/r468-v1/dev900.jsonl | tee -a locks.log
[ -f stress_lock.json ] || python3 -I stress18.py | tee -a locks.log
"$py" -c "import json; d=json.load(open('dev_lock.json')); json.dump([it for it in d['items'] if it['split']=='D18'], open('d18_items.json','w'), ensure_ascii=False, indent=1)"
( [ -f d18.jsonl ]    || nice -n 15 "$py" eval18.py d18_items.json d18.jsonl auto "$M" 2>&1 | filt > d18.log; echo "d18 exit $?" ) &
( [ -f stress.jsonl ] || nice -n 15 "$py" eval18.py stress_lock.json stress.jsonl 22 "$M" 2>&1 | filt > stress.log; echo "stress exit $?" ) &
wait
tail -n 2 d18.log; tail -n 2 stress.log
"$py" score18.py "$M" 2>/dev/null | head -40
