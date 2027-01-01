#!/usr/bin/env bash
# R47.16 runner: A81 pairs -> A82 necessity -> A83 sufficiency -> A84 sites (sequential; each step skips if its output exists).
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py=~/venvs/mt-r39-dense-r1/bin/python
exec 9>patch.lock; flock -n 9 || { echo "another runner holds the lock" >&2; exit 2; }
filt() { grep -v -E 'Warning|rope_parameters|Loading weights|clean_up_tokenization|past_key_values|return forward_call'; }
[ -f pairs.json ]      || nice -n 15 "$py" patch16.py pairs   2>&1 | filt | tee -a pairs.log
[ -f loss_map.json ]   || nice -n 15 "$py" patch16.py necess  2>&1 | filt | tee -a necess.log
[ -f rescue_map.json ] || nice -n 15 "$py" patch16.py suffic  2>&1 | filt | tee -a suffic.log
[ -f sites.json ]      || nice -n 15 "$py" patch16.py sites   2>&1 | filt | tee -a sites.log
tail -2 sites.log
