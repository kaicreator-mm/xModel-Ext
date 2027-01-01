#!/usr/bin/env bash
# R47.15 runner (A79/A80 generation): manifest -> smoke -> retrieval index -> controls (A79) || arms (A80), two low-priority
# CPU workers, 4 threads each -> score15.py. Idempotent: existing batch files are skipped, never appended to.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py=~/venvs/mt-r39-dense-r1/bin/python
exec 9>gen.lock; flock -n 9 || { echo "another runner holds the lock" >&2; exit 2; }
"$py" manifest15.py
if [ ! -f smoke/smoke.json ]; then rm -rf smoke; mkdir -p smoke; ( cd smoke && nice -n 15 "$py" ../eval15.py smoke ) 2>&1 | grep -v -E 'Warning|rope_parameters|Loading weights|clean_up_tokenization|past_key_values|return forward_call' | tee smoke.log
  grep -q '"smoke": "PASS"' smoke.log || { echo "smoke failed; smoke.log kept" >&2; exit 6; }; fi
[ -f retrieval_index.json ] || "$py" eval15.py retrieval_index 2>/dev/null | tail -1
( nice -n 15 "$py" eval15.py controls all 2>&1 | grep -v -E 'Warning|rope_parameters|Loading weights|clean_up_tokenization|past_key_values|return forward_call' > controls.log; echo "controls exit $?" ) &
( nice -n 15 "$py" eval15.py arms all 2>&1 | grep -v -E 'Warning|rope_parameters|Loading weights|clean_up_tokenization|past_key_values|return forward_call' > arms.log; echo "arms exit $?" ) &
wait
tail -3 controls.log arms.log
"$py" score15.py 2>/dev/null | head -60
