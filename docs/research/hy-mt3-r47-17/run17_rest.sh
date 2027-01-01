#!/usr/bin/env bash
# Wait for A85 DONE, then run A86 (interference) and A87 (rollback) as two parallel workers, then A88 (G17).
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
py=~/venvs/mt-r39-dense-r1/bin/python
until grep -q "A85 DONE" patch17.log 2>/dev/null || grep -q Traceback fits_worker.out 2>/dev/null; do sleep 15; done
grep -q "A85 DONE" patch17.log || { echo "A85 failed"; exit 1; }
( nice -n 10 "$py" patch17.py interf > interf_worker.out 2>&1; echo "interf exit $?" ) &
( nice -n 10 "$py" patch17.py roll   > roll_worker.out   2>&1; echo "roll exit $?" ) &
wait
grep -q "A86 DONE" patch17.log && grep -q "A87 DONE" patch17.log || { echo "A86/A87 incomplete"; tail -5 interf_worker.out roll_worker.out; exit 1; }
"$py" patch17.py compose > compose_worker.out 2>&1
echo "A88 exit $?"
