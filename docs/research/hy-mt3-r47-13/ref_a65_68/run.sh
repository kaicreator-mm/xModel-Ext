#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py=~/venvs/mt-r39-dense-r1/bin/python
exec 9>agent.lock
flock -n 9 || exit 2
if curl -s --max-time 1 http://127.0.0.1:18477/health >/dev/null; then echo "port occupied" >&2; exit 3; fi
nice -n 15 bash server.sh >server.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..60};do
    kill -0 "$pid"
    if curl -fs --max-time 2 http://127.0.0.1:18477/health >/dev/null;then break;fi
    sleep 1
done
nice -n 15 "$py" -u agent.py | tee -a agent.log
"$py" score.py | tee results.txt

