#!/bin/bash
set -eu
umask 077
cd ~/.cache/mt-pruning/r4610-v1
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
py="$HOME/venvs/mt-r39-dense-r1/bin/python"
while systemctl --user is-active --quiet mt4610-panel; do sleep 10; done
sha256sum -c phase2.sha --quiet
"$py" -Bu review10.py 800
"$py" -Bu resume10.py run
"$py" -Bu stage3200.py 3200
"$py" -Bu review10.py 3200

