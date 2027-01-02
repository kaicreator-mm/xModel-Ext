#!/bin/bash
set -eu
cd ~/.cache/mt-pruning/r4610-v1
umask 077
exec >>next.log 2>&1
echo "WAITING for G03 G04"; date
/usr/bin/flock -x gpu.lock /bin/true
sha256sum --quiet -c launch.sha
python3 - <<'PY'
from plan import *
import math
s=read(ROOT/'queue.json')
verify(ROOT/'approved/report.json',s['approval'])
for name,q in [('G01','Q04'),('G02','Q07')]:
 verify(ROOT/name/'pilot/reviewed_augmented.json',s['mix_schedule'])
 verify(ROOT/name/'fit_tokens.jsonl',read(ROOT/'approved/report.json')[q])
for name in ['G03','G04']:
 o=ROOT/name/'pilot/out'
 if not (o/'paused').exists():print('prior arm incomplete, separate followup required:',name);continue
 assert (o/'paused').read_text()=='800'
 rows=lines(o/'steps.jsonl')
 assert len(rows)==800 and all(x['step']==i and math.isfinite(x['loss']) for i,x in enumerate(rows,1))
PY
date
exec /bin/bash start.sh G01 G02
