#!/usr/bin/env bash
# R47.19 runner: A93 baseline binding -> A94 D19 systems (hooks phase || LoRA merge phase) -> A95 cost -> A96 (G19)
# usage: run19.sh <hooks methods> <R47_CANDIDATES (empty when G18 froze none)>
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py=~/venvs/mt-r39-dense-r1/bin/python
HOOKM=${1:-base,retrieval}
export R47_CANDIDATES=${2:-}
exec 9>gen.lock; flock -n 9 || { echo "another runner holds the lock" >&2; exit 2; }
filt() { grep -v -E 'Warning|rope_parameters|Loading weights|clean_up_tokenization|past_key_values|return forward_call'; }
[ -f baseline.json ] || "$py" a93_baseline.py 2>&1 | tail -20 | tee -a a93.log
ADP=$("$py" -c "import json,os;b=json.load(open('baseline.json'));print(os.path.expanduser('~/.cache/mt-pruning')+'/'+b['bound']['path']+'/adapter')")
"$py" -c "import json; d=json.load(open('../a89_92/dev_lock.json')); json.dump([it for it in d['items'] if it['split']=='D19'], open('d19_items.json','w'), ensure_ascii=False, indent=1)"
"$py" - <<'PY'
import json, hashlib
from pathlib import Path
dev=json.load(open('../a89_92/dev_lock.json')); held={it['dev_id'] for it in dev['items']}
pool=[json.loads(l) for l in open(Path.home()/'.cache/mt-pruning/r468-v1/dev900.jsonl') if l.strip()]
pool=[d for d in pool if d['direction']=='my-zh' and d['id'] not in held]
pool.sort(key=lambda d: hashlib.sha256(f'R47-cost32|{d["id"]}'.encode()).hexdigest())
json.dump(dict(task='A95', note='32 fixed independent sentences from the selection pool (dev900 my-zh minus D18/D19), sha256(salt|id) order', items=[dict(id=d['id'], src=d['source'], reference=d['reference'], domain=d['domain'], semantic_family=d['semantic_family']) for d in pool[:32]]), open('cost32.json','w'), ensure_ascii=False, indent=1)
PY
( [ -f d19_hooks.jsonl ] || nice -n 15 "$py" eval19.py hooks d19_items.json d19_hooks.jsonl auto "$HOOKM" 2>&1 | filt > d19_hooks.log; echo "hooks exit $?" ) &
( [ -f d19_lora.jsonl ]  || nice -n 15 "$py" eval19.py lora "$ADP" d19_items.json d19_lora.jsonl auto 2>&1 | filt > d19_lora.log; echo "lora exit $?" ) &
wait
[ -f cost.json ] || nice -n 15 "$py" eval19.py cost cost32.json cost.json 2>&1 | filt > cost.log
"$py" score19.py 2>/dev/null | head -30
