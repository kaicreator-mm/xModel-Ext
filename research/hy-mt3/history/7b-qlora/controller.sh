#!/bin/bash
set -u
P=$(cd "$(dirname "$0")" && pwd)
Q=/home/cc/.cache/mt-pruning/r39-r2-independent-v103-audit1-20261224
L=/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh
PY=/home/cc/venvs/mt-r39-dense-r1/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
umask 077
exec >>"$P/controller.log" 2>&1
log(){ echo "$(date -u +%FT%TZ) $*"; }
stop_owned(){
 s=$("$L" status 2>/dev/null | tail -1)
 if [[ "$s" == *'"holder":"mt7b-formal"'* ]]; then
  u=$(printf '%s' "$s" | "$PY" -c 'import json,sys; print((json.load(sys.stdin).get("lease") or {}).get("unit",""))')
  if [[ "$u" == mt7b-formal-* ]]; then systemctl --user stop "$u" || true; fi
 fi
}
trap 'exit 130' INT TERM
trap 'stop_owned' EXIT
log CONTROLLER_START
if ! "$PY" -c 'import json,sys,hashlib,pathlib; p=pathlib.Path(sys.argv[1]); v=json.load(open(p/"preflight.json")); h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest(); assert v["status"]=="PASS" and v["code_sha256"]==h(p/"code_manifest.json") and v["prepared_sha256"]==h(p/"prepared/manifest.json")' "$P"; then
 log PREFLIGHT_NOT_VALID; exit 1
fi
while :; do
 active=0
 for u in mtind-v103-queue mtind-v103-report; do
  state=$(systemctl --user show "$u" -p ActiveState --value 2>/dev/null || true)
  case "$state" in active|activating|deactivating|reloading) active=1;; esac
 done
 if [ "$active" -eq 0 ]; then break; fi
 sleep 60
done
if ! grep -q 'QUEUE_COMPLETE' "$Q/queue.log"; then log PREDECESSOR_INCOMPLETE; exit 1; fi
log PREDECESSOR_COMPLETE
run_gpu(){
 local batch=$1 minutes=$2; shift 2
 while :; do
  log "LEASE_ATTEMPT $batch"
  "$L" run --holder mt7b-formal --project mt-pruning-platform --batch "$batch" --kind gpu --max-minutes "$minutes" --unit "mt7b-formal-$batch" -- "$PY" "$@"
  rc=$?
  if [ "$rc" -eq 75 ]; then sleep 60; continue; fi
  log "LEASE_EXIT $batch $rc"; return "$rc"
 done
}
if [ ! -f "$P/stage1.done.json" ]; then
 run_gpu stage1 160 "$P/formal_train.py" --stage 1 || exit $?
fi
if ! "$PY" -c 'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["epoch_complete"] else 1)' "$P/stage1.done.json"; then
 if [ ! -f "$P/stage2.done.json" ]; then run_gpu stage2 160 "$P/formal_train.py" --stage 2 || exit $?; fi
fi
"$PY" "$P/select_checkpoint.py" || exit $?
if [ ! -f "$P/dev-summary.json" ]; then run_gpu dev 55 "$P/evaluate.py" || exit $?; fi
status=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$P/dev-summary.json")
log "FORMAL_COMPLETE dev_status=$status"
