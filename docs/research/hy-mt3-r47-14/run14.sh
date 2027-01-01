#!/usr/bin/env bash
# R47.14 runner: preflight digests -> A73 (if absent) -> lock check -> train (if absent) -> smoke -> MiniCPM scheduler -> agent14.py -> score14.py
# CUDA is disabled; the GPU queue is untouched. Only the server started here is closed on exit.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
py=~/venvs/mt-r39-dense-r1/bin/python
export SCHED_PORT=${SCHED_PORT:-18477}
MODEL=$HOME/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b
REF=$HOME/.cache/mt-pruning/r47-nnp/a65_68      # read-only reference adapters (R47.12-13)
CACHE=$HOME/.cache/mt-pruning/r47-nnp/a36_42/cache.safetensors
GGUF=$HOME/.cache/domain-harness/v01110/tm02-dense-acquisition/minicpm5-2b/MiniCPM5-2B-Q4_K_M.gguf
SRV=$HOME/.cache/domain-harness/v01110/m154-minicpm5-runtime/build-sm70/bin/llama-server
OLD=$HOME/.cache/mt-pruning/r47-nnp/a69_72      # read-only R47.13 outputs (A73 input)

exec 9>agent.lock
flock -n 9 || { echo "another agent holds the lock" >&2; exit 2; }
curl -s --max-time 1 "http://127.0.0.1:$SCHED_PORT/health" >/dev/null && { echo "port occupied" >&2; exit 3; }

# preflight: base / cache / reference adapters / reference scripts against config.json
fail=0
chk() { [ -f "$2" ] || { echo "MISSING $1 $2" >&2; fail=1; return; }; local a; a=$(sha256sum "$2" | cut -d' ' -f1)
        [ "$a" = "$3" ] && echo "ok   $1 $(basename "$2") $a" || { echo "BAD  $1 $2 $a != $3" >&2; fail=1; }; }
jget() { "$py" -c "import json;print(json.load(open('config.json'))['sha256']['$1'])"; }
for n in model.safetensors tokenizer.json config.json chat_template.jinja; do chk base "$MODEL/$n" "$(jget "$n")"; done
chk cache "$CACHE" "$(jget cache.safetensors)"
for n in money r2 sum unit; do chk ref-adapter "$REF/$n.safetensors" "$(jget "$n.safetensors")"; done
chk ref-script ref_a65_68/eval.py "$(jget ref_a65_68/eval.py)"
chk ref-script ref_a57_60/eval.py "$(jget ref_a57_60/eval.py)"
chk ref-script ref_a61_64/train.py "$(jget ref_a61_64/train.py)"
chk ref-script ref_a50_56/train.py "$(jget ref_a50_56/train.py)"
chk ref-script common.py "$(jget common.py)"; chk ref-script server.sh "$(jget server.sh)"
[ -x "$SRV" ] || { echo "scheduler binary missing" >&2; fail=1; }
[ -f "$GGUF" ] || { echo "scheduler model missing" >&2; fail=1; }
[ $fail -eq 0 ] || { echo "preflight failed" >&2; exit 4; }

{ date -u +%FT%TZ; hostname; uname -sr; "$py" --version
  "$py" -c "import torch,transformers,safetensors;print('torch',torch.__version__,'transformers',transformers.__version__,'safetensors',safetensors.__version__,'threads',torch.get_num_threads())"
  echo "nproc(OMP_NUM_THREADS) $(nproc)"; free -g | head -2; lscpu | grep -E 'Model name|Thread\(s\) per core|Core\(s\) per socket'
  echo "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 nice=15 max_workers=2 max_new_tokens=22 chunk=8"
  echo "scheduler_gguf_sha256 $(sha256sum "$GGUF" | cut -d' ' -f1)"
} > environment.txt

# A73: semantic re-review of the read-only a69_72 outputs (skipped if already produced)
[ -f a73_semantic.json ] && [ -f a73_report.txt ] || python3 -I a73_diag.py "$OLD"
python3 -I semantic.py

# A74 lock: inputs.json must match lock.json / input_sha256.txt and the scoring digests must still match
[ "$(cut -d' ' -f1 input_sha256.txt)" = "$(sha256sum inputs.json | cut -d' ' -f1)" ] || { echo "inputs.json not locked" >&2; exit 4; }
"$py" -c "import json,hashlib;l=json.load(open('lock.json'));assert l['inputs_sha256']==hashlib.sha256(open('inputs.json','rb').read()).hexdigest();assert l['scoring']['semantic_py']==hashlib.sha256(open('semantic.py','rb').read()).hexdigest();assert l['scoring']['score_py']==hashlib.sha256(open('score14.py','rb').read()).hexdigest();print('lock ok',l['inputs_sha256'][:16])"

# A75 train (deterministic; skipped when the report and adapters exist unless RETRAIN=1)
if [ ! -f train_report.json ] || [ "${RETRAIN:-0}" = "1" ]; then nice -n 15 "$py" train14.py; else echo "train_report.json present; skipping training (RETRAIN=1 to redo)"; fi

# smoke in an isolated directory: hooks removed, base unchanged, base-in-batch == no-hook batch control
"$py" agent14.py --manifest-only
rm -f smoke/smoke.json
( cd smoke && nice -n 15 "$py" ../eval14.py smoke ) 2>&1 | tee smoke.log
grep -q '"smoke": "PASS"' smoke.log || { echo "smoke failed; smoke.log kept" >&2; exit 6; }

nice -n 15 bash server.sh >server.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..90}; do
  kill -0 "$pid" || { echo "scheduler server died; server.log kept" >&2; exit 5; }
  curl -fs --max-time 2 "http://127.0.0.1:$SCHED_PORT/health" >/dev/null && break
  sleep 1
done
curl -fs --max-time 2 "http://127.0.0.1:$SCHED_PORT/health" >/dev/null || { echo "scheduler server not healthy; server.log kept" >&2; exit 5; }
echo "scheduler ready pid=$pid"

nice -n 15 "$py" -u agent14.py 2>&1 | tee -a agent.log
"$py" score14.py
