#!/usr/bin/env bash
# R47.13 runner: preflight digests -> MiniCPM scheduler (loopback) -> agent.py (<=2 nice-15 CPU eval workers) -> score.py
# CUDA is disabled; the GPU queue is untouched. Only the server started here is closed on exit.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
py=~/venvs/mt-r39-dense-r1/bin/python
export SCHED_PORT=${SCHED_PORT:-18477}
MODEL=$HOME/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b
GGUF=$HOME/.cache/domain-harness/v01110/tm02-dense-acquisition/minicpm5-2b/MiniCPM5-2B-Q4_K_M.gguf
SRV=$HOME/.cache/domain-harness/v01110/m154-minicpm5-runtime/build-sm70/bin/llama-server

exec 9>agent.lock
flock -n 9 || { echo "another agent holds the lock" >&2; exit 2; }
curl -s --max-time 1 "http://127.0.0.1:$SCHED_PORT/health" >/dev/null && { echo "port occupied" >&2; exit 3; }

# preflight: base / patch / reference-script groups against the JSON manifest
fail=0
chk() { # group path expected
  [ -f "$2" ] || { echo "MISSING $1 $2" >&2; fail=1; return; }
  local a; a=$(sha256sum "$2" | cut -d' ' -f1)
  [ "$a" = "$3" ] && echo "ok   $1 $(basename "$2") $a" || { echo "BAD  $1 $2 $a != $3" >&2; fail=1; }
}
jget() { "$py" -c "import json;print(json.load(open('config.json'))['sha256']['$1'])"; }
for n in model.safetensors tokenizer.json config.json chat_template.jinja; do chk base "$MODEL/$n" "$(jget "$n")"; done
for n in money r2 sum unit; do chk patch "$n.safetensors" "$(jget "$n.safetensors")"; done
for n in agent.py common.py eval.py score.py run.sh server.sh; do chk reference "ref_a65_68/$n" "$(jget "$n")"; done
[ -x "$SRV" ] || { echo "scheduler binary missing: $SRV" >&2; fail=1; }
[ -f "$GGUF" ] || { echo "scheduler model missing: $GGUF" >&2; fail=1; }
[ $fail -eq 0 ] || { echo "preflight failed" >&2; exit 4; }

{ date -u +%FT%TZ; hostname; uname -sr
  "$py" --version
  "$py" -c "import torch,transformers,safetensors;print('torch',torch.__version__,'transformers',transformers.__version__,'safetensors',safetensors.__version__,'threads',torch.get_num_threads())"
  echo "nproc $(nproc)"; free -g | head -2; lscpu | grep -E 'Model name|Thread\(s\) per core|Core\(s\) per socket|Socket'
  echo "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 nice=15 max_workers=2 max_new_tokens=22"
  echo "scheduler_gguf_sha256 $(sha256sum "$GGUF" | cut -d' ' -f1)"
  echo "scheduler_binary $SRV"
} > environment.txt

# A69 lock + A70/A71 smoke in an isolated directory: methods finite, hook removed, base unchanged
[ -f input_sha256.txt ] && [ "$(cut -d' ' -f1 input_sha256.txt)" = "$(sha256sum inputs.json | cut -d' ' -f1)" ] || { echo "inputs.json not locked" >&2; exit 4; }
"$py" agent.py --manifest-only
rm -f smoke/smoke.json
( cd smoke && nice -n 15 "$py" ../eval.py smoke ) 2>&1 | tee smoke.log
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

nice -n 15 "$py" -u agent.py 2>&1 | tee -a agent.log
"$py" score.py
