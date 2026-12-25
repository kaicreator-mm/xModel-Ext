#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY="$HOME/venvs/mt-r39-dense-r1/bin/python"
sha256sum -c SHA256SUMS --quiet
case "${1:-check}" in
check) "$PY" test_cpu.py; exec "$PY" run.py smoke j0 curve w60 w50 lr2 m64 j2 ;;
start) set -- smoke pilot:j pilot:7t pilot:smoke@2 legacy:j mobile:j mobile:7t ;;
curve) set -- curve legacy:curve@1600 legacy:curve@2400 legacy:curve@3200 legacy:curve@4000 legacy:curve ;;
data) set -- d50 legacy:d50 mobile:d50 ;;
stage) set -- stage legacy:stage:d50 mobile:stage:d50 ;;
custom) shift; test "$#" -ge 1 ;;
*) echo 'check | start | curve | data | stage | custom TASK ...'; exit 2 ;;
esac
exec "$PY" run.py --execute "$@"
