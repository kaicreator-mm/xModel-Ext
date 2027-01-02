#!/bin/bash
set -eu
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
~/venvs/mt-r39-dense-r1/bin/python -Bu build10.py >build.log 2>&1
