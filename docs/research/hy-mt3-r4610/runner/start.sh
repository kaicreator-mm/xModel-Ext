#!/bin/bash
set -eu
cd ~/.cache/mt-pruning/r4610-v1
umask 077
exec ~/venvs/mt-r39-dense-r1/bin/python -Bu launch.py "$@" >>run.log 2>&1
