#!/usr/bin/env bash
# Generic private evidence packer for the R47.15-20 rounds. usage: archive_r47.sh <NAME e.g. R47-HyMT3-A81-A84> <recompute-cmd...>
# Packs the current directory (all files except caches, locks, _stage, _verify) into _stage/<NAME>, writes SHA256SUMS, zips,
# extracts into _verify, checks SHA256SUMS, runs the recompute command inside the extracted copy and compares the listed
# result files byte-for-byte (RECHECK env: space-separated file names; default "scores.json results.txt").
set -euo pipefail
name=$1; shift
cd "$(dirname "$0")"
py=~/venvs/mt-r39-dense-r1/bin/python
stage=_stage/$name; RECHECK=${RECHECK:-scores.json results.txt}
rm -rf _stage _verify; mkdir -p "$stage"
find . -maxdepth 2 -type f ! -name '*.lock' ! -name '*.pyc' ! -path './_stage/*' ! -path './_verify/*' ! -path './__pycache__/*' ! -name "$name.zip" ! -path './ref_*/*' -exec cp --parents {} "$stage"/ \;
[ -f README.md ] || { echo "README.md missing" >&2; exit 1; }
( cd "$stage" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS )
rm -f "$name.zip"
"$py" - "$name" <<'EOF'
import sys, zipfile, pathlib
name = sys.argv[1]; root = pathlib.Path('_stage')
with zipfile.ZipFile(name + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.rglob('*')):
        if p.is_file(): z.write(p, p.relative_to(root).as_posix())
EOF
mkdir -p _verify
( cd _verify && "$py" -c "import zipfile;z=zipfile.ZipFile('../$name.zip');assert z.testzip() is None;z.extractall()" )
( cd "_verify/$name" && sha256sum -c --quiet SHA256SUMS && echo "SHA256SUMS ok" && CUDA_VISIBLE_DEVICES='' "$@" > recompute.txt 2>&1 ) || { echo "recompute command failed; see _verify/$name/recompute.txt" >&2; exit 1; }
for f in $RECHECK; do
  a=$(sha256sum "$f" | cut -d' ' -f1); b=$(sha256sum "_verify/$name/$f" | cut -d' ' -f1)
  [ "$a" = "$b" ] && echo "recompute identical $f $a" || { echo "RECOMPUTE MISMATCH $f $a != $b" >&2; exit 1; }
done
rm -rf _verify
sha256sum "$name.zip"
