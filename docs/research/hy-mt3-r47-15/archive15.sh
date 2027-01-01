#!/usr/bin/env bash
# Build the private evidence ZIP for R47.15 (A77-A80) and verify unzip-recompute (scores.json byte-identical).
# usage: archive15.sh   (run after score15.py; README.md must exist in this directory)
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
name=R47-HyMT3-A77-A80
py=~/venvs/mt-r39-dense-r1/bin/python
stage=_stage/$name
rm -rf _stage _verify
mkdir -p "$stage"
# code + config + lock + manifest + audit
cp common.py semantic.py d15.py a77_audit.py lock15.py train15.py eval15.py score15.py manifest15.py run15.sh archive15.sh README.md "$stage"/
cp inputs15.json inputs15_public.json lock.json manifest.json audit.json naturalness.json retrieval_index.json environment.txt progress.jsonl "$stage"/ 2>/dev/null || true
# A78
cp fits.json train.log train15.out *_s{47,83,131}.safetensors "$stage"/
# A79 / A80 outputs
cp smoke/smoke.json smoke.log controls.log arms.log results.txt scores.json errors.json pending.json paired.json "$stage"/
files=(m[0-3].controls.jsonl m[0-3].controls.jsonl.time.json d.controls.jsonl d.controls.jsonl.time.json f.controls.jsonl f.controls.jsonl.time.json r.controls.jsonl r.controls.jsonl.time.json a.controls.jsonl a.controls.jsonl.time.json v.controls.jsonl v.controls.jsonl.time.json
       m[0-3].arms.jsonl m[0-3].arms.jsonl.time.json d.arms.jsonl d.arms.jsonl.time.json f.arms.jsonl f.arms.jsonl.time.json r.arms.jsonl r.arms.jsonl.time.json a.arms.jsonl a.arms.jsonl.time.json v.arms.jsonl v.arms.jsonl.time.json *.partial.* _failed_attempt1/*)
for f in "${files[@]}"; do [ -f "$f" ] && mkdir -p "$stage/$(dirname "$f")" && cp "$f" "$stage"/"$f"; done
for f in m0 m1 m2 m3 d f r a v; do
  [ -f "$f.controls.jsonl" ] && [ -f "$f.arms.jsonl" ] || { echo "missing formal outputs for batch $f" >&2; exit 1; }
done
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
( cd _verify && "$py" -c "import zipfile;zipfile.ZipFile('../$name.zip').testzip();zipfile.ZipFile('../$name.zip').extractall()" )
( cd "_verify/$name" && sha256sum -c --quiet SHA256SUMS && echo "SHA256SUMS ok" && CUDA_VISIBLE_DEVICES='' "$py" score15.py > recompute.txt 2>&1 )
a=$(sha256sum scores.json | cut -d' ' -f1); b=$(sha256sum "_verify/$name/scores.json" | cut -d' ' -f1)
c=$(sha256sum paired.json | cut -d' ' -f1); d=$(sha256sum "_verify/$name/paired.json" | cut -d' ' -f1)
[ "$a" = "$b" ] && [ "$c" = "$d" ] && echo "recompute identical scores.json $a paired.json $c" || { echo "RECOMPUTE MISMATCH $a != $b / $c != $d" >&2; exit 1; }
rm -rf _verify
sha256sum "$name.zip"
