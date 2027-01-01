#!/usr/bin/env bash
# Build the private evidence ZIP for R47.13 and verify unzip-recompute.
# usage: archive.sh   (run after score.py; README.md must exist in this directory)
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
name=R47-HyMT3-A69-A72
py=~/venvs/mt-r39-dense-r1/bin/python
stage=_stage/$name
rm -rf _stage _verify
mkdir -p "$stage"
cp inputs.py common.py eval.py agent.py score.py run.sh server.sh config.json README.md inputs.json input_sha256.txt manifest.json environment.txt "$stage"/
cp methods_check.json scores.json errors.json results.txt "$stage"/
cp -r ref_a65_68 "$stage"/
cp smoke/smoke.json "$stage"/smoke.json
files=(c[0-7].jsonl c[0-7].log c[0-7].time.json f.jsonl f.log f.time.json r.jsonl r.log r.time.json agent.log server.log *.partial.* smoke.log)
for f in "${files[@]}"; do cp "$f" "$stage"/; done
for f in c[0-7] f r; do
  [ -f "$f.jsonl" ] && [ -f "$f.log" ] || { echo "missing formal outputs for batch $f" >&2; exit 1; }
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
# verify: unzip into a fresh dir, recompute scores, compare digests
mkdir -p _verify
( cd _verify && "$py" -c "import zipfile;zipfile.ZipFile('../$name.zip').extractall()" )
( cd "_verify/$name" && sha256sum -c --quiet SHA256SUMS && echo "SHA256SUMS ok" && "$py" score.py > recompute.txt )
a=$(sha256sum scores.json | cut -d' ' -f1); b=$(sha256sum "_verify/$name/scores.json" | cut -d' ' -f1)
[ "$a" = "$b" ] && echo "recompute identical scores.json $a" || { echo "RECOMPUTE MISMATCH $a != $b" >&2; exit 1; }
rm -rf _verify
sha256sum "$name.zip"
