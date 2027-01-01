#!/usr/bin/env bash
# Build the private evidence ZIP for R47.14 and verify unzip-recompute.
# usage: archive14.sh   (run after score14.py; README.md must exist in this directory)
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
name=R47-HyMT3-A73-A76
py=~/venvs/mt-r39-dense-r1/bin/python
stage=_stage/$name
rm -rf _stage _verify
mkdir -p "$stage"
cp semantic.py a73_diag.py a74_scene_smoke.py inputs14.py train14.py eval14.py agent14.py score14.py run14.sh archive14.sh server.sh common.py README.md "$stage"/
cp config.json config-r47-13.json inputs.json input_sha256.txt lock.json manifest.json methods_check.json environment.txt "$stage"/
cp -r ref_a65_68 ref_a57_60 ref_a61_64 ref_a50_56 "$stage"/
cp a73_semantic.json a73_report.txt a73_semantic_v1rules.json a73_report_v1rules.txt a73_semantic_v2rules.json a73_report_v2rules.txt a74_scene_smoke.json "$stage"/
cp train_report.json train.log {money,unit,r2,sum}_s{47,83,131}.safetensors "$stage"/
cp smoke/smoke.json "$stage"/smoke.json
cp results.txt scores.json errors.json pending.json *_v1locked.* *_v2rules.* "$stage"/
files=(c[0-7].jsonl c[0-7].log c[0-7].time.json f.jsonl f.log f.time.json r.jsonl r.log r.time.json a.jsonl a.log a.time.json
       agent.log agent_v1locked.log server.log smoke.log run.log run_v1locked.log *.partial.*)
for f in "${files[@]}"; do cp "$f" "$stage"/; done
for f in c[0-7] f r a; do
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
mkdir -p _verify
( cd _verify && "$py" -c "import zipfile;zipfile.ZipFile('../$name.zip').extractall()" )
( cd "_verify/$name" && sha256sum -c --quiet SHA256SUMS && echo "SHA256SUMS ok" && "$py" score14.py > recompute.txt )
a=$(sha256sum scores.json | cut -d' ' -f1); b=$(sha256sum "_verify/$name/scores.json" | cut -d' ' -f1)
[ "$a" = "$b" ] && echo "recompute identical scores.json $a" || { echo "RECOMPUTE MISMATCH $a != $b" >&2; exit 1; }
rm -rf _verify
sha256sum "$name.zip"
