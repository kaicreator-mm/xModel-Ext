"""Append an atomic receipt to progress.jsonl (single writer; append + fsync). usage: receipt.py <task> <status> <note> [artifact ...]"""
import sys, json, hashlib, time, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
task, status, note = sys.argv[1], sys.argv[2], sys.argv[3]
arts = {}
for a in sys.argv[4:]:
    p = HERE / a
    if p.exists(): arts[a] = hashlib.sha256(p.read_bytes()).hexdigest()
rec = dict(task=task, status=status, note=note, time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), unix=time.time(), artifacts=arts,
           base_sha='20a80d9', planning_sha='b6899a75c5e09e018a637cdda03f8992cfb1303c', host=os.uname().nodename)
line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
tmp = HERE / 'progress.jsonl.tmp'
with open(tmp, 'w', encoding='utf-8') as f: f.write(line + '\n'); f.flush(); os.fsync(f.fileno())
with open(HERE / 'progress.jsonl', 'a', encoding='utf-8') as f: f.write(line + '\n'); f.flush(); os.fsync(f.fileno())
tmp.unlink(missing_ok=True)
print(line[:200])
