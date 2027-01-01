"""R47.14 local scheduler: MiniCPM5-2B Q4_K_M (llama-server on loopback) picks the next of 11 batches.
The model may only emit a pending batch name (grammar-constrained); the answer is validated and never used
as a command. Only the eval children spawned here are closed. Resume is keyed on manifest.json (inputs,
locked scoring code, eval/scheduler code, base model, cache, trained adapters, config); incomplete batch
files are renamed, never deleted.
"""
import json, sys, os, time, hashlib, subprocess, urllib.request, signal
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
os.chdir(HERE)
PORT = int(os.environ.get('SCHED_PORT', '18477'))
MAX_WORKERS = 2


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(**kw): print(json.dumps(kw, ensure_ascii=False), flush=True)


inputs = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
cfg = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
lock = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
assert cfg['max_workers'] == MAX_WORKERS and cfg['cuda'] is False
assert sha(HERE / 'semantic.py') == lock['scoring']['semantic_py'] and sha(HERE / 'score14.py') == lock['scoring']['score_py'], 'scoring code drifted from lock'
JOBS = inputs['batches']
MODEL_DIR = Path(os.path.expanduser('~/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b'))
tr = json.loads((HERE / 'train_report.json').read_text(encoding='utf-8'))

parts = dict(input=sha(HERE / 'inputs.json'), config=sha(HERE / 'config.json'), lock=sha(HERE / 'lock.json'),
             code={n: sha(HERE / n) for n in ['common.py', 'eval14.py', 'agent14.py', 'inputs14.py', 'semantic.py', 'score14.py', 'train14.py']},
             model={n: sha(MODEL_DIR / n) for n in ['model.safetensors', 'tokenizer.json', 'config.json', 'chat_template.jinja']},
             cache=cfg['sha256']['cache.safetensors'],
             adapters={f'{n}_s{s}': sha(HERE / f'{n}_s{s}.safetensors') for s in cfg['seeds'] for n in ['money', 'unit', 'r2', 'sum']},
             training=dict(seeds=cfg['seeds'], steps=cfg['train_steps'], init_distinct_all=tr['init_distinct_all'], seed47_byte_identical_to_reference=tr['seed47_vs_reference_r2']['byte_identical']))
for n, h in cfg['sha256'].items():
    if n in parts['model']: assert parts['model'][n] == h, f'model digest mismatch: {n}'
for k, v in tr['fits'].items(): assert parts['adapters'][k] == v['file_sha256'], f'adapter digest mismatch {k}'
MANIFEST = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
(HERE / 'manifest.json').write_text(json.dumps(dict(manifest_sha256=MANIFEST, parts=parts), indent=1, sort_keys=True))
log(event='manifest', manifest=MANIFEST)
if '--manifest-only' in sys.argv: sys.exit(0)

ids_of = {b: {it['id'] for it in inputs['items'] if it['batch'] == b} for b in JOBS}


def complete(k):
    f, lf = HERE / f'{k}.jsonl', HERE / f'{k}.log'
    if not f.exists() or not lf.exists(): return False
    try: rows = [json.loads(l) for l in f.read_text(encoding='utf-8').splitlines() if l.strip()]
    except Exception: return False
    return (len(rows) == JOBS[k] and {r['id'] for r in rows} == ids_of[k] and all(r.get('manifest') == MANIFEST for r in rows)
            and lf.read_text(encoding='utf-8').strip().endswith('DONE'))


for pid in os.listdir('/proc'):
    if not pid.isdigit() or int(pid) == os.getpid(): continue
    try:
        argv = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0'); cwd = os.readlink(f'/proc/{pid}/cwd')
    except OSError: continue
    if argv and argv[0].endswith(b'python') and b'eval14.py' in argv[1:] and Path(cwd) == HERE:
        os.kill(int(pid), signal.SIGTERM); log(event='reap_orphan', pid=int(pid), argv=[a.decode() for a in argv if a])

pending = [k for k in JOBS if not complete(k)]
log(event='resume', jobs=JOBS, already_complete=[k for k in JOBS if k not in pending], manifest=MANIFEST)
active = {}


def ask(choices, running):
    prompt = ('You schedule translation patch experiments. Batches c0-c7 each hold 16 natural-scene sentences crossing one currency with 4 time units x 2 value pairs x 2 word orders; '
              'f holds 12 same-amount corrections, r holds 12 retention sentences, a holds 16 action regressions. '
              'Prioritize likely regressions (years, distinct values, actions). Select the next batch from '
              + json.dumps(choices) + ' only. Running: ' + json.dumps(running) + '. Next batch:')
    body = dict(prompt=prompt, grammar='root ::= ' + ' | '.join(map(json.dumps, choices)), temperature=0, n_predict=10)
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/completion', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    r = json.load(urllib.request.urlopen(req, timeout=90))
    return r['content'].strip(), r.get('tokens_predicted')


started = time.time()
try:
    while pending or active:
        while pending and len(active) < MAX_WORKERS:
            try:
                k, tokens = ask(pending, sorted(active))
                if k not in pending: raise ValueError(f'scheduler emitted non-pending choice {k!r}')
            except Exception as e:
                log(event='scheduler_error', error=repr(e), pending=pending); raise
            pending.remove(k)
            for suffix in ['.jsonl', '.log']:
                f = HERE / f'{k}{suffix}'
                if f.exists(): f.rename(str(f) + f'.partial.{time.time_ns()}')
            out = open(HERE / f'{k}.log', 'w', encoding='utf-8')
            p = subprocess.Popen(['nice', '-n', '15', sys.executable, '-u', 'eval14.py', k], stdout=out, stderr=subprocess.STDOUT, cwd=HERE)
            active[k] = dict(p=p, out=out, t0=time.time())
            log(event='choice', job=k, denominator=JOBS[k], choices=pending + [k], tokens=tokens, pid=p.pid, timestamp=time.time())
        time.sleep(3)
        for k, a in list(active.items()):
            if a['p'].poll() is None: continue
            a['out'].close()
            ok = a['p'].returncode == 0 and complete(k)
            log(event='exit', job=k, returncode=a['p'].returncode, complete=ok, seconds=round(time.time() - a['t0'], 1), denominator=JOBS[k])
            del active[k]
            if not ok: raise RuntimeError(f'batch {k} failed (rc={a["p"].returncode}, complete={ok}); logs kept')
except BaseException as e:
    for k, a in active.items():
        if a['p'].poll() is None: a['p'].terminate()
        log(event='close_child', job=k, pid=a['p'].pid)
    log(event='error', error=repr(e), pending=pending, active=sorted(active), elapsed=round(time.time() - started, 1))
    raise
log(event='done', batches=len(JOBS), outputs=sum(JOBS.values()) * len(cfg['methods']), elapsed=round(time.time() - started, 1))
print('DONE', flush=True)
