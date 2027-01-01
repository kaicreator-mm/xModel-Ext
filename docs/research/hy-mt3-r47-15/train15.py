"""A78: same-budget interventions, nine fits (L31 / L16 / readout x seeds 47/83/131), same 48 phrases, labels and loss.

  L31     layers[31].mlp.down_proj + x@A@B (A 6144x2, B 2x2048, 16384 params) — the reference method on the R47.11 cache;
          seed 47 must reproduce the R47.14 reference file byte-for-byte.
  L16     layers[16].mlp.down_proj + x@A@B at the label-predicting positions (>= P-1), as the inference hook does.
          NO L31 cache: the whole frozen network is run under grad each step; the gradient reaches A,B through frozen
          layers 17..31 + final norm + lm_head. Base parameters have requires_grad=False (common.py).
  readout  lm_head input h_norm + B A h_norm, h_norm = model.norm(h_final) of the base (cache zfull is legitimate here),
          A 4x2048, B 2048x4, 16384 params — equal-parameter Rank-4 readout control, NOT a same-rank control.
Also: training-free L31 exact replay (teacher-forced hook logits vs the cached objective), gradient norms, unload
consistency (hook removed -> base outputs identical; parameter _version unchanged). Writes fits.json and *_s{seed}.safetensors.
"""
from common import *
import torch.nn.functional as F, hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / 'lock.json').read_text(encoding='utf-8'))
assert LOCK['status'] == 'LOCKED', 'lock first'
T = LOCK['training']; SEEDS = LOCK['seeds']; STEPS, LR, CLIP = T['steps'], T['lr'], T['clip']
CACHE = HERE.parent / 'a36_42' / 'cache.safetensors'; REF = HERE.parent / 'a73_76'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tsha(t): return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
assert sha(CACHE) == LOCK['base']['training_cache'], 'cache digest mismatch'
LOG = open(HERE / 'train.log', 'a', encoding='utf-8')
def log(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()

c = load_file(CACHE); y = c['labels']; eos = m.generation_config.eos_token_id
rows = [(prefix(i, n) + enc(str(n)), enc(v) + [eos]) for n in [5, 25, 800] for i, (u, v) in enumerate(terms)]
assert y.tolist() == [v for _, yy in rows for v in yy], 'cache labels != term tokens + EOS'
assert len(y) == 111 and len(rows) == 48
H = layers[0].hidden_size if hasattr(layers[0], 'hidden_size') else m.config.hidden_size; I = m.config.intermediate_size
assert (H, I) == (2048, 6144)

# ---- no-hook reference outputs for the unload check (before any hook is ever attached)
def no_hook_states(rws):
    x, mask = batch([p + yy[:-1] for p, yy in rws]); pos = mask.cumsum(-1).sub(1).clamp(min=0)
    with torch.no_grad(): out = m.model(x, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
    return [out[j, -len(yy):].clone() for j, (_, yy) in enumerate(rws)]
base_states = no_hook_states(rows[:8])
base_versions = [p._version for p in m.parameters()]

# ---- cache verification against a fresh capture (same as R47.14; training uses the cached tensors)
def capture31(rws):
    buf = {}
    def grab(k):
        def f(mod, args, out): buf[k] = args[0]
        return f
    handles = [layers[31].mlp.down_proj.register_forward_hook(grab('x'))]
    def last(mod, args, z): buf['z'] = z[0] if isinstance(z, tuple) else z
    handles.append(layers[31].register_forward_hook(last))
    out = []
    for i in range(0, len(rws), 8):
        b = rws[i:i + 8]; run([p + yy[:-1] for p, yy in b])
        for j, (_, yy) in enumerate(b): out.append([buf[k][j, -len(yy):].clone() for k in ('x', 'z')])
    for h in handles: h.remove()
    return [torch.cat(q) for q in zip(*out)]
xf, zf = capture31(rows)
cache_check = dict(labels_match=True, x_maxdiff=float((xf - c['xfull']).abs().max()), z_maxdiff=float((zf - c['zfull']).abs().max()))
assert cache_check['x_maxdiff'] < 1e-3 and cache_check['z_maxdiff'] < 1e-3, cache_check
assert not layers[31].mlp.down_proj._forward_hooks and not layers[31]._forward_hooks
log('cache_check', json.dumps(cache_check))

X31, Z31 = c['xfull'], c['zfull']
HN = m.model.norm(Z31)   # final normalised hidden state of the base at the label positions (readout input)
scale_info = dict(x31_norm_mean=float(X31.norm(dim=-1).mean()), z31_norm_mean=float(Z31.norm(dim=-1).mean()), h_norm_norm_mean=float(HN.norm(dim=-1).mean()),
                  x31_absmax=float(X31.abs().max()), h_norm_absmax=float(HN.abs().max()))

# ---- shared optimiser loop
def optimise(params, loss_fn, name):
    hist = []; opt = torch.optim.AdamW(params, lr=LR)
    for step in range(STEPS + 1):
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = loss_fn(); 
            if step < STEPS: loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP)) if step < STEPS else None
        hist.append(dict(step=step, loss=float(loss.detach()), grad_norm=gn))
        if step % 6 == 0: log(name, step, f"loss {float(loss.detach()):.5f}", f"grad {gn}")
        if step == STEPS: break
        opt.step()
    return hist

def correct(logits): return int((logits.argmax(-1) == y).sum())

fits = {}
def record(arm, seed, A, B, init, hist, logits_final, extra):
    fn = f'{arm}_s{seed}.safetensors'; save_file(dict(A=A.detach().clone(), B=B.detach().clone()), HERE / fn)
    assert torch.isfinite(A).all() and torch.isfinite(B).all()
    fits[f'{arm}:s{seed}'] = dict(arm=arm, seed=seed, params=A.numel() + B.numel(), A_shape=list(A.shape), B_shape=list(B.shape), init=init,
                                  final=dict(A=tsha(A), B=tsha(B)), file=fn, file_sha256=sha(HERE / fn), hist=hist, train_correct=correct(logits_final), n_tokens=len(y), **extra)

# ================= L31 (cache) =================
for s in SEEDS:
    torch.manual_seed(s)
    A = torch.nn.Parameter(torch.empty(I, 2).uniform_(-I ** -.5, I ** -.5)); B = torch.nn.Parameter(torch.zeros(2, H))
    init = dict(A=tsha(A), B=tsha(B))
    def loss31(): return F.cross_entropy(m.lm_head(m.model.norm(Z31 + (X31 @ A) @ B)), y)
    hist = optimise([A, B], loss31, f'L31_s{s}')
    with torch.no_grad(): lg = m.lm_head(m.model.norm(Z31 + (X31 @ A) @ B))
    record('L31', s, A, B, init, hist, lg, dict(site='layers[31].mlp.down_proj', data='a36_42 cache (xfull,zfull)', grad_norm_init=hist[0]['grad_norm']))
    # reference comparison (seed 47 byte-identical expected; all three exist in a73_76)
    ref = REF / f'r2_s{s}.safetensors'
    if ref.exists():
        r = load_file(ref); mine = load_file(HERE / f'L31_s{s}.safetensors')
        fits[f'L31:s{s}']['vs_r47_14_reference'] = dict(reference_sha256=sha(ref), mine_sha256=sha(HERE / f'L31_s{s}.safetensors'), byte_identical=sha(ref) == sha(HERE / f'L31_s{s}.safetensors'),
                                                       A_maxdiff=float((r['A'] - mine['A']).abs().max()), B_maxdiff=float((r['B'] - mine['B']).abs().max()))

# ---- training-free L31 exact replay: teacher-forced hook logits vs the cached objective at label positions
replay = {}
for s in SEEDS:
    d = load_file(HERE / f'L31_s{s}.safetensors'); hs = []
    x, mask = batch([p + yy[:-1] for p, yy in rows]); pm = torch.zeros_like(mask, dtype=torch.bool)
    for j, (_, yy) in enumerate(rows): pm[j, -len(yy):] = True
    def hook(mod, args, out): return out + ((args[0] @ d['A']) @ d['B']) * pm[..., None]   # label-predicting positions only (as at inference: prefill runs before the hook)
    hs.append(layers[31].mlp.down_proj.register_forward_hook(hook))
    pos = mask.cumsum(-1).sub(1).clamp(min=0)
    out = m.model(x, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
    lg_hook = torch.cat([m.lm_head(out[j, -len(yy):]) for j, (_, yy) in enumerate(rows)])   # post-norm hidden state -> lm_head
    for h in hs: h.remove()
    with torch.no_grad(): lg_cache = m.lm_head(m.model.norm(Z31 + (X31 @ d['A']) @ d['B']))
    replay[f's{s}'] = dict(max_abs_diff=float((lg_hook - lg_cache).abs().max()), argmax_agree=int((lg_hook.argmax(-1) == lg_cache.argmax(-1)).sum()), n=len(y),
                           top1_hook_vs_cache_agree_on_train=int((lg_hook.argmax(-1) == y).sum()))
    log('L31 replay', s, replay[f's{s}'])

# ================= readout (cache zfull -> h_norm; equal-param R4) =================
W = m.lm_head.weight
for s in SEEDS:
    torch.manual_seed(s)
    A = torch.nn.Parameter(torch.empty(4, H).uniform_(-H ** -.5, H ** -.5)); B = torch.nn.Parameter(torch.zeros(H, 4))
    init = dict(A=tsha(A), B=tsha(B))
    def lossr(): return F.cross_entropy(m.lm_head(HN + (HN @ A.T) @ B.T), y)
    hist = optimise([A, B], lossr, f'readout_s{s}')
    with torch.no_grad(): lg = m.lm_head(HN + (HN @ A.T) @ B.T)
    record('readout', s, A, B, init, hist, lg, dict(site='lm_head input (h_norm + B A h_norm)', data='a36_42 cache zfull -> model.norm', equal_param_rank=4, grad_norm_init=hist[0]['grad_norm']))

# ================= L16 (full frozen forward each step; no L31 cache) =================
def run16(rows_b, A, B):
    x, mask = batch([p + yy[:-1] for p, yy in rows_b]); pos = mask.cumsum(-1).sub(1).clamp(min=0)
    pm = torch.zeros_like(mask, dtype=torch.bool)
    for j, (_, yy) in enumerate(rows_b): pm[j, -len(yy):] = True     # label-predicting positions (>= P-1)
    def hook(mod, args, out): return out + ((args[0] @ A) @ B) * pm[..., None]
    h = layers[16].mlp.down_proj.register_forward_hook(hook)
    try: out = m.model(x, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
    finally: h.remove()
    assert not layers[16].mlp.down_proj._forward_hooks
    return torch.cat([m.lm_head(out[j, -len(yy):]) for j, (_, yy) in enumerate(rows_b)])   # last_hidden_state is already final-normalised
with torch.no_grad():
    probe = run16(rows[:2], torch.zeros(I, 2), torch.zeros(2, H))
assert float((probe - m.lm_head(HN[:len(probe)])).abs().max()) < 1e-3, 'zero adapter must reproduce the base logits'
for s in SEEDS:
    torch.manual_seed(s)
    A = torch.nn.Parameter(torch.empty(I, 2).uniform_(-I ** -.5, I ** -.5)); B = torch.nn.Parameter(torch.zeros(2, H))
    init = dict(A=tsha(A), B=tsha(B))
    def loss16(): return F.cross_entropy(run16(rows, A, B), y)
    hist = optimise([A, B], loss16, f'L16_s{s}')
    with torch.no_grad(): lg = run16(rows, A, B)
    record('L16', s, A, B, init, hist, lg, dict(site='layers[16].mlp.down_proj at label-predicting positions', data='fresh full forward (NO L31 cache)', grad_norm_init=hist[0]['grad_norm'],
                                                base_params_frozen=all(not p.requires_grad for p in m.parameters())))

# ---- unload consistency: base states identical to the pre-hook reference; parameter versions unchanged
after = no_hook_states(rows[:8])
unload = dict(states_identical=all(torch.equal(a, b) for a, b in zip(base_states, after)), max_diff=float(max((a - b).abs().max() for a, b in zip(base_states, after))),
              versions_unchanged=(base_versions == [p._version for p in m.parameters()]), hooks_left=sum(len(mod._forward_hooks) for mod in m.modules()))
assert unload['states_identical'] and unload['versions_unchanged'] and unload['hooks_left'] == 0, unload
init_digests = {k: v['init']['A'] for k, v in fits.items()}
report = dict(task='A78', round='R47.15', lock_sha256=sha(HERE / 'lock.json'), cache_sha256=sha(CACHE), cache_check=cache_check, scale_info=scale_info, seeds=SEEDS, steps=STEPS, lr=LR, clip=CLIP,
              fits=fits, init_distinct_per_arm={arm: len({v['init']['A'] for k, v in fits.items() if k.startswith(arm)}) == 3 for arm in ('L31', 'L16', 'readout')},
              l31_init_equals_l16_init={s: fits[f'L31:s{s}']['init'] == fits[f'L16:s{s}']['init'] for s in SEEDS},
              param_count_set=sorted({v['params'] for v in fits.values()}), l31_exact_replay=replay, unload=unload, torch_threads=torch.get_num_threads())
assert report['init_distinct_per_arm'] == dict(L31=True, L16=True, readout=True) and report['param_count_set'] == [16384]
(HERE / 'fits.json').write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
log('DONE', json.dumps(dict(fits=len(fits), final_correct={k: v['train_correct'] for k, v in fits.items()}, l31_byte_identical={s: fits[f'L31:s{s}'].get('vs_r47_14_reference', {}).get('byte_identical') for s in SEEDS}, unload=unload)))
