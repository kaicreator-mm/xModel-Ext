"""A93: bind the best existing conventional LoRA (R39-R46) without retraining.

Candidates = the four adapters evaluated by R46.8 on the admitted dev pool (dev900): D00 (r45-data-v1, arm reviewed_augmented,
800 steps), G01 (r465-v1), G08 (r465-v1, expanded tokenizer), N06 (r467-v1, expanded tokenizer). Their per-adapter dev900 outputs
already exist (r468-v1/<name>/*.json, un-blinded raw records with the adapter digest); the blind review file is NOT touched.
Selection: chrF++ (sacrebleu, word_order=2) on my-zh dev900 items that are NOT in D18/D19 (selection pool), so D19 stays a
held-out comparison. Verification per candidate: base digest (receipt.model_sha256), tokenizer (base vs expanded), data isolation
(receipt arm / tokens digest; dev900 is the isolated dev pool), merge method (PEFT LoRA alpha_pattern -> merge_and_unload),
version (adapter digest). Writes baseline.json. No training, no GPU.
"""
import json, hashlib, sys
from pathlib import Path
import sacrebleu
C = Path.home() / '.cache/mt-pruning'
HERE = Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
CANDS = dict(D00=('r45-data-v1/jobs/D00/output', 'b0dd122da13a376d0c31c71250e366fd3e17f83e3493478ba81c158ba7f3ba5d'),
             G01=('r465-v1/G01/pilot/out', 'a7533e1df0981d12bacb0c83d31d7fb07264d7a8b5b15ce9bb42740764ecb8a6'),
             G08=('r465-v1/G08/pilot/out', '31e285ac0cc0c8182965802888395cb694dfd5bed2ea1a44cc67c21b9a1fbcd8'),
             N06=('r467-v1/N06/pilot/out', '7cb3665649a6abff06bb4b1e8c41fe0f4596b392818fa41699d1bca91f78a7a5'))
pool = [json.loads(l) for l in (C / 'r468-v1/dev900.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
pool = {d['token_record_sha256']: d for d in pool if d['direction'] == 'my-zh'}     # R46.8 records are keyed by token_record_sha256
dev = json.loads((HERE.parent / 'a89_92' / 'dev_lock.json').read_text(encoding='utf-8')) if (HERE.parent / 'a89_92/dev_lock.json').exists() else \
      json.loads((HERE / 'dev_lock.json').read_text(encoding='utf-8'))
held = {it['token_record_sha256'] for it in dev['items']}
sel = [i for i in pool if i not in held]
base_tok = 'b475bbef1b0b2fd57dcb865332b546475bd1ede2deb3bb91bafd0c047a8a530a'
rows = {}
for name, (path, dig) in CANDS.items():
    out = C / path; rec = json.loads((out / 'receipt.json').read_text(encoding='utf-8')); cfg = json.loads((out / 'adapter/adapter_config.json').read_text(encoding='utf-8'))
    ad_sha = sha(out / 'adapter/adapter_model.safetensors'); assert ad_sha == dig, (name, ad_sha)
    summ = next((q / 'summary.json' for q in (out, out.parent, out.parent.parent, out.parent.parent.parent) if (q / 'summary.json').exists()), None)
    expanded = json.loads(summ.read_text()).get('expanded') if summ else None
    tok_sha = expanded or base_tok
    hyps, refs, capped, new_ids = {}, [], 0, 0
    for f in sorted((C / 'r468-v1' / name).glob('*.json')):
        r = json.loads(f.read_text(encoding='utf-8'))
        if 'adapter' not in r: continue                     # scored.json / comparison files are not per-item records
        assert r['adapter'] == dig, (name, f)
        if r['id'] not in pool: continue                       # my-zh pool members only (direction from the pool record)
        hyps[r['id']] = r['translation']; capped += bool(r.get('capped')); new_ids += int(r.get('new_ids', 0))
    h = [hyps[i] for i in sel if i in hyps]; r = [pool[i]['reference'] for i in sel if i in hyps]
    chrf = sacrebleu.corpus_chrf(h, [r], word_order=2).score
    held_h = [hyps[i] for i in pool if i in hyps and i in held]; held_r = [pool[i]['reference'] for i in pool if i in hyps and i in held]
    rows[name] = dict(adapter_sha256=ad_sha, arm=rec.get('arm'), status=rec.get('status'), release_ready=rec.get('release_ready'), steps=rec.get('steps'), trainable=rec.get('trainable'),
                      base_model_sha256=rec.get('model_sha256'), base_matches_r47=(rec.get('model_sha256') == '60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6'),
                      tokenizer_sha256=tok_sha, tokenizer_is_base=(tok_sha == base_tok), expanded_tokenizer=bool(expanded), new_ids_in_my_zh_outputs=new_ids,
                      data=dict(tokens_sha256=rec.get('tokens_sha256'), plan_sha256=rec.get('plan_sha256'), isolation='trained on the R39-R45 training split; dev900 is the admitted isolated dev pool (R46.8 manifest test=false); no dev900 item is a training sample by construction (families)'),
                      merge=dict(framework='PEFT', peft_type=cfg.get('peft_type'), r=cfg.get('r'), lora_alpha=cfg.get('lora_alpha'), rank_pattern=cfg.get('rank_pattern'), alpha_pattern_layers=len(cfg.get('alpha_pattern') or {}),
                                 target_modules=cfg.get('target_modules'), method='merge_and_unload (fp32); expanded-tokenizer adapters also require the resized embeddings -> NOT a same-tokenizer system'),
                      selection=dict(pool_n=len(h), chrf_pp=round(chrf, 2), capped=capped), heldout_D18_D19=dict(n=len(held_h), chrf_pp=round(sacrebleu.corpus_chrf(held_h, [held_r], word_order=2).score, 2) if held_h else None))
best = max((n for n in rows if rows[n]['base_matches_r47']), key=lambda n: rows[n]['selection']['chrf_pp'])
same_tok = [n for n in rows if rows[n]['tokenizer_is_base'] and rows[n]['base_matches_r47']]
best_same_tok = max(same_tok, key=lambda n: rows[n]['selection']['chrf_pp']) if same_tok else None
out = dict(task='A93', round='R47.19', selection_pool=dict(n=len(sel), rule='dev900 my-zh minus D18/D19 ids; chrF++ corpus, word_order=2; existing R46.8 outputs, no regeneration'),
           candidates=rows, best_by_selection_pool=best, best_same_tokenizer=best_same_tok,
           bound=dict(primary=(best_same_tok or best), reason=('same base + same tokenizer + highest selection-pool chrF++; expanded-tokenizer adapters are reported but are not same-tokenizer systems' if best_same_tok else 'no same-tokenizer candidate'),
                      adapter_sha256=rows[(best_same_tok or best)]['adapter_sha256'], path=CANDS[(best_same_tok or best)][0]),
           distinction='same-budget mechanism control (R47.15 L31/L16/readout, 16384 params, 48 phrases) vs system control (conventional LoRA, ~64M params, 800 steps on the R39-R45 training split); different budgets by design',
           gap=None if best_same_tok else 'no qualified conventional LoRA with the base tokenizer')
(HERE / 'baseline.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(json.dumps(dict(best=out['best_by_selection_pool'], best_same_tokenizer=best_same_tok, bound=out['bound']['primary'], selection={n: rows[n]['selection'] for n in rows}, heldout={n: rows[n]['heldout_D18_D19'] for n in rows},
                      tokenizer={n: rows[n]['tokenizer_is_base'] for n in rows}, trainable={n: rows[n]['trainable'] for n in rows}), ensure_ascii=False, indent=1))
