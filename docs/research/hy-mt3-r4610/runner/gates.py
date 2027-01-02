from plan import *
from collections import Counter
import re
rel=C/'corpus-v12-v11/inbound/release'
mf=rel/'MASTER_MANIFEST_50000_v11.json'
verify(mf,'b941f953b8b9609cbbd8fd818e0e8391173cee93d08194bde2f71c720313b201')
dic=C/'r46-token-cpu-v1/dictionary-Burmese.jsonl'
old=C/'r45-data-v1/inbound/pools/train_zhmy_1p8b/fit.jsonl'
verify(dic,'cebafc524b9b8227546963f1a4717953438a6c925da04d9b582a54bbaf8673bd')
verify(old,'11cae73333b65d97550dc0998282347d49ca7f57aa6b18de5c3816814e6c4cd7')
tok=C/'r469-v1/Q04/tokenizer.json'
verify(tok,'9f42e30c2d8c2a9c4f01f38efa37eb4e8cc6fc58aad8354c3ff7585dcbf8f2cc')
tokens={p['id']:p['content'] for p in read(tok)['added_tokens'] if p['id']>=120818}
print(len(tokens))
assert len(tokens)==1024
freq=Counter()
for l in open(C/'r469-v1/Q04/fit_tokens.jsonl'):
 x=json.loads(l);freq.update(tokens[i] for i in x['prompt_ids']+x['response_ids'] if i in tokens)
Path('fit.txt').write_text('\n'.join(freq)+'\n')
Path('history.sha').write_text(''.join(digest(p)+'  '+str(p)+'\n' for p in [old,dic]))
save(Path('freq.json'),freq)
s=(rel/'run_v100_local_admission.py').read_text().replace('r.get("headword") or ""','r.get("headword") or (r.get("meta") or {}).get("headword_my") or ""')
Path('verify_local.py').write_text(s)
subprocess.run([sys.executable,'verify_local.py','--manifest',mf,'--data-root','source','--frozen-eval-manifest','frozen.sha','--v100-fit-tokens','fit.txt','--mm-dict',dic,'--historical-sha256','history.sha','--output-dir','audit','--dry-run'],check=True)
