"""R7 native CPU interface research, synthetic fixtures only, no model acquisition."""
import hashlib
import json
import unicodedata
from collections import Counter

from datasets import Dataset
from sacrebleu.metrics import CHRF
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, LogitsProcessor, LogitsProcessorList

def check(ok, message):
    if not ok:
        raise ValueError(message)

def normalize(text):
    return unicodedata.normalize("NFC", text)

def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()

def evaluate(rows, hypotheses):
    check(len(rows) == len(hypotheses) and len(rows) > 0, "denominator mismatch")
    check(len({r["id"] for r in rows}) == len(rows), "duplicate reference")
    actual = {h["id"]: h for h in hypotheses}
    check(len(actual) == len(hypotheses) and set(actual) == {r["id"] for r in rows},
          "missing or duplicate outputs")
    results = {}
    for direction in sorted({r["direction"] for r in rows}):
        group = [r for r in rows if r["direction"] == direction]
        pred, ref = [], []
        flags = Counter()
        for row in group:
            h = actual[row["id"]]
            status = h["status"]
            check(status in {"EOS", "LENGTH", "FAILED"}, "invalid stop reason")
            text = normalize(h["text"])
            # Incomplete output is counted as unsuccessful, even if partial
            # text matches; this strict score is distinct from raw-text chrF.
            if status != "EOS" or not text.strip():
                flags["incomplete"] += 1
                pred.append("")
            else:
                flags["complete"] += 1
                pred.append(text)
            ref.append(normalize(row["target"]))
        metric = CHRF(char_order=6, word_order=2, beta=2, lowercase=False)
        score = metric.corpus_score(pred, [ref]).score
        results[direction] = {"n": len(group), "complete": flags["complete"],
                              "incomplete": flags["incomplete"], "strict_chrfpp": score,
                              "signature": str(metric.get_signature())}
    return results

def main():
    torch.set_num_threads(1)
    # Distinct family IDs and directions are synthetic engineering fixtures.
    rows = [
        {"id":"a","group":"g1","role":"FIT","direction":"zh-my","source":"你好","target":"မင်္ဂလာပါ"},
        {"id":"b","group":"g2","role":"DEV_SELECTION","direction":"zh-my","source":"谢谢","target":"ကျေးဇူးတင်ပါတယ်"},
        {"id":"c","group":"g3","role":"DEV_SELECTION","direction":"my-zh","source":"နေကောင်းလား","target":"你好吗"},
        {"id":"d","group":"g4","role":"INDEPENDENT_EVAL","direction":"my-zh","source":"ရေ","target":"水"},
    ]
    ds = Dataset.from_list(rows)
    normal = ds.map(lambda r: {"source_nfc": normalize(r["source"]),
                               "target_nfc": normalize(r["target"]),
                               "row_sha256": identity(dict(r))})
    parts = {role: normal.filter(lambda r: r["role"] == role)
             for role in ("FIT","DEV_SELECTION","INDEPENDENT_EVAL")}
    groups = {k: set(v["group"]) for k,v in parts.items()}
    check(all(not groups[a] & groups[b] for a in groups for b in groups if a!=b),
          "group leakage")
    check(sum(map(len,parts.values())) == len(rows), "role partition lost rows")
    print("DATASETS_NATIVE_PASS", {k:len(v) for k,v in parts.items()}, flush=True)
    dev = list(parts["DEV_SELECTION"])
    exact = [{"id":r["id"],"text":r["target"],"status":"EOS"} for r in dev]
    result = evaluate(dev, exact)
    check(all(abs(x["strict_chrfpp"]-100)<1e-6 for x in result.values()), "exact score")
    failed = [dict(x,status="LENGTH") if x["id"]=="b" else x for x in exact]
    result2 = evaluate(dev, failed)
    check(result2["zh-my"]["strict_chrfpp"]==0 and result2["zh-my"]["incomplete"]==1
          and result2["my-zh"]["strict_chrfpp"]>99.99, "incomplete denominator")
    try:
        evaluate(dev, exact[:1])
    except ValueError:
        pass
    else:
        raise AssertionError("missing output accepted")
    print("SACREBLEU_NATIVE_PASS",json.dumps({"exact":result,"truncated":result2}),flush=True)
    # Model is random and tiny. Deterministic forced-token processor only
    # exercises actual generate() and stop reason handling; no quality claim.
    torch.manual_seed(7)
    cfg = Qwen3Config(vocab_size=16, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,
                      head_dim=8,max_position_embeddings=32,pad_token_id=0,eos_token_id=2)
    model = Qwen3ForCausalLM(cfg).eval()
    inputs = torch.tensor([[3,4]])
    class Force(LogitsProcessor):
        def __init__(self, token): self.token=token
        def __call__(self, input_ids, scores):
            scores.fill_(float("-inf"))
            scores[:,self.token]=0
            return scores
    with torch.inference_mode():
        for token,expected in ((2,"EOS"),(5,"LENGTH")):
            out=model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                               max_new_tokens=3,do_sample=False,
                               logits_processor=LogitsProcessorList([Force(token)]))
            tail=out[0,inputs.shape[1]:].tolist()
            stop="EOS" if tail and tail[-1]==2 else "LENGTH"
            check(stop==expected and len(tail)==(1 if expected=="EOS" else 3),
                  "native generate stop mismatch")
            print("NATIVE_GENERATE",stop,tail,flush=True)
    print("NATIVE_CPU_DATA_EVAL_PROBE_PASS",flush=True)

if __name__=="__main__":
    main()
