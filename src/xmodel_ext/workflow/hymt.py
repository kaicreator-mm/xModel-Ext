"""Offline Hy-MT bilingual SFT. No model or CUDA imports during planning."""
import argparse
from collections import Counter
import gc
import math
import os
from pathlib import Path
import random
import sys
import unicodedata

from ..contracts import DIRECTIONS, canonical, digest, loads, require
from .service import ApplicationService, _atomic_write_json as write

ROLES = ("FIT", "DEV_SELECTION", "RETENTION")
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
TARGETS = {"attention": ATTN, "mlp": MLP, "all": ATTN + MLP}
PROFILES = {"1.8b": ("fp16-lora", 8), "7b": ("nf4-double-fp16-qlora", 12)}
DEFAULTS = dict(rank=16, alpha=32, targets="attention", lr=0.00005, seed=42,
                steps=2, accumulation=4, max_length=512, max_new_tokens=256, attempt=1)


def options(cfg):
    keys = set(cfg) - set(DEFAULTS)
    common = {"project", "model", "profile"}
    require(keys in (common | {"pilot"}, common | set(ROLES)), "invalid recipe fields")
    require(cfg["profile"] in PROFILES, "unsupported profile")
    p = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    for key, upper in dict(rank=128, alpha=512, seed=2**31, steps=1000000,
                           accumulation=256, max_length=4096, max_new_tokens=1024,
                           attempt=1000000).items():
        require(type(p[key]) is int and 1 <= p[key] <= upper, "invalid " + key)
    require(p["accumulation"] % 2 == 0, "even accumulation required for both directions")
    require(type(p["lr"]) is float and 0 < p["lr"] <= 0.01, "invalid lr")
    require(p["targets"] in TARGETS, "invalid targets")
    require("pilot" not in cfg or p["steps"] <= 10, "pilot smoke only")
    return p


def rows_for(service, cfg):
    pid = cfg["project"]
    if "pilot" in cfg:
        from .df13_arms import PILOT_FILES, SEALED_FILE
        from ..data._legacy_jsonl import read_rows, check_data
        root = service.asset(cfg["pilot"])
        for name in ["manifest.json", *PILOT_FILES.values()]:
            require(not (root / name).is_symlink(), "pilot symlink")
        require((root / SEALED_FILE).is_file(), "sealed marker missing")
        counts = recipe(root / "manifest.json")["row_counts"]
        rows = {}
        for role, name in PILOT_FILES.items():
            records = read_rows(root / name)
            require(check_data(records)["role_counts"] == {role: len(records)}
                    and len(records) == counts[role], "pilot role/count mismatch")
            rows[role] = records
        return rows
    from ..data.typed_registry import load_startup_training_admission_from_env
    from ..data.processing import check_partitions
    reg = service._dataset_registry(pid)
    load_startup_training_admission_from_env(reg)
    rows, assets = {}, []
    for role in ROLES:
        require(type(cfg[role]) is list and cfg[role], "missing " + role)
        rows[role] = []
        for item in cfg[role]:
            if role == "FIT":
                require(type(item) is dict and set(item) == {"vid", "credential", "mapping"},
                        "FIT version, credential and mapping required")
                asset = reg.load_typed_for_training(pid, **item)
            else:
                with reg._db() as db:
                    manifest = reg._typed_manifest(db, pid, item)
                require(digest(manifest) == item and manifest["asset"]["role"] == role,
                        "evaluation role mismatch")
                asset = reg.load_typed(pid, item)
            require(asset.kind == "translation" and asset.role == role, "translation role mismatch")
            assets.append(asset)
            rows[role].extend(asset.rows)
    check_partitions(assets)
    return rows


def audit(rows):
    known, seen, counts = {}, set(), {}
    for role in ROLES:
        counts[role] = dict(Counter(r["direction"] for r in rows[role]))
        require(set(counts[role]) == DIRECTIONS, "both directions required for " + role)
        for r in rows[role]:
            values = [" ".join(unicodedata.normalize("NFKC", r[k]).casefold().split())
                      for k in ("source", "target")]
            require(all(values), "empty translation")
            key = (r["direction"], values[0])
            require(key not in seen, "duplicate directional source")
            seen.add(key)
            for tag in [("id", r["id"]), *(("text", v) for v in values),
                        *(("family", f) for f in r.get("ancestor_families", []))]:
                require(known.setdefault(tag, role) == role, "cross-role leakage")
            if "group" in r:
                require(known.setdefault(("group", r["group"]), role) == role, "group leakage")
    return counts


def prepare(service, cfg):
    from .df13_arms import student_ref
    p = options(cfg)
    service.store.project(cfg["project"])
    model = service.asset(cfg["model"])
    ref = student_ref(model)
    rows = rows_for(service, cfg)
    route, minimum = PROFILES[cfg["profile"]]
    body = dict(schema="hymt.zh-my.v1", project=cfg["project"], profile=cfg["profile"],
                route=route, minimum_free_gib=minimum, parameters=p, counts=audit(rows),
                scope="PILOT_ONLY" if "pilot" in cfg else "ADMITTED_FIT",
                model_digest=ref.content_digest, tokenizer_digest=ref.tokenizer_digest,
                data={k: digest(v) for k, v in rows.items()}, recipe_digest=digest(cfg),
                implementation=digest({str(file.relative_to(Path(__file__).parents[1])):
                    file.read_text(encoding="utf8") for file in sorted(Path(__file__).parents[1].rglob("*.py"))}))
    return {**body, "plan_id": digest(body)}, model, rows


def encode(tok, row, limit, train):
    q = chr(96)
    text = row["source"]
    require(row["direction"] in DIRECTIONS, "invalid direction")
    prefix = ("将以下文本翻译为 " + q + "缅甸语" + q + "，注意**只需要输出翻译后的结果，不要额外解释**："
              if row["direction"] == "zh-my" else
              "Translate the following text into " + q + "Chinese" + q +
              ". Note that you should **only output the translated result without any additional explanation**:")
    messages = [dict(role="user", content=prefix + "\n\n" + q + text + q)]
    def render(prompt):
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=prompt,
                                      return_dict=False)
        return list(ids)
    prompt = render(True)
    require(0 < len(prompt) <= limit, "prompt length exceeded")
    if not train:
        return prompt
    messages.append(dict(role="assistant", content=""))
    empty = render(False)
    messages[-1]["content"] = row["target"]
    ids = render(False)
    n = len(prompt)
    require(empty[:n] == prompt and tok.eos_token_id in empty[n:], "chat template prefix/EOS mismatch")
    suffix = empty[n:]
    require(ids[:n] == prompt and len(ids) >= n + len(suffix) and ids[-len(suffix):] == suffix,
            "chat template suffix mismatch")
    end = len(ids) - len(suffix) + suffix.index(tok.eos_token_id)
    require(end > n and end + 1 <= limit, "empty target or sequence too long")
    require(tok.eos_token_id not in ids[n:end], "early EOS in target")
    return ids[:end+1], [-100]*n + ids[n:end+1]


def batches(fit, p):
    rng = random.Random(p["seed"])
    pools = [[i for i, row in enumerate(fit) if row["direction"] == d] for d in sorted(DIRECTIONS)]
    queues = [[], []]
    for _ in range(p["steps"]):
        batch = []
        for j in range(p["accumulation"]):
            i = j % 2
            if not queues[i]:
                queues[i] = pools[i].copy()
                rng.shuffle(queues[i])
            batch.append(queues[i].pop())
        yield batch


def base_model(path, profile):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = {}
    if profile == "7b":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
        trust_remote_code=False, use_safetensors=True, dtype=torch.float16, device_map={"": 0},
        attn_implementation="eager", **kw)
    require(all(v.device.type == "cuda" for v in model.parameters()), "offload unsupported")
    require(bool(getattr(model, "is_loaded_in_4bit", False)) == (profile == "7b"), "precision mismatch")
    size = model.num_parameters()
    low, high = (5e9, 9e9) if profile == "7b" else (1.4e9, 2.3e9)
    require(low <= size <= high, "wrong model size for profile")
    return model


def fit_adapter(base, plan, fit, encoded, out, update):
    import torch
    from peft import get_peft_model, LoraConfig, prepare_model_for_kbit_training
    from ..adapters.training import _files
    p = plan["parameters"]
    base.config.use_cache = False
    if plan["profile"] == "7b":
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = TARGETS[p["targets"]]
    names = {n.split(".")[-1] for n, _ in base.named_modules()}
    require(set(targets) <= names, "missing LoRA targets")
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=p["rank"],
        lora_alpha=p["alpha"], lora_dropout=0., target_modules=targets, bias="none"))
    model.train()
    params = []
    for name, v in model.named_parameters():
        if v.requires_grad:
            require("lora_" in name and v.dtype == torch.float32, "FP32 adapters only")
            params.append(v)
    require(params, "no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=p["lr"], weight_decay=0., foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    tokens = retries = 0
    used = set()
    for step, batch in enumerate(batches(fit, p), 1):
        for retry in range(10):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.
            for i in batch:
                ids, labels = encoded[i]
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=torch.tensor([ids], device="cuda"),
                                 labels=torch.tensor([labels], device="cuda")).loss / len(batch)
                require(math.isfinite(loss.item()), "nonfinite loss")
                loss_sum += loss.item()
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            if not torch.isfinite(norm):
                scaler.update(new_scale=scaler.get_scale()/2)
                retries += 1
                continue
            require(norm.item() > 0, "zero gradient")
            scaler.step(optimizer)
            scaler.update()
            break
        else:
            raise ValueError("persistent gradient overflow")
        tokens += sum(sum(t != -100 for t in encoded[i][1]) for i in batch)
        used.update(batch)
        update("TRAIN", step=step, loss=loss_sum, supervised_tokens=tokens)
    require(all(torch.isfinite(v).all().item() for v in params), "nonfinite adapter")
    require(any(v.detach().count_nonzero().item() for n,v in model.named_parameters()
                if "lora_B." in n), "unchanged adapter")
    model.save_pretrained(out, safe_serialization=True)
    require((out/"adapter_model.safetensors").is_file(), "missing adapter weights")
    return dict(steps=step, supervised_tokens=tokens, unique_rows=len(used), retries=retries,
                trainable=sum(v.numel() for v in params), adapter_digest=digest(_files(out)))


def evaluate(model, tok, rows, p, update, arm):
    import torch
    from sacrebleu.metrics import CHRF
    scorer = CHRF(word_order=2)
    report = {}
    model.eval()
    with torch.inference_mode():
        for role in ROLES[1:]:
            report[role] = {}
            for direction in sorted(DIRECTIONS):
                refs, preds, cut = [], [], 0
                subset = [r for r in rows[role] if r["direction"] == direction]
                for i, r in enumerate(subset):
                    if i % 16 == 0:
                        update(arm, role=role, direction=direction, completed=i, total=len(subset))
                    x = torch.tensor([encode(tok, r, p["max_length"], False)], device="cuda")
                    y = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                        do_sample=False, num_beams=1, max_new_tokens=p["max_new_tokens"],
                        eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id,
                        return_dict_in_generate=False, use_cache=True)[0, x.size(1):].tolist()
                    cut += int(tok.eos_token_id not in y)
                    preds.append(tok.decode(y, skip_special_tokens=True).strip())
                    refs.append(r["target"])
                report[role][direction] = dict(n=len(refs), empty=preds.count(""), truncated=cut,
                    corpus=scorer.corpus_score(preds, [refs]).score, output_digest=digest(preds),
                    sentence=sum(scorer.sentence_score(a, [b]).score
                                 for a,b in zip(preds, refs))/len(refs))
    return report


def compare(before, after):
    delta = {}
    for role in ROLES[1:]:
        delta[role] = {}
        for d in sorted(DIRECTIONS):
            a, b = before[role][d], after[role][d]
            require(a["n"] == b["n"] > 0, "unmatched evaluation")
            delta[role][d] = {k: b[k]-a[k] for k in ("corpus", "sentence", "empty", "truncated")}
    return dict(M0=before, M1=after, delta=delta, metric="chrF++",
                semantic="UNVERIFIED", adoption="NOT_DETERMINED", holdout_read=False)


def run(plan, path, rows, out, update):
    from importlib.metadata import version
    from .gpu_slot import slot
    from .df13_cuda import attach_adapter
    from .df13_arms import student_ref
    from ..adapters.training import _files
    import torch
    from transformers import AutoTokenizer, set_seed
    profile = plan["profile"]
    packages = ["torch", "peft", "transformers", "accelerate", "sacrebleu"]
    if profile == "7b":
        packages.append("bitsandbytes")
    versions = {k: version(k) for k in packages}
    p = plan["parameters"]
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
    require(tok.chat_template and type(tok.eos_token_id) is int, "missing model template/EOS")
    encoded = [encode(tok, row, p["max_length"], True) for row in rows["FIT"]]
    with slot(plan["minimum_free_gib"] * 1024**3) as gpu:
        require(tuple(gpu["capability"]) >= (7, 0), "requires SM70 or newer")
        write(out/"environment.json", dict(packages=versions, gpu=gpu))
        torch.cuda.reset_peak_memory_stats()
        set_seed(p["seed"])
        update("LOAD_M0")
        base = base_model(path, profile)
        before = evaluate(base, tok, rows, p, update, "M0")
        write(out/"M0.json", before)
        del base
        gc.collect()
        torch.cuda.empty_cache()
        update("LOAD_FIT")
        set_seed(p["seed"])
        adapter = out/"adapter"
        train = fit_adapter(base_model(path, profile), plan, rows["FIT"], encoded, adapter, update)
        write(out/"training.json", train)
        gc.collect()
        torch.cuda.empty_cache()
        update("RELOAD")
        require(digest(_files(adapter)) == train["adapter_digest"], "adapter changed")
        model = attach_adapter(base_model(path, profile), adapter)
        from peft import get_peft_model_state_dict
        from safetensors.torch import load_file
        saved = load_file(str(adapter/"adapter_model.safetensors"), device="cpu")
        loaded = get_peft_model_state_dict(model)
        require(bool(saved) and set(saved) == set(loaded) and
                all(torch.equal(v, loaded[k].detach().cpu()) for k,v in saved.items()),
                "reloaded adapter differs from saved weights")
        del saved, loaded
        after = evaluate(model, tok, rows, p, update, "M1")
        require(student_ref(path).content_digest == plan["model_digest"], "model changed")
        result = dict(plan_id=plan["plan_id"], training=train, peak_bytes=torch.cuda.max_memory_allocated(),
                      **compare(before, after))
        write(out/"ledger.json", result, exclusive=True)
        update("COMPLETE", result=result)


def directory(service, pid):
    service.store.project(pid)
    return service.root/"hymt"/pid


def recipe(path):
    return loads(Path(path).read_text(encoding="utf8"))


def execute(service, cfg, approval=None):
    plan, path, rows = prepare(service, cfg)
    folder = directory(service, plan["project"])
    key = plan["plan_id"]
    if approval is None:
        write(folder/(digest(cfg)+".json"), plan)
        return plan
    require(approval == key and recipe(folder/(digest(cfg)+".json")) == plan,
            "plan changed or not approved")
    out = folder/key
    out.mkdir(parents=True, exist_ok=False)
    write(out/"plan.json", plan)

    def update(state, **fields):
        write(out/"status.json", dict(state=state, pid=os.getpid(), plan_id=key, **fields))
    update("PREFLIGHT")
    try:
        run(plan, path, rows, out, update)
    except BaseException as exc:
        update("FAILED", error=type(exc).__name__)
        raise
    return recipe(out/"status.json")


def verify(folder, plan):
    from ..adapters.training import _files
    ledger = recipe(folder/"ledger.json")
    state = recipe(folder/"status.json")
    require(state["state"] == "COMPLETE" and recipe(folder/"plan.json") == plan
            and state["plan_id"] == ledger["plan_id"] == plan["plan_id"]
            and ledger == state["result"] and ledger["training"] == recipe(folder/"training.json")
            and ledger["training"]["steps"] == plan["parameters"]["steps"]
            and ledger["M0"] == recipe(folder/"M0.json")
            and ledger["delta"] == compare(ledger["M0"], ledger["M1"])["delta"]
            and digest(_files(folder/"adapter")) == ledger["training"]["adapter_digest"],
            "ledger or adapter changed")
    return state


def install(app, service):
    """Opt-in launch of a pinned server recipe only. No browser paths or credentials."""
    import subprocess
    import threading
    from fastapi import HTTPException
    config = os.getenv("XMODEL_EXT_HYMT_RECIPE")
    if not config:
        return
    config = str(Path(config).resolve(strict=True))
    cfg = recipe(config)
    options(cfg)
    route = "/api/v1/projects/{project_id}/hymt"

    def current(pid):
        if cfg["project"] != pid:
            raise HTTPException(404)
        root = directory(service, pid)
        file = root/(digest(cfg)+".json")
        if not file.is_file():
            raise HTTPException(409, "prepare the server recipe first")
        plan = recipe(file)
        key = plan.pop("plan_id")
        require(key == digest(plan) and plan["recipe_digest"] == digest(cfg), "stale plan")
        return {**plan, "plan_id": key}, root/key

    @app.get(route)
    def status(project_id: str):
        plan, folder = current(project_id)
        status_file = folder/"status.json"
        state = recipe(status_file) if status_file.exists() else {
            "state": "SUBMITTED" if folder.with_suffix(".log").exists() else "PLANNED"}
        if state["state"] == "COMPLETE":
            state = verify(folder, plan)
        if state["state"] not in {"PLANNED", "SUBMITTED", "COMPLETE", "FAILED"} and os.name == "posix":
            try:
                os.kill(state["pid"], 0)
            except ProcessLookupError:
                state["state"] = "INTERRUPTED"
        return dict(plan=plan, status=state)

    @app.post(route, status_code=202)
    def start(project_id: str, body: dict):
        plan, folder = current(project_id)
        require(body == {"approve_gpu": True, "plan_id": plan["plan_id"]}
                and body["approve_gpu"] is True, "explicit approval required")
        require(recipe(config) == cfg and not folder.exists(), "changed or existing run")
        cmd = [sys.executable, "-m", "xmodel_ext.workflow.hymt", "--state", str(service.root),
               "--recipe", config, "--approve-gpu", plan["plan_id"]]
        for root in service.approved_roots:
            cmd.extend(["--approved-root", str(root)])
        log = folder.with_suffix(".log")
        try:
            stream = log.open("xb")
        except FileExistsError:
            raise HTTPException(409, "already submitted")
        try:
            with stream:
                child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            write(folder/"status.json", dict(state="FAILED", error="LAUNCH_FAILED"))
            raise
        def reap():
            if child.wait() and not (folder/"status.json").exists():
                write(folder/"status.json", dict(state="FAILED", error="PLAN_OR_WORKER_FAILED"))
        threading.Thread(target=reap, daemon=True).start()
        return {"plan_id": plan["plan_id"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--approved-root", action="append", required=True)
    parser.add_argument("--recipe", required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--approve-gpu", metavar="PLAN_ID")
    actions.add_argument("--verify", metavar="PLAN_ID")
    args = parser.parse_args()
    service = ApplicationService(args.state, approved_roots=args.approved_root)
    cfg = recipe(args.recipe)
    if args.verify:
        plan, _, _ = prepare(service, cfg)
        require(plan["plan_id"] == args.verify, "plan changed")
        result = verify(directory(service, plan["project"])/args.verify, plan)
    else:
        result = execute(service, cfg, args.approve_gpu)
    print(canonical(result).decode())


if __name__ == "__main__":
    main()
