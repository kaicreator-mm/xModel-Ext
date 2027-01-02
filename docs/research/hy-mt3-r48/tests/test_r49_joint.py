"""Stage-two R49 research correctness tests (pure CPU + handler logic, no torch)."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
import sys
sys.path.insert(0, str(PKG))

import common as C  # noqa: E402
import modeling as M  # noqa: E402
import handlers_r49 as H49  # noqa: E402

SEEDS = (47, 83, 131)


class FakeCtx:
    def __init__(self, root, documents=None, statuses=None):
        self.root = Path(root)
        self.task = "TEST"
        self.attempt = 1
        self.attempt_dir = self.root / "tasks" / self.task / "attempt-1"
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        self.documents = dict(documents or {})
        self.statuses = dict(statuses or {})
        self.written = {}
        self.artifacts = {}

    def path(self, name):
        return self.attempt_dir / name

    def log(self, *args):
        pass

    def prior_status(self, task):
        if task in self.statuses:
            return self.statuses[task]
        if any(k[0] == task for k in self.documents):
            return "DONE"
        return "SKIPPED"

    def done_artifact(self, task, name):
        v = self.documents.get((task, name))
        if v is None:
            return None
        p = Path(v) if isinstance(v, (str, Path)) else None
        if p is not None and p.is_file():
            return p
        return None

    def done_json(self, task, name):
        if (task, name) not in self.documents:
            raise FileNotFoundError(f"missing {task}/{name}")
        v = self.documents[(task, name)]
        if isinstance(v, (str, Path)):
            return json.loads(Path(v).read_text(encoding="utf-8"))
        return v

    def write_json(self, name, obj):
        self.written[name] = obj
        p = self.path(name)
        C.write_json_atomic(p, obj)
        self.artifacts[name] = C.sha256_file(p)
        return self.artifacts[name]

    def write_text(self, name, text):
        self.written[name] = text
        p = self.path(name)
        C.write_text_atomic(p, text)
        return self.artifacts.update({name: C.sha256_file(p)})

    def register_file(self, name, path=None):
        p = Path(path) if path else self.path(name)
        sha = C.sha256_file(p)
        self.artifacts[str(name)] = sha
        return sha


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def make_paths(root: Path) -> dict:
    base = root / "base"
    q04 = root / "q04"
    q07 = root / "q07"
    adapter_q07 = q07 / "pilot" / "out" / "adapter"
    rank_pat = {f"model.layers.{L}.self_attn.q_proj": (64 if L % 2 == 0 else 32) for L in range(32)}
    q07_plan_obj = {"steps": 7546, "train_seconds": 12345.0,
                    "recipe": {"lr": 5e-5, "clip": 1.0, "warmup_share": 0.05, "rank": rank_pat}}
    q07_cfg_obj = {"r": 64, "lora_alpha": 128, "rank_pattern": rank_pat}
    files = {
        "base_model": _write(base / "model.safetensors", b"base-model-weights-v1"),
        "base_tokenizer": _write(base / "tokenizer.json", b'{"base_vocab":120818}'),
        "q07_adapter": _write(adapter_q07 / "adapter_model.safetensors", b"q07-adapter-weights"),
        "q07_config": _write(adapter_q07 / "adapter_config.json", json.dumps(q07_cfg_obj).encode()),
        "q07_plan": _write(q07 / "pilot" / "plan.json", json.dumps(q07_plan_obj).encode()),
        "q04_init": _write(q04 / "init.safetensors", b"q04-init-rows"),
        "fit_tokens_q07": _write(root / "fit_tokens.jsonl", b'{"id":"fit0"}\n'),
        "base_tokenizer_config": _write(base / "tokenizer_config.json", b"{}"),
        "base_config": _write(base / "config.json", b'{"vocab_size":120818}'),
        "base_generation_config": _write(base / "generation_config.json", b'{"eos_token_id":120020}'),
        "base_chat_template": _write(base / "chat_template.jinja", b"{{ messages }}"),
    }
    _write(q04 / "tokenizer.json", b'{"q04_vocab":121842}')
    _write(q04 / "tokenizer_config.json", b"{}")
    ids = {
        "base_model_sha256": C.sha256_file(files["base_model"]),
        "base_tokenizer_sha256": C.sha256_file(files["base_tokenizer"]),
        "q07_adapter_sha256": C.sha256_file(files["q07_adapter"]),
        "q04_init_sha256": C.sha256_file(files["q04_init"]),
    }
    return {
        "base_dir": base, "q04_dir": q04, "q07_dir": q07,
        "base_tok_dir": str(base), "q04_tok_dir": str(q04),
        "q04_init": str(q04 / "init.safetensors"),
        "base_model_path": str(base / "model.safetensors"),
        "q07_adapter_dir": str(adapter_q07),
        "files": {k: str(v) for k, v in files.items()},
        **ids,
    }


def make_dev_rows(per_dir: int = 20) -> list[dict]:
    rows = []
    for d in ("zh-my", "my-zh"):
        for i in range(per_dir):
            ref = "၂၆၃ ကျပ် ၃ မိနစ်" if d == "zh-my" else "支付 263 缅元 3 分钟"
            rows.append({
                "id": f"{d}-{i}", "direction": d, "source": f"src-{d}-{i}",
                "reference": ref, "semantic_family": f"{d}-fam-{i % 10}",
                "domain": "general", "budget": 64,
                "token_record_sha256": C.sha256_obj({"id": f"{d}-{i}"}),
            })
    return rows


def make_lock(paths: dict, *, n_boot: int = 60, dev_rows: list | None = None) -> dict:
    n = len([r for r in (dev_rows or []) if r["direction"] == "zh-my"]) or 450
    schedule = [["row-a", "row-b"] for _ in range(4)]
    fpaths = paths["files"]
    id_keys = ("base_model", "base_tokenizer", "base_tokenizer_config", "base_config",
               "base_generation_config", "base_chat_template", "q07_adapter", "q07_config",
               "q07_plan", "fit_tokens_q07")
    return {
        "identities": {k: C.sha256_file(fpaths[k]) for k in id_keys},
        "training_short": {
            "steps": 200, "per_direction": 8, "effective_batch": 16,
            "lr": 1e-4, "warmup_share": 0.05, "clip": 1.0, "optimizer": "AdamW", "microbatch": 8,
            "direction_weights": {"zh-my": 0.75, "my-zh": 0.25},
            "seeds": {"primary": 47, "finalists": [83, 131]},
            "schedule": schedule, "schedule_sha256": C.sha256_obj(schedule),
            "q07_reference_recipe": {"lr": 5e-5, "clip": 1.0, "steps": 7546, "rank_pattern_present": True},
            "budget": {"attn_rank_units": 256, "params_per_unit": 62464},
        },
        "dev_eval": {"rows": len(dev_rows) if dev_rows else 900, "per_direction": n},
        "scoring": {"bootstrap": {"n_boot": n_boot, "seed": 47}},
        "_paths": paths,
        "thresholds_frozen": {
            "target_direction": "zh-my", "other_direction": "my-zh",
            "shortlist": {
                "seeds_required": 3, "target_direction_improving_seeds_min": 2,
                "other_direction_comet_point_diff_min": -0.005,
                "no_confirmed_new_critical_error": True,
                "rank_and_mask_must_beat_strongest_simple_control": True,
            },
            "full_efficacy": {"primary_ci95_lower_gt": 0.0, "other_ci95_lower_ge": -0.005},
            "efficiency": {"both_ci95_lower_ge": -0.005, "target_p50_or_total_train_time_reduction_ge": 0.15},
        },
        "_test_schedule_sha": C.sha256_obj(schedule),
    }


def uniform_spec(units: int = 256) -> dict:
    u = C.allocate_rank_units(32, units)
    return {"name": "uniform", "layers": "all", "total_units": sum(u),
            "units_by_layer": {str(L): u[L] for L in range(32)}}


def run_identity(run: dict) -> dict:
    spec = run.get("lora_spec") or {}
    return {
        "base_model_sha256": run.get("base_model_sha256"),
        "n_new": run.get("n_new", 0),
        "tok_dir": run.get("tok_dir"),
        "tokenizer_files_sha256": run.get("tokenizer_files_sha256"),
        "units_by_layer": {str(k): int(v) for k, v in (spec.get("units_by_layer") or {}).items() if int(v) > 0},
        "schedule_sha256": run.get("schedule_sha256"),
        "data_identity_sha256": run.get("data_sha256"),
        "seed": run.get("seed"),
        "steps": run.get("steps"),
    }


def make_run(root: Path, arm: str, seed: int, dev_rows: list, lock: dict, *,
             z_diff: float = 0.0, m_diff: float = 0.0, chrf_diff: float = 0.0,
             trans_fn=None, lora_spec=None, n_new: int = 0, tok_dir=None,
             schedule_sha=None, data_sha: str = "data-sha",
             train_seconds: float = 100.0, p50: float = 0.4, lr=None,
             steps: int = 200, write_files: bool = True, attempt: int = 1, microbatch=None) -> dict:
    import uuid
    rdir = root / f"{arm.replace(':', '_')}_seed{seed}_{uuid.uuid4().hex[:8]}"
    rdir.mkdir(parents=True, exist_ok=True)
    spec = copy.deepcopy(lora_spec or uniform_spec())
    if "units_by_layer" not in spec:
        layers = list(range(32)) if spec.get("layers") == "all" else list(spec["layers"])
        us = C.allocate_rank_units(len(layers), int(spec.get("total_units", 256)))
        spec["units_by_layer"] = {str(L): u for L, u in zip(layers, us)}
    spec["layers"] = sorted(int(k) for k, v in spec["units_by_layer"].items() if int(v) > 0)
    spec["total_units"] = sum(int(v) for v in spec["units_by_layer"].values())
    ts = lock["training_short"]
    lr = ts["lr"] if lr is None else lr
    schedule_sha = schedule_sha if schedule_sha is not None else ts["schedule_sha256"]
    if tok_dir is None:
        if "_paths" in lock and n_new == 0:
            tok_dir = lock["_paths"]["base_tok_dir"]
        elif "_paths" in lock and n_new == 1024:
            tok_dir = lock["_paths"]["q04_tok_dir"]
        else:
            tok_dir = str(root / f"tok_{n_new}")
    tok_dir = Path(tok_dir)
    assert not str(tok_dir).startswith(str(Path.home() / ".cache")), f"fixture must not write user cache: {tok_dir}"
    tok_dir.mkdir(parents=True, exist_ok=True)
    if not (tok_dir / "tokenizer.json").is_file():
        _write(tok_dir / "tokenizer.json", json.dumps({"vocab_tag": tok_dir.name}).encode())
        _write(tok_dir / "tokenizer_config.json", b"{}")
    tok_files = H49.tokenizer_file_hashes(tok_dir)
    adapter_dir = rdir / "adapter"
    _write(adapter_dir / "adapter_model.safetensors", f"adapter-{arm}-{seed}-{z_diff}".encode())
    _write(adapter_dir / "adapter_config.json", json.dumps({"r": spec["total_units"]}).encode())
    rows_path = None
    rows_sha = None
    if n_new:
        rp = _write(rdir / "rows.safetensors", f"rows-{arm}-{seed}".encode())
        rows_path, rows_sha = str(rp), C.sha256_file(rp)
    outputs, item_scores = [], {}
    for r in dev_rows:
        d = r["direction"]
        cm = 0.80 + (z_diff if d == "zh-my" else m_diff)
        tr = trans_fn(r) if trans_fn else r["reference"]
        capped = False
        outputs.append({"id": r["id"], "direction": d, "reference": r["reference"],
                        "semantic_family": r["semantic_family"], "domain": r.get("domain", "general"),
                        "translation": tr, "capped": capped, "seconds": 0.5, "arm": arm,
                        "new_ids": int(bool(n_new and d == "zh-my")),
                        "new_token_ids": ([120818] if n_new and d == "zh-my" else [])})
        item_scores[r["id"]] = {"comet": cm, "chrfpp": 50.0 + chrf_diff}
    odir = rdir / "eval"
    odir.mkdir(parents=True, exist_ok=True)
    op, sp = odir / "outputs.jsonl", odir / "scores.jsonl"
    with op.open("w", encoding="utf-8") as f:
        for x in outputs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with sp.open("w", encoding="utf-8") as f:
        for rid, sc in item_scores.items():
            f.write(json.dumps({"id": rid, **sc}) + "\n")
    ckpt = _write(rdir / "checkpoint.pt", f"ckpt-{arm}-{seed}".encode())
    base_sha = lock["identities"]["base_model"]
    tmap = tok_files
    ad_sha = C.sha256_file(adapter_dir / "adapter_model.safetensors")
    tok_agg_sha = C.sha256_obj(tmap)
    tok_json_sha = tmap["tokenizer.json"]
    run = {
        "status": "DONE", "arm": arm, "seed": seed, "initialization_seed": seed, "steps": steps, "n_new": n_new,
        "vocab_size": M.ORIG_VOCAB + n_new, "tok_dir": str(tok_dir),
        "tokenizer_files": tmap, "tokenizer_files_sha256": tok_agg_sha,
        "tokenizer_sha256": tok_json_sha, "tokenizer_json_sha256": tok_json_sha,
        "base_tokenizer_sha256": lock["identities"]["base_tokenizer"],
        "base_model_sha256": base_sha,
        "spec": spec if lora_spec is not None or True else None, "lora_spec": spec,
        "adapter_dir": str(adapter_dir),
        "adapter_sha256": ad_sha,
        "adapter_config_sha256": C.sha256_file(adapter_dir / "adapter_config.json"),
        "rows_path": rows_path, "rows_sha256": rows_sha,
        "schedule_sha256": schedule_sha, "data_sha256": data_sha, "data_identity_sha256": data_sha,
        "lr": lr, "row_lr": None, "warmup_share": ts.get("warmup_share"), "clip": ts.get("clip"),
        "optimizer": ts.get("optimizer"), "microbatch": (ts.get("microbatch", 8) if microbatch is None else microbatch),
        "base_microbatch": ts.get("microbatch", 8), "attempt": int(attempt),
        "effective_batch": ts.get("effective_batch", 16),
        "accumulation_rule": "sum_of_part_row_means_weighted_by_part_rows_over_group_rows; direction_weights_applied_per_direction; partition_invariant_equivalent_accumulation; single_optimizer_step_per_schedule_batch", "accumulation_equivalent": True,
        "microbatch_ladder": [8, 4, 2, 1],
        "direction_weights": ts.get("direction_weights"),
        "train_seconds": train_seconds, "total_train_seconds": train_seconds,
        "metrics": {"directions": {d: {"comet_mean": 0.99} for d in ("zh-my", "my-zh")}},
        "outputs_path": str(op), "scores_path": str(sp),
        "outputs_sha256": C.sha256_file(op), "scores_sha256": C.sha256_file(sp),
        "item_scores": item_scores, "outputs": outputs,
        "checkpoint_path": str(ckpt), "checkpoint_sha256": C.sha256_file(ckpt), "checkpoint_step": steps,
        "source_context": {"n_new": n_new, "tok_dir": str(tok_dir), "tokenizer_files_sha256": tok_agg_sha,
                           "base_model_sha256": base_sha},
        "timing": {"target_p50_seconds": p50, "repeats": 3, "warmup_items": 2,
                   "protocol": "greedy num_beams=1 repetition_penalty=1.0 per-row frozen budgets; warmup then timed repeats; batch=1; CUDA synchronized",
                   "protocol_id": "hy-mt3-greedy-latency-v1", "target_direction": "zh-my",
                   "adapter_sha256": ad_sha, "base_model_sha256": base_sha,
                   "by_direction": {"zh-my": {"p50_seconds": p50, "p95_seconds": p50 * 1.2},
                                    "my-zh": {"p50_seconds": p50, "p95_seconds": p50 * 1.2}}},
    }
    run["training_identity"] = run_identity(run)
    run["training_identity_sha256"] = C.sha256_obj(run["training_identity"])
    return run


def per_seed_map(runs: list[dict]) -> dict:
    return {str(r["seed"]): r for r in runs}


def seed47_arm(runs: list[dict]) -> dict:
    top = {k: v for k, v in runs[0].items()}
    top["per_seed"] = {str(r["seed"]): r for r in runs}
    return top


def make_producer_docs(root: Path, lock: dict, dev_rows: list, *, rep_positive=True,
                       freq_seed47_only=False, rep_z_diffs=(0.05, 0.05, 0.05)) -> tuple[dict, dict]:
    tok_q04 = lock["_paths"]["q04_tok_dir"]
    orig = [make_run(root, "orig1024", s, dev_rows, lock, z_diff=0.0, n_new=1024, tok_dir=tok_q04) for s in SEEDS]
    rep = [make_run(root, "rep256", s, dev_rows, lock, z_diff=rep_z_diffs[i], n_new=256) for i, s in enumerate(SEEDS)]
    freq = [make_run(root, "freq256", s, dev_rows, lock, z_diff=0.04 if rep_positive else -0.02, n_new=256)
            for s in (SEEDS if not freq_seed47_only else (47,))]
    sel_arms = {
        "orig1024": {**seed47_arm(orig), "selection_ids": []},
        "rep256": {**seed47_arm(rep), "selection_ids": [120818 + i for i in range(256)]},
        "freq256": {**seed47_arm(freq), "selection_ids": [120818 + i for i in range(100, 356)]},
    }
    g01 = {"status": "DONE", "arms": sel_arms}
    vg = {"status": "DONE", "passed_seed47_screening": ["vocab:rep256"] if rep_positive else [],
          "selected_expansion": "vocab:rep256" if rep_positive else None,
          "comparisons": {"vocab": {}, "td": {}, "layers": {}},
          "fallback": {"vocab_arm": "orig1024"}}
    td = {"status": "DONE", "arms": {}}
    tied = {"status": "DONE", "arms": {}}
    layers = {"status": "DONE", "arms": {}}
    gate48 = {"status": "DONE", "rank_supported": False, "language_supported": False, "schemes": {}}
    docs = {
        ("R48C02", "lock.json"): lock,
        ("R48C03", "baseline.json"): {"fixed_reference": "q07", "arms": {}},
        ("R48C14", "R48-final.json"): {"status": "DONE"},
        ("R48C13", "gate48.json"): gate48,
        ("R49C03", "vocab-gate.json"): vg,
        ("R49G01", "selection.json"): g01,
        ("R49G03", "td.json"): td,
        ("R49G04", "tied.json"): tied,
        ("R49G05", "layers.json"): layers,
    }
    statuses = {"R49G06": "SKIPPED", "R49G07": "SKIPPED", "R49G08": "SKIPPED"}
    return docs, statuses


# --------------------------------------------------------------------------- C05
class TestC05Confirmation:
    def test_positive_three_seed_and_two_of_three(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(16)
        lock = make_lock(paths, dev_rows=dev)
        ctrl = {s: make_run(tmp_path, "orig1024", s, dev, lock, z_diff=0.0) for s in SEEDS}
        cand = {s: make_run(tmp_path, "rep256", s, dev, lock, z_diff=d)
                for s, d in zip(SEEDS, (0.05, -0.01, 0.03))}  # exactly 2 of 3 improve
        r = H49.evaluate_candidate_shortlist(cand, ctrl, dev, lock, candidate_id="vocab:rep256", kind="vocab_recipe")
        assert r["status"] == "CONFIRMED" and r["passed"] is True
        assert r["improving_seeds"] == 2 and r["other_direction_ok"] is True
        assert r["negative"] is False and r["seeds"] == [47, 83, 131]

    def test_negative_target_other_and_critical_rules(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(16)
        lock = make_lock(paths, dev_rows=dev)
        ctrl = {s: make_run(tmp_path, "orig1024", s, dev, lock) for s in SEEDS}
        # Only 1 of 3 target improvements: complete evidence -> NEGATIVE, not NOT_CONFIRMED.
        one = {s: make_run(tmp_path, "one", s, dev, lock, z_diff=d) for s, d in zip(SEEDS, (0.05, -0.01, -0.02))}
        r1 = H49.evaluate_candidate_shortlist(one, ctrl, dev, lock, candidate_id="one")
        assert r1["status"] == "NEGATIVE" and r1["negative"] is True and r1["passed"] is False
        # Other direction -0.006 < frozen -0.005 in one seed -> NEGATIVE.
        other_bad = {s: make_run(tmp_path, "ob", s, dev, lock, z_diff=0.05, m_diff=(-0.006 if s == 83 else 0.0))
                     for s in SEEDS}
        r2 = H49.evaluate_candidate_shortlist(other_bad, ctrl, dev, lock, candidate_id="ob")
        assert r2["status"] == "NEGATIVE" and r2["other_direction_ok"] is False
        # Confirmed new critical error in one seed -> NEGATIVE despite COMET gain.
        def bad_tr(r):
            if r["id"] == "zh-my-0":
                return "၉၉၉ ကျပ် ၃ မိနစ်"
            return r["reference"]
        crit = {s: make_run(tmp_path, "cr", s, dev, lock, z_diff=0.06, trans_fn=(bad_tr if s == 131 else None))
                for s in SEEDS}
        r3 = H49.evaluate_candidate_shortlist(crit, ctrl, dev, lock, candidate_id="cr")
        assert r3["status"] == "NEGATIVE" and r3["no_new_critical"] is False
        assert any(v["zh-my"]["new_critical_count"] + v["my-zh"]["new_critical_count"] > 0 for v in r3["per_seed"].values())

    def test_rank_and_mask_must_beat_strongest_simple_control(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(16)
        lock = make_lock(paths, dev_rows=dev)
        matched = {s: make_run(tmp_path, "uniform_rank", s, dev, lock, z_diff=0.0) for s in SEEDS}
        # Candidate beats matched uniform control but loses to strongest simple control.
        simple = {
            "uniform_rank": matched,
            "gradient_rank": {s: make_run(tmp_path, "gradient_rank", s, dev, lock, z_diff=0.08) for s in SEEDS},
        }
        cand = {s: make_run(tmp_path, "shortlisted_rank", s, dev, lock, z_diff=0.04) for s in SEEDS}
        r = H49.evaluate_candidate_shortlist(
            cand, matched, dev, lock, simple_control_runs=simple,
            candidate_id="rank:shortlisted_rank", kind="rank_allocation")
        assert r["status"] == "NEGATIVE" and r["beats_simple_control"] is False
        assert r["strongest_simple_control"] == "gradient_rank"
        # Beating both simple controls on >=2/3 seeds passes.
        cand2 = {s: make_run(tmp_path, "shortlisted_rank2", s, dev, lock, z_diff=0.12) for s in SEEDS}
        r2 = H49.evaluate_candidate_shortlist(
            cand2, matched, dev, lock, simple_control_runs=simple,
            candidate_id="rank:shortlisted_rank", kind="rank_allocation")
        assert r2["status"] == "CONFIRMED" and r2["beats_simple_control"] is True

    def test_not_confirmed_blocked_and_seed47_info_preserved(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(12)
        lock = make_lock(paths, dev_rows=dev)
        ctrl = {s: make_run(tmp_path, "ctrl", s, dev, lock) for s in SEEDS}
        cand47 = {47: make_run(tmp_path, "cand", 47, dev, lock, z_diff=0.05)}
        r_nc = H49.evaluate_candidate_shortlist(cand47, ctrl, dev, lock, candidate_id="vocab:partial", kind="vocab_recipe")
        assert r_nc["status"] == "NOT_CONFIRMED" and r_nc["negative"] is False
        assert r_nc["seed47_passed"] is True and r_nc["passed"] is False
        r_bl = H49.evaluate_candidate_shortlist(
            {}, {}, dev, lock, candidate_id="dict:inject", kind="dict_recipe",
            upstream_status="SKIPPED", upstream_note="dictionary gate closed")
        assert r_bl["status"] == "BLOCKED" and r_bl["negative"] is False
        # Config mismatch across seeds is unverified (NOT_CONFIRMED), never a scientific negative.
        bad83 = {47: cand47[47], 83: make_run(tmp_path, "cand", 83, dev, lock, schedule_sha="other-schedule")}
        r_cfg = H49.evaluate_candidate_shortlist({47: bad83[47], 83: bad83[83], 131: make_run(tmp_path, "cand", 131, dev, lock)},
                                                 ctrl, dev, lock, candidate_id="cfg")
        assert r_cfg["status"] == "NOT_CONFIRMED" and r_cfg["negative"] is False
        lock_doc = H49.assemble_joint_lock([r_nc, r_bl], lock, skipped_branches={"R49G08": "SKIPPED"})
        assert lock_doc["any_passed"] is False
        assert "vocab:partial" in lock_doc["not_confirmed_items"]
        assert "dict:inject" in lock_doc["blocked_items"]
        assert lock_doc["negative_items"] == []
        assert "vocab:partial" in lock_doc["seed47_passed_items"]

    def test_c05_handler_reads_real_per_seed_files_not_flags(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        dev = make_dev_rows(12)
        lock = make_lock(paths, dev_rows=dev)
        lock["_paths"] = paths
        docs, statuses = make_producer_docs(tmp_path, lock, dev, rep_positive=False, rep_z_diffs=(0.05, 0.05, 0.05))
        # Two of three seeds degraded in actual on-disk scores (only seed 47 still improves -> fails >=2/3).
        for bad_seed in ("83", "131"):
            srec = docs[("R49G01", "selection.json")]["arms"]["rep256"]["per_seed"][bad_seed]
            srec["metrics"] = {"directions": {"zh-my": {"comet_mean": 0.99}}}  # stale optimistic metadata
            lines = []
            for line in Path(srec["scores_path"]).read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                if d.get("direction") == "zh-my" or (not d.get("direction") and d["id"].startswith("zh-my-")):
                    d["comet"] = 0.70
                lines.append(json.dumps(d))
            Path(srec["scores_path"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
        monkeypatch.setattr(H49.M, "load_dev900", lambda: dev)
        ctx = FakeCtx(tmp_path / "ctx", docs, statuses)
        out = H49.task_R49C05(ctx)
        assert out["status"] == "DONE"
        jl = ctx.written["joint-lock.json"]
        rep = jl["candidates"]["vocab:rep256"]
        assert rep["status"] == "NEGATIVE" and jl["any_passed"] is False
        assert rep["seed47_passed"] is True
        assert "vocab:rep256" in jl["seed47_passed_items"]
        assert jl["passed_items"] == []


# --------------------------------------------------------------------------- G09 plan
def _combo_items(tmp_path, lock, dev):
    q04_tok = lock["_paths"]["q04_tok_dir"]
    td_runs = {s: make_run(tmp_path, "td_plus_ntp_dynamic", s, dev, lock, z_diff=0.05, n_new=1024, tok_dir=q04_tok) for s in SEEDS}
    td_spec = {"td_mode": "td_plus_ntp", "td_dynamic": True, "layers": None, "total_units": 0}
    td_item = {
        "item": "td:td_plus_ntp_dynamic", "kind": "td_recipe", "family": "td", "arm": "td_plus_ntp_dynamic",
        "n_new_imposed": 1024, "n_new": 1024, "tok_dir": q04_tok, "spec": td_spec,
        "per_seed": {str(s): td_runs[s] for s in SEEDS},
    }
    # Non-uniform selected rank map (total 32 units), plus an adapter source matching layers 0 and 4.
    rank_units = {str(L): (6 if L == 0 else (4 if L in (2, 4) else (3 if L in (1, 3, 5) else 0))) for L in range(32)}
    rank_units = {k: v for k, v in rank_units.items() if v > 0}
    rspec = {"name": "shortlisted_rank", "layers": sorted(int(k) for k in rank_units),
             "total_units": sum(rank_units.values()), "units_by_layer": rank_units}
    rank_runs = {s: make_run(tmp_path, "shortlisted_rank", s, dev, lock, lora_spec=rspec) for s in SEEDS}
    rank_item = {
        "item": "rank:shortlisted_rank", "kind": "rank_allocation", "family": "rank", "arm": "shortlisted_rank",
        "n_new_imposed": None, "n_new": 0, "spec": rspec, "per_seed": {str(s): rank_runs[s] for s in SEEDS},
    }
    aspec = {"name": "first2", "layers": [0], "total_units": 6, "units_by_layer": {"0": 6}}
    adapter_runs = {s: make_run(tmp_path, "first2_lora", s, dev, lock, lora_spec=aspec, n_new=1024, tok_dir=q04_tok) for s in SEEDS}
    adapter_item = {
        "item": "layers:first2_lora", "kind": "layer_recipe", "family": "layers", "arm": "first2_lora",
        "n_new_imposed": None, "n_new": 1024, "spec": aspec, "per_seed": {str(s): adapter_runs[s] for s in SEEDS},
    }
    return [td_item, rank_item, adapter_item]


class TestG09BuildPlan:
    def test_plan_consumes_td_rows_rank_allocation_and_eligible_adapters(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(8)
        lock = make_lock(paths, dev_rows=dev)
        items = _combo_items(tmp_path, lock, dev)
        sched = [["r1", "r2"] for _ in range(6)]
        jl = {"any_passed": True, "combinable_items": items, "combinable_arms": [x["item"] for x in items]}
        p_orig = H49.build_joint_plan(jl, lock, seed=47, full_schedule=sched, arm_name="joint_original_vocab")
        p_exp = H49.build_joint_plan(jl, lock, seed=47, full_schedule=sched, arm_name="joint_expanded_vocab")
        p47 = H49.build_joint_plan(jl, lock, seed=47, full_schedule=sched, arm_name="joint_combo")
        p83 = H49.build_joint_plan(jl, lock, seed=83, full_schedule=sched, arm_name="joint_combo")
        assert p47["n_new"] == 1024
        assert p47["new_rows"]["initialization"] == "trained_td_rows"
        assert p47["new_rows"]["init_rows_path"] == items[0]["per_seed"]["47"]["rows_path"]
        assert p47["new_rows"]["init_rows_sha256"] == items[0]["per_seed"]["47"]["rows_sha256"]
        assert p83["new_rows"]["init_rows_path"] == items[0]["per_seed"]["83"]["rows_path"]
        assert p47["new_rows"]["init_rows_path"] != p83["new_rows"]["init_rows_path"]
        # Frozen schedule and data identity are identical across seeds.
        assert p47["schedule_sha256"] == p83["schedule_sha256"] == C.sha256_obj(sched)
        assert p47["data_identity_sha256"] == p83["data_identity_sha256"]
        umap = {int(k): v for k, v in p47["lora_spec"]["units_by_layer"].items()}
        assert umap != {L: 8 for L in range(32)}
        assert all(v > 0 for v in umap.values())
        assert sum(umap.values()) == p47["lora_spec"]["total_units"]
        assert p47["trainable_lora_params"] != p_exp["trainable_lora_params"] or p47["n_new"] != p_exp["n_new"]
        assert any(a["item"] == "layers:first2_lora" for a in p47["eligible_adapters"])
        assert p47["distinct_from_conventional"] is True
        assert len({p_orig["plan_sha256"], p_exp["plan_sha256"], p47["plan_sha256"]}) == 3
        assert len({p_orig["training_identity_sha256"], p_exp["training_identity_sha256"], p47["training_identity_sha256"]}) == 3
        # Adapter tensor matching helper selects exact-shape modules in eligible layers.
        shapes = {f"model.layers.{L}.self_attn.q_proj.lora_A.weight": (u, 2048) for L, u in umap.items()}
        source_shapes = {f"base_model.model.model.layers.{L}.self_attn.q_proj.lora_A.weight": (u, 2048)
                         for L, u in umap.items() if L == 0}
        matched = H49.match_adapter_tensors(shapes, list(source_shapes), source_shapes=source_shapes, layers=[0])
        assert len(matched) == 1

    def test_never_label_ordinary_expanded_or_missing_td_rows_as_combo(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(8)
        lock = make_lock(paths, dev_rows=dev)
        items = _combo_items(tmp_path, lock, dev)
        sched = [["r1", "r2"]]
        ordinary = {
            "item": "layers:all_lora", "kind": "layer_recipe", "family": "layers", "arm": "all_lora",
            "n_new_imposed": None, "n_new": 1024, "spec": uniform_spec(), "ordinary_expanded_equivalent": True,
            "per_seed": items[0]["per_seed"],
        }
        with pytest.raises(ValueError):
            H49.build_joint_plan([ordinary], lock, seed=47, full_schedule=sched, arm_name="joint_combo")
        missing_rows = copy.deepcopy(items)
        missing_rows[0] = copy.deepcopy(missing_rows[0])
        missing_rows[0]["per_seed"]["47"] = dict(missing_rows[0]["per_seed"]["47"], rows_path=None)
        with pytest.raises(ValueError):
            H49.build_joint_plan(missing_rows, lock, seed=47, full_schedule=sched, arm_name="joint_combo")
        # Vocab conflict (TD Q04-1024 + 256 vocab) is rejected explicitly.
        vocab_item = {"item": "vocab:rep256", "kind": "vocab_recipe", "n_new_imposed": 256, "n_new": 256,
                      "tok_dir": str(tmp_path / "tok256"), "spec": uniform_spec(64), "per_seed": {}}
        with pytest.raises(ValueError):
            H49.build_joint_plan([items[0], vocab_item], lock, seed=47, full_schedule=sched, arm_name="joint_combo")


# --------------------------------------------------------------------------- G10 LOO / reuse
class TestG10AblationAndReuse:
    def test_multiple_items_real_loo_handler_training_calls(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(8)
        lock = make_lock(paths, dev_rows=dev)
        lock["_paths"] = paths
        items = _combo_items(tmp_path, lock, dev)
        jl = {"status": "DONE", "any_passed": True, "combinable_items": items,
              "combinable_arms": [x["item"] for x in items]}
        monkeypatch.setattr(H49.M, "load_dev900", lambda: dev)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        # Minimal real-looking G09 joint.json runs; plans carry exact training identities.
        sched = [["r1", "r2"] for _ in range(10)]
        plans = {a: H49.build_joint_plan(jl if a == "joint_combo" else [], lock, seed=47, full_schedule=sched,
                                         arm_name=a)
                 for a in ("joint_original_vocab", "joint_expanded_vocab", "joint_combo")}
        jruns = {}
        for a in ("joint_original_vocab", "joint_expanded_vocab", "joint_combo"):
            for s in SEEDS:
                pl = H49.build_joint_plan(jl if a == "joint_combo" else [], lock, seed=s, full_schedule=sched, arm_name=a)
                r = make_run(tmp_path, f"g09_{a}", s, dev, lock, n_new=pl["n_new"],
                             tok_dir=pl["tok_dir"], schedule_sha=pl["schedule_sha256"], data_sha=pl["data_identity_sha256"])
                r["lora_spec"] = pl["lora_spec"]
                r["training_identity"] = dict(pl["training_identity"])
                r["training_identity_sha256"] = C.sha256_obj(r["training_identity"])
                jruns[f"{a}|seed{s}"] = r
        joint = {"status": "DONE", "arms": {a: seed47_arm([jruns[f"{a}|seed{s}"] for s in SEEDS])
                                             for a in ("joint_original_vocab", "joint_expanded_vocab", "joint_combo")},
                 "runs": jruns, "combo_item_ids": [x["item"] for x in items], "full_schedule": sched,
                 "schedule_sha256": C.sha256_obj(sched), "full_steps": 10, "pilot_steps": 2, "formal_full_schedule_verified": True}
        docs = {("R49C05", "joint-lock.json"): jl, ("R49G09", "joint.json"): joint, ("R48C02", "lock.json"): lock}
        ctx = FakeCtx(tmp_path / "ctx_g10_multi", docs, {"R49G09": "DONE"})
        calls = []

        def fake_exec(ctx, plan, schedule, dev_rows_arg, lock_arg, out_dir, tag, rows_list=None):
            calls.append((plan["removed_item"], plan["seed"], plan["plan_sha256"], len(dev_rows_arg)))
            n_new = plan["n_new"]
            r = make_run(out_dir, f"loo_{tag}", plan["seed"], dev_rows_arg, lock_arg, z_diff=0.02,
                         n_new=n_new, tok_dir=plan["tok_dir"], schedule_sha=plan["schedule_sha256"],
                         data_sha=plan["data_identity_sha256"], lora_spec=plan["lora_spec"])
            r["training_identity"] = dict(plan["training_identity"])
            return r

        monkeypatch.setattr(H49, "_execute_plan_seed", fake_exec)
        monkeypatch.setattr(H49, "_resolve_plan_rows_list", lambda plan, schedule, dev_rows_arg, lock_arg: [])
        out = H49.task_R49G10(ctx)
        assert out["status"] == "DONE"
        ab = ctx.written["ablation.json"]
        assert len(calls) == 3 * len(SEEDS)  # real LOO per item, no reuse when N > 1
        assert len(ab["ablations"]) == 3
        for aid, entry in ab["ablations"].items():
            assert entry["removed_item"] == aid and entry["allow_control_reuse"] is False
            for ps in entry["per_seed"].values():
                assert ps["reused"] is False and ps["status"] == "DONE"
                assert len(ps["outputs"]) == len(dev) or Path(ps["outputs_path"]).is_file()
            assert "comparison_vs_combo" in entry and "zh-my" in entry["comparison_vs_combo"]["47"]
        # Ablating each item gives distinct executable training plans.
        train_shas = {e["per_seed"]["47"]["training_identity_sha256"] for e in ab["ablations"].values()}
        assert len(train_shas) == 3

    def test_single_item_exact_reuse_and_handler_mismatch_retrains(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        dev = make_dev_rows(8)
        lock = make_lock(paths, dev_rows=dev)
        lock["_paths"] = paths
        sched = [["r1", "r2"] for _ in range(200)]
        base_plan = H49.build_joint_plan([], lock, seed=47, full_schedule=sched, arm_name="joint_original_vocab")
        ctrl_run = make_run(tmp_path, "joint_original_vocab", 47, dev, lock, z_diff=0.0, n_new=0,
                            tok_dir=base_plan["tok_dir"], schedule_sha=base_plan["schedule_sha256"],
                            data_sha=base_plan["data_identity_sha256"], lora_spec=base_plan["lora_spec"])
        ctrl_run["training_identity"] = dict(base_plan["training_identity"])
        ctrl_run["training_identity_sha256"] = C.sha256_obj(ctrl_run["training_identity"])
        ids = [r["id"] for r in dev]
        ok = H49.find_exact_reusable_control(base_plan, {"joint_original_vocab|seed47": ctrl_run}, expected_dev_ids=ids)
        assert ok["reusable"] is True and ok["control_key"] == "joint_original_vocab|seed47"

        mutations = {
            "seed": lambda r: r.update(seed=83),
            "model_sha": lambda r: r.update(base_model_sha256="0" * 64),
            "adapter_rank": lambda r: r["lora_spec"].update(units_by_layer={"0": 99}),
            "schedule": lambda r: r.update(schedule_sha256="different-schedule"),
            "seed_identity": lambda r: r["training_identity"].update(schedule_sha256="forged-only-metadata"),
            "adapter_bytes": lambda r: _write(Path(r["adapter_dir"]) / "adapter_model.safetensors", b"tampered"),
            "incomplete_dev": lambda r: Path(r["outputs_path"]).write_text("\n".join(r["outputs"] and [json.dumps(r["outputs"][0])]) + "\n"),
        }
        for name, mut in mutations.items():
            fresh = copy.deepcopy(ctrl_run)
            # Deepcopy paths point to same real files; rebuild independent adapter dir per mutation.
            fresh_dir = tmp_path / f"mut_{name}" / "adapter"
            _write(fresh_dir / "adapter_model.safetensors", Path(ctrl_run["adapter_dir"], "adapter_model.safetensors").read_bytes())
            _write(fresh_dir / "adapter_config.json", Path(ctrl_run["adapter_dir"], "adapter_config.json").read_bytes())
            fresh["adapter_dir"] = str(fresh_dir)
            fresh["adapter_sha256"] = C.sha256_file(fresh_dir / "adapter_model.safetensors")
            fresh["outputs_path"] = str(_write(tmp_path / f"mut_{name}" / "outputs.jsonl",
                                               "\n".join(json.dumps(x) for x in ctrl_run["outputs"]).encode() + b"\n"))
            mut(fresh)
            res = H49.find_exact_reusable_control(base_plan, {"ctrl": fresh}, expected_dev_ids=ids)
            assert res["reusable"] is False, name

        # Tokenizer tampering and (for expanded rows) row weight mismatch also block reuse.
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        exp_plan = H49.build_joint_plan([], lock, seed=47, full_schedule=sched, arm_name="joint_expanded_vocab")
        exp_run = make_run(tmp_path, "joint_expanded_vocab", 47, dev, lock, n_new=1024, steps=len(sched),
                           tok_dir=exp_plan["tok_dir"], schedule_sha=exp_plan["schedule_sha256"],
                           data_sha=exp_plan["data_identity_sha256"], lora_spec=exp_plan["lora_spec"])
        exp_run["training_identity"] = dict(exp_plan["training_identity"])
        assert H49.find_exact_reusable_control(exp_plan, {"exp": exp_run}, expected_dev_ids=ids)["reusable"] is True
        bad_rows = copy.deepcopy(exp_run)
        _write(Path(exp_run["rows_path"]), b"corrupted-rows")
        assert H49.find_exact_reusable_control(exp_plan, {"exp": bad_rows}, expected_dev_ids=ids)["reusable"] is False
        # Restore and test tokenizer file tamper.
        _write(Path(exp_run["rows_path"]), Path(exp_run["rows_path"]).read_bytes())
        tok_json = Path(exp_run["tok_dir"]) / "tokenizer.json"
        orig_bytes = tok_json.read_bytes()
        tok_json.write_bytes(b"tampered-tokenizer")
        assert H49.find_exact_reusable_control(exp_plan, {"exp": exp_run}, expected_dev_ids=ids)["reusable"] is False
        tok_json.write_bytes(orig_bytes)

        # Handler-level single item: exact matching G09 original control -> reuse (zero training calls);
        # after schedule mismatch -> real training call.
        single_item = copy.deepcopy(_combo_items(tmp_path / "single_src", lock, dev)[1])  # rank item on base vocab
        # Replace rank item spec with baseline original so LOO plan matches original control exactly.
        single_item["spec"] = copy.deepcopy(base_plan["lora_spec"])
        jl = {"status": "DONE", "any_passed": True, "combinable_items": [single_item], "combinable_arms": [single_item["item"]]}
        combo_runs = {s: make_run(tmp_path, "joint_combo_single", s, dev, lock, z_diff=0.03) for s in SEEDS}
        all_runs = {**{f"joint_combo|seed{s}": combo_runs[s] for s in SEEDS},
                    "joint_original_vocab|seed47": ctrl_run}
        joint = {"status": "DONE", "runs": all_runs,
                 "arms": {"joint_original_vocab": {**ctrl_run, "per_seed": {"47": ctrl_run}},
                          "joint_combo": {**seed47_arm([combo_runs[s] for s in SEEDS])}},
                 "combo_item_ids": [single_item["item"]], "full_schedule": sched,
                 "schedule_sha256": C.sha256_obj(sched), "full_steps": 200, "pilot_steps": 200, "formal_full_schedule_verified": True}
        monkeypatch.setattr(H49.M, "load_dev900", lambda: dev)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        ctx = FakeCtx(tmp_path / "ctx_g10_single", {
            ("R49C05", "joint-lock.json"): jl, ("R49G09", "joint.json"): joint, ("R48C02", "lock.json"): lock,
        }, {"R49G09": "DONE"})
        calls = []

        def fake_exec(ctx, plan, schedule, dev_rows_arg, lock_arg, out_dir, tag, rows_list=None):
            calls.append((plan["seed"], tag))
            r = make_run(out_dir, "loo_fresh", plan["seed"], dev_rows_arg, lock_arg, z_diff=0.02)
            r["training_identity"] = dict(plan["training_identity"])
            return r

        monkeypatch.setattr(H49, "_execute_plan_seed", fake_exec)
        monkeypatch.setattr(H49, "_resolve_plan_rows_list", lambda *a, **k: [])
        out1 = H49.task_R49G10(ctx)
        assert out1["status"] == "DONE"
        ab1 = ctx.written["ablation.json"]
        entry1 = ab1["ablations"][single_item["item"]]
        assert entry1["per_seed"]["47"]["reused"] is True
        # For seeds 83/131 no matching control exists in this fixture -> real training occurred.
        assert entry1["per_seed"]["83"]["reused"] is False and entry1["per_seed"]["131"]["reused"] is False
        assert len(calls) == 2

        # Now mismatch seed47 control schedule -> no reuse for seed47 either.
        ctrl_bad = copy.deepcopy(ctrl_run)
        ctrl_bad["schedule_sha256"] = "mismatch-schedule"
        bad_joint = copy.deepcopy(joint)
        bad_joint["runs"]["joint_original_vocab|seed47"] = ctrl_bad
        bad_joint["arms"]["joint_original_vocab"] = {**ctrl_bad, "per_seed": {"47": ctrl_bad}}
        ctx2 = FakeCtx(tmp_path / "ctx_g10_single_bad", {
            ("R49C05", "joint-lock.json"): jl,
            ("R49G09", "joint.json"): bad_joint,
            ("R48C02", "lock.json"): lock,
        }, {"R49G09": "DONE"})
        calls.clear()
        H49.task_R49G10(ctx2)
        assert len(calls) == 3
        ab2 = ctx2.written["ablation.json"]
        assert ab2["ablations"][single_item["item"]]["per_seed"]["47"]["reused"] is False

    def test_ablation_suite_flags(self, tmp_path):
        paths = make_paths(tmp_path)
        lock = make_lock(paths)
        dev = make_dev_rows(4)
        items = _combo_items(tmp_path, lock, dev)
        one = H49.plan_ablation_suite([items[0]], lock, full_schedule=[["r1"]])
        assert len(one) == 1 and one[0]["allow_control_reuse"] is True
        assert one[0]["removed_item"] == items[0]["item"]
        three = H49.plan_ablation_suite(items, lock, full_schedule=[["r1"]])
        assert len(three) == 3 and all(x["allow_control_reuse"] is False for x in three)
        assert len({x["ablation_plan_sha256"] for x in three}) == 3


# --------------------------------------------------------------------------- C06 qualification + SHA binding
class TestC06QualificationAndBindings:
    def _eval(self, tmp_path, lock, dev, **kw):
        _sent = object()
        paths = lock["_paths"]
        ref_out = []
        for r in dev:
            ref_out.append({**r, "translation": r["reference"], "capped": False, "arm": "q07", "seconds": 0.5})
        ref_sc = {r["id"]: {"comet": 0.80, "chrfpp": 50.0} for r in dev}
        cand_out, cand_sc = [], {}
        zd = kw.get("z_diff", 0.03)
        md = kw.get("m_diff", 0.0)
        for r in dev:
            d = r["direction"]
            tr = kw["trans_fn"](r) if kw.get("trans_fn") else r["reference"]
            cand_out.append({**r, "translation": tr, "capped": False, "arm": "joint_combo", "seconds": 0.4})
            val = zd[r["id"]] if isinstance(zd, dict) else zd
            cand_sc[r["id"]] = {"comet": 0.80 + (val if d == "zh-my" else md), "chrfpp": 50.0 + kw.get("chrf_diff", 0.0)}
        def tm(base_p50, ad_sha):
            return {"target_p50_seconds": base_p50, "repeats": 3, "warmup_items": 2,
                    "protocol": "greedy num_beams=1 repetition_penalty=1.0 per-row frozen budgets; warmup then timed repeats; batch=1; CUDA synchronized",
                    "protocol_id": "hy-mt3-greedy-latency-v1", "target_direction": "zh-my",
                    "adapter_sha256": ad_sha, "base_model_sha256": lock["identities"]["base_model"],
                    "by_direction": {"zh-my": {"p50_seconds": base_p50}, "my-zh": {"p50_seconds": base_p50}}}

        ct_in = kw.get("candidate_timing", _sent)
        rt_in = kw.get("reference_timing", _sent)
        ct = tm(0.4, "a" * 64) if ct_in is _sent else (dict({**tm(0.4, "a" * 64), **ct_in}) if isinstance(ct_in, dict) else None)
        rt = tm(0.5, lock["identities"]["q07_adapter"]) if rt_in is _sent else (dict({**tm(0.5, lock["identities"]["q07_adapter"]), **rt_in}) if isinstance(rt_in, dict) else None)
        return H49.evaluate_float_qualification(
            cand_out, cand_sc, ref_out, ref_sc, dev, lock,
            candidate_timing=ct, reference_timing=rt,
            candidate_train_seconds=kw.get("candidate_train_seconds", 100.0),
            reference_train_seconds=kw.get("reference_train_seconds", 100.0),
            reference_train_time_verified=kw.get("reference_train_time_verified", True),
            identity_verified=kw.get("identity_verified", True),
            identity_check=kw.get("identity_check"), n_boot=80)

    def test_quality_path_positive_bidirectional_cis_chrf_critical(self, tmp_path):
        paths = make_paths(tmp_path)
        lock = make_lock(paths)
        lock["_paths"] = paths
        dev = make_dev_rows(20)
        q = self._eval(tmp_path, lock, dev, z_diff=0.03, m_diff=0.0)
        assert q["qualified"] is True and q["status"] == "QUALIFIED"
        assert "quality" in q["qualification_paths"]
        assert set(q["quality_path"]["directions"]) == {"zh-my", "my-zh"}
        zh = q["quality_path"]["directions"]["zh-my"]
        assert zh["ci95"][0] > 0.0 and zh["chrfpp_diff"] == pytest.approx(0.0)
        assert "critical" in zh and zh["critical"]["new_critical_count"] == 0

    def test_efficiency_path_positive_and_negative(self, tmp_path):
        paths = make_paths(tmp_path)
        lock = make_lock(paths)
        lock["_paths"] = paths
        dev = make_dev_rows(20)
        # Quality target CI lower is 0 (not >0) -> quality path fails; 20% P50 reduction passes efficiency.
        eff = self._eval(tmp_path, lock, dev, z_diff=0.0, m_diff=0.0)
        assert eff["quality_path"]["ci_passes"] is False
        assert eff["efficiency_path"]["passes"] is True and eff["qualified"] is True
        assert "efficiency" in eff["qualification_paths"]
        assert eff["efficiency_path"]["benefit_kind"] == "target_p50_latency"
        # Only 10% latency and 5% train-time reduction fails efficiency -> NOT_QUALIFIED (both paths computed).
        neg = self._eval(tmp_path, lock, dev, z_diff=0.0, m_diff=0.0,
                         candidate_timing={"target_p50_seconds": 0.45, "by_direction": {"zh-my": {"p50_seconds": 0.45}}},
                         reference_timing={"target_p50_seconds": 0.5},
                         candidate_train_seconds=95.0, reference_train_seconds=100.0)
        assert neg["qualified"] is False and neg["status"] == "NOT_QUALIFIED"
        # Both CI lower bounds must also be >= -0.005 for efficiency.
        eff_ci_bad = self._eval(tmp_path, lock, dev, z_diff=0.0, m_diff=-0.01)
        assert eff_ci_bad["efficiency_path"]["passes"] is False and eff_ci_bad["qualified"] is False

    def test_hold_critical_chrf_unverified_and_identity_block(self, tmp_path):
        paths = make_paths(tmp_path)
        lock = make_lock(paths)
        lock["_paths"] = paths
        dev = make_dev_rows(20)
        # Undecided critical: factless reference vs candidate numbers -> ambiguous critical, HOLD.
        dev_amb = copy.deepcopy(dev)
        dev_amb[0]["reference"] = "Hello world"
        cand_out, cand_sc, ref_out, ref_sc = [], {}, [], {}
        for r in dev_amb:
            ref_out.append({**r, "translation": r["reference"]})
            ref_sc[r["id"]] = {"comet": 0.8, "chrfpp": 50.0}
            tr = "24 缅元" if r["id"] == dev_amb[0]["id"] else r["reference"]
            cand_out.append({**r, "translation": tr})
            cand_sc[r["id"]] = {"comet": 0.83, "chrfpp": 50.0}
        hold = H49.evaluate_float_qualification(
            cand_out, cand_sc, ref_out, ref_sc, dev_amb, lock,
            identity_verified=True, n_boot=60)
        assert hold["qualified"] is False and hold["status"] == "HOLD"
        # chrF++ drop > 1 point per direction is HOLD even when COMET quality CIs pass.
        chrf_hold = self._eval(tmp_path, lock, dev, z_diff=0.04, chrf_diff=-2.5)
        assert chrf_hold["qualified"] is False and chrf_hold["status"] == "HOLD"
        # Confirmed new critical blocks both paths.
        crit_neg = self._eval(tmp_path, lock, dev, trans_fn=lambda r: "支付 999 缅元" if r["id"] == "my-zh-0" else r["reference"])
        assert crit_neg["qualified"] is False and crit_neg["status"] != "QUALIFIED"
        # Unverified identity never qualifies despite strong metrics.
        unv = self._eval(tmp_path, lock, dev, identity_verified=False)
        assert unv["qualified"] is False and unv["status"] in ("UNVERIFIED", "BLOCKED")
        # Integrity mismatch is BLOCKED explicitly.
        blk = self._eval(tmp_path, lock, dev, identity_check={"ok": False, "mismatches": ["adapter_sha256"]})
        assert blk["qualified"] is False and blk["status"] == "BLOCKED"
        # Missing score records -> UNVERIFIED, never silently zero-filled into a pass.
        missing_cand_sc = {k: v for k, v in cand_sc.items() if k != "zh-my-0"}
        u2 = H49.evaluate_float_qualification(
            cand_out, missing_cand_sc, ref_out, ref_sc, dev_amb, lock, identity_verified=True, n_boot=40)
        assert u2["qualified"] is False and u2["status"] == "UNVERIFIED"
        # Efficiency timing absent and quality CI fails -> UNVERIFIED rather than fabricated failure.
        u3 = self._eval(tmp_path, lock, dev, z_diff=-0.02, candidate_timing=None, candidate_train_seconds=None)
        assert u3["qualified"] is False and u3["status"] == "UNVERIFIED"
        assert u3["efficiency_path"]["status"] == "UNVERIFIED"

    def test_artifact_binding_verifies_actual_shas_not_existence(self, tmp_path):
        paths = make_paths(tmp_path)
        adapter_dir = _write(tmp_path / "cand_adapter" / "adapter_model.safetensors", b"cand-adapter").parent
        _write(adapter_dir / "adapter_config.json", b'{"r":16}')
        rows = _write(tmp_path / "cand" / "rows.safetensors", b"cand-rows")
        tok_dir = tmp_path / "cand_tok"
        _write(tok_dir / "tokenizer.json", b'{"vocab":121074}')
        _write(tok_dir / "tokenizer_config.json", b'{}')
        binding = H49.build_artifact_binding(
            str(adapter_dir), paths["base_model_sha256"], str(tok_dir), n_new=256,
            rows_path=str(rows), base_model_path=paths["base_model_path"])
        assert H49.verify_artifact_bindings(binding, base_model_path=paths["base_model_path"])["ok"] is True
        # Existence-only placeholder vocab or missing sha is rejected even though all files exist.
        fake_exist = {**binding, "vocab": "joint_combo_vocab", "vocab_descriptor": None}
        assert H49.verify_artifact_bindings(fake_exist, base_model_path=paths["base_model_path"])["ok"] is False
        no_sha = {**binding, "adapter_sha256": None}
        assert H49.verify_artifact_bindings(no_sha, base_model_path=paths["base_model_path"])["ok"] is False
        # Tampering any bound weight/vocab/base-model file flips verification to False.
        for p in (adapter_dir / "adapter_model.safetensors", adapter_dir / "adapter_config.json", rows, tok_dir / "tokenizer.json"):
            orig = p.read_bytes()
            p.write_bytes(orig + b"X")
            assert H49.verify_artifact_bindings(binding, base_model_path=paths["base_model_path"])["ok"] is False, p
            p.write_bytes(orig)
        base_file = Path(paths["base_model_path"])
        base_orig = base_file.read_bytes()
        base_file.write_bytes(base_orig + b"tamper")
        assert H49.verify_artifact_bindings(binding, base_model_path=paths["base_model_path"])["ok"] is False
        base_file.write_bytes(base_orig)


def _c06_fixture(root: Path, monkeypatch, *, candidate_gain=0.04, tamper_rows=False, joint_ready=True, pre_chat=False):
    paths = make_paths(root)
    monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
    monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
    monkeypatch.setattr(H49.M, "Q07_DIR", paths["q07_dir"])
    dev = make_dev_rows(20)
    monkeypatch.setattr(H49.M, "load_dev900", lambda: dev)
    lock = make_lock(paths, n_boot=60, dev_rows=dev)
    lock["_paths"] = paths
    contract_sha = C.sha256_obj(lock["identities"])
    bpath = root / "r48g01" / "baseline.jsonl"
    spath = root / "r48g01" / "baseline_scores.json"
    bpath.parent.mkdir(parents=True, exist_ok=True)
    with bpath.open("w", encoding="utf-8") as f:
        for r in dev:
            f.write(json.dumps({"id": r["id"], "arm": "q07", "direction": r["direction"],
                                "source": r["source"], "reference": r["reference"],
                                "semantic_family": r["semantic_family"], "domain": r["domain"],
                                "translation": r["reference"], "capped": False, "seconds": 0.5,
                                "contract_identity_sha256": contract_sha}) + "\n")
    C.write_json_atomic(spath, {"scores": {"q07": {r["id"]: {"comet": 0.80, "chrfpp": 50.0} for r in dev}}})
    q04_tok = lock["_paths"]["q04_tok_dir"]
    if pre_chat:
        _write(Path(q04_tok) / "chat_template.jinja", b"{{ chat_template_fixture }}")
    cand_runs = {}
    arm_names = ("joint_combo", "joint_original_vocab", "joint_expanded_vocab")
    qinfo = H49._q07_recipe_info(lock)
    full_steps = int(qinfo["steps"])
    if joint_ready:
        for a in arm_names:
            for s in SEEDS:
                n_new = 0 if a == "joint_original_vocab" else 1024
                tok_d = None if n_new == 0 else q04_tok
                zd = candidate_gain if a == "joint_combo" else 0.0
                cand_runs[f"{a}|seed{s}"] = make_run(root, a, s, dev, lock, z_diff=zd, n_new=n_new,
                                                     tok_dir=tok_d, steps=full_steps)
        item = {
            "item": "td:td_plus_ntp_dynamic", "kind": "td_recipe", "n_new_imposed": 1024, "spec": {},
            "tok_dir": q04_tok,
            "per_seed": {str(s): {"rows_path": cand_runs[f"joint_combo|seed{s}"]["rows_path"],
                                  "rows_sha256": cand_runs[f"joint_combo|seed{s}"]["rows_sha256"],
                                  "tok_dir": q04_tok, "n_new": 1024} for s in SEEDS},
        }
        jl = {"status": "DONE", "any_passed": True, "combinable_items": [item], "admitted_items": [item],
              "combinable_arms": [item["item"]], "passed_items": [{"item": item["item"]}]}
        qr = {"steps": full_steps, "pilot_steps": 10, "lr": float(qinfo["lr"]), "row_lr": None,
              "warmup_share": 0.05, "clip": 1.0,
              "direction_weights": {"zh-my": 0.75, "my-zh": 0.25},
              "units_by_layer": dict(qinfo["units_by_layer"])}
        sched_full = [["fit0", "fit0"] for _ in range(16)]
        plans_by_arm = {a: {s: H49.build_joint_plan(jl if a == "joint_combo" else [], lock, seed=s,
                                                    full_schedule=sched_full, q07_recipe=qr, arm_name=a)
                            for s in SEEDS} for a in arm_names}
        plans = plans_by_arm["joint_combo"]
        for a in arm_names:
            for s in SEEDS:
                r = cand_runs[f"{a}|seed{s}"]
                pl = plans_by_arm[a][s]
                r["steps"] = pl["train_config"]["steps"]
                r["checkpoint_step"] = pl["train_config"]["steps"]
                r["schedule_sha256"] = pl["schedule_sha256"]
                r["lr"] = pl["train_config"]["lr"]
                r["lora_spec"] = pl["lora_spec"]
                r["spec"] = pl["lora_spec"]
                r["new_rows"] = pl["new_rows"]
                r["new_rows_init"] = pl["new_rows_init"]
                r["ingredient_items"] = pl["ingredient_items"]
                r["plan_kind"] = pl["plan_kind"]
                r["plan_sha256"] = pl["plan_sha256"]
                r["training_identity"] = dict(pl["training_identity"])
                r["training_identity_sha256"] = C.sha256_obj(r["training_identity"])
    else:
        item = {"item": "td:td_plus_ntp_dynamic"}
        jl = {"status": "DONE", "any_passed": False, "combinable_items": [], "admitted_items": [],
              "combinable_arms": [], "passed_items": []}
        qr, plans, plans_by_arm, sched_full = {}, {}, {}, []

    plan47 = plans.get(47) or {}
    proof_checks = {k: True for k in ("q07_recipe_sha_and_parse_verified", "no_env_full_steps_override",
                                      "full_steps_equal_verified_q07_steps", "schedule_length_and_sha_match",
                                      "data_identity_sha_bound", "base_and_q07_identity_verified",
                                      "all_three_seeds_all_three_arms",
                                      "all_runs_full_steps_checkpoints_and_weights_verified")}
    joint = {"status": "DONE",
             "arms": ({a: {**dict(cand_runs[f"{a}|seed47"]),
                              "per_seed": {str(s): cand_runs.get(f"{a}|seed{s}") for s in SEEDS}}
                       for a in arm_names}
                      if joint_ready else {}),
             "runs": cand_runs,
             "plans": ({a: {**plans_by_arm[a][47], "per_seed": {str(s): plans_by_arm[a][s] for s in SEEDS}}
                        for a in arm_names} if joint_ready else {}),
             "combo_item_ids": jl["combinable_arms"],
             "combo_ingredients": (plan47.get("ingredient_items") or []),
             "full_steps": full_steps if joint_ready else 0,
             "formal_q07_steps": full_steps if joint_ready else None,
             "schedule_sha256": (plan47.get("schedule_sha256") if joint_ready else None),
             "formal_full_schedule_verified": bool(joint_ready),
             "formal_schedule_proof": {"ok": bool(joint_ready), "checks": proof_checks if joint_ready else {}},
             "q07_recipe": qr, "q07_recipe_provenance": qinfo,
             "reference_q07_timing": {
                 "target_p50_seconds": 0.5, "repeats": 3, "warmup_items": 2,
                 "protocol": "greedy num_beams=1 repetition_penalty=1.0 per-row frozen budgets; warmup then timed repeats; batch=1; CUDA synchronized",
                 "protocol_id": "hy-mt3-greedy-latency-v1", "target_direction": "zh-my",
                 "adapter_sha256": paths["q07_adapter_sha256"], "base_model_sha256": paths["base_model_sha256"],
                 "by_direction": {"zh-my": {"p50_seconds": 0.5}, "my-zh": {"p50_seconds": 0.5}},
             }}
    if joint_ready:
        ps47 = cand_runs["joint_combo|seed47"]
        abl_per_seed = {}
        for s in SEEDS:
            rr = dict(cand_runs[f"joint_combo|seed{s}"])
            rr.update({"reused": True, "full_dev_eval_complete": True, "timing_present": True,
                       "identity_checks": {"match": True, "mismatches": []}})
            abl_per_seed[str(s)] = rr
        abl_entry = {
            item["item"]: {
                "removed_item": item["item"], "allow_control_reuse": True,
                "full_dev_eval_complete": True, "timing_present": True,
                "per_seed": abl_per_seed,
            }
        }
    else:
        abl_entry = {}
    abl = {"status": "DONE", "combo_item_ids": jl["combinable_arms"], "ablations": abl_entry,
           "all_eval_complete": bool(joint_ready), "full_dev900_verified": False,
           "eval_rows_per_run": len(dev)}
    if tamper_rows and joint_ready:
        Path(cand_runs["joint_combo|seed47"]["rows_path"]).write_bytes(b"tampered-after-g09")
    docs = {
        ("R48C02", "lock.json"): lock,
        ("R48C03", "baseline.json"): {"status": "DONE", "fixed_reference": "q07", "arms": {}},
        ("R48G01", "baseline.jsonl"): str(bpath),
        ("R48G01", "baseline_scores.json"): C.read_json(spath),
        ("R48C13", "gate48.json"): {"rank_supported": False, "language_supported": False},
        ("R49C05", "joint-lock.json"): jl,
        ("R49C03", "vocab-gate.json"): {"passed_seed47_screening": [], "comparisons": {}},
        ("R49G09", "joint.json"): joint,
        ("R49G10", "ablation.json"): abl,
    }
    statuses = {"R49G09": "DONE" if joint_ready else "SKIPPED", "R49G10": "DONE" if joint_ready else "SKIPPED",
                "R48C13": "DONE", "R48G01": "DONE", "R48C01": "DONE"}
    return FakeCtx(root / "ctx_c06", docs, statuses), paths, dev


class TestC06HandlerIntegration:
    def test_handler_qualifies_verified_candidate_and_binds_real_weights(self, tmp_path, monkeypatch):
        ctx, paths, dev = _c06_fixture(tmp_path, monkeypatch, candidate_gain=0.04)
        out = H49.task_R49C06(ctx)
        assert out["status"] == "DONE"
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is True
        locked = fp["locked_candidate"]
        assert locked["model"] == "joint_combo" and locked["status"] == "LOCKED"
        assert locked["adapter_sha256"] != paths["q07_adapter_sha256"]
        assert locked["rows_sha256"] and locked["tokenizer_sha256"] and locked["vocab"]
        assert isinstance(locked["vocab"], str) and isinstance(locked["vocab_descriptor"], dict) and locked["vocab_descriptor"]["n_new"] == 1024
        assert fp["candidate_evaluation"]["quality_path"]["directions"]["zh-my"]["ci95"][0] > 0

    def test_handler_sha_tamper_blocks_and_retains_q07(self, tmp_path, monkeypatch):
        ctx, paths, dev = _c06_fixture(tmp_path, monkeypatch, candidate_gain=0.06, tamper_rows=True)
        out = H49.task_R49C06(ctx)
        assert out["status"] == "DONE"
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is False
        assert fp["locked_candidate"]["model"] == "Q07_reference"
        assert fp["locked_candidate"]["adapter_sha256"] == paths["q07_adapter_sha256"]
        assert fp["candidate_evaluation"]["qualification_status"] == "BLOCKED"
        assert fp["candidate_evaluation"]["identity_check"]["ok"] is False

    def test_handler_negative_scores_do_not_lock_combo(self, tmp_path, monkeypatch):
        ctx, paths, dev = _c06_fixture(tmp_path, monkeypatch, candidate_gain=-0.03)
        out = H49.task_R49C06(ctx)
        assert out["status"] == "DONE"
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is False
        assert fp["locked_candidate"]["model"] == "Q07_reference"
        assert fp["candidate_evaluation"]["qualification_status"] == "NOT_QUALIFIED"

    def test_handler_missing_joint_prerequisites_explicit_unverified(self, tmp_path, monkeypatch):
        ctx, paths, dev = _c06_fixture(tmp_path, monkeypatch, joint_ready=False)
        out = H49.task_R49C06(ctx)
        assert out["status"] == "DONE"
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is False
        assert isinstance(fp["quant_runtime_supported"], bool)
        assert fp["locked_candidate"]["model"] == "Q07_reference"
        assert fp["candidate_evaluation"]["qualification_status"] in ("UNVERIFIED", "BLOCKED")


# --------------------------------------------------------------------------- producer 3-seed & rank spec contracts


    def test_handler_reused_ablation_without_valid_identity_check_cannot_qualify(self, tmp_path, monkeypatch):
        ctx, paths, dev = _c06_fixture(tmp_path, monkeypatch, candidate_gain=0.05)
        ab = ctx.documents[("R49G10", "ablation.json")]
        item_id = ab["combo_item_ids"][0]
        ab["ablations"][item_id]["per_seed"]["47"]["identity_checks"] = {"match": False, "mismatches": ["rows_file_sha"]}
        out = H49.task_R49C06(ctx)
        assert out["status"] == "DONE"
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is False
        assert fp["locked_candidate"]["model"] == "Q07_reference"


class TestThreeSeedProducers:
    def test_g06_specs_preserve_exact_adaptive_rank_allocation(self):
        def block(vals):
            return {str(L): {"attn_rank": vals[L], "mlp_rank": 2 * vals[L], "params": vals[L] * C.RANK_UNIT_COST}
                    for L in range(32)}

        st_vals = [0] * 32
        st_vals[2], st_vals[7], st_vals[19] = 40, 12, 8  # non-uniform, some zero-rank layers
        gr_vals = [2] * 32  # sum 64
        alloc = {
            "static_rank_allocation": {"per_layer": block(st_vals)},
            "gradient_allocation": {"per_layer": block(gr_vals)},
        }
        specs = H49._g06_lora_specs(alloc, budget_units=256)
        assert set(specs) == {"shortlisted_rank", "uniform_rank", "gradient_rank"}
        st_u = {int(k): v for k, v in specs["shortlisted_rank"]["units_by_layer"].items()}
        assert st_u == {2: 40, 7: 12, 19: 8}
        assert specs["shortlisted_rank"]["total_units"] == 60
        assert specs["shortlisted_rank"]["layers"] == [2, 7, 19]
        gr_u = {int(k): v for k, v in specs["gradient_rank"]["units_by_layer"].items()}
        assert gr_u == {L: 2 for L in range(32)}
        uni = H49._canonical_units_map(specs["uniform_rank"], strict=True)
        assert sum(uni.values()) == 256 and len(uni) == 32

    def test_r49_short_producers_have_real_83_131_paths_not_seed47_flags(self):
        import ast
        src = Path(H49.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in ("task_R49G01", "task_R49G03", "task_R49G05", "task_R49G06", "task_R49G07"):
            fn = fns[name]
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
            short_calls = [c for c in calls if isinstance(c.func, ast.Name) and c.func.id == "_run_short_arm"]
            loop_over_req = any(
                isinstance(n, ast.For) and isinstance(n.iter, ast.Name) and n.iter.id == "REQUIRED_SEEDS"
                for n in ast.walk(fn))
            assert short_calls, f"{name} must train/evaluate shortlist runs through _run_short_arm"
            assert loop_over_req, f"{name} must explicitly iterate REQUIRED_SEEDS (47/83/131)"
            for c in short_calls:
                seed_kw = next((kw.value for kw in c.keywords if kw.arg == "seed"), None)
                assert seed_kw is not None, f"{name} _run_short_arm missing explicit seed"
                assert not (isinstance(seed_kw, ast.Constant) and seed_kw.value == 47), f"{name} hardcodes seed=47 in _run_short_arm"
            # All training in these nodes goes through the per-seed executor, not direct seed-47 train_loop calls.
            direct_train = [c for c in calls if isinstance(c.func, ast.Attribute) and c.func.attr == "train_loop"]
            assert not direct_train, f"{name} still calls train_loop directly instead of per-seed _run_short_arm"
        g04_calls = [c for c in ast.walk(fns["task_R49G04"]) if isinstance(c, ast.Call)]
        assert not [c for c in g04_calls if isinstance(c.func, ast.Name) and c.func.id == "_run_short_arm"], \
            "G04 must reuse the completed G03 runs instead of repeating equivalent training"
        assert any(isinstance(n, ast.For) and isinstance(n.iter, ast.Name) and n.iter.id == "REQUIRED_SEEDS"
                   for n in ast.walk(fns["task_R49G04"]))


class TestC05ComboPlanGateAndGpuConsumption:
    def test_two_row_initializers_conflict_and_invalid_combo_never_opens_gate(self, tmp_path):
        paths = make_paths(tmp_path)
        monkey_dev = make_dev_rows(10)
        lock = make_lock(paths, dev_rows=monkey_dev)
        items = _combo_items(tmp_path / "src", lock, monkey_dev)
        # Build two confirmed TD results with distinct shortlist evidence.
        ctrl = {s: make_run(tmp_path / "ctrl", "ntp_mean", s, monkey_dev, lock) for s in SEEDS}
        results = []
        for tag, row_item in (("a", items[0]), ("b", items[0])):
            cand = {s: make_run(tmp_path / f"cand_{tag}", f"td_{tag}", s, monkey_dev, lock, z_diff=0.05, n_new=1024)
                    for s in SEEDS}
            r = H49.evaluate_candidate_shortlist(cand, ctrl, monkey_dev, lock,
                                                 candidate_id=f"td:{tag}", kind="td_recipe")
            assert r["status"] == "CONFIRMED"
            results.append(r)
        doc = H49.assemble_joint_lock(results, lock)
        assert doc["any_passed"] is True
        assert len(doc["confirmed_items"]) == 2  # passing info not lost
        assert len(doc["combinable_items"]) == 1  # only one new-row checkpoint can initialize one table
        assert doc["conflicts"]
        for s in SEEDS:
            H49.build_joint_plan(doc, lock, seed=s, arm_name="joint_combo")

        # Corrupt selection_ids size on a confirmed vocab item: pure plan cannot build -> gate stays closed.
        bad = copy.deepcopy(results[0])
        bad["item"] = "vocab:broken"
        bad["kind"] = "vocab_recipe"
        bad["n_new_imposed"] = 256
        bad["n_new"] = 256
        bad["selection_ids"] = [120818, 120819]  # length 2 != n_new 256
        for srec in bad["per_seed_sources"].values():
            srec["selection_ids"] = [120818, 120819]
        doc_bad = H49.assemble_joint_lock([bad], lock)
        assert doc_bad["any_passed"] is False and doc_bad["passed_items"] == []
        assert doc_bad["confirmed_items"] and doc_bad["confirmed_items"][0]["item"] == "vocab:broken"
        assert doc_bad["combinable_arms"] == []

    def test_gpu_executor_and_trainlib_consume_rank_rows_and_adapter_tensors(self):
        import inspect
        exec_src = inspect.getsource(H49._execute_plan_seed)
        init_src = inspect.getsource(H49._apply_plan_initialization)
        assert "_apply_plan_initialization(model, rows_param, plan)" in exec_src
        assert 'plan["lora_spec"]' in exec_src and "T.train_loop" in exec_src
        assert "_benchmark_generation(model_e, tok_e, dev" in exec_src
        assert "C.sha256_file" in init_src and "match_adapter_tensors" in init_src
        assert "rows_param.data.copy_" in init_src and "param.data.copy_" in init_src
        short_src = inspect.getsource(H49._run_short_arm)
        for src in (short_src, exec_src):
            assert "torch.manual_seed(int(" in src
            assert src.index("torch.manual_seed(int(") < src.index("T.build_")
        assert "schedule_steps=full_steps" in exec_src
        assert "session_seconds" in exec_src
        tl_src = (PKG / "trainlib.py").read_text(encoding="utf-8")
        assert 'spec.get("units_by_layer")' in tl_src
        assert "row_lr" in tl_src and 'hdata.get("history", [])' in tl_src
        assert "schedule_steps=None" in tl_src and "prior_seconds" in tl_src


# --------------------------------------------------------------------------- runtime minimal execution & gate completeness
def _install_fake_gpu_modules(monkeypatch, calls, events):
    import contextlib
    import types

    class FakeTensor:
        def __init__(self, shape=(4, 4), val=1.0):
            self.shape = tuple(shape)
            self.dtype = "float32"
            self._val = float(val)

        def float(self):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def to(self, *args, **kwargs):
            return self

        def numpy(self):
            return self

        def tobytes(self):
            return f"tensor-{self.shape}-{self._val}".encode()

        def copy_(self, other):
            self._val = getattr(other, "_val", 1.0)
            return self

        def mean(self, dim=0):
            sh = self.shape[1:] if len(self.shape) > 1 else ()
            return FakeTensor(sh, self._val)

    class FakeParam:
        def __init__(self, shape):
            self.data = FakeTensor(shape, 0.5)
            self.shape = tuple(shape)
            self.requires_grad = True
            self.device = "cpu"
            self.dtype = "float32"

        def detach(self):
            return self.data

    class FakeLM:
        def __init__(self, n_new=0):
            self.p0 = FakeParam((4, 4))
            self.p1 = FakeParam((4, 4))
            self.rows_param = FakeParam((n_new, 4)) if n_new else None

        def named_parameters(self):
            out = [
                ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", self.p0),
                ("base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight", self.p1),
            ]
            if self.rows_param is not None:
                out.append(("base_model.model.model.embed_tokens.rows", self.rows_param))
            return out

    class FakeTok:
        eos_token_id = 120020

    torch_mod = types.ModuleType("torch")
    torch_mod.manual_seed = lambda s: events.append(("seed", int(s)))
    torch_mod.tensor = lambda data, **kw: FakeTensor((len(data),), 0.0)
    torch_mod.stack = lambda ts, dim=0: FakeTensor((len(ts),) + tuple(ts[0].shape), 2.0)
    torch_mod.no_grad = contextlib.nullcontext
    import types as _t
    torch_mod.cuda = _t.SimpleNamespace(
        manual_seed_all=lambda s: None, empty_cache=lambda: None,
        is_available=lambda: True, get_device_name=lambda i: "FakeV100")

    def fake_load(path):
        sp = str(path)
        if sp.endswith("rows.safetensors"):
            return {"rows": FakeTensor((1024, 4), 3.0)}
        # One source lora_A tensor on layer 0; matches both layer-0 target params in FakeLM when rank shapes align.
        return {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": FakeTensor((4, 4), 2.0)}

    st_pkg = types.ModuleType("safetensors")
    st_t = types.ModuleType("safetensors.torch")
    st_t.load_file = fake_load
    st_pkg.torch = st_t

    tl = types.ModuleType("trainlib")

    def build_rl(n_new, init_rows, lora_spec, tok_dir=None, retry_level=0):
        events.append(("build", lora_spec))
        m = FakeLM(n_new)
        return m, FakeTok(), [m.p0, m.p1], m.rows_param, {"trainable_lora_params": 1}

    def build_lm(lora_spec, retry_level=0):
        events.append(("build", lora_spec))
        m = FakeLM(0)
        return m, FakeTok(), [m.p0, m.p1], {"trainable_lora_params": 1}

    def train_loop(model, tok, trainable, rows_list, schedule, out_dir, **kwargs):
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        ck = od / "checkpoint.pt"
        hf = od / "history.json"
        prior_step = 0
        if ck.is_file():
            prior_step = int(json.loads(ck.read_text()).get("step", 0))
        prior_s = float(json.loads(hf.read_text()).get("seconds", 0.0)) if hf.is_file() else 0.0
        target = int(kwargs["steps"])
        steps_done = max(0, target - prior_step)
        sess_s = float(steps_done * 2.0)
        total_s = prior_s + sess_s
        ck.write_text(json.dumps({"step": max(prior_step, target)}))
        hf.write_text(json.dumps({"history": [], "seconds": total_s, "session_seconds": sess_s}))
        calls.append({"out_dir": str(od), "steps": target, "schedule_steps": kwargs.get("schedule_steps"),
                      "seed": kwargs.get("seed"), "steps_done": steps_done})
        adir = od / "adapter"
        if kwargs.get("save_adapter"):
            adir.mkdir(parents=True, exist_ok=True)
            (adir / "adapter_model.safetensors").write_bytes(f"trained-{od}".encode())
            (adir / "adapter_config.json").write_bytes(b'{"r":1}')
        rpath = od / "rows.safetensors"
        if model.rows_param is not None:
            rpath.write_bytes(f"rows-{od}".encode())
        return {"seconds": round(total_s, 1), "session_seconds": round(sess_s, 1),
                "adapter_dir": str(adir), "rows_path": str(rpath) if model.rows_param is not None else None,
                "peak_mib": 64.0}

    def eval_model(adapter_dir=None, rows_path=None, n_new=0, tok_dir=None, **kw):
        return FakeTok(), FakeLM(n_new)

    tl.build_rows_plus_lora = build_rl
    tl.build_rows_base_model = lambda n_new, init, tok_dir=None, retry_level=0: (FakeLM(n_new), FakeTok(), FakeLM(n_new).rows_param, {})
    tl.build_lora_model = build_lm
    tl.train_loop = train_loop
    tl.eval_trained_model = eval_model

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "safetensors", st_pkg)
    monkeypatch.setitem(sys.modules, "safetensors.torch", st_t)
    monkeypatch.setitem(sys.modules, "trainlib", tl)


class TestMinimalGpuPathExecutionAndCompleteness:
    def test_execute_plan_seed_real_control_flow_and_resume(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        dev = make_dev_rows(6)
        lock = make_lock(paths, n_boot=20, dev_rows=dev)
        items = _combo_items(tmp_path / "items", lock, dev)
        # Make rank map only use layers 0/1 with ranks matching adapter source fake shape and layer units.
        sched = [["r1", "r2"] for _ in range(20)]
        plan = H49.build_joint_plan({"combinable_items": [items[0], items[2]]}, lock, seed=47,
                                    full_schedule=sched, q07_recipe={"steps": 20, "pilot_steps": 5},
                                    arm_name="joint_combo")
        assert plan["n_new"] == 1024 and plan["eligible_adapters"]
        # Ensure fake safetensors source shape (4,4) is what FakeLM targets use (already (4,4)).
        calls, events = [], []
        _install_fake_gpu_modules(monkeypatch, calls, events)

        def fake_eval(ctx, tag, tok_e, model_e, dev_rows, use_expanded=True):
            od = ctx.path(f"eval_{tag}")
            od.mkdir(parents=True, exist_ok=True)
            outs = [{"id": r["id"], "direction": r["direction"], "reference": r["reference"],
                     "translation": r["reference"], "capped": False, "seconds": 0.1} for r in dev_rows]
            with (od / "outputs.jsonl").open("w", encoding="utf-8") as f:
                for x in outs:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
            with (od / "scores.jsonl").open("w", encoding="utf-8") as f:
                for r in dev_rows:
                    f.write(json.dumps({"id": r["id"], "comet": 0.85, "chrfpp": 50.0}) + "\n")
            return outs, {"directions": {}}, str(od)

        monkeypatch.setattr(H49, "_eval_and_score", fake_eval)
        monkeypatch.setattr(H49, "_benchmark_generation",
                            lambda *a, **k: {"target_p50_seconds": 0.4, "by_direction": {"zh-my": {"p50_seconds": 0.4}}})

        root = tmp_path / "run_root"
        ctx1 = FakeCtx(root, {}, {})
        ctx1.task = "R49G09"
        ctx1.attempt = 1
        ctx1.attempt_dir = root / "tasks" / "R49G09" / "attempt-1"
        ctx1.attempt_dir.mkdir(parents=True, exist_ok=True)
        out1 = ctx1.path("train/joint/seed47")
        r1 = H49._execute_plan_seed(ctx1, plan, sched, dev, lock, out1, "j1", rows_list=[])
        assert r1["status"] == "DONE" and r1["pilot_executed"] is True
        # Pilot 5 steps * 2s = 10s, full remaining 15 steps * 2s = 30s -> cumulative 40s on full history.
        assert r1["total_train_seconds"] == pytest.approx(40.0)
        assert r1["session_seconds"] == pytest.approx(30.0)
        assert all(c["schedule_steps"] == 20 for c in calls)
        assert [c["steps"] for c in calls] == [5, 20]
        assert events and events[0][0] == "seed" and events[0][1] == 47
        seed_pos = next(i for i, e in enumerate(events) if e[0] == "seed")
        build_pos = next(i for i, e in enumerate(events) if e[0] == "build")
        assert seed_pos < build_pos
        assert r1["initialization_report"]["loaded_rows"] is True
        assert all(a["loaded_tensor_count"] >= 1 for a in r1["initialization_report"]["adapters"])
        assert H49._verify_recorded_weights(r1) is True

        # Attempt 2 resumes from completed full checkpoint in attempt 1: skips pilot, does 0 new steps, keeps cumulative time.
        ctx2 = FakeCtx(root, {}, {})
        ctx2.task = "R49G09"
        ctx2.attempt = 2
        ctx2.attempt_dir = root / "tasks" / "R49G09" / "attempt-2"
        ctx2.attempt_dir.mkdir(parents=True, exist_ok=True)
        out2 = ctx2.path("train/joint/seed47")
        calls.clear()
        r2 = H49._execute_plan_seed(ctx2, plan, sched, dev, lock, out2, "j1_resume", rows_list=[])
        assert r2["resumed_phase"] == "full" and r2["pilot_executed"] is False
        assert len(calls) == 1 and calls[0]["steps_done"] == 0
        assert r2["total_train_seconds"] == pytest.approx(40.0)
        assert r2["session_seconds"] == pytest.approx(0.0)

    def test_g10_incomplete_eval_or_missing_timing_blocks_and_c06_rejects_false_flag(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(8)
        lock = make_lock(paths, n_boot=20, dev_rows=dev)
        lock["_paths"] = paths
        items = _combo_items(tmp_path, lock, dev)[:2]
        jl = {"status": "DONE", "any_passed": True, "combinable_items": items, "combinable_arms": [x["item"] for x in items]}
        monkeypatch.setattr(H49.M, "load_dev900", lambda: dev)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        sched = [["r1", "r2"] for _ in range(10)]
        jruns = {}
        for s in SEEDS:
            cr = make_run(tmp_path, "joint_combo", s, dev, lock, z_diff=0.03, n_new=1024)
            jruns[f"joint_combo|seed{s}"] = cr
        joint = {"status": "DONE", "runs": jruns, "arms": {"joint_combo": seed47_arm([jruns[f"joint_combo|seed{s}"] for s in SEEDS])},
                 "combo_item_ids": jl["combinable_arms"], "full_schedule": sched,
                 "schedule_sha256": C.sha256_obj(sched), "full_steps": 10, "pilot_steps": 2, "formal_full_schedule_verified": True}

        def run_case(mode):
            ctx = FakeCtx(tmp_path / f"ctx_{mode}", {
                ("R49C05", "joint-lock.json"): jl, ("R49G09", "joint.json"): joint, ("R48C02", "lock.json"): lock,
            }, {"R49G09": "DONE"})
            monkeypatch.setattr(H49, "_resolve_plan_rows_list", lambda *a, **k: [])

            def bad_exec(ctx, plan, schedule, dev_rows_arg, lock_arg, out_dir, tag, rows_list=None):
                r = make_run(out_dir, "loo_bad", plan["seed"], dev_rows_arg, lock_arg, z_diff=0.02, n_new=plan["n_new"])
                r["training_identity"] = dict(plan["training_identity"])
                if mode == "incomplete":
                    # Truncate on-disk outputs by 2 rows while leaving plausible metrics/summary intact.
                    lines = Path(r["outputs_path"]).read_text(encoding="utf-8").splitlines()
                    Path(r["outputs_path"]).write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
                else:
                    r["timing"] = {"by_direction": {"zh-my": {}}}
                return r

            monkeypatch.setattr(H49, "_execute_plan_seed", bad_exec)
            out = H49.task_R49G10(ctx)
            assert out["status"] == "BLOCKED", mode
            doc = ctx.written["ablation.json"]
            assert doc["status"] == "BLOCKED" and doc["full_dev900_verified"] is False

        run_case("incomplete")
        run_case("missing_timing")

        # C06 independently rejects an ablation entry explicitly flagged full_dev_eval_complete=False.
        ctx, paths2, _dev2 = _c06_fixture(tmp_path / "c06f", monkeypatch, candidate_gain=0.05)
        ab = ctx.documents[("R49G10", "ablation.json")]
        ab["ablations"][ab["combo_item_ids"][0]]["full_dev_eval_complete"] = False
        out = H49.task_R49C06(ctx)
        assert out["status"] == "DONE"
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is False
        assert fp["candidate_evaluation"]["ablation_check"]["ok"] is False
        assert fp["locked_candidate"]["model"] == "Q07_reference"


# =========================================================================== Independent spec review round-2 blockers
def _direct_ablation_doc_for_fixture(ctx, dev):
    ab = copy.deepcopy(ctx.documents[("R49G10", "ablation.json")])
    return ab


class TestSpecReviewBlockers:
    # Item 1
    def test_1_c06_requires_g09_plan_seed_and_exact_plan_identity(self, tmp_path, monkeypatch):
        ctx, paths, dev = _c06_fixture(tmp_path / "pos", monkeypatch, candidate_gain=0.05)
        assert H49.task_R49C06(ctx)["status"] == "DONE"
        assert ctx.written["fp-gate.json"]["qualified_float_candidate"] is True

        # Absent plans -> cannot qualify.
        ctx, _, _ = _c06_fixture(tmp_path / "noplans", monkeypatch, candidate_gain=0.05)
        j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        j.pop("plans")
        ctx.documents[("R49G09", "joint.json")] = j
        H49.task_R49C06(ctx)
        assert ctx.written["fp-gate.json"]["qualified_float_candidate"] is False
        assert ctx.written["fp-gate.json"]["locked_candidate"]["model"] == "Q07_reference"

        # Forged run plan_sha or training identity that differs from plan_seed fails even with self-consistent run hash.
        for mode in ("run_plan_sha", "run_ti"):
            ctx, _, _ = _c06_fixture(tmp_path / f"bad_{mode}", monkeypatch, candidate_gain=0.05)
            j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
            r = j["runs"]["joint_combo|seed47"]
            if mode == "run_plan_sha":
                r["plan_sha256"] = "0" * 64
            else:
                r["training_identity"]["lr_tamper"] = 1
                r["training_identity_sha256"] = C.sha256_obj(r["training_identity"])
            ctx.documents[("R49G09", "joint.json")] = j
            H49.task_R49C06(ctx)
            fp = ctx.written["fp-gate.json"]
            assert fp["qualified_float_candidate"] is False and fp["locked_candidate"]["model"] == "Q07_reference", mode

    # Item 2
    def test_2_ablation_prereq_requires_every_flag_sha_count_and_timing(self, tmp_path, monkeypatch):
        ctx, paths, dev = _c06_fixture(tmp_path / "abok", monkeypatch, candidate_gain=0.05)
        jl = ctx.documents[("R49C05", "joint-lock.json")]
        lock = ctx.documents[("R48C02", "lock.json")]
        ids = [r["id"] for r in dev]
        ok = H49._check_ablation_prerequisite(ctx.documents[("R49G10", "ablation.json")], jl, ids, lock=lock, dev_rows=dev)
        assert ok["ok"] is True, ok

        def check_mut(fn):
            ab = copy.deepcopy(ctx.documents[("R49G10", "ablation.json")])
            fn(ab)
            return H49._check_ablation_prerequisite(ab, jl, ids, lock=lock, dev_rows=dev)["ok"]

        iid = jl["combinable_arms"][0]
        assert check_mut(lambda a: a.pop("all_eval_complete")) is False
        assert check_mut(lambda a: a.update(all_eval_complete=None)) is False
        assert check_mut(lambda a: a["ablations"][iid].pop("full_dev_eval_complete")) is False
        assert check_mut(lambda a: a["ablations"][iid]["per_seed"]["83"].pop("full_dev_eval_complete")) is False
        assert check_mut(lambda a: a["ablations"][iid]["per_seed"]["47"].update(outputs_sha256=None)) is False
        assert check_mut(lambda a: a["ablations"][iid]["per_seed"]["47"].update(scores_sha256=None)) is False
        assert check_mut(lambda a: a["ablations"][iid]["per_seed"]["47"].pop("timing")) is False
        assert check_mut(lambda a: a["ablations"][iid]["per_seed"]["47"]["timing"].update(target_p50_seconds=None, by_direction={"zh-my": {}})) is False
        assert check_mut(lambda a: a["ablations"][iid]["per_seed"]["47"].update(full_dev_eval_complete=True)) is True

        # Real 900 expectation requires full_dev900_verified is True even if other fields pass.
        lock900 = copy.deepcopy(lock)
        lock900["dev_eval"] = {"rows": 900, "per_direction": 450}
        ab = copy.deepcopy(ctx.documents[("R49G10", "ablation.json")])
        ab["all_eval_complete"] = True
        ab.pop("full_dev900_verified", None)
        assert H49._check_ablation_prerequisite(ab, jl, ids, lock=lock900, dev_rows=dev)["ok"] is False

        # Tamper scores file content after SHAs recorded -> rejects.
        ab = copy.deepcopy(ctx.documents[("R49G10", "ablation.json")])
        sp = Path(ab["ablations"][iid]["per_seed"]["47"]["scores_path"])
        orig = sp.read_bytes()
        sp.write_bytes(orig + b"\n")
        try:
            assert H49._check_ablation_prerequisite(ab, jl, ids, lock=lock, dev_rows=dev)["ok"] is False
        finally:
            sp.write_bytes(orig)

    # Item 3
    def test_3_c06_mandatory_shas_and_base_tokenizer(self, tmp_path, monkeypatch):
        required_keys = ("adapter_config_sha256", "checkpoint_sha256", "outputs_sha256",
                         "scores_sha256", "base_tokenizer_sha256", "checkpoint_path")
        for k in required_keys:
            ctx, _, _ = _c06_fixture(tmp_path / f"missing_{k}", monkeypatch, candidate_gain=0.05)
            j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
            j["runs"]["joint_combo|seed47"].pop(k)
            ctx.documents[("R49G09", "joint.json")] = j
            H49.task_R49C06(ctx)
            fp = ctx.written["fp-gate.json"]
            assert fp["qualified_float_candidate"] is False and fp["locked_candidate"]["model"] == "Q07_reference", k

        ctx, paths, _ = _c06_fixture(tmp_path / "no_tok_json", monkeypatch, candidate_gain=0.05)
        j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        r = j["runs"]["joint_combo|seed47"]
        r["tokenizer_files"] = {k: v for k, v in r["tokenizer_files"].items() if k != "tokenizer.json"}
        r["tokenizer_files_sha256"] = C.sha256_obj(r["tokenizer_files"])
        ctx.documents[("R49G09", "joint.json")] = j
        H49.task_R49C06(ctx)
        assert ctx.written["fp-gate.json"]["qualified_float_candidate"] is False

        # Base tokenizer file tamper invalidates Q07 reference identity too.
        ctx, paths, _ = _c06_fixture(tmp_path / "tamper_bt", monkeypatch, candidate_gain=0.05)
        bt = Path(paths["base_dir"]) / "tokenizer.json"
        orig = bt.read_bytes()
        bt.write_bytes(orig + b"X")
        try:
            H49.task_R49C06(ctx)
            fp = ctx.written["fp-gate.json"]
            assert fp["qualified_float_candidate"] is False
            assert fp["reference_identity_check"]["ok"] is False
        finally:
            bt.write_bytes(orig)

    # Item 4
    def test_4_q07_recipe_parses_real_values_and_g09_blocks_prerequisites(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        monkeypatch.setattr(H49.M, "Q07_DIR", paths["q07_dir"])
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        monkeypatch.setattr(H49, "FIT_Q07", Path(paths["files"]["fit_tokens_q07"]))
        lock = make_lock(paths, dev_rows=make_dev_rows(4))
        qi = H49._q07_recipe_info(lock)
        assert qi["ok"] is True and qi["steps"] == 7546 and qi["lr"] == pytest.approx(5e-5)
        assert qi["units_by_layer"]["0"] == 64 and qi["units_by_layer"]["1"] == 32
        assert qi["plan_sha256"] == lock["identities"]["q07_plan"]
        assert qi["adapter_config_sha256"] == lock["identities"]["q07_config"]

        jl = {"any_passed": True, "combinable_items": [{"item": "i1", "kind": "layer_recipe"}],
              "admitted_items": [{"item": "i1", "kind": "layer_recipe"}], "combinable_arms": ["i1"]}

        def blocked_g09(ctx_root, mutate, env_steps=None):
            c = FakeCtx(ctx_root, {
                ("R48C02", "lock.json"): copy.deepcopy(lock),
                ("R49C05", "joint-lock.json"): copy.deepcopy(jl),
            }, {})
            mutate(c.documents[("R48C02", "lock.json")])
            monkeypatch.setattr(H49.M, "load_arm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("GPU must not start")))
            monkeypatch.setattr(H49, "_execute_plan_seed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("train must not start")))
            if env_steps is not None:
                monkeypatch.setenv("R48R49_FULL_STEPS", env_steps)
            else:
                monkeypatch.delenv("R48R49_FULL_STEPS", raising=False)
            out = H49.task_R49G09(c)
            assert out["status"] == "BLOCKED"
            assert c.written["joint.json"]["status"] == "BLOCKED"

        blocked_g09(tmp_path / "b1", lambda l: l["identities"].pop("q07_plan"))
        blocked_g09(tmp_path / "b2", lambda l: l["identities"].update(q07_config="0" * 64))

        def break_plan_field(field):
            def m(l):
                p = paths["q07_dir"] / "pilot" / "plan.json"
                d = json.loads(p.read_text())
                if field == "lr":
                    d.get("recipe", {}).pop("lr", None)
                    d.pop("lr", None)
                else:
                    d.pop(field)
                p.write_text(json.dumps(d))
                l["identities"]["q07_plan"] = C.sha256_file(p)
            return m

        # Save/restore Q07 plan bytes around plan mutation cases.
        pplan = paths["q07_dir"] / "pilot" / "plan.json"
        orig_plan_bytes = pplan.read_bytes()
        try:
            blocked_g09(tmp_path / "b_lr", break_plan_field("lr"))
            pplan.write_bytes(orig_plan_bytes)
            blocked_g09(tmp_path / "b_steps", break_plan_field("steps"))
        finally:
            pplan.write_bytes(orig_plan_bytes)

        pcfg = paths["q07_dir"] / "pilot" / "out" / "adapter" / "adapter_config.json"
        orig_cfg_bytes = pcfg.read_bytes()
        try:
            def no_rank(l):
                d = json.loads(pcfg.read_text())
                d.pop("r", None)
                d.pop("rank_pattern", None)
                pcfg.write_text(json.dumps(d))
                l["identities"]["q07_config"] = C.sha256_file(pcfg)
                pd = json.loads(pplan.read_text())
                pd.get("recipe", {}).pop("rank", None)
                pd.pop("rank_pattern", None)
                pplan.write_text(json.dumps(pd))
                l["identities"]["q07_plan"] = C.sha256_file(pplan)
            blocked_g09(tmp_path / "b_rank", no_rank)
        finally:
            pcfg.write_bytes(orig_cfg_bytes)

    def test_4_g09_formal_flag_only_after_proof_and_env_override_false(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        monkeypatch.setattr(H49.M, "Q07_DIR", paths["q07_dir"])
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        monkeypatch.setattr(H49, "FIT_Q07", Path(paths["files"]["fit_tokens_q07"]))
        lock = make_lock(paths, n_boot=10, dev_rows=make_dev_rows(4))
        dev = make_dev_rows(4)
        monkeypatch.setattr(H49.M, "load_dev900", lambda: dev)
        items = [{"item": "layers:l", "kind": "layer_recipe", "n_new_imposed": None,
                  "spec": {"layers": [0, 1], "total_units": 32, "units_by_layer": {"0": 16, "1": 16}},
                  "per_seed": {str(s): make_run(tmp_path / f"src{s}", "l", s, dev, lock,
                                                lora_spec={"layers": [0, 1], "total_units": 32, "units_by_layer": {"0": 16, "1": 16}}) for s in SEEDS}}]
        for srec in items[0]["per_seed"].values():
            srec["n_new"] = 1024
            srec["tok_dir"] = paths["q04_tok_dir"]
            srec["tokenizer_files_sha256"] = C.sha256_obj(H49.tokenizer_file_hashes(paths["q04_tok_dir"]))
        jl = {"status": "DONE", "any_passed": True, "combinable_items": items, "admitted_items": items,
              "combinable_arms": ["layers:l"]}
        monkeypatch.setattr(H49, "_joint_full_context", lambda ctx, l, steps: (
            [["r1", "r2"] for _ in range(steps)], C.sha256_obj([["r1", "r2"]] * steps), "d"*64, ["r1"]))

        class DummyQModel:
            pass

        import types as _types
        fake_torch = _types.ModuleType("torch")
        fake_torch.cuda = _types.SimpleNamespace(empty_cache=lambda: None)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr(H49.M, "load_arm", lambda arm: (object(), DummyQModel(), {}))
        monkeypatch.setattr(H49, "_benchmark_generation", lambda *a, **k: {"protocol_id": "hy-mt3-greedy-latency-v1",
                            "protocol": "p", "repeats": 3, "target_p50_seconds": 0.5,
                            "by_direction": {"zh-my": {"p50_seconds": 0.5}}})

        def fake_exec(ctx, plan, schedule, dev_rows_arg, lock_arg, out_dir, tag, rows_list=None):
            od = Path(out_dir)
            od.mkdir(parents=True, exist_ok=True)
            ck = od / "checkpoint.pt"
            ck.write_bytes(b"ckpt")
            Path(str(ck) + ".step").write_text(str(plan["train_config"]["steps"]))
            ad = od / "adapter"
            ad.mkdir(parents=True, exist_ok=True)
            (ad / "adapter_model.safetensors").write_bytes(b"w-" + plan["arm"].encode() + str(plan["seed"]).encode())
            (ad / "adapter_config.json").write_bytes(b"{}")
            r = dict(make_run(od, plan["arm"], plan["seed"], dev_rows_arg, lock_arg, n_new=plan["n_new"],
                              tok_dir=plan["tok_dir"], lora_spec=plan["lora_spec"], steps=plan["train_config"]["steps"]))
            r.update({"checkpoint_path": str(ck), "checkpoint_sha256": C.sha256_file(ck), "checkpoint_step": plan["train_config"]["steps"],
                      "plan_sha256": plan["plan_sha256"], "training_identity": dict(plan["training_identity"]),
                      "training_identity_sha256": C.sha256_obj(plan["training_identity"]),
                      "timing": {"adapter_sha256": r["adapter_sha256"], "base_model_sha256": r["base_model_sha256"],
                                 "protocol_id": "hy-mt3-greedy-latency-v1"}})
            return r

        monkeypatch.setattr(H49, "_execute_plan_seed", fake_exec)
        monkeypatch.setattr(H49, "_verify_recorded_weights", lambda r: True)
        monkeypatch.setattr(H49, "_resolve_plan_rows_list", lambda *a, **k: [])
        monkeypatch.setattr(H49, "_checkpoint_step",
                            lambda p: int(Path(str(p) + ".step").read_text()) if Path(str(p) + ".step").is_file() else None,
                            raising=False)

        def run_case(env_val, sub):
            if env_val is None:
                monkeypatch.delenv("R48R49_FULL_STEPS", raising=False)
            else:
                monkeypatch.setenv("R48R49_FULL_STEPS", env_val)
            c = FakeCtx(tmp_path / sub, {
                ("R48C02", "lock.json"): lock, ("R49C05", "joint-lock.json"): jl,
                ("R48C09", "allocation.json"): {"lr": {"row_lr": 1e-4}},
            }, {"R48C09": "DONE"})
            monkeypatch.setattr(H49, "_joint_full_context", lambda ctx, l, steps: (
                [["r1", "r2"] for _ in range(steps)], C.sha256_obj([["r1", "r2"] for _ in range(steps)]), "d"*64, ["r1"]))
            out = H49.task_R49G09(c)
            assert out["status"] == "DONE", out
            return c.written["joint.json"]

        # With env override formal_full_schedule_verified MUST be False.
        j_smoke = run_case("12", "smoke")
        assert j_smoke["full_steps"] == 12 and j_smoke["formal_full_schedule_verified"] is False
        # Without env override exact verified Q07 steps/SHAs/ranks -> formal proof True.
        j_formal = run_case(None, "formal")
        assert j_formal["full_steps"] == 7546 and j_formal["formal_full_schedule_verified"] is True
        bad_run = dict(j_formal["runs"]["joint_combo|seed47"], checkpoint_step=None)
        assert H49._formal_run_files_ok(bad_run, 7546) is False

    # Item 5
    def test_5_adapter_context_matching_and_incompatible_vocab_rejected(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(8)
        lock = make_lock(paths, dev_rows=dev)
        items = _combo_items(tmp_path / "ctxsrc", lock, dev)
        # G05 layer source has explicit context (n_new=1024, Q04 tok_dir/tokenizer sha).
        layer_item = copy.deepcopy(items[2])
        src0 = layer_item["per_seed"]["47"]
        tgt_q04 = {"n_new": 1024, "tok_dir": paths["q04_tok_dir"],
                   "tokenizer_files_sha256": C.sha256_obj(H49.tokenizer_file_hashes(paths["q04_tok_dir"]))}
        src_ctx = {"n_new": src0["n_new"], "tok_dir": src0["tok_dir"], "tokenizer_files_sha256": src0["tokenizer_files_sha256"]}
        ok, _ = H49._adapter_context_match(src_ctx, tgt_q04)
        assert ok is True
        for bad_ctx in ({**src_ctx, "n_new": 0}, {**src_ctx, "tok_dir": paths["base_tok_dir"]},
                        {**src_ctx, "tokenizer_files_sha256": "0" * 64}, {"n_new": 1024}):
            ok_b, reasons = H49._adapter_context_match(bad_ctx, tgt_q04)
            assert ok_b is False and reasons

        # Without TD imposer, combo target context is base n_new=0 -> G05 Q04 adapter weights must not be eligible.
        sched = [["r1", "r2"]]
        p_base_target = H49.build_joint_plan([layer_item], lock, seed=47, full_schedule=sched, arm_name="joint_loo_without_td")
        assert all(a["item"] != layer_item["item"] for a in p_base_target["eligible_adapters"])
        assert any(x["item"] == layer_item["item"] and x["reason"] == "vocab_context_mismatch" for x in p_base_target["ineligible_adapters"])

        # In Q04 1024 TD context the same layer adapter matches context and is eligible.
        td_item = items[0]
        p_q04_target = H49.build_joint_plan([td_item, layer_item], lock, seed=47, full_schedule=sched, arm_name="joint_combo")
        assert any(a["item"] == layer_item["item"] for a in p_q04_target["eligible_adapters"])

        # G05 source context explicit in _run_short_arm output contract.
        import inspect
        assert "source_context" in inspect.getsource(H49._run_short_arm)
        assert "source_context" in inspect.getsource(H49.task_R49G05) or "source_context" in inspect.getsource(H49._run_short_arm)

    # Item 6
    def test_6_c05_strict_run_identity_frozen_fields_and_no_kind_override(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(12)
        lock = make_lock(paths, dev_rows=dev)
        ctrl = {s: make_run(tmp_path / f"ctrl{s}", "ctrl", s, dev, lock) for s in SEEDS}
        good = {s: make_run(tmp_path / f"cand{s}", "cand", s, dev, lock, z_diff=0.05) for s in SEEDS}
        r0 = H49.evaluate_candidate_shortlist(good, ctrl, dev, lock, candidate_id="c")
        assert r0["status"] == "CONFIRMED", r0

        def mut_run(fn):
            cand = {s: dict(r) for s, r in good.items()}
            cand[131] = copy.deepcopy(cand[131])
            fn(cand[131])
            r = H49.evaluate_candidate_shortlist(cand, ctrl, dev, lock, candidate_id="c")
            assert r["status"] == "NOT_CONFIRMED" and r["negative"] is False, r
            assert r["passed"] is False

        mut_run(lambda r: r.pop("status"))
        mut_run(lambda r: r.update(status=None))
        mut_run(lambda r: r.pop("seed"))
        mut_run(lambda r: r.update(seed=47))
        mut_run(lambda r: r.pop("schedule_sha256"))
        mut_run(lambda r: r.update(base_model_sha256="1" * 64))
        mut_run(lambda r: r.pop("base_model_sha256"))
        mut_run(lambda r: r.update(steps=199))
        mut_run(lambda r: r.pop("steps"))
        mut_run(lambda r: r.update(lr=2e-4))
        mut_run(lambda r: r.pop("lr"))
        mut_run(lambda r: r.pop("warmup_share"))
        mut_run(lambda r: r.update(direction_weights={"zh-my": 0.5, "my-zh": 0.5}))

        # Missing control runs -> NOT_CONFIRMED not NEGATIVE.
        r_mc = H49.evaluate_candidate_shortlist(good, {}, dev, lock, candidate_id="c")
        assert r_mc["status"] == "NOT_CONFIRMED" and r_mc["negative"] is False

        # Missing frozen flag -> NOT_CONFIRMED, never silently default or treat as NEGATIVE.
        for flag in ("rank_and_mask_must_beat_strongest_simple_control", "no_confirmed_new_critical_error",
                     "other_direction_comet_point_diff_min", "target_direction_improving_seeds_min"):
            l2 = copy.deepcopy(lock)
            l2["thresholds_frozen"]["shortlist"].pop(flag)
            r_f = H49.evaluate_candidate_shortlist(good, ctrl, dev, l2, candidate_id="c")
            assert r_f["status"] == "NOT_CONFIRMED", flag

        # Frozen flag False is respected for rank kind (not overridden by kind).
        l3 = copy.deepcopy(lock)
        l3["thresholds_frozen"]["shortlist"]["rank_and_mask_must_beat_strongest_simple_control"] = False
        weak_simple = {"uniform_rank": {s: make_run(tmp_path / f"us{s}", "u", s, dev, lock, z_diff=0.2) for s in SEEDS}}
        r_kind = H49.evaluate_candidate_shortlist(
            good, ctrl, dev, l3, simple_control_runs=weak_simple,
            candidate_id="rank:x", kind="rank_allocation")
        assert r_kind["status"] == "CONFIRMED", r_kind

        # Frozen flag True but missing simple controls -> NOT_CONFIRMED (not NEGATIVE).
        r_miss_sc = H49.evaluate_candidate_shortlist(
            good, ctrl, dev, lock, simple_control_runs=None, candidate_id="rank:x", kind="rank_allocation")
        assert r_miss_sc["status"] == "NOT_CONFIRMED" and r_miss_sc["negative"] is False

    # Item 7
    def test_7_g10_combo_ids_must_equal_full_admitted_set(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        dev = make_dev_rows(4)
        monkeypatch.setattr(H49.M, "load_dev900", lambda: dev)
        lock = make_lock(paths, n_boot=10, dev_rows=dev)
        items = [{"item": "i1", "kind": "layer_recipe"}, {"item": "i2", "kind": "layer_recipe"}]
        jl = {"status": "DONE", "any_passed": True, "combinable_items": items, "admitted_items": items,
              "combinable_arms": ["i1", "i2"]}
        for jval in (["i1"], None):
            joint = {"status": "DONE", "full_schedule": [["a"]], "schedule_sha256": C.sha256_obj([["a"]]),
                     "formal_full_schedule_verified": True}
            if jval is not None:
                joint["combo_item_ids"] = jval
            ctx = FakeCtx(tmp_path / f"g10_{jval}", {
                ("R48C02", "lock.json"): lock, ("R49C05", "joint-lock.json"): jl, ("R49G09", "joint.json"): joint,
            }, {"R49G09": "DONE"})
            monkeypatch.setattr(H49, "_execute_plan_seed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no train")))
            out = H49.task_R49G10(ctx)
            assert out["status"] == "BLOCKED"

    def test_7_single_reuse_verifies_base_model_file_adapter_config_and_io_shas(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q04_DIR", paths["q04_dir"])
        dev = make_dev_rows(6)
        lock = make_lock(paths, n_boot=20, dev_rows=dev)
        sched = [["r1", "r2"] for _ in range(10)]
        plan = H49.build_joint_plan([], lock, seed=47, full_schedule=sched, arm_name="joint_original_vocab")
        run = make_run(tmp_path, "ctrl", 47, dev, lock, n_new=0, tok_dir=plan["tok_dir"],
                       schedule_sha=plan["schedule_sha256"], data_sha=plan["data_identity_sha256"],
                       lora_spec=plan["lora_spec"], steps=plan["train_config"]["steps"])
        run["training_identity"] = dict(plan["training_identity"])
        run["training_identity_sha256"] = C.sha256_obj(run["training_identity"])
        ids = [r["id"] for r in dev]
        assert H49.check_control_reuse_identity(plan, run, expected_dev_ids=ids)["match"] is True

        def expect_false(fn, restore=None):
            fn()
            try:
                assert H49.check_control_reuse_identity(plan, run, expected_dev_ids=ids)["match"] is False
            finally:
                if restore:
                    restore()

        # Base model file tamper on disk (restore after).
        bmp = Path(paths["base_model_path"])
        b_orig = bmp.read_bytes()
        expect_false(lambda: bmp.write_bytes(b_orig + b"X"), lambda: bmp.write_bytes(b_orig))

        acf = Path(run["adapter_dir"]) / "adapter_config.json"
        ac_orig = acf.read_bytes()
        expect_false(lambda: acf.write_bytes(ac_orig + b"X"), lambda: acf.write_bytes(ac_orig))
        saved_ac_sha = run["adapter_config_sha256"]
        expect_false(lambda: run.update(adapter_config_sha256=None), lambda: run.update(adapter_config_sha256=saved_ac_sha))

        saved_o_sha, saved_s_sha = run["outputs_sha256"], run["scores_sha256"]
        expect_false(lambda: run.update(outputs_sha256=None), lambda: run.update(outputs_sha256=saved_o_sha))
        expect_false(lambda: run.update(scores_sha256=None), lambda: run.update(scores_sha256=saved_s_sha))
        sp = Path(run["scores_path"])
        s_orig = sp.read_bytes()
        expect_false(lambda: sp.write_bytes(s_orig + b"\n"), lambda: sp.write_bytes(s_orig))

        # Timing target direction uses lock target_direction, not hardcoded zh-my.
        assert "target_d = lock.get(\"thresholds_frozen\"" in inspect.getsource(H49.task_R49G10)
        src_g10 = inspect.getsource(H49.task_R49G10)
        assert 'c_p50 = _target_p50(run.get("timing"), target_d)' in src_g10

    # Item 8
    def test_8_timing_and_train_time_provenance_gates_efficiency(self, tmp_path):
        paths = make_paths(tmp_path)
        lock = make_lock(paths)
        dev = make_dev_rows(20)
        helper = TestC06QualificationAndBindings()

        # Baseline efficiency positive with complete timing identity.
        ok = helper._eval(tmp_path, lock, dev, z_diff=0.0)
        assert ok["efficiency_path"]["passes"] is True

        # Unverified reference train time -> efficiency UNVERIFIED even with 20% p50 reduction.
        unt = helper._eval(tmp_path, lock, dev, z_diff=-0.02, reference_train_time_verified=False)
        assert unt["efficiency_path"]["status"] == "UNVERIFIED" and unt["efficiency_path"]["passes"] is False
        assert unt["qualified"] is False and unt["status"] == "UNVERIFIED"

        # Protocol / base SHA / adapter SHA mismatches -> efficiency UNVERIFIED.
        bad_cases = [
            {"protocol_id": "different-protocol"},
            {"base_model_sha256": "b" * 64},
            {"adapter_sha256": None},
        ]
        for patch in bad_cases:
            res = helper._eval(tmp_path, lock, dev, z_diff=-0.02, candidate_timing=patch)
            assert res["efficiency_path"]["status"] == "UNVERIFIED", (patch, res["efficiency_path"])
            assert res["efficiency_path"]["passes"] is False and res["qualified"] is False

    def test_8_c06_handler_checks_timing_shas_and_locked_q07_train_time(self, tmp_path, monkeypatch):
        # Candidate timing adapter SHA not matching candidate run adapter SHA -> efficiency UNVERIFIED.
        ctx, paths, _ = _c06_fixture(tmp_path / "badct", monkeypatch, candidate_gain=0.0)
        j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        j["runs"]["joint_combo|seed47"]["timing"]["adapter_sha256"] = "e" * 64
        ctx.documents[("R49G09", "joint.json")] = j
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["candidate_evaluation"]["efficiency_path"]["status"] == "UNVERIFIED"
        assert fp["qualified_float_candidate"] is False

        # Q07 timing adapter SHA mismatch -> efficiency UNVERIFIED.
        ctx, paths, _ = _c06_fixture(tmp_path / "badqt", monkeypatch, candidate_gain=0.0)
        j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        j["reference_q07_timing"]["adapter_sha256"] = "f" * 64
        ctx.documents[("R49G09", "joint.json")] = j
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["candidate_evaluation"]["efficiency_path"]["status"] == "UNVERIFIED"
        assert fp["qualified_float_candidate"] is False

        # Remove train_seconds from Q07 plan (re-hash into lock and rebind baseline contract hash) -> train time unbound -> efficiency UNVERIFIED.
        ctx, paths, dev = _c06_fixture(tmp_path / "notime", monkeypatch, candidate_gain=-0.03)
        lock = ctx.documents[("R48C02", "lock.json")]
        pp = paths["q07_dir"] / "pilot" / "plan.json"
        po = json.loads(pp.read_text())
        po.pop("train_seconds", None)
        pp.write_text(json.dumps(po))
        lock["identities"]["q07_plan"] = C.sha256_file(pp)
        # Keep G09 joint provenance consistent with that locked plan (isolate train-time unbound path from post-G09 tamper).
        jn = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        jn["q07_recipe_provenance"] = H49._q07_recipe_info(lock)
        ctx.documents[("R49G09", "joint.json")] = jn
        # Rebind baseline records to updated contract sha so only train time provenance is affected.
        bp = Path(ctx.documents[("R48G01", "baseline.jsonl")])
        recs = [json.loads(l) for l in bp.read_text(encoding="utf-8").splitlines() if l.strip()]
        csha = C.sha256_obj(lock["identities"])
        for r in recs:
            r["contract_identity_sha256"] = csha
        bp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["candidate_evaluation"]["efficiency_path"]["status"] == "UNVERIFIED", fp["candidate_evaluation"].get("efficiency_path")
        assert fp["qualified_float_candidate"] is False

    # Item 9
    def test_9_trainlib_interruption_checkpoint_preserves_history_and_seconds(self, tmp_path, monkeypatch):
        import importlib.util
        import pickle
        import types

        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        fn_mod = types.ModuleType("torch.nn.functional")

        class DummyModule:
            def __init__(self, *a, **k):
                pass

        nn_mod.Module = DummyModule
        nn_mod.utils = types.SimpleNamespace(clip_grad_norm_=lambda p, c: 0.0)
        torch_mod.nn = nn_mod
        torch_mod.float16 = "float16"
        torch_mod.long = "long"
        torch_mod.manual_seed = lambda s: None
        torch_mod.autocast = lambda *a, **k: __import__("contextlib").nullcontext()
        torch_mod.cuda = types.SimpleNamespace(max_memory_allocated=lambda: 0)

        def t_save(obj, path):
            with open(path, "wb") as f:
                pickle.dump(obj, f)

        def t_load(path, map_location=None):
            with open(path, "rb") as f:
                return pickle.load(f)

        torch_mod.save = t_save
        torch_mod.load = t_load

        class Opt:
            def __init__(self, params, **kw):
                self.param_groups = [{"params": list(params), "lr": kw.get("lr", 1e-4)}]

            def state_dict(self):
                return {"opt": True}

            def load_state_dict(self, st):
                pass

            def zero_grad(self, **kw):
                pass

        class Scaler:
            def __init__(self, *a, **k):
                pass

            def state_dict(self):
                return {"scaler": True}

            def load_state_dict(self, st):
                pass

        torch_mod.optim = types.SimpleNamespace(AdamW=Opt)
        torch_mod.amp = types.SimpleNamespace(GradScaler=Scaler)
        torch_mod.__path__ = []
        nn_mod.__path__ = []

        monkeypatch.setitem(sys.modules, "torch", torch_mod)
        monkeypatch.setitem(sys.modules, "torch.nn", nn_mod)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", fn_mod)

        spec = importlib.util.spec_from_file_location("trainlib_iso_test", PKG / "trainlib.py")
        T = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(T)

        class Model:
            def train(self):
                return self

            def load_state_dict(self, sd, strict=False):
                pass

            def named_parameters(self):
                return []

        out_dir = tmp_path / "train"
        out_dir.mkdir()
        ck = out_dir / "checkpoint.pt"
        hist50 = [{"step": i + 1, "loss": 1.0} for i in range(50)]
        # Simulate periodic checkpoint at step 50 before final history.json write path is reached.
        T._save_checkpoint(ck, Model(), Opt([object()]), Scaler(), 50, None,
                           history=hist50, seconds=125.0, session_seconds=125.0)
        sidecar = out_dir / "history.json"
        assert sidecar.is_file(), "checkpoint helper must also write synced history.json"
        assert json.loads(sidecar.read_text())["seconds"] == 125.0

        # Simulate hard interruption where sidecar was not persisted; resume from checkpoint alone.
        sidecar.unlink()
        res = T.train_loop(Model(), types.SimpleNamespace(eos_token_id=1), [object()], [], [], out_dir,
                           seed=47, steps=50, save_adapter=False)
        assert res["seconds"] == pytest.approx(125.0), res["seconds"]
        assert len(res["history"]) == 50 and res["history"][-1]["step"] == 50

        import inspect
        src = inspect.getsource(T.train_loop)
        assert "history=history" in src and "seconds=" in src

    # Item 10
    def test_10_c08_rollback_uses_verified_reference_descriptor(self, tmp_path, monkeypatch):
        paths = make_paths(tmp_path)
        monkeypatch.setattr(H49.M, "BASE18", paths["base_dir"])
        monkeypatch.setattr(H49.M, "Q07_DIR", paths["q07_dir"])
        lock = make_lock(paths)
        ref_desc = H49._q07_reference_descriptor(lock, H49._verify_q07_reference_identity(lock, [{"contract_identity_sha256": C.sha256_obj(lock["identities"])}]))
        # Provide a valid reference descriptor directly from builder inputs.
        ref_desc = {
            "model": "Q07_reference", "status": "LOCKED", "vocab": "original_120818",
            "base_dir": str(paths["base_dir"]), "adapter_dir": str(Path(paths["q07_dir"]) / "pilot" / "out" / "adapter"),
            "tok_dir": str(paths["base_dir"]), "adapter_sha256": paths["q07_adapter_sha256"],
            "adapter_config_sha256": lock["identities"]["q07_config"],
            "base_model_sha256": paths["base_model_sha256"],
            "tokenizer_sha256": lock["identities"]["base_tokenizer"],
            "base_tokenizer_sha256": lock["identities"]["base_tokenizer"],
            "vocab_descriptor": {"n_new": 0, "vocab_size": M.ORIG_VOCAB},
        }
        handoff_path = _write(tmp_path / "handoff.json", json.dumps({"status": "DONE", "r47_result_sha": "r47sha"}).encode())
        dag_path = _write(tmp_path / "dag.json", json.dumps({"tasks": []}).encode())
        r48final = {"hypotheses": {"H_rank_beats_simple": {"result": False}, "H_language_mask": {"result": False}}}

        def make_c08_ctx(sub, fp_desc):
            docs = {
                ("R48C02", "lock.json"): lock, ("R48C01", "handoff.json"): str(handoff_path),
                ("R49C06", "fp-gate.json"): {"locked_candidate": fp_desc, "qualified_float_candidate": True,
                                            "reference_q07": fp_desc},
                ("R49C03", "vocab-gate.json"): {"comparisons": {}, "selected_expansion": None, "fallback": {"vocab_arm": "orig1024"}},
                ("R49C05", "joint-lock.json"): {"any_passed": True, "reason": "ok"},
                ("R48C14", "R48-final.json"): r48final,
                ("R49G03", "td.json"): {"arms": {}}, ("R49G04", "tied.json"): {"arms": {}},
                ("R49G05", "layers.json"): {"arms": {}}, ("R49G01", "selection.json"): {"arms": {}},
            }
            c = FakeCtx(tmp_path / sub, docs, {"R49G11": "SKIPPED", "R49C07": "SKIPPED", "R49G12": "SKIPPED"})
            c.dag_path = dag_path
            c.root = Path(tmp_path / sub)
            (c.root / "receipts").mkdir(parents=True, exist_ok=True)
            return c

        # Use Q07 descriptor for reference_q07 in C06-shaped fp (reference_q07 distinct from candidate).
        def ctx_with_ref(sub, ref):
            c = make_c08_ctx(sub, ref)
            c.documents[("R49C06", "fp-gate.json")]["reference_q07"] = ref
            c.documents[("R49C06", "fp-gate.json")]["locked_candidate"] = {**ref, "model": "joint_combo"}
            return c

        c1 = ctx_with_ref("c08_ok", ref_desc)
        assert H49.task_R49C08(c1)["status"] == "DONE"
        rb = c1.written["R49-final.json"]["rollback"]
        assert rb["verified"] is True and rb["adapter_sha256"] == paths["q07_adapter_sha256"]
        assert rb["tokenizer_sha256"] == lock["identities"]["base_tokenizer"]

        # Tamper Q07 adapter on disk -> rollback explicitly not verified.
        ad_file = Path(ref_desc["adapter_dir"]) / "adapter_model.safetensors"
        orig = ad_file.read_bytes()
        ad_file.write_bytes(orig + b"X")
        try:
            c2 = ctx_with_ref("c08_tamper", ref_desc)
            H49.task_R49C08(c2)
            rb2 = c2.written["R49-final.json"]["rollback"]
            assert rb2["verified"] is False
        finally:
            ad_file.write_bytes(orig)

    # Item 11 (coordinator follow-up): quant_runtime_supported from deployment.discover_quant_tools
    def test_11_c06_quant_runtime_uses_discover_quant_tools_ready(self, tmp_path, monkeypatch):
        import deployment as D
        assert "discover_quant_tools" in inspect.getsource(H49.task_R49C06)

        ctx, paths, _ = _c06_fixture(tmp_path / "qpos", monkeypatch, candidate_gain=0.05)
        qbin = _write(tmp_path / "qbin" / "llama-quantize", b"bin")
        conv = _write(tmp_path / "qbin" / "convert_hf_to_gguf.py", b"py")
        monkeypatch.setattr(D, "discover_quant_tools", lambda **kw: {
            "schema": "hy-mt3-quant-tools-v1", "ready": True, "missing": [],
            "convert_script": str(conv), "quantize_bin": str(qbin), "cli_bin": str(qbin),
        })
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["quant_runtime_supported"] is True and fp["quant_runtime_missing"] == []

        # Even when convert/quantize files exist, missing reload backend (ready=False) must not open quant gate.
        ctx, paths, _ = _c06_fixture(tmp_path / "qneg", monkeypatch, candidate_gain=0.05)
        monkeypatch.setattr(D, "discover_quant_tools", lambda **kw: {
            "schema": "hy-mt3-quant-tools-v1", "ready": False, "missing": ["reload_backend"],
            "convert_script": str(conv), "quantize_bin": str(qbin), "cli_bin": None, "server_bin": None,
        })
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["quant_runtime_supported"] is False
        assert fp["quant_runtime_missing"] == ["reload_backend"]
        assert fp["qualified_float_candidate"] is True  # float gate unaffected; quant gate stays closed


def test_c06_refuses_non_formal_g09_even_with_good_scores(tmp_path, monkeypatch):
    ctx, _, _ = _c06_fixture(tmp_path / "nonformal", monkeypatch, candidate_gain=0.08)
    j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
    j["formal_full_schedule_verified"] = False
    ctx.documents[("R49G09", "joint.json")] = j
    H49.task_R49C06(ctx)
    fp = ctx.written["fp-gate.json"]
    assert fp["qualified_float_candidate"] is False and fp["locked_candidate"]["model"] == "Q07_reference"
    assert fp["qualification_status"] == "UNVERIFIED"
    assert fp["candidate_evaluation"]["efficiency_path"]["status"] == "UNVERIFIED"
    assert fp["candidate_evaluation"]["efficiency_path"]["passes"] is False
    assert fp["candidate_evaluation"]["quality_path"]["status"] == "UNVERIFIED"



class TestResidualReviewRound3:
    def test_1_timing_requires_frozen_protocol_exact_3_repeats_and_lock_base(self, tmp_path):
        paths = make_paths(tmp_path)
        lock = make_lock(paths)
        dev = make_dev_rows(20)
        helper = TestC06QualificationAndBindings()
        base = helper._eval(tmp_path, lock, dev, z_diff=0.0)
        assert base["efficiency_path"]["passes"] is True

        shared_bad = [
            {"protocol_id": "shared-custom-protocol", "protocol": "shared-custom-protocol"},
            {"protocol_id": H49.TIMING_PROTOCOL_ID, "protocol": "wrong protocol string"},
            {"repeats": 1},
            {"repeats": 2},
            {"base_model_sha256": "c" * 64},
        ]
        for patch in shared_bad:
            # Shared by BOTH candidate and reference timing: cross-agreement alone must not pass.
            res = helper._eval(tmp_path, lock, dev, z_diff=-0.02, candidate_timing=patch, reference_timing=patch)
            assert res["efficiency_path"]["status"] == "UNVERIFIED", (patch, res["efficiency_path"])
            assert res["efficiency_path"]["passes"] is False
            assert res["qualified"] is False and res["status"] == "UNVERIFIED", (patch, res["status"])

        # One-sided non-lock base SHA also fails.
        res2 = helper._eval(tmp_path, lock, dev, z_diff=-0.02, candidate_timing={"base_model_sha256": "d" * 64})
        assert res2["efficiency_path"]["status"] == "UNVERIFIED" and res2["qualified"] is False

    def test_1_c06_shared_non_lock_base_and_repeats_fail_efficiency(self, tmp_path, monkeypatch):
        ctx, paths, _ = _c06_fixture(tmp_path / "r1", monkeypatch, candidate_gain=0.0)
        j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        for t in (j["runs"]["joint_combo|seed47"]["timing"], j["reference_q07_timing"]):
            t["repeats"] = 1
            t["base_model_sha256"] = "c" * 64
        ctx.documents[("R49G09", "joint.json")] = j
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["candidate_evaluation"]["efficiency_path"]["status"] == "UNVERIFIED"
        assert fp["qualified_float_candidate"] is False

    def test_2_c06_recomputes_all_tokenizer_files_exact_map(self, tmp_path, monkeypatch):
        # Deletion of tokenizer_config.json after recording -> fails.
        ctx, paths, _ = _c06_fixture(tmp_path / "del_cfg", monkeypatch, candidate_gain=0.06)
        Path(paths["q04_tok_dir"], "tokenizer_config.json").unlink()
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is False and fp["locked_candidate"]["model"] == "Q07_reference"

        # Tamper tokenizer_config.json bytes -> fails.
        ctx, paths, _ = _c06_fixture(tmp_path / "tamp_cfg", monkeypatch, candidate_gain=0.06)
        tcfg = Path(paths["q04_tok_dir"], "tokenizer_config.json")
        tcfg.write_bytes(tcfg.read_bytes() + b"X")
        H49.task_R49C06(ctx)
        assert ctx.written["fp-gate.json"]["qualified_float_candidate"] is False

        # Extra tokenizer/config file added on disk not in recorded map -> fails.
        ctx, paths, _ = _c06_fixture(tmp_path / "extra_file", monkeypatch, candidate_gain=0.06)
        _write(Path(paths["q04_tok_dir"]) / "special_tokens_map.json", b'{"extra":true}')
        H49.task_R49C06(ctx)
        assert ctx.written["fp-gate.json"]["qualified_float_candidate"] is False

        # Chat template included in recorded map: deletion fails.
        ctx, paths, _ = _c06_fixture(tmp_path / "del_chat", monkeypatch, candidate_gain=0.06, pre_chat=True)
        Path(paths["q04_tok_dir"], "chat_template.jinja").unlink()
        H49.task_R49C06(ctx)
        assert ctx.written["fp-gate.json"]["qualified_float_candidate"] is False

        # Chat template extra added after run -> fails.
        ctx, paths, _ = _c06_fixture(tmp_path / "extra_chat", monkeypatch, candidate_gain=0.06, pre_chat=False)
        _write(Path(paths["q04_tok_dir"]) / "chat_template.jinja", b"new-template")
        H49.task_R49C06(ctx)
        assert ctx.written["fp-gate.json"]["qualified_float_candidate"] is False

    def test_3_formal_joint_requires_proof_checks_steps_and_mandatory_checkpoint_step(self, tmp_path, monkeypatch):
        def expect_unqualified(name, mut):
            ctx, _, _ = _c06_fixture(tmp_path / name, monkeypatch, candidate_gain=0.07)
            j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
            mut(j)
            ctx.documents[("R49G09", "joint.json")] = j
            H49.task_R49C06(ctx)
            fp = ctx.written["fp-gate.json"]
            assert fp["qualified_float_candidate"] is False and fp["locked_candidate"]["model"] == "Q07_reference", name

        # Boolean alone without checks is insufficient.
        expect_unqualified("no_proof", lambda j: j.pop("formal_schedule_proof"))
        expect_unqualified("empty_checks", lambda j: j.update(formal_schedule_proof={"ok": True, "checks": {}}))
        expect_unqualified("one_false_check", lambda j: j["formal_schedule_proof"]["checks"].update(
            all_runs_full_steps_checkpoints_and_weights_verified=False))
        expect_unqualified("proof_ok_false", lambda j: j.update(formal_schedule_proof={"ok": False, "checks": j["formal_schedule_proof"]["checks"]}))

        # full_steps must equal provenance steps and formal_q07_steps.
        expect_unqualified("steps_mismatch", lambda j: j.update(full_steps=123))
        expect_unqualified("formal_steps_mismatch", lambda j: j.update(formal_q07_steps=123))
        expect_unqualified("prov_steps_missing", lambda j: j["q07_recipe_provenance"].pop("steps"))

        # checkpoint_step mandatory and must match full_steps on candidate and all formal runs.
        expect_unqualified("cand_cp_step_missing", lambda j: j["runs"]["joint_combo|seed47"].pop("checkpoint_step"))
        expect_unqualified("cand_cp_step_none", lambda j: j["runs"]["joint_combo|seed47"].update(checkpoint_step=None))
        expect_unqualified("cand_cp_step_wrong", lambda j: j["runs"]["joint_combo|seed47"].update(checkpoint_step=j["full_steps"] - 1))
        expect_unqualified("ctrl_cp_step_missing", lambda j: j["runs"]["joint_original_vocab|seed83"].pop("checkpoint_step"))
        # Also per_seed view must not rescue a missing checkpoint_step silently.
        expect_unqualified("ti_checkpoint_step_mismatch", lambda j: j["runs"]["joint_combo|seed47"].update(checkpoint_step=j["full_steps"] + 1))

    def test_4_oom_retry_microbatch_ladder_and_effective_accumulation(self, tmp_path):
        paths = make_paths(tmp_path)
        dev = make_dev_rows(12)
        lock = make_lock(paths, dev_rows=dev)
        ctrl = {s: make_run(tmp_path / f"ctrl{s}", "ctrl", s, dev, lock) for s in SEEDS}
        good = {s: make_run(tmp_path / f"cand{s}", "cand", s, dev, lock, z_diff=0.05) for s in SEEDS}

        # Valid OOM retry on seed 131: attempt 2 microbatch 4 with documented equivalent accumulation.
        cand_retry = {s: dict(r) for s, r in good.items()}
        cand_retry[131] = make_run(tmp_path / "retry131", "cand", 131, dev, lock, z_diff=0.05, attempt=2, microbatch=4)
        r_ok = H49.evaluate_candidate_shortlist(cand_retry, ctrl, dev, lock, candidate_id="c")
        assert r_ok["status"] == "CONFIRMED", (r_ok["status"], r_ok.get("invalid_seeds"), r_ok.get("config_mismatches"))

        # Valid ladder step attempt 3 microbatch 2 with equivalent accumulation also allowed.
        cand_r3 = {s: dict(r) for s, r in good.items()}
        cand_r3[83] = make_run(tmp_path / "retry83", "cand", 83, dev, lock, z_diff=0.05, attempt=3, microbatch=2)
        r3 = H49.evaluate_candidate_shortlist(cand_r3, ctrl, dev, lock, candidate_id="c")
        assert r3["status"] == "CONFIRMED", (r3["status"], r3.get("invalid_seeds"))

        # Invalid combinations -> NOT_CONFIRMED (unverified evidence, not scientific NEGATIVE).
        cases = [
            dict(attempt=1, microbatch=4),                    # reduced microbatch on first attempt
            dict(attempt=4, microbatch=4),                    # beyond scheduler retry cap (max attempt 3)
            dict(attempt=2, microbatch=3),                    # not on halving ladder
            dict(attempt=2, microbatch=6),                    # not halving ladder
            dict(attempt=2, microbatch=4, effective_batch=8), # effective batch mismatch vs lock 16
            dict(attempt=2, microbatch=4, accumulation_equivalent=False),
        ]
        for kw in cases:
            cand = {s: dict(r) for s, r in good.items()}
            ctor_kw = {k: v for k, v in kw.items() if k in ("attempt", "microbatch")}
            cand[131] = make_run(tmp_path / f"bad_{len(kw)}_{kw['microbatch']}_{kw['attempt']}", "cand", 131, dev, lock,
                                 z_diff=0.05, **ctor_kw)
            for extra_k, extra_v in kw.items():
                cand[131][extra_k] = extra_v
            r = H49.evaluate_candidate_shortlist(cand, ctrl, dev, lock, candidate_id="c")
            assert r["status"] == "NOT_CONFIRMED" and r["negative"] is False, (kw, r["status"], r.get("invalid_seeds"))

        # Missing effective_batch or wrong accumulation_rule on reduced microbatch -> NOT_CONFIRMED.
        for field in ("effective_batch", "accumulation_rule"):
            cand = {s: dict(r) for s, r in good.items()}
            rr = make_run(tmp_path / f"missing_{field}", "cand", 131, dev, lock, z_diff=0.05, attempt=2, microbatch=4)
            rr.pop(field)
            cand[131] = rr
            r = H49.evaluate_candidate_shortlist(cand, ctrl, dev, lock, candidate_id="c")
            assert r["status"] == "NOT_CONFIRMED", field

        # trainlib documents partition-invariant accumulation and fixes combined-part TD scaling.
        tl_src = (PKG / "trainlib.py").read_text(encoding="utf-8")
        assert "ACCUMULATION_RULE" in tl_src and "scale_td = (len(part) / max(1, len(group)))" in tl_src
        assert '"accumulation_rule"' in tl_src and '"effective_batch"' in tl_src



class TestFormalProofFreshRecipe:
    def test_arbitrary_truthy_checks_map_rejected(self, tmp_path, monkeypatch):
        ctx, _, _ = _c06_fixture(tmp_path / "arb", monkeypatch, candidate_gain=0.08)
        lock = ctx.documents[("R48C02", "lock.json")]
        j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        j["formal_schedule_proof"] = {"ok": True, "checks": {"arbitrary_a": True, "arbitrary_b": True}}
        assert H49.formal_joint_proof_status(j, j["runs"], lock=lock)["ok"] is False
        ctx.documents[("R49G09", "joint.json")] = j
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is False and fp["locked_candidate"]["model"] == "Q07_reference"

        # Non-boolean truthy values (1) on exact keys must also fail strict True check.
        j2 = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        # Re-fetch clean fixture for exact keys with value 1
        ctx3, _, _ = _c06_fixture(tmp_path / "one_val", monkeypatch, candidate_gain=0.08)
        j2 = copy.deepcopy(ctx3.documents[("R49G09", "joint.json")])
        lock3 = ctx3.documents[("R48C02", "lock.json")]
        first_key = next(iter(H49.REQUIRED_G09_FORMAL_CHECKS))
        j2["formal_schedule_proof"]["checks"][first_key] = 1
        assert H49.formal_joint_proof_status(j2, j2["runs"], lock=lock3)["ok"] is False

    def test_internally_consistent_edited_joint_provenance_fails_fresh_recompute(self, tmp_path, monkeypatch):
        # Variant A: steps internally consistent across joint/provenance/q07_recipe but not fresh Q07 plan.
        ctx, _, _ = _c06_fixture(tmp_path / "edit_steps", monkeypatch, candidate_gain=0.08)
        lock = ctx.documents[("R48C02", "lock.json")]
        j = copy.deepcopy(ctx.documents[("R49G09", "joint.json")])
        fresh_steps = H49._q07_recipe_info(lock)["steps"]
        fake_steps = int(fresh_steps) - 10
        j["full_steps"] = fake_steps
        j["formal_q07_steps"] = fake_steps
        j["q07_recipe_provenance"]["steps"] = fake_steps
        j["q07_recipe"]["steps"] = fake_steps
        # Also update checkpoint_step to match fake steps so internal checkpoint_step checks pass
        for r in j["runs"].values():
            if isinstance(r, dict) and "checkpoint_step" in r:
                r["checkpoint_step"] = fake_steps
        st = H49.formal_joint_proof_status(j, j["runs"], lock=lock)
        assert st["ok"] is False and any("fresh" in r or "recipe" in r or "steps" in r for r in st["reasons"]), st
        ctx.documents[("R49G09", "joint.json")] = j
        H49.task_R49C06(ctx)
        fp = ctx.written["fp-gate.json"]
        assert fp["qualified_float_candidate"] is False and fp["locked_candidate"]["model"] == "Q07_reference"

        # Variant B: plan/config/adapter hashes and rank proof edited consistently inside joint.json only.
        ctx2, _, _ = _c06_fixture(tmp_path / "edit_hashes_rank", monkeypatch, candidate_gain=0.08)
        lock2 = ctx2.documents[("R48C02", "lock.json")]
        j2 = copy.deepcopy(ctx2.documents[("R49G09", "joint.json")])
        fake_ish = {"0": 1}  # wrong rank map
        prov = j2["q07_recipe_provenance"]
        prov["plan_sha256"] = "1" * 64
        prov["adapter_config_sha256"] = "2" * 64
        prov["q07_adapter_sha256"] = "3" * 64
        prov["units_by_layer"] = fake_ish
        prov["total_units"] = 1
        prov["rank_source"] = "forged"
        j2["q07_recipe"]["units_by_layer"] = fake_ish
        assert H49.formal_joint_proof_status(j2, j2["runs"], lock=lock2)["ok"] is False
        ctx2.documents[("R49G09", "joint.json")] = j2
        H49.task_R49C06(ctx2)
        fp2 = ctx2.written["fp-gate.json"]
        assert fp2["qualified_float_candidate"] is False and fp2["locked_candidate"]["model"] == "Q07_reference"
