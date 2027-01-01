import copy
import hashlib
import json
import shutil
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))

import common as C  # noqa: E402
import deployment as D  # noqa: E402


class FakeCtx:
    def __init__(self, root, documents=None):
        self.root = Path(root)
        self.attempt_dir = self.root / "attempt"
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        self.attempt = 1
        self.task = "TEST"
        self.queue = "CPU"
        self.documents = dict(documents or {})
        self.written = {}
        self.files = {}
        self.logs = []

    def done_json(self, task, name):
        key = (task, name)
        if key not in self.documents:
            raise FileNotFoundError(f"missing {task}/{name}")
        value = self.documents[key]
        if isinstance(value, (str, Path)):
            return json.loads(Path(value).read_text(encoding="utf-8"))
        return value

    def done_artifact(self, task, name):
        return Path(self.documents[(task, name)])

    def prior_status(self, task):
        return None

    def path(self, name):
        return self.attempt_dir / name

    def write_json(self, name, obj):
        self.written[name] = obj
        p = self.attempt_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        self.files[name] = C.sha256_file(p)

    def write_text(self, name, text):
        p = self.attempt_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        self.files[name] = C.sha256_file(p)

    def register_file(self, name, path=None):
        p = Path(path) if path else self.path(name)
        sha = C.sha256_file(p)
        try:
            rel = str(p.relative_to(self.attempt_dir))
        except Exception:
            rel = name
        self.files[rel] = sha
        return sha

    def log(self, *args):
        self.logs.append(" ".join(str(x) for x in args))


def write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    elif isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return C.sha256_file(path)


# =========================================================================== shared fixtures
def dictionary_entries():
    return [
        {"id": "p1", "term": "နာရီ", "term_my": "နာရီ", "term_zh": "表", "sense_id": "watch",
         "family": "fam_poly", "kind": "polysemy", "direction": "my-zh",
         "example_source": "နာရီတစ်လုံးဝယ်တယ်", "example_reference": "我买一块表"},
        {"id": "p1dup", "term": "နာရီ", "term_my": "နာရီ", "term_zh": "表", "sense_id": "watch",
         "family": "fam_poly", "kind": "polysemy", "direction": "my-zh",
         "example_source": "နာရီတစ်လုံးဝယ်တယ်", "example_reference": "我买一块表"},
        {"id": "p2", "term": "နာရီ", "term_my": "နာရီ", "term_zh": "小时", "sense_id": "hour",
         "family": "fam_poly", "kind": "polysemy", "direction": "my-zh",
         "example_source": "နာရီနှစ်နာရီစောင့်တယ်", "example_reference": "等两个小时"},
        {"id": "b1", "term_zh": "公交车", "term_my": "ဘတ်စ်ကား", "sense_id": "bus",
         "family": "fam_loan", "kind": "loanword", "direction": "zh-my",
         "example_source": "我坐公交车去学校", "example_reference": "ကျွန်တော် ဘတ်စ်ကားစီးပြီး ကျောင်းသွားတယ်"},
        {"id": "h1", "term": "နှစ်", "term_my": "နှစ်", "term_zh": "二", "sense_id": "two",
         "family": "fam_homo", "kind": "homograph", "direction": "my-zh",
         "example_source": "နှစ်ယောက်ရှိတယ်", "example_reference": "有两个人"},
        {"id": "h2", "term": "နှစ်", "term_my": "နှစ်", "term_zh": "年", "sense_id": "year",
         "family": "fam_homo", "kind": "homograph", "direction": "my-zh",
         "example_source": "နှစ်အတွင်းပြီးတယ်", "example_reference": "一年内完成"},
        {"id": "g1", "term_zh": "水", "term_my": "ရေ", "sense_id": "water",
         "family": "fam_gen1", "kind": "general", "direction": "zh-my",
         "example_source": "水很凉", "example_reference": "ရေအေးတယ်"},
        {"id": "g2", "term_zh": "茶", "term_my": "လဖက်", "sense_id": "tea",
         "family": "fam_gen2", "kind": "general", "direction": "zh-my",
         "example_source": "我喝茶", "example_reference": "ကျွန်တော် လဖက်သောက်တယ်"},
        {"id": "r1", "term": "မီတာ", "term_my": "မီတာ", "term_zh": "米", "sense_id": "meter",
         "family": "fam_retain", "kind": "no_trigger", "direction": "my-zh",
         "example_source": "ရေမီတာပျက်သွားတယ်", "example_reference": "水表坏了"},
    ]


def make_dictionary_source(root: Path, *, source_name="MM-Dict", license_field=("CC-BY-4.0", True),
                           break_sha=False, entries=None, manifest_via="path"):
    root = Path(root)
    rows = entries if entries is not None else dictionary_entries()
    source = root / "mm-dict.jsonl"
    source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    license_file = root / "LICENSE.txt"
    license_file.write_text("CC-BY-4.0 sample license text\n", encoding="utf-8")
    manifest = {
        "schema": "hy-mt3-dict-admission-v1", "status": "ADMITTED",
        "source_name": source_name, "source_id": "mm-dict-local-v1",
        "source_path": "mm-dict.jsonl", "sha256": ("0" * 64) if break_sha else C.sha256_file(source),
        "provenance": {"origin": "local admission test", "curator": "unit-test"},
        "admitted_by": "unit-test-admission", "admitted_at": "2027-01-01T00:00:00Z",
        "local_admission_basis": "explicit local admission manifest for tests",
    }
    lic_id, with_license = license_field
    if with_license and lic_id:
        manifest["license"] = {"spdx": lic_id, "license_file": "LICENSE.txt",
                               "license_sha256": C.sha256_file(license_file)}
    manifest_path = root / "dict-admission.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return {
        "source_path": source, "license_path": license_file, "manifest": manifest,
        "manifest_path": manifest_path, "manifest_sha256": C.sha256_file(manifest_path),
    }


def errors_doc(dict_admitted=False, admission_receipt=None):
    return {
        "schema": "hy-mt3-r48-errors-v1", "task": "R48C11", "status": "DONE",
        "dict_admitted": dict_admitted,
        "dictionary_evidence": {
            "candidate_files": [], "admission_receipt": admission_receipt,
            "rule": "requires an explicitly admitted MM-Dict source with provenance",
            "semantic_error_count_dev900_base": 12,
        },
    }


def _g16_by_cat(nec=0.98, suf=0.98):
    return {
        "currency": {"n": 8, "nec": nec, "suf": suf},
        "time": {"n": 8, "nec": nec, "suf": suf},
        "negation": {"n": 8, "nec": nec, "suf": suf},
        "action": {"n": 4, "nec": nec, "suf": suf},
    }


def make_r47_site_evidence(path_or_dict=None, *, readout_only=False, decision="SITE_FOUND"):
    doc = {
        "task": "A84", "decision": decision,
        "G16": [
            {"layer": 31, "pos_type": "prediction", "n": 28, "mean_nec": 1.0, "mean_suf": 1.0,
             "mean_nec_rand": 0.0, "mean_suf_rand": 0.028, "by_cat": _g16_by_cat(1.0, 1.0),
             "same_direction_cats": 4, "passes": True, "readout_only": True},
            {"layer": 23, "pos_type": "prediction", "n": 28, "mean_nec": 0.985, "mean_suf": 0.979,
             "mean_nec_rand": 0.006, "mean_suf_rand": 0.039, "by_cat": _g16_by_cat(0.98, 0.98),
             "same_direction_cats": 4, "passes": True, "readout_only": readout_only},
        ],
        "unload": {"versions_unchanged": True, "no_hook_check": {"clean_identical": True}},
    }
    if isinstance(path_or_dict, (str, Path)):
        p = Path(path_or_dict)
        p.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        return p
    return doc


def install_r47_handoff(ctx, tmp, *, sites_doc=None, handoff_status="DONE",
                        tamper_archive_sha=False, zip_sites_sha_mismatch=False,
                        archive_stage="a81_84", handoff_records_archive=True,
                        zip_readback_ok=True):
    """Create a minimal R48C01 handoff + archived a81_84 sites.json for R49G08 tests."""
    root = Path(tmp) / "r47-nnp"
    stage_dir = root / archive_stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    site_doc = sites_doc if sites_doc is not None else make_r47_site_evidence()
    site_bytes = json.dumps(site_doc, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(site_bytes).hexdigest()
    sums = f"{'0' * 64 if zip_sites_sha_mismatch else digest}  sites.json\n"
    zip_path = stage_dir / f"R47-HyMT3-{archive_stage}.zip"
    prefix = f"R47-HyMT3-{archive_stage}"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"{prefix}/sites.json", site_bytes)
        zf.writestr(f"{prefix}/SHA256SUMS", sums)
    zip_sha = C.sha256_file(zip_path)
    archive = {"stage": archive_stage, "path": str(zip_path),
               "sha256": ("0" * 64) if tamper_archive_sha else zip_sha,
               "zip_readback_ok": bool(zip_readback_ok)}
    handoff = {
        "schema": "hy-mt3-r48-handoff-v2", "task": "R48C01", "status": handoff_status,
        "r47_result_sha": "a" * 40, "r47_result_ref": "refs/heads/docs/hy-mt3-r47-results",
        "archives": [archive] if handoff_records_archive else [],
        "nodes_expected": 24, "nodes_reconciled": 24 if handoff_status == "DONE" else 0,
        "problems": [] if handoff_status == "DONE" else ["injected_handoff_problem"],
    }
    ctx.documents[("R48C01", "handoff.json")] = handoff
    return handoff, zip_path


# =========================================================================== fake dictionary engine
class FakeDictionaryEngine:
    def __init__(self, *, available=True, fail_unload=None, drop_item=None,
                 extra_arm=None, duplicate_arm=None):
        self.available_flag = available
        self.fail_unload = fail_unload
        self.drop_item = drop_item
        self.extra_arm = extra_arm
        self.duplicate_arm = duplicate_arm
        self.state = {"local": False, "sft": False}
        self.version = 0
        self.learned_terms = set()
        self.last_arm_meta = {}
        self.calls = []

    def available(self):
        return {"ok": self.available_flag, "missing": [] if self.available_flag else ["injected_unavailable"]}

    def _base(self, it):
        if it.get("expected_no_trigger"):
            return it.get("reference") or ""
        return "基线：" + it.get("source", "")

    def _translate(self, arm, it, hint_lines):
        if arm == "no_intervention":
            return self._base(it)
        if arm == "retrieval":
            if hint_lines:
                if it.get("expected_no_trigger"):
                    return self._base(it) + " " + (it.get("target_term") or "术语")
                return it.get("reference") or self._base(it)
            return self._base(it)
        if arm == "sft":
            if (it.get("term"), it.get("direction")) in self.learned_terms and not it.get("expected_no_trigger"):
                return it.get("reference") or self._base(it)
            return self._base(it)
        if arm == "local_intervention":
            if it.get("expected_no_trigger"):
                return self._base(it)
            return it.get("reference") or self._base(it)
        return self._base(it)

    def base_state_digest(self, probe_items):
        loaded = bool(self.state.get("local") or self.state.get("sft"))
        outputs = []
        for it in probe_items:
            if loaded:
                outputs.append([it["id"], "MODIFIED-STATE"])
            else:
                outputs.append([it["id"], self._base(it)])
        return {"digest": C.sha256_obj({"outputs": outputs, "state": dict(self.state),
                                        "version": self.version}),
                "outputs": outputs, "versions_unchanged": True, "tied_embeddings": True}

    def generate(self, arm, items, hint_map=None, adapter_dir=None, site=None, plan=None):
        self.calls.append(arm)
        hint_map = hint_map or {}
        self.last_arm_meta = {}
        if arm == "local_intervention":
            self.state["local"] = True
            self.last_arm_meta = {"site": site, "steering": {"pairs": len((plan or {}).get("fit_items") or [])}}
        if arm == "sft":
            self.state["sft"] = True
        out = []
        for it in items:
            out.append({"id": it["id"], "translation": self._translate(arm, it, hint_map.get(it["id"])),
                        "generated": 8, "capped": False, "ended": True, "seconds": 0.001})
        if self.drop_item and self.drop_item[0] == arm:
            out = [r for r in out if r["id"] != self.drop_item[1]]
        if self.duplicate_arm == arm and out:
            out.append(dict(out[0]))
        if self.extra_arm == arm:
            out.append({"id": "EXTRA-ID", "translation": "extra", "generated": 1,
                        "capped": False, "ended": True, "seconds": 0.001})
        return out

    def sft(self, fit_items, out_dir, plan=None):
        self.calls.append("sft_train")
        out_dir = Path(out_dir)
        adapter = out_dir / "adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        write(adapter / "adapter_model.safetensors", b"fake-adapter")
        self.learned_terms = {(it.get("term"), it.get("direction")) for it in fit_items}
        return {"adapter_dir": str(adapter), "steps": 3, "seconds": 0.01,
                "trainable_lora_params": 1234, "spec": {"name": "uniform", "total_units": 64},
                "fit_rows": len(fit_items)}

    def unload(self, arm):
        self.calls.append("unload:" + arm)
        if self.fail_unload == arm:
            return {"arm": arm, "hooks_removed": False, "adapter_unloaded": False,
                    "model_modified": True, "param_versions_unchanged": False}
        if arm == "local_intervention":
            self.state["local"] = False
        if arm == "sft":
            self.state["sft"] = False
        return {"arm": arm, "hooks_removed": True, "adapter_unloaded": True,
                "model_modified": False, "param_versions_unchanged": True}


# =========================================================================== fake Q4 pipeline
class FakeQuantPipeline:
    def __init__(self, root, *, check_overrides=None, reload_ok=True, q4_mutation=None):
        self.root = Path(root)
        self.check_overrides = check_overrides or {}
        self.reload_ok = reload_ok
        self.q4_mutation = q4_mutation
        self.calls = []
        self.tools = {"injected": True, "ready": True}

    def available(self):
        return {"ok": True, "missing": []}

    def export_model(self, role, spec, out_dir):
        self.calls.append(("export", role))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        payloads = {
            "model.safetensors": b"FULL-MODEL-" + role.encode(),
            "config.json": json.dumps({"vocab_size": 120818 + 4, "tie_word_embeddings": True,
                                       "role": role}).encode(),
            "tokenizer.json": b"TOKENIZER-" + role.encode(),
            "tokenizer_config.json": b"TOKENIZER-CONFIG-" + role.encode(),
            "chat_template.jinja": b"TEMPLATE",
        }
        for name, data in payloads.items():
            files[name] = write(out_dir / name, data)
        checks = {
            "new_token_check": {"ok": True, "n_new": 4, "new_row_max_abs_diff": 0.0,
                                "tokenizer_len": 120822, "old_id_sample_mismatches": 0},
            "template_check": {"ok": True, "rendered_equal": True, "roundtrip_ok": True},
            "tied_weight_check": {"ok": True, "config_tie_word_embeddings": True},
        }
        for key, val in self.check_overrides.items():
            checks[key] = {"ok": bool(val)}
        return {"role": role, "ok": all(v.get("ok") for v in checks.values()),
                "model_dir": str(out_dir), "files": files, "checks": checks}

    def convert_and_quantize(self, role, exported_dir, out_dir, tools):
        self.calls.append(("quantize", role))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        f16 = out_dir / f"{role}_f16.gguf"
        q4 = out_dir / f"{role}_Q4_K_M.gguf"
        write(f16, b"GGUF" + struct.pack("<I", 3) + b"F16" + b"\x00" * 32)
        write(q4, b"GGUF" + struct.pack("<I", 3) + b"Q4_K_M" + b"\x00" * 16)
        return {"ok": True, "role": role, "quant_type": "Q4_K_M",
                "f16_gguf": str(f16), "q4_gguf": str(q4),
                "f16": D.verify_gguf_file(f16), "q4": D.verify_gguf_file(q4),
                "commands": [{"command": ["fake-convert"]}, {"command": ["fake-quantize"]}]}

    def reload_gguf(self, role, gguf_path, tools):
        self.calls.append(("reload", role, Path(gguf_path).name))
        if not self.reload_ok:
            return {"reloaded": False, "reason": "injected_reload_failure", "role": role}
        return {"reloaded": True, "backend": "fake-llama", "load_ms": 12.5, "peak_mb": 512.0,
                "role": role, "gguf_path": str(gguf_path)}

    def generate_dev_float(self, role, model_dir, dev_rows):
        self.calls.append(("float", role))
        return [{"id": r["id"], "direction": r["direction"], "source": r["source"],
                 "reference": r["reference"], "translation": r["reference"],
                 "capped": False, "ended": True, "arm": "float"} for r in dev_rows]

    def generate_dev_gguf(self, role, gguf_path, dev_rows, tools):
        self.calls.append(("q4", role, Path(gguf_path).name))
        out = []
        for i, r in enumerate(dev_rows):
            tr = r["reference"]
            if self.q4_mutation == "new_critical" and i == 0:
                tr = "错误输出999"
            elif self.q4_mutation == "truncate" and i == 0:
                tr = tr[:1]
            out.append({"id": r["id"], "direction": r["direction"], "source": r["source"],
                        "reference": r["reference"], "translation": tr,
                        "capped": self.q4_mutation == "truncate" and i == 0, "ended": True,
                        "arm": "q4_gguf"})
        return out


# =========================================================================== shared dev fixtures
def make_dev_rows(n=4):
    rows = []
    for i in range(n):
        direction = "my-zh" if i % 2 == 0 else "zh-my"
        if direction == "my-zh":
            source = f"缅文源句{i}"
            reference = f"支付{123 + i}元{5 + (i % 7)}分钟，不是"
        else:
            source = f"中文源句{i}"
            reference = f"{i + 1} ကျပ် {i % 9 + 1} မိနစ် မဟုတ်ဘူး"
        rows.append({"id": f"d{i:03d}", "direction": direction, "source": source,
                     "reference": reference, "semantic_family": f"fam{i % 3}",
                     "domain": "test", "budget": 24})
    return rows


def make_scorer(rows, *, drop_chrf_ids=()):
    refs = {str(r["id"]): r["reference"] for r in rows}
    drop_chrf_ids = {str(x) for x in drop_chrf_ids}

    def scorer(records, _rows):
        out = {}
        for rec in records:
            rid = str(rec.get("id"))
            tr = rec.get("translation") or ""
            exact = tr == refs.get(rid)
            out[rid] = {"comet": 0.9 if exact else 0.5,
                        "chrfpp": None if rid in drop_chrf_ids else (80.0 if exact else 40.0)}
        return out

    return scorer


def make_q4_files(root: Path):
    root = Path(root)
    cand_base = root / "cand_base"
    ctrl_base = root / "ctrl_base"
    cand_adapter = root / "cand_adapter"
    ctrl_adapter = root / "ctrl_adapter"
    cand_tok = root / "cand_tok"
    rows_path = root / "rows.safetensors"
    base_files = {
        "model.safetensors": b"BASE-MODEL", "config.json": b'{"vocab_size": 120818}',
        "generation_config.json": b'{"eos_token_id": 120020}',
        "tokenizer.json": b"BASE-TOKENIZER", "tokenizer_config.json": b"BASE-TOKENIZER-CONFIG",
        "chat_template.jinja": b"BASE-TEMPLATE",
    }
    for name, data in base_files.items():
        write(cand_base / name, data)
    write(ctrl_base / "model.safetensors", b"CTRL-BASE-MODEL")
    write(ctrl_base / "config.json", b'{"vocab_size": 120818, "ctrl": true}')
    write(ctrl_base / "generation_config.json", b'{"eos_token_id": 120020, "ctrl": true}')
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy2(cand_base / name, ctrl_base / name)
    write(cand_adapter / "adapter_model.safetensors", b"CAND-ADAPTER")
    write(cand_adapter / "adapter_config.json", b"CAND-ADAPTER-CONFIG")
    write(ctrl_adapter / "adapter_model.safetensors", b"CTRL-ADAPTER")
    write(ctrl_adapter / "adapter_config.json", b"CTRL-ADAPTER-CONFIG")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        write(cand_tok / name, b"CAND-" + name.encode())
    write(rows_path, b"CAND-ROWS")

    def role_spec(name, base_dir, adapter_dir, tok_dir, rows=None):
        spec = {
            "model": name, "status": "LOCKED",
            "base_dir": str(base_dir), "adapter_dir": str(adapter_dir),
            "tokenizer_dir": str(tok_dir),
            "base_model_sha256": C.sha256_file(base_dir / "model.safetensors"),
            "config_sha256": C.sha256_file(base_dir / "config.json"),
            "generation_config_sha256": C.sha256_file(base_dir / "generation_config.json"),
            "adapter_sha256": C.sha256_file(adapter_dir / "adapter_model.safetensors"),
            "adapter_config_sha256": C.sha256_file(adapter_dir / "adapter_config.json"),
            "tokenizer_sha256": C.sha256_file(tok_dir / "tokenizer.json"),
            "tokenizer_config_sha256": C.sha256_file(tok_dir / "tokenizer_config.json"),
            "chat_template_sha256": C.sha256_file(tok_dir / "chat_template.jinja"),
            "vocab": "joint_combo_vocab" if rows else "original_120818",
        }
        if rows:
            spec["rows_path"] = str(rows)
            spec["rows_sha256"] = C.sha256_file(rows)
        return spec

    fp = {
        "schema": "hy-mt3-r49-fp-gate-v1", "task": "R49C06", "status": "DONE",
        "qualified_float_candidate": True, "quant_runtime_supported": True,
        "locked_candidate": role_spec("joint_combo", cand_base, cand_adapter, cand_tok, rows_path),
        "locked_control": role_spec("Q07_reference", ctrl_base, ctrl_adapter, ctrl_base, None),
    }
    return fp


def make_q4_doc_for_device(root: Path, dev_rows, *, q4_passes=True):
    root = Path(root)
    q4_gguf = root / "candidate_Q4_K_M.gguf"
    write(q4_gguf, b"GGUF" + struct.pack("<I", 3) + b"Q4_K_M" + b"\x00" * 16)
    float_records = [{"id": r["id"], "direction": r["direction"], "source": r["source"],
                      "reference": r["reference"], "translation": r["reference"],
                      "capped": False, "ended": True, "arm": "float"} for r in dev_rows]
    float_path = root / "candidate_float_records.jsonl"
    float_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in float_records),
                          encoding="utf-8")
    return {
        "schema": "hy-mt3-r49-q4-v1", "task": "R49G11", "status": "DONE", "passes": q4_passes,
        "roles": {
            "candidate": {
                "role": "candidate", "model": "joint_combo", "vocab": "joint_combo_vocab",
                "status": "DONE", "passes": True,
                "quantization": {
                    "ok": True, "quant_type": "Q4_K_M",
                    "gguf": {"q4_gguf": {"path": str(q4_gguf), "sha256": C.sha256_file(q4_gguf),
                                         "size": q4_gguf.stat().st_size,
                                         "exists": True, "ok": True, "gguf_magic": True}},
                },
                "float_records": str(float_path),
                "float_records_sha256": C.sha256_file(float_path),
            },
            "control": {"role": "control", "model": "Q07_reference", "passes": True},
        },
        "input_identity": {"locked_candidate": {"model": "joint_combo"}},
    }


class FakeDeviceRunner:
    def __init__(self, *, cold=123.0, peak=512.0, first_ms=45.0, total_ms=210.0, mutate=None,
                 fail=False, model_proof=None):
        self.cold = cold
        self.peak = peak
        self.first_ms = first_ms
        self.total_ms = total_ms
        self.mutate = mutate
        self.fail = fail
        self.model_proof = model_proof
        self.calls = 0

    def benchmark(self, items, device, *, descriptor=None, budget=None, repeats=3, cold_start=True):
        self.calls += 1
        if self.fail:
            raise RuntimeError("injected device runner failure")
        reps = []
        for r in range(int(repeats)):
            recs = []
            for it in items:
                tr = it["reference"]
                if self.mutate:
                    tr = self.mutate(it, tr, r)
                recs.append({"id": it["id"], "translation": tr,
                             "first_token_ms": self.first_ms + 0.1 * r,
                             "total_ms": self.total_ms + 0.2 * r,
                             "peak_mem_mb": self.peak, "tokens": 12, "capped": False})
            reps.append({"repeat": r + 1, "records": recs})
        result = {"ok": True, "cold_start_ms": self.cold, "repeats": reps,
                  "peak_memory_mb": self.peak, "backend": "fake-device",
                  "commands": [["fake-device"]], "device_facts": device}
        if self.model_proof is not None:
            result["model_proof"] = dict(self.model_proof)
        return result


def q4_path_of(q4_doc):
    return q4_doc["roles"]["candidate"]["quantization"]["gguf"]["q4_gguf"]["path"]


def make_device_descriptor(*, transport="local", explicit=True, budget=None, repeats=3, min_items=64,
                           model_path=None, model_binding=None):
    if budget is None:
        budget = {"max_peak_mem_mb": 4000, "max_cold_start_ms": 5000,
                  "max_first_token_ms": 2000, "max_full_sentence_ms": 5000}
    runtime = {"kind": "llama.cpp", "binary": "/data/local/tmp/llama-server",
               "model_path": model_path or "/data/local/tmp/model_Q4_K_M.gguf",
               "threads": 4, "ctx_size": 2048, "transport": transport}
    if transport == "local":
        runtime["explicit_local_target"] = bool(explicit)
    if transport == "adb":
        runtime["benchmark_json_command"] = ("runner --model {model_path} --input {input_path} "
                                             "--max-tokens {max_tokens} --threads {threads}")
    desc = {
        "schema": "hy-mt3-device-descriptor-v1", "serial": "TEST-DEV-1",
        "model": "TestPhone 1", "os": "15", "abi": "arm64-v8a",
        "transport": transport, "explicit_local_target": bool(explicit),
        "runtime": runtime, "budget": budget,
        "protocol": {"repeats": repeats, "min_probe_items": min_items, "max_new_tokens": 64},
        "min_probe_items": min_items,
    }
    if model_binding is not None:
        desc["model_binding"] = dict(model_binding)
    return desc


# =========================================================================== dictionary preparation tests
class TestDictionaryPreparation(unittest.TestCase):
    def test_r49c04_verified_manifest_builds_family_isolated_dictionary(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = make_dictionary_source(Path(tmp))
            ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            ctx.dict_manifest = str(fx["manifest_path"])
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "DONE")
            doc = ctx.written["dictionary.json"]
            self.assertEqual(doc["status"], "DONE")
            self.assertTrue(doc["admission"]["ok"])
            self.assertEqual(doc["source"]["source_sha256"], C.sha256_file(fx["source_path"]))
            self.assertEqual(doc["source"]["license"], "CC-BY-4.0")
            self.assertEqual(doc["entries"]["duplicates_removed"], 1)
            for cat in D.DICT_REQUIRED_CATEGORIES:
                self.assertGreater(len(doc["categories"][cat]), 0, cat)
            iso = doc["isolation"]
            self.assertTrue(iso["families_disjoint"])
            self.assertEqual(iso["family_overlap"], [])
            self.assertEqual(iso["source_overlap_across_splits"], [])
            self.assertTrue(iso["no_trigger_in_eval"])
            self.assertGreaterEqual(doc["splits"]["fit_examples"], 1)
            self.assertGreaterEqual(doc["splits"]["eval_examples"], 1)
            families = doc["splits"]["families"]
            for fam, split in families.items():
                in_examples = {e["split"] for e in doc["examples"] if e["family"] == fam}
                self.assertEqual(in_examples, {split})
            for ex in doc["examples"]:
                if ex["expected_no_trigger"]:
                    self.assertEqual(ex["split"], "eval")
            self.assertGreater(len(doc["senses"]), 0)

    def test_r49c04_missing_source_blocked_even_if_gate_was_bypassed(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["dictionary.json"]
            self.assertEqual(doc["status"], "BLOCKED")
            self.assertFalse(doc["passes"])
            self.assertIn("UNVERIFIED", doc["verification"])
            self.assertNotEqual(doc["status"], "DONE")

    def test_r49c04_missing_r48c11_artifact_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = FakeCtx(tmp, {})
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertNotEqual(res["status"], "DONE")

    def test_r49c04_hash_mismatch_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = make_dictionary_source(Path(tmp), break_sha=True)
            ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            ctx.dict_manifest = str(fx["manifest_path"])
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["dictionary.json"]
            self.assertNotEqual(doc["status"], "DONE")
            self.assertIn("sha256_mismatch", json.dumps(doc["admission"]))

    def test_r49c04_license_missing_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = make_dictionary_source(Path(tmp), license_field=("", False))
            ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            ctx.dict_manifest = str(fx["manifest_path"])
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertEqual(ctx.written["dictionary.json"]["status"], "BLOCKED")
            self.assertIn("license_missing", json.dumps(ctx.written["dictionary.json"]["admission"]))

    def test_r49c04_source_identity_not_mm_dict_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = make_dictionary_source(Path(tmp), source_name="OtherLexicon")
            manifest = json.loads(fx["manifest_path"].read_text(encoding="utf-8"))
            manifest["source_name"] = "OtherLexicon"
            manifest["source_id"] = "other-lex-local-v1"
            manifest["provenance"] = {"origin": "local admission test", "curator": "unit-test"}
            fx["manifest_path"].write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            ctx.dict_manifest = str(fx["manifest_path"])
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertIn("source_identity_not_mm_dict",
                          json.dumps(ctx.written["dictionary.json"]["admission"]))

    def test_r49c04_manifest_via_r48c11_receipt_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = make_dictionary_source(Path(tmp))
            errors = errors_doc(True, admission_receipt=str(fx["manifest_path"]))
            ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors})
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "DONE")
            self.assertEqual(ctx.written["dictionary.json"]["status"], "DONE")

    def test_r49c04_incomplete_categories_not_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{"id": "g1", "term_zh": "水", "term_my": "ရေ", "sense_id": "water",
                     "family": "fam_gen", "kind": "general", "direction": "zh-my",
                     "example_source": "水很凉", "example_reference": "ရေအေးတယ်"}]
            fx = make_dictionary_source(Path(tmp), entries=rows)
            ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            ctx.dict_manifest = str(fx["manifest_path"])
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["dictionary.json"]
            self.assertEqual(doc["status"], "UNVERIFIED")
            self.assertNotEqual(doc["status"], "DONE")

    def test_r49c04_licenseref_admitted_requires_review_basis_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = make_dictionary_source(Path(tmp))
            manifest = json.loads(fx["manifest_path"].read_text(encoding="utf-8"))
            # (a) self-asserted LicenseRef-Admitted without review or evidence must not pass
            manifest["license"] = {"spdx": "LicenseRef-Admitted"}
            manifest.pop("license_reviewed", None)
            fx["manifest_path"].write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            ctx.dict_manifest = str(fx["manifest_path"])
            res = D.task_R49C04(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertIn("license_not_allowed", json.dumps(ctx.written["dictionary.json"]["admission"]))
            # (b) reviewed claim but no license evidence must not pass
            manifest["license_reviewed"] = True
            manifest["local_admission_basis"] = "explicit local review"
            fx["manifest_path"].write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            ctx2 = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            ctx2.dict_manifest = str(fx["manifest_path"])
            res2 = D.task_R49C04(ctx2)
            self.assertEqual(res2["status"], "BLOCKED")
            self.assertIn("license_not_allowed", json.dumps(ctx2.written["dictionary.json"]["admission"]))
            # (c) explicit review + local basis + verifiable license file evidence can pass
            manifest["license"] = {"spdx": "LicenseRef-Admitted", "license_file": "LICENSE.txt",
                                   "license_sha256": C.sha256_file(fx["license_path"])}
            fx["manifest_path"].write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            ctx3 = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
            ctx3.dict_manifest = str(fx["manifest_path"])
            res3 = D.task_R49C04(ctx3)
            self.assertEqual(res3["status"], "DONE", res3)
            lic_ev = ctx3.written["dictionary.json"]["source"]["license_evidence"]
            self.assertTrue(lic_ev["reviewed"])
            self.assertTrue(lic_ev["local_admission_accepted"])
            self.assertEqual(lic_ev["license_file_sha256"], C.sha256_file(fx["license_path"]))


# =========================================================================== dictionary injection tests
def run_dictionary_prep(tmp):
    fx = make_dictionary_source(tmp)
    ctx = FakeCtx(tmp, {("R48C11", "errors.json"): errors_doc(False)})
    ctx.dict_manifest = str(fx["manifest_path"])
    res = D.task_R49C04(ctx)
    assert res["status"] == "DONE", res
    return ctx.written["dictionary.json"], fx


class TestDictionaryInjection(unittest.TestCase):
    def test_r49g08_four_arms_per_sense_false_trigger_unload_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            dictionary, _fx = run_dictionary_prep(tmp)
            ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
            ctx.dictionary_engine = FakeDictionaryEngine()
            install_r47_handoff(ctx, tmp)
            res = D.task_R49G08(ctx)
            self.assertEqual(res["status"], "DONE", res)
            doc = ctx.written["terms.json"]
            self.assertEqual(doc["status"], "DONE")
            self.assertTrue(doc["passes"])
            self.assertEqual(set(doc["arms"]), set(D.TERMS_ARMS))
            self.assertGreaterEqual(len(doc["per_sense"]), 1)
            for sense in doc["per_sense"]:
                self.assertEqual(set(sense["results"]), set(D.TERMS_ARMS))
            for arm in D.TERMS_ARMS:
                self.assertTrue(doc["unload_restoration"][arm]["restored"], arm)
                self.assertTrue(doc["unload_restoration"][arm]["detail_ok"], arm)
            # retrieval hits the no-trigger homograph-like item and is recorded as false trigger
            ft = doc["false_trigger_evidence"]["retrieval"]
            self.assertGreaterEqual(ft["retrieval_lookup_hits_on_no_trigger"], 1)
            self.assertGreaterEqual(ft["false_trigger_count"], 1)
            self.assertIn("local_intervention", doc["eligible_knowledge_arms"])
            self.assertEqual(doc["false_trigger_evidence"]["local_intervention"]["false_trigger_count"], 0)
            self.assertEqual(doc["local_intervention_site"]["site"]["layer"], 23)
            self.assertEqual(doc["local_intervention_site"]["archive"]["stage"], "a81_84")
            self.assertEqual(doc["local_intervention_site"]["handoff"]["r47_result_sha"], "a" * 40)
            self.assertTrue(doc["output_validation"]["same_examples"])
            self.assertTrue(doc["output_validation"]["baseline_complete"])
            self.assertTrue(doc["protocol"]["same_examples_all_arms"])
            outputs = ctx.attempt_dir / "terms_outputs.jsonl"
            self.assertTrue(outputs.is_file())
            self.assertEqual(doc["outputs_sha256"], C.sha256_file(outputs))

    def test_r49g08_missing_dictionary_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = FakeCtx(tmp, {})
            res = D.task_R49G08(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertEqual(ctx.written["terms.json"]["status"], "BLOCKED")
            self.assertNotEqual(ctx.written["terms.json"]["status"], "DONE")

    def test_r49g08_dictionary_not_admitted_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            dictionary, _fx = run_dictionary_prep(tmp)
            dictionary = dict(dictionary)
            dictionary["admission"] = {"ok": False}
            ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
            ctx.dictionary_engine = FakeDictionaryEngine()
            res = D.task_R49G08(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertFalse(ctx.written["terms.json"]["passes"])

    def test_r49g08_missing_r48c01_handoff_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            dictionary, _fx = run_dictionary_prep(tmp)
            ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
            ctx.dictionary_engine = FakeDictionaryEngine()
            # even though an arbitrary working-tree R47 sites.json exists, no handoff -> BLOCKED
            res = D.task_R49G08(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertEqual(ctx.written["terms.json"]["status"], "BLOCKED")
            self.assertIn("UNVERIFIED_NO_VALIDATED_R48C01_HANDOFF",
                          ctx.written["terms.json"]["verification"])

    def test_r49g08_handoff_not_done_or_archive_unverified_blocked(self):
        cases = [
            ("not_done", {"handoff_status": "BLOCKED"}),
            ("no_archive", {"handoff_records_archive": False}),
            ("tampered_archive_sha", {"tamper_archive_sha": True}),
            ("zip_sites_sha_mismatch", {"zip_sites_sha_mismatch": True}),
            ("readback_not_ok", {"zip_readback_ok": False}),
        ]
        for name, kwargs in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                dictionary, _fx = run_dictionary_prep(tmp)
                ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
                ctx.dictionary_engine = FakeDictionaryEngine()
                install_r47_handoff(ctx, tmp, **kwargs)
                res = D.task_R49G08(ctx)
                self.assertEqual(res["status"], "BLOCKED", (name, res))
                self.assertFalse(ctx.written["terms.json"]["passes"])

    def test_r49g08_g16_controls_categories_unload_and_readout_requirements(self):
        def mutate_site(fn):
            doc = copy.deepcopy(make_r47_site_evidence())
            fn(doc)
            return doc

        cases = {
            "readout_only": lambda d: d["G16"][1].update({"readout_only": True}),
            "controls_missing": lambda d: d["G16"][1].pop("mean_nec_rand"),
            "controls_not_beaten": lambda d: d["G16"][1].update({"mean_suf_rand": 0.999}),
            "same_direction_lt_3": lambda d: d["G16"][1].update({"same_direction_cats": 2}),
            "by_cat_incomplete": lambda d: d["G16"][1].update({"by_cat": {"currency": {"n": 8, "nec": 1.0, "suf": 1.0}}}),
            "unload_false": lambda d: d["unload"].update({"versions_unchanged": False}),
            "unload_missing": lambda d: d.pop("unload"),
        }
        for name, fn in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                dictionary, _fx = run_dictionary_prep(tmp)
                ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
                ctx.dictionary_engine = FakeDictionaryEngine()
                install_r47_handoff(ctx, tmp, sites_doc=mutate_site(fn))
                res = D.task_R49G08(ctx)
                self.assertEqual(res["status"], "BLOCKED", (name, res))
                self.assertFalse(ctx.written["terms.json"]["passes"])

    def test_r49g08_engine_unavailable_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            dictionary, _fx = run_dictionary_prep(tmp)
            ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
            ctx.dictionary_engine = FakeDictionaryEngine(available=False)
            install_r47_handoff(ctx, tmp)
            res = D.task_R49G08(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertNotEqual(ctx.written["terms.json"]["status"], "DONE")

    def test_r49g08_unload_failure_not_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            dictionary, _fx = run_dictionary_prep(tmp)
            ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
            ctx.dictionary_engine = FakeDictionaryEngine(fail_unload="local_intervention")
            install_r47_handoff(ctx, tmp)
            res = D.task_R49G08(ctx)
            self.assertEqual(res["status"], "FAILED")
            self.assertFalse(ctx.written["terms.json"]["passes"])
            self.assertIn("unload", ctx.written["terms.json"]["reason"])

    def test_r49g08_missing_baseline_or_extra_duplicate_records_cannot_pass(self):
        # missing no_intervention baseline record
        with tempfile.TemporaryDirectory() as tmp:
            dictionary, _fx = run_dictionary_prep(tmp)
            eval_ids = [e["id"] for e in dictionary["examples"] if e["split"] == "eval"]
            self.assertTrue(eval_ids)
            ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
            ctx.dictionary_engine = FakeDictionaryEngine(drop_item=("no_intervention", eval_ids[0]))
            install_r47_handoff(ctx, tmp)
            res = D.task_R49G08(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["terms.json"]
            self.assertFalse(doc["passes"])
            self.assertFalse(doc["protocol"]["same_examples_all_arms"])
            self.assertFalse(doc["output_validation"]["same_examples"])
            self.assertFalse(doc["output_validation"]["baseline_complete"])
            self.assertIn(eval_ids[0], doc["arms"]["no_intervention"]["missing_ids"])
            self.assertEqual(doc["eligible_knowledge_arms"], [])
        for kwargs in ({"extra_arm": "retrieval"}, {"duplicate_arm": "local_intervention"}):
            with self.subTest(case=str(kwargs)), tempfile.TemporaryDirectory() as tmp:
                dictionary, _fx = run_dictionary_prep(tmp)
                ctx = FakeCtx(tmp, {("R49C04", "dictionary.json"): dictionary})
                ctx.dictionary_engine = FakeDictionaryEngine(**kwargs)
                install_r47_handoff(ctx, tmp)
                res = D.task_R49G08(ctx)
                self.assertEqual(res["status"], "BLOCKED")
                doc = ctx.written["terms.json"]
                self.assertFalse(doc["passes"])
                self.assertFalse(doc["protocol"]["same_examples_all_arms"])
                self.assertFalse(doc["output_validation"]["same_examples"])
                arm = next(iter(kwargs.values()))
                self.assertFalse(doc["arms"][arm]["complete_items"])
                self.assertEqual(doc["eligible_knowledge_arms"], [])

    def test_validate_terms_outputs_exact_ids(self):
        items = [{"id": "a"}, {"id": "b"}]
        good = {arm: [{"id": "a", "translation": "x"}, {"id": "b", "translation": "y"}]
                for arm in D.TERMS_ARMS}
        v = D.validate_terms_outputs(items, good)
        self.assertTrue(v["same_examples"])
        self.assertTrue(v["all_arms_complete"])
        self.assertTrue(v["baseline_complete"])
        missing_base = {**good, "no_intervention": [{"id": "a", "translation": "x"}]}
        v2 = D.validate_terms_outputs(items, missing_base)
        self.assertFalse(v2["same_examples"])
        self.assertFalse(v2["baseline_complete"])
        self.assertEqual(v2["arms"]["no_intervention"]["missing_ids"], ["b"])
        extra = {**good, "retrieval": [*good["retrieval"], {"id": "extra", "translation": "z"}]}
        v3 = D.validate_terms_outputs(items, extra)
        self.assertFalse(v3["same_examples"])
        self.assertEqual(v3["arms"]["retrieval"]["extra_ids"], ["extra"])
        dup = {**good, "sft": [*good["sft"], {"id": "a", "translation": "x"}]}
        v4 = D.validate_terms_outputs(items, dup)
        self.assertFalse(v4["same_examples"])
        self.assertEqual(v4["arms"]["sft"]["duplicate_ids"], ["a"])
        self.assertFalse(v4["arms"]["sft"]["complete"])

    def test_retrieval_lookup_longest_first_and_overlap_masking(self):
        dictionary = {"examples": [
            {"direction": "my-zh", "term": "မီတာ", "target_term": "米", "sense_id": "meter", "kind": "general"},
            {"direction": "my-zh", "term": "ကီလိုမီတာ", "target_term": "公里", "sense_id": "km", "kind": "general"},
            {"direction": "my-zh", "term": "နာရီ", "target_term": "表", "sense_id": "watch", "kind": "polysemy"},
            {"direction": "my-zh", "term": "နာရီ", "target_term": "小时", "sense_id": "hour", "kind": "polysemy"},
        ]}
        index = D.build_sense_index(dictionary)
        hits = D.retrieval_lookup("ကီလိုမီတာ ကျော်တယ်", index, "my-zh")
        self.assertEqual([h["term"] for h in hits], ["ကီလိုမီတာ"])  # shortest overlapping မီတာ masked
        standalone = D.retrieval_lookup("ရေမီတာ ပျက်တယ်", index, "my-zh")
        self.assertEqual([h["term"] for h in standalone], ["မီတာ"])
        hours = D.retrieval_lookup("နာရီ နှစ်လုံး", index, "my-zh")
        self.assertEqual(len(hours), 1)
        self.assertEqual(len(hours[0]["sense_ids"]), 2)  # homograph senses flagged as ambiguous
        self.assertTrue(hours[0]["ambiguous_senses"])
        self.assertTrue(D.build_retrieval_hint_lines(hours)[0].startswith("参考下面的翻译"))

    def test_r47_site_evidence_rejects_readout_only(self):
        doc = make_r47_site_evidence({}, readout_only=True, decision="SITE_FOUND")
        res = D.parse_r47_site_evidence(doc)
        self.assertFalse(res["ok"])
        self.assertIn("no_non_readout_passing_site", res["problems"])
        res2 = D.parse_r47_site_evidence({"decision": "NO_SITE", "G16": []})
        self.assertFalse(res2["ok"])

    def test_parse_r47_site_evidence_requires_complete_g16_controls_categories_and_unload(self):
        base = make_r47_site_evidence()
        ok = D.parse_r47_site_evidence(base)
        self.assertTrue(ok["ok"], ok["problems"])
        self.assertEqual(ok["site"]["layer"], 23)
        cases = {
            "controls_missing": (lambda d: d["G16"][1].pop("mean_suf_rand"), "g16:23:g16_controls_incomplete"),
            "controls_not_beaten": (lambda d: d["G16"][1].update({"mean_nec_rand": 0.99}),
                                    "g16:23:g16_effect_not_above_controls"),
            "same_direction_lt_3": (lambda d: d["G16"][1].update({"same_direction_cats": 2}),
                                    "g16:23:g16_same_direction_cats_lt_3"),
            "by_cat_lt_4": (lambda d: d["G16"][1].update({"by_cat": {"currency": {"n": 8, "nec": 1.0, "suf": 1.0}}}),
                            "g16:23:g16_by_cat_incomplete"),
            "unload_false": (lambda d: d["unload"].update({"versions_unchanged": False}),
                             "unload_versions_unchanged_not_true"),
            "unload_missing": (lambda d: d.pop("unload"), "unload_versions_unchanged_not_true"),
        }
        for name, (fn, expected) in cases.items():
            with self.subTest(case=name):
                doc = copy.deepcopy(base)
                fn(doc)
                res = D.parse_r47_site_evidence(doc)
                self.assertFalse(res["ok"], name)
                self.assertTrue(any(expected in p for p in res["problems"]), (name, res["problems"]))


# =========================================================================== Q4 tests
class TestWholeModelQ4(unittest.TestCase):
    def _run(self, tmp, fp, *, pipeline_kw=None, ctx_extra=None):
        rows = make_dev_rows(4)
        ctx = FakeCtx(tmp, {("R49C06", "fp-gate.json"): fp})
        ctx.quant_pipeline = FakeQuantPipeline(tmp, **(pipeline_kw or {}))
        ctx.dev_rows = rows
        ctx.dev_scorer = make_scorer(rows)
        ctx.device_discovery = {"device_available": False, "source": "injected",
                                "reason": "no_target_device_in_test"}
        for k, v in (ctx_extra or {}).items():
            setattr(ctx, k, v)
        res = D.task_R49G11(ctx)
        return res, ctx

    def test_r49g11_full_export_quant_reload_dev_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            res, ctx = self._run(tmp, fp)
            self.assertEqual(res["status"], "DONE", res)
            doc = ctx.written["q4.json"]
            self.assertEqual(doc["status"], "DONE")
            self.assertTrue(doc["passes"])
            self.assertEqual(doc["verification"], "VERIFIED_EXPORT_Q4_K_M_RELOAD_DEV_REGRESSION")
            for role in ("candidate", "control"):
                rec = doc["roles"][role]
                self.assertTrue(rec["passes"], role)
                self.assertTrue(rec["export"]["ok"])
                self.assertTrue(rec["quantization"]["ok"])
                self.assertEqual(rec["quantization"]["quant_type"], "Q4_K_M")
                self.assertTrue(rec["quantization"]["gguf"]["q4_gguf"]["gguf_magic"])
                self.assertTrue(rec["reload"]["reloaded"])
                self.assertTrue(rec["dev_regression"]["passes"])
                self.assertEqual(rec["dev_regression"]["new_critical_count"], 0)
                self.assertEqual(rec["dev_regression"]["full_denominator"], True)
                for check in ("new_token_check", "template_check", "tied_weight_check"):
                    self.assertTrue(rec["export"]["checks"][check]["ok"], (role, check))
                self.assertTrue(Path(rec["float_records"]).is_file())
                self.assertTrue(Path(rec["q4_records"]).is_file())
                self.assertEqual(rec["float_records_sha256"], C.sha256_file(rec["float_records"]))
                self.assertEqual(rec["q4_records_sha256"], C.sha256_file(rec["q4_records"]))
            self.assertTrue(doc["float_fallback"]["retained"])
            self.assertIsNotNone(doc["float_fallback"]["roles"]["candidate"]["files"]["adapter"])
            self.assertEqual(doc["float_fallback"]["roles"]["candidate"]["files"]["adapter"]["ok"], True)
            self.assertFalse(doc["device_available"])
            called = {c[0] for c in ctx.quant_pipeline.calls}
            self.assertTrue({"export", "quantize", "reload", "float", "q4"} <= called)
            self.assertEqual(sum(1 for c in ctx.quant_pipeline.calls if c[0] == "export"), 2)

    def test_r49g11_missing_candidate_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            fp["qualified_float_candidate"] = False
            fp["locked_candidate"] = {}
            res, ctx = self._run(tmp, fp)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["q4.json"]
            self.assertEqual(doc["status"], res["status"])
            self.assertFalse(doc["passes"])
            self.assertIn("candidate_not_qualified", doc["bindings"]["problems"])
            self.assertEqual(ctx.quant_pipeline.calls, [])

    def test_r49g11_missing_control_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            fp["locked_control"] = None
            res, ctx = self._run(tmp, fp)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["q4.json"]
            self.assertFalse(doc["passes"])
            self.assertIn("control_missing", doc["bindings"]["problems"])
            self.assertEqual(ctx.quant_pipeline.calls, [])

    def test_r49g11_model_hash_mismatch_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            fp["locked_candidate"]["base_model_sha256"] = "0" * 64
            res, ctx = self._run(tmp, fp)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["q4.json"]
            self.assertFalse(doc["passes"])
            self.assertEqual(doc["verification"], "UNVERIFIED_FLOAT_IDENTITY_BINDING")
            self.assertIn("sha256_mismatch:candidate:base_model", doc["bindings"]["problems"])
            self.assertEqual(ctx.quant_pipeline.calls, [])

    def test_r49g11_tokenizer_hash_mismatch_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            fp["locked_candidate"]["tokenizer_sha256"] = "f" * 64
            res, ctx = self._run(tmp, fp)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["q4.json"]
            self.assertFalse(doc["passes"])
            self.assertIn("sha256_mismatch:candidate:tokenizer", doc["bindings"]["problems"])
            self.assertEqual(ctx.quant_pipeline.calls, [])

    def test_r49g11_rows_hash_mismatch_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            fp["locked_candidate"]["rows_sha256"] = "a" * 64
            res, ctx = self._run(tmp, fp)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["q4.json"]
            self.assertFalse(doc["passes"])
            self.assertIn("sha256_mismatch:candidate:rows", doc["bindings"]["problems"])
            self.assertEqual(ctx.quant_pipeline.calls, [])

    def test_r49g11_missing_runtime_blocked_even_if_declared_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            rows = make_dev_rows(4)
            ctx = FakeCtx(tmp, {("R49C06", "fp-gate.json"): fp})
            ctx.quant_tools = {"ready": False, "missing": ["convert_script", "quantize_bin"]}
            ctx.dev_rows = rows
            ctx.dev_scorer = make_scorer(rows)
            ctx.device_discovery = {"device_available": False}
            res = D.task_R49G11(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["q4.json"]
            self.assertFalse(doc["passes"])
            self.assertEqual(doc["verification"], "UNVERIFIED_NO_QUANT_RUNTIME")
            self.assertTrue(fp["quant_runtime_supported"])

    def test_r49g11_reload_failure_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            res, ctx = self._run(tmp, fp, pipeline_kw={"reload_ok": False})
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["q4.json"]
            self.assertFalse(doc["passes"])
            self.assertFalse(doc["roles"]["candidate"]["reload"]["reloaded"])
            self.assertIn("reload", doc["roles"]["candidate"]["problems"][0])

    def test_r49g11_check_failure_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            res, ctx = self._run(tmp, fp, pipeline_kw={"check_overrides": {"template_check": False}})
            self.assertNotEqual(res["status"], "DONE")
            doc = ctx.written["q4.json"]
            self.assertFalse(doc["passes"])
            self.assertIn("check_failed:template_check", doc["roles"]["candidate"]["export"]["problems"])

    def test_r49g11_dev_regression_new_critical_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            res, ctx = self._run(tmp, fp, pipeline_kw={"q4_mutation": "new_critical"})
            doc = ctx.written["q4.json"]
            self.assertFalse(doc["passes"])
            self.assertFalse(res["metrics"]["passes"])
            reg = doc["roles"]["candidate"]["dev_regression"]
            self.assertFalse(reg["passes"])
            self.assertGreater(reg["new_critical_count"], 0)
            self.assertIn("new_critical_errors", reg["problems"])

    def test_r49g11_missing_chrfpp_score_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp = make_q4_files(tmp)
            rows = make_dev_rows(4)
            res, ctx = self._run(tmp, fp, ctx_extra={
                "dev_scorer": make_scorer(rows, drop_chrf_ids={rows[0]["id"]})})
            doc = ctx.written["q4.json"]
            self.assertIn(res["status"], ("BLOCKED", "UNVERIFIED"))
            self.assertEqual(doc["status"], res["status"])
            self.assertTrue(str(doc["verification"]).startswith("UNVERIFIED"))
            self.assertFalse(doc["passes"])
            self.assertFalse(res["metrics"]["passes"])
            rolled = doc["roles"]["candidate"]["dev_regression"]
            self.assertFalse(rolled["passes"])
            for role in ("candidate", "control"):
                for arm in ("float", "q4"):
                    d = next(iter(rolled[arm]["directions"].values()))
                    self.assertEqual(d["chrfpp_scores_present"], d["expected"] - 1)
                    self.assertFalse(d["complete"])
            self.assertTrue(any("chrfpp" in p for p in rolled["problems"]), rolled["problems"])

    def test_compute_dev_regression_requires_chrfpp_for_float_and_q4(self):
        rows = make_dev_rows(4)
        records = [{"id": r["id"], "direction": r["direction"], "source": r["source"],
                    "reference": r["reference"], "translation": r["reference"],
                    "capped": False} for r in rows]
        good = {str(r["id"]): {"comet": 0.9, "chrfpp": 80.0} for r in rows}
        reg = D.compute_dev_regression("candidate", records, records, rows, good, good)
        self.assertTrue(reg["passes"], reg["problems"])
        # float side missing one chrF++ score
        bad_float = dict(good)
        bad_float[str(rows[0]["id"])] = {"comet": 0.9, "chrfpp": None}
        reg2 = D.compute_dev_regression("candidate", records, records, rows, bad_float, good)
        self.assertFalse(reg2["passes"])
        d = next(iter(reg2["float"]["directions"].values()))
        self.assertEqual(d["chrfpp_scores_present"], d["expected"] - 1)
        self.assertFalse(d["complete"])
        self.assertTrue(any("chrfpp" in p for p in reg2["problems"]))
        # q4 side missing one chrF++ score
        bad_q4 = dict(good)
        bad_q4[str(rows[0]["id"])] = {"comet": 0.9, "chrfpp": None}
        reg3 = D.compute_dev_regression("candidate", records, records, rows, good, bad_q4)
        self.assertFalse(reg3["passes"])
        self.assertTrue(any("chrfpp" in p for p in reg3["problems"]))
        affected_dir = rows[0]["direction"]
        self.assertFalse(reg3["threshold_checks"][affected_dir]["chrfpp_scores_complete"])
        for d, c in reg3["threshold_checks"].items():
            if d != affected_dir:
                self.assertTrue(c["chrfpp_scores_complete"])

    def test_verify_gguf_file_and_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.gguf"
            bad.write_bytes(b"NOPE" + b"\x00" * 32)
            self.assertFalse(D.verify_gguf_file(bad)["ok"])
            good = Path(tmp) / "good.gguf"
            good.write_bytes(b"GGUF" + struct.pack("<I", 3) + b"Q4_K_M" + b"\x00" * 16)
            v = D.verify_gguf_file(good)
            self.assertTrue(v["ok"])
            self.assertEqual(v["version"], 3)
            self.assertEqual(v["magic"], "GGUF")
            self.assertEqual(D.build_quantize_cmd("llama-quantize", "a.gguf", "b.gguf"),
                             ["llama-quantize", "a.gguf", "b.gguf", "Q4_K_M"])
            cmd = D.build_convert_cmd("python", "convert_hf_to_gguf.py", "model", "out.gguf")
            self.assertIn("--outtype", cmd)
            self.assertEqual(cmd[-1], "model")

    def test_discover_quant_tools_empty_search_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PATH": "", "R48R49_LLAMA_CPP": ""}
            tools = D.discover_quant_tools(env=env, extra_dirs=[tmp], python_bin="python")
            self.assertFalse(tools["ready"])
            self.assertTrue(tools["missing"])
            self.assertIn("convert_script", tools["missing"])


# =========================================================================== device tests
class TestTargetDevice(unittest.TestCase):
    def _ctx(self, tmp, q4_doc, *, device_discovery=None, descriptor=None, probe=None,
             runner=None, cpu_runner=None, dev_rows=None):
        ctx = FakeCtx(tmp, {("R49G11", "q4.json"): q4_doc})
        ctx.device_discovery = device_discovery
        if descriptor is not None:
            ctx.device_descriptor = descriptor
        if probe is not None:
            ctx.device_probe = probe
        if runner is not None:
            ctx.device_runner = runner
        if cpu_runner is not None:
            ctx.cpu_proxy_runner = cpu_runner
        if dev_rows is not None:
            ctx.dev_rows = dev_rows
        return ctx

    def test_r49c07_absent_device_done_unverified_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(64)
            q4 = make_q4_doc_for_device(Path(tmp), rows)
            discovery = D.discover_target_device(
                adb_runner=lambda args: {"ok": True, "stdout": "List of devices attached\n\n", "stderr": ""},
                env={})
            ctx = self._ctx(tmp, q4, device_discovery=discovery, dev_rows=rows,
                            cpu_runner=FakeDeviceRunner())
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "DONE")
            doc = ctx.written["device.json"]
            self.assertEqual(doc["status"], "DONE")
            self.assertEqual(doc["device_status"], "UNVERIFIED_NO_TARGET_DEVICE")
            self.assertEqual(doc["detail"], "UNVERIFIED_NO_TARGET_DEVICE")
            self.assertEqual(doc["verification"], "UNVERIFIED_NO_TARGET_DEVICE")
            self.assertFalse(doc["passes"])
            self.assertFalse(doc["device_available"])
            self.assertFalse(res["metrics"]["passes"])
            self.assertIsNone(doc["measurements"])
            self.assertFalse(doc["protocol"]["paid_api_used"])
            # CPU proxy is separately labelled and never a device pass
            cpu = doc["cpu_proxy"]
            self.assertEqual(cpu["label"], "CPU_PROXY_NOT_TARGET_DEVICE")
            self.assertFalse(cpu["counts_toward_device_pass"])
            self.assertEqual(cpu["device_class"], "cpu_proxy")
            self.assertEqual(cpu["status"], "DONE")

    def test_r49c07_missing_q4_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = FakeCtx(tmp, {})
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertEqual(ctx.written["device.json"]["status"], "BLOCKED")
            self.assertFalse(ctx.written["device.json"]["passes"])

    def test_r49c07_q4_not_passed_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(8)
            q4 = make_q4_doc_for_device(Path(tmp), rows, q4_passes=False)
            ctx = self._ctx(tmp, q4, device_discovery={"device_available": False}, dev_rows=rows)
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            doc = ctx.written["device.json"]
            self.assertEqual(doc["status"], "BLOCKED")
            self.assertEqual(doc["verification"], "UNVERIFIED_Q4_NOT_PASSED")
            self.assertFalse(doc["passes"])

    def test_r49c07_verified_device_measures_cold_peak_latency_facts_and_cpu_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(64)
            q4 = make_q4_doc_for_device(Path(tmp), rows)
            q4_path = q4_path_of(q4)
            descriptor = make_device_descriptor(transport="local", explicit=True, repeats=3, min_items=64,
                                                model_path=q4_path)
            probe_calls = []

            def probe(device, desc):
                probe_calls.append(device.get("serial"))
                return {"verified": True, "serial": device.get("serial")}

            runner = FakeDeviceRunner(cold=123.0, peak=512.0, first_ms=45.0, total_ms=210.0)
            cpu_runner = FakeDeviceRunner(cold=80.0, peak=1500.0, first_ms=120.0, total_ms=520.0)
            ctx = self._ctx(tmp, q4, descriptor=descriptor, probe=probe, runner=runner,
                            cpu_runner=cpu_runner, dev_rows=rows)
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "DONE", res)
            doc = ctx.written["device.json"]
            self.assertEqual(doc["status"], "DONE")
            self.assertEqual(doc["device_status"], "VERIFIED_TARGET_DEVICE")
            self.assertTrue(doc["passes"])
            self.assertTrue(doc["device_available"])
            self.assertTrue(doc["model_binding"]["ok"])
            self.assertEqual(doc["model_binding"]["mode"], "local_path_match")
            self.assertEqual(probe_calls, ["TEST-DEV-1"])
            self.assertEqual(doc["eval_set"]["n_items"], 64)
            self.assertTrue(doc["eval_set"]["complete"])
            self.assertEqual(doc["eval_set"]["fact_categories"],
                             {"numbers": 64, "currency": 64, "unit": 64, "negation": 64})
            m = doc["measurements"]
            self.assertEqual(m["cold_start_ms"], 123.0)
            self.assertEqual(m["peak_memory_mb"], 512.0)
            self.assertEqual(m["first_token_ms"]["p50"], 45.1)
            self.assertGreaterEqual(m["first_token_ms"]["p95"], 45.1)
            self.assertEqual(m["full_sentence_ms"]["p50"], 210.2)
            self.assertTrue(m["deterministic_outputs"])
            self.assertEqual(m["repeat_count"], 3)
            self.assertTrue(doc["budget_checks"]["ok"])
            crit = doc["critical_facts"]
            self.assertTrue(crit["baseline_available"])
            self.assertEqual(crit["new_critical_count"], 0)
            self.assertEqual(crit["device_critical_count"], 0)
            self.assertEqual(runner.calls, 1)
            cpu = doc["cpu_proxy"]
            self.assertEqual(cpu["label"], "CPU_PROXY_NOT_TARGET_DEVICE")
            self.assertFalse(cpu["counts_toward_device_pass"])
            self.assertEqual(cpu["status"], "DONE")
            self.assertEqual(cpu["metrics"]["cold_start_ms"], 80.0)
            self.assertFalse(doc["protocol"]["paid_api_used"])
            self.assertEqual(doc["protocol"]["external_apis"], [])
            self.assertTrue((ctx.attempt_dir / "device_outputs.jsonl").is_file())

    def test_r49c07_descriptor_probe_failure_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(64)
            q4 = make_q4_doc_for_device(Path(tmp), rows)
            descriptor = make_device_descriptor(transport="local", explicit=True)
            def probe(device, desc):
                return {"verified": False, "reason": "injected_probe_failure"}
            ctx = self._ctx(tmp, q4, descriptor=descriptor, probe=probe,
                            runner=FakeDeviceRunner(), dev_rows=rows)
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "DONE")
            doc = ctx.written["device.json"]
            self.assertFalse(doc["passes"])
            self.assertFalse(doc["device_available"])
            self.assertEqual(doc["device_status"], "UNVERIFIED_NO_TARGET_DEVICE")
            self.assertEqual(doc["device_discovery"]["reason"], "descriptor_probe_failed")

    def test_r49c07_budget_exceeded_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(64)
            q4 = make_q4_doc_for_device(Path(tmp), rows)
            descriptor = make_device_descriptor(transport="local", explicit=True, repeats=2, min_items=64,
                                                model_path=q4_path_of(q4))
            runner = FakeDeviceRunner(cold=123.0, peak=9999.0, first_ms=45.0, total_ms=210.0)
            ctx = self._ctx(tmp, q4, descriptor=descriptor,
                            probe=lambda d, desc: {"verified": True}, runner=runner, dev_rows=rows)
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "DONE")
            doc = ctx.written["device.json"]
            self.assertFalse(doc["passes"])
            self.assertEqual(doc["device_status"], "MEASURED_NOT_PASSING")
            self.assertFalse(doc["budget_checks"]["ok"])
            self.assertIn("budget_exceeded:peak_memory_mb", doc["budget_checks"]["problems"])

    def test_r49c07_new_critical_facts_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(64)
            q4 = make_q4_doc_for_device(Path(tmp), rows)
            descriptor = make_device_descriptor(transport="local", explicit=True, repeats=2, min_items=64,
                                                model_path=q4_path_of(q4))
            runner = FakeDeviceRunner(mutate=lambda it, tr, r: "错误输出999" if it["id"] == rows[0]["id"] else tr)
            ctx = self._ctx(tmp, q4, descriptor=descriptor,
                            probe=lambda d, desc: {"verified": True}, runner=runner, dev_rows=rows)
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "DONE")
            doc = ctx.written["device.json"]
            self.assertFalse(doc["passes"])
            self.assertEqual(doc["device_status"], "MEASURED_NOT_PASSING")
            self.assertGreater(doc["critical_facts"]["new_critical_count"], 0)
            self.assertIn("new_critical_errors", doc["problems"])

    def test_r49c07_runner_exception_unverified_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(64)
            q4 = make_q4_doc_for_device(Path(tmp), rows)
            descriptor = make_device_descriptor(transport="local", explicit=True, repeats=2, min_items=64,
                                                model_path=q4_path_of(q4))
            ctx = self._ctx(tmp, q4, descriptor=descriptor,
                            probe=lambda d, desc: {"verified": True},
                            runner=FakeDeviceRunner(fail=True), dev_rows=rows)
            res = D.task_R49C07(ctx)
            self.assertIn(res["status"], ("FAILED", "UNVERIFIED"))
            doc = ctx.written["device.json"]
            self.assertFalse(doc["passes"])
            self.assertEqual(doc["verification"], "UNVERIFIED_DEVICE_RUNNER_FAILED")

    def test_r49c07_descriptor_different_model_path_without_binding_never_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(64)
            q4 = make_q4_doc_for_device(Path(tmp), rows)
            other = Path(tmp) / "other_model.gguf"
            write(other, b"NOT-THE-LOCKED-Q4")
            descriptor = make_device_descriptor(transport="local", explicit=True, repeats=2, min_items=64,
                                                model_path=str(other))
            runner = FakeDeviceRunner()
            ctx = self._ctx(tmp, q4, descriptor=descriptor,
                            probe=lambda d, desc: {"verified": True}, runner=runner, dev_rows=rows)
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "BLOCKED")
            self.assertEqual(res["metrics"]["passes"], False)
            doc = ctx.written["device.json"]
            self.assertFalse(doc["passes"])
            self.assertEqual(doc["verification"], "UNVERIFIED_DEVICE_MODEL_BINDING")
            self.assertFalse(doc["model_binding"]["ok"])
            self.assertIn("descriptor_model_path_mismatch_no_binding", doc["model_binding"]["problems"])
            self.assertEqual(runner.calls, 0)

    def test_r49c07_remote_model_binding_with_device_hash_proof_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = make_dev_rows(64)
            q4 = make_q4_doc_for_device(Path(tmp), rows)
            q4_path = q4_path_of(q4)
            q4_sha = C.sha256_file(q4_path)
            q4_size = Path(q4_path).stat().st_size
            remote = "/data/local/tmp/model_Q4_K_M.gguf"
            descriptor = make_device_descriptor(
                transport="adb", model_path=remote, repeats=2, min_items=64,
                model_binding={"remote_path": remote, "local_path": q4_path,
                               "sha256": q4_sha, "size": q4_size})
            proof = {"path": remote, "sha256": q4_sha, "size": q4_size}
            runner = FakeDeviceRunner(model_proof=proof)
            ctx = self._ctx(tmp, q4, descriptor=descriptor,
                            probe=lambda d, desc: {"verified": True, "serial": "TEST-DEV-1"},
                            runner=runner, dev_rows=rows)
            res = D.task_R49C07(ctx)
            self.assertEqual(res["status"], "DONE", res)
            self.assertTrue(res["metrics"]["passes"])
            doc = ctx.written["device.json"]
            self.assertTrue(doc["passes"])
            self.assertEqual(doc["device_status"], "VERIFIED_TARGET_DEVICE")
            mb = doc["model_binding"]
            self.assertTrue(mb["ok"])
            self.assertEqual(mb["mode"], "remote_mapping")
            self.assertTrue(mb["device_proof_ok"])
            self.assertEqual(mb["device_proof_detail"]["sha256"], q4_sha)
            self.assertEqual(mb["device_proof_detail"]["size"], q4_size)
            self.assertEqual(runner.calls, 1)
            self.assertFalse(doc["protocol"]["paid_api_used"])

    def test_r49c07_remote_model_binding_wrong_or_missing_device_proof_never_passes(self):
        for name, proof in (
            ("missing", None),
            ("wrong_sha", "wrong_sha"),
            ("wrong_size", "wrong_size"),
            ("wrong_path", "wrong_path"),
        ):
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                rows = make_dev_rows(64)
                q4 = make_q4_doc_for_device(Path(tmp), rows)
                q4_path = q4_path_of(q4)
                q4_sha = C.sha256_file(q4_path)
                q4_size = Path(q4_path).stat().st_size
                remote = "/data/local/tmp/model_Q4_K_M.gguf"
                descriptor = make_device_descriptor(
                    transport="adb", model_path=remote, repeats=2, min_items=64,
                    model_binding={"remote_path": remote, "local_path": q4_path,
                                   "sha256": q4_sha, "size": q4_size})
                if proof == "wrong_sha":
                    proof = {"path": remote, "sha256": "0" * 64, "size": q4_size}
                elif proof == "wrong_size":
                    proof = {"path": remote, "sha256": q4_sha, "size": q4_size + 1}
                elif proof == "wrong_path":
                    proof = {"path": "/data/local/tmp/other.gguf", "sha256": q4_sha, "size": q4_size}
                runner = FakeDeviceRunner(model_proof=proof)
                ctx = self._ctx(tmp, q4, descriptor=descriptor,
                                probe=lambda d, desc: {"verified": True, "serial": "TEST-DEV-1"},
                                runner=runner, dev_rows=rows)
                res = D.task_R49C07(ctx)
                self.assertEqual(res["status"], "BLOCKED", (name, res))
                self.assertFalse(res["metrics"]["passes"])
                doc = ctx.written["device.json"]
                self.assertFalse(doc["passes"])
                self.assertEqual(doc["verification"], "UNVERIFIED_DEVICE_MODEL_BINDING")
                self.assertFalse(doc["model_binding"]["ok"])
                self.assertFalse(doc["model_binding"]["device_proof_ok"])
                self.assertTrue(any("device_hash_proof" in p for p in doc["model_binding"]["problems"]),
                                (name, doc["model_binding"]["problems"]))

    def test_validate_device_model_binding_local_and_remote(self):
        with tempfile.TemporaryDirectory() as tmp:
            q4 = make_q4_doc_for_device(Path(tmp), make_dev_rows(4))
            q4_path = q4_path_of(q4)
            q4_sha = C.sha256_file(q4_path)
            q4_size = Path(q4_path).stat().st_size
            q4_info = {"q4_path": q4_path, "q4_sha256": q4_sha, "q4_size": q4_size}
            local_disc = {"device_available": True, "transport": "local",
                          "descriptor": {"runtime": {"model_path": q4_path}}}
            ok_local = D.validate_device_model_binding(q4_info, local_disc, proof=None)
            self.assertTrue(ok_local["ok"], ok_local["problems"])
            self.assertEqual(ok_local["mode"], "local_path_match")
            remote = "/data/local/tmp/model_Q4_K_M.gguf"
            remote_disc = {"device_available": True, "transport": "adb",
                           "descriptor": {"runtime": {"model_path": remote},
                                          "model_binding": {"remote_path": remote,
                                                            "local_path": q4_path,
                                                            "sha256": q4_sha, "size": q4_size}}}
            missing_proof = D.validate_device_model_binding(q4_info, remote_disc, proof=None)
            self.assertFalse(missing_proof["ok"])
            self.assertIn("device_hash_proof_missing", missing_proof["problems"])
            ok_remote = D.validate_device_model_binding(
                q4_info, remote_disc, proof={"path": remote, "sha256": q4_sha, "size": q4_size})
            self.assertTrue(ok_remote["ok"], ok_remote["problems"])
            self.assertEqual(ok_remote["mode"], "remote_mapping")

    def test_validate_device_descriptor_requires_budget_and_explicit_local_target(self):
        desc = make_device_descriptor(transport="local", explicit=False)
        desc.pop("budget", None)
        val = D.validate_device_descriptor(desc)
        self.assertFalse(val["ok"])
        self.assertIn("local_target_not_explicit", val["problems"])
        joined = ",".join(val["problems"])
        self.assertIn("budget_missing", joined)
        ok = D.validate_device_descriptor(make_device_descriptor(transport="local", explicit=True))
        self.assertTrue(ok["ok"], ok["problems"])

    def test_adb_discovery_absent_and_online(self):
        absent = D.discover_target_device(
            adb_runner=lambda args: {"ok": True, "stdout": "List of devices attached\n\n", "stderr": ""},
            env={})
        self.assertFalse(absent["device_available"])
        self.assertEqual(absent["detail"], "UNVERIFIED_NO_TARGET_DEVICE")
        self.assertEqual(absent["reason"], "no_target_device:no adb device online")

        def adb(args):
            if args == ["devices"]:
                return {"ok": True, "stdout": "List of devices attached\nSER123\tdevice\n", "stderr": ""}
            if "getprop" in args:
                prop = args[-1]
                values = {"ro.product.model": "Pixel-Test", "ro.build.version.release": "15",
                          "ro.product.cpu.abi": "arm64-v8a"}
                return {"ok": True, "stdout": values.get(prop, ""), "stderr": ""}
            return {"ok": False, "stdout": "", "stderr": "unexpected"}

        online = D.discover_target_device(adb_runner=adb, env={})
        self.assertTrue(online["device_available"])
        self.assertEqual(online["source"], "adb")
        self.assertEqual(online["device"]["serial"], "SER123")
        self.assertEqual(online["device"]["model"], "Pixel-Test")
        self.assertIsNone(online["budget"])

    def test_build_device_probe_items_requires_64_and_fact_coverage(self):
        rows = make_dev_rows(64)
        probe = D.build_device_probe_items(rows, min_items=64)
        self.assertEqual(probe["n_items"], 64)
        self.assertTrue(probe["complete"])
        for cat in D.REQUIRED_DEV_FACT_CATEGORIES:
            self.assertGreater(probe["fact_categories"][cat], 0)
        small = D.build_device_probe_items(make_dev_rows(10), min_items=64)
        self.assertFalse(small["complete"])
        self.assertEqual(small["shortfall"], 54)
        self.assertEqual(small["n_items"], 10)

    def test_critical_facts_summary_new_and_fixed(self):
        items = [
            {"id": "a", "direction": "my-zh", "reference": "支付123元5分钟，不是"},
            {"id": "b", "direction": "zh-my", "reference": "၁၂၃ ကျပ် ၅ မိနစ် မဟုတ်ဘူး"},
        ]
        baseline = [{"id": "a", "translation": "支付123元5分钟，不是"},
                    {"id": "b", "translation": "错误"}]
        device = [{"id": "a", "translation": "支付999元5分钟，不是"},
                  {"id": "b", "translation": "၁၂၃ ကျပ် ၅ မိနစ် မဟုတ်ဘူး"}]
        res = D.summarize_device_critical_facts(items, device, baseline)
        self.assertTrue(res["baseline_available"])
        self.assertEqual(res["new_critical_ids"], ["a"])
        self.assertEqual(res["fixed_critical_ids"], ["b"])
        self.assertEqual(res["new_critical_count"], 1)
        self.assertEqual(res["fixed_critical_count"], 1)
        self.assertEqual(res["by_category"]["numbers"]["new"], 1)
        self.assertGreaterEqual(res["by_category"]["numbers"]["reference_items"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
