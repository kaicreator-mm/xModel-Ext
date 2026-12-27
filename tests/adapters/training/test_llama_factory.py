"""R6 06F isolated LLaMA-Factory adapter tests (CPU, offline, no network/GPU).

Covers EffectiveConfig -> argv+YAML -> Receipt contract, pure compile invariants,
version lock, CLI missing, non-zero exit code, cancellation (including process-tree
grandchild cleanup and pre-launch cancel), timeout, log limits, config deviations
(pre-launch parser rejection/mismatch/drop/type-drift/safety drift and post-run YAML
or adapter_config drift), result readback failures, receipt tamper detection and
worker check cancellation/error re-raise.

Fixture runs use a deterministic local ``llamafactory`` package/CLI double via
``module_paths`` (Receipt evidence_class is ``FIXTURE_MODULE_OVERRIDE``). These prove
adapter/process/contract behavior ONLY, never real upstream LLaMA-Factory training.
Real-machine CLI-missing evidence and native HF small-step controls live in
``tests/workflow/test_r6_isolated_backend.py``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from xmodel_ext.adapters.training.config import compile_effective_config
from xmodel_ext.adapters.training.llama_factory import (
    DEFAULT_MAX_CHILD_LOG_BYTES, LLAMA_FACTORY_ADAPTER_VERSION, PLAN_SCHEMA,
    IsolatedBackendError, IsolatedBackendReceipt, IsolatedCommandPlan,
    IsolatedLLaMAFactoryAdapter, IsolatedRuntime, LLaMAFactoryBindings,
    compile_isolated_plan, execute_isolated_backend, execute_isolated_plan,
    execute_isolated_worker_request, isolated_backend_support_catalog,
    isolated_failure_mapping, load_isolated_receipt, preflight_isolated_plan,
    read_isolated_logs,
)
from xmodel_ext.contracts.studio import EffectiveConfig
from xmodel_ext.workflow.engine import DagRunCancelled
from xmodel_ext.workflow.state import StateConflict

HPARAMS_PY = r'''
import dataclasses
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parent.parent

MODEL_FIELDS = [
    ("model_name_or_path", str, ""), ("trust_remote_code", bool, False),
]
DATA_FIELDS = [
    ("dataset", str, ""), ("dataset_dir", str, ""), ("template", str, ""),
    ("cutoff_len", int, 128), ("val_size", float, 0.0),
]
TRAIN_FIELDS = [
    ("do_train", bool, True), ("do_eval", bool, False), ("eval_strategy", str, "no"),
    ("load_best_model_at_end", bool, False), ("learning_rate", float, 1e-4),
    ("max_steps", int, 1), ("seed", int, 42), ("gradient_accumulation_steps", int, 1),
    ("max_grad_norm", float, 1.0), ("optim", str, "adamw_torch"),
    ("lr_scheduler_type", str, "linear"), ("warmup_ratio", float, 0.0), ("warmup_steps", int, 0),
    ("bf16", bool, False), ("fp16", bool, False), ("use_cpu", bool, False),
    ("per_device_train_batch_size", int, 1), ("output_dir", str, "out"),
    ("report_to", list, []), ("logging_strategy", str, "steps"), ("logging_steps", int, 1),
    ("disable_tqdm", bool, True),
]
FINETUNE_FIELDS = [
    ("stage", str, "sft"), ("finetuning_type", str, "lora"), ("lora_rank", int, 8),
    ("lora_alpha", int, 16), ("lora_dropout", float, 0.0), ("lora_target", str, "all"),
]


def _scenario():
    p = ROOT / "scenario.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _make_cls(name, specs, sc, cfg):
    omit = set(sc.get("parser_omit_fields") or [])
    fields = []
    for n, t, d in specs:
        if n in omit:
            continue
        if isinstance(d, list):
            fields.append((n, t, dataclasses.field(default_factory=lambda v=list(d): list(v))))
        else:
            fields.append((n, t, d))
    cls = dataclasses.make_dataclass(name, fields)
    names = {f.name for f in dataclasses.fields(cls)}
    kwargs = {}
    for n in names:
        if n in cfg:
            v = cfg[n]
        else:
            v = next(d for nn, tt, d in specs if nn == n)
            v = list(v) if isinstance(v, list) else v
        kwargs[n] = v
    return cls(**kwargs)


def get_train_args(args=None):
    if isinstance(args, (list, tuple)) and args:
        yp = args[0]
    elif isinstance(args, str):
        yp = args
    else:
        yp = sys.argv[1]
    with open(yp, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("training YAML must be a mapping")
    sc = _scenario()
    if sc.get("parser_error"):
        raise ValueError(str(sc["parser_error"]))
    known = {n for specs in (MODEL_FIELDS, DATA_FIELDS, TRAIN_FIELDS, FINETUNE_FIELDS) for n, _, _ in specs}
    unknown = sorted(set(cfg) - known)
    if unknown:
        raise ValueError("Some keys are not used by the HfArgumentParser: " + repr(unknown))
    cfg = dict(cfg)
    for k, v in (sc.get("parser_overrides") or {}).items():
        cfg[k] = v
    for k in (sc.get("parser_coerce_float") or []):
        if k in cfg:
            cfg[k] = float(cfg[k])
    m = _make_cls("ModelArguments", MODEL_FIELDS, sc, cfg)
    d = _make_cls("DataArguments", DATA_FIELDS, sc, cfg)
    t = _make_cls("TrainingArguments", TRAIN_FIELDS, sc, cfg)
    ft = _make_cls("FinetuningArguments", FINETUNE_FIELDS, sc, cfg)
    return (m, d, t, ft)
'''

CLI_PY = r'''
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parent.parent

GRANDCHILD = (
    "import sys,time\n"
    "hb=sys.argv[1]; pf=sys.argv[2]\n"
    "open(pf,'w').write(str(__import__('os').getpid()))\n"
    "while True:\n"
    "    with open(hb,'ab') as f: f.write(b'.'); f.flush()\n"
    "    time.sleep(0.05)\n"
)


def _write_safetensors(path):
    header = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00")


def _save_outputs(cfg, scenario):
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    gs = int(cfg["max_steps"]) - (1 if scenario.get("bad_step") else 0)
    lh = [{"loss": round(0.8 - 0.1 * i, 4), "learning_rate": cfg["learning_rate"],
           "epoch": float(i + 1), "step": i + 1} for i in range(max(gs, 0))]
    if scenario.get("eval_loss"):
        lh.append({"eval_loss": 1.23, "step": gs})
    state = {"global_step": gs, "max_steps": cfg["max_steps"], "epoch": float(max(gs, 0)),
             "log_history": lh, "num_input_tokens_seen": 96, "best_metric": None}
    raw = json.dumps(state)
    if scenario.get("nonfinite_loss"):
        raw = raw.replace('"best_metric": null', '"best_metric": NaN')
    (out / "trainer_state.json").write_text(raw, encoding="utf-8")
    (out / "train_results.json").write_text(json.dumps(
        {"train_loss": 0.65, "train_runtime": 0.25, "epoch": float(max(gs, 0))}), encoding="utf-8")
    (out / "trainer_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lh), encoding="utf-8")
    if not scenario.get("drop_artifact"):
        lt = cfg.get("lora_target", "all")
        tm = ["q_proj", "k_proj", "v_proj", "o_proj"] if lt == "all" else sorted(lt.split(","))
        r = cfg.get("lora_rank", 8) + (1 if scenario.get("bad_adapter_config") else 0)
        (out / "adapter_config.json").write_text(json.dumps({
            "r": r, "lora_alpha": cfg.get("lora_alpha"), "lora_dropout": cfg.get("lora_dropout", 0.0),
            "target_modules": tm, "peft_type": "LORA", "task_type": "CAUSAL_LM"}), encoding="utf-8")
        _write_safetensors(out / "adapter_model.safetensors")
    if scenario.get("mutate_yaml"):
        yp = Path(cfg["_yaml_path"])
        doc = yaml.safe_load(yp.read_text(encoding="utf-8"))
        doc["learning_rate"] = float(doc.get("learning_rate", 0.001)) + 0.001
        yp.write_text(yaml.safe_dump(doc), encoding="utf-8")


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(2)
    if args[0] == "version":
        import importlib.metadata as md
        print(md.version("llamafactory"))
        return
    if args[0] != "train":
        sys.stderr.write("unsupported subcommand\n")
        sys.exit(64)
    rest = args[1:]
    if len(rest) != 1:
        sys.stderr.write("expected exactly one YAML path\n")
        sys.exit(2)
    yp = os.path.abspath(rest[0])
    cfg = yaml.safe_load(Path(yp).read_text(encoding="utf-8"))
    cfg["_yaml_path"] = yp
    scenario_path = ROOT / "scenario.json"
    scenario = json.loads(scenario_path.read_text(encoding="utf-8")) if scenario_path.is_file() else {}

    rec = {
        "event": "train_called", "argv": list(sys.argv), "yaml": yp, "cwd": os.getcwd(), "pid": os.getpid(),
        "env": {k: os.environ.get(k) for k in
                ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "NO_PROXY")},
        "secret_keys": sorted(k for k in os.environ
                              if k != "TOKENIZERS_PARALLELISM"
                              and any(t in k.upper() for t in ("TOKEN", "SECRET", "API_KEY", "PASSWORD"))),
    }
    with (ROOT / "train_calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
    (ROOT / "started.marker").write_text(str(os.getpid()), encoding="utf-8")

    if scenario.get("grandchild"):
        subprocess.Popen([sys.executable, "-c", GRANDCHILD, str(ROOT / "heartbeat.log"), str(ROOT / "grandchild.pid")],
                         cwd=str(ROOT), close_fds=True)

    behavior = scenario.get("behavior", "ok")
    if behavior == "exit_nonzero":
        out = Path(cfg["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "trainer_state.json").write_text(json.dumps({
            "global_step": 1, "max_steps": cfg["max_steps"],
            "log_history": [{"loss": 0.8, "step": 1}], "num_input_tokens_seen": 40}), encoding="utf-8")
        sys.stderr.write(str(scenario.get("stderr", "simulated training failure")) + "\n")
        sys.stderr.flush()
        sys.exit(int(scenario.get("exit_code", 7)))
    if behavior == "sleep":
        if scenario.get("ignore_sigterm") and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(float(scenario.get("sleep_seconds", 30)))
        _save_outputs(cfg, scenario)
        sys.exit(0)
    if behavior == "big_logs":
        while True:
            sys.stderr.write("x" * 8192 + "\n")
            sys.stderr.flush()
            time.sleep(0.02)

    time.sleep(float(scenario.get("step_delay", 0.05)))
    _save_outputs(cfg, scenario)
    print("training complete")
    sys.exit(0)


if __name__ == "__main__":
    main()
'''


def make_fake_lf_site(root, version="0.9.3"):
    root = Path(root)
    pkg = root / "llamafactory"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text('"""fixture llamafactory package (not real upstream)"""\n', encoding="utf-8")
    (pkg / "hparams.py").write_text(HPARAMS_PY, encoding="utf-8")
    (pkg / "cli.py").write_text(CLI_PY, encoding="utf-8")
    di = root / f"llamafactory-{version}.dist-info"
    di.mkdir(parents=True, exist_ok=True)
    (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: llamafactory\nVersion: {version}\n", encoding="utf-8")
    (di / "entry_points.txt").write_text("[console_scripts]\nllamafactory-cli = llamafactory.cli:main\n", encoding="utf-8")
    (root / "scenario.json").write_text("{}", encoding="utf-8")
    return root


def set_scenario(site_root, scenario):
    (Path(site_root) / "scenario.json").write_text(json.dumps(scenario), encoding="utf-8")


def train_calls(site_root):
    p = Path(site_root) / "train_calls.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pid_alive(pid):
    if not pid:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    h = k32.OpenProcess(0x1000, False, int(pid))
    if not h:
        return False
    code = wintypes.DWORD()
    try:
        ok = k32.GetExitCodeProcess(wintypes.HANDLE(h), ctypes.byref(code))
        return bool(ok) and code.value == 259
    finally:
        k32.CloseHandle(wintypes.HANDLE(h))


def make_bpe_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    corpus = []
    for i in range(40):
        corpus.append(f"[zh-my] source-{i} phrase {i % 7}\n")
        corpus.append(f"[my-zh] target-{i} other {i % 5}\n")
        corpus.append(f"translation token {i} extra words {i % 3}")
    raw = Tokenizer(models.BPE(unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=512, special_tokens=["[UNK]", "<pad>", "<eos>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]",
                                  pad_token="<pad>", eos_token="<eos>")
    tok.model_max_length = 256
    return tok


def write_tiny_student(root, family="qwen3"):
    from transformers import (HunYuanDenseV1Config, HunYuanDenseV1ForCausalLM,
                              Qwen3Config, Qwen3ForCausalLM)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tok = make_bpe_tokenizer()
    if family == "qwen3":
        cfg = Qwen3Config(vocab_size=tok.vocab_size + 8, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=8, max_position_embeddings=256, pad_token_id=1,
                          eos_token_id=tok.eos_token_id, use_cache=False, tie_word_embeddings=False)
        model = Qwen3ForCausalLM(cfg)
    elif family == "hunyuan_v1_dense":
        cfg = HunYuanDenseV1Config(vocab_size=tok.vocab_size + 8, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=8, max_position_embeddings=256, pad_token_id=1,
                                   bos_token_id=0, eos_token_id=tok.eos_token_id, tie_word_embeddings=False)
        model = HunYuanDenseV1ForCausalLM(cfg)
    else:
        raise ValueError(family)
    model.save_pretrained(root, safe_serialization=True)
    tok.save_pretrained(root)
    return root


def fit_rows():
    return [
        {"id": "r1", "group": "g1", "role": "FIT", "direction": "zh-my", "source": "source 0", "target": "y0"},
        {"id": "r2", "group": "g2", "role": "FIT", "direction": "zh-my", "source": "source 1", "target": "y1"},
    ]


def lf_eff(**overrides):
    base = {"rank": 4, "learning_rate": 1e-4, "max_steps": 2, "max_length": 64}
    return compile_effective_config(base, "cpu", backend="llama_factory",
                                    overrides={"seed": 0, **overrides})


class IsolatedPlanContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cls_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.model_dir = write_tiny_student(Path(cls._cls_tmp.name) / "qwen", "qwen3")

    @classmethod
    def tearDownClass(cls):
        cls._cls_tmp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.site = make_fake_lf_site(self.root / "site", "0.9.3")
        self.runtime = IsolatedRuntime(
            python_executable=sys.executable, version_pin="0.9.3", module_paths=[str(self.site)])
        self.attempt = self.root / "attempt"

    def bindings(self, **kw):
        b = {"model_path": str(self.model_dir), "template": "qwen3",
             "lora_target": "q_proj,v_proj", "rows": fit_rows()}
        b.update(kw)
        return b

    def test_pure_compile_argv_yaml_contract_seed_zero_and_no_fs_side_effects(self):
        eff = lf_eff(rank=8, dropout=0.1)
        before_env = dict(os.environ)
        os.environ["HF_TOKEN"] = "hf_AMBIENTSECRETTOKEN999999"
        os.environ["HTTP_PROXY"] = "http://user:pass@ambient-proxy:8080"
        try:
            p1 = compile_isolated_plan(eff, self.bindings(), runtime=self.runtime, attempt_dir=self.attempt)
        finally:
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("HTTP_PROXY", None)
            assert dict(os.environ) == before_env
        self.assertIsInstance(p1, IsolatedCommandPlan)
        self.assertFalse(self.attempt.exists(), "pure compile must never create attempt_dir")
        self.assertEqual(p1.argv, [sys.executable, "-s", "-m", "llamafactory.cli", "train", str(self.attempt / "llama-factory-sft.yaml")])
        self.assertEqual(p1.yaml["seed"], 0)
        self.assertEqual(p1.yaml["lora_rank"], 8)
        self.assertEqual(p1.yaml["lora_alpha"], 16)
        self.assertEqual(p1.yaml["lora_dropout"], 0.1)
        self.assertEqual(p1.yaml["cutoff_len"], 64)
        self.assertEqual(p1.yaml["stage"], "sft")
        self.assertTrue(p1.yaml["do_train"])
        self.assertEqual(p1.yaml["finetuning_type"], "lora")
        self.assertEqual(p1.yaml["lora_target"], "q_proj,v_proj")
        self.assertFalse(p1.yaml["trust_remote_code"])
        self.assertEqual(p1.yaml["val_size"], 0.0)
        self.assertFalse(p1.yaml["do_eval"])
        self.assertEqual(p1.yaml["eval_strategy"], "no")
        self.assertEqual(p1.yaml["report_to"], [])
        self.assertEqual(p1.yaml["per_device_train_batch_size"], 1)
        self.assertFalse(p1.runnable)
        self.assertFalse(p1.training_authorized)
        self.assertEqual(p1.evidence_class, "FIXTURE_MODULE_OVERRIDE")
        self.assertIn("PYTHONPATH", p1.env)
        self.assertNotIn("HF_TOKEN", p1.env)
        self.assertNotIn("HTTP_PROXY", p1.env)
        self.assertEqual(p1.env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(p1.env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(p1.yaml["output_dir"], os.path.join(str(self.attempt), "output"))
        self.assertIsInstance(IsolatedCommandPlan.from_dict(p1.to_dict()), IsolatedCommandPlan)
        self.assertEqual(IsolatedCommandPlan.from_dict(p1.to_dict()).plan_digest, p1.plan_digest)
        # Ambient secret/PATH env changes never enter deterministic plan or digest.
        p2 = compile_isolated_plan(eff.to_dict(), self.bindings(), runtime=self.runtime.to_dict(), attempt_dir=self.attempt)
        self.assertEqual(p1.plan_digest, p2.plan_digest)
        self.assertEqual(p1.yaml_text, p2.yaml_text)
        # Same config determinism.
        p3 = compile_isolated_plan(eff, self.bindings(), runtime=self.runtime, attempt_dir=self.attempt)
        self.assertEqual(p1.plan_digest, p3.plan_digest)

    def test_plan_and_config_tamper_rejected_without_launch(self):
        eff = lf_eff()
        plan = compile_isolated_plan(eff, self.bindings(), runtime=self.runtime, attempt_dir=self.attempt)
        d = plan.to_dict()
        d["yaml"] = dict(d["yaml"], learning_rate=0.999)
        # Mutating yaml without updating yaml_text/yaml_digest fails in __post_init__.
        with self.assertRaises(IsolatedBackendError):
            IsolatedCommandPlan.from_dict(d)

        d2 = plan.to_dict()
        d2["argv"] = [sys.executable, "train", plan.yaml_path, "--malicious"]
        with self.assertRaises(IsolatedBackendError):
            IsolatedCommandPlan.from_dict(d2)

        d3 = plan.to_dict()
        d3["version_pin"] = None  # plan_digest no longer matches runtime dict field? runtime also pinned:
        d3["runtime"] = dict(d3["runtime"], version_pin=None)
        with self.assertRaises(IsolatedBackendError) as ctx:
            IsolatedCommandPlan.from_dict(d3)
        self.assertIn(ctx.exception.code, ("PLAN_DIGEST_MISMATCH", "CONFIG_DEVIATION"))

        # EffectiveConfig identity tamper caught by from_dict digest check.
        raw_eff = eff.to_dict()
        raw_eff["parameters"] = dict(raw_eff["parameters"], max_steps=99)
        with self.assertRaises(Exception):
            compile_isolated_plan(raw_eff, self.bindings(), runtime=self.runtime, attempt_dir=self.attempt)
        self.assertFalse(self.attempt.exists())

    def test_bindings_validation_authority_locality_and_fit_only(self):
        eff = lf_eff()
        # Unknown binding key attempting to override Eff param or executable is rejected.
        for bad in ({"max_steps": 999}, {"learning_rate": 9.0}, {"python_executable": "evil"},
                    {"allow_launch": True}, {"command": "rm -rf"}, {"extra_yaml": {"template": "other"}}):
            with self.assertRaises(IsolatedBackendError):
                compile_isolated_plan(eff, self.bindings(**bad), runtime=self.runtime, attempt_dir=self.attempt)
        # Non-FIT inline rows rejected.
        for bad_row in (
            {"role": "DEV_SELECTION", "source": "a", "target": "b"},
            {"role": "RETENTION", "prompt": "a", "completion": "b"},
            {"data_role": "Test", "prompt": "a", "completion": "b"},
            {"split": "holdout", "prompt": "a", "completion": "b"},
        ):
            with self.assertRaises(IsolatedBackendError) as ctx:
                compile_isolated_plan(eff, self.bindings(rows=[bad_row]), runtime=self.runtime, attempt_dir=self.attempt)
            self.assertEqual(ctx.exception.code, "DATA_ROLE_NOT_TRAINABLE")
        # URL / UNC / shell wrapper bindings rejected without echoing embedded password.
        for bad_path in ("https://user:secretpass@example.com/model", "\\\\fileserver\\share\\m"):
            with self.assertRaises(IsolatedBackendError) as ctx:
                compile_isolated_plan(eff, self.bindings(model_path=bad_path), runtime=self.runtime, attempt_dir=self.attempt)
            self.assertNotIn("secretpass", str(ctx.exception))

        # Runtime argv string or wrapper exe rejected.
        with self.assertRaises(IsolatedBackendError):
            IsolatedRuntime(python_executable=sys.executable, version_pin="0.9.3", argv_prefix="python fake.py train")
        with self.assertRaises(IsolatedBackendError) as wctx:
            IsolatedRuntime(python_executable=sys.executable, version_pin="0.9.3",
                            cli_executable=str(self.root / "llamafactory-cli.cmd"))
        self.assertEqual(wctx.exception.code, "FORBIDDEN_EXECUTABLE_WRAPPER")
        with self.assertRaises(IsolatedBackendError):
            IsolatedRuntime(python_executable=sys.executable, version_pin=">=0.9,<1.0")
        with self.assertRaises(IsolatedBackendError):
            IsolatedRuntime(python_executable="python", version_pin="0.9.3")  # PATH lookup forbidden
        with self.assertRaises(IsolatedBackendError):
            IsolatedRuntime(python_executable=sys.executable, version_pin="0.9.3",
                            cli_executable=str(self.root / "cli.exe"), argv_prefix=[sys.executable])

        for bad_timeout in (0, -1, True, float("nan"), "30", 10**9):
            with self.assertRaises(IsolatedBackendError):
                compile_isolated_plan(eff, self.bindings(), runtime=self.runtime,
                                      attempt_dir=self.attempt, timeout_seconds=bad_timeout)

        # Non-llama_factory EffectiveConfig refused by this adapter (HF never touched).
        hf_eff = compile_effective_config({"rank": 4, "max_steps": 2}, "cpu", backend="native_trl_peft")
        self.assertEqual(hf_eff.backend, "native_trl_peft")
        with self.assertRaises(IsolatedBackendError) as hctx:
            compile_isolated_plan(hf_eff, self.bindings(), runtime=self.runtime, attempt_dir=self.attempt)
        self.assertEqual(hctx.exception.code, "BACKEND_MISMATCH")
        self.assertFalse(self.attempt.exists())

    def test_support_catalog_hy_mt_separate_and_all_default_menu_off(self):
        cat = isolated_backend_support_catalog()
        self.assertEqual(cat["general_sft"]["support_family"], "general_sft")
        self.assertEqual(cat["hy_mt"]["support_family"], "hy_mt")
        self.assertTrue(cat["hy_mt"]["listed_separately"])
        self.assertFalse(cat["hy_mt"]["llama_factory"]["enabled"])
        self.assertEqual(cat["hy_mt"]["llama_factory"]["code"], "HYMT_COMBINATION_UNVERIFIED")
        self.assertTrue(cat["hy_mt"]["llama_factory"]["unproven"])
        self.assertFalse(cat["hy_mt"]["native_hf_reference"]["executable_by_06f"])
        self.assertFalse(cat["general_sft"]["in_default_menu"])
        self.assertFalse(cat["general_sft"]["in_recommendations"])
        self.assertFalse(cat["general_sft"]["real_llama_factory_verified"])
        self.assertFalse(cat["hf_isolation"]["auto_registers_06a_handlers"])
        self.assertFalse(cat["hf_isolation"]["modifies_hf_config_compiler"])
        fmap = isolated_failure_mapping()
        codes = set()
        for row in fmap["mappings"].values():
            codes.update(row["codes"])
        for expected_code in (
            "CLI_MISSING", "NONZERO_EXIT", "RUN_CANCELLED", "RUN_TIMEOUT", "VERSION_LOCK_MISMATCH",
            "HYMT_COMBINATION_UNVERIFIED", "LLAMA_FACTORY_CONFIG_REJECTED", "PARAMETER_NOT_CONSUMED",
            "PARAMETER_CONSUMPTION_MISMATCH", "ARTIFACT_CONFIG_MISMATCH", "TRAINER_STEP_MISMATCH",
            "EXPLICIT_LAUNCH_REQUIRED",
        ):
            self.assertIn(expected_code, codes)


class IsolatedRuntimeExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cls_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._cls_root = Path(cls._cls_tmp.name)
        cls.qwen_dir = write_tiny_student(cls._cls_root / "qwen", "qwen3")
        cls.hunyuan_dir = write_tiny_student(cls._cls_root / "hunyuan", "hunyuan_v1_dense")
        cls.mistral_dir = cls._cls_root / "mistral_fake"
        shutil.copytree(cls.qwen_dir, cls.mistral_dir)
        mcfg = cls.mistral_dir / "config.json"
        cfg_obj = json.loads(mcfg.read_text(encoding="utf-8"))
        cfg_obj["model_type"] = "mistral"
        mcfg.write_text(json.dumps(cfg_obj), encoding="utf-8")
        cls._template_site = cls._cls_root / "template_site"
        make_fake_lf_site(cls._template_site, "0.9.3")

    @classmethod
    def tearDownClass(cls):
        cls._cls_tmp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.site = Path(self.root) / "site"
        shutil.copytree(self._template_site, self.site)
        self.attempt = self.root / "attempt"
        self._att_seq = 0

    def _fresh_attempt(self):
        self._att_seq += 1
        return self.root / f"attempt-{self._att_seq}"

    def runtime(self, *, pin="0.9.3", version_site="0.9.3", **kw):
        if version_site != "0.9.3":
            # Rewrite dist-info version for this test's isolated site.
            for old in self.site.glob("llamafactory-*.dist-info"):
                shutil.rmtree(old)
            di = self.site / f"llamafactory-{version_site}.dist-info"
            di.mkdir(parents=True, exist_ok=True)
            (di / "METADATA").write_text(f"Metadata-Version: 2.1\nName: llamafactory\nVersion: {version_site}\n", encoding="utf-8")
        args = {"python_executable": sys.executable, "version_pin": pin, "module_paths": [str(self.site)]}
        args.update(kw)
        return IsolatedRuntime(**args)

    def bindings(self, model=None, **kw):
        b = {"model_path": str(model or self.qwen_dir), "template": "qwen3",
             "lora_target": "q_proj,v_proj", "rows": fit_rows()}
        b.update(kw)
        return b

    def eff(self, **ov):
        return lf_eff(**ov)

    def run_backend(self, *, sc=None, eff=None, bindings=None, rt=None, allow_launch=True, attempt_dir=None, **kw):
        if sc is not None:
            set_scenario(self.site, sc)
        args = dict(timeout_seconds=kw.pop("timeout_seconds", 25.0),
                    probe_timeout_seconds=kw.pop("probe_timeout_seconds", 25.0))
        args.update(kw)
        att = attempt_dir if attempt_dir is not None else self._fresh_attempt()
        return execute_isolated_backend(
            eff or self.eff(), bindings or self.bindings(),
            runtime=rt or self.runtime(), attempt_dir=att,
            allow_launch=allow_launch, **args)

    def test_happy_path_controlled_argv_env_cwd_logs_results_and_receipt(self):
        rec = self.run_backend(sc={})
        self.assertEqual(rec.status, "SUCCEEDED", (rec.reason, rec.config_deviation, rec.logs["stderr"]["tail"][-600:]))
        self.assertEqual(rec.code, "OK")
        self.assertEqual(rec.failure_category, "NONE")
        self.assertEqual(rec.exit_code, 0)
        self.assertTrue(rec.launched)
        self.assertTrue(rec.consumption_verified and rec.prelaunch_config_verified and rec.config_verified)
        self.assertEqual(rec.evidence_class, "FIXTURE_MODULE_OVERRIDE")
        self.assertFalse(rec.runnable)
        self.assertFalse(rec.training_authorized)
        self.assertFalse(rec.holdout_read)
        self.assertFalse(rec.eval_observed)
        self.assertEqual(rec.adapter_version, LLAMA_FACTORY_ADAPTER_VERSION)
        self.assertEqual(rec.versions["llamafactory"], "0.9.3")
        self.assertTrue(rec.version_lock_verified)

        calls = train_calls(self.site)
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(call["argv"][-2:], ["train", rec.yaml_path])
        self.assertEqual(Path(call["argv"][0]).name, "cli.py")
        self.assertEqual(rec.argv, [sys.executable, "-s", "-m", "llamafactory.cli", "train", rec.yaml_path])
        self.assertEqual(call["cwd"], rec.cwd)
        self.assertEqual(Path(rec.cwd).parent, Path(rec.receipt_path).parent)
        self.assertEqual(Path(rec.cwd).name, "workdir")
        self.assertEqual(call["env"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(call["env"]["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(call["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(call["env"]["PYTHONPATH"], str(self.site))
        self.assertEqual(call["secret_keys"], [])

        self.assertEqual(rec.results["global_step"], 2)
        self.assertEqual(rec.results["expected_max_steps"], 2)
        self.assertTrue(rec.results["complete"])
        self.assertAlmostEqual(rec.results["train_loss"], 0.65)
        self.assertGreaterEqual(len(rec.results["loss_history"]), 1)
        self.assertEqual(rec.results["actual_tokens"], None, "supervised tokens unknown must stay None, never fabricated")
        self.assertEqual(rec.results["token_measure"], "SUPERVISED_TOKENS_NOT_REPORTED_BY_BACKEND")
        self.assertEqual(rec.results["input_tokens_seen"], 96)
        import hashlib as _hl
        self.assertEqual(rec.results["dataset_sha256"], _hl.sha256((Path(rec.receipt_path).parent / "dataset" / "fit_dataset.json").read_bytes()).hexdigest())
        self.assertEqual(len(rec.results["artifact_digest"]), 64)
        self.assertIsNotNone(rec.native_evidence_digest)
        self.assertEqual(rec.consumption_receipt["evidence_digest"], rec.native_evidence_digest)
        self.assertEqual(rec.consumption_receipt["config_digest"], rec.config_digest)
        self.assertEqual(rec.consumption_receipt["consumed_overrides"]["seed"], 0)
        # Parser pre-launch receipt also present and separate.
        self.assertIsNotNone(rec.parser_consumption)
        self.assertEqual(len(rec.probe_runs), 2)  # runtime_probe + config_inspect only; never train
        self.assertTrue(all(p["kind"] in ("runtime_probe", "config_inspect") for p in rec.probe_runs))

        # Private dataset_info contains ONLY our FIT entry pointing to private materialized file.
        att_dir = Path(rec.receipt_path).parent
        di = json.loads((att_dir / "dataset" / "dataset_info.json").read_text(encoding="utf-8"))
        self.assertEqual(list(di), ["xmodel_fit_sft"])
        mat = json.loads((att_dir / "dataset" / "fit_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(len(mat), len(fit_rows()))
        self.assertTrue(all(set(r) == {"instruction", "input", "output"} for r in mat))

        loaded = load_isolated_receipt(att_dir / "isolated-backend-receipt.json")
        self.assertEqual(loaded.receipt_digest, rec.receipt_digest)
        self.assertEqual(IsolatedBackendReceipt.from_dict(rec.to_dict()), rec)

        # Log cursor pagination with redaction and bounded limits.
        att_dir = Path(rec.receipt_path).parent
        p1 = read_isolated_logs(att_dir, stream="stdout", offset=0, limit=8)
        self.assertTrue(p1["exists"])
        p2 = read_isolated_logs(att_dir, stream="stdout", offset=p1["next_offset"], limit=1024)
        combined = p1["text"] + p2["text"]
        self.assertIn("training complete", combined)
        self.assertTrue(p2["eof"] or p2["next_offset"] >= p2["offset"])
        with self.assertRaises(IsolatedBackendError):
            read_isolated_logs(att_dir, stream="../../scenario", offset=0, limit=100)
        with self.assertRaises(IsolatedBackendError):
            read_isolated_logs(att_dir, stream="stdout", offset=-1, limit=100)

        # Fresh-only NEW_ATTEMPT_ONLY: rerunning into same attempt_dir refused, old receipt intact.
        with self.assertRaises(IsolatedBackendError) as ctx:
            execute_isolated_plan(
                IsolatedCommandPlan.from_dict(json.loads((att_dir / "isolated-command-plan.json").read_text(encoding="utf-8"))),
                allow_launch=True)
        self.assertEqual(ctx.exception.code, "ATTEMPT_ROOT_EXISTS")
        self.assertEqual(load_isolated_receipt(att_dir / "isolated-backend-receipt.json").status, "SUCCEEDED")

    def test_preflight_and_compile_never_train_and_default_allow_launch_blocks(self):
        eff = self.eff()
        b = self.bindings()
        rt = self.runtime()
        plan = compile_isolated_plan(eff, b, runtime=rt, attempt_dir=self.attempt)
        pf = preflight_isolated_plan(plan)
        self.assertEqual(pf["decision"], "READY", pf)
        self.assertTrue(pf["prelaunch_config_verified"])
        self.assertFalse(pf["training_launched"])
        self.assertFalse(pf["runnable"])
        self.assertFalse(pf["training_authorized"])
        self.assertTrue(pf["attempt_dir_untouched"])
        self.assertFalse(self.attempt.exists())
        self.assertEqual(train_calls(self.site), [])

        # Even on READY preflight, execute default allow_launch=False refuses to spawn training.
        rec = self.run_backend(allow_launch=False)
        self.assertEqual(rec.status, "BLOCKED")
        self.assertEqual(rec.code, "EXPLICIT_LAUNCH_REQUIRED")
        self.assertEqual(rec.failure_category, "LAUNCH_ADMISSION")
        self.assertFalse(rec.launched)
        self.assertIsNone(rec.exit_code)
        self.assertTrue(rec.prelaunch_config_verified)
        self.assertEqual(train_calls(self.site), [])
        self.assertEqual(load_isolated_receipt(Path(rec.receipt_path)).status, "BLOCKED")

        # allow_launch truthy non-bool (1) also refused.
        att2 = self.root / "att2"
        r2 = execute_isolated_backend(eff, b, runtime=rt, attempt_dir=att2, allow_launch=1)
        self.assertEqual(r2.status, "BLOCKED")
        self.assertEqual(r2.code, "EXPLICIT_LAUNCH_REQUIRED")
        self.assertEqual(train_calls(self.site), [])

    def test_cli_missing_variants_and_wrappers(self):
        eff = self.eff()
        b = self.bindings()

        # 1. Missing python executable path.
        rt_missing_py = self.runtime(python_executable=str(self.root / "no-such-python.exe"))
        rec = execute_isolated_backend(eff, b, runtime=rt_missing_py, attempt_dir=self.attempt, allow_launch=True)
        self.assertEqual((rec.status, rec.code, rec.failure_category), ("BLOCKED", "CLI_MISSING", "CLI_MISSING"))
        self.assertFalse(rec.launched)
        self.assertIsNone(rec.exit_code)
        self.assertEqual(rec.probe_runs, [])
        self.assertEqual(train_calls(self.site), [])

        # 2. Missing explicit cli_executable file (real python present).
        rt_missing_cli = self.runtime(cli_executable=str(self.root / "llamafactory-cli.exe"))
        rec2 = self.run_backend(rt=rt_missing_cli, bindings=b)
        self.assertEqual((rec2.status, rec2.code), ("BLOCKED", "CLI_MISSING"))
        self.assertEqual(rec2.results["preflight_details"]["missing_component"], "cli_executable")
        self.assertEqual(train_calls(self.site), [])

        # 3. Real python exists but llamafactory module is absent from module_paths dir (empty override dir).
        empty_dir = self.root / "empty_modules"
        empty_dir.mkdir()
        rt_no_lf = self.runtime(module_paths=[str(empty_dir)])
        rec3 = self.run_backend(rt=rt_no_lf)
        self.assertEqual((rec3.status, rec3.code, rec3.failure_category), ("BLOCKED", "CLI_MISSING", "CLI_MISSING"))
        self.assertFalse(rec3.launched)
        self.assertEqual(train_calls(self.site), [])
        self.assertEqual(rec3.results["preflight_details"]["missing_component"], "llamafactory_module")
        self.assertIsNone(rec3.versions["llamafactory"])
        # Runtime metadata probe itself succeeded (exit_code 0) and truthfully observed absence.
        self.assertEqual(rec3.probe_runs[0]["kind"], "runtime_probe")
        self.assertEqual(rec3.probe_runs[0]["exit_code"], 0)

        # 4. cli_executable = real python binary invoked as `<python> train yaml` exits code 2 -> NONZERO_EXIT.
        rt_py_as_cli = self.runtime(cli_executable=sys.executable)
        rec4 = self.run_backend(rt=rt_py_as_cli)
        self.assertEqual(rec4.status, "FAILED")
        self.assertEqual(rec4.code, "NONZERO_EXIT")
        self.assertEqual(rec4.failure_category, "NONZERO_EXIT")
        self.assertEqual(rec4.exit_code, 2)
        self.assertTrue(rec4.launched)
        self.assertEqual(rec4.argv, [sys.executable, "train", rec4.yaml_path])
        self.assertIn("train", rec4.logs["stderr"]["tail"])
        self.assertEqual(train_calls(self.site), [])

    def test_version_lock_pin_required_mismatch_transformers_and_lock_file(self):
        # Missing pin -> VERSION_LOCK_REQUIRED without probe/training.
        rt_no_pin = self.runtime(pin=None)
        r0 = self.run_backend(rt=rt_no_pin)
        self.assertEqual((r0.status, r0.code, r0.failure_category), ("BLOCKED", "VERSION_LOCK_REQUIRED", "VERSION_LOCK"))
        self.assertEqual(r0.probe_runs, [])
        self.assertFalse(r0.launched)

        # Installed version 0.9.3 vs pin 0.9.4.
        rt_wrong_pin = self.runtime(pin="0.9.4")
        r1 = self.run_backend(rt=rt_wrong_pin)
        self.assertEqual((r1.status, r1.code, r1.failure_category), ("BLOCKED", "VERSION_LOCK_MISMATCH", "VERSION_LOCK"))
        self.assertEqual(r1.results["preflight_details"]["expected"], "0.9.4")
        self.assertEqual(r1.results["preflight_details"]["observed"], "0.9.3")
        self.assertEqual(train_calls(self.site), [])
        self.assertFalse(r1.version_lock_verified)

        # Lock file entry pin mismatch and match.
        bad_lock = self.root / "bad.lock"
        bad_lock.write_text("llamafactory==0.9.2 \\\n", encoding="utf-8")
        r2 = self.run_backend(rt=self.runtime(lock_file=str(bad_lock)))
        self.assertEqual((r2.status, r2.code), ("BLOCKED", "VERSION_LOCK_MISMATCH"))
        self.assertEqual(train_calls(self.site), [])

        good_lock = self.root / "good.lock"
        good_lock.write_text("llamafactory==0.9.3 \\\n", encoding="utf-8")
        r3 = self.run_backend(rt=self.runtime(lock_file=str(good_lock)))
        self.assertEqual(r3.status, "SUCCEEDED", r3.reason)
        self.assertTrue(r3.version_lock_verified)
        self.assertEqual(len(r3.lock_file_sha256), 64)

        # Missing lock file.
        r4 = self.run_backend(rt=self.runtime(lock_file=str(self.root / "absent.lock")))
        self.assertEqual((r4.status, r4.code, r4.failure_category), ("BLOCKED", "VERSION_LOCK_FILE_MISSING", "VERSION_LOCK"))

        # transformers pin mismatch.
        r5 = self.run_backend(rt=self.runtime(expected_transformers_version="0.0.0-nonexistent"))
        self.assertEqual((r5.status, r5.code, r5.failure_category), ("BLOCKED", "VERSION_LOCK_MISMATCH", "VERSION_LOCK"))

    def test_config_deviation_failures_all_blocked_before_training(self):
        cases = [
            ("parser_error", {"parser_error": "Argument warmup_ratio is not supported by this parser"}, "LLAMA_FACTORY_CONFIG_REJECTED"),
            ("value_mismatch_seed0", {"parser_overrides": {"seed": 42}}, "PARAMETER_CONSUMPTION_MISMATCH"),
            ("value_mismatch_alpha", {"parser_overrides": {"lora_alpha": 16}}, "PARAMETER_CONSUMPTION_MISMATCH"),
            ("omitted_field", {"parser_omit_fields": ["warmup_ratio"]}, "PARAMETER_NOT_CONSUMED"),
            ("type_drift_int_to_float", {"parser_coerce_float": ["warmup_steps"]}, "PARAMETER_CONSUMPTION_MISMATCH"),
            ("batch_override", {"parser_overrides": {"per_device_train_batch_size": 8}}, "RUNTIME_BINDING_MISMATCH"),
            ("template_override", {"parser_overrides": {"template": "other_template"}}, "RUNTIME_BINDING_MISMATCH"),
            ("val_size_leak", {"parser_overrides": {"val_size": 0.1}}, "BACKEND_SAFETY_CONFIG_DEVIATION"),
            ("do_eval_enabled", {"parser_overrides": {"do_eval": True}}, "BACKEND_SAFETY_CONFIG_DEVIATION"),
            ("eval_strategy_enabled", {"parser_overrides": {"eval_strategy": "epoch"}}, "BACKEND_SAFETY_CONFIG_DEVIATION"),
            ("trust_remote_code_enabled", {"parser_overrides": {"trust_remote_code": True}}, "BACKEND_SAFETY_CONFIG_DEVIATION"),
            ("lora_target_rewrite", {"parser_overrides": {"lora_target": "q_proj"}}, "RUNTIME_BINDING_MISMATCH"),
        ]
        for name, sc, expected_code in cases:
            with self.subTest(case=name):
                site = make_fake_lf_site(self.root / name / "site", "0.9.3")
                set_scenario(site, sc)
                att = self.root / name / "attempt"
                rt = IsolatedRuntime(python_executable=sys.executable, version_pin="0.9.3", module_paths=[str(site)])
                rec = execute_isolated_backend(self.eff(), self.bindings(), runtime=rt, attempt_dir=att,
                                               allow_launch=True, timeout_seconds=25, probe_timeout_seconds=25)
                self.assertEqual(rec.status, "BLOCKED", (name, rec.code, rec.reason))
                self.assertEqual(rec.failure_category, "CONFIG_DEVIATION", (name, rec.config_deviation))
                self.assertEqual(rec.code, expected_code, (name, rec.code, rec.config_deviation))
                self.assertFalse(rec.launched)
                self.assertIsNone(rec.exit_code)
                self.assertFalse(rec.prelaunch_config_verified)
                self.assertFalse(rec.consumption_verified)
                self.assertFalse(rec.config_verified)
                self.assertIsNone(rec.parser_consumption, "failed parser check never emits consumption proof")
                self.assertEqual(train_calls(site), [])
                persisted = load_isolated_receipt(Path(att) / "isolated-backend-receipt.json")
                self.assertEqual(persisted.status, "BLOCKED")

    def test_dataset_file_digest_and_fit_role_rejection_before_training(self):
        ds_file = self.root / "fit.jsonl"
        ds_file.write_text("".join(json.dumps(r) + "\n" for r in fit_rows()), encoding="utf-8")
        b = self.bindings(rows=None, dataset_file=str(ds_file))
        # Remove rows key explicitly since bindings() merged kw rows=None with dataset_file.
        b = {"model_path": str(self.qwen_dir), "template": "qwen3", "lora_target": "q_proj,v_proj",
             "dataset_file": str(ds_file)}
        rec = self.run_backend(sc={}, bindings=b)
        self.assertEqual(rec.status, "SUCCEEDED", rec.reason)
        import hashlib as _hl2
        self.assertEqual(rec.results["dataset_sha256"], _hl2.sha256((Path(rec.receipt_path).parent / "dataset" / "fit_dataset.json").read_bytes()).hexdigest())
        calls_after_ok = len(train_calls(self.site))

        # Declared dataset_sha256 mismatch -> BLOCKED CONFIG_DEVIATION before launch.
        bad_sha = "0" * 64
        b2 = dict(b, dataset_sha256=bad_sha)
        att2 = self.root / "att_ds_sha"
        r2 = execute_isolated_backend(self.eff(), b2, runtime=self.runtime(), attempt_dir=att2, allow_launch=True)
        self.assertEqual((r2.status, r2.code, r2.failure_category), ("BLOCKED", "DATASET_DIGEST_MISMATCH", "CONFIG_DEVIATION"))
        self.assertFalse(r2.launched)
        self.assertEqual(len(train_calls(self.site)), calls_after_ok)

        # Non-FIT row inside dataset_file -> DATA_ROLE_NOT_TRAINABLE DATA_ADMISSION before launch.
        ds_bad = self.root / "dev_rows.jsonl"
        ds_bad.write_text(json.dumps({"role": "DEV_SELECTION", "prompt": "x", "completion": "y"}) + "\n", encoding="utf-8")
        b3 = dict(b, dataset_file=str(ds_bad))
        att3 = self.root / "att_ds_role"
        r3 = execute_isolated_backend(self.eff(), b3, runtime=self.runtime(), attempt_dir=att3, allow_launch=True)
        self.assertEqual((r3.status, r3.code, r3.failure_category), ("BLOCKED", "DATA_ROLE_NOT_TRAINABLE", "DATA_ADMISSION"))
        self.assertFalse(r3.launched)
        self.assertEqual(len(train_calls(self.site)), calls_after_ok)

    def test_postrun_deviation_and_result_readback_failures_preserve_exit_zero(self):
        cases = [
            ("yaml_mutated", {"mutate_yaml": True}, "YAML_MUTATED_DURING_RUN", "CONFIG_DEVIATION"),
            ("adapter_config_r", {"bad_adapter_config": True}, "ARTIFACT_CONFIG_MISMATCH", "CONFIG_DEVIATION"),
            ("step_mismatch", {"bad_step": True}, "TRAINER_STEP_MISMATCH", "RESULT_READBACK"),
            ("missing_artifact", {"drop_artifact": True}, "ARTIFACT_MISSING", "RESULT_READBACK"),
            ("nonfinite_loss", {"nonfinite_loss": True}, "NONFINITE_METRIC", "RESULT_READBACK"),
            ("unexpected_eval", {"eval_loss": True}, "UNEXPECTED_EVAL_OBSERVED", "RESULT_READBACK"),
        ]
        for name, sc, expected_code, expected_cat in cases:
            with self.subTest(case=name):
                site = make_fake_lf_site(self.root / name / "site", "0.9.3")
                set_scenario(site, sc)
                att = self.root / name / "attempt"
                rt = IsolatedRuntime(python_executable=sys.executable, version_pin="0.9.3", module_paths=[str(site)])
                rec = execute_isolated_backend(self.eff(), self.bindings(), runtime=rt, attempt_dir=att,
                                               allow_launch=True, timeout_seconds=25, probe_timeout_seconds=25)
                self.assertEqual(rec.status, "FAILED", (name, rec.code))
                self.assertEqual(rec.exit_code, 0, "child really exited 0; receipt preserves exit_code=0 while failing result/config gate")
                self.assertTrue(rec.launched)
                self.assertEqual(rec.code, expected_code)
                self.assertEqual(rec.failure_category, expected_cat)
                self.assertFalse(rec.consumption_verified)
                self.assertFalse(rec.config_verified)
                self.assertTrue(rec.prelaunch_config_verified)
                self.assertIsNone(rec.results.get("artifact_digest"))
                self.assertEqual(rec.eval_observed, expected_code == "UNEXPECTED_EVAL_OBSERVED")
                self.assertEqual(load_isolated_receipt(Path(att) / "isolated-backend-receipt.json").status, "FAILED")

    def test_nonzero_exit_code_log_redaction_and_partial_progress_readback(self):
        fake_token = "hf_Zx9y8w7v6u5t4s3r2q1p"
        fake_pw = "passw0rdSuperSecret99"
        stderr = f"Traceback OOM-like unrelated failure token={fake_token} api_key={fake_pw} https://user:{fake_pw}@host/repo"
        rec = self.run_backend(sc={"behavior": "exit_nonzero", "exit_code": 23, "stderr": stderr})
        self.assertEqual(rec.status, "FAILED")
        self.assertEqual(rec.code, "NONZERO_EXIT")
        self.assertEqual(rec.failure_category, "NONZERO_EXIT")
        self.assertEqual(rec.exit_code, 23)
        self.assertTrue(rec.launched)
        self.assertFalse(rec.consumption_verified)
        self.assertEqual(rec.results["global_step"], 1, "partial trainer_state progress read back on failure")
        self.assertTrue(rec.results["partial"])
        self.assertIsNone(rec.results["artifact_digest"])
        tail = rec.logs["stderr"]["tail"]
        self.assertNotIn(fake_token[3:], tail)
        self.assertNotIn(fake_pw, tail)
        self.assertIn("[REDACTED]", tail)
        # Receipt persisted on disk also redacted in tail; load verifies digest.
        loaded = load_isolated_receipt(Path(rec.receipt_path))
        self.assertNotIn(fake_pw, loaded.logs["stderr"]["tail"])
        self.assertEqual(loaded.exit_code, 23)

        # Tampering persisted receipt file is detected on load.
        rp = Path(rec.receipt_path)
        doc = json.loads(rp.read_text(encoding="utf-8"))
        doc["exit_code"] = 0
        rp.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(IsolatedBackendError) as ctx:
            load_isolated_receipt(rp)
        self.assertEqual(ctx.exception.code, "RECEIPT_DIGEST_MISMATCH")

        # Plan tamper detection via plan_digest.
        plan = compile_isolated_plan(self.eff(), self.bindings(), runtime=self.runtime(), attempt_dir=self.root / "tamper_plan")
        d = plan.to_dict()
        d["timeout_seconds"] = 1.0
        with self.assertRaises(IsolatedBackendError) as pctx:
            IsolatedCommandPlan.from_dict(d)
        self.assertEqual(pctx.exception.code, "PLAN_DIGEST_MISMATCH")

    def test_unverified_combinations_hy_mt_family_spoof_and_no_hf_impact(self):
        # Hy-MT on LLaMA-Factory hard-disabled even with allow_launch=True and working fixture CLI.
        hy_b = self.bindings(model=self.hunyuan_dir, template="hunyuan")
        r_hy = self.run_backend(sc={}, bindings=hy_b)
        self.assertEqual((r_hy.status, r_hy.code, r_hy.failure_category), ("BLOCKED", "HYMT_COMBINATION_UNVERIFIED", "COMBINATION_DISABLED"))
        self.assertEqual(r_hy.support["support_family"], "hy_mt")
        self.assertFalse(r_hy.support["enabled"])
        self.assertFalse(r_hy.launched)
        self.assertEqual(train_calls(self.site), [])
        self.assertEqual(r_hy.probe_runs, [], "disabled combinations never spawn subprocess probes")

        # Family spoof attempt: claim general_sft on actual hunyuan config.json.
        spoof_b = self.bindings(model=self.hunyuan_dir, model_family="general_sft")
        r_sp = self.run_backend(bindings=spoof_b)
        self.assertEqual(r_sp.status, "BLOCKED")
        self.assertEqual(r_sp.code, "MODEL_BINDING_MISMATCH")
        self.assertEqual(r_sp.failure_category, "CONFIG_DEVIATION")
        self.assertEqual(r_sp.support["support_family"], "hy_mt")
        self.assertFalse(r_sp.launched)
        self.assertEqual(train_calls(self.site), [])

        # expected_model_type spoof.
        r_sp2 = self.run_backend(bindings=self.bindings(model=self.hunyuan_dir, expected_model_type="qwen3"))
        self.assertEqual((r_sp2.status, r_sp2.code), ("BLOCKED", "MODEL_BINDING_MISMATCH"))
        self.assertEqual(train_calls(self.site), [])

        # Unknown general model_type not in allowlist -> disabled.
        r_unk = self.run_backend(bindings=self.bindings(model=self.mistral_dir))
        self.assertEqual((r_unk.status, r_unk.code, r_unk.failure_category), ("BLOCKED", "MODEL_FAMILY_UNVERIFIED", "COMBINATION_DISABLED"))
        self.assertEqual(train_calls(self.site), [])

        # Full-parameter SFT on LLaMA-Factory disabled.
        full_eff = compile_effective_config({"max_steps": 2, "adaptation_method": "full"}, "cpu",
                                            backend="llama_factory", overrides={"seed": 0})
        r_full = self.run_backend(eff=full_eff, bindings=self.bindings(lora_target="all"))
        self.assertEqual((r_full.status, r_full.code, r_full.failure_category), ("BLOCKED", "FULL_SFT_UNVERIFIED", "COMBINATION_DISABLED"))
        self.assertEqual(train_calls(self.site), [])

        # cuda BF16 on SM70 already rejected by 04B compile (not silently downgraded).
        with self.assertRaises(Exception):
            compile_effective_config({"rank": 4, "max_steps": 2, "dtype": "bfloat16"}, "V100", backend="llama_factory")

        # HF EffectiveConfig + native HF compiler unchanged by these attempts.
        hf_eff = compile_effective_config({"rank": 4, "max_steps": 2}, "cpu", backend="transformers_trl")
        self.assertEqual(hf_eff.backend, "transformers_trl")
        self.assertFalse(hf_eff.runnable)
        self.assertNotEqual(hf_eff.route, r_hy.route)

    def test_cancellation_during_training_kills_grandchildren_and_prelaunch_cancel_skips_spawn(self):
        site, att = self.site, self.attempt
        set_scenario(site, {"behavior": "sleep", "sleep_seconds": 30, "grandchild": True, "ignore_sigterm": True})
        ev = threading.Event()

        def cancel_after_marker():
            marker = site / "started.marker"
            for _ in range(200):
                if marker.is_file():
                    break
                time.sleep(0.05)
            self.assertTrue(marker.is_file())
            time.sleep(0.4)  # allow grandchild to spawn and write pid
            ev.set()

        th = threading.Thread(target=cancel_after_marker)
        th.start()
        t0 = time.monotonic()
        rec = execute_isolated_backend(self.eff(), self.bindings(), runtime=self.runtime(), attempt_dir=att,
                                       allow_launch=True, cancel_event=ev, timeout_seconds=60,
                                       probe_timeout_seconds=20, terminate_grace_seconds=0.6)
        elapsed = time.monotonic() - t0
        th.join(timeout=10)
        self.assertLess(elapsed, 20, f"cancel took too long: {elapsed:.2f}s (30s sleep should be interrupted)")
        self.assertEqual((rec.status, rec.code, rec.failure_category), ("CANCELLED", "RUN_CANCELLED", "CANCELLED"))
        self.assertTrue(rec.cancel_requested)
        self.assertFalse(rec.timed_out)
        self.assertTrue(rec.launched)
        self.assertIsInstance(rec.exit_code, int)
        self.assertFalse(_pid_alive(rec.pid), "training leader pid must be reaped/dead after cancel")
        gpid_file = site / "grandchild.pid"
        self.assertTrue(gpid_file.is_file(), "grandchild pid marker expected before cancel")
        gpid = int(gpid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 5
        while _pid_alive(gpid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(_pid_alive(gpid), f"grandchild {gpid} survived process-tree cancellation")
        loaded = load_isolated_receipt(Path(att) / "isolated-backend-receipt.json")
        self.assertEqual(loaded.status, "CANCELLED")
        self.assertEqual(loaded.code, "RUN_CANCELLED")

        # Pre-set cancel before execute: no probe or training child spawned at all.
        ev2 = threading.Event()
        ev2.set()
        att2 = self.root / "cancel_pre_attempt"
        r_pre = execute_isolated_backend(self.eff(), self.bindings(), runtime=self.runtime(), attempt_dir=att2,
                                         allow_launch=True, cancel_event=ev2, timeout_seconds=30)
        self.assertEqual((r_pre.status, r_pre.code, r_pre.failure_category), ("CANCELLED", "RUN_CANCELLED", "CANCELLED"))
        self.assertFalse(r_pre.launched)
        self.assertIsNone(r_pre.exit_code)
        self.assertEqual(r_pre.probe_runs, [])
        self.assertEqual(len(train_calls(site)), 1, "only first cancelled run reached train; pre-cancelled run did not")

    def test_timeout_kills_tree_distinct_from_user_cancel(self):
        set_scenario(self.site, {"behavior": "sleep", "sleep_seconds": 30, "grandchild": True})
        t0 = time.monotonic()
        rec = execute_isolated_backend(self.eff(), self.bindings(), runtime=self.runtime(), attempt_dir=self.attempt,
                                       allow_launch=True, timeout_seconds=2.0, probe_timeout_seconds=20,
                                       terminate_grace_seconds=0.5, poll_interval=0.05)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 25)
        self.assertEqual((rec.status, rec.code, rec.failure_category), ("FAILED", "RUN_TIMEOUT", "TIMEOUT"))
        self.assertTrue(rec.timed_out)
        self.assertFalse(rec.cancel_requested)
        self.assertTrue(rec.launched)
        self.assertIsInstance(rec.exit_code, int)
        gpid = int((self.site / "grandchild.pid").read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 5
        while _pid_alive(gpid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(_pid_alive(gpid), "grandchild must not survive training timeout")

    def test_log_limit_guard_kills_noisy_child(self):
        set_scenario(self.site, {"behavior": "big_logs"})
        rec = execute_isolated_backend(self.eff(), self.bindings(), runtime=self.runtime(), attempt_dir=self.attempt,
                                       allow_launch=True, timeout_seconds=30, probe_timeout_seconds=20,
                                       max_log_bytes=65536, poll_interval=0.03)
        self.assertEqual((rec.status, rec.code, rec.failure_category), ("FAILED", "LOG_LIMIT_EXCEEDED", "RESOURCE"))
        self.assertTrue(rec.launched)
        self.assertGreater(rec.logs["stderr"]["bytes"], 65536)

    def test_workdir_module_shadowing_guard_blocks_spawn(self):
        eff, b, rt = self.eff(), self.bindings(), self.runtime()
        attempt_abs = str(self.attempt)

        def check_cb():
            # Non-module marker file cannot shadow imports in running probe children.
            wdir = Path(attempt_abs) / "workdir"
            if wdir.is_dir():
                (wdir / "planted-marker.txt").write_text("planted\n", encoding="utf-8")
            return False

        rec = execute_isolated_backend(
            eff, b, runtime=rt, attempt_dir=self.attempt, allow_launch=True,
            check=check_cb, timeout_seconds=25, probe_timeout_seconds=20)
        self.assertEqual(rec.status, "BLOCKED")
        self.assertEqual(rec.code, "WORKDIR_NOT_EMPTY")
        self.assertEqual(rec.failure_category, "LAUNCH_ADMISSION")
        self.assertFalse(rec.launched)
        self.assertEqual(train_calls(self.site), [])

    def test_worker_check_callback_dag_cancel_and_state_conflict_reraise_after_cleanup(self):
        # Case 1: DagRunCancelled raised from check during training -> re-raised, receipt CANCELLED on disk.
        set_scenario(self.site, {"behavior": "sleep", "sleep_seconds": 30, "grandchild": False})
        marker = self.site / "started.marker"
        seen = {"raised": False}

        def cancel_check():
            if marker.is_file() and not seen["raised"]:
                # Ensure training has entered sleep (marker written before sleep).
                seen["raised"] = True
                raise DagRunCancelled("cancel requested via ctx.check")

        with self.assertRaises(DagRunCancelled):
            execute_isolated_backend(self.eff(), self.bindings(), runtime=self.runtime(), attempt_dir=self.attempt,
                                     allow_launch=True, check=cancel_check, timeout_seconds=30, probe_timeout_seconds=20)
        rp = Path(self.attempt) / "isolated-backend-receipt.json"
        loaded = load_isolated_receipt(rp)
        self.assertEqual(loaded.status, "CANCELLED")
        self.assertEqual(loaded.code, "RUN_CANCELLED")
        self.assertTrue(loaded.launched)
        self.assertFalse(_pid_alive(loaded.pid))
        self.assertIsInstance(loaded.exit_code, int)

        # Case 2: StateConflict (lease/owner loss) during training -> re-raised unmodified, receipt persisted.
        att2 = self.root / "attempt_state_conflict"
        set_scenario(self.site, {"behavior": "sleep", "sleep_seconds": 30, "grandchild": False})
        marker2 = self.site / "started.marker"
        marker2.unlink(missing_ok=True)
        seen2 = {"raised": False}

        def lease_check():
            if marker2.is_file() and not seen2["raised"]:
                seen2["raised"] = True
                raise StateConflict("simulated lease generation lost")

        with self.assertRaises(StateConflict):
            execute_isolated_backend(self.eff(), self.bindings(), runtime=self.runtime(), attempt_dir=att2,
                                     allow_launch=True, check=lease_check, timeout_seconds=30, probe_timeout_seconds=20)
        loaded2 = load_isolated_receipt(Path(att2) / "isolated-backend-receipt.json")
        self.assertEqual(loaded2.status, "FAILED")
        self.assertEqual(loaded2.code, "WORKER_CHECK_ABORTED")
        self.assertEqual(loaded2.failure_category, "WORKER_CHECK")
        self.assertTrue(loaded2.launched)
        self.assertFalse(_pid_alive(loaded2.pid))

    def test_worker_request_boundary_and_adapter_object_and_preflight_sdk(self):
        req = {
            "effective_config": self.eff().to_dict(), "bindings": self.bindings(),
            "runtime": self.runtime().to_dict(), "attempt_dir": str(self.attempt),
            "allow_launch": True, "timeout_seconds": 25, "probe_timeout_seconds": 25,
        }
        d = execute_isolated_worker_request(req)
        self.assertEqual(d["status"], "SUCCEEDED", d.get("reason"))
        self.assertEqual(d["exit_code"], 0)
        # Unknown field rejected.
        with self.assertRaises(IsolatedBackendError):
            execute_isolated_worker_request(dict(req, shell="bash"))
        # allow_launch omitted defaults to False -> BLOCKED no training.
        att2 = self.root / "att_no_flag"
        r2 = execute_isolated_worker_request(dict(req, attempt_dir=str(att2), allow_launch=False))
        self.assertEqual(r2["status"], "BLOCKED")

        adapter = IsolatedLLaMAFactoryAdapter(self.runtime())
        plan = adapter.compile(self.eff(), self.bindings(), attempt_dir=self.root / "oo_attempt",
                               timeout_seconds=25, probe_timeout_seconds=25)
        pf = adapter.preflight(plan)
        self.assertEqual(pf["decision"], "READY")
        rec = adapter.execute(plan, allow_launch=True)
        self.assertEqual(rec.status, "SUCCEEDED")
        # Passing timeout override on an already-bound plan is explicitly refused, never ignored.
        with self.assertRaises(IsolatedBackendError):
            adapter.execute(plan, allow_launch=True, timeout_seconds=10)
        # Passing EffectiveConfig directly compiles and executes with timeout kw forwarded cleanly.
        rec_direct = adapter.execute(self.eff(), self.bindings(), attempt_dir=self.root / "oo_direct",
                                     allow_launch=True, timeout_seconds=25, probe_timeout_seconds=25)
        self.assertEqual(rec_direct.status, "SUCCEEDED")

    def test_p2_missing_digests_fail_closed_and_deleted_digest_cannot_hide_tamper(self):
        rec = self.run_backend(sc={})
        self.assertEqual(rec.status, "SUCCEEDED")
        rp = Path(rec.receipt_path)
        valid_doc = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(load_isolated_receipt(rp).status, "SUCCEEDED")
        self.assertEqual(IsolatedBackendReceipt.from_dict(valid_doc).status, "SUCCEEDED")

        # Reviewer exploit shape: delete receipt_digest and tamper metrics while keeping status SUCCEEDED.
        stripped = json.loads(json.dumps(valid_doc))
        stripped.pop("receipt_digest")
        stripped["results"]["train_loss"] = 999.0
        stripped["results"]["loss_history"][0]["loss"] = 999.0
        self.assertEqual(stripped["status"], "SUCCEEDED")

        bad_files = []
        f_missing = self.root / "receipt-missing-digest.json"
        f_missing.write_text(json.dumps(stripped), encoding="utf-8")
        bad_files.append(f_missing)

        d_null = dict(stripped, receipt_digest=None)
        f_null = self.root / "receipt-null-digest.json"
        f_null.write_text(json.dumps(d_null), encoding="utf-8")
        bad_files.append(f_null)

        d_empty = dict(stripped, receipt_digest="")
        f_empty = self.root / "receipt-empty-digest.json"
        f_empty.write_text(json.dumps(d_empty), encoding="utf-8")
        bad_files.append(f_empty)

        for path in bad_files:
            with self.assertRaises(IsolatedBackendError) as ctx:
                load_isolated_receipt(path)
            self.assertEqual(ctx.exception.code, "RECEIPT_DIGEST_MISSING", path.name)
            with self.assertRaises(IsolatedBackendError) as ctx2:
                IsolatedBackendReceipt.from_dict(json.loads(path.read_text(encoding="utf-8")))
            self.assertEqual(ctx2.exception.code, "RECEIPT_DIGEST_MISSING")

        # Untampered body missing receipt_digest also fails closed (not just tampered ones).
        clean_missing = dict(valid_doc)
        clean_missing.pop("receipt_digest")
        with self.assertRaises(IsolatedBackendError) as clean_ctx:
            IsolatedBackendReceipt.from_dict(clean_missing)
        self.assertEqual(clean_ctx.exception.code, "RECEIPT_DIGEST_MISSING")

        # Present but wrong digest remains a MISMATCH (distinct code).
        wrong_d = dict(stripped, receipt_digest="0" * 64)
        with self.assertRaises(IsolatedBackendError) as mm_ctx:
            IsolatedBackendReceipt.from_dict(wrong_d)
        self.assertEqual(mm_ctx.exception.code, "RECEIPT_DIGEST_MISMATCH")

        # Plan side: plan_digest missing/null/empty -> PLAN_DIGEST_MISSING, even before execution.
        plan = compile_isolated_plan(self.eff(), self.bindings(), runtime=self.runtime(),
                                     attempt_dir=self.root / "plan_digest_check_attempt")
        pd = plan.to_dict()
        pd.pop("plan_digest")
        pd["timeout_seconds"] = 1.25  # tamper plan alongside missing digest
        with self.assertRaises(IsolatedBackendError) as p1:
            IsolatedCommandPlan.from_dict(pd)
        self.assertEqual(p1.exception.code, "PLAN_DIGEST_MISSING")
        for bad_val in (None, ""):
            d_bad = dict(pd, plan_digest=bad_val)
            with self.assertRaises(IsolatedBackendError) as p_bad:
                IsolatedCommandPlan.from_dict(d_bad)
            self.assertEqual(p_bad.exception.code, "PLAN_DIGEST_MISSING")
        with self.assertRaises(IsolatedBackendError) as clean_p:
            IsolatedCommandPlan.from_dict({k: v for k, v in plan.to_dict().items() if k != "plan_digest"})
        self.assertEqual(clean_p.exception.code, "PLAN_DIGEST_MISSING")

        calls_before = len(train_calls(self.site))
        with self.assertRaises(IsolatedBackendError) as ex_plan:
            execute_isolated_plan(pd, allow_launch=True)
        self.assertEqual(ex_plan.exception.code, "PLAN_DIGEST_MISSING")
        self.assertEqual(len(train_calls(self.site)), calls_before)
        self.assertFalse(os.path.lexists(pd["attempt_dir"]), "missing plan_digest must fail before creating attempt_dir")

    def test_p2_parser_flat_four_safety_keys_required_for_ready_and_succeeded(self):
        from xmodel_ext.adapters.training.llama_factory import _verify_parser_flat

        four_keys = ("val_size", "do_eval", "eval_strategy", "trust_remote_code")
        eff = self.eff()
        b = self.bindings()

        # End-to-end preflight and execute must never reach READY or SUCCEEDED if any key omitted.
        for idx, key in enumerate(four_keys):
            with self.subTest(omitted_key=key):
                site = make_fake_lf_site(self.root / f"omit4-{idx}" / "site", "0.9.3")
                set_scenario(site, {"parser_omit_fields": [key]})
                rt = IsolatedRuntime(python_executable=sys.executable, version_pin="0.9.3",
                                     module_paths=[str(site)])
                plan_att = self.root / f"omit4-{idx}" / "pf_attempt"
                plan = compile_isolated_plan(eff, b, runtime=rt, attempt_dir=plan_att,
                                             timeout_seconds=25, probe_timeout_seconds=25)
                pf = preflight_isolated_plan(plan)
                self.assertEqual(pf["decision"], "BLOCKED")
                self.assertEqual(pf["code"], "BACKEND_SAFETY_CONFIG_DEVIATION")
                self.assertEqual(pf["failure_category"], "CONFIG_DEVIATION")
                self.assertFalse(pf["prelaunch_config_verified"])
                self.assertFalse(pf["training_launched"])
                self.assertFalse(plan_att.exists())

                att = self.root / f"omit4-{idx}" / "exec_attempt"
                rec = execute_isolated_backend(eff, b, runtime=rt, attempt_dir=att, allow_launch=True,
                                               timeout_seconds=25, probe_timeout_seconds=25)
                self.assertEqual(rec.status, "BLOCKED")
                self.assertEqual(rec.code, "BACKEND_SAFETY_CONFIG_DEVIATION")
                self.assertEqual(rec.failure_category, "CONFIG_DEVIATION")
                self.assertFalse(rec.launched)
                self.assertIsNone(rec.exit_code)
                self.assertFalse(rec.prelaunch_config_verified)
                self.assertFalse(rec.consumption_verified)
                self.assertIn(key, rec.config_deviation.get("missing_keys", []))
                self.assertEqual(train_calls(site), [], "missing safety key must never spawn training")
                self.assertEqual(load_isolated_receipt(Path(rec.receipt_path)).status, "BLOCKED")

        # Pure validator check applicable to all evidence classes including RUNTIME_ENVIRONMENT.
        flat_valid = {}
        for name in eff.parameters:
            flat_valid.update(eff.trace[name]["target_values"])
        flat_valid.update({
            "do_train": True, "use_cpu": True, "stage": "sft", "finetuning_type": "lora",
            "per_device_train_batch_size": 1, "template": "qwen3", "dataset": "xmodel_fit_sft",
            "model_name_or_path": str(self.qwen_dir), "lora_target": "q_proj,v_proj",
            "trust_remote_code": False, "do_eval": False, "val_size": 0.0,
            "eval_strategy": "no", "load_best_model_at_end": False,
        })
        good_rcpt, good_block = _verify_parser_flat(eff, LLaMAFactoryBindings.from_dict(b), dict(flat_valid), {})
        self.assertIsNotNone(good_rcpt)
        self.assertIsNone(good_block)

        bad_values = {"val_size": 0.25, "do_eval": True, "eval_strategy": "epoch", "trust_remote_code": True}
        for key in four_keys:
            missing_map = {k: v for k, v in flat_valid.items() if k != key}
            rcpt_m, block_m = _verify_parser_flat(eff, LLaMAFactoryBindings.from_dict(b), missing_map, {})
            self.assertIsNone(rcpt_m, f"missing {key} cannot yield parser consumption receipt")
            self.assertEqual(block_m["decision"], "BLOCKED")
            self.assertEqual(block_m["code"], "BACKEND_SAFETY_CONFIG_DEVIATION")
            self.assertIn(key, block_m["details"]["missing_keys"])

            bad_map = dict(flat_valid, **{key: bad_values[key]})
            rcpt_v, block_v = _verify_parser_flat(eff, LLaMAFactoryBindings.from_dict(b), bad_map, {})
            self.assertIsNone(rcpt_v)
            self.assertEqual(block_v["decision"], "BLOCKED")
            self.assertEqual(block_v["code"], "BACKEND_SAFETY_CONFIG_DEVIATION")
            self.assertEqual(block_v["failure_category"], "CONFIG_DEVIATION")

    def test_p3_spawn_model_toctou_log_hash_bound_and_mapping_dedup(self):
        import hashlib
        from xmodel_ext.adapters.training.llama_factory import MAX_LOG_HASH_BYTES, _log_descriptor

        # 1) Failure mapping codes: no duplicates within or across rows, DATASET_DIGEST_MISMATCH once.
        mappings = isolated_failure_mapping()["mappings"]
        all_codes = [c for row in mappings.values() for c in row["codes"]]
        self.assertEqual(len(all_codes), len(set(all_codes)), "failure mapping codes must be globally unique")
        self.assertEqual(sum(row["codes"].count("DATASET_DIGEST_MISMATCH") for row in mappings.values()), 1)
        self.assertIn("MODEL_MUTATED_BEFORE_SPAWN", mappings["MODEL_ADMISSION"]["codes"])
        self.assertEqual(mappings["MODEL_ADMISSION"]["failure_category"], "MODEL_ADMISSION")

        # 2) Bounded log hash IO: small file FULL_FILE, large file bounded head+tail with explicit scope.
        log_path = self.root / "bounded_test.log"
        raw = bytes((i % 251) for i in range(4096))
        log_path.write_bytes(raw)
        desc = _log_descriptor(log_path, max_hash_bytes=1024)
        self.assertEqual(desc["bytes"], 4096)
        self.assertEqual(desc["hashed_bytes"], 1024)
        self.assertEqual(desc["hash_scope"], "BOUNDED_HEAD_TAIL_SHA256")
        self.assertEqual(desc["sha256"], hashlib.sha256(raw[:512] + raw[-512:]).hexdigest())

        small_desc = _log_descriptor(log_path)  # default bound 16 MiB covers 4 KiB fully
        self.assertLess(4096, MAX_LOG_HASH_BYTES)
        self.assertEqual(small_desc["hash_scope"], "FULL_FILE")
        self.assertEqual(small_desc["hashed_bytes"], 4096)
        self.assertEqual(small_desc["sha256"], hashlib.sha256(raw).hexdigest())
        with self.assertRaises(IsolatedBackendError):
            _log_descriptor(log_path, max_hash_bytes=0)

        # 3) Model directory pre-spawn TOCTOU recheck: mutate model config after preflight report,
        # right at the last pre-spawn check() call -> BLOCKED before training spawn.
        mut_model = self.root / "mut_model_qwen"
        shutil.copytree(self.qwen_dir, mut_model)
        cfg_file = mut_model / "config.json"
        before_bytes = cfg_file.read_bytes()
        att = self.root / "toctou_attempt"
        set_scenario(self.site, {})
        state = {"mutated": False}

        def mutate_after_preflight():
            if (att / "isolated-preflight.json").is_file() and not state["mutated"]:
                cfg_file.write_bytes(before_bytes + b"\n")
                state["mutated"] = True
            return False

        rec = execute_isolated_backend(
            self.eff(), self.bindings(model=mut_model), runtime=self.runtime(), attempt_dir=att,
            allow_launch=True, check=mutate_after_preflight, timeout_seconds=25, probe_timeout_seconds=25)
        self.assertTrue(state["mutated"], "test callback must have executed post-preflight model mutation")
        self.assertEqual(rec.status, "BLOCKED")
        self.assertEqual(rec.code, "MODEL_MUTATED_BEFORE_SPAWN")
        self.assertEqual(rec.failure_category, "MODEL_ADMISSION")
        self.assertFalse(rec.launched)
        self.assertIsNone(rec.exit_code)
        self.assertFalse(rec.consumption_verified)
        self.assertEqual(train_calls(self.site), [], "model mutated after preflight must never launch training")
        self.assertEqual(load_isolated_receipt(Path(rec.receipt_path)).status, "BLOCKED")
