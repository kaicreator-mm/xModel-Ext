"""R6 04A MethodRevision and Preset contracts -> ranged, conflict-aware form schema.

Pure contracts: no network, GitHub, filesystem, subprocess, torch or execution.
Method catalog inclusion, source citation and Chat draft confirmation never grant
execution or training authority. Unknown/missing implementations emit explicit
adaptation requirements and stay non-runnable.
"""
from dataclasses import dataclass, field as dc_field
from math import isfinite
import re

from .legacy import ContractError, canonical, digest, loads, require
from . import method_pool
from .recipe import (CAPABILITIES, FieldError, ID, check_value, intersect_ranges,
                     numeric, parameter_diff, parameter_range, recipe_parameter_bindings)

VERSION = "method-config-schema-v1"
SCHEMA = "xmodel.r6.method-config-schema.v1"
DRAFT_SCHEMA = "xmodel.r6.method-draft.v1"
SCHEMA_VERSION = 1

DIMENSIONS = ("objective", "update", "loading", "optimization", "schedule", "sampling", "compression", "backend")
DIMENSION_LABELS = {
    "objective": "目标",
    "update": "更新",
    "loading": "加载",
    "optimization": "优化",
    "schedule": "调度",
    "sampling": "采样",
    "compression": "压缩",
    "backend": "后端",
}

SUPPORT_LEVELS = (
    "NATIVE_RECIPE_MAPPED",
    "NATIVE_ADAPTER_UNMAPPED",
    "NATIVE_PROBE_ONLY",
    "BACKEND_ADAPTER_REQUIRED",
    "RESEARCH_CONDITION",
    "ADAPTATION_REQUIRED",
)
_SUPPORT_META = (
    ("NATIVE_RECIPE_MAPPED", "原生适配与 Recipe 映射已声明", 5, "ADAPTER_AND_CAPABILITY",
     "blue", "已有原生适配器与现有 Recipe v1 能力映射；仍须绑定资源、完成预检/准入并由用户显式启动。"),
    ("NATIVE_ADAPTER_UNMAPPED", "有原生适配但未接入 Recipe 路由", 4, "ADAPTER_UNMAPPED",
     "cyan", "仓内存在对应原生适配器/规范，但未声明为该方法可直接消费的 Recipe v1 执行路由。"),
    ("NATIVE_PROBE_ONLY", "仅有原生有界探针见证", 3, "NATIVE_PROBE",
     "gold", "仅有有界 CPU/线性/组件级原生探针代码，不等于整模型训练或部署路线已适配。"),
    ("BACKEND_ADAPTER_REQUIRED", "仅收录算法与候选后端（缺实现）", 2, "CANDIDATE_ONLY",
     "orange", "目录收录了算法名称和候选后端，但当前仓内缺少该方法的原生实现或后端消费证明。"),
    ("RESEARCH_CONDITION", "研究条件保留", 1, "RESEARCH_CONDITION",
     "purple", "奖励可信度、结构搜索、超低位等研究条件保留方法；不因 R6 收录自动开放。"),
    ("ADAPTATION_REQUIRED", "外部方法未适配", 0, "MISSING_IMPLEMENTATION",
     "red", "外部论文/名称/GitHub 草案方法未绑定平台原生实现，必须完成适配后才能进入模板执行编译。"),
)
SUPPORT_LEVEL_INFO = {
    key: {"support_level": key, "label": label, "rank": rank, "native_implementation": impl,
          "color": color, "description": desc, "runnable": False, "native_verified": False,
          "executable_by_default": False}
    for key, label, rank, impl, color, desc in _SUPPORT_META
}

SOURCE_KINDS = ("paper", "github", "name", "catalog", "manual")

# Mirrors ChatStore._FORBIDDEN_DRAFT_KEYS; proposal payloads must never carry them.
_FORBIDDEN_AUTHORITY_KEYS = frozenset(
    {"execute", "autostart", "training_authorized", "runnable", "run_id", "command", "shell"})
_CHAT_REF_KINDS = frozenset({"objective", "model", "dataset", "template", "plan", "environment", "run"})
_CHAT_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}(?:v\d+)?\Z")
_DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\Z")
_GIT_REF = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]{0,127}\Z")

BACKENDS = {
    "native_trl_peft": {
        "label": "原生 TRL/PEFT CPU 适配器", "device_options": ["cpu"],
        "packages": ["transformers", "trl", "peft"],
        "source": "adapters/training/native.py run_bounded_native; adapters/training/efficient.py; adapters/training/full_sft.py",
        "note": "仓内原生 CPU SFT/LoRA 路由（use_cpu=True / CPU 设备检查）",
    },
    "native_transformers": {
        "label": "原生 Transformers Trainer CPU 适配器", "device_options": ["cpu"],
        "packages": ["transformers"],
        "source": "adapters/distillation/token_kd.py; adapters/training/corpus.py",
        "note": "原生离线 Trainer 路由（CPU 固定精度）",
    },
    "native_torch_ao": {
        "label": "原生 PyTorch AO 量化/探针适配", "device_options": ["cpu"],
        "packages": ["torch"],
        "source": "adapters/quantization/ptq.py; adapters/quantization/mixed.py; adapters/quantization/advanced.py",
        "note": "依赖 CPU 量化后端（部分实现限定 x86 引擎）与特定模型结构",
    },
    "native_custom": {
        "label": "原生自定义结构/统计适配", "device_options": ["cpu"],
        "packages": ["torch"],
        "source": "adapters/pruning/importance.py; adapters/pruning/physical.py; adapters/pruning/recovery.py",
        "note": "原生 Qwen 结构映射与物理重建，限定模型类型与 FP32 CPU",
    },
    "transformers_trl": {
        "label": "Hugging Face Transformers / TRL 候选后端", "device_options": ["cpu", "cuda"],
        "packages": ["transformers", "trl", "peft"],
        "source": "contracts/method_pool.py backend_candidate; README 算法收录不等于后端适配",
        "note": "候选外部后端；具体方法的 Trainer/Config 参数消费须逐项适配证明",
    },
    "peft_bitsandbytes": {
        "label": "PEFT + bitsandbytes NF4/INT8 后端", "device_options": ["cuda"],
        "packages": ["peft", "bitsandbytes", "transformers"],
        "source": "adapters/training/efficient.py qlora_preflight (bitsandbytes, NF4 compute capability >= 6.0, VRAM)",
        "note": "NF4 4-bit 加载依赖 bitsandbytes 与满足基线的 CUDA 计算能力；内核与反向支持未验证",
    },
    "trl_distillation": {
        "label": "TRL DistillationTrainer 后端", "device_options": ["cpu", "cuda"],
        "packages": ["trl", "transformers"],
        "source": "adapters/distillation/advanced.py train_gkd_cpu (TRL DistillationConfig)",
        "note": "on-policy 蒸馏后端；GKD 原生探针固定 kd_weight=1.0、top_p=1.0、top_k=0",
    },
    "modelopt": {
        "label": "NVIDIA ModelOpt 候选后端", "device_options": ["cpu", "cuda"],
        "packages": ["nvidia-modelopt"],
        "source": "contracts/method_pool.py backend_candidate; quantization/backends.py 包名清单",
        "note": "候选剪枝/量化后端；模块映射、校准与导出格式需适配",
    },
    "llm_compressor": {
        "label": "LLM Compressor 候选后端", "device_options": ["cpu", "cuda"],
        "packages": ["llmcompressor"],
        "source": "contracts/method_pool.py backend_candidate; quantization/backends.py 包名 llmcompressor",
        "note": "候选 GPTQ/AWQ/SmoothQuant 等压缩后端；配方与重载运行时需适配",
    },
    "llama_cpp": {
        "label": "llama.cpp GGUF 候选后端", "device_options": ["cpu", "cuda"],
        "packages": [], "binaries": ["llama-quantize", "llama-cli"],
        "source": "adapters/quantization/backends.py backend_matrix llama_quantize/llama_cli; probe_gguf",
        "note": "GGUF 容器/格式候选；probe_gguf 仅为小张量打包回读探针，不代表模型量化路线可用",
    },
    "autoround": {
        "label": "AutoRound 候选后端", "device_options": ["cpu", "cuda"],
        "packages": ["auto-round"],
        "source": "adapters/quantization/advanced.py CONTRACTS autoround; backends.py auto-round",
        "note": "候选低比特舍入优化后端；原生舍入优化器契约尚未适配",
    },
    "research_composition": {
        "label": "Recipe 组合 / 研究候选（无单一执行后端）", "device_options": ["cpu", "cuda"],
        "packages": [],
        "source": "contracts/method_pool.py Recipe composition / research candidate",
        "note": "仅可作为多步骤模板组合线索，缺少已绑定的方法执行适配器",
    },
    "unadapted_external": {
        "label": "未适配外部实现（论文/仓库线索）", "device_options": ["cpu", "cuda"],
        "packages": [],
        "source": "R6 L3 04A 异常: 仅收录不能执行，缺实现输出适配需求",
        "note": "外部代码/论文方法尚未经过许可、隔离、接口与数值回执适配",
    },
}

# Format bit sets mirrored from adapters/quantization/backends.py backend_matrix() formats
# (static data only: schema digests must not depend on local installed packages or PATH).
_FORMAT_BITS = {"safetensors": (4, 8, 16, 32), "gguf": (4, 8), "packed_int8": (8,)}


def _check_json(value, label="value", depth=0):
    require(depth <= 24, label + ": nesting too deep")
    if value is None or type(value) is bool or type(value) is int:
        return
    if type(value) is float:
        require(isfinite(value), label + ": non-finite float rejected")
        return
    if type(value) is str:
        require(len(value) <= 20000, label + ": string too long")
        return
    if type(value) in (list, tuple):
        require(len(value) <= 256, label + ": list too long")
        for i, item in enumerate(value):
            _check_json(item, label, depth + 1)
        return
    if type(value) is dict:
        require(len(value) <= 256, label + ": dict too large")
        for k, v in value.items():
            require(type(k) is str and len(k) <= 128, label + ": dict keys must be bounded strings")
            _check_json(v, label, depth + 1)
        return
    raise ContractError(label + ": unsupported non-JSON value type")


def _copy(value, label="value"):
    _check_json(value, label)
    raw = canonical(value)
    require(len(raw) <= 2 * 1024 * 1024, label + ": payload too large")
    return loads(raw.decode("utf-8"))


def _check_no_authority(value, label="proposal"):
    if type(value) is dict:
        bad = sorted(set(value).intersection(_FORBIDDEN_AUTHORITY_KEYS))
        if bad:
            raise FieldError(label + "." + bad[0], "draft contains forbidden execution authority field",
                             None, code="FORBIDDEN_AUTHORITY_KEY", allowed=None)
        for v in value.values():
            _check_no_authority(v, label)
    elif type(value) in (list, tuple):
        for v in value:
            _check_no_authority(v, label)


def _project_id(value):
    require(type(value) is str and 0 < len(value.strip()) <= 128 and value == value.strip()
            and "/" not in value and "\\" not in value, "invalid project_id")
    return value


def _identifier(value, label="identifier"):
    require(type(value) is str and ID.fullmatch(value) is not None, "invalid " + label)
    return value


def _hex64(value):
    return type(value) is str and _HEX64.fullmatch(value) is not None


def _is_num(value):
    return type(value) in (int, float) and isfinite(value)


# ---------------------------------------------------------------------------
# Source descriptors (offline parsed; never fetched or verified over network)
# ---------------------------------------------------------------------------

_SOURCE_CORE_KEYS = ("kind", "locator", "title", "identifier", "url", "repository", "ref", "origin",
                     "retrieved", "content_verified", "verified", "code_repository_only",
                     "excerpt", "excerpt_digest", "notes")


def _source_digest_core(norm):
    body = {k: norm[k] for k in _SOURCE_CORE_KEYS}
    return digest(body)


def _normalize_source(raw, *, default_origin="USER_INPUT"):
    require(type(raw) is dict, "source record must be an object")
    kind = raw.get("kind")
    require(kind in SOURCE_KINDS, "unsupported source kind")
    locator = raw.get("locator")
    require(type(locator) is str and 0 < len(locator.strip()) <= 500, "source locator required")
    url = raw.get("url")
    if url is not None:
        require(type(url) is str and (url.startswith("https://") or url.startswith("http://")),
                "source url must be http(s)")
        require("@" not in url.split("/", 3)[2], "source url must not contain credentials")
    excerpt = raw.get("excerpt")
    if excerpt is not None:
        require(type(excerpt) is str, "source excerpt must be string")
        excerpt = excerpt[:2000]
    ref = raw.get("ref")
    if ref is not None:
        require(type(ref) is str and _GIT_REF.fullmatch(ref) is not None and ".." not in ref,
                "invalid source git ref")
    origin = raw.get("origin") if type(raw.get("origin")) is str and raw.get("origin") else default_origin
    norm = {
        "kind": kind,
        "locator": locator.strip(),
        "title": raw.get("title") if type(raw.get("title")) is str else "",
        "identifier": raw.get("identifier") if type(raw.get("identifier")) is str else None,
        "url": url,
        "repository": raw.get("repository") if type(raw.get("repository")) is str else None,
        "ref": ref,
        "origin": origin,
        "retrieved": False,
        "content_verified": False,
        "verified": False,
        "code_repository_only": True if kind == "github" else bool(raw.get("code_repository_only", False)),
        "excerpt": excerpt,
        "excerpt_digest": digest({"excerpt": excerpt}) if excerpt else None,
        "notes": raw.get("notes") if type(raw.get("notes")) is str else "",
    }
    d = _source_digest_core(norm)
    norm["digest"] = d
    norm["source_id"] = "src_" + d[:16]
    return norm


def _parse_github(text, *, title="", ref=None, notes="GitHub 代码仓仅作来源线索，未联网抓取；代码仓不等于模型权重或后端适配"):
    s = text.strip()
    require("@" not in s.split("github.com", 1)[0][-20:] or s.startswith("git@github.com:"),
            "source url must not contain credentials")
    repo_path = None
    m = re.match(r"^(?:https?://)?(?:www\.)?github\.com/([^/\s?#]+)/([^/\s?#]+)(.*)$", s, re.I)
    if m:
        owner, repo, tail = m.group(1), m.group(2), m.group(3)
    else:
        m2 = re.match(r"^git@github\.com:([^/\s]+)/([^/\s]+?)(?:\.git)?$", s, re.I)
        if m2:
            owner, repo, tail = m2.group(1), m2.group(2), ""
        elif re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9_.-]+", s):
            owner, repo, tail = s.split("/", 1)[0], s.split("/", 1)[1], ""
        else:
            raise ContractError("invalid GitHub repository reference (expected owner/repo)")
    require(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})", owner) is not None, "invalid GitHub owner")
    repo = re.sub(r"\.git$", "", repo)
    require(repo not in ("", ".", "..") and re.fullmatch(r"[A-Za-z0-9_.-]+", repo) is not None,
            "invalid GitHub repo name")
    if ref is None and tail:
        parts = [p for p in tail.split("/") if p]
        if len(parts) >= 2 and parts[0] in {"tree", "commit"}:
            ref = parts[1]
    if ref is not None:
        require(_GIT_REF.fullmatch(ref) is not None and ".." not in ref, "invalid GitHub ref")
    repository = owner + "/" + repo
    return _normalize_source({
        "kind": "github", "locator": "github:" + repository, "repository": repository,
        "identifier": repository, "url": "https://github.com/" + repository, "ref": ref,
        "title": title, "notes": notes,
    }, default_origin="USER_INPUT")


def _parse_paper_id_or_url(text, *, title="", excerpt=None):
    s = text.strip()
    low = s.lower()
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", s, re.I)
    arxiv = None
    if m:
        arxiv = m.group(1)
    elif low.startswith("arxiv:") and _ARXIV_ID.fullmatch(s.split(":", 1)[1].strip()):
        arxiv = s.split(":", 1)[1].strip()
    elif _ARXIV_ID.fullmatch(s):
        arxiv = s
    if arxiv:
        return _normalize_source({
            "kind": "paper", "locator": "arXiv:" + arxiv, "identifier": arxiv,
            "url": "https://arxiv.org/abs/" + arxiv, "title": title, "excerpt": excerpt,
            "notes": "本地解析 arXiv 标识，未联网抓取摘要或正文；标识存在不等于来源内容已核验",
        })
    doi = None
    md = re.match(r"^https?://(?:dx\.)?doi\.org/(.+)$", s, re.I)
    if md:
        doi = md.group(1)
    elif low.startswith("doi:"):
        doi = s.split(":", 1)[1].strip()
    elif _DOI.fullmatch(s):
        doi = s
    if doi:
        require(_DOI.fullmatch(doi) is not None, "invalid DOI")
        return _normalize_source({
            "kind": "paper", "locator": "doi:" + doi, "identifier": doi,
            "url": "https://doi.org/" + doi, "title": title, "excerpt": excerpt,
            "notes": "本地解析 DOI，未联网核验论文元数据或内容",
        })
    return None


def _parse_source(source, *, text=None, title=None):
    extra_title = (title or "").strip() if title is not None else ""
    if isinstance(source, str):
        s = source.strip()
        require(0 < len(s) <= 20000, "source text required and bounded")
        low = s.lower()
        for bad_scheme in ("javascript:", "file:", "data:", "vbscript:", "ftp:"):
            require(not low.startswith(bad_scheme), "unsafe or unsupported source scheme")
        if "://" in s:
            require(s.lower().startswith(("http://", "https://")) or low.startswith("git@"),
                    "unsupported URL scheme in source")
            if s.lower().startswith("http"):
                require("@" not in s.split("/", 3)[2], "source URL must not embed credentials")
        src = None
        if "github.com" in low:
            src = _parse_github(s, title=extra_title)
        else:
            src = _parse_paper_id_or_url(s, title=extra_title, excerpt=text)
            if src is None and low.startswith(("http://", "https://")):
                src = _normalize_source({
                    "kind": "paper", "locator": s, "url": s if s.startswith("http") else "https://" + s,
                    "title": extra_title, "excerpt": text,
                    "notes": "外部论文/页面 URL 线索，平台未联网抓取或核验内容",
                })
            elif src is None and text is not None:
                src = _normalize_source({
                    "kind": "paper", "locator": s[:80], "title": extra_title, "excerpt": text,
                    "notes": "用户提供的名称加文本摘录来源，未联网核验",
                })
            elif src is None:
                kind = "paper" if (len(s) > 120 or "\n" in s or len(s.split()) > 20) else "name"
                src = _normalize_source({
                    "kind": kind, "locator": s[:200], "title": extra_title or (s if kind == "name" else ""),
                    "excerpt": s if kind == "paper" else None,
                    "notes": "用户输入名称" if kind == "name" else "用户粘贴的论文/摘要文本摘录，未联网核验",
                })
        hint_text = "\n".join(x for x in (src.get("repository") or "", s if not s.startswith("http") else "",
                                           extra_title, text or "") if x)
        return src, hint_text

    if type(source) is dict:
        kind = source.get("kind")
        if kind == "repo":
            kind = "github"
        if kind is None:
            kind = "github" if ("repo" in source or "repository" in source) else ("name" if "name" in source else "paper")
        require(kind in {"paper", "github", "name"}, "unsupported source kind")
        st = source.get("title") if type(source.get("title")) is str else extra_title
        st = extra_title or st or ""
        raw_text = source.get("text") if type(source.get("text")) is str else None
        if kind == "github":
            candidate = source.get("url") or source.get("repo") or source.get("repository") or source.get("locator")
            require(type(candidate) is str and bool(candidate.strip()), "github source requires repo or url")
            ref = source.get("ref") if source.get("ref") is not None else source.get("revision")
            if ref is not None:
                require(type(ref) is str, "github ref must be string")
            src = _parse_github(candidate, title=st, ref=ref)
            if raw_text:
                src = _normalize_source({**src, "excerpt": raw_text})
            hint_text = "\n".join(x for x in (src.get("repository") or "", st, raw_text or "",
                                               text or "") if x)
            return src, hint_text
        if kind == "name":
            name = source.get("name") or source.get("value") or source.get("locator") or raw_text
            require(type(name) is str and 0 < len(name.strip()) <= 200, "name source requires non-empty name")
            src = _normalize_source({
                "kind": "name", "locator": name.strip(), "title": st or name.strip(),
                "excerpt": raw_text, "notes": source.get("notes") or "用户输入的方法名称",
            })
            return src, "\n".join(x for x in (name, st, raw_text or "", text or "") if x)

        # paper dict
        url = source.get("url")
        arxiv = source.get("arxiv")
        doi = source.get("doi")
        candidate = None
        if type(arxiv) is str and arxiv.strip():
            candidate = "arXiv:" + arxiv.strip()
        elif type(doi) is str and doi.strip():
            candidate = "doi:" + doi.strip()
        elif type(url) is str and url.strip():
            candidate = url.strip()
            require(candidate.lower().startswith(("http://", "https://")), "paper url must be http(s)")
            require("@" not in candidate.split("/", 3)[2], "paper url must not contain credentials")
        elif type(source.get("locator")) is str:
            candidate = source["locator"]
        if candidate:
            parsed = _parse_paper_id_or_url(candidate, title=st, excerpt=text or raw_text)
            if parsed is None:
                if "github.com" in candidate.lower():
                    raise ContractError("paper source url must not be a GitHub repository (use kind=github)")
                parsed = _normalize_source({
                    "kind": "paper", "locator": candidate[:300],
                    "url": candidate if candidate.lower().startswith("http") else None,
                    "title": st, "excerpt": text or raw_text,
                    "notes": source.get("notes") or "用户声明的论文来源，未联网抓取或核验内容",
                })
            src = parsed
        else:
            body = raw_text or (source.get("value") if type(source.get("value")) is str else None)
            require((st or body) and (st or body).strip(), "paper source requires title, text, arxiv, doi or url")
            src = _normalize_source({
                "kind": "paper", "locator": (st or body).strip()[:80], "title": st,
                "excerpt": body or text, "notes": source.get("notes") or "用户提供的论文标题/摘录，未联网核验",
            })
        if text and not src.get("excerpt"):
            src = _normalize_source({**src, "excerpt": text})
        hint_text = "\n".join(x for x in (st, arxiv or "", doi or "", raw_text or "", text or "") if x)
        return src, hint_text

    raise ContractError("source must be a string or source object")


# ---------------------------------------------------------------------------
# Method alias matching and explicit text parameter hints (no LLM/network needed)
# ---------------------------------------------------------------------------

_CATALOG_ALIASES = (
    ("qlora", r"(?<![a-z0-9_])qlora(?:_sft)?(?![a-z0-9_])"),
    ("full_sft", r"full_sft|full[- ]sft|全参数微调|全量微调|全参数训练"),
    ("selective_training", r"selective_training|selective (?:sft|training)|选择性参数训练"),
    ("dora", r"(?<![a-z0-9_])dora(?![a-z0-9_])"),
    ("adalora", r"(?<![a-z0-9_])adalora(?![a-z0-9_])"),
    ("gptq", r"(?<![a-z0-9_])gptq(?![a-z0-9_])"),
    ("awq", r"(?<![a-z0-9_])awq(?![a-z0-9_])"),
    ("smoothquant", r"smoothquant"),
    ("autoround", r"auto[-_ ]?round"),
    ("rtn", r"(?<![a-z0-9_])rtn(?![a-z0-9_])"),
    ("int8_ptq", r"int8[_ -]?ptq|动态\s*int8"),
    ("int4_ptq", r"int4[_ -]?ptq"),
    ("gguf_q8", r"gguf[_ -]?q8"),
    ("gguf_q4", r"gguf[_ -]?q4"),
    ("dpo", r"(?<![a-z0-9_])dpo(?![a-z0-9_])"),
    ("orpo", r"(?<![a-z0-9_])orpo(?![a-z0-9_])"),
    ("grpo", r"(?<![a-z0-9_])grpo(?![a-z0-9_])"),
    ("gkd", r"(?<![a-z0-9_])gkd(?![a-z0-9_])"),
    ("logits_kd", r"logits_kd|logits kd|token[_ -]?kd"),
    ("response_kd", r"response[_ -]kd|响应蒸馏"),
    ("sequence_kd", r"sequence[_ -]kd|序列级蒸馏"),
    ("explanation_kd", r"explanation[_ -]kd|解释蒸馏"),
    ("lora_sft", r"lora[_ -]?sft|(?<![a-z0-9_])lora(?![a-z0-9_])"),
    ("dapt", r"(?<![a-z0-9_])dapt(?![a-z0-9_])"),
    ("tapt", r"(?<![a-z0-9_])tapt(?![a-z0-9_])"),
    ("expert_prune", r"expert[_ -]prun|专家剪枝"),
    ("layer_prune", r"layer[_ -]prun|层剪枝|深度剪枝"),
    ("ffn_prune", r"ffn[_ -]prun|ffn 剪枝"),
    ("head_prune", r"head[_ -]prun|注意力头剪枝"),
)

_AMBIGUOUS_HINTS = (
    ("蒸馏", ("response_kd", "sequence_kd", "logits_kd"), "输入提到蒸馏但未指明蒸馏方式（response / sequence / logits）"),
    ("distillation", ("response_kd", "sequence_kd", "logits_kd"), "input mentions distillation without a specific KD variant"),
    ("量化", ("int8_ptq", "gptq", "awq", "rtn"), "输入提到量化但未指明具体量化方法"),
    ("gguf", ("gguf_q8", "gguf_q4"), "GGUF 格式需指定目标量化档位（如 Q8 / Q4）"),
    ("剪枝", ("layer_prune", "ffn_prune", "importance"), "输入提到剪枝但未指明具体剪枝粒度"),
    ("pruning", ("layer_prune", "ffn_prune", "importance"), "input mentions pruning without a specific method"),
)


def _match_catalog(hint_text):
    low = hint_text.lower()
    matched = []
    for method_id, pattern in _CATALOG_ALIASES:
        if re.search(pattern, low):
            matched.append(method_id)
    # QLoRA papers naturally mention "LoRA rank"; QLoRA identity dominates generic LoRA.
    if "qlora" in matched and "lora_sft" in matched and method_id_qlora_context(hint_text):
        matched.remove("lora_sft")
    # DoRA/AdaLoRA etc. do not collide via regex; distinct strong matches -> ambiguous candidates.
    if len(matched) == 1:
        mid = matched[0]
        return mid, [mid], "按名称/文本关键词匹配目录方法 " + mid + "；仅为候选引用，来源内容未核验"
    if len(matched) > 1:
        ordered = list(dict.fromkeys(matched))
        return None, ordered, "文本同时命中多个方法候选 " + "、".join(ordered) + "；请确认目标方法后再绑定"
    for needle, candidates, hint in _AMBIGUOUS_HINTS:
        if needle in low or needle in hint_text:
            return None, list(candidates), hint
    return None, [], "未唯一匹配本地方法目录：已生成外部方法草案（缺实现，需适配），或从候选列表手动选择"


def method_id_qlora_context(hint_text):
    return bool(re.search(r"(?<![a-z0-9_])qlora(?:_sft)?(?![a-z0-9_])", hint_text.lower()))


def _slug_id(text, material):
    base = re.sub(r"[^a-z0-9]+", "_", (text or "method").lower()).strip("_")
    base = re.sub(r"^[^a-z]+", "", base) or "method"
    suffix = digest(material)[:8]
    return (base[:55] + "_" + suffix)[:64]


def _extract_parameter_hints(text, catalog_id):
    hints, sources = {}, {}
    rules = []
    m_rank = re.search(r"(?:\brank\b\s*[:=]?\s*(?:r\s*=\s*)?|\br\s*=\s*)\s*(\d{1,6})", text, re.I)
    if m_rank:
        hints["rank"] = int(m_rank.group(1))
        sources["rank"] = m_rank.group(0)
    m_lr = re.search(r"\b(?:learning[ _]rate|lr)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", text, re.I)
    if m_lr:
        val = float(m_lr.group(1))
        if isfinite(val):
            hints["learning_rate"] = val
            sources["learning_rate"] = m_lr.group(0)
    m_steps = re.search(r"\bmax_steps\s*[:=]?\s*(\d{1,8})", text, re.I)
    if m_steps:
        hints["max_steps"] = int(m_steps.group(1))
        sources["max_steps"] = m_steps.group(0)
    if catalog_id == "qlora" or (catalog_id is None and re.search(r"\b(?:lora|qlora)\b", text, re.I)):
        if re.search(r"(?<![a-z0-9])nf4(?![a-z0-9])", text, re.I):
            hints["load_quantization"] = "nf4"
            sources["load_quantization"] = "NF4"
    return hints, sources


# ---------------------------------------------------------------------------
# 8-dimension parameter space (目标、更新、加载、优化、调度、采样、压缩、后端)
# ---------------------------------------------------------------------------

ADAPTATION_OPTIONS = ("full", "lora", "qlora", "dora", "adalora", "selective", "token_embedding",
                      "adapter_composition", "none")
OBJECTIVE_OPTIONS = ("sft", "distillation", "preference", "reward_optimization", "pruning", "quantization")
TEACHER_SOURCE_OPTIONS = ("none", "local", "deepseek-flash", "other_hosted")
DTYPE_OPTIONS = ("float32", "float16", "bfloat16")
LOAD_QUANT_OPTIONS = ("none", "nf4", "int8")
SCHEDULER_OPTIONS = ("linear", "cosine", "constant", "cosine_with_restarts")

_OPTION_LABELS = {
    "training_objective": {"sft": "监督微调 (SFT)", "distillation": "知识蒸馏", "preference": "偏好优化",
                           "reward_optimization": "奖励优化", "pruning": "结构化剪枝", "quantization": "量化压缩"},
    "teacher_output": {"none": "无教师输出", "responses": "教师回答文本", "verified_explanations": "已验证解释",
                       "logits": "教师 logits", "hidden_states": "教师隐状态"},
    "adaptation_method": {"full": "全参数更新", "lora": "LoRA", "qlora": "QLoRA", "dora": "DoRA",
                          "adalora": "AdaLoRA", "selective": "选择性参数更新", "token_embedding": "仅词嵌入",
                          "adapter_composition": "适配器组合", "none": "无梯度参数更新"},
    "dtype": {"float32": "FP32 (float32)", "float16": "FP16 (float16)", "bfloat16": "BF16 (bfloat16)"},
    "load_quantization": {"none": "不量化加载", "nf4": "NF4 4-bit 加载", "int8": "INT8 8-bit 加载"},
    "optimizer": {"adamw_torch": "AdamW (PyTorch)", "adamw_8bit": "AdamW 8-bit (bitsandbytes)"},
    "lr_scheduler_type": {k: k for k in SCHEDULER_OPTIONS},
    "backend": {k: v["label"] for k, v in BACKENDS.items()},
    "teacher_source": {"none": "无教师", "local": "本地教师模型", "deepseek-flash": "DeepSeek Flash（托管）",
                       "other_hosted": "其他托管教师"},
    "device": {"cpu": "CPU", "cuda": "CUDA GPU"},
    "target_format": {"safetensors": "safetensors", "gguf": "GGUF", "packed_int8": "packed_int8",
                      "custom_packed": "自定义打包格式（需适配）"},
}

_ADAPTER_VALUES = ["lora", "qlora", "dora", "adalora"]
_ADAPTER_RULE = {"field": "adaptation_method", "in": _ADAPTER_VALUES}


def _make_field(name, dimension, label, type_, default, *, minimum=None, maximum=None,
                exclusiveMinimum=None, native_bounds=None, options=None, pattern=None,
                editable=True, native_consumed=False, native_parameter=None, source="",
                reason="", applicable_when=None, widget=None, value_rule=None):
    range_spec = None
    if type_ in ("integer", "number"):
        raw = {"type": type_}
        if minimum is not None:
            raw["minimum"] = minimum
        if maximum is not None:
            raw["maximum"] = maximum
        if exclusiveMinimum is not None:
            raw["exclusiveMinimum"] = exclusiveMinimum
        range_spec = parameter_range(raw, native_bounds or ())
        check_value(default, range_spec)
    elif type_ == "string" and options:
        range_spec = {"type": "string", "options": list(options)}
        check_val = default in options
        require(check_val, "default outside options for " + name)
    else:
        range_spec = {"type": type_}
    if widget is None:
        if type_ in ("integer", "number"):
            widget = "InputNumber"
        elif type_ == "boolean":
            widget = "Switch"
        elif options is not None:
            widget = "Select"
        else:
            widget = "Input"
    spec = {
        "name": name, "field": name, "label": label, "dimension": dimension, "type": type_,
        "default": default, "range": range_spec, "required": False,
        "editable": editable, "read_only": not editable,
        "options": list(options) if options is not None else None,
        "option_labels": dict(_OPTION_LABELS.get(name, {})) if options is not None else {},
        "pattern": pattern, "widget": widget,
        "native_consumed": native_consumed, "native_parameter": native_parameter,
        "recipe_wired": False, "in_recipe_schema": False, "native_wired": False,
        "source": source, "default_source": source, "reason": reason,
        "applicable_when": applicable_when, "value_rule": value_rule,
    }
    if range_spec:
        for b in ("minimum", "maximum", "exclusiveMinimum"):
            if b in range_spec:
                spec[b] = range_spec[b]
    return spec


def _build_field_specs():
    out = {}

    def add(*args, **kwargs):
        s = _make_field(*args, **kwargs)
        out[s["name"]] = s

    add("training_objective", "objective", "训练目标", "string", "sft",
        options=OBJECTIVE_OPTIONS, editable=True,
        source="contracts/studio.py _method_profile training_objective; Recipe objective=domain_specialization",
        reason="训练方式目标决定数据角色与阶段组合；Recipe v1 图中固定为 domain_specialization")
    add("teacher_output", "objective", "教师监督输出", "string", "none",
        options=("none", *method_pool.TEACHER_OUTPUTS), editable=False,
        source="method_pool.MethodDefinition.teacher_output; TEACHER_OUTPUTS",
        reason="教师输出类型由方法定义固定，改变监督信号等价于更换方法")

    add("adaptation_method", "update", "参数更新方式", "string", "lora",
        options=ADAPTATION_OPTIONS, editable=True,
        source="adapters/training/efficient.py EfficientSFTSpec; full_sft.py FullSFTSpec; advanced.py DoRA",
        reason="决定全参、LoRA、QLoRA 等参数更新空间；与加载量化和 Recipe 训练能力联动")
    add("rank", "update", "LoRA 秩 (rank)", "integer", 8, minimum=1, maximum=64,
        native_bounds=("rank",), native_consumed=True, native_parameter="rank",
        source="method_pool.PARAMETERS.rank; recipe.NATIVE_BOUNDS.rank; LoraConfig(r=spec.rank)",
        reason="Recipe v1 training.lora_sft 原生参数与 EfficientSFTSpec.rank 边界 1..64",
        applicable_when=_ADAPTER_RULE)
    add("alpha", "update", "LoRA alpha（原生派生）", "integer", 16, minimum=1, maximum=128,
        editable=False, native_consumed=True, native_parameter="lora_alpha",
        source=method_pool.lora_unwired_parameters()["alpha"]["source"],
        reason="原生 LoraConfig(lora_alpha=2*rank) 固定派生；不可作为独立 Recipe v1 参数覆盖",
        applicable_when=_ADAPTER_RULE, value_rule="2 * rank")
    add("dropout", "update", "LoRA dropout（原生固定）", "number", 0.0, minimum=0.0, maximum=1.0,
        editable=False, native_consumed=True, native_parameter="lora_dropout",
        source=method_pool.lora_unwired_parameters()["dropout"]["source"],
        reason="原生 LoraConfig(lora_dropout=0.0) 固定，不通过 Recipe v1 覆盖",
        applicable_when=_ADAPTER_RULE)
    add("target_modules", "update", "LoRA 目标模块候选后缀", "list[string]",
        method_pool.lora_unwired_parameters()["target_modules"]["default"],
        editable=False, native_consumed=True, native_parameter="target_modules",
        source=method_pool.lora_unwired_parameters()["target_modules"]["source"],
        reason="候选后缀在计划时与学生线性模块精确求交，非 Recipe v1 参数",
        applicable_when=_ADAPTER_RULE)

    add("dtype", "loading", "计算精度 (dtype)", "string", "float32", options=DTYPE_OPTIONS,
        editable=True, native_consumed=True, native_parameter="dtype",
        source="adapters/training/native.py run_bounded_native(dtype='float32') 与 fp16/bf16 分支；lora_unwired_parameters.dtype",
        reason="CPU 原生路由仅在 device=cuda 时启用 fp16/bf16；Recipe v1 training.lora_sft 不直接消费 dtype")
    add("load_quantization", "loading", "基座加载量化", "string", "none", options=LOAD_QUANT_OPTIONS,
        editable=True, native_consumed=False, native_parameter="quantization_config (NF4 / load_in_4bit)",
        source="adapters/training/efficient.py qlora_preflight (bitsandbytes NF4 baseline)",
        reason="4/8-bit 基座加载由 bitsandbytes 后端候选消费，原生 FP32 CPU 训练适配器不消费")

    add("optimizer", "optimization", "优化器", "string", "adamw_torch",
        options=("adamw_torch", "adamw_8bit"), native_consumed=True, native_parameter="optim",
        source="adapters/training/native.py / full_sft.py / token_kd.py 固定 optim='adamw_torch'",
        reason="原生训练适配器固定 adamw_torch；切换优化器需后端适配证明")
    add("learning_rate", "optimization", "学习率", "number", 2e-4, minimum=1e-8, maximum=1.0,
        native_bounds=("learning_rate",), native_consumed=True, native_parameter="learning_rate",
        source="method_pool.PARAMETERS.learning_rate; recipe.NATIVE_BOUNDS; FullSFTSpec.learning_rate",
        reason="原生学习率须 > 0；与 method_pool 提案范围取交集")
    add("gradient_accumulation_steps", "optimization", "梯度累积步数", "integer", 1, minimum=1, maximum=64,
        native_consumed=True, native_parameter="gradient_accumulation_steps",
        source="adapters/training/native.py run_bounded_native(gradient_accumulation_steps=1): 1<=g<=64",
        reason="原生有界路由消费范围 1..64，默认每步 1 次累积")
    add("max_grad_norm", "optimization", "梯度裁剪阈值", "number", 1.0, minimum=0.0, maximum=100.0,
        native_consumed=True, native_parameter="max_grad_norm",
        source="adapters/training/native.py run_bounded_native(max_grad_norm=1.0)",
        reason="原生 run_bounded_native 参数，默认 1.0；不在 training.lora_sft Recipe v1 参数内")
    add("kd_weight", "optimization", "KD 损失权重", "number", 0.5, minimum=0.0, maximum=1.0,
        native_consumed=True, native_parameter="kd_weight",
        source="method_pool.PARAMETERS.kd_weight; token_kd.py TokenKDSpec.kd_weight; masked_kd_loss",
        reason="logits KD 损失混合权重；GKD on-policy 原生探针额外要求 kd_weight == 1.0",
        applicable_when={"field": "teacher_output", "eq": "logits"})

    add("max_steps", "schedule", "最大优化步数", "integer", 100, minimum=1, maximum=1000000,
        native_bounds=("max_steps",), native_consumed=True, native_parameter="max_steps",
        source="method_pool.PARAMETERS.max_steps; FullSFTSpec.max_steps; recipe.NATIVE_BOUNDS.max_steps",
        reason="原生训练步数边界 1..1000000；部分 Recipe 中 required")
    add("lr_scheduler_type", "schedule", "学习率调度器", "string", "linear", options=SCHEDULER_OPTIONS,
        native_consumed=True, native_parameter="lr_scheduler_type",
        source="HF TrainingArguments 默认 lr_scheduler_type='linear'（native.py/full_sft.py 未覆盖）",
        reason="原生 SFTConfig 使用 HF 默认调度器 linear，未在 Recipe v1 参数中暴露")
    add("warmup_ratio", "schedule", "预热比例", "number", 0.0, minimum=0.0, maximum=1.0,
        native_consumed=True, native_parameter="warmup_ratio",
        source="HF TrainingArguments 默认 warmup_ratio=0.0（原生 SFTConfig 未覆盖）",
        reason="与 warmup_steps 二选一表达预热；两者同时大于 0 视为冲突")
    add("warmup_steps", "schedule", "预热步数", "integer", 0, minimum=0, maximum=1000000,
        native_consumed=True, native_parameter="warmup_steps",
        source="HF TrainingArguments 默认 warmup_steps=0",
        reason="0 表示不指定预热步数；与 warmup_ratio 同时非零冲突")

    add("temperature", "sampling", "采样/蒸馏温度", "number", 2.0, minimum=0.1, maximum=20.0,
        native_consumed=True, native_parameter="temperature",
        source="method_pool.PARAMETERS.temperature; TokenKDSpec.temperature (0.1..20.0); TRL DistillationConfig",
        reason="logits KD 为蒸馏温度；回答生成类方法为采样温度提案（G01 v1 未声明 temperature 参数）",
        applicable_when={"field": "training_objective", "eq": "distillation"})
    add("top_p", "sampling", "核采样 top_p", "number", 1.0, minimum=0.01, maximum=1.0,
        native_consumed=False, native_parameter="top_p",
        source="adapters/distillation/advanced.py train_gkd_cpu DistillationConfig(top_p=1.0)",
        reason="GKD 原生探针固定 top_p=1.0；其他场景为候选采样参数",
        applicable_when={"field": "training_objective", "eq": "distillation"})
    add("top_k", "sampling", "top_k 采样", "integer", 0, minimum=0, maximum=1000,
        native_consumed=False, native_parameter="top_k",
        source="adapters/distillation/advanced.py train_gkd_cpu DistillationConfig(top_k=0)",
        reason="GKD 原生探针固定 top_k=0（关闭）；其他场景为候选采样参数",
        applicable_when={"field": "training_objective", "eq": "distillation"})
    add("max_length", "sampling", "最大序列长度", "integer", 128, minimum=8, maximum=4096,
        native_bounds=("max_length",), native_consumed=True, native_parameter="max_length",
        source="FullSFTSpec.max_length; TokenKDSpec.max_length; recipe.NATIVE_BOUNDS.max_length (8..4096)",
        reason="原生输入序列长度边界 8..4096；仅部分 Recipe 能力绑定（如 pruning.depth_recovery）")
    add("max_new_tokens", "sampling", "最大生成 token 数", "integer", 32, minimum=1, maximum=32768,
        native_bounds=("max_new_tokens",), native_consumed=True, native_parameter="max_new_tokens",
        source="recipe.CAPABILITIES generation.teacher_response / evaluation.generate_score params.max_new_tokens",
        reason="Recipe v1 generation.teacher_response 与 evaluation.generate_score 声明参数",
        applicable_when={"field": "training_objective", "in": ["distillation", "reward_optimization"]})
    add("seed", "sampling", "随机种子 (seed)", "integer", 42, minimum=0, maximum=4294967295,
        native_consumed=True, native_parameter="seed",
        source="FullSFTSpec.seed / TokenKDSpec.seed: 0 <= seed < 2**32（seed=0 合法）; L2 规范摘要绑定 seed",
        reason="随机种子属于计划/运行绑定控制，不在 training.lora_sft v1 参数内；0 为合法值不会被默认值覆盖")

    add("weight_bits", "compression", "权重位宽 (bits)", "integer", 4, minimum=2, maximum=16,
        native_consumed=False, native_parameter="weight_bits",
        source="method_pool.PARAMETERS.weight_bits (2..16); backends.py backend_matrix formats bits",
        reason="权重量化目标位宽；须与目标格式、NF4 加载和后端量化格式共同满足",
        applicable_when={"any": [{"field": "training_objective", "eq": "quantization"},
                                 {"field": "load_quantization", "eq": "nf4"},
                                 {"field": "adaptation_method", "eq": "qlora"}]})
    add("prune_fraction", "compression", "剪枝比例", "number", 0.2, minimum=0.01, maximum=0.9,
        native_consumed=False, native_parameter=None,
        source="method_pool.PARAMETERS.prune_fraction (0.01..0.9); physical.py prune_dense_depth(model, keep_layers)",
        reason="原生物理剪枝消费显式保留索引 keep，比例需适配转换为层/单元索引选择",
        applicable_when={"field": "training_objective", "eq": "pruning"})
    add("calibration_samples", "compression", "校准样本数", "integer", 128, minimum=1, maximum=100000,
        native_consumed=False, native_parameter="max_rows",
        source="method_pool.PARAMETERS.calibration_samples; importance.py / mixed.py max_rows 上限 256",
        reason="校准统计样本上限；原生 importance/mixed 适配器 max_rows 上限为 256")
    add("keep_layer", "compression", "保留层控制 (keep_layer)", "integer", 16, minimum=0, maximum=4095,
        native_bounds=("keep_layer",), native_consumed=False, native_parameter="keep_layer",
        source="recipe.CAPABILITIES['pruning.depth_recovery'].params keep_layer; recipe.NATIVE_BOUNDS",
        reason="pruning.depth_recovery Recipe 候选参数，需与原生 keep_layers 索引语义核对后绑定",
        applicable_when={"field": "training_objective", "eq": "pruning"})
    add("target_format", "compression", "目标产物格式", "string", "safetensors",
        options=("safetensors", "gguf", "packed_int8", "custom_packed"), native_consumed=False,
        native_parameter="format",
        source="adapters/quantization/backends.py backend_matrix formats; ptq.py FORMAT xmodel-qwen3-dynamic-int8-v1",
        reason="量化产物容器/编码格式；ptq.py INT8 为 XModel 特定 safetensors 载荷而非通用 GGUF/HF 权重",
        applicable_when={"field": "training_objective", "eq": "quantization"})

    add("backend", "backend", "执行后端候选", "string", "native_trl_peft",
        options=tuple(BACKENDS.keys()), native_consumed=False, native_parameter=None,
        source="RunSpec adapters binding (recipe.build_plan); method_pool.backend_candidate",
        reason="后端选择绑定计划/准入阶段的适配器与版本；此处选择仅为提案，不授予运行资格")
    add("teacher_source", "backend", "教师来源路由", "string", "none", options=TEACHER_SOURCE_OPTIONS,
        native_consumed=True, native_parameter="teacher",
        source="method_pool.preflight teacher ∈ {none, deepseek-flash, local, other_hosted}",
        reason="托管教师不暴露 logits/hidden_states（HOSTED_ROUTE_DOES_NOT_EXPOSE_REQUIRED_OUTPUT）")
    add("device", "backend", "目标设备类型", "string", "cpu", options=("cpu", "cuda"),
        native_consumed=True, native_parameter="device",
        source="adapters/training/native.py device 参数与 use_cpu 分支; qlora_preflight GPU 要求",
        reason="原生 CPU 适配器固定 CPU 设备；QLoRA NF4 加载要求 CUDA 后端")
    add("compute_capability", "backend", "GPU 计算能力（如 7.0，留空未知）", "string", "",
        pattern=r"^(\d+\.\d+)?$", native_consumed=True, native_parameter="compute_capability",
        source="adapters/training/efficient.py qlora_preflight compute_capability=(major, minor)",
        reason="用于硬件能力冲突检查（SM70 不支持 BF16、NF4 基线 >= 6.0）；仅作观察输入非执行授权",
        applicable_when={"field": "device", "eq": "cuda"})

    return out


FIELD_SPECS = _build_field_specs()
_FIELD_NAMES = tuple(FIELD_SPECS.keys())
_FIELD_BY_DIM = {d: tuple(k for k in _FIELD_NAMES if FIELD_SPECS[k]["dimension"] == d) for d in DIMENSIONS}
_FIELD_DIM = {k: FIELD_SPECS[k]["dimension"] for k in _FIELD_NAMES}

_NATIVE_ADAPTER_UNMAPPED = frozenset({
    "full_sft", "selective_training", "dapt", "tapt", "prune_recovery",
    "int8_ptq", "mixed_precision", "layer_prune",
})
_NATIVE_PROBE_ONLY = frozenset({"dora", "gkd", "logits_kd", "qat", "importance"})


def _catalog_support_level(method_id):
    m = method_pool.METHODS[method_id]
    if m.existing_capabilities:
        # Declared Recipe capabilities + native adapter implementation (response.py / training adapters).
        return "NATIVE_RECIPE_MAPPED"
    if method_id in _NATIVE_ADAPTER_UNMAPPED:
        return "NATIVE_ADAPTER_UNMAPPED"
    if method_id in _NATIVE_PROBE_ONLY:
        return "NATIVE_PROBE_ONLY"
    if m.priority == "P2":
        return "RESEARCH_CONDITION"
    return "BACKEND_ADAPTER_REQUIRED"


def _method_objective(method_id):
    m = method_pool.METHODS[method_id]
    if m.family == "distillation":
        return "distillation"
    if m.family == "pruning":
        return "pruning"
    if m.family == "quantization":
        return "quantization"
    if method_id in ("dpo", "orpo"):
        return "preference"
    if method_id == "grpo":
        return "reward_optimization"
    return "sft"


def _method_adaptation(method_id):
    if method_id == "qlora":
        return "qlora", ["qlora"]
    if method_id in ("lora_sft", "response_kd", "sequence_kd", "explanation_kd"):
        return "lora", ["lora"]
    if method_id == "dora":
        return "dora", ["dora"]
    if method_id == "adalora":
        return "adalora", ["adalora"]
    if method_id == "trainable_tokens":
        return "token_embedding", ["token_embedding"]
    if method_id == "adapter_composition":
        return "adapter_composition", ["adapter_composition"]
    if method_id in ("full_sft", "dapt", "tapt", "logits_kd"):
        return "full", ["full"]
    if method_id == "selective_training":
        return "selective", ["selective"]
    if method_id in ("dpo", "orpo", "grpo"):
        return "lora", ["lora", "full"]
    if method_id in ("prune_recovery", "qat"):
        return "full", ["full"]
    return "none", ["none"]


_METHOD_BACKENDS = {
    "lora_sft": ["native_trl_peft", "transformers_trl"],
    "full_sft": ["native_trl_peft", "transformers_trl"],
    "selective_training": ["native_trl_peft", "transformers_trl"],
    "qlora": ["peft_bitsandbytes", "transformers_trl"],
    "dora": ["native_trl_peft", "transformers_trl"],
    "adalora": ["transformers_trl", "research_composition"],
    "trainable_tokens": ["transformers_trl", "research_composition"],
    "adapter_composition": ["transformers_trl", "research_composition"],
    "dpo": ["transformers_trl", "research_composition"],
    "orpo": ["transformers_trl", "research_composition"],
    "grpo": ["transformers_trl", "trl_distillation"],
    "response_kd": ["native_trl_peft", "transformers_trl"],
    "sequence_kd": ["native_trl_peft", "transformers_trl"],
    "explanation_kd": ["transformers_trl", "research_composition"],
    "logits_kd": ["native_transformers", "transformers_trl"],
    "gkd": ["trl_distillation", "transformers_trl"],
    "feature_kd": ["modelopt", "transformers_trl"],
    "dapt": ["native_transformers", "transformers_trl"],
    "tapt": ["native_transformers", "transformers_trl"],
    "importance": ["native_custom", "modelopt"],
    "layer_prune": ["native_custom", "modelopt"],
    "prune_recovery": ["native_custom", "transformers_trl"],
    "rtn": ["llama_cpp", "native_torch_ao"],
    "int8_ptq": ["native_torch_ao", "transformers_trl"],
    "int4_ptq": ["llm_compressor", "modelopt"],
    "gptq": ["llm_compressor", "modelopt"],
    "awq": ["llm_compressor", "modelopt"],
    "gguf_q8": ["llama_cpp"],
    "gguf_q4": ["llama_cpp"],
    "importance_matrix": ["llama_cpp"],
    "mixed_precision": ["native_torch_ao", "llm_compressor"],
    "autoround": ["autoround", "llm_compressor"],
    "smoothquant": ["llm_compressor", "modelopt"],
    "qat": ["native_torch_ao", "modelopt"],
    "kv_quant": ["transformers_trl", "llama_cpp"],
    "lowbit_2_3": ["llama_cpp"],
    "ffn_prune": ["modelopt", "transformers_trl"],
    "head_prune": ["modelopt", "transformers_trl"],
    "expert_prune": ["modelopt", "transformers_trl"],
    "joint_depth_width": ["modelopt", "research_composition"],
}


def _allowed_backends_for(method_id):
    if method_id in _METHOD_BACKENDS:
        return list(_METHOD_BACKENDS[method_id])
    if method_id in method_pool.METHODS:
        fam = method_pool.METHODS[method_id].family
        if fam == "pruning":
            return ["modelopt", "research_composition"]
        if fam == "quantization":
            return ["llm_compressor", "modelopt"]
        if fam == "distillation":
            return ["research_composition", "transformers_trl"]
        return ["transformers_trl", "research_composition"]
    return ["unadapted_external", *list(BACKENDS.keys())]


def _default_backend_for(method_id):
    return _allowed_backends_for(method_id)[0]


def _effective_support_level(method_id, backend_value=None):
    if method_id not in method_pool.METHODS:
        return "ADAPTATION_REQUIRED"
    base = _catalog_support_level(method_id)
    selected = backend_value if backend_value in BACKENDS else _default_backend_for(method_id)
    if base in ("NATIVE_RECIPE_MAPPED", "NATIVE_ADAPTER_UNMAPPED") and selected != _default_backend_for(method_id):
        return "BACKEND_ADAPTER_REQUIRED"
    return base


def _candidate_capability_info(method_id):
    """Additional candidate capabilities from native adapters (marked registered)."""
    candidates = []
    extra = {
        "full_sft": ("training.full_sft", None),
        "logits_kd": ("training.token_kd", None),
        "prune_recovery": ("pruning.depth_recovery", "pruning.depth_recovery"),
        "layer_prune": ("pruning.physical_depth", None),
        "int8_ptq": ("quantization.dynamic_int8", None),
        "mixed_precision": ("quantization.mixed_precision", None),
        "dora": ("training.dora", None),
        "gkd": ("training.gkd", None),
        "qat": ("quantization.qat", None),
        "qlora": ("training.qlora", None),
        "dpo": ("training.dpo", None),
        "orpo": ("training.orpo", None),
        "grpo": ("training.grpo", None),
        "gptq": ("quantization.gptq", None),
        "awq": ("quantization.awq", None),
    }.get(method_id)
    if extra:
        cap_id, reg = extra
        registered = reg if reg in CAPABILITIES else (cap_id if cap_id in CAPABILITIES else None)
        candidates.append({"capability_id": registered or cap_id, "registered": registered is not None,
                           "params": {k: v for k, v in CAPABILITIES[registered].params} if registered else {}})
    return candidates


def _in_method_space(fname, method_id, is_catalog):
    if not is_catalog:
        if fname == "keep_layer":
            return False
        return True
    m = method_pool.METHODS[method_id]
    family = m.family
    pre = method_pool.PRESETS.get(method_id, ())
    if fname in ("training_objective", "teacher_output", "dtype", "load_quantization",
                 "backend", "teacher_source", "device", "compute_capability", "seed"):
        return True
    if fname == "adaptation_method":
        return True
    if fname in ("rank", "alpha", "dropout", "target_modules"):
        return ("rank" in pre or "training.lora_sft" in m.existing_capabilities
                or method_id in {"qlora", "dora", "adalora", "dpo", "orpo", "grpo"})
    if fname in ("optimizer", "learning_rate", "gradient_accumulation_steps", "max_grad_norm"):
        return family in ("distillation", "fine_tuning") or method_id in ("prune_recovery", "layer_prune", "qat") or fname in pre
    if fname == "kd_weight":
        return method_id in ("logits_kd", "gkd") or "kd_weight" in pre
    if fname in ("max_steps", "lr_scheduler_type", "warmup_ratio", "warmup_steps"):
        return family in ("distillation", "fine_tuning") or method_id in ("prune_recovery", "layer_prune", "qat") or "max_steps" in pre
    if fname == "temperature":
        return m.teacher_output in ("logits", "responses") or family == "distillation"
    if fname in ("top_p", "top_k"):
        return method_id in ("logits_kd", "gkd", "grpo") or m.teacher_output == "responses"
    if fname == "max_length":
        return family != "quantization" or "calibration_samples" in pre
    if fname == "max_new_tokens":
        return m.teacher_output == "responses" or method_id in ("grpo",)
    if fname == "weight_bits":
        return family == "quantization" or method_id == "qlora"
    if fname == "prune_fraction":
        return "prune_fraction" in pre or method_id == "joint_depth_width"
    if fname == "calibration_samples":
        return "calibration_samples" in pre
    if fname == "keep_layer":
        return method_id == "prune_recovery"
    if fname == "target_format":
        return family == "quantization"
    return False


def _method_field_spec(fname, method_id, is_catalog, profile):
    base = FIELD_SPECS[fname]
    spec = _copy(base)
    ref_id = method_id if is_catalog else profile.get("related_catalog_method_id")
    m = method_pool.METHODS[ref_id] if ref_id in method_pool.METHODS else None
    mapped_caps = list(m.existing_capabilities) if (is_catalog and m is not None) else []
    bindings = recipe_parameter_bindings(mapped_caps).get(fname, [])
    spec["bindings"] = bindings
    spec["recipe_wired"] = bool(bindings)
    spec["in_recipe_schema"] = bool(bindings)
    spec["native_wired"] = bool(bindings) and spec["native_consumed"]
    if not is_catalog:
        spec["native_consumed"] = False

    options = base["options"]
    if fname == "training_objective":
        options = [profile["training_objective"]] if is_catalog else list(OBJECTIVE_OPTIONS)
    elif fname == "teacher_output":
        options = [profile["teacher_output"]] if is_catalog else ["none", *method_pool.TEACHER_OUTPUTS]
    elif fname == "adaptation_method":
        options = profile["adaptation_options"]
    elif fname == "backend":
        options = list(profile["allowed_backends"])
    spec["options"] = list(options) if options is not None else None
    if spec["options"] is not None:
        spec["option_labels"] = {k: v for k, v in base["option_labels"].items() if k in spec["options"]}
        spec["range"] = {"type": "string", "options": list(spec["options"])} if spec["type"] == "string" else spec["range"]
    editable = base["editable"]
    if spec["options"] is not None and len(spec["options"]) <= 1:
        editable = False
    if is_catalog and method_id == "gkd" and fname in ("top_p", "top_k"):
        editable = False
        spec["reason"] = "GKD 原生探针 train_gkd_cpu 固定 DistillationConfig(top_p=1.0, top_k=0)"
    spec["editable"] = editable
    spec["read_only"] = not editable

    # Method-specific native consumption and defaults refinements.
    if fname == "temperature":
        spec["native_consumed"] = bool(is_catalog and method_id in ("logits_kd", "gkd"))
    if fname in ("top_p", "top_k"):
        spec["native_consumed"] = bool(is_catalog and method_id == "gkd")
    if fname == "weight_bits":
        spec["native_consumed"] = bool(is_catalog and method_id == "int8_ptq")
        if is_catalog and method_id == "int8_ptq":
            spec["reason"] = "原生 export_int8_cpu 固定动态 INT8（weight_bits=8）与 XModel safetensors 格式"
    if fname == "calibration_samples":
        native_rows = bool(is_catalog and method_id in ("importance", "mixed_precision"))
        spec["native_consumed"] = native_rows
        if native_rows:
            spec["range"] = intersect_ranges(spec["range"], {"type": "integer", "minimum": 1, "maximum": 256})
            for b in ("minimum", "maximum", "exclusiveMinimum"):
                if b in spec["range"]:
                    spec[b] = spec["range"][b]
            spec["source"] = "adapters/pruning/importance.py analyze_importance(max_rows<=256) / mixed.py calibrate_mixed_cpu(max_rows<=256)"
    if fname == "dropout" or fname == "alpha" or fname == "target_modules":
        spec["native_consumed"] = bool(is_catalog)

    spec["default"] = profile["defaults"][fname]
    if fname == "alpha":
        spec["default"] = 2 * int(profile["defaults"]["rank"])
        spec["value_rule"] = "2 * rank"
    if spec["options"] is not None and spec["type"] == "string" and spec["default"] not in spec["options"]:
        # profile defaults are constructed to be within options; assert invariant loudly at development time.
        raise ContractError("method profile default outside options for " + fname)
    if spec["type"] in ("integer", "number") and not spec["read_only"]:
        try:
            check_value(spec["default"], spec["range"])
        except ContractError as exc:
            raise ContractError("invalid method default for " + fname + ": " + str(exc)) from exc
    spec["in_method_space"] = _in_method_space(fname, method_id, is_catalog)
    return spec


def _profile_for(method_id, catalog_method_id=None):
    is_catalog = method_id in method_pool.METHODS
    related = catalog_method_id if catalog_method_id in method_pool.METHODS else (method_id if is_catalog else None)
    ref = method_id if is_catalog else related
    if ref is not None:
        m = method_pool.METHODS[ref]
        objective = _method_objective(ref) if is_catalog else None
        teacher_output = m.teacher_output
    else:
        m = None
        objective = None
        teacher_output = "none"

    if not is_catalog:
        # External draft: infer objective/adaptation hints from related catalog only as proposals.
        objective = objective or "sft"
        teacher_output = teacher_output if teacher_output != "none" else ("responses" if objective == "distillation" else "none")

    if is_catalog:
        adaptation, adaptation_opts = _method_adaptation(method_id)
    else:
        adaptation = "lora" if objective in ("sft", "distillation", "preference", "reward_optimization") else "none"
        adaptation_opts = list(ADAPTATION_OPTIONS)

    allowed_backends = _allowed_backends_for(method_id if is_catalog else "__external__")
    default_backend = allowed_backends[0]
    device = "cuda" if default_backend == "peft_bitsandbytes" else "cpu"
    dtype = "float16" if method_id == "qlora" and is_catalog else "float32"
    load_quant = "nf4" if method_id == "qlora" and is_catalog else "none"
    weight_bits = 4
    if is_catalog:
        weight_bits = {"gguf_q8": 8, "int8_ptq": 8, "mixed_precision": 8, "lowbit_2_3": 2}.get(method_id, 4)
    target_format = "safetensors"
    if is_catalog and method_id in ("gguf_q8", "gguf_q4"):
        target_format = "gguf"
    elif is_catalog and method_id == "lowbit_2_3":
        target_format = "custom_packed"

    values = {name: FIELD_SPECS[name]["default"] for name in _FIELD_NAMES}
    values.update({
        "training_objective": objective or "sft",
        "teacher_output": teacher_output,
        "adaptation_method": adaptation,
        "dtype": dtype,
        "load_quantization": load_quant,
        "kd_weight": 1.0 if (is_catalog and method_id == "gkd") else values["kd_weight"],
        "weight_bits": weight_bits,
        "target_format": target_format,
        "backend": default_backend,
        "device": device,
        "teacher_source": "none" if teacher_output == "none" else "local",
    })
    values["alpha"] = 2 * values["rank"]

    return {
        "method_id": method_id, "is_catalog": is_catalog, "catalog_method_id": ref,
        "related_catalog_method_id": related,
        "training_objective": objective or "sft", "teacher_output": teacher_output,
        "adaptation": adaptation, "adaptation_options": adaptation_opts,
        "allowed_backends": allowed_backends, "default_backend": default_backend,
        "defaults": values,
    }


# ---------------------------------------------------------------------------
# MethodRevision and Preset immutable contracts
# ---------------------------------------------------------------------------

def _method_ref_dict(project_id, method_id, revision, dg):
    return {"project_id": project_id, "kind": "method", "id": method_id, "revision": revision, "digest": dg}


def _preset_ref_dict(project_id, preset_id, revision, dg):
    return {"project_id": project_id, "kind": "preset", "id": preset_id, "revision": revision, "digest": dg}


def _normalize_field_sources(raw):
    if raw is None:
        return {}
    require(type(raw) is dict, "field_sources must be an object")
    out = {}
    for k, v in raw.items():
        require(type(k) is str, "field_sources keys must be strings")
        require(type(v) is dict, "field_sources values must be objects")
        out[k] = _copy(v, "field_sources")
    return out


@dataclass(frozen=True, slots=True)
class MethodRevision:
    project_id: str
    method_id: str
    revision: int = 1
    title: str = ""
    dimensions: dict = dc_field(default_factory=dict)
    explicit_parameters: tuple | None = None
    sources: tuple = ()
    catalog_method_id: str | None = None
    parent_digest: str | None = None
    origin: dict | None = None
    imported_from: dict | None = None
    field_sources: dict = dc_field(default_factory=dict)

    def __post_init__(self):
        _project_id(self.project_id)
        _identifier(self.method_id, "method_id")
        require(type(self.revision) is int and self.revision >= 1, "revision must be an integer >= 1")
        catalog_id = self.catalog_method_id
        if catalog_id is None and self.method_id in method_pool.METHODS:
            catalog_id = self.method_id
        require(catalog_id is None or catalog_id in method_pool.METHODS, "unknown catalog method reference")
        object.__setattr__(self, "catalog_method_id", catalog_id)

        title = self.title.strip() if type(self.title) is str else ""
        if not title:
            title = self.method_id
        require(len(title) <= 200, "method title too long")
        object.__setattr__(self, "title", title)

        if self.parent_digest is not None:
            require(_hex64(self.parent_digest), "invalid parent_digest")
        for attr in ("origin", "imported_from"):
            val = getattr(self, attr)
            if val is not None:
                require(type(val) is dict, attr + " must be an object")
                object.__setattr__(self, attr, _copy(val, attr))

        raw_dims = _copy(self.dimensions or {}, "dimensions")
        _check_no_authority(raw_dims, "dimensions")
        require(type(raw_dims) is dict and set(raw_dims) <= set(DIMENSIONS), "unknown method dimension")
        for d, mapping in raw_dims.items():
            require(type(mapping) is dict, "dimension values must be an object: " + d)

        profile = _profile_for(self.method_id, catalog_id)
        merged = {d: {k: profile["defaults"][k] for k in _FIELD_BY_DIM[d]} for d in DIMENSIONS}
        infer_explicit = self.explicit_parameters is None
        explicit = set()
        if not infer_explicit:
            require(type(self.explicit_parameters) in (list, tuple) and
                    all(type(k) is str for k in self.explicit_parameters), "invalid explicit_parameters")
            explicit.update(self.explicit_parameters)
        for d, mapping in raw_dims.items():
            for k, v in mapping.items():
                merged[d][k] = _copy(v, "dimensions." + d + "." + k)
                if infer_explicit:
                    explicit.add(k)
        merged["update"]["alpha"] = 2 * merged["update"]["rank"] if type(merged["update"]["rank"]) is int else merged["update"]["alpha"]
        object.__setattr__(self, "dimensions", merged)
        object.__setattr__(self, "explicit_parameters", tuple(sorted(explicit)))

        raw_sources = list(self.sources or ())
        require(len(raw_sources) <= 32, "too many method sources")
        if not raw_sources:
            if catalog_id:
                raw_sources = [{"kind": "catalog", "locator": "method_pool:" + catalog_id, "title": catalog_id,
                                "notes": "本地方法目录引用；收录不等于可执行"}]
            else:
                raw_sources = [{"kind": "manual", "locator": "method:" + self.method_id, "title": title,
                                "notes": "方法修订来源声明"}]
        normalized_sources = []
        for s in raw_sources:
            require(type(s) is dict, "source entries must be objects")
            normalized_sources.append(
                _normalize_source(s, default_origin="CATALOG" if s.get("kind") == "catalog" else "USER_INPUT"))
        object.__setattr__(self, "sources", tuple(normalized_sources))

    @property
    def parameters(self):
        return _copy({k: v for d in DIMENSIONS for k, v in self.dimensions.get(d, {}).items()}, "parameters")

    @property
    def identity(self):
        return self.digest

    @property
    def digest(self):
        return digest(self._identity_body())

    @property
    def ref(self):
        return _method_ref_dict(self.project_id, self.method_id, self.revision, self.digest)

    @property
    def support_level(self):
        backend_val = self.dimensions.get("backend", {}).get("backend")
        return _effective_support_level(self.method_id, backend_val)

    def _identity_body(self):
        return _copy({
            "schema_version": SCHEMA_VERSION, "project_id": self.project_id, "kind": "method",
            "id": self.method_id, "revision": self.revision, "title": self.title,
            "dimensions": self.dimensions, "explicit_parameters": list(self.explicit_parameters),
            "sources": list(self.sources), "catalog_method_id": self.catalog_method_id,
            "parent_digest": self.parent_digest, "origin": self.origin,
            "imported_from": self.imported_from, "field_sources": self.field_sources,
        }, "MethodRevision")

    def to_dict(self):
        return {
            **self._identity_body(),
            "method_id": self.method_id, "digest": self.digest, "ref": self.ref,
            "support_level": self.support_level, "runnable": False, "training_authorized": False,
            "native_verified": False,
        }

    def to_proposal(self):
        all_vals = self.parameters
        explicit_vals = {k: all_vals[k] for k in self.explicit_parameters if k in all_vals}
        proposal = {
            "proposal_type": "method", "method_id": self.method_id,
            "catalog_method_id": self.catalog_method_id, "title": self.title,
            "parameters": explicit_vals, "sources": list(self.sources),
            "field_sources": self.field_sources,
            "execution_policy": "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
        }
        _assert_chat_proposal_safe(proposal)
        return _copy(proposal, "proposal")

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "MethodRevision dict required")
        require(value.get("runnable") is not True and value.get("training_authorized") is not True
                and value.get("native_verified") is not True, "method revision cannot claim execution/verification")
        mid = value.get("method_id") or value.get("id")
        if value.get("method_id") and value.get("id"):
            require(value["method_id"] == value["id"], "conflicting method id fields")
        explicit = tuple(value["explicit_parameters"]) if "explicit_parameters" in value else None
        obj = cls(
            project_id=value.get("project_id"), method_id=mid, revision=value.get("revision", 1),
            title=value.get("title", ""), dimensions=value.get("dimensions") or {},
            explicit_parameters=explicit, sources=tuple(value.get("sources") or ()),
            catalog_method_id=value.get("catalog_method_id"), parent_digest=value.get("parent_digest"),
            origin=value.get("origin"), imported_from=value.get("imported_from"),
            field_sources=value.get("field_sources") or {},
        )
        if value.get("digest") is not None:
            if value["digest"] != obj.digest:
                raise FieldError("digest", "method revision digest mismatch", None, code="DIGEST_MISMATCH")
        if value.get("support_level") is not None and value["support_level"] != obj.support_level:
            raise FieldError("support_level", "support_level is computed by platform registry and mismatches claim",
                             None, code="SUPPORT_LEVEL_MISMATCH")
        return obj


def _assert_chat_proposal_safe(proposal):
    require(type(proposal) is dict, "chat proposal must be an object")
    _check_no_authority(proposal)
    raw = canonical(proposal)
    require(len(raw) <= 262144, "chat proposal too large for ChatStore")


def new_method_revision(project_id, method_id, revision=1, *, title=None, dimensions=None,
                        parameters=None, sources=None, catalog_method_id=None, parent_digest=None,
                        origin=None, imported_from=None, field_sources=None):
    dims = _copy(dimensions or {}, "dimensions")
    require(type(dims) is dict and set(dims) <= set(DIMENSIONS), "unknown method dimension")
    flat = {}
    for d, mapping in dims.items():
        require(type(mapping) is dict, "dimension mapping must be dict")
        for k, v in mapping.items():
            flat[k] = v
    if parameters is not None:
        require(type(parameters) is dict, "parameters must be a dict")
        for k, v in parameters.items():
            require(type(k) is str, "parameter names must be strings")
            if k in flat and flat[k] != v:
                raise FieldError(k, "conflicting values in parameters and dimensions", None, code="AMBIGUOUS_PARAMETER")
            flat[k] = v
    for k, v in flat.items():
        dim_key = _FIELD_DIM.get(k, "optimization")
        dims.setdefault(dim_key, {})[k] = v
    explicit = tuple(sorted(flat))
    return MethodRevision(
        project_id=project_id, method_id=method_id, revision=revision, title=title or "",
        dimensions=dims, explicit_parameters=explicit, sources=tuple(sources or ()),
        catalog_method_id=catalog_method_id, parent_digest=parent_digest,
        origin=origin, imported_from=imported_from, field_sources=field_sources or {},
    )


@dataclass(frozen=True, slots=True)
class Preset:
    project_id: str
    preset_id: str
    method_id: str
    revision: int = 1
    parameters: dict = dc_field(default_factory=dict)
    title: str = ""
    method_revision: int | None = None
    method_digest: str | None = None
    sources: tuple = ()
    origin: dict | None = None
    imported_from: dict | None = None

    def __post_init__(self):
        _project_id(self.project_id)
        _identifier(self.preset_id, "preset_id")
        _identifier(self.method_id, "method_id")
        require(type(self.revision) is int and self.revision >= 1, "preset revision must be integer >= 1")
        require(type(self.parameters) is dict, "preset parameters must be a dict")
        _check_no_authority(self.parameters, "preset.parameters")
        params = _copy(self.parameters, "preset.parameters")
        require(len(params) <= 128, "too many preset parameters")
        object.__setattr__(self, "parameters", params)

        title = self.title.strip() if type(self.title) is str else ""
        object.__setattr__(self, "title", title or self.preset_id)
        if self.method_revision is not None:
            require(type(self.method_revision) is int and self.method_revision >= 1, "invalid method_revision pin")
        if self.method_digest is not None:
            require(_hex64(self.method_digest), "invalid method_digest pin")
        for attr in ("origin", "imported_from"):
            val = getattr(self, attr)
            if val is not None:
                require(type(val) is dict, attr + " must be an object")
                object.__setattr__(self, attr, _copy(val, attr))
        raw_sources = list(self.sources or ())
        require(len(raw_sources) <= 32, "too many preset sources")
        if not raw_sources:
            raw_sources = [{"kind": "manual", "locator": "preset:" + self.preset_id, "title": self.title,
                            "notes": "预设参数来源声明"}]
        object.__setattr__(self, "sources", tuple(
            _normalize_source(s, default_origin="USER_INPUT") for s in raw_sources))

    @property
    def id(self):
        return self.preset_id

    @property
    def identity(self):
        return self.digest

    @property
    def digest(self):
        return digest(self._identity_body())

    @property
    def ref(self):
        return _preset_ref_dict(self.project_id, self.preset_id, self.revision, self.digest)

    def _identity_body(self):
        return _copy({
            "schema_version": SCHEMA_VERSION, "project_id": self.project_id, "kind": "preset",
            "id": self.preset_id, "revision": self.revision, "title": self.title,
            "method_id": self.method_id, "method_revision": self.method_revision,
            "method_digest": self.method_digest, "parameters": self.parameters,
            "sources": list(self.sources), "origin": self.origin, "imported_from": self.imported_from,
        }, "Preset")

    def to_dict(self):
        return {
            **self._identity_body(), "preset_id": self.preset_id, "digest": self.digest, "ref": self.ref,
            "runnable": False, "training_authorized": False,
        }

    def to_proposal(self):
        proposal = {
            "proposal_type": "preset", "preset_id": self.preset_id, "method_id": self.method_id,
            "title": self.title, "parameters": self.parameters, "sources": list(self.sources),
            "execution_policy": "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
        }
        _assert_chat_proposal_safe(proposal)
        return _copy(proposal, "proposal")

    @classmethod
    def from_dict(cls, value):
        require(type(value) is dict, "Preset dict required")
        require(value.get("runnable") is not True and value.get("training_authorized") is not True,
                "preset cannot claim execution authority")
        pid_id = value.get("preset_id") or value.get("id")
        if value.get("preset_id") and value.get("id"):
            require(value["preset_id"] == value["id"], "conflicting preset id fields")
        obj = cls(
            project_id=value.get("project_id"), preset_id=pid_id, method_id=value.get("method_id"),
            revision=value.get("revision", 1), parameters=value.get("parameters") or {},
            title=value.get("title", ""), method_revision=value.get("method_revision"),
            method_digest=value.get("method_digest"), sources=tuple(value.get("sources") or ()),
            origin=value.get("origin"), imported_from=value.get("imported_from"),
        )
        if value.get("digest") is not None and value["digest"] != obj.digest:
            raise FieldError("digest", "preset digest mismatch", None, code="DIGEST_MISMATCH")
        return obj


def new_preset(project_id, preset_id, method_id, revision=1, *, parameters=None, title=None,
               method_revision=None, method_digest=None, sources=None, origin=None, imported_from=None,
               base_overrides=None, overrides=None):
    merged = {}
    for part in (base_overrides, parameters, overrides):
        if part is None:
            continue
        require(type(part) is dict, "preset parameters must be dicts")
        merged.update(part)
    return Preset(
        project_id=project_id, preset_id=preset_id, method_id=method_id, revision=revision,
        parameters=merged, title=title or "", method_revision=method_revision,
        method_digest=method_digest, sources=tuple(sources or ()), origin=origin,
        imported_from=imported_from,
    )


# ---------------------------------------------------------------------------
# Cross-project explicit imports (L2: cross-project reuse creates new reference)
# ---------------------------------------------------------------------------

def _ref_import_source(ref, label):
    return _normalize_source({
        "kind": "manual", "locator": "import:" + ref["kind"] + ":" + ref["id"],
        "title": label, "notes": "跨项目显式导入来源，原始引用 " + ref["project_id"] + ":" + ref["digest"],
    }, default_origin="IMPORT")


def import_method_revision(project_id, method_revision, *, method_id=None):
    _project_id(project_id)
    src = method_revision if isinstance(method_revision, MethodRevision) else MethodRevision.from_dict(method_revision)
    mid = method_id or src.method_id
    _identifier(mid, "method_id")
    cat_id = mid if mid in method_pool.METHODS else src.catalog_method_id
    new_sources = list(src.sources) + [_ref_import_source(src.ref, "Imported MethodRevision " + src.ref["id"])]
    return MethodRevision(
        project_id=project_id, method_id=mid, revision=1, title=src.title, dimensions=src.dimensions,
        explicit_parameters=src.explicit_parameters, sources=tuple(new_sources),
        catalog_method_id=cat_id, parent_digest=None, origin=None, imported_from=src.ref,
        field_sources=src.field_sources,
    )


def import_preset(project_id, preset, *, method=None, preset_id=None):
    _project_id(project_id)
    src = preset if isinstance(preset, Preset) else Preset.from_dict(preset)
    new_sources = list(src.sources) + [_ref_import_source(src.ref, "Imported Preset " + src.ref["id"])]
    method_rev, method_dg = None, None
    if method is not None:
        m_obj = method if isinstance(method, MethodRevision) else MethodRevision.from_dict(method)
        require(m_obj.project_id == project_id and m_obj.method_id == src.method_id,
                "import target method must belong to target project and match preset method_id")
        method_rev, method_dg = m_obj.revision, m_obj.digest
    return Preset(
        project_id=project_id, preset_id=preset_id or src.preset_id, method_id=src.method_id,
        revision=1, parameters=src.parameters, title=src.title, method_revision=method_rev,
        method_digest=method_dg, sources=tuple(new_sources), origin=None, imported_from=src.ref,
    )


# ---------------------------------------------------------------------------
# Source draft creation (paper / name / GitHub -> sourced non-executing draft)
# ---------------------------------------------------------------------------

def _validate_chat_refs(refs, project_id):
    require(type(refs) in (list, tuple) and len(refs) <= 32, "chat refs must be a bounded list")
    out = []
    for ref in refs:
        require(type(ref) is dict and set(ref) == {"project_id", "kind", "id", "revision", "digest"},
                "invalid chat reference")
        require(ref["project_id"] == project_id, "cross-project chat reference")
        require(ref["kind"] in _CHAT_REF_KINDS, "unsupported chat reference kind")
        require(type(ref["id"]) is str and _CHAT_ID.fullmatch(ref["id"]) is not None, "invalid chat ref id")
        require(type(ref["revision"]) is int and ref["revision"] >= 1, "invalid chat ref revision")
        require(_hex64(ref["digest"]), "invalid chat ref digest")
        out.append(_copy(ref, "ref"))
    return out


def draft_method_from_source(source, *, project_id="default", session_id="method-draft", method_id=None,
                             catalog_method_id=None, title=None, parameters=None, dimensions=None,
                             refs=(), request_key=None, text=None, source_kind=None):
    _project_id(project_id)
    require(type(session_id) is str and _CHAT_ID.fullmatch(session_id) is not None, "invalid session_id")
    chat_refs = _validate_chat_refs(refs, project_id)
    if source_kind is not None and isinstance(source, str):
        source = {"kind": source_kind, "value": source, "text": text}
    src, hint_text = _parse_source(source, text=text, title=title)
    sources = [src]
    if text and src["kind"] in ("paper", "name") and not src.get("excerpt"):
        src = _normalize_source({**src, "excerpt": text})
        sources = [src]
        hint_text = hint_text + "\n" + text

    matched, candidates, resolution_hint = _match_catalog(hint_text)
    if method_id is not None:
        mid = _identifier(method_id, "method_id")
        cat_id = catalog_method_id if catalog_method_id is not None else (mid if mid in method_pool.METHODS else None)
    elif matched is not None:
        mid = matched
        cat_id = catalog_method_id or matched
    else:
        cat_id = catalog_method_id
        mid = _slug_id(title or src["locator"], {"src": src["digest"], "title": title or "", "candidates": candidates})

    require(cat_id is None or cat_id in method_pool.METHODS, "unknown catalog_method_id")
    if cat_id:
        cat_src = _normalize_source({
            "kind": "catalog", "locator": "method_pool:" + cat_id, "title": cat_id,
            "notes": "本地 method_pool 目录引用；收录不等于可执行",
        }, default_origin="CATALOG")
        if all(s["digest"] != cat_src["digest"] for s in sources):
            sources.append(cat_src)

    hints, hint_quotes = _extract_parameter_hints(hint_text, cat_id)
    explicit = dict(hints)
    field_sources = {}
    for k, quote in hint_quotes.items():
        field_sources[k] = {"source_id": src["source_id"], "origin": "TEXT_EXTRACTION",
                            "quote": quote[:120], "verified": False}
    if parameters is not None:
        require(type(parameters) is dict, "parameters must be a dict")
        for k, v in parameters.items():
            require(type(k) is str, "parameter names must be strings")
            explicit[k] = v
            field_sources[k] = {"source_id": src["source_id"], "origin": "CALLER_INPUT",
                                "quote": None, "verified": False}
    if dimensions is not None:
        require(type(dimensions) is dict and set(dimensions) <= set(DIMENSIONS), "unknown dimension")
        for d, mapping in dimensions.items():
            require(type(mapping) is dict, "dimension mapping must be dict")
            for k, v in mapping.items():
                if k in FIELD_SPECS:
                    require(FIELD_SPECS[k]["dimension"] == d, "parameter placed under wrong dimension")
                explicit[k] = v
                field_sources[k] = {"source_id": src["source_id"], "origin": "CALLER_INPUT",
                                    "quote": None, "verified": False}

    clean_title = (title or src.get("title") or (mid if cat_id else src["locator"]))[:200]
    chat_source = "EXTERNAL_IMPORT" if src["kind"] in ("paper", "github") else "MANUAL"
    proposal = {
        "proposal_type": "method", "method_id": mid, "catalog_method_id": cat_id,
        "title": clean_title, "input_kind": src["kind"],
        "parameters": _copy(explicit, "parameters"), "sources": _copy(sources, "sources"),
        "field_sources": _copy(field_sources, "field_sources"),
        "candidate_method_ids": list(candidates), "resolution_hint": resolution_hint,
        "execution_policy": "DRAFT_ONLY_EXPLICIT_USER_CONFIRMATION",
    }
    _assert_chat_proposal_safe(proposal)

    mr = new_method_revision(project_id, mid, 1, title=clean_title, parameters=explicit,
                             sources=tuple(sources), catalog_method_id=cat_id, field_sources=field_sources)
    preview_level = mr.support_level
    preview_reqs = _adaptation_requirements(mid, cat_id, preview_level, profile=_profile_for(mid, cat_id),
                                            selected_backend=mr.dimensions["backend"]["backend"])

    chat_text = (source if isinstance(source, str) and len(source.strip()) <= 20000 else src["locator"])[:4000]
    if not chat_text.strip():
        chat_text = src["locator"]
    rk = request_key or ("method-draft-" + digest(proposal)[:24])
    require(isinstance(rk, str) and 1 <= len(rk) <= 128, "invalid request_key")

    return {
        "schema": DRAFT_SCHEMA, "project_id": project_id, "session_id": session_id,
        "intent": "method", "state": "DRAFT", "source": chat_source,
        "proposal": proposal, "refs": chat_refs, "sources": _copy(sources, "sources"),
        "method_id": mid, "catalog_method_id": cat_id, "candidate_method_ids": list(candidates),
        "resolution_hint": resolution_hint, "support_level": preview_level,
        "adaptation_requirements": preview_reqs,
        "chat": {
            "project_id": project_id, "session_id": session_id, "intent": "method",
            "refs": chat_refs, "proposal": _copy(proposal, "proposal"), "text": chat_text,
            "request_key": rk, "source": chat_source,
        },
        "execution_started": False, "runnable": False, "training_authorized": False,
        "auto_execute": False, "requires_user_confirmation": True,
    }


# ---------------------------------------------------------------------------
# Chat draft reuse (no workflow import, no execution)
# ---------------------------------------------------------------------------

def persist_chat_draft(chat_store, draft, *, session_id=None, request_key=None):
    """Persist a sourced draft through an existing ChatStore-compatible object.

    Uses only import_draft; returns the ChatStore response with execution_started False.
    """
    require(callable(getattr(chat_store, "import_draft", None)), "chat_store must provide import_draft")
    require(type(draft) is dict, "draft dict required")
    body = draft.get("chat") if type(draft.get("chat")) is dict else None
    if body is None:
        body = {
            "project_id": draft.get("project_id"), "session_id": draft.get("session_id"),
            "intent": draft.get("intent", "method"), "refs": draft.get("refs", []),
            "proposal": draft.get("proposal"), "text": draft.get("text") or "导入方法草案",
            "request_key": draft.get("request_key") or ("method-draft-" + digest(draft["proposal"])[:24]),
        }
    result = chat_store.import_draft(
        body["project_id"], session_id or body["session_id"], "method",
        body["refs"], body["proposal"], body["text"], request_key or body["request_key"],
    )
    require(isinstance(result, dict) and result.get("execution_started") is False,
            "ChatStore must never start execution on import")
    return result


def _unwrap_draft_input(draft, project_id):
    if type(draft) is not dict:
        raise ContractError("draft must be an object")
    if type(draft.get("draft")) is dict:
        require(draft.get("execution_started") is not True, "draft response cannot claim execution started")
        draft = draft["draft"]

    if "proposal" in draft:
        require(type(draft["proposal"]) is dict, "draft proposal must be an object")
        intent = draft.get("intent")
        if intent is not None and intent != "method":
            raise ContractError("draft intent must be method")
        proposal = _copy(draft["proposal"], "proposal")
        _check_no_authority(proposal)
        env_pid = draft.get("project_id")
        pid = project_id or env_pid or proposal.get("project_id")
        _project_id(pid)
        require(env_pid is None or env_pid == pid, "cross-project draft project mismatch")
        require(proposal.get("project_id") is None or proposal["project_id"] == pid, "cross-project proposal")
        refs = _validate_chat_refs(draft.get("refs", ()), pid)
        rev = draft.get("revision", 1)
        require(type(rev) is int and rev >= 1, "invalid draft revision")
        dd = draft.get("digest")
        if dd is not None:
            require(_hex64(dd), "invalid draft digest")
        pd = draft.get("parent_digest")
        if pd is not None:
            require(_hex64(pd), "invalid parent_digest")
        state = draft.get("state", "DRAFT")
        require(state in ("DRAFT", "CONFIRMED"), "invalid chat draft state")
        origin = {
            "session_id": draft.get("session_id") or draft.get("id"),
            "draft_revision": rev, "draft_digest": dd, "chat_state": state,
            "chat_source": draft.get("source") if type(draft.get("source")) is str else "MANUAL",
        }
        return {"project_id": pid, "proposal": proposal, "refs": refs, "revision": rev,
                "parent_digest": pd, "origin": origin}

    # Bare proposal dictionary (caller supplies project_id explicitly or inside proposal).
    proposal = _copy(draft, "proposal")
    _check_no_authority(proposal)
    pid = project_id or proposal.get("project_id")
    _project_id(pid)
    return {"project_id": pid, "proposal": proposal, "refs": [], "revision": 1,
            "parent_digest": proposal.get("parent_digest"), "origin": None}


def method_revision_from_draft(draft, *, project_id=None, method_id=None, revision=None):
    env = _unwrap_draft_input(draft, project_id)
    proposal = env["proposal"]
    pid = env["project_id"]

    dims_raw = proposal.get("dimensions") or {}
    require(type(dims_raw) is dict and set(dims_raw) <= set(DIMENSIONS), "unknown dimension in proposal")
    explicit = {}
    if proposal.get("parameters") is not None:
        require(type(proposal["parameters"]) is dict, "proposal.parameters must be a dict")
        explicit.update(proposal["parameters"])
    if proposal.get("overrides") is not None:
        require(type(proposal["overrides"]) is dict, "proposal.overrides must be a dict")
        explicit.update(proposal["overrides"])
    # Top-level known parameter keys (ChatStore manual edits / LLM flat proposals).
    for k in _FIELD_NAMES:
        if k in proposal:
            explicit[k] = proposal[k]
    for d, mapping in dims_raw.items():
        require(type(mapping) is dict, "dimension mapping must be dict")
        for k, v in mapping.items():
            if k in FIELD_SPECS:
                require(FIELD_SPECS[k]["dimension"] == d, "parameter placed under wrong dimension")
            explicit[k] = v

    mid = method_id or proposal.get("method_id")
    cat_raw = proposal.get("catalog_method_id")
    if cat_raw is not None:
        require(cat_raw in method_pool.METHODS, "unknown catalog_method_id in proposal")
    if not mid:
        mid = cat_raw or _slug_id(proposal.get("title") or proposal.get("goal") or "method",
                                  {"proposal": proposal})
    _identifier(mid, "method_id")
    cat_id = cat_raw if cat_raw is not None else (mid if mid in method_pool.METHODS else None)

    src_raw = proposal.get("sources")
    if src_raw is None:
        src_raw = draft.get("sources") if isinstance(draft, dict) and "draft" not in draft else None
    sources = None
    if src_raw is not None:
        require(type(src_raw) in (list, tuple), "proposal sources must be a list")
        sources = tuple(src_raw)
    elif isinstance(proposal.get("citation"), str) and proposal["citation"].strip():
        parsed, _ = _parse_source(proposal["citation"], title=proposal.get("title"))
        sources = (parsed,)
    elif isinstance(proposal.get("url"), str) and proposal["url"].startswith(("http://", "https://")):
        parsed, _ = _parse_source(proposal["url"], title=proposal.get("title"))
        sources = (parsed,)
    if not sources:
        sources = (_normalize_source({
            "kind": "manual", "locator": "chat:" + str(env["origin"]["session_id"] if env["origin"] else "draft"),
            "title": proposal.get("title") or mid,
            "notes": "Chat 草案未附外部引用；已标记为手工声明来源",
        }, default_origin="CHAT_DRAFT"),)

    rev = revision if revision is not None else env["revision"]
    field_sources = _normalize_field_sources(proposal.get("field_sources"))
    return new_method_revision(
        pid, mid, rev, title=proposal.get("title") if type(proposal.get("title")) is str else "",
        parameters=explicit, sources=sources, catalog_method_id=cat_id,
        parent_digest=env["parent_digest"], origin=env["origin"], field_sources=field_sources,
    )


def preset_from_draft(draft, *, project_id=None, method_id=None):
    env = _unwrap_draft_input(draft, project_id)
    proposal = env["proposal"]
    if proposal.get("proposal_type") is not None:
        require(proposal["proposal_type"] in ("preset",), "draft proposal is not a preset")
    pid = env["project_id"]
    mid = method_id or proposal.get("method_id")
    require(mid is not None, "preset draft requires method_id")
    _identifier(mid, "method_id")

    merged = {}
    for key in ("parameters", "overrides", "base_overrides"):
        part = proposal.get(key)
        if part is not None:
            require(type(part) is dict, "preset proposal overrides must be objects")
            merged.update(part)
    inner = proposal.get("preset")
    if inner is not None:
        require(type(inner) is dict, "preset field must be an object")
        for k, v in (inner.get("parameters") or {}).items():
            merged[k] = v
    # Also accept dimension-shaped preset parameters.
    dims_raw = proposal.get("dimensions")
    if dims_raw is not None:
        require(type(dims_raw) is dict and set(dims_raw) <= set(DIMENSIONS), "unknown dimension in preset draft")
        for d, mapping in dims_raw.items():
            require(type(mapping) is dict, "dimension mapping must be dict")
            merged.update(mapping)

    preset_id = proposal.get("preset_id") or (inner or {}).get("preset_id")
    if not preset_id:
        preset_id = _slug_id(proposal.get("title") or "preset", {"proposal": proposal})
    _identifier(preset_id, "preset_id")

    sources = proposal.get("sources")
    if sources is not None:
        require(type(sources) in (list, tuple), "preset sources must be a list")
        sources = tuple(sources)
    else:
        sources = ()
    return new_preset(
        pid, preset_id, mid, env["revision"], parameters=merged,
        title=proposal.get("title") if type(proposal.get("title")) is str else "",
        method_revision=proposal.get("method_revision"), method_digest=proposal.get("method_digest"),
        sources=sources, origin=env["origin"],
    )


def builtin_presets(project_id="default", method_id=None):
    _project_id(project_id)
    rows = (
        ("lora_sft_domain_baseline", "lora_sft", "LoRA SFT 基线预设（seed=0）",
         {"rank": 8, "learning_rate": 1e-4, "max_steps": 100, "max_length": 128, "seed": 0}),
        ("lora_sft_cosine_warmup", "lora_sft", "LoRA SFT cosine + warmup 预设",
         {"rank": 16, "learning_rate": 1e-4, "max_steps": 200, "lr_scheduler_type": "cosine",
          "warmup_ratio": 0.03, "warmup_steps": 0}),
        ("qlora_nf4_candidate", "qlora", "QLoRA NF4 候选预设（未适配验证）",
         {"rank": 16, "learning_rate": 2e-4, "max_steps": 200, "load_quantization": "nf4",
          "weight_bits": 4, "dtype": "float16", "device": "cuda"}),
        ("logits_kd_local_offline", "logits_kd", "本地离线 Logits KD 预设",
         {"temperature": 2.0, "kd_weight": 0.5, "learning_rate": 1e-4, "max_steps": 100,
          "teacher_source": "local"}),
        ("int8_ptq_cpu_dynamic", "int8_ptq", "CPU 动态 INT8 PTQ 预设",
         {"weight_bits": 8, "target_format": "safetensors"}),
    )
    out = []
    for pid, mid, title, params in rows:
        if method_id is not None and mid != method_id:
            continue
        out.append(new_preset(project_id, pid, mid, 1, title=title, parameters=params))
    return out


# ---------------------------------------------------------------------------
# Conflict rules and adaptation requirements
# ---------------------------------------------------------------------------

CONFLICT_RULES = [
    {"code": "WARMUP_RATIO_STEPS_CONFLICT", "fields": ["warmup_ratio", "warmup_steps"], "dimensions": ["schedule"],
     "severity": "ERROR", "reason": "warmup_ratio 与 warmup_steps 同时大于 0，预热方式二义",
     "resolution": "保留 warmup_ratio 或 warmup_steps 之一（另一个设为 0）"},
    {"code": "FULL_UPDATE_WITH_QUANTIZED_LOAD", "fields": ["adaptation_method", "load_quantization"],
     "dimensions": ["update", "loading"], "severity": "ERROR",
     "reason": "全参数更新方式不能直接使用 NF4/INT8 量化基座加载训练",
     "resolution": "将 load_quantization 设为 none，或将参数更新方式改为 qlora"},
    {"code": "QLORA_LOAD_MODE_CONFLICT", "fields": ["adaptation_method", "load_quantization"],
     "dimensions": ["update", "loading"], "severity": "ERROR",
     "reason": "QLoRA 参数更新要求 NF4 量化基座加载",
     "resolution": "将 load_quantization 设为 nf4，或改用 lora_sft / full_sft"},
    {"code": "NF4_WEIGHT_BITS_MISMATCH", "fields": ["load_quantization", "weight_bits"],
     "dimensions": ["loading", "compression"], "severity": "ERROR",
     "reason": "NF4 加载量化对应 4-bit 权重，与 weight_bits 不一致",
     "resolution": "NF4 加载时保持 weight_bits=4"},
    {"code": "NF4_BACKEND_MISMATCH", "fields": ["load_quantization", "backend"],
     "dimensions": ["loading", "backend"], "severity": "ERROR",
     "reason": "NF4 加载仅声明由 PEFT + bitsandbytes 后端处理，当前后端无 NF4 加载绑定",
     "resolution": "选择 peft_bitsandbytes 后端，或将 load_quantization 改为 none"},
    {"code": "DTYPE_DEVICE_MISMATCH", "fields": ["dtype", "device"], "dimensions": ["loading", "backend"],
     "severity": "ERROR", "reason": "CPU 设备不消费 float16/bfloat16 计算精度设置（原生路由仅 CUDA 启用半精度）",
     "resolution": "CPU 设备使用 dtype=float32，或切换至已验证 CUDA 后端"},
    {"code": "BACKEND_DEVICE_MISMATCH", "fields": ["backend", "device"], "dimensions": ["backend"],
     "severity": "ERROR", "reason": "所选后端不支持目标设备类型",
     "resolution": "按后端 device_options 选择 CPU/CUDA 或更换后端"},
    {"code": "BF16_UNSUPPORTED_ON_SM70", "fields": ["dtype", "compute_capability"],
     "dimensions": ["loading", "backend"], "severity": "ERROR",
     "reason": "计算能力低于 8.0（如 SM70 / V100）不支持 BF16",
     "resolution": "改用 float16 或 float32，或在支持 BF16 的设备上重新探测"},
    {"code": "BF16_HARDWARE_UNVERIFIED", "fields": ["dtype", "compute_capability"],
     "dimensions": ["loading", "backend"], "severity": "WARNING",
     "reason": "请求 BF16 但计算能力未知；不得默认假设硬件支持 BF16",
     "resolution": "由环境探测提供 compute_capability 后再预检"},
    {"code": "NF4_HARDWARE_BASELINE_NOT_MET", "fields": ["load_quantization", "compute_capability"],
     "dimensions": ["loading", "backend"], "severity": "ERROR",
     "reason": "计算能力低于 6.0，不满足 NF4 硬件基线（qlora_preflight）",
     "resolution": "使用满足计算能力 >= 6.0 的 GPU 或改换非 NF4 路线"},
    {"code": "BACKEND_HARDWARE_SUPPORT_UNVERIFIED", "fields": ["load_quantization", "backend"],
     "dimensions": ["loading", "backend"], "severity": "WARNING",
     "reason": "NF4/QLoRA 硬件与 bitsandbytes 内核支持尚未通过实测预检",
     "resolution": "执行环境探测与 qlora_preflight 并补充原生内核/反向证据"},
    {"code": "GKD_PURE_KD_WEIGHT_REQUIRED", "fields": ["kd_weight"], "dimensions": ["optimization"],
     "severity": "ERROR", "reason": "GKD on-policy 原生路由要求纯散度目标 kd_weight == 1.0",
     "resolution": "将 kd_weight 设为 1.0（如需硬标签 CE 混合请使用其他 KD 路由）"},
    {"code": "OPTIMIZER_BACKEND_MISMATCH", "fields": ["optimizer", "backend"],
     "dimensions": ["optimization", "backend"], "severity": "ERROR",
     "reason": "原生训练适配器硬编码 optim=adamw_torch，不消费所选优化器",
     "resolution": "原生路由使用 adamw_torch，或为自定义优化器补后端适配"},
    {"code": "TEACHER_REQUIRED", "fields": ["teacher_source", "teacher_output"],
     "dimensions": ["backend", "objective"], "severity": "ERROR",
     "reason": "该方法需要教师输出，但 teacher_source 设为 none",
     "resolution": "选择 local 或符合路由要求的教师来源"},
    {"code": "HOSTED_ROUTE_DOES_NOT_EXPOSE_REQUIRED_OUTPUT", "fields": ["teacher_source", "teacher_output"],
     "dimensions": ["backend", "objective"], "severity": "ERROR",
     "reason": "托管 DeepSeek Flash 路由不提供 logits/hidden_states 监督输出",
     "resolution": "改用 local 本地教师或改用文本响应类蒸馏方法"},
    {"code": "COMPRESSION_FORMAT_BITS_CONFLICT", "fields": ["weight_bits", "target_format"],
     "dimensions": ["compression"], "severity": "ERROR",
     "reason": "目标压缩格式不支持所选 weight_bits 位宽",
     "resolution": "选择格式支持的位宽（GGUF: 4/8；packed_int8: 8；safetensors: 4/8/16/32）"},
    {"code": "INT8_PTQ_BITS_FIXED", "fields": ["weight_bits", "backend"], "dimensions": ["compression", "backend"],
     "severity": "ERROR", "reason": "原生 export_int8_cpu 固定动态 INT8（weight_bits=8），不支持其他位宽",
     "resolution": "原生 INT8 路线保持 weight_bits=8"},
    {"code": "MOE_STRUCTURE_REQUIRED", "fields": ["architecture"], "dimensions": ["objective"],
     "severity": "ERROR", "reason": "expert_prune 需要 MoE 模型结构，当前声明为 dense",
     "resolution": "绑定 MoE 学生模型或更换稠密剪枝方法"},
    {"code": "REQUIRED_DATA_VIEW_NOT_DECLARED", "fields": ["data_purposes"], "dimensions": ["objective"],
     "severity": "ERROR", "reason": "上下文声明的数据用途缺少该方法所需数据视图",
     "resolution": "准备并声明符合角色隔离的数据用途视图（不等同于数据准入）"},
    {"code": "REQUIRED_TEACHER_OUTPUT_NOT_WITNESSED", "fields": ["teacher_output"], "dimensions": ["objective"],
     "severity": "ERROR", "reason": "已声明的本地教师输出见证不包含该方法所需 teacher_output",
     "resolution": "提供具备对应输出能力的教师或补充教师输出见证"},
]
_CONFLICT_RULE_MAP = {r["code"]: r for r in CONFLICT_RULES}


def _adaptation_requirements(method_id, catalog_method_id, support_level, *, profile, selected_backend):
    reqs = {}

    def add(rid, kind, code, title, detail, dimension, source, *, artifacts=(), packages=(), fields=(), blocking=True):
        if rid not in reqs:
            reqs[rid] = {
                "requirement_id": rid, "kind": kind, "code": code, "title": title, "detail": detail,
                "dimension": dimension, "source": source, "required_artifacts": list(artifacts),
                "packages": list(packages), "fields": list(fields), "blocking": blocking, "runnable": False,
            }

    m = method_pool.METHODS.get(method_id)
    default_backend = profile["default_backend"]
    backend_meta = BACKENDS.get(selected_backend, BACKENDS["unadapted_external"])
    b_packages = list(backend_meta.get("packages", []))

    if selected_backend != default_backend and support_level in ("BACKEND_ADAPTER_REQUIRED",):
        add("backend-binding:" + str(selected_backend), "backend", "SELECTED_BACKEND_NOT_BOUND",
            "所选候选后端尚未绑定该方法的原生路线",
            "方法默认候选后端为 " + default_backend + "，当前选择 " + str(selected_backend) +
            "；后端选择仅为提案，需补参数消费核对与适配器绑定。",
            "backend", "L3 04B 后端消费核对 / README 算法收录不等于后端适配",
            artifacts=["AdapterSupport 证据（adapter_version, evidence_digest, state=VERIFIED）"],
            packages=b_packages)

    if support_level == "ADAPTATION_REQUIRED":
        add("method-adapter:" + method_id, "adapter", "EXTERNAL_METHOD_IMPLEMENTATION_MISSING",
            "缺少该方法的原生/后端执行适配实现",
            "方法 " + method_id + " 未绑定平台已登记实现（相近目录参考: " + str(catalog_method_id) +
            "）；论文/GitHub 文本和引用仅作数据，需独立实现 Spec 契约、受控工作器入口与回执校验。",
            "backend", "R6 L3 04A: 仅收录不能执行，缺实现输出适配需求；02A: 代码仓仅登记线索",
            artifacts=["独立适配器模块与强类型 Spec dataclass", "离线有界 CPU smoke 与非有限损失/异常负例证据",
                       "原生输出文件与重载校验（reload verifier）", "外部代码许可证与依赖隔离审查"],
            packages=b_packages)

    if support_level in ("BACKEND_ADAPTER_REQUIRED", "RESEARCH_CONDITION") and method_id in method_pool.METHODS:
        cand = m.backend_candidate if m else selected_backend
        add("backend-adapter:" + str(selected_backend) + ":" + method_id, "backend", "BACKEND_ADAPTER_NOT_IMPLEMENTED",
            "候选后端适配未实现：" + str(cand),
            "目录 backend_candidate 为 " + str(cand) + "，当前后端键 " + str(selected_backend) +
            "；需在后端适配器中显式映射方法算法步骤与参数，禁止用其他算法替代执行。",
            "backend", "contracts/method_pool.py MethodDefinition.backend_candidate; sources.md",
            artifacts=["方法专用 backend adapter 与参数消费映射表（native parameter / config key）",
                       "目标产物重载与数值一致性证据", "适配器版本锁定与硬件预检"],
            packages=b_packages, fields=["backend"])

    if support_level in ("NATIVE_ADAPTER_UNMAPPED", "NATIVE_PROBE_ONLY") and method_id in method_pool.METHODS:
        adapter_note = {
            "NATIVE_ADAPTER_UNMAPPED": "已有原生适配/规范但未声明该方法的 Recipe v1 执行能力绑定",
            "NATIVE_PROBE_ONLY": "仅有原生有界探针代码，尚未形成完整方法执行路线与模型级资格",
        }[support_level]
        add("native-route-mapping:" + method_id, "adapter", "NATIVE_ROUTE_INCOMPLETE",
            adapter_note, "方法 " + method_id + " 的原生代码存在明确适用范围（CPU/精度/模型结构/探针约束），" +
            "需在保持这些不变量下补正式执行封装与失败回执。",
            "backend", m.backend_candidate if m else "method_pool", packages=b_packages)

    # Recipe capability registration / binding for any non NATIVE_RECIPE_MAPPED catalog method.
    if support_level != "NATIVE_RECIPE_MAPPED":
        reg_candidates = [c for c in _candidate_capability_info(method_id) if c["registered"]]
        add("recipe-capability:" + method_id, "capability", "RECIPE_CAPABILITY_BINDING_REQUIRED",
            "缺少该方法已绑定并可验证的 Recipe v1 能力",
            "需在 contracts/recipe.py CAPABILITIES 与 RecipeDefinition 图中声明输入/输出端口、参数空间及条件边；"
            "已有候选注册能力也需显式绑定到本方法并补适配证据。候选目标: " +
            (", ".join(c["capability_id"] for c in reg_candidates) or "待定义新方法能力 ID"),
            "backend", "contracts/recipe.py CAPABILITIES / AdapterSupport; L2 模板绑定具体方法版本与能力",
            artifacts=["RecipeDefinition schema_version=1 模板与 validate_graph 通过证据",
                       "CapabilityDefinition params 与端口类型/角色/view 声明",
                       "AdapterSupport(state='VERIFIED', adapter_version, evidence_digest) 凭据"],
            fields=["backend"])
        # Recipe-unwired native parameters summary (non-silent mapping requirement).
        unwired_native = []
        for k in _FIELD_NAMES:
            if not _in_method_space(k, method_id, method_id in method_pool.METHODS):
                continue
            spec = _method_field_spec(k, method_id, method_id in method_pool.METHODS, profile)
            if spec["native_consumed"] and not spec["recipe_wired"]:
                unwired_native.append(k)
        if unwired_native:
            add("parameter-mapping:" + method_id, "parameter_binding", "RECIPE_PARAMETER_BINDING_REQUIRED",
                "原生消费参数未接入 Recipe v1 参数空间",
                "下列参数被原生 Spec/代码消费但未在已映射 Recipe 能力参数中声明；编译 Recipe 时不得静默丢弃：" +
                "、".join(unwired_native),
                "optimization", "recipe.CAPABILITIES params 与 describe_parameters / lora_unwired_parameters",
                artifacts=["RecipeDefinition parameters 与 stage.parameters 引用绑定", "未消费参数拒绝测试"],
                fields=sorted(unwired_native), blocking=True)
        if "prune_fraction" in FIELD_SPECS and _in_method_space("prune_fraction", method_id, method_id in method_pool.METHODS):
            add("prune-index-mapping:" + method_id, "parameter_binding", "PRUNE_FRACTION_TO_INDEX_ADAPTER_REQUIRED",
                "剪枝比例需转换为显式结构保留索引",
                "prune_fraction 是提案比例参数；原生 physical.py 消费显式 keep_layers/keep 索引元组，需确定性选择规则与映射摘要。",
                "compression", "adapters/pruning/physical.py prune_dense_depth / prune_moe_experts",
                artifacts=["基于 prune_fraction 与模型层数的确定性 keep 索引计算", "GQA/MoE 结构约束检查"],
                fields=["prune_fraction"])

    # Specific grounded implementation holds from native modules.
    if method_id == "explanation_kd":
        add("verifier:explanation", "verifier", "INDEPENDENT_EXPLANATION_VERIFIER_NOT_AVAILABLE",
            "缺少独立解释验证器", "response.py prepare_response_sft 对 explanation_kd 固定返回 HOLD (EXPLANATION_HOLD)，" +
            "不得把未验证解释当作已验证监督信号。",
            "objective", "adapters/distillation/response.py EXPLANATION_HOLD",
            artifacts=["独立解释验证器适配与资格回执", "verified_explanations 数据准入证据"], fields=["teacher_output"])
    if method_id == "qlora" or selected_backend == "peft_bitsandbytes":
        add("hardware:qlora_nf4", "hardware", "QLORA_NF4_KERNEL_AND_HARDWARE_UNVERIFIED",
            "QLoRA NF4 内核与硬件支持待验证",
            "qlora_preflight 检查 bitsandbytes 安装、compute_capability >= (6, 0) 与可用 VRAM，并固定返回 " +
            "HOLD / NATIVE_4BIT_KERNEL_AND_BACKWARD_UNVERIFIED；需补原生 4-bit 内核与反向小步实测。",
            "backend", "adapters/training/efficient.py qlora_preflight",
            artifacts=["bitsandbytes 版本锁定与环境快照", "compute_capability >= 6.0 与 VRAM 观察",
                       "NF4 前向/反向与重载原生回执"], packages=["bitsandbytes"], fields=["backend", "device"])
    if support_level == "RESEARCH_CONDITION":
        detail = "研究条件保留方法须先产出可复核的正反证据与安全边界评估。"
        if method_id == "grpo":
            detail = "sources.md 明确 GRPO 奖励可信度保留研究条件；需验证奖励函数/verifier 不可被投机及 FIT 任务隔离。"
            add("research:reward-verifier", "research_evidence", "GRPO_REWARD_CREDIBILITY_UNPROVEN",
                "GRPO 奖励可信度证据缺失", detail, "objective",
                "docs/implementation/0.1.0/R6/sources.md; adapters/training/advanced.py FIT_REWARD_TASKS_AND_VERIFIER",
                artifacts=["FIT_REWARD_TASKS_AND_VERIFIER 数据契约与 verifier_digest 认证",
                           "奖励投机动抗/负例评估与独立评测隔离协议"], fields=["training_objective"])
        else:
            add("research-condition:" + method_id, "research_evidence", "RESEARCH_CONDITION_RETAINED",
                "研究条件保留证据要求", detail, "objective",
                "method_pool priority=P2 / sources.md 研究条件保留边界",
                artifacts=["独立复现实验协议与正/负证据", "与主线的资源隔离和回退方案"])
    # Teacher data / output provenance note as non-blocking data requirement for teacher methods.
    if m is not None and m.teacher_output != "none" and support_level != "NATIVE_RECIPE_MAPPED":
        add("teacher-output-contract:" + method_id, "data", "TEACHER_OUTPUT_AND_DATA_CONTRACT_REQUIRED",
            "教师输出与数据视图契约", "方法要求 teacher_output=" + m.teacher_output + "；数据角色与视图必须满足 " +
            str(method_pool.DATA[m.data_purpose]) + "，且教师输出需在运行时提供真实见证。",
            "objective", "method_pool.MethodDefinition teacher_output/data_purpose; L2 数据角色隔离",
            artifacts=["FIT/校准数据角色视图引用", "教师模型/路由身份与输出能力见证"], fields=["teacher_output"], blocking=True)

    order_rank = {d: i for i, d in enumerate(DIMENSIONS)}
    return sorted(reqs.values(), key=lambda r: (r["dimension"] in order_rank and order_rank[r["dimension"]] or 0,
                                               r["requirement_id"]))


# ---------------------------------------------------------------------------
# Schema builder: MethodRevision + Preset -> schema
# ---------------------------------------------------------------------------

def _match_rule(rule, values):
    if rule is None:
        return True
    require(type(rule) is dict, "applicable_when rule must be an object")
    if "all" in rule:
        return all(_match_rule(r, values) for r in rule["all"])
    if "any" in rule:
        return any(_match_rule(r, values) for r in rule["any"])
    require("field" in rule, "applicable_when rule requires field")
    v = values.get(rule["field"])
    if "eq" in rule:
        return v == rule["eq"]
    if "ne" in rule:
        return v != rule["ne"]
    if "in" in rule:
        return v in rule["in"]
    raise ContractError("unsupported applicable_when operator")


def _parse_cc(value):
    if value is None:
        return None
    if type(value) is str:
        if not value.strip():
            return None
        require(re.fullmatch(r"\d+\.\d+", value.strip()) is not None, "invalid compute_capability string")
        a, b = value.strip().split(".", 1)
        return (int(a), int(b))
    if type(value) in (tuple, list) and len(value) == 2:
        a, b = value
        require(type(a) is int and type(b) is int and a >= 0 and b >= 0, "invalid compute_capability tuple")
        return (a, b)
    raise ContractError("compute_capability must be 'major.minor' string, (major, minor) or None")


def _normalize_context(context):
    context = {} if context is None else context
    require(type(context) is dict, "context must be an object")
    allowed = {"architecture", "compute_capability", "teacher_outputs", "data_purposes"}
    unknown = sorted(set(context) - allowed)
    require(not unknown, "unknown method context keys: " + ", ".join(unknown))
    architecture = context.get("architecture", "unknown")
    require(architecture in ("dense", "moe", "unknown"), "invalid context architecture")
    cc = _parse_cc(context["compute_capability"]) if "compute_capability" in context else None

    teacher_outputs = None
    if "teacher_outputs" in context and context["teacher_outputs"] is not None:
        tv = context["teacher_outputs"]
        require(type(tv) in (list, tuple) and all(x in method_pool.TEACHER_OUTPUTS for x in tv),
                "invalid context teacher_outputs")
        teacher_outputs = sorted(set(tv))
    data_purposes = None
    if "data_purposes" in context and context["data_purposes"] is not None:
        dv = context["data_purposes"]
        require(type(dv) in (list, tuple) and all(x in method_pool.DATA and x != "none" for x in dv),
                "invalid context data_purposes")
        data_purposes = sorted(set(dv))
    return {"architecture": architecture, "compute_capability": cc,
            "teacher_outputs": teacher_outputs, "data_purposes": data_purposes,
            "compute_capability_supplied": "compute_capability" in context}


def _field_type_error(fname, spec, value, *, code, reason, allowed=None):
    rng = spec.get("range") if spec["type"] in ("integer", "number") else {"type": spec["type"], "options": spec["options"]}
    return FieldError(fname, reason, rng, code=code, allowed=allowed)


def _validate_scalar(fname, spec, v):
    """Validate type, options, pattern and numeric bounds (not visibility/read-only)."""
    if spec["type"] == "integer":
        if type(v) is not int:
            return _field_type_error(fname, spec, v, code="INVALID_PARAMETER_TYPE", reason="integer required")
        try:
            check_value(v, spec["range"])
        except ContractError:
            return _field_type_error(fname, spec, v, code="PARAMETER_OUT_OF_RANGE", reason="parameter out of range")
    elif spec["type"] == "number":
        if not numeric(v, "number"):
            return _field_type_error(fname, spec, v, code="INVALID_PARAMETER_TYPE", reason="finite number required")
        try:
            check_value(v, spec["range"])
        except ContractError:
            return _field_type_error(fname, spec, v, code="PARAMETER_OUT_OF_RANGE", reason="parameter out of range")
    elif spec["type"] == "string":
        if type(v) is not str:
            return _field_type_error(fname, spec, v, code="INVALID_PARAMETER_TYPE", reason="string required")
        if spec.get("options") is not None and v not in spec["options"]:
            return _field_type_error(fname, spec, v, code="INVALID_PARAMETER_VALUE",
                                     reason="value not in allowed options", allowed=spec["options"])
        if spec.get("pattern") and re.fullmatch(spec["pattern"], v) is None:
            return _field_type_error(fname, spec, v, code="INVALID_PARAMETER_VALUE",
                                     reason="value does not match pattern", allowed=None)
    elif spec["type"] == "boolean":
        if type(v) is not bool:
            return _field_type_error(fname, spec, v, code="INVALID_PARAMETER_TYPE", reason="boolean required")
    elif spec["type"] == "list[string]":
        if type(v) is not list or not v or not all(type(x) is str and 0 < len(x) <= 128 for x in v):
            return _field_type_error(fname, spec, v, code="INVALID_PARAMETER_TYPE", reason="non-empty string list required")
    return None


def _evaluate_conflicts(method_id, is_catalog, values, visible_set, ctx):
    active = []

    def trigger(code, *, severity=None, reason=None, values_override=None):
        meta = _CONFLICT_RULE_MAP[code]
        sev = severity or meta["severity"]
        active.append({
            "code": code, "fields": list(meta["fields"]), "dimensions": list(meta["dimensions"]),
            "severity": sev, "reason": reason or meta["reason"], "resolution": meta["resolution"],
            "values": values_override if values_override is not None else {f: values.get(f) for f in meta["fields"]},
            "runnable": False,
        })

    if _is_num(values.get("warmup_ratio")) and _is_num(values.get("warmup_steps")):
        if values["warmup_ratio"] > 0 and values["warmup_steps"] > 0:
            trigger("WARMUP_RATIO_STEPS_CONFLICT")

    load_q = values.get("load_quantization")
    adapt = values.get("adaptation_method")
    if adapt == "full" and load_q in ("nf4", "int8"):
        trigger("FULL_UPDATE_WITH_QUANTIZED_LOAD")
    if adapt == "qlora" and load_q != "nf4":
        trigger("QLORA_LOAD_MODE_CONFLICT")
    if load_q == "nf4" and values.get("weight_bits") != 4:
        trigger("NF4_WEIGHT_BITS_MISMATCH")
    if load_q == "nf4" and values.get("backend") != "peft_bitsandbytes":
        trigger("NF4_BACKEND_MISMATCH")

    device = values.get("device")
    dtype = values.get("dtype")
    backend = values.get("backend")
    cc = ctx["compute_capability"] if ctx["compute_capability_supplied"] else _parse_cc(values.get("compute_capability") or "")
    is_cuda = device == "cuda"

    if device == "cpu" and dtype in ("float16", "bfloat16"):
        trigger("DTYPE_DEVICE_MISMATCH")
    bmeta = BACKENDS.get(backend)
    if bmeta is not None and device not in bmeta["device_options"]:
        trigger("BACKEND_DEVICE_MISMATCH")
    if dtype == "bfloat16" and is_cuda:
        if cc is not None and cc < (8, 0):
            trigger("BF16_UNSUPPORTED_ON_SM70")
        elif cc is None:
            trigger("BF16_HARDWARE_UNVERIFIED")

    if load_q == "nf4" or adapt == "qlora":
        if is_cuda and cc is not None and cc < (6, 0):
            trigger("NF4_HARDWARE_BASELINE_NOT_MET")
        else:
            trigger("BACKEND_HARDWARE_SUPPORT_UNVERIFIED")

    if method_id == "gkd" and values.get("kd_weight") != 1.0:
        trigger("GKD_PURE_KD_WEIGHT_REQUIRED")
    if values.get("optimizer") != "adamw_torch" and isinstance(backend, str) and (
            backend.startswith("native_") or backend == "trl_distillation"):
        trigger("OPTIMIZER_BACKEND_MISMATCH")

    teacher_out = values.get("teacher_output")
    teacher_src = values.get("teacher_source")
    if teacher_out != "none" and teacher_src == "none":
        trigger("TEACHER_REQUIRED")
    if teacher_out in ("logits", "hidden_states") and teacher_src == "deepseek-flash":
        trigger("HOSTED_ROUTE_DOES_NOT_EXPOSE_REQUIRED_OUTPUT")

    fmt = values.get("target_format")
    wb = values.get("weight_bits")
    if fmt in _FORMAT_BITS and type(wb) is int and wb not in _FORMAT_BITS[fmt]:
        trigger("COMPRESSION_FORMAT_BITS_CONFLICT")
    if method_id == "int8_ptq" and backend == "native_torch_ao" and wb != 8:
        trigger("INT8_PTQ_BITS_FIXED")

    if method_id == "expert_prune" and ctx["architecture"] == "dense":
        trigger("MOE_STRUCTURE_REQUIRED", values_override={"architecture": "dense"})
    if ctx["data_purposes"] is not None and method_id in method_pool.METHODS:
        dp = method_pool.METHODS[method_id].data_purpose
        if dp != "none" and dp not in ctx["data_purposes"]:
            trigger("REQUIRED_DATA_VIEW_NOT_DECLARED", values_override={"data_purposes": ctx["data_purposes"]})
    if (teacher_src == "local" and ctx["teacher_outputs"] is not None and teacher_out != "none"
            and teacher_out not in ctx["teacher_outputs"]):
        trigger("REQUIRED_TEACHER_OUTPUT_NOT_WITNESSED", values_override={"teacher_outputs": ctx["teacher_outputs"]})

    # Deduplicate by code preserving deterministic order.
    seen, deduped = set(), []
    for item in active:
        if item["code"] not in seen:
            seen.add(item["code"])
            deduped.append(item)
    return deduped


def method_schema(method_revision, preset=None, *, overrides=None, project_id=None, context=None):
    # Coerce method revision (MethodRevision, canonical dict, Chat draft dict, or method_id string).
    if isinstance(method_revision, MethodRevision):
        mr = method_revision
    elif type(method_revision) is str:
        mr = new_method_revision(project_id or "default", method_revision, 1)
    elif type(method_revision) is dict:
        if "proposal" in method_revision or "draft" in method_revision:
            mr = method_revision_from_draft(method_revision, project_id=project_id)
        elif "project_id" not in method_revision and project_id is not None:
            mr = method_revision_from_draft(method_revision, project_id=project_id)
        else:
            mr = MethodRevision.from_dict(method_revision)
    else:
        raise ContractError("method_revision must be MethodRevision, dict, draft or method_id string")

    if project_id is not None:
        _project_id(project_id)
        if mr.project_id != project_id:
            raise ContractError("cross-project method access")

    ctx = _normalize_context(context)
    preset_params = {}
    if preset is None:
        preset_obj = None
    elif isinstance(preset, Preset):
        preset_obj = preset
    elif type(preset) is str:
        choices = {p.preset_id: p for p in builtin_presets(mr.project_id)}
        if preset not in choices:
            raise FieldError("preset", "unknown builtin preset id", None,
                             code="UNKNOWN_PRESET", allowed=sorted(choices))
        preset_obj = choices[preset]
    elif type(preset) is dict:
        if "proposal" in preset or "draft" in preset:
            preset_obj = preset_from_draft(preset, project_id=mr.project_id)
        elif any(k in preset for k in ("preset_id", "id", "method_id", "method_digest", "method_revision", "parameters")):
            if any(k in preset for k in ("method_digest", "method_revision", "preset_id", "id")) and "parameters" in preset:
                preset_obj = Preset.from_dict(preset)
            else:
                # Inline Preset record missing optional identity fields.
                raw_preset = dict(preset)
                preset_obj = new_preset(
                    raw_preset.get("project_id", mr.project_id),
                    raw_preset.get("preset_id") or raw_preset.get("id") or "inline-preset",
                    raw_preset.get("method_id", mr.method_id), raw_preset.get("revision", 1),
                    parameters=raw_preset.get("parameters") or {}, title=raw_preset.get("title"),
                    method_revision=raw_preset.get("method_revision"), method_digest=raw_preset.get("method_digest"),
                    sources=tuple(raw_preset.get("sources") or ()),
                )
        else:
            # Plain parameter mapping treated as inline preset overrides.
            preset_obj = new_preset(mr.project_id, "inline-overrides", mr.method_id, 1,
                                    parameters=preset, title="内联参数覆盖")
    else:
        raise ContractError("preset must be Preset, dict or None")

    if preset_obj is not None:
        preset_params = preset_obj.parameters
        if preset_obj.project_id != mr.project_id:
            raise ContractError("cross-project preset reuse requires explicit import_preset")
        if preset_obj.method_id != mr.method_id:
            raise FieldError("preset.method_id", "preset targets a different method", None, code="PRESET_METHOD_MISMATCH")
        if preset_obj.method_revision is not None and preset_obj.method_revision != mr.revision:
            raise FieldError("preset.method_revision", "preset pinned to a different method revision", None,
                             code="PRESET_METHOD_REVISION_MISMATCH")
        if preset_obj.method_digest is not None and preset_obj.method_digest != mr.digest:
            raise FieldError("preset.method_digest", "preset pinned to a different method digest", None,
                             code="PRESET_METHOD_DIGEST_MISMATCH")

    if overrides is None:
        overrides = {}
    require(type(overrides) is dict and all(type(k) is str for k in overrides), "overrides must be a string-keyed dict")
    overrides = _copy(overrides, "overrides")
    _check_no_authority(overrides, "overrides")

    profile = _profile_for(mr.method_id, mr.catalog_method_id)
    is_catalog = profile["is_catalog"]
    catalog_id = mr.catalog_method_id if mr.catalog_method_id in method_pool.METHODS else None
    catalog_m = method_pool.METHODS[catalog_id] if catalog_id in method_pool.METHODS else None

    specs = {name: _method_field_spec(name, mr.method_id, is_catalog, profile) for name in _FIELD_NAMES}
    method_defaults = {name: specs[name]["default"] for name in _FIELD_NAMES}
    method_defaults["alpha"] = 2 * int(method_defaults["rank"])

    mr_explicit = {k: mr.parameters[k] for k in mr.explicit_parameters if k in mr.parameters}
    attempted = dict(method_defaults)
    origin_kind = {k: "default" for k in _FIELD_NAMES}
    origin_label = {k: specs[k]["default_source"] for k in _FIELD_NAMES}

    def apply_layer(mapping, kind, label):
        for k, v in mapping.items():
            attempted[k] = v
            origin_kind[k] = kind
            origin_label[k] = label

    apply_layer(mr_explicit, "method", "method_revision:r" + str(mr.revision))
    if preset_obj is not None and preset_params:
        apply_layer(preset_params, "preset", "preset:" + preset_obj.preset_id + "@" + str(preset_obj.revision))
    apply_layer(overrides, "override", "override")

    # Preserve every attempted field outside FIELD_SPECS as UNKNOWN_PARAMETER (never silently dropped).
    param_errors = {}
    unconsumed = {}
    for k in sorted(attempted):
        if k not in FIELD_SPECS:
            param_errors[k] = FieldError(k, "未知参数（不在方法配置参数空间中）", None,
                                         code="UNKNOWN_PARAMETER", allowed=sorted(_FIELD_NAMES))

    # Pass 1: scalar type/options/range validation for non-derived fields.
    # Invalid explicit values fall back to method defaults in `values` for display/rule stability,
    # and their attempted values are preserved in unconsumed_parameters + field_errors.
    values = dict(method_defaults)
    for k in _FIELD_NAMES:
        if k == "alpha" or k in param_errors:
            continue
        err = _validate_scalar(k, specs[k], attempted[k])
        if err is not None:
            param_errors[k] = err
        else:
            values[k] = attempted[k]

    # Derived alpha uses validated rank.
    values["alpha"] = 2 * values["rank"] if type(values["rank"]) is int else method_defaults["alpha"]

    # Pass 2: visibility and read-only checks on final validated dimension values.
    visible_fields = {}
    for k in _FIELD_NAMES:
        spec = specs[k]
        visible_fields[k] = bool(spec["in_method_space"]) and _match_rule(spec["applicable_when"], values)

    visible_list = [k for k in _FIELD_NAMES if visible_fields[k]]
    editable_list = [k for k in visible_list if specs[k]["editable"]]
    allowed_override_keys = sorted(editable_list)

    for k in _FIELD_NAMES:
        spec = specs[k]
        explicit = origin_kind[k] != "default"
        if not explicit or k in param_errors:
            continue
        if not visible_fields[k]:
            param_errors[k] = _field_type_error(
                k, spec, attempted[k], code="INAPPLICABLE_PARAMETER",
                reason="参数 " + k + " 不适用于当前训练方式或当前维度取值组合",
                allowed=allowed_override_keys)
            if k != "alpha":
                values[k] = method_defaults[k]
            continue
        if k == "alpha":
            if attempted[k] != values["alpha"]:
                param_errors[k] = _field_type_error(
                    k, spec, attempted[k], code="READ_ONLY_PARAMETER",
                    reason="alpha 由原生 2*rank 派生，只读不可独立覆盖")
        elif spec["read_only"] and attempted[k] != values[k]:
            param_errors[k] = _field_type_error(
                k, spec, attempted[k], code="READ_ONLY_PARAMETER",
                reason="参数在当前原生/方法契约中只读，尝试值与固定值不一致")

    visible_list = [k for k in _FIELD_NAMES if visible_fields[k]]
    editable_list = [k for k in visible_list if specs[k]["editable"]]
    parameters = {k: _copy(values[k]) for k in visible_list}

    # Assemble field_errors: parameter field errors first in canonical field order, then conflict errors.
    field_errors = []
    unconsumed = {}
    for k in _FIELD_NAMES + tuple(sorted(k for k in param_errors if k not in FIELD_SPECS)):
        if k not in param_errors:
            continue
        err = param_errors[k]
        if origin_kind.get(k, "default") != "default":
            d = err.field_dict()
            d["value"] = _copy(attempted[k])
            d["dimension"] = specs[k]["dimension"] if k in specs else None
            field_errors.append(d)
            unconsumed[k] = {"value": _copy(attempted[k]), "code": err.code, "reason": err.reason,
                             "origin": origin_label.get(k, "unknown")}
        else:
            field_errors.append({**err.field_dict(), "dimension": specs[k]["dimension"] if k in specs else None})

    # Conflict evaluation on complete validated values.
    active_conflicts = _evaluate_conflicts(mr.method_id, is_catalog, values, set(visible_list), ctx)
    error_conflicts = [c for c in active_conflicts if c["severity"] == "ERROR"]
    warning_conflicts = [c for c in active_conflicts if c["severity"] != "ERROR"]

    existing_pairs = {(e["field"], e["code"]) for e in field_errors}
    for c in error_conflicts:
        primary = c["fields"][0] if c["fields"] else "conflict"
        rng = specs[primary]["range"] if primary in specs else None
        key = (primary, c["code"])
        if key not in existing_pairs:
            existing_pairs.add(key)
            field_errors.append({"field": primary, "reason": c["reason"], "range": rng, "code": c["code"],
                                 "fields": c["fields"], "dimensions": c["dimensions"], "severity": "ERROR"})

    config_valid = not field_errors and not error_conflicts

    # Support and adaptation requirements.
    selected_backend = values["backend"] if values["backend"] in BACKENDS else profile["default_backend"]
    method_level = _catalog_support_level(mr.method_id) if is_catalog else None
    effective_level = _effective_support_level(mr.method_id, selected_backend) if is_catalog else "ADAPTATION_REQUIRED"
    adaptation_reqs = _adaptation_requirements(
        mr.method_id, catalog_id, effective_level, profile=profile, selected_backend=selected_backend)
    adaptation_needed = effective_level != "NATIVE_RECIPE_MAPPED" or bool(
        selected_backend != profile["default_backend"] and adaptation_reqs)
    if effective_level != "NATIVE_RECIPE_MAPPED":
        adaptation_needed = True
    state = "CONFLICT" if not config_valid else ("ADAPTATION_REQUIRED" if adaptation_needed else "SCHEMA_VALID_NOT_EXECUTABLE")

    # Field specs enriched for UI rendering (compatible with StudioPanels and MethodPanel conventions).
    all_specs, parameter_schema, native_editable_specs, read_only_params, unwired_params = {}, {}, {}, {}, {}
    for k in _FIELD_NAMES:
        spec = _copy(specs[k])
        spec["value"] = _copy(values[k])
        spec["visible"] = visible_fields[k]
        spec["applicable"] = visible_fields[k]
        spec["in_method_space"] = specs[k]["in_method_space"]
        spec["value_source"] = {"default": "method_default", "method": "method_revision",
                                "preset": "preset", "override": "override"}[origin_kind[k]]
        spec["parameter_source"] = origin_label[k]
        spec["default_source"] = specs[k]["source"]
        all_specs[k] = spec
        if visible_fields[k] and spec["editable"]:
            parameter_schema[k] = _copy(spec)
            native_editable_specs[k] = {"name": k, "type": spec["type"], "range": _copy(spec["range"]),
                                        "default": _copy(spec["default"])}
        if visible_fields[k] and spec["read_only"]:
            read_only_params[k] = _copy(spec)
        if visible_fields[k] and spec["native_consumed"] and not spec["recipe_wired"]:
            unwired_params[k] = _copy(spec)

    mapped_caps = list(catalog_m.existing_capabilities) if (is_catalog and catalog_m is not None) else []
    supported_params = sorted({p for cap_id in mapped_caps for p, _ in CAPABILITIES[cap_id].params})
    cap_candidates = []
    if mapped_caps:
        for cap_id in mapped_caps:
            cap_candidates.append({"capability_id": cap_id, "registered": True,
                                   "params": {k: v for k, v in CAPABILITIES[cap_id].params}})
    for cand in _candidate_capability_info(mr.method_id) if is_catalog else []:
        if all(c["capability_id"] != cand["capability_id"] for c in cap_candidates):
            cap_candidates.append(cand)
    primary_cap = None
    if mapped_caps:
        primary_cap = next((c for c in mapped_caps if c.startswith("training.")), mapped_caps[0])
    recipe_projection = {
        "capability_id": primary_cap,
        "registered_capability": bool(primary_cap),
        "mapped_capabilities": list(mapped_caps),
        "candidate_capabilities": cap_candidates,
        "supported_parameters": supported_params,
        "unmapped_parameters": sorted(k for k in visible_list if not specs[k]["recipe_wired"]),
        "parameter_map": {k: (k if specs[k]["recipe_wired"] else None) for k in visible_list},
        "status": ("NO_BOUND_CAPABILITY" if not mapped_caps else
                   ("MAPPED_PARTIAL" if any(not specs[k]["recipe_wired"] for k in visible_list) else "MAPPED_FULL")),
        "note": "Recipe 投影只反映已映射 CAPABILITIES 的参数消费；未映射参数不得静默丢弃或假设已消费。",
    }

    # Diff of method defaults vs effective visible parameters (StudioPanels compatible shape).
    base_for_diff = {k: method_defaults[k] for k in visible_list}
    diff_sources = {k: ("override" if origin_kind[k] == "override" else
                        ("preset" if origin_kind[k] == "preset" else
                         ("method_revision" if origin_kind[k] == "method" else "default")))
                    for k in visible_list}
    diff = parameter_diff(base_for_diff, parameters, sources=diff_sources)
    value_sources = {k: diff_sources[k] for k in visible_list}

    reasons = list(dict.fromkeys([c["code"] for c in active_conflicts] +
                                 [e["code"] for e in field_errors if "code" in e] +
                                 ["NATIVE_ROUTE_AND_RECIPE_NOT_AUTHENTICATED"]))
    support_reasons = []
    if not is_catalog:
        support_reasons.append("外部草案方法未绑定平台原生实现")
    elif effective_level != method_level:
        support_reasons.append("所选后端与原生默认绑定不同，按所选后端降级为需后端适配")
    support_reasons.append(SUPPORT_LEVEL_INFO[effective_level]["description"])

    run_blockers = []
    if field_errors:
        run_blockers.append("存在 " + str(len(field_errors)) + " 项参数/范围/只读或组合冲突")
    if adaptation_needed:
        run_blockers.append("当前支持等级为「" + SUPPORT_LEVEL_INFO[effective_level]["label"] + "」，适配需求未闭环")
    run_blockers.append("schema 仅为配置面板与校验结果，不等于 Recipe 编译、数据/教师准入、环境资格或用户显式运行授权")
    run_block_reason = "；".join(run_blockers)

    metadata_preflight = None
    data_requirements = None
    if is_catalog and catalog_m is not None:
        dp_role, dp_view = method_pool.DATA[catalog_m.data_purpose]
        data_requirements = {"data_purpose": catalog_m.data_purpose, "data_role": dp_role, "data_view": dp_view,
                             "teacher_output": catalog_m.teacher_output, "admission": "UNVERIFIED_NOT_ADMITTED"}
        advisory_keys = tuple(method_pool.parameter_spec(mr.method_id).keys())
        advisory_params = {k: values[k] for k in advisory_keys if k in values and numeric(values[k], specs[k]["type"])}
        pf_device = "cpu" if values["device"] == "cpu" else "other_gpu"
        try:
            metadata_preflight = method_pool.preflight(
                mr.method_id, teacher=values.get("teacher_source", "none"),
                teacher_outputs=ctx["teacher_outputs"] or (), architecture=ctx["architecture"],
                data_purposes=ctx["data_purposes"] or (), device=pf_device, parameters=advisory_params)
        except (ContractError, ValueError):
            metadata_preflight = None

    conflict_rules_view = []
    triggered_by_code = {c["code"]: c for c in active_conflicts}
    for meta in CONFLICT_RULES:
        t = triggered_by_code.get(meta["code"])
        row = _copy(meta)
        row["triggered"] = t is not None
        if t is not None:
            row["active_values"] = _copy(t["values"])
        conflict_rules_view.append(row)

    sources_out = _copy(list(mr.sources), "sources")
    if preset_obj is not None:
        for s in preset_obj.sources:
            if all(x["digest"] != s["digest"] for x in sources_out):
                sources_out.append(_copy(s))

    origin = mr.origin
    chat_state = origin.get("chat_state") if origin and isinstance(origin.get("chat_state"), str) else "DRAFT"
    chat_confirmed = chat_state == "CONFIRMED"

    schema_body = {
        "schema": SCHEMA, "schema_version": SCHEMA_VERSION, "version": VERSION,
        "scope": "METHOD_CONFIG_SCHEMA",
        "project_id": mr.project_id,
        "method_id": mr.method_id, "title": mr.title, "revision": mr.revision,
        "method_revision": mr.revision, "method_version": mr.revision, "digest": mr.digest,
        "method_digest": mr.digest, "method_ref": mr.ref, "ref": mr.ref,
        "method": {
            "id": mr.method_id, "method_id": mr.method_id, "title": mr.title, "revision": mr.revision,
            "digest": mr.digest, "ref": mr.ref, "catalog_method_id": catalog_id,
            "family": method_pool.METHODS[mr.method_id].family if is_catalog else None,
            "owner": catalog_m.owner if catalog_m and is_catalog else None,
            "priority": catalog_m.priority if is_catalog else None,
            "method_pool_version": method_pool.VERSION,
            "teacher_output": values.get("teacher_output"),
            "existing_capabilities": list(catalog_m.existing_capabilities) if is_catalog and catalog_m else [],
            "sources": sources_out,
        },
        "preset": None if preset_obj is None else {
            "preset_id": preset_obj.preset_id, "id": preset_obj.preset_id, "title": preset_obj.title,
            "revision": preset_obj.revision, "digest": preset_obj.digest, "method_id": preset_obj.method_id,
            "ref": preset_obj.ref, "imported_from": _copy(preset_obj.imported_from),
        },
        "preset_ref": preset_obj.ref if preset_obj is not None else None,
        "imported_from": _copy(mr.imported_from),
        "sources": sources_out,
        "field_sources": _copy(mr.field_sources, "field_sources"),
        "parameter_sources": {k: origin_label[k] for k in visible_list},
        "value_sources": value_sources,
        "source_warnings": ([] if any(s["kind"] in ("paper", "github", "name", "catalog") for s in sources_out)
                            else ["NO_EXTERNAL_CITATION_DECLARED"]),
        "dimension_keys": list(DIMENSIONS),
        "dimension_labels": dict(DIMENSION_LABELS),
        "dimensions": [
            {"key": d, "label": DIMENSION_LABELS[d], "order": i,
             "fields": [all_specs[k] for k in _FIELD_BY_DIM[d] if k in all_specs],
             "visible_fields": [k for k in _FIELD_BY_DIM[d] if visible_fields[k]],
             "editable_fields": [k for k in _FIELD_BY_DIM[d] if visible_fields[k] and specs[k]["editable"]]}
            for i, d in enumerate(DIMENSIONS)
        ],
        "parameter_schema": parameter_schema,
        "native_editable_specs": native_editable_specs,
        "editable_parameters": editable_list,
        "read_only_parameters": read_only_params,
        "unwired_parameters": unwired_params,
        "parameters": parameters, "resolved_parameters": _copy(parameters),
        "method_defaults": base_for_diff,
        "all_values": {k: _copy(values[k]) for k in _FIELD_NAMES},
        "dimension_values": {d: {k: _copy(values[k]) for k in _FIELD_BY_DIM[d] if k in values} for d in DIMENSIONS},
        "overrides": _copy(overrides), "base_overrides": _copy(preset_params),
        "preset_overrides": _copy(preset_params),
        "unconsumed_parameters": unconsumed,
        "diff": diff,
        "field_errors": field_errors,
        "conflict_rules": conflict_rules_view,
        "conflicts": active_conflicts, "active_conflicts": _copy(active_conflicts),
        "warnings": warning_conflicts,
        "reasons": reasons,
        "config_valid": config_valid, "valid": config_valid,
        "state": state,
        "support_level": effective_level,
        "support": {
            **_copy(SUPPORT_LEVEL_INFO[effective_level]),
            "method_support_level": method_level,
            "default_backend": profile["default_backend"], "selected_backend": selected_backend,
            "backend_bound_to_native": is_catalog and selected_backend == profile["default_backend"],
            "reasons": support_reasons,
        },
        "support_levels": [_copy(SUPPORT_LEVEL_INFO[k]) for k in SUPPORT_LEVELS],
        "adaptation_needed": adaptation_needed,
        "adaptation_requirements": adaptation_reqs,
        "recipe_projection": recipe_projection,
        "data_requirements": data_requirements,
        "metadata_preflight": metadata_preflight,
        "context": {
            "architecture": ctx["architecture"],
            "compute_capability": list(ctx["compute_capability"]) if ctx["compute_capability"] is not None else None,
            "teacher_outputs": _copy(ctx["teacher_outputs"]), "data_purposes": _copy(ctx["data_purposes"]),
        },
        "chat_origin": _copy(origin), "chat_state": chat_state, "chat_confirmed": chat_confirmed,
        "confirmation_grants_execution": False,
        "execution_contract": "RecipeDefinition",
        "execution": {
            "mode": "EXPLICIT_USER_RUN_ONLY", "autostart_allowed": False, "auto_execute": False,
            "requires_user_confirmation": True, "requires_fresh_preflight": True,
            "execution_started": False, "approval": "explicit_run",
        },
        "ui": {
            "layout": "SECTIONED_DIMENSIONS", "preserve_on_conflict": True,
            "input_widgets": {"integer": "InputNumber", "number": "InputNumber", "string": "Select",
                              "boolean": "Switch", "list[string]": "SelectTags"},
            "keep_hidden_values_in_dimension_values": True,
        },
        "runnable": False, "training_authorized": False, "native_verified": False,
        "execution_started": False, "auto_execute": False, "auto_apply": False,
        "requires_user_confirmation": True, "requires_fresh_preflight": True,
        "run_block_reason": run_block_reason,
    }
    sd = digest(schema_body)
    return {**schema_body, "schema_digest": sd, "snapshot_digest": sd}


def validate_method_config(method_revision, preset=None, *, overrides=None, project_id=None, context=None):
    """Non-raising summary view for method config validation endpoints/UI."""
    s = method_schema(method_revision, preset, overrides=overrides, project_id=project_id, context=context)
    return {
        "scope": "METHOD_CONFIG_VALIDATION", "schema_digest": s["schema_digest"],
        "config_valid": s["config_valid"], "valid": s["config_valid"], "state": s["state"],
        "parameters": s["parameters"], "resolved_parameters": s["resolved_parameters"],
        "field_errors": s["field_errors"], "conflicts": s["conflicts"], "warnings": s["warnings"],
        "reasons": s["reasons"], "unconsumed_parameters": s["unconsumed_parameters"],
        "support_level": s["support_level"], "adaptation_requirements": s["adaptation_requirements"],
        "runnable": False, "training_authorized": False, "training_admission_granted": False,
    }


def form_contract():
    """Static frontend form contract: dimensions, widgets, support levels, backends and rules."""
    return {
        "version": VERSION, "schema": SCHEMA, "schema_version": SCHEMA_VERSION,
        "scope": "METHOD_FORM_CONTRACT",
        "dimension_keys": list(DIMENSIONS),
        "dimensions": [{"key": d, "label": DIMENSION_LABELS[d], "order": i} for i, d in enumerate(DIMENSIONS)],
        "dimension_labels": dict(DIMENSION_LABELS),
        "fields": _copy(FIELD_SPECS, "FIELD_SPECS"),
        "support_levels": [_copy(SUPPORT_LEVEL_INFO[k]) for k in SUPPORT_LEVELS],
        "support_level_order": list(SUPPORT_LEVELS),
        "backends": _copy(BACKENDS, "BACKENDS"),
        "conflict_rules": _copy(CONFLICT_RULES, "CONFLICT_RULES"),
        "source_kinds": list(SOURCE_KINDS),
        "advisory_parameters": _copy({k: list(v) for k, v in method_pool.PARAMETERS.items()}, "advisory_parameters"),
        "execution_policy": {
            "execution_contract": "RecipeDefinition", "approval": "explicit_run",
            "auto_execute": False, "auto_apply": False, "requires_user_confirmation": True,
            "requires_fresh_preflight": True,
            "chat_intent": "method", "chat_draft_endpoint": "/chats/{session_id}/import|messages",
            "confirm_endpoint": "/drafts/{session_id}/confirm",
            "note": "confirm 仅确认草案版本，不授予训练授权；执行必须另行走模板编译、计划预检与显式运行。",
        },
        "runnable": False, "training_authorized": False, "native_verified": False,
    }
