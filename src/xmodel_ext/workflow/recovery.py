"""Server-owned native engineering handler for the typed prune/recovery Recipe.

No general HTTP exposure or caller-supplied handler registry. Existing run_graph
is the only graph executor; application admission remains a separate concern.
"""
from pathlib import Path
from ..contracts import ModelRef,RecipeDefinition,canonical,digest,loads,require
from ..contracts.identity import RecoveryReceipt
from ..data.inventory import DataView
from ..adapters.training import _files
from ..adapters.training.full_sft import FullSFTSpec,supervision_from_registry
from ..adapters.pruning.recovery import recover_depth_cpu
from .engine import StageResult,Value

CAP="pruning.depth_recovery"
VERSION="native-qwen3-depth-recovery-cpu-v1"

def recovery_recipe():
    return RecipeDefinition.from_json(canonical({
      "schema_version":1,"recipe_id":"dense-depth-recovery","revision":"1.0.0",
      "title":"Dense depth pruning and SFT recovery","objective":"domain_specialization","method_refs":[],
      "inputs":{"student":{"type":"ModelRef","role":"student"},
                "fit":{"type":"DatasetManifest","role":"FIT","view":"FIT_SOURCE_MANIFEST"},
                "dev":{"type":"DatasetManifest","role":"DEV_SELECTION","view":"DEV_CORPUS_TEXT"},
                "retention":{"type":"DatasetManifest","role":"RETENTION","view":"RETENTION_CORPUS_TEXT"}},
      "parameters":{"keep_layer":{"type":"integer","default":1,"minimum":0},
                    "max_steps":{"type":"integer","default":2,"minimum":1},
                    "learning_rate":{"type":"number","default":0.0001,"exclusiveMinimum":0},
                    "max_length":{"type":"integer","default":32,"minimum":8,"maximum":4096}},
      "stages":[{"id":"recovery","capability":CAP,"tool_group":"PRUNE",
                 "inputs":{k:"input."+k for k in ("student","fit","dev","retention")},
                 "outputs":{"receipt":"RecoveryReceipt"},
                 "parameters":{k:"param."+k for k in ("keep_layer","max_steps","learning_rate","max_length")}}],
      "execution":{"gpu_policy":"serial_resource_admission","acquisition_policy":"NEVER",
                   "on_error":"stop_affected_dependents","approval":"explicit_run","resume":"verified_stage_or_native_checkpoint"},
      "status":"CONTRACT_VALIDATED_NOT_EXECUTABLE"}).decode())

def sealed_fixture_ref(path):
    p=Path(path);files=_files(p)
    names={x["path"] for x in files}
    require({"config.json","model.safetensors","tokenizer.json","tokenizer_config.json"}<=names,"canonical local fixture required")
    require(not any(Path(n).suffix in {".py",".bin",".pt",".pth",".pkl",".so"} for n in names),"unsupported fixture file")
    tok=[x for x in files if x["path"].startswith("tokenizer") or x["path"] in {"special_tokens_map.json","added_tokens.json","vocab.json","merges.txt","chat_template.jinja"}]
    return ModelRef(p.name,digest(files),digest(tok),"student")

def recovery_fit_view(registry,project,version_id,namespace):
    data=supervision_from_registry(registry,project,version_id)
    return DataView.create(namespace,"FIT","FIT_SOURCE_MANIFEST",data.export_sha256,[loads(x) for x in data.rows_json])

def recovery_handler(*,base_path,registry,project,version_id,output_root,available_bytes):
    """Trusted local binding only; validate exact input and artifact content again."""
    root=Path(output_root)
    def execute(sid,values,params):
        from transformers import AutoModelForCausalLM,AutoTokenizer
        import torch
        require(sid=="recovery","unexpected recovery stage")
        student=values["student"].record
        require(student==sealed_fixture_ref(base_path),"model bytes changed")
        namespace=values["fit"].record.namespace
        fit=recovery_fit_view(registry,project,version_id,namespace)
        require(fit.manifest==values["fit"].record,"registry FIT identity changed")
        dev,ret=values["dev"].payload,values["retention"].payload
        for view,key in ((dev,"dev"),(ret,"retention")):
            require(isinstance(view,DataView) and view.manifest==values[key].record,"evaluation payload identity changed")
        tok=AutoTokenizer.from_pretrained(base_path,local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(base_path,local_files_only=True,trust_remote_code=False,use_safetensors=True,dtype=torch.float32).cpu()
        require(student==sealed_fixture_ref(base_path),"base changed during load")
        spec=FullSFTSpec(student,supervision_from_registry(registry,project,version_id),
                         learning_rate=params["learning_rate"],max_steps=params["max_steps"],max_length=params["max_length"])
        require(recovery_fit_view(registry,project,version_id,namespace).manifest==fit.manifest,"FIT changed during load")
        report=recover_depth_cpu(model,tok,(params["keep_layer"],),spec,dev,ret,root,
                 available_bytes=available_bytes,max_steps=params["max_steps"],max_length=params["max_length"])
        require(student==sealed_fixture_ref(base_path),"base changed during execution")
        receipt=RecoveryReceipt(namespace,student.content_digest,report["training"]["artifact_digest"],
                    fit.manifest.manifest_digest,dev.manifest.manifest_digest,ret.manifest.manifest_digest,
                    report["receipt_digest"],report["decision"])
        # Receipt only: the candidate is not a publishable downstream ModelArtifact.
        return StageResult({"receipt":Value(receipt,report)},{**report,"formal_recipe_handler":CAP})
    return execute


# ---------------------------------------------------------------------------
# R6 07B lease / queue recovery entry points (kept separate from depth recovery).
# Physical-card recovery verifies process liveness, GPU VRAM/processes and systemd
# unit identity before reclaiming; uncertain state waits and never kills processes.
# ---------------------------------------------------------------------------

def reconcile_device_leases(manager, *, now=None, auto_requeue=False, tracked_units=()):
    """Run one verified device-lease reconciliation pass (see DeviceLeaseManager.reconcile)."""
    from .leases import DeviceLeaseManager
    require(isinstance(manager,DeviceLeaseManager),"DeviceLeaseManager required")
    return manager.reconcile(now=now,auto_requeue=auto_requeue,tracked_units=tracked_units)


def resume_interrupted_lease_job(manager, job_id, *, verify_cursor=None, now=None):
    """Requeue an interrupted lease job from its sealed cursor; retry-only when no snapshot."""
    from .leases import DeviceLeaseManager
    require(isinstance(manager,DeviceLeaseManager),"DeviceLeaseManager required")
    return manager.resume(job_id,verify_cursor=verify_cursor,now=now)


# ---------------------------------------------------------------------------
# R6 07C resource monitoring and ETA (contract: telemetry -> ETA range).
#
# Strictly read-only and side-effect free:
# - never allocates CUDA, loads models, runs probes or mutates job_queue / leases;
# - never fabricates measured throughput, peaks or queue wait times: unknown or
#   under-sampled inputs produce status="UNKNOWN" with null bounds;
# - calibration matches activity, hardware_key, precision_key and unit, and fits
#   log-space ridge throughput vs input_length and micro batch_size, returning a
#   model prediction interval plus sample_count and rejected-sample breakdown;
# - time accounting separates training / generation / scoring / wait (queue,
#   pause, external, blocked) from lease events or explicit intervals so pauses,
#   queue waits and restart gaps never depress measured compute throughput.
#
# Mirrored numerically by apps/web/src/environments/resourceEta.ts.
# ---------------------------------------------------------------------------

import math as _math
import re as _re
import time as _time

ETA_SCOPE = "XMODEL_R6_07C_RESOURCE_ETA_V1"
DEVICE_RESOURCE_MONITOR_SCOPE = "XMODEL_R6_07C_DEVICE_RESOURCE_MONITOR_V1"
ETA_CATEGORIES = ("training", "generation", "scoring")
ETA_TERMINAL_STATES = frozenset({"SUCCEEDED", "COMPLETE", "FAILED", "CANCELLED", "SKIPPED"})
DEFAULT_ETA_MIN_SAMPLES = 3
DEFAULT_ETA_TTL_SECONDS = 60.0

_ACTIVITY_EXACT = {
    "training": "training", "train": "training", "sft": "training",
    "finetune": "training", "fine_tune": "training", "lora": "training",
    "qlora": "training", "dpo": "training", "cpo": "training",
    "generation": "generation", "generate": "generation", "gen": "generation",
    "synthesis": "generation", "synth": "generation",
    "scoring": "scoring", "score": "scoring", "eval": "scoring",
    "evaluate": "scoring", "evaluation": "scoring", "metric": "scoring",
    "metrics": "scoring", "judge": "scoring",
}

# Mirrors leases.py wait / block codes plus 07B pause/external state labels.
IDLE_REASON_LABELS = {
    "NO_QUEUED_JOBS": "设备空闲：队列无排队任务",
    "GPU_LEASE_ACTIVE": "设备被有效 GPU 租约占用（非空闲）",
    "RUNNING_ACTIVE": "任务运行中（占用租约）",
    "GPU_MEMORY_LOW": "空闲显存不足，低于准入最小空闲显存要求",
    "EXTERNAL_GPU_PROCESS": "存在外部 GPU 进程占用（不抢占、不杀外部进程）",
    "LIVE_RESOURCE_UNKNOWN": "实时资源探测结果不确定，按保守策略继续等待",
    "OLD_LEASE_PROCESS_ALIVE": "旧租约工作进程仍存活，禁止回收或派发",
    "OLD_LEASE_UNIT_ACTIVE": "旧租约 systemd 单元仍活跃，禁止回收或派发",
    "OLD_LEASE_UNCERTAIN": "旧租约进程/单元状态不确定，等待进一步确认",
    "DEPENDENCY_PENDING": "上游依赖任务尚未完成，等待依赖",
    "DEPENDENCY_FAILED": "上游依赖失败/取消，后续任务阻塞",
    "DEADLINE_WINDOW_CLOSED": "已超过派发截止窗口（deadline），不再新派发",
    "STOP_AFTER_REACHED": "已达到 stop_after 停止条件，停止继续推进",
    "APPROVAL_REQUIRED": "等待显式确认批准（GPU 任务未 confirmed）",
    "CAPABILITY_HOLD": "环境能力快照为 HOLD（过期、未验证或无 CUDA）",
    "DEVICE_MISMATCH": "目标设备与绑定设备 UUID 不一致",
    "DEVICE_NOT_PRESENT": "目标物理设备当前不在线/不可见",
    "QUEUE_ORDER": "按队列优先级、截止时间与入队顺序排队等待",
    "CANCEL_REQUESTED": "已请求取消，等待当前执行单元响应退出",
    "PAUSED": "已暂停（封存游标并释放租约，等待恢复）",
    "WAITING_EXTERNAL": "等待外部回传/外部作业（租约已释放）",
    "INTERRUPTED": "执行中断（进程退出/失联，等待重试或恢复）",
    "BLOCKED": "任务被策略或资源门禁阻塞",
    "JOB_NOT_QUEUED": "任务当前不在队列中（未入队或已离开队列）",
}


def _eta_fnum(value):
    if type(value) is int or type(value) is float:
        fv = float(value)
        if _math.isfinite(fv):
            return fv
    return None


def _eta_posnum(value):
    fv = _eta_fnum(value)
    return fv if fv is not None and fv > 0 else None


def _eta_str(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _eta_int(value):
    if type(value) is int:
        return value
    return None


def _eta_unique(seq):
    out = []
    for item in seq:
        if item and item not in out:
            out.append(item)
    return out


def _eta_pick(dicts, keys):
    for key in keys:
        for d in dicts:
            if isinstance(d, dict) and key in d and d[key] is not None:
                return d[key], key
    return None, None


def _eta_dicts(raw):
    out = []
    if isinstance(raw, dict):
        out.append(raw)
        for k in ("receipt", "evidence", "metrics", "result", "training", "outputs", "actual_controls", "parameters"):
            sub = raw.get(k)
            if isinstance(sub, dict) and sub not in out:
                out.append(sub)
    return out


def _norm_activity(value):
    s = _eta_str(value)
    if s is None:
        return None
    low = s.lower()
    if low in _ACTIVITY_EXACT:
        return _ACTIVITY_EXACT[low]
    tokens = [t for t in _re.split(r"[^a-z0-9]+", low) if t]
    for t in tokens:
        if t.startswith(("train", "sft", "lora", "qlora", "finetune")):
            return "training"
    for t in tokens:
        if t.startswith(("scor", "eval", "metric", "comet", "chrf")) or t in ("judge", "judging", "compare", "comparison", "bench"):
            return "scoring"
    for t in tokens:
        if t in ("gen", "synth", "produce", "inference") or t.startswith("generat"):
            return "generation"
    return None


def _infer_activity(*candidates):
    for cand in candidates:
        act = _norm_activity(cand)
        if act is not None:
            return act
    return None


def _norm_dtype(value):
    s = _eta_str(value)
    if s is None:
        return None
    low = s.lower()
    if low.startswith("torch."):
        low = low[6:]
    table = {
        "fp16": "float16", "float16": "float16", "half": "float16",
        "bf16": "bfloat16", "bfloat16": "bfloat16",
        "fp32": "float32", "float32": "float32", "float": "float32",
        "fp64": "float64", "float64": "float64", "double": "float64",
    }
    if low in table:
        return table[low]
    if low in ("none", "unknown", "null"):
        return None
    return low


def _norm_quant(value):
    s = _eta_str(value)
    if s is None:
        return None
    low = s.lower()
    if low in ("none", "null", "no", "off"):
        return None
    if low in ("nf4", "4bit", "4_bit"):
        return "nf4"
    if low in ("int8", "8bit", "8_bit"):
        return "int8"
    if _re.fullmatch(r"[a-z0-9_]{1,16}", low):
        return low
    return low


def _precision_key(precision=None, dtype=None, load_quantization=None):
    pstr = _eta_str(precision)
    q = _norm_quant(load_quantization)
    if q is None and pstr is not None and _norm_dtype(pstr) is None:
        q = _norm_quant(pstr)
    d = _norm_dtype(dtype) or (_norm_dtype(pstr) if pstr is not None else None)
    if q is not None:
        return (d if d is not None else "na") + "+" + q
    return d


def _hardware_info(hardware=None, *, device_uuid=None, gpu_name=None, kind=None):
    dev_uuid = _eta_str(device_uuid)
    gname = _eta_str(gpu_name)
    kind_s = (_eta_str(kind) or "").lower() or None
    key = None
    label = None
    if isinstance(hardware, str) and hardware.strip():
        label = hardware.strip()
        key = "CPU" if label.lower() == "cpu" else label
    elif isinstance(hardware, dict):
        dev_uuid = dev_uuid or _eta_str(hardware.get("device_uuid")) or _eta_str(hardware.get("uuid"))
        label = (_eta_str(hardware.get("name")) or _eta_str(hardware.get("gpu_name"))
                 or _eta_str(hardware.get("model")) or _eta_str(hardware.get("label")))
        key = (_eta_str(hardware.get("hardware_id")) or label
               or _eta_str(hardware.get("device_uuid")) or _eta_str(hardware.get("uuid")))
        hk = _eta_str(hardware.get("kind")) or _eta_str(hardware.get("device_type"))
        if hk:
            kind_s = hk.lower()
    key = key or gname or dev_uuid
    label = label or gname or key
    if kind_s is None and key == "CPU":
        kind_s = "cpu"
    if key is None and kind_s == "cpu":
        key = "CPU"
        label = label or "CPU"
    return key, label, dev_uuid, kind_s


def _unit_fields_for(unit):
    table = {
        "tokens": (["tokens", "actual_tokens", "total_tokens", "processed_tokens"],
                   ["completed_tokens", "tokens_completed"]),
        "supervised_tokens": (["supervised_tokens", "actual_supervised_tokens"],
                              ["supervised_tokens_completed", "supervised_tokens"]),
        "generated_tokens": (["generated_tokens_total", "total_generated_tokens", "generated_tokens"],
                             ["total_generated_tokens", "completed_generated_tokens"]),
        "steps": (["units", "actual_updates", "update_count", "updates_completed"],
                  ["completed_steps", "global_step", "current_step", "step", "updates_completed"]),
        "samples": (["samples_processed", "num_samples", "samples"],
                    ["completed_samples", "samples_processed"]),
        "items": (["items_processed", "num_items", "items"],
                  ["completed_items", "items_processed"]),
    }
    return table.get(unit, (["units"], ["completed_units"]))


def _norm_sample(raw, *, origin, allow_inherit, hw_inherit, prec_inherit, unit_inherit,
                 act_inherit, gen_inherit, attempt_inherit, job_id_inherit, run_id_inherit, index):
    dicts = _eta_dicts(raw)
    raw_act, _ = _eta_pick(dicts, ["activity", "category", "workload"])
    activity = _norm_activity(raw_act)
    if activity is None:
        cap, _ = _eta_pick(dicts, ["capability", "stage_kind", "stage_id", "task_id", "job_kind", "kind"])
        # job metadata "kind" is often "gpu"/"cpu" which yields None (harmless).
        activity = _infer_activity(cap)
    if activity is None and allow_inherit:
        activity = act_inherit

    dev_u = _eta_str(raw.get("device_uuid")) if isinstance(raw, dict) else None
    s_hw, s_label, s_dev, s_kind = _hardware_info(
        raw.get("hardware") if isinstance(raw, dict) else None,
        device_uuid=dev_u,
        gpu_name=(_eta_str(raw.get("gpu_name")) or _eta_str(raw.get("device_model"))) if isinstance(raw, dict) else None,
        kind=raw.get("hardware_kind") if isinstance(raw, dict) else None)
    if isinstance(raw, dict) and _eta_str(raw.get("hardware_key")):
        s_hw = _eta_str(raw.get("hardware_key"))
        s_label = s_label or s_hw
    inherit_ok = allow_inherit or raw.get("inherit_context") is True
    if s_hw is None and inherit_ok:
        s_hw, s_label, s_dev, s_kind = hw_inherit
        if dev_u is not None and s_dev is None:
            s_dev = dev_u

    prec_v, _ = _eta_pick(dicts, ["precision"])
    dt_v, _ = _eta_pick(dicts, ["dtype"])
    lq_v, _ = _eta_pick(dicts, ["load_quantization"])
    s_prec = _precision_key(prec_v, dt_v, lq_v)
    if s_prec is None and inherit_ok:
        s_prec = prec_inherit

    unit_raw, _ = _eta_pick(dicts, ["unit", "work_unit"])
    unit = _eta_str(unit_raw)
    generic_units, _ = _eta_pick(dicts, ["units"])
    gen_units_num = _eta_fnum(generic_units)
    units = None
    if gen_units_num is not None:
        units = gen_units_num
        unit = unit or unit_inherit or "tokens"
    else:
        if unit is None and unit_inherit is not None:
            unit = unit_inherit
        if unit is not None:
            ukeys, _ = _unit_fields_for(unit)
            uval, _ = _eta_pick(dicts, ukeys)
            units = _eta_fnum(uval)
            if units is None and unit == "steps":
                # df13 receipts store `updates` as a list and `step`/`maximum` as the count.
                ualt, _ = _eta_pick(dicts, ["step", "maximum", "planned_updates"])
                units = _eta_fnum(ualt)
        else:
            # Auto-detect unit from explicit counter fields (never mix supervised with total tokens).
            for cand in ("tokens", "supervised_tokens", "generated_tokens", "steps", "samples"):
                ukeys, _ = _unit_fields_for(cand)
                uval, _ = _eta_pick(dicts, ukeys)
                un = _eta_fnum(uval)
                if un is not None:
                    units, unit = un, cand
                    break
        if unit is None and units is not None:
            unit = "tokens"
    tps, _ = _eta_pick(dicts, ["tokens_per_second", "units_per_second", "samples_per_second", "throughput"])
    tps_n = _eta_posnum(tps)
    if unit is None and tps_n is not None:
        unit = "tokens"
    if unit is None and unit_inherit is not None:
        unit = unit_inherit

    asec_v, _ = _eta_pick(dicts, ["active_seconds", "compute_seconds", "window_seconds", "duration_seconds", "wall_seconds", "elapsed_seconds"])
    active_seconds = _eta_posnum(asec_v)
    rate = None
    if units is not None and active_seconds is not None and units > 0:
        rate = units / active_seconds
    elif tps_n is not None:
        rate = tps_n

    unit_keys_progress = _unit_fields_for(unit)[1] if unit is not None else []
    prog_keys = ["completed_units"] + unit_keys_progress
    comp_v, _ = _eta_pick(dicts, prog_keys)
    completed_units = _eta_fnum(comp_v)

    pk_v, pk_key = _eta_pick(dicts, [
        "peak_memory_bytes", "peak_allocated_bytes", "gpu_peak_memory_bytes",
        "peak_gpu_memory_bytes", "memory_peak_bytes", "vram_peak_bytes", "peak_vram_bytes"])
    peak_mem = _eta_posnum(pk_v)

    util_v, _ = _eta_pick(dicts, ["gpu_utilization_percent", "utilization_percent", "gpu_utilization"])
    util = _eta_fnum(util_v)
    if util is not None and (util < 0 or util > 100):
        util = None

    L_v, L_key = _eta_pick(dicts, ["input_length", "seq_len", "mean_input_length", "mean_length", "sequence_length", "max_length"])
    B_v, B_key = _eta_pick(dicts, ["micro_batch_size", "batch_size", "per_device_batch_size"])
    L = _eta_posnum(L_v)
    B = _eta_posnum(B_v)

    obs_v, _ = _eta_pick(dicts, ["observed_at", "sampled_at", "at", "timestamp", "finished_at"])
    obs_at = _eta_fnum(obs_v)
    gen_v, _ = _eta_pick(dicts, ["lease_generation", "leaseGeneration", "generation"])
    lease_gen = _eta_int(gen_v)
    if lease_gen is None and allow_inherit:
        lease_gen = gen_inherit
    att_v = raw.get("attempt") if isinstance(raw, dict) else None
    attempt = _eta_int(att_v)
    if attempt is None and allow_inherit:
        attempt = attempt_inherit
    att_id = _eta_str(raw.get("attempt_id")) if isinstance(raw, dict) else None
    run_id = (_eta_str(raw.get("run_id")) if isinstance(raw, dict) else None) or run_id_inherit
    job_id = (_eta_str(raw.get("job_id")) if isinstance(raw, dict) else None) or job_id_inherit
    sample_id = _eta_str(raw.get("sample_id")) if isinstance(raw, dict) else None

    dedupe_key = None
    if sample_id is not None:
        dedupe_key = "id:" + sample_id
    elif att_id is not None and obs_at is not None and units is not None:
        dedupe_key = "att:%s:%r:%r:%s" % (att_id, obs_at, units, origin)
    elif job_id is not None and origin == "receipt" and obs_at is not None and lease_gen is not None:
        dedupe_key = "rcpt:%s:%s:%r:%r" % (job_id, lease_gen, units, active_seconds)

    return {
        "origin": origin,
        "sample_id": sample_id,
        "activity": activity,
        "hardware_key": s_hw,
        "hardware_label": s_label,
        "device_uuid": s_dev,
        "hardware_kind": s_kind,
        "precision_key": s_prec,
        "unit": unit,
        "units": units,
        "active_seconds": active_seconds,
        "rate": rate,
        "completed_units": completed_units,
        "peak_memory_bytes": peak_mem,
        "peak_memory_source": pk_key if peak_mem is not None else None,
        "gpu_utilization_percent": util,
        "input_length": L,
        "input_length_key": L_key if L is not None else None,
        "batch_size": B,
        "observed_at": obs_at,
        "lease_generation": lease_gen,
        "attempt": attempt,
        "attempt_id": att_id,
        "run_id": run_id,
        "job_id": job_id,
        "index": index,
    }


def _solve3(matrix, rhs):
    a = [[float(matrix[r][c]) for c in range(3)] + [float(rhs[r])] for r in range(3)]
    for col in range(3):
        piv = col
        for r in range(col + 1, 3):
            if abs(a[r][col]) > abs(a[piv][col]):
                piv = r
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
        pv = a[col][col]
        if abs(pv) < 1e-12:
            pv = 1e-12 if pv >= 0 else -1e-12
            a[col][col] = pv
        inv = 1.0 / pv
        for c in range(col, 4):
            a[col][c] = a[col][c] * inv
        for r in range(3):
            if r != col:
                factor = a[r][col]
                if factor != 0.0:
                    for c in range(col, 4):
                        a[r][c] = a[r][c] - factor * a[col][c]
    return [a[0][3], a[1][3], a[2][3]]


def _t_critical(confidence_level, df):
    """Exact Student t two-sided quantile table (df=1..120, precomputed via incomplete beta).

    Keyed by str(level) so Python and TS mirror lookup byte-identical literals with
    zero transcendental rounding differences. df > 120 uses conservative df=120 row.
    """
    tbl = T_CRITICAL_TABLES.get(str(confidence_level), T_CRITICAL_TABLES["0.9"])
    idx = int(df) - 1
    if idx < 0:
        idx = 0
    elif idx >= len(tbl):
        idx = len(tbl) - 1
    return tbl[idx]


T_CRITICAL_TABLES = {
    "0.8": [3.077684,1.885618,1.637744,1.533206,1.475884,1.439756,1.414924,1.396815,1.383029,1.372184,
     1.36343,1.356217,1.350171,1.34503,1.340606,1.336757,1.333379,1.330391,1.327728,1.325341,
     1.323188,1.321237,1.31946,1.317836,1.316345,1.314972,1.313703,1.312527,1.311434,1.310415,
     1.309464,1.308573,1.307737,1.306952,1.306212,1.305514,1.304854,1.30423,1.303639,1.303077,
     1.302543,1.302035,1.301552,1.30109,1.300649,1.300228,1.299825,1.299439,1.299069,1.298714,
     1.298373,1.298045,1.29773,1.297426,1.297134,1.296853,1.296581,1.296319,1.296066,1.295821,
     1.295585,1.295356,1.295134,1.29492,1.294712,1.294511,1.294315,1.294126,1.293942,1.293763,
     1.293589,1.293421,1.293256,1.293097,1.292941,1.29279,1.292643,1.2925,1.29236,1.292224,
     1.292091,1.291961,1.291835,1.291711,1.291591,1.291473,1.291358,1.291246,1.291136,1.291029,
     1.290924,1.290821,1.290721,1.290623,1.290527,1.290432,1.29034,1.29025,1.290161,1.290075,
     1.28999,1.289907,1.289825,1.289745,1.289666,1.289589,1.289514,1.289439,1.289367,1.289295,
     1.289225,1.289156,1.289088,1.289022,1.288957,1.288892,1.288829,1.288767,1.288706,1.288646],
    "0.9": [6.313752,2.919986,2.353363,2.131847,2.015048,1.94318,1.894579,1.859548,1.833113,1.812461,
     1.795885,1.782288,1.770933,1.76131,1.75305,1.745884,1.739607,1.734064,1.729133,1.724718,
     1.720743,1.717144,1.713872,1.710882,1.708141,1.705618,1.703288,1.701131,1.699127,1.697261,
     1.695519,1.693889,1.69236,1.690924,1.689572,1.688298,1.687094,1.685954,1.684875,1.683851,
     1.682878,1.681952,1.681071,1.68023,1.679427,1.67866,1.677927,1.677224,1.676551,1.675905,
     1.675285,1.674689,1.674116,1.673565,1.673034,1.672522,1.672029,1.671553,1.671093,1.670649,
     1.670219,1.669804,1.669402,1.669013,1.668636,1.668271,1.667916,1.667572,1.667239,1.666914,
     1.6666,1.666294,1.665996,1.665707,1.665425,1.665151,1.664885,1.664625,1.664371,1.664125,
     1.663884,1.663649,1.66342,1.663197,1.662978,1.662765,1.662557,1.662354,1.662155,1.661961,
     1.661771,1.661585,1.661404,1.661226,1.661052,1.660881,1.660715,1.660551,1.660391,1.660234,
     1.660081,1.65993,1.659782,1.659637,1.659495,1.659356,1.659219,1.659085,1.658953,1.658824,
     1.658697,1.658573,1.65845,1.65833,1.658212,1.658096,1.657982,1.65787,1.657759,1.657651],
    "0.95": [12.706205,4.302653,3.182446,2.776445,2.570582,2.446912,2.364624,2.306004,2.262157,2.228139,
     2.200985,2.178813,2.160369,2.144787,2.13145,2.119905,2.109816,2.100922,2.093024,2.085963,
     2.079614,2.073873,2.068658,2.063899,2.059539,2.055529,2.051831,2.048407,2.04523,2.042272,
     2.039513,2.036933,2.034515,2.032245,2.030108,2.028094,2.026192,2.024394,2.022691,2.021075,
     2.019541,2.018082,2.016692,2.015368,2.014103,2.012896,2.011741,2.010635,2.009575,2.008559,
     2.007584,2.006647,2.005746,2.004879,2.004045,2.003241,2.002465,2.001717,2.000995,2.000298,
     1.999624,1.998972,1.998341,1.99773,1.997138,1.996564,1.996008,1.995469,1.994945,1.994437,
     1.993943,1.993464,1.992997,1.992543,1.992102,1.991673,1.991254,1.990847,1.99045,1.990063,
     1.989686,1.989319,1.98896,1.98861,1.988268,1.987934,1.987608,1.98729,1.986979,1.986675,
     1.986377,1.986086,1.985802,1.985523,1.985251,1.984984,1.984723,1.984467,1.984217,1.983972,
     1.983731,1.983495,1.983264,1.983038,1.982815,1.982597,1.982383,1.982173,1.981967,1.981765,
     1.981567,1.981372,1.98118,1.980992,1.980808,1.980626,1.980448,1.980272,1.9801,1.97993],
    "0.99": [63.656741,9.924843,5.840909,4.604095,4.032143,3.707428,3.499483,3.355387,3.249836,3.169273,
     3.105807,3.05454,3.012276,2.976843,2.946713,2.920782,2.898231,2.87844,2.860935,2.84534,
     2.83136,2.818756,2.807336,2.79694,2.787436,2.778715,2.770683,2.763262,2.756386,2.749996,
     2.744042,2.738481,2.733277,2.728394,2.723806,2.719485,2.715409,2.711558,2.707913,2.704459,
     2.701181,2.698066,2.695102,2.692278,2.689585,2.687013,2.684556,2.682204,2.679952,2.677793,
     2.675722,2.673734,2.671823,2.669985,2.668216,2.666512,2.66487,2.663287,2.661759,2.660283,
     2.658857,2.657479,2.656145,2.654854,2.653604,2.652394,2.65122,2.650081,2.648977,2.647905,
     2.646863,2.645852,2.644869,2.643913,2.642983,2.642078,2.641198,2.64034,2.639505,2.638691,
     2.637897,2.637123,2.636369,2.635632,2.634914,2.634212,2.633527,2.632858,2.632204,2.631565,
     2.63094,2.63033,2.629732,2.629148,2.628576,2.628016,2.627468,2.626931,2.626405,2.625891,
     2.625386,2.624891,2.624407,2.623932,2.623465,2.623008,2.62256,2.62212,2.621688,2.621265,
     2.620849,2.62044,2.620039,2.619645,2.619258,2.618878,2.618504,2.618137,2.617776,2.617421],
}


def idle_reason_label(code):
    """Human-readable explanation for 07B wait/idle reason codes (None-safe)."""
    s = _eta_str(code)
    if s is None:
        return "未提供原因码"
    if s in IDLE_REASON_LABELS:
        return IDLE_REASON_LABELS[s]
    return s


def _interval_bucket(item):
    state = (item.get("state") or "").upper() if isinstance(item.get("state"), str) else ""
    act = item.get("activity")
    if state in ("SUCCEEDED", "COMPLETE", "FAILED", "CANCELLED", "SKIPPED"):
        return ("terminal", "terminal", None)
    if state == "RUNNING" or (not state and act in ETA_CATEGORIES):
        if act in ETA_CATEGORIES:
            return ("cat", act, None)
        return ("unclassified", "unclassified", "RUNNING_ACTIVITY_UNKNOWN")
    if state == "QUEUED":
        return ("wait", "queue", item.get("reason_code") or "QUEUE_ORDER")
    if state == "PAUSED":
        return ("wait", "pause", "PAUSED")
    if state == "WAITING_EXTERNAL":
        return ("wait", "external", "WAITING_EXTERNAL")
    if state in ("BLOCKED", "INTERRUPTED"):
        sub = "blocked"
        return ("wait", sub, item.get("reason_code") or state)
    if act in ETA_CATEGORIES:
        return ("cat", act, None)
    return ("unclassified", "unclassified", item.get("reason_code") or state or "UNKNOWN_STATE")


_STATE_PRECEDENCE = {
    "RUNNING": 6, "WAITING_EXTERNAL": 5, "PAUSED": 4, "BLOCKED": 3,
    "INTERRUPTED": 2, "QUEUED": 1,
}


def _interval_precedence(item):
    st = (item.get("state") or "").upper() if isinstance(item.get("state"), str) else ""
    if st in _STATE_PRECEDENCE:
        return (_STATE_PRECEDENCE[st], -item.get("start", 0.0), -item.get("_idx", 0))
    if item.get("activity") in ETA_CATEGORIES:
        return (6, -item.get("start", 0.0), -item.get("_idx", 0))
    return (0, -item.get("start", 0.0), -item.get("_idx", 0))


def _compute_accounts(intervals, samples, *, window_start, window_end, unit_hint, job=None, attempts=None):
    norm_ivs = []
    for idx, iv in enumerate(intervals or []):
        if not isinstance(iv, dict):
            continue
        s0 = _eta_fnum(iv.get("start"))
        s1 = _eta_fnum(iv.get("end"))
        if s0 is None or s1 is None or s1 <= s0:
            continue
        c0 = max(s0, window_start) if window_start is not None else s0
        c1 = min(s1, window_end) if window_end is not None else s1
        if c1 <= c0:
            continue
        item = dict(iv)
        item["start"] = c0
        item["end"] = c1
        item["_idx"] = idx
        norm_ivs.append(item)

    elapsed = {c: 0.0 for c in ETA_CATEGORIES}
    wait_sub = {"queue": 0.0, "pause": 0.0, "external": 0.0, "blocked": 0.0, "other": 0.0}
    by_reason = {}
    unclassified = 0.0
    wall = 0.0
    gen_set = set()
    attempt_set = set()
    for iv in norm_ivs:
        g0 = _eta_int(iv.get("lease_generation"))
        if g0 is not None and g0 >= 1:
            gen_set.add(g0)
        a0 = _eta_int(iv.get("attempt"))
        if a0 is not None and a0 >= 1:
            attempt_set.add(a0)

    bounds = sorted({p for iv in norm_ivs for p in (iv["start"], iv["end"])})
    for bi in range(len(bounds) - 1):
        b0, b1 = bounds[bi], bounds[bi + 1]
        if b1 <= b0:
            continue
        mid = (b0 + b1) / 2.0
        covering = [iv for iv in norm_ivs if iv["start"] <= mid < iv["end"]]
        if not covering:
            continue
        winner = max(covering, key=_interval_precedence)
        dt = b1 - b0
        wall += dt
        kind, slot, reason = _interval_bucket(winner)
        if kind == "cat":
            elapsed[slot] += dt
        elif kind == "wait":
            wait_sub[slot] = wait_sub.get(slot, 0.0) + dt
            rcode = reason or "UNKNOWN"
            by_reason[rcode] = by_reason.get(rcode, 0.0) + dt
        else:
            # "unclassified" and bookkeeping "terminal" tails both stay in the
            # conserved residual bucket so active + wait + unclassified == wall.
            unclassified += dt

    cat_accounts = {}
    for cat in ETA_CATEGORIES:
        csamples = [s for s in samples if s["activity"] == cat]
        unit_counts = {}
        peak = None
        peak_src = None
        pair_units = 0.0
        pair_secs = 0.0
        has_pair = False
        any_units = False
        units_sum = 0.0
        for s in csamples:
            if s["unit"]:
                unit_counts[s["unit"]] = unit_counts.get(s["unit"], 0) + 1
            if s["peak_memory_bytes"] is not None and (peak is None or s["peak_memory_bytes"] > peak):
                peak = s["peak_memory_bytes"]
                peak_src = s["peak_memory_source"]
            if s["units"] is not None:
                any_units = True
                units_sum += s["units"]
            if s["units"] is not None and s["active_seconds"] is not None and s["units"] > 0 and s["active_seconds"] > 0:
                pair_units += s["units"]
                pair_secs += s["active_seconds"]
                has_pair = True
        cat_unit = unit_counts and sorted(unit_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] or (unit_hint if cat == unit_hint else None)
        cat_accounts[cat] = {
            "elapsed_seconds": elapsed[cat],
            "units": units_sum if any_units else None,
            "unit": cat_unit,
            "throughput": (pair_units / pair_secs) if (has_pair and pair_secs > 0) else None,
            "peak_memory_bytes": peak,
            "peak_memory_source": peak_src,
            "sample_count": len(csamples),
        }

    wait_total = sum(wait_sub.values())
    active_total = elapsed["training"] + elapsed["generation"] + elapsed["scoring"]
    j_obj = job if isinstance(job, dict) else {}
    for a in attempts if isinstance(attempts, (list, tuple)) else ():
        if isinstance(a, dict):
            av = _eta_int(a.get("attempt"))
            if av is not None and av >= 1:
                attempt_set.add(av)
    ja = _eta_int(j_obj.get("attempt"))
    attempt_count = max(len(gen_set), len(attempt_set), ja if ja is not None and ja > 0 else 0)
    if attempt_count == 0 and active_total > 0:
        attempt_count = 1
    restart_count = max(0, attempt_count - 1)
    return {
        "training": cat_accounts["training"],
        "generation": cat_accounts["generation"],
        "scoring": cat_accounts["scoring"],
        "wait": {
            "elapsed_seconds": wait_total,
            "queue_seconds": wait_sub["queue"],
            "pause_seconds": wait_sub["pause"],
            "external_seconds": wait_sub["external"],
            "blocked_seconds": wait_sub["blocked"],
            "other_seconds": wait_sub["other"],
            "by_reason": by_reason,
        },
        "unclassified_seconds": unclassified,
        "wall_seconds": wall,
        "active_seconds": active_total,
        "attempt_count": attempt_count,
        "restart_count": restart_count,
    }


def _intervals_from_lease_events(events, job, *, default_activity, now_f):
    j = job if isinstance(job, dict) else {}
    created = _eta_fnum(j.get("created_at"))
    state_raw = _eta_str(j.get("state")) or "UNKNOWN"
    state_now = "SUCCEEDED" if state_raw.upper() == "COMPLETE" else state_raw.upper()
    finished = _eta_fnum(j.get("finished_at"))
    end_bound = finished if (state_now in ETA_TERMINAL_STATES and finished is not None) else now_f

    norm_evs = []
    for idx, ev in enumerate(events or []):
        if not isinstance(ev, dict):
            continue
        t = _eta_fnum(ev.get("server_time"))
        if t is None:
            t = _eta_fnum(ev.get("at"))
        if t is None:
            continue
        det = ev.get("detail") if isinstance(ev.get("detail"), dict) else {}
        norm_evs.append((t, _eta_int(ev.get("sequence")) or 0, idx, _eta_str(ev.get("kind")) or "", det, ev.get("generation")))
    norm_evs.sort(key=lambda x: (x[0], x[1], x[2]))

    first_t = norm_evs[0][0] if norm_evs else end_bound
    start_bound = created if created is not None else min(first_t, end_bound)
    if start_bound > end_bound:
        start_bound = end_bound

    cur_state = "QUEUED"
    cur_reason = None
    cur_act = default_activity
    cur_gen = None
    cur_start = start_bound
    last_t = start_bound
    intervals = []

    for t, _seq, _i, kind, det, gen_col in norm_evs:
        t_eff = min(max(t, last_t), end_bound)
        if t_eff < start_bound:
            t_eff = start_bound
        last_t = t_eff
        next_state = None
        next_reason = cur_reason
        if kind in ("QUEUE_ENQUEUED", "RESUME_QUEUED", "RETRY_QUEUED"):
            next_state, next_reason = "QUEUED", None
        elif kind == "LEASE_GRANTED":
            next_state, next_reason = "RUNNING", None
            g = _eta_int(gen_col)
            if g is None:
                g = _eta_int(det.get("generation"))
            if g is not None:
                cur_gen = g
        elif kind == "LEASE_RELEASED":
            nxt = _eta_str(det.get("next_state")) or "QUEUED"
            if nxt == "COMPLETE":
                nxt = "SUCCEEDED"
            next_state = nxt.upper()
            next_reason = None if next_state in ("QUEUED", "SUCCEEDED", "FAILED", "CANCELLED") else (_eta_str(det.get("release_reason")) or next_state)
        elif kind == "WAIT_REASON":
            if cur_state in ("QUEUED", "BLOCKED"):
                next_state, next_reason = cur_state, (_eta_str(det.get("reason_code")) or cur_reason)
        elif kind == "JOB_BLOCKED":
            next_state, next_reason = "BLOCKED", (_eta_str(det.get("reason_code")) or "BLOCKED")
        elif kind == "JOB_INTERRUPTED":
            next_state, next_reason = "INTERRUPTED", "INTERRUPTED"
        elif kind == "LEASE_RECLAIMED":
            next_state = "QUEUED" if _eta_str(det.get("job_target_state")) == "QUEUED" else "INTERRUPTED"
            next_reason = None if next_state == "QUEUED" else "INTERRUPTED"
        elif kind == "CANCELLED":
            next_state, next_reason = "CANCELLED", None
        else:
            continue

        if next_state is not None and (next_state != cur_state or next_reason != cur_reason):
            if t_eff > cur_start:
                intervals.append({
                    "start": cur_start, "end": t_eff, "state": cur_state, "activity": cur_act,
                    "reason_code": cur_reason, "lease_generation": cur_gen,
                })
            cur_start = t_eff
            cur_state = next_state
            cur_reason = next_reason

    eff_state = state_now if state_now != "UNKNOWN" else cur_state
    eff_reason = cur_reason
    wait_since = _eta_fnum(j.get("wait_since"))
    if eff_state == "QUEUED":
        eff_reason = _eta_str(j.get("effective_wait_reason")) or _eta_str(j.get("wait_reason")) or cur_reason
        if wait_since is not None and cur_start < wait_since < end_bound:
            intervals.append({
                "start": cur_start, "end": wait_since, "state": "QUEUED",
                "activity": cur_act, "reason_code": cur_reason or "QUEUE_ORDER", "lease_generation": cur_gen,
            })
            cur_start = wait_since
            eff_reason = _eta_str(j.get("effective_wait_reason")) or _eta_str(j.get("wait_reason")) or "QUEUE_ORDER"
    elif eff_state in ("PAUSED", "WAITING_EXTERNAL", "INTERRUPTED", "BLOCKED"):
        eff_reason = cur_reason or eff_reason or eff_state

    if end_bound > cur_start and not (eff_state in ETA_TERMINAL_STATES and finished is None):
        intervals.append({
            "start": cur_start, "end": end_bound, "state": eff_state, "activity": cur_act,
            "reason_code": eff_reason, "lease_generation": cur_gen,
        })
    return intervals


def _eta_unknown_core(sample_count, breakdown, min_samples, level, reasons, warnings, rejected, hardware_key, precision_key, context_info):
    return {
        "status": "UNKNOWN",
        "basis": context_info.get("basis", "LIVE_REMAINING"),
        "low_seconds": None,
        "high_seconds": None,
        "point_seconds": None,
        "sample_count": sample_count,
        "sample_count_breakdown": breakdown,
        "min_samples_required": min_samples,
        "confidence_level": level,
        "confidence_method": "log_ridge_prediction_interval",
        "interval_basis": "MODEL_RESIDUAL_NOT_GUARANTEE",
        "interval_log_half_width": None,
        "throughput_range": None,
        "calibration": context_info.get("calibration_base", {}),
        "reason_codes": _eta_unique(reasons),
        "warnings": _eta_unique(warnings),
        "rejected_samples": rejected,
    }


def _fit_compute_eta(*, remaining_units, L_t, B_t, matched, breakdown, rejected,
                     min_samples, level, options, hard_reasons, base_warnings,
                     context_info, hw_key, prec_key):
    n = len(matched)
    cal_base = {
        "hardware_key": hw_key, "precision_key": prec_key,
        "input_length": L_t, "batch_size": B_t,
        "unit": context_info.get("unit"),
        "observed_length_min": min((s["input_length"] for s in matched), default=None) if n else None,
        "observed_length_max": max((s["input_length"] for s in matched), default=None) if n else None,
        "observed_batch_min": min((s["batch_size"] for s in matched), default=None) if n else None,
        "observed_batch_max": max((s["batch_size"] for s in matched), default=None) if n else None,
        "slope_length": None, "slope_batch": None, "residual_std_log": None,
        "ridge_lambda": 0.05,
        "duplicates_removed": context_info.get("duplicates_removed", 0),
    }
    cinfo = dict(context_info)
    cinfo["calibration_base"] = cal_base
    warnings = list(base_warnings)
    reasons = list(hard_reasons)

    if remaining_units is None and not reasons:
        reasons.append("REMAINING_WORK_UNKNOWN")
    if n < min_samples:
        reasons.append("INSUFFICIENT_SAMPLES")
    if reasons:
        out = _eta_unknown_core(n, breakdown, min_samples, level, reasons, warnings, rejected, hw_key, prec_key, cinfo)
        out["calibration"] = cal_base
        return out

    if remaining_units <= 0:
        cal_base["residual_std_log"] = 0.0
        out = _eta_unknown_core(n, breakdown, min_samples, level, [], warnings, rejected, hw_key, prec_key, cinfo)
        out.update({
            "status": "KNOWN", "low_seconds": 0.0, "high_seconds": 0.0, "point_seconds": 0.0,
            "interval_log_half_width": 0.0,
            "throughput_range": None,
        })
        out["calibration"] = cal_base
        return out

    mean_ln_l = sum(_math.log(s["input_length"]) for s in matched) / n
    mean_ln_b = sum(_math.log(s["batch_size"]) for s in matched) / n
    lam = 0.05
    A = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    bvec = [0.0, 0.0, 0.0]
    rows = []
    for s in matched:
        u = _math.log(s["input_length"]) - mean_ln_l
        v = _math.log(s["batch_size"]) - mean_ln_b
        y = _math.log(s["rate"])
        row = [1.0, u, v]
        rows.append((row, y))
        for r in range(3):
            bvec[r] += row[r] * y
            for c in range(3):
                A[r][c] += row[r] * row[c]
    A[1][1] += lam
    A[2][2] += lam
    beta = _solve3(A, bvec)
    sse = 0.0
    for row, y in rows:
        fit = beta[0] + beta[1] * row[1] + beta[2] * row[2]
        diff = y - fit
        sse += diff * diff
    df_int = max(1, n - 3)
    df = float(df_int)
    s_res = _math.sqrt(sse / df)
    u_t = _math.log(L_t) - mean_ln_l
    v_t = _math.log(B_t) - mean_ln_b
    xt = [1.0, u_t, v_t]
    y_hat = beta[0] + beta[1] * u_t + beta[2] * v_t
    zvec = _solve3(A, xt)
    h = 1.0 + (xt[0] * zvec[0] + xt[1] * zvec[1] + xt[2] * zvec[2])
    if h < 1.0:
        h = 1.0
    t_mult = _t_critical(level, df_int)
    min_rel = _fnum_opt(options.get("min_rel_uncertainty"), 0.05)
    half_log = t_mult * s_res * _math.sqrt(h)
    if half_log < min_rel:
        half_log = min_rel

    L_min, L_max = cal_base["observed_length_min"], cal_base["observed_length_max"]
    B_min, B_max = cal_base["observed_batch_min"], cal_base["observed_batch_max"]
    ext_L = (L_min - L_t) / L_min if L_t < L_min else ((L_t - L_max) / L_max if L_t > L_max else 0.0)
    ext_B = (B_min - B_t) / B_min if B_t < B_min else ((B_t - B_max) / B_max if B_t > B_max else 0.0)
    if ext_L > 0:
        warnings.append("EXTRAPOLATED_INPUT_LENGTH")
    if ext_B > 0:
        warnings.append("EXTRAPOLATED_BATCH_SIZE")
    if n < 2 * min_samples:
        warnings.append("SMALL_SAMPLE_SIZE")
    half_log = min(half_log * (1.0 + 2.0 * max(ext_L, ext_B)), 2.5)

    y_hat_c = min(max(y_hat, -50.0), 50.0)
    rate_mid = _math.exp(y_hat_c)
    rate_low = _math.exp(y_hat_c - half_log)
    rate_high = _math.exp(y_hat_c + half_log)
    if not (_math.isfinite(rate_mid) and _math.isfinite(rate_low) and _math.isfinite(rate_high)
            and rate_low > 0 and rate_high >= rate_low):
        reasons.append("NUMERIC_UNSTABLE")
        out = _eta_unknown_core(n, breakdown, min_samples, level, reasons, warnings, rejected, hw_key, prec_key, cinfo)
        out["calibration"] = cal_base
        return out

    t_low = remaining_units / rate_high
    t_point = remaining_units / rate_mid
    t_high = remaining_units / rate_low
    if t_point < t_low:
        t_point = t_low
    if t_point > t_high:
        t_point = t_high
    cal_base.update({
        "slope_length": beta[1], "slope_batch": beta[2], "residual_std_log": s_res,
    })
    out = _eta_unknown_core(n, breakdown, min_samples, level, [], warnings, rejected, hw_key, prec_key, cinfo)
    out.update({
        "status": "KNOWN",
        "low_seconds": t_low,
        "high_seconds": t_high,
        "point_seconds": t_point,
        "interval_log_half_width": half_log,
        "throughput_range": {
            "low": rate_low, "high": rate_high, "median": rate_mid,
            "unit": (context_info.get("unit") or "tokens") + "/s",
        },
    })
    out["calibration"] = cal_base
    return out


def _fnum_opt(value, default):
    fv = _eta_fnum(value)
    return fv if fv is not None and fv >= 0 else default


def estimate_resource_eta(telemetry, *, now=None):
    """Pure telemetry -> ETA range + time accounting + observed resource summary.

    `telemetry` is a plain dict (see docs/evidence/r6/07C-resource-eta.md for schema).
    Never mutates input, never touches queues/GPU, never fabricates samples or peaks.
    """
    require(isinstance(telemetry, dict), "telemetry must be a dict")
    now_f = _eta_fnum(now)
    if now_f is None:
        now_f = _eta_fnum(telemetry.get("now"))
    if now_f is None:
        now_f = _eta_fnum(telemetry.get("server_time"))
    if now_f is None:
        now_f = float(_time.time())
    require(_math.isfinite(now_f), "now must be finite")

    context = telemetry.get("context") if isinstance(telemetry.get("context"), dict) else {}
    options = telemetry.get("options") if isinstance(telemetry.get("options"), dict) else {}
    job = telemetry.get("job") if isinstance(telemetry.get("job"), dict) else {}
    device = telemetry.get("device") if isinstance(telemetry.get("device"), dict) else {}
    job_meta = job.get("metadata") if isinstance(job.get("metadata"), dict) else {}

    params = {}
    for src in (job_meta.get("parameters"), telemetry.get("parameters"), context.get("parameters"), job_meta):
        if isinstance(src, dict):
            params.update({k: v for k, v in src.items() if v is not None})

    ttl = _eta_posnum(context.get("ttl_seconds")) or _eta_posnum(options.get("ttl_seconds")) \
        or _eta_posnum(telemetry.get("ttl_seconds")) or DEFAULT_ETA_TTL_SECONDS
    min_samples = _eta_int(context.get("min_samples")) or _eta_int(options.get("min_samples")) or DEFAULT_ETA_MIN_SAMPLES
    require(min_samples >= 1, "min_samples must be >= 1")
    raw_level = _eta_fnum(context.get("confidence_level")) or _eta_fnum(options.get("confidence_level")) or 0.9
    level = min((0.8, 0.9, 0.95, 0.99), key=lambda lv: abs(lv - raw_level))

    job_id = _eta_str(job.get("job_id")) or _eta_str(telemetry.get("job_id"))
    run_id = _eta_str(job.get("run_id")) or _eta_str(telemetry.get("run_id"))
    project_id = _eta_str(job.get("project_id")) or _eta_str(telemetry.get("project_id"))
    task_id = _eta_str(job.get("task_id")) or _eta_str(telemetry.get("task_id")) or _eta_str(job_meta.get("task_id"))
    has_explicit_job_state = bool(_eta_str(job.get("state"))) or _eta_str(telemetry.get("job_state")) is not None or _eta_str(telemetry.get("state")) is not None
    job_state_raw = _eta_str(job.get("state")) or _eta_str(telemetry.get("job_state")) or _eta_str(telemetry.get("state")) or "RUNNING"
    job_state = job_state_raw.upper()
    if job_state == "COMPLETE":
        job_state_cmp = "SUCCEEDED"
    else:
        job_state_cmp = job_state
    lease_gen = _eta_int(job.get("lease_generation"))
    if lease_gen is None:
        lease_gen = _eta_int(job.get("leaseGeneration"))
    job_attempt = _eta_int(job.get("attempt"))

    hw_key, hw_label, hw_dev, hw_kind = _hardware_info(
        context.get("hardware") or telemetry.get("hardware"),
        device_uuid=_eta_str(context.get("device_uuid")) or _eta_str(job.get("device_uuid")) or _eta_str(telemetry.get("device_uuid")),
        gpu_name=_eta_str(context.get("gpu_name")) or _eta_str(job_meta.get("gpu_name")),
        kind=_eta_str(context.get("hardware_kind")) or _eta_str(job.get("kind")))

    p_prec = context.get("precision")
    p_dtype = context.get("dtype") if context.get("dtype") is not None else params.get("dtype")
    p_lq = context.get("load_quantization") if context.get("load_quantization") is not None else params.get("load_quantization")
    prec_key = _precision_key(p_prec, p_dtype, p_lq)

    act = _norm_activity(context.get("activity"))
    if act is None:
        act = _infer_activity(job_meta.get("activity"), telemetry.get("activity"), context.get("capability"),
                              telemetry.get("capability"), context.get("kind"),
                              job_meta.get("capability"), job_meta.get("stage_kind"),
                              job_meta.get("stage_id"), task_id, job_meta.get("job_kind"))

    unit_ctx = _eta_str(context.get("unit")) or _eta_str(context.get("work_unit"))

    # First normalize samples with unit_inherit so explicit unit counters resolve.
    unit_inherit = unit_ctx
    s_list_raw = telemetry.get("samples") if isinstance(telemetry.get("samples"), list) else []
    h_list_raw = telemetry.get("history") if isinstance(telemetry.get("history"), list) else []
    samples = []
    for i, raw in enumerate(s_list_raw):
        if isinstance(raw, dict):
            samples.append(_norm_sample(
                raw, origin="sample", allow_inherit=True,
                hw_inherit=(hw_key, hw_label, hw_dev, hw_kind), prec_inherit=prec_key,
                unit_inherit=unit_inherit, act_inherit=act, gen_inherit=lease_gen,
                attempt_inherit=job_attempt, job_id_inherit=job_id, run_id_inherit=run_id, index=i))
    histories = []
    for i, raw in enumerate(h_list_raw):
        if isinstance(raw, dict):
            histories.append(_norm_sample(
                raw, origin="history", allow_inherit=False,
                hw_inherit=(None, None, None, None), prec_inherit=None,
                unit_inherit=unit_inherit, act_inherit=None, gen_inherit=None,
                attempt_inherit=None, job_id_inherit=None, run_id_inherit=None, index=len(s_list_raw) + i))

    # Resolve target unit when omitted: most common unit among activity samples, else tokens.
    unit = unit_inherit
    if unit is None:
        ucounts = {}
        for s in samples + histories:
            if s["unit"] and (act is None or s["activity"] == act):
                ucounts[s["unit"]] = ucounts.get(s["unit"], 0) + 1
        unit = sorted(ucounts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if ucounts else "tokens"

    L_ctx = _eta_posnum(context.get("input_length"))
    L_from_max = False
    if L_ctx is None:
        for k in ("mean_input_length", "mean_length", "seq_len", "input_length", "max_length"):
            v = _eta_posnum(context.get(k)) or _eta_posnum(params.get(k))
            if v is not None:
                L_ctx = v
                L_from_max = (k == "max_length")
                break
    B_ctx = _eta_posnum(context.get("batch_size")) or _eta_posnum(context.get("micro_batch_size")) \
        or _eta_posnum(params.get("micro_batch_size")) or _eta_posnum(params.get("batch_size"))

    context_warnings = []
    if L_from_max and L_ctx is not None:
        context_warnings.append("INPUT_LENGTH_FROM_MAX_LENGTH")

    # Total work units.
    total_units = _eta_fnum(context.get("total_units"))
    if total_units is not None and total_units < 0:
        total_units = None
    if total_units is None:
        total_tokens = _eta_fnum(context.get("total_tokens"))
        if total_tokens is not None and total_tokens >= 0:
            total_units = total_tokens
    total_steps = _eta_fnum(context.get("total_steps")) or _eta_posnum(params.get("max_steps")) or _eta_posnum(context.get("max_steps"))
    tokens_per_step = _eta_posnum(context.get("tokens_per_step")) or _eta_posnum(params.get("tokens_per_step"))
    if total_units is None and total_steps is not None:
        if unit == "steps":
            total_units = total_steps
        elif tokens_per_step is not None:
            total_units = total_steps * tokens_per_step

    # Progress from latest current-generation sample when context omits explicit value.
    def _progress_from_samples():
        cands = []
        for s in samples:
            if s["completed_units"] is None or s["completed_units"] < 0:
                continue
            if act is not None and s["activity"] is not None and s["activity"] != act:
                continue
            if s["unit"] is not None and s["unit"] != unit:
                continue
            if lease_gen is not None and s["lease_generation"] is not None and s["lease_generation"] != lease_gen:
                continue
            cands.append(s)
        cands.sort(key=lambda s: (s["observed_at"] if s["observed_at"] is not None else float("-inf"), s["index"]))
        return cands

    completed_units = _eta_fnum(context.get("completed_units"))
    completed_explicit = completed_units is not None
    progress_samples = _progress_from_samples()
    progress_reset = False
    # Counter reset within one lease generation is only judged on sample-derived
    # progress; explicit caller cursor + progress_observed_at is authoritative.
    if not completed_explicit and len(progress_samples) >= 2:
        best_prior = max(s["completed_units"] for s in progress_samples[:-1])
        if progress_samples[-1]["completed_units"] < best_prior - 1e-9:
            progress_reset = True
    progress_at = _eta_fnum(context.get("progress_observed_at")) or _eta_fnum(context.get("observed_at"))
    if completed_units is not None and completed_units < 0:
        completed_units = None
    if completed_units is None and progress_samples:
        last_ps = progress_samples[-1]
        completed_units = last_ps["completed_units"]
        progress_at = last_ps["observed_at"]

    # A never-started job has exactly zero completed work.
    started_at_job = _eta_fnum(job.get("started_at"))
    had_running_before = False
    for s in samples:
        if s["lease_generation"] is not None and lease_gen is not None and s["lease_generation"] < lease_gen:
            had_running_before = True
    if completed_units is None and job_state_cmp == "QUEUED" and started_at_job is None and not had_running_before \
            and job_attempt in (None, 0) and total_units is not None:
        completed_units = 0.0
        completed_explicit = True

    remaining_units = _eta_fnum(context.get("remaining_units"))
    if "retry_only" in job:
        retry_only = job.get("retry_only") is True
    else:
        retry_only = job_state_cmp in ("PAUSED", "INTERRUPTED") and job.get("resume_ref") is None
    work_warnings = []
    if retry_only and total_units is not None and job_state_cmp in ("INTERRUPTED", "PAUSED", "FAILED"):
        remaining_units = total_units
        completed_for_eta = None
        work_warnings.append("RESTARTS_FROM_ZERO_RETRY_ONLY")
    elif total_units is not None and completed_units is not None:
        if completed_units > total_units:
            work_warnings.append("PROGRESS_CLAMPED_TO_ZERO")
        remaining_units = max(0.0, total_units - completed_units)
    elif remaining_units is not None and remaining_units < 0:
        remaining_units = None

    # Freshness (live progress age + lease liveness). Time passing during PAUSED /
    # QUEUED / WAITING_EXTERNAL does not age counters (no compute advances there).
    fresh_reasons = []
    if completed_units is None:
        fresh_state = "UNKNOWN"
        fresh_reasons.append("PROGRESS_UNKNOWN")
    elif completed_explicit and progress_at is None:
        fresh_state = "CALLER_SUPPLIED"
    elif progress_at is None:
        fresh_state = "UNKNOWN"
        fresh_reasons.append("PROGRESS_TIMESTAMP_UNKNOWN")
    else:
        age_p = now_f - progress_at
        if age_p < -5.0:
            fresh_state = "STALE"
            fresh_reasons.append("TIMESTAMP_CLOCK_SKEW")
        elif age_p > ttl:
            fresh_state = "STALE"
            fresh_reasons.append("STALE_TELEMETRY")
        else:
            fresh_state = "FRESH"
    if progress_reset:
        fresh_state = "STALE"
        fresh_reasons.append("PROGRESS_COUNTER_RESET")

    lease_exp = _eta_fnum(job.get("expires_at"))
    if lease_exp is None and isinstance(job.get("active_lease"), dict):
        lease_exp = _eta_fnum(job["active_lease"].get("expires_at"))
    if job_state_cmp == "RUNNING":
        if lease_exp is not None and lease_exp <= now_f:
            fresh_state = "STALE"
            fresh_reasons.append("LEASE_EXPIRED")
        elif lease_exp is None:
            hb = _eta_fnum(job.get("heartbeat_at"))
            if hb is not None and now_f - hb > ttl:
                fresh_state = "STALE"
                fresh_reasons.append("HEARTBEAT_STALE")
        if "active_lease" in device and device.get("active_lease") is None and device.get("idle") is True:
            fresh_state = "STALE"
            fresh_reasons.append("NO_ACTIVE_DEVICE_LEASE")

    last_obs_candidates = [s["observed_at"] for s in samples if s["observed_at"] is not None]
    last_obs = max(last_obs_candidates) if last_obs_candidates else progress_at
    freshness = {
        "state": fresh_state,
        "last_observed_at": last_obs,
        "age_seconds": (now_f - last_obs) if last_obs is not None else None,
        "ttl_seconds": ttl,
        "reason_codes": _eta_unique(fresh_reasons),
    }

    # Interval timeline -> time accounts.
    default_act = act
    raw_intervals = telemetry.get("intervals") if isinstance(telemetry.get("intervals"), list) else (
        telemetry.get("timeline") if isinstance(telemetry.get("timeline"), list) else None)
    lease_events = telemetry.get("lease_events") if isinstance(telemetry.get("lease_events"), list) else None
    win_start = _eta_fnum(job.get("created_at"))
    win_end = now_f
    finished_at = _eta_fnum(job.get("finished_at"))
    if job_state_cmp in ETA_TERMINAL_STATES and finished_at is not None:
        win_end = finished_at

    if raw_intervals is not None:
        ivs = []
        for iv in raw_intervals:
            if isinstance(iv, dict):
                d = dict(iv)
                if "state" not in d and "activity" in d:
                    d["state"] = "RUNNING"
                if "reason_code" not in d and "reason" in d:
                    d["reason_code"] = d.get("reason")
                ivs.append(d)
    elif lease_events is not None:
        ivs = _intervals_from_lease_events(lease_events, job, default_activity=default_act, now_f=now_f)
    else:
        ivs = []
        if win_start is not None and win_end > win_start:
            eff_reason = _eta_str(job.get("effective_wait_reason")) or _eta_str(job.get("wait_reason"))
            wait_since = _eta_fnum(job.get("wait_since"))
            st_at = _eta_fnum(job.get("started_at"))

            def _push(s0, s1, st, act_v, rc):
                if s1 > s0:
                    ivs.append({"start": s0, "end": s1, "state": st, "activity": act_v, "reason_code": rc, "lease_generation": lease_gen})

            if job_state_cmp == "QUEUED":
                if wait_since is not None and win_start < wait_since < win_end:
                    _push(win_start, wait_since, "QUEUED", None, "QUEUE_ORDER")
                    _push(wait_since, win_end, "QUEUED", None, eff_reason or "QUEUE_ORDER")
                else:
                    _push(win_start, win_end, "QUEUED", None, eff_reason or "QUEUE_ORDER")
            elif job_state_cmp == "RUNNING":
                if st_at is not None and win_start < st_at < win_end:
                    _push(win_start, st_at, "QUEUED", None, "QUEUE_ORDER")
                    _push(st_at, win_end, "RUNNING", default_act, None)
                else:
                    _push(win_start, win_end, "RUNNING", default_act, None)
            elif job_state_cmp in ("PAUSED", "WAITING_EXTERNAL", "INTERRUPTED", "BLOCKED"):
                run_start = st_at if (st_at is not None and win_start < st_at < win_end) else win_start
                if run_start > win_start:
                    _push(win_start, run_start, "QUEUED", None, "QUEUE_ORDER")
                non_run_start = run_start
                if wait_since is not None and run_start < wait_since < win_end:
                    _push(run_start, wait_since, "RUNNING", default_act, None)
                    non_run_start = wait_since
                _push(non_run_start, win_end, job_state_cmp, None, eff_reason or job_state_cmp)
            else:
                # Without a terminal record (finished_at), do not fabricate a
                # terminal-state span running up to now.
                if job_state_cmp not in ETA_TERMINAL_STATES or finished_at is not None:
                    _push(win_start, win_end, job_state_cmp, None, eff_reason)
    # Guarantee activity on RUNNING intervals when caller left interval activity None.
    for iv in ivs:
        if (iv.get("state") or "").upper() == "RUNNING" and iv.get("activity") is None and default_act is not None:
            iv["activity"] = default_act

    accounts = _compute_accounts(ivs, samples, window_start=win_start, window_end=win_end, unit_hint=unit,
                                 job=job, attempts=telemetry.get("attempts"))

    # Per-category samples (current job samples only) for observed metrics.
    obs_scope_samples = [s for s in samples if lease_gen is None or s["lease_generation"] is None or s["lease_generation"] == lease_gen]
    obs_act_samples = [s for s in obs_scope_samples if s["activity"] == act] if act is not None else obs_scope_samples

    # Observed throughput over recent fresh-or-known current-attempt windows.
    rate_samples = sorted(
        [s for s in obs_act_samples if s["rate"] is not None and s["rate"] > 0],
        key=lambda s: (s["observed_at"] if s["observed_at"] is not None else float("-inf"), s["index"]))
    observed_throughput = None
    pair_rs = [s for s in rate_samples if s["units"] is not None and s["active_seconds"] is not None and s["active_seconds"] > 0]
    if pair_rs:
        last_k = pair_rs[-5:]
        su = sum(s["units"] for s in last_k)
        sa = sum(s["active_seconds"] for s in last_k)
        obs_t = max((s["observed_at"] for s in last_k if s["observed_at"] is not None), default=None)
        o_fresh = "UNKNOWN" if obs_t is None else ("STALE" if (now_f - obs_t > ttl or now_f - obs_t < -5.0) else "FRESH")
        rates = [s["rate"] for s in last_k]
        observed_throughput = {
            "value": (su / sa) if sa > 0 else None,
            "low": min(rates), "high": max(rates),
            "unit": (last_k[-1]["unit"] or unit or "tokens") + "/s",
            "window_seconds": sa, "sample_count": len(last_k),
            "observed_at": obs_t, "freshness": o_fresh,
            "basis": "OBSERVED_CURRENT_ATTEMPT_WINDOWS",
        }
    elif rate_samples:
        last_k = rate_samples[-5:]
        rates = [s["rate"] for s in last_k]
        obs_t = max((s["observed_at"] for s in last_k if s["observed_at"] is not None), default=None)
        o_fresh = "UNKNOWN" if obs_t is None else ("STALE" if (now_f - obs_t > ttl or now_f - obs_t < -5.0) else "FRESH")
        observed_throughput = {
            "value": sum(rates) / len(rates),
            "low": min(rates), "high": max(rates),
            "unit": (last_k[-1]["unit"] or unit or "tokens") + "/s",
            "window_seconds": None, "sample_count": len(last_k),
            "observed_at": obs_t, "freshness": o_fresh,
            "basis": "OBSERVED_EXPLICIT_THROUGHPUT_SAMPLES",
        }

    peaks = [s for s in samples if s["peak_memory_bytes"] is not None]
    peak_max_s = max(peaks, key=lambda s: s["peak_memory_bytes"]) if peaks else None
    utils = [s["gpu_utilization_percent"] for s in obs_act_samples if s["gpu_utilization_percent"] is not None]
    gpu_info = telemetry.get("gpu") if isinstance(telemetry.get("gpu"), dict) else (
        device.get("gpu") if isinstance(device.get("gpu"), dict) else {})
    observed = {
        "throughput": observed_throughput,
        "peak_memory_bytes": peak_max_s["peak_memory_bytes"] if peak_max_s else None,
        "peak_memory_source": peak_max_s["peak_memory_source"] if peak_max_s else None,
        "peak_memory_observed_at": peak_max_s["observed_at"] if peak_max_s else None,
        "gpu_utilization_percent": utils[-1] if utils else _eta_fnum(gpu_info.get("utilization_percent")),
        "gpu_total_memory_bytes": _eta_fnum(gpu_info.get("total_memory_bytes")),
        "gpu_free_memory_bytes": _eta_fnum(gpu_info.get("free_memory_bytes")),
    }

    # Idle / wait reason block (prefers job effective wait reason for non-running job,
    # then 07B device_status idle_reason).
    job_wait_reason = _eta_str(job.get("effective_wait_reason")) or _eta_str(job.get("wait_reason")) or _eta_str(telemetry.get("wait_reason"))
    idle_code = None
    if job_state_cmp in ("QUEUED", "PAUSED", "WAITING_EXTERNAL", "INTERRUPTED", "BLOCKED"):
        idle_code = job_wait_reason or {
            "QUEUED": "QUEUE_ORDER", "PAUSED": "PAUSED", "WAITING_EXTERNAL": "WAITING_EXTERNAL",
            "INTERRUPTED": "INTERRUPTED", "BLOCKED": "BLOCKED",
        }[job_state_cmp]
    elif _eta_str(device.get("idle_reason")):
        idle_code = _eta_str(device.get("idle_reason"))
    elif job_state_cmp == "RUNNING":
        idle_code = "RUNNING_ACTIVE" if job.get("idle") is not True else "NO_QUEUED_JOBS"

    waiting_seconds = _eta_fnum(job.get("waiting_seconds"))
    if waiting_seconds is None and job_state_cmp == "QUEUED" and _eta_fnum(job.get("wait_since")) is not None:
        waiting_seconds = max(0.0, now_f - _eta_fnum(job.get("wait_since")))
    q_pos = None
    q_items = device.get("queue") if isinstance(device.get("queue"), list) else None
    if job_state_cmp == "QUEUED" and q_items is not None and job_id is not None:
        queued_only = [q for q in q_items if isinstance(q, dict) and q.get("state") == "QUEUED"]
        for qi, q in enumerate(queued_only):
            if q.get("job_id") == job_id:
                q_pos = qi + 1
                break

    is_term_idle = job_state_cmp in ETA_TERMINAL_STATES and finished_at is not None
    if is_term_idle:
        idle_code = None
    idle_block = {
        "device_idle": device.get("idle") if isinstance(device.get("idle"), bool) else None,
        "idle_reason_code": idle_code,
        "idle_reason_label": ("任务已结束（终态，无任务级空闲/排队原因）" if is_term_idle
                              else (idle_reason_label(idle_code) if idle_code else "未知（未提供设备/队列状态）")),
        "job_wait_reason_code": job_wait_reason,
        "job_wait_reason_label": idle_reason_label(job_wait_reason) if job_wait_reason else None,
        "waiting_seconds": waiting_seconds,
        "blocking_job_id": _eta_str(job.get("blocking_job_id")),
        "queue_position_hint": q_pos,
    }

    # Calibration pool: dedupe (samples first, then history) and filter by exact dims.
    seen_keys = set()
    candidates = []
    duplicates_removed = 0
    for s in samples + histories:
        key = None
        if s.get("sample_id") is not None:
            key = ("id", s["sample_id"])
        elif s["attempt_id"] is not None and s["observed_at"] is not None and s["units"] is not None:
            key = ("att", s["attempt_id"], s["lease_generation"], s["observed_at"], s["units"], s["active_seconds"])
        elif s["origin"] == "history" and s["run_id"] is not None and s["observed_at"] is not None and s["active_seconds"] is not None:
            key = ("runwin", s["run_id"], s["job_id"], s["observed_at"], s["units"], s["active_seconds"])
        if key is not None:
            if key in seen_keys:
                duplicates_removed += 1
                continue
            seen_keys.add(key)
        candidates.append(s)

    rejected = {
        "total": 0, "hardware_mismatch": 0, "precision_mismatch": 0,
        "category_mismatch": 0, "unit_mismatch": 0,
        "length_or_batch_missing": 0, "lease_generation_ahead": 0, "invalid_rate": 0,
    }
    matched = []
    for s in candidates:
        if act is None or s["activity"] != act:
            rejected["category_mismatch"] += 1
        elif hw_key is None or s["hardware_key"] != hw_key:
            rejected["hardware_mismatch"] += 1
        elif prec_key is None or s["precision_key"] != prec_key:
            rejected["precision_mismatch"] += 1
        elif s["unit"] != unit:
            rejected["unit_mismatch"] += 1
        elif s["input_length"] is None or s["batch_size"] is None:
            rejected["length_or_batch_missing"] += 1
        elif lease_gen is not None and s["lease_generation"] is not None and s["lease_generation"] > lease_gen:
            rejected["lease_generation_ahead"] += 1
        elif s["rate"] is None or s["rate"] <= 0 or not _math.isfinite(s["rate"]):
            rejected["invalid_rate"] += 1
        else:
            matched.append(s)
    rejected["total"] = sum(v for k, v in rejected.items() if k != "total")
    matched.sort(key=lambda s: (s["observed_at"] if s["observed_at"] is not None else float("-inf"), s["index"]))

    breakdown = {"current_attempt": 0, "prior_attempts": 0, "other_runs": 0}
    for s in matched:
        if (s["run_id"] is not None and run_id is not None and s["run_id"] != run_id) or \
                (s["job_id"] is not None and job_id is not None and s["job_id"] != job_id):
            breakdown["other_runs"] += 1
        elif (lease_gen is not None and s["lease_generation"] is not None and s["lease_generation"] != lease_gen):
            breakdown["prior_attempts"] += 1
        elif (job_attempt is not None and s["attempt"] is not None and s["attempt"] != job_attempt):
            breakdown["prior_attempts"] += 1
        else:
            breakdown["current_attempt"] += 1

    hard_reasons = []
    if act is None:
        hard_reasons.append("ACTIVITY_UNKNOWN")
    if hw_key is None:
        hard_reasons.append("HARDWARE_UNKNOWN")
    if prec_key is None:
        hard_reasons.append("PRECISION_UNKNOWN")
    if L_ctx is None:
        hard_reasons.append("INPUT_LENGTH_UNKNOWN")
    if B_ctx is None:
        hard_reasons.append("BATCH_SIZE_UNKNOWN")
    if remaining_units is None:
        hard_reasons.append("TOTAL_OR_PROGRESS_UNKNOWN")

    ctx_info = {"unit": unit, "duplicates_removed": duplicates_removed, "basis": "LIVE_REMAINING"}

    def build_eta_core(reasons_extra, basis):
        ci = dict(ctx_info)
        ci["basis"] = basis
        return _fit_compute_eta(
            remaining_units=remaining_units, L_t=L_ctx, B_t=B_ctx,
            matched=matched, breakdown=breakdown, rejected=rejected,
            min_samples=min_samples, level=level, options=options,
            hard_reasons=list(hard_reasons) + list(reasons_extra),
            base_warnings=context_warnings + work_warnings + list(fresh_reasons if basis == "LIVE_REMAINING" and fresh_state in ("STALE", "UNKNOWN") else []),
            context_info=ci, hw_key=hw_key, prec_key=prec_key)

    non_run_reason_map = {
        "QUEUED": "JOB_QUEUED_WAIT_UNKNOWN",
        "PAUSED": "JOB_PAUSED_RESUME_TIME_UNKNOWN",
        "WAITING_EXTERNAL": "WAITING_EXTERNAL_DURATION_UNKNOWN",
        "BLOCKED": "JOB_BLOCKED_DURATION_UNKNOWN",
        "INTERRUPTED": "JOB_INTERRUPTED_RESUME_UNKNOWN",
    }

    if job_state_cmp in ETA_TERMINAL_STATES and finished_at is not None:
        eta_core = _fit_compute_eta(
            remaining_units=0.0, L_t=L_ctx if L_ctx is not None else 1.0,
            B_t=B_ctx if B_ctx is not None else 1.0,
            matched=matched, breakdown=breakdown, rejected=rejected,
            min_samples=1, level=level, options=options, hard_reasons=[],
            base_warnings=context_warnings + (["JOB_TERMINAL_UNSUCCESSFUL"] if job_state_cmp not in ("SUCCEEDED", "SKIPPED") else (["TASK_POLICY_SKIPPED"] if job_state_cmp == "SKIPPED" else [])),
            context_info={**ctx_info, "basis": "TERMINAL"}, hw_key=hw_key, prec_key=prec_key)
        # Terminal jobs are finished; remaining time is exactly zero regardless of pool size.
        eta_core.update({
            "status": "KNOWN", "low_seconds": 0.0, "high_seconds": 0.0, "point_seconds": 0.0,
            "basis": "TERMINAL", "reason_codes": [], "min_samples_required": min_samples,
            "interval_log_half_width": 0.0,
        })
        eta_core["expected_finish"] = {
            "low_at": finished_at, "high_at": finished_at,
            "timezone": _eta_str(job.get("server_timezone")) or _eta_str(telemetry.get("server_timezone")),
        }
        eta_core["assumptions"] = ["TERMINAL_NO_REMAINING_WORK"]
        eta_core["unit"] = "seconds"
        eta_core["conditional_compute_eta"] = None
    elif job_state_cmp in ETA_TERMINAL_STATES:
        # State claims terminal but there is no terminal completion record
        # (finished_at): never display a fabricated TERMINAL / 0s KNOWN claim.
        tz_cur = _eta_str(job.get("server_timezone")) or _eta_str(telemetry.get("server_timezone"))
        eta_core = _fit_compute_eta(
            remaining_units=0.0, L_t=L_ctx if L_ctx is not None else 1.0,
            B_t=B_ctx if B_ctx is not None else 1.0,
            matched=matched, breakdown=breakdown, rejected=rejected,
            min_samples=0, level=level, options=options, hard_reasons=["TERMINAL_RECORD_MISSING"],
            base_warnings=context_warnings, context_info={**ctx_info, "basis": "TERMINAL_RECORD_MISSING"},
            hw_key=hw_key, prec_key=prec_key)
        eta_core["min_samples_required"] = min_samples
        eta_core["expected_finish"] = {"low_at": None, "high_at": None, "timezone": tz_cur}
        eta_core["assumptions"] = ["TERMINAL_STATE_WITHOUT_FINISHED_AT_RECORD"]
        eta_core["unit"] = "seconds"
        eta_core["conditional_compute_eta"] = None
    elif job_state_cmp == "RUNNING":
        live_reasons = []
        if fresh_state not in ("FRESH", "CALLER_SUPPLIED"):
            if fresh_reasons:
                live_reasons.extend(fresh_reasons)
            else:
                live_reasons.append("PROGRESS_NOT_FRESH")
        eta_core = build_eta_core(live_reasons, "LIVE_REMAINING")
        eta_core["expected_finish"] = {
            "low_at": (now_f + eta_core["low_seconds"]) if eta_core["low_seconds"] is not None else None,
            "high_at": (now_f + eta_core["high_seconds"]) if eta_core["high_seconds"] is not None else None,
            "timezone": _eta_str(job.get("server_timezone")) or _eta_str(telemetry.get("server_timezone")),
        }
        eta_core["assumptions"] = ["CONTINUES_RUNNING_WITHOUT_PAUSE_OR_RESTART"] + ([] if has_explicit_job_state else ["JOB_STATE_NOT_GIVEN_ASSUMED_ACTIVE"])
        eta_core["unit"] = "seconds"
        eta_core["conditional_compute_eta"] = None
    else:
        base_code = non_run_reason_map.get(job_state_cmp, "JOB_STATE_UNKNOWN")
        eta_core = build_eta_core([base_code], "COMPLETION")
        eta_core["expected_finish"] = {
            "low_at": None, "high_at": None,
            "timezone": _eta_str(job.get("server_timezone")) or _eta_str(telemetry.get("server_timezone")),
        }
        eta_core["assumptions"] = []
        eta_core["unit"] = "seconds"
        eta_core["conditional_compute_eta"] = build_eta_core([], "IF_DISPATCHED_OR_RESUMED_NOW")
        eta_core["conditional_compute_eta"]["basis"] = "IF_DISPATCHED_OR_RESUMED_NOW"

    out = {
        "schema_version": 1,
        "scope": ETA_SCOPE,
        "generated_at": now_f,
        "job_state": job_state,
        "job": {
            "job_id": job_id, "project_id": project_id, "run_id": run_id, "task_id": task_id,
            "state": job_state, "lease_generation": lease_gen, "attempt": job_attempt,
            "created_at": _eta_fnum(job.get("created_at")), "started_at": _eta_fnum(job.get("started_at")),
            "finished_at": finished_at,
        },
        "activity": act,
        "hardware": {"hardware_key": hw_key, "label": hw_label, "device_uuid": hw_dev, "kind": hw_kind},
        "context": {
            "activity": act, "precision_key": prec_key,
            "dtype": _norm_dtype(p_dtype) or _norm_dtype(p_prec),
            "load_quantization": _norm_quant(p_lq),
            "input_length": L_ctx, "batch_size": B_ctx, "unit": unit,
            "total_units": total_units, "completed_units": completed_units,
            "remaining_units": remaining_units,
        },
        "freshness": freshness,
        "accounts": accounts,
        "observed": observed,
        "idle": idle_block,
        "eta": eta_core,
        "runnable": False,
        "training_authorized": False,
        "gpu_allocated": False,
        "queue_mutated": False,
    }
    # Canonical JSON check: guarantees finite floats and serializability.
    canonical(out)
    return out


def _receipt_observations(attempts, *, job, default_hw, default_prec, default_unit, default_act, params):
    out = []
    for idx, att in enumerate(attempts or []):
        if not isinstance(att, dict) or att.get("status") != "SUCCEEDED":
            continue
        receipt = att.get("receipt")
        if not isinstance(receipt, dict) and isinstance(att.get("receipt_json"), str):
            try:
                receipt = loads(att["receipt_json"])
            except Exception:
                receipt = None
        if not isinstance(receipt, dict):
            continue
        merged = dict(receipt)
        merged.setdefault("observed_at", att.get("finished_at"))
        merged.setdefault("attempt", att.get("attempt"))
        merged.setdefault("attempt_id", att.get("attempt_id"))
        merged.setdefault("lease_generation", att.get("lease_generation"))
        merged.setdefault("job_id", att.get("job_id") or job.get("job_id"))
        merged.setdefault("run_id", att.get("run_id") or job.get("run_id"))
        if "activity" not in merged:
            merged["activity"] = default_act
        if "hardware" not in merged:
            merged["hardware"] = default_hw[0] if default_hw[0] is not None else default_hw[1]
        if "precision" not in merged and "dtype" not in merged:
            merged["dtype"] = default_prec[0]
            merged["load_quantization"] = default_prec[1]
        for pk, val in (("input_length", params.get("max_length")), ("micro_batch_size", params.get("micro_batch_size"))):
            if pk not in merged and val is not None:
                merged[pk] = val
        if default_unit and "unit" not in merged:
            merged["unit"] = default_unit
        out.append(merged)
    return out


def collect_job_telemetry(source, job_id, *, project_id=None, now=None,
                          extra_samples=(), history=None, context=None, timeline=None,
                          gpu_snapshot=None, ttl_seconds=None, include_history_from_same_device=False) -> dict:
    """Read-only telemetry assembly from 07B/06A SQLite tables for one job.

    Reads job_queue (via manager.get_job), lease_events, task_attempts, dag_runs and
    device_status (idle reason / queue order). Never writes to the store, never
    probes hardware or processes. `project_id`, when supplied, must match the job.
    """
    from .leases import DeviceLeaseManager
    from .state import StateStore

    manager = source if isinstance(source, DeviceLeaseManager) else None
    store = source if isinstance(source, StateStore) else (manager.store if manager is not None else None)
    if manager is None:
        require(store is not None and isinstance(store, StateStore), "StateStore or DeviceLeaseManager required")
        manager = store.leases
    job_id_s = _eta_str(job_id)
    require(job_id_s is not None, "job_id required")
    now_f = _eta_fnum(now)
    if now_f is None:
        now_f = float(manager.clock())

    job = manager.evaluate(job_id_s, now=now_f)
    if project_id is not None:
        require(job.get("project_id") == project_id, "job does not belong to requested project_id")

    events = manager.events(job_id=job_id_s, limit=5000)
    device_status = None
    if job.get("device_uuid") and job.get("kind") == "gpu":
        device_status = manager.device_status(job["device_uuid"], now=now_f)

    attempts = []
    dag_node = {}
    dag_task = {}
    own_job_receipts = []
    peer_receipt_rows = []
    with store._db() as db:
        own_job_receipts = [dict(r) for r in db.execute(
            "SELECT job_id, attempt, stage_id, receipt_json, lease_generation FROM job_receipts WHERE job_id=? ORDER BY rowid",
            (job_id_s,)).fetchall()]
        if include_history_from_same_device and job.get("device_uuid"):
            # Same physical device AND same project only (project history never leaks across projects).
            peer_receipt_rows = [dict(r) for r in db.execute(
                "SELECT jr.job_id, jr.attempt, jr.stage_id, jr.receipt_json, jr.lease_generation, "
                "jq.metadata_json, jq.finished_at FROM job_receipts jr JOIN job_queue jq ON jr.job_id=jq.job_id "
                "WHERE jq.device_uuid=? AND jq.project_id=? AND jr.job_id<>? ORDER BY jr.rowid",
                (job["device_uuid"], job["project_id"], job_id_s)).fetchall()]

        if job.get("run_id"):
            rows = db.execute(
                "SELECT * FROM task_attempts WHERE run_id=? OR job_id=? ORDER BY rowid",
                (job["run_id"], job_id_s)).fetchall()
        else:
            rows = db.execute("SELECT * FROM task_attempts WHERE job_id=? ORDER BY rowid", (job_id_s,)).fetchall()
        seen_att = set()
        for r in rows:
            aid = r["attempt_id"]
            if aid in seen_att:
                continue
            seen_att.add(aid)
            d = dict(r)
            # Only attach attempts of THIS job (or same run+task for context) to history.
            attempts.append(d)
        if job.get("run_id"):
            trow = db.execute("SELECT * FROM dag_tasks WHERE run_id=? ORDER BY position LIMIT 200", (job["run_id"],)).fetchall()
            dr = db.execute("SELECT graph_json FROM dag_runs WHERE run_id=?", (job["run_id"],)).fetchone()
            graph = None
            if dr is not None:
                try:
                    graph = loads(dr["graph_json"])
                except Exception:
                    graph = None
            # Match task via attempt rows for this job or explicit task_id metadata.
            meta_tid = (job.get("metadata") or {}).get("task_id")
            own_att_tid = None
            for d in attempts:
                if d.get("job_id") == job_id_s and d.get("task_id"):
                    own_att_tid = d["task_id"]
                    break
            target_tid = meta_tid or own_att_tid or (trow[0]["task_id"] if len(trow) == 1 else None)
            for r in trow:
                if r["task_id"] == target_tid:
                    dag_task = dict(r)
                    break
            if isinstance(graph, dict) and target_tid:
                for n in graph.get("nodes", []):
                    if isinstance(n, dict) and n.get("id") == target_tid:
                        dag_node = n
                        break

    meta = dict(job.get("metadata") or {})
    params = dict(dag_node.get("parameters") or {}) if isinstance(dag_node.get("parameters"), dict) else {}
    extra_params = meta.get("parameters") if isinstance(meta.get("parameters"), dict) else {}
    params.update(extra_params)
    params.update({k: meta[k] for k in ("max_steps", "max_length", "micro_batch_size", "batch_size", "dtype", "load_quantization", "tokens_per_step", "total_tokens", "total_units") if k in meta})

    capability = dag_node.get("capability") or meta.get("capability")
    stage_id = dag_node.get("id") or meta.get("stage_id") or dag_task.get("task_id")
    kind_hint = dag_node.get("kind") or meta.get("job_kind") or job.get("kind")
    default_act = _infer_activity(meta.get("activity"), capability, stage_id, meta.get("stage_kind"),
                                  # resource_kind / queue kind 'gpu'/'cpu' are not activity names
                                  kind_hint if kind_hint not in ("gpu", "cpu") else None)

    gpu_name = None
    gpu_dict = None
    if isinstance(gpu_snapshot, dict):
        gpu_dict = gpu_snapshot
        gpu_name = _eta_str(gpu_snapshot.get("name")) or _eta_str(gpu_snapshot.get("model"))
    elif isinstance(meta.get("gpu_name"), str):
        gpu_name = meta.get("gpu_name")

    hardware_input = meta.get("hardware") or gpu_name or job.get("device_uuid")
    hw_key, hw_label, hw_dev, hw_kind = _hardware_info(
        hardware_input, device_uuid=job.get("device_uuid"), gpu_name=gpu_name, kind=job.get("kind"))
    # Prefer GPU model name for hardware_key when available so same-model GPUs calibrate
    # together while explicit hardware_id / device_uuid still pins a specific device.
    if gpu_name and not isinstance(meta.get("hardware"), (str, dict)):
        hw_key = gpu_name

    unit_hint = _eta_str(meta.get("unit"))
    if unit_hint is None and default_act == "scoring":
        unit_hint = "samples"
    elif unit_hint is None:
        unit_hint = "tokens"

    receipt_obs = _receipt_observations(
        attempts, job=job, default_hw=(hw_key, hw_label, hw_dev, hw_kind), default_prec=(params.get("dtype"), params.get("load_quantization")),
        default_unit=unit_hint, default_act=default_act, params=params)

    samples = [dict(s) for s in extra_samples if isinstance(s, dict)]
    # Completed attempt receipts are historical windows of THIS job (same run/job).
    for r in receipt_obs:
        samples.append(r)

    # 07B standalone job_receipts for this job also serve as real observed windows.
    for jr in own_job_receipts:
        try:
            rc = loads(jr["receipt_json"])
        except Exception:
            rc = None
        if isinstance(rc, dict):
            samples.append({
                **rc, "origin": "receipt",
                "observed_at": job.get("finished_at") or job.get("updated_at") or now_f,
                "attempt": jr["attempt"], "lease_generation": jr["lease_generation"],
                "job_id": jr["job_id"], "run_id": job.get("run_id"),
                "activity": default_act, "hardware": hw_key, "unit": unit_hint,
                "dtype": params.get("dtype"), "load_quantization": params.get("load_quantization"),
                "input_length": params.get("max_length"), "micro_batch_size": params.get("micro_batch_size"),
            })

    # Also include explicitly supplied cross-run history (must carry own hardware/precision).
    hist_list = [dict(h) for h in history if isinstance(h, dict)] if isinstance(history, (list, tuple)) else []
    for pr in peer_receipt_rows:
        try:
            rc = loads(pr["receipt_json"])
        except Exception:
            rc = None
        if not isinstance(rc, dict):
            continue
        try:
            pmeta = loads(pr["metadata_json"] or "{}")
        except Exception:
            pmeta = {}
        if not isinstance(pmeta, dict):
            pmeta = {}
        pparams = pmeta.get("parameters") if isinstance(pmeta.get("parameters"), dict) else {}
        pdtype = pmeta.get("dtype") if pmeta.get("dtype") is not None else pparams.get("dtype")
        plq = pmeta.get("load_quantization") if pmeta.get("load_quantization") is not None else pparams.get("load_quantization")
        pact = _infer_activity(pmeta.get("activity"), pmeta.get("capability")) or default_act
        punit = _eta_str(pmeta.get("unit")) or unit_hint
        hist_list.append({
            **rc, "activity": pact,
            "hardware": hw_key if hw_key is not None else job.get("device_uuid"),
            "dtype": pdtype, "load_quantization": plq, "unit": punit,
            "input_length": _eta_posnum(pmeta.get("max_length")) or _eta_posnum(pparams.get("max_length")),
            "micro_batch_size": _eta_posnum(pmeta.get("micro_batch_size")) or _eta_posnum(pparams.get("micro_batch_size")),
            "observed_at": _eta_fnum(pr.get("finished_at")),
            "attempt": pr.get("attempt"), "lease_generation": pr.get("lease_generation"),
            "job_id": pr.get("job_id"), "run_id": None, "sample_id": None,
        })

    ctx = {
        "activity": default_act,
        "hardware": meta.get("hardware") or gpu_name or job.get("device_uuid"),
        "dtype": params.get("dtype"),
        "load_quantization": params.get("load_quantization"),
        "precision": meta.get("precision"),
        "unit": unit_hint,
        "parameters": params,
        "total_units": meta.get("total_units") if meta.get("total_units") is not None else params.get("total_units"),
        "total_steps": params.get("max_steps"),
    }
    if job.get("device_uuid"):
        ctx["device_uuid"] = job.get("device_uuid")
    for k, v in (context or {}).items():
        ctx[k] = v

    payload = {
        "schema_version": 1,
        "now": now_f,
        "lease_events": events,
        "ttl_seconds": ttl_seconds if ttl_seconds is not None else meta.get("telemetry_ttl_seconds"),
        "job": {
            **job,
            "task_id": (dag_task.get("task_id") if dag_task else None) or meta.get("task_id"),
        },
        "context": ctx,
        "samples": samples,
        "history": hist_list,
        "device": device_status,
        "gpu": gpu_dict,
        "attempts": [
            {k: a.get(k) for k in ("attempt_id", "attempt", "task_id", "status", "started_at", "finished_at", "lease_generation", "job_id", "resource_kind", "error_type")}
            for a in attempts
        ],
        "dag_task": {
            "task_id": dag_task.get("task_id"), "status": dag_task.get("status"),
            "wait_reason": dag_task.get("wait_reason"), "block_reason": dag_task.get("block_reason"),
        } if dag_task else None,
        "runnable": False,
        "training_authorized": False,
    }
    if timeline is not None:
        payload["intervals"] = timeline
    return payload


def collect_job_resource_eta(source, job_id, *, project_id=None, now=None, **kwargs):
    """Collect read-only job telemetry and evaluate estimate_resource_eta on it."""
    tel = collect_job_telemetry(source, job_id, project_id=project_id, now=now, **kwargs)
    return estimate_resource_eta(tel, now=_eta_fnum(now) or tel["now"])


def collect_device_resource_monitor(source, device_uuid, *, project_id=None, now=None,
                                    history=None, context_by_job=None, gpu_snapshot=None,
                                    ttl_seconds=None, max_jobs=50, include_history_from_same_device=False,
                                    extra_samples_by_job=None) -> dict:
    """Read-only device view combining 07B device_status (idle reason) and per-job ETA.

    Queue contention on a physical GPU is global by device_uuid (07B invariant), so
    device idle/queue state is never filtered to one project. Per-job ETA entries
    include their own project_id so the UI can label or filter presentation.
    `project_id`, when supplied, only annotates counts and never mutates anything.
    """
    from .leases import DeviceLeaseManager
    from .state import StateStore

    manager = source if isinstance(source, DeviceLeaseManager) else None
    if manager is None:
        require(isinstance(source, StateStore), "StateStore or DeviceLeaseManager required")
        manager = source.leases
    now_f = _eta_fnum(now) if _eta_fnum(now) is not None else float(manager.clock())
    require(type(max_jobs) is int and 1 <= max_jobs <= 500, "max_jobs must be in 1..500")
    dev = manager.device_status(device_uuid, now=now_f)
    dev["idle_reason_label"] = idle_reason_label(dev.get("idle_reason"))

    ctx_map = context_by_job if isinstance(context_by_job, dict) else {}
    xs_map = extra_samples_by_job if isinstance(extra_samples_by_job, dict) else {}
    job_results = []
    active_result = None
    queue_items = dev.get("queue") or []
    for item in queue_items[:max_jobs]:
        jid = item.get("job_id")
        if not jid:
            continue
        res = collect_job_resource_eta(
            manager, jid, now=now_f, history=history, gpu_snapshot=gpu_snapshot,
            context=ctx_map.get(jid), ttl_seconds=ttl_seconds, extra_samples=xs_map.get(jid, ()),
            include_history_from_same_device=include_history_from_same_device)
        job_results.append(res)
        if item.get("state") == "RUNNING" and active_result is None:
            active_result = res

    project_queued = None
    if project_id is not None:
        project_queued = sum(1 for q in queue_items if q.get("project_id") == project_id and q.get("state") == "QUEUED")

    peaks = [r["observed"]["peak_memory_bytes"] for r in job_results if r["observed"]["peak_memory_bytes"] is not None]
    out = {
        "schema_version": 1,
        "scope": DEVICE_RESOURCE_MONITOR_SCOPE,
        "generated_at": now_f,
        "project_id": project_id,
        "device": dev,
        "idle": {
            "idle": dev.get("idle"),
            "idle_reason_code": dev.get("idle_reason"),
            "idle_reason_label": dev.get("idle_reason_label"),
        },
        "queue_summary": {
            "total_items": len(queue_items),
            "queued_count": dev.get("queued_count"),
            "project_queued_count": project_queued,
            "running_count": sum(1 for q in queue_items if q.get("state") == "RUNNING"),
            "paused_count": sum(1 for q in queue_items if q.get("state") == "PAUSED"),
            "waiting_external_count": sum(1 for q in queue_items if q.get("state") == "WAITING_EXTERNAL"),
        },
        "active_job": active_result,
        "jobs": job_results,
        "observed_peak_memory_bytes": max(peaks) if peaks else None,
        "history_sample_count": len(history) if isinstance(history, (list, tuple)) else 0,
        "runnable": False,
        "training_authorized": False,
        "gpu_allocated": False,
        "queue_mutated": False,
    }
    canonical(out)
    return out


def evaluate_prediction_error(pairs) -> dict:
    """Evaluate predicted interval coverage and point error over explicit pairs.

    Each item: {low_seconds, high_seconds, actual_seconds} (point_seconds optional;
    point defaults to midpoint of low/high). Empty input returns null metrics, never 0.
    Only computes arithmetic on supplied numbers; does not assert GPU provenance.
    """
    require(isinstance(pairs, (list, tuple)), "pairs must be a sequence")
    rows = []
    abs_pct = []
    abs_err = []
    covered = 0
    for p in pairs:
        require(isinstance(p, dict), "each pair must be a dict")
        lo = _eta_fnum(p.get("low_seconds"))
        hi = _eta_fnum(p.get("high_seconds"))
        act_s = _eta_fnum(p.get("actual_seconds"))
        require(lo is not None and hi is not None and act_s is not None and lo >= 0 and hi >= lo and act_s >= 0,
                "pair bounds and actual_seconds must be finite >= 0 with low<=high")
        pt = _eta_fnum(p.get("point_seconds"))
        if pt is None:
            pt = (lo + hi) / 2.0
        hit = lo <= act_s <= hi
        if hit:
            covered += 1
        err = abs(pt - act_s)
        abs_err.append(err)
        ape = (err / act_s) if act_s > 0 else None
        if ape is not None:
            abs_pct.append(ape)
        rows.append({
            "low_seconds": lo, "high_seconds": hi, "point_seconds": pt,
            "actual_seconds": act_s, "covered": hit, "absolute_error_seconds": err,
            "absolute_percentage_error": ape,
        })
    n = len(rows)
    sorted_err = sorted(abs_err)
    sorted_pct = sorted(abs_pct)
    def _median(vals):
        if not vals:
            return None
        m = len(vals) // 2
        return vals[m] if len(vals) % 2 else (vals[m - 1] + vals[m]) / 2.0
    out = {
        "count": n,
        "within_interval_count": covered if n else 0,
        "coverage_rate": (covered / n) if n else None,
        "mean_absolute_error_seconds": (sum(sorted_err) / n) if n else None,
        "median_absolute_error_seconds": _median(sorted_err) if n else None,
        "mean_absolute_percentage_error": (sum(sorted_pct) / len(sorted_pct)) if sorted_pct else None,
        "median_absolute_percentage_error": _median(sorted_pct) if sorted_pct else None,
        "items": rows,
    }
    canonical(out)
    return out
