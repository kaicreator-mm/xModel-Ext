/**
 * R6 07C resource monitoring and ETA read models, strict parsers and pure TS mirror.
 *
 * Contract: telemetry -> ETA range.
 * Numeric mirror of workflow/recovery.py:estimate_resource_eta (same ridge fit,
 * Gauss-Jordan solve, precomputed Student t table and interval rules).
 *
 * Invariants (identical to backend):
 * - Never fabricates throughput, peaks, sample counts or completion bounds.
 * - status === "UNKNOWN" always implies low_seconds / high_seconds / point_seconds === null.
 * - Matching requires activity, hardware_key, precision_key and unit; calibration is
 *   log-space ridge on ln(input_length / L_ref) and ln(micro batch_size / B_ref).
 * - Training / generation / scoring / wait (queue, pause, external, blocked) time
 *   accounts use sweep-line non-overlap union so wall == sum of buckets.
 * - Read-only: no authority flags; runnable/training_authorized/gpu_allocated/queue_mutated false.
 */

export const ETA_SCOPE = "XMODEL_R6_07C_RESOURCE_ETA_V1";
export const DEVICE_RESOURCE_MONITOR_SCOPE = "XMODEL_R6_07C_DEVICE_RESOURCE_MONITOR_V1";
export const ETA_CATEGORIES = ["training", "generation", "scoring"] as const;
export type ActivityCategory = typeof ETA_CATEGORIES[number];
const ETA_TERMINAL_STATES = new Set(["SUCCEEDED", "COMPLETE", "FAILED", "CANCELLED", "SKIPPED"]);
const DEFAULT_ETA_MIN_SAMPLES = 3;
const DEFAULT_ETA_TTL_SECONDS = 60.0;

export type ConfidenceLevel = 0.8 | 0.9 | 0.95 | 0.99;

export interface SampleCountBreakdown {
  current_attempt: number;
  prior_attempts: number;
  other_runs: number;
}

export interface RejectedSamples {
  total: number;
  hardware_mismatch: number;
  precision_mismatch: number;
  category_mismatch: number;
  unit_mismatch: number;
  length_or_batch_missing: number;
  lease_generation_ahead: number;
  invalid_rate: number;
}

export interface CalibrationInfo {
  hardware_key: string | null;
  precision_key: string | null;
  input_length: number | null;
  batch_size: number | null;
  unit: string | null;
  observed_length_min: number | null;
  observed_length_max: number | null;
  observed_batch_min: number | null;
  observed_batch_max: number | null;
  slope_length: number | null;
  slope_batch: number | null;
  residual_std_log: number | null;
  ridge_lambda: number;
  duplicates_removed: number;
}

export interface EtaCore {
  status: "KNOWN" | "UNKNOWN";
  basis: string;
  low_seconds: number | null;
  high_seconds: number | null;
  point_seconds: number | null;
  sample_count: number;
  sample_count_breakdown: SampleCountBreakdown;
  min_samples_required: number;
  confidence_level: number;
  confidence_method: string;
  interval_basis: string;
  interval_log_half_width: number | null;
  throughput_range: {low: number; high: number; median: number; unit: string} | null;
  calibration: CalibrationInfo;
  reason_codes: string[];
  warnings: string[];
  rejected_samples: RejectedSamples;
  expected_finish?: {low_at: number | null; high_at: number | null; timezone: string | null};
  assumptions?: string[];
  unit?: string;
  conditional_compute_eta?: EtaCore | null;
}

export interface CategoryAccount {
  elapsed_seconds: number;
  units: number | null;
  unit: string | null;
  throughput: number | null;
  peak_memory_bytes: number | null;
  peak_memory_source: string | null;
  sample_count: number;
}

export interface WaitAccount {
  elapsed_seconds: number;
  queue_seconds: number;
  pause_seconds: number;
  external_seconds: number;
  blocked_seconds: number;
  other_seconds: number;
  by_reason: Record<string, number>;
}

export interface TimeAccounts {
  training: CategoryAccount;
  generation: CategoryAccount;
  scoring: CategoryAccount;
  wait: WaitAccount;
  unclassified_seconds: number;
  wall_seconds: number;
  active_seconds: number;
  attempt_count: number;
  restart_count: number;
}

export interface ObservedThroughput {
  value: number | null;
  low: number;
  high: number;
  unit: string;
  window_seconds: number | null;
  sample_count: number;
  observed_at: number | null;
  freshness: "FRESH" | "STALE" | "UNKNOWN";
  basis: string;
}

export interface ObservedMetrics {
  throughput: ObservedThroughput | null;
  peak_memory_bytes: number | null;
  peak_memory_source: string | null;
  peak_memory_observed_at: number | null;
  gpu_utilization_percent: number | null;
  gpu_total_memory_bytes: number | null;
  gpu_free_memory_bytes: number | null;
}

export interface IdleInfo {
  device_idle: boolean | null;
  idle_reason_code: string | null;
  idle_reason_label: string;
  job_wait_reason_code: string | null;
  job_wait_reason_label: string | null;
  waiting_seconds: number | null;
  blocking_job_id: string | null;
  queue_position_hint: number | null;
}

export interface FreshnessInfo {
  state: "FRESH" | "STALE" | "UNKNOWN" | "CALLER_SUPPLIED";
  last_observed_at: number | null;
  age_seconds: number | null;
  ttl_seconds: number;
  reason_codes: string[];
}

export interface ResourceEtaResult {
  schema_version: 1;
  scope: typeof ETA_SCOPE;
  generated_at: number;
  job_state: string;
  job: {
    job_id: string | null; project_id: string | null; run_id: string | null; task_id: string | null;
    state: string; lease_generation: number | null; attempt: number | null;
    created_at: number | null; started_at: number | null; finished_at: number | null;
  };
  activity: ActivityCategory | null;
  hardware: {hardware_key: string | null; label: string | null; device_uuid: string | null; kind: string | null};
  context: {
    activity: ActivityCategory | null; precision_key: string | null; dtype: string | null; load_quantization: string | null;
    input_length: number | null; batch_size: number | null; unit: string;
    total_units: number | null; completed_units: number | null; remaining_units: number | null;
  };
  freshness: FreshnessInfo;
  accounts: TimeAccounts;
  observed: ObservedMetrics;
  idle: IdleInfo;
  eta: EtaCore;
  runnable: false;
  training_authorized: false;
  gpu_allocated: false;
  queue_mutated: false;
}

export interface DeviceResourceMonitorResult {
  schema_version: 1;
  scope: typeof DEVICE_RESOURCE_MONITOR_SCOPE;
  generated_at: number;
  project_id: string | null;
  device: Record<string, unknown>;
  idle: {idle: boolean | null; idle_reason_code: string | null; idle_reason_label: string};
  queue_summary: {
    total_items: number; queued_count: number | null; project_queued_count: number | null;
    running_count: number; paused_count: number; waiting_external_count: number;
  };
  active_job: ResourceEtaResult | null;
  jobs: ResourceEtaResult[];
  observed_peak_memory_bytes: number | null;
  history_sample_count: number;
  runnable: false;
  training_authorized: false;
  gpu_allocated: false;
  queue_mutated: false;
}

type Dict = Record<string, unknown>;

export const isRecord = (x: unknown): x is Dict => !!x && typeof x === "object" && !Array.isArray(x);

const ETA_ACTIVITY_CATS: readonly string[] = ETA_CATEGORIES;

const _ACTIVITY_EXACT: Record<string, ActivityCategory> = {
  training: "training", train: "training", sft: "training",
  finetune: "training", fine_tune: "training", lora: "training",
  qlora: "training", dpo: "training", cpo: "training",
  generation: "generation", generate: "generation", gen: "generation",
  synthesis: "generation", synth: "generation",
  scoring: "scoring", score: "scoring", eval: "scoring",
  evaluate: "scoring", evaluation: "scoring", metric: "scoring",
  metrics: "scoring", judge: "scoring",
};

const IDLE_REASON_LABELS: Record<string, string> = {
  NO_QUEUED_JOBS: "设备空闲：队列无排队任务",
  GPU_LEASE_ACTIVE: "设备被有效 GPU 租约占用（非空闲）",
  RUNNING_ACTIVE: "任务运行中（占用租约）",
  GPU_MEMORY_LOW: "空闲显存不足，低于准入最小空闲显存要求",
  EXTERNAL_GPU_PROCESS: "存在外部 GPU 进程占用（不抢占、不杀外部进程）",
  LIVE_RESOURCE_UNKNOWN: "实时资源探测结果不确定，按保守策略继续等待",
  OLD_LEASE_PROCESS_ALIVE: "旧租约工作进程仍存活，禁止回收或派发",
  OLD_LEASE_UNIT_ACTIVE: "旧租约 systemd 单元仍活跃，禁止回收或派发",
  OLD_LEASE_UNCERTAIN: "旧租约进程/单元状态不确定，等待进一步确认",
  DEPENDENCY_PENDING: "上游依赖任务尚未完成，等待依赖",
  DEPENDENCY_FAILED: "上游依赖失败/取消，后续任务阻塞",
  DEADLINE_WINDOW_CLOSED: "已超过派发截止窗口（deadline），不再新派发",
  STOP_AFTER_REACHED: "已达到 stop_after 停止条件，停止继续推进",
  APPROVAL_REQUIRED: "等待显式确认批准（GPU 任务未 confirmed）",
  CAPABILITY_HOLD: "环境能力快照为 HOLD（过期、未验证或无 CUDA）",
  DEVICE_MISMATCH: "目标设备与绑定设备 UUID 不一致",
  DEVICE_NOT_PRESENT: "目标物理设备当前不在线/不可见",
  QUEUE_ORDER: "按队列优先级、截止时间与入队顺序排队等待",
  CANCEL_REQUESTED: "已请求取消，等待当前执行单元响应退出",
  PAUSED: "已暂停（封存游标并释放租约，等待恢复）",
  WAITING_EXTERNAL: "等待外部回传/外部作业（租约已释放）",
  INTERRUPTED: "执行中断（进程退出/失联，等待重试或恢复）",
  BLOCKED: "任务被策略或资源门禁阻塞",
  JOB_NOT_QUEUED: "任务当前不在队列中（未入队或已离开队列）",
};

const ETA_REASON_LABELS: Record<string, string> = {
  INSUFFICIENT_SAMPLES: "匹配样本不足，无法给出可靠区间",
  TERMINAL_RECORD_MISSING: "任务状态标为终态但缺少完成时间记录（finished_at），无法确认终态完成或零剩余",
  JOB_QUEUED_WAIT_UNKNOWN: "任务排队中，排队等待时长未知（完成 ETA 未知）",
  JOB_PAUSED_RESUME_TIME_UNKNOWN: "任务已暂停，恢复时间未知（完成 ETA 未知）",
  WAITING_EXTERNAL_DURATION_UNKNOWN: "等待外部回传/外部作业，持续时间未知",
  JOB_BLOCKED_DURATION_UNKNOWN: "任务被门禁阻塞，解除阻塞时间未知",
  JOB_INTERRUPTED_RESUME_UNKNOWN: "任务已中断，重试/恢复时间未知",
  JOB_STATE_UNKNOWN: "任务状态未知，无法判定完成 ETA",
  STALE_TELEMETRY: "最新遥测已过期（超出 TTL），进度不可信",
  LEASE_EXPIRED: "07B 设备租约已到期，原所有者不再可信",
  HEARTBEAT_STALE: "租约心跳已过期",
  NO_ACTIVE_DEVICE_LEASE: "任务标记运行中但设备无有效租约",
  TIMESTAMP_CLOCK_SKEW: "遥测时间戳超前于当前时间（时钟偏差）",
  PROGRESS_UNKNOWN: "当前已完成工作量未知",
  PROGRESS_TIMESTAMP_UNKNOWN: "进度缺少观测时间戳，无法判断新鲜度",
  PROGRESS_NOT_FRESH: "进度遥测非新鲜状态",
  PROGRESS_COUNTER_RESET: "同一租约代内进度计数回退（疑似进程内重置）",
  ACTIVITY_UNKNOWN: "活动类型未知（无法归入训练/生成/打分）",
  HARDWARE_UNKNOWN: "目标硬件型号/UUID 未指定",
  PRECISION_UNKNOWN: "目标精度/量化组合未指定",
  INPUT_LENGTH_UNKNOWN: "目标输入长度未指定",
  BATCH_SIZE_UNKNOWN: "目标 micro batch size 未指定",
  TOTAL_OR_PROGRESS_UNKNOWN: "总工作量或已完成进度未知",
  REMAINING_WORK_UNKNOWN: "剩余工作量未知",
  NUMERIC_UNSTABLE: "数值拟合不稳定，拒绝输出区间",
};

const ETA_WARNING_LABELS: Record<string, string> = {
  EXTRAPOLATED_INPUT_LENGTH: "目标输入长度超出样本观测范围（已按距离加宽区间）",
  EXTRAPOLATED_BATCH_SIZE: "目标 batch size 超出样本观测范围（已按距离加宽区间）",
  SMALL_SAMPLE_SIZE: "样本池较小，区间不确定性偏高",
  INPUT_LENGTH_FROM_MAX_LENGTH: "输入长度取自配置 max_length 上限而非实测均值",
  RESTARTS_FROM_ZERO_RETRY_ONLY: "无封存游标只能重试，恢复后按全量工作量重算",
  PROGRESS_CLAMPED_TO_ZERO: "已报告进度达到/超过总量，剩余工作量按 0 处理",
  JOB_TERMINAL_UNSUCCESSFUL: "任务以失败/取消终态结束，本运行不再产生剩余执行时间",
  TASK_POLICY_SKIPPED: "任务按策略跳过（未执行），剩余执行时间为 0",
  STALE_TELEMETRY: "参考吞吐的最近一次窗口较旧，展示为过期参考值",
  PROGRESS_UNKNOWN: "进度来自最后已知计数，样本间隔较长",
};

export function idleReasonLabel(code: string | null | undefined): string {
  if (!code) return "未提供原因码";
  return IDLE_REASON_LABELS[code] ?? code;
}

export function etaReasonLabel(code: string): string {
  return ETA_REASON_LABELS[code] ? `${ETA_REASON_LABELS[code]}（${code}）` : code;
}

export function etaWarningLabel(code: string): string {
  return ETA_WARNING_LABELS[code] ? `${ETA_WARNING_LABELS[code]}（${code}）` : code;
}

function fnum(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function posnum(v: unknown): number | null {
  const n = fnum(v);
  return n !== null && n > 0 ? n : null;
}

function strOf(v: unknown): string | null {
  return typeof v === "string" && v.trim().length > 0 ? v.trim() : null;
}

function intOf(v: unknown): number | null {
  return typeof v === "number" && Number.isInteger(v) ? v : null;
}

function uniqStr(seq: string[]): string[] {
  const out: string[] = [];
  for (const item of seq) {
    if (item && !out.includes(item)) out.push(item);
  }
  return out;
}

function pick(dicts: Dict[], keys: string[]): [unknown, string | null] {
  for (const key of keys) {
    for (const d of dicts) {
      if (key in d && d[key] !== null && d[key] !== undefined) return [d[key], key];
    }
  }
  return [null, null];
}

function etaDicts(raw: Dict): Dict[] {
  const out: Dict[] = [raw];
  for (const k of ["receipt", "evidence", "metrics", "result", "training", "outputs", "actual_controls", "parameters"]) {
    const sub = raw[k];
    if (isRecord(sub) && !out.includes(sub)) out.push(sub);
  }
  return out;
}

function normActivity(value: unknown): ActivityCategory | null {
  const s = strOf(value);
  if (!s) return null;
  const low = s.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(_ACTIVITY_EXACT, low)) return _ACTIVITY_EXACT[low];
  const tokens = low.split(/[^a-z0-9]+/).filter(Boolean);
  for (const t of tokens) {
    if (t.startsWith("train") || t.startsWith("sft") || t.startsWith("lora") || t.startsWith("qlora") || t.startsWith("finetune")) {
      return "training";
    }
  }
  for (const t of tokens) {
    if (t.startsWith("scor") || t.startsWith("eval") || t.startsWith("metric") || t.startsWith("comet") || t.startsWith("chrf") ||
        t === "judge" || t === "judging" || t === "compare" || t === "comparison" || t === "bench") {
      return "scoring";
    }
  }
  for (const t of tokens) {
    if (t === "gen" || t === "synth" || t === "produce" || t === "inference" || t.startsWith("generat")) return "generation";
  }
  return null;
}

function inferActivity(...candidates: unknown[]): ActivityCategory | null {
  for (const c of candidates) {
    const a = normActivity(c);
    if (a !== null) return a;
  }
  return null;
}

function normDtype(value: unknown): string | null {
  const s = strOf(value);
  if (!s) return null;
  let low = s.toLowerCase();
  if (low.startsWith("torch.")) low = low.slice(6);
  const table: Record<string, string> = {
    fp16: "float16", float16: "float16", half: "float16",
    bf16: "bfloat16", bfloat16: "bfloat16",
    fp32: "float32", float32: "float32", float: "float32",
    fp64: "float64", float64: "float64", double: "float64",
  };
  if (table[low]) return table[low];
  if (low === "none" || low === "unknown" || low === "null") return null;
  return low;
}

function normQuant(value: unknown): string | null {
  const s = strOf(value);
  if (!s) return null;
  const low = s.toLowerCase();
  if (low === "none" || low === "null" || low === "no" || low === "off") return null;
  if (low === "nf4" || low === "4bit" || low === "4_bit") return "nf4";
  if (low === "int8" || low === "8bit" || low === "8_bit") return "int8";
  return low;
}

function precisionKey(precision?: unknown, dtype?: unknown, loadQuantization?: unknown): string | null {
  const pstr = strOf(precision);
  let q = normQuant(loadQuantization);
  if (q === null && pstr !== null && normDtype(pstr) === null) q = normQuant(pstr);
  const d = normDtype(dtype) || (pstr !== null ? normDtype(pstr) : null);
  if (q !== null) return (d !== null ? d : "na") + "+" + q;
  return d;
}

function hardwareInfo(hardware?: unknown, deviceUuid?: string | null, gpuName?: string | null, kind?: string | null):
  [string | null, string | null, string | null, string | null] {
  let devUuid = strOf(deviceUuid);
  const gname = strOf(gpuName);
  let kindS = strOf(kind);
  kindS = kindS ? kindS.toLowerCase() : null;
  let key: string | null = null;
  let label: string | null = null;
  if (typeof hardware === "string" && hardware.trim()) {
    label = hardware.trim();
    key = label.toLowerCase() === "cpu" ? "CPU" : label;
  } else if (isRecord(hardware)) {
    devUuid = devUuid || strOf(hardware.device_uuid) || strOf(hardware.uuid);
    label = strOf(hardware.name) || strOf(hardware.gpu_name) || strOf(hardware.model) || strOf(hardware.label);
    key = strOf(hardware.hardware_id) || label || strOf(hardware.device_uuid) || strOf(hardware.uuid);
    const hk = strOf(hardware.kind) || strOf(hardware.device_type);
    if (hk) kindS = hk.toLowerCase();
  }
  key = key || gname || devUuid;
  label = label || gname || key;
  if (kindS === null && key === "CPU") kindS = "cpu";
  if (key === null && kindS === "cpu") {
    key = "CPU";
    label = label || "CPU";
  }
  return [key, label, devUuid, kindS];
}

function unitFieldsFor(unit: string): [string[], string[]] {
  const table: Record<string, [string[], string[]]> = {
    tokens: [["tokens", "actual_tokens", "total_tokens", "processed_tokens"], ["completed_tokens", "tokens_completed"]],
    supervised_tokens: [["supervised_tokens", "actual_supervised_tokens"], ["supervised_tokens_completed", "supervised_tokens"]],
    generated_tokens: [["generated_tokens_total", "total_generated_tokens", "generated_tokens"], ["total_generated_tokens", "completed_generated_tokens"]],
    steps: [["units", "actual_updates", "update_count", "updates_completed"], ["completed_steps", "global_step", "current_step", "step", "updates_completed"]],
    samples: [["samples_processed", "num_samples", "samples"], ["completed_samples", "samples_processed"]],
    items: [["items_processed", "num_items", "items"], ["completed_items", "items_processed"]],
  };
  return table[unit] ?? [["units"], ["completed_units"]];
}

interface NormSample {
  origin: string;
  sample_id: string | null;
  activity: ActivityCategory | null;
  hardware_key: string | null;
  hardware_label: string | null;
  device_uuid: string | null;
  hardware_kind: string | null;
  precision_key: string | null;
  unit: string | null;
  units: number | null;
  active_seconds: number | null;
  rate: number | null;
  completed_units: number | null;
  peak_memory_bytes: number | null;
  peak_memory_source: string | null;
  gpu_utilization_percent: number | null;
  input_length: number | null;
  input_length_key: string | null;
  batch_size: number | null;
  observed_at: number | null;
  lease_generation: number | null;
  attempt: number | null;
  attempt_id: string | null;
  run_id: string | null;
  job_id: string | null;
  index: number;
}

interface NormSampleOpts {
  origin: string;
  allow_inherit: boolean;
  hw_inherit: [string | null, string | null, string | null, string | null];
  prec_inherit: string | null;
  unit_inherit: string | null;
  act_inherit: ActivityCategory | null;
  gen_inherit: number | null;
  attempt_inherit: number | null;
  job_id_inherit: string | null;
  run_id_inherit: string | null;
  index: number;
}

function normSample(raw: Dict, o: NormSampleOpts): NormSample {
  const dicts = etaDicts(raw);
  const [rawAct] = pick(dicts, ["activity", "category", "workload"]);
  let activity = normActivity(rawAct);
  if (activity === null) {
    const [cap] = pick(dicts, ["capability", "stage_kind", "stage_id", "task_id", "job_kind", "kind"]);
    activity = inferActivity(cap);
  }
  if (activity === null && o.allow_inherit) activity = o.act_inherit;

  const devU = strOf(raw.device_uuid);
  let [sHw, sLabel, sDev, sKind] = hardwareInfo(
    isRecord(raw.hardware) || typeof raw.hardware === "string" ? raw.hardware : undefined,
    devU,
    strOf(raw.gpu_name) || strOf(raw.device_model),
    typeof raw.hardware_kind === "string" ? raw.hardware_kind : null);
  const explicitHwKey = strOf(raw.hardware_key);
  if (explicitHwKey) {
    sHw = explicitHwKey;
    sLabel = sLabel || sHw;
  }
  const inheritOk = o.allow_inherit || raw.inherit_context === true;
  if (sHw === null && inheritOk) {
    [sHw, sLabel, sDev, sKind] = o.hw_inherit;
    if (devU !== null && sDev === null) sDev = devU;
  }

  const [precV] = pick(dicts, ["precision"]);
  const [dtV] = pick(dicts, ["dtype"]);
  const [lqV] = pick(dicts, ["load_quantization"]);
  let sPrec = precisionKey(precV, dtV, lqV);
  if (sPrec === null && inheritOk) sPrec = o.prec_inherit;

  const [unitRaw] = pick(dicts, ["unit", "work_unit"]);
  let unit = strOf(unitRaw);
  const [genericUnits] = pick(dicts, ["units"]);
  const genUnitsNum = fnum(genericUnits);
  let units: number | null = null;
  if (genUnitsNum !== null) {
    units = genUnitsNum;
    unit = unit || o.unit_inherit || "tokens";
  } else {
    if (unit === null && o.unit_inherit !== null) unit = o.unit_inherit;
    if (unit !== null) {
      const [ukeys] = unitFieldsFor(unit);
      const [uval] = pick(dicts, ukeys);
      units = fnum(uval);
      if (units === null && unit === "steps") {
        const [ualt] = pick(dicts, ["step", "maximum", "planned_updates"]);
        units = fnum(ualt);
      }
    } else {
      for (const cand of ["tokens", "supervised_tokens", "generated_tokens", "steps", "samples"]) {
        const [ukeys] = unitFieldsFor(cand);
        const [uval] = pick(dicts, ukeys);
        const un = fnum(uval);
        if (un !== null) {
          units = un;
          unit = cand;
          break;
        }
      }
    }
    if (unit === null && units !== null) unit = "tokens";
  }
  const [tps] = pick(dicts, ["tokens_per_second", "units_per_second", "samples_per_second", "throughput"]);
  const tpsN = posnum(tps);
  if (unit === null && tpsN !== null) unit = "tokens";
  if (unit === null && o.unit_inherit !== null) unit = o.unit_inherit;

  const [asecV] = pick(dicts, ["active_seconds", "compute_seconds", "window_seconds", "duration_seconds", "wall_seconds", "elapsed_seconds"]);
  const activeSeconds = posnum(asecV);
  let rate: number | null = null;
  if (units !== null && activeSeconds !== null && units > 0) {
    rate = units / activeSeconds;
  } else if (tpsN !== null) {
    rate = tpsN;
  }

  const unitKeysProgress = unit !== null ? unitFieldsFor(unit)[1] : [];
  const [compV] = pick(dicts, ["completed_units", ...unitKeysProgress]);
  const completedUnits = fnum(compV);

  const [pkV, pkKey] = pick(dicts, [
    "peak_memory_bytes", "peak_allocated_bytes", "gpu_peak_memory_bytes",
    "peak_gpu_memory_bytes", "memory_peak_bytes", "vram_peak_bytes", "peak_vram_bytes"]);
  const peakMem = posnum(pkV);

  const [utilV] = pick(dicts, ["gpu_utilization_percent", "utilization_percent", "gpu_utilization"]);
  let util = fnum(utilV);
  if (util !== null && (util < 0 || util > 100)) util = null;

  const [LV, LKey] = pick(dicts, ["input_length", "seq_len", "mean_input_length", "mean_length", "sequence_length", "max_length"]);
  const [BV] = pick(dicts, ["micro_batch_size", "batch_size", "per_device_batch_size"]);
  const L = posnum(LV);
  const B = posnum(BV);

  const [obsV] = pick(dicts, ["observed_at", "sampled_at", "at", "timestamp", "finished_at"]);
  const obsAt = fnum(obsV);
  const [genV] = pick(dicts, ["lease_generation", "leaseGeneration", "generation"]);
  let leaseGen = intOf(genV);
  if (leaseGen === null && o.allow_inherit) leaseGen = o.gen_inherit;
  let attempt = intOf(raw.attempt);
  if (attempt === null && o.allow_inherit) attempt = o.attempt_inherit;
  const attId = strOf(raw.attempt_id);
  const runId = strOf(raw.run_id) || o.run_id_inherit;
  const jobId = strOf(raw.job_id) || o.job_id_inherit;
  const sampleId = strOf(raw.sample_id);

  return {
    origin: o.origin, sample_id: sampleId, activity, hardware_key: sHw, hardware_label: sLabel,
    device_uuid: sDev, hardware_kind: sKind, precision_key: sPrec, unit, units,
    active_seconds: activeSeconds, rate, completed_units: completedUnits,
    peak_memory_bytes: peakMem, peak_memory_source: peakMem !== null ? pkKey : null,
    gpu_utilization_percent: util, input_length: L, input_length_key: L !== null ? LKey : null,
    batch_size: B, observed_at: obsAt, lease_generation: leaseGen, attempt, attempt_id: attId,
    run_id: runId, job_id: jobId, index: o.index,
  };
}

function solve3(matrix: number[][], rhs: number[]): number[] {
  const a: number[][] = [0, 1, 2].map(r => [matrix[r][0], matrix[r][1], matrix[r][2], rhs[r]]);
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
    }
    if (piv !== col) {
      const tmp = a[col]; a[col] = a[piv]; a[piv] = tmp;
    }
    let pv = a[col][col];
    if (Math.abs(pv) < 1e-12) {
      pv = pv >= 0 ? 1e-12 : -1e-12;
      a[col][col] = pv;
    }
    const inv = 1.0 / pv;
    for (let c = col; c < 4; c++) a[col][c] = a[col][c] * inv;
    for (let r = 0; r < 3; r++) {
      if (r !== col) {
        const factor = a[r][col];
        if (factor !== 0.0) {
          for (let c = col; c < 4; c++) a[r][c] = a[r][c] - factor * a[col][c];
        }
      }
    }
  }
  return [a[0][3], a[1][3], a[2][3]];
}

// Exact Student t two-sided quantiles for df=1..120 (identical literals to Python).
const T_CRITICAL_TABLES: Record<string, number[]> = {
  "0.8": [
    3.077684, 1.885618, 1.637744, 1.533206, 1.475884, 1.439756, 1.414924, 1.396815,
    1.383029, 1.372184, 1.36343, 1.356217, 1.350171, 1.34503, 1.340606, 1.336757,
    1.333379, 1.330391, 1.327728, 1.325341, 1.323188, 1.321237, 1.31946, 1.317836,
    1.316345, 1.314972, 1.313703, 1.312527, 1.311434, 1.310415, 1.309464, 1.308573,
    1.307737, 1.306952, 1.306212, 1.305514, 1.304854, 1.30423, 1.303639, 1.303077,
    1.302543, 1.302035, 1.301552, 1.30109, 1.300649, 1.300228, 1.299825, 1.299439,
    1.299069, 1.298714, 1.298373, 1.298045, 1.29773, 1.297426, 1.297134, 1.296853,
    1.296581, 1.296319, 1.296066, 1.295821, 1.295585, 1.295356, 1.295134, 1.29492,
    1.294712, 1.294511, 1.294315, 1.294126, 1.293942, 1.293763, 1.293589, 1.293421,
    1.293256, 1.293097, 1.292941, 1.29279, 1.292643, 1.2925, 1.29236, 1.292224,
    1.292091, 1.291961, 1.291835, 1.291711, 1.291591, 1.291473, 1.291358, 1.291246,
    1.291136, 1.291029, 1.290924, 1.290821, 1.290721, 1.290623, 1.290527, 1.290432,
    1.29034, 1.29025, 1.290161, 1.290075, 1.28999, 1.289907, 1.289825, 1.289745,
    1.289666, 1.289589, 1.289514, 1.289439, 1.289367, 1.289295, 1.289225, 1.289156,
    1.289088, 1.289022, 1.288957, 1.288892, 1.288829, 1.288767, 1.288706, 1.288646
  ],
  "0.9": [
    6.313752, 2.919986, 2.353363, 2.131847, 2.015048, 1.94318, 1.894579, 1.859548,
    1.833113, 1.812461, 1.795885, 1.782288, 1.770933, 1.76131, 1.75305, 1.745884,
    1.739607, 1.734064, 1.729133, 1.724718, 1.720743, 1.717144, 1.713872, 1.710882,
    1.708141, 1.705618, 1.703288, 1.701131, 1.699127, 1.697261, 1.695519, 1.693889,
    1.69236, 1.690924, 1.689572, 1.688298, 1.687094, 1.685954, 1.684875, 1.683851,
    1.682878, 1.681952, 1.681071, 1.68023, 1.679427, 1.67866, 1.677927, 1.677224,
    1.676551, 1.675905, 1.675285, 1.674689, 1.674116, 1.673565, 1.673034, 1.672522,
    1.672029, 1.671553, 1.671093, 1.670649, 1.670219, 1.669804, 1.669402, 1.669013,
    1.668636, 1.668271, 1.667916, 1.667572, 1.667239, 1.666914, 1.6666, 1.666294,
    1.665996, 1.665707, 1.665425, 1.665151, 1.664885, 1.664625, 1.664371, 1.664125,
    1.663884, 1.663649, 1.66342, 1.663197, 1.662978, 1.662765, 1.662557, 1.662354,
    1.662155, 1.661961, 1.661771, 1.661585, 1.661404, 1.661226, 1.661052, 1.660881,
    1.660715, 1.660551, 1.660391, 1.660234, 1.660081, 1.65993, 1.659782, 1.659637,
    1.659495, 1.659356, 1.659219, 1.659085, 1.658953, 1.658824, 1.658697, 1.658573,
    1.65845, 1.65833, 1.658212, 1.658096, 1.657982, 1.65787, 1.657759, 1.657651
  ],
  "0.95": [
    12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624, 2.306004,
    2.262157, 2.228139, 2.200985, 2.178813, 2.160369, 2.144787, 2.13145, 2.119905,
    2.109816, 2.100922, 2.093024, 2.085963, 2.079614, 2.073873, 2.068658, 2.063899,
    2.059539, 2.055529, 2.051831, 2.048407, 2.04523, 2.042272, 2.039513, 2.036933,
    2.034515, 2.032245, 2.030108, 2.028094, 2.026192, 2.024394, 2.022691, 2.021075,
    2.019541, 2.018082, 2.016692, 2.015368, 2.014103, 2.012896, 2.011741, 2.010635,
    2.009575, 2.008559, 2.007584, 2.006647, 2.005746, 2.004879, 2.004045, 2.003241,
    2.002465, 2.001717, 2.000995, 2.000298, 1.999624, 1.998972, 1.998341, 1.99773,
    1.997138, 1.996564, 1.996008, 1.995469, 1.994945, 1.994437, 1.993943, 1.993464,
    1.992997, 1.992543, 1.992102, 1.991673, 1.991254, 1.990847, 1.99045, 1.990063,
    1.989686, 1.989319, 1.98896, 1.98861, 1.988268, 1.987934, 1.987608, 1.98729,
    1.986979, 1.986675, 1.986377, 1.986086, 1.985802, 1.985523, 1.985251, 1.984984,
    1.984723, 1.984467, 1.984217, 1.983972, 1.983731, 1.983495, 1.983264, 1.983038,
    1.982815, 1.982597, 1.982383, 1.982173, 1.981967, 1.981765, 1.981567, 1.981372,
    1.98118, 1.980992, 1.980808, 1.980626, 1.980448, 1.980272, 1.9801, 1.97993
  ],
  "0.99": [
    63.656741, 9.924843, 5.840909, 4.604095, 4.032143, 3.707428, 3.499483, 3.355387,
    3.249836, 3.169273, 3.105807, 3.05454, 3.012276, 2.976843, 2.946713, 2.920782,
    2.898231, 2.87844, 2.860935, 2.84534, 2.83136, 2.818756, 2.807336, 2.79694,
    2.787436, 2.778715, 2.770683, 2.763262, 2.756386, 2.749996, 2.744042, 2.738481,
    2.733277, 2.728394, 2.723806, 2.719485, 2.715409, 2.711558, 2.707913, 2.704459,
    2.701181, 2.698066, 2.695102, 2.692278, 2.689585, 2.687013, 2.684556, 2.682204,
    2.679952, 2.677793, 2.675722, 2.673734, 2.671823, 2.669985, 2.668216, 2.666512,
    2.66487, 2.663287, 2.661759, 2.660283, 2.658857, 2.657479, 2.656145, 2.654854,
    2.653604, 2.652394, 2.65122, 2.650081, 2.648977, 2.647905, 2.646863, 2.645852,
    2.644869, 2.643913, 2.642983, 2.642078, 2.641198, 2.64034, 2.639505, 2.638691,
    2.637897, 2.637123, 2.636369, 2.635632, 2.634914, 2.634212, 2.633527, 2.632858,
    2.632204, 2.631565, 2.63094, 2.63033, 2.629732, 2.629148, 2.628576, 2.628016,
    2.627468, 2.626931, 2.626405, 2.625891, 2.625386, 2.624891, 2.624407, 2.623932,
    2.623465, 2.623008, 2.62256, 2.62212, 2.621688, 2.621265, 2.620849, 2.62044,
    2.620039, 2.619645, 2.619258, 2.618878, 2.618504, 2.618137, 2.617776, 2.617421
  ],
};

function tCritical(confidenceLevel: number, df: number): number {
  const tbl = T_CRITICAL_TABLES[String(confidenceLevel)] ?? T_CRITICAL_TABLES["0.9"];
  let idx = Math.trunc(df) - 1;
  if (idx < 0) idx = 0;
  else if (idx >= tbl.length) idx = tbl.length - 1;
  return tbl[idx];
}

interface IntervalItem {
  start: number;
  end: number;
  state?: string | null;
  activity?: string | null;
  reason_code?: string | null;
  lease_generation?: number | null;
  _idx?: number;
  [k: string]: unknown;
}

function intervalBucket(item: IntervalItem): [string, string, string | null] {
  const state = typeof item.state === "string" ? item.state.toUpperCase() : "";
  const act = item.activity ?? null;
  const actCat = typeof act === "string" && ETA_ACTIVITY_CATS.includes(act) ? act : null;
  if (["SUCCEEDED", "COMPLETE", "FAILED", "CANCELLED", "SKIPPED"].includes(state)) {
    return ["terminal", "terminal", null];
  }
  if (state === "RUNNING" || (!state && actCat !== null)) {
    if (actCat !== null) return ["cat", actCat, null];
    return ["unclassified", "unclassified", "RUNNING_ACTIVITY_UNKNOWN"];
  }
  if (state === "QUEUED") return ["wait", "queue", item.reason_code || "QUEUE_ORDER"];
  if (state === "PAUSED") return ["wait", "pause", "PAUSED"];
  if (state === "WAITING_EXTERNAL") return ["wait", "external", "WAITING_EXTERNAL"];
  if (state === "BLOCKED" || state === "INTERRUPTED") return ["wait", "blocked", item.reason_code || state];
  if (actCat !== null) return ["cat", actCat, null];
  return ["unclassified", "unclassified", item.reason_code || state || "UNKNOWN_STATE"];
}

const STATE_PRECEDENCE: Record<string, number> = {
  RUNNING: 6, WAITING_EXTERNAL: 5, PAUSED: 4, BLOCKED: 3,
  INTERRUPTED: 2, QUEUED: 1,
};

function precTuple(item: IntervalItem): [number, number, number] {
  const st = typeof item.state === "string" ? item.state.toUpperCase() : "";
  const start = item.start || 0;
  const idx = item._idx || 0;
  if (st in STATE_PRECEDENCE) return [STATE_PRECEDENCE[st], -start, -idx];
  if (typeof item.activity === "string" && ETA_ACTIVITY_CATS.includes(item.activity)) return [6, -start, -idx];
  return [0, -start, -idx];
}

function betterWinner(a: IntervalItem, b: IntervalItem): boolean {
  // Returns true if a is strictly better than b under Python max(key=prec_tuple).
  const pa = precTuple(a);
  const pb = precTuple(b);
  if (pa[0] !== pb[0]) return pa[0] > pb[0];
  if (pa[1] !== pb[1]) return pa[1] > pb[1];
  return pa[2] > pb[2];
}

function computeAccounts(intervals: IntervalItem[], samples: NormSample[], windowStart: number | null, windowEnd: number | null, unitHint: string | null, job?: Dict, attempts?: unknown): TimeAccounts {
  const normIvs: IntervalItem[] = [];
  intervals.forEach((iv, idx) => {
    if (!isRecord(iv)) return;
    const s0 = fnum(iv.start);
    const s1 = fnum(iv.end);
    if (s0 === null || s1 === null || s1 <= s0) return;
    const c0 = windowStart !== null ? Math.max(s0, windowStart) : s0;
    const c1 = windowEnd !== null ? Math.min(s1, windowEnd) : s1;
    if (c1 <= c0) return;
    const item: IntervalItem = {...iv, start: c0, end: c1, _idx: idx} as IntervalItem;
    normIvs.push(item);
  });

  const elapsed: Record<string, number> = {training: 0, generation: 0, scoring: 0};
  const waitSub: Record<string, number> = {queue: 0, pause: 0, external: 0, blocked: 0, other: 0};
  const byReason: Record<string, number> = {};
  let unclassified = 0;
  let wall = 0;
  const genSet = new Set<number>();
  const attemptSet = new Set<number>();
  for (const iv of normIvs) {
    const g0 = intOf(iv.lease_generation);
    if (g0 !== null && g0 >= 1) genSet.add(g0);
    const a0 = intOf(iv.attempt);
    if (a0 !== null && a0 >= 1) attemptSet.add(a0);
  }

  const boundSet = new Set<number>();
  for (const iv of normIvs) { boundSet.add(iv.start); boundSet.add(iv.end); }
  const bounds = Array.from(boundSet).sort((a, b) => a - b);
  for (let bi = 0; bi < bounds.length - 1; bi++) {
    const b0 = bounds[bi], b1 = bounds[bi + 1];
    if (b1 <= b0) continue;
    const mid = (b0 + b1) / 2.0;
    let winner: IntervalItem | null = null;
    for (const iv of normIvs) {
      if (iv.start <= mid && mid < iv.end) {
        if (winner === null || betterWinner(iv, winner)) winner = iv;
      }
    }
    if (!winner) continue;
    const dt = b1 - b0;
    wall += dt;
    const [kind, slot, reason] = intervalBucket(winner);
    if (kind === "cat") {
      elapsed[slot] += dt;
    } else if (kind === "wait") {
      waitSub[slot] = (waitSub[slot] ?? 0) + dt;
      const rcode = reason || "UNKNOWN";
      byReason[rcode] = (byReason[rcode] ?? 0) + dt;
    } else {
      // "unclassified" and bookkeeping "terminal" tails both stay in the
      // conserved residual bucket so active + wait + unclassified == wall.
      unclassified += dt;
    }
  }

  const catAccounts: Record<string, CategoryAccount> = {};
  for (const cat of ETA_CATEGORIES) {
    const csamples = samples.filter(s => s.activity === cat);
    const unitCounts: Record<string, number> = {};
    let peak: number | null = null;
    let peakSrc: string | null = null;
    let pairUnits = 0, pairSecs = 0;
    let hasPair = false, anyUnits = false, unitsSum = 0;
    for (const s of csamples) {
      if (s.unit) unitCounts[s.unit] = (unitCounts[s.unit] ?? 0) + 1;
      if (s.peak_memory_bytes !== null && (peak === null || s.peak_memory_bytes > peak)) {
        peak = s.peak_memory_bytes;
        peakSrc = s.peak_memory_source;
      }
      if (s.units !== null) { anyUnits = true; unitsSum += s.units; }
      if (s.units !== null && s.active_seconds !== null && s.units > 0 && s.active_seconds > 0) {
        pairUnits += s.units; pairSecs += s.active_seconds; hasPair = true;
      }
    }
    const sortedU = Object.entries(unitCounts).sort((a, b) => a[1] !== b[1] ? b[1] - a[1] : (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
    const catUnit = (sortedU.length ? sortedU[0][0] : null) ?? (unitHint !== null && cat === unitHint ? unitHint : null);
    catAccounts[cat] = {
      elapsed_seconds: elapsed[cat],
      units: anyUnits ? unitsSum : null,
      unit: catUnit,
      throughput: hasPair && pairSecs > 0 ? pairUnits / pairSecs : null,
      peak_memory_bytes: peak,
      peak_memory_source: peakSrc,
      sample_count: csamples.length,
    };
  }

  const waitTotal = waitSub.queue + waitSub.pause + waitSub.external + waitSub.blocked + waitSub.other;
  const activeTotal = elapsed.training + elapsed.generation + elapsed.scoring;
  const jObj: Dict = job ?? {};
  if (Array.isArray(attempts)) {
    for (const a of attempts) {
      if (isRecord(a)) {
        const av = intOf(a.attempt);
        if (av !== null && av >= 1) attemptSet.add(av);
      }
    }
  }
  const ja = intOf(jObj.attempt);
  let attemptCount = Math.max(genSet.size, attemptSet.size, ja !== null && ja > 0 ? ja : 0);
  if (attemptCount === 0 && activeTotal > 0) attemptCount = 1;
  const restartCount = Math.max(0, attemptCount - 1);
  return {
    training: catAccounts.training,
    generation: catAccounts.generation,
    scoring: catAccounts.scoring,
    wait: {
      elapsed_seconds: waitTotal,
      queue_seconds: waitSub.queue, pause_seconds: waitSub.pause, external_seconds: waitSub.external,
      blocked_seconds: waitSub.blocked, other_seconds: waitSub.other, by_reason: byReason,
    },
    unclassified_seconds: unclassified,
    wall_seconds: wall,
    active_seconds: activeTotal,
    attempt_count: attemptCount,
    restart_count: restartCount,
  };
}

function intervalsFromLeaseEvents(events: unknown[], job: Dict, defaultActivity: ActivityCategory | null, nowF: number): IntervalItem[] {
  const created = fnum(job.created_at);
  const stateRaw = strOf(job.state) || "UNKNOWN";
  const stateNow = stateRaw.toUpperCase() === "COMPLETE" ? "SUCCEEDED" : stateRaw.toUpperCase();
  const finished = fnum(job.finished_at);
  const endBound = ETA_TERMINAL_STATES.has(stateNow) && finished !== null ? finished : nowF;

  const normEvs: Array<[number, number, number, string, Dict, unknown]> = [];
  events.forEach((ev, idx) => {
    if (!isRecord(ev)) return;
    const t = fnum(ev.server_time) ?? fnum(ev.at);
    if (t === null) return;
    const det = isRecord(ev.detail) ? ev.detail : {};
    normEvs.push([t, intOf(ev.sequence) ?? 0, idx, strOf(ev.kind) || "", det, ev.generation]);
  });
  normEvs.sort((a, b) => a[0] !== b[0] ? a[0] - b[0] : (a[1] !== b[1] ? a[1] - b[1] : a[2] - b[2]));

  const firstT = normEvs.length ? normEvs[0][0] : endBound;
  let startBound = created !== null ? created : Math.min(firstT, endBound);
  if (startBound > endBound) startBound = endBound;

  let curState = "QUEUED";
  let curReason: string | null = null;
  const curAct = defaultActivity;
  let curGen: number | null = null;
  let curStart = startBound;
  let lastT = startBound;
  const intervals: IntervalItem[] = [];

  for (const [t, , , kind, det, genCol] of normEvs) {
    let tEff = Math.min(Math.max(t, lastT), endBound);
    if (tEff < startBound) tEff = startBound;
    lastT = tEff;
    let nextState: string | null = null;
    let nextReason: string | null = curReason;
    if (kind === "QUEUE_ENQUEUED" || kind === "RESUME_QUEUED" || kind === "RETRY_QUEUED") {
      nextState = "QUEUED"; nextReason = null;
    } else if (kind === "LEASE_GRANTED") {
      nextState = "RUNNING"; nextReason = null;
      const g = intOf(genCol) ?? intOf(det.generation);
      if (g !== null) curGen = g;
    } else if (kind === "LEASE_RELEASED") {
      let nxt = strOf(det.next_state) || "QUEUED";
      if (nxt === "COMPLETE") nxt = "SUCCEEDED";
      nextState = nxt.toUpperCase();
      nextReason = ["QUEUED", "SUCCEEDED", "FAILED", "CANCELLED"].includes(nextState) ? null : (strOf(det.release_reason) || nextState);
    } else if (kind === "WAIT_REASON") {
      if (curState === "QUEUED" || curState === "BLOCKED") {
        nextState = curState; nextReason = strOf(det.reason_code) || curReason;
      }
    } else if (kind === "JOB_BLOCKED") {
      nextState = "BLOCKED"; nextReason = strOf(det.reason_code) || "BLOCKED";
    } else if (kind === "JOB_INTERRUPTED") {
      nextState = "INTERRUPTED"; nextReason = "INTERRUPTED";
    } else if (kind === "LEASE_RECLAIMED") {
      nextState = strOf(det.job_target_state) === "QUEUED" ? "QUEUED" : "INTERRUPTED";
      nextReason = nextState === "QUEUED" ? null : "INTERRUPTED";
    } else if (kind === "CANCELLED") {
      nextState = "CANCELLED"; nextReason = null;
    } else {
      continue;
    }

    if (nextState !== null && (nextState !== curState || nextReason !== curReason)) {
      if (tEff > curStart) {
        intervals.push({start: curStart, end: tEff, state: curState, activity: curAct, reason_code: curReason, lease_generation: curGen});
      }
      curStart = tEff;
      curState = nextState;
      curReason = nextReason;
    }
  }

  const effState = stateNow !== "UNKNOWN" ? stateNow : curState;
  let effReason = curReason;
  const waitSince = fnum(job.wait_since);
  if (effState === "QUEUED") {
    effReason = strOf(job.effective_wait_reason) || strOf(job.wait_reason) || curReason;
    if (waitSince !== null && curStart < waitSince && waitSince < endBound) {
      intervals.push({
        start: curStart, end: waitSince, state: "QUEUED", activity: curAct,
        reason_code: curReason || "QUEUE_ORDER", lease_generation: curGen,
      });
      curStart = waitSince;
      effReason = strOf(job.effective_wait_reason) || strOf(job.wait_reason) || "QUEUE_ORDER";
    }
  } else if (["PAUSED", "WAITING_EXTERNAL", "INTERRUPTED", "BLOCKED"].includes(effState)) {
    effReason = curReason || effReason || effState;
  }

  if (endBound > curStart && !(ETA_TERMINAL_STATES.has(effState) && finished === null)) {
    intervals.push({
      start: curStart, end: endBound, state: effState, activity: curAct,
      reason_code: effReason, lease_generation: curGen,
    });
  }
  return intervals;
}

function etaUnknownCore(sampleCount: number, breakdown: SampleCountBreakdown, minSamples: number, level: number,
                       reasons: string[], warnings: string[], rejected: RejectedSamples,
                       contextInfo: {unit: string; duplicates_removed: number; basis: string; calibration_base?: CalibrationInfo}): EtaCore {
  return {
    status: "UNKNOWN",
    basis: contextInfo.basis || "LIVE_REMAINING",
    low_seconds: null, high_seconds: null, point_seconds: null,
    sample_count: sampleCount, sample_count_breakdown: breakdown,
    min_samples_required: minSamples, confidence_level: level,
    confidence_method: "log_ridge_prediction_interval",
    interval_basis: "MODEL_RESIDUAL_NOT_GUARANTEE",
    interval_log_half_width: null, throughput_range: null,
    calibration: contextInfo.calibration_base ?? ({} as CalibrationInfo),
    reason_codes: uniqStr(reasons), warnings: uniqStr(warnings), rejected_samples: rejected,
  };
}

interface FitArgs {
  remaining_units: number | null;
  L_t: number | null;
  B_t: number | null;
  matched: NormSample[];
  breakdown: SampleCountBreakdown;
  rejected: RejectedSamples;
  min_samples: number;
  level: number;
  options: Dict;
  hard_reasons: string[];
  base_warnings: string[];
  context_info: {unit: string; duplicates_removed: number; basis: string};
  hw_key: string | null;
  prec_key: string | null;
}

function fitComputeEta(a: FitArgs): EtaCore {
  const n = a.matched.length;
  const Ls = a.matched.map(s => s.input_length as number);
  const Bs = a.matched.map(s => s.batch_size as number);
  const calBase: CalibrationInfo = {
    hardware_key: a.hw_key, precision_key: a.prec_key, input_length: a.L_t, batch_size: a.B_t,
    unit: a.context_info.unit,
    observed_length_min: n ? Math.min(...Ls) : null, observed_length_max: n ? Math.max(...Ls) : null,
    observed_batch_min: n ? Math.min(...Bs) : null, observed_batch_max: n ? Math.max(...Bs) : null,
    slope_length: null, slope_batch: null, residual_std_log: null,
    ridge_lambda: 0.05,
    duplicates_removed: a.context_info.duplicates_removed,
  };
  const warnings = [...a.base_warnings];
  const reasons = [...a.hard_reasons];

  if (a.remaining_units === null && reasons.length === 0) reasons.push("REMAINING_WORK_UNKNOWN");
  if (n < a.min_samples) reasons.push("INSUFFICIENT_SAMPLES");
  const baseCtx = {...a.context_info, calibration_base: calBase};
  if (reasons.length) return etaUnknownCore(n, a.breakdown, a.min_samples, a.level, reasons, warnings, a.rejected, baseCtx);

  if ((a.remaining_units as number) <= 0) {
    calBase.residual_std_log = 0.0;
    const out = etaUnknownCore(n, a.breakdown, a.min_samples, a.level, [], warnings, a.rejected, baseCtx);
    out.status = "KNOWN";
    out.low_seconds = 0.0; out.high_seconds = 0.0; out.point_seconds = 0.0;
    out.interval_log_half_width = 0.0;
    return out;
  }

  const remaining = a.remaining_units as number;
  const Lt = a.L_t as number;
  const Bt = a.B_t as number;
  let sumLnL = 0, sumLnB = 0;
  for (const s of a.matched) { sumLnL += Math.log(s.input_length as number); sumLnB += Math.log(s.batch_size as number); }
  const meanLnL = sumLnL / n;
  const meanLnB = sumLnB / n;
  const lam = 0.05;
  const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const bvec = [0, 0, 0];
  const rows: Array<[number[], number]> = [];
  for (const s of a.matched) {
    const u = Math.log(s.input_length as number) - meanLnL;
    const v = Math.log(s.batch_size as number) - meanLnB;
    const y = Math.log(s.rate as number);
    const row = [1.0, u, v];
    rows.push([row, y]);
    for (let r = 0; r < 3; r++) {
      bvec[r] += row[r] * y;
      for (let c = 0; c < 3; c++) A[r][c] += row[r] * row[c];
    }
  }
  A[1][1] += lam;
  A[2][2] += lam;
  const beta = solve3(A, bvec);
  let sse = 0;
  for (const [row, y] of rows) {
    const fit = beta[0] + beta[1] * row[1] + beta[2] * row[2];
    const diff = y - fit;
    sse += diff * diff;
  }
  const dfInt = Math.max(1, n - 3);
  const df = dfInt;
  const sRes = Math.sqrt(sse / df);
  const uT = Math.log(Lt) - meanLnL;
  const vT = Math.log(Bt) - meanLnB;
  const xt = [1.0, uT, vT];
  const yHat = beta[0] + beta[1] * uT + beta[2] * vT;
  const zvec = solve3(A, xt);
  let h = 1.0 + (xt[0] * zvec[0] + xt[1] * zvec[1] + xt[2] * zvec[2]);
  if (h < 1.0) h = 1.0;
  const tMult = tCritical(a.level, dfInt);
  const minRelRaw = fnum(a.options.min_rel_uncertainty);
  const minRel = minRelRaw !== null && minRelRaw >= 0 ? minRelRaw : 0.05;
  let halfLog = tMult * sRes * Math.sqrt(h);
  if (halfLog < minRel) halfLog = minRel;

  const LMin = calBase.observed_length_min as number, LMax = calBase.observed_length_max as number;
  const BMin = calBase.observed_batch_min as number, BMax = calBase.observed_batch_max as number;
  const extL = Lt < LMin ? (LMin - Lt) / LMin : (Lt > LMax ? (Lt - LMax) / LMax : 0.0);
  const extB = Bt < BMin ? (BMin - Bt) / BMin : (Bt > BMax ? (Bt - BMax) / BMax : 0.0);
  if (extL > 0) warnings.push("EXTRAPOLATED_INPUT_LENGTH");
  if (extB > 0) warnings.push("EXTRAPOLATED_BATCH_SIZE");
  if (n < 2 * a.min_samples) warnings.push("SMALL_SAMPLE_SIZE");
  halfLog = Math.min(halfLog * (1.0 + 2.0 * Math.max(extL, extB)), 2.5);

  const yHatC = Math.min(Math.max(yHat, -50.0), 50.0);
  const rateMid = Math.exp(yHatC);
  const rateLow = Math.exp(yHatC - halfLog);
  const rateHigh = Math.exp(yHatC + halfLog);
  if (!(Number.isFinite(rateMid) && Number.isFinite(rateLow) && Number.isFinite(rateHigh) && rateLow > 0 && rateHigh >= rateLow)) {
    reasons.push("NUMERIC_UNSTABLE");
    return etaUnknownCore(n, a.breakdown, a.min_samples, a.level, reasons, warnings, a.rejected, baseCtx);
  }

  const tLow = remaining / rateHigh;
  let tPoint = remaining / rateMid;
  const tHigh = remaining / rateLow;
  if (tPoint < tLow) tPoint = tLow;
  if (tPoint > tHigh) tPoint = tHigh;
  calBase.slope_length = beta[1];
  calBase.slope_batch = beta[2];
  calBase.residual_std_log = sRes;

  const out = etaUnknownCore(n, a.breakdown, a.min_samples, a.level, [], warnings, a.rejected, baseCtx);
  out.status = "KNOWN";
  out.low_seconds = tLow; out.high_seconds = tHigh; out.point_seconds = tPoint;
  out.interval_log_half_width = halfLog;
  out.throughput_range = {low: rateLow, high: rateHigh, median: rateMid, unit: (a.context_info.unit || "tokens") + "/s"};
  return out;
}

function sampleOrderCmp(a: NormSample, b: NormSample): number {
  const ta = a.observed_at !== null ? a.observed_at : Number.NEGATIVE_INFINITY;
  const tb = b.observed_at !== null ? b.observed_at : Number.NEGATIVE_INFINITY;
  return ta !== tb ? ta - tb : a.index - b.index;
}

function dedupeKeyFor(s: NormSample): string | null {
  if (s.sample_id !== null) return JSON.stringify(["id", s.sample_id]);
  if (s.attempt_id !== null && s.observed_at !== null && s.units !== null) {
    return JSON.stringify(["att", s.attempt_id, s.lease_generation, s.observed_at, s.units, s.active_seconds]);
  }
  if (s.origin === "history" && s.run_id !== null && s.observed_at !== null && s.active_seconds !== null) {
    return JSON.stringify(["runwin", s.run_id, s.job_id, s.observed_at, s.units, s.active_seconds]);
  }
  return null;
}

/**
 * Pure telemetry -> ETA range estimator (client-side mirror of recovery.py).
 * Deterministic given (telemetry, nowSeconds).
 */
export function estimateResourceEta(telemetry: unknown, nowSeconds?: number): ResourceEtaResult {
  if (!isRecord(telemetry)) throw new Error("telemetry 必须是对象");
  let nowF = fnum(nowSeconds);
  if (nowF === null) nowF = fnum(telemetry.now);
  if (nowF === null) nowF = fnum(telemetry.server_time);
  if (nowF === null) nowF = Date.now() / 1000;
  if (!Number.isFinite(nowF)) throw new Error("now 必须是有限数值");

  const context = isRecord(telemetry.context) ? telemetry.context : {};
  const options = isRecord(telemetry.options) ? telemetry.options : {};
  const job = isRecord(telemetry.job) ? telemetry.job : {};
  const device = isRecord(telemetry.device) ? telemetry.device : {};
  const jobMeta = isRecord(job.metadata) ? job.metadata : {};

  const params: Dict = {};
  for (const src of [jobMeta.parameters, telemetry.parameters, context.parameters, jobMeta]) {
    if (isRecord(src)) {
      for (const [k, v] of Object.entries(src)) if (v !== null && v !== undefined) params[k] = v;
    }
  }

  const ttl = posnum(context.ttl_seconds) || posnum(options.ttl_seconds) || posnum(telemetry.ttl_seconds) || DEFAULT_ETA_TTL_SECONDS;
  const minSamples = intOf(context.min_samples) || intOf(options.min_samples) || DEFAULT_ETA_MIN_SAMPLES;
  if (minSamples < 1) throw new Error("min_samples 必须 >= 1");
  const rawLevel = fnum(context.confidence_level) || fnum(options.confidence_level) || 0.9;
  const levels: ConfidenceLevel[] = [0.8, 0.9, 0.95, 0.99];
  let level: ConfidenceLevel = levels[0];
  for (const lv of levels) if (Math.abs(lv - rawLevel) < Math.abs(level - rawLevel)) level = lv;

  const jobId = strOf(job.job_id) || strOf(telemetry.job_id);
  const runId = strOf(job.run_id) || strOf(telemetry.run_id);
  const projectId = strOf(job.project_id) || strOf(telemetry.project_id);
  const taskId = strOf(job.task_id) || strOf(telemetry.task_id) || strOf(jobMeta.task_id);
  const hasExplicitJobState = !!strOf(job.state) || strOf(telemetry.job_state) !== null || strOf(telemetry.state) !== null;
  const jobStateRaw = strOf(job.state) || strOf(telemetry.job_state) || strOf(telemetry.state) || "RUNNING";
  const jobState = jobStateRaw.toUpperCase();
  const jobStateCmp = jobState === "COMPLETE" ? "SUCCEEDED" : jobState;
  let leaseGen = intOf(job.lease_generation);
  if (leaseGen === null) leaseGen = intOf(job.leaseGeneration);
  const jobAttempt = intOf(job.attempt);

  const hwInherit = hardwareInfo(
    context.hardware || telemetry.hardware || undefined,
    strOf(context.device_uuid) || strOf(job.device_uuid) || strOf(telemetry.device_uuid),
    strOf(context.gpu_name) || strOf(jobMeta.gpu_name),
    strOf(context.hardware_kind) || strOf(job.kind));
  const [hwKey, hwLabel, hwDev, hwKind] = hwInherit;

  const pPrec = context.precision;
  const pDtype = context.dtype !== null && context.dtype !== undefined ? context.dtype : params.dtype;
  const pLq = context.load_quantization !== null && context.load_quantization !== undefined ? context.load_quantization : params.load_quantization;
  const precKey = precisionKey(pPrec, pDtype, pLq);

  let act = normActivity(context.activity);
  if (act === null) {
    act = inferActivity(
      jobMeta.activity, telemetry.activity, context.capability, telemetry.capability, context.kind,
      jobMeta.capability, jobMeta.stage_kind, jobMeta.stage_id, taskId, jobMeta.job_kind);
  }

  const unitInherit = strOf(context.unit) || strOf(context.work_unit);
  const sListRaw = Array.isArray(telemetry.samples) ? telemetry.samples : [];
  const hListRaw = Array.isArray(telemetry.history) ? telemetry.history : [];
  const samples: NormSample[] = [];
  sListRaw.forEach((raw, i) => {
    if (isRecord(raw)) {
      samples.push(normSample(raw, {
        origin: "sample", allow_inherit: true, hw_inherit: hwInherit, prec_inherit: precKey,
        unit_inherit: unitInherit, act_inherit: act, gen_inherit: leaseGen, attempt_inherit: jobAttempt,
        job_id_inherit: jobId, run_id_inherit: runId, index: i,
      }));
    }
  });
  const histories: NormSample[] = [];
  hListRaw.forEach((raw, i) => {
    if (isRecord(raw)) {
      histories.push(normSample(raw, {
        origin: "history", allow_inherit: false, hw_inherit: [null, null, null, null], prec_inherit: null,
        unit_inherit: unitInherit, act_inherit: null, gen_inherit: null, attempt_inherit: null,
        job_id_inherit: null, run_id_inherit: null, index: sListRaw.length + i,
      }));
    }
  });

  let unit = unitInherit;
  if (unit === null) {
    const ucounts: Record<string, number> = {};
    for (const s of [...samples, ...histories]) {
      if (s.unit && (act === null || s.activity === act)) ucounts[s.unit] = (ucounts[s.unit] ?? 0) + 1;
    }
    const su = Object.entries(ucounts).sort((a, b) => a[1] !== b[1] ? b[1] - a[1] : (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
    unit = su.length ? su[0][0] : "tokens";
  }

  let LCtx = posnum(context.input_length);
  let LFromMax = false;
  if (LCtx === null) {
    for (const k of ["mean_input_length", "mean_length", "seq_len", "input_length", "max_length"]) {
      const v = posnum(context[k]) || posnum(params[k]);
      if (v !== null) {
        LCtx = v;
        LFromMax = k === "max_length";
        break;
      }
    }
  }
  const BCtx = posnum(context.batch_size) || posnum(context.micro_batch_size) || posnum(params.micro_batch_size) || posnum(params.batch_size);

  const contextWarnings: string[] = [];
  if (LFromMax && LCtx !== null) contextWarnings.push("INPUT_LENGTH_FROM_MAX_LENGTH");

  let totalUnits = fnum(context.total_units);
  if (totalUnits !== null && totalUnits < 0) totalUnits = null;
  if (totalUnits === null) {
    const totalTokens = fnum(context.total_tokens);
    if (totalTokens !== null && totalTokens >= 0) totalUnits = totalTokens;
  }
  const totalSteps = fnum(context.total_steps) || posnum(params.max_steps) || posnum(context.max_steps);
  const tokensPerStep = posnum(context.tokens_per_step) || posnum(params.tokens_per_step);
  if (totalUnits === null && totalSteps !== null) {
    if (unit === "steps") totalUnits = totalSteps;
    else if (tokensPerStep !== null) totalUnits = totalSteps * tokensPerStep;
  }

  const progressSamples = samples.filter(s => {
    if (s.completed_units === null || s.completed_units < 0) return false;
    if (act !== null && s.activity !== null && s.activity !== act) return false;
    if (s.unit !== null && s.unit !== unit) return false;
    if (leaseGen !== null && s.lease_generation !== null && s.lease_generation !== leaseGen) return false;
    return true;
  }).sort(sampleOrderCmp);

  let completedUnits = fnum(context.completed_units);
  let completedExplicit = completedUnits !== null;
  let progressReset = false;
  if (!completedExplicit && progressSamples.length >= 2) {
    let bestPrior = progressSamples[0].completed_units as number;
    for (let i = 1; i < progressSamples.length - 1; i++) {
      const v = progressSamples[i].completed_units as number;
      if (v > bestPrior) bestPrior = v;
    }
    if ((progressSamples[progressSamples.length - 1].completed_units as number) < bestPrior - 1e-9) progressReset = true;
  }
  let progressAt = fnum(context.progress_observed_at) || fnum(context.observed_at);
  if (completedUnits !== null && completedUnits < 0) completedUnits = null;
  if (completedUnits === null && progressSamples.length) {
    const lastPs = progressSamples[progressSamples.length - 1];
    completedUnits = lastPs.completed_units;
    progressAt = lastPs.observed_at;
  }

  const startedAtJob = fnum(job.started_at);
  let hadRunningBefore = false;
  for (const s of samples) {
    if (s.lease_generation !== null && leaseGen !== null && s.lease_generation < leaseGen) hadRunningBefore = true;
  }
  if (completedUnits === null && jobStateCmp === "QUEUED" && startedAtJob === null && !hadRunningBefore &&
      (jobAttempt === null || jobAttempt === 0) && totalUnits !== null) {
    completedUnits = 0.0;
    completedExplicit = true;
  }

  let remainingUnits = fnum(context.remaining_units);
  const retryOnly = "retry_only" in job ? job.retry_only === true : (["PAUSED", "INTERRUPTED"].includes(jobStateCmp) && (job.resume_ref === null || job.resume_ref === undefined));
  const workWarnings: string[] = [];
  if (retryOnly && totalUnits !== null && ["INTERRUPTED", "PAUSED", "FAILED"].includes(jobStateCmp)) {
    remainingUnits = totalUnits;
    workWarnings.push("RESTARTS_FROM_ZERO_RETRY_ONLY");
  } else if (totalUnits !== null && completedUnits !== null) {
    if (completedUnits > totalUnits) workWarnings.push("PROGRESS_CLAMPED_TO_ZERO");
    remainingUnits = Math.max(0.0, totalUnits - completedUnits);
  } else if (remainingUnits !== null && remainingUnits < 0) {
    remainingUnits = null;
  }

  const freshReasons: string[] = [];
  let freshState: FreshnessInfo["state"];
  if (completedUnits === null) {
    freshState = "UNKNOWN";
    freshReasons.push("PROGRESS_UNKNOWN");
  } else if (completedExplicit && progressAt === null) {
    freshState = "CALLER_SUPPLIED";
  } else if (progressAt === null) {
    freshState = "UNKNOWN";
    freshReasons.push("PROGRESS_TIMESTAMP_UNKNOWN");
  } else {
    const ageP = nowF - progressAt;
    if (ageP < -5.0) { freshState = "STALE"; freshReasons.push("TIMESTAMP_CLOCK_SKEW"); }
    else if (ageP > ttl) { freshState = "STALE"; freshReasons.push("STALE_TELEMETRY"); }
    else freshState = "FRESH";
  }
  if (progressReset) { freshState = "STALE"; freshReasons.push("PROGRESS_COUNTER_RESET"); }

  let leaseExp = fnum(job.expires_at);
  if (leaseExp === null && isRecord(job.active_lease)) leaseExp = fnum(job.active_lease.expires_at);
  if (jobStateCmp === "RUNNING") {
    if (leaseExp !== null && leaseExp <= nowF) {
      freshState = "STALE"; freshReasons.push("LEASE_EXPIRED");
    } else if (leaseExp === null) {
      const hb = fnum(job.heartbeat_at);
      if (hb !== null && nowF - hb > ttl) { freshState = "STALE"; freshReasons.push("HEARTBEAT_STALE"); }
    }
    if ("active_lease" in device && device.active_lease === null && device.idle === true) {
      freshState = "STALE"; freshReasons.push("NO_ACTIVE_DEVICE_LEASE");
    }
  }

  const lastObsCands = samples.map(s => s.observed_at).filter((x): x is number => x !== null);
  const lastObs = lastObsCands.length ? Math.max(...lastObsCands) : progressAt;
  const freshness: FreshnessInfo = {
    state: freshState, last_observed_at: lastObs,
    age_seconds: lastObs !== null ? nowF - lastObs : null, ttl_seconds: ttl,
    reason_codes: uniqStr(freshReasons),
  };

  const defaultAct = act;
  const rawIntervals = Array.isArray(telemetry.intervals) ? telemetry.intervals : (Array.isArray(telemetry.timeline) ? telemetry.timeline : null);
  const leaseEvents = Array.isArray(telemetry.lease_events) ? telemetry.lease_events : null;
  const winStart = fnum(job.created_at);
  let winEnd = nowF;
  const finishedAt = fnum(job.finished_at);
  if (ETA_TERMINAL_STATES.has(jobStateCmp) && finishedAt !== null) winEnd = finishedAt;

  let ivs: IntervalItem[] = [];
  if (rawIntervals !== null) {
    for (const iv of rawIntervals) {
      if (isRecord(iv)) {
        const d: Dict = {...iv};
        if (!("state" in d) && "activity" in d) d.state = "RUNNING";
        if (!("reason_code" in d) && "reason" in d) d.reason_code = d.reason;
        ivs.push(d as IntervalItem);
      }
    }
  } else if (leaseEvents !== null) {
    ivs = intervalsFromLeaseEvents(leaseEvents, job, defaultAct, nowF);
  } else {
    const pushIv = (s0: number, s1: number, st: string, actV: ActivityCategory | null, rc: string | null) => {
      if (s1 > s0) ivs.push({start: s0, end: s1, state: st, activity: actV, reason_code: rc, lease_generation: leaseGen});
    };
    if (winStart !== null && winEnd > winStart) {
      const effReason = strOf(job.effective_wait_reason) || strOf(job.wait_reason);
      const waitSince = fnum(job.wait_since);
      const stAt = fnum(job.started_at);
      if (jobStateCmp === "QUEUED") {
        if (waitSince !== null && winStart < waitSince && waitSince < winEnd) {
          pushIv(winStart, waitSince, "QUEUED", null, "QUEUE_ORDER");
          pushIv(waitSince, winEnd, "QUEUED", null, effReason || "QUEUE_ORDER");
        } else {
          pushIv(winStart, winEnd, "QUEUED", null, effReason || "QUEUE_ORDER");
        }
      } else if (jobStateCmp === "RUNNING") {
        if (stAt !== null && winStart < stAt && stAt < winEnd) {
          pushIv(winStart, stAt, "QUEUED", null, "QUEUE_ORDER");
          pushIv(stAt, winEnd, "RUNNING", defaultAct, null);
        } else {
          pushIv(winStart, winEnd, "RUNNING", defaultAct, null);
        }
      } else if (["PAUSED", "WAITING_EXTERNAL", "INTERRUPTED", "BLOCKED"].includes(jobStateCmp)) {
        const runStart = stAt !== null && winStart < stAt && stAt < winEnd ? stAt : winStart;
        if (runStart > winStart) pushIv(winStart, runStart, "QUEUED", null, "QUEUE_ORDER");
        let nonRunStart = runStart;
        if (waitSince !== null && runStart < waitSince && waitSince < winEnd) {
          pushIv(runStart, waitSince, "RUNNING", defaultAct, null);
          nonRunStart = waitSince;
        }
        pushIv(nonRunStart, winEnd, jobStateCmp, null, effReason || jobStateCmp);
      } else {
        // Without a terminal record (finished_at), do not fabricate a
        // terminal-state span running up to now.
        if (!ETA_TERMINAL_STATES.has(jobStateCmp) || finishedAt !== null) pushIv(winStart, winEnd, jobStateCmp, null, effReason);
      }
    }
  }
  for (const iv of ivs) {
    const st = (iv.state || "").toUpperCase();
    if (st === "RUNNING" && (iv.activity === null || iv.activity === undefined) && defaultAct !== null) {
      iv.activity = defaultAct;
    }
  }

  const accounts = computeAccounts(ivs, samples, winStart, winEnd, unit, job, telemetry.attempts);

  const obsScopeSamples = samples.filter(s => leaseGen === null || s.lease_generation === null || s.lease_generation === leaseGen);
  const obsActSamples = act !== null ? obsScopeSamples.filter(s => s.activity === act) : obsScopeSamples;
  const rateSamples = obsActSamples.filter(s => s.rate !== null && s.rate > 0).sort(sampleOrderCmp);

  let observedThroughput: ObservedThroughput | null = null;
  const pairRs = rateSamples.filter(s => s.units !== null && s.active_seconds !== null && s.active_seconds > 0);
  if (pairRs.length) {
    const lastK = pairRs.slice(-5);
    let su = 0, sa = 0;
    for (const s of lastK) { su += s.units as number; sa += s.active_seconds as number; }
    const obsTs = lastK.map(s => s.observed_at).filter((x): x is number => x !== null);
    const obsT = obsTs.length ? Math.max(...obsTs) : null;
    const oFresh: "FRESH" | "STALE" | "UNKNOWN" = obsT === null ? "UNKNOWN" : (nowF - obsT > ttl || nowF - obsT < -5.0 ? "STALE" : "FRESH");
    const rates = lastK.map(s => s.rate as number);
    observedThroughput = {
      value: sa > 0 ? su / sa : null, low: Math.min(...rates), high: Math.max(...rates),
      unit: (lastK[lastK.length - 1].unit || unit || "tokens") + "/s",
      window_seconds: sa, sample_count: lastK.length, observed_at: obsT, freshness: oFresh,
      basis: "OBSERVED_CURRENT_ATTEMPT_WINDOWS",
    };
  } else if (rateSamples.length) {
    const lastK = rateSamples.slice(-5);
    const rates = lastK.map(s => s.rate as number);
    let sumR = 0;
    for (const r of rates) sumR += r;
    const obsTs = lastK.map(s => s.observed_at).filter((x): x is number => x !== null);
    const obsT = obsTs.length ? Math.max(...obsTs) : null;
    const oFresh: "FRESH" | "STALE" | "UNKNOWN" = obsT === null ? "UNKNOWN" : (nowF - obsT > ttl || nowF - obsT < -5.0 ? "STALE" : "FRESH");
    observedThroughput = {
      value: sumR / rates.length, low: Math.min(...rates), high: Math.max(...rates),
      unit: (lastK[lastK.length - 1].unit || unit || "tokens") + "/s",
      window_seconds: null, sample_count: lastK.length, observed_at: obsT, freshness: oFresh,
      basis: "OBSERVED_EXPLICIT_THROUGHPUT_SAMPLES",
    };
  }

  let peakMaxS: NormSample | null = null;
  for (const s of samples) {
    if (s.peak_memory_bytes !== null && (peakMaxS === null || s.peak_memory_bytes > (peakMaxS.peak_memory_bytes as number))) {
      peakMaxS = s;
    }
  }
  const utils = obsActSamples.map(s => s.gpu_utilization_percent).filter((x): x is number => x !== null);
  const gpuInfo = isRecord(telemetry.gpu) ? telemetry.gpu : (isRecord(device.gpu) ? device.gpu : {});
  const observed: ObservedMetrics = {
    throughput: observedThroughput,
    peak_memory_bytes: peakMaxS ? peakMaxS.peak_memory_bytes : null,
    peak_memory_source: peakMaxS ? peakMaxS.peak_memory_source : null,
    peak_memory_observed_at: peakMaxS ? peakMaxS.observed_at : null,
    gpu_utilization_percent: utils.length ? utils[utils.length - 1] : fnum(gpuInfo.utilization_percent),
    gpu_total_memory_bytes: fnum(gpuInfo.total_memory_bytes),
    gpu_free_memory_bytes: fnum(gpuInfo.free_memory_bytes),
  };

  const jobWaitReason = strOf(job.effective_wait_reason) || strOf(job.wait_reason) || strOf(telemetry.wait_reason);
  let idleCode: string | null = null;
  if (["QUEUED", "PAUSED", "WAITING_EXTERNAL", "INTERRUPTED", "BLOCKED"].includes(jobStateCmp)) {
    const fallbackMap: Record<string, string> = {
      QUEUED: "QUEUE_ORDER", PAUSED: "PAUSED", WAITING_EXTERNAL: "WAITING_EXTERNAL",
      INTERRUPTED: "INTERRUPTED", BLOCKED: "BLOCKED",
    };
    idleCode = jobWaitReason || fallbackMap[jobStateCmp];
  } else if (strOf(device.idle_reason)) {
    idleCode = strOf(device.idle_reason);
  } else if (jobStateCmp === "RUNNING") {
    idleCode = job.idle !== true ? "RUNNING_ACTIVE" : "NO_QUEUED_JOBS";
  }

  let waitingSeconds = fnum(job.waiting_seconds);
  const jobWaitSince = fnum(job.wait_since);
  if (waitingSeconds === null && jobStateCmp === "QUEUED" && jobWaitSince !== null) {
    waitingSeconds = Math.max(0.0, nowF - jobWaitSince);
  }
  let qPos: number | null = null;
  const qItems = Array.isArray(device.queue) ? device.queue : null;
  if (jobStateCmp === "QUEUED" && qItems !== null && jobId !== null) {
    const queuedOnly = qItems.filter(q => isRecord(q) && q.state === "QUEUED");
    for (let qi = 0; qi < queuedOnly.length; qi++) {
      if (isRecord(queuedOnly[qi]) && (queuedOnly[qi] as Dict).job_id === jobId) { qPos = qi + 1; break; }
    }
  }

  const isTermIdle = ETA_TERMINAL_STATES.has(jobStateCmp) && finishedAt !== null;
  if (isTermIdle) idleCode = null;
  const idleBlock: IdleInfo = {
    device_idle: typeof device.idle === "boolean" ? device.idle : null,
    idle_reason_code: idleCode,
    idle_reason_label: isTermIdle ? "任务已结束（终态，无任务级空闲/排队原因）" : (idleCode ? idleReasonLabel(idleCode) : "未知（未提供设备/队列状态）"),
    job_wait_reason_code: jobWaitReason,
    job_wait_reason_label: jobWaitReason ? idleReasonLabel(jobWaitReason) : null,
    waiting_seconds: waitingSeconds,
    blocking_job_id: strOf(job.blocking_job_id),
    queue_position_hint: qPos,
  };

  const seenKeys = new Set<string>();
  const candidates: NormSample[] = [];
  let duplicatesRemoved = 0;
  for (const s of [...samples, ...histories]) {
    const key = dedupeKeyFor(s);
    if (key !== null) {
      if (seenKeys.has(key)) { duplicatesRemoved += 1; continue; }
      seenKeys.add(key);
    }
    candidates.push(s);
  }

  const rejected: RejectedSamples = {
    total: 0, hardware_mismatch: 0, precision_mismatch: 0, category_mismatch: 0, unit_mismatch: 0,
    length_or_batch_missing: 0, lease_generation_ahead: 0, invalid_rate: 0,
  };
  let matched: NormSample[] = [];
  for (const s of candidates) {
    if (act === null || s.activity !== act) rejected.category_mismatch += 1;
    else if (hwKey === null || s.hardware_key !== hwKey) rejected.hardware_mismatch += 1;
    else if (precKey === null || s.precision_key !== precKey) rejected.precision_mismatch += 1;
    else if (s.unit !== unit) rejected.unit_mismatch += 1;
    else if (s.input_length === null || s.batch_size === null) rejected.length_or_batch_missing += 1;
    else if (leaseGen !== null && s.lease_generation !== null && s.lease_generation > leaseGen) rejected.lease_generation_ahead += 1;
    else if (s.rate === null || s.rate <= 0 || !Number.isFinite(s.rate)) rejected.invalid_rate += 1;
    else matched.push(s);
  }
  rejected.total = rejected.hardware_mismatch + rejected.precision_mismatch + rejected.category_mismatch +
    rejected.unit_mismatch + rejected.length_or_batch_missing + rejected.lease_generation_ahead + rejected.invalid_rate;
  matched = matched.sort(sampleOrderCmp);

  const breakdown: SampleCountBreakdown = {current_attempt: 0, prior_attempts: 0, other_runs: 0};
  for (const s of matched) {
    if ((s.run_id !== null && runId !== null && s.run_id !== runId) || (s.job_id !== null && jobId !== null && s.job_id !== jobId)) {
      breakdown.other_runs += 1;
    } else if (leaseGen !== null && s.lease_generation !== null && s.lease_generation !== leaseGen) {
      breakdown.prior_attempts += 1;
    } else if (jobAttempt !== null && s.attempt !== null && s.attempt !== jobAttempt) {
      breakdown.prior_attempts += 1;
    } else {
      breakdown.current_attempt += 1;
    }
  }

  const hardReasons: string[] = [];
  if (act === null) hardReasons.push("ACTIVITY_UNKNOWN");
  if (hwKey === null) hardReasons.push("HARDWARE_UNKNOWN");
  if (precKey === null) hardReasons.push("PRECISION_UNKNOWN");
  if (LCtx === null) hardReasons.push("INPUT_LENGTH_UNKNOWN");
  if (BCtx === null) hardReasons.push("BATCH_SIZE_UNKNOWN");
  if (remainingUnits === null) hardReasons.push("TOTAL_OR_PROGRESS_UNKNOWN");

  const ctxInfo = {unit: unit as string, duplicates_removed: duplicatesRemoved, basis: "LIVE_REMAINING"};
  const buildEtaCore = (reasonsExtra: string[], basis: string): EtaCore => fitComputeEta({
    remaining_units: remainingUnits, L_t: LCtx, B_t: BCtx, matched, breakdown, rejected,
    min_samples: minSamples, level, options, hard_reasons: [...hardReasons, ...reasonsExtra],
    base_warnings: [
      ...contextWarnings, ...workWarnings,
      ...(basis === "LIVE_REMAINING" && (freshState === "STALE" || freshState === "UNKNOWN") ? freshReasons : []),
    ],
    context_info: {...ctxInfo, basis}, hw_key: hwKey, prec_key: precKey,
  });

  const tzOut = strOf(job.server_timezone) || strOf(telemetry.server_timezone);
  const nonRunReasonMap: Record<string, string> = {
    QUEUED: "JOB_QUEUED_WAIT_UNKNOWN", PAUSED: "JOB_PAUSED_RESUME_TIME_UNKNOWN",
    WAITING_EXTERNAL: "WAITING_EXTERNAL_DURATION_UNKNOWN", BLOCKED: "JOB_BLOCKED_DURATION_UNKNOWN",
    INTERRUPTED: "JOB_INTERRUPTED_RESUME_UNKNOWN",
  };

  let etaCore: EtaCore;
  if (ETA_TERMINAL_STATES.has(jobStateCmp) && finishedAt !== null) {
    etaCore = fitComputeEta({
      remaining_units: 0.0, L_t: LCtx !== null ? LCtx : 1.0, B_t: BCtx !== null ? BCtx : 1.0,
      matched, breakdown, rejected, min_samples: 1, level, options, hard_reasons: [],
      base_warnings: [...contextWarnings, ...(jobStateCmp !== "SUCCEEDED" && jobStateCmp !== "SKIPPED" ? ["JOB_TERMINAL_UNSUCCESSFUL"] : (jobStateCmp === "SKIPPED" ? ["TASK_POLICY_SKIPPED"] : []))],
      context_info: {...ctxInfo, basis: "TERMINAL"}, hw_key: hwKey, prec_key: precKey,
    });
    etaCore.status = "KNOWN";
    etaCore.low_seconds = 0.0; etaCore.high_seconds = 0.0; etaCore.point_seconds = 0.0;
    etaCore.basis = "TERMINAL"; etaCore.reason_codes = []; etaCore.min_samples_required = minSamples;
    etaCore.interval_log_half_width = 0.0;
    etaCore.expected_finish = {low_at: finishedAt, high_at: finishedAt, timezone: tzOut};
    etaCore.assumptions = ["TERMINAL_NO_REMAINING_WORK"];
    etaCore.unit = "seconds";
    etaCore.conditional_compute_eta = null;
  } else if (ETA_TERMINAL_STATES.has(jobStateCmp)) {
    // State claims terminal but there is no terminal completion record
    // (finished_at): never display a fabricated TERMINAL / 0s KNOWN claim.
    etaCore = fitComputeEta({
      remaining_units: 0.0, L_t: LCtx !== null ? LCtx : 1.0, B_t: BCtx !== null ? BCtx : 1.0,
      matched, breakdown, rejected, min_samples: 0, level, options, hard_reasons: ["TERMINAL_RECORD_MISSING"],
      base_warnings: [...contextWarnings], context_info: {...ctxInfo, basis: "TERMINAL_RECORD_MISSING"},
      hw_key: hwKey, prec_key: precKey,
    });
    etaCore.min_samples_required = minSamples;
    etaCore.expected_finish = {low_at: null, high_at: null, timezone: tzOut};
    etaCore.assumptions = ["TERMINAL_STATE_WITHOUT_FINISHED_AT_RECORD"];
    etaCore.unit = "seconds";
    etaCore.conditional_compute_eta = null;
  } else if (jobStateCmp === "RUNNING") {
    const liveReasons: string[] = [];
    if (freshState !== "FRESH" && freshState !== "CALLER_SUPPLIED") {
      if (freshReasons.length) liveReasons.push(...freshReasons);
      else liveReasons.push("PROGRESS_NOT_FRESH");
    }
    etaCore = buildEtaCore(liveReasons, "LIVE_REMAINING");
    etaCore.expected_finish = {
      low_at: etaCore.low_seconds !== null ? nowF + etaCore.low_seconds : null,
      high_at: etaCore.high_seconds !== null ? nowF + etaCore.high_seconds : null,
      timezone: tzOut,
    };
    etaCore.assumptions = ["CONTINUES_RUNNING_WITHOUT_PAUSE_OR_RESTART", ...(!hasExplicitJobState ? ["JOB_STATE_NOT_GIVEN_ASSUMED_ACTIVE"] : [])];
    etaCore.unit = "seconds";
    etaCore.conditional_compute_eta = null;
  } else {
    const baseCode = nonRunReasonMap[jobStateCmp] ?? "JOB_STATE_UNKNOWN";
    etaCore = buildEtaCore([baseCode], "COMPLETION");
    etaCore.expected_finish = {low_at: null, high_at: null, timezone: tzOut};
    etaCore.assumptions = [];
    etaCore.unit = "seconds";
    const cond = buildEtaCore([], "IF_DISPATCHED_OR_RESUMED_NOW");
    cond.basis = "IF_DISPATCHED_OR_RESUMED_NOW";
    etaCore.conditional_compute_eta = cond;
  }

  return {
    schema_version: 1,
    scope: ETA_SCOPE,
    generated_at: nowF,
    job_state: jobState,
    job: {
      job_id: jobId, project_id: projectId, run_id: runId, task_id: taskId, state: jobState,
      lease_generation: leaseGen, attempt: jobAttempt, created_at: fnum(job.created_at),
      started_at: fnum(job.started_at), finished_at: finishedAt,
    },
    activity: act,
    hardware: {hardware_key: hwKey, label: hwLabel, device_uuid: hwDev, kind: hwKind},
    context: {
      activity: act, precision_key: precKey,
      dtype: normDtype(pDtype) || normDtype(pPrec), load_quantization: normQuant(pLq),
      input_length: LCtx, batch_size: BCtx, unit: unit as string,
      total_units: totalUnits, completed_units: completedUnits, remaining_units: remainingUnits,
    },
    freshness,
    accounts,
    observed,
    idle: idleBlock,
    eta: etaCore,
    runnable: false,
    training_authorized: false,
    gpu_allocated: false,
    queue_mutated: false,
  };
}

// ---------------------------------------------------------------------------
// Strict response parsers (for HTTP server responses from recovery.py functions).
// ---------------------------------------------------------------------------

function reqNum(x: unknown, label: string): number {
  const n = fnum(x);
  if (n === null) throw new Error(`${label} 必须是有限数值`);
  return n;
}

function reqInt(x: unknown, label: string, min = 0): number {
  const n = intOf(x);
  if (n === null || n < min) throw new Error(`${label} 必须是 >= ${min} 的整数`);
  return n;
}

function nullableNum(x: unknown, label: string): number | null {
  if (x === null || x === undefined) return null;
  return reqNum(x, label);
}

function strOrNull(x: unknown): string | null {
  return typeof x === "string" ? x : null;
}

function strArr(x: unknown, label: string): string[] {
  if (!Array.isArray(x) || !x.every(v => typeof v === "string")) throw new Error(`${label} 必须是字符串数组`);
  return [...x] as string[];
}

function assertFalseFlag(v: unknown, label: string): void {
  if (v === true) throw new Error(`${label} 不得声明为 true（只读监控不授予权限）`);
}

function parseEtaCore(x: unknown, label: string, isTop: boolean): EtaCore {
  if (!isRecord(x)) throw new Error(`${label} 必须是对象`);
  if (x.status !== "KNOWN" && x.status !== "UNKNOWN") throw new Error(`${label}.status 必须是 KNOWN/UNKNOWN`);
  const lo = nullableNum(x.low_seconds, `${label}.low_seconds`);
  const hi = nullableNum(x.high_seconds, `${label}.high_seconds`);
  const pt = nullableNum(x.point_seconds, `${label}.point_seconds`);
  if (x.status === "UNKNOWN" && (lo !== null || hi !== null || pt !== null)) {
    throw new Error(`${label} UNKNOWN 区间不得携带数值边界（禁止伪造 ETA）`);
  }
  if (x.status === "KNOWN") {
    if (lo === null || hi === null || pt === null || lo < 0 || hi < lo || pt < lo - 1e-6 || pt > hi + 1e-6) {
      throw new Error(`${label} KNOWN 区间边界非法（需 0<=low<=point<=high）`);
    }
  }
  const sc = reqInt(x.sample_count, `${label}.sample_count`);
  const bObj = isRecord(x.sample_count_breakdown) ? x.sample_count_breakdown : (() => { throw new Error(`${label}.sample_count_breakdown 缺失`); })();
  const breakdown: SampleCountBreakdown = {
    current_attempt: reqInt(bObj.current_attempt, "current_attempt"),
    prior_attempts: reqInt(bObj.prior_attempts, "prior_attempts"),
    other_runs: reqInt(bObj.other_runs, "other_runs"),
  };
  if (breakdown.current_attempt + breakdown.prior_attempts + breakdown.other_runs !== sc) {
    throw new Error(`${label} 样本分账之和必须等于 sample_count`);
  }
  const rObj = isRecord(x.rejected_samples) ? x.rejected_samples : (() => { throw new Error(`${label}.rejected_samples 缺失`); })();
  const rejected: RejectedSamples = {
    total: reqInt(rObj.total, "rejected.total"),
    hardware_mismatch: reqInt(rObj.hardware_mismatch, "rejected.hardware_mismatch"),
    precision_mismatch: reqInt(rObj.precision_mismatch, "rejected.precision_mismatch"),
    category_mismatch: reqInt(rObj.category_mismatch, "rejected.category_mismatch"),
    unit_mismatch: reqInt(rObj.unit_mismatch, "rejected.unit_mismatch"),
    length_or_batch_missing: reqInt(rObj.length_or_batch_missing, "rejected.length_or_batch_missing"),
    lease_generation_ahead: reqInt(rObj.lease_generation_ahead, "rejected.lease_generation_ahead"),
    invalid_rate: reqInt(rObj.invalid_rate, "rejected.invalid_rate"),
  };
  const rSum = rejected.hardware_mismatch + rejected.precision_mismatch + rejected.category_mismatch +
    rejected.unit_mismatch + rejected.length_or_batch_missing + rejected.lease_generation_ahead + rejected.invalid_rate;
  if (rSum !== rejected.total) throw new Error(`${label}.rejected_samples 分项之和必须等于 total`);
  if (!isRecord(x.calibration)) throw new Error(`${label}.calibration 缺失`);
  const c = x.calibration;

  const core: EtaCore = {
    status: x.status, basis: String(x.basis || ""), low_seconds: lo, high_seconds: hi, point_seconds: pt,
    sample_count: sc, sample_count_breakdown: breakdown,
    min_samples_required: reqInt(x.min_samples_required, `${label}.min_samples_required`, 1),
    confidence_level: reqNum(x.confidence_level, `${label}.confidence_level`),
    confidence_method: String(x.confidence_method || ""), interval_basis: String(x.interval_basis || ""),
    interval_log_half_width: nullableNum(x.interval_log_half_width, `${label}.interval_log_half_width`),
    throughput_range: isRecord(x.throughput_range) ? {
      low: reqNum(x.throughput_range.low, "throughput_range.low"),
      high: reqNum(x.throughput_range.high, "throughput_range.high"),
      median: reqNum(x.throughput_range.median, "throughput_range.median"),
      unit: String(x.throughput_range.unit || ""),
    } : null,
    calibration: {
      hardware_key: strOrNull(c.hardware_key), precision_key: strOrNull(c.precision_key),
      input_length: nullableNum(c.input_length, "calibration.input_length"),
      batch_size: nullableNum(c.batch_size, "calibration.batch_size"),
      unit: strOrNull(c.unit),
      observed_length_min: nullableNum(c.observed_length_min, "calibration.observed_length_min"),
      observed_length_max: nullableNum(c.observed_length_max, "calibration.observed_length_max"),
      observed_batch_min: nullableNum(c.observed_batch_min, "calibration.observed_batch_min"),
      observed_batch_max: nullableNum(c.observed_batch_max, "calibration.observed_batch_max"),
      slope_length: nullableNum(c.slope_length, "calibration.slope_length"),
      slope_batch: nullableNum(c.slope_batch, "calibration.slope_batch"),
      residual_std_log: nullableNum(c.residual_std_log, "calibration.residual_std_log"),
      ridge_lambda: nullableNum(c.ridge_lambda, "calibration.ridge_lambda") ?? 0.05,
      duplicates_removed: reqInt(c.duplicates_removed ?? 0, "calibration.duplicates_removed"),
    },
    reason_codes: strArr(x.reason_codes, `${label}.reason_codes`),
    warnings: strArr(x.warnings, `${label}.warnings`),
    rejected_samples: rejected,
  };
  if (isTop) {
    if (!isRecord(x.expected_finish)) throw new Error("eta.expected_finish 缺失");
    core.expected_finish = {
      low_at: nullableNum(x.expected_finish.low_at, "expected_finish.low_at"),
      high_at: nullableNum(x.expected_finish.high_at, "expected_finish.high_at"),
      timezone: strOrNull(x.expected_finish.timezone),
    };
    core.assumptions = Array.isArray(x.assumptions) ? strArr(x.assumptions, "assumptions") : [];
    core.unit = "seconds";
    core.conditional_compute_eta = x.conditional_compute_eta === null || x.conditional_compute_eta === undefined
      ? null : parseEtaCore(x.conditional_compute_eta, "eta.conditional_compute_eta", false);
  }
  return core;
}

function parseCategoryAccount(x: unknown, label: string): CategoryAccount {
  if (!isRecord(x)) throw new Error(`${label} 分区缺失`);
  return {
    elapsed_seconds: reqNum(x.elapsed_seconds, `${label}.elapsed_seconds`),
    units: nullableNum(x.units, `${label}.units`),
    unit: strOrNull(x.unit),
    throughput: nullableNum(x.throughput, `${label}.throughput`),
    peak_memory_bytes: nullableNum(x.peak_memory_bytes, `${label}.peak_memory_bytes`),
    peak_memory_source: strOrNull(x.peak_memory_source),
    sample_count: reqInt(x.sample_count, `${label}.sample_count`),
  };
}

export function parseResourceEtaResult(x: unknown, opts?: {projectId?: string | null}): ResourceEtaResult {
  if (!isRecord(x)) throw new Error("资源 ETA 结果必须是对象");
  if (x.scope !== ETA_SCOPE || x.schema_version !== 1) throw new Error("资源 ETA scope/schema_version 不匹配");
  assertFalseFlag(x.runnable, "runnable");
  assertFalseFlag(x.training_authorized, "training_authorized");
  assertFalseFlag(x.gpu_allocated, "gpu_allocated");
  assertFalseFlag(x.queue_mutated, "queue_mutated");

  const projectId = isRecord(x.job) ? strOrNull(x.job.project_id) : null;
  if (opts?.projectId && projectId !== null && projectId !== opts.projectId) {
    throw new Error("拒绝跨项目资源 ETA 响应（project_id 与请求不一致）");
  }

  const j = isRecord(x.job) ? x.job : (() => { throw new Error("job 缺失"); })();
  const hw = isRecord(x.hardware) ? x.hardware : (() => { throw new Error("hardware 缺失"); })();
  const cx = isRecord(x.context) ? x.context : (() => { throw new Error("context 缺失"); })();
  const fr = isRecord(x.freshness) ? x.freshness : (() => { throw new Error("freshness 缺失"); })();
  const ac = isRecord(x.accounts) ? x.accounts : (() => { throw new Error("accounts 缺失"); })();
  const w = isRecord(ac.wait) ? ac.wait : (() => { throw new Error("accounts.wait 缺失"); })();
  const byReason: Record<string, number> = {};
  if (isRecord(w.by_reason)) {
    for (const [k, v] of Object.entries(w.by_reason)) byReason[k] = reqNum(v, `by_reason.${k}`);
  }
  const ob = isRecord(x.observed) ? x.observed : (() => { throw new Error("observed 缺失"); })();
  let thr: ObservedThroughput | null = null;
  if (ob.throughput !== null && ob.throughput !== undefined) {
    const t = ob.throughput;
    if (!isRecord(t)) throw new Error("observed.throughput 格式错误");
    const f = String(t.freshness);
    thr = {
      value: nullableNum(t.value, "throughput.value"), low: reqNum(t.low, "throughput.low"),
      high: reqNum(t.high, "throughput.high"), unit: String(t.unit || ""),
      window_seconds: nullableNum(t.window_seconds, "throughput.window_seconds"),
      sample_count: reqInt(t.sample_count, "throughput.sample_count"),
      observed_at: nullableNum(t.observed_at, "throughput.observed_at"),
      freshness: (f === "FRESH" || f === "STALE" || f === "UNKNOWN") ? f : "UNKNOWN",
      basis: String(t.basis || ""),
    };
  }
  const idl = isRecord(x.idle) ? x.idle : (() => { throw new Error("idle 缺失"); })();

  const stateStr = String(fr.state);
  const actStr = cx.activity === null ? null : String(cx.activity);
  return {
    schema_version: 1,
    scope: ETA_SCOPE,
    generated_at: reqNum(x.generated_at, "generated_at"),
    job_state: String(x.job_state || j.state || "UNKNOWN"),
    job: {
      job_id: strOrNull(j.job_id), project_id: projectId, run_id: strOrNull(j.run_id), task_id: strOrNull(j.task_id),
      state: String(j.state || "UNKNOWN"), lease_generation: nullableNum(j.lease_generation, "lease_generation"),
      attempt: nullableNum(j.attempt, "attempt"), created_at: nullableNum(j.created_at, "created_at"),
      started_at: nullableNum(j.started_at, "started_at"), finished_at: nullableNum(j.finished_at, "finished_at"),
    },
    activity: actStr === "training" || actStr === "generation" || actStr === "scoring" ? actStr : null,
    hardware: {
      hardware_key: strOrNull(hw.hardware_key), label: strOrNull(hw.label),
      device_uuid: strOrNull(hw.device_uuid), kind: strOrNull(hw.kind),
    },
    context: {
      activity: actStr === "training" || actStr === "generation" || actStr === "scoring" ? actStr : null,
      precision_key: strOrNull(cx.precision_key), dtype: strOrNull(cx.dtype), load_quantization: strOrNull(cx.load_quantization),
      input_length: nullableNum(cx.input_length, "input_length"), batch_size: nullableNum(cx.batch_size, "batch_size"),
      unit: String(cx.unit || "tokens"), total_units: nullableNum(cx.total_units, "total_units"),
      completed_units: nullableNum(cx.completed_units, "completed_units"), remaining_units: nullableNum(cx.remaining_units, "remaining_units"),
    },
    freshness: {
      state: (stateStr === "FRESH" || stateStr === "STALE" || stateStr === "UNKNOWN" || stateStr === "CALLER_SUPPLIED") ? stateStr : "UNKNOWN",
      last_observed_at: nullableNum(fr.last_observed_at, "last_observed_at"),
      age_seconds: nullableNum(fr.age_seconds, "age_seconds"),
      ttl_seconds: reqNum(fr.ttl_seconds, "ttl_seconds"),
      reason_codes: strArr(fr.reason_codes, "freshness.reason_codes"),
    },
    accounts: {
      training: parseCategoryAccount(ac.training, "training"),
      generation: parseCategoryAccount(ac.generation, "generation"),
      scoring: parseCategoryAccount(ac.scoring, "scoring"),
      wait: {
        elapsed_seconds: reqNum(w.elapsed_seconds, "wait.elapsed_seconds"),
        queue_seconds: reqNum(w.queue_seconds, "wait.queue_seconds"),
        pause_seconds: reqNum(w.pause_seconds, "wait.pause_seconds"),
        external_seconds: reqNum(w.external_seconds, "wait.external_seconds"),
        blocked_seconds: reqNum(w.blocked_seconds, "wait.blocked_seconds"),
        other_seconds: reqNum(w.other_seconds, "wait.other_seconds"),
        by_reason: byReason,
      },
      unclassified_seconds: reqNum(ac.unclassified_seconds, "unclassified_seconds"),
      wall_seconds: reqNum(ac.wall_seconds, "wall_seconds"),
      active_seconds: reqNum(ac.active_seconds, "active_seconds"),
      attempt_count: reqInt(ac.attempt_count, "attempt_count"),
      restart_count: reqInt(ac.restart_count, "restart_count"),
    },
    observed: {
      throughput: thr,
      peak_memory_bytes: nullableNum(ob.peak_memory_bytes, "peak_memory_bytes"),
      peak_memory_source: strOrNull(ob.peak_memory_source),
      peak_memory_observed_at: nullableNum(ob.peak_memory_observed_at, "peak_memory_observed_at"),
      gpu_utilization_percent: nullableNum(ob.gpu_utilization_percent, "gpu_utilization_percent"),
      gpu_total_memory_bytes: nullableNum(ob.gpu_total_memory_bytes, "gpu_total_memory_bytes"),
      gpu_free_memory_bytes: nullableNum(ob.gpu_free_memory_bytes, "gpu_free_memory_bytes"),
    },
    idle: {
      device_idle: typeof idl.device_idle === "boolean" ? idl.device_idle : null,
      idle_reason_code: strOrNull(idl.idle_reason_code),
      idle_reason_label: String(idl.idle_reason_label || ""),
      job_wait_reason_code: strOrNull(idl.job_wait_reason_code),
      job_wait_reason_label: strOrNull(idl.job_wait_reason_label),
      waiting_seconds: nullableNum(idl.waiting_seconds, "waiting_seconds"),
      blocking_job_id: strOrNull(idl.blocking_job_id),
      queue_position_hint: nullableNum(idl.queue_position_hint, "queue_position_hint"),
    },
    eta: parseEtaCore(x.eta, "eta", true),
    runnable: false,
    training_authorized: false,
    gpu_allocated: false,
    queue_mutated: false,
  };
}

export function parseDeviceResourceMonitor(x: unknown, opts?: {projectId?: string | null}): DeviceResourceMonitorResult {
  if (!isRecord(x)) throw new Error("设备资源监控结果必须是对象");
  if (x.scope !== DEVICE_RESOURCE_MONITOR_SCOPE || x.schema_version !== 1) throw new Error("设备监控 scope/schema_version 不匹配");
  assertFalseFlag(x.runnable, "runnable");
  assertFalseFlag(x.training_authorized, "training_authorized");
  assertFalseFlag(x.gpu_allocated, "gpu_allocated");
  assertFalseFlag(x.queue_mutated, "queue_mutated");
  const monProject = strOrNull(x.project_id);
  if (opts?.projectId && monProject !== null && monProject !== opts.projectId) {
    throw new Error("拒绝跨项目设备监控响应（project_id 与请求不一致）");
  }
  const dev = isRecord(x.device) ? x.device : (() => { throw new Error("device 缺失"); })();
  const idl = isRecord(x.idle) ? x.idle : (() => { throw new Error("idle 缺失"); })();
  const qs = isRecord(x.queue_summary) ? x.queue_summary : (() => { throw new Error("queue_summary 缺失"); })();
  if (!Array.isArray(x.jobs)) throw new Error("jobs 必须是数组");
  const jobs = x.jobs.map(j => {
    const r = parseResourceEtaResult(j);
    if (opts?.projectId && r.job.project_id !== null && r.job.project_id !== opts.projectId) {
      // Device queue is global by device_uuid (07B); keep item but parser only rejects
      // when explicitly asked for strict single-project items via caller filter.
    }
    return r;
  });
  return {
    schema_version: 1,
    scope: DEVICE_RESOURCE_MONITOR_SCOPE,
    generated_at: reqNum(x.generated_at, "generated_at"),
    project_id: monProject,
    device: {...dev},
    idle: {
      idle: typeof idl.idle === "boolean" ? idl.idle : null,
      idle_reason_code: strOrNull(idl.idle_reason_code),
      idle_reason_label: String(idl.idle_reason_label || ""),
    },
    queue_summary: {
      total_items: reqInt(qs.total_items, "total_items"),
      queued_count: nullableNum(qs.queued_count, "queued_count"),
      project_queued_count: nullableNum(qs.project_queued_count, "project_queued_count"),
      running_count: reqInt(qs.running_count, "running_count"),
      paused_count: reqInt(qs.paused_count, "paused_count"),
      waiting_external_count: reqInt(qs.waiting_external_count, "waiting_external_count"),
    },
    active_job: x.active_job === null || x.active_job === undefined ? null : parseResourceEtaResult(x.active_job),
    jobs,
    observed_peak_memory_bytes: nullableNum(x.observed_peak_memory_bytes, "observed_peak_memory_bytes"),
    history_sample_count: reqInt(x.history_sample_count, "history_sample_count"),
    runnable: false,
    training_authorized: false,
    gpu_allocated: false,
    queue_mutated: false,
  };
}

// ---------------------------------------------------------------------------
// Adapters for main-session RunWorkbench integration (no api.ts / state.py edits).
// ---------------------------------------------------------------------------

function mapDagStatusToJobState(status: string): string {
  if (status === "PENDING" || status === "READY") return "QUEUED";
  if (status === "COMPLETE") return "SUCCEEDED";
  return status || "UNKNOWN";
}

export interface TaskDetailTelemetryOptions {
  nowSeconds?: number;
  run?: object | null;
  environmentDetail?: object | null;
  deviceStatus?: object | null;
  hardware?: unknown;
  samples?: Record<string, unknown>[];
  history?: Record<string, unknown>[];
  context?: Record<string, unknown>;
  intervals?: Record<string, unknown>[];
  ttlSeconds?: number;
}

/**
 * Builds a telemetry input dict for estimateResourceEta from a 06B DagTaskDetail-shaped
 * read model (and optional run / 07A environment detail / explicit telemetry samples).
 * Only observed fields are forwarded; missing counters stay unknown.
 */
export function buildTelemetryFromTaskDetail(taskDetail: unknown, opts: TaskDetailTelemetryOptions = {}): Dict {
  const td: Dict = isRecord(taskDetail) ? taskDetail : {};
  const task: Dict = isRecord(td.task) ? td.task : {};
  const node: Dict = isRecord(td.node) ? td.node : {};
  const nowF = fnum(opts.nowSeconds) ?? (Date.now() / 1000);
  const status = String(td.status || task.status || "UNKNOWN").toUpperCase();
  const jobState = mapDagStatusToJobState(status);
  const params: Dict = {};
  if (isRecord(node.parameters)) Object.assign(params, node.parameters);
  if (isRecord(td.parameters)) Object.assign(params, td.parameters);
  if (isRecord(task.parameters)) Object.assign(params, task.parameters);

  const attempts = Array.isArray(td.attempts) ? td.attempts.filter(isRecord) : [];
  const lastAtt = attempts.length ? attempts[attempts.length - 1] : {};
  const createdAt = fnum(lastAtt.started_at) ?? fnum(task.updated_at) ?? (opts.intervals && opts.intervals.length ? fnum(opts.intervals[0].start) : null);
  const gen = intOf(task.lease_generation) ?? intOf(lastAtt.lease_generation) ?? intOf(task.leaseGeneration);

  const envDetail = isRecord(opts.environmentDetail) ? opts.environmentDetail : {};
  const envSnap = isRecord(envDetail.latest_snapshot) ? envDetail.latest_snapshot : null;
  const gpuSec = isRecord(envSnap?.gpu) ? envSnap?.gpu : null;
  const gpuDevs = gpuSec && Array.isArray(gpuSec.devices) ? gpuSec.devices.filter(isRecord) : [];
  const devStatusObj = isRecord(opts.deviceStatus) ? opts.deviceStatus : {};
  const devUuid = strOf(devStatusObj.device_uuid) || strOf(params.device_uuid);
  const gpuDev = gpuDevs.find(d => devUuid && d.uuid === devUuid) ?? (gpuDevs.length ? gpuDevs[0] : null);

  // Never default unknown activity to "training": leave null so RUNNING time
  // goes to unclassified_seconds and calibration does not borrow training samples.
  const activity = inferActivity(params.activity, node.capability, node.id, td.task_id);
  const unitVal = params.unit ?? (activity === "scoring" ? "samples" : (activity !== null ? "tokens" : undefined));

  const intervals: IntervalItem[] = opts.intervals ? opts.intervals.map(x => ({...x}) as unknown as IntervalItem) : [];
  if (!opts.intervals) {
    for (const a of attempts) {
      const s0 = fnum(a.started_at);
      if (s0 === null) continue;
      const fin = fnum(a.finished_at);
      const ast = String(a.status || "RUNNING").toUpperCase();
      // Attempt without terminal record (finished_at) and not currently RUNNING:
      // do not fabricate an execution span from started_at up to now.
      if (fin === null && ast !== "RUNNING") continue;
      const s1 = fin !== null ? fin : nowF;
      intervals.push({
        start: s0, end: s1, state: ast === "SUCCEEDED" ? "RUNNING" : ast,
        activity: ast === "SUCCEEDED" || ast === "RUNNING" ? activity : null,
        attempt: intOf(a.attempt) ?? undefined,
        lease_generation: intOf(a.lease_generation) ?? undefined,
      });
    }
    if (jobState === "QUEUED" && lastAtt.started_at === undefined) {
      const us = fnum(task.updated_at);
      if (us !== null && us < nowF) intervals.unshift({start: us, end: nowF, state: "QUEUED", reason_code: strOf(task.wait_reason) || "QUEUE_ORDER"});
    }
  }

  return {
    schema_version: 1,
    now: nowF,
    ttl_seconds: opts.ttlSeconds,
    job: {
      job_id: strOf(task.job_id) || strOf(td.job_id) || strOf(td.task_id),
      project_id: strOf(td.project_id),
      run_id: strOf(td.run_id),
      task_id: strOf(td.task_id),
      state: jobState,
      lease_generation: gen,
      attempt: intOf(td.attempt) ?? intOf(task.attempt),
      created_at: createdAt,
      started_at: fnum(lastAtt.started_at),
      finished_at: fnum(lastAtt.finished_at),
      effective_wait_reason: strOf(task.wait_reason) || (jobState === "QUEUED" ? "QUEUE_ORDER" : null),
      metadata: {...params, ...(activity !== null ? {activity} : {})},
    },
    hardware: opts.hardware ?? (gpuDev ? {name: gpuDev.name, uuid: gpuDev.uuid, device_uuid: gpuDev.uuid} : null),
    gpu: gpuDev,
    device: isRecord(opts.deviceStatus) ? opts.deviceStatus : undefined,
    context: {
      activity,
      input_length: params.input_length ?? params.max_length,
      micro_batch_size: params.micro_batch_size ?? params.batch_size,
      batch_size: params.batch_size ?? params.micro_batch_size,
      dtype: params.dtype,
      load_quantization: params.load_quantization,
      max_steps: params.max_steps,
      total_steps: params.max_steps,
      ...(unitVal !== undefined ? {unit: unitVal} : {}),
      ...(opts.context ?? {}),
    },
    samples: opts.samples ?? [],
    history: opts.history ?? [],
    ...(opts.intervals ? {intervals: opts.intervals} : {}),
  };
}

// ---------------------------------------------------------------------------
// Display formatters (unknown -> "未知", never "0").
// ---------------------------------------------------------------------------

export function formatDurationSeconds(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return "未知";
  if (seconds < 60) return `${seconds < 10 ? seconds.toFixed(2) : seconds.toFixed(1)} 秒`;
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h} 小时 ${m} 分 ${r} 秒`;
  return `${m} 分 ${r} 秒`;
}

export function formatBytesShort(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "未知";
  if (v >= 1024 ** 3) return `${(v / 1024 ** 3).toFixed(2)} GiB`;
  if (v >= 1024 ** 2) return `${(v / 1024 ** 2).toFixed(1)} MiB`;
  return `${Math.round(v)} B`;
}

export function formatThroughputRange(t: ObservedThroughput | null): string {
  if (!t || t.value === null || !Number.isFinite(t.value)) return "未知";
  return `${t.value.toFixed(1)}（窗口 ${t.low.toFixed(1)}–${t.high.toFixed(1)}） ${t.unit}`;
}
