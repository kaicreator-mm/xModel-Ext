/**
 * Static frontend metadata mirroring read-only backend registries.
 *
 * Sources (no network fetch required for palette/form scaffolding):
 * - contracts/recipe.py: CAPABILITIES, INPUT_TYPES, VIEWS
 * - contracts/template_graph.py: TEMPLATE_CAPABILITIES, NODE_KINDS, JOIN_MODES,
 *   CONDITION_OPS, CONDITION_FACT_ROOTS, EXTERNAL_CHANNELS, DEFAULT_EXECUTION
 * - contracts/methods.py: DIMENSIONS, FIELD_SPECS, BACKENDS, SUPPORT_LEVELS
 * - evaluation/protocol.py: METRIC_CATALOG, EVAL_ROLES, _FALLBACK_*
 */
export type PortSpec = {type: string | string[]; role?: string | null; view?: string | null};

export const VIEWS: Record<string, string[]> = {
  FIT: ["FIT_CORPUS_TEXT", "FIT_PROMPTS_ONLY", "FIT_MATCHED_REFERENCE", "FIT_MATCHED_TEACHER", "FIT_SOURCE_MANIFEST"],
  DEV_SELECTION: ["DEV_CORPUS_TEXT", "DEV_SELECTION_EVAL_ONLY"],
  INDEPENDENT_EVAL: ["INDEPENDENT_EVAL_ONLY"],
  RETENTION: ["RETENTION_ONLY", "RETENTION_CORPUS_TEXT"],
};
export const DATASET_ROLES = Object.keys(VIEWS);
export const EVAL_ROLES = ["DEV_SELECTION", "INDEPENDENT_EVAL", "RETENTION"] as const;

export const NODE_KINDS = ["capability", "human", "external", "selection"] as const;
export type NodeKind = typeof NODE_KINDS[number];

export const ALL_SUCCESS = "all_success";
export const SUCCESS_OR_EXPLICIT_POLICY_SKIP = "success_or_explicit_policy_skip";
export const JOIN_MODES = [ALL_SUCCESS, SUCCESS_OR_EXPLICIT_POLICY_SKIP] as const;

export const CONDITION_OPS = ["eq", "ne", "lt", "lte", "gt", "gte", "in", "not_in"] as const;
export const CONDITION_FACT_ROOTS = new Set([
  "capacity", "signal", "metric", "metrics", "quality", "upstream", "input", "slot",
  "param", "budget", "policy", "review", "env", "arm", "gate", "fit", "protocol",
  "resource", "lease", "candidate",
]);

export const EXTERNAL_CHANNELS = [
  "drive_exchange", "gemini_exchange", "external_job", "manual_import",
  "local_folder", "remote_queue", "http_manifest",
];

export const DEFAULT_EXECUTION = {
  approval: "explicit_run",
  autostart: false,
  acquisition_policy: "NEVER",
  on_error: "stop_affected_dependents",
  adoption_policy: "HUMAN_DECISION_ONLY",
} as const;

export type CapabilityMeta = {
  capability_id: string;
  owner: string;
  label: string;
  inputs: Record<string, PortSpec>;
  outputs: Record<string, PortSpec>;
  params: Record<string, string>;
};

const p = (type: string | string[], role?: string | null, view?: string | null): PortSpec =>
  role !== undefined && role !== null
    ? (view !== undefined && view !== null ? {type, role, view} : {type, role})
    : {type};

const MODEL_STUDENT = p("ModelRef", "student");
const MODEL_TEACHER = p(["ModelRef", "ProviderModelRef"], "teacher");
const FIT = p("DatasetManifest", "FIT", "FIT_SOURCE_MANIFEST");
const FIT_ANY = p("DatasetManifest", "FIT");
const DEV = p("DatasetManifest", "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY");
const PROTOCOL = p("EvaluationProtocol");
const REPORT = p("EvaluationReport");
const ARTIFACT = p("ModelArtifact");
const TYPED_FIT = p("TypedDatasetRef", "FIT", "TYPED_FIT_CANDIDATE");
const FACTORY_CFG = p("DataFactoryConfig");
const BUDGET = p("MatchedBudgetPlan");
const TRAIN = p("TrainingReceipt");
const DECISION = p("SelectionDecision");

const CAPABILITY_LIST: CapabilityMeta[] = [
  {
    capability_id: "evaluation.generate_score", owner: "E01", label: "候选模型打分 (generate_score)",
    inputs: {model: p(["ModelRef", "ProviderModelRef", "ModelArtifact"]), data: DEV, protocol: PROTOCOL},
    outputs: {report: REPORT}, params: {max_new_tokens: "integer"},
  },
  {
    capability_id: "evaluation.teacher_qualification", owner: "E01", label: "教师资格评测",
    inputs: {teacher: REPORT, baseline: REPORT, protocol: PROTOCOL, selection: p("SelectionReceipt")},
    outputs: {qualification: p("TeacherQualificationReceipt")}, params: {},
  },
  {
    capability_id: "generation.teacher_response", owner: "G01", label: "教师回答生成",
    inputs: {teacher: MODEL_TEACHER, fit: FIT, qualification: p("TeacherQualificationReceipt")},
    outputs: {raw: p("GeneratedDataset")}, params: {max_new_tokens: "integer"},
  },
  {
    capability_id: "data.match_supervision", owner: "D01", label: "监督匹配",
    inputs: {raw: p("GeneratedDataset"), fit: FIT, protocol: PROTOCOL},
    outputs: {reference: p("DatasetManifest", "FIT", "FIT_MATCHED_REFERENCE"), teacher: p("DatasetManifest", "FIT", "FIT_MATCHED_TEACHER"), budget: BUDGET},
    params: {},
  },
  {
    capability_id: "training.lora_sft", owner: "T01", label: "LoRA SFT 训练",
    inputs: {student: MODEL_STUDENT, data: FIT_ANY, budget: BUDGET},
    outputs: {model: ARTIFACT, receipt: TRAIN},
    params: {rank: "integer", learning_rate: "number", max_steps: "integer"},
  },
  {
    capability_id: "evaluation.compare", owner: "E01", label: "成对比较",
    inputs: {base: REPORT, teacher: REPORT, reference: REPORT, candidate: REPORT, reference_training: TRAIN, candidate_training: TRAIN, budget: BUDGET},
    outputs: {report: p("ComparisonReport")}, params: {},
  },
  {
    capability_id: "pruning.depth_recovery", owner: "ST03.4", label: "深度剪枝恢复",
    inputs: {student: MODEL_STUDENT, fit: FIT, dev: p("DatasetManifest", "DEV_SELECTION", "DEV_CORPUS_TEXT"), retention: p("DatasetManifest", "RETENTION", "RETENTION_CORPUS_TEXT")},
    outputs: {receipt: p("RecoveryReceipt")},
    params: {keep_layer: "integer", max_steps: "integer", learning_rate: "number", max_length: "integer"},
  },
  {
    capability_id: "model.export_reload", owner: "T01", label: "导出与重载",
    inputs: {model: ARTIFACT, comparison: p("ComparisonReport")},
    outputs: {artifact: ARTIFACT, receipt: p("ExportReceipt")}, params: {},
  },
  {
    capability_id: "data.factory_generate", owner: "DF11", label: "数据集工厂生成",
    inputs: {source: TYPED_FIT, config: FACTORY_CFG}, outputs: {candidate: TYPED_FIT}, params: {},
  },
  {
    capability_id: "data.factory_generate_root", owner: "DF11", label: "数据集工厂根生成",
    inputs: {config: FACTORY_CFG}, outputs: {candidate: TYPED_FIT}, params: {},
  },
  {
    capability_id: "data.factory_screen", owner: "DF11", label: "数据集工厂筛选",
    inputs: {source: TYPED_FIT, config: FACTORY_CFG}, outputs: {candidate: TYPED_FIT}, params: {},
  },
  {
    capability_id: "data.factory_compose", owner: "DF11", label: "数据集工厂组合",
    inputs: {source: TYPED_FIT, config: FACTORY_CFG}, outputs: {candidate: TYPED_FIT}, params: {},
  },
  {
    capability_id: "data.factory_publish", owner: "DF11", label: "数据集工厂发布",
    inputs: {source: TYPED_FIT, config: FACTORY_CFG}, outputs: {candidate: TYPED_FIT}, params: {},
  },
  // R6 TEMPLATE_CAPABILITIES
  {
    capability_id: "selection.winner", owner: "EV01", label: "候选选优屏障 (selection)",
    inputs: {reference: p(["EvaluationReport", "SelectionDecision", "ComparisonReport"]), candidate: p(["EvaluationReport", "SelectionDecision", "ComparisonReport"]), protocol: PROTOCOL},
    outputs: {decision: DECISION}, params: {},
  },
  {
    capability_id: "model.batch_equivalence", owner: "T01", label: "批量等价检查",
    inputs: {model: MODEL_STUDENT, data: DEV, protocol: PROTOCOL},
    outputs: {report: REPORT}, params: {},
  },
  {
    capability_id: "evaluation.score_candidates", owner: "E01", label: "候选打分 (score_candidates)",
    inputs: {model: p(["ModelRef", "ModelArtifact"]), data: DEV, protocol: PROTOCOL},
    outputs: {report: REPORT}, params: {},
  },
  {
    capability_id: "data.admit_fit", owner: "D01", label: "FIT 准入",
    inputs: {data: FIT}, outputs: {fit: FIT, receipt: p("AdmissionReceipt")}, params: {},
  },
  {
    capability_id: "model.reload_smoke", owner: "T01", label: "模型重载冒烟",
    inputs: {model: MODEL_STUDENT, fit: FIT}, outputs: {model: MODEL_STUDENT, receipt: p("SmokeReceipt")}, params: {},
  },
  {
    capability_id: "training.j_continue", owner: "T01", label: "J 热启续训",
    inputs: {model: MODEL_STUDENT, fit: FIT},
    outputs: {model: MODEL_STUDENT, report: REPORT, receipt: TRAIN},
    params: {rank: "integer", max_steps: "integer", learning_rate: "number"},
  },
  {
    capability_id: "data.mine_fit_errors", owner: "D01", label: "FIT 错误挖掘",
    inputs: {fit: FIT, selection: DECISION}, outputs: {fit: FIT, pairs: p("PreferenceView")}, params: {},
  },
  {
    capability_id: "training.preference_pair", owner: "T01", label: "偏好对训练 (CPO/SFT)",
    inputs: {data: p("PreferenceView"), model: MODEL_STUDENT}, outputs: {report: p("ComparisonReport"), model: MODEL_STUDENT}, params: {},
  },
  {
    capability_id: "model.merge_quantize", owner: "T01", label: "合并与量化",
    inputs: {selection: DECISION}, outputs: {artifact: ARTIFACT, receipt: p("QuantizationReceipt")}, params: {},
  },
];

export const CAPABILITY_CATALOG: Record<string, CapabilityMeta> = Object.fromEntries(
  CAPABILITY_LIST.map(item => [item.capability_id, item]),
);

const BASE_PORT_TYPES = [
  "ModelRef", "ProviderModelRef", "DatasetManifest", "EvaluationProtocol", "SelectionReceipt", "TypedDatasetRef", "DataFactoryConfig",
  "ModelArtifact", "EvaluationReport", "GeneratedDataset", "MatchedBudgetPlan", "TrainingReceipt", "ComparisonReport", "ExportReceipt",
  "RecoveryReceipt", "TeacherQualificationReceipt", "ModelRevision", "DatasetRevision", "ViewRef", "EnvironmentRef", "CapabilitySnapshot",
  "ObjectiveRevision", "RevisionRef", "MethodRevision", "Preset", "ProtocolDigest", "SelectionPolicy", "CandidateSet", "ScorecardSet",
  "Scorecard", "SelectionDecision", "AdoptionReceipt", "HumanDecision", "ReviewReceipt", "HandoffManifest", "ExternalReceipt", "MergeReceipt",
  "QuantizationReceipt", "AdmissionReceipt", "CheckReceipt", "SmokeReceipt", "PreferenceView", "CheckpointRef", "StartRef", "TokenizerRef",
  "ArtifactBundle", "DirectionSet", "PreflightReport",
];

export const PORT_TYPES: string[] = Array.from(new Set([
  ...BASE_PORT_TYPES,
  ...Object.values(CAPABILITY_CATALOG).flatMap(c => [
    ...Object.values(c.inputs).flatMap(pt => Array.isArray(pt.type) ? pt.type : [pt.type]),
    ...Object.values(c.outputs).flatMap(pt => Array.isArray(pt.type) ? pt.type : [pt.type]),
  ]),
])).sort();

export function portTypesOf(spec: PortSpec | string | null | undefined): string[] {
  if (!spec) return [];
  const raw = typeof spec === "string" ? spec : spec.type;
  return Array.isArray(raw) ? raw : typeof raw === "string" ? [raw] : [];
}

export function normalizePortSpec(spec: unknown): PortSpec | null {
  if (typeof spec === "string") return {type: spec};
  if (!spec || typeof spec !== "object" || Array.isArray(spec)) return null;
  const d = spec as Record<string, unknown>;
  if (typeof d.type !== "string" && !Array.isArray(d.type)) return null;
  const out: PortSpec = {type: Array.isArray(d.type) ? d.type.filter((x): x is string => typeof x === "string") : d.type};
  if (typeof d.role === "string" && d.role) out.role = d.role;
  if (typeof d.view === "string" && d.view) out.view = d.view;
  return out;
}

/** Mirrors contracts/recipe.py compatible(actual, expected). */
export function portsCompatible(actual: PortSpec | null | undefined, expected: PortSpec | null | undefined): boolean {
  if (!actual || !expected) return true;
  const at = portTypesOf(actual);
  const et = portTypesOf(expected);
  if (et.length && !at.every(t => et.includes(t))) return false;
  if (expected.role != null && actual.role !== expected.role) return false;
  if (expected.view != null && actual.view !== expected.view) return false;
  return true;
}

export const DIMENSIONS = ["objective", "update", "loading", "optimization", "schedule", "sampling", "compression", "backend"] as const;
export type MethodDimension = typeof DIMENSIONS[number];

export const DIMENSION_LABELS: Record<string, string> = {
  objective: "目标", update: "更新", loading: "加载", optimization: "优化",
  schedule: "调度", sampling: "采样", compression: "压缩", backend: "后端",
};

export const FIELD_DIMENSION: Record<string, string> = {
  training_objective: "objective", teacher_output: "objective",
  adaptation_method: "update", rank: "update", alpha: "update", dropout: "update", target_modules: "update",
  dtype: "loading", load_quantization: "loading",
  optimizer: "optimization", learning_rate: "optimization", gradient_accumulation_steps: "optimization", max_grad_norm: "optimization", kd_weight: "optimization",
  max_steps: "schedule", lr_scheduler_type: "schedule", warmup_ratio: "schedule", warmup_steps: "schedule",
  temperature: "sampling", top_p: "sampling", top_k: "sampling", max_length: "sampling", max_new_tokens: "sampling", seed: "sampling",
  weight_bits: "compression", prune_fraction: "compression", calibration_samples: "compression", keep_layer: "compression", target_format: "compression",
  backend: "backend", teacher_source: "backend", device: "backend", compute_capability: "backend",
};

export const METHOD_FIELD_META: Record<string, {label: string; type: string; widget: string; options?: string[]; optionLabels?: Record<string, string>}> = {
  training_objective: {label: "训练目标", type: "string", widget: "Select", options: ["sft", "distillation", "preference", "reward_optimization", "pruning", "quantization"]},
  teacher_output: {label: "教师监督输出", type: "string", widget: "Select", options: ["none", "responses", "verified_explanations", "logits", "hidden_states"]},
  adaptation_method: {label: "参数更新方式", type: "string", widget: "Select", options: ["full", "lora", "qlora", "dora", "adalora", "selective", "token_embedding", "adapter_composition", "none"]},
  rank: {label: "LoRA 秩 (rank)", type: "integer", widget: "InputNumber"},
  alpha: {label: "LoRA alpha（原生派生）", type: "integer", widget: "InputNumber"},
  dropout: {label: "LoRA dropout", type: "number", widget: "InputNumber"},
  target_modules: {label: "LoRA 目标模块候选后缀", type: "list[string]", widget: "SelectTags"},
  dtype: {label: "计算精度 (dtype)", type: "string", widget: "Select", options: ["float32", "float16", "bfloat16"]},
  load_quantization: {label: "基座加载量化", type: "string", widget: "Select", options: ["none", "nf4", "int8"]},
  optimizer: {label: "优化器", type: "string", widget: "Select", options: ["adamw_torch", "adamw_8bit"]},
  learning_rate: {label: "学习率", type: "number", widget: "InputNumber"},
  gradient_accumulation_steps: {label: "梯度累积步数", type: "integer", widget: "InputNumber"},
  max_grad_norm: {label: "梯度裁剪阈值", type: "number", widget: "InputNumber"},
  kd_weight: {label: "KD 损失权重", type: "number", widget: "InputNumber"},
  max_steps: {label: "最大优化步数", type: "integer", widget: "InputNumber"},
  lr_scheduler_type: {label: "学习率调度器", type: "string", widget: "Select", options: ["linear", "cosine", "constant", "cosine_with_restarts"]},
  warmup_ratio: {label: "预热比例", type: "number", widget: "InputNumber"},
  warmup_steps: {label: "预热步数", type: "integer", widget: "InputNumber"},
  temperature: {label: "采样/蒸馏温度", type: "number", widget: "InputNumber"},
  top_p: {label: "核采样 top_p", type: "number", widget: "InputNumber"},
  top_k: {label: "top_k 采样", type: "integer", widget: "InputNumber"},
  max_length: {label: "最大序列长度", type: "integer", widget: "InputNumber"},
  max_new_tokens: {label: "最大生成 token 数", type: "integer", widget: "InputNumber"},
  seed: {label: "随机种子 (seed)", type: "integer", widget: "InputNumber"},
  weight_bits: {label: "权重位宽 (bits)", type: "integer", widget: "InputNumber"},
  prune_fraction: {label: "剪枝比例", type: "number", widget: "InputNumber"},
  calibration_samples: {label: "校准样本数", type: "integer", widget: "InputNumber"},
  keep_layer: {label: "保留层控制 (keep_layer)", type: "integer", widget: "InputNumber"},
  target_format: {label: "目标产物格式", type: "string", widget: "Select", options: ["safetensors", "gguf", "packed_int8", "custom_packed"]},
  backend: {label: "执行后端候选", type: "string", widget: "Select"},
  teacher_source: {label: "教师来源路由", type: "string", widget: "Select", options: ["none", "local", "deepseek-flash", "other_hosted"]},
  device: {label: "目标设备类型", type: "string", widget: "Select", options: ["cpu", "cuda"]},
  compute_capability: {label: "GPU 计算能力（如 7.0）", type: "string", widget: "Input"},
};

export const METRIC_CATALOG: Record<string, {direction: "higher" | "lower"; native: boolean; kind: string; label: string}> = {
  chrfpp: {direction: "higher", native: true, kind: "chrf", label: "严格分母语料级 chrF++"},
  chrfpp_raw: {direction: "higher", native: true, kind: "chrf_raw", label: "未截断原始输出 chrF++"},
  chrfpp_sentence_mean: {direction: "higher", native: true, kind: "chrf_sentence", label: "句均 chrF++"},
  chrf: {direction: "higher", native: true, kind: "chrf", label: "纯字符 chrF"},
  comet: {direction: "higher", native: false, kind: "external", label: "本地 COMET（未测量为 null）"},
  bleu: {direction: "higher", native: false, kind: "external", label: "外部 BLEU 测量"},
  severe_rate: {direction: "lower", native: true, kind: "rate", label: "严重错误率（未审为 null）"},
  disputed_rate: {direction: "lower", native: true, kind: "rate", label: "争议率"},
  completion_rate: {direction: "higher", native: true, kind: "rate", label: "有效完成率"},
  length_cap_rate: {direction: "lower", native: true, kind: "rate", label: "长度截断率"},
  latency_ms_mean: {direction: "lower", native: true, kind: "resource", label: "平均延迟 ms"},
  generated_tokens_mean: {direction: "lower", native: true, kind: "resource", label: "平均生成 token 数"},
  peak_vram_bytes: {direction: "lower", native: true, kind: "resource", label: "峰值显存 bytes"},
};

export const DIRECTION_OPTIONS = ["zh-my", "my-zh", "zh-en", "en-zh", "my-en", "en-my", "zh-vi", "vi-zh"];

export const FALLBACK_DEFAULTS: Record<string, string | number> = {
  on_no_gain: "RETAIN_BASELINE",
  on_gate_failure: "RETAIN_BASELINE",
  on_incomparable: "RETAIN_BASELINE",
  on_missing_metric: "RETAIN_BASELINE",
  on_missing_direction: "RETAIN_BASELINE",
  on_batch_anomaly: "REDUCE_BATCH_TO_1",
  batch_size_fallback: 1,
};

export const DECODING_DEFAULTS: Record<string, unknown> = {
  max_new_tokens: 128, do_sample: false, temperature: null, top_p: null,
  top_k: null, num_beams: 1, batch_size: 1, seed: null, eos_token_id: null,
  repetition_penalty: 1.0, length_penalty: 1.0,
};
