/**
 * R6 07A environment read models, strict parsers and freshness evaluation.
 *
 * Pure TypeScript mirror of workflow/environments.py contract invariants:
 * - EnvironmentRef = {project_id, kind: 'environment', id, revision, digest}
 * - CapabilitySnapshot never authorizes runs (runnable=false, training_authorized=false).
 * - Empty / stale / non-CUDA / unknown observations are always HOLD + UNKNOWN.
 * - Unknown numbers render as "未知", never fabricated zeros.
 */

export const CAPABILITY_DOMAINS = ["cpu", "gpu", "storage", "cache", "driver", "framework"] as const;
export type CapabilityDomain = typeof CAPABILITY_DOMAINS[number];
export type SnapshotState = "READY" | "HOLD";
export type SnapshotStatus = "OBSERVED" | "UNKNOWN";
export type EnvironmentTransport = "local" | "ssh";

export type EnvironmentRef = {
  project_id: string;
  kind: "environment";
  id: string;
  revision: number;
  digest: string;
};

export type SshConnectionInput = {
  host_alias?: string | null;
  hostname?: string | null;
  user?: string | null;
  port?: number | null;
  identity_file?: string | null;
  config_file?: string | null;
  proxy_jump?: string | null;
  remote_python?: string;
};

export type StorageLocationInput = {role: string; path: string};
export type CacheLocationInput = {name: string; path: string};

export type EnvironmentSpecInput = {
  project_id: string;
  id: string;
  name: string;
  transport: EnvironmentTransport;
  ssh?: SshConnectionInput | null;
  python_executable?: string | null;
  storage_paths?: StorageLocationInput[];
  cache_paths?: CacheLocationInput[];
};

export type EnvironmentRecord = {
  project_id: string;
  kind: "environment";
  id: string;
  revision: number;
  digest: string;
  ref: EnvironmentRef;
  name: string;
  transport: EnvironmentTransport;
  connection: Record<string, unknown>;
  created_at: number | null;
  snapshot_state?: string;
  capability_level?: string;
  stale?: boolean;
  latest_snapshot?: CapabilitySnapshot | null;
};

export type CapabilitySection = {
  state: "OBSERVED" | "UNKNOWN";
  [key: string]: unknown;
};

export type ProbeExitEvidence = {
  transport?: string;
  returncode: number | null;
  timed_out: boolean;
  duration_ms: number;
  argv?: string[];
  script_digest?: string;
  started_at?: number | null;
  finished_at?: number | null;
  stderr_tail?: string | null;
};

export type CapabilitySnapshot = {
  scope: string;
  ref: EnvironmentRef | null;
  project_id: string | null;
  environment_id: string | null;
  transport: EnvironmentTransport | null;
  state: SnapshotState;
  status: SnapshotStatus;
  capability_level: string;
  cuda_available: boolean | null;
  sampled_at: number | null;
  ttl_seconds: number;
  stale: boolean;
  age_seconds: number | null;
  cpu: CapabilitySection;
  gpu: CapabilitySection;
  storage: CapabilitySection;
  cache: CapabilitySection;
  driver: CapabilitySection;
  framework: CapabilitySection;
  unverified: string[];
  reasons: string[];
  observed: Record<string, unknown>;
  exit: ProbeExitEvidence | null;
  capability_contract: Record<string, unknown> | null;
  capability_digest: string | null;
  runnable: false;
  training_authorized: false;
};

export const isObj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === "object" && !Array.isArray(x);
const isStr = (x: unknown): x is string => typeof x === "string" && x.trim().length > 0;
const isInt = (x: unknown): x is number => typeof x === "number" && Number.isSafeInteger(x);
const isFiniteNum = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x);
const isNullableNum = (x: unknown): x is number | null => x === null || isFiniteNum(x);

const REF_ID_RE = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;
const SHA256_RE = /^[0-9a-f]{64}$/;

export function sameEnvironmentRef(a: EnvironmentRef | null | undefined, b: EnvironmentRef | null | undefined): boolean {
  if (!a || !b) return a === b;
  return a.project_id === b.project_id && a.kind === b.kind && a.id === b.id && a.revision === b.revision && a.digest === b.digest;
}

export function parseEnvironmentRef(x: unknown): EnvironmentRef {
  if (!isObj(x) || !isStr(x.project_id) || x.kind !== "environment" || !isStr(x.id) || !REF_ID_RE.test(x.id) ||
      !isInt(x.revision) || x.revision < 1 || typeof x.digest !== "string" || !SHA256_RE.test(x.digest)) {
    throw new Error("环境引用格式无效（需 project_id、kind=environment、合法 id/revision/digest）");
  }
  return {project_id: x.project_id, kind: "environment", id: x.id, revision: x.revision, digest: x.digest};
}

function parseSection(x: unknown, label: string): CapabilitySection {
  if (!isObj(x) || (x.state !== "OBSERVED" && x.state !== "UNKNOWN")) {
    throw new Error(`能力快照 ${label} 分区缺少合法 state（OBSERVED/UNKNOWN）`);
  }
  return {...x, state: x.state} as CapabilitySection;
}

function parseExit(x: unknown): ProbeExitEvidence | null {
  if (x === null) return null;
  if (!isObj(x) || !(x.returncode === null || isInt(x.returncode)) || typeof x.timed_out !== "boolean" || !isFiniteNum(x.duration_ms)) {
    throw new Error("探测退出证据格式无效");
  }
  const out: ProbeExitEvidence = {returncode: x.returncode as number | null, timed_out: x.timed_out, duration_ms: x.duration_ms};
  if (typeof x.transport === "string") out.transport = x.transport;
  if (Array.isArray(x.argv) && x.argv.every(v => typeof v === "string")) out.argv = [...x.argv] as string[];
  if (typeof x.script_digest === "string") out.script_digest = x.script_digest;
  if (isNullableNum(x.started_at)) out.started_at = x.started_at;
  if (isNullableNum(x.finished_at)) out.finished_at = x.finished_at;
  if (typeof x.stderr_tail === "string" || x.stderr_tail === null) out.stderr_tail = x.stderr_tail;
  return out;
}

export function parseCapabilitySnapshot(x: unknown): CapabilitySnapshot {
  if (!isObj(x)) throw new Error("能力快照必须是对象");
  if (x.runnable === true || x.training_authorized === true) throw new Error("能力观测不得声明 runnable/training_authorized");
  if ((x.state !== "READY" && x.state !== "HOLD") || (x.status !== "OBSERVED" && x.status !== "UNKNOWN")) {
    throw new Error("能力快照 state/status 无效");
  }
  if (typeof x.stale !== "boolean" || !(x.cuda_available === null || typeof x.cuda_available === "boolean")) {
    throw new Error("能力快照 stale/cuda_available 字段无效");
  }
  if (!isNullableNum(x.sampled_at) || !isNullableNum(x.age_seconds) || !isFiniteNum(x.ttl_seconds) || x.ttl_seconds <= 0) {
    throw new Error("能力快照采样时间或 TTL 无效");
  }
  if (!Array.isArray(x.unverified) || !x.unverified.every(v => typeof v === "string") ||
      !Array.isArray(x.reasons) || !x.reasons.every(v => typeof v === "string")) {
    throw new Error("能力快照 unverified/reasons 必须是字符串数组");
  }
  if (x.capability_level !== "GPU_CUDA" && x.capability_level !== "UNKNOWN") {
    throw new Error("能力快照 capability_level 无效");
  }
  if (x.transport !== null && x.transport !== "local" && x.transport !== "ssh") {
    throw new Error("能力快照 transport 无效");
  }
  const ref = x.ref === null || x.ref === undefined ? null : parseEnvironmentRef(x.ref);
  const projectId = x.project_id === null ? null : isStr(x.project_id) ? x.project_id : (() => { throw new Error("snapshot project_id 无效"); })();
  const environmentId = x.environment_id === null ? null : isStr(x.environment_id) ? x.environment_id : (() => { throw new Error("snapshot environment_id 无效"); })();
  if (ref) {
    if (projectId !== null && ref.project_id !== projectId) throw new Error("快照 project_id 与 ref 不一致");
    if (environmentId !== null && ref.id !== environmentId) throw new Error("快照 environment_id 与 ref 不一致");
  }
  if (x.state === "READY" && (x.status !== "OBSERVED" || x.stale || x.cuda_available !== true || x.sampled_at === null || x.capability_level !== "GPU_CUDA")) {
    throw new Error("非新鲜 CUDA 观测不得声明 READY/GPU_CUDA");
  }
  if (x.stale && x.state !== "HOLD") throw new Error("过期快照必须为 HOLD");
  if (x.capability_digest !== null && (typeof x.capability_digest !== "string" || !SHA256_RE.test(x.capability_digest))) {
    throw new Error("capability_digest 格式无效");
  }
  return {
    scope: typeof x.scope === "string" ? x.scope : "ENVIRONMENT_CAPABILITY_SNAPSHOT",
    ref,
    project_id: projectId,
    environment_id: environmentId,
    transport: x.transport,
    state: x.state,
    status: x.status,
    capability_level: x.capability_level,
    cuda_available: x.cuda_available,
    sampled_at: x.sampled_at,
    ttl_seconds: x.ttl_seconds,
    stale: x.stale,
    age_seconds: x.age_seconds,
    cpu: parseSection(x.cpu, "cpu"),
    gpu: parseSection(x.gpu, "gpu"),
    storage: parseSection(x.storage, "storage"),
    cache: parseSection(x.cache, "cache"),
    driver: parseSection(x.driver, "driver"),
    framework: parseSection(x.framework, "framework"),
    unverified: [...x.unverified] as string[],
    reasons: [...x.reasons] as string[],
    observed: isObj(x.observed) ? x.observed : {},
    exit: parseExit(x.exit),
    capability_contract: isObj(x.capability_contract) ? x.capability_contract : null,
    capability_digest: (x.capability_digest as string | null) ?? null,
    runnable: false,
    training_authorized: false,
  };
}

export function parseEnvironmentRecord(x: unknown): EnvironmentRecord {
  const ref = parseEnvironmentRef(x);
  if (!isObj(x)) throw new Error("环境记录必须是对象");
  if (!isStr(x.name) || (x.transport !== "local" && x.transport !== "ssh")) {
    throw new Error("环境记录缺少 name 或合法 transport");
  }
  if (x.ref !== undefined && x.ref !== null) {
    const nested = parseEnvironmentRef(x.ref);
    if (!sameEnvironmentRef(nested, ref)) throw new Error("环境记录顶层标识与 ref 不一致");
  }
  const out: EnvironmentRecord = {
    project_id: ref.project_id, kind: "environment", id: ref.id, revision: ref.revision, digest: ref.digest,
    ref, name: x.name, transport: x.transport,
    connection: isObj(x.connection) ? x.connection : {},
    created_at: isNullableNum(x.created_at) ? x.created_at : null,
  };
  if (typeof x.snapshot_state === "string") out.snapshot_state = x.snapshot_state;
  if (typeof x.capability_level === "string") out.capability_level = x.capability_level;
  if (typeof x.stale === "boolean") out.stale = x.stale;
  if (x.latest_snapshot !== undefined) out.latest_snapshot = x.latest_snapshot === null ? null : parseCapabilitySnapshot(x.latest_snapshot);
  return out;
}

export function parseEnvironmentList(x: unknown): {items: EnvironmentRecord[]; next: string | null} {
  if (!isObj(x) || !Array.isArray(x.items) || !(x.next === null || typeof x.next === "string")) {
    throw new Error("环境列表响应格式无效（需 items 数组与 next 游标）");
  }
  return {items: x.items.map(parseEnvironmentRecord), next: x.next as string | null};
}

export function evaluateSnapshot(snapshot: CapabilitySnapshot | null | undefined, nowSeconds?: number, ttlSeconds?: number): CapabilitySnapshot {
  const now = typeof nowSeconds === "number" && Number.isFinite(nowSeconds) ? nowSeconds : Date.now() / 1000;
  const ttlInput = ttlSeconds ?? snapshot?.ttl_seconds ?? 60;
  const ttl = Number.isFinite(ttlInput) && ttlInput > 0 ? ttlInput : 60;
  const unknownSections = (): Pick<CapabilitySnapshot, CapabilityDomain> => ({
    cpu: {state: "UNKNOWN"}, gpu: {state: "UNKNOWN"}, storage: {state: "UNKNOWN"},
    cache: {state: "UNKNOWN"}, driver: {state: "UNKNOWN"}, framework: {state: "UNKNOWN"},
  });
  if (!snapshot) {
    return {
      scope: "ENVIRONMENT_CAPABILITY_SNAPSHOT", ref: null, project_id: null, environment_id: null, transport: null,
      state: "HOLD", status: "UNKNOWN", capability_level: "UNKNOWN", cuda_available: null,
      sampled_at: null, ttl_seconds: ttl, stale: true, age_seconds: null,
      ...unknownSections(), unverified: [...CAPABILITY_DOMAINS], reasons: ["EMPTY_ENVIRONMENT"],
      observed: {}, exit: null, capability_contract: null, capability_digest: null,
      runnable: false, training_authorized: false,
    };
  }
  const age = snapshot.sampled_at === null ? null : now - snapshot.sampled_at;
  const stale = snapshot.sampled_at === null || (age !== null && (age > ttl || age < -5));
  if (!stale) return {...snapshot, stale: false, age_seconds: age, ttl_seconds: ttl};

  const reasons = snapshot.reasons.length ? [...snapshot.reasons] : ["ENVIRONMENT_NOT_PROBED"];
  if (snapshot.sampled_at !== null && !reasons.includes("SNAPSHOT_STALE")) reasons.unshift("SNAPSHOT_STALE");
  return {
    ...snapshot,
    state: "HOLD", status: "UNKNOWN", capability_level: "UNKNOWN", cuda_available: null,
    stale: true, age_seconds: age, ttl_seconds: ttl,
    ...unknownSections(),
    unverified: [...CAPABILITY_DOMAINS], reasons,
    capability_contract: null, capability_digest: null,
    runnable: false, training_authorized: false,
  };
}

export function filterEnvironmentItems(items: EnvironmentRecord[], filterText: string, transport: "all" | "local" | "ssh", projectId: string | null): EnvironmentRecord[] {
  const q = filterText.trim().toLowerCase();
  return items.filter(item => {
    if (projectId !== null && item.project_id !== projectId) return false;
    if (transport !== "all" && item.transport !== transport) return false;
    if (q && !item.id.toLowerCase().includes(q) && !item.name.toLowerCase().includes(q)) return false;
    return true;
  });
}

export function formatBytes(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "未知";
  const n = Math.max(0, value);
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1)} GiB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${Math.round(n)} B`;
}

export function formatTimestamp(epochSeconds: number | null | undefined): string {
  if (epochSeconds === null || epochSeconds === undefined || !Number.isFinite(epochSeconds)) return "未采样";
  return new Date(epochSeconds * 1000).toISOString();
}

export function domainLabel(domain: string): string {
  const labels: Record<string, string> = {cpu: "CPU", gpu: "GPU", storage: "存储", cache: "缓存", driver: "驱动", framework: "框架"};
  return labels[domain] ?? domain;
}

export function reasonLabel(code: string): string {
  const labels: Record<string, string> = {
    EMPTY_ENVIRONMENT: "空环境引用，能力未知",
    ENVIRONMENT_NOT_PROBED: "尚未探测该环境版本",
    SNAPSHOT_STALE: "快照已过期（stale）",
    NO_CUDA: "无可用 CUDA（CPU 环境或未启用 CUDA）",
    NVIDIA_SMI_UNAVAILABLE: "nvidia-smi 不可用",
    TORCH_NOT_INSTALLED: "目标环境未安装 torch",
    SSH_UNREACHABLE: "SSH 连接不可达或认证失败",
    PROBE_TIMEOUT: "探测短进程超时退出",
    PROBE_EXIT_NONZERO: "探测子进程非零退出",
    PROBE_EXEC_FAILED: "探测进程启动失败",
    PROBE_OUTPUT_INVALID: "探测输出校验失败",
    PROBE_REQUEST_FAILED: "探测请求失败，状态回退为未知",
  };
  return labels[code] ? `${labels[code]}（${code}）` : code;
}

const SECRET_KEY_NAMES = new Set([
  "password", "passwd", "passphrase", "privatekey", "privatekeytext", "keymaterial",
  "secret", "secretkey", "token", "accesstoken", "apikey", "credential", "credentials", "sshpass",
]);
const PRIVATE_KEY_RE = /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/;
const SECRET_ASSIGN_RE = /\b(?:password|passwd|passphrase|sshpass)\s*[:=]\s*\S+/i;

export function containsRawSecret(value: unknown): boolean {
  if (Array.isArray(value)) return value.some(containsRawSecret);
  if (isObj(value)) {
    return Object.entries(value).some(([k, v]) => SECRET_KEY_NAMES.has(k.replace(/[_\-\s]/g, "").toLowerCase()) || containsRawSecret(v));
  }
  if (typeof value === "string") return PRIVATE_KEY_RE.test(value) || SECRET_ASSIGN_RE.test(value);
  return false;
}
