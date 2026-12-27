/**
 * R6 07A environment panel reducer, validation and controller.
 *
 * UI only renders read models and user intents; no shell, no browser-held keys,
 * no inferred GPU availability. Async requests are bound to project + epoch and
 * AbortSignal so route/project switches and dispose cancel subscriptions.
 */
import {EnvironmentHttpError, recordRef} from "./client.ts";
import type {EnvironmentClient} from "./client.ts";
import {containsRawSecret, evaluateSnapshot, isObj} from "./types.ts";
import type {
  CacheLocationInput, CapabilitySnapshot, EnvironmentRecord, EnvironmentSpecInput, EnvironmentTransport, StorageLocationInput,
} from "./types.ts";

export type EnvironmentDraft = {
  id: string;
  name: string;
  transport: EnvironmentTransport;
  pythonExecutable: string;
  hostAlias: string;
  hostname: string;
  user: string;
  portText: string;
  identityFile: string;
  configFile: string;
  proxyJump: string;
  remotePython: string;
  storageText: string;
  cacheText: string;
};

export function initialEnvironmentDraft(transport: EnvironmentTransport = "local"): EnvironmentDraft {
  return {
    id: "", name: "", transport,
    pythonExecutable: "",
    hostAlias: "", hostname: "", user: "", portText: "", identityFile: "", configFile: "",
    proxyJump: "", remotePython: "python3",
    storageText: "", cacheText: "",
  };
}

const ENV_ID_RE = /^[A-Za-z][A-Za-z0-9_-]{0,63}$/;
const HOST_ALIAS_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const HOSTNAME_RE = /^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$/;
const USER_RE = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$/;
const PROXY_JUMP_RE = /^(?:[A-Za-z0-9_][A-Za-z0-9._-]{0,63}@)?[A-Za-z0-9][A-Za-z0-9.-]{0,252}(?::[0-9]{1,5})?$/;
const REMOTE_PYTHON_RE = /^[A-Za-z0-9_./][A-Za-z0-9_./+-]{0,255}$/;
const ITEM_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$/;
const KEY_ITEM_RE = /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/;

function isAbsoluteRefPath(value: string): boolean {
  return (value.startsWith("/") || value.startsWith("\\\\") || /^[A-Za-z]:[\\/]/.test(value)) &&
    !value.includes("\x00") && !value.includes("\r") && !value.includes("\n") &&
    !value.split(/[\\/]+/).includes("..");
}

export type DraftValidation =
  | {ok: true; input: EnvironmentSpecInput}
  | {ok: false; field: string; reason: string};

type InvalidDraft = {field: string; reason: string};

function parseLocations(text: string, kind: "storage" | "cache"): {items: Array<StorageLocationInput | CacheLocationInput>; error: InvalidDraft | null} {
  const items: Array<StorageLocationInput | CacheLocationInput> = [];
  const lines = text.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
  const seen = new Set<string>();
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    const eq = line.indexOf("=");
    const defaultName = kind === "storage" ? (i === 0 ? "workspace" : `workspace_${i + 1}`) : (i === 0 ? "cache" : `cache_${i + 1}`);
    const name = eq > 0 ? line.slice(0, eq).trim() : defaultName;
    const path = (eq > 0 ? line.slice(eq + 1) : line).trim();
    if (!ITEM_NAME_RE.test(name) || seen.has(name)) {
      return {items: [], error: {field: kind, reason: `第 ${i + 1} 行名称无效或重复（字母数字._-，<=32字符）`}};
    }
    if (!isAbsoluteRefPath(path)) {
      return {items: [], error: {field: kind, reason: `第 ${i + 1} 行必须是绝对路径（不接受相对路径或 .. 越界）`}};
    }
    if (containsRawSecret(name) || containsRawSecret(path) || KEY_ITEM_RE.test(path)) {
      return {items: [], error: {field: kind, reason: "路径中不允许包含密钥或密码内容"}};
    }
    seen.add(name);
    items.push(kind === "storage" ? {role: name, path} : {name, path});
  }
  return {items, error: null};
}

export function validateEnvironmentDraft(project: string | null, draft: EnvironmentDraft): DraftValidation {
  if (!project) return {ok: false, field: "project", reason: "请先选择项目后再登记环境引用"};
  if (!ENV_ID_RE.test(draft.id)) {
    return {ok: false, field: "id", reason: "环境 ID 需以字母开头，仅含字母/数字/_/-（最长64字符）"};
  }
  if (!draft.name.trim() || draft.name.length > 80 || containsRawSecret(draft.name)) {
    return {ok: false, field: "name", reason: "环境名称必填（<=80字符）且不得包含密码或密钥内容"};
  }

  const storage = parseLocations(draft.storageText, "storage");
  if (storage.error) return {ok: false, ...storage.error};
  const cache = parseLocations(draft.cacheText, "cache");
  if (cache.error) return {ok: false, ...cache.error};

  if (draft.transport === "local") {
    if (draft.pythonExecutable.trim()) {
      const py = draft.pythonExecutable.trim();
      if (!/^[A-Za-z0-9_./\\:+][A-Za-z0-9_ ./\\:+-]{0,4094}$/.test(py) || /\s-/.test(py)) {
        return {ok: false, field: "pythonExecutable", reason: "Python 可执行文件引用不合法（list argv 首元素，不含 shell 元字符）"};
      }
    }
    return {
      ok: true,
      input: {
        project_id: project, id: draft.id, name: draft.name.trim(), transport: "local",
        ssh: null, python_executable: draft.pythonExecutable.trim() || null,
        storage_paths: storage.items as StorageLocationInput[], cache_paths: cache.items as CacheLocationInput[],
      },
    };
  }

  const hostAlias = draft.hostAlias.trim();
  const hostname = draft.hostname.trim();
  if ((hostAlias && hostname) || (!hostAlias && !hostname)) {
    return {ok: false, field: "hostAlias", reason: "host 配置别名与 hostname 必须二选一填写"};
  }
  if (hostAlias && (!HOST_ALIAS_RE.test(hostAlias) || containsRawSecret(hostAlias))) {
    return {ok: false, field: "hostAlias", reason: "SSH Host 别名不合法（须以字母数字开头，不含空白或 shell 符号）"};
  }
  if (hostname && (!HOSTNAME_RE.test(hostname) || hostname.includes("..") || hostname.endsWith(".") || containsRawSecret(hostname))) {
    return {ok: false, field: "hostname", reason: "远端 hostname 不合法（仅主机名/IPv4，不含空白或 shell 符号）"};
  }
  const user = draft.user.trim();
  if (user && (!USER_RE.test(user) || containsRawSecret(user))) {
    return {ok: false, field: "user", reason: "SSH 用户名不合法"};
  }
  const portText = draft.portText.trim();
  let port: number | null = null;
  if (portText) {
    if (!/^\d+$/.test(portText) || Number(portText) < 1 || Number(portText) > 65535) {
      return {ok: false, field: "port", reason: "SSH 端口须为 1–65535 整数"};
    }
    port = Number(portText);
  }
  const identityFile = draft.identityFile.trim();
  if (identityFile && (!isAbsoluteRefPath(identityFile) || KEY_ITEM_RE.test(identityFile) || containsRawSecret(identityFile))) {
    return {ok: false, field: "identityFile", reason: "身份文件必须填写服务端密钥文件的绝对路径引用，严禁粘贴私钥内容"};
  }
  const configFile = draft.configFile.trim();
  if (configFile && (!isAbsoluteRefPath(configFile) || KEY_ITEM_RE.test(configFile) || containsRawSecret(configFile))) {
    return {ok: false, field: "configFile", reason: "SSH config 文件须为服务端绝对路径引用"};
  }
  const proxyJump = draft.proxyJump.trim();
  if (proxyJump && (!PROXY_JUMP_RE.test(proxyJump) || containsRawSecret(proxyJump))) {
    return {ok: false, field: "proxyJump", reason: "ProxyJump 跳转引用格式无效"};
  }
  const remotePython = draft.remotePython.trim() || "python3";
  if (!REMOTE_PYTHON_RE.test(remotePython) || remotePython.startsWith("-") || containsRawSecret(remotePython)) {
    return {ok: false, field: "remotePython", reason: "远端 Python 命令引用不合法（如 python3 或 /opt/venv/bin/python）"};
  }

  return {
    ok: true,
    input: {
      project_id: project, id: draft.id, name: draft.name.trim(), transport: "ssh",
      ssh: {
        host_alias: hostAlias || null, hostname: hostname || null, user: user || null, port,
        identity_file: identityFile || null, config_file: configFile || null,
        proxy_jump: proxyJump || null, remote_python: remotePython,
      },
      storage_paths: storage.items as StorageLocationInput[], cache_paths: cache.items as CacheLocationInput[],
    },
  };
}

export function draftToSpecInput(project: string, draft: EnvironmentDraft): EnvironmentSpecInput {
  const res = validateEnvironmentDraft(project, draft);
  if (!res.ok) throw new Error(`${res.field}: ${res.reason}`);
  return res.input;
}

export type EnvironmentsState = {
  project: string | null;
  items: EnvironmentRecord[];
  nextCursor: string | null;
  selectedId: string | null;
  detail: EnvironmentRecord | null;
  snapshots: Record<string, CapabilitySnapshot>;
  filterText: string;
  transportFilter: "all" | "local" | "ssh";
  loading: boolean;
  loadingMore: boolean;
  probingId: string | null;
  registering: boolean;
  error: string | null;
  fieldError: {field: string; reason: string} | null;
  notice: string | null;
  loaded: boolean;
  draft: EnvironmentDraft;
  showForm: boolean;
  epoch: number;
};

export type EnvironmentsAction =
  | {type: "reset/project"; project: string | null}
  | {type: "request/start"; busy: "list" | "detail" | "probe" | "register"; epoch: number; id?: string; append?: boolean}
  | {type: "list/success"; items: EnvironmentRecord[]; next: string | null; project: string; epoch: number; append: boolean}
  | {type: "list/failure"; message: string; epoch: number}
  | {type: "list/cleared"; epoch: number}
  | {type: "select"; id: string}
  | {type: "detail/success"; record: EnvironmentRecord; epoch: number}
  | {type: "detail/failure"; message: string; epoch: number}
  | {type: "probe/success"; snapshot: CapabilitySnapshot; environmentId: string; expectedDigest?: string; epoch: number; project: string}
  | {type: "probe/failure"; environmentId: string; message: string; epoch: number}
  | {type: "filter/text"; value: string}
  | {type: "filter/transport"; value: "all" | "local" | "ssh"}
  | {type: "draft/change"; field: keyof EnvironmentDraft; value: string}
  | {type: "draft/transport"; transport: EnvironmentTransport}
  | {type: "form/toggle"; show: boolean}
  | {type: "register/success"; record: EnvironmentRecord; epoch: number}
  | {type: "register/failure"; message: string; fieldError?: {field: string; reason: string} | null; epoch: number};

export function environmentsInitialState(project: string | null, initialShowForm = false): EnvironmentsState {
  return {
    project, items: [], nextCursor: null, selectedId: null, detail: null, snapshots: {},
    filterText: "", transportFilter: "all",
    loading: false, loadingMore: false, probingId: null, registering: false,
    error: null, fieldError: null, notice: null, loaded: false,
    draft: initialEnvironmentDraft("local"), showForm: initialShowForm, epoch: 0,
  };
}

function seedSnapshots(base: Record<string, CapabilitySnapshot>, records: EnvironmentRecord[]): Record<string, CapabilitySnapshot> {
  const next = {...base};
  for (const rec of records) {
    const snap = rec.latest_snapshot;
    if (snap && (snap.ref === null || snap.ref.digest === rec.digest) && (snap.project_id === null || snap.project_id === rec.project_id)) {
      next[rec.id] = snap;
    }
  }
  return next;
}

export function environmentsReducer(state: EnvironmentsState, action: EnvironmentsAction): EnvironmentsState {
  switch (action.type) {
    case "reset/project":
      return {...environmentsInitialState(action.project, state.showForm), epoch: state.epoch + 1};
    case "request/start":
      if (action.busy === "list") return {...state, loading: !action.append, loadingMore: Boolean(action.append), error: null};
      if (action.busy === "probe") return {...state, probingId: action.id ?? null, notice: null};
      if (action.busy === "register") return {...state, registering: true, fieldError: null, notice: null};
      return state;
    case "list/success": {
      if (action.epoch !== state.epoch || action.project !== state.project) return state;
      const incoming = action.items.filter(i => i.project_id === state.project);
      let items: EnvironmentRecord[];
      if (action.append) {
        const byId = new Map(state.items.map(i => [i.id, i]));
        for (const item of incoming) byId.set(item.id, item);
        items = [...byId.values()];
      } else {
        items = incoming;
      }
      const selectedId = state.selectedId && items.some(i => i.id === state.selectedId)
        ? state.selectedId : (items[0]?.id ?? null);
      const detail = items.find(i => i.id === selectedId) ?? null;
      return {
        ...state, items, nextCursor: action.next, selectedId, detail,
        snapshots: seedSnapshots(state.snapshots, incoming),
        loading: false, loadingMore: false, loaded: true, error: null,
      };
    }
    case "list/failure":
      if (action.epoch !== state.epoch) return state;
      return {...state, loading: false, loadingMore: false, loaded: true, error: action.message};
    case "list/cleared":
      if (action.epoch !== state.epoch) return state;
      return {...state, items: [], detail: null, selectedId: null, snapshots: {}, nextCursor: null, loading: false, loadingMore: false, loaded: true, error: null};
    case "select":
      return {...state, selectedId: action.id, detail: state.items.find(i => i.id === action.id) ?? state.detail, notice: null};
    case "detail/success": {
      if (action.epoch !== state.epoch || action.record.project_id !== state.project) return state;
      const items = state.items.map(i => i.id === action.record.id ? action.record : i);
      if (!items.some(i => i.id === action.record.id)) items.unshift(action.record);
      return {
        ...state, items, detail: action.record,
        snapshots: seedSnapshots(state.snapshots, [action.record]),
      };
    }
    case "detail/failure":
      if (action.epoch !== state.epoch) return state;
      return {...state, notice: action.message};
    case "probe/success": {
      if (action.epoch !== state.epoch || action.project !== state.project) return state;
      const snap = action.snapshot;
      if (snap.project_id !== null && snap.project_id !== state.project) return state;
      if (snap.environment_id !== null && snap.environment_id !== action.environmentId) return state;
      const item = state.items.find(i => i.id === action.environmentId);
      if (!item) return {...state, probingId: state.probingId === action.environmentId ? null : state.probingId};
      if (action.expectedDigest !== undefined && item.digest !== action.expectedDigest ||
          (snap.ref !== null && snap.ref.digest !== item.digest)) {
        return {
          ...state,
          probingId: state.probingId === action.environmentId ? null : state.probingId,
          notice: "环境配置版本已变更，旧版本探测结果已忽略",
        };
      }
      const probingId = state.probingId === action.environmentId ? null : state.probingId;
      return {...state, snapshots: {...state.snapshots, [action.environmentId]: snap}, probingId, error: null};
    }
    case "probe/failure": {
      if (action.epoch !== state.epoch) return state;
      const item = state.items.find(i => i.id === action.environmentId);
      const failed: CapabilitySnapshot = {
        ...evaluateSnapshot(null, undefined),
        project_id: state.project, environment_id: action.environmentId,
        transport: item ? item.transport : null,
        ref: item ? item.ref : null,
        reasons: ["PROBE_REQUEST_FAILED"],
      };
      return {
        ...state, snapshots: {...state.snapshots, [action.environmentId]: failed},
        probingId: state.probingId === action.environmentId ? null : state.probingId,
        notice: action.message,
      };
    }
    case "filter/text":
      return {...state, filterText: action.value};
    case "filter/transport":
      return {...state, transportFilter: action.value};
    case "draft/change":
      return {...state, draft: {...state.draft, [action.field]: action.value}, fieldError: null};
    case "draft/transport":
      return {...state, draft: {...initialEnvironmentDraft(action.transport), id: state.draft.id, name: state.draft.name}, fieldError: null};
    case "form/toggle":
      return {...state, showForm: action.show, fieldError: null};
    case "register/success": {
      if (action.epoch !== state.epoch || action.record.project_id !== state.project) return state;
      const exists = state.items.some(i => i.id === action.record.id);
      const items = exists ? state.items.map(i => i.id === action.record.id ? action.record : i) : [action.record, ...state.items];
      return {
        ...state, items, detail: action.record, selectedId: action.record.id,
        registering: false, fieldError: null, showForm: false,
        draft: initialEnvironmentDraft(state.draft.transport),
        notice: "环境连接引用已保存（无裸密钥）；请点击实时探测获取能力快照",
      };
    }
    case "register/failure":
      if (action.epoch !== state.epoch) return state;
      return {...state, registering: false, fieldError: action.fieldError ?? null, notice: action.message};
    default:
      return state;
  }
}

export function visibleSnapshot(state: EnvironmentsState, id: string, nowSeconds?: number): CapabilitySnapshot {
  const item = state.items.find(i => i.id === id);
  if (!item || (state.project !== null && item.project_id !== state.project)) {
    return evaluateSnapshot(null, nowSeconds);
  }
  const candidate = state.snapshots[id] ?? item.latest_snapshot ?? null;
  if (candidate) {
    if (state.project !== null && candidate.project_id !== null && candidate.project_id !== state.project) {
      return evaluateSnapshot(null, nowSeconds);
    }
    if (candidate.ref !== null && candidate.ref.digest !== item.digest) {
      return evaluateSnapshot(null, nowSeconds);
    }
    if (candidate.environment_id !== null && candidate.environment_id !== item.id) {
      return evaluateSnapshot(null, nowSeconds);
    }
  }
  return evaluateSnapshot(candidate, nowSeconds);
}

export type EnvironmentsActions = {
  refresh: () => Promise<void>;
  loadMore: () => Promise<void>;
  select: (id: string) => Promise<void>;
  probe: (id: string) => Promise<boolean>;
  setFilterText: (value: string) => void;
  setTransportFilter: (value: "all" | "local" | "ssh") => void;
  updateDraft: (field: keyof EnvironmentDraft, value: string) => void;
  setDraftTransport: (transport: EnvironmentTransport) => void;
  setShowForm: (show: boolean) => void;
  submitDraft: (expectedRevision?: number) => Promise<boolean>;
  dispose: () => void;
};

function errorMessage(e: unknown, fallback: string): string {
  return e instanceof Error && e.message ? e.message : fallback;
}

function isAbortError(e: unknown): boolean {
  return isObj(e) && e.name === "AbortError";
}

export function createEnvironmentsController({project, client, getState, dispatch}: {
  project: string | null;
  client: EnvironmentClient;
  getState: () => EnvironmentsState;
  dispatch: (action: EnvironmentsAction) => void;
}): EnvironmentsActions {
  let disposed = false;
  let listSeq = 0;
  let detailSeq = 0;
  const controllers = new Set<AbortController>();

  const send = (action: EnvironmentsAction) => {
    if (!disposed) dispatch(action);
  };

  function track(): {signal: AbortSignal; release: () => void} {
    const ac = new AbortController();
    controllers.add(ac);
    return {signal: ac.signal, release: () => { controllers.delete(ac); }};
  }

  async function refresh(): Promise<void> {
    if (disposed) return;
    const cur = getState();
    const epoch = cur.epoch;
    const seq = ++listSeq;
    if (!project) {
      send({type: "list/cleared", epoch});
      return;
    }
    const t = track();
    send({type: "request/start", busy: "list", epoch, append: false});
    try {
      const data = await client.list(project, {
        limit: 50, filter: cur.filterText.trim() || undefined,
        transport: cur.transportFilter, signal: t.signal,
      });
      if (disposed || seq !== listSeq) return;
      if (getState().epoch !== epoch || getState().project !== project) return;
      send({type: "list/success", items: data.items, next: data.next, project, epoch, append: false});
    } catch (e) {
      if (disposed || isAbortError(e)) return;
      if (seq === listSeq && getState().epoch === epoch) {
        send({type: "list/failure", message: errorMessage(e, "环境列表加载失败"), epoch});
      }
    } finally {
      t.release();
    }
  }

  async function loadMore(): Promise<void> {
    if (disposed || !project) return;
    const cur = getState();
    if (!cur.nextCursor || cur.loadingMore) return;
    const epoch = cur.epoch;
    const seq = listSeq;
    const cursor = cur.nextCursor;
    const t = track();
    send({type: "request/start", busy: "list", epoch, append: true});
    try {
      const data = await client.list(project, {
        cursor, limit: 50, filter: cur.filterText.trim() || undefined,
        transport: cur.transportFilter, signal: t.signal,
      });
      if (disposed || seq !== listSeq || getState().epoch !== epoch) return;
      send({type: "list/success", items: data.items, next: data.next, project, epoch, append: true});
    } catch (e) {
      if (disposed || isAbortError(e)) return;
      if (getState().epoch === epoch) send({type: "list/failure", message: errorMessage(e, "加载更多失败"), epoch});
    } finally {
      t.release();
    }
  }

  async function select(id: string): Promise<void> {
    if (disposed) return;
    send({type: "select", id});
    if (!project) return;
    const epoch = getState().epoch;
    const seq = ++detailSeq;
    const t = track();
    try {
      const record = await client.get(project, id, {signal: t.signal});
      if (disposed || seq !== detailSeq || getState().epoch !== epoch || getState().project !== project) return;
      send({type: "detail/success", record, epoch});
    } catch (e) {
      if (disposed || isAbortError(e)) return;
      if (getState().epoch === epoch) send({type: "detail/failure", message: errorMessage(e, "环境详情读取失败"), epoch});
    } finally {
      t.release();
    }
  }

  async function probe(id: string): Promise<boolean> {
    if (disposed || !project) return false;
    const cur = getState();
    const item = cur.items.find(i => i.id === id && i.project_id === project);
    if (!item) {
      send({type: "probe/failure", environmentId: id, message: "未找到当前项目下的目标环境（跨项目环境不可见）", epoch: cur.epoch});
      return false;
    }
    const epoch = cur.epoch;
    const expectedDigest = item.digest;
    const ref = recordRef(item);
    const t = track();
    send({type: "request/start", busy: "probe", id, epoch});
    try {
      const snap = await client.probe(project, id, ref, {signal: t.signal});
      if (disposed || getState().epoch !== epoch || getState().project !== project) return false;
      send({type: "probe/success", snapshot: snap, environmentId: id, expectedDigest, epoch, project});
      const applied = getState().snapshots[id];
      return applied === snap;
    } catch (e) {
      if (disposed || isAbortError(e)) return false;
      if (getState().epoch === epoch) {
        const msg = e instanceof EnvironmentHttpError
          ? errorMessage(e, "探测请求被拒绝") : errorMessage(e, "探测请求失败");
        send({type: "probe/failure", environmentId: id, message: msg, epoch});
      }
      return false;
    } finally {
      t.release();
    }
  }

  async function submitDraft(expectedRevision?: number): Promise<boolean> {
    if (disposed) return false;
    const cur = getState();
    const epoch = cur.epoch;
    if (!project) {
      send({type: "register/failure", message: "请先选择项目后再登记环境引用",
        fieldError: {field: "project", reason: "请先选择项目"}, epoch});
      return false;
    }
    const check = validateEnvironmentDraft(project, cur.draft);
    if (!check.ok) {
      send({type: "register/failure", message: check.reason, fieldError: {field: check.field, reason: check.reason}, epoch});
      return false;
    }
    const input = check.input;
    const existing = cur.items.find(i => i.id === input.id);
    const expected = expectedRevision ?? existing?.revision;
    const t = track();
    send({type: "request/start", busy: "register", epoch});
    try {
      const record = await client.register(project, input, {expectedRevision: expected, signal: t.signal});
      if (disposed || getState().epoch !== epoch || getState().project !== project) return false;
      send({type: "register/success", record, epoch});
      return true;
    } catch (e) {
      if (disposed || isAbortError(e)) return false;
      if (getState().epoch === epoch) {
        const fieldError = e instanceof EnvironmentHttpError && e.fieldErrors[0] ? e.fieldErrors[0] : null;
        send({type: "register/failure", message: errorMessage(e, "保存环境引用失败"), fieldError, epoch});
      }
      return false;
    } finally {
      t.release();
    }
  }

  return {
    refresh,
    loadMore,
    select,
    probe,
    setFilterText: value => send({type: "filter/text", value}),
    setTransportFilter: value => send({type: "filter/transport", value}),
    updateDraft: (field, value) => send({type: "draft/change", field, value}),
    setDraftTransport: transport => send({type: "draft/transport", transport}),
    setShowForm: show => send({type: "form/toggle", show}),
    submitDraft,
    dispose: () => {
      disposed = true;
      for (const ac of controllers) ac.abort();
      controllers.clear();
    },
  };
}
