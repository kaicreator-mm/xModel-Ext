/**
 * R6 03B browser exchange HTTP client.
 *
 * Browser never gets a shell, rclone binary path, remote target map, staging root or
 * credentials. It only sends typed intents and logical remote keys to the Host HTTP API.
 * Endpoints follow L2 (/handoffs/preview, /handoffs/accept) under project scope:
 * - POST /api/v1/projects/{pid}/handoffs/prompts
 * - POST /api/v1/projects/{pid}/handoffs/export
 * - POST /api/v1/projects/{pid}/handoffs/preview
 * - POST /api/v1/projects/{pid}/handoffs/{handoffId}/mapping-drafts
 * - POST /api/v1/projects/{pid}/handoffs/accept
 * - GET  /api/v1/projects/{pid}/handoffs/{handoffId}
 * - GET  /api/v1/projects/{pid}/handoffs
 */
import {
  assertSameProject,
  isObj,
  parseAcceptResult,
  parseExportResult,
  parseHandoffDetail,
  parseHandoffSummary,
  parseMappingDraft,
  parsePromptSpec,
} from "./types.ts";
import type {
  AcceptResult, ExportResult, HandoffDetail, HandoffSummary, MappingDraft, PromptSpec,
} from "./types.ts";

export type ConfigurePromptInput = {
  schema: string | Record<string, unknown>;
  direction?: string | null;
  task_description?: string;
  constraints?: string[];
  prompt_template?: string | null;
};

export type ImportPromptInput = {
  prompt_text: string;
  schema: string | Record<string, unknown>;
  direction?: string | null;
  task_description?: string;
};

export type ExportHandoffInput = {
  prompt_spec: PromptSpec;
  confirmed: boolean;
  request_key?: string;
  remote_key?: string;
  name?: string;
  direction?: string | null;
};

export type PreviewReturnInput = {
  handoff_id: string;
  return_dir?: string | null;
  source?: {kind: "rclone"; remote_key: string; relative_path?: string} | null;
  selection?: {files: string[]} | null;
  note_text?: string | null;
  readme_path?: string | null;
  allow_bad_rows?: boolean;
};

export type ReviseMappingInput = {
  mapping: Record<string, string>;
  expected_revision: number;
  selection?: {files: string[]} | null;
  request_key?: string;
  allow_bad_rows?: boolean;
};

export type AcceptReturnInput = {
  manifest_digest: string;
  mapping_revision: number;
  confirmed: boolean;
  request_key: string;
  license?: string | null;
  name?: string | null;
};

export interface ExchangeClient {
  configurePrompt(projectId: string, input: ConfigurePromptInput): Promise<PromptSpec>;
  importPrompt(projectId: string, input: ImportPromptInput): Promise<PromptSpec>;
  exportHandoff(projectId: string, input: ExportHandoffInput): Promise<ExportResult>;
  previewReturn(projectId: string, input: PreviewReturnInput): Promise<MappingDraft>;
  reviseMapping(projectId: string, handoffId: string, input: ReviseMappingInput): Promise<MappingDraft>;
  acceptReturn(projectId: string, handoffId: string, input: AcceptReturnInput): Promise<AcceptResult>;
  getHandoff(projectId: string, handoffId: string): Promise<HandoffDetail>;
  listHandoffs(projectId: string, limit?: number): Promise<HandoffSummary[]>;
}

export class ExchangeHttpError extends Error {
  status: number;
  code: string;
  details: Record<string, unknown>;
  repairPrompt: string | null;

  constructor(message: string, opts: {status: number; code?: string; details?: Record<string, unknown>; repairPrompt?: string | null}) {
    super(message.slice(0, 400));
    this.name = "ExchangeHttpError";
    this.status = opts.status;
    this.code = opts.code || "HTTP_ERROR";
    this.details = opts.details || {};
    this.repairPrompt = opts.repairPrompt ?? null;
  }
}

// Keys that only Host bindings may ever define. Browser requests containing them are rejected.
const FORBIDDEN_BROWSER_KEYS = new Set([
  "shell", "argv", "args", "command", "cmd", "exec", "spawn", "script", "executable", "env",
  "flags", "extraargs", "rclone_config", "remotes", "staging", "de_exchange_dir",
  "password", "passwd", "token", "access_token", "refresh_token", "secret", "credential",
  "credentials", "api_key", "apikey", "private_key", "authorization", "cookie", "client_secret",
]);

const PROJECT_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/;
const LOGICAL_KEY_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$/;

export function assertSafeRelativePath(rel: string, what: string, allowEmpty = false): string {
  if (typeof rel !== "string") throw new Error(`${what} must be a string`);
  if (allowEmpty && rel === "") return rel;
  if (!rel || rel.length > 1024 || rel.includes("\\") || rel.includes(":") || rel.startsWith("/") || /[\x00-\x1f]/.test(rel)) {
    throw new Error(`${what} 不是安全的相对路径`);
  }
  for (const seg of rel.split("/")) {
    if (!seg || seg === "." || seg === ".." || seg.trim() !== seg || seg.endsWith(".")) {
      throw new Error(`${what} 包含越界或非法路径段`);
    }
  }
  return rel;
}

export function assertBrowserSafePayload(value: unknown, where = "payload", depth = 0): void {
  if (depth > 14) throw new Error(`${where} nesting too deep`);
  if (value === null || value === undefined || typeof value === "number" || typeof value === "boolean") return;
  if (typeof value === "string") {
    if (value.includes("\x00")) throw new Error(`${where} contains NUL`);
    if (/-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/.test(value)) {
      throw new Error(`${where} must not contain private keys in browser requests`);
    }
    return;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) assertBrowserSafePayload(value[i], `${where}[${i}]`, depth + 1);
    return;
  }
  if (!isObj(value)) throw new Error(`${where} must be plain JSON`);
  const proto = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) {
    throw new Error(`${where} must not have a custom prototype`);
  }
  for (const [k, v] of Object.entries(value)) {
    const lk = k.toLowerCase();
    if (FORBIDDEN_BROWSER_KEYS.has(lk) || FORBIDDEN_BROWSER_KEYS.has(k)) {
      throw new Error(`浏览器请求禁止携带 Host/凭据/命令字段: ${k}`);
    }
    if (k === "__proto__" || k === "constructor" || k === "prototype") {
      throw new Error(`不安全的字段名: ${k}`);
    }
    assertBrowserSafePayload(v, `${where}.${k}`, depth + 1);
  }
}

export function encodeProjectPath(projectId: string): string {
  if (!PROJECT_ID_RE.test(projectId)) throw new Error("invalid projectId for exchange client");
  return encodeURIComponent(projectId);
}

function encodeId(id: string): string {
  if (typeof id !== "string" || !LOGICAL_KEY_RE.test(id) || id === "__proto__") {
    throw new Error("invalid handoff id");
  }
  return encodeURIComponent(id);
}

function extractError(resBody: unknown, status: number): ExchangeHttpError {
  const top = isObj(resBody) ? resBody : {};
  const detailObj = isObj(top.detail) ? top.detail : null;
  const src = detailObj || top;
  const rawMsg = typeof src.message === "string" ? src.message
    : typeof top.detail === "string" ? top.detail
      : typeof top.message === "string" ? top.message : `请求失败 (HTTP ${status})`;
  const code = typeof src.code === "string" ? src.code
    : typeof src.error_code === "string" ? src.error_code : `HTTP_${status}`;
  const rp = typeof src.repair_prompt === "string" ? src.repair_prompt : null;
  const details = isObj(src.details) ? src.details : src;
  return new ExchangeHttpError(rawMsg, {status, code, details, repairPrompt: rp});
}

export function createExchangeHttpClient(fetchImpl?: typeof fetch, basePrefix = "/api/v1"): ExchangeClient {
  const f: typeof fetch | undefined = fetchImpl ?? (typeof fetch === "function" ? fetch.bind(globalThis) : undefined);

  async function call(projectId: string, pathSuffix: string, method: "GET" | "POST", body?: Record<string, unknown>): Promise<unknown> {
    if (!f) throw new Error("fetch implementation is required");
    if (body !== undefined) assertBrowserSafePayload(body, "body");
    const url = `${basePrefix.replace(/\/+$/, "")}/projects/${encodeProjectPath(projectId)}${pathSuffix}`;
    let resp: Awaited<ReturnType<typeof fetch>>;
    try {
      resp = await f(url, {
        method,
        headers: body !== undefined ? {"Content-Type": "application/json", Accept: "application/json"} : {Accept: "application/json"},
        body: body !== undefined ? JSON.stringify(body) : undefined,
        credentials: "same-origin",
      });
    } catch (e) {
      throw new ExchangeHttpError(`无法连接工作台服务: ${e instanceof Error ? e.name : "network"}`, {
        status: 0, code: "NETWORK_UNAVAILABLE",
      });
    }
    let parsed: unknown = null;
    try {
      parsed = await resp.json();
    } catch {
      parsed = null;
    }
    if (!resp.ok) throw extractError(parsed, resp.status);
    return parsed;
  }

  return {
    async configurePrompt(projectId, input) {
      const body = {
        mode: "configure",
        schema: input.schema,
        direction: input.direction ?? null,
        task_description: input.task_description ?? "",
        constraints: input.constraints ?? [],
        prompt_template: input.prompt_template ?? null,
      };
      return parsePromptSpec(await call(projectId, "/handoffs/prompts", "POST", body));
    },
    async importPrompt(projectId, input) {
      const body = {
        mode: "import",
        prompt_text: input.prompt_text,
        schema: input.schema,
        direction: input.direction ?? null,
        task_description: input.task_description ?? "",
      };
      return parsePromptSpec(await call(projectId, "/handoffs/prompts", "POST", body));
    },
    async exportHandoff(projectId, input) {
      // Never accept client overrides of Host rclone bindings; remote_key is a logical key only.
      if (input.remote_key !== undefined && !LOGICAL_KEY_RE.test(input.remote_key)) {
        throw new Error("remote_key must be a logical key, not an alias/path/URL");
      }
      const body: Record<string, unknown> = {
        prompt_spec: input.prompt_spec,
        confirmed: input.confirmed,
      };
      if (input.request_key !== undefined) body.request_key = input.request_key;
      if (input.remote_key !== undefined) body.remote_key = input.remote_key;
      if (input.name !== undefined) body.name = input.name;
      if (input.direction !== undefined) body.direction = input.direction;
      const out = parseExportResult(await call(projectId, "/handoffs/export", "POST", body));
      assertSameProject(projectId, out.project_id, "exportHandoff");
      return out;
    },
    async previewReturn(projectId, input) {
      encodeId(input.handoff_id);
      if (input.source) {
        if (input.source.kind !== "rclone" || !LOGICAL_KEY_RE.test(input.source.remote_key)) {
          throw new Error("invalid rclone source remote_key");
        }
        assertSafeRelativePath(input.source.relative_path ?? "", "source.relative_path", true);
      }
      if (input.selection && input.selection.files) {
        for (const f of input.selection.files) assertSafeRelativePath(f, "selection.files[]");
      }
      if (input.readme_path) assertSafeRelativePath(input.readme_path, "readme_path");
      const body: Record<string, unknown> = {handoff_id: input.handoff_id};
      if (input.return_dir !== undefined && input.return_dir !== null) {
        if (typeof input.return_dir !== "string" || input.return_dir.length > 1024 || /[\x00\r\n]/.test(input.return_dir)) {
          throw new Error("invalid return_dir string");
        }
        body.return_dir = input.return_dir;
      }
      if (input.source !== undefined) body.source = input.source;
      if (input.selection !== undefined) body.selection = input.selection;
      if (input.note_text !== undefined) body.note_text = input.note_text;
      if (input.readme_path !== undefined) body.readme_path = input.readme_path;
      if (input.allow_bad_rows !== undefined) body.allow_bad_rows = input.allow_bad_rows;
      const out = parseMappingDraft(await call(projectId, "/handoffs/preview", "POST", body));
      assertSameProject(projectId, out.project_id, "previewReturn");
      if (out.handoff_id !== input.handoff_id) throw new Error("返回草案 handoff_id 与请求不一致");
      return out;
    },
    async reviseMapping(projectId, handoffId, input) {
      encodeId(handoffId);
      for (const f of input.selection?.files ?? []) assertSafeRelativePath(f, "selection.files[]");
      const body: Record<string, unknown> = {
        mapping: input.mapping,
        expected_revision: input.expected_revision,
      };
      if (input.selection !== undefined) body.selection = input.selection;
      if (input.request_key !== undefined) body.request_key = input.request_key;
      if (input.allow_bad_rows !== undefined) body.allow_bad_rows = input.allow_bad_rows;
      const out = parseMappingDraft(
        await call(projectId, `/handoffs/${encodeId(handoffId)}/mapping-drafts`, "POST", body));
      assertSameProject(projectId, out.project_id, "reviseMapping");
      if (out.handoff_id !== handoffId) throw new Error("返回草案 handoff_id 与请求不一致");
      return out;
    },
    async acceptReturn(projectId, handoffId, input) {
      encodeId(handoffId);
      if (input.confirmed !== true) throw new Error("接收前必须显式确认");
      const body: Record<string, unknown> = {
        handoff_id: handoffId,
        manifest_digest: input.manifest_digest,
        mapping_revision: input.mapping_revision,
        confirmed: input.confirmed,
        request_key: input.request_key,
      };
      if (input.license !== undefined) body.license = input.license;
      if (input.name !== undefined) body.name = input.name;
      const out = parseAcceptResult(await call(projectId, "/handoffs/accept", "POST", body));
      assertSameProject(projectId, out.project_id, "acceptReturn");
      if (out.handoff_id !== handoffId) throw new Error("接收回执 handoff_id 与请求不一致");
      return out;
    },
    async getHandoff(projectId, handoffId) {
      encodeId(handoffId);
      const out = parseHandoffDetail(
        await call(projectId, `/handoffs/${encodeId(handoffId)}`, "GET"), "handoff");
      assertSameProject(projectId, out.project_id, "getHandoff");
      return out;
    },
    async listHandoffs(projectId, limit = 50) {
      const lim = Number.isSafeInteger(limit) && limit >= 1 && limit <= 200 ? limit : 50;
      const raw = await call(projectId, `/handoffs?limit=${lim}`, "GET");
      const arr = Array.isArray(raw) ? raw : (isObj(raw) && Array.isArray(raw.items) ? raw.items : null);
      if (!arr) throw new Error("handoff list response must contain items array");
      return arr.map((x, i) => {
        const h = parseHandoffSummary(x, `items[${i}]`);
        assertSameProject(projectId, h.project_id, "listHandoffs");
        return h;
      });
    },
  };
}
