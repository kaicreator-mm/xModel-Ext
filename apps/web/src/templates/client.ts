/**
 * TemplatesClient interface and HTTP adapter for R6 05B.
 *
 * Uses existing 01D/04A/04C routes plus L2 05B template/method/preset persistence
 * routes (see integration contract in index.ts / panel header). Never persists
 * anything from browser localStorage; ChatStore and server stores are canonical.
 */
import {
  isHex64, isObj, isStr, parseChatView, parseEvalSchema, parseGenericList, parseMethodRecord,
  parseMethodSchema, parsePresetRecord, parseProtocolVersion, parseTemplateList, parseTemplateRecord, parseTemplateValidation,
  type ChatView, type Dict, type EvalSchemaView, type FieldIssue, type MethodSchemaView, type TemplateValidationResult,
} from "./types.ts";

export type TemplatesClient = {
  // 01D Chat / DraftRevision (existing routes)
  chatView(projectId: string, sessionId: string, opts?: {signal?: AbortSignal}): Promise<ChatView>;
  chatPost(projectId: string, sessionId: string, input: {intent: string; refs: Dict[]; text: string; request_key: string}, opts?: {signal?: AbortSignal}): Promise<ChatView>;
  chatImport(projectId: string, sessionId: string, input: {intent: string; refs: Dict[]; proposal: Dict; text: string; request_key: string}, opts?: {signal?: AbortSignal}): Promise<ChatView>;
  draftEdit(projectId: string, sessionId: string, input: {expected_revision: number; proposal: Dict}, opts?: {signal?: AbortSignal}): Promise<ChatView>;
  draftConfirm(projectId: string, sessionId: string, input: {expected_revision: number}, opts?: {signal?: AbortSignal}): Promise<ChatView>;
  chatCancel(projectId: string, sessionId: string, requestKey: string, opts?: {signal?: AbortSignal}): Promise<ChatView>;

  // 05A / 05B templates
  validateTemplate(projectId: string, template: Dict, opts?: {signal?: AbortSignal}): Promise<TemplateValidationResult>;
  listTemplates(projectId: string, query?: {cursor?: string; limit?: number; filter?: string; signal?: AbortSignal}): Promise<{items: Dict[]; next: string | null}>;
  getTemplate(projectId: string, templateId: string, opts?: {revision?: number; signal?: AbortSignal}): Promise<Dict>;
  saveTemplate(projectId: string, input: {template: Dict; expected_revision?: number | null}, opts?: {signal?: AbortSignal}): Promise<Dict>;
  r41Preview(projectId: string, opts?: {signal?: AbortSignal}): Promise<Dict>;

  // 04A methods & presets (schema/catalog/presets/source-draft exist; /methods & /presets are R6 revision stores)
  methodCatalog(projectId: string, opts?: {signal?: AbortSignal}): Promise<Dict>;
  methodFormContract(projectId: string, opts?: {signal?: AbortSignal}): Promise<Dict>;
  methodPresets(projectId: string, methodId?: string, opts?: {signal?: AbortSignal}): Promise<{items: Dict[]}>;
  methodSchema(projectId: string, input: {method_revision: Dict | string; preset?: Dict | string | null; overrides?: Dict; context?: Dict}, opts?: {signal?: AbortSignal}): Promise<MethodSchemaView>;
  methodSourceDraft(projectId: string, input: Dict, opts?: {signal?: AbortSignal}): Promise<Dict>;
  listMethods(projectId: string, query?: {cursor?: string; limit?: number; filter?: string; signal?: AbortSignal}): Promise<{items: Dict[]; next: string | null}>;
  getMethod(projectId: string, methodId: string, opts?: {revision?: number; signal?: AbortSignal}): Promise<Dict>;
  saveMethod(projectId: string, input: {method_revision: Dict; expected_revision?: number | null}, opts?: {signal?: AbortSignal}): Promise<Dict>;
  listPresets(projectId: string, query?: {cursor?: string; limit?: number; filter?: string; signal?: AbortSignal}): Promise<{items: Dict[]; next: string | null}>;
  getPreset(projectId: string, presetId: string, opts?: {revision?: number; signal?: AbortSignal}): Promise<Dict>;
  savePreset(projectId: string, input: {preset: Dict; expected_revision?: number | null}, opts?: {signal?: AbortSignal}): Promise<Dict>;

  // 04C evaluation protocols (all routes already exist)
  evalFormContract(projectId: string, opts?: {signal?: AbortSignal}): Promise<Dict>;
  evalSchema(projectId: string, input: {eval_method: Dict; selection_policy?: Dict | null}, opts?: {signal?: AbortSignal}): Promise<EvalSchemaView>;
  evalSourceDraft(projectId: string, input: Dict, opts?: {signal?: AbortSignal}): Promise<Dict>;
  saveEvalProtocol(projectId: string, input: {eval_method: Dict; selection_policy?: Dict | null; protocol_id?: string; revision?: number; expected_revision?: number; title?: string}, opts?: {signal?: AbortSignal}): Promise<Dict>;
  listEvalProtocols(projectId: string, query?: {cursor?: string; limit?: number; signal?: AbortSignal}): Promise<{items: Dict[]; next: string | null}>;
};

export class TemplateHttpError extends Error {
  readonly status: number;
  readonly fieldErrors: FieldIssue[];
  readonly diagnostics: unknown[];
  readonly body: unknown;

  constructor(message: string, status: number, opts?: {fieldErrors?: FieldIssue[]; diagnostics?: unknown[]; body?: unknown}) {
    super(message);
    this.name = "TemplateHttpError";
    this.status = status;
    this.fieldErrors = opts?.fieldErrors ?? [];
    this.diagnostics = opts?.diagnostics ?? [];
    this.body = opts?.body;
  }
}

export function isHttpStatus(err: unknown, status: number): boolean {
  return err instanceof TemplateHttpError && err.status === status;
}

export function extractExpectedCurrent(err: unknown): number | null {
  const text = err instanceof Error ? err.message : String(err ?? "");
  const m = /expected_revision\s+\d+\s*!=\s*current\s+(\d+)/i.exec(text) ?? /current\s+(?:revision\s+)?(\d+)/i.exec(text);
  if (m) {
    const n = Number(m[1]);
    return Number.isInteger(n) && n >= 0 ? n : null;
  }
  return null;
}

function fieldIssuesFrom(raw: unknown): FieldIssue[] {
  if (!Array.isArray(raw)) return [];
  const out: FieldIssue[] = [];
  for (const item of raw) {
    if (!isObj(item)) continue;
    out.push({
      field: typeof item.field === "string" ? item.field : "field",
      reason: typeof item.reason === "string" ? item.reason : String(item.reason ?? ""),
      ...(typeof item.code === "string" ? {code: item.code} : {}),
      ...(item.range !== undefined ? {range: item.range} : {}),
      ...(item.allowed !== undefined ? {allowed: item.allowed} : {}),
    });
  }
  return out;
}

export function createTemplatesClient(fetcher: typeof fetch = fetch, basePath = "/api/v1"): TemplatesClient {
  async function request(path: string, init: RequestInit = {}): Promise<unknown> {
    const method = (init.method ?? "GET").toUpperCase();
    const headers: Record<string, string> = {
      Accept: "application/json",
      ...(method !== "GET" ? {"Content-Type": "application/json"} : {}),
      ...((init.headers as Record<string, string> | undefined) ?? {}),
    };
    const response = await fetcher(basePath + path, {...init, method, headers});
    const contentType = response.headers.get("content-type") ?? "";
    let body: unknown = null;
    if (contentType.toLowerCase().includes("application/json")) {
      body = await response.json();
    } else {
      try {
        body = await response.json();
      } catch {
        throw new TemplateHttpError(`应用服务未返回 JSON (HTTP ${response.status})`, response.status);
      }
    }
    if (!response.ok) {
      const detail = isObj(body) ? body.detail : undefined;
      const fieldErrors = isObj(body) ? fieldIssuesFrom(body.field_errors) : [];
      const diagnostics = isObj(body) && Array.isArray(body.diagnostics) ? body.diagnostics : [];
      const detailText = typeof detail === "string" ? detail
        : fieldErrors.length ? fieldErrors.map(f => `${f.field}: ${f.reason}`).join("；")
        : detail !== undefined ? JSON.stringify(detail) : "请求未通过";
      throw new TemplateHttpError(`HTTP ${response.status}：${detailText}`, response.status, {fieldErrors, diagnostics, body});
    }
    return body;
  }

  function listQuery(query?: {cursor?: string; limit?: number; filter?: string}): string {
    const params = new URLSearchParams();
    if (query?.cursor) params.set("cursor", query.cursor);
    if (query?.limit !== undefined) params.set("limit", String(query.limit));
    if (query?.filter && query.filter.trim()) params.set("filter", query.filter.trim());
    const qs = params.toString();
    return qs ? `?${qs}` : "";
  }

  function assertListProject(items: Dict[], projectId: string, label: string) {
    for (const item of items) {
      if (isStr(item.project_id) && item.project_id !== projectId) {
        throw new Error(`拒绝跨项目${label}列表响应（包含 ${item.project_id}）`);
      }
    }
  }

  const enc = encodeURIComponent;
  const projBase = (p: string) => `/projects/${enc(p)}`;

  return {
    async chatView(projectId, sessionId, opts) {
      const body = await request(`${projBase(projectId)}/chats/${enc(sessionId)}/messages`, {method: "GET", signal: opts?.signal});
      return parseChatView(body, projectId, sessionId);
    },
    async chatPost(projectId, sessionId, input, opts) {
      const body = await request(`${projBase(projectId)}/chats/${enc(sessionId)}/messages`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      });
      return parseChatView(body, projectId, sessionId);
    },
    async chatImport(projectId, sessionId, input, opts) {
      const body = await request(`${projBase(projectId)}/chats/${enc(sessionId)}/import`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      });
      return parseChatView(body, projectId, sessionId);
    },
    async draftEdit(projectId, sessionId, input, opts) {
      const body = await request(`${projBase(projectId)}/drafts/${enc(sessionId)}/edit`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      });
      return parseChatView(body, projectId, sessionId);
    },
    async draftConfirm(projectId, sessionId, input, opts) {
      const body = await request(`${projBase(projectId)}/drafts/${enc(sessionId)}/confirm`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      });
      return parseChatView(body, projectId, sessionId);
    },
    async chatCancel(projectId, sessionId, requestKey, opts) {
      const body = await request(`${projBase(projectId)}/chats/${enc(sessionId)}/requests/${enc(requestKey)}`, {
        method: "DELETE", body: "{}", signal: opts?.signal,
      });
      return parseChatView(body, projectId, sessionId);
    },

    async validateTemplate(projectId, template, opts) {
      try {
        const body = await request(`${projBase(projectId)}/templates/validate`, {
          method: "POST", body: JSON.stringify({template, strict: true}), signal: opts?.signal,
        });
        return parseTemplateValidation(body);
      } catch (err) {
        // Strict validation endpoints may raise HTTP 400/422 with diagnostics/field_errors instead of 200 valid:false.
        if (err instanceof TemplateHttpError && (err.status === 400 || err.status === 422) && (err.diagnostics.length || err.fieldErrors.length)) {
          const diags = err.diagnostics.length
            ? err.diagnostics.map(d => isObj(d) ? {
              node: typeof d.node === "string" ? d.node : null,
              field: typeof d.field === "string" ? d.field : "template",
              code: typeof d.code === "string" ? d.code : "INVALID_TEMPLATE",
              reason: typeof d.reason === "string" ? d.reason : String(d),
              severity: (d.severity === "warning" ? "warning" : "error") as "warning" | "error",
            } : {node: null, field: "template", code: "INVALID_TEMPLATE", reason: String(d), severity: "error" as const})
            : err.fieldErrors.map(f => ({node: null, field: f.field, code: f.code ?? "INVALID_FIELD", reason: f.reason, severity: "error" as const}));
          return {
            valid: false,
            diagnostics: diags,
            errors: diags.filter(d => d.severity === "error"),
            warnings: diags.filter(d => d.severity === "warning"),
            dag: null, order: [], levels: [],
            template_digest: null, template_ref: null, dag_digest: null, graph_digest: null,
            source: "server",
          };
        }
        throw err;
      }
    },
    async listTemplates(projectId, query) {
      const body = await request(`${projBase(projectId)}/templates${listQuery(query)}`, {method: "GET", signal: query?.signal});
      const normalized = isObj(body) && !Array.isArray(body.items) && Array.isArray(body.templates)
        ? {...body, items: body.templates} : body;
      const parsed = parseTemplateList(normalized, projectId);
      return parsed;
    },
    async getTemplate(projectId, templateId, opts) {
      const suffix = opts?.revision !== undefined ? `?revision=${enc(String(opts.revision))}` : "";
      const body = await request(`${projBase(projectId)}/templates/${enc(templateId)}${suffix}`, {method: "GET", signal: opts?.signal});
      return parseTemplateRecord(body, projectId, templateId);
    },
    async saveTemplate(projectId, input, opts) {
      const expectedId = typeof input.template.template_id === "string" ? input.template.template_id : undefined;
      const payload: Dict = {template: input.template};
      if (input.expected_revision !== undefined && input.expected_revision !== null) payload.expected_revision = input.expected_revision;
      const body = await request(`${projBase(projectId)}/templates`, {
        method: "POST", body: JSON.stringify(payload), signal: opts?.signal,
      });
      return parseTemplateRecord(body, projectId, expectedId);
    },
    async r41Preview(projectId, opts) {
      const body = await request(`${projBase(projectId)}/templates/r41-preview`, {method: "GET", signal: opts?.signal});
      if (!isObj(body) || !isObj(body.template)) throw new Error("R41 预览响应缺少 template");
      return body;
    },

    async methodCatalog(projectId, opts) {
      const body = await request(`${projBase(projectId)}/studio/methods`, {method: "GET", signal: opts?.signal});
      if (!isObj(body)) throw new Error("方法目录响应格式不正确");
      return body;
    },
    async methodFormContract(projectId, opts) {
      const body = await request(`${projBase(projectId)}/studio/method-form-contract`, {method: "GET", signal: opts?.signal});
      if (!isObj(body)) throw new Error("方法表单合同响应格式不正确");
      return body;
    },
    async methodPresets(projectId, methodId, opts) {
      const qs = methodId ? `?method_id=${enc(methodId)}` : "";
      const body = await request(`${projBase(projectId)}/studio/method-presets${qs}`, {method: "GET", signal: opts?.signal});
      if (Array.isArray(body)) return {items: body.filter(isObj)};
      if (!isObj(body) || !Array.isArray(body.items)) throw new Error("内置预设响应缺少 items");
      return {items: body.items.filter(isObj)};
    },
    async methodSchema(projectId, input, opts) {
      const payload: Dict = {method_revision: input.method_revision, overrides: input.overrides ?? {}};
      if (input.preset !== undefined && input.preset !== null) payload.preset = input.preset;
      if (input.context) payload.context = input.context;
      const body = await request(`${projBase(projectId)}/studio/methods/schema`, {
        method: "POST", body: JSON.stringify(payload), signal: opts?.signal,
      });
      return parseMethodSchema(body, projectId);
    },
    async methodSourceDraft(projectId, input, opts) {
      const body = await request(`${projBase(projectId)}/studio/methods/source-draft`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      });
      if (!isObj(body) || !isObj(body.proposal)) throw new Error("方法来源草案响应格式不正确");
      return body;
    },
    async listMethods(projectId, query) {
      const body = await request(`${projBase(projectId)}/methods${listQuery(query)}`, {method: "GET", signal: query?.signal});
      const parsed = parseGenericList(body, "方法版本列表");
      assertListProject(parsed.items, projectId, "方法");
      return parsed;
    },
    async getMethod(projectId, methodId, opts) {
      const suffix = opts?.revision !== undefined ? `?revision=${enc(String(opts.revision))}` : "";
      const body = await request(`${projBase(projectId)}/methods/${enc(methodId)}${suffix}`, {method: "GET", signal: opts?.signal});
      return parseMethodRecord(body, projectId, methodId);
    },
    async saveMethod(projectId, input, opts) {
      const mid = typeof input.method_revision.method_id === "string" ? input.method_revision.method_id : undefined;
      const payload: Dict = {method_revision: input.method_revision};
      if (input.expected_revision !== undefined && input.expected_revision !== null) payload.expected_revision = input.expected_revision;
      const body = await request(`${projBase(projectId)}/methods`, {
        method: "POST", body: JSON.stringify(payload), signal: opts?.signal,
      });
      return parseMethodRecord(body, projectId, mid);
    },
    async listPresets(projectId, query) {
      const body = await request(`${projBase(projectId)}/presets${listQuery(query)}`, {method: "GET", signal: query?.signal});
      const parsed = parseGenericList(body, "预设列表");
      assertListProject(parsed.items, projectId, "预设");
      return parsed;
    },
    async getPreset(projectId, presetId, opts) {
      const suffix = opts?.revision !== undefined ? `?revision=${enc(String(opts.revision))}` : "";
      const body = await request(`${projBase(projectId)}/presets/${enc(presetId)}${suffix}`, {method: "GET", signal: opts?.signal});
      return parsePresetRecord(body, projectId, presetId);
    },
    async savePreset(projectId, input, opts) {
      const pid = typeof input.preset.preset_id === "string" ? input.preset.preset_id : undefined;
      const payload: Dict = {preset: input.preset};
      if (input.expected_revision !== undefined && input.expected_revision !== null) payload.expected_revision = input.expected_revision;
      const body = await request(`${projBase(projectId)}/presets`, {
        method: "POST", body: JSON.stringify(payload), signal: opts?.signal,
      });
      return parsePresetRecord(body, projectId, pid);
    },

    async evalFormContract(projectId, opts) {
      const body = await request(`${projBase(projectId)}/studio/eval-form-contract`, {method: "GET", signal: opts?.signal});
      if (!isObj(body)) throw new Error("评测表单合同响应格式不正确");
      return body;
    },
    async evalSchema(projectId, input, opts) {
      const body = await request(`${projBase(projectId)}/studio/eval/schema`, {
        method: "POST",
        body: JSON.stringify({eval_method: input.eval_method, selection_policy: input.selection_policy ?? null}),
        signal: opts?.signal,
      });
      return parseEvalSchema(body, projectId);
    },
    async evalSourceDraft(projectId, input, opts) {
      const body = await request(`${projBase(projectId)}/studio/eval/source-draft`, {
        method: "POST", body: JSON.stringify(input), signal: opts?.signal,
      });
      if (!isObj(body) || !isObj(body.proposal)) throw new Error("评测来源草案响应格式不正确");
      return body;
    },
    async saveEvalProtocol(projectId, input, opts) {
      const payload: Dict = {eval_method: input.eval_method, selection_policy: input.selection_policy ?? null};
      if (input.protocol_id) payload.protocol_id = input.protocol_id;
      if (input.revision !== undefined) payload.revision = input.revision;
      if (input.expected_revision !== undefined) payload.expected_revision = input.expected_revision;
      if (input.title !== undefined) payload.title = input.title;
      const body = await request(`${projBase(projectId)}/studio/eval/protocols`, {
        method: "POST", body: JSON.stringify(payload), signal: opts?.signal,
      });
      const rec = parseProtocolVersion(body, projectId);
      if (!isHex64(rec.protocol_digest)) throw new Error("保存协议响应缺少 protocol_digest");
      return rec;
    },
    async listEvalProtocols(projectId, query) {
      const params = new URLSearchParams();
      if (query?.cursor) params.set("cursor", query.cursor);
      if (query?.limit !== undefined) params.set("limit", String(query.limit));
      const qs = params.toString();
      const body = await request(`${projBase(projectId)}/studio/eval/protocols${qs ? `?${qs}` : ""}`, {method: "GET", signal: query?.signal});
      const parsed = parseGenericList(body, "评测协议列表");
      assertListProject(parsed.items, projectId, "评测协议");
      return parsed;
    },
  };
}

/** Test helper: build a complete client with explicit overrides. Unstubbed methods fail loudly. */
export function stubTemplatesClient(overrides: Partial<TemplatesClient>): TemplatesClient {
  const missing = (name: string) => async () => {
    throw new Error(`stubTemplatesClient: method ${name} not stubbed`);
  };
  const base: Record<string, unknown> = {};
  const names: (keyof TemplatesClient)[] = [
    "chatView", "chatPost", "chatImport", "draftEdit", "draftConfirm", "chatCancel",
    "validateTemplate", "listTemplates", "getTemplate", "saveTemplate", "r41Preview",
    "methodCatalog", "methodFormContract", "methodPresets", "methodSchema", "methodSourceDraft",
    "listMethods", "getMethod", "saveMethod", "listPresets", "getPreset", "savePreset",
    "evalFormContract", "evalSchema", "evalSourceDraft", "saveEvalProtocol", "listEvalProtocols",
  ];
  for (const n of names) base[n] = missing(n);
  return {...base, ...overrides} as unknown as TemplatesClient;
}
