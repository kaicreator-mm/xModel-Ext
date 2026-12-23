/**
 * R4.5 T05A Studio configuration panel component + strict client tests.
 *
 * IMPORTANT: EVERY response in this file is an explicitly labeled MOCKED RESPONSE.
 * No live FastAPI service, model, teacher route, GPU or lifecycle run is invoked or claimed.
 * Component flows run the real StudioConfigView / reducer / controller and real toolClient
 * HTTP contract validation against mock fetchers returning labeled MOCKED RESPONSE bodies.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import type {ReactElement} from "react";
import {createRequire} from "node:module";
import {
  toolClient,StudioHttpError,parseStudioTemplateList,parseStudioTemplateResolution,parseStudioPlanPreflight,
} from "../../../apps/web/src/api.ts";
import type {ToolClient,StudioTemplateSummary,StudioFieldError,StudioPlanPreflight} from "../../../apps/web/src/api.ts";
import {StudioConfigPanel,StudioConfigView,studioConfigInitialState,studioConfigReducer,createStudioConfigController,studioPreflightReasons,type StudioConfigState,type StudioConfigAction,type StudioConfigActions} from "../../../apps/web/src/StudioPanels.tsx";
import {ToolWorkspace} from "../../../apps/web/src/ToolWorkspace.tsx";

// Resolve react-dom from apps/web/node_modules (dependencies are installed per app, not at repo root).
const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const MOCK_BANNER = "MOCKED RESPONSE — 明确标注的模拟响应，非真实服务/浏览器/GPU 证据";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const PROJECT = "p1";
const EDITABLE = ["rank", "learning_rate", "max_steps"];

type Dict = Record<string, unknown>;
type StudioTools = Pick<ToolClient, "studioTemplates" | "studioResolveTemplate" | "studioPlanPreflight">;

const PRESETS: Record<string, {version: string; title: string; defaults: Dict}> = {
  "teacher-assisted-lora": {version: "1.1.0", title: "教师辅助领域 LoRA 特化", defaults: {rank: 8, learning_rate: 0.0001, max_steps: 4, max_new_tokens: 4}},
  "compact-lora-sft": {version: "2.0.0", title: "紧凑 LoRA SFT 预设", defaults: {rank: 4, learning_rate: 0.0002, max_steps: 6, max_new_tokens: 4}},
};
const VERSION_DEFAULTS: Record<string, Dict> = {
  "teacher-assisted-lora@1.2.0": {rank: 12, learning_rate: 0.0003, max_steps: 10, max_new_tokens: 4},
};
// Exact native bounds from method_pool.NATIVE_TRAINING_LIMITS intersected with builtin recipe ranges
// (describe_template -> native_editable_specs.range):
// rank 1..64 integer, learning_rate exclusiveMinimum 0 & maximum 1.0 (no inclusive minimum), max_steps 1..1000000.
const RANGES: Record<string, Dict> = {
  rank: {type: "integer", minimum: 1, maximum: 64},
  learning_rate: {type: "number", exclusiveMinimum: 0, maximum: 1.0},
  max_steps: {type: "integer", minimum: 1, maximum: 1000000},
};
const READ_ONLY_KEYS = ["alpha", "lora_dropout", "max_new_tokens", "target_modules"];

// --- MOCKED RESPONSE builders (never live backend payloads) ---
function mockTemplateSummaries(): StudioTemplateSummary[] {
  return Object.entries(PRESETS).map(([id, p]) => ({
    template_id: id, version: p.version, title: p.title, recipe_id: id, recipe_revision: p.version,
    recipe_digest: sha("recipe:" + id), method_id: "lora_sft", training_objective: "sft", adaptation_method: "lora",
    method_family: "fine_tuning", editable_parameters: [...EDITABLE], runnable: false, training_authorized: false,
  }));
}
function mockTemplateList(summaries = mockTemplateSummaries()): Dict {
  return {scope: "STUDIO_TEMPLATES", templates: summaries, catalog_digest: sha("catalog:" + JSON.stringify(summaries)), runnable: false, training_authorized: false};
}
function presetDefaults(templateId: string, version?: string): Dict {
  if (version && VERSION_DEFAULTS[templateId + "@" + version]) return {...VERSION_DEFAULTS[templateId + "@" + version]};
  const p = PRESETS[templateId] ?? PRESETS["teacher-assisted-lora"];
  return {...p.defaults};
}
function versionFor(templateId: string, requested?: string | null): string {
  if (requested) return requested;
  return PRESETS[templateId]?.version ?? "1.1.0";
}
function validateOverridesMock(overrides: Dict): StudioFieldError[] {
  const errors: StudioFieldError[] = [];
  for (const key of Object.keys(overrides).sort()) {
    const v = overrides[key];
    if (!EDITABLE.includes(key) && !READ_ONLY_KEYS.includes(key)) {
      errors.push({field: key, reason: "unknown parameter override", code: "UNKNOWN_PARAMETER", range: null, allowed: [...EDITABLE]} as StudioFieldError);
      continue;
    }
    if (READ_ONLY_KEYS.includes(key)) {
      errors.push({field: key, reason: "parameter is read-only for template overrides", code: "READ_ONLY_PARAMETER", range: RANGES[key] ?? null, allowed: [...EDITABLE]} as StudioFieldError);
      continue;
    }
    const rng = RANGES[key];
    if (typeof v !== "number" || !Number.isFinite(v) || ((rng.type === "integer") && !Number.isInteger(v))) {
      errors.push({field: key, reason: "wrong parameter type", code: "INVALID_PARAMETER_TYPE", range: rng} as StudioFieldError);
      continue;
    }
    const below = (typeof rng.minimum === "number" && v < rng.minimum) || (typeof rng.exclusiveMinimum === "number" && v <= rng.exclusiveMinimum);
    const above = typeof rng.maximum === "number" && v > rng.maximum;
    if (below || above) {
      errors.push({field: key, reason: "parameter out of range", code: "PARAMETER_OUT_OF_RANGE", range: rng} as StudioFieldError);
    }
  }
  return errors;
}
function mockSnapshotBody(input: {template_id: string; version?: string; overrides: Dict; model_ref?: unknown; data_refs?: unknown}, extra: Dict = {}): Dict {
  const defaults = presetDefaults(input.template_id, input.version);
  const version = versionFor(input.template_id, input.version);
  const parameters: Dict = {...defaults, ...input.overrides};
  const before: Dict = {...defaults};
  const sources: Record<string, string> = {};
  const changes: Dict[] = [];
  for (const k of Object.keys(parameters).sort()) {
    sources[k] = k in input.overrides ? "override" : `recipe.parameters.${k}.default`;
    if (!Object.is(before[k], parameters[k])) changes.push({field: k, before: before[k], after: parameters[k], source: sources[k]});
  }
  const readOnly: Record<string, Dict> = {
    alpha: {field: "alpha", value: 2 * Number(parameters.rank), default: 16, read_only: true, editable: false, range: {type: "integer"}, source: "method_pool.lora_unwired_parameters.alpha", reason: "unwired_in_recipe_no_native_stage_binding"},
    lora_dropout: {field: "lora_dropout", value: 0, default: 0, read_only: true, editable: false, range: {type: "number", minimum: 0, maximum: 1}, source: "method_pool.parameter_spec('lora_sft').lora_dropout", reason: "unwired"},
    max_new_tokens: {field: "max_new_tokens", value: parameters.max_new_tokens, default: 4, read_only: true, editable: false, range: {type: "integer", minimum: 1}, source: "recipe.parameters.max_new_tokens.default", reason: "native_wired_but_outside_t01_editable_allowlist"},
  };
  const unwired: Record<string, Dict> = {
    alpha: {field: "alpha", value: 2 * Number(parameters.rank), default: 16, read_only: true, source: "native adapter rule lora_alpha=2*rank"},
    lora_dropout: {field: "lora_dropout", value: 0, default: 0, read_only: true, source: "method_pool.parameter_spec('lora_sft').lora_dropout"},
  };
  const nativeSpecs: Record<string, Dict> = Object.fromEntries(EDITABLE.map(k => [k, {
    ...RANGES[k], field: k, default: defaults[k], value: parameters[k], range: {...RANGES[k]},
    editable: true, read_only: false, native_wired: true, default_source: `recipe.parameters.${k}.default`,
  }]));
  const body: Dict = {
    snapshot_version: "studio-templates-v1", template_format_version: "studio-templates-v1",
    template_id: input.template_id, base_template_id: input.template_id, version,
    source_template_version: version, title: PRESETS[input.template_id]?.title ?? input.template_id,
    recipe_id: input.template_id, recipe_revision: version, revision: version,
    recipe_digest: sha("recipe:" + input.template_id + "@" + version),
    training_objective: "sft", adaptation_method: "lora", method_id: "lora_sft", method_family: "fine_tuning",
    editable_parameters: [...EDITABLE], native_editable_specs: nativeSpecs,
    read_only_parameters: readOnly, unwired_parameters: unwired,
    parameters, resolved_parameters: parameters, overrides: {...input.overrides}, base_overrides: {},
    sources, diff: {before, after: parameters, changes, changed_fields: changes.map(c => c.field), added: {}, removed: {}, preserved: {}, complete: true},
    stage_candidates: {
      distillation: [{method_id: "response_kd", state: "CANDIDATE_ONLY", runnable: false}],
      pruning: [{method_id: "layer_prune", state: "CANDIDATE_ONLY", runnable: false}],
      quantization: [{method_id: "rtn", state: "CANDIDATE_ONLY", runnable: false}],
    },
    resource_bindings: {model_ref: input.model_ref ?? null, data_refs: input.data_refs ?? null},
    config_valid: true, execution_contract: "RecipeDefinition", runnable: false, training_authorized: false,
    run_block_reason: "PREFLIGHT_AND_EXECUTION_ADMISSION_REQUIRED",
    ...extra,
  };
  return {...body, snapshot_digest: sha("snapshot:" + JSON.stringify({...body, snapshot_digest: undefined}))};
}
function mockPreflightBody(snapshot: Dict, overrides: Dict, extra: Dict = {}): Dict {
  const fieldErrors = validateOverridesMock(overrides);
  const state = fieldErrors.length ? "HOLD" : "PLANNABLE";
  const resources: Dict = extra.resources !== undefined ? extra.resources as Dict : {
    estimated: {estimated_vram_bytes: 12_884_901_888, estimated_ram_bytes: 4_294_967_296, estimated_disk_bytes: 6_000_000_000, basis: "ANALYTIC_ESTIMATE"},
    measured: {kind: "MEASURED_OBSERVATION", available_ram_bytes: 16_000_000_000, free_vram_bytes: 15_500_000_000, measured_peak_vram_bytes: null},
  };
  return {
    scope: "STUDIO_PLAN_PREFLIGHT",
    state, plannable: state === "PLANNABLE", plan_digest: sha("plan:" + String(snapshot.snapshot_digest) + ":" + JSON.stringify(overrides)),
    fields: {
      template_id: {field: "template_id", state: "PASS", ok: true, reasons: [], notes: [], reason: "", correction: null, suggestion: null, blocking: false},
      model_ref: {field: "model_ref", state: "PASS", ok: true, reasons: [], notes: [], reason: "", correction: null, suggestion: null, blocking: false},
      // Mirrors real T02B non-blocking UNKNOWN field shape (empty reason, explanatory note only).
      "memory.vram": {field: "memory.vram", state: "UNKNOWN", ok: false, reasons: [], notes: ["VRAM_FREE_OR_ESTIMATE_UNKNOWN"], reason: "", correction: null, suggestion: null, blocking: false},
      environment: {field: "environment", state: state === "PLANNABLE" ? "PASS" : "HOLD", ok: state === "PLANNABLE", reasons: state === "PLANNABLE" ? [] : ["环境或参数存在阻断"], reason: state === "PLANNABLE" ? "" : "环境或参数存在阻断", correction: state === "PLANNABLE" ? null : "修正字段错误后重新预检", suggestion: state === "PLANNABLE" ? null : "修正字段错误后重新预检", blocking: state !== "PLANNABLE"},
    },
    reasons: fieldErrors.map(e => e.code ?? "INVALID_PARAMETER"),
    field_errors: fieldErrors,
    environment: {
      source: "MOCKED_RESPONSE_ENVIRONMENT", python_version: "3.12.7", torch_version: "2.5.1", torch_cuda_version: "12.4",
      cuda_available: true, device: {name: "Mock Tesla V100-PCIE-16GB (MOCKED RESPONSE)", capability: [7, 0]}, environment_digest: sha("env"),
      dependency_matrix: {packages: {}},
    },
    resources,
    bindings: {model_ref: snapshot.resource_bindings && (snapshot.resource_bindings as Dict).model_ref || null, data_refs: snapshot.resource_bindings ? (snapshot.resource_bindings as Dict).data_refs : null},
    preflight_digest: sha("preflight:" + String(snapshot.snapshot_digest) + ":" + JSON.stringify(extra) + ":" + JSON.stringify(overrides)),
    runnable: false, verified_runnable: false, training_authorized: false,
    snapshot_digest: snapshot.snapshot_digest, template_id: snapshot.template_id, version: snapshot.version,
    ...extra,
  };
}
type MockService = {
  fetcher: typeof fetch;
  calls: {url: string; method: string; body: any}[];
};
function makeMockService(hooks: {
  templates?: Dict;
  onResolve?: (body: any) => Response | Promise<Response> | null | undefined;
  onPreflight?: (body: any) => Response | Promise<Response> | null | undefined;
} = {}): MockService {
  const calls: MockService["calls"] = [];
  const fetcher: typeof fetch = async (input, init) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const body = typeof init?.body === "string" ? JSON.parse(init.body) : undefined;
    calls.push({url, method, body});
    // MOCKED RESPONSE router: reject any non-Studio-config endpoint (e.g. teacher calls) outright.
    assert.match(url, /\/api\/v1\/projects\/[^/]+\/studio\/(templates|templates\/resolve|plan-preflight)$/, MOCK_BANNER + " unexpected non-config endpoint called: " + url);
    if (method === "GET" && url.endsWith("/studio/templates")) {
      return Response.json(hooks.templates ?? mockTemplateList());
    }
    if (method === "POST" && url.endsWith("/studio/templates/resolve")) {
      const custom = hooks.onResolve ? await hooks.onResolve(body) : undefined;
      if (custom) return custom;
      const unknownPreset = !PRESETS[body.template_id] && !(body.template_id === "teacher-assisted-lora");
      if (unknownPreset) return Response.json({detail: "unknown template", field_errors: [{field: "template_id", reason: "unknown template", code: "UNKNOWN_TEMPLATE", range: null, allowed: Object.keys(PRESETS)}]}, {status: 400});
      const errors = validateOverridesMock(body.overrides ?? {});
      if (errors.length) return Response.json({detail: "模板参数解析未通过", field_errors: errors, runnable: false, training_authorized: false}, {status: 400});
      return Response.json({scope: "STUDIO_TEMPLATE_RESOLUTION", ...mockSnapshotBody(body)});
    }
    if (method === "POST" && url.endsWith("/studio/plan-preflight")) {
      const custom = hooks.onPreflight ? await hooks.onPreflight(body) : undefined;
      if (custom) return custom;
      const snap = mockSnapshotBody(body);
      return Response.json(mockPreflightBody(snap, body.overrides ?? {}, {preflight_digest: sha("pf:" + body.expected_snapshot_digest + ":" + JSON.stringify(body.overrides))}));
    }
    throw new Error(MOCK_BANNER + " unhandled mock route " + method + " " + url);
  };
  return {fetcher, calls};
}

// --- Minimal element-tree helpers for StudioConfigView (pure hook-free view) ---
type TreeEl = {type: unknown; props: Record<string, any>};
function collect(node: unknown, out: TreeEl[] = []): TreeEl[] {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { for (const child of node) collect(child, out); return out; }
  const el = node as TreeEl;
  if (el.props && typeof el.props === "object") {
    out.push(el);
    collect(el.props.children, out);
  }
  return out;
}
function byAria(tree: unknown, label: string): TreeEl {
  const el = collect(tree).find(e => e.props["aria-label"] === label);
  assert.ok(el, `element aria-label="${label}" must exist in StudioConfigView`);
  return el!;
}
function byTextAction(tree: unknown, label: string): TreeEl {
  const el = collect(tree).find(e => e.props.children === label && (typeof e.props.onClick === "function" || e.props.disabled !== undefined));
  assert.ok(el, `action element "${label}" must exist in StudioConfigView`);
  return el!;
}
function inputByAria(tree: unknown, label: string): TreeEl {
  return byAria(tree, label);
}
function selectByAria(tree: unknown, label: string): TreeEl {
  return byAria(tree, label);
}
function harness(project = PROJECT, tools?: StudioTools) {
  let state: StudioConfigState = studioConfigInitialState(project);
  const dispatch = (a: StudioConfigAction) => { state = studioConfigReducer(state, a); };
  const controller = tools ? createStudioConfigController({project, tools, getState: () => state, dispatch}) : null;
  return {
    get state() { return state; },
    controller: controller!,
    actions() { return controller as unknown as StudioConfigActions; },
    view(actions: StudioConfigActions = controller as unknown as StudioConfigActions) {
      return StudioConfigView({state, actions, disabled: false}) as ReactElement;
    },
    html() {
      return renderToStaticMarkup(<StudioConfigView state={state} actions={controller as unknown as StudioConfigActions} disabled={false}/>);
    },
  };
}
function formInputEvent(value: string) {
  return {target: {value}} as any;
}

// =============================================================================
// Tests below ALL use explicitly labeled MOCKED RESPONSE fixtures.
// =============================================================================

test("[MOCKED RESPONSE] cold start: no-teacher StudioConfigPanel SSR and cold start state are non-runnable", async () => {
  const svc = makeMockService();
  const client = toolClient(svc.fetcher);
  // Pure SSR of the hook container (useEffect does not fire in renderToStaticMarkup): true initial cold start.
  const initialHtml = renderToStaticMarkup(<StudioConfigPanel project={PROJECT} tools={client}/>);
  assert.match(initialHtml, /Studio 配置面板 · 模板解析与计划预检/);
  assert.match(initialHtml, /无教师冷启动/);
  assert.match(initialHtml, /尚未解析（冷启动）/);
  assert.equal(svc.calls.length, 0, "SSR cold start triggers no network or teacher calls");

  const h = harness(PROJECT, client);
  assert.equal(h.state.resolution, null);
  assert.equal(h.state.preflight, null);
  // Preflight cannot run before resolution exists.
  assert.equal(byTextAction(h.view(), "运行配置预检").props.disabled, true);
  assert.equal(await h.controller.preflight(), false);
  assert.equal(svc.calls.filter(c => c.url.endsWith("/plan-preflight")).length, 0);

  await h.controller.loadTemplates(true);
  assert.equal(h.state.templatesLoaded, true);
  assert.equal(h.state.templateId, "teacher-assisted-lora");
  assert.equal(h.state.version, "1.1.0");
  assert.ok(h.state.resolution, "cold start auto-resolves selected template defaults");
  assert.deepEqual(h.state.overrides, {}, "untouched preset defaults are not sent as user overrides");
  assert.equal(h.state.preflight, null, "cold start does not implicitly preflight or run");
  assert.ok(svc.calls.some(c => c.method === "GET" && c.url.endsWith("/studio/templates")));
  assert.ok(svc.calls.some(c => c.method === "POST" && c.url.endsWith("/studio/templates/resolve")));
  assert.equal(svc.calls.some(c => /teacher|experience-advice|proposal|engineering-fixture/.test(c.url)), false, MOCK_BANNER + ": no teacher/engineering run endpoints touched");

  const tree = h.view();
  assert.equal(inputByAria(tree, "rank").props.value, 8);
  assert.equal(inputByAria(tree, "learning_rate").props.value, 0.0001);
  assert.equal(inputByAria(tree, "max_steps").props.value, 4);
  assert.equal(byTextAction(tree, "运行配置预检").props.disabled, false);
  assert.equal(byAria(tree, "Studio 启动训练").props.disabled, true, "run stays disabled in cold start");
  const html = h.html();
  assert.match(html, /只读专家参数与来源/);
  assert.match(html, /alpha/);
  assert.match(html, /method_pool\.parameter_spec|lora_unwired_parameters/);
  assert.match(html, /value="8"/);
});

test("[MOCKED RESPONSE] preset and version switching plus parameter edit update diff, sources and read-only values", async () => {
  const svc = makeMockService();
  const client = toolClient(svc.fetcher);
  const h = harness(PROJECT, client);
  await h.controller.loadTemplates(true);

  // Switch preset via the real Select onChange prop.
  const presetSelect = selectByAria(h.view(), "Studio 训练模板");
  await presetSelect.props.onChange("compact-lora-sft");
  assert.equal(h.state.templateId, "compact-lora-sft");
  assert.equal(h.state.version, "2.0.0");
  assert.deepEqual(h.state.overrides, {});
  assert.equal(h.state.resolution?.parameters.rank, 4);
  assert.equal(h.state.resolution?.parameters.max_steps, 6);
  const resolveCallForPreset = svc.calls.filter(c => c.url.endsWith("/resolve")).at(-1)!;
  assert.equal(resolveCallForPreset.body.template_id, "compact-lora-sft");
  assert.equal(resolveCallForPreset.body.version, "2.0.0");
  assert.deepEqual(resolveCallForPreset.body.overrides, {});

  // Switch version on original preset via version Select onChange.
  await h.controller.selectTemplate("teacher-assisted-lora");
  const versionSelect = selectByAria(h.view(), "Studio 模板版本");
  await versionSelect.props.onChange("1.2.0");
  assert.equal(h.state.version, "1.2.0");
  assert.equal(h.state.resolution?.version, "1.2.0");
  assert.equal(h.state.resolution?.parameters.rank, 12);

  // Edit rank via the real InputNumber onChange prop, then resolve and preflight via button onClick props.
  const rankInput = inputByAria(h.view(), "rank");
  rankInput.props.onChange(16);
  assert.equal(h.state.overrides.rank, 16);
  assert.equal(h.state.resolution, null, "editing rank invalidates resolution");
  await byTextAction(h.view(), "解析配置").props.onClick();
  assert.ok(h.state.resolution);
  assert.equal(h.state.resolution!.parameters.rank, 16);
  assert.equal(h.state.resolution!.sources.rank, "override");
  assert.match(h.state.resolution!.sources.learning_rate, /default/);
  assert.deepEqual(h.state.resolution!.diff.changed_fields, ["rank"]);
  const htmlAfterDiff = h.html();
  assert.match(htmlAfterDiff, /解析前/);
  assert.match(htmlAfterDiff, /解析后/);
  assert.match(htmlAfterDiff, /override/);
  // Derived read-only alpha = 2*rank reflected from unwired_parameters and source shown.
  assert.match(htmlAfterDiff, /只读专家参数与来源/);
  assert.match(htmlAfterDiff, /native adapter rule lora_alpha=2\*rank|lora_unwired_parameters/);

  await byTextAction(h.view(), "运行配置预检").props.onClick();
  assert.equal(h.state.preflight?.state, "PLANNABLE");
  assert.equal(h.state.preflight?.plannable, true);
  const preflightHtml = h.html();
  assert.match(preflightHtml, /PLANNABLE ≠ 可运行/);
  assert.match(preflightHtml, /估算资源（Estimated，非实测）/);
  assert.match(preflightHtml, /实测资源（Measured，瞬时观测）/);
  assert.match(preflightHtml, /12,884,901,888|12884901888/);
  assert.match(preflightHtml, /MOCKED_RESPONSE_ENVIRONMENT/);
  // Run button stays strictly disabled even with PLANNABLE preflight.
  const runButton = byAria(h.view(), "Studio 启动训练");
  assert.equal(runButton.props.disabled, true);
  assert.equal(byTextAction(h.view(), "运行配置预检").props.disabled, false);
  // Default mock includes a non-blocking UNKNOWN field with empty reason: never show blank blockers on PLANNABLE.
  assert.deepEqual(studioPreflightReasons(h.state.preflight as unknown as StudioPlanPreflight), []);
  assert.doesNotMatch(preflightHtml, /预检原因与阻断明细/);
  assert.doesNotMatch(preflightHtml, /memory\.vram:/);
  assert.equal(svc.calls.some(c => c.url.includes("/engineering-fixture")), false);
});

test("[MOCKED RESPONSE] unknown and read-only fields surface field/range errors and preserve user input", async () => {
  const svc = makeMockService();
  const client = toolClient(svc.fetcher);
  const h = harness(PROJECT, client);
  await h.controller.loadTemplates(true);
  await h.controller.resolve();

  // Submit an unknown field via the extra overrides JSON control.
  const unknownJson = '{"not_a_param":1,"alpha":32}';
  const textarea = collect(h.view()).find(e => e.props["aria-label"] === "Studio 附加覆盖 JSON")!;
  assert.ok(textarea, "extra overrides JSON control exists");
  textarea.props.onChange(formInputEvent(unknownJson));
  assert.equal(h.state.extraOverridesText, unknownJson, "input preserved immediately after edit");
  assert.equal(h.state.resolution, null, "old resolution invalidated on extra override edit");

  const ok = await h.controller.resolve();
  assert.equal(ok, false);
  assert.equal(h.state.resolution, null);
  assert.equal(h.state.preflight, null);
  assert.equal(h.state.extraOverridesText, unknownJson, "input preserved after server rejection");
  const fields = h.state.fieldErrors.map(e => e.field);
  assert.deepEqual(fields, ["alpha", "not_a_param"]);
  const html = h.html();
  assert.match(html, /data-error-field="not_a_param"/);
  assert.match(html, /UNKNOWN_PARAMETER/);
  assert.match(html, /data-error-field="alpha"/);
  assert.match(html, /READ_ONLY_PARAMETER/);
  assert.match(html, /允许字段\/值：[^<）]*rank[^<）]*learning_rate/);
  assert.equal(inputByAria(h.view(), "rank").props.value, 8, "untouched field keeps its last resolved value while resolution is invalidated");
  assert.equal(byTextAction(h.view(), "运行配置预检").props.disabled, true);
});

test("[MOCKED RESPONSE] out-of-range and wrong-type fields highlight the exact parameter and range while preserving input", async () => {
  const svc = makeMockService();
  const client = toolClient(svc.fetcher);
  const h = harness(PROJECT, client);
  await h.controller.loadTemplates(true);
  await h.controller.resolve();
  await h.controller.preflight();
  assert.ok(h.state.preflight);

  for (const [field, badValue] of [["rank", 999], ["rank", 0], ["learning_rate", 0], ["learning_rate", -0.001], ["learning_rate", 1.5], ["max_steps", 0], ["max_steps", 1000001]] as const) {
    inputByAria(h.view(), field).props.onChange(badValue);
    assert.equal(inputByAria(h.view(), field).props.value, badValue, `${field} input preserves out-of-range typed value`);
    assert.equal(h.state.resolution, null);
    assert.equal(h.state.preflight, null);
    const ok = await h.controller.resolve();
    assert.equal(ok, false);
    const fe = h.state.fieldErrors.find(e => e.field === field && e.code === "PARAMETER_OUT_OF_RANGE");
    assert.ok(fe, `field error returned for ${field}=${badValue}`);
    assert.deepEqual(fe!.range, RANGES[field], "range metadata matches real native training bounds");
    assert.equal(inputByAria(h.view(), field).props.value, badValue, "input STILL preserved after failed resolve");
    const html = h.html();
    assert.ok(html.includes(`data-field-error="${field}"`), `inline error element for ${field}`);
    assert.ok(html.includes("PARAMETER_OUT_OF_RANGE"));
    if (field === "learning_rate") {
      assert.match(html, /下限 (&gt;|>) 0/);
      assert.match(html, /最大 ≤ 1(?![0-9])/);
    } else {
      assert.match(html, /最小 ≥ 1/);
      assert.ok(html.includes(field === "rank" ? "最大 ≤ 64" : "最大 ≤ 1000000"));
    }
    assert.equal(byAria(h.view(), "Studio 启动训练").props.disabled, true);
  }
});

test("[MOCKED RESPONSE] real native bounds accept values above old divergent fixture limits and enforce exact upper bounds", async () => {
  assert.deepEqual(RANGES.learning_rate, {type: "number", exclusiveMinimum: 0, maximum: 1.0});
  assert.equal("minimum" in RANGES.learning_rate, false, "learning_rate uses exclusiveMinimum, not inclusive minimum");
  assert.deepEqual(RANGES.max_steps, {type: "integer", minimum: 1, maximum: 1000000});

  const svc = makeMockService();
  const h = harness(PROJECT, toolClient(svc.fetcher));
  await h.controller.loadTemplates(true);

  // Values that old divergent fixtures (.01 lr / 4096 steps) wrongly rejected must now resolve.
  for (const [lr, steps] of [[0.5, 5000], [1.0, 1000000], [0.000001, 1]] as const) {
    inputByAria(h.view(), "learning_rate").props.onChange(lr);
    inputByAria(h.view(), "max_steps").props.onChange(steps);
    assert.equal(await h.controller.resolve(), true, `learning_rate=${lr}, max_steps=${steps} are inside real native bounds`);
    assert.equal(h.state.resolution?.parameters.learning_rate, lr);
    assert.equal(h.state.resolution?.parameters.max_steps, steps);
  }
  // Above real upper bounds must be rejected by the aligned mock contract.
  for (const [field, bad] of [["learning_rate", 1.000001], ["max_steps", 1000001]] as const) {
    inputByAria(h.view(), field).props.onChange(bad);
    assert.equal(await h.controller.resolve(), false, `${field}=${bad} exceeds real native maximum`);
    const fe = h.state.fieldErrors.find(e => e.field === field);
    assert.equal(fe?.code, "PARAMETER_OUT_OF_RANGE");
    assert.deepEqual(fe?.range, RANGES[field]);
  }
});

test("[MOCKED RESPONSE] preflight HOLD shows reasons, suggestions, field_errors and never confuses estimates with measurements", async () => {
  const svc = makeMockService({
    onPreflight: (body) => {
      const snap = mockSnapshotBody(body);
      return Response.json(mockPreflightBody(snap, body.overrides, {
        state: "HOLD", plannable: false,
        fields: [
          {field: "dtype", state: "HOLD", reasons: ["SM70 不支持 bfloat16 精度"], suggestion: "改用 float16 路线并重新预检"},
          {field: "data_role", state: "HOLD", reasons: ["数据角色不是 FIT"], suggestion: "绑定已注册的 FIT 版本"},
        ],
        field_errors: [{field: "dtype", reason: "bfloat16 not supported on SM70", code: "DTYPE_UNSUPPORTED", range: null}],
        resources: {estimated: {estimated_vram_bytes: 999999}, measured: null},
        reasons: ["GPU 精度与后端不支持当前组合"],
        preflight_digest: sha("hold-preflight"),
      }));
    },
  });
  const client = toolClient(svc.fetcher);
  const h = harness(PROJECT, client);
  await h.controller.loadTemplates(true);
  await h.controller.preflight();

  assert.equal(h.state.preflight?.state, "HOLD");
  assert.equal(h.state.preflight?.plannable, false);
  const html = h.html();
  assert.match(html, /HOLD：预检存在阻断项，禁止提交运行/);
  assert.match(html, /SM70 不支持 bfloat16 精度/);
  assert.match(html, /改用 float16 路线并重新预检/);
  assert.match(html, /数据角色不是 FIT/);
  assert.match(html, /GPU 精度与后端不支持当前组合/);
  assert.match(html, /DTYPE_UNSUPPORTED/);
  assert.match(html, /data-error-field="dtype"/);
  assert.match(html, /估算资源（Estimated，非实测）/);
  assert.match(html, /999999/);
  assert.match(html, /未测量（NOT_MEASURED）/);
  assert.equal(byAria(h.view(), "Studio 启动训练").props.disabled, true);
});

test("[MOCKED RESPONSE] stale-plan invalidation: any edit invalidates resolution/preflight, preserves input, blocks stale preflight", async () => {
  const svc = makeMockService();
  const client = toolClient(svc.fetcher);
  const h = harness(PROJECT, client);
  await h.controller.loadTemplates(true);
  await h.controller.resolve();
  await h.controller.preflight();
  assert.ok(h.state.preflight);
  const oldPreflightDigest = h.state.preflight!.preflight_digest;
  const oldSnapshotDigest = h.state.resolution!.snapshot_digest;

  inputByAria(h.view(), "learning_rate").props.onChange(0.00025);
  assert.equal(h.state.resolution, null);
  assert.equal(h.state.preflight, null);
  assert.equal(h.state.overrides.learning_rate, 0.00025);
  assert.match(h.state.notice ?? "", /已失效.*已保留/);
  const htmlAfterEdit = h.html();
  assert.equal(htmlAfterEdit.includes(oldPreflightDigest), false, "stale preflight digest no longer displayed");
  assert.equal(htmlAfterEdit.includes(oldSnapshotDigest), false, "stale snapshot digest no longer displayed");
  assert.match(htmlAfterEdit, /尚未对当前配置完成预检/);
  assert.equal(byTextAction(h.view(), "运行配置预检").props.disabled, true);

  // Direct preflight attempt after edit fails closed without network call.
  const pfCallsBefore = svc.calls.filter(c => c.url.endsWith("/plan-preflight")).length;
  assert.equal(await h.controller.preflight(), false);
  assert.equal(svc.calls.filter(c => c.url.endsWith("/plan-preflight")).length, pfCallsBefore);

  // Re-resolve, preflight again, then edit resource references and extra overrides: each invalidates too.
  await h.controller.resolve();
  await h.controller.preflight();
  assert.ok(h.state.preflight);
  collect(h.view()).find(e => e.props["aria-label"] === "Studio 模型引用")!.props.onChange(formInputEvent("/models/hy-mt3-mock"));
  assert.equal(h.state.resolution, null);
  assert.equal(h.state.preflight, null);
  assert.equal(h.state.modelRef, "/models/hy-mt3-mock");
  await h.controller.resolve();
  await h.controller.preflight();
  assert.ok(h.state.preflight);
  collect(h.view()).find(e => e.props["aria-label"] === "Studio 数据引用")!.props.onChange(formInputEvent("fit-v1, fit-v2"));
  assert.equal(h.state.preflight, null);
  assert.equal(h.state.resolution, null);
  assert.equal(h.state.dataRefsText, "fit-v1, fit-v2");
  await h.controller.resolve();
  assert.ok(h.state.resolution);
  const lastResolveBody = svc.calls.filter(c => c.url.endsWith("/resolve")).at(-1)!.body;
  assert.deepEqual(lastResolveBody.data_refs, ["fit-v1", "fit-v2"]);
  assert.equal(lastResolveBody.model_ref, "/models/hy-mt3-mock");
});

test("[MOCKED RESPONSE] out-of-order async resolve response after user edit is dropped by epoch guard", async () => {
  let release!: (r: Response) => void;
  const gate = new Promise<Response>(res => { release = res; });
  let slowCalled = false;
  const svc = makeMockService({
    onResolve: (body) => {
      if (!slowCalled && body.overrides?.rank === 20) {
        slowCalled = true;
        return gate;
      }
      return undefined;
    },
  });
  const client = toolClient(svc.fetcher);
  const h = harness(PROJECT, client);
  await h.controller.loadTemplates(true);

  inputByAria(h.view(), "rank").props.onChange(20);
  const inflightResolve = h.controller.resolve();
  await new Promise(r => setTimeout(r, 5));
  assert.equal(h.state.busy, "resolve");
  // User edits again while slow request is in flight.
  inputByAria(h.view(), "rank").props.onChange(24);
  assert.equal(h.state.overrides.rank, 24);
  release(Response.json({scope: "STUDIO_TEMPLATE_RESOLUTION", ...mockSnapshotBody({template_id: "teacher-assisted-lora", version: "1.1.0", overrides: {rank: 20}})}));
  await inflightResolve;
  assert.equal(h.state.resolution, null, "late response from stale epoch must not resurrect old plan");
  assert.equal(h.state.overrides.rank, 24, "newer user input retained");
  assert.equal(h.state.overrides.rank, 24, "newer user input retained");
});

test("[MOCKED RESPONSE] cross-project input references fail closed before any API request and keep input", async () => {
  const svc = makeMockService();
  const client = toolClient(svc.fetcher);
  const h = harness(PROJECT, client);
  await h.controller.loadTemplates(true);
  await h.controller.resolve();
  const callsBefore = svc.calls.length;

  const crossData = JSON.stringify([{version_id: "fit-other", project: "project-B"}]);
  collect(h.view()).find(e => e.props["aria-label"] === "Studio 数据引用")!.props.onChange(formInputEvent(crossData));
  assert.equal(await h.controller.resolve(), false);
  assert.equal(svc.calls.length, callsBefore, "cross-project data ref rejected locally without calling resolve API");
  assert.equal(h.state.fieldErrors[0]?.field, "data_refs");
  assert.equal(h.state.fieldErrors[0]?.code, "CROSS_PROJECT_REFERENCE");
  assert.equal(h.state.dataRefsText, crossData, "offending input still preserved for user correction");
  assert.equal(h.state.resolution, null);
  assert.equal(h.state.preflight, null);
  assert.match(h.html(), /跨项目数据引用被拒绝/);

  // Cross-project model_ref object also blocked locally.
  const crossModel = JSON.stringify({path: "/models/x", project: "project-B"});
  collect(h.view()).find(e => e.props["aria-label"] === "Studio 模型引用")!.props.onChange(formInputEvent(crossModel));
  assert.equal(await h.controller.resolve(), false);
  assert.equal(svc.calls.length, callsBefore, "cross-project model ref rejected locally without calling resolve API");
  assert.equal(h.state.fieldErrors[0]?.field, "model_ref");
  assert.equal(h.state.modelRef, crossModel);

  // Cross-project response payload from server is also rejected by strict client through the panel.
  const crossClient = toolClient(async () => Response.json({
    ...mockTemplateList(), project_id: "project-B",
  }));
  await assert.rejects(() => crossClient.studioTemplates(PROJECT), /跨项目/);
  const badPreflightClient = toolClient(async (url) => {
    const u = String(url);
    if (u.endsWith("/studio/templates")) return Response.json(mockTemplateList());
    const snap = mockSnapshotBody({template_id: "teacher-assisted-lora", version: "1.1.0", overrides: {}});
    if (u.endsWith("/resolve")) return Response.json({scope: "STUDIO_TEMPLATE_RESOLUTION", ...snap});
    return Response.json({...mockPreflightBody(snap, {}), project_id: "project-B", preflight_digest: sha("xproj-pf")});
  });
  const h2 = harness(PROJECT, badPreflightClient);
  await h2.controller.loadTemplates(true);
  assert.equal(await h2.controller.preflight(), false);
  assert.equal(h2.state.preflight, null, "cross-project preflight response never accepted into panel state");
  assert.match(h2.state.error ?? "", /跨项目/);
});

test("[MOCKED RESPONSE] direct toolClient methods use exact routes, verbs and bodies and never fallback to non-JSON errors", async () => {
  const svc = makeMockService();
  const c = toolClient(svc.fetcher);
  const list = await c.studioTemplates("p one");
  assert.equal(list.scope, "STUDIO_TEMPLATES");
  assert.equal(list.runnable, false);
  assert.equal(list.training_authorized, false);

  const overrides = {rank: 16};
  const res = await c.studioResolveTemplate("p one", {template_id: "teacher-assisted-lora", version: "1.1.0", overrides, model_ref: "/models/m", data_refs: ["fit1"]});
  assert.equal(res.scope, "STUDIO_TEMPLATE_RESOLUTION");
  assert.equal(res.parameters.rank, 16);
  assert.equal(res.runnable, false);

  const pf = await c.studioPlanPreflight("p one", {template_id: "teacher-assisted-lora", version: "1.1.0", overrides, model_ref: "/models/m", data_refs: ["fit1"], expected_snapshot_digest: res.snapshot_digest});
  assert.equal(pf.state, "PLANNABLE");
  assert.equal(pf.verified_runnable, false);

  assert.equal(svc.calls[0].url, "/api/v1/projects/p%20one/studio/templates");
  assert.equal(svc.calls[0].method, "GET");
  assert.equal(svc.calls[0].body, undefined);
  assert.equal(svc.calls[1].url, "/api/v1/projects/p%20one/studio/templates/resolve");
  assert.equal(svc.calls[1].method, "POST");
  assert.deepEqual(svc.calls[1].body, {template_id: "teacher-assisted-lora", version: "1.1.0", overrides: {rank: 16}, model_ref: "/models/m", data_refs: ["fit1"]});
  assert.equal(svc.calls[2].url, "/api/v1/projects/p%20one/studio/plan-preflight");
  assert.equal(svc.calls[2].method, "POST");
  assert.deepEqual(svc.calls[2].body, {template_id: "teacher-assisted-lora", version: "1.1.0", overrides: {rank: 16}, model_ref: "/models/m", data_refs: ["fit1"], expected_snapshot_digest: res.snapshot_digest});

  // Non-JSON / offline HTML rejected.
  await assert.rejects(() => toolClient(async () => new Response("<html>bad gateway</html>", {status: 502})).studioTemplates("p1"), /JSON/);
});

test("[MOCKED RESPONSE] direct client rejects unknown/forged scopes and support or authorization flags on all three endpoints", async () => {
  const list = mockTemplateList();
  const snapInput = {template_id: "teacher-assisted-lora", version: "1.1.0", overrides: {rank: 16}};
  const goodSnap = mockSnapshotBody(snapInput);
  const goodRes = {scope: "STUDIO_TEMPLATE_RESOLUTION", ...goodSnap};
  const goodPf = mockPreflightBody(goodSnap, {rank: 16}, {preflight_digest: sha("direct-pf")});

  // Template list rejections.
  for (const bad of [
    {...list, scope: "TEMPLATE_CONTRACT_ONLY"},
    {...list, scope: "FORGED_SCOPE"},
    {...list, runnable: true},
    {...list, training_authorized: true},
    {...list, catalog_digest: ""},
    {...list, templates: [{...mockTemplateSummaries()[0], runnable: true}]},
    {...list, templates: [{...mockTemplateSummaries()[0], training_authorized: true}]},
    {...list, templates: [{...mockTemplateSummaries()[0], version: ""}]},
    {...list, templates: [mockTemplateSummaries()[0], {...mockTemplateSummaries()[0]}]},
  ]) {
    await assert.rejects(() => toolClient(async () => Response.json(bad)).studioTemplates(PROJECT));
  }

  // Resolve rejections.
  for (const bad of [
    {...goodRes, scope: "TEMPLATE_CONTRACT_ONLY"},
    {...goodRes, scope: "RUN_AUTHORIZED"},
    {...goodRes, runnable: true},
    {...goodRes, training_authorized: true},
    {...goodRes, template_id: "other-template"},
    {...goodRes, version: "9.9.9"},
    {...goodRes, snapshot_digest: ""},
    {...goodRes, parameters: {...goodSnap.parameters as Dict, rank: 8}}, // silently dropped override rank=16
    {...goodRes, resource_bindings: {data_refs: [{version_id: "d1", project: "other-project"}]}},
  ]) {
    await assert.rejects(() => toolClient(async () => Response.json(bad)).studioResolveTemplate(PROJECT, snapInput));
  }
  // HTTP 200 invalid-config envelope with field_errors is also rejected as StudioHttpError.
  await assert.rejects(
    () => toolClient(async () => Response.json({...goodRes, config_valid: false, field_errors: [{field: "rank", reason: "out of range", code: "PARAMETER_OUT_OF_RANGE", range: {minimum: 1, maximum: 64}}]})).studioResolveTemplate(PROJECT, snapInput),
    (e: unknown) => e instanceof StudioHttpError && e.fieldErrors[0]?.field === "rank",
  );

  // Preflight rejections.
  for (const bad of [
    {...goodPf, state: "RUNNABLE"},
    {...goodPf, plannable: false}, // state PLANNABLE but plannable false
    {...goodPf, state: "HOLD"}, // state HOLD but plannable true
    {...goodPf, runnable: true},
    {...goodPf, verified_runnable: true},
    {...goodPf, training_authorized: true},
    {...goodPf, verified_runnable: undefined},
    {...goodPf, scope: undefined}, // serializes to an absent scope field -> must fail closed
    {...goodPf, scope: ""},
    {...goodPf, scope: "STUDIO_PREFLIGHT"},
    {...goodPf, scope: "application"},
    {...goodPf, scope: "FORGED_RUN_SCOPE"},
    {...goodPf, field_errors: [{field: "rank", reason: "bad", code: "X"}]}, // PLANNABLE with field errors
    {...goodPf, snapshot_digest: "f".repeat(64)}, // stale snapshot digest
    {...goodPf, version: "9.9.9"},
    {...goodPf, plan_digest: ""},
    {...goodPf, preflight_digest: ""},
    {...goodPf, resources: null},
  ]) {
    await assert.rejects(() => toolClient(async () => Response.json(bad)).studioPlanPreflight(PROJECT, {...snapInput, expected_snapshot_digest: goodSnap.snapshot_digest as string}));
  }

  // Also test exported pure parsers directly on unknown namespace/scope forgery.
  assert.throws(() => parseStudioTemplateList({...list, scope: "application"}), /范围/);
  assert.throws(() => parseStudioTemplateResolution({...goodRes, scope: "FIT_DATASET_REGISTRY"}), /范围/);
  assert.throws(() => parseStudioPlanPreflight({...goodPf, verified_runnable: true}), /范围/);
  const {scope: _omittedScope, ...absentScopePf} = goodPf as Dict;
  assert.throws(() => parseStudioPlanPreflight(absentScopePf), /scope=STUDIO_PLAN_PREFLIGHT/);
});

test("[MOCKED RESPONSE] direct client surfaces HTTP field_errors and FastAPI 422 detail into StudioHttpError.fieldErrors", async () => {
  const fieldErrors = [
    {field: "rank", reason: "parameter out of range", code: "PARAMETER_OUT_OF_RANGE", range: {type: "integer", minimum: 1, maximum: 64}},
    {field: "bad_field", reason: "unknown parameter override", code: "UNKNOWN_PARAMETER", range: null, allowed: EDITABLE},
  ];
  const http400 = toolClient(async () => Response.json({detail: "配置有误", field_errors: fieldErrors}, {status: 400}));
  await assert.rejects(() => http400.studioResolveTemplate(PROJECT, {template_id: "teacher-assisted-lora", overrides: {rank: 999, bad_field: 1}}), (e: unknown) => {
    assert.ok(e instanceof StudioHttpError);
    assert.equal(e.status, 400);
    assert.match(e.message, /HTTP 400.*配置有误/);
    assert.deepEqual(e.fieldErrors.map(x => x.field), ["rank", "bad_field"]);
    assert.deepEqual(e.fieldErrors[0].range, {type: "integer", minimum: 1, maximum: 64});
    return true;
  });

  const nested400 = toolClient(async () => Response.json({detail: {message: "rejected", errors: fieldErrors}}, {status: 400}));
  await assert.rejects(() => nested400.studioPlanPreflight(PROJECT, {template_id: "teacher-assisted-lora", overrides: {}, expected_snapshot_digest: sha("s")}), (e: unknown) => e instanceof StudioHttpError && e.fieldErrors.length === 2);

  const fastapi422 = toolClient(async () => Response.json({detail: [{loc: ["body", "overrides", "rank"], msg: "Input should be a valid number", type: "float_parsing"}]}, {status: 422}));
  await assert.rejects(() => fastapi422.studioResolveTemplate(PROJECT, {template_id: "teacher-assisted-lora", overrides: {rank: 1.5}}), (e: unknown) => e instanceof StudioHttpError && e.fieldErrors[0]?.field === "overrides.rank");
});

test("[MOCKED RESPONSE] panel handles preflight HTTP rejection without discarding valid resolution or hiding field errors", async () => {
  const svc = makeMockService({
    onPreflight: () => Response.json({
      detail: "预检拒绝：过期摘要或字段越界",
      field_errors: [{field: "max_steps", reason: "parameter out of range for backend budget", code: "PARAMETER_OUT_OF_RANGE", range: {minimum: 1, maximum: 64}}],
    }, {status: 409}),
  });
  const client = toolClient(svc.fetcher);
  const h = harness(PROJECT, client);
  await h.controller.loadTemplates(true);
  assert.ok(h.state.resolution);
  const ok = await h.controller.preflight();
  assert.equal(ok, false);
  assert.equal(h.state.preflight, null);
  assert.ok(h.state.resolution, "HTTP preflight error keeps current resolution available for correction/retry");
  assert.equal(h.state.fieldErrors[0]?.field, "max_steps");
  assert.equal(byTextAction(h.view(), "运行配置预检").props.disabled, false, "user can re-run preflight after correcting");
  assert.match(h.html(), /HTTP 409/);
  assert.match(h.html(), /max_steps/);
  assert.equal(byAria(h.view(), "Studio 启动训练").props.disabled, true);
});

test("[MOCKED RESPONSE] StudioConfigPanel is mounted on ToolWorkspace recipes page and isolated to that page", () => {
  // Stub sessionStorage only for ToolWorkspace's unrelated legacy fixture builder initializer.
  const g = globalThis as Record<string, unknown>;
  const prevSession = g.sessionStorage;
  g.sessionStorage = {getItem: () => null, setItem: () => {}, removeItem: () => {}};
  try {
    const client = toolClient(makeMockService().fetcher);
    const factory = {} as Parameters<typeof ToolWorkspace>[0]["factory"];
    const recipesHtml = renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="recipes" client={client} factory={factory}/>);
    assert.match(recipesHtml, /Studio 配置面板 · 模板解析与计划预检/);
    assert.match(recipesHtml, /启动训练（保持禁用）/);
    const runIdx = recipesHtml.indexOf("启动训练（保持禁用）");
    const runBtnStart = recipesHtml.lastIndexOf("<button", runIdx);
    assert.ok(runBtnStart >= 0 && recipesHtml.slice(runBtnStart, runIdx).includes("disabled"), "run button rendered disabled on recipes page");
    const otherHtml = renderToStaticMarkup(<ToolWorkspace project={PROJECT} page="generation" client={client} factory={factory}/>);
    assert.doesNotMatch(otherHtml, /Studio 配置面板 · 模板解析与计划预检/);
  } finally {
    if (prevSession === undefined) delete g.sessionStorage; else g.sessionStorage = prevSession;
  }
});

test("[MOCKED RESPONSE] preflight continuity relies on expected_snapshot_digest, never resolution plan_digest", async () => {
  const svc = makeMockService({
    onPreflight: (body) => {
      if (body.expected_snapshot_digest !== body.expected_snapshot_digest.trim()) {
        return Response.json({detail: "过期摘要：expected_snapshot_digest 不合法"}, {status: 409});
      }
      return undefined;
    },
  });
  const h = harness(PROJECT, toolClient(svc.fetcher));
  await h.controller.loadTemplates(true);
  assert.ok(h.state.resolution);
  assert.equal("plan_digest" in h.state.resolution!, false, "T01 resolution snapshot never carries plan_digest");

  // Happy path binds preflight via expected_snapshot_digest in the request body.
  assert.equal(await h.controller.preflight(), true);
  assert.ok(h.state.preflight);
  const pfCall = svc.calls.filter(c => c.url.endsWith("/plan-preflight")).at(-1)!;
  assert.equal(pfCall.body.expected_snapshot_digest, h.state.resolution!.snapshot_digest);
  assert.equal(pfCall.body.expected_plan_digest, undefined, "client does not invent a plan_digest from resolution");

  // Server rejects stale expected_snapshot_digest with HTTP 409 -> panel keeps preflight null and shows rejection.
  const staleSvc = makeMockService({
    onPreflight: () => Response.json({detail: "SNAPSHOT_DIGEST_MISMATCH：过期摘要已拒绝"}, {status: 409}),
  });
  const h2 = harness(PROJECT, toolClient(staleSvc.fetcher));
  await h2.controller.loadTemplates(true);
  assert.equal(await h2.controller.preflight(), false);
  assert.equal(h2.state.preflight, null);
  assert.ok(h2.state.resolution, "current resolution stays available for explicit retry");
  assert.match(h2.state.error ?? "", /409.*SNAPSHOT_DIGEST_MISMATCH|SNAPSHOT_DIGEST_MISMATCH.*过期摘要/);
  assert.equal(byAria(h2.view(), "Studio 启动训练").props.disabled, true);

  // Even a forged 200 PLANNABLE receipt carrying a different echoed snapshot_digest is rejected by the client.
  const mismatchSvc = makeMockService({
    onPreflight: (body) => {
      const snap = mockSnapshotBody(body);
      return Response.json(mockPreflightBody(snap, body.overrides, {
        scope: "STUDIO_PLAN_PREFLIGHT", snapshot_digest: sha("forged-other-snapshot"), preflight_digest: sha("forged-snapshot-pf"),
      }));
    },
  });
  const h3 = harness(PROJECT, toolClient(mismatchSvc.fetcher));
  await h3.controller.loadTemplates(true);
  assert.equal(await h3.controller.preflight(), false);
  assert.equal(h3.state.preflight, null, "mismatched echoed snapshot_digest never lands in panel state");
  assert.match(h3.state.error ?? "", /过期|快照摘要/);
  assert.equal(byAria(h3.view(), "Studio 启动训练").props.disabled, true);
});

test("[MOCKED RESPONSE] PLANNABLE with non-blocking UNKNOWN fields and empty/UNKNOWN reason entries never shows blank blockers", async () => {
  const svc = makeMockService({
    onPreflight: (body) => {
      const snap = mockSnapshotBody(body);
      const f = (field: string, state: string, reasons: string[], notes: string[], reason: string, blocking: boolean) => ({
        field, state, ok: state !== "HOLD", reasons, notes, reason, correction: null, suggestion: null, blocking,
      });
      return Response.json(mockPreflightBody(snap, body.overrides, {
        scope: "STUDIO_PLAN_PREFLIGHT", state: "PLANNABLE", plannable: true,
        fields: {
          "parameters.rank": f("rank", "PASS", [], [], "", false),
          precision: f("precision", "UNKNOWN", [], ["CUDA_UNAVAILABLE_PRECISION_NOT_OBSERVED"], "", false),
          "memory.vram": f("memory.vram", "UNKNOWN", [], ["VRAM_FREE_OR_ESTIMATE_UNKNOWN"], "", false),
          "memory.ram": f("memory.ram", "UNKNOWN", ["UNKNOWN"], ["RAM_READING_OR_ESTIMATE_UNKNOWN"], "UNKNOWN", false),
        },
        reasons: [], field_errors: [], preflight_digest: sha("unknown-clean-plannable"),
      }));
    },
  });
  const h = harness(PROJECT, toolClient(svc.fetcher));
  await h.controller.loadTemplates(true);
  await h.controller.preflight();
  assert.ok(h.state.preflight);

  assert.deepEqual(studioPreflightReasons(h.state.preflight!), []);
  const html = h.html();
  assert.match(html, /PLANNABLE ≠ 可运行/);
  assert.doesNotMatch(html, /预检原因与阻断明细/);
  assert.doesNotMatch(html, /HOLD：预检存在阻断项/);
  assert.doesNotMatch(html, /memory\.ram:\s*</);
  assert.doesNotMatch(html, /precision:\s*</);
  assert.match(html, />UNKNOWN<\/span>/, "UNKNOWN field states stay honestly visible in the field table");
  assert.match(html, /<td class="ant-table-cell">—<\/td>/, "empty reasons render as placeholder dash, not blank text");
  assert.equal(byAria(h.view(), "Studio 启动训练").props.disabled, true);

  // Pure helper regressions: skip empty/whitespace/UNKNOWN strings; do not duplicate combined reason strings.
  const mixedTop = {...mockPreflightBody(mockSnapshotBody({template_id: "teacher-assisted-lora", version: "1.1.0", overrides: {}}), {}),
    reasons: ["", "   ", "UNKNOWN", "CUDA_UNAVAILABLE"]} as unknown as StudioPlanPreflight;
  assert.deepEqual(studioPreflightReasons(mixedTop), ["CUDA_UNAVAILABLE"]);

  const dupReasons = {...mixedTop, state: "HOLD" as const, plannable: false, field_errors: [], reasons: [],
    fields: {rank: {field: "rank", state: "HOLD", reasons: ["RANK_OUT_OF_RANGE", "RANK_TYPE"], reason: "RANK_OUT_OF_RANGE; RANK_TYPE", blocking: true}}} as unknown as StudioPlanPreflight;
  assert.deepEqual(studioPreflightReasons(dupReasons), ["RANK_OUT_OF_RANGE", "RANK_TYPE"], "real HOLD reasons shown once, without combined-string duplicate");
});
