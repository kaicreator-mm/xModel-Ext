/**
 * R4.5.1 component-level tests (MOCKED RESPONSE — 模拟响应，非真实 GPU/浏览器证据):
 * - RunWorkbenchView renders effective consumed route/dtype/row_budget/max_steps/max_new_tokens
 *   before explicit confirmation and keeps confirmation gating intact.
 * - HyMTPanel renders non-null accessible empty state, refresh control and SSR-safe shell.
 * Executed by apps/web `npm test` (tsx --test); requires apps/web node_modules.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {createRequire} from "node:module";
import {parseRunPlanPreflight} from "../../../apps/web/src/api.ts";
import {
  RunWorkbenchView,runWorkbenchInitialState,runWorkbenchReducer,runConfigSignature,
  freshPlannablePreflight,runSubmitGate,buildRunPreflightParts,RUN_BUTTONS,
  type RunWorkbenchState,type RunWorkbenchAction,
} from "../../../apps/web/src/RunWorkbench.tsx";
import {HyMTPanel} from "../../../apps/web/src/HyMTPanel.tsx";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
type ReactElement = import("react").ReactElement;
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const PROJECT = "proj-r451-ui";
const sha = (s: string) => createHash("sha256").update(s).digest("hex");

type TreeEl = {type: unknown; props: Record<string, unknown>};
function collect(node: unknown, out: TreeEl[] = []): TreeEl[] {
  if (!node || typeof node !== "object") return out;
  if (Array.isArray(node)) { for (const child of node) collect(child, out); return out; }
  const el = node as TreeEl;
  if (el.props && typeof el.props === "object") { out.push(el); collect(el.props.children, out); }
  return out;
}
function byAria(tree: unknown, label: string): TreeEl {
  const el = collect(tree).find(e => e.props["aria-label"] === label);
  assert.ok(el, `element aria-label="${label}" must exist`);
  return el!;
}
function byTestId(tree: unknown, id: string): TreeEl {
  const el = collect(tree).find(e => e.props["data-testid"] === id);
  assert.ok(el, `element data-testid="${id}" must exist`);
  return el!;
}
function render(el: ReactElement): string { return renderToStaticMarkup(el); }

function df13PlanableState(): {state: RunWorkbenchState; setConfirmed: (v: boolean) => void; editField: (k: string, v: unknown) => void; view: () => ReactElement} {
  let s: RunWorkbenchState = {
    ...runWorkbenchInitialState(PROJECT), kind: "df13", overrides: {max_steps: 2},
    extraOverridesText: '{"row_budget":4,"max_length":128,"max_new_tokens":256,"dtype":"float32"}',
    modelRef: "/srv/student", dataRefsText: "/srv/pilot",
  };
  const built = buildRunPreflightParts(s);
  assert.equal(built.ok, true);
  if (!built.ok) throw new Error("unreachable");
  const pf = parseRunPlanPreflight({
    scope: "STUDIO_PLAN_PREFLIGHT", run_kind: "df13", state: "PLANNABLE", plannable: true,
    plan_digest: sha("df13-plan"), preflight_digest: sha("df13-pf"), project_id: PROJECT,
    plan_summary: {
      kind: "RUN_SPEC", namespace: "engineering_fixture",
      parameters: {rank: 8, learning_rate: 0.0001, max_steps: 2, max_length: 128, seed: 42},
      dtype: "float32", route: "trl-peft-cuda-fp32-v1", max_new_tokens: null,
      consumed_overrides: {
        seed: 42, rank: 8, learning_rate: 0.0001, max_steps: 2, max_length: 128,
        row_budget: 4, near_threshold: 0.85, check_language: true, dtype: "float32",
        namespace_id: "engineering_fixture", max_new_tokens: 256,
      },
    },
    fields: {plan: {field: "plan", state: "PASS", reasons: []}}, field_errors: [],
    environment: {source: "LIVE_OBSERVED"}, resources: {},
    bindings: {dtype: "float32", route: "trl-peft-cuda-fp32-v1"},
    candidate_only: true, confirmation_required: true, runnable: false, verified_runnable: false,
    training_authorized: false, run_authorized: false, execution_authorized: false, reasons: [],
  }, {kind: "df13", overrides: built.input.overrides}, PROJECT);
  const dispatch = (a: RunWorkbenchAction) => { s = runWorkbenchReducer(s, a); };
  dispatch({type: "preflight/success", preflight: pf, signature: runConfigSignature(s), requestKey: "req-df13-1", epoch: s.epoch});
  const noop = () => {};
  const actions = {
    loadInitial: async () => {}, refreshRuns: async () => {}, refreshRun: async () => {},
    editKind: noop, editField: noop, editModelRef: noop, editDataRefs: noop, editSelectionId: noop,
    editExtraOverrides: noop, selectTemplate: noop,
    setConfirmed: (v: boolean) => dispatch({type: "confirm/set", confirmed: v}),
    assessSelection: async () => {}, selectPairKey: noop, confirmSelection: async () => {},
    preflight: async () => false, submit: async () => false, selectRun: noop, openRunIdInput: noop,
    cancel: async () => {}, resume: async () => {}, retry: async () => {}, openComparison: async () => {},
    editArchiveRoot: noop, editArchiveArm: noop, setArchiveConfirmed: noop, editArchiveNote: noop,
    archive: async () => false, editReloadAssetId: noop, editReloadPrompt: noop, reloadProbe: async () => false,
  };
  return {
    get state() { return s; },
    setConfirmed: (v: boolean) => dispatch({type: "confirm/set", confirmed: v}),
    editField: (k: string, v: unknown) => dispatch({type: "edit/field", field: k, value: v}),
    view: () => RunWorkbenchView({state: s, actions, disabled: false}) as unknown as ReactElement,
  };
}

test("[MOCKED RESPONSE] RunWorkbench shows effective consumed DF13 parameters before confirmation with strict gating", () => {
  const h = df13PlanableState();
  const s = (h as unknown as {state: RunWorkbenchState}).state;
  assert.equal(freshPlannablePreflight(s), true);
  assert.equal(s.confirmed, false, "explicit confirmation starts false");
  const tree = h.view();
  assert.equal(byAria(tree, "确认提交当前候选运行计划").props.disabled, false, "confirm checkbox enabled for fresh PLANNABLE preflight");
  assert.equal(byAria(tree, RUN_BUTTONS.submit).props.disabled, true, "submit disabled before explicit confirmation");

  const html = render(h.view());
  for (const [id, val] of [
    ["effective-route", "trl-peft-cuda-fp32-v1"],
    ["effective-dtype", "float32"],
    ["effective-row-budget", "4"],
    ["effective-max-steps", "2"],
    ["effective-max-new-tokens", "256"],
  ] as [string, string][]) {
    assert.ok(html.includes(`data-testid="${id}">${val}<`), `effective ${id}=${val} rendered before confirmation`);
  }
  assert.ok(html.indexOf('data-testid="run-effective-parameters"') < html.indexOf('data-testid="run-submit-box"'),
    "effective parameter summary appears before confirmation box");

  // Explicit confirmation still required to unlock submit; editing invalidates preflight again.
  h.setConfirmed(true);
  assert.equal(h.state.confirmed, true);
  assert.equal(runSubmitGate(h.state).ok, true);
  assert.equal(byAria(h.view(), RUN_BUTTONS.submit).props.disabled, false);
  h.editField("max_steps", 3);
  assert.equal(h.state.preflight, null);
  assert.equal(h.state.confirmed, false);
  assert.equal(byAria(h.view(), RUN_BUTTONS.submit).props.disabled, true);
});

test("[MOCKED RESPONSE] HyMTPanel SSR renders non-null accessible empty state and controls without throwing", () => {
  const fetcher = (async () => Response.json({detail: "not prepared"}, {status: 404})) as typeof fetch;
  const html = render(<HyMTPanel project="proj-hymt" fetcher={fetcher}/>);
  assert.match(html, /data-testid="hymt-panel"/);
  assert.match(html, /data-testid="hymt-empty"/);
  assert.match(html, /aria-label="刷新 Hy-MT 状态"/);
  assert.match(html, /data-testid="hymt-refresh"/);
  assert.ok(html.length > 100, "panel is never a blank null render");
});
