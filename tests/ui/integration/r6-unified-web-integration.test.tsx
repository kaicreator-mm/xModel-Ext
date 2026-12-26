/**
 * R6 unified formal entry mounting tests (tsx + SSR, no browser/network side effects):
 * - RunWorkbench DagExecutionView mounts GenerationReturnPanel only for gemini_exchange
 *   external handoffs with real dag_handoff_id, mounts ResourceEtaPanel in task detail
 *   (0 samples -> honest ETA UNKNOWN), and exposes 08A node entry link with run/task.
 * - ModelsPage list view mounts CandidateModelsPanel and 08A library entry; detail route
 *   stays pure ModelDetailPanel without candidate list mount.
 *
 * Real Chromium 1280/390 verification is in tests/ui/integration/r6_unified_web_browser.py.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {
  DagExecutionView, dagWorkbenchInitialState, independentEvalNodeHref, isGeminiExchangeHandoff,
} from "../../../apps/web/src/RunWorkbench.tsx";
import type {DagTaskDetail, DagRunView} from "../../../apps/web/src/api.ts";
import type {GenerationReturnClient} from "../../../apps/web/src/exchange/generationClient.ts";
import {ModelsPage} from "../../../apps/web/src/models/ModelsPage.tsx";
import {modelDetailHash} from "../../../apps/web/src/models/route.ts";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const P = "proj-unified-web";

function makeTaskDetail(channel: string, dhid: string | null = "dh-ext-1"): DagTaskDetail {
  const handoffs = dhid ? [{
    handoff_id: dhid, task_id: "external_generate", state: "PENDING", channel,
    cursor: {handoff_contract: {channel}}, preview_digest: null, return_digest: null,
  }] : [];
  return {
    run_id: "run-ext-1", project_id: P, plan_digest: "a".repeat(64), run_state: "WAITING_EXTERNAL",
    task_id: "external_generate", node: {id: "external_generate", kind: "external", capability: "generation.external", parameters: {}},
    task: {task_id: "external_generate", status: "WAITING_EXTERNAL", attempt: 1, updated_at: 1700000000},
    status: "WAITING_EXTERNAL", attempt: 1,
    input_refs: null, bound_inputs: null, parameters: {input_length: 128}, output: null, receipt_digest: null,
    upstream: [], downstream: [], attempts: [], handoffs,
    events: [], logs: [], next: 0, next_cursor: 0, has_more: false, after: 0, last_sequence: 0,
  } as unknown as DagTaskDetail;
}

function makeRun(handoffChannel: string, dhid: string | null = "dh-ext-1"): DagRunView {
  return {
    id: "run-ext-1", project_id: P, plan_id: "pl-1", plan_digest: "a".repeat(64), state: "WAITING_EXTERNAL",
    generation: 1, tasks: [{task_id: "external_generate", status: "WAITING_EXTERNAL", attempt: 1, attempts: [],
                            dependencies: [], dependents: [], position: 0, kind: "external"}],
    task_counts: {WAITING_EXTERNAL: 1}, handoffs: dhid ? [{handoff_id: dhid, task_id: "external_generate", state: "PENDING", channel: handoffChannel}] : [],
    stages: [], available_actions: [], cursor: null, cursor_digest: null, pause_requested: false, recovery_required: false,
  } as unknown as DagRunView;
}

const noopActions = new Proxy({}, {get: () => () => undefined}) as never;
const stubGenClient = {} as GenerationReturnClient; // never called in SSR (no useEffect run)

test("isGeminiExchangeHandoff and independentEvalNodeHref pure helpers", () => {
  assert.equal(isGeminiExchangeHandoff({channel: "gemini_exchange"}), true);
  assert.equal(isGeminiExchangeHandoff({channel: "other", cursor: {handoff_contract: {channel: "gemini_exchange"}}}), true);
  assert.equal(isGeminiExchangeHandoff({channel: "human_review"}), false);
  assert.equal(isGeminiExchangeHandoff(null), false);
  const href = independentEvalNodeHref(P, "run-ext-1", "external_generate");
  assert.ok(href.startsWith("?source=node&scenario=bidirectional_improve&run_id=run-ext-1&task_ids=external_generate"));
  assert.ok(href.endsWith("#/legacy/evaluation/" + P));
});

test("RunWorkbench DagExecutionView mounts GenerationReturnPanel for gemini_exchange and ResourceEtaPanel in task detail", () => {
  const st = {
    ...dagWorkbenchInitialState(P),
    planId: "pl-1", runId: "run-ext-1", selectedTaskId: "external_generate",
    run: makeRun("gemini_exchange"), taskDetail: makeTaskDetail("gemini_exchange"),
  };
  const html = renderToStaticMarkup(React.createElement(DagExecutionView, {
    state: st, actions: noopActions, generationClient: stubGenClient,
  }));
  assert.ok(html.includes('data-testid="dag-generation-return-mount"'), "generation return mount container present");
  assert.ok(html.includes('data-dag-handoff-id="dh-ext-1"'), "bound to real dag_handoff_id");
  assert.ok(html.includes('data-testid="gen06e-panel"'), "GenerationReturnPanel rendered");
  assert.ok(html.includes('data-testid="dag-resource-eta-mount"'), "ResourceEtaPanel mount container present");
  assert.ok(html.includes('data-testid="r07c-eta-panel"'), "ResourceEtaPanel card rendered");
  assert.ok(html.includes("ETA UNKNOWN"), "task detail without samples shows honest ETA UNKNOWN");
  assert.ok(html.includes('data-testid="dag-node-open-independent-eval"'), "08A node entry button present");
  assert.ok(html.includes("source=node") && html.includes("run_id=run-ext-1") && html.includes("task_ids=external_generate"));
});

test("RunWorkbench does not mount GenerationReturnPanel on non-gemini_exchange handoffs", () => {
  const st = {
    ...dagWorkbenchInitialState(P),
    planId: "pl-1", runId: "run-ext-1", selectedTaskId: "external_generate",
    run: makeRun("human_review"), taskDetail: makeTaskDetail("human_review"),
  };
  const html = renderToStaticMarkup(React.createElement(DagExecutionView, {
    state: st, actions: noopActions, generationClient: stubGenClient,
  }));
  assert.ok(!html.includes('data-testid="dag-generation-return-mount"'), "non-gemini handoff must not mount GenerationReturnPanel");
  assert.ok(!html.includes('data-testid="gen06e-panel"'));
  assert.ok(html.includes('data-testid="dag-resource-eta-mount"'), "task detail still has ResourceEtaPanel");
});

test("ModelsPage list view mounts CandidateModelsPanel and 08A library entry; detail route stays clean", () => {
  const listHtml = renderToStaticMarkup(React.createElement(ModelsPage, {
    project: P, hashRoute: `#/projects/${P}/models`, onLegacy: () => undefined,
  }));
  assert.ok(listHtml.includes('data-testid="models-candidate-mount"'));
  assert.ok(listHtml.includes('data-testid="candidate-models-panel"'), "CandidateModelsPanel mounted on modern model library");
  assert.ok(listHtml.includes('data-testid="models-open-independent-eval"'), "modern model library 08A entry present");

  const detailHash = modelDetailHash({projectId: P, id: "m-1"});
  const detailHtml = renderToStaticMarkup(React.createElement(ModelsPage, {
    project: P, hashRoute: detailHash, onLegacy: () => undefined,
  }));
  assert.ok(!detailHtml.includes('data-testid="candidate-models-panel"'), "candidate list not mounted inside detail route");
});
