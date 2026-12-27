/**
 * R6 delta P1-02 execution-coverage UI integration tests (Node tsx --test; offline, no browser/GPU).
 *
 * Fixtures labelled PY_REAL below are REAL JSON outputs of
 * `xmodel_ext.workflow.coverage.coverage(...)` executed in an isolated Python subprocess against
 * this checkout (compiled R41 template), for three server states: all handlers present, one
 * handler missing, and waiting for an external resource. The TypeScript parser must agree with
 * the Python side node by node; the reducer must carry the block from preview/save and from a
 * refused dispatch; the panel must render every node with its reason and resolution.
 *
 * Mocked responses below are explicitly labelled TEST DOUBLE: they are not evidence of a live
 * server or browser session (the Chromium journeys cover those).
 */
import test from "node:test";
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {existsSync} from "node:fs";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";
import path from "node:path";

import {
  ExecutionCoveragePanel,
  coverageFromErrorBody,
  coverageMissingNodes,
  coverageSummaryText,
  coverageWaitingNodes,
  parseExecutionCoverage,
} from "../../../apps/web/src/executionCoverage.tsx";
import {
  RunPreflightHttpError,
  RunPreflightView,
  parsePlanPreviewPayload,
  planInputSignature,
  runPreflightInitialState,
  runPreflightReducer,
} from "../../../apps/web/src/RunPreflight.tsx";
import type {Dict} from "../../../apps/web/src/RunPreflight.tsx";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const srcDir = path.join(rootDir, "src");
const venvPy = path.join(rootDir, ".venv", "Scripts", "python.exe");
const pyExe = process.env["PYTHON"] ?? (existsSync(venvPy) ? venvPy : "python");

const PY_SCRIPT = `
import json, sys
sys.path.insert(0, sys.argv[1])
from xmodel_ext.contracts.builtin import builtin_r41_template
from xmodel_ext.contracts.template_graph import compile_template
from xmodel_ext.workflow.coverage import coverage, handler_names_for_mode, NATIVE_HF
g = compile_template(builtin_r41_template("p1")).dag
registered = {"native_hf.train", "r41.d1.mine_fit_errors", "r41.d2.preference_pair"}
full = handler_names_for_mode(NATIVE_HF, registered)
env_ready = {"state": "READY", "environment": {"state": "READY", "stale": False, "cuda_available": True}}
print(json.dumps({
    "ready": coverage(g, execution_mode=NATIVE_HF, available_handlers=full, policy={"approve_gpu": True}, preflight=env_ready),
    "missing": coverage(g, execution_mode=NATIVE_HF, available_handlers=full - {"selection.winner"}, policy={"cpu_fixture": True}),
    "waiting": coverage(g, execution_mode=NATIVE_HF, available_handlers=full, policy={"cpu_fixture": True},
                        worker={"state": "OFFLINE", "detail": "supervisor stopped"}),
    "blocked": coverage(g, execution_mode=NATIVE_HF, available_handlers=full, policy={"cpu_fixture": True},
                        preflight={"state": "BLOCKED", "blockers": ["MODEL_REQUIRED"]}),
    "placeholder": coverage(g, execution_mode="cpu_engineering", available_handlers=handler_names_for_mode("cpu_engineering"),
                            handler_bindings={n["capability"]: "engineering.pass" for n in g["nodes"]}, policy={"cpu_fixture": True}),
    "undecided": coverage(g, execution_mode=NATIVE_HF, available_handlers=full, policy={"cpu_fixture": True}),
}, ensure_ascii=False))
`;

const PY_REAL = JSON.parse(
  execFileSync(pyExe, ["-I", "-c", PY_SCRIPT, srcDir], {encoding: "utf-8", maxBuffer: 32 * 1024 * 1024, cwd: rootDir}),
) as Record<string, Dict>;

// TEST DOUBLE: minimal plan/preflight bodies; the coverage plumbing is what is under test.
const PD = "a".repeat(64), FD = "b".repeat(64);
const PREVIEW_PAYLOAD_TEST_DOUBLE: Dict = {
  plan: {plan_id: "plan-1", plan_digest: PD, graph: null},
  preflight: {state: "READY", blockers: [], issues: [], field_errors: [], can_confirm: true,
              environment: {}, plan_id: "plan-1", plan_digest: PD, preflight_digest: FD},
  confirmation: null, confirmation_valid: false, confirmation_reasons: [], requires_recompute: false,
  diff: {}, changes: [], plan_digest: PD, preflight_digest: FD,
};

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

test("PY_REAL coverage parses with Python<->TypeScript parity (ready / missing / waiting)", () => {
  const ready = parseExecutionCoverage(PY_REAL["ready"]);
  assert.ok(ready);
  assert.equal(ready.schema, "xmodel.r6.execution-coverage.v1");
  assert.equal(ready.status, "READY");
  assert.equal(ready.startable, true);
  assert.equal(ready.plan_startable, true);
  assert.deepEqual(ready.required, ["A1", "A2", "B1", "C0", "C25", "C_select", "C_smoke", "E1", "E2"]);
  assert.deepEqual(ready.optional, ["C50", "D1", "D2"]);
  assert.equal(ready.nodes.length, 12);
  const byId = Object.fromEntries(ready.nodes.map(n => [n.node_id, n]));
  assert.equal(byId["C_select"]!.handler, "selection.winner");
  assert.equal(byId["C_select"]!.implementation, "real");
  assert.equal(byId["C_select"]!.status, "READY");
  assert.equal(coverageSummaryText(ready), "执行路径完整：所有必经节点均有真实 handler，可派发执行。（必经 9 个节点、可选 3 个）");

  const missing = parseExecutionCoverage(PY_REAL["missing"]);
  assert.ok(missing);
  assert.equal(missing.status, "MISSING_IMPLEMENTATION");
  assert.equal(missing.startable, false);
  assert.equal(missing.plan_startable, false);
  assert.equal(missing.plan_creatable, true, "an incomplete plan may still be created as a draft");
  assert.equal(missing.template_savable, true, "an incomplete plan may still be saved as a draft/template");
  const blocked = parseExecutionCoverage(PY_REAL["blocked"]);
  assert.ok(blocked);
  assert.equal(blocked.plan_creatable, false, "a blocked preflight forbids creating the plan at all");
  assert.equal(blocked.template_savable, true);
  assert.deepEqual(coverageMissingNodes(missing).map(n => n.node_id), ["C_select", "E1"]);
  const sel = missing.nodes.find(n => n.node_id === "C_select")!;
  assert.equal(sel.reasons[0]!.code, "HANDLER_NOT_AVAILABLE");
  assert.ok(sel.reasons[0]!.resolution.length > 0, "every gap names a resolution");
  // One matching handler elsewhere never makes the plan executable.
  assert.equal(missing.nodes.find(n => n.node_id === "A1")!.status, "READY");
  assert.match(coverageSummaryText(missing), /缺少实现 2 个/);

  const waiting = parseExecutionCoverage(PY_REAL["waiting"]);
  assert.ok(waiting);
  assert.equal(waiting.status, "WAITING_RESOURCE");
  assert.equal(waiting.plan_startable, false);
  assert.ok(coverageWaitingNodes(waiting).some(n => n.reasons.some(r => r.code === "WORKER_OFFLINE")));
  assert.equal(waiting.startable, false);
});

test("placeholder-bound coverage is never summarised as real handlers (PY_REAL)", () => {
  const ph = parseExecutionCoverage(PY_REAL["placeholder"]);
  assert.ok(ph);
  assert.equal(ph.startable, true);
  assert.ok(ph.placeholder_nodes.length > 0);
  const text = coverageSummaryText(ph);
  assert.match(text, /工程占位 handler/);
  assert.doesNotMatch(text, /真实 handler，可派发/);
  const html = renderToStaticMarkup(React.createElement(ExecutionCoveragePanel, {coverage: ph}));
  assert.match(html, /不代表真实执行/);
  assert.doesNotMatch(html, /所有必经节点均有真实 handler/);
  // A ready plan without placeholders keeps the real-handler wording.
  assert.match(coverageSummaryText(parseExecutionCoverage(PY_REAL["ready"])!), /所有必经节点均有真实 handler/);
  // Undecided conditional branches (no facts at preview) are reported, not hidden.
  const un = parseExecutionCoverage(PY_REAL["undecided"])!;
  const d1 = un.nodes.find(n => n.node_id === "D1")!;
  assert.equal(d1.expected, "UNDECIDED");
  assert.ok(d1.reasons.some(r => r.code === "CONDITION_FACT_MISSING" && r.resolution.length > 0));
  assert.equal(un.status, "READY", "preview stays startable: facts are supplied at dispatch");
});

test("absent or malformed coverage never breaks a preview (lenient parser)", () => {
  assert.equal(parseExecutionCoverage(undefined), null);
  assert.equal(parseExecutionCoverage(null), null);
  assert.equal(parseExecutionCoverage({schema: "xmodel.r6.execution-coverage.v1"}), null);
  assert.equal(parseExecutionCoverage({schema: "other.v9", nodes: [{node_id: "A"}]}), null, "unknown schema refused");
  const partial = parseExecutionCoverage({status: "READY", startable: true, nodes: [{node_id: "A1"}, {nope: 1}]});
  assert.ok(partial);
  assert.equal(partial.nodes.length, 1);
  assert.equal(partial.nodes[0]!.status, "UNKNOWN");
  assert.deepEqual(partial.nodes[0]!.reasons, []);
  assert.equal(partial.plan_startable, false, "startable without plan_startable=true is not claimed startable");
});

test("coverageFromErrorBody finds top-level and detail-nested blocks of a refused dispatch", () => {
  const top = {code: "EXECUTION_COVERAGE_INCOMPLETE", execution_coverage: PY_REAL["missing"]};
  const nested = {detail: {code: "EXECUTION_WAITING_RESOURCE", execution_coverage: PY_REAL["waiting"]}};
  assert.equal(coverageFromErrorBody(top)!.status, "MISSING_IMPLEMENTATION");
  assert.equal(coverageFromErrorBody(nested)!.status, "WAITING_RESOURCE");
  assert.equal(coverageFromErrorBody({code: "EXECUTION_COVERAGE_INCOMPLETE"}), null);
  assert.equal(coverageFromErrorBody("nope"), null);
});

test("preview payload and reducer carry execution coverage; dispatch refusal carries its own", () => {
  // The strict preview parser is not loosened by a coverage block: a body without plan/preflight
  // is still refused (the plan/preflight bodies themselves are covered by r6-preflight tests).
  assert.throws(() => parsePlanPreviewPayload({
    plan_digest: "a".repeat(64), preflight_digest: "b".repeat(64), execution_coverage: PY_REAL["missing"],
  } as unknown as Dict, undefined), /预检响应必须是对象|预检|plan/);
  const explicit = {...PREVIEW_PAYLOAD_TEST_DOUBLE, execution_coverage: parseExecutionCoverage(PY_REAL["missing"])};
  const init = runPreflightInitialState("p1");
  const started = runPreflightReducer(init, {type: "preview/start"});
  const previewed = runPreflightReducer(started, {
    type: "preview/success",
    // TEST DOUBLE: payload shape only; plan/preflight bodies are irrelevant to the coverage plumbing.
    payload: explicit as never,
    signature: planInputSignature("p1", init.taskType, init.bindings, init.overrides),
    requestKey: "k1", epoch: init.epoch,
  });
  assert.equal(previewed.execution_coverage?.status, "MISSING_IMPLEMENTATION");
  assert.equal(previewed.dispatchCoverage, null);
  const failed = runPreflightReducer(previewed, {
    type: "dispatch/failure", message: "HTTP 409：EXECUTION_COVERAGE_INCOMPLETE", invalidateConfirmation: false,
    coverage: coverageFromErrorBody({execution_coverage: PY_REAL["waiting"]}), epoch: previewed.epoch,
  });
  assert.equal(failed.dispatchCoverage?.status, "WAITING_RESOURCE");
  assert.equal(failed.execution_coverage?.status, "MISSING_IMPLEMENTATION", "preview coverage is kept alongside");
  const restarted = runPreflightReducer(failed, {type: "dispatch/start"});
  assert.equal(restarted.dispatchCoverage, null, "a new dispatch clears the previous refusal");
  const reset = runPreflightReducer(previewed, {type: "preview/failure", message: "x", fieldErrors: [], epoch: previewed.epoch});
  assert.equal(reset.execution_coverage, null);
});

test("panel renders every node with handler, implementation, reason code and resolution", () => {
  const missing = parseExecutionCoverage(PY_REAL["missing"])!;
  const html = renderToStaticMarkup(React.createElement(ExecutionCoveragePanel, {coverage: missing}));
  assert.match(html, /data-testid="execution-coverage"/);
  assert.match(html, /data-testid="execution-coverage-summary"/);
  assert.match(html, /执行路径不完整/);
  assert.match(html, /data-testid="execution-coverage-missing"/);
  assert.match(html, /C_select、E1/);
  for (const n of missing.nodes) {
    assert.match(html, new RegExp(`data-testid="execution-coverage-node-${n.node_id}"`), n.node_id);
    if (n.status === "MISSING_IMPLEMENTATION") {
      assert.ok(n.reasons.length > 0, `${n.node_id} explains why it is missing`);
      assert.match(html, new RegExp(`data-reason-code="${n.reasons[0]!.code}"`), `${n.node_id} reason`);
      assert.ok(html.includes(n.reasons[0]!.resolution), `${n.node_id} shows its resolution`);
    }
  }
  assert.match(html, /真实实现/);
  assert.doesNotMatch(html, /gpu_allocated|training_authorized/, "the panel never claims execution authority");
  // Ready plan: success summary, no missing/waiting alerts.
  const readyHtml = renderToStaticMarkup(React.createElement(ExecutionCoveragePanel, {coverage: parseExecutionCoverage(PY_REAL["ready"])}));
  assert.match(readyHtml, /执行路径完整/);
  assert.doesNotMatch(readyHtml, /data-testid="execution-coverage-missing"/);
  assert.doesNotMatch(readyHtml, /data-testid="execution-coverage-waiting"/);
  // No coverage -> nothing rendered (never an empty panel).
  assert.equal(renderToStaticMarkup(React.createElement(ExecutionCoveragePanel, {coverage: null})), "");
});

test("RunPreflightView renders the coverage card only when the server sent coverage", () => {
  const noop = new Proxy({}, {get: () => () => {}}) as never;
  const init = runPreflightInitialState("p1");
  const without = renderToStaticMarkup(React.createElement(RunPreflightView, {state: init, actions: noop}));
  assert.doesNotMatch(without, /data-testid="execution-coverage"/);
  const withCoverage = runPreflightReducer(init, {
    type: "preview/success",
    payload: {...PREVIEW_PAYLOAD_TEST_DOUBLE, execution_coverage: parseExecutionCoverage(PY_REAL["missing"])} as never,
    signature: planInputSignature("p1", init.taskType, init.bindings, init.overrides),
    requestKey: "k1", epoch: init.epoch,
  });
  const html = renderToStaticMarkup(React.createElement(RunPreflightView, {state: withCoverage, actions: noop}));
  assert.match(html, /data-testid="execution-coverage"/);
  assert.match(html, /data-testid="execution-coverage-node-E1"/);
  assert.match(html, /一项 handler 匹配不代表计划可执行/);
});

test("RunPreflightHttpError keeps the body so a refused dispatch can show its coverage", () => {
  const err = new RunPreflightHttpError("HTTP 409", 409, {
    reasons: ["EXECUTION_COVERAGE_INCOMPLETE"], body: {code: "EXECUTION_COVERAGE_INCOMPLETE", execution_coverage: PY_REAL["missing"]},
  });
  assert.equal(coverageFromErrorBody(err.body)!.status, "MISSING_IMPLEMENTATION");
});
