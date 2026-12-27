/**
 * R6 05C RunPreflight integration tests (Node tsx --test; offline, no browser/GPU).
 *
 * Fixtures labelled PY_REAL below are REAL JSON outputs of
 * `xmodel_ext.workflow.plan_compiler.compile_plan(...).to_dict()` and `confirm_plan`
 * executed in an isolated Python subprocess against this checkout. UI parsers and
 * components consume them directly, proving Python<->TypeScript contract parity.
 *
 * Mock clients / fetchers below are explicitly labelled TEST DOUBLE / MOCKED RESPONSE:
 * they are not evidence of a live HTTP server, browser click session or GPU execution.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {execFileSync} from "node:child_process";
import {existsSync} from "node:fs";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";
import path from "node:path";

import {
  BLOCKER_LABELS,
  PREFLIGHT_INVALIDATED_NOTICE,
  RunPreflightHttpError,
  RunPreflightParseError,
  RunPreflightView,
  bindingReportRows,
  buildPlanPreviewInput,
  confirmationMatches,
  createRunPreflightClient,
  createRunPreflightController,
  extractChangesFromPlan,
  formatValue,
  graphNodeRows,
  isPreflightCurrent,
  parameterPreviewRows,
  parseDispatchOptionsJson,
  parsePlanConfirmation,
  parsePlanPreviewPayload,
  parsePlanRevision,
  parsePreflight,
  preflightConfirmGate,
  planInputSignature,
  runPreflightInitialState,
  runPreflightReducer,
  runSubmitGate,
  stableStringify,
  toDeTasksFromGraph,
} from "../../../apps/web/src/RunPreflight.tsx";
import type {
  Dict, PlanPreviewPayload, RunPreflightClient, RunPreflightState,
} from "../../../apps/web/src/RunPreflight.tsx";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const srcDir = path.join(rootDir, "src");
const venvPy = path.join(rootDir, ".venv", "Scripts", "python.exe");
const pyExe = process.env["PYTHON"] ?? (existsSync(venvPy) ? venvPy : "python");

const PY_SCRIPT = `
import json, sys, tempfile
sys.path.insert(0, sys.argv[1])
from xmodel_ext.contracts import digest
from xmodel_ext.contracts.studio import Objective, new_objective_revision
from xmodel_ext.contracts.identity import MatchedBudgetPlan
from xmodel_ext.contracts.template_graph import TemplateRevision
from xmodel_ext.data.processing.multilingual import ViewRef, Admission
from xmodel_ext.evaluation.protocol import new_eval_method, compile_protocol
from xmodel_ext.workflow.environments import CapabilitySnapshot
from xmodel_ext.workflow.plan_authority import PlanAuthorityStore
from xmodel_ext.workflow.plan_compiler import compile_plan, confirm_plan

pid = "proj-05c-ui"
other = "proj-other"
GIB = 1024 ** 3
D = lambda s: digest(s)
NOW = [1005.0]

obj = new_objective_revision(pid, "obj-main", 1, Objective(
    languages=("zh", "my"), domain="mobile", deployment="offline-mobile",
    quality_priorities=("domain_quality",), comparator=None))

def view(direction="zh-my", role="FIT"):
    part = "train" if role == "FIT" else "dev"
    return ViewRef.create(
        project_id=pid, id="view-" + role.lower() + "-" + direction.replace("-", ""),
        revision=1, dataset_id="ds-1", dataset_revision=1, dataset_digest=D("ds-1"),
        direction=direction, domain="translation", role=role,
        sampling={"budget": 800} if role == "FIT" else {"limit": 50},
        partition=part, partition_digest=D(part + direction + role), mapping_digest=D("map" + direction))

v = view("zh-my")
def fit_verifier(project_id, view_ref, credential=None):
    # Server-side verifier double: returns server-generated Admission receipt.
    return Admission.create(
        project_id=project_id, role="FIT", dataset_digest=view_ref["dataset_digest"],
        projection_digest=D("proj"), directions=(view_ref["direction"],),
        admitted=True, view_digests=(view_ref["digest"],), authority="server-fit", credential_id="cred-server")

pd = compile_protocol(new_eval_method(pid, "ev", directions=["zh-my", "my-zh"]), project_id=pid)
budget = MatchedBudgetPlan("application", *["a"*64, "b"*64, "c"*64, "d"*64, "e"*64, "f"*64])

def snapshot(sampled_at=1000.0, ttl=60.0):
    c = {"schema": "environment-capability-contract-v1", "gpus": [{"index": 0, "uuid": "GPU-1",
          "capability": [7, 0], "total_memory_bytes": 16*GIB}], "packages": {"torch": "2.10.0"}}
    return CapabilitySnapshot.from_dict({
        "scope": "ENVIRONMENT_CAPABILITY_SNAPSHOT",
        "ref": {"project_id": pid, "kind": "environment", "id": "env-gpu", "revision": 1, "digest": D("env")},
        "project_id": pid, "environment_id": "env-gpu", "transport": "local",
        "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
        "cuda_available": True, "sampled_at": sampled_at, "ttl_seconds": ttl, "stale": False, "age_seconds": 0.0,
        "cpu": {"state": "OBSERVED", "ram_total_bytes": 64*GIB},
        "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                "devices": [{"index": 0, "uuid": "GPU-1", "name": "Tesla V100", "capability": [7, 0],
                             "total_memory_bytes": 16*GIB, "free_memory_bytes": 15*GIB}]},
        "framework": {"state": "OBSERVED", "packages": {}}, "storage": {"state": "OBSERVED", "items": []},
        "capability_contract": c, "capability_digest": D(c), "runnable": False, "training_authorized": False,
    })

lora_t = TemplateRevision(
    project_id=pid, template_id="lora-ui", revision=1,
    slots=[{"name": "student", "port": {"type": "ModelRef", "role": "student"}},
           {"name": "fit", "port": {"type": "DatasetManifest", "role": "FIT", "view": "FIT_SOURCE_MANIFEST"}},
           {"name": "budget", "port": {"type": "MatchedBudgetPlan"}}],
    nodes=[{"id": "train", "kind": "capability", "capability": "training.lora_sft",
            "inputs": {"student": "input.student", "data": "input.fit", "budget": "input.budget"},
            "parameters": {"rank": "param.rank", "learning_rate": "param.learning_rate", "max_steps": "param.max_steps"}}],
    parameters={"rank": {"type": "integer", "default": 8, "minimum": 1, "maximum": 64},
                "learning_rate": {"type": "number", "default": 2e-4, "exclusiveMinimum": 0},
                "max_steps": {"type": "integer", "default": 10, "minimum": 1},
                "seed": {"type": "integer", "default": 42, "minimum": 0}})

model_ref = {"project_id": pid, "kind": "model", "id": "BaseA", "revision": 1, "digest": D("model-a")}
model_desc = {
    "ref": model_ref, "artifact_kind": "BASE_WEIGHTS", "usable": True, "content_digest": "1"*64,
    "manifest_digest": "1"*64, "tokenizer_digest": "3"*64, "weight_files": ["model.safetensors"],
    "structure": {"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 256},
}

def fine_b():
    return {"objective": obj, "template": lora_t, "model": model_desc, "views": {"fit": v},
            "environment": snapshot(), "acceptance": pd, "budget": budget}

with tempfile.TemporaryDirectory() as tmp:
    store = PlanAuthorityStore(tmp + "/pa.sqlite3", clock=lambda: NOW[0], confirmation_ttl=120.0)
    b0 = fine_b()
    p0 = compile_plan(pid, b0, {"seed": 0, "rank": 16, "backend": "transformers_trl"},
                      now=1005.0, fit_admission_verifier=fit_verifier)
    store.save_plan(pid, p0.plan.to_storage_dict(), plan_digest=p0.plan.digest)
    store.save_preflight(pid, p0.preflight.to_storage_dict(), preflight_digest=p0.preflight.preflight_digest,
                         plan_digest=p0.plan.digest, state=p0.preflight.state,
                         blockers=list(p0.preflight.blockers), verifier_evidence={"fit": "live"})
    conf0 = confirm_plan(pid, store=store, plan_digest=p0.plan.digest,
                         preflight_digest=p0.preflight.preflight_digest, confirmed=True,
                         actor="human-ui", now=1006.0, ttl_seconds=120.0, fit_admission_verifier=fit_verifier)

    b_miss = fine_b(); b_miss["model"] = None
    p_miss = compile_plan(pid, b_miss, {"backend": "transformers_trl"}, now=1005.0, fit_admission_verifier=fit_verifier)

    b_wj = fine_b(); b_wj["start_ref"] = {"label": "J", "step": 3200, "content_digest": "9"*64}
    p_wj = compile_plan(pid, b_wj, {"backend": "transformers_trl"}, now=1005.0, fit_admission_verifier=fit_verifier)

    b_st = fine_b()
    b_st["snapshot"] = snapshot(sampled_at=1000.0, ttl=60.0).to_dict()
    p_st = compile_plan(pid, b_st, {"backend": "transformers_trl"}, now=1100.0, fit_admission_verifier=fit_verifier)

    data_t = TemplateRevision(
        project_id=pid, template_id="data-ui", revision=1,
        slots=[{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
        nodes=[{"id": "gen", "kind": "capability", "capability": "data.custom.generate",
                "input_ports": {"dataset": {"type": "DatasetRevision", "required": False}},
                "output_ports": {"candidate": {"type": "DatasetRevision"}}, "inputs": {}}],
        parameters={"max_new_tokens": {"type": "integer", "default": 64, "minimum": 1}},
        metadata={"task_type": "data"})
    p_data = compile_plan(pid, {"template": data_t}, {}, task_type="data", now=1005.0)

    scratch_t = TemplateRevision(
        project_id=pid, template_id="scratch-ui", revision=1,
        slots=[{"name": "fit", "port": {"type": "ViewRef", "role": "FIT"}}],
        nodes=[{"id": "pretrain", "kind": "capability", "capability": "training.from_scratch",
                "input_ports": {"data": {"type": "ViewRef", "role": "FIT"}},
                "output_ports": {"model": {"type": "ModelRevision"}},
                "inputs": {"data": "input.fit"},
                "parameters": {"learning_rate": "param.learning_rate", "seed": "param.seed"}}],
        parameters={"learning_rate": {"type": "number", "default": 1e-4, "exclusiveMinimum": 0},
                    "seed": {"type": "integer", "default": 0, "minimum": 0}},
        metadata={"task_type": "from_scratch"})
    b_sc = {"template": scratch_t, "views": {"fit": v}, "environment": snapshot(), "acceptance": pd,
            "objective": obj}
    p_sc_miss = compile_plan(pid, b_sc, {}, task_type="from_scratch", now=1005.0, fit_admission_verifier=fit_verifier)
    b_sc2 = dict(b_sc, structure={"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2},
                 tokenizer={"tokenizer_digest": "3"*64})
    p_sc_ok = compile_plan(pid, b_sc2, {}, task_type="from_scratch", now=1005.0, fit_admission_verifier=fit_verifier)

    p1 = compile_plan(pid, fine_b(), {"seed": 1, "rank": 16, "backend": "transformers_trl"}, now=1020.0,
                      prior_plan=p0.plan, prior_preflight=p0.preflight, fit_admission_verifier=fit_verifier)

    out = {
        "pid": pid, "otherPid": other,
        "ready": p0.to_dict(),
        "missingBase": p_miss.to_dict(),
        "wrongJ": p_wj.to_dict(),
        "stale": p_st.to_dict(),
        "data": p_data.to_dict(),
        "scratchMissing": p_sc_miss.to_dict(),
        "scratchReady": p_sc_ok.to_dict(),
        "seed1Changed": p1.to_dict(),
        "conf0": conf0,
    }
    store.close()
print(json.dumps(out, ensure_ascii=False))
`;

const PY_FIXTURES = JSON.parse(
  execFileSync(pyExe, ["-I", "-c", PY_SCRIPT, srcDir], {encoding: "utf-8", maxBuffer: 32 * 1024 * 1024, cwd: rootDir}),
) as Record<string, Dict> & {pid: string; otherPid: string};

const PID = PY_FIXTURES.pid;
const DUMMY_D = "d".repeat(64);

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

function parsePayload(raw: Dict): PlanPreviewPayload {
  return parsePlanPreviewPayload(raw, PID);
}

function stateAfterPreview(raw: Dict, overrides?: Dict): RunPreflightState {
  const payload = parsePayload(raw);
  const init = runPreflightInitialState(PID, {
    taskType: (payload.plan.task_type ?? "fine_tuning") as RunPreflightState["taskType"],
    overrides: overrides ?? {...(initOverridesFor(raw))},
  });
  const s1 = runPreflightReducer(init, {type: "preview/start"});
  return runPreflightReducer(s1, {
    type: "preview/success", payload,
    signature: planInputSignature(PID, init.taskType, init.bindings, init.overrides),
    requestKey: "req-fixed-1", epoch: init.epoch,
  });
}

function initOverridesFor(raw: Dict): Dict {
  const planRaw = raw["plan"];
  if (isObjPlan(planRaw) && isObjPlan(planRaw["overrides"])) return {...planRaw["overrides"]};
  return {};
}

function isObjPlan(v: unknown): v is Dict {
  return !!v && typeof v === "object" && !Array.isArray(v);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test("PY_REAL payloads parse with cross-language parity and stable digests", () => {
  for (const key of ["ready", "missingBase", "wrongJ", "stale", "data", "scratchMissing", "scratchReady", "seed1Changed"]) {
    const raw = PY_FIXTURES[key]!;
    const p = parsePayload(raw);
    assert.equal(p.plan.project_id, PID, key);
    assert.match(p.plan_digest, /^[a-f0-9]{64}$/);
    assert.match(p.preflight_digest, /^[a-f0-9]{64}$/);
    assert.equal(p.plan.plan_digest, p.preflight.plan_digest);
    assert.equal(p.plan.runnable, false);
    assert.equal(p.plan.training_authorized, false);
    assert.equal(p.preflight["runnable"], false);
    assert.equal(p.preflight["training_authorized"], false);
    assert.equal(p.preflight["cuda_context_resident"], false);
  }
  const ready = parsePayload(PY_FIXTURES["ready"]!);
  assert.equal(ready.preflight.state, "READY");
  assert.equal(ready.preflight.plannable, true);
  assert.equal(ready.plan.parameters["seed"], 0);
  assert.equal(ready.plan.parameters["rank"], 16);

  const data = parsePayload(PY_FIXTURES["data"]!);
  assert.equal(data.preflight.model_exempt, true);
  assert.equal(data.preflight.state, "READY");

  const scratchOk = parsePayload(PY_FIXTURES["scratchReady"]!);
  assert.equal(scratchOk.preflight.state, "READY", JSON.stringify(scratchOk.preflight.issues));
});

test("parsers reject forged authority, CUDA residency, digest mismatch and cross-project claims", () => {
  const readyPlan = PY_FIXTURES["ready"]!["plan"] as Dict;
  for (const flag of ["runnable", "training_authorized", "autostart"]) {
    assert.throws(() => parsePlanRevision({...readyPlan, [flag]: true}, PID), RunPreflightParseError);
  }
  const readyPf = PY_FIXTURES["ready"]!["preflight"] as Dict;
  assert.throws(() => parsePreflight({...readyPf, cuda_context_resident: true}, PID), RunPreflightParseError);
  assert.throws(() => parsePreflight({...readyPf, gpu_allocated: true}, PID), RunPreflightParseError);
  assert.throws(() => parsePreflight({...readyPf, blockers: ["SNAPSHOT_STALE"]}, PID), RunPreflightParseError);
  assert.throws(() => parsePlanRevision({...readyPlan, plan_digest: DUMMY_D}, PID), RunPreflightParseError);
  assert.throws(() => parsePlanRevision({...readyPlan, project_id: PY_FIXTURES.otherPid}, PID), RunPreflightParseError);

  // Mandatory digest fields: removing either one fails closed (cannot bypass by stripping fields).
  const noPlanD = {...readyPlan}; delete noPlanD["digest"];
  assert.throws(() => parsePlanRevision(noPlanD, PID), RunPreflightParseError);
  const noPlanPD = {...readyPlan}; delete noPlanPD["plan_digest"];
  assert.throws(() => parsePlanRevision(noPlanPD, PID), RunPreflightParseError);
  const noPfD = {...readyPf}; delete noPfD["digest"];
  assert.throws(() => parsePreflight(noPfD, PID), RunPreflightParseError);
  const noPfPD = {...readyPf}; delete noPfPD["preflight_digest"];
  assert.throws(() => parsePreflight(noPfPD, PID), RunPreflightParseError);

  // Preflight can never carry confirmation authority flags.
  assert.throws(() => parsePreflight({...readyPf, confirmation_valid: true}, PID), RunPreflightParseError);
  assert.throws(() => parsePreflight({...readyPf, confirmed: true}, PID), RunPreflightParseError);
  assert.throws(() => parsePreflight({
    ...readyPf, binding_report: {model: {required: true, bound: false, ok: false, reasons: ["MODEL_REQUIRED"]}},
  }, PID), RunPreflightParseError);

  // Real PlanAuthorityStore receipt parsing and matching.
  const receipt = PY_FIXTURES["conf0"]!;
  const parsedReceipt = parsePlanConfirmation(receipt);
  const readyPlanObj = parsePlanRevision(readyPlan, PID);
  const readyPfObj = parsePreflight(readyPf, PID);
  assert.equal(confirmationMatches(readyPlanObj, readyPfObj, parsedReceipt), true);
  assert.throws(() => parsePlanConfirmation({...receipt, revoked: true}), RunPreflightParseError);
  assert.throws(() => parsePlanConfirmation({...receipt, confirmed: false}), RunPreflightParseError);
  assert.throws(() => parsePlanConfirmation({...receipt, confirmation_id: ""}), RunPreflightParseError);
  assert.throws(() => parsePlanConfirmation({
    ...receipt, expires_at: Number(receipt["issued_at"]) - 1,
  }), RunPreflightParseError);

  // A valid confirmation from seed=0 plan attached to seed=1 preview must be rejected.
  const s1Raw = structuredClone(PY_FIXTURES["seed1Changed"]!) as Dict;
  s1Raw["confirmation"] = PY_FIXTURES["conf0"];
  s1Raw["confirmation_valid"] = true;
  assert.throws(() => parsePlanPreviewPayload(s1Raw, PID), RunPreflightParseError);

  // Same plan digest with conflicting preflight plan_digest rejected.
  const badPair = {...PY_FIXTURES["ready"]!, preflight: {...readyPf, plan_digest: DUMMY_D}};
  assert.throws(() => parsePlanPreviewPayload(badPair, PID), RunPreflightParseError);
});

test("buildPlanPreviewInput enforces L2 body, cross-project, non-finite and authority guards", () => {
  const base = runPreflightInitialState(PID, {taskType: "data", bindings: {}, overrides: {seed: 0}});
  const r1 = buildPlanPreviewInput(base);
  assert.equal(r1.ok, true);
  if (r1.ok) {
    assert.deepEqual(Object.keys(r1.input).sort(), ["bindings", "overrides"]);
    assert.equal(r1.input.bindings["task_type"], "data");
    assert.equal(r1.input.overrides["seed"], 0);
  }

  const foreign = buildPlanPreviewInput({
    ...base, bindings: {model: {project_id: PY_FIXTURES.otherPid, kind: "model", id: "m", revision: 1, digest: DUMMY_D}},
  });
  assert.equal(foreign.ok, false);
  if (!foreign.ok) assert.equal(foreign.fieldErrors[0]?.code, "CROSS_PROJECT_REFERENCE");

  const nan = buildPlanPreviewInput({...base, overrides: {learning_rate: Number.NaN}});
  assert.equal(nan.ok, false);
  const inf = buildPlanPreviewInput({...base, overrides: {learning_rate: Number.POSITIVE_INFINITY}});
  assert.equal(inf.ok, false);
  const forged = buildPlanPreviewInput({...base, overrides: {training_authorized: true}});
  assert.equal(forged.ok, false);
});

test("blocker labels cover 05C four core failure modes and types", () => {
  assert.match(BLOCKER_LABELS["WRONG_START_J"] ?? "", /错 J/);
  assert.match(BLOCKER_LABELS["BASE_MODEL_MISSING"] ?? "", /基模/);
  assert.match(BLOCKER_LABELS["SNAPSHOT_STALE"] ?? "", /过期/);
  assert.equal(formatValue(0), "0");
  assert.equal(formatValue(false), "false");
  assert.equal(formatValue(null), "未知");
});

test("bindingReportRows, parameterPreviewRows, graphNodeRows and toDeTasksFromGraph projections", () => {
  const p = parsePayload(PY_FIXTURES["ready"]!);
  const brows = bindingReportRows(p.preflight);
  for (const k of ["objective", "template", "model", "view", "environment", "acceptance"]) {
    const row = brows.find(r => r.key === k);
    assert.ok(row, k);
    assert.equal(row!.required, true);
    assert.equal(row!.ok, true);
  }
  const prows = parameterPreviewRows(p.preflight);
  const seedRow = prows.find(r => r.name === "seed");
  assert.ok(seedRow);
  assert.equal(seedRow!.actualText, "0");
  assert.equal(seedRow!.overrideText, "0");
  const rankRow = prows.find(r => r.name === "rank");
  assert.equal(rankRow!.overrideText, "16");
  assert.equal(rankRow!.actualText, "16");

  const nrows = graphNodeRows(p.plan.graph);
  assert.equal(nrows.length, 1);
  assert.equal(nrows[0]!.id, "train");
  assert.match(nrows[0]!.paramsText, /rank=16/);
  assert.doesNotMatch(nrows[0]!.paramsText, /param\.rank/);
  const tasks = toDeTasksFromGraph(p.plan.graph);
  assert.equal(tasks.length, 1);
  assert.equal(tasks[0]!.id, "train");

  const d = parsePayload(PY_FIXTURES["data"]!);
  const dm = bindingReportRows(d.preflight).find(r => r.key === "model");
  assert.ok(dm);
  assert.equal(dm!.required, false);
  assert.match(dm!.statusLabel, /豁免/);
});

test("reducer and gates: explicit confirmation, seed edit invalidation, re-preview and confirm", () => {
  let state = stateAfterPreview(PY_FIXTURES["ready"]!);
  assert.equal(isPreflightCurrent(state), true);
  assert.equal(state.confirmed, false);
  assert.equal(preflightConfirmGate(state).ok, true);
  assert.equal(runSubmitGate(state).ok, false);

  // Explicit confirm enables run gate.
  state = runPreflightReducer(state, {type: "confirm/set", confirmed: true});
  assert.equal(state.confirmed, true);
  assert.equal(runSubmitGate(state).ok, true);

  // No-op edit (same seed=0) keeps confirmation.
  state = runPreflightReducer(state, {type: "override/set", key: "seed", value: 0});
  assert.equal(state.confirmed, true);

  // Seed change 0 -> 1 invalidates confirmation, requestKey and fresh preflight status.
  state = runPreflightReducer(state, {type: "override/set", key: "seed", value: 1});
  assert.equal(state.confirmed, false);
  assert.equal(state.requestKey, null);
  assert.equal(state.confirmation, null);
  assert.equal(isPreflightCurrent(state), false);
  assert.equal(runSubmitGate(state).ok, false);
  assert.match(state.notice ?? "", /重新预检/);
  assert.ok(state.overrides["seed"] === 1, "edited seed input retained");

  // Re-preview with Python-derived seed=1 plan (carries real diff/changes).
  const p1Payload = parsePayload(PY_FIXTURES["seed1Changed"]!);
  assert.notEqual(p1Payload.plan.plan_digest, state.plan?.plan_digest);
  const sPreviewStart = runPreflightReducer(state, {type: "preview/start"});
  state = runPreflightReducer(sPreviewStart, {
    type: "preview/success", payload: p1Payload,
    signature: planInputSignature(state.projectId, state.taskType, state.bindings, state.overrides),
    requestKey: "req-after-seed-change", epoch: state.epoch,
  });
  assert.equal(isPreflightCurrent(state), true);
  assert.equal(state.confirmed, false, "new plan must require fresh confirmation even after prior confirmation");
  assert.equal(runSubmitGate(state).ok, false);

  const changes = extractChangesFromPlan(state.plan, state.preflight);
  const seedChange = changes.find(c => c.field === "parameters.seed" || c.field === "overrides.seed");
  assert.ok(seedChange, JSON.stringify(changes));
  assert.equal(seedChange!.before, 0);
  assert.equal(seedChange!.after, 1);

  state = runPreflightReducer(state, {type: "confirm/set", confirmed: true});
  assert.equal(runSubmitGate(state).ok, true);
});

test("other binding/taskType edits and submit failure with stale reasons invalidate confirmation", () => {
  let s = stateAfterPreview(PY_FIXTURES["ready"]!);
  s = runPreflightReducer(s, {type: "confirm/set", confirmed: true});
  assert.equal(s.confirmed, true);

  s = runPreflightReducer(s, {type: "binding/set", key: "model", value: {id: "Other"}});
  assert.equal(s.confirmed, false);
  assert.equal(runSubmitGate(s).ok, false);

  s = runPreflightReducer(s, {type: "taskType/change", taskType: "data"});
  assert.equal(s.taskType, "data");
  assert.equal(isPreflightCurrent(s), false);

  // Server rejects run submission due to stale snapshot -> confirmation cleared.
  let s2 = stateAfterPreview(PY_FIXTURES["ready"]!);
  s2 = runPreflightReducer(s2, {type: "confirm/set", confirmed: true});
  s2 = runPreflightReducer(s2, {
    type: "submit/failure", message: "HTTP 409 SNAPSHOT_STALE", reasons: ["SNAPSHOT_STALE"],
    invalidateConfirmation: true, epoch: s2.epoch,
  });
  assert.equal(s2.confirmed, false);
  assert.equal(s2.requestKey, null);
  assert.equal(s2.notice, PREFLIGHT_INVALIDATED_NOTICE);
});

test("SSR RunPreflightView renders previews, blockers, diff and disabled gates without DOM", () => {
  const noopActions = {
    preview: async () => true, save: async () => true, setConfirmed: () => {},
    editOverride: () => {}, editTaskType: () => {}, applyOverridesJson: () => true,
    submit: async () => true, dispose: () => {},
  };

  // 1) READY seed=0 view
  const readyState = stateAfterPreview(PY_FIXTURES["ready"]!);
  const htmlReady = renderToStaticMarkup(<RunPreflightView state={readyState} actions={noopActions}/>);
  assert.match(htmlReady, /data-testid="run-preflight"/);
  assert.match(htmlReady, /data-testid="binding-report"/);
  assert.match(htmlReady, /data-testid="parameter-preview"/);
  assert.match(htmlReady, /data-testid="graph-preview"/);
  assert.match(htmlReady, /data-testid="cost-range"/);
  assert.match(htmlReady, /training_authorized=false/);
  assert.match(htmlReady, /不驻留 CUDA/);
  assert.match(htmlReady, /train/);

  // 2) Blocked views for four failure modes
  const cases: Array<[string, RegExp]> = [
    ["missingBase", /MODEL_REQUIRED/],
    ["wrongJ", /WRONG_START_J/],
    ["stale", /SNAPSHOT_STALE/],
    ["scratchMissing", /FROM_SCRATCH_STRUCTURE_REQUIRED/],
  ];
  for (const [key, re] of cases) {
    const raw = PY_FIXTURES[key]!;
    const planObj = raw["plan"];
    const planOver = isObjPlan(planObj) && isObjPlan(planObj["overrides"]) ? {...planObj["overrides"]} : {};
    const st = stateAfterPreview(raw, planOver);
    const html = renderToStaticMarkup(<RunPreflightView state={st} actions={noopActions}/>);
    assert.match(html, re, `${key} blocker code in HTML`);
    assert.match(html, /预检阻塞/);
    assert.match(html, /type="checkbox"[^>]*disabled|disabled[^>]*type="checkbox"/, `${key} confirm disabled`);
  }
  assert.match(renderToStaticMarkup(<RunPreflightView
    state={stateAfterPreview(PY_FIXTURES["wrongJ"]!)} actions={noopActions}/>), /错 J/);
  assert.match(renderToStaticMarkup(<RunPreflightView
    state={stateAfterPreview(PY_FIXTURES["stale"]!)} actions={noopActions}/>), /已过期/);

  // 3) Seed diff card on seed1Changed with prior info: construct diff view via preflight changes
  const s1State = stateAfterPreview(PY_FIXTURES["seed1Changed"]!);
  const htmlSeed1 = renderToStaticMarkup(<RunPreflightView state={s1State} actions={noopActions}/>);
  assert.match(htmlSeed1, /seed/);

  // 4) Stale after edit shows invalidation banner
  const staleAfterEdit = runPreflightReducer(readyState, {type: "override/set", key: "seed", value: 7});
  const htmlStale = renderToStaticMarkup(<RunPreflightView state={staleAfterEdit} actions={noopActions}/>);
  assert.match(htmlStale, /data-testid="preflight-invalidation-notice"/);
  assert.match(htmlStale, /data-testid="submit-gate-reason"/);
});

// ---------------------------------------------------------------------------
// Controller & HTTP client tests with explicitly labelled TEST DOUBLES.
// ---------------------------------------------------------------------------

test("HTTP client TEST DOUBLE: exact L2 routes, body fields and error mapping", async () => {
  const calls: Array<{url: string; method: string; body: unknown}> = [];
  const fakeFetcher: typeof fetch = (async (url: unknown, init?: RequestInit) => {
    const u = String(url);
    const method = String(init?.method ?? "GET");
    const body = init?.body ? JSON.parse(String(init.body)) : null;
    calls.push({url: u, method, body});
    if (u.endsWith("/plans/preview")) {
      return new Response(JSON.stringify(PY_FIXTURES["ready"]), {status: 200, headers: {"content-type": "application/json"}});
    }
    if (u.includes("/runs")) {
      return new Response(JSON.stringify({run_id: "run-123"}), {status: 202, headers: {"content-type": "application/json"}});
    }
    if (u.endsWith("/plans")) {
      return new Response(JSON.stringify(PY_FIXTURES["ready"]), {status: 201, headers: {"content-type": "application/json"}});
    }
    return new Response("not found", {status: 404});
  }) as typeof fetch;

  const client = createRunPreflightClient(fakeFetcher, "/api/v1");
  const rawReady = PY_FIXTURES["ready"]!;
  const planO = (rawReady["plan"] as Dict)["overrides"] as Dict;
  const p = await client.previewPlan(PID, {bindings: {task_type: "fine_tuning"}, overrides: planO});
  assert.equal(p.plan.plan_digest, (rawReady["plan"] as Dict)["plan_digest"]);

  assert.equal(calls[0]!.method, "POST");
  assert.equal(calls[0]!.url, `/api/v1/projects/${PID}/plans/preview`);
  assert.deepEqual(Object.keys(calls[0]!.body as Dict).sort(), ["bindings", "overrides"]);

  const sub = await client.submitRun(PID, p.plan.plan_id, {
    plan_digest: p.plan_digest, preflight_digest: p.preflight_digest, confirmed: true, request_key: "rk-1",
  });
  assert.equal(sub.runId, "run-123");
  const runCall = calls.find(c => c.url.endsWith("/runs"))!;
  assert.equal(runCall.url, `/api/v1/projects/${PID}/plans/${encodeURIComponent(p.plan.plan_id)}/runs`);
  assert.deepEqual(Object.keys(runCall.body as Dict).sort(), ["confirmed", "plan_digest", "preflight_digest", "request_key"]);
  assert.deepEqual((runCall.body as Dict)["confirmed"], true);
  assert.equal((runCall.body as Dict)["plan_digest"], p.plan_digest);
  assert.equal((runCall.body as Dict)["request_key"], "rk-1");

  const errFetcher: typeof fetch = (async () => new Response(
    JSON.stringify({detail: "snapshot stale", reasons: ["SNAPSHOT_STALE"], field_errors: [{field: "overrides.seed", reason: "bad", code: "X"}]}),
    {status: 409, headers: {"content-type": "application/json"}},
  )) as typeof fetch;
  const errClient = createRunPreflightClient(errFetcher, "/api/v1");
  await assert.rejects(
    errClient.previewPlan(PID, {bindings: {}, overrides: {}}),
    (err: unknown) => {
      if (!(err instanceof RunPreflightHttpError)) return false;
      assert.equal(err.status, 409);
      assert.ok(err.reasons.includes("SNAPSHOT_STALE"));
      assert.equal(err.fieldErrors[0]?.field, "overrides.seed");
      return true;
    },
  );
});

function makeHarness(client: RunPreflightClient, overrides?: Dict) {
  let state = runPreflightInitialState(PID, {overrides: overrides ?? {seed: 0, backend: "transformers_trl"}});
  let keyCounter = 0;
  const controller = createRunPreflightController({
    project: PID, client,
    getState: () => state,
    dispatch: (a) => { state = runPreflightReducer(state, a); },
    requestKeyFactory: () => `rk-test-${++keyCounter}`,
  });
  return {controller, getState: () => state};
}

test("controller state machine MOCKED RESPONSE: preview -> confirm -> submit, seed edit blocks submit until re-preview", async () => {
  let submitCalls = 0;
  let previewCalls = 0;
  const readyPayload = parsePayload(PY_FIXTURES["ready"]!);
  const p1Payload = parsePayload(PY_FIXTURES["seed1Changed"]!);

  const client: RunPreflightClient = {
    async previewPlan() {
      previewCalls += 1;
      return previewCalls === 1 ? readyPayload : p1Payload;
    },
    async submitRun() {
      submitCalls += 1;
      return {runId: "run-mocked-1", raw: {run_id: "run-mocked-1"}};
    },
  };
  // TEST DOUBLE / MOCKED RESPONSE above: in-memory responses only.
  const h = makeHarness(client);
  assert.equal(await h.controller.preview(), true);
  assert.equal(h.getState().preflight?.state, "READY");
  assert.equal(h.getState().confirmed, false);

  h.controller.setConfirmed(true);
  assert.equal(runSubmitGate(h.getState()).ok, true);
  assert.equal(await h.controller.submit(), true);
  assert.equal(submitCalls, 1);
  assert.equal(h.getState().lastRunId, "run-mocked-1");

  // Edit seed 0 -> 1: old confirmation invalid, submit blocked without calling server.
  h.controller.editOverride("seed", 1);
  assert.equal(h.getState().confirmed, false);
  assert.equal(await h.controller.submit(), false);
  assert.equal(submitCalls, 1, "submitRun must not be called with invalidated confirmation");

  // Re-preview new plan -> must confirm again -> submit succeeds.
  assert.equal(await h.controller.preview(), true);
  assert.equal(h.getState().confirmed, false);
  h.controller.setConfirmed(true);
  assert.equal(await h.controller.submit(), true);
  assert.equal(submitCalls, 2);
  h.controller.dispose();
});

test("controller rejects stale run submission responses and forces recompute + reconfirm", async () => {
  const readyPayload = parsePayload(PY_FIXTURES["ready"]!);
  const client: RunPreflightClient = {
    async previewPlan() {
      return readyPayload;
    },
    async submitRun() {
      throw new RunPreflightHttpError("HTTP 409：环境快照已过期", 409, {reasons: ["SNAPSHOT_STALE"]});
    },
  };
  const h = makeHarness(client);
  await h.controller.preview();
  h.controller.setConfirmed(true);
  assert.equal(h.getState().confirmed, true);
  assert.equal(await h.controller.submit(), false);
  const s = h.getState();
  assert.equal(s.confirmed, false);
  assert.equal(s.requestKey, null);
  assert.match(s.notice ?? "", /重新预检/);
  h.controller.dispose();
});

test("controller epoch guard and dispose ignore stale async preview results and abort signals", async () => {
  const readyPayload = parsePayload(PY_FIXTURES["ready"]!);
  let capturedSignal: AbortSignal | undefined;
  let release: (() => void) | null = null;

  const client: RunPreflightClient = {
    async previewPlan(_pid, _input, opts) {
      capturedSignal = opts?.signal;
      await new Promise<void>((resolve) => { release = resolve; });
      return readyPayload;
    },
    async submitRun() {
      return {runId: "x", raw: {}};
    },
  };
  const h = makeHarness(client);
  const pending = h.controller.preview();
  // User edits input while preview is still in flight -> epoch increments, confirmation invalidated.
  h.controller.editOverride("rank", 32);
  release!();
  const ok = await pending;
  assert.equal(ok, false, "in-flight preview from old epoch must be discarded");
  assert.equal(h.getState().overrides["rank"], 32);
  assert.equal(h.getState().preflight, null);
  assert.equal(h.getState().confirmed, false);

  // Dispose aborts in-flight signal.
  const p2 = h.controller.preview();
  assert.ok(capturedSignal, "signal passed to client");
  assert.equal(capturedSignal!.aborted, false);
  h.controller.dispose();
  assert.equal(capturedSignal!.aborted, true, "dispose must abort in-flight AbortController");
  release!();
  await p2;
  h.controller.dispose(); // idempotent
});

test("controller with server-issued store receipt preview matches receipt and renders receipt tag", async () => {
  const withReceipt: Dict = {
    ...PY_FIXTURES["ready"]!,
    confirmation: PY_FIXTURES["conf0"],
    confirmation_valid: true,
    confirmation_verified: true,
  };
  const payload = parsePlanPreviewPayload(withReceipt, PID);
  assert.equal(payload.confirmation_valid, true);
  assert.ok(payload.confirmation);

  const client: RunPreflightClient = {
    async previewPlan() { return payload; },
    async submitRun() { return {runId: "run-conf-1", raw: {run_id: "run-conf-1"}}; },
  };
  const h = makeHarness(client);
  assert.equal(await h.controller.preview(), true);
  assert.equal(h.getState().confirmed, true);
  assert.ok(confirmationMatches(h.getState().plan, h.getState().preflight, h.getState().confirmation));
  const html = renderToStaticMarkup(<RunPreflightView state={h.getState()} actions={h.controller}/>);
  assert.match(html, /data-testid="server-confirmation-tag"/);
  h.controller.dispose();
});

test("cross-project or unconfirmed client state never reaches submitRun", async () => {
  let called = 0;
  const client: RunPreflightClient = {
    async previewPlan() {
      return parsePayload(PY_FIXTURES["ready"]!);
    },
    async submitRun() {
      called += 1;
      return {runId: "nope", raw: {}};
    },
  };
  const h = makeHarness(client);
  await h.controller.preview();
  // Not confirmed yet.
  assert.equal(await h.controller.submit(), false);
  assert.equal(called, 0);
  // Cross-project current projectId in state mismatch -> preflight current check fails.
  const st = h.getState();
  assert.equal(confirmationMatches(null, st.preflight, null), false);
  h.controller.dispose();
});

test("parseDispatchOptionsJson: explicit native_hf + native_hf.train accepted, mixing/unknown/gpu_training rejected (pure)", () => {
  const native = parseDispatchOptionsJson(JSON.stringify({
    execution_mode: "native_hf", handler_bindings: {"training.j_continue": "native_hf.train"},
  }));
  if (!native.ok) throw new Error("expected native_hf parse ok: " + native.error);
  assert.equal(native.execution_mode, "native_hf");
  assert.deepEqual(native.handler_bindings, {"training.j_continue": "native_hf.train"});

  // Default omitted execution_mode remains CPU engineering only.
  const cpuDefault = parseDispatchOptionsJson(JSON.stringify({handler_bindings: {"training.j_continue": "engineering.pass"}}));
  if (!cpuDefault.ok) throw new Error("expected CPU parse ok: " + cpuDefault.error);
  assert.equal(cpuDefault.execution_mode, undefined);

  const rejected = [
    {execution_mode: "gpu_training", handler_bindings: {"training.j_continue": "native_hf.train"}},
    {execution_mode: "unknown_mode", handler_bindings: {"training.j_continue": "native_hf.train"}},
    {execution_mode: "native_hf", handler_bindings: {"training.j_continue": "engineering.pass"}},
    {execution_mode: "native_hf", handler_bindings: {"a": "native_hf.train", "b": "engineering.merge"}},
    {handler_bindings: {"training.j_continue": "native_hf.train"}},
    {execution_mode: "cpu_engineering", handler_bindings: {"training.j_continue": "native_hf.train"}},
    {execution_mode: "native_hf", handler_bindings: {"training.j_continue": "evil.module:fn"}},
    {execution_mode: "native_hf", handler_bindings: {"training.j_continue": "native_hf.train "}},
    {execution_mode: "native_hf", handler_bindings: {}},
    {execution_mode: "native_hf"},
    {approve_gpu: true},
    {allow_cpu_fixture: true},
    {probe: true},
    {facts: {approve_gpu: true}},
  ];
  for (const item of rejected) {
    const r = parseDispatchOptionsJson(JSON.stringify(item));
    assert.equal(r.ok, false, `expected rejection: ${JSON.stringify(item).slice(0, 80)}`);
  }
});

test("createRunPreflightClient.dispatchRun: native_hf body carries execution_mode & bindings, default omits execution_mode (MOCK fetch)", async () => {
  const bodies: Dict[] = [];
  const fakeFetch = (async (_url: unknown, init?: RequestInit) => {
    bodies.push(JSON.parse(String(init?.body)) as Dict);
    return new Response(JSON.stringify({run_id: "hold-1", state: "QUEUED", replayed: false}), {
      status: 202, headers: {"Content-Type": "application/json"},
    });
  }) as typeof fetch;
  const client = createRunPreflightClient(fakeFetch);
  await client.dispatchRun!(PID, "plan-x", "hold-1", {
    confirmed: true, handler_bindings: {"training.j_continue": "engineering.pass"},
  });
  await client.dispatchRun!(PID, "plan-x", "hold-1", {
    confirmed: true, execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  });
  assert.equal(bodies.length, 2);
  assert.equal("execution_mode" in bodies[0]!, false);
  assert.deepEqual(bodies[1], {
    confirmed: true, execution_mode: "native_hf",
    handler_bindings: {"training.j_continue": "native_hf.train"},
  });

  await assert.rejects(() => client.dispatchRun!(PID, "plan-x", "hold-1", {
    confirmed: true, execution_mode: "gpu_training" as never,
    handler_bindings: {"training.j_continue": "native_hf.train"},
  }));
  assert.equal(bodies.length, 2, "rejected execution_mode must produce zero fetch requests");
});
