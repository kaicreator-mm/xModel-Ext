/**
 * R6 09B UI / client / parser tests (Node tsx --test).
 *
 * Layers:
 *  A. Pure model builders, request/diff helpers and strict fail-closed parsers on
 *     deterministic REAL Python-generated fixture (`r6_09b_web_fixtures.json`), plus
 *     05B `normalizeTemplateProposal` / `cleanChatProposal` compatibility of `chat_proposal`.
 *  B. SSR mount checks — zero client calls / zero fetch during renderToStaticMarkup;
 *     original `IterationPanel` intact; `IterationPanel.tsx` and `templates/index.ts` re-exports;
 *     `TemplateDesignerPanel` optional `initialSessionId` additive compatibility.
 *  C. REAL live FastAPI (uvicorn TCP on 127.0.0.1, real SQLite, real 05C/06A plan runs & 09A
 *     ledger, real 01D ChatStore) driven by `createExperienceAdvisorHttpClient` over native
 *     fetch. Zero response mocks, zero GPU, zero external LLM (real_llm=NOT_RUN).
 * Real Chromium 1280/390 journeys live in `tests/ui/integration/r6_09b_browser.py`.
 */
import test, {after} from "node:test";
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import type {ChildProcessWithoutNullStreams} from "node:child_process";
import {existsSync, mkdirSync} from "node:fs";
import {mkdtemp, readFile, rm, writeFile} from "node:fs/promises";
import {readFileSync} from "node:fs";
import os from "node:os";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {createRequire} from "node:module";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

import {ExperienceAdvisorPanel as DirectPanel} from "../../../apps/web/src/templates/ExperienceAdvisorPanel.tsx";
import {
  IterationPanel, ExperienceAdvisorPanel as IterationReExport,
  createExperienceAdvisorHttpClient as iterationClientFactory,
} from "../../../apps/web/src/IterationPanel.tsx";
import {
  ExperienceAdvisorPanel as IndexPanel, createExperienceAdvisorHttpClient, findForbiddenChatKey,
  normalizeTemplateProposal, cleanChatProposal, parseAdvice, parseAdviceEnvelope, parseExtractResult,
  parseRejectResult, parseSearchResult, ExperienceAdvisorParseError, ExperienceAdvisorHttpError,
} from "../../../apps/web/src/templates/index.ts";
import type {ExperienceAdvisorClient} from "../../../apps/web/src/templates/index.ts";
import {TemplateDesignerPanel} from "../../../apps/web/src/templates/TemplateDesigner.tsx";
import {
  buildAdviceRequest, buildFiltersPayload, buildObjectivePayload, canSubmitReject,
  defaultFilterForm, deterministicRequestKey, planTemplateSessionBridge, projectScopedResetSnapshot,
  summarizeRejectDiff,
} from "../../../apps/web/src/templates/experienceAdvisorModel.ts";
import {parseDecisionList} from "../../../apps/web/src/templates/experienceAdvisorTypes.ts";
import {
  createTemplatesController, templatesInitialState, templatesReducer,
} from "../../../apps/web/src/templates/controller.ts";

type Dict = Record<string, any>;

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const fx = JSON.parse(
  readFileSync(path.join(REPO, "tests", "contracts", "fixtures", "r6_09b_web_fixtures.json"), "utf-8"),
) as Dict;

function cloneJson<T>(v: T): T {
  return JSON.parse(JSON.stringify(v)) as T;
}

test("A1. model helpers build normalized objective/filters/advice and idempotency keys", () => {
  const f = defaultFilterForm();
  f.model = " hy-mt "; f.language = " zh "; f.hardware = "V100"; f.domain = ""; f.deployment = "android";
  const fp = buildFiltersPayload(f) as Dict;
  assert.equal(fp.model, "hy-mt");
  assert.equal(fp.language, "zh");
  assert.equal(fp.hardware, "V100");
  assert.equal("domain" in fp, false);

  const obj = buildObjectivePayload("proj-x", {languagesText: "zh, my", domain: "med", deployment: "android_q4", model: "m1"});
  assert.equal(obj.project_id, "proj-x");
  assert.deepEqual(obj.languages, ["zh", "my"]);
  const req = buildAdviceRequest({
    projectId: "proj-x", objectiveForm: {languagesText: "zh", domain: "d", deployment: "dep", model: ""},
    filters: f, scope: "plan", planId: "plan-1", persistChat: true, sessionId: "s1",
  }) as Dict;
  assert.equal(req.scope, "plan");
  assert.equal(req.plan_id, "plan-1");
  assert.equal(req.persist_chat, true);
  assert.equal(req.chat_intent, "diagnostic");

  assert.equal(canSubmitReject({selected: true, reason: "原因", confirmed: true, busy: false}), true);
  assert.equal(canSubmitReject({selected: true, reason: "原因", confirmed: false, busy: false}), false);
  assert.equal(canSubmitReject({selected: true, reason: " ", confirmed: true, busy: false}), false);

  const k1 = deterministicRequestKey("09brej", {b: 2, a: 1});
  const k2 = deterministicRequestKey("09brej", {a: 1, b: 2});
  assert.equal(k1, k2);
  assert.ok(k1.length <= 128 && k1.startsWith("09brej-"));
});

test("A2. real Python fixture parses for retrieval, advice, rejection and template extraction", () => {
  const pid = fx.project_id as string;
  const sg = parseSearchResult(fx.search_global, pid);
  assert.equal(sg.matched_total, 3);
  assert.equal(sg.no_similar_experience, false);
  assert.equal(sg.items.length, 3);

  const sp = parseSearchResult(fx.search_plan, pid);
  assert.ok(sp.items.every(i => i.plan_id === "plan-pos" || i.plan_digest));
  const sn = parseSearchResult(fx.search_none, pid);
  assert.equal(sn.no_similar_experience, true);
  assert.match(sn.notice, /无相似/);

  const single = parseAdvice(fx.advice_single_observation, pid);
  assert.equal(single.state, "UNKNOWN");
  assert.equal(single.suggestions.length, 0);
  assert.ok(single.hypotheses.length > 0);
  assert.ok(single.hypotheses.every(h => h.promoted === false));

  const sugg = parseAdvice(fx.advice_suggested, pid);
  assert.equal(sugg.state, "SUGGESTED");
  assert.ok(sugg.positive_refs.length >= 2);
  assert.ok(sugg.negative_refs.length >= 1);
  assert.equal(sugg.adoption, "NOT_DETERMINED");
  assert.equal(sugg.runnable, false);

  const ns = parseAdvice(fx.advice_no_similar, pid);
  assert.equal(ns.state, "NO_SIMILAR_EVIDENCE");
  assert.equal(ns.no_similar_experience, true);

  const rr = parseRejectResult(fx.reject_result, pid);
  assert.equal(rr.facts_unchanged, true);
  assert.equal(rr.diff.evidence_preserved, true);
  assert.ok(rr.diff.suggestions.removed.length >= 1);
  assert.ok(rr.diff.changed_fields.includes("learning_rate"));
  const lines = summarizeRejectDiff(rr).join("\n");
  assert.match(lines, /UNKNOWN/);
  assert.match(lines, /事实账本未改变/);

  const ex = parseExtractResult(fx.extract_result, pid);
  assert.equal(ex.valid, true);
  assert.equal(findForbiddenChatKey(ex.chat_proposal), null);
  const blob = JSON.stringify(ex.template) + JSON.stringify(ex.chat_proposal);
  for (const needle of fx.forbidden_needles as string[]) {
    assert.equal(blob.includes(needle), false, `fixture leak: ${needle}`);
  }
  // 05B compatibility: chat_proposal is directly consumable by normalizeTemplateProposal & cleanChatProposal.
  const norm = normalizeTemplateProposal(ex.chat_proposal) as Dict;
  assert.equal(norm.template_id, "tpl-09b-fixture");
  assert.equal((norm.nodes as unknown[]).length, 2);
  const n1 = (norm.nodes as Dict[]).find(n => n.id === "n1") as Dict;
  assert.equal((n1.parameters as Dict).learning_rate, 0.001);
  assert.equal((n1.parameters as Dict).seed, 0);
  const cc = cleanChatProposal("template", ex.chat_proposal) as {proposal: Dict; stripped: string[]};
  assert.equal(cc.proposal.template_id, "tpl-09b-fixture");
  assert.equal((cc.proposal.nodes as unknown[]).length, 2);
});

test("A3. strict parsers fail closed on cross-project, authority flags and forbidden chat keys", () => {
  const pid = fx.project_id as string;
  const crossProj = cloneJson(fx.search_global) as Dict;
  crossProj.project_id = "proj-OTHER";
  assert.throws(() => parseSearchResult(crossProj, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CROSS_PROJECT_RESPONSE");

  const auth = cloneJson(fx.advice_suggested) as Dict;
  auth.runnable = true;
  assert.throws(() => parseAdvice(auth, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "AUTHORITY_FLAG_REJECTED");

  const llmBad = cloneJson(fx.advice_suggested) as Dict;
  llmBad.llm = {...(llmBad.llm as Dict), real_llm: "GPT_PAID_LLM"};
  assert.throws(() => parseAdvice(llmBad, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "REAL_LLM_NOT_RUN_REQUIRED");

  const dirtyChat = cloneJson(fx.extract_result) as Dict;
  (dirtyChat.chat_proposal as Dict).run_id = "should-never-appear";
  assert.equal(findForbiddenChatKey(dirtyChat.chat_proposal) !== null, true);
  assert.throws(() => parseExtractResult(dirtyChat, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CHAT_FORBIDDEN_KEY");

  assert.ok(iterationClientFactory !== undefined);
});

test("B1. ExperienceAdvisorPanel SSR performs zero client calls and renders required sections", () => {
  let calls = 0;
  const throwingClient = new Proxy({}, {
    get() {
      return () => {
        calls += 1;
        throw new Error("client method must never be called during SSR render");
      };
    },
  }) as ExperienceAdvisorClient;
  const html = renderToStaticMarkup(React.createElement(DirectPanel, {project: "proj-ssr", client: throwingClient}));
  assert.equal(calls, 0);
  assert.match(html, /09B 经验检索与模板提取/);
  assert.match(html, /real_llm=NOT_RUN/);
  assert.match(html, /计划内查看/);
  assert.match(html, /全局检索/);
  assert.match(html, /提取脱敏模板草案/);
  for (const k of ["model", "language", "domain", "hardware", "deployment"]) {
    assert.ok(html.includes(`09b-filter-${k}`), `missing filter testid ${k}`);
  }
  assert.ok(html.includes("experience-advisor-panel"));

  // Null project SSR also renders without calls.
  const htmlNull = renderToStaticMarkup(React.createElement(DirectPanel, {project: null, client: throwingClient}));
  assert.ok(htmlNull.includes("experience-advisor-panel"));
  assert.equal(calls, 0);
});

test("B2. IterationPanel unchanged, re-exports consistent, TemplateDesignerPanel optional prop SSR safe", () => {
  assert.equal(typeof IterationPanel, "function");
  assert.equal(IterationReExport, DirectPanel);
  assert.equal(IndexPanel, DirectPanel);
  const iterHtml = renderToStaticMarkup(React.createElement(IterationPanel, {
    project: "p", client: {} as any, plan: {plan_id: "pl1", spec: {}}, existingPath: "",
    disabled: false, onSaved: () => {}, onNext: () => {},
  }));
  assert.ok(iterHtml.includes("多轮补缺"), "original IterationPanel alert text preserved");

  const tdHtml = renderToStaticMarkup(React.createElement(TemplateDesignerPanel, {project: "p"}));
  assert.ok(tdHtml.includes("r6-template-designer"));
  const tdHtml2 = renderToStaticMarkup(React.createElement(TemplateDesignerPanel, {
    project: "p", initialSessionId: "tpl_09b_session",
  }));
  assert.ok(tdHtml2.includes("r6-template-designer"));
});

test("A4. strict parsers fail closed on nested authority/adoption/project, missing pid, real_llm and decision cross-project", () => {
  const pid = fx.project_id as string;

  const missingPid = cloneJson(fx.advice_suggested) as Dict;
  delete missingPid.project_id;
  assert.throws(() => parseAdvice(missingPid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "MISSING_PROJECT_ID");

  const missingSearchPid = cloneJson(fx.search_global) as Dict;
  missingSearchPid.project_id = "";
  assert.throws(() => parseSearchResult(missingSearchPid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "MISSING_PROJECT_ID");

  const topAdopt = cloneJson(fx.advice_suggested) as Dict;
  topAdopt.adoption = "ADOPTED";
  assert.throws(() => parseAdvice(topAdopt, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "ADOPTION_FLAG_REJECTED");

  const topRealLlm = cloneJson(fx.advice_suggested) as Dict;
  topRealLlm.real_llm = "LOCAL_LLM_EXECUTED";
  assert.throws(() => parseAdvice(topRealLlm, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "REAL_LLM_NOT_RUN_REQUIRED");

  const nestedAuth = cloneJson(fx.advice_suggested) as Dict;
  (nestedAuth.suggestions as Dict[])[0].auto_promote = true;
  assert.throws(() => parseAdvice(nestedAuth, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "AUTHORITY_FLAG_REJECTED");

  const nestedAdopt = cloneJson(fx.advice_suggested) as Dict;
  (nestedAdopt.hypotheses as Dict[])[0] = {...(nestedAdopt.hypotheses as Dict[])[0], adoption: "AUTO_ADOPT"};
  assert.throws(() => parseAdvice(nestedAdopt, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "ADOPTION_FLAG_REJECTED");

  const nestedPid = cloneJson(fx.advice_suggested) as Dict;
  ((nestedPid.suggestions as Dict[])[0].parameters as Dict) = {};
  (nestedPid.suggestions as Dict[])[0].nested = {project_id: "proj-OTHER"};
  assert.throws(() => parseAdvice(nestedPid, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CROSS_PROJECT_RESPONSE");

  // before/after inside reject envelope must match top-level reject project_id even with no expected pid arg.
  const rejCross = cloneJson(fx.reject_result) as Dict;
  (rejCross.after as Dict).project_id = "proj-OTHER";
  assert.throws(() => parseRejectResult(rejCross),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CROSS_PROJECT_RESPONSE");

  const envChatCross = cloneJson({advice: fx.advice_suggested, text: "t"}) as Dict;
  (envChatCross as Dict).chat = {
    execution_started: false, training_authorized: false,
    draft: {project_id: "proj-OTHER", revision: 1, proposal: {}}, messages: [],
  };
  assert.throws(() => parseAdviceEnvelope(envChatCross, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CROSS_PROJECT_RESPONSE");

  assert.throws(() => parseDecisionList({items: [{decision_id: "d1", project_id: "proj-OTHER"}]}, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CROSS_PROJECT_RESPONSE");
  assert.throws(() => parseDecisionList({items: [{decision_id: "d1"}]}, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "MISSING_PROJECT_ID");

  const mkEnvWithRef = (ref: Dict) => ({
    advice: fx.advice_suggested,
    chat: {execution_started: false, training_authorized: false,
           draft: {project_id: pid, revision: 1, refs: [ref], proposal: {}}, messages: []},
  });
  const goodRef = {project_id: pid, kind: "template", id: "t1", revision: 1, digest: "a".repeat(64)};
  assert.throws(() => parseAdviceEnvelope(mkEnvWithRef({...goodRef, kind: "method"}), pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CHAT_REF_KIND_INVALID");
  assert.throws(() => parseAdviceEnvelope(mkEnvWithRef({...goodRef, kind: "unknown-kind"}), pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CHAT_REF_KIND_INVALID");
  assert.throws(() => parseAdviceEnvelope(mkEnvWithRef({...goodRef, digest: "not-hex64"}), pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CHAT_REF_INVALID");
  assert.throws(() => parseAdviceEnvelope(mkEnvWithRef({...goodRef, project_id: "proj-OTHER"}), pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "CROSS_PROJECT_RESPONSE");

  const fbBad = cloneJson(fx.advice_suggested) as Dict;
  fbBad.allow_domain_fallback = "yes";
  assert.throws(() => parseAdvice(fbBad, pid),
                (e: unknown) => e instanceof ExperienceAdvisorParseError && e.code === "INVALID_DOMAIN_FALLBACK_FLAG");
});

test("A5. project switch reset clears stale state and session bridge never force-overwrites dirty edits", () => {
  const snap = projectScopedResetSnapshot({initialPlanId: "", initialRunId: ""});
  assert.equal(snap.planId, "");
  assert.equal(snap.viewScope, "global");
  assert.equal(snap.extractRunId, "");
  assert.deepEqual(snap.plans, []);
  assert.deepEqual(snap.knownRuns, []);
  assert.deepEqual(snap.decisions, []);
  assert.equal(snap.searchResult, null);
  assert.equal(snap.adviceEnv, null);
  assert.equal(snap.rejectResult, null);
  assert.equal(snap.extractResult, null);
  assert.equal(snap.designerSession, null);
  assert.deepEqual(snap.filters, defaultFilterForm());

  // Mount / project switch: reset + force allowed only on fresh project init (not local dirty carryover).
  const p0 = planTemplateSessionBridge(null, "proj-A", "sess_1", {localDirty: false, controllerChanged: true});
  assert.equal(p0.kind, "project_init");
  assert.equal(p0.force, true);
  assert.equal(p0.dispatchReset, true);

  const pSwitch = planTemplateSessionBridge({project: "proj-A", sessionId: "sess_1"}, "proj-B", "sess_2",
                                            {localDirty: false, controllerChanged: true});
  assert.equal(pSwitch.kind, "project_init");
  assert.equal(pSwitch.sessionId, "sess_2");

  // Same project non-mount initialSessionId change with dirty edits: force=false (never overwrite local edits).
  const pDirty = planTemplateSessionBridge({project: "proj-A", sessionId: "sess_1"}, "proj-A", "sess_2",
                                           {localDirty: true, controllerChanged: false});
  assert.equal(pDirty.kind, "session_change");
  assert.equal(pDirty.force, false);
  assert.equal(pDirty.dispatchReset, false);

  const pClean = planTemplateSessionBridge({project: "proj-A", sessionId: "sess_1"}, "proj-A", "sess_2",
                                           {localDirty: false, controllerChanged: false});
  assert.equal(pClean.kind, "session_change");
  assert.equal(pClean.force, true);
});

test("B3. controller loadChat ignores out-of-order session response and preserves dirty edits on non-force load", async () => {
  let state = templatesInitialState("proj-ctrl", "template");
  const deferred = new Map<string, {resolve: (v: unknown) => void; reject: (e: unknown) => void}>();
  const mkView = (sid: string, marker: string) => ({
    session_id: sid,
    draft: {revision: 1, state: "DRAFT", intent: "template", proposal: {template_id: marker, nodes: [{id: "n1"}]}},
    messages: [{id: `${sid}-m`, role: "assistant", text: marker}],
    warning: null,
  });
  const fakeClient = {
    chatView: (pid: string, sid: string) => new Promise((resolve, reject) => {
      deferred.set(sid, {resolve, reject});
    }),
  } as any;
  const ctl = createTemplatesController({
    project: "proj-ctrl", client: fakeClient,
    getState: () => state,
    dispatch: (a: any) => { state = templatesReducer(state, a); },
    requestKeyFactory: () => "rk-test-1",
  });

  const p1 = ctl.setSessionId("template", "sess_old", {force: true});
  const p2 = ctl.setSessionId("template", "sess_new", {force: true});
  assert.equal(state.tabs.template.sessionId, "sess_new");
  // Resolve newer first, then older (stale) — stale response must NOT overwrite current session view.
  deferred.get("sess_new")!.resolve(mkView("sess_new", "tpl-from-new-session"));
  await p2;
  deferred.get("sess_old")!.resolve(mkView("sess_old", "tpl-from-OLD-session"));
  await p1;
  assert.equal(state.tabs.template.sessionId, "sess_new");
  assert.equal(state.tabs.template.proposal.template_id, "tpl-from-new-session");

  // Dirty local edit + non-force session change: proposal must not be force-overwritten.
  ctl.setProposalField("template", "title", "local-dirty-title");
  assert.equal(state.tabs.template.dirty, true);
  const dirtyProposal = state.tabs.template.proposal;
  const p3 = ctl.setSessionId("template", "sess_third", {force: false});
  deferred.get("sess_third")!.resolve(mkView("sess_third", "tpl-from-third-session"));
  await p3;
  assert.equal(state.tabs.template.dirty, true);
  assert.equal(state.tabs.template.proposal, dirtyProposal);
  ctl.dispose();
});

// ---------------------------------------------------------------------------
// C. Live FastAPI uvicorn TCP + real SQLite/09A/06A/05C/01D, native Node fetch
// ---------------------------------------------------------------------------

const LIVE_SERVER_PY = String.raw`
import json, socket, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import uvicorn
from fastapi.testclient import TestClient
from xmodel_ext.api import create_app
from xmodel_ext.workflow.service import ApplicationService
from xmodel_ext.workflow.environments import CapabilitySnapshot
from xmodel_ext.workflow.experience_advisor import get_experience_advisor_service
from xmodel_ext.contracts import RunSpec, digest
from xmodel_ext.contracts.template_graph import DAG_SCHEMA, TemplateRevision
from xmodel_ext.workflow.engine import prepare_dag_graph, run_dag_graph

root = Path(sys.argv[2])
(root / "approved").mkdir(parents=True, exist_ok=True)
svc = ApplicationService(root / "state", approved_roots=[str(root / "approved")])
# Stock create_app must already expose the 09B advisor router (P1-10: no manual include_router).
app = create_app(svc)
adv = get_experience_advisor_service(svc)
hc = TestClient(app, base_url="http://127.0.0.1")

def post(path, body):
    r = hc.post(path, json=body)
    assert r.status_code < 400, f"{path} -> {r.status_code}: {r.text[:600]}"
    return r.json()

pid = post("/api/v1/projects", {"name": "09B TS live 主项目", "domain": "translation"})["id"]
other_pid = post("/api/v1/projects", {"name": "09B TS live 隔离项目", "domain": "translation"})["id"]
r = hc.put(f"/api/v1/projects/{pid}/objectives/default", json={
    "languages": ["zh", "my"], "domain": "translation", "deployment": "android_offline_q4",
    "quality_priorities": ["quality"],
})
assert r.status_code == 200, r.text

def fresh_env_ref(p):
    eid = "env-ts-fresh"
    svc.environment_register(p, {"project_id": p, "id": eid, "name": "fresh-gpu", "transport": "local"})
    env_ref = svc.environments.get_environment(p, eid).ref.to_dict()
    snap = CapabilitySnapshot.from_dict({
        "project_id": p, "environment_id": eid, "transport": "local",
        "state": "READY", "status": "OBSERVED", "capability_level": "GPU_CUDA",
        "cuda_available": True, "sampled_at": time.time(), "ttl_seconds": 3600.0, "stale": False,
        "age_seconds": 0.0, "ref": env_ref,
        "gpu": {"state": "OBSERVED", "cuda_available": True, "device_count": 1,
                "devices": [{"index": 0, "name": "NVIDIA V100", "uuid": f"GPU-{p[:6]}"}]},
        "cpu": {"state": "OBSERVED"}, "storage": {"state": "UNKNOWN"}, "cache": {"state": "UNKNOWN"},
        "driver": {"state": "UNKNOWN"}, "framework": {"state": "UNKNOWN"},
    })
    svc.environments.registry.save_snapshot(snap)
    return env_ref

env_ref = fresh_env_ref(pid)

def make_plan(tid, emit, lr):
    td = {
        "project_id": pid, "template_id": tid, "revision": 1, "title": tid,
        "slots": [{"name": "source", "port": {"type": "DatasetRevision"}, "required": False}],
        "nodes": [{
            "id": "train-node", "kind": "capability", "capability": "engineering.cpu_scripted",
            "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
            "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {},
            "parameters": {"emit": emit, "learning_rate": "param.learning_rate", "seed": "param.seed",
                           "direction": "zh-my", "model_id": "hy-mt-1p8b"},
            "depends_on": [],
        }],
        "parameters": {
            "learning_rate": {"type": "number", "default": 0.0005, "minimum": 0.0, "maximum": 1.0},
            "seed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 100000},
        },
        "metadata": {"task_type": "data"},
    }
    trev = TemplateRevision(**{k: v for k, v in td.items() if k in TemplateRevision.__dataclass_fields__})
    tdc = trev.to_dict()
    svc.template_save(pid, tdc)
    pb = f"/api/v1/projects/{pid}"
    bindings = {"template": tdc, "environment": env_ref}
    ov = {"learning_rate": lr}
    prev = post(pb + "/plans/preview", {"bindings": bindings, "overrides": ov})
    assert prev["preflight"]["state"] == "READY", prev["preflight"]
    pdg, pfdg, plan_id = prev["plan_digest"], prev["preflight_digest"], prev["plan"]["plan_id"]
    post(pb + "/plans", {"bindings": bindings, "overrides": ov, "preview_digest": pdg})
    conf = post(f"{pb}/plans/{plan_id}/confirm", {
        "plan_digest": pdg, "preflight_digest": pfdg, "confirmed": True, "request_key": "cf-" + tid})
    return {"plan_id": plan_id, "plan_digest": pdg, "preflight_digest": pfdg, "confirmation_id": conf["confirmation_id"], "tid": tid}

def run_plan(plan, tag):
    pb = f"/api/v1/projects/{pid}"
    hold = post(f"{pb}/plans/{plan['plan_id']}/runs", {
        "plan_digest": plan["plan_digest"], "preflight_digest": plan["preflight_digest"],
        "confirmed": True, "request_key": f"rk-{plan['tid']}-{tag}", "confirmation_id": plan["confirmation_id"]})
    rid = hold["run_id"]
    post(f"{pb}/plans/{plan['plan_id']}/runs/{rid}/dispatch", {"confirmed": True, "background": True})
    deadline = time.monotonic() + 40
    resumes = 0
    while time.monotonic() < deadline:
        body = hc.get(f"{pb}/runs/{rid}").json()
        if body["state"] in ("COMPLETE", "FAILED", "CANCELLED"):
            assert body["state"] == "COMPLETE", body
            return rid
        tasks = body.get("tasks") or []
        if body["state"] == "INTERRUPTED" and resumes < 3 and tasks and all(t.get("status") == "PENDING" for t in tasks):
            hc.post(f"{pb}/runs/{rid}/actions", json={"action": "resume", "background": True, "expected_generation": body.get("generation")})
            resumes += 1
            time.sleep(0.2)
        time.sleep(0.1)
    raise AssertionError("plan run timeout")

pos_plan = make_plan("t-ts-pos", {"improved": True, "outcome": "IMPROVED", "metrics": {"delta_corpus_chrfpp": 1.3}}, 0.002)
run1 = run_plan(pos_plan, "one")
run2 = run_plan(pos_plan, "two")
solo_plan = make_plan("t-ts-solo", {"improved": True, "outcome": "IMPROVED", "metrics": {"delta_corpus_chrfpp": 1.1}}, 0.007)
solo_run = run_plan(solo_plan, "s1")
neg_plan = make_plan("t-ts-neg", {"improved": False, "outcome": "NO_GAIN", "decision": "RETAIN_BASELINE", "metrics": {"delta_corpus_chrfpp": -1.0}}, 0.05)
neg_run = run_plan(neg_plan, "n1")
# Stop background run supervisor before manual single-threaded DAG seeding so it cannot auto-claim dirty_rid.
svc.stop_run_supervisor(timeout=10.0)

# Dirty runtime DAG run via real 06A engine (parameters carry host paths/keys; cpu_scripted only reads emit).
secret_token = "sk-ts-live-DO-NOT-LEAK-987654321"
model_p = str((root / "approved" / "private-model" / "model.safetensors").resolve())
nodes = [{
    "id": "dirty-node", "kind": "capability", "capability": "engineering.cpu_scripted",
    "input_ports": {"in0": {"type": "DatasetRevision", "required": False}},
    "output_ports": {"out": {"type": "DatasetRevision"}}, "inputs": {},
    "parameters": {
        "emit": {"improved": True, "outcome": "IMPROVED", "metrics": {"delta_corpus_chrfpp": 1.0}},
        "learning_rate": 0.002, "seed": 0, "api_key": secret_token, "model_path": model_p,
        "output_dir": "D:/private/output", "command": "echo hi", "sample_text": "secret sample text",
    },
}]
graph = {"schema": DAG_SCHEMA, "template_id": "t-ts-dirty", "revision": 1, "template_digest": digest({"t": "dirty"}),
         "project_id": pid, "nodes": nodes, "edges": [], "dependencies": {"dirty-node": []}, "parameters": {"learning_rate": 0.002}}
prepared = prepare_dag_graph(graph)
pdg = digest({"dirty-plan": "ts"})
spec = RunSpec.create(pid, "engineering_fixture", digest({"e": 1}), {"plan_digest": pdg},
                      {"dag.engine": "r6-06a-dag-engine-v1"},
                      {"plan_digest": pdg, "graph_digest": prepared["graph_digest"], "scope": "R6_06A_DAG"})
store = svc.store
row = store.start_dag_run(spec, digest({"ik": "ts-dirty"}), {
    "project_id": pid, "plan_digest": pdg, "plan_id": "plan-ts-dirty", "graph_digest": prepared["graph_digest"],
    "graph": graph, "public_request_key": "ts-dirty-pk", "request_digest": digest({"r": "ts-dirty"}),
    "facts": {}, "options": {},
}, [{"task_id": "dirty-node", "kind": "capability", "human_gate": 0}])
dirty_rid = row["id"]
gen = store.claim(dirty_rid, "ts-live-worker", ttl=60)
res = run_dag_graph(graph, store=store, run_id=dirty_rid, owner="ts-live-worker", generation=gen,
                    run_dir=root / "dag-runs" / dirty_rid)
assert res["state"] == "COMPLETE", res

sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
sock.close()
config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
server = uvicorn.Server(config)

import asyncio

async def main():
    task = asyncio.create_task(server.serve())
    for _ in range(600):
        if server.started or task.done():
            break
        await asyncio.sleep(0.05)
    print("LIVE_READY " + json.dumps({
        "port": port, "pid": pid, "other_pid": other_pid, "plan_id": pos_plan["plan_id"],
        "solo_plan_id": solo_plan["plan_id"], "solo_run": solo_run,
        "run1": run1, "run2": run2, "neg_run": neg_run, "dirty_run": dirty_rid,
        "secret_token": secret_token, "model_path": model_p,
    }), flush=True)
    stop = root / "STOP"
    while not stop.exists() and not task.done():
        await asyncio.sleep(0.05)
    server.should_exit = True
    await task
    for key in ("_r6_05c_plan_authority",):
        obj = svc.__dict__.get(key)
        if obj is not None and hasattr(obj, "close"):
            obj.close()
    adv.close()
    svc.close()

asyncio.run(main())
`;

type LiveInfo = {
  port: number; pid: string; other_pid: string; plan_id: string;
  solo_plan_id: string; solo_run: string; run1: string; run2: string;
  neg_run: string; dirty_run: string; secret_token: string; model_path: string;
};

let livePromise: Promise<{info: LiveInfo; baseUrl: string; workDir: string; child: ChildProcessWithoutNullStreams}> | null = null;

async function startLive() {
  if (livePromise) return livePromise;
  livePromise = (async () => {
    const tmpBase = "D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3";
    try { mkdirSync(tmpBase, {recursive: true}); } catch { /* fallback */ }
    const parent = existsSync(tmpBase) ? tmpBase : os.tmpdir();
    const workDir = await mkdtemp(path.join(parent, "09b-ts-live-"));
    const venvPy = path.join(REPO, ".venv", "Scripts", "python.exe");
    const pyExe = process.env["PYTHON"] || (existsSync(venvPy) ? venvPy : "python");
    const child = spawn(pyExe, ["-I", "-u", "-c", LIVE_SERVER_PY, path.join(REPO, "src"), workDir], {
      cwd: REPO, stdio: ["ignore", "pipe", "pipe"],
    });
    let errBuf = "";
    child.stderr.on("data", d => { errBuf += String(d); });
    const info: LiveInfo = await new Promise((resolve, reject) => {
      let buf = "";
      const timer = setTimeout(() => reject(new Error("live server startup timeout: " + errBuf.slice(-1500))), 120000);
      child.stdout.on("data", chunk => {
        buf += String(chunk);
        const idx = buf.indexOf("LIVE_READY ");
        if (idx >= 0) {
          const nl = buf.indexOf("\n", idx);
          if (nl > 0) {
            clearTimeout(timer);
            try {
              resolve(JSON.parse(buf.slice(idx + "LIVE_READY ".length, nl).trim()));
            } catch (e) { reject(e); }
          }
        }
      });
      child.once("exit", code => {
        clearTimeout(timer);
        reject(new Error(`live server exited early (${code}): ${errBuf.slice(-2000)}`));
      });
    }).catch(e => { try { child.kill("SIGKILL"); } catch { /* ignore */ } throw e; });
    return {info, baseUrl: `http://127.0.0.1:${info.port}`, workDir, child};
  })();
  return livePromise;
}

after(async () => {
  if (!livePromise) return;
  try {
    const live = await livePromise;
    await writeFile(path.join(live.workDir, "STOP"), "1", "utf-8");
    await new Promise<void>(resolve => {
      const t = setTimeout(() => { try { live.child.kill("SIGKILL"); } catch { /* ignore */ } resolve(); }, 15000);
      live.child.once("exit", () => { clearTimeout(t); resolve(); });
    });
    await rm(live.workDir, {recursive: true, force: true});
  } catch { /* cleanup best effort */ }
});

test("C1. live TCP HTTP client: filters, advice+Chat 正反例, rejection diff, cross-project and template draft", async (t) => {
  const live = await startLive();
  const base = `${live.baseUrl}/api/v1`;
  const client = createExperienceAdvisorHttpClient(fetch, base);
  const pid = live.info.pid;

  const obj = {project_id: pid, languages: ["zh", "my"], domain: "translation", deployment: "android_offline_q4"};

  await t.test("5-dimension filters and plan vs global retrieval", async () => {
    const g = await client.search(pid, {scope: "global", filters: {language: "zh", domain: "translation"}});
    assert.ok(g.matched_total > 0);
    const hwFresh = await client.search(pid, {scope: "global", filters: {hardware: "NVIDIA V100"}});
    assert.ok(hwFresh.matched_total >= 2, "fresh V100 hardware filter should match fresh runs");
    const hwNone = await client.search(pid, {scope: "global", filters: {hardware: "NO_SUCH_GPU_999"}});
    assert.equal(hwNone.matched_total, 0);
    assert.equal(hwNone.no_similar_experience, true);
    assert.match(hwNone.notice, /无相似/);
    const planScoped = await client.search(pid, {scope: "plan", planId: live.info.plan_id});
    const fRuns = new Set(planScoped.items.map(i => i.run_id));
    assert.deepEqual(Array.from(fRuns).sort(), [live.info.run1, live.info.run2].sort());
  });

  await t.test("single FRESH run stays UNKNOWN (not promoted); UNKNOWN hardware dirty run never promotes", async () => {
    const single = await client.advice(pid, {
      objective: obj, scope: "plan", plan_id: live.info.solo_plan_id, persist_chat: false,
    });
    assert.equal(single.advice.state, "UNKNOWN");
    assert.equal(single.advice.suggestions.length, 0);
    assert.ok(single.advice.hypotheses.length > 0);
    assert.ok(single.advice.hypotheses.every(h => h.promoted === false));
    assert.ok(single.advice.positive_refs.length >= 1);
  });

  await t.test("advice cites 正反例 in real 01D ChatStore, single/reverified and rejection diff + Chat sync", async () => {
    const advEnv = await client.advice(pid, {
      objective: obj, persist_chat: true, session_id: "ts-live-adv-chat", chat_intent: "diagnostic",
      baseline_parameters: {learning_rate: 0.0005},
    });
    assert.equal(advEnv.advice.state, "SUGGESTED");
    assert.equal(advEnv.chat !== null, true);
    assert.equal(advEnv.chat!.execution_started, false);
    assert.ok(advEnv.advice.positive_refs.length > 0);
    assert.ok(advEnv.advice.negative_refs.length > 0);
    const lr = advEnv.advice.suggestions.find(s => s.field === "learning_rate");
    assert.ok(lr, "expected learning_rate suggestion");
    // Only FRESH run1 & run2 (lr=0.002) promote; UNKNOWN-hardware dirty run also has lr=0.002 but must be excluded.
    assert.equal(lr!.distinct_run_count, 2, `expected exactly 2 FRESH runs, got ${lr!.distinct_run_count}`);
    assert.deepEqual([...(lr!.source_run_ids ?? [])].sort(), [live.info.run1, live.info.run2].sort());
    assert.equal((lr!.source_run_ids ?? []).includes(live.info.dirty_run), false);
    assert.ok(lr!.sources.every(s => s.freshness_state === "FRESH"));

    const cr = await fetch(`${base}/projects/${encodeURIComponent(pid)}/chats/ts-live-adv-chat/messages`);
    assert.equal(cr.status, 200);
    const cbody = (await cr.json()) as Dict;
    assert.equal(cbody.execution_started, false);
    assert.deepEqual(cbody.draft.proposal.revision_refs, cbody.draft.refs);
    assert.ok(cbody.draft.refs.length > 0);
    const refs = cbody.draft.refs as Dict[];
    const kindsSeen = new Set<string>();
    const plansResp = await fetch(`${base}/projects/${encodeURIComponent(pid)}/plans?limit=50`);
    assert.equal(plansResp.status, 200);
    const plansBody = (await plansResp.json()) as Dict;
    const planList: Dict[] = Array.isArray(plansBody) ? plansBody : ((plansBody.items as Dict[]) ?? []);
    for (const r of refs) {
      assert.equal(r.project_id, pid);
      assert.ok(["template", "plan", "objective", "environment"].includes(r.kind), `invalid 09B chat ref kind ${r.kind}`);
      kindsSeen.add(String(r.kind));
      if (r.kind === "template") {
        const tr = await fetch(`${base}/projects/${encodeURIComponent(pid)}/templates/${encodeURIComponent(r.id)}?revision=${r.revision}`);
        assert.equal(tr.status, 200, `template ref must resolve: ${r.id}`);
        const tb = (await tr.json()) as Dict;
        assert.equal(tb.digest, r.digest);
      } else if (r.kind === "objective") {
        const or_ = await fetch(`${base}/projects/${encodeURIComponent(pid)}/objectives/${encodeURIComponent(r.id)}`);
        assert.equal(or_.status, 200);
        const ob = (await or_.json()) as Dict;
        assert.equal(ob.digest, r.digest);
      } else if (r.kind === "environment") {
        const er = await fetch(`${base}/projects/${encodeURIComponent(pid)}/environments/${encodeURIComponent(r.id)}?revision=${r.revision}`);
        assert.equal(er.status, 200);
        const eb = (await er.json()) as Dict;
        assert.equal(eb.digest, r.digest);
      } else if (r.kind === "plan") {
        assert.ok(planList.some(pl => String(pl.plan_id ?? pl.id) === String(r.id)
          && String(pl.plan_digest ?? pl.digest) === String(r.digest)), `plan ref must resolve: ${JSON.stringify(r)}`);
      }
    }
    assert.ok(kindsSeen.has("plan") || kindsSeen.has("objective"), `expected non-template refs preserved, got ${[...kindsSeen]}`);
    const posFids = (cbody.draft.proposal.positive_examples as Dict[]).map(e => String(e.fact_id));
    const negFids = (cbody.draft.proposal.counterexamples as Dict[]).map(e => String(e.fact_id));
    assert.ok(posFids.length >= 2 && negFids.length >= 1);

    const rej = await client.reject(pid, {
      advice: advEnv.advice as unknown as Dict, suggestion_key: lr!.suggestion_key,
      reason: "TS live 拒绝：先核对样本分布", confirmed: true, session_id: "ts-live-adv-chat",
      request_key: deterministicRequestKey("09brej-ts", {key: lr!.suggestion_key}),
    });
    assert.equal(rej.facts_unchanged, true);
    assert.equal(rej.before.state, "SUGGESTED");
    assert.ok(rej.after.suggestions.every(s => s.suggestion_key !== lr!.suggestion_key));
    assert.ok(rej.diff.changed_fields.includes("learning_rate"));
    assert.ok(rej.chat, "reject must return post-rejection ChatStore info");
    assert.equal(rej.chat!.session_id, "ts-live-adv-chat");
    assert.ok(rej.chat!.revision > advEnv.chat!.revision);

    // Server ChatStore is synchronized to post-rejection draft (not pre-reject old draft).
    const cr2 = await fetch(`${base}/projects/${encodeURIComponent(pid)}/chats/ts-live-adv-chat/messages`);
    const cbody2 = (await cr2.json()) as Dict;
    assert.equal(cbody2.draft.revision, rej.chat!.revision);
    assert.equal(cbody2.draft.proposal.last_rejection_decision_id, rej.decision.decision_id);

    const again = await client.advice(pid, {
      objective: obj, persist_chat: false, baseline_parameters: {learning_rate: 0.0005},
    });
    assert.ok(again.advice.suggestions.every(s => s.suggestion_key !== lr!.suggestion_key));

    await assert.rejects(
      client.reject(pid, {advice: advEnv.advice as unknown as Dict, reason: "no confirm", confirmed: false, request_key: "no-confirm-ts"}),
      (e: unknown) => e instanceof ExperienceAdvisorHttpError && e.status === 400 && e.code === "EXPLICIT_CONFIRMATION_REQUIRED",
    );
    await assert.rejects(
      client.reject(pid, {advice_digest: "a".repeat(64), reason: "unissued digest only", confirmed: true, request_key: "unissued-ts-1"}),
      (e: unknown) => e instanceof ExperienceAdvisorHttpError && e.status === 404 && e.code === "ADVICE_NOT_ISSUED",
    );
    await assert.rejects(
      client.reject(pid, {advice: {...(advEnv.advice as unknown as Dict), advice_digest: "0".repeat(64)}, reason: "tampered advice", confirmed: true, request_key: "forge-ts-1"}),
      (e: unknown) => e instanceof ExperienceAdvisorHttpError && e.status === 400 && e.code === "ADVICE_DIGEST_MISMATCH",
    );
    await assert.rejects(
      client.extractTemplate(live.info.other_pid, live.info.run1, {}),
      (e: unknown) => e instanceof ExperienceAdvisorHttpError && e.status === 404,
    );
  });

  await t.test("run -> draft via live HTTP strips secrets/paths and persists template Chat draft", async () => {
    const ex = await client.extractTemplate(pid, live.info.dirty_run, {
      template_id: "tpl-ts-live-clean", session_id: "tpl_tpl-ts-live-clean", persist_chat: true,
    });
    assert.equal(ex.valid, true);
    assert.equal(findForbiddenChatKey(ex.chat_proposal), null);
    const blob = JSON.stringify(ex.template) + JSON.stringify(ex.chat_proposal);
    assert.equal(blob.includes(live.info.secret_token), false);
    assert.equal(blob.includes(live.info.model_path), false);
    assert.ok(ex.unbound_fields.includes("api_key"));
    assert.ok(ex.unbound_fields.includes("model_path"));
    for (const bad of ["command", "sample_text", "model_id"]) {
      assert.ok(!ex.unbound_fields.includes(bad), `${bad} must not be in unbound_fields`);
    }

    const cr = await fetch(`${base}/projects/${encodeURIComponent(pid)}/chats/tpl_tpl-ts-live-clean/messages`);
    assert.equal(cr.status, 200);
    const cbody = (await cr.json()) as Dict;
    assert.equal(cbody.draft.intent, "template");
    assert.equal(cbody.draft.proposal.template_id, "tpl-ts-live-clean");
    assert.equal(cbody.execution_started, false);
  });

  await t.test("strict domain default NO_SIMILAR and opt-in allow_domain_fallback hypotheses-only over HTTP", async () => {
    const objX = {project_id: pid, languages: ["zh", "my"], domain: "ts-no-such-domain-xyz", deployment: "android_offline_q4"};
    const d = await client.advice(pid, {objective: objX, persist_chat: false});
    assert.equal(d.advice.state, "NO_SIMILAR_EVIDENCE");
    assert.equal(d.advice.no_similar_experience, true);
    assert.equal(d.advice.suggestions.length, 0);
    const opt = await client.advice(pid, {objective: objX, persist_chat: false, allow_domain_fallback: true});
    assert.equal(opt.advice.state, "NO_SIMILAR_EVIDENCE");
    assert.equal(opt.advice.no_similar_experience, true);
    assert.equal(opt.advice.suggestions.length, 0);
    assert.equal(opt.advice.domain_fallback_used, true);
    assert.ok(opt.advice.hypotheses.length > 0);
    assert.ok(opt.advice.hypotheses.every(h => h.promoted === false));
  });
});
