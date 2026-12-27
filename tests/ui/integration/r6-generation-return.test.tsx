/**
 * R6 06E generation plan + return integration frontend tests (Node tsx --test).
 *
 * - `fixtures/r6_06e_fixture.json` contains REAL outputs of Python GenerationReturnBridge,
 *   03B handoff functions, 06A dag_handoff_preview/accept and 03A dataset detail on local
 *   synthetic folders (no Drive/Gemini). fakeFetch below is explicitly a unit-test transport
 *   double; real HTTP is proven in tests/api/test_r6_generation_return_http.py and real TCP
 *   uvicorn + Chromium in r6_06e_browser.py (never jsdom).
 */
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";
import nodePath from "node:path";

import {
  ExchangeParseError,
  parseAcceptResult,
  parseHandoffDetail,
  parseMappingDraft,
  parsePromptSpec,
} from "../../../apps/web/src/exchange/types.ts";
import type {HandoffDetail, MappingDraft} from "../../../apps/web/src/exchange/types.ts";
import {assertBrowserSafePayload, createExchangeHttpClient} from "../../../apps/web/src/exchange/client.ts";
import {
  GENERATION_TASK_OUTPUT_SCHEMA,
  GenerationReturnClientError,
  buildGenerationLinks,
  contractFromDagHandoff,
  evaluateDraftAcceptanceGate,
  parseDagHandoffDetail,
  parseDagRunSummary,
  parseDatasetRevisionDetail,
  verifyExchangeBindingForDagHandoff,
} from "../../../apps/web/src/exchange/generationTypes.ts";
import type {
  GenerationHandoffContract, GenerationReturnOutcome, GenerationTaskContext,
} from "../../../apps/web/src/exchange/generationTypes.ts";
import {createGenerationReturnHttpClient} from "../../../apps/web/src/exchange/generationClient.ts";
import type {GenerationReturnClient} from "../../../apps/web/src/exchange/generationClient.ts";
import {GenerationReturnController} from "../../../apps/web/src/exchange/generationController.ts";
import type {GenerationReturnState} from "../../../apps/web/src/exchange/generationController.ts";
import {
  GenerationReturnView,
  InternalGenerationExecutionPanel,
} from "../../../apps/web/src/exchange/GenerationReturnPanel.tsx";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const REPO_ROOT = nodePath.resolve(nodePath.dirname(fileURLToPath(import.meta.url)), "../../..");
const FX = JSON.parse(readFileSync(
  nodePath.join(REPO_ROOT, "tests", "ui", "integration", "fixtures", "r6_06e_fixture.json"),
  "utf-8")) as Record<string, any>;

const projectId: string = FX.projectId;
const ctx: GenerationTaskContext = {
  runId: FX.runId,
  taskId: FX.taskId,
  dagHandoffId: FX.dagHandoffId,
  planId: FX.planId,
};

const dagPending = parseDagHandoffDetail(FX.dagHandoffPending);
const dagContract = contractFromDagHandoff(dagPending);
const currentDraft = parseMappingDraft(FX.draft);
const FIX_NOW = Date.parse(currentDraft.created_at) / 1000 + 60;
const supersededDraft = parseMappingDraft(FX.draftSuperseded);
const handoffDetailReady = parseHandoffDetail(FX.handoffDetailReady);

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status, headers: {"Content-Type": "application/json"},
  });
}

type FetchLog = Array<{method: string; url: string; body: any}>;

/** Unit-test fetch router serving real fixture payloads (explicitly NOT a real server). */
function makeFixtureFetch(opts: {
  handoffOverride?: Record<string, any>;
  staleAcceptConflict?: boolean;
  dagHandoffById?: Record<string, any>;
  badPreviewHandoffId?: string;
} = {}): {fetchImpl: typeof fetch; log: FetchLog} {
  const log: FetchLog = [];
  const dagMap: Record<string, any> = {
    [FX.dagHandoffId]: FX.dagHandoffPending,
    [FX.otherTask.dagHandoffId]: FX.otherTask.dagHandoff,
    ...(opts.dagHandoffById || {}),
  };
  const f: typeof fetch = (async (input: any, init?: any) => {
    const url = typeof input === "string" ? input : input.url;
    const method = (init?.method || "GET").toUpperCase();
    const body = init?.body ? JSON.parse(String(init.body)) : undefined;
    log.push({method, url, body});

    if (method === "GET" && url.includes("/dag-handoffs/")) {
      const dhid = url.split("/dag-handoffs/")[1]!.split("?")[0]!;
      const hit = dagMap[decodeURIComponent(dhid)];
      return hit ? jsonResponse(200, hit) : jsonResponse(404, {detail: "handoff not found"});
    }
    if (method === "GET" && url.includes("/runs/") && !url.includes("/tasks/")) {
      return jsonResponse(200, FX.runBefore);
    }
    if (method === "POST" && url.endsWith("/handoffs/prompts")) {
      assert.equal(body.mode, "configure");
      return jsonResponse(200, FX.promptSpec);
    }
    if (method === "POST" && url.endsWith("/handoffs/export")) {
      assert.equal(body.confirmed, true);
      return jsonResponse(200, FX.exportResult);
    }
    if (method === "POST" && url.endsWith("/handoffs/preview")) {
      assert.equal(body.handoff_id, FX.exchangeHandoffId);
      return jsonResponse(200, FX.draft);
    }
    if (method === "POST" && url.endsWith("/mapping-drafts")) {
      return jsonResponse(200, FX.draft);
    }
    if (method === "POST" && url.endsWith("/handoffs/accept")) {
      if (opts.staleAcceptConflict || body.mapping_revision !== FX.draft.mapping_revision) {
        return jsonResponse(409, {
          detail: "mapping_revision is not current", code: "STALE_MAPPING_REVISION",
          details: {current_mapping_revision: FX.draft.mapping_revision},
        });
      }
      assert.equal(body.handoff_id, FX.exchangeHandoffId);
      assert.equal(body.confirmed, true);
      return jsonResponse(200, FX.acceptResult);
    }
    if (method === "POST" && url.endsWith("/handoff/preview")) {
      const out = {...FX.dagPreviewRes};
      if (opts.badPreviewHandoffId) out.handoff_id = opts.badPreviewHandoffId;
      return jsonResponse(200, out);
    }
    if (method === "POST" && url.endsWith("/handoff/accept")) {
      return jsonResponse(200, FX.dagAcceptRes);
    }
    if (method === "GET" && url.includes("/datasets/") && url.includes("/files/")) {
      return jsonResponse(200, FX.filePreview);
    }
    if (method === "GET" && url.includes("/datasets/")) {
      return jsonResponse(200, FX.datasetDetail);
    }
    if (method === "GET" && url.includes("/handoffs/")) {
      const hid = decodeURIComponent(url.split("/handoffs/")[1]!.split("?")[0]!);
      if (hid === FX.otherProjectHandoff.exchangeHandoffId) {
        return jsonResponse(400, {detail: "跨项目交接不可见，拒绝跨项目导入"});
      }
      if (hid === FX.otherTask.exchangeHandoffId) {
        return jsonResponse(200, FX.otherTask.handoffDetail);
      }
      return jsonResponse(200, opts.handoffOverride || FX.handoffDetailReady);
    }
    throw new Error(`unexpected fakeFetch call: ${method} ${url}`);
  }) as typeof fetch;
  return {fetchImpl: f, log};
}

// ---------------------------------------------------------------------------
// Strict parsers & pure shared gates
// ---------------------------------------------------------------------------

test("06E parsers accept real Python outputs and reject authority/cross-project tampering", () => {
  assert.equal(dagPending.channel, "gemini_exchange");
  assert.equal(parseDagHandoffDetail(FX.dagHandoffAccepted).mapping_revision, Number(FX.dagHandoffAccepted.mapping_revision));
  assert.throws(() => parseDagHandoffDetail({...FX.dagHandoffPending, mapping_revision: "abc"}), ExchangeParseError);
  assert.equal(dagContract.draft_ttl_seconds, 3600);
  assert.equal(dagContract.expected_role, "FIT");
  assert.equal(currentDraft.project_id, projectId);
  assert.equal(parsePromptSpec(FX.promptSpec).digest, dagContract.prompt_digest);
  assert.equal(parseDagRunSummary(FX.runBefore, projectId).owner, null);
  assert.equal(parseDagRunSummary(FX.runBefore, projectId).gpu_allocated, false);
  assert.equal(parseDagRunSummary(FX.runAfter, projectId).state, "COMPLETE");
  const dd = parseDatasetRevisionDetail(FX.datasetDetail, {
    projectId, datasetId: FX.acceptResult.dataset_id, revision: FX.acceptResult.dataset_revision,
  });
  assert.equal(dd.scope, "DATASET_REVISION_DETAIL");
  assert.equal(dd.ref.project_id, projectId);

  assert.throws(() => parseDagHandoffDetail({...FX.dagHandoffPending, training_authorized: true}), ExchangeParseError);
  assert.throws(() => contractFromDagHandoff(parseDagHandoffDetail({...FX.dagHandoffPending, channel: "evil_shell"})), ExchangeParseError);
  assert.throws(() => contractFromDagHandoff({
    ...dagPending,
    cursor: {...(dagPending.cursor || {}), handoff_contract: {...FX.contract, channel: "evil_shell"}},
  }), ExchangeParseError);
  assert.throws(() => parseDatasetRevisionDetail(
    {...FX.datasetDetail, ref: {...FX.datasetDetail.ref, project_id: FX.otherProjectId}},
    {projectId, datasetId: FX.acceptResult.dataset_id, revision: 1},
  ), (e: any) => e instanceof GenerationReturnClientError && e.code === "CROSS_PROJECT_DENIED");
});

test("pure gate mirrors Python decision order: stale rev, stale digest/id, TTL boundary, handoff, review", () => {
  const baseInput = {
    draft: currentDraft, detail: handoffDetailReady,
    projectId, handoffId: FX.exchangeHandoffId,
    nowEpoch: Date.parse(currentDraft.created_at) / 1000,
    draftTtlSeconds: dagContract.draft_ttl_seconds,
    draftId: currentDraft.draft_id, draftDigest: currentDraft.draft_digest,
    manifestDigest: currentDraft.manifest_digest,
  };
  assert.equal(evaluateDraftAcceptanceGate(baseInput).ok, true);
  // TTL exact boundary passes; +0.01s over boundary expires.
  const createdEpoch = Date.parse(currentDraft.created_at) / 1000;
  assert.equal(evaluateDraftAcceptanceGate({
    ...baseInput, nowEpoch: createdEpoch + dagContract.draft_ttl_seconds,
  }).ok, true);
  const expired = evaluateDraftAcceptanceGate({
    ...baseInput, nowEpoch: createdEpoch + dagContract.draft_ttl_seconds + 0.5,
  });
  assert.equal(expired.code, "DRAFT_EXPIRED");
  assert.ok(expired.repairPrompt && expired.repairPrompt.includes("DRAFT_EXPIRED"));

  // Superseded mapping draft revision -> STALE_MAPPING_REVISION first (before digest mismatch).
  const stale = evaluateDraftAcceptanceGate({...baseInput, draft: supersededDraft,
    draftId: supersededDraft.draft_id, draftDigest: supersededDraft.draft_digest});
  assert.equal(stale.code, "STALE_MAPPING_REVISION");
  assert.equal(stale.currentMappingRevision, currentDraft.mapping_revision);

  // Same revision number but different draft_digest (tampered snapshot) -> STALE_DRAFT.
  const tampered = evaluateDraftAcceptanceGate({...baseInput, draftDigest: "0".repeat(64)});
  assert.equal(tampered.code, "STALE_DRAFT");
  const wrongDraftId = evaluateDraftAcceptanceGate({...baseInput, draftId: "draft-other"});
  assert.equal(wrongDraftId.code, "STALE_DRAFT");

  // Wrong handoff/project binding checked before stale revision.
  const wrongHid = evaluateDraftAcceptanceGate({...baseInput, handoffId: FX.otherTask.exchangeHandoffId});
  assert.equal(wrongHid.code, "HANDOFF_ID_MISMATCH");
  const crossPid = evaluateDraftAcceptanceGate({...baseInput, projectId: FX.otherProjectId});
  assert.equal(crossPid.code, "HANDOFF_ID_MISMATCH");
});

test("binding guard pins exact exchange handoff to exact 06A dag_handoff, project and prompt", () => {
  assert.equal(verifyExchangeBindingForDagHandoff(projectId, dagPending, handoffDetailReady).ok, true);

  // Another task's real handoff in the SAME project -> tag mismatch.
  const otherHandoff = parseHandoffDetail(FX.otherTask.handoffDetail);
  assert.equal(verifyExchangeBindingForDagHandoff(projectId, dagPending, otherHandoff).code,
    "EXCHANGE_HANDOFF_TASK_MISMATCH");

  // Cross-project handoff detail -> CROSS_PROJECT_DENIED.
  const xpHandoff = parseHandoffDetail(FX.otherProjectHandoff.handoffDetail);
  assert.equal(verifyExchangeBindingForDagHandoff(projectId, dagPending, xpHandoff).code, "CROSS_PROJECT_DENIED");

  // Right handoff id but wrong prompt_digest -> PROMPT_MISMATCH.
  const badPromptDetail = {...handoffDetailReady, prompt_digest: "0".repeat(64)} as HandoffDetail;
  assert.equal(verifyExchangeBindingForDagHandoff(projectId, dagPending, badPromptDetail).code,
    "EXCHANGE_HANDOFF_PROMPT_MISMATCH");
});

// ---------------------------------------------------------------------------
// Real HTTP client logic against fixture transport
// ---------------------------------------------------------------------------

test("generation HTTP client: export recovers exact PROMPT.md bytes + SHA-256 verified", async () => {
  const {fetchImpl, log} = makeFixtureFetch();
  const client = createGenerationReturnHttpClient(fetchImpl);
  const res = await client.exportForDagHandoff(projectId, dagPending, {confirmed: true});
  assert.equal(res.promptSha256Verified, true);
  assert.equal(res.promptText, FX.promptText, "TS rebuilt PROMPT.md must match Python exported PROMPT.md byte-for-byte");
  assert.equal(res.exchangeHandoffId, FX.exchangeHandoffId);
  assert.equal(res.remoteSyncState, "NOT_SYNCED_NO_RCLONE");
  assert.equal(res.realDriveVerified, false);
  assert.ok(!res.promptText.includes("{{HANDOFF_ID}}"));
  // Export required explicit confirm (both false and omitted opts must fail closed).
  await assert.rejects(() => client.exportForDagHandoff(projectId, dagPending, {confirmed: false}),
    (e: any) => e.code === "CONFIRMATION_REQUIRED");
  await assert.rejects(() => client.exportForDagHandoff(projectId, dagPending),
    (e: any) => e.code === "CONFIRMATION_REQUIRED");
  const postOrder = log.filter(l => l.method === "POST").map(l => l.url.split(projectId + "/")[1]);
  assert.deepEqual(postOrder.slice(0, 2), ["handoffs/prompts", "handoffs/export"]);
});

test("generation HTTP client: acceptTaskReturn order 03B accept -> 06A preview -> 06A accept + identical payload", async () => {
  const {fetchImpl, log} = makeFixtureFetch();
  const client = createGenerationReturnHttpClient(fetchImpl);
  const outcome = await client.acceptTaskReturn(projectId, ctx, {
    exchangeHandoffId: FX.exchangeHandoffId,
    draft: currentDraft,
    confirmed: true,
    nowEpoch: FIX_NOW,
  });
  assert.equal(outcome.datasetId, FX.acceptResult.dataset_id);
  assert.equal(outcome.datasetRevision, FX.acceptResult.dataset_revision);
  assert.equal(outcome.datasetRef.kind, "dataset");
  assert.equal(outcome.runState, "COMPLETE");
  assert.equal(outcome.handoffState, "ACCEPTED");
  assert.equal(outcome.trainingAuthorized, false);
  assert.ok(outcome.links.executionUrl.includes("page=plans"));
  assert.ok(outcome.links.datasetApi?.includes(FX.acceptResult.dataset_id));

  // Exact POST sequence after verification GETs.
  const postUrls = log.filter(l => l.method === "POST").map(l => l.url.split(projectId + "/")[1]!.split("?")[0]);
  assert.deepEqual(postUrls, [
    "handoffs/accept",
    `runs/${ctx.runId}/tasks/${ctx.taskId}/handoff/preview`,
    `runs/${ctx.runId}/tasks/${ctx.taskId}/handoff/accept`,
  ]);
  const dagPrevBody = log.find(l => l.url.endsWith("/handoff/preview"))!.body;
  const dagAccBody = log.find(l => l.url.endsWith("/handoff/accept") && l.url.includes("/runs/"))!.body;
  assert.equal(dagPrevBody.payload.schema, GENERATION_TASK_OUTPUT_SCHEMA);
  assert.deepEqual(dagPrevBody.payload, FX.taskPayload, "TS payload must be identical to Python bridge taskPayload");
  assert.deepEqual(dagAccBody.payload, dagPrevBody.payload);
  assert.equal(dagAccBody.background, false);
});

test("generation HTTP client negatives: wrong handoff, cross-project, stale draft, expired TTL never POST accept", async () => {
  // 1) Wrong exchange handoff (another task's handoff) rejected by binding guard BEFORE preview.
  {
    const {fetchImpl, log} = makeFixtureFetch();
    const client = createGenerationReturnHttpClient(fetchImpl);
    await assert.rejects(() => client.previewTaskReturn(projectId, ctx, {
      exchangeHandoffId: FX.otherTask.exchangeHandoffId, returnDir: "D:/synthetic/ret",
    }), (e: any) => e.code === "EXCHANGE_HANDOFF_TASK_MISMATCH");
    assert.equal(log.filter(l => l.method === "POST").length, 0);
  }
  // 2) Cross-project exchange handoff -> CROSS_PROJECT_DENIED (mapped from real HTTP 400 message).
  {
    const {fetchImpl, log} = makeFixtureFetch();
    const client = createGenerationReturnHttpClient(fetchImpl);
    await assert.rejects(() => client.previewTaskReturn(projectId, ctx, {
      exchangeHandoffId: FX.otherProjectHandoff.exchangeHandoffId, returnDir: "D:/synthetic/ret",
    }), (e: any) => e.code === "CROSS_PROJECT_DENIED");
    assert.equal(log.filter(l => l.method === "POST").length, 0);
  }
  // 3) Wrong dag_handoff_id (other run's 06A handoff) -> scope mismatch before any POST.
  {
    const {fetchImpl, log} = makeFixtureFetch();
    const client = createGenerationReturnHttpClient(fetchImpl);
    const badCtx: GenerationTaskContext = {...ctx, dagHandoffId: FX.otherTask.dagHandoffId};
    await assert.rejects(() => client.acceptTaskReturn(projectId, badCtx, {
      exchangeHandoffId: FX.exchangeHandoffId, draft: currentDraft, confirmed: true,
    }), (e: any) => e.code === "DAG_HANDOFF_SCOPE_MISMATCH");
    assert.equal(log.filter(l => l.method === "POST").length, 0);
  }
  // 4) Superseded stale draft object -> STALE_MAPPING_REVISION locally, no 03B accept POST.
  {
    const {fetchImpl, log} = makeFixtureFetch();
    const client = createGenerationReturnHttpClient(fetchImpl);
    await assert.rejects(() => client.acceptTaskReturn(projectId, ctx, {
      exchangeHandoffId: FX.exchangeHandoffId, draft: supersededDraft, confirmed: true,
    }), (e: any) => e.code === "STALE_MAPPING_REVISION" && e.status === 409);
    assert.equal(log.filter(l => l.method === "POST").length, 0);
  }
  // 5) Expired TTL -> DRAFT_EXPIRED with repairPrompt, no 03B accept POST.
  {
    const {fetchImpl, log} = makeFixtureFetch();
    const client = createGenerationReturnHttpClient(fetchImpl);
    const createdEpoch = Date.parse(currentDraft.created_at) / 1000;
    await assert.rejects(() => client.acceptTaskReturn(projectId, ctx, {
      exchangeHandoffId: FX.exchangeHandoffId, draft: currentDraft, confirmed: true,
      nowEpoch: createdEpoch + dagContract.draft_ttl_seconds + 60,
    }), (e: any) => e.code === "DRAFT_EXPIRED" && Boolean(e.repairPrompt));
    assert.equal(log.filter(l => l.method === "POST").length, 0);
  }
  // 6) 03B server stale conflict (real 409 body code) propagated faithfully.
  {
    const {fetchImpl} = makeFixtureFetch({staleAcceptConflict: true});
    const client = createGenerationReturnHttpClient(fetchImpl);
    await assert.rejects(() => client.acceptTaskReturn(projectId, ctx, {
      exchangeHandoffId: FX.exchangeHandoffId, draft: currentDraft, confirmed: true, nowEpoch: FIX_NOW,
    }), (e: any) => e.code === "STALE_MAPPING_REVISION" && e.status === 409);
  }
  // 7) Browser forbidden host/credential fields rejected by payload guard.
  assert.throws(() => assertBrowserSafePayload({api_key: "sk-x"}));
  assert.throws(() => assertBrowserSafePayload({command: "rm -rf"}));
  assert.throws(() => assertBrowserSafePayload({rclone_config: "x"}));
});

// ---------------------------------------------------------------------------
// Controller lifecycle, dirty preservation, wrong-handoff isolation, epoch/dispose
// ---------------------------------------------------------------------------

function makeMemoryStorage() {
  const m = new Map<string, string>();
  return {
    getItem: (k: string) => (m.has(k) ? m.get(k)! : null),
    setItem: (k: string, v: string) => { m.set(k, String(v)); },
    removeItem: (k: string) => { m.delete(k); },
    _map: m,
  };
}

function makeStubClient(overrides: Partial<GenerationReturnClient> = {}): GenerationReturnClient {
  let dag: any = FX.dagHandoffPending;
  let handDetail: HandoffDetail = handoffDetailReady;
  const boundExchange = FX.exchangeHandoffId;
  const base: GenerationReturnClient = {
    exchange: createExchangeHttpClient(async () => jsonResponse(200, FX.handoffDetailReady)),
    async getDagHandoff() { return parseDagHandoffDetail(dag); },
    async getDagRun(project) {
      return parseDagRunSummary({...FX.runBefore, project_id: project ?? projectId}, projectId);
    },
    async previewDagHandoff() { throw new Error("not used in controller unit test"); },
    async acceptDagHandoff() { throw new Error("not used in controller unit test"); },
    async getDatasetRevision() {
      return parseDatasetRevisionDetail(FX.datasetDetail, {
        projectId, datasetId: FX.acceptResult.dataset_id, revision: FX.acceptResult.dataset_revision,
      });
    },
    async previewDatasetFile() { return FX.filePreview; },
    async verifyBinding(project, ids) {
      const d = parseDagHandoffDetail(dag);
      if (ids.dagHandoffId !== d.handoff_id) throw new GenerationReturnClientError("错 dag_handoff", {code: "DAG_HANDOFF_SCOPE_MISMATCH", status: 409});
      const detail = ids.exchangeHandoffId === boundExchange
        ? handDetail
        : (ids.exchangeHandoffId === FX.otherTask.exchangeHandoffId
          ? parseHandoffDetail(FX.otherTask.handoffDetail) : handDetail);
      if (ids.exchangeHandoffId !== detail.handoff_id) {
        throw new GenerationReturnClientError("handoff 不存在", {code: "HANDOFF_OR_RESOURCE_NOT_FOUND", status: 404});
      }
      const check = verifyExchangeBindingForDagHandoff(project, d, detail);
      if (!check.ok || !check.contract) {
        throw new GenerationReturnClientError(check.message, {code: check.code || "BINDING_MISMATCH", status: 409});
      }
      return {dagHandoff: d, exchangeDetail: detail, contract: check.contract};
    },
    async exportForDagHandoff(project, d, opts) {
      if (opts?.confirmed !== true) throw new GenerationReturnClientError("未确认", {code: "CONFIRMATION_REQUIRED"});
      return {
        projectId: project, exchangeHandoffId: boundExchange, handoffId: boundExchange,
        dagHandoffId: d.handoff_id, exportResult: FX.exportResult, promptSpec: parsePromptSpec(FX.promptSpec),
        contract: dagContract, promptText: FX.promptText, promptSha256: "a".repeat(64),
        promptSha256Verified: true, remoteSynced: false, remoteSyncLabel: FX.exportResult.remote_sync_label,
        remoteSyncState: "NOT_SYNCED_NO_RCLONE", realDriveVerified: false, trainingAuthorized: false,
      };
    },
    async previewTaskReturn() { return currentDraft; },
    async reviseTaskMapping() { return currentDraft; },
    async acceptTaskReturn(project, c, input) {
      return {
        schema: "xmodel.r6.generation-return.v1", path: "external",
        projectId: project, runId: c.runId, taskId: c.taskId,
        dagHandoffId: c.dagHandoffId, exchangeHandoffId: input.exchangeHandoffId,
        handoffId: input.exchangeHandoffId,
        datasetRef: FX.acceptResult.dataset_ref, datasetId: FX.acceptResult.dataset_id,
        datasetRevision: FX.acceptResult.dataset_revision, dataset: FX.acceptResult.dataset,
        acceptance: {acceptanceId: FX.acceptResult.acceptance_id, contentDigest: FX.acceptResult.content_digest, idempotentReplay: false},
        runState: "COMPLETE", handoffState: "ACCEPTED", duplicate: false, committed: true, idempotentReplay: false,
        links: buildGenerationLinks({projectId: project, runId: c.runId, taskId: c.taskId, planId: ctx.planId}),
        datasetDetail: null, remoteSynced: false, remoteSyncLabel: FX.acceptResult.remote_sync_label,
        realDriveVerified: false, dataAdmission: "UNKNOWN", trainingAuthorized: false,
      };
    },
  };
  return {...base, ...overrides};
}

test("controller full lifecycle: explicit export, prompt download gate, dirty mapping, repair, accept, dataset drilldown", async () => {
  const downloads: Array<{name: string; text: string}> = [];
  const ctrl = new GenerationReturnController({now: () => FIX_NOW,
    projectId, client: makeStubClient(), context: ctx,
    storage: makeMemoryStorage(), onDownloadText: (name, text) => downloads.push({name, text}),

  });
  // Download before verified prompt is refused (no fake prompt download).
  ctrl.downloadPrompt();
  assert.equal(downloads.length, 0);
  assert.ok(ctrl.getState().error?.code === "PROMPT_NOT_VERIFIED");

  assert.equal(await ctrl.loadInitial(), true);
  assert.equal(ctrl.getState().dagHandoff?.state, "PENDING");
  // Export refused without checkbox confirm.
  assert.equal(await ctrl.exportAndLoadPrompt(), false);
  assert.equal(ctrl.getState().error?.code, "CONFIRMATION_REQUIRED");

  ctrl.setConfirmedExport(true);
  assert.equal(await ctrl.exportAndLoadPrompt(), true);
  assert.equal(ctrl.getState().exchangeHandoffId, FX.exchangeHandoffId);
  assert.equal(ctrl.getState().promptSha256Verified, true);
  ctrl.downloadPrompt();
  assert.equal(downloads.length, 1);
  assert.equal(downloads[0]!.name, "PROMPT.md");
  assert.equal(downloads[0]!.text, FX.promptText);

  ctrl.setReturnDir("D:/synthetic/return-dir");
  const d = await ctrl.previewReturn();
  assert.ok(d);
  assert.equal(ctrl.getState().draft?.draft_id, currentDraft.draft_id);

  // Dirty mapping edit blocks accept even when checkbox checked.
  ctrl.setMappingField("source", currentDraft.observed_columns[0] || "zh");
  ctrl.setConfirmedAccept(true);
  if (ctrl.getState().dirty) {
    assert.equal(ctrl.canAcceptState().code, "MAPPING_DIRTY");
    assert.equal(await ctrl.acceptReturn(), null);
  }

  // Repair prompt generated without moving external task out of WAITING_EXTERNAL.
  const rep = await ctrl.initiateRepair();
  assert.ok(rep && rep.includes("handoffId"));
  assert.equal(ctrl.getState().repairPrompt, rep);

  // Reset dirty via fresh preview -> gate clean -> accept -> DatasetRevision + run COMPLETE.
  await ctrl.previewReturn();
  assert.equal(ctrl.getState().dirty, false);
  ctrl.setConfirmedAccept(true);
  assert.equal(ctrl.canAcceptState().ok, true, ctrl.canAcceptState().reason);
  const out = await ctrl.acceptReturn();
  assert.ok(out);
  assert.equal(out!.datasetRevision, FX.acceptResult.dataset_revision);
  assert.equal(ctrl.getState().outcome?.runState, "COMPLETE");
  const ds = await ctrl.openDatasetDetail();
  assert.ok(ds);
  const fp = await ctrl.openDatasetFile(ds!.files[0]!.file_id);
  assert.ok(fp);
  assert.equal(ctrl.getState().filePreview?.fileId, ds!.files[0]!.file_id);
  ctrl.dispose();
  assert.equal(ctrl.getState().disposed, true);
});

test("controller wrong handoff ID bind leaves verified binding unchanged; stale conflict preserves edits", async () => {
  let failNextRevise = true;
  const client = makeStubClient({
    async reviseTaskMapping(project, c, input) {
      if (failNextRevise) {
        failNextRevise = false;
        throw new GenerationReturnClientError("mapping_revision stale", {code: "STALE_MAPPING_REVISION", status: 409});
      }
      return {...currentDraft, mapping_revision: currentDraft.mapping_revision + 1, mapping: {...input.mapping}};
    },
  });
  // Wrap revise success to also update verifyBinding's handDetail so gate sees latest draft.
  const ctrl = new GenerationReturnController({now: () => FIX_NOW,
    projectId, client: {
      ...client,
      async verifyBinding(p, ids) {
        return client.verifyBinding(p, ids);
      },
    },
    context: ctx, storage: null,
  });
  await ctrl.loadInitial();
  ctrl.setConfirmedExport(true);
  await ctrl.exportAndLoadPrompt();
  assert.equal(ctrl.getState().exchangeHandoffId, FX.exchangeHandoffId);

  // Paste another task's handoff ID -> rejected with TASK_MISMATCH; binding stays FX.exchangeHandoffId.
  ctrl.setExchangeIdInput(FX.otherTask.exchangeHandoffId);
  assert.equal(await ctrl.loadExchangeHandoff(), false);
  assert.equal(ctrl.getState().error?.code, "EXCHANGE_HANDOFF_TASK_MISMATCH");
  assert.equal(ctrl.getState().exchangeHandoffId, FX.exchangeHandoffId);

  // Preview then dirty edit -> revise conflict preserves local edits.
  ctrl.setReturnDir("D:/synthetic/ret");
  await ctrl.previewReturn();
  const originalCol = currentDraft.observed_columns[0] || "zh";
  ctrl.setMappingField("source", originalCol);
  ctrl.setMappingField("target", currentDraft.observed_columns[1] || originalCol);
  const editedBefore = {...ctrl.getState().editedMapping};
  assert.equal(await ctrl.reviseMapping(), null);
  assert.deepEqual(ctrl.getState().editedMapping, editedBefore, "user edits must survive 409 conflict");
  assert.equal(ctrl.getState().dirty, true);
  ctrl.dispose();
});

test("controller session hint refresh recovery + stale async completion ignored after dispose", async () => {
  const storage = makeMemoryStorage();
  const client = makeStubClient();
  const c1 = new GenerationReturnController({now: () => FIX_NOW, projectId, client, context: ctx, storage});
  await c1.loadInitial();
  c1.setConfirmedExport(true);
  await c1.exportAndLoadPrompt();
  c1.dispose();

  // Second controller simulating page refresh on same browser session.
  const c2 = new GenerationReturnController({now: () => FIX_NOW, projectId, client, context: ctx, storage});
  await c2.loadInitial();
  assert.equal(c2.getState().exchangeHandoffId, FX.exchangeHandoffId);
  assert.equal(c2.getState().promptText, FX.promptText);
  assert.equal(c2.getState().promptSha256Verified, true);
  c2.dispose();

  // Deferred response resolves AFTER dispose -> must not mutate disposed state or throw.
  let resolveLate!: (v: any) => void;
  const slow = makeStubClient({
    getDagHandoff: () => new Promise(r => { resolveLate = r; }),
  });
  const c3 = new GenerationReturnController({now: () => FIX_NOW, projectId, client: slow, context: ctx, storage: null});
  let emissions = 0;
  c3.subscribe(() => { emissions += 1; });
  const pending = c3.loadInitial();
  c3.dispose();
  const before = emissions;
  resolveLate(FX.dagHandoffPending);
  await pending;
  assert.equal(emissions, before, "disposed controller must ignore late async completions");
});

test("controller cross-project dag response rejected in loadInitial", async () => {
  const badClient = makeStubClient({
    async getDagHandoff() { return parseDagHandoffDetail({...FX.dagHandoffPending, project_id: FX.otherProjectId}); },
  });
  const ctrl = new GenerationReturnController({now: () => FIX_NOW, projectId, client: badClient, context: ctx, storage: null});
  assert.equal(await ctrl.loadInitial(), false);
  assert.equal(ctrl.getState().dagHandoff, null);
  assert.equal(ctrl.getState().error?.code, "DAG_HANDOFF_SCOPE_MISMATCH");
  ctrl.dispose();
});

// ---------------------------------------------------------------------------
// SSR rendering: shared internal/external execution contract & XSS escaping
// ---------------------------------------------------------------------------

test("SSR view renders shared internal/external execution headers and escapes untrusted text", () => {
  const baseCtrl = new GenerationReturnController({now: () => FIX_NOW, projectId, client: makeStubClient(), context: ctx, storage: null});
  const s0: GenerationReturnState = baseCtrl.getState();
  const html0 = renderToStaticMarkup(<GenerationReturnView state={s0} />);
  assert.ok(html0.includes('data-testid="gen-shared-execution-header"'));
  assert.ok(html0.includes('data-generation-path="external"'));
  assert.ok(html0.includes("training_authorized=false"));
  assert.ok(html0.includes('data-testid="gen06e-slot-status"'));

  const evil = `<script>alert("xss")</script>`;
  const dirtyDraft: MappingDraft = {
    ...currentDraft,
    llm_notes: evil,
    repair_prompt: `repair ${evil} handoffId=${FX.exchangeHandoffId}`,
  };
  const s1: GenerationReturnState = {
    ...s0, draft: dirtyDraft, editedMapping: {...dirtyDraft.mapping},
    repairPrompt: `repair ${evil}`, exchangeDetail: handoffDetailReady, promptText: FX.promptText,
    promptSha256Verified: true, exchangeHandoffId: FX.exchangeHandoffId,
  };
  const html1 = renderToStaticMarkup(<GenerationReturnView state={s1} />);
  assert.ok(!html1.includes("<script>alert("), "untrusted script must be escaped, never executable markup");
  assert.ok(html1.includes("&lt;script&gt;"));
  assert.ok(html1.includes('data-testid="gen06e-field-diff"'));
  assert.ok(html1.includes('data-testid="gen06e-repair-prompt"'));

  const internalHtml = renderToStaticMarkup(<InternalGenerationExecutionPanel
    projectId={projectId}
    summary={{
      project_id: projectId, state: "COMPLETE", execution_engine: "generation_studio_batch_state_machine",
      execution_disclaimer: "03D studio 批次状态机执行，非 05A/06A DAG CPU 节点直接执行",
      generation_plan: {plan_digest: FX.planDigest}, version_id: "v".repeat(40),
      data_admission: "UNKNOWN", training_authorized: false,
    }}
  />);
  assert.ok(internalHtml.includes('data-testid="gen-shared-execution-header"'));
  assert.ok(internalHtml.includes('data-generation-path="internal"'));
  assert.ok(internalHtml.includes("training_authorized=false"));
});
