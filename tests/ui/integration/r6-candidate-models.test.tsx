/**
 * R6 08B candidate models UI / parser / client tests (Node tsx --test, offline).
 *
 * Fixtures are REAL Python outputs of CandidateModelService stored in
 * tests/models/registry/fixtures/r6_08b_web_fixtures.json and independently
 * verified by tests/models/registry/test_r6_08b_web_fixture.py.
 *
 * Mock fetcher in the last test is an explicitly labeled test double for HTTP
 * envelope parsing only; real browser + FastAPI evidence lives in
 * tests/ui/integration/r6_08b_browser.py.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";

import {
  CandidateApiError,
  CandidateParseError,
  CandidateModelsPanel,
  CandidateDetailSections,
  CandidateFailureAlert,
  buildCandidateTransformRequest,
  canExportCandidate,
  canManualAdopt,
  canRunTrial,
  createCandidateModelsHttpClient,
  failureViewFromReceipt,
  parseCandidateDetail,
  parseCandidateOverview,
  parseCandidatePreflightReport,
  parseCandidateTransformResponse,
  unsupportedPrecisionsSummary,
} from "../../../apps/web/src/models/index.ts";
import {collectAllLinks, parseLinkStatus} from "../../../apps/web/src/models/model.ts";
import {isSafeInternalHref} from "../../../apps/web/src/models/route.ts";
import type {CandidateDetail, CandidateModelsClient} from "../../../apps/web/src/models/candidateTypes.ts";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const fx = JSON.parse(
  readFileSync(new URL("../../../tests/models/registry/fixtures/r6_08b_web_fixtures.json", import.meta.url), "utf-8"),
) as Record<string, any>;

function cloneJson<T>(v: T): T {
  return JSON.parse(JSON.stringify(v)) as T;
}

function tagOpeningHtml(html: string, testId: string): string {
  const marker = `data-testid="${testId}"`;
  const idx = html.indexOf(marker);
  assert.notEqual(idx, -1, `testid ${testId} present in markup`);
  const start = html.lastIndexOf("<", idx);
  const end = html.indexOf(">", idx);
  return html.slice(start, end + 1);
}

function detailSectionsProps(d: CandidateDetail, overrides: Partial<Parameters<typeof CandidateDetailSections>[0]> = {}) {
  return {
    detail: d, slot: "fx-slot", onSlotChange: () => {},
    trialPrompt: "hello world", onTrialPromptChange: () => {},
    trialMode: "new_process" as const, onTrialModeChange: () => {},
    adoptConfirmed: false, onAdoptConfirmedChange: () => {},
    exportConfirmed: false, onExportConfirmedChange: () => {},
    adoptNote: "", onAdoptNoteChange: () => {},
    onTrial: () => {}, onAdopt: () => {}, onExport: () => {},
    busy: false, ...overrides,
  };
}

test("Python fixture parses cleanly through strict 08B + 02B parsers with all link invariants", () => {
  const pid = fx.overview.project_id as string;
  const ov = parseCandidateOverview(fx.overview, pid);
  assert.ok(ov.items.length >= 4);
  assert.ok(ov.items.some(i => i.artifact_kind === "ADAPTER"));
  assert.ok(ov.items.filter(i => i.artifact_kind === "QUANTIZED").length >= 2);
  assert.ok(ov.recent_runs.some(r => r.status === "FAILED"));
  assert.ok(ov.recent_runs.some(r => r.status === "SUCCEEDED"));

  for (const key of ["detailInitial", "detailLifecycle", "detailAdoptedTarget"] as const) {
    const d = parseCandidateDetail(fx[key], {projectId: pid});
    assert.equal(d.schema, "xmodel-ext-candidate-detail-v1");
    assert.equal(d.mobile_usable, false);
    assert.equal(d.quality_qualified, false);
    assert.equal(d.base_replaced, false);
    assert.equal(d.lineage.model_lineage.lineage_digest, d.model_detail.lineage.lineage_digest);
    assert.ok(d.lineage.chain.length >= 2);
    for (const l of collectAllLinks(d.model_detail)) {
      parseLinkStatus(l);
      if (!l.enabled) assert.ok(l.reason && l.reason.trim().length > 0);
    }
  }
  const tr = parseCandidateTransformResponse(fx.transformResult, pid);
  assert.equal(tr.revision.digest, fx.transformResult.revision.digest);
  assert.equal(tr.receipt.status, "SUCCEEDED");
  assert.equal(tr.replayed, false);

  const initQ4 = parseCandidateDetail(fx.detailInitial);
  assert.equal(initQ4.model_detail.card.quantization.bits, 4);
  assert.equal(initQ4.model_detail.card.quantization.quant_method, "gguf_q4_0");
  const lifeQ4 = parseCandidateDetail(fx.detailLifecycle);
  assert.equal(lifeQ4.model_detail.trial.state, "VERIFIED_RECEIPT");
  assert.equal(lifeQ4.model_detail.export.state, "AVAILABLE");
});

test("strict parsers reject forged claims, cross-project swaps, digest pins and unsafe export hrefs", () => {
  const raw = cloneJson(fx.detailLifecycle);
  raw.mobile_usable = true;
  assert.throws(() => parseCandidateDetail(raw), CandidateParseError);

  const raw2 = cloneJson(fx.detailLifecycle);
  raw2.quality_qualified = true;
  assert.throws(() => parseCandidateDetail(raw2), CandidateParseError);

  const raw3 = cloneJson(fx.detailLifecycle);
  raw3.base_replaced = true;
  assert.throws(() => parseCandidateDetail(raw3), CandidateParseError);

  assert.throws(() => parseCandidateDetail(cloneJson(fx.detailLifecycle), {projectId: "other-project"}), CandidateParseError);
  assert.throws(() => parseCandidateDetail(cloneJson(fx.detailLifecycle), {expectedDigest: "0".repeat(64)}), CandidateParseError);

  // Tamper embedded 02B detail so root ref no longer matches outer ref -> parseModelDetail rejects.
  const raw4 = cloneJson(fx.detailLifecycle);
  raw4.model_detail.ref.id = "tampered-id";
  assert.throws(() => parseCandidateDetail(raw4));

  // Unsafe external download URL refused.
  const raw5 = cloneJson(fx.detailLifecycle);
  raw5.exports[0].download_href = "https://untrusted.example/weights";
  assert.throws(() => parseCandidateDetail(raw5), CandidateParseError);
  raw5.exports[0].download_href = "javascript:alert(1)";
  assert.throws(() => parseCandidateDetail(raw5), CandidateParseError);

  const ov = cloneJson(fx.overview);
  ov.items[0].mobile_usable = true;
  assert.throws(() => parseCandidateOverview(ov), CandidateParseError);

  // Forged auto_adopted adoption state refused.
  const badAdopt = cloneJson(fx.detailLifecycle);
  badAdopt.adoption.auto_adopted = true;
  assert.throws(() => parseCandidateDetail(badAdopt), CandidateParseError);
});

test("trial, manual adoption and export enablement flags are independent and honest", () => {
  const init = parseCandidateDetail(fx.detailInitial);
  assert.equal(canRunTrial(init).enabled, true);
  assert.equal(canManualAdopt(init, false).enabled, false);
  assert.equal(canManualAdopt(init, true).enabled, true);
  assert.equal(canExportCandidate(init, false).enabled, false);
  assert.equal(canExportCandidate(init, true).enabled, true);
  // Toggling adoption confirmation alone never enables export; vice versa.
  const onlyAdoptChecked = {adoptChecked: true, exportChecked: false};
  assert.equal(canManualAdopt(init, onlyAdoptChecked.adoptChecked).enabled, true);
  assert.equal(canExportCandidate(init, onlyAdoptChecked.exportChecked).enabled, false);
});

test("separation facts from Python lifecycle roundtrip: trial/export did not adopt Q4, adopting FP16 exported nothing", () => {
  const life = parseCandidateDetail(fx.detailLifecycle);
  const adoptedTarget = parseCandidateDetail(fx.detailAdoptedTarget);
  const ls = fx.lifecycleSummary;
  assert.equal(life.adoption.adopted_ref?.digest, ls.adoptedDigest);
  assert.notEqual(life.ref.digest, ls.adoptedDigest);
  assert.deepEqual(life.adopted_in_any_slot, []);
  assert.equal(life.exports.length, 1);
  assert.equal(adoptedTarget.exports.length, 0);
  assert.equal(adoptedTarget.adoption.adopted_ref?.digest, ls.adoptedDigest);
});

test("failureViewFromReceipt surfaces measured merge/Q4 errors and thresholds without fabricating numbers", () => {
  const mf = failureViewFromReceipt(fx.failureMerge.receipt, fx.failureMerge.code, fx.failureMerge.message);
  assert.equal(mf.code, "MERGE_NOT_EQUIVALENT");
  assert.equal(mf.stage, "MERGE");
  assert.equal(mf.baseUnchanged, true);
  assert.equal(mf.publishedCount, 0);
  assert.equal(mf.receiptDigest, fx.failureMerge.receipt.receipt_digest);
  assert.ok(mf.metricLines.some(l => l.includes("mean_abs_error") && l.includes("阈值")));
  assert.ok(mf.metricLines.some(l => l.includes("max_abs_error")));

  const mp = failureViewFromReceipt(fx.failureMissingParent.receipt, fx.failureMissingParent.code, fx.failureMissingParent.message);
  assert.equal(mp.baseUnchanged, true);
  assert.equal(mp.publishedCount, 0);
  assert.equal(mp.metricLines.length, 0, "missing parent has no measured quantization error -> no zero-filled error line");
});

test("buildCandidateTransformRequest pins known base refs, strictQ4 toggle, adapter ref and QUANTIZE shapes", () => {
  const baseRef = fx.baseRef as {project_id: string; kind: "model"; id: string; revision: number; digest: string};
  const knownRefs = [baseRef];
  const r1 = buildCandidateTransformRequest({
    projectId: baseRef.project_id, name: "my-cand", transformKind: "MERGE", adapterSourceMode: "path",
    adapterPath: fx.adapterPath, adapterRefId: "", parentId: baseRef.id, sourceId: "",
    precisions: ["FP16", "Q8", "Q4"], quantPrecision: "Q8", mergeScale: 1, strictQ4: false,
    requestKey: "rk-fixed-1", knownRefs,
  });
  assert.deepEqual(r1.candidate.parent_ref, baseRef, "known base ref pinned with exact revision/digest");
  assert.equal(r1.candidate.adapter_path, fx.adapterPath);
  assert.deepEqual((r1.transform as any).precisions, ["FP16", "Q8", "Q4"]);
  assert.equal("thresholds" in r1.transform, false);

  const r2 = buildCandidateTransformRequest({
    projectId: baseRef.project_id, name: "my-cand", transformKind: "MERGE", adapterSourceMode: "path",
    adapterPath: fx.adapterPath, adapterRefId: "", parentId: baseRef.id, sourceId: "",
    precisions: ["FP16", "Q4"], quantPrecision: "Q8", mergeScale: 2, strictQ4: true,
    requestKey: "rk-fixed-1", knownRefs,
  });
  assert.deepEqual(r2.transform.thresholds, {Q4: {mean_abs_error: 0}});
  assert.equal(r2.transform.merge_scale_multiplier, 2);
  assert.equal(r1.request_key, r2.request_key, "request key reused for replay unless user clicks new key");

  const r3 = buildCandidateTransformRequest({
    projectId: baseRef.project_id, name: "q4-from-src", transformKind: "QUANTIZE", adapterSourceMode: "path",
    adapterPath: "", adapterRefId: "", parentId: "", sourceId: "srcEntity", precisions: [], quantPrecision: "Q4",
    mergeScale: 1, strictQ4: false, requestKey: "rk-q", knownRefs,
  });
  assert.equal(r3.transform.kind, "QUANTIZE");
  assert.equal(r3.transform.precision, "Q4");
  assert.equal("adapter_path" in r3.candidate, false);
});

test("CandidateDetailSections renders separation controls with exact disabled/enabled state per checkbox", () => {
  const life = parseCandidateDetail(fx.detailLifecycle);
  const ls = fx.lifecycleSummary;

  // None confirmed: adopt and export both disabled, trial enabled.
  const h0 = renderToStaticMarkup(React.createElement(CandidateDetailSections, detailSectionsProps(life)));
  assert.ok(tagOpeningHtml(h0, "candidate-trial-btn").includes("disabled") === false, "trial enabled with verified files");
  assert.ok(tagOpeningHtml(h0, "candidate-adopt-btn").includes("disabled"), "adopt disabled until confirmed");
  assert.ok(tagOpeningHtml(h0, "candidate-export-btn").includes("disabled"), "export disabled until confirmed");

  // Adopt confirmed only: adopt enabled, export STILL disabled.
  const h1 = renderToStaticMarkup(React.createElement(CandidateDetailSections, detailSectionsProps(life, {adoptConfirmed: true, exportConfirmed: false})));
  assert.ok(!tagOpeningHtml(h1, "candidate-adopt-btn").includes("disabled"));
  assert.ok(tagOpeningHtml(h1, "candidate-export-btn").includes("disabled"));

  // Export confirmed only: export enabled, adopt STILL disabled.
  const h2 = renderToStaticMarkup(React.createElement(CandidateDetailSections, detailSectionsProps(life, {adoptConfirmed: false, exportConfirmed: true})));
  assert.ok(tagOpeningHtml(h2, "candidate-adopt-btn").includes("disabled"));
  assert.ok(!tagOpeningHtml(h2, "candidate-export-btn").includes("disabled"));

  const di = h0.indexOf('data-testid="candidate-adopted-digest"');
  assert.ok(di >= 0 && h0.slice(di, di + 300).includes(ls.adoptedDigest), "shows slot's adopted FP16 digest, not Q4's own digest");
  assert.ok(!h0.slice(di, di + 300).includes(ls.q4Digest) || ls.q4Digest === ls.adoptedDigest);
  const si = h0.indexOf('data-testid="candidate-adopted-slots"');
  assert.ok(si >= 0 && h0.slice(si, si + 120).includes("无"), "Q4 itself is not adopted in any slot");
  assert.ok(h0.includes('data-testid="metric-llama_runtime">NOT_RUN<'));
  assert.ok(h0.includes('data-testid="metric-native_q4_kernel">false<'));
  assert.ok(h0.includes(`href="${life.exports[0].download_href}"`));
  assert.ok(isSafeInternalHref(life.exports[0].download_href));

  const itemCount = (h0.match(/data-testid="candidate-lineage-item"/g) || []).length;
  assert.equal(itemCount, life.lineage.chain.length);

  const alertHtml = renderToStaticMarkup(React.createElement(CandidateFailureAlert, {
    failure: failureViewFromReceipt(fx.failureMerge.receipt, fx.failureMerge.code, fx.failureMerge.message),
  }));
  assert.ok(alertHtml.includes("MERGE_NOT_EQUIVALENT"));
  assert.ok(alertHtml.includes("base_unchanged=true"));
  assert.ok(alertHtml.includes('data-testid="failure-metrics"'));
});

test("CandidateModelsPanel initial render mounts formal AntD shell without running effects", () => {
  const never = () => new Promise<never>(() => {});
  const stubClient: CandidateModelsClient = {
    overview: never as any, detail: never as any, transform: never as any, preflight: never as any,
    transformRuns: never as any, trial: never as any, adopt: never as any, exportCandidate: never as any,
  };
  const html = renderToStaticMarkup(React.createElement(CandidateModelsPanel, {
    projectId: "web-08b", client: stubClient,
    initialForm: {name: "cand-initial", adapterPath: fx.adapterPath, parentRef: fx.baseRef, kind: "MERGE"},
    initialSlot: "fx-slot",
  }));
  assert.ok(html.includes('data-testid="candidate-models-panel"'));
  assert.ok(html.includes('data-testid="candidate-form-name"'));
  assert.ok(html.includes('value="cand-initial"'));
  assert.ok(html.includes('data-testid="candidate-submit-transform"'));
  assert.ok(html.includes('data-testid="candidate-preflight-precision-btn"'));
  assert.ok(html.includes("mobile_usable=false"));
});

test("real preflight fixtures parse strictly and surface supported alternatives on PRECISION_UNSUPPORTED", () => {
  const pid = fx.overview.project_id as string;
  const pq = parseCandidatePreflightReport(fx.preflightQwen3, pid);
  assert.equal(pq.ok, true);
  assert.deepEqual(pq.supported_precisions, ["FP16", "Q8", "Q4"]);

  const pl = parseCandidatePreflightReport(fx.preflightNonQwen3, pid);
  assert.deepEqual(pl.supported_precisions, ["FP16", "Q4"]);
  assert.deepEqual(pl.recommended_default_precisions, ["FP16", "Q4"]);
  assert.ok(unsupportedPrecisionsSummary(pl.unsupported_precisions).includes("Q8(Q8_ARCH_UNSUPPORTED)"));

  const forged = cloneJson(fx.preflightQwen3);
  forged.weights_loaded = true;
  assert.throws(() => parseCandidatePreflightReport(forged), CandidateParseError);
  const forged2 = cloneJson(fx.preflightQwen3);
  forged2.staging_written = true;
  assert.throws(() => parseCandidatePreflightReport(forged2), CandidateParseError);
  assert.throws(() => parseCandidatePreflightReport(cloneJson(fx.preflightQwen3), {projectId: "other"}), CandidateParseError);

  const pfBlock = fx.preflightNonQwen3ExplicitQ8;
  assert.equal(pfBlock.ok, false);
  const fv = failureViewFromReceipt({
    status: "FAILED", error_code: "PRECISION_UNSUPPORTED", message: pfBlock.message,
    base_unchanged: true, model_revisions_published: 0,
    details: {
      supported_precisions: pfBlock.supported_precisions,
      recommended_default_precisions: pfBlock.recommended_default_precisions,
      unsupported_precisions: pfBlock.unsupported_precisions,
    },
  }, "PRECISION_UNSUPPORTED", pfBlock.message);
  assert.ok(fv.metricLines.some(l => l.includes("可选精度: FP16, Q4") && l.includes("推荐默认: FP16, Q4")));
  assert.ok(fv.metricLines.some(l => l.includes("Q8(Q8_ARCH_UNSUPPORTED)")));
});

test("HTTP client parses real-shaped payloads and structured CandidateApiError (explicit mock fetch test double)", async () => {
  const calls: Array<{url: string; method: string; body?: string}> = [];
  const mockFetcher = (async (url: string | URL | Request, init?: RequestInit) => {
    const u = String(url);
    const method = init?.method || "GET";
    calls.push({url: u, method, body: typeof init?.body === "string" ? init.body : undefined});
    if (u.includes("/transform") && method === "POST") {
      const body = JSON.parse(String(init?.body));
      if (body.transform?.merge_scale_multiplier === 2) {
        return new Response(JSON.stringify({
          detail: {
            code: "MERGE_NOT_EQUIVALENT", message: fx.failureMerge.message, reasons: ["mean_abs_error"],
            receipt: fx.failureMerge.receipt, details: fx.failureMerge.receipt.details, replayed: false,
          },
        }), {status: 400, headers: {"Content-Type": "application/json"}});
      }
      return new Response(JSON.stringify(fx.transformResult), {status: 200, headers: {"Content-Type": "application/json"}});
    }
    if (u.endsWith("/preflight") && method === "POST") {
      return new Response(JSON.stringify(fx.preflightQwen3), {status: 200, headers: {"Content-Type": "application/json"}});
    }
    if (u.endsWith("/candidate-models")) {
      return new Response(JSON.stringify(fx.overview), {status: 200, headers: {"Content-Type": "application/json"}});
    }
    return new Response(JSON.stringify(fx.detailInitial), {status: 200, headers: {"Content-Type": "application/json"}});
  }) as typeof fetch;

  const client = createCandidateModelsHttpClient(mockFetcher);
  const ov = await client.overview("web-08b");
  assert.equal(ov.items.length, fx.overview.items.length);
  const pf = await client.preflight("web-08b", {candidate: {name: "x"}, transform: {kind: "MERGE"}});
  assert.deepEqual(pf.supported_precisions, ["FP16", "Q8", "Q4"]);

  await assert.rejects(
    client.transform("web-08b", {
      candidate: {name: "x"}, transform: {kind: "MERGE", merge_scale_multiplier: 2}, request_key: "k",
    }),
    (err: unknown) => {
      assert.ok(err instanceof CandidateApiError);
      assert.equal(err.status, 400);
      assert.equal(err.code, "MERGE_NOT_EQUIVALENT");
      assert.ok(err.receipt && err.receipt.receipt_digest === fx.failureMerge.receipt.receipt_digest);
      return true;
    },
  );

  const ok = await client.transform("web-08b", {candidate: {name: "ok"}, transform: {kind: "REGISTER_ADAPTER"}});
  assert.equal(ok.revision.digest, fx.transformResult.revision.digest);
  assert.ok(calls.every(c => c.url.includes("/api/v1/projects/web-08b/candidate-models")));
});
