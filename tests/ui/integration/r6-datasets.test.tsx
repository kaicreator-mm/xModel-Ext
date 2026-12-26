/**
 * R6 03A dataset import / inspection / file page tests (Node tsx --test; offline).
 *
 * FIXTURE is REAL output of xmodel_ext.api.create_app over an isolated temporary
 * state root (tests/ui/integration/export_r6_03a_fixtures.py): revision 1 keeps
 * one broken JSONL line (BLOCKED), revision 2 is the repaired file (clean
 * candidate), plus a clean CSV import, usage/repair history and the server's
 * negative responses (404 cross-project / wrong revision, 400 path query, 400
 * over-limit, 400 missing source, 400 forged digest).
 *
 * Layers:
 *  1. Cross-language parity: every fixture body parses with the strict TS
 *     parsers and key facts are asserted (never defaulted: unknown -> null).
 *  2. Negative parsing: admitted payloads, cross-project, ref/scope mismatch and
 *     inconsistent pagination are rejected instead of rendered.
 *  3. Derived views: admission (never "admitted"), import decision, blocked-source
 *     commit acknowledgement, form validation, pager, row columns.
 *  4. Deep links: exact revision + file round trip, cross-project rejection,
 *     shell route compatibility without touching route.ts.
 *  5. HTTP client contract with an explicit mock fetcher: GET-only reads, IDs
 *     never paths, POST bodies, error surfacing, SPA-HTML guard.
 *  6. SSR render checks (renderToStaticMarkup, zero fetch).
 *
 * Real Chromium 1280/390 journeys against a real service are in `r6_03a_browser.py`.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

import {parseStudioRoute} from "../../../apps/web/src/route.ts";
import {
  AdmissionBanner,
  DatasetDetailPanel,
  DatasetListPanel,
  DatasetsPage,
  DatasetParseError,
  DistributionSection,
  FieldsSection,
  FileRowsTable,
  HistorySection,
  ImportPreviewView,
  ProvenanceSection,
  VersionsSection,
  admissionView,
  buildCommitBody,
  buildImportRequest,
  cellText,
  commitGate,
  createDatasetHttpClient,
  DATASET_FILE_PREVIEW_LIMIT,
  DatasetHttpError,
  datasetDetailHash,
  datasetListHash,
  EMPTY_IMPORT_FORM,
  filePager,
  importDecision,
  makeDatasetRequestKey,
  parseDatasetDetail,
  parseDatasetFilePreview,
  parseDatasetList,
  parseDatasetPreview,
  parseDatasetRevision,
  parseDatasetDetailRoute,
  parseDistribution,
  resolveDatasetRoute,
  rowColumns,
} from "../../../apps/web/src/datasets/index.ts";
import type {DatasetClient, DatasetDetail, DatasetFilePreview, DatasetList, DatasetPreview} from "../../../apps/web/src/datasets/index.ts";

interface HttpFixture {status: number; body: unknown}
interface FixtureFile {
  schema: string; project_id: string; other_project_id: string; dataset_id: string; file_id: string; file_id_r2: string;
  preview_blocked: unknown; commit_blocked: unknown; preview_clean: unknown; commit_clean_r2: unknown;
  detail_current: HttpFixture; detail_r1_pinned: HttpFixture; detail_missing_revision: HttpFixture;
  file_r1_offset0_limit2: HttpFixture; file_r1_offset4_limit2_last: HttpFixture; file_r1_unpinned_after_newer_revision: HttpFixture;
  file_r1_wrong_revision_pin: HttpFixture;
  file_r2_offset4_limit2_last: HttpFixture; file_r1_wrong_revision_pin: HttpFixture; file_path_query_rejected: HttpFixture;
  file_limit_over_max: HttpFixture; file_cross_project: HttpFixture; list: HttpFixture;
  preview_clean_csv: unknown; commit_clean_csv: unknown; preview_missing_path: HttpFixture; commit_forged_digest: HttpFixture;
}

const FIXTURE = JSON.parse(readFileSync(new URL("../fixtures/r6-03a-dataset-fixtures.json", import.meta.url), "utf8")) as FixtureFile;
const PID = FIXTURE.project_id;
const DS = FIXTURE.dataset_id;
const FID = FIXTURE.file_id;
const FID2 = FIXTURE.file_id_r2;

function cloneJson<T>(x: T): T { return JSON.parse(JSON.stringify(x)) as T; }
function htmlOf(node: React.ReactElement): string { return renderToStaticMarkup(node); }
function text(html: string): string {
  return html.replace(/<[^>]+>/g, " ").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").replace(/&quot;/g, "\"").replace(/&#x27;/g, "'").replace(/\s+/g, " ").trim();
}
function rejects(fn: () => unknown, pattern: RegExp): void {
  assert.throws(fn, (e: unknown) => e instanceof DatasetParseError && pattern.test(e.message));
}

const previewBlocked = () => parseDatasetPreview(FIXTURE.preview_blocked, {projectId: PID});
const previewClean = () => parseDatasetPreview(FIXTURE.preview_clean, {projectId: PID});
const commitBlocked = () => parseDatasetRevision(FIXTURE.commit_blocked, {projectId: PID});
const detailCurrent = () => parseDatasetDetail(FIXTURE.detail_current.body, {projectId: PID, expectedId: DS});
const detailR1 = () => parseDatasetDetail(FIXTURE.detail_r1_pinned.body, {projectId: PID, expectedId: DS, expectedRevision: 1});
const page0 = () => parseDatasetFilePreview(FIXTURE.file_r1_offset0_limit2.body, {projectId: PID, datasetId: DS, fileId: FID, expectedRevision: 1});
const pageLast = () => parseDatasetFilePreview(FIXTURE.file_r1_offset4_limit2_last.body, {projectId: PID, datasetId: DS, fileId: FID, expectedRevision: 1});

// ---------------------------------------------------------------------------
// 1. Cross-language parity with real Python outputs
// ---------------------------------------------------------------------------

test("03A real Python preview parses: r1 keeps the broken line and is blocked, never admitted", () => {
  const pv = previewBlocked();
  assert.equal(pv.projectId, PID);
  assert.equal(pv.name, "clinic-zh-my");
  assert.equal(pv.state, "PREVIEW_READY");
  assert.equal(pv.usable, true);
  assert.equal(pv.trainable, false);
  assert.equal(pv.trainingEligible, false);
  assert.equal(pv.dataAdmission, "BLOCKED");
  assert.deepEqual(pv.trainingBlockers, ["BAD_ROWS_PRESENT"]);
  assert.equal(pv.rowCount, 6);
  assert.equal(pv.validRowCount, 5);
  assert.equal(pv.badRowCount, 1);
  assert.deepEqual(pv.badRows.map(r => [r.path, r.lineNumber]), [["clinic.jsonl", 6]]);
  assert.equal(pv.files.length, 1);
  assert.equal(pv.files[0]!.format, "jsonl");
  assert.equal(pv.license, "CC-BY-4.0");
  assert.equal(pv.licenseSource, "CALLER_DECLARED");
  assert.equal(pv.description, "门诊问答（含 1 条坏行）");
  assert.equal(pv.prompt, "翻译以下句子");
  assert.deepEqual(pv.fields.map(f => f.name).sort(), ["direction", "role", "source", "target"]);
  assert.equal(pv.distribution?.rows, 6);
  assert.equal(pv.distribution?.badRows, 1);
  assert.deepEqual(pv.distribution?.directions, {"zh-my": 5});
  assert.equal(pv.distribution?.lengths.target?.count, 5);
  assert.equal(pv.qualityState, "QUARANTINED");
  assert.match(pv.previewDigest, /^[0-9a-f]{64}$/);
});

test("03A real Python revision / detail parse with exact identity, versions, usage and repair history", () => {
  const r1 = commitBlocked();
  assert.equal(r1.id, DS);
  assert.equal(r1.revision, 1);
  assert.equal(r1.digest, FIXTURE.detail_r1_pinned.body && (FIXTURE.detail_r1_pinned.body as {digest: string}).digest);
  assert.equal(r1.dataAdmission, "BLOCKED");
  assert.equal(r1.trainable, false);
  assert.equal(r1.files.length, 1);
  assert.equal(r1.files[0]!.fileId, FID);
  assert.equal(r1.files[0]!.revision, 1);
  assert.equal(r1.files[0]!.sha256.length, 64);
  assert.equal(r1.files[0]!.rowCount, 6);
  assert.equal(r1.files[0]!.badRowCount, 1);

  const d1 = detailR1();
  assert.equal(d1.revision, 1);
  assert.equal(d1.currentRevision, 2);
  assert.equal(d1.versionCount, 2);
  assert.deepEqual(d1.versions.map(v => v.revision), [2, 1]);
  assert.equal(d1.usageHistory.length, 1);
  assert.equal(d1.usageHistory[0]!.kind, "ENGINEERING_RUN");
  assert.equal(d1.usageHistory[0]!.runId, "run-fixture-1");
  assert.equal(d1.repairHistory.length, 1);

  const d2 = detailCurrent();
  assert.equal(d2.revision, 2);
  assert.equal(d2.trainable, true);
  assert.equal(d2.dataAdmission, "UNKNOWN");
  assert.deepEqual(d2.trainingBlockers, []);
  assert.equal(d2.baseRevision, 1);
  assert.equal(d2.badRowCount, 0);
  assert.equal(d2.files[0]!.fileId, FID2);
  // Unknown facts stay null instead of being invented.
  assert.equal(d2.warnings.length, 0);
});

test("03A real Python file preview parses: pinned revision, original line numbers, bad row kept, ID-only paging", () => {
  const first = page0();
  assert.equal(first.revision, 1);
  assert.equal(first.datasetId, DS);
  assert.equal(first.fileId, FID);
  assert.equal(first.offset, 0);
  assert.equal(first.limit, 2);
  assert.equal(first.total, 6);
  assert.equal(first.items.length, 2);
  assert.equal(first.items[0]!.lineNumber, 1);
  assert.equal(first.items[0]!.valid, true);
  assert.equal((first.items[0]!.record as Record<string, unknown> | null)?.source, "你好");
  assert.equal(first.nextOffset, 2);
  assert.equal(first.hasMore, true);
  assert.equal(first.file.name, "clinic.jsonl");

  const last = pageLast();
  assert.equal(last.offset, 4);
  assert.deepEqual(last.items.map(i => [i.lineNumber, i.valid]), [[5, true], [6, false]]);
  const bad = last.items[1]!;
  assert.equal(bad.record, null);
  assert.equal(bad.raw, "not-json");
  assert.match(bad.error ?? "", /invalid JSON/);
  assert.equal(last.nextOffset, null);
  assert.equal(last.hasMore, false);
});

test("03A real Python list and clean CSV preview parse", () => {
  const list = parseDatasetList(FIXTURE.list.body, {projectId: PID});
  assert.equal(list.returned, 2);
  assert.equal(list.nextCursor, null);
  assert.deepEqual(list.items.map(i => [i.id, i.revision, i.trainable]).sort(), [
    [FIXTURE.list.body && ((FIXTURE.list.body as {items: Array<{id: string}>}).items[0]!.id), 1, true],
    [DS, 2, true],
  ].sort());
  const csv = parseDatasetPreview(FIXTURE.preview_clean_csv, {projectId: PID});
  assert.equal(csv.trainable, true);
  assert.equal(csv.badRowCount, 0);
  assert.equal(csv.files[0]!.format, "csv");
  assert.equal(csv.license, null);
  assert.deepEqual(csv.warnings, ["LICENSE_UNDECLARED"]);
});

// ---------------------------------------------------------------------------
// 2. Negative parsing
// ---------------------------------------------------------------------------

test("03A parsers reject admitted payloads, cross-project data and identity mismatches", () => {
  const admitted = cloneJson(FIXTURE.preview_blocked) as Record<string, unknown>;
  admitted.training_authorized = true;
  rejects(() => parseDatasetPreview(admitted, {projectId: PID}), /training_authorized/);
  rejects(() => parseDatasetPreview(FIXTURE.preview_blocked, {projectId: FIXTURE.other_project_id}), /其他项目/);
  rejects(() => parseDatasetList(FIXTURE.list.body, {projectId: FIXTURE.other_project_id}), /其他项目/);
  rejects(() => parseDatasetDetail(FIXTURE.detail_r1_pinned.body, {projectId: PID, expectedId: "other-ds"}), /id 与请求不一致/);
  rejects(() => parseDatasetDetail(FIXTURE.detail_r1_pinned.body, {projectId: PID, expectedId: DS, expectedRevision: 2}), /revision 与请求不一致/);
  rejects(() => parseDatasetRevision(FIXTURE.preview_blocked, {projectId: PID}), /xmodel-ext-dataset-revision-v1/);
  const scopeless = cloneJson(FIXTURE.detail_r1_pinned.body) as Record<string, unknown>;
  delete scopeless.scope;
  rejects(() => parseDatasetDetail(scopeless, {projectId: PID}), /DATASET_REVISION_DETAIL/);
  const refBad = cloneJson(FIXTURE.commit_blocked) as {ref: Record<string, unknown>};
  refBad.ref.revision = 7;
  rejects(() => parseDatasetRevision(refBad, {projectId: PID}), /ref 与顶层身份不一致/);
  const crossFile = cloneJson(FIXTURE.commit_blocked) as {files: Array<Record<string, unknown>>};
  crossFile.files[0]!.project_id = FIXTURE.other_project_id;
  rejects(() => parseDatasetRevision(crossFile, {projectId: PID}), /跨项目\/跨版本文件/);
});

test("03A file preview parser rejects cross-project, wrong file, revision drift and inconsistent paging", () => {
  rejects(() => parseDatasetFilePreview(FIXTURE.file_r1_offset0_limit2.body, {projectId: FIXTURE.other_project_id, datasetId: DS, fileId: FID}), /其他项目/);
  rejects(() => parseDatasetFilePreview(FIXTURE.file_r1_offset0_limit2.body, {projectId: PID, datasetId: DS, fileId: FID2}), /其他项目 \/ 数据集 \/ 文件/);
  rejects(() => parseDatasetFilePreview(FIXTURE.file_r1_offset0_limit2.body, {projectId: PID, datasetId: DS, fileId: FID, expectedRevision: 2}), /revision 不一致/);
  const drifted = cloneJson(FIXTURE.file_r1_offset0_limit2.body) as Record<string, unknown>;
  drifted.next_offset = 5;
  rejects(() => parseDatasetFilePreview(drifted, {projectId: PID, datasetId: DS, fileId: FID}), /next_offset/);
  const oversized = cloneJson(FIXTURE.file_r1_offset0_limit2.body) as {items: unknown[]};
  oversized.items.push({...oversized.items[0]});
  rejects(() => parseDatasetFilePreview(oversized, {projectId: PID, datasetId: DS, fileId: FID}), /超过 limit/);
  const downloadable = cloneJson(FIXTURE.file_r1_offset0_limit2.body) as Record<string, unknown>;
  downloadable.download_authorized = true;
  rejects(() => parseDatasetFilePreview(downloadable, {projectId: PID, datasetId: DS, fileId: FID}), /download_authorized/);
  rejects(() => parseDatasetFilePreview({detail: "record not found"}, {projectId: PID, datasetId: DS, fileId: FID}), /DATASET_FILE_PREVIEW/);
  const returned = cloneJson(FIXTURE.list.body) as Record<string, unknown>;
  returned.returned = 5;
  rejects(() => parseDatasetList(returned, {projectId: PID}), /returned/);
});

// ---------------------------------------------------------------------------
// 3. Derived views
// ---------------------------------------------------------------------------

test("03A negative responses from the real server are frozen and rejected client-side", () => {
  // Guards the exporter's own asserts: if the server ever starts accepting these,
  // the frozen statuses change and this test fails instead of silently passing.
  const expected: Array<[keyof FixtureFile, number]> = [
    ["preview_missing_path", 400], ["commit_forged_digest", 400], ["file_path_query_rejected", 400],
    ["file_limit_over_max", 400], ["file_cross_project", 404], ["file_r1_unpinned_after_newer_revision", 404],
    ["file_r1_wrong_revision_pin", 404], ["detail_missing_revision", 404],
  ];
  for (const [key, status] of expected) {
    const fixture = FIXTURE[key] as HttpFixture;
    assert.equal(fixture.status, status, key);
    assert.deepEqual(Object.keys(fixture.body as object), ["detail"], key + " must carry only an error detail, never data");
  }
  const fileCtx = {projectId: PID, datasetId: DS, fileId: FID};
  for (const key of ["file_path_query_rejected", "file_limit_over_max", "file_cross_project",
    "file_r1_unpinned_after_newer_revision", "file_r1_wrong_revision_pin"] as const) {
    rejects(() => parseDatasetFilePreview((FIXTURE[key] as HttpFixture).body, fileCtx), /DATASET_FILE_PREVIEW/);
  }
  rejects(() => parseDatasetDetail(FIXTURE.detail_missing_revision.body, {projectId: PID, expectedId: DS, expectedRevision: 9}), /DATASET_REVISION_DETAIL/);
});

test("03A admission view is either 禁训 or 未准入候选 and never claims admission", () => {
  const blocked = admissionView(previewBlocked());
  assert.equal(blocked.level, "error");
  assert.match(blocked.label, /禁训/);
  assert.ok(blocked.reasons.some(r => r.includes("坏行")));
  const clean = admissionView(previewClean());
  assert.equal(clean.level, "warning");
  assert.match(clean.label, /未准入/);
  assert.ok(clean.reasons.some(r => r.includes("training_authorized 恒为 false")));
  const unexplained = admissionView({...previewClean(), dataAdmission: "BLOCKED", trainingBlockers: [], badRowCount: 0});
  assert.equal(unexplained.level, "error");
  assert.ok(unexplained.reasons[0]!.includes("未给出具体原因"));
  // A contradictory payload claiming trainable=true with bad rows is still blocked.
  const contradictory = admissionView({...previewClean(), badRowCount: 2});
  assert.equal(contradictory.level, "error");
  assert.ok(contradictory.reasons.some(r => r.includes("坏行 2 条")));
});

test("03A import decision and commit gate: blocked source needs explicit acknowledgement", () => {
  assert.deepEqual(importDecision(null), {canCommit: false, reasons: ["尚未生成导入预览"]});
  assert.equal(importDecision(previewBlocked()).canCommit, true, "bad rows may be registered for inspection");
  assert.equal(commitGate(previewBlocked(), false).canCommit, false);
  assert.match(commitGate(previewBlocked(), false).reasons.join(" "), /勾选确认/);
  assert.equal(commitGate(previewBlocked(), true).canCommit, true);
  assert.equal(commitGate(previewClean(), false).canCommit, true, "clean source needs no blocked acknowledgement");
  const remote = {...previewClean(), state: "REMOTE_METADATA_ONLY", usable: false, availability: "REMOTE_METADATA_ONLY"};
  const decision = importDecision(remote);
  assert.equal(decision.canCommit, false);
  assert.ok(decision.reasons.some(r => r.includes("PREVIEW_READY")));
  assert.ok(decision.reasons.some(r => r.includes("usable=false")));
  assert.equal(importDecision({...previewClean(), missingShards: ["a-2-of-3.jsonl"]}).canCommit, false);
  assert.equal(importDecision({...previewClean(), files: []}).canCommit, false);
});

test("03A import form validation mirrors server limits and builds a preview-only body", () => {
  const ok = buildImportRequest({path: "  D:/data/clinic.jsonl ", name: " clinic ", license: "CC-BY-4.0", description: "", prompt: ""});
  assert.equal(ok.ok, true);
  if (ok.ok) {
    assert.deepEqual(ok.body, {kind: "dataset", source: "D:/data/clinic.jsonl", role: "FIT", name: "clinic", license: "CC-BY-4.0"});
  }
  const empty = buildImportRequest(EMPTY_IMPORT_FORM);
  assert.equal(empty.ok, false);
  if (!empty.ok) assert.match(empty.errors[0]!, /已授权/);
  assert.equal(buildImportRequest({...EMPTY_IMPORT_FORM, path: "a\u0000b"}).ok, false);
  assert.equal(buildImportRequest({...EMPTY_IMPORT_FORM, path: "x".repeat(4097)}).ok, false);
  assert.equal(buildImportRequest({...EMPTY_IMPORT_FORM, path: "p", name: "n".repeat(121)}).ok, false);
  assert.equal(buildImportRequest({...EMPTY_IMPORT_FORM, path: "p", license: "l".repeat(129)}).ok, false);
  assert.equal(buildImportRequest({...EMPTY_IMPORT_FORM, path: "p", description: "d".repeat(4097)}).ok, false);
  assert.equal(buildImportRequest({...EMPTY_IMPORT_FORM, path: "p", prompt: "q".repeat(8193)}).ok, false);
  // Targeting an existing dataset binds the preview to it so commit becomes its next revision.
  const targeted = buildImportRequest({...EMPTY_IMPORT_FORM, path: "p", datasetId: ` ${DS} `});
  assert.equal(targeted.ok, true);
  if (targeted.ok) assert.equal(targeted.body.dataset_id, DS);
  assert.equal(buildImportRequest({...EMPTY_IMPORT_FORM, path: "p", datasetId: "9bad"}).ok, false);
  const untargeted = buildImportRequest({...EMPTY_IMPORT_FORM, path: "p"});
  assert.equal(untargeted.ok && "dataset_id" in untargeted.body, false, "no dataset_id when creating a new dataset");
  const body = buildCommitBody(previewBlocked(), "req-1");
  assert.deepEqual(body, {kind: "dataset", preview_digest: previewBlocked().previewDigest, request_key: "req-1"});
  assert.match(makeDatasetRequestKey(), /^dsimport-[A-Za-z0-9-]{8,}$/);
  assert.ok(makeDatasetRequestKey().length <= 128);
});

test("03A pager and row columns: original offsets, first/middle/last pages, capped union of record keys", () => {
  assert.deepEqual(filePager(page0()), {prevOffset: null, nextOffset: 2, rangeText: "第 1–2 行，共 6 行"});
  const last = filePager(pageLast());
  assert.equal(last.prevOffset, 2);
  assert.equal(last.nextOffset, null);
  assert.equal(last.rangeText, "第 5–6 行，共 6 行");
  assert.equal(filePager({...pageLast(), total: 0, offset: 0, hasMore: false, nextOffset: null}).rangeText, "文件无记录");
  assert.equal(filePager({...pageLast(), offset: 10, hasMore: false, nextOffset: null}).rangeText, "当前偏移 10 超出文件行数（共 6 行）");
  // A length stat without a server-provided mean stays UNKNOWN; it is never defaulted to 0.
  const noMean = parseDistribution({rows: 1, valid_rows: 1, bad_rows: 0, lengths: {t: {count: 1, min: 2, max: 2}}});
  assert.equal(noMean?.lengths.t?.mean, null);
  const fieldsHtml = htmlOf(<FieldsSection fields={[{name: "t", present: 1, stringValues: 1, types: {str: 1}}]} distribution={noMean}/>);
  assert.match(text(fieldsHtml), /2 \/ UNKNOWN \/ 2/);
  const cols = rowColumns(pageLast().items);
  assert.deepEqual(cols, {keys: ["direction", "role", "source", "target"], truncated: false, textOnly: false});
  const wide = Array.from({length: 12}, (_, i) => ({index: i, lineNumber: i + 1, valid: true, record: {[`k${i}`]: i}, text: null, error: null, raw: null}));
  assert.equal(rowColumns(wide).keys.length, 8);
  assert.equal(rowColumns(wide).truncated, true);
  assert.equal(rowColumns(wide, 12).truncated, false);
  assert.deepEqual(rowColumns([{index: 0, lineNumber: 1, valid: true, record: null, text: "plain", error: null, raw: null}]).textOnly, true);
  assert.equal(cellText(null), "");
  assert.equal(cellText({a: 1}), "{\"a\":1}");
  assert.equal(cellText("x"), "x");
});

// ---------------------------------------------------------------------------
// 4. Deep links
// ---------------------------------------------------------------------------

test("03A deep links round-trip exact revision and file and stay compatible with the shell router", () => {
  assert.equal(datasetListHash(PID), `#/projects/${PID}/datasets`);
  const href = datasetDetailHash({projectId: PID, id: DS, revision: 1, fileId: FID});
  assert.equal(href, `#/projects/${PID}/datasets/${DS}?revision=1&file=${FID}`);
  assert.deepEqual(parseDatasetDetailRoute(href), {projectId: PID, id: DS, revision: 1, fileId: FID});
  assert.deepEqual(parseDatasetDetailRoute(datasetDetailHash({projectId: PID, id: DS})), {projectId: PID, id: DS, revision: null, fileId: null});
  assert.equal(parseStudioRoute(href).page, "datasets");
  assert.equal(parseStudioRoute(href).project, PID);
  for (const bad of ["#/projects/p/datasets", "#/projects/p/datasets/9bad/file", `#/projects/p/datasets/${DS}?revision=0`,
    `#/projects/p/datasets/${DS}?revision=1&file=zzz`, `#/projects/p/datasets/${DS}?revision=1x`, "#/projects/p/datasets/a/b/c"]) {
    assert.equal(parseDatasetDetailRoute(bad), null, bad);
  }
  assert.throws(() => datasetDetailHash({projectId: PID, id: "9bad", revision: 1}), /invalid dataset id/);
  assert.throws(() => datasetDetailHash({projectId: PID, id: DS, revision: 0}), /positive integer/);
  assert.throws(() => datasetDetailHash({projectId: PID, id: DS, fileId: "f1"}), /invalid file id/);
});

test("03A route resolution rejects a deep link that names another project instead of re-pointing it", () => {
  assert.deepEqual(resolveDatasetRoute(PID, null), {ok: true, view: "list"});
  assert.deepEqual(resolveDatasetRoute(PID, `#/projects/${PID}/datasets`), {ok: true, view: "list"});
  const own = resolveDatasetRoute(PID, datasetDetailHash({projectId: PID, id: DS, revision: 1, fileId: FID}));
  assert.equal(own.ok, true);
  if (own.ok && own.view === "detail") {
    assert.deepEqual(own.query, {id: DS, revision: 1, fileId: FID});
    assert.equal(own.href, `#/projects/${PID}/datasets/${DS}?revision=1&file=${FID}`);
  } else assert.fail("expected detail view");
  const foreign = resolveDatasetRoute(PID, datasetDetailHash({projectId: FIXTURE.other_project_id, id: DS, revision: 1}));
  assert.equal(foreign.ok, false);
  if (!foreign.ok) assert.match(foreign.error, /跨项目/);
});

// ---------------------------------------------------------------------------
// 5. HTTP client contract (explicit mock fetcher — a test double, not a server)
// ---------------------------------------------------------------------------

type Call = {url: string; method: string; body: unknown; headers: Record<string, string>; signal: AbortSignal | undefined};

function mockFetch(routes: Record<string, () => HttpFixture>, capture: Call[]): typeof fetch {
  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const call: Call = {url, method: init?.method ?? "GET", body: init?.body ? JSON.parse(String(init.body)) : undefined,
      headers: (init?.headers as Record<string, string>) ?? {}, signal: init?.signal ?? undefined};
    capture.push(call);
    const route = Object.entries(routes).find(([prefix]) => url.startsWith(prefix));
    if (!route) return new Response(JSON.stringify({detail: "no route: " + url}), {status: 404, headers: {"content-type": "application/json"}});
    const fixture = route[1]();
    return new Response(JSON.stringify(fixture.body), {status: fixture.status, headers: {"content-type": "application/json; charset=utf-8"}});
  }) as typeof fetch;
}

test("03A HTTP client: GET-only reads by ID (never path), pinned revision, strict parsing", async () => {
  const calls: Call[] = [];
  const base = `/api/v1/projects/${encodeURIComponent(PID)}`;
  const client: DatasetClient = createDatasetHttpClient(mockFetch({
    [`${base}/datasets?studio=true`]: () => FIXTURE.list,
    // A (buggy) proxy answering a revision=2 request with the r1 body must be caught client-side.
    [`${base}/datasets/${DS}?revision=2`]: () => FIXTURE.detail_r1_pinned,
    [`${base}/datasets/${DS}?revision=1`]: () => FIXTURE.detail_r1_pinned,
    [`${base}/datasets/${DS}/files/${FID}?offset=4&limit=2&revision=1`]: () => FIXTURE.file_r1_offset4_limit2_last,
  }, calls));
  const list = await client.list(PID);
  assert.equal(list.items.length, 2);
  const detail = await client.detail(PID, {id: DS, revision: 1});
  assert.equal(detail.revision, 1);
  assert.equal(detail.usageHistory.length, 1);
  const page = await client.filePreview(PID, {id: DS, revision: 1, fileId: FID}, 4, 2);
  assert.equal(page.items[1]!.lineNumber, 6);
  assert.equal(calls.length, 3);
  for (const call of calls) {
    assert.equal(call.method, "GET", call.url);
    assert.equal(call.body, undefined);
    assert.equal(call.headers.Accept, "application/json");
    assert.ok(!call.url.includes("path="), "file previews must not pass paths");
    assert.ok(!call.url.includes("clinic.jsonl"), "source paths never travel in URLs");
  }
  assert.match(calls[2]!.url, /revision=1/);
  // Cursor paging: the client forwards the server cursor and surfaces the next one.
  const more = createDatasetHttpClient(mockFetch({
    [`${base}/datasets?studio=true&cursor=`]: () => ({status: 200, body: {scope: "DATASET_REVISION_LIST", project_id: PID, items: [FIXTURE.commit_blocked], returned: 1, next_cursor: null, training_authorized: false}}),
  }, calls));
  const next = await more.list(PID, {cursor: "eyJhIjoxfQ"});
  assert.equal(next.items.length, 1);
  assert.equal(next.nextCursor, null);
  assert.match(calls[3]!.url, /cursor=eyJhIjoxfQ$/);
  await assert.rejects(() => client.filePreview(PID, {id: DS, revision: 1, fileId: FID}, -1, 2), /offset/);
  await assert.rejects(() => client.filePreview(PID, {id: DS, revision: 1, fileId: FID}, 0, 101), /limit/);
  await assert.rejects(() => client.filePreview(PID, {id: DS, revision: 1}, 0, 2), /file_id/);
  await assert.rejects(() => client.detail(PID, {id: DS, revision: 2}), /revision 与请求不一致/);
});

test("03A HTTP client: preview/commit POST bodies, server errors surfaced, SPA HTML guard, offline", async () => {
  const calls: Call[] = [];
  const base = `/api/v1/projects/${encodeURIComponent(PID)}`;
  const client = createDatasetHttpClient(mockFetch({
    [`${base}/imports/preview`]: () => ({status: 200, body: FIXTURE.preview_blocked}),
    [`${base}/imports/commit`]: () => FIXTURE.commit_forged_digest,
    [`${base}/datasets/${DS}?revision=9`]: () => FIXTURE.detail_missing_revision,
    // A proxy answering with another project's list must be caught client-side.
    [`${base}/datasets?studio=true`]: () => ({status: 200, body: {...(FIXTURE.list.body as object), project_id: FIXTURE.other_project_id}}),
  }, calls));
  const pv = await client.preview(PID, {kind: "dataset", source: "x", role: "FIT"});
  assert.equal(pv.badRowCount, 1);
  assert.equal(calls[0]!.method, "POST");
  assert.equal(calls[0]!.headers["Content-Type"], "application/json");
  assert.equal(DATASET_FILE_PREVIEW_LIMIT, 50);
  await assert.rejects(() => client.commit(PID, {preview_digest: "zz", request_key: "k"}), /preview_digest/);
  await assert.rejects(() => client.commit(PID, {preview_digest: pv.previewDigest, request_key: "forged"}),
    (e: unknown) => e instanceof DatasetHttpError && e.status === 400 && /unknown preview_digest/.test(e.message));
  assert.deepEqual(calls[1]!.body, {kind: "dataset", preview_digest: pv.previewDigest, request_key: "forged"});
  await assert.rejects(() => client.detail(PID, {id: DS, revision: 9}),
    (e: unknown) => e instanceof DatasetHttpError && e.status === 404 && /record not found/.test(e.message));
  // Cross-project payload from a (buggy) proxy is rejected client-side too.
  await assert.rejects(() => client.list(PID), /其他项目/);
  const spa = createDatasetHttpClient((async () => new Response("<!doctype html><html>app</html>", {status: 200, headers: {"content-type": "text/html"}})) as typeof fetch);
  await assert.rejects(() => spa.list(PID), /非 JSON/);
  const offline = createDatasetHttpClient((async () => { throw new TypeError("fetch failed"); }) as typeof fetch);
  await assert.rejects(() => offline.list(PID), /无法连接数据集服务/);
});

// ---------------------------------------------------------------------------
// 6. SSR render (zero fetch)
// ---------------------------------------------------------------------------

test("03A preview view renders blocked decision, bad row line and never an admitted state", () => {
  const html = text(htmlOf(<ImportPreviewView preview={previewBlocked()}/>));
  assert.match(html, /导入预览 · clinic-zh-my/);
  assert.match(html, /PREVIEW_READY/);
  assert.match(html, /usable=true/);
  assert.match(html, /trainable=false/);
  assert.match(html, /该预览可登记为不可变候选版本/);
  assert.match(html, /登记 ≠ 准入 ≠ 训练/);
  assert.match(html, /禁训 · BLOCKED/);
  assert.match(html, /clinic\.jsonl 第 6 行/);
  assert.match(html, /数据准入：禁训/);
  assert.ok(!/已准入|训练已授权|training_authorized=true/.test(html));
  const clean = text(htmlOf(<ImportPreviewView preview={previewClean()}/>));
  assert.match(clean, /候选 · 未准入（UNKNOWN）/);
  assert.match(clean, /trainable=true/);
});

test("03A detail sections render identity facts, UNKNOWN for undeclared generation facts, versions and history", () => {
  const d1 = detailR1();
  const banner = text(htmlOf(<AdmissionBanner rev={d1}/>));
  assert.match(banner, /数据准入：禁训 · BLOCKED/);
  assert.match(banner, /存在坏行/);
  const prov = text(htmlOf(<ProvenanceSection rev={d1}/>));
  assert.match(prov, /生成模型 未声明（UNKNOWN）/);
  assert.match(prov, /提示词 翻译以下句子/);
  assert.match(prov, /许可 CC-BY-4\.0（CALLER_DECLARED）/);
  assert.match(prov, /来源类型 local/);
  const declared = text(htmlOf(<ProvenanceSection rev={{...d1, generationModels: {teacher: "local/none"}}}/>));
  assert.match(declared, /"teacher": "local\/none"/);
  const versions = htmlOf(<VersionsSection detail={d1} onOpen={() => {}}/>);
  assert.match(text(versions), /版本历史（2）/);
  assert.match(versions, /datasets-version-2/);
  assert.match(versions, /datasets-version-1/);
  assert.match(versions, /当前/);
  assert.match(versions, /查看中/);
  const history = text(htmlOf(<HistorySection detail={d1}/>));
  assert.match(history, /本版本有 1 条使用记录/);
  assert.match(history, /ENGINEERING_RUN/);
  assert.match(history, /1 条修复记录/);
  const fields = text(htmlOf(<FieldsSection fields={d1.fields} distribution={d1.distribution}/>));
  assert.match(fields, /字段（4）/);
  assert.match(fields, /target/);
  const dist = text(htmlOf(<DistributionSection distribution={d1.distribution}/>));
  assert.match(dist, /方向 zh-my 5/);
  assert.match(dist, /角色 FIT 5/);
  const none = text(htmlOf(<FieldsSection fields={[]} distribution={null}/>));
  assert.match(none, /服务端未报告字段（UNKNOWN）/);
  assert.match(text(htmlOf(<DistributionSection distribution={null}/>)), /服务端未报告分布（UNKNOWN）/);
});

test("03A file rows table keeps the original line number and marks the bad row with its error and raw text", () => {
  const html = htmlOf(<FileRowsTable page={pageLast()}/>);
  const flat = text(html);
  assert.match(flat, /第 5–6 行，共 6 行/);
  assert.match(flat, /本文件坏行 1/);
  assert.match(html, /datasets-row-5/);
  assert.match(html, /datasets-row-6/);
  assert.match(html, /datasets-bad-row-tag/);
  assert.match(html, /datasets-row-error-6/);
  assert.match(flat, /invalid JSON/);
  assert.match(flat, /原文：not-json/);
  assert.match(flat, /请坐下/);
});

test("03A panels SSR-render honest initial states: loading, cross-project route error, empty list", () => {
  const never: DatasetClient = {
    list: () => new Promise(() => {}),
    preview: () => new Promise(() => {}),
    commit: () => new Promise(() => {}),
    detail: () => new Promise(() => {}),
    filePreview: () => new Promise(() => {}),
  };
  const loading = htmlOf(<DatasetListPanel projectId={PID} client={never}/>);
  assert.match(loading, /datasets-list-loading/);
  assert.match(loading, /datasets-import-path/);
  assert.match(text(loading), /登记不等于准入或训练授权/);
  const foreign = htmlOf(<DatasetsPage projectId={PID} hashRoute={`#/projects/${FIXTURE.other_project_id}/datasets/${DS}`} client={never}/>);
  assert.match(foreign, /datasets-route-error/);
  assert.match(text(foreign), /数据集深链指向其他项目/);
  const detailLoading = htmlOf(<DatasetDetailPanel projectId={PID} query={{id: DS, revision: 1}} client={never}/>);
  assert.match(detailLoading, /datasets-detail-loading/);
});
