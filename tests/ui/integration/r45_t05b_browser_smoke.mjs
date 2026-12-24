/* R4.5 T05B real-browser acceptance harness: production build + real FastAPI, NO mocks.
 *
 * Execution status for this Builder run: NOT_RUN (coordinator instructed to keep
 * browser/GPU execution for coordinator). This file is the exact executable harness.
 *
 * Prerequisites:
 *   1. Production build:  pnpm --prefix apps/web build
 *   2. Real FastAPI service started via tests/ui/integration/r45_t05b_browser_service.py
 *      (fixture CPU mode by default; df13 mode requires explicit coordinator --approve-gpu).
 *
 * Usage (fixture mode, CPU only, no GPU):
 *   node tests/ui/integration/r45_t05b_browser_smoke.mjs \
 *     <playwright_module_path> <info_json_from_service> <evidence_dir> \
 *     http://127.0.0.1:8765 --mode fixture
 *
 * Usage (actual DF13 mode — COORDINATOR ONLY on verified free V100):
 *   node tests/ui/integration/r45_t05b_browser_smoke.mjs \
 *     <playwright_module_path> <df13_info_json> <evidence_dir_df13> \
 *     http://127.0.0.1:8765 --mode df13 \
 *     [--overrides '{"row_budget":60,"max_steps":60}'] [--reload-prompt '[zh-my] 医院\n'] [--timeout-ms 3600000]
 *
 * Playwright module path may be a package directory (resolved via createRequire)
 * or path to playwright index.js. Chromium must already be installed locally
 * (no browser download is triggered). Loopback URLs only.
 */
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {createHash} from "node:crypto";
import {mkdir, writeFile, readFile} from "node:fs/promises";
import {existsSync, statSync, readFileSync, readdirSync} from "node:fs";
import {resolve, join} from "node:path";
import {pathToFileURL} from "node:url";

const argv = process.argv.slice(2);
const flags = {};
const positional = [];
for (let i = 0; i < argv.length; i++) {
  if (argv[i].startsWith("--")) {
    flags[argv[i].slice(2)] = argv[i + 1] ?? "true";
    i++;
  } else {
    positional.push(argv[i]);
  }
}
const [modulePath, infoPath, evidence, url = "http://127.0.0.1:8765"] = positional;
assert(modulePath && infoPath && evidence, "usage: <playwright module> <info.json> <evidence dir> [url] [--mode fixture|df13]");
const mode = flags.mode ?? "fixture";
assert(["fixture", "df13"].includes(mode), "--mode must be fixture or df13");
const u = new URL(url);
assert.equal(u.protocol, "http:");
assert(["127.0.0.1", "localhost"].includes(u.hostname), "loopback URL only");
const info = JSON.parse(readFileSync(resolve(infoPath), "utf-8"));
assert(info.asset_root && info.state_root && info.server_pid, "info json must contain asset_root/state_root/server_pid");

let chromium;
try {
  const req = createRequire(import.meta.url);
  const loaded = req(resolve(modulePath));
  chromium = loaded.chromium ?? loaded.default?.chromium;
} catch {
  const ns = await import(pathToFileURL(resolve(modulePath)).href);
  chromium = ns.chromium ?? ns.default?.chromium;
}
assert(chromium, "playwright module must export chromium");

await mkdir(evidence, {recursive: true});
const browser = await chromium.launch({headless: true});
const context = await browser.newContext({viewport: {width: 1440, height: 1000}});
await context.tracing.start({screenshots: true, snapshots: true});
const page = await context.newPage();
page.setDefaultTimeout(60000);

const errors = [];
const responses = [];
const witness = {mode, url, project_name: null, project_id: null, preflight: {}, negative_probes: {}, runs: {}, steps: []};
page.on("pageerror", e => errors.push(String(e)));
page.on("response", r => {
  try {
    const p = new URL(r.url()).pathname;
    if (p.startsWith("/api/")) responses.push({method: r.request().method(), path: p, status: r.status()});
  } catch { /* ignore non-URL */ }
});
page.on("console", m => { if (m.type() === "error") console.log("BROWSER_CONSOLE_ERROR", m.text().slice(0, 240)); });

const sha256Hex = raw => createHash("sha256").update(raw).digest("hex");
const sleep = ms => page.waitForTimeout(ms);
const button = name => page.getByRole("button", {name, exact: true});
const menu = async name => { await page.getByRole("menuitem", {name, exact: true}).click(); };
const step = async (name, data = {}) => {
  witness.steps.push({name, at: new Date().toISOString(), ...data});
  await page.screenshot({path: join(evidence, name + ".png"), fullPage: true});
};

async function selectOption(ariaLabel, optionText) {
  const cb = page.getByRole("combobox", {name: ariaLabel, exact: true}).first();
  // AntD Select intercepts pointer events on inner input; click the selector container.
  const selector = page.locator(".ant-select").filter({has: cb}).first().locator(".ant-select-selector").first();
  await selector.click();
  const opt = page.locator(".ant-select-item-option").filter({hasText: optionText});
  await opt.first().waitFor({state: "visible", timeout: 20000});
  await opt.first().click();
}

async function selectProjectInHeader(projectName) {
  await selectOption("当前项目", projectName);
  await menu("运行管理");
  await page.getByTestId("run-workbench").waitFor({state: "visible", timeout: 20000});
}

async function apiJson(method, path, body) {
  return page.evaluate(async ({method, path, body}) => {
    const init = {method, headers: {Accept: "application/json"}};
    if (body !== undefined) { init.headers["Content-Type"] = "application/json"; init.body = JSON.stringify(body); }
    const r = await fetch(path, init);
    let j = null;
    try { j = await r.json(); } catch { j = null; }
    return {status: r.status, body: j};
  }, {method, path, body});
}

async function waitUiText(locator, expected, timeoutMs = 120000) {
  const deadline = Date.now() + timeoutMs;
  let last = "";
  while (Date.now() < deadline) {
    try { last = (await locator.innerText({timeout: 2000})).trim(); } catch { /* rerender */ }
    if (typeof expected === "string" ? last.includes(expected) : expected.test(last)) return last;
    await sleep(400);
  }
  throw new Error("Timed out waiting for locator text " + String(expected) + "; last=" + last);
}

async function clickJson(buttonName, suffix, method = "POST", timeout = 120000) {
  const pending = page.waitForResponse(
    r => new URL(r.url()).pathname.endsWith(suffix) && r.request().method() === method, {timeout});
  await button(buttonName).click();
  const r = await pending;
  const body = await r.json();
  return {status: r.status(), body};
}

function runNativeEvidence(runId) {
  const runDir = join(info.state_root, "runs", runId);
  const out = {run_dir: runDir, native_terminal_path: null, native_terminal_sha256: null, native_terminal_body: null, worker_stdout: [], worker_stderr: []};
  if (!existsSync(runDir)) return out;
  const entries = readdirSync(runDir);
  for (const name of entries) {
    if (/^native-terminal-\d+\.json$/.test(name)) {
      const raw = readFileSync(join(runDir, name));
      const parsed = JSON.parse(raw.toString("utf-8"));
      out.native_terminal_path = join(runDir, name);
      out.native_terminal_sha256 = sha256Hex(raw);
      out.native_terminal_body = parsed;
    }
    if (/^worker-\d+\.stdout\.log$/.test(name)) {
      const raw = readFileSync(join(runDir, name));
      out.worker_stdout.push({path: join(runDir, name), bytes: raw.length, sha256: sha256Hex(raw)});
    }
    if (/^worker-\d+\.stderr\.log$/.test(name)) {
      const raw = readFileSync(join(runDir, name));
      out.worker_stderr.push({path: join(runDir, name), bytes: raw.length, sha256: sha256Hex(raw)});
    }
  }
  return out;
}

async function submitNewRunAndGetId(buttonName = "提交候选运行", timeoutMs = 120000) {
  const pid = witness.project_id;
  const submitUrlPath = "/api/v1/projects/" + pid + "/runs";
  let postCount = 0;
  const listener = req => {
    try {
      const p = new URL(req.url()).pathname;
      if (req.method() === "POST" && p === submitUrlPath) postCount++;
    } catch { /* ignore */ }
  };
  page.on("request", listener);
  const pending = page.waitForResponse(
    r => { try { const q = new URL(r.url()); return q.pathname === submitUrlPath && r.request().method() === "POST"; } catch { return false; } },
    {timeout: timeoutMs});
  try {
    await button(buttonName).dblclick();
    const r = await pending;
    const body = await r.json();
    assert.equal(r.status(), 200, JSON.stringify(body));
    // Give a potential second click time to land if one was issued.
    await sleep(800);
    return {body, postCount};
  } finally {
    page.off("request", listener);
  }
}

let failure = null;
try {
  // ------------------------------------------------------------------
  // Cold start (production build, real FastAPI workspace).
  // ------------------------------------------------------------------
  await page.goto(url);
  await page.getByText("服务已连接", {exact: true}).waitFor();
  const ws0 = await apiJson("GET", "/api/v1/workspace");
  assert.equal(ws0.status, 200);
  assert.equal(ws0.body.capabilities.runs, "CANDIDATE");
  assert.notEqual(ws0.body.capabilities.runs, "SUPPORTED");
  witness.workspace_capabilities = ws0.body.capabilities;

  witness.project_name = mode === "df13" ? "T05B-DF13-真实运行" : "T05B-浏览器候选工作台";
  await page.getByLabel("项目名称", {exact: true}).fill(witness.project_name);
  await page.getByLabel("特化领域", {exact: true}).fill("translation");
  const projPending = page.waitForResponse(r => new URL(r.url()).pathname.endsWith("/api/v1/projects") && r.request().method() === "POST");
  await button("创建项目").click();
  const projResp = await projPending;
  assert.equal(projResp.status(), 201);
  witness.project_id = (await projResp.json()).id;

  await menu("运行管理");
  await page.getByTestId("run-workbench").waitFor();
  await page.getByText(/模板目录已加载/).first().waitFor({timeout: 30000});
  assert.equal(await button("提交候选运行").isEnabled(), false, "cold start submit disabled");
  assert.equal(await page.getByRole("checkbox", {name: "确认提交当前候选运行计划", exact: true}).isEnabled(), false);
  assert.equal(await page.getByTestId("run-verified-banner").count(), 0);
  await step("01-cold-start", {runs_capability: "CANDIDATE"});

  const pid = witness.project_id;

  if (mode === "fixture") {
    // ------------------------------------------------------------------
    // Fixture CPU mode: selection -> edit -> preflight -> double-click -> refresh
    // -> two-direction compare -> negative quality -> archive -> reload -> corrupt
    // artifact fail-closed -> cancel -> interrupt/resume recovery.
    // ------------------------------------------------------------------
    // GPU guard sanity: kind=df13 CUDA functions are forbidden in this mode service.
    await clickJson("评估工程候选选型", "/selection/evaluate", "POST", 180000).then(async r => {
      assert.equal(r.status, 200, JSON.stringify(r.body));
      witness.selection_assessment = r.body.assessment_digest;
    });
    const confSel = await clickJson("确认选型并绑定", "/selection/confirm", "POST");
    assert.equal(confSel.status, 200, JSON.stringify(confSel.body));
    const selInput = page.getByLabel("候选选型 ID", {exact: true});
    const selectionId = await selInput.inputValue();
    assert.match(selectionId, /^[0-9a-f]{64}$/);
    assert.equal(selectionId, confSel.body.selection_id);
    witness.selection_id = selectionId;

    // Edit then preflight.
    const rankInput = page.getByLabel("候选 rank", {exact: true});
    await rankInput.fill("5"); await rankInput.press("Tab");
    await rankInput.fill("4"); await rankInput.press("Tab");

    const pf1r = await clickJson("运行计划预检", "/runs/plan-preflight", "POST", 180000);
    assert.equal(pf1r.status, 200, JSON.stringify(pf1r.body));
    const pf1 = pf1r.body;
    assert.equal(pf1.state, "PLANNABLE", JSON.stringify(pf1.blocking_fields));
    assert.equal(pf1.run_kind, "fixture");
    assert.equal(pf1.candidate_only, true);
    assert.equal(pf1.training_authorized, false);
    assert.equal(pf1.environment.source, "LIVE_OBSERVED");
    assert.equal(await button("提交候选运行").isEnabled(), false, "PLANNABLE alone must NOT enable submit without explicit confirmation");
    witness.preflight.initial = {plan_digest: pf1.plan_digest, preflight_digest: pf1.preflight_digest};

    // Stale summary & unconfirmed submit rejected over real HTTP before any run exists.
    const staleSub = await apiJson("POST", `/api/v1/projects/${pid}/runs`, {
      request_key: "browser-stale-summary-probe", expected_plan_digest: "0".repeat(64),
      expected_preflight_digest: pf1.preflight_digest, confirmed: true, background: true});
    assert.equal(staleSub.status, 409, JSON.stringify(staleSub.body));
    const unconfirmedSub = await apiJson("POST", `/api/v1/projects/${pid}/runs`, {
      request_key: "browser-unconfirmed-probe", expected_plan_digest: pf1.plan_digest,
      expected_preflight_digest: pf1.preflight_digest, confirmed: false, background: true});
    assert.equal(unconfirmedSub.status, 400, JSON.stringify(unconfirmedSub.body));
    const listBefore = await apiJson("GET", `/api/v1/projects/${pid}/runs`);
    assert.equal(listBefore.body.length, 0, "rejected pre-submit probes must not create runs");
    witness.negative_probes.stale_plan_digest_http = staleSub.status;
    witness.negative_probes.unconfirmed_http = unconfirmedSub.status;

    // Edit invalidates confirmation; re-preflight + explicit confirm re-enables.
    await rankInput.fill("5"); await rankInput.press("Tab");
    assert.equal(await button("提交候选运行").isEnabled(), false, "editing rank invalidates prior preflight + confirmation");
    await page.getByTestId("run-invalidation-notice").waitFor();
    await rankInput.fill("4"); await rankInput.press("Tab");
    const pf2r = await clickJson("运行计划预检", "/runs/plan-preflight", "POST", 180000);
    assert.equal(pf2r.status, 200);
    const pf = pf2r.body;
    assert.equal(pf.state, "PLANNABLE", JSON.stringify(pf.blocking_fields));
    assert.equal(pf.plan_digest, pf1.plan_digest, "restored parameters yield same plan_digest");
    witness.preflight.confirmed = {plan_digest: pf.plan_digest, preflight_digest: pf.preflight_digest};

    const confirmBox = page.getByRole("checkbox", {name: "确认提交当前候选运行计划", exact: true});
    await confirmBox.check();
    assert.equal(await button("提交候选运行").isEnabled(), true, "fresh PLANNABLE + explicit confirmation enables submit");
    await step("02-preflight-explicit-confirmed", {plan_digest: pf.plan_digest});

    // Double-click submit -> client guard + server idempotency -> exactly 1 run.
    const sub1 = await submitNewRunAndGetId("提交候选运行");
    const firstRunId = sub1.body.run_id;
    assert.match(firstRunId, /^[a-f0-9]{32}$/);
    assert.equal(sub1.body.expected_plan_digest, pf.plan_digest);
    const runsAfterDouble = await apiJson("GET", `/api/v1/projects/${pid}/runs`);
    assert.equal(runsAfterDouble.body.filter(r => r.request_key === sub1.body.request_key).length, 1);
    witness.double_click = {client_post_count: sub1.postCount, server_runs_for_key: runsAfterDouble.body.filter(r => r.request_key === sub1.body.request_key).length};
    assert.equal(sub1.postCount, 1, "double-click must issue exactly one submit POST via client inflight guard");
    assert.equal(runsAfterDouble.body.filter(r => r.id === firstRunId).length, 1);
    await step("03-run-started-double-click");

    // Mid-run page refresh: re-select persisted project, workbench restores runId from sessionStorage + server.
    await page.reload();
    await page.getByText("服务已连接", {exact: true}).waitFor();
    await selectProjectInHeader(witness.project_name);
    const restoredRunInput = page.getByLabel("工作台运行 ID", {exact: true});
    {
      const deadline = Date.now() + 30000;
      let v = "";
      while (Date.now() < deadline) {
        v = await restoredRunInput.inputValue();
        if (v === firstRunId) break;
        await sleep(300);
      }
      assert.equal(v, firstRunId, "run_id restored after page reload via sessionStorage + server persisted run");
    }
    await step("03b-after-browser-refresh-polling");

    // Poll to COMPLETE via real persisted state.
    await waitUiText(page.getByTestId("run-state-tag"), "state=COMPLETE", 180000);
    const cmpRes = await clickJson("加载双向比较", "/comparison", "GET", 120000);
    assert.equal(cmpRes.status, 200, JSON.stringify(cmpRes.body));
    const comp = cmpRes.body;
    assert.equal(comp.run_id, firstRunId);
    assert.equal(comp.project_id, pid);
    assert.equal(comp.training_status, "COMPLETE");
    assert.equal(comp.native_terminal_verified, true);
    assert.equal(comp.artifact_status, "VERIFIED");
    assert.equal(comp.quality_status !== "UNEVALUATED", true, "completed fixture has verified comparison");
    assert.equal(comp.adoption_status, "NOT_DETERMINED");
    assert.equal(comp.directions["zh-my"].state, "EVALUATED");
    assert.equal(comp.directions["my-zh"].state, "EVALUATED");
    assert.equal(comp.two_direction_complete, true);
    assert.equal(comp.sealed_independent_eval_read, false);
    assert.equal(comp.digests.plan_digest, pf.plan_digest);
    assert.equal(comp.digests.parent_model_digest, pf.model.content_digest);
    assert.equal(comp.digests.parent_model_digest, pf.bindings.model_content_digest);

    assert.equal((await page.getByTestId("training-status").innerText()).trim(), "COMPLETE");
    assert.equal((await page.getByTestId("quality-status").innerText()).trim(), comp.quality_status);
    assert.equal((await page.getByTestId("adoption-status").innerText()).trim(), "NOT_DETERMINED");
    assert.equal((await page.getByTestId("digest-parent-model").innerText()).trim(), comp.digests.parent_model_digest);
    assert.equal((await page.getByTestId("digest-plan").innerText()).trim(), pf.plan_digest);
    assert.equal(await page.getByTestId("run-verified-banner").count(), 1);
    if (comp.quality_status === "NEGATIVE") await page.getByTestId("negative-quality-banner").waitFor();

    const nt0 = runNativeEvidence(firstRunId);
    assert.ok(nt0.native_terminal_body, "native-terminal file exists for run_id");
    assert.equal(nt0.native_terminal_body.run_id, firstRunId);
    assert.equal(nt0.native_terminal_body.plan_id, pf.plan_digest);
    assert.ok(nt0.worker_stdout.length > 0, "worker native stdout log exists");
    witness.runs[firstRunId] = {role: "two_direction_fixture", native: nt0, comparison: comp};
    await step("04-two-direction-comparison-and-three-statuses", {run_id: firstRunId, quality_status: comp.quality_status});

    // Archive negative or unevaluated-quality adapter WITHOUT base replacement.
    await page.getByLabel("归档资产根目录", {exact: true}).fill(info.asset_root);
    await page.getByRole("checkbox", {name: "确认归档产物且不替换基座", exact: true}).check();
    assert.equal(await button("注册并归档产物").isEnabled(), true, "negative-quality verified artifact can be archived");
    const ar = await clickJson("注册并归档产物", "/archive", "POST", 120000);
    assert.equal(ar.status, 200, JSON.stringify(ar.body));
    const archive = ar.body;
    assert.equal(archive.run_id, firstRunId);
    assert.equal(archive.artifact_digest, comp.candidate.artifact_digest);
    assert.equal(archive.base_replaced, false);
    assert.equal(archive.adoption_decision, "ARCHIVE_ONLY_NO_BASE_REPLACEMENT");
    assert.ok(existsSync(join(archive.path, "adapter_model.safetensors")), "exported adapter files exist on disk");
    await waitUiText(page.getByTestId("adoption-status"), archive.adoption_status, 30000);
    await step("05-archived-without-base-replacement", {asset_id: archive.asset_id, adoption_status: archive.adoption_status});

    // New-process reload probe via UI.
    await page.getByLabel("重载探针 Prompt", {exact: true}).fill("fit_src");
    const rl = await clickJson("新进程重载探针", "/studio/assets/reload", "POST", 180000);
    assert.equal(rl.status, 200, JSON.stringify(rl.body));
    assert.equal(rl.body.mode, "new_process");
    assert.equal(rl.body.process_isolated, true);
    assert.notEqual(rl.body.child_pid, rl.body.server_pid);
    assert.equal(rl.body.server_pid, info.server_pid, "reload server_pid matches FastAPI process PID from info.json");
    assert.equal(rl.body.receipt.finite, true);
    assert.equal(rl.body.receipt.selected_model_qualified, false);
    assert.equal(rl.body.receipt.artifact_digest, archive.artifact_digest);
    await page.getByTestId("reload-success").waitFor();
    assert.equal((await page.getByTestId("reload-child-pid").innerText()).trim(), String(rl.body.child_pid));
    witness.reload_intact = rl.body;
    await step("06-new-process-reload-success");

    // Corrupt RUN export bytes on disk -> refresh status -> never shows success; archive disabled.
    const runExpFile = join(comp.candidate.export_path, "adapter_model.safetensors");
    const origRunBytes = readFileSync(runExpFile);
    await writeFile(runExpFile, Buffer.concat([origRunBytes, Buffer.from("CORRUPT")]));
    const refreshBtn = button("刷新运行状态");
    const pollBad = page.waitForResponse(r => new URL(r.url()).pathname.endsWith("/runs/" + firstRunId) && r.request().method() === "GET", {timeout: 60000});
    await refreshBtn.click();
    const badStatus = (await (await pollBad).json());
    assert.equal(badStatus.artifact_status, "MISSING_OR_CHANGED");
    await page.getByTestId("artifact-error-banner").waitFor({timeout: 30000});
    assert.equal(await page.getByTestId("run-verified-banner").count(), 0, "corrupt run artifact must hide verified banner");
    assert.equal(await button("注册并归档产物").isEnabled(), false, "corrupt run artifact disables archive button");
    await step("07-corrupt-run-artifact-not-success");

    // Archived immutable copy is still byte-verified; corrupting IT makes new-process reload fail with no success shown.
    const rlCopyRespP = page.waitForResponse(r => new URL(r.url()).pathname.endsWith("/studio/assets/reload"), {timeout: 180000});
    await button("新进程重载探针").click();
    const rlCopyResp = await rlCopyRespP;
    assert.equal(rlCopyResp.status(), 200, "immutable archive copy still reloads after run-dir corruption");
    await page.getByTestId("reload-success").waitFor();

    const archFile = join(archive.path, "adapter_model.safetensors");
    await writeFile(archFile, Buffer.concat([readFileSync(archFile), Buffer.from("CORRUPT-ARCHIVE")]));
    const rlFailRespP = page.waitForResponse(r => new URL(r.url()).pathname.endsWith("/studio/assets/reload"), {timeout: 60000});
    await button("新进程重载探针").click();
    const rlFailResp = await rlFailRespP;
    assert.equal(rlFailResp.status(), 400, "corrupt archived artifact reload must fail HTTP 400");
    await page.getByTestId("run-workbench-error").waitFor();
    assert.equal(await page.getByTestId("reload-success").count(), 0, "failed reload must never leave success block visible");
    witness.corrupt_artifact = {run_artifact_status: badStatus.artifact_status, archived_reload_http: rlFailResp.status()};
    await step("07b-corrupt-archived-artifact-reload-refused");

    // ------------------------------------------------------------------
    // Cancel + retry path on a second run. A browser reload deliberately clears
    // preflight/confirmation, so establish them again before submitting.
    // ------------------------------------------------------------------
    const pfSecond = await clickJson("运行计划预检", "/runs/plan-preflight", "POST", 180000);
    assert.equal(pfSecond.status, 200, JSON.stringify(pfSecond.body));
    assert.equal(pfSecond.body.state, "PLANNABLE");
    await page.getByRole("checkbox", {name: "确认提交当前候选运行计划", exact: true}).check();
    const sub2 = await submitNewRunAndGetId("新请求键提交新运行");
    const run2 = sub2.body.run_id;
    assert.notEqual(run2, firstRunId);
    const cancelRes = await clickJson("取消候选运行", "/cancel", "POST", 60000);
    assert.equal(cancelRes.status, 200, JSON.stringify(cancelRes.body));
    await waitUiText(page.getByTestId("run-state-tag"), "state=CANCELLED", 60000);
    await waitUiText(page.getByTestId("training-status"), "CANCELLED", 30000);
    assert.equal((await page.getByTestId("quality-status").innerText()).trim(), "UNEVALUATED");
    witness.runs[run2] = {role: "cancelled_run", native: runNativeEvidence(run2), state_at_cancel: "CANCELLED"};
    await step("08-cancelled-run");

    // Explicit retry: either QUEUED->COMPLETE (verified checkpoint) or 400 fail-closed (never-started checkpoint).
    const retryPending = page.waitForResponse(r => new URL(r.url()).pathname.endsWith("/retry") && r.request().method() === "POST", {timeout: 60000});
    await button("重试运行").click();
    const retryResp = await retryPending;
    const retryBody = await retryResp.json();
    if (retryResp.status() === 200) {
      assert.equal(retryBody.state, "QUEUED");
      await waitUiText(page.getByTestId("run-state-tag"), "state=COMPLETE", 240000);
      const full2 = await apiJson("GET", `/api/v1/projects/${pid}/runs/${run2}`);
      witness.runs[run2].after_retry = {state: full2.body.state, generation: full2.body.generation,
        stage_committed_events: full2.body.events.filter(e => e.kind === "STAGE_COMMITTED").length};
      witness.cancel_retry = {outcome: "RETRY_QUEUED_TO_COMPLETE", http_status: 200};
      await step("08b-retry-after-cancel-complete");
    } else {
      assert.equal(retryResp.status(), 400, JSON.stringify(retryBody));
      const still = await apiJson("GET", `/api/v1/projects/${pid}/runs/${run2}`);
      assert.equal(still.body.state, "CANCELLED", "refused retry must leave run CANCELLED");
      await page.getByTestId("run-workbench-error").waitFor();
      witness.cancel_retry = {outcome: "RETRY_REFUSED_CHECKPOINT_FAIL_CLOSED", http_status: 400, detail: retryBody.detail};
      await step("08b-retry-refused-no-checkpoint");
    }

    // ------------------------------------------------------------------
    // Resume after real worker process kill (INTERRUPTED -> HTTP resume -> COMPLETE,
    // skipping committed stages, no duplicate STAGE_COMMITTED writes).
    // ------------------------------------------------------------------
    const sub3 = await submitNewRunAndGetId("新请求键提交新运行");
    const run3 = sub3.body.run_id;
    assert.notEqual(run3, run2);
    assert.notEqual(run3, firstRunId);

    const deadlineRef = Date.now() + 120000;
    let row3 = null;
    while (Date.now() < deadlineRef) {
      const g = await apiJson("GET", `/api/v1/projects/${pid}/runs/${run3}`);
      row3 = g.body;
      if (row3.state === "RUNNING" && Array.isArray(row3.completed_stages) && row3.completed_stages.includes("reference_sft")) break;
      if (row3.terminal) throw new Error("run3 reached terminal before reference_sft kill point: " + row3.state);
      await sleep(200);
    }
    assert(row3 && row3.state === "RUNNING" && row3.completed_stages.includes("reference_sft"));
    const wpPath = join(info.state_root, "runs", run3, "worker-process.json");
    assert(existsSync(wpPath), "worker-process.json pid file present");
    const wp = JSON.parse(readFileSync(wpPath, "utf-8"));
    const workerPid = wp.pid;
    assert(Number.isInteger(workerPid) && workerPid > 0);
    assert.notEqual(workerPid, info.server_pid);
    assert.notEqual(workerPid, process.pid);
    try { process.kill(workerPid); } catch (e) {
      if (e && e.code !== "ESRCH") throw e;
    }
    await waitUiText(page.getByTestId("run-state-tag"), "state=INTERRUPTED", 60000);
    await waitUiText(page.getByTestId("training-status"), "INTERRUPTED", 30000);
    assert.equal((await page.getByTestId("quality-status").innerText()).trim(), "UNEVALUATED");
    assert.equal(await button("恢复运行").isEnabled(), true, "INTERRUPTED run enables resume");
    witness.runs[run3] = {role: "interrupted_then_resumed", killed_worker_pid: workerPid, native: runNativeEvidence(run3)};
    await step("09-interrupted-unevaluated-before-resume");

    const resRes = await clickJson("恢复运行", "/resume", "POST", 60000);
    assert.equal(resRes.status, 200, JSON.stringify(resRes.body));
    assert.equal(resRes.body.state, "QUEUED");
    await waitUiText(page.getByTestId("run-state-tag"), "state=COMPLETE", 240000);
    const fin3 = await apiJson("GET", `/api/v1/projects/${pid}/runs/${run3}`);
    assert.equal(fin3.body.state, "COMPLETE");
    assert.equal(fin3.body.events.filter(e => e.kind === "STAGE_COMMITTED").length, 11, "resume must not duplicate stage commits");
    assert.ok(fin3.body.comparison && fin3.body.comparison.native_terminal_verified === true);
    const nt3 = runNativeEvidence(run3);
    assert(nt3.native_terminal_body && nt3.native_terminal_body.run_id === run3);
    witness.runs[run3].after_resume = {state: fin3.body.state, generation: fin3.body.generation,
      stage_committed_events: 11, native: nt3};
    witness.resume_recovery = {outcome: "INTERRUPTED_RESUMED_TO_COMPLETE_NO_DUPLICATE_STAGE_COMMITS", run_id: run3};
    await step("10-resume-complete-recovery");

    assert.deepEqual(errors, [], "no uncaught browser pageerror allowed");
  } else {
    // ------------------------------------------------------------------
    // Actual DF13 mode — executed ONLY by coordinator on a verified free V100.
    // ------------------------------------------------------------------
    assert(info.student_dir && info.pilot_dir, "df13 mode needs student_dir and pilot_dir in info.json");
    await selectOption("候选运行类型", "df13（DF13 匹配臂候选）");
    await page.getByLabel("候选学生模型目录", {exact: true}).fill(info.student_dir);
    await page.getByLabel("候选 pilot 数据目录", {exact: true}).fill(info.pilot_dir);
    if (flags.overrides) {
      const overridesInput = page.getByLabel("候选附加覆盖 JSON", {exact: true});
      const details = page.locator("details").filter({has: overridesInput}).first();
      const isOpen = await details.evaluate(el => Boolean(el.open)).catch(() => false);
      if (!isOpen) await details.locator("summary").first().click();
      await overridesInput.waitFor({state: "visible", timeout: 20000});
      await overridesInput.fill(flags.overrides);
    }
    await page.getByText("候选命名空间固定为 engineering_fixture", {exact: false}).first().waitFor();

    const baseSnapshot = () => readdirSync(info.student_dir).sort().map(n => [n, statSync(join(info.student_dir, n)).size]);
    const baseBefore = baseSnapshot();

    const pfR = await clickJson("运行计划预检", "/runs/plan-preflight", "POST", 600000);
    assert.equal(pfR.status, 200, JSON.stringify(pfR.body));
    const pf = pfR.body;
    witness.preflight.df13 = {state: pf.state, plan_digest: pf.plan_digest, preflight_digest: pf.preflight_digest, reasons: pf.reasons, blocking_fields: pf.blocking_fields};
    await step("01-df13-preflight-result", {state: pf.state});
    if (pf.state !== "PLANNABLE") {
      throw new Error("DF13 preflight returned HOLD on coordinator host: " + JSON.stringify({blocking_fields: pf.blocking_fields, reasons: pf.reasons}));
    }
    assert.equal(pf.run_kind, "df13");
    assert.equal(pf.candidate_only, true);
    assert.equal(pf.environment.source, "LIVE_OBSERVED");

    await page.getByRole("checkbox", {name: "确认提交当前候选运行计划", exact: true}).check();
    assert.equal(await button("提交候选运行").isEnabled(), true);
    const timeoutMs = Number(flags["timeout-ms"] ?? 3600000);
    const sub = await submitNewRunAndGetId("提交候选运行", 120000);
    const runId = sub.body.run_id;
    assert.equal(sub.postCount, 1);
    witness.runs[runId] = {role: "df13_candidate_run"};
    await step("02-df13-run-started", {run_id: runId});

    await waitUiText(page.getByTestId("run-state-tag"), /state=(COMPLETE|FAILED|CANCELLED)/, timeoutMs);
    const cmpR = await clickJson("加载双向比较", "/comparison", "GET", 120000);
    assert.equal(cmpR.status, 200);
    const comp = cmpR.body;
    witness.runs[runId].comparison = comp;
    witness.runs[runId].native = runNativeEvidence(runId);
    assert.equal((await page.getByTestId("training-status").innerText()).trim(), comp.training_status);
    assert.equal((await page.getByTestId("quality-status").innerText()).trim(), comp.quality_status);
    assert.equal((await page.getByTestId("adoption-status").innerText()).trim(), comp.adoption_status);

    if (comp.comparison_source === null) {
      assert.equal(comp.quality_status, "UNEVALUATED", "df13 training+reload stages without ledger must be UNEVALUATED quality");
      assert.equal(comp.directions["zh-my"].state, "UNEVALUATED");
      assert.equal(comp.directions["my-zh"].state, "UNEVALUATED");
      await page.getByTestId("unevaluated-banner").waitFor();
    }

    // Archive verified candidate adapter without replacing base.
    await page.getByLabel("归档资产根目录", {exact: true}).fill(info.asset_root);
    await page.getByRole("checkbox", {name: "确认归档产物且不替换基座", exact: true}).check();
    if (comp.candidate && comp.candidate.verified) {
      const ar = await clickJson("注册并归档产物", "/archive", "POST", 300000);
      assert.equal(ar.status, 200, JSON.stringify(ar.body));
      assert.equal(ar.body.base_replaced, false);
      witness.runs[runId].archive = ar.body;
      await waitUiText(page.getByTestId("adoption-status"), ar.body.adoption_status, 60000);

      await page.getByLabel("重载探针 Prompt", {exact: true}).fill(flags["reload-prompt"] ?? "[zh-my] 医院\n");
      const rl = await clickJson("新进程重载探针", "/studio/assets/reload", "POST", 600000);
      assert.equal(rl.status, 200, JSON.stringify(rl.body));
      assert.notEqual(rl.body.child_pid, rl.body.server_pid);
      assert.equal(rl.body.receipt.finite, true);
      assert.equal(rl.body.receipt.selected_model_qualified, false);
      witness.runs[runId].reload_new_process = rl.body;
    }
    assert.deepEqual(baseSnapshot(), baseBefore, "student base directory listing/sizes unchanged (base never replaced)");
    await step("03-df13-archive-and-reload-evidence", {run_id: runId});
    assert.deepEqual(errors, [], "no uncaught browser pageerror allowed");
  }

  witness.not_proven = [
    "scientific_adoption is NOT_DETERMINED; selected_model_qualified is always false",
    "sealed INDEPENDENT_EVAL was never read or scored",
    mode === "fixture"
      ? "fixture CPU runs only; actual V100 DF13 run is left for coordinator (NOT_RUN here)"
      : "adoption into production/base is never performed",
  ];
  await context.tracing.stop({path: join(evidence, "trace.zip")});
  await writeFile(join(evidence, "receipt.json"), JSON.stringify({status: "PASS", browser: browser.version(), errors, responses, witness}, null, 2), "utf-8");
  const runIds = Object.keys(witness.runs);
  const runIndex = {};
  for (const rid of runIds) runIndex[rid] = runNativeEvidence(rid);
  await writeFile(join(evidence, "run-ids-native-logs.json"), JSON.stringify(runIndex, null, 2), "utf-8");
  console.log("BROWSER_T05B_" + mode.toUpperCase() + "_PASS", browser.version(), "runs=" + runIds.join(","), "evidence=" + evidence);
  await browser.close();
} catch (e) {
  failure = e;
  try { await page.screenshot({path: join(evidence, "failure.png"), fullPage: true}); } catch { /* ignore */ }
  try { await writeFile(join(evidence, "failure-body.txt"), await page.locator("body").innerText(), "utf-8"); } catch { /* ignore */ }
  try { await context.tracing.stop({path: join(evidence, "trace.zip")}); } catch { /* ignore */ }
  await writeFile(join(evidence, "receipt.json"), JSON.stringify({
    status: "FAIL", error: String(e && e.stack || e), browser: browser.version(), errors, responses, witness,
  }, null, 2), "utf-8");
  await browser.close();
  throw failure;
}
