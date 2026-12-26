/**
 * LIVE real-HTTP FIT credential closed-loop tests for browser TS clients/controllers.
 *
 * Zero response mocks: spawns real FastAPI (`fit_credential_server.py` fixture) on
 * 127.0.0.1 loopback with REAL DatasetRegistry, REAL HMAC TrainingAdmissionVerifier,
 * REAL FIT parquet projections and isolated CPU subprocess workers (`engineering.pass`
 * allowlisted CPU handler override at explicit dispatch). Never touches GPU/probes.
 *
 * Verifies createRunPreflightClient + createRunPreflightController + createDagExecutionClient:
 * preview (wrong/missing/cross-view credential -> BLOCKED, valid -> READY) -> save -> confirm
 * -> HOLD submit (202 HOLD, zero auto-materialized run) -> explicit dispatch -> COMPLETE,
 * plus replay-with-wrong-credential 409 on both HOLD and dispatch, cross-project 404,
 * request-scoped credential placement (only top-level `credential` in POST body), zero
 * signature in HTTP responses / URLs / browser storage writes, and zero signature or
 * server HMAC key bytes persisted on disk after server shutdown.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {spawn, type ChildProcessWithoutNullStreams} from "node:child_process";
import {existsSync, readFileSync} from "node:fs";
import {mkdir, mkdtemp, readdir, readFile, rm, writeFile} from "node:fs/promises";
import path from "node:path";
import {fileURLToPath} from "node:url";

import {
  RunPreflightHttpError, createRunPreflightClient, createRunPreflightController,
  dispatchGate, parseDispatchOptionsJson, runPreflightInitialState, runPreflightReducer,
  runSubmitGate,
} from "../../../apps/web/src/RunPreflight.tsx";
import type {Dict, RunPreflightState} from "../../../apps/web/src/RunPreflight.tsx";
import {StudioHttpError, createDagExecutionClient} from "../../../apps/web/src/api.ts";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const srcDir = path.join(rootDir, "src");
const venvPy = path.join(rootDir, ".venv", "Scripts", "python.exe");
const pyExe = process.env["PYTHON"] ?? (existsSync(venvPy) ? venvPy : "python");
const WIN_TMP = "D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3";

type Fixture = {
  pidA: string; pidB: string; baseA: string; baseB: string;
  bindingsA: Dict; ovA: Dict;
  credMapA: Dict; credDirMapA: Dict; wrongMapA: Dict; sameCidWrongMapA: Dict; swappedMapA: Dict;
  singleZhCred: Dict; dispatchOptions: Dict; hb: Dict; facts: Dict;
  signatures: string[]; viewDigests: {zh: string; my: string}; hmacKeyHex: string;
};

async function startFixtureServer(workDir: string): Promise<{
  origin: string; child: ChildProcessWithoutNullStreams;
}> {
  await mkdir(workDir, {recursive: true});
  const script = path.join(rootDir, "tests", "ui", "integration", "fixtures", "fit_credential_server.py");
  const child = spawn(pyExe, ["-I", "-u", script, workDir, srcDir], {
    cwd: rootDir, stdio: ["ignore", "pipe", "pipe"],
  });
  const info = await new Promise<{port: number}>((resolve, reject) => {
    let out = "", err = "";
    const timer = setTimeout(() => reject(new Error("fit server start timeout: " + err.slice(-1500))), 90000);
    child.stdout.on("data", chunk => {
      out += String(chunk);
      const nl = out.indexOf("\n");
      if (nl >= 0) {
        clearTimeout(timer);
        try {
          resolve(JSON.parse(out.slice(0, nl)) as {port: number});
        } catch (e) {
          reject(e);
        }
      }
    });
    child.stderr.on("data", chunk => { err += String(chunk); });
    child.on("exit", code => {
      clearTimeout(timer);
      reject(new Error(`fit server exited early (${code}): ${err.slice(-1500)}`));
    });
  });
  return {origin: `http://127.0.0.1:${info.port}`, child};
}

async function stopFixtureServer(child: ChildProcessWithoutNullStreams, workDir: string): Promise<void> {
  try { await writeFile(path.join(workDir, "stop.flag"), "1", "utf-8"); } catch { /* ignore */ }
  await new Promise<void>(resolve => {
    const timer = setTimeout(() => {
      try { child.kill("SIGKILL"); } catch { /* ignore */ }
      resolve();
    }, 20000);
    child.once("exit", () => { clearTimeout(timer); resolve(); });
    if (child.exitCode !== null || child.signalCode !== null) {
      clearTimeout(timer);
      resolve();
    }
  });
}

async function listFilesRecursive(dir: string): Promise<string[]> {
  const out: string[] = [];
  async function walk(d: string) {
    let entries;
    try {
      entries = await readdir(d, {withFileTypes: true});
    } catch {
      return;
    }
    for (const e of entries) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) await walk(p);
      else if (e.isFile()) out.push(p);
    }
  }
  await walk(dir);
  return out;
}

test("FIT credential LIVE: wrong/missing blocked, valid READY -> save -> confirm -> HOLD -> dispatch COMPLETE, replay fail-closed, zero secret persistence", {timeout: 240000}, async () => {
  const tmpParent = process.platform === "win32" && existsSync(path.dirname(WIN_TMP)) ? WIN_TMP : rootDir;
  const workDir = await mkdtemp(path.join(tmpParent, "fit-credential-tslive-"));
  let child: ChildProcessWithoutNullStreams | null = null;

  const origLocalStorage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const origSessionStorage = Object.getOwnPropertyDescriptor(globalThis, "sessionStorage");
  const storageWrites: string[] = [];
  const fakeStorage = {
    setItem: (_k: string, v: string) => { storageWrites.push(String(v)); },
    getItem: (_k: string) => null,
    removeItem: (_k: string) => {},
    clear: () => {},
    key: (_i: number) => null,
    length: 0,
  };

  try {
    const started = await startFixtureServer(workDir);
    child = started.child;
    const origin = started.origin;
    const fx = JSON.parse(readFileSync(path.join(workDir, "fixture.json"), "utf-8")) as Fixture;

    Object.defineProperty(globalThis, "localStorage", {value: fakeStorage, configurable: true});
    Object.defineProperty(globalThis, "sessionStorage", {value: fakeStorage, configurable: true});

    const sigs = fx.signatures;
    assert.ok(sigs.length >= 6 && sigs.every(s => s.length === 64));
    const reqRecords: Array<{method: string; url: string; body: Dict | null}> = [];
    const respTexts: string[] = [];

    const lf = (async (input: Parameters<typeof fetch>[0], init?: RequestInit) => {
      const rawUrl = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      const url = rawUrl.startsWith("/") ? origin + rawUrl : rawUrl;
      const method = String(init?.method ?? "GET").toUpperCase();
      let body: Dict | null = null;
      if (typeof init?.body === "string") {
        try { body = JSON.parse(init.body) as Dict; } catch { body = null; }
      }
      reqRecords.push({method, url, body});
      const res = await fetch(url, init);
      const txt = await res.clone().text();
      respTexts.push(txt);
      return res;
    }) as typeof fetch;

    const pfClient = createRunPreflightClient(lf);
    const dag = createDagExecutionClient(lf);

    let state: RunPreflightState = runPreflightInitialState(fx.pidA, {
      taskType: "fine_tuning", bindings: fx.bindingsA, overrides: fx.ovA,
    });
    let rkSeq = 0;
    const controller = createRunPreflightController({
      project: fx.pidA, client: pfClient,
      getState: () => state,
      dispatch: a => { state = runPreflightReducer(state, a); },
      requestKeyFactory: () => `fit-ts-rk-${++rkSeq}`,
    });
    const waitIdle = async () => {
      const end = Date.now() + 30000;
      while (state.busy !== null) {
        if (Date.now() > end) throw new Error("controller busy did not settle: " + String(state.busy));
        await new Promise(r => setTimeout(r, 20));
      }
    };
    const expectHttpStatus = async (fn: () => Promise<unknown>, status: number, label: string) => {
      let got: number | null = null;
      let msg = "";
      try {
        await fn();
      } catch (e) {
        if (e instanceof RunPreflightHttpError || e instanceof StudioHttpError) got = e.status;
        else throw e;
        msg = e instanceof Error ? e.message : String(e);
      }
      assert.equal(got, status, `${label}: expected HTTP ${status}, got ${got} (${msg.slice(0, 300)})`);
      for (const s of sigs) assert.ok(!msg.includes(s), `${label}: error message leaked signature`);
    };

    const planBindings = (state.bindings as Dict);

    // 1. Missing credential preview -> 200 BLOCKED with FIT_CREDENTIAL_MISSING per FIT view.
    assert.equal(await controller.preview(), true, state.error ?? undefined);
    assert.equal(state.preflight?.state, "BLOCKED");
    assert.ok(state.preflight?.blockers.includes("FIT_ADMISSION_REJECTED"));
    assert.equal(state.fitCredential, null);
    assert.equal(runSubmitGate(state).ok, false);

    // 2. Wrong HMAC key, cross-view swapped map and single-view-only credential NEVER reach READY.
    for (const [label, cred, zhExpected] of [
      ["wrong-key", fx.wrongMapA, false],
      ["swapped-cross-view", fx.swappedMapA, false],
      ["single-zh-only", fx.singleZhCred, true],
    ] as Array<[string, Dict, boolean]>) {
      assert.equal(controller.setCredentialJson!(JSON.stringify(cred)), true, label);
      assert.equal(await controller.preview(), true, `${label} preview HTTP failed: ${state.error}`);
      assert.equal(state.preflight?.state, "BLOCKED", `${label} must never be READY`);
      const fa = (state.preflight?.["fit_admission"] ?? {}) as Dict;
      const fitEntries = Object.values(fa).filter(v => v && typeof v === "object" && (v as Dict)["role"] === "FIT") as Dict[];
      assert.equal(fitEntries.length, 2);
      for (const fe of fitEntries) {
        const exp = fe["direction"] === "zh-my" ? zhExpected : false;
        assert.equal(fe["admitted"], exp, `${label}: ${JSON.stringify(fe)}`);
      }
      // Changing credential never embeds it into bindings/overrides/plan signature.
      assert.equal(JSON.stringify(planBindings).includes(sigs[0]), false);
    }

    // 3. Valid per-view credential map -> READY via real HMAC + parquet admission.
    assert.equal(controller.setCredentialJson!(JSON.stringify(fx.credMapA)), true);
    assert.notEqual(state.fitCredential, null);
    assert.equal(await controller.preview(), true, state.error ?? undefined);
    assert.equal(state.preflight?.state, "READY", JSON.stringify(state.preflight?.issues));
    const planId = state.plan!.plan_id;
    const pdg = state.plan!.plan_digest, pfdg = state.preflight!.preflight_digest;

    // Unpinned confirm still refused 404 by server even with valid credential.
    controller.setConfirmed(true);
    await waitIdle();
    assert.equal(state.confirmed, false);
    assert.match(state.error ?? "", /HTTP 404/);

    // 4. Save + confirm with memory credential.
    assert.equal(await controller.save(), true, state.error ?? undefined);
    controller.setConfirmed(true);
    await waitIdle();
    assert.equal(state.confirmed, true, state.error ?? undefined);
    const cid = state.confirmation?.confirmation_id!;
    assert.ok(cid);

    // Client-level negative confirm on wrong credential (fresh request_key) -> 409.
    await expectHttpStatus(() => pfClient.confirmPlan!(fx.pidA, planId, {
      plan_digest: pdg, preflight_digest: pfdg, confirmed: true,
      request_key: `fit-ts-cf-neg-${Date.now()}`, credential: fx.sameCidWrongMapA,
    }), 409, "confirm with same-cid wrong-key credential");

    // 5. HOLD submit via controller -> 202 HOLD, credential retained in memory for dispatch.
    assert.equal(runSubmitGate(state).ok, true);
    assert.equal(await controller.submit(), true, state.error ?? undefined);
    const holdRunId = state.lastRunId!;
    assert.ok(holdRunId);
    assert.notEqual(state.fitCredential, null, "credential remains in memory after HOLD for dispatch");
    assert.equal(dispatchGate(state).ok, true);
    assert.equal((await dag.dagPlanRuns(fx.pidA, planId)).items.length, 0, "HOLD must not materialize 06A run");

    // HOLD replay with valid cred -> 202 replayed; missing/wrong cred -> 409 (no bypass via request_digest).
    const holdKey = `fit-ts-hold-idem`;
    const h1 = await pfClient.submitRun(fx.pidA, planId, {
      plan_digest: pdg, preflight_digest: pfdg, confirmed: true, request_key: holdKey,
      confirmation_id: cid, credential: fx.credMapA,
    });
    assert.equal(h1.raw["state"], "HOLD");
    const hRepOk = await pfClient.submitRun(fx.pidA, planId, {
      plan_digest: pdg, preflight_digest: pfdg, confirmed: true, request_key: holdKey,
      confirmation_id: cid, credential: fx.credDirMapA, // direction-keyed map with same credential_ids -> same preflight_digest
    });
    assert.equal(hRepOk.raw["replayed"], true);
    await expectHttpStatus(() => pfClient.submitRun(fx.pidA, planId, {
      plan_digest: pdg, preflight_digest: pfdg, confirmed: true, request_key: holdKey, confirmation_id: cid,
    }), 409, "HOLD replay without credential");
    await expectHttpStatus(() => pfClient.submitRun(fx.pidA, planId, {
      plan_digest: pdg, preflight_digest: pfdg, confirmed: true, request_key: holdKey,
      confirmation_id: cid, credential: fx.sameCidWrongMapA,
    }), 409, "HOLD replay with same-cid wrong-key credential");

    // 6. Explicit dispatch negatives (never materialize run): missing / wrong / api.ts client.
    await expectHttpStatus(() => pfClient.dispatchRun!(fx.pidA, planId, holdRunId, {
      confirmed: true, background: false, handler_bindings: fx.hb as Record<string, string>, facts: fx.facts,
    }), 409, "dispatch without credential");
    await expectHttpStatus(() => pfClient.dispatchRun!(fx.pidA, planId, holdRunId, {
      confirmed: true, background: false, handler_bindings: fx.hb as Record<string, string>,
      facts: fx.facts, credential: fx.wrongMapA,
    }), 409, "dispatch with wrong-key credential");
    await expectHttpStatus(() => dag.dagDispatchHold(fx.pidA, planId, holdRunId, {
      confirmed: true, background: false, handler_bindings: fx.hb as Record<string, string>, facts: fx.facts,
    }), 409, "api.ts dagDispatchHold without credential");
    assert.equal((await dag.dagPlanRuns(fx.pidA, planId)).items.length, 0, "refused dispatch creates zero DAG runs");

    // 7. Explicit dispatch WITH memory credential via controller -> CPU-only COMPLETE.
    const parsedOpts = parseDispatchOptionsJson(JSON.stringify(fx.dispatchOptions));
    assert.ok(parsedOpts.ok);
    const {ok: _ok, ...dispatchOpts} = parsedOpts;
    assert.equal(await controller.dispatch!({...dispatchOpts}), true, state.error ?? undefined);
    assert.equal(state.lastDispatch?.runId, holdRunId);
    assert.equal(state.lastDispatch?.replayed, false);

    const deadline = Date.now() + 90000;
    let view = await dag.dagRun(fx.pidA, holdRunId);
    while (Date.now() < deadline && !["COMPLETE", "FAILED", "CANCELLED"].includes(view.state)) {
      await new Promise(r => setTimeout(r, 120));
      view = await dag.dagRun(fx.pidA, holdRunId);
    }
    assert.equal(view.state, "COMPLETE", `expected COMPLETE, got ${view.state} detail=${view.detail}`);
    assert.equal(view.training_authorized, false);
    assert.equal(view.gpu_allocated, false);
    assert.equal(view.native_training, false);
    const tmap: Record<string, string> = {};
    for (const t of view.tasks) tmap[t.task_id] = t.status;
    assert.equal(tmap["C0"], "SUCCEEDED");
    assert.equal(tmap["C25"], "SUCCEEDED");
    assert.equal(tmap["C50"], "SUCCEEDED");
    assert.equal(tmap["D1"], "SKIPPED");
    assert.equal(tmap["D2"], "SKIPPED");
    assert.equal(tmap["E1"], "SUCCEEDED");

    // Dispatch replay after COMPLETE: valid credential -> replayed=true; missing/wrong cred -> 409.
    assert.equal(await controller.dispatch!({...dispatchOpts}), true, state.error ?? undefined);
    assert.equal(state.lastDispatch?.replayed, true);
    await expectHttpStatus(() => dag.dagDispatchHold(fx.pidA, planId, holdRunId, {
      confirmed: true, background: false, handler_bindings: fx.hb as Record<string, string>, facts: fx.facts,
    }), 409, "post-COMPLETE dispatch replay without credential");
    await expectHttpStatus(() => dag.dagDispatchHold(fx.pidA, planId, holdRunId, {
      confirmed: true, background: false, handler_bindings: fx.hb as Record<string, string>,
      facts: fx.facts, credential: fx.sameCidWrongMapA,
    }), 409, "post-COMPLETE dispatch replay with same-cid wrong-key credential");

    // 8. Cross-project plan/run/credential isolation over HTTP (404 on B reading A plan/run).
    await expectHttpStatus(() => dag.dagPlan(fx.pidB, planId), 404, "project B reading A plan");
    await expectHttpStatus(() => dag.dagRun(fx.pidB, holdRunId), 404, "project B reading A run");

    // 9. Network/storage assertions while client ran.
    assert.ok(reqRecords.length > 15, "many real HTTP requests recorded");
    for (const rec of reqRecords) {
      for (const s of sigs) assert.ok(!rec.url.includes(s), "signature must never be in URL/query");
      if (rec.body) {
        const clone: Dict = {...rec.body};
        delete clone["credential"];
        const rest = JSON.stringify(clone);
        for (const s of sigs) assert.ok(!rest.includes(s), `signature appeared outside top-level credential in ${rec.url}`);
      }
    }
    for (const [i, txt] of respTexts.entries()) {
      for (const s of sigs) assert.ok(!txt.includes(s), `HTTP response #${i} leaked credential signature`);
    }
    assert.ok(storageWrites.every(w => sigs.every(s => !w.includes(s))), "no browser storage value may contain credential signature");

    // 10. Stop server cleanly (releases all SQLite handles), then full byte sweep on disk.
    await stopFixtureServer(child, workDir);
    child = null;
    const probeFlag = path.join(workDir, "probe-called.flag");
    assert.equal(existsSync(probeFlag), false, "environment/GPU probe must never have been called");

    const keyBytes = Buffer.from(fx.hmacKeyHex, "hex");
    const files = await listFilesRecursive(path.join(workDir, "app"));
    assert.ok(files.length > 20, `expected persisted files on disk, got ${files.length}`);
    for (const f of files) {
      const buf = await readFile(f);
      assert.equal(buf.includes(keyBytes), false, `HMAC server key bytes persisted in ${path.basename(f)}`);
      const txt = buf.toString("utf-8");
      for (const s of sigs) assert.ok(!txt.includes(s), `credential signature persisted in ${path.basename(f)}`);
    }
  } finally {
    if (origLocalStorage) Object.defineProperty(globalThis, "localStorage", origLocalStorage);
    else delete (globalThis as Record<string, unknown>)["localStorage"];
    if (origSessionStorage) Object.defineProperty(globalThis, "sessionStorage", origSessionStorage);
    else delete (globalThis as Record<string, unknown>)["sessionStorage"];
    if (child) await stopFixtureServer(child, workDir);
    await rm(workDir, {recursive: true, force: true});
  }
});
