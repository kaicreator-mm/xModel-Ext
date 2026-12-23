/**
 * R4.5 T05A cross-layer contract test: REAL FastAPI TestClient responses -> real TS toolClient/parsers.
 *
 * Fixture source: tests/api/export_r45_studio_fixtures.py -> tests/ui/fixtures/r45-studio-responses.json.
 * Every HTTP status and JSON body in that fixture was produced by the real FastAPI application running
 * on a real ApplicationService (TestClient), NOT hand-written mocks. Only volatile free RAM/disk byte
 * counters and the preflight_digest derived from them are masked (documented in fixture.normalization).
 * Here the mock fetcher is ONLY a transport replaying those recorded backend responses to the REAL
 * toolClient and REAL parsers in apps/web/src/api.ts. No teacher, GPU, live server or run is invoked.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {
  toolClient, StudioHttpError,
  parseStudioTemplateList, parseStudioTemplateResolution, parseStudioPlanPreflight,
} from "../../../apps/web/src/api.ts";
import type {
  ToolClient, StudioResolveInput, StudioPreflightInput,
} from "../../../apps/web/src/api.ts";

type Dict = Record<string, unknown>;

type FixtureCase = {
  name: string;
  client_method: "studioTemplates" | "studioResolveTemplate" | "studioPlanPreflight";
  method: "GET" | "POST";
  url: string;
  input: Dict | null;
  body: Dict | null;
  enforce_body_match: boolean;
  status: number;
  content_type: string;
  response: Dict;
  expect: {
    kind: "ok" | "http_error";
    client_outcome: "resolves" | "studio_http_error" | "parser_error";
    status?: number;
    state?: "PLANNABLE" | "HOLD";
    plannable?: boolean;
    field_error_count?: number;
    field_error_codes?: string[];
    error_fields?: string[];
    error_codes?: string[];
  };
};

type FixtureFile = {
  fixture_version: string;
  origin: string;
  project_id: string;
  other_project_id: string;
  template: {template_id: string; version: string; editable_parameters: string[]};
  normalization: {masked_preflight_paths: string[]; measurement_placeholder: string};
  cases: FixtureCase[];
};

const fixture = JSON.parse(
  readFileSync(new URL("../fixtures/r45-studio-responses.json", import.meta.url), "utf8"),
) as FixtureFile;

const ALLOWED_PREFLIGHT_BODY_KEYS = new Set([
  "template_id", "version", "overrides", "model_ref", "data_refs", "expected_snapshot_digest",
]);
const ALLOWED_RESOLVE_BODY_KEYS = new Set([
  "template_id", "version", "overrides", "model_ref", "data_refs",
]);

function projectFromUrl(url: string): string {
  const m = url.match(/^\/api\/v1\/projects\/([^/]+)\/studio\//);
  assert.ok(m, `unexpected fixture url: ${url}`);
  return decodeURIComponent(m[1]);
}

async function invokeClient(c: FixtureCase, client: ToolClient, projectId: string): Promise<unknown> {
  if (c.client_method === "studioTemplates") return client.studioTemplates(projectId);
  if (c.client_method === "studioResolveTemplate")
    return client.studioResolveTemplate(projectId, c.input as unknown as StudioResolveInput);
  if (c.client_method === "studioPlanPreflight")
    return client.studioPlanPreflight(projectId, c.input as unknown as StudioPreflightInput);
  throw new Error(`unsupported client_method ${c.client_method}`);
}

function makeReplayFetcher(c: FixtureCase) {
  const calls: {url: string; method: string; body: Dict | null}[] = [];
  const fetcher = (async (input: unknown, init?: {method?: string; body?: string; headers?: Record<string, string>}) => {
    const url = String(input);
    const method = (init?.method ?? "GET").toUpperCase();
    const parsedBody = typeof init?.body === "string" ? JSON.parse(init.body) as Dict : null;
    calls.push({url, method, body: parsedBody});
    assert.equal(url, c.url, "toolClient must request the exact URL the TestClient hit");
    assert.equal(method, c.method, "toolClient HTTP method mismatch with TestClient request");
    if (method === "POST") {
      assert.ok(parsedBody, "POST body must be JSON");
      const allowed = c.client_method === "studioPlanPreflight" ? ALLOWED_PREFLIGHT_BODY_KEYS : ALLOWED_RESOLVE_BODY_KEYS;
      for (const key of Object.keys(parsedBody!)) {
        assert.ok(allowed.has(key), `toolClient forwarded unexpected/forged key ${key}`);
      }
      if (c.enforce_body_match) assert.deepEqual(parsedBody, c.body);
    }
    return new Response(JSON.stringify(c.response), {
      status: c.status,
      headers: {"content-type": c.content_type},
    });
  }) as unknown as typeof fetch;
  return {fetcher, calls};
}

function assertNonAuthorityFlags(body: Dict, explicitFalse = true) {
  if (explicitFalse) {
    assert.equal(body.runnable, false, "runnable must be false");
    assert.equal(body.training_authorized, false, "training_authorized must be false");
  } else {
    // Framework 404/422 envelopes omit authority keys; they must never grant them.
    assert.notEqual(body.runnable, true, "runnable must never be granted on errors");
    assert.notEqual(body.training_authorized, true, "training_authorized must never be granted on errors");
  }
  for (const k of ["verified_runnable", "run_authorized", "execution_authorized",
                   "application_runnable", "gpu_allocated", "gpu_validated"]) {
    if (k in body) assert.equal(body[k], false, `${k} must be false`);
  }
}

test("fixture provenance: generated from real FastAPI TestClient, non-empty and current", () => {
  assert.equal(fixture.fixture_version, "r45-studio-real-testclient-v1");
  assert.match(fixture.origin, /TestClient/);
  assert.match(fixture.origin, /NOT/);
  assert.ok(fixture.cases.length >= 12, "expected broad real-route coverage");
  assert.ok(fixture.cases.some(c => c.client_method === "studioTemplates" && c.status === 200));
  assert.ok(fixture.cases.some(c => c.client_method === "studioResolveTemplate" && c.status === 200));
  assert.ok(fixture.cases.some(c => c.client_method === "studioResolveTemplate" && c.status === 400));
  assert.ok(fixture.cases.some(c => c.client_method === "studioPlanPreflight" && c.status === 200));
  assert.ok(fixture.cases.some(c => c.client_method === "studioPlanPreflight" && c.status === 422));
});

for (const c of fixture.cases) {
  test(`REAL TestClient fixture -> real toolClient: ${c.name} (HTTP ${c.status}, ${c.expect.client_outcome})`, async () => {
    const projectId = projectFromUrl(c.url);
    const {fetcher, calls} = makeReplayFetcher(c);
    const client = toolClient(fetcher);

    if (c.expect.client_outcome === "resolves") {
      const result = await invokeClient(c, client, projectId) as Dict;
      assert.equal(calls.length, 1, "toolClient must make exactly one HTTP call");
      assertNonAuthorityFlags(c.response);

      if (c.client_method === "studioTemplates") {
        const direct = parseStudioTemplateList(c.response, projectId);
        assert.deepEqual(result, direct);
        assert.equal(result.scope, "STUDIO_TEMPLATES");
        assert.ok(Array.isArray(result.templates) && result.templates.length > 0);
        const known = result.templates.find(t => t.template_id === fixture.template.template_id);
        assert.ok(known, "real catalog must expose teacher-assisted-lora preset");
        assert.equal(known.version, fixture.template.version);
        assert.deepEqual([...known.editable_parameters!].sort(), [...fixture.template.editable_parameters].sort());
        assert.ok(result.templates.every(t => t.runnable === false && t.training_authorized === false));
      } else if (c.client_method === "studioResolveTemplate") {
        const inp = c.input as unknown as StudioResolveInput;
        const direct = parseStudioTemplateResolution(c.response, {
          template_id: inp.template_id,
          ...(inp.version ? {version: inp.version} : {}),
          overrides: inp.overrides,
        }, projectId);
        assert.deepEqual(result, direct);
        assert.equal(result.scope, "STUDIO_TEMPLATE_RESOLUTION");
        assert.equal(result.config_valid, true);
        assert.equal(result.template_id, fixture.template.template_id);
        assert.equal(result.version, fixture.template.version);
        assert.deepEqual([...result.editable_parameters].sort(), [...fixture.template.editable_parameters].sort());
        for (const [k, v] of Object.entries(inp.overrides)) {
          assert.deepEqual((result.parameters as Dict)[k], v, `override ${k} must be consumed, never dropped`);
          assert.equal(result.sources[k], "override");
        }
        assert.ok(typeof result.snapshot_digest === "string" && result.snapshot_digest.length === 64);
        assert.ok(typeof result.recipe_digest === "string" && result.recipe_digest.length === 64);
      } else {
        const inp = c.input as unknown as StudioPreflightInput;
        const direct = parseStudioPlanPreflight(c.response, {
          template_id: inp.template_id,
          ...(inp.version ? {version: inp.version} : {}),
          expected_snapshot_digest: inp.expected_snapshot_digest,
        }, projectId);
        assert.deepEqual(result, direct);
        assert.equal(result.scope, "STUDIO_PLAN_PREFLIGHT");
        assert.equal(result.state, c.expect.state);
        assert.equal(result.plannable, c.expect.plannable);
        assert.equal(result.field_errors.length, c.expect.field_error_count);
        if (result.state === "HOLD") assert.ok(result.field_errors.length > 0, "HOLD must explain blocking fields");
        assert.equal(result.field_errors.length === 0, result.state === "PLANNABLE");
      }
      return;
    }

    if (c.expect.client_outcome === "studio_http_error") {
      await assert.rejects(invokeClient(c, client, projectId), (err: unknown) => {
        assert.ok(err instanceof StudioHttpError, `${c.name}: expected StudioHttpError, got ${String(err)}`);
        assert.equal(err.name, "StudioHttpError");
        assert.equal(err.status, c.status);
        assert.equal(err.status, c.expect.status);
        assert.ok(err.message.includes(`HTTP ${c.status}`));
        if (c.expect.error_fields) {
          const gotFields = [...new Set(err.fieldErrors.map(e => e.field))].sort();
          assert.deepEqual(gotFields, [...c.expect.error_fields].sort(),
            `${c.name}: fieldErrors must carry exact structured field names`);
        }
        if (c.expect.error_codes) {
          const gotCodes = [...new Set(err.fieldErrors.map(e => e.code).filter(Boolean))].sort();
          assert.deepEqual(gotCodes, [...c.expect.error_codes].sort(),
            `${c.name}: fieldErrors must preserve backend FieldError codes`);
          for (const e of err.fieldErrors) {
            assert.equal(typeof e.reason, "string");
            assert.ok(e.reason.length > 0);
            assert.ok("range" in e, `range must be preserved for ${e.field}`);
          }
        }
        return true;
      });
      assert.equal(calls.length, 1);
      assertNonAuthorityFlags(c.response, false);
      return;
    }

    assert.equal(c.expect.client_outcome, "parser_error");
    await assert.rejects(invokeClient(c, client, projectId), (err: unknown) => {
      assert.ok(err instanceof Error, "expected parser Error");
      assert.ok(!(err instanceof StudioHttpError), "HTTP 200 rejected by strict parser is not an HTTP error");
      assert.match(err.message, /摘要|过期|digest/i);
      return true;
    });
    assert.equal(calls.length, 1);
    // The 200 HOLD receipt itself is well-formed T02B scope and fail-closed (carries the mismatch code),
    // and non-runnable; toolClient's strict expected_snapshot_digest guard is what rejects it.
    const receipt = parseStudioPlanPreflight(c.response, undefined, projectId);
    assert.equal(receipt.state, "HOLD");
    assert.equal(receipt.plannable, false);
    assert.equal(receipt.runnable, false);
    assert.equal(receipt.training_authorized, false);
    assert.ok(receipt.field_errors.some(e => e.code === "EXPECTED_SNAPSHOT_DIGEST_MISMATCH"));
    assertNonAuthorityFlags(c.response);
  });
}

test("real parser detail: FieldError 400 range/allowed survive StudioHttpError.fieldErrors", async () => {
  const c = fixture.cases.find(x => x.name === "resolve_unknown_and_out_of_range_400")!;
  const {fetcher} = makeReplayFetcher(c);
  const client = toolClient(fetcher);
  await assert.rejects(
    client.studioResolveTemplate(projectFromUrl(c.url), c.input as unknown as StudioResolveInput),
    (err: unknown) => {
      assert.ok(err instanceof StudioHttpError);
      const rankErr = err.fieldErrors.find(e => e.field === "rank")!;
      assert.equal(rankErr.code, "PARAMETER_OUT_OF_RANGE");
      assert.equal(rankErr.range?.minimum, 1);
      assert.equal(rankErr.range?.maximum, 64);
      const unknownErr = err.fieldErrors.find(e => e.field === "not_a_param")!;
      assert.equal(unknownErr.code, "UNKNOWN_PARAMETER");
      assert.ok(unknownErr.allowed?.includes("rank") && unknownErr.allowed.includes("learning_rate"));
      return true;
    },
  );
});

test("toolClient never forwards forged runnable/admission keys placed on input", async () => {
  const c = fixture.cases.find(x => x.name === "resolve_overrides_ok")!;
  const {fetcher, calls} = makeReplayFetcher(c);
  const client = toolClient(fetcher);
  const forgedInput = {
    ...(c.input as unknown as StudioResolveInput),
    runnable: true,
    training_authorized: true,
    supported: true,
    admission: "APPROVED",
  } as StudioResolveInput;
  const res = await client.studioResolveTemplate(projectFromUrl(c.url), forgedInput);
  assert.equal(res.runnable, false);
  assert.equal(res.training_authorized, false);
  assert.equal(calls.length, 1);
  for (const bad of ["runnable", "training_authorized", "supported", "admission"]) {
    assert.ok(!(bad in calls[0].body!), `forged key ${bad} must not be serialized by toolClient`);
  }
});
