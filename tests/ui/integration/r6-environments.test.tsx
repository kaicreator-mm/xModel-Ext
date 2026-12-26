/**
 * R6 07A environments UI tests (EnvironmentRef -> CapabilitySnapshot read models & intents).
 *
 * IMPORTANT: Every backend payload here is an explicitly labeled MOCKED RESPONSE.
 * Fake fetchers and fake EnvironmentClient objects only -- no live FastAPI service,
 * real SSH, nvidia-smi, GPU, model or browser session is contacted or claimed.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {
  CAPABILITY_DOMAINS, containsRawSecret, evaluateSnapshot, filterEnvironmentItems, formatBytes, formatTimestamp,
  parseCapabilitySnapshot, parseEnvironmentList, parseEnvironmentRecord, parseEnvironmentRef,
} from "../../../apps/web/src/environments/types.ts";
import type {CapabilitySnapshot, EnvironmentClient, EnvironmentRecord, EnvironmentRef} from "../../../apps/web/src/environments/types.ts";
import {createEnvironmentClient, EnvironmentHttpError} from "../../../apps/web/src/environments/client.ts";
import {
  createEnvironmentsController, environmentsInitialState, environmentsReducer, initialEnvironmentDraft,
  validateEnvironmentDraft, visibleSnapshot,
} from "../../../apps/web/src/environments/controller.ts";
import type {EnvironmentsState} from "../../../apps/web/src/environments/controller.ts";
import {CapabilitySnapshotView, EnvironmentPanel, EnvironmentsView} from "../../../apps/web/src/environments/EnvironmentPanel.tsx";

const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const MOCK_BANNER = "MOCKED RESPONSE — 非真实 SSH/GPU/服务证据";
void MOCK_BANNER;
const DIGEST_1 = "a".repeat(64);
const DIGEST_2 = "b".repeat(64);

type Dict = Record<string, unknown>;

function jsonResponse(body: unknown, status = 200, contentType = "application/json"): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: {get: (name: string) => (name.toLowerCase() === "content-type" ? contentType : null)},
    json: async () => body,
  } as unknown as Response;
}

function mockRef(overrides: Partial<EnvironmentRef> = {}): EnvironmentRef {
  return {project_id: "p1", kind: "environment", id: "local", revision: 1, digest: DIGEST_1, ...overrides};
}

function mockRecord(overrides: Record<string, unknown> = {}): EnvironmentRecord {
  const ref = (overrides.ref as EnvironmentRef) ?? mockRef({
    id: typeof overrides.id === "string" ? overrides.id : "local",
    revision: typeof overrides.revision === "number" ? overrides.revision : 1,
    digest: typeof overrides.digest === "string" ? overrides.digest : DIGEST_1,
    project_id: typeof overrides.project_id === "string" ? overrides.project_id : "p1",
  });
  return {
    project_id: ref.project_id, kind: "environment", id: ref.id, revision: ref.revision, digest: ref.digest,
    ref, name: "本机测试环境", transport: "local", created_at: 999,
    connection: {project_id: ref.project_id, id: ref.id, name: "本机测试环境", transport: "local", ssh: null, storage_paths: [], cache_paths: []},
    ...overrides,
  } as unknown as EnvironmentRecord;
}

function mockSshRecord(overrides: Record<string, unknown> = {}): EnvironmentRecord {
  const pid = typeof overrides.project_id === "string" ? overrides.project_id : "p1";
  return mockRecord({
    id: "lan200", name: "LAN200 V100", transport: "ssh", digest: DIGEST_2, project_id: pid,
    ref: mockRef({id: "lan200", digest: DIGEST_2, project_id: pid}),
    connection: {
      project_id: pid, id: "lan200", name: "LAN200 V100", transport: "ssh",
      ssh: {host_alias: "lan200", user: "cc", hostname: null, port: null, remote_python: "python3"},
    },
    ...overrides,
  });
}

function mockSnapshot(overrides: Dict = {}): CapabilitySnapshot {
  const base: Dict = {
    scope: "ENVIRONMENT_CAPABILITY_SNAPSHOT",
    ref: mockRef(),
    project_id: "p1",
    environment_id: "local",
    transport: "local",
    state: "READY",
    status: "OBSERVED",
    capability_level: "GPU_CUDA",
    cuda_available: true,
    sampled_at: 1000,
    ttl_seconds: 60,
    stale: false,
    age_seconds: 0,
    cpu: {state: "OBSERVED", ok: true, logical_cores: 32, physical_cores: 16, model: "Intel Xeon Gold", machine: "x86_64", ram_total_bytes: 137438953472, ram_available_bytes: 103079215104, cache_size: "40960 KB"},
    gpu: {
      state: "OBSERVED", ok: true, nvidia_smi_available: true, cuda_available: true, device_count: 1,
      torch_version: "2.10.0", torch_cuda_version: "12.6",
      devices: [{index: 0, uuid: "GPU-11112222-3333", name: "Tesla V100S-PCIE-16GB", capability: [7, 0], driver_version: "550.54.15", total_memory_bytes: 17179869184, free_memory_bytes: 15000000000}],
    },
    storage: {state: "OBSERVED", ok: true, items: [{role: "workspace", path: "/srv/xmodel", exists: true, free_bytes: 8589934592, total_bytes: 1099511627776, writable: true, state: "OBSERVED"}]},
    cache: {state: "OBSERVED", ok: true, items: [{name: "hf_cache", path: "/srv/hf-cache", exists: true, size_bytes: 1073741824, size_complete: true, free_bytes: 8589934592, state: "OBSERVED"}]},
    driver: {state: "OBSERVED", ok: true, nvidia_smi_available: true, nvidia_driver_version: "550.54.15", cuda_driver_version: "12.4", os_system: "Linux", os_release: "5.15.0"},
    framework: {
      state: "OBSERVED", ok: true, python_version: "3.12.8", implementation: "CPython", all_required_ok: true,
      packages: {torch: {package: "torch", version: "2.10.0", required: true, state: "PASS"}, transformers: {package: "transformers", version: "5.24.1", required: true, state: "PASS"}},
    },
    unverified: [],
    reasons: [],
    observed: {cpu: {logical_cores: 32}},
    exit: {transport: "local", returncode: 0, timed_out: false, duration_ms: 185, argv: ["/usr/bin/python3", "-I", "-"], script_digest: DIGEST_1},
    capability_contract: {schema: "environment-capability-contract-v1"},
    capability_digest: "c".repeat(64),
    runnable: false,
    training_authorized: false,
  };
  return {...base, ...overrides} as unknown as CapabilitySnapshot;
}

function noopActions() {
  return {
    refresh: async () => {}, loadMore: async () => {}, select: async (_id: string) => {}, probe: async (_id: string) => false,
    setFilterText: (_value: string) => {}, setTransportFilter: (_value: "all" | "local" | "ssh") => {},
    updateDraft: (_field: keyof EnvironmentsState["draft"], _value: string) => {}, setDraftTransport: (_t: "local" | "ssh") => {},
    setShowForm: (_show: boolean) => {}, submitDraft: async (_expectedRevision?: number) => false,
    dispose: () => {},
  };
}

test("strict parsers validate EnvironmentRef, records and snapshots (incl. fail-closed invariants)", () => {
  assert.deepEqual(parseEnvironmentRef(mockRef()), mockRef());
  for (const bad of [
    {...mockRef(), kind: "model"},
    {...mockRef(), revision: 0},
    {...mockRef(), digest: "short"},
    {project_id: "p1"},
  ]) assert.throws(() => parseEnvironmentRef(bad));

  const list = parseEnvironmentList({items: [mockRecord()], next: null});
  assert.equal(list.items.length, 1);
  assert.throws(() => parseEnvironmentList({items: "not-list", next: null}));
  assert.throws(() => parseEnvironmentRecord({...mockRecord(), id: "different-top-id"}));

  const snap = parseCapabilitySnapshot(mockSnapshot());
  assert.equal(snap.state, "READY");
  assert.equal(snap.training_authorized, false);
  assert.throws(() => parseCapabilitySnapshot(mockSnapshot({runnable: true})));
  assert.throws(() => parseCapabilitySnapshot(mockSnapshot({training_authorized: true})));
  assert.throws(() => parseCapabilitySnapshot(mockSnapshot({stale: true})));
  assert.throws(() => parseCapabilitySnapshot(mockSnapshot({cuda_available: false})));
  const hold = parseCapabilitySnapshot(mockSnapshot({state: "HOLD", status: "UNKNOWN", capability_level: "UNKNOWN", cuda_available: null, stale: true, capability_contract: null, capability_digest: null}));
  assert.equal(hold.state, "HOLD");
});

test("evaluateSnapshot marks stale, null and non-CUDA observations UNKNOWN/HOLD without zero-filling unknowns", () => {
  const fresh = mockSnapshot();
  const atBoundary = evaluateSnapshot(fresh, 1060);
  assert.equal(atBoundary.state, "READY");
  assert.equal(atBoundary.stale, false);
  assert.equal(atBoundary.age_seconds, 60);

  const stale = evaluateSnapshot(fresh, 1060.5);
  assert.equal(stale.state, "HOLD");
  assert.equal(stale.status, "UNKNOWN");
  assert.equal(stale.capability_level, "UNKNOWN");
  assert.equal(stale.stale, true);
  assert.equal(stale.cuda_available, null);
  assert.ok(stale.reasons.includes("SNAPSHOT_STALE"));
  for (const d of CAPABILITY_DOMAINS) assert.ok(stale.unverified.includes(d));
  assert.equal(stale.gpu.state, "UNKNOWN");
  assert.equal(stale.cpu.state, "UNKNOWN");
  // Audit observations and sample timestamp retained.
  assert.equal(stale.sampled_at, 1000);
  assert.equal((stale.observed.cpu as Dict).logical_cores, 32);
  assert.equal(stale.exit?.returncode, 0);
  // Original object not mutated.
  assert.equal(fresh.state, "READY");
  assert.equal(fresh.stale, false);

  const empty = evaluateSnapshot(null, 2000);
  assert.equal(empty.state, "HOLD");
  assert.equal(empty.status, "UNKNOWN");
  assert.ok(empty.reasons.includes("EMPTY_ENVIRONMENT"));
  assert.equal(empty.sampled_at, null);

  const futureSkew = evaluateSnapshot(fresh, 100);
  assert.equal(futureSkew.stale, true);

  assert.equal(formatBytes(null), "未知");
  assert.equal(formatBytes(undefined), "未知");
  assert.equal(formatBytes(16 * 1024 ** 3), "16.0 GiB");
  assert.equal(formatTimestamp(null), "未采样");
  assert.equal(formatTimestamp(1000), "1970-01-01T00:16:40.000Z");
});

test("SSH/local drafts reject bare secrets and injection strings before any network call", () => {
  const base = {...initialEnvironmentDraft("ssh"), id: "lan200", name: "LAN200", hostAlias: "lan200", user: "cc"};
  assert.equal(validateEnvironmentDraft("p1", base).ok, true);

  const badDrafts: Array<[Partial<typeof base>, string]> = [
    [{identityFile: "-----BEGIN OPENSSH PRIVATE KEY-----\nabc"}, "identityFile"],
    [{identityFile: "relative/id_ed25519"}, "identityFile"],
    [{hostAlias: "-oProxyCommand=calc"}, "hostAlias"],
    [{hostAlias: "", hostname: ""}, "host"],
    [{hostname: "host && id", hostAlias: ""}, "hostname"],
    [{user: "cc;id"}, "user"],
    [{portText: "0"}, "port"],
    [{portText: "abc"}, "port"],
    [{storageText: "workspace=relative/dir"}, "storage"],
    [{name: "password=abc"}, "name"],
  ];
  for (const [patch, fieldPart] of badDrafts) {
    const res = validateEnvironmentDraft("p1", {...base, ...patch});
    assert.equal(res.ok, false, JSON.stringify(patch));
    if (!res.ok) assert.ok(res.field.includes(fieldPart) || fieldPart === "host" && res.field === "hostname", res.field);
  }
  const noProject = validateEnvironmentDraft(null, base);
  assert.equal(noProject.ok, false);

  const goodLocal = validateEnvironmentDraft("p1", {...initialEnvironmentDraft("local"), id: "local", name: "本机", storageText: "workspace=/srv/xmodel\ncache=/cache"});
  assert.equal(goodLocal.ok, true);
  assert.equal(containsRawSecret({password: "x"}), true);
  assert.equal(containsRawSecret({identity_file: "/home/cc/.ssh/id_ed25519"}), false);
  assert.equal(containsRawSecret("-----BEGIN PRIVATE KEY-----"), true);
});

test("HTTP client uses controlled REST paths, JSON POST bodies and rejects cross-project payloads/secrets", async () => {
  const calls: Array<{url: string; init?: RequestInit}> = [];
  let nextBody: unknown = {items: [mockRecord()], next: null};
  let nextStatus = 200;
  const fetcher = (async (url: string | URL | Request, init?: RequestInit) => {
    calls.push({url: String(url), init});
    return jsonResponse(nextBody, nextStatus, nextStatus === 502 ? "text/html" : "application/json");
  }) as unknown as typeof fetch;

  const client = createEnvironmentClient(fetcher);
  const listed = await client.list("p1", {limit: 5, filter: "lan 200", transport: "ssh", cursor: "abc="});
  assert.equal(listed.items.length, 1);
  assert.ok(calls[0].url.startsWith("/api/v1/projects/p1/environments?"));
  assert.ok(calls[0].url.includes("filter=lan+200") || calls[0].url.includes("filter=lan%20200"));
  assert.ok(calls[0].url.includes("transport=ssh"));
  assert.ok(calls[0].url.includes("limit=5"));

  // Cross-project item in list response is rejected outright.
  nextBody = {items: [mockRecord({project_id: "p2"})], next: null};
  await assert.rejects(() => client.list("p1"), /跨项目|project/);

  // Probe POST must carry JSON content-type (API same-origin middleware requires it) and ref body.
  nextStatus = 200;
  nextBody = mockSnapshot();
  const probed = await client.probe("p1", "local", mockRef());
  assert.equal(probed.state, "READY");
  const probeCall = calls[calls.length - 1];
  assert.equal(probeCall.url, "/api/v1/projects/p1/environments/local/probe");
  assert.equal(probeCall.init?.method, "POST");
  const headers = probeCall.init?.headers as Record<string, string>;
  assert.match(headers["Content-Type"] ?? headers["content-type"] ?? "", /application\/json/);
  assert.deepEqual(JSON.parse(String(probeCall.init?.body)), {ref: mockRef()});

  // Wrapped {snapshot: ...} also supported, mismatched snapshot project rejected.
  nextBody = {snapshot: mockSnapshot()};
  assert.equal((await client.probe("p1", "local")).state, "READY");
  nextBody = mockSnapshot({project_id: "p2"});
  await assert.rejects(() => client.probe("p1", "local"), /project|不匹配/);

  // HTTP error surfaces EnvironmentHttpError and never fabricates a snapshot.
  nextStatus = 409;
  nextBody = {detail: "environment ref digest mismatch"};
  await assert.rejects(() => client.probe("p1", "local"), (err: unknown) => {
    assert.ok(err instanceof EnvironmentHttpError);
    assert.equal(err.status, 409);
    return true;
  });

  // Bare secret rejected client-side before fetch.
  nextStatus = 200;
  nextBody = mockRecord();
  const beforeCount = calls.length;
  await assert.rejects(() => client.register("p1", {
    project_id: "p1", id: "bad", name: "bad", transport: "ssh",
    ssh: {host_alias: "lan200"},
    ...({password: "leak-me"} as Dict),
  } as unknown as Parameters<typeof client.register>[1]), /secret|密钥|password/i);
  assert.equal(calls.length, beforeCount);

  // Valid registration sends POST and checks response project.
  nextBody = mockSshRecord();
  const created = await client.register("p1", {
    project_id: "p1", id: "lan200", name: "LAN200 V100", transport: "ssh", ssh: {host_alias: "lan200", user: "cc"},
  });
  assert.equal(created.id, "lan200");
  nextBody = mockSshRecord({project_id: "p2"});
  await assert.rejects(() => client.register("p1", {
    project_id: "p1", id: "lan200", name: "LAN200 V100", transport: "ssh", ssh: {host_alias: "lan200"},
  }), /跨项目|project/i);
});

test("pure views render READY local/remote snapshots, stale/empty/SSH-disconnect/no-CUDA HOLD states and exit evidence", () => {
  const readySnap = mockSnapshot();
  const readyHtml = renderToStaticMarkup(React.createElement(CapabilitySnapshotView, {snapshot: readySnap, nowSeconds: 1010}));
  for (const label of ["CPU", "GPU", "存储", "缓存", "驱动", "框架", "采样时间", "未验证", "退出码"]) {
    assert.ok(readyHtml.includes(label), `missing label ${label}`);
  }
  assert.match(readyHtml, /READY/);
  assert.match(readyHtml, /GPU-11112222-3333/);
  assert.match(readyHtml, /Tesla V100S-PCIE-16GB/);
  assert.match(readyHtml, /550\.54\.15/);
  assert.match(readyHtml, /2\.10\.0/);
  assert.match(readyHtml, /\/srv\/xmodel/);
  assert.match(readyHtml, /hf_cache/);
  assert.match(readyHtml, /1970-01-01T00:16:40\.000Z/);
  assert.match(readyHtml, /ant-col-xs-24/);

  // Stale snapshot must display HOLD/UNKNOWN even if stored state was READY.
  const staleHtml = renderToStaticMarkup(React.createElement(CapabilitySnapshotView, {snapshot: readySnap, nowSeconds: 5000}));
  assert.match(staleHtml, /HOLD/);
  assert.match(staleHtml, /UNKNOWN/);
  assert.match(staleHtml, /快照已过期|SNAPSHOT_STALE/);

  // Null snapshot renders UNKNOWN/HOLD placeholder, not zeros.
  const emptyHtml = renderToStaticMarkup(React.createElement(CapabilitySnapshotView, {snapshot: null, nowSeconds: 1010}));
  assert.match(emptyHtml, /HOLD/);
  assert.match(emptyHtml, /UNKNOWN/);
  assert.match(emptyHtml, /未采样/);

  // No-CUDA fresh sample: HOLD/UNKNOWN while observed CPU facts remain visible.
  const noCuda = mockSnapshot({
    state: "HOLD", status: "UNKNOWN", capability_level: "UNKNOWN", cuda_available: false,
    capability_contract: null, capability_digest: null,
    reasons: ["NO_CUDA", "NVIDIA_SMI_UNAVAILABLE"],
    gpu: {state: "OBSERVED", ok: true, nvidia_smi_available: false, cuda_available: false, device_count: 0, devices: [], torch_cuda_available: false},
    driver: {state: "UNKNOWN", ok: false, nvidia_smi_available: false, nvidia_driver_version: null, cuda_driver_version: null},
    unverified: ["driver"],
  });
  const noCudaHtml = renderToStaticMarkup(React.createElement(CapabilitySnapshotView, {snapshot: noCuda, nowSeconds: 1010}));
  assert.match(noCudaHtml, /HOLD/);
  assert.match(noCudaHtml, /NO_CUDA|无可用 CUDA/);
  assert.match(noCudaHtml, /32/); // CPU logical cores preserved
  assert.match(noCudaHtml, /未知/);

  // SSH disconnect snapshot shows exit 255 and SSH_UNREACHABLE.
  const sshDisconnect = mockSnapshot({
    project_id: "p1", environment_id: "lan200", transport: "ssh", ref: mockRef({id: "lan200", digest: DIGEST_2}),
    state: "HOLD", status: "UNKNOWN", capability_level: "UNKNOWN", cuda_available: null, sampled_at: null, stale: true,
    capability_contract: null, capability_digest: null, reasons: ["SSH_UNREACHABLE", "PROBE_EXIT_NONZERO"],
    unverified: [...CAPABILITY_DOMAINS],
    cpu: {state: "UNKNOWN"}, gpu: {state: "UNKNOWN"}, storage: {state: "UNKNOWN"}, cache: {state: "UNKNOWN"}, driver: {state: "UNKNOWN"}, framework: {state: "UNKNOWN"},
    exit: {transport: "ssh", returncode: 255, timed_out: false, duration_ms: 10002, argv: ["ssh", "-T", "-o", "BatchMode=yes", "cc@lan200", "python3 -I -"]},
  });
  const discHtml = renderToStaticMarkup(React.createElement(CapabilitySnapshotView, {snapshot: sshDisconnect, nowSeconds: 1010}));
  assert.match(discHtml, /255/);
  assert.match(discHtml, /SSH_UNREACHABLE|SSH 连接不可达/);
  assert.match(discHtml, /BatchMode=yes/);

  // List view empty state, error retry, loading and keyboard-accessible list buttons.
  const baseState = environmentsInitialState("p1");
  const emptyView = renderToStaticMarkup(React.createElement(EnvironmentsView, {state: baseState, actions: noopActions(), nowSeconds: 1010}));
  assert.match(emptyView, /暂无环境连接引用/);
  assert.match(emptyView, /HOLD/);
  assert.match(emptyView, /登记环境引用/);

  const errorState: EnvironmentsState = {...baseState, error: "HTTP 503 服务不可用", loaded: true};
  const errorHtml = renderToStaticMarkup(React.createElement(EnvironmentsView, {state: errorState, actions: noopActions(), nowSeconds: 1010}));
  assert.match(errorHtml, /HTTP 503/);
  assert.match(errorHtml, /重试/);

  // Filter helper never mixes projects or wrong transport.
  const rows = [mockRecord(), mockSshRecord(), mockRecord({id: "p2env", project_id: "p2"})];
  assert.deepEqual(filterEnvironmentItems(rows, "", "ssh", "p1").map(r => r.id), ["lan200"]);
  assert.deepEqual(filterEnvironmentItems(rows, "本机", "all", "p1").map(r => r.id), ["local"]);
});

test("reducer + controller handle load, cross-project isolation, probe race and disconnect failures", async () => {
  type Deferred<T> = {promise: Promise<T>; resolve: (v: T) => void; reject: (e: unknown) => void};
  function deferred<T>(): Deferred<T> {
    let resolve!: (v: T) => void;
    let reject!: (e: unknown) => void;
    const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
    return {promise, resolve, reject};
  }

  const items = [mockRecord(), mockSshRecord()];
  const signals: Array<AbortSignal | undefined> = [];
  const getSignals: Array<AbortSignal | undefined> = [];
  const probedRefs: Array<EnvironmentRef | undefined> = [];
  const probeGate = deferred<CapabilitySnapshot>();
  const pendingGet = deferred<EnvironmentRecord>();
  let probeCalls = 0;

  const fakeClient: EnvironmentClient = {
    list: async (projectId, query) => {
      signals.push(query?.signal);
      if (projectId === "slow-project") {
        const d = deferred<{items: EnvironmentRecord[]; next: string | null}>();
        slowList = d;
        return d.promise;
      }
      return {items: projectId === "p1" ? items : [], next: null};
    },
    get: async (projectId, id, options) => {
      getSignals.push(options?.signal);
      if (id === "pending-detail") return pendingGet.promise;
      if (projectId === "p1" && id === "lan200") return mockSshRecord();
      return mockRecord();
    },
    register: async (_projectId, input) => mockRecord({id: input.id, name: input.name, transport: input.transport}),
    probe: async (projectId, id, ref) => {
      probedRefs.push(ref);
      probeCalls += 1;
      if (probeCalls === 1) return probeGate.promise;
      return mockSnapshot({
        project_id: projectId, environment_id: id, ref: ref ?? null,
        state: "HOLD", status: "UNKNOWN", capability_level: "UNKNOWN", cuda_available: false,
        capability_contract: null, capability_digest: null, reasons: ["NO_CUDA"],
        gpu: {state: "OBSERVED", ok: true, cuda_available: false, device_count: 0, devices: []},
      });
    },
  };
  let slowList!: Deferred<{items: EnvironmentRecord[]; next: string | null}>;

  // 1) In-flight request from previous project is aborted on dispose and ignored on late resolve.
  let slowState = environmentsInitialState("slow-project");
  const slowController = createEnvironmentsController({
    project: "slow-project", client: fakeClient, getState: () => slowState,
    dispatch: action => { slowState = environmentsReducer(slowState, action); },
  });
  const slowPromise = slowController.refresh();
  assert.ok(signals[0], "list request must carry an AbortSignal");
  slowController.dispose();
  assert.equal(signals[0]?.aborted, true, "dispose aborts in-flight request signal");
  slowList.resolve({items: [mockRecord({project_id: "slow-project", id: "slow-env"})], next: null});
  await slowPromise;
  assert.deepEqual(slowState.items, [], "late response after dispose must be ignored");

  // Project/epoch guard in reducer ignores stale epoch responses after reset.
  let guardState = environmentsInitialState("slow-project");
  guardState = environmentsReducer(guardState, {type: "reset/project", project: "p1"});
  const staleEpoch = guardState.epoch - 1;
  guardState = environmentsReducer(guardState, {
    type: "list/success", items: [mockRecord({project_id: "slow-project", id: "old"})], next: null, project: "slow-project", epoch: staleEpoch, append: false,
  });
  assert.deepEqual(guardState.items, []);

  // 2) Fresh controller on p1 loads items, selects and probes via exact EnvironmentRef.
  let state = environmentsInitialState("p1");
  let disposedDispatches = 0;
  const controller = createEnvironmentsController({
    project: "p1", client: fakeClient, getState: () => state,
    dispatch: action => { disposedDispatches += 1; state = environmentsReducer(state, action); },
  });
  await controller.refresh();
  assert.equal(state.items.length, 2);
  assert.equal(state.loaded, true);
  assert.equal(state.error, null);

  await controller.select("lan200");
  assert.equal(state.selectedId, "lan200");
  assert.equal(state.detail?.id, "lan200");

  const probeP = controller.probe("local");
  // While probe is running, bump item revision to rev 2 (config changed) via list reload.
  controller.probe("lan200"); // second call -> returns NO_CUDA HOLD immediately
  await new Promise(r => setTimeout(r, 0));
  assert.equal(visibleSnapshot(state, "lan200", 1010).state, "HOLD");
  assert.equal(visibleSnapshot(state, "lan200", 1010).capability_level, "UNKNOWN");

  // Simulate revision change of "local" before first probe resolves.
  const rev2 = mockRecord({revision: 2, digest: DIGEST_2, ref: mockRef({revision: 2, digest: DIGEST_2})});
  state = environmentsReducer(state, {type: "list/success", items: [rev2, mockSshRecord()], next: null, project: "p1", epoch: state.epoch, append: false});
  probeGate.resolve(mockSnapshot({ref: mockRef({revision: 1, digest: DIGEST_1}), project_id: "p1", environment_id: "local"}));
  await probeP;
  // Old revision probe result must not be applied as current capability.
  assert.notEqual(visibleSnapshot(state, "local", 1010).capability_digest, mockSnapshot().capability_digest);
  assert.equal(visibleSnapshot(state, "local", 1010).state, "HOLD");
  assert.ok(probedRefs[0] && probedRefs[0].revision === 1 && probedRefs[0].kind === "environment");

  // Cross-project snapshot in probe response is ignored by reducer guard.
  state = environmentsReducer(state, {
    type: "probe/success", epoch: state.epoch, project: "p1", environmentId: "local",
    snapshot: mockSnapshot({project_id: "p2", environment_id: "local", ref: mockRef({project_id: "p2"})}),
  });
  assert.notEqual(visibleSnapshot(state, "local", 1010).project_id, "p2");

  // dispose aborts in-flight detail signals and blocks further dispatches.
  void controller.select("pending-detail");
  const pendingGetSignal = getSignals[getSignals.length - 1];
  const countBeforeDispose = disposedDispatches;
  controller.dispose();
  assert.equal(pendingGetSignal?.aborted, true);
  pendingGet.resolve(mockRecord({id: "pending-detail"}));
  void controller.refresh();
  await new Promise(r => setTimeout(r, 0));
  assert.equal(disposedDispatches, countBeforeDispose);
});

test("probe request failure marks UNKNOWN/HOLD and never READY", async () => {
  let state = environmentsInitialState("p1");
  const item = mockRecord();
  state = environmentsReducer(state, {type: "list/success", items: [item], next: null, project: "p1", epoch: state.epoch, append: false});
  const client: EnvironmentClient = {
    list: async () => ({items: [item], next: null}),
    get: async () => item,
    register: async () => { throw new Error("unused"); },
    probe: async () => { throw new Error("network down"); },
  };
  const controller = createEnvironmentsController({project: "p1", client, getState: () => state, dispatch: a => { state = environmentsReducer(state, a); }});
  const ok = await controller.probe("local");
  assert.equal(ok, false);
  const snap = visibleSnapshot(state, "local", 1001);
  assert.equal(snap.state, "HOLD");
  assert.equal(snap.status, "UNKNOWN");
  assert.equal(snap.stale, true);
  assert.ok(state.error !== null || state.notice !== null);
});

test("submitDraft registers secret-free SSH references and blocks invalid/local-unprojected submits", async () => {
  let state = environmentsInitialState("p1");
  const calls: Array<{project: string; input: Record<string, unknown>}> = [];
  const client: EnvironmentClient = {
    list: async () => ({items: [], next: null}),
    get: async (_p, id) => mockRecord({id}),
    register: async (project, input) => {
      calls.push({project, input: input as unknown as Record<string, unknown>});
      return mockSshRecord();
    },
    probe: async () => { throw new Error("unused"); },
  };
  const controller = createEnvironmentsController({project: "p1", client, getState: () => state, dispatch: a => { state = environmentsReducer(state, a); }});

  controller.setDraftTransport("ssh");
  controller.updateDraft("id", "lan200");
  controller.updateDraft("name", "LAN200");
  controller.updateDraft("hostAlias", "lan200");
  controller.updateDraft("user", "cc");
  controller.updateDraft("identityFile", "/home/cc/.ssh/id_ed25519");
  assert.equal(await controller.submitDraft(), true);
  assert.equal(calls.length, 1);
  assert.equal(JSON.stringify(calls[0].input).includes("id_ed25519\n"), false);
  assert.equal("password" in calls[0].input, false);
  assert.equal(state.showForm, false);
  assert.equal(state.items[0].id, "lan200");
  assert.equal(state.fieldError, null);

  // Bad secret in identityFile -> local validation failure, no HTTP call.
  controller.updateDraft("identityFile", "-----BEGIN RSA PRIVATE KEY-----\nxyz");
  assert.equal(await controller.submitDraft(), false);
  assert.equal(calls.length, 1);
  assert.ok(state.fieldError !== null);

  // No project selected -> cannot register into an unspecified project.
  state = environmentsInitialState(null);
  const c2 = createEnvironmentsController({project: null, client, getState: () => state, dispatch: a => { state = environmentsReducer(state, a); }});
  assert.equal(await c2.submitDraft(), false);
  assert.equal(calls.length, 1);
});

test("EnvironmentPanel SSR renders shell for project, null project and settings form without network", () => {
  const fakeClient: EnvironmentClient = {
    list: async () => ({items: [], next: null}),
    get: async (_p, id) => mockRecord({id}),
    register: async () => mockRecord(),
    probe: async () => mockSnapshot(),
  };
  const html = renderToStaticMarkup(React.createElement(EnvironmentPanel, {project: "p1", client: fakeClient}));
  for (const label of ["环境列表", "登记环境引用", "实时探测", "本机", "SSH", "无裸密钥"]) {
    assert.ok(html.includes(label) || label === "本机" && html.includes("本机"), `missing ${label}`);
  }
  assert.match(html, /ant-col-xs-24/);

  const nullHtml = renderToStaticMarkup(React.createElement(EnvironmentPanel, {project: null, client: fakeClient}));
  assert.match(nullHtml, /请先选择项目|选择项目/);

  // Settings standalone form renders no password inputs and warns about bare secrets.
  const settingsHtml = renderToStaticMarkup(React.createElement(EnvironmentPanel, {project: "p1", client: fakeClient, initialShowForm: true}));
  assert.doesNotMatch(settingsHtml, /type="password"/);
  assert.doesNotMatch(settingsHtml, /name="private_key"/);
  assert.match(settingsHtml, /密钥文件路径|身份文件|配置引用/);
});
