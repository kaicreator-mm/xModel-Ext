/**
 * R6 03B Gemini/Drive handoff read models and strict parsers.
 *
 * Pure TypeScript mirror of src/xmodel_ext/data/handoff.py outputs:
 * - prompt + schema -> manifest -> mapping draft (then confirmed accept).
 * - training_authorized / runnable are always false; never upgraded by UI.
 * - Remote folder handoff explicitly carries remote_synced=false / NOT_SYNCED_NO_RCLONE.
 * - Untrusted README/LLM text is plain string data; React escapes it and no code executes it.
 */

export const PROMPT_SPEC_SCHEMA = "xmodel.r6.handoff-prompt.v1";
export const EXPORT_RESULT_SCHEMA = "xmodel.r6.handoff-export.v1";
export const MAPPING_DRAFT_SCHEMA = "xmodel.r6.mapping-draft.v1";
export const ACCEPT_RESULT_SCHEMA = "xmodel.r6.handoff-acceptance.v1";
export const HANDOFF_RECORD_SCHEMA = "xmodel.r6.handoff-record.v1";
export const QUARANTINE_SCHEMA = "xmodel.r6.handoff-quarantine.v1";
export const DE_EXCHANGE_COMMIT = "eb6610ed0610a1f6faf5e6b8c85e3e66b8c53747";

export type TargetSchema = {
  name: string;
  fields: string[];
  required: string[];
  optional: string[];
  direction: string | null;
};

export type PromptSpec = {
  schema: typeof PROMPT_SPEC_SCHEMA;
  source: "CONFIGURED" | "IMPORTED";
  schema_type: string;
  target_schema: TargetSchema;
  direction: string | null;
  task_description: string;
  constraints: string[];
  imported_text: string | null;
  prompt_text: string;
  prompt_version: number;
  training_authorized: false;
  prompt_id: string;
  digest: string;
};

export type RefObject = {
  project_id: string;
  kind: string;
  id: string;
  revision: number;
  digest: string;
};

export type RemoteSync = {
  remote_synced: boolean;
  remote_sync_state: string;
  remote_sync_label: string;
  transport_mode: string;
  runner_mode: string;
  real_drive_verified: boolean;
  reason: string | null;
  details: Record<string, unknown>;
};

export type ExportResult = {
  schema: typeof EXPORT_RESULT_SCHEMA;
  export_id: string;
  project_id: string;
  handoff_id: string;
  package_id: string;
  name: string;
  direction: string | null;
  ref: RefObject;
  status: string;
  confirmed: true;
  prompt_id: string;
  prompt_digest: string;
  rendered_prompt_sha256: string;
  target_schema: TargetSchema;
  request_manifest: Record<string, unknown>;
  manifest_digest: string;
  files: Array<{path: string; bytes: number; sha256: string}>;
  transport_mode: string;
  remote_synced: boolean;
  remote_sync_state: string;
  remote_sync_label: string;
  remote_sync: RemoteSync;
  training_authorized: false;
  runnable: false;
  idempotent_replay: boolean;
  created_at: string;
};

export type MappingDiff = {
  added: string[];
  removed: string[];
  changed: Record<string, {from: string; to: string}>;
  unchanged: string[];
  has_changes: boolean;
  changed_count: number;
  baseline_kind?: string;
};

export type FieldDiff = {
  expected_fields: string[];
  required_fields: string[];
  observed_columns: string[];
  mapped_fields: string[];
  unmapped_required_fields: string[];
  observed_unmapped_columns: string[];
  unknown_source_columns: string[];
  per_file_missing: Record<string, string[]>;
  manifest_mapping_diff: MappingDiff | null;
};

export type ManifestFileDiff = {
  state: string;
  missing: string[];
  unexpected: string[];
  mismatch: Array<Record<string, unknown>>;
  matched: string[];
  matched_count: number;
  case_collision: string[];
  manifest_sha256: string | null;
  error?: string;
};

export type DraftIssue = {
  code: string;
  detail: string;
  fields?: string[];
  columns?: string[];
  files?: string[];
};

export type RejectedMappingEntry = {
  target: string | null;
  value: string | null;
  reason: string;
};

export type VerificationCheck = {code: string; ok: boolean; detail: string};

export type DraftVerification = {
  ok: boolean;
  programmatic: true;
  checks: VerificationCheck[];
  issues: DraftIssue[];
  warnings: string[];
  security_flags: string[];
  executed_document_instructions: false;
  rejected_mapping_entries: RejectedMappingEntry[];
  checked_rows: number;
  bad_row_count: number;
  direction_mismatch_rows: number;
  trainable_candidate: boolean;
};

export type QuarantineInfo = {
  schema: string;
  code: string;
  reason: string;
  drift: Record<string, unknown>;
  expected_handoff_id: string;
  expected_project_id: string;
  source_files_modified: false;
  training_authorized: false;
  repair_prompt?: string;
  created_at?: string;
};

export type InventoryFileSummary = {
  path: string;
  bytes: number;
  sha256: string;
  format: string;
  rows: number;
  valid_rows: number;
  bad_row_count: number;
  parse_error: string | null;
  role_violation: boolean;
  field_names: string[];
};

export type DraftInventory = {
  files: InventoryFileSummary[];
  observed_columns: string[];
  all_data_file_count: number;
  all_data_files: Array<{path: string; bytes: number; sha256: string}>;
  selected_file_count: number;
  non_data_files: string[];
  script_files_ignored: string[];
  total_rows: number;
  valid_rows: number;
  bad_row_count: number;
};

export type DraftState = "READY_FOR_CONFIRMATION" | "NEEDS_USER_SELECTION" | "QUARANTINED";
export type ContextSource = "USER_NOTE" | "SELECTED_DOC" | "README" | "INVENTORY_SAMPLE";
export type ProposedBy = "llm" | "heuristic" | "user";

export type MappingDraft = {
  schema: typeof MAPPING_DRAFT_SCHEMA;
  project_id: string;
  kind: "handoff_mapping_draft";
  handoff_id: string;
  mapping_revision: number;
  draft_id: string;
  draft_digest: string;
  proposed_by: ProposedBy;
  proposal_basis: Record<string, string>;
  llm_error_type: string | null;
  context_source: ContextSource;
  context_digest: string;
  readme_present: boolean;
  readme_sha256: string | null;
  doc_path: string | null;
  doc_directive_tags: string[];
  llm_notes: string;
  ignored_proposal_keys: string[];
  manifest_present: boolean;
  manifest_sha256: string | null;
  manifest_mapping_declared: Record<string, string>;
  manifest_diff: ManifestFileDiff;
  manifest_digest: string;
  selection: {files: string[]};
  observed_columns: string[];
  mapping: Record<string, string>;
  samples: Array<{path: string; line_number: number; record: Record<string, unknown>}>;
  inventory: DraftInventory;
  mapping_diff: MappingDiff;
  field_diff: FieldDiff;
  state: DraftState;
  verification: DraftVerification;
  quarantine: QuarantineInfo | null;
  repair_prompt: string | null;
  transport_mode: string;
  remote_sync: RemoteSync;
  remote_synced: boolean;
  remote_sync_state: string;
  remote_sync_label: string;
  return_dir_name: string;
  return_dir_digest: string;
  role: "FIT";
  data_admission: string;
  executed_document_instructions: false;
  training_authorized: false;
  runnable: false;
  download_authorized: false;
  created_at: string;
  idempotent_replay: boolean;
};

export type AcceptResult = {
  schema: typeof ACCEPT_RESULT_SCHEMA;
  acceptance_id: string;
  project_id: string;
  handoff_id: string;
  draft_id: string;
  mapping_revision: number;
  manifest_digest: string;
  mapping: Record<string, string>;
  mapping_diff: MappingDiff;
  field_diff: FieldDiff;
  manifest_file_diff: ManifestFileDiff;
  content_digest: string;
  request_key: string;
  idempotent_replay: boolean;
  dataset_id: string;
  dataset_revision: number;
  dataset_ref: RefObject;
  dataset: {
    id: string;
    revision: number;
    name: string;
    digest: string;
    rows: number;
    valid_rows: number;
    bad_row_count: number;
    usable: boolean;
    trainable: boolean;
    training_blockers: string[];
    data_admission: string;
    state: string;
    role: string;
    files: Array<{file_id: string; path: string; bytes: number; sha256: string}>;
  };
  role: "FIT";
  data_admission: string;
  training_authorized: false;
  runnable: false;
  download_authorized: false;
  transport_mode: string;
  remote_synced: boolean;
  remote_sync_state: string;
  remote_sync_label: string;
  remote_sync: RemoteSync;
  created_at: string;
};

export type HandoffSummary = {
  schema: string;
  project_id: string;
  kind: "handoff";
  id: string;
  handoff_id: string;
  package_id: string;
  status: string;
  schema_type: string;
  direction: string | null;
  prompt_id: string | null;
  prompt_digest: string | null;
  remote_sync: RemoteSync;
  remote_synced: boolean;
  transport_mode: string;
  latest_mapping_revision: number;
  active_draft_id: string | null;
  active_draft_state: string | null;
  dataset_ref: RefObject | null;
  quarantine: QuarantineInfo | null;
  created_at: string;
  updated_at: string;
};

export type HandoffDetail = HandoffSummary & {
  export: ExportResult | null;
  active_draft: MappingDraft | null;
  quarantine_history: Array<{code: string; details: Record<string, unknown>; created_at: string}>;
  repair_prompt: string | null;
  training_authorized: false;
  runnable: false;
};

// ---------------------------------------------------------------------------
// Strict parsing helpers
// ---------------------------------------------------------------------------

export class ExchangeParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ExchangeParseError";
  }
}

const HEX64_RE = /^[0-9a-f]{64}$/;

export function isObj(v: unknown): v is Record<string, unknown> {
  return !!v && typeof v === "object" && !Array.isArray(v);
}

function fail(where: string, why: string): never {
  throw new ExchangeParseError(`${where}: ${why}`);
}

function reqObj(v: unknown, w: string): Record<string, unknown> {
  if (!isObj(v)) fail(w, "expected object");
  return v;
}

function reqStr(v: unknown, w: string): string {
  if (typeof v !== "string" || v.length === 0) fail(w, "expected non-empty string");
  return v;
}

function optStr(v: unknown, w: string): string | null {
  if (v === null || v === undefined) return null;
  if (typeof v !== "string") fail(w, "expected string or null");
  return v;
}

function reqBool(v: unknown, w: string): boolean {
  if (typeof v !== "boolean") fail(w, "expected boolean");
  return v;
}

function mustBeFalse(v: unknown, w: string): false {
  if (v !== false) fail(w, "must be false (never training/runnable authority)");
  return false;
}

function mustBeTrue(v: unknown, w: string): true {
  if (v !== true) fail(w, "must be true");
  return true;
}

function reqInt(v: unknown, w: string, min = 0): number {
  if (typeof v !== "number" || !Number.isSafeInteger(v) || v < min) fail(w, `expected integer >= ${min}`);
  return v;
}

function reqSha(v: unknown, w: string): string {
  if (typeof v !== "string" || !HEX64_RE.test(v)) fail(w, "expected lowercase sha256 hex");
  return v;
}

function optSha(v: unknown, w: string): string | null {
  if (v === null || v === undefined) return null;
  return reqSha(v, w);
}

function strArr(v: unknown, w: string): string[] {
  if (!Array.isArray(v)) fail(w, "expected string array");
  return v.map((x, i) => reqStr(x, `${w}[${i}]`));
}

function strMap(v: unknown, w: string): Record<string, string> {
  const o = reqObj(v, w);
  const out: Record<string, string> = {};
  for (const [k, val] of Object.entries(o)) {
    if (!k || k === "__proto__" || k === "constructor" || k === "prototype") fail(w, "unsafe map key");
    if (typeof val !== "string" || !val) fail(`${w}.${k}`, "expected non-empty string value");
    out[k] = val;
  }
  return out;
}

function strRecordArray(v: unknown, w: string): Array<Record<string, unknown>> {
  if (!Array.isArray(v)) fail(w, "expected array of objects");
  return v.map((x, i) => reqObj(x, `${w}[${i}]`));
}

function parseTargetSchema(v: unknown, w: string): TargetSchema {
  const o = reqObj(v, w);
  return {
    name: reqStr(o.name, `${w}.name`),
    fields: strArr(o.fields, `${w}.fields`),
    required: strArr(o.required, `${w}.required`),
    optional: strArr(o.optional, `${w}.optional`),
    direction: optStr(o.direction, `${w}.direction`),
  };
}

function parseRef(v: unknown, w: string): RefObject {
  const o = reqObj(v, w);
  return {
    project_id: reqStr(o.project_id, `${w}.project_id`),
    kind: reqStr(o.kind, `${w}.kind`),
    id: reqStr(o.id, `${w}.id`),
    revision: reqInt(o.revision, `${w}.revision`, 1),
    digest: reqSha(o.digest, `${w}.digest`),
  };
}

export function parseRemoteSync(v: unknown, w = "remote_sync"): RemoteSync {
  const o = reqObj(v, w);
  return {
    remote_synced: reqBool(o.remote_synced, `${w}.remote_synced`),
    remote_sync_state: reqStr(o.remote_sync_state, `${w}.remote_sync_state`),
    remote_sync_label: reqStr(o.remote_sync_label, `${w}.remote_sync_label`),
    transport_mode: reqStr(o.transport_mode, `${w}.transport_mode`),
    runner_mode: reqStr(o.runner_mode, `${w}.runner_mode`),
    real_drive_verified: reqBool(o.real_drive_verified, `${w}.real_drive_verified`),
    reason: optStr(o.reason, `${w}.reason`),
    details: reqObj(o.details ?? {}, `${w}.details`),
  };
}

export function parsePromptSpec(v: unknown, w = "prompt_spec"): PromptSpec {
  const o = reqObj(v, w);
  if (o.schema !== PROMPT_SPEC_SCHEMA) fail(`${w}.schema`, "unexpected prompt schema");
  const source = reqStr(o.source, `${w}.source`);
  if (source !== "CONFIGURED" && source !== "IMPORTED") fail(`${w}.source`, "unknown source");
  return {
    schema: PROMPT_SPEC_SCHEMA,
    source,
    schema_type: reqStr(o.schema_type, `${w}.schema_type`),
    target_schema: parseTargetSchema(o.target_schema, `${w}.target_schema`),
    direction: optStr(o.direction, `${w}.direction`),
    task_description: typeof o.task_description === "string" ? o.task_description : fail(`${w}.task_description`, "string required"),
    constraints: strArr(o.constraints, `${w}.constraints`),
    imported_text: optStr(o.imported_text, `${w}.imported_text`),
    prompt_text: reqStr(o.prompt_text, `${w}.prompt_text`),
    prompt_version: reqInt(o.prompt_version, `${w}.prompt_version`, 1),
    training_authorized: mustBeFalse(o.training_authorized, `${w}.training_authorized`),
    prompt_id: reqStr(o.prompt_id, `${w}.prompt_id`),
    digest: reqSha(o.digest, `${w}.digest`),
  };
}

export function parseExportResult(v: unknown, w = "export"): ExportResult {
  const o = reqObj(v, w);
  if (o.schema !== EXPORT_RESULT_SCHEMA) fail(`${w}.schema`, "unexpected export schema");
  const filesRaw = Array.isArray(o.files) ? o.files : fail(`${w}.files`, "array required");
  const files = filesRaw.map((f, i) => {
    const fo = reqObj(f, `${w}.files[${i}]`);
    return {
      path: reqStr(fo.path, `${w}.files[${i}].path`),
      bytes: reqInt(fo.bytes, `${w}.files[${i}].bytes`),
      sha256: reqSha(fo.sha256, `${w}.files[${i}].sha256`),
    };
  });
  const rs = parseRemoteSync(o.remote_sync, `${w}.remote_sync`);
  const synced = reqBool(o.remote_synced, `${w}.remote_synced`);
  if (synced !== rs.remote_synced) fail(`${w}.remote_synced`, "top-level and remote_sync mismatch");
  return {
    schema: EXPORT_RESULT_SCHEMA,
    export_id: reqStr(o.export_id, `${w}.export_id`),
    project_id: reqStr(o.project_id, `${w}.project_id`),
    handoff_id: reqStr(o.handoff_id, `${w}.handoff_id`),
    package_id: reqStr(o.package_id, `${w}.package_id`),
    name: reqStr(o.name, `${w}.name`),
    direction: optStr(o.direction, `${w}.direction`),
    ref: parseRef(o.ref, `${w}.ref`),
    status: reqStr(o.status, `${w}.status`),
    confirmed: mustBeTrue(o.confirmed, `${w}.confirmed`),
    prompt_id: reqStr(o.prompt_id, `${w}.prompt_id`),
    prompt_digest: reqSha(o.prompt_digest, `${w}.prompt_digest`),
    rendered_prompt_sha256: reqSha(o.rendered_prompt_sha256, `${w}.rendered_prompt_sha256`),
    target_schema: parseTargetSchema(o.target_schema, `${w}.target_schema`),
    request_manifest: reqObj(o.request_manifest, `${w}.request_manifest`),
    manifest_digest: reqSha(o.manifest_digest, `${w}.manifest_digest`),
    files,
    transport_mode: reqStr(o.transport_mode, `${w}.transport_mode`),
    remote_synced: synced,
    remote_sync_state: reqStr(o.remote_sync_state, `${w}.remote_sync_state`),
    remote_sync_label: reqStr(o.remote_sync_label, `${w}.remote_sync_label`),
    remote_sync: rs,
    training_authorized: mustBeFalse(o.training_authorized, `${w}.training_authorized`),
    runnable: mustBeFalse(o.runnable, `${w}.runnable`),
    idempotent_replay: reqBool(o.idempotent_replay, `${w}.idempotent_replay`),
    created_at: reqStr(o.created_at, `${w}.created_at`),
  };
}

function parseMappingDiff(v: unknown, w: string): MappingDiff {
  const o = reqObj(v, w);
  const chObj = reqObj(o.changed, `${w}.changed`);
  const changed: Record<string, {from: string; to: string}> = {};
  for (const [k, cv] of Object.entries(chObj)) {
    const co = reqObj(cv, `${w}.changed.${k}`);
    changed[k] = {from: reqStr(co.from, `${w}.changed.${k}.from`), to: reqStr(co.to, `${w}.changed.${k}.to`)};
  }
  const out: MappingDiff = {
    added: strArr(o.added, `${w}.added`),
    removed: strArr(o.removed, `${w}.removed`),
    changed,
    unchanged: strArr(o.unchanged, `${w}.unchanged`),
    has_changes: reqBool(o.has_changes, `${w}.has_changes`),
    changed_count: reqInt(o.changed_count, `${w}.changed_count`),
  };
  if (o.baseline_kind !== undefined) out.baseline_kind = reqStr(o.baseline_kind, `${w}.baseline_kind`);
  return out;
}

function parseFieldDiff(v: unknown, w: string): FieldDiff {
  const o = reqObj(v, w);
  const pfmRaw = reqObj(o.per_file_missing, `${w}.per_file_missing`);
  const pfm: Record<string, string[]> = {};
  for (const [k, val] of Object.entries(pfmRaw)) pfm[k] = strArr(val, `${w}.per_file_missing.${k}`);
  return {
    expected_fields: strArr(o.expected_fields, `${w}.expected_fields`),
    required_fields: strArr(o.required_fields, `${w}.required_fields`),
    observed_columns: strArr(o.observed_columns, `${w}.observed_columns`),
    mapped_fields: strArr(o.mapped_fields, `${w}.mapped_fields`),
    unmapped_required_fields: strArr(o.unmapped_required_fields, `${w}.unmapped_required_fields`),
    observed_unmapped_columns: strArr(o.observed_unmapped_columns, `${w}.observed_unmapped_columns`),
    unknown_source_columns: strArr(o.unknown_source_columns, `${w}.unknown_source_columns`),
    per_file_missing: pfm,
    manifest_mapping_diff: o.manifest_mapping_diff === null || o.manifest_mapping_diff === undefined
      ? null : parseMappingDiff(o.manifest_mapping_diff, `${w}.manifest_mapping_diff`),
  };
}

function parseManifestFileDiff(v: unknown, w: string): ManifestFileDiff {
  const o = reqObj(v, w);
  const out: ManifestFileDiff = {
    state: reqStr(o.state, `${w}.state`),
    missing: strArr(o.missing, `${w}.missing`),
    unexpected: strArr(o.unexpected, `${w}.unexpected`),
    mismatch: strRecordArray(o.mismatch, `${w}.mismatch`),
    matched: strArr(o.matched, `${w}.matched`),
    matched_count: reqInt(o.matched_count, `${w}.matched_count`),
    case_collision: strArr(o.case_collision, `${w}.case_collision`),
    manifest_sha256: optSha(o.manifest_sha256, `${w}.manifest_sha256`),
  };
  if (o.error !== undefined) out.error = reqStr(o.error, `${w}.error`);
  return out;
}

function parseQuarantine(v: unknown, w: string): QuarantineInfo {
  const o = reqObj(v, w);
  const out: QuarantineInfo = {
    schema: reqStr(o.schema, `${w}.schema`),
    code: reqStr(o.code, `${w}.code`),
    reason: reqStr(o.reason, `${w}.reason`),
    drift: reqObj(o.drift, `${w}.drift`),
    expected_handoff_id: reqStr(o.expected_handoff_id, `${w}.expected_handoff_id`),
    expected_project_id: reqStr(o.expected_project_id, `${w}.expected_project_id`),
    source_files_modified: mustBeFalse(o.source_files_modified, `${w}.source_files_modified`),
    training_authorized: mustBeFalse(o.training_authorized, `${w}.training_authorized`),
  };
  if (typeof o.repair_prompt === "string") out.repair_prompt = o.repair_prompt;
  if (typeof o.created_at === "string") out.created_at = o.created_at;
  return out;
}

function parseDraftVerification(v: unknown, w: string): DraftVerification {
  const o = reqObj(v, w);
  if (!Array.isArray(o.checks)) fail(`${w}.checks`, "array required");
  const checks = o.checks.map((c, i) => {
    const co = reqObj(c, `${w}.checks[${i}]`);
    return {
      code: reqStr(co.code, `${w}.checks[${i}].code`),
      ok: reqBool(co.ok, `${w}.checks[${i}].ok`),
      detail: typeof co.detail === "string" ? co.detail : fail(`${w}.checks[${i}].detail`, "string required"),
    };
  });
  const issues: DraftIssue[] = strRecordArray(o.issues, `${w}.issues`).map((io, i) => {
    const d: DraftIssue = {
      code: reqStr(io.code, `${w}.issues[${i}].code`),
      detail: reqStr(io.detail, `${w}.issues[${i}].detail`),
    };
    if (Array.isArray(io.fields)) d.fields = strArr(io.fields, `${w}.issues[${i}].fields`);
    if (Array.isArray(io.columns)) d.columns = strArr(io.columns, `${w}.issues[${i}].columns`);
    if (Array.isArray(io.files)) d.files = strArr(io.files, `${w}.issues[${i}].files`);
    return d;
  });
  if (!Array.isArray(o.rejected_mapping_entries)) fail(`${w}.rejected_mapping_entries`, "array required");
  const rejected = o.rejected_mapping_entries.map((r, i) => {
    const ro = reqObj(r, `${w}.rejected_mapping_entries[${i}]`);
    return {
      target: ro.target === null ? null : optStr(ro.target, `${w}.rejected_mapping_entries[${i}].target`),
      value: ro.value === null ? null : optStr(ro.value, `${w}.rejected_mapping_entries[${i}].value`),
      reason: reqStr(ro.reason, `${w}.rejected_mapping_entries[${i}].reason`),
    };
  });
  return {
    ok: reqBool(o.ok, `${w}.ok`),
    programmatic: mustBeTrue(o.programmatic, `${w}.programmatic`),
    checks,
    issues,
    warnings: strArr(o.warnings, `${w}.warnings`),
    security_flags: strArr(o.security_flags, `${w}.security_flags`),
    executed_document_instructions: mustBeFalse(o.executed_document_instructions, `${w}.executed_document_instructions`),
    rejected_mapping_entries: rejected,
    checked_rows: reqInt(o.checked_rows, `${w}.checked_rows`),
    bad_row_count: reqInt(o.bad_row_count, `${w}.bad_row_count`),
    direction_mismatch_rows: reqInt(o.direction_mismatch_rows, `${w}.direction_mismatch_rows`),
    trainable_candidate: reqBool(o.trainable_candidate, `${w}.trainable_candidate`),
  };
}

export function parseMappingDraft(v: unknown, w = "draft"): MappingDraft {
  const o = reqObj(v, w);
  if (o.schema !== MAPPING_DRAFT_SCHEMA) fail(`${w}.schema`, "unexpected mapping draft schema");
  const state = reqStr(o.state, `${w}.state`);
  if (state !== "READY_FOR_CONFIRMATION" && state !== "NEEDS_USER_SELECTION" && state !== "QUARANTINED") {
    fail(`${w}.state`, "unknown draft state");
  }
  const cs = reqStr(o.context_source, `${w}.context_source`);
  if (cs !== "USER_NOTE" && cs !== "SELECTED_DOC" && cs !== "README" && cs !== "INVENTORY_SAMPLE") {
    fail(`${w}.context_source`, "unknown context source");
  }
  const pb = reqStr(o.proposed_by, `${w}.proposed_by`);
  if (pb !== "llm" && pb !== "heuristic" && pb !== "user") fail(`${w}.proposed_by`, "unknown proposed_by");
  if (o.role !== "FIT") fail(`${w}.role`, "role must be FIT");

  const inv = reqObj(o.inventory, `${w}.inventory`);
  const invFiles: InventoryFileSummary[] = strRecordArray(inv.files, `${w}.inventory.files`).map((f, i) => ({
    path: reqStr(f.path, `${w}.inventory.files[${i}].path`),
    bytes: reqInt(f.bytes, `${w}.inventory.files[${i}].bytes`),
    sha256: reqSha(f.sha256, `${w}.inventory.files[${i}].sha256`),
    format: reqStr(f.format, `${w}.inventory.files[${i}].format`),
    rows: reqInt(f.rows, `${w}.inventory.files[${i}].rows`),
    valid_rows: reqInt(f.valid_rows, `${w}.inventory.files[${i}].valid_rows`),
    bad_row_count: reqInt(f.bad_row_count, `${w}.inventory.files[${i}].bad_row_count`),
    parse_error: optStr(f.parse_error, `${w}.inventory.files[${i}].parse_error`),
    role_violation: reqBool(f.role_violation, `${w}.inventory.files[${i}].role_violation`),
    field_names: strArr(f.field_names, `${w}.inventory.files[${i}].field_names`),
  }));
  const allDataFiles = strRecordArray(inv.all_data_files, `${w}.inventory.all_data_files`).map((f, i) => ({
    path: reqStr(f.path, `${w}.inventory.all_data_files[${i}].path`),
    bytes: reqInt(f.bytes, `${w}.inventory.all_data_files[${i}].bytes`),
    sha256: reqSha(f.sha256, `${w}.inventory.all_data_files[${i}].sha256`),
  }));

  if (!Array.isArray(o.samples)) fail(`${w}.samples`, "array required");
  const samples = o.samples.map((s, i) => {
    const so = reqObj(s, `${w}.samples[${i}]`);
    return {
      path: reqStr(so.path, `${w}.samples[${i}].path`),
      line_number: reqInt(so.line_number, `${w}.samples[${i}].line_number`, 1),
      record: reqObj(so.record, `${w}.samples[${i}].record`),
    };
  });

  const selection = reqObj(o.selection, `${w}.selection`);
  const sel = {files: strArr(selection.files, `${w}.selection.files`)};
  const verification = parseDraftVerification(o.verification, `${w}.verification`);
  if (state === "READY_FOR_CONFIRMATION" && !verification.ok) {
    fail(`${w}.verification.ok`, "READY_FOR_CONFIRMATION requires verification.ok=true");
  }
  const remoteSync = parseRemoteSync(o.remote_sync, `${w}.remote_sync`);
  const rsyncTop = reqBool(o.remote_synced, `${w}.remote_synced`);
  if (rsyncTop !== remoteSync.remote_synced) fail(`${w}.remote_synced`, "mismatch with remote_sync");

  return {
    schema: MAPPING_DRAFT_SCHEMA,
    project_id: reqStr(o.project_id, `${w}.project_id`),
    kind: o.kind === "handoff_mapping_draft" ? "handoff_mapping_draft" : fail(`${w}.kind`, "unexpected kind"),
    handoff_id: reqStr(o.handoff_id, `${w}.handoff_id`),
    mapping_revision: reqInt(o.mapping_revision, `${w}.mapping_revision`, 1),
    draft_id: reqStr(o.draft_id, `${w}.draft_id`),
    draft_digest: reqSha(o.draft_digest, `${w}.draft_digest`),
    proposed_by: pb,
    proposal_basis: strMap(o.proposal_basis, `${w}.proposal_basis`),
    llm_error_type: optStr(o.llm_error_type, `${w}.llm_error_type`),
    context_source: cs,
    context_digest: reqSha(o.context_digest, `${w}.context_digest`),
    readme_present: reqBool(o.readme_present, `${w}.readme_present`),
    readme_sha256: optSha(o.readme_sha256, `${w}.readme_sha256`),
    doc_path: optStr(o.doc_path, `${w}.doc_path`),
    doc_directive_tags: strArr(o.doc_directive_tags, `${w}.doc_directive_tags`),
    llm_notes: typeof o.llm_notes === "string" ? o.llm_notes : fail(`${w}.llm_notes`, "string required"),
    ignored_proposal_keys: strArr(o.ignored_proposal_keys, `${w}.ignored_proposal_keys`),
    manifest_present: reqBool(o.manifest_present, `${w}.manifest_present`),
    manifest_sha256: optSha(o.manifest_sha256, `${w}.manifest_sha256`),
    manifest_mapping_declared: strMap(o.manifest_mapping_declared, `${w}.manifest_mapping_declared`),
    manifest_diff: parseManifestFileDiff(o.manifest_diff, `${w}.manifest_diff`),
    manifest_digest: reqSha(o.manifest_digest, `${w}.manifest_digest`),
    selection: sel,
    observed_columns: strArr(o.observed_columns, `${w}.observed_columns`),
    mapping: strMap(o.mapping, `${w}.mapping`),
    samples,
    inventory: {
      files: invFiles,
      observed_columns: strArr(inv.observed_columns, `${w}.inventory.observed_columns`),
      all_data_file_count: reqInt(inv.all_data_file_count, `${w}.inventory.all_data_file_count`),
      all_data_files: allDataFiles,
      selected_file_count: reqInt(inv.selected_file_count, `${w}.inventory.selected_file_count`),
      non_data_files: strArr(inv.non_data_files, `${w}.inventory.non_data_files`),
      script_files_ignored: strArr(inv.script_files_ignored, `${w}.inventory.script_files_ignored`),
      total_rows: reqInt(inv.total_rows, `${w}.inventory.total_rows`),
      valid_rows: reqInt(inv.valid_rows, `${w}.inventory.valid_rows`),
      bad_row_count: reqInt(inv.bad_row_count, `${w}.inventory.bad_row_count`),
    },
    mapping_diff: parseMappingDiff(o.mapping_diff, `${w}.mapping_diff`),
    field_diff: parseFieldDiff(o.field_diff, `${w}.field_diff`),
    state,
    verification,
    quarantine: o.quarantine === null ? null : parseQuarantine(o.quarantine, `${w}.quarantine`),
    repair_prompt: o.repair_prompt === null ? null : optStr(o.repair_prompt, `${w}.repair_prompt`),
    transport_mode: reqStr(o.transport_mode, `${w}.transport_mode`),
    remote_sync: remoteSync,
    remote_synced: rsyncTop,
    remote_sync_state: reqStr(o.remote_sync_state, `${w}.remote_sync_state`),
    remote_sync_label: reqStr(o.remote_sync_label, `${w}.remote_sync_label`),
    return_dir_name: reqStr(o.return_dir_name, `${w}.return_dir_name`),
    return_dir_digest: reqStr(o.return_dir_digest, `${w}.return_dir_digest`),
    role: "FIT",
    data_admission: reqStr(o.data_admission, `${w}.data_admission`),
    executed_document_instructions: mustBeFalse(o.executed_document_instructions, `${w}.executed_document_instructions`),
    training_authorized: mustBeFalse(o.training_authorized, `${w}.training_authorized`),
    runnable: mustBeFalse(o.runnable, `${w}.runnable`),
    download_authorized: mustBeFalse(o.download_authorized, `${w}.download_authorized`),
    created_at: reqStr(o.created_at, `${w}.created_at`),
    idempotent_replay: reqBool(o.idempotent_replay, `${w}.idempotent_replay`),
  };
}

export function parseAcceptResult(v: unknown, w = "accept"): AcceptResult {
  const o = reqObj(v, w);
  if (o.schema !== ACCEPT_RESULT_SCHEMA) fail(`${w}.schema`, "unexpected acceptance schema");
  if (o.role !== "FIT") fail(`${w}.role`, "role must be FIT");
  const ds = reqObj(o.dataset, `${w}.dataset`);
  const dsFiles = strRecordArray(ds.files, `${w}.dataset.files`).map((f, i) => ({
    file_id: reqStr(f.file_id, `${w}.dataset.files[${i}].file_id`),
    path: reqStr(f.path, `${w}.dataset.files[${i}].path`),
    bytes: reqInt(f.bytes, `${w}.dataset.files[${i}].bytes`),
    sha256: reqSha(f.sha256, `${w}.dataset.files[${i}].sha256`),
  }));
  const ref = parseRef(o.dataset_ref, `${w}.dataset_ref`);
  const pid = reqStr(o.project_id, `${w}.project_id`);
  if (ref.project_id !== pid) {
    fail(`${w}.dataset_ref.project_id`, "cross-project dataset_ref rejected");
  }
  return {
    schema: ACCEPT_RESULT_SCHEMA,
    acceptance_id: reqStr(o.acceptance_id, `${w}.acceptance_id`),
    project_id: pid,
    handoff_id: reqStr(o.handoff_id, `${w}.handoff_id`),
    draft_id: reqStr(o.draft_id, `${w}.draft_id`),
    mapping_revision: reqInt(o.mapping_revision, `${w}.mapping_revision`, 1),
    manifest_digest: reqSha(o.manifest_digest, `${w}.manifest_digest`),
    mapping: strMap(o.mapping, `${w}.mapping`),
    mapping_diff: parseMappingDiff(o.mapping_diff, `${w}.mapping_diff`),
    field_diff: parseFieldDiff(o.field_diff, `${w}.field_diff`),
    manifest_file_diff: parseManifestFileDiff(o.manifest_file_diff, `${w}.manifest_file_diff`),
    content_digest: reqSha(o.content_digest, `${w}.content_digest`),
    request_key: reqStr(o.request_key, `${w}.request_key`),
    idempotent_replay: reqBool(o.idempotent_replay, `${w}.idempotent_replay`),
    dataset_id: reqStr(o.dataset_id, `${w}.dataset_id`),
    dataset_revision: reqInt(o.dataset_revision, `${w}.dataset_revision`, 1),
    dataset_ref: ref,
    dataset: {
      id: reqStr(ds.id, `${w}.dataset.id`),
      revision: reqInt(ds.revision, `${w}.dataset.revision`, 1),
      name: reqStr(ds.name, `${w}.dataset.name`),
      digest: reqSha(ds.digest, `${w}.dataset.digest`),
      rows: reqInt(ds.rows, `${w}.dataset.rows`),
      valid_rows: reqInt(ds.valid_rows, `${w}.dataset.valid_rows`),
      bad_row_count: reqInt(ds.bad_row_count, `${w}.dataset.bad_row_count`),
      usable: reqBool(ds.usable, `${w}.dataset.usable`),
      trainable: reqBool(ds.trainable, `${w}.dataset.trainable`),
      training_blockers: strArr(ds.training_blockers, `${w}.dataset.training_blockers`),
      data_admission: reqStr(ds.data_admission, `${w}.dataset.data_admission`),
      state: reqStr(ds.state, `${w}.dataset.state`),
      role: reqStr(ds.role, `${w}.dataset.role`),
      files: dsFiles,
    },
    role: "FIT",
    data_admission: reqStr(o.data_admission, `${w}.data_admission`),
    training_authorized: mustBeFalse(o.training_authorized, `${w}.training_authorized`),
    runnable: mustBeFalse(o.runnable, `${w}.runnable`),
    download_authorized: mustBeFalse(o.download_authorized, `${w}.download_authorized`),
    transport_mode: reqStr(o.transport_mode, `${w}.transport_mode`),
    remote_synced: reqBool(o.remote_synced, `${w}.remote_synced`),
    remote_sync_state: reqStr(o.remote_sync_state, `${w}.remote_sync_state`),
    remote_sync_label: reqStr(o.remote_sync_label, `${w}.remote_sync_label`),
    remote_sync: parseRemoteSync(o.remote_sync, `${w}.remote_sync`),
    created_at: reqStr(o.created_at, `${w}.created_at`),
  };
}

export function parseHandoffSummary(v: unknown, w = "handoff"): HandoffSummary {
  const o = reqObj(v, w);
  if (o.kind !== "handoff") fail(`${w}.kind`, "expected handoff kind");
  return {
    schema: reqStr(o.schema, `${w}.schema`),
    project_id: reqStr(o.project_id, `${w}.project_id`),
    kind: "handoff",
    id: reqStr(o.id, `${w}.id`),
    handoff_id: reqStr(o.handoff_id, `${w}.handoff_id`),
    package_id: reqStr(o.package_id, `${w}.package_id`),
    status: reqStr(o.status, `${w}.status`),
    schema_type: reqStr(o.schema_type, `${w}.schema_type`),
    direction: optStr(o.direction, `${w}.direction`),
    prompt_id: optStr(o.prompt_id, `${w}.prompt_id`),
    prompt_digest: optSha(o.prompt_digest, `${w}.prompt_digest`),
    remote_sync: parseRemoteSync(o.remote_sync, `${w}.remote_sync`),
    remote_synced: reqBool(o.remote_synced, `${w}.remote_synced`),
    transport_mode: reqStr(o.transport_mode, `${w}.transport_mode`),
    latest_mapping_revision: reqInt(o.latest_mapping_revision, `${w}.latest_mapping_revision`),
    active_draft_id: optStr(o.active_draft_id, `${w}.active_draft_id`),
    active_draft_state: optStr(o.active_draft_state, `${w}.active_draft_state`),
    dataset_ref: o.dataset_ref === null ? null : parseRef(o.dataset_ref, `${w}.dataset_ref`),
    quarantine: o.quarantine === null ? null : parseQuarantine(o.quarantine, `${w}.quarantine`),
    created_at: reqStr(o.created_at, `${w}.created_at`),
    updated_at: reqStr(o.updated_at, `${w}.updated_at`),
  };
}

export function parseHandoffDetail(v: unknown, w = "handoff"): HandoffDetail {
  const o = reqObj(v, w);
  const base = parseHandoffSummary(o, w);
  if (!Array.isArray(o.quarantine_history)) fail(`${w}.quarantine_history`, "array required");
  const qh = o.quarantine_history.map((q, i) => {
    const qo = reqObj(q, `${w}.quarantine_history[${i}]`);
    return {
      code: reqStr(qo.code, `${w}.quarantine_history[${i}].code`),
      details: reqObj(qo.details, `${w}.quarantine_history[${i}].details`),
      created_at: reqStr(qo.created_at, `${w}.quarantine_history[${i}].created_at`),
    };
  });
  return {
    ...base,
    export: o.export === null || o.export === undefined ? null : parseExportResult(o.export, `${w}.export`),
    active_draft: o.active_draft === null || o.active_draft === undefined
      ? null : parseMappingDraft(o.active_draft, `${w}.active_draft`),
    quarantine_history: qh,
    repair_prompt: optStr(o.repair_prompt, `${w}.repair_prompt`),
    training_authorized: mustBeFalse(o.training_authorized, `${w}.training_authorized`),
    runnable: mustBeFalse(o.runnable, `${w}.runnable`),
  };
}

export function assertSameProject(projectId: string, gotProjectId: string, what: string): void {
  if (projectId !== gotProjectId) {
    throw new ExchangeParseError(`${what}: 跨项目响应已拒绝（期望 ${projectId}，收到 ${gotProjectId}）`);
  }
}
