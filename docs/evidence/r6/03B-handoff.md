# R6 03B · Gemini / Drive 交接工程证据

## Exact subjects

- Core contracts: `acfc5b4fb18af8d3f2cefbdf29da6fcfcbddd2dd`
- Service/API/App and drift fix: `16ce33640d542225844e4559f7e53011d8569025`
- Independent review: PASS on core, with vendor line-ending and evidence-retention notes.

## Implemented and verified

- Fixed de-exchange `eb6610ed0610a1f6faf5e6b8c85e3e66b8c53747`; actual exported rclone functions are called through a Node 24 JSON subprocess. Unexported manifest/exchange functions are host-adapted rather than assumed to exist.
- Confirmed prompt export, README-missing inventory/sample fallback, user-selected mapping revisions, idempotent preview/accept, immutable DatasetRevision handoff, manifest/field/mapping diffs and deterministic repair prompts.
- Document text is untrusted data. Command/shell/exec/training fields are not executed. Browser requests cannot carry Host rclone/staging/credential fields.
- Folder exchange remains available without rclone and is explicitly labeled `NOT_SYNCED_NO_RCLONE`, not a remote Drive success.
- 15/15 Python handoff tests and 16/16 TypeScript exchange tests pass. A real FastAPI folder journey passes: configure → export → preview → mapping revision 2 → accept revision 1 → idempotent replay → dataset list/detail.

## Negative result fixed during integration

The first integrated API test found that content-idempotent replay happened before live directory re-verification. A modified directory could return the previous success receipt. The implementation now performs live manifest/directory checks before every successful replay. The regression passes with HTTP 409 and quarantine evidence for changed bytes, followed by a clean recovery test.

The independent review also identified Windows `core.autocrlf` conversion breaking vendored SHA-256. `.gitattributes` now fixes all de-ui/de-exchange vendor paths as `-text`, so clean Windows checkouts preserve the pinned bytes.

## Not established

- No real Gemini call, real Drive synchronization, remote readback or real rclone evidence is claimed. Current evidence is isolated folder exchange, a controlled Node bridge and fake remote runners.
- Real remote sync requires a separately authorized synthetic directory and post-upload integrity verification. It must not upload private corpus, holdout/Test content or credentials.

## Real Drive supplement — 2026-12-26

Two initial exports returned `SYNC_FAILED / UNCONFIGURED`; they remain negative results, not PASS. Diagnosis found a Git-Bash `/d/...` path being resolved as `D:\d\xDev\...` and the controlled child environment omitting Windows `APPDATA`, so rclone could not find its configured remote. The state path was normalized and `APPDATA`/`RCLONE_CONFIG` were added to the child allowlist without forwarding API keys.

The third xModel-Ext export returned `handoff_id=hoeeb392ecb2ced2ca`, `remote_synced=true`, `remote_sync_state=SYNCED`. Independent `rclone cat` readback then matched local and remote SHA-256 for all three files:

- `PROMPT.md`: `628a07888b60d0b7ea3c4e541350b29ad901ac77408593d9e2685a92dab512c8`
- `schema.json`: `ceb0edbbd52f7ee7e4dcb40c7cbf2b73af31e0987120d4183094e78778cf8c9f`
- `request-manifest.json`: `f3bfc5770927903613ba5f0dce7f5bdb7441d8e97a788732a9d0177b9f954d79`

This proves the real rclone/Drive transfer and readback for a synthetic prompt package. No real Gemini generation was invoked and no Gemini output is claimed; that boundary remains NOT_RUN. Remote files are limited to the synthetic `gdrive:xModel-Ext/r6-handoff-16ce336-03` directory.
