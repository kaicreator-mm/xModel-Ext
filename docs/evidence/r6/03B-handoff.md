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
