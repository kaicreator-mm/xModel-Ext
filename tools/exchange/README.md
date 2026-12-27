# R6 03B tools/exchange — controlled Node 24 exchange bridge

Pinned upstream: `@kaicreator/de-exchange` at `eb6610ed0610a1f6faf5e6b8c85e3e66b8c53747`
(`kaicreator-mm/domain-elements`, path `packages/exchange`). Offline snapshot files in
`vendor/` are verified byte-for-byte against `vendor/pin.json` (SHA-256) before import.

Upstream license is **not declared** and the package is **not published on npm**
(`INTERNAL_VALIDATION_ONLY_NO_DISTRIBUTION_CLAIM`); this is an internal offline snapshot,
not a registry package or distribution grant.

## Verified export surface vs host adaptation

At `eb6610ed`, `index.mjs` exports only `rclone`, `planRclone`, `parseRcloneResult`,
`executeRclone`, `ERROR_CATALOG`, `DEFAULT_LIMITS` (`rclone.mjs`). Although
`manifest.mjs` and `exchange.mjs` exist in the upstream directory, they are not
exported by `index.mjs` / `package.json` exports. Per R6 `sources.md`, manifest build
verification and handoff ledger/idempotency are therefore adapted by the Host in
`src/xmodel_ext/data/handoff.py`, while rclone argv planning and result parsing use
`planRclone` / `parseRcloneResult` from the pinned package.

## Bridge protocol (`rclone_bridge.mjs`)

Spawn with `node tools/exchange/rclone_bridge.mjs` (`shell=False`, argument array only).
One JSON request on stdin, one JSON response on stdout, exit code `0` for both
`ok:true` and `ok:false` envelopes:

- Envelope `schema` must be `xmodel.r6.exchange-bridge.v1`.
- `op`: `capabilities` | `plan` | `parse` | `execute` | `batch`.
- `request`: de-exchange `rclone-request-v1` allowlisted keys only (`operation`,
  `remoteKey`, `relativePath`, `stagingKey`, `timeoutMs`, `limits`, `expect`). Free flags,
  `shell`, `command`, `sync`/`delete`/`purge` etc. fail with `OUT_OF_SCOPE`.
- `host`: trusted Host bindings only (`executable` absolute path, `remotes` logical
  key → `<alias>:<basePath>`, `staging` logical key → `{root, readOnly?}`). Never taken
  from README, LLM proposals or browser payloads.
- `parse`: passes `outcome` to `parseRcloneResult` (real exit/stderr/hash/lsjson parsing,
  static error catalog classification; stderr never returned).
- `execute`:
  - with `runnerScript`: runs de-exchange `executeRclone` with an in-process fake runner
    built only from JSON outcomes (never spawns rclone; exercises timeout/abort/catalog).
  - without `runnerScript`: refuses with `REAL_SPAWN_DISABLED` unless trusted Host passes
    `options.allow_real_spawn === true`.

Browser code (`apps/web/src/exchange/*`) never invokes Node, rclone, a shell or credentials.
When rclone is not configured/available, folder handoff still works and reports
`remote_synced=false`, `remote_sync_state="NOT_SYNCED_NO_RCLONE"` (`远程未同步`).
