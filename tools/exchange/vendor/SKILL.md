# @kaicreator/de-exchange · storage.rclone (E01)

Bounded `rclone` planning and result parsing for Node >= 24. Pure ESM, zero npm runtime dependencies, no Domain Harness dependency, no rclone installation requirement. Importing this package or calling its pure functions never spawns a process, never touches the network and never executes anything described by `elements.json`.

E01 owns this package only. It does **not** edit `packages/cli/*` or `tools/packages.mjs`: E04 registers `storage.rclone` (symbol `rclone`, input contract `rclone-request-v1`, output contract `rclone-result-v1`) in CLI contracts, explicit bindings and generated catalog.

## Entry points

- `import {rclone, planRclone, parseRcloneResult, executeRclone, ERROR_CATALOG, DEFAULT_LIMITS} from '@kaicreator/de-exchange'` (also `export ... from './index.mjs'`; `./rclone` subpath exports the same symbols).
- `rclone(input, host?)` (the catalog element function): synchronous, pure. Without `input.outcome` it returns the plan data object; with `input.outcome` it returns the parsed `entries`/`entry`/`transfer` data object. On failure it **throws** an `Error` with static `message`, plus enumerable `code`, `retryable`, `next`. All text comes from frozen `ERROR_CATALOG`, never from user input, paths or stderr.
- `planRclone(request, host?)` -> plan object (rejects `request.outcome` with `INVALID_REQUEST`).
- `parseRcloneResult(request, outcome, host?)` -> parsed `data` (validates the same request/limits/staging rules as planning).
- `executeRclone(request, host, {runner?, signal?}?)` -> async `Promise` resolving to `{ok:true, result: data}` or `{ok:false, error: {code, retryable, next}}`. Never throws operational errors and never cleans up remote objects after failure, timeout or cancel.

## Host bindings vs caller request

Two callers layers are intentionally separated:

1. **Host bindings** (second argument `host`, trusted programmatic config):
   - `executable`: Host-chosen **absolute** rclone binary path (e.g. `C:\\tools\\rclone.exe` or `/usr/local/bin/rclone`). Relative names (`rclone` from PATH), drive-relative (`C:rclone.exe`), `.`/`..` segments, `\\?\` or `\\.\` device namespaces, ambiguous `//...` prefixes, control characters and script wrappers (`.cmd`, `.bat`, `.ps1`, `.com`, `.lnk`, `.vbs`, etc.) are rejected.
   - `remotes`: map from logical `remoteKey` to canonical rclone target `"<alias>:<basePath>"` (root target `"<alias>:"`). Alias matches `^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$`; basePath has no leading/trailing slash, no `..`, no backslashes, no control characters. Lookup uses `Object.hasOwn` (prototype keys never resolve).
   - `staging`: map from logical `stagingKey` to `{root: '<absolute dir>', readOnly?: boolean}` (or string root shorthand). Roots must be absolute Windows (`C:\\...`, UNC `\\\\server\\share\\dir`) or single-slash POSIX paths without `.`/`..`/device prefixes.
2. **Request JSON** (`request` / `input`): allowlisted keys only: `operation`, `remoteKey`, `relativePath`, `stagingKey`, `timeoutMs`, `limits`, `expect`. For single-argument/JSON envelope invocation (e.g. CLI `run` in E04) Host may inject `executable`, `remotes`, `staging` into `input` or pass them via `host` (explicit `host` fields win).

`remoteKey` and `stagingKey` must match `^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$` and must not be `__proto__`/`constructor`/`prototype`. They never contain `:`, `/`, drive letters or absolute paths. `relativePath` uses `/` separators only, must be relative (no leading/trailing `/`, no empty segments, no `\` or `:`/NTFS ADS, no `.`/`..` segments, no control characters, no leading/trailing space in a segment, no trailing `.`, no Windows reserved names such as `CON`, `NUL`, `COM1`, `LPT1` even with extensions like `CON.txt`, max 1024 chars total and 255 per segment). Internal spaces and CJK/Unicode names are allowed.

Rejected request keys: any unknown top-level key (`flags`, `args`, `extraArgs`, `command`, `shell`, `cwd`, `env`, ...) fails with `OUT_OF_SCOPE`; `stagingKey` on `probe`/`list` fails `INVALID_REQUEST`. `planRclone` rejects embedded `outcome` (`INVALID_REQUEST`).

## Operations and argv snapshots

`argv` is the **argument array after `executable`** (pass to `execFile`/`spawn`/`runner` as `runner(plan.executable, plan.argv, opts)`). `shell` is always `false`, and `--` terminates rclone flag parsing before positional paths so even a leading-dash segment cannot become a flag.

| operation | argv | local / stagingRoot | notes |
| --- | --- | --- | --- |
| `probe` | `['lsjson','--stat','--hash','--', remote]` | `null` | read-only, `--stat` single-object metadata check |
| `list` | `['lsjson','--hash','--', remote]` | `null` | read-only, non-recursive layered listing (no `-R`/`--fast-list`) |
| `pull` | `['copyto','--immutable','--max-transfer', String(maxBytes), '--', remote, local]` | `<staging.root>/<relativePath>` (separator matching root style) | requires writable staging (`readOnly:true` -> `DENIED`) |
| `put` | `['copyto','--immutable','--max-transfer', String(maxBytes), '--', local, remote]` | `<staging.root>/<relativePath>` | reads staging; read-only staging allowed |

`remote` joins `<alias>:<basePath>` and `relativePath` with `/`. `copyto` uses `--immutable` (never updates an existing differing destination; mismatch fails -> `CONFLICT`) and `--max-transfer <bytes>` (hard byte cap -> exit 8 -> `LIMIT`). Parent local directories on `pull` are created by rclone itself. Minimum rclone flag set uses long-standing flags (`lsjson --stat/--hash`, `copyto --immutable/--max-transfer`, global `--`).

Plan data keys (exact):
`operation`, `executable`, `argv`, `shell:false`, `timeoutMs` (default 30000, range 1..600000), `maxStdoutBytes` (default 4194304, range 1024..16777216), `maxStderrBytes` (65536), `limits:{maxBytes,maxEntries,maxStdoutBytes}` (`maxBytes` default 104857600 = 100 MiB, range 1..17179869184; `maxEntries` default 100, range 1..10000), `remote`, `local`, `stagingRoot`.

## Result parsing (`outcome` or `parseRcloneResult`)

`outcome` allowlisted keys: `exitCode` (required safe integer unless `aborted`/`timedOut`/`spawnCode` is given), `stdout` (string, default `''`), `stderr` (string, default `''`, used **only internally** for classification, truncated to 64 KiB and never returned), `timedOut` (bool), `aborted` (bool), `spawnCode` (string e.g. `'ENOENT'`), `outputLimit` (bool), `bytes` (non-negative safe integer from Host measurement), `sha256` (64 hex from Host streaming readback).

Parsed `data` shapes:

- `probe`: `{operation:'probe', entry}` — parses the single JSON object emitted by `lsjson --stat` (an array or invalid JSON is `PARTIAL`). Root directory stat may have `name: ''`.
- `list`: `{operation:'list', entries, total, truncated}` — parses non-recursive `lsjson` JSON array. If `total > maxEntries`, `entries` is capped to `maxEntries` and `truncated: true` (bounded metadata to narrow scope). Entries larger than `maxBytes` still appear in `list` metadata; `pull` enforces `maxBytes`.
- `pull` / `put`: `{operation, transfer: {relativePath, completed: true, hashChecked, bytes?, sha256?}}`. `copyto` exit 0 with empty stdout yields no fabricated `bytes` or hashes. `bytes` appears only when supplied by Host (checked against `maxBytes`). `hashChecked` becomes `true` and `sha256` is echoed (lowercase) **only** when `expect.sha256` was given and matched `outcome.sha256`; the package itself does not read remote/local bytes to independently verify content. Host must stream and verify SHA-256 of real readback bytes.

Each entry has exact keys:
`id` (string or `null`), `name` (single-segment string), `type` (`'file'|'dir'` from `IsDir`), `size` (safe integer; `-1` or backend value for dirs, `>=0` required for files), `modTime` (original ISO string or `null` if absent, never `now`), `hashes` (subset of `{md5, sha1, sha256}` in fixed key order, lowercase hex), `weakIdentity` (`true` when `id === null`; Host must ask user to confirm duplicate names on weak identity per WIRE).

Hash rules: `Hashes` keys map case- and hyphen-insensitively (`MD5`->`md5`, `SHA-1`/`sha1`->`sha1`, `SHA256`/`sha-256`->`sha256`) with exact hex lengths (32/40/64). Missing hashes stay missing (`hashes:{}` or fewer keys) — never invented. Unknown hash names are ignored. Malformed or conflicting known hashes fail `INTEGRITY`. An expected SHA-256 is only ever compared to `sha256` — MD5 is never substituted.

Precondition `expect` (`probe` and `pull` only; keys `id`, `size`, `modTime`, `sha256`): `size`/`modTime`/`id` mismatch -> `STALE`; `sha256` missing or mismatch (including only MD5 available) -> `INTEGRITY`. On `pull` `expect.size > maxBytes` fails early at plan time with `LIMIT`.

List collision and name safety rules: duplicate non-null `id`, duplicate `name`, or Unicode NFC + lowercase case-fold collision between names fails `CONFLICT`. Entry `Name` must be a safe single segment (no `/`, `\`, `..`, control chars, trailing dot/space, Windows reserved names) else `OUT_OF_SCOPE`. Malformed entry fields (`IsDir` non-boolean, missing/bad `Size`, bad `ModTime`, non-object `Hashes`, non-string `ID`) fail `PARTIAL`.

## Outcome / exit / stderr classification

Checked in order: `aborted` -> `CANCELLED`; `timedOut` -> `TIMEOUT`; `spawnCode` (`EACCES`/`EPERM` -> `DENIED`, else `UNCONFIGURED`); missing/non-integer `exitCode` -> `INVALID_REQUEST`; `outputLimit` or `stdout` UTF-8 bytes > `maxStdoutBytes` -> `LIMIT`; non-zero exit -> exit/stderr table; `exitCode === 0` -> parse.

Non-zero exit classification:
- Exit `8` (`--max-transfer`) or `11` (disk space) -> `LIMIT`.
- Exit `10` (`--max-duration`) -> `TIMEOUT`.
- Exit `3` or `4` -> `NOT_FOUND`. Exit `9` (`--error-on-no-transfer` semantics) -> `PARTIAL`.
- `stderr` internal regex (never returned): permission/auth (`permission denied`, `access is denied`, `forbidden`, `401`, `403`, `unauthorized`, `invalid credentials`) -> `DENIED`; integrity (`checksum`, `corrupted on transfer`, `hash(es) differ/mismatch`) -> `INTEGRITY`; `immutable` -> `CONFLICT`; config/remote section missing -> `UNCONFIGURED`.
- Exit `1` (syntax/usage or unsupported flags/version) -> `UNCONFIGURED`.
- `stderr` network patterns (`connection refused`, `connection reset`, `network is unreachable`, `no such host`, `i/o timeout`, `tls handshake timeout`, `dial tcp`) or exit `5` (temporary) -> `UNKNOWN_REMOTE` (`retryable:true`); all other non-zero exits -> `UNKNOWN_REMOTE`.

## `executeRclone` runner contract, timeout and AbortSignal

`options.runner` defaults to a built-in `child_process.spawn` runner; tests/Hosts may inject `runner(executable, argv, runOptions, context)` returning (or resolving to) an `outcome` object:

- `runOptions` = `{shell:false, windowsHide:true, timeoutMs, signal: AbortSignal, maxStdoutBytes, maxStderrBytes}`. `context` = `{operation, relativePath, local, stagingRoot, maxBytes}`.
- Default runner preflight on local paths (`pull`/`put`): rejects staging root `..` escapes, symlink/junction/reparse ancestors (`lstatSync` `isSymbolicLink()`) and non-directory intermediates with `OUT_OF_SCOPE`; missing staging root -> `UNCONFIGURED`; `put` source must exist (`NOT_FOUND`) and be a non-symlink regular file (`OUT_OF_SCOPE`); `pull` destination must **not already exist** (`CONFLICT`, client-side no-overwrite). Then spawns with `shell:false`, `stdio:['ignore','pipe','pipe']`, `windowsHide:true`, bounds stdout/stderr collection and kills child on stdout overflow or abort. Spawn `ENOENT` -> `UNCONFIGURED`.
- Timeout and cancellation are guaranteed by `executeRclone` itself via `Promise.race`, even if an injected runner hangs forever or ignores signals:
  - External `options.signal` already aborted before start: runner is never called; result `CANCELLED`.
  - External `options.signal` aborts mid-flight: internal `controller.signal` is aborted immediately and result is `CANCELLED` (remote is not cleaned up).
  - `plan.timeoutMs` timer fires: internal `controller.signal` is aborted and result is `TIMEOUT` (`retryable:true`, `next` advises probing remote state before retrying writes). A runner rejecting with `AbortError` after our timeout still classifies as `TIMEOUT`, not `CANCELLED`.
- Thrown runner errors map `code:'ENOENT'` -> `UNCONFIGURED`, `EACCES`/`EPERM` -> `DENIED`, known catalog `code` preserved, other exceptions -> `UNKNOWN_REMOTE`. All error envelopes are rebuilt from `ERROR_CATALOG` (`{code, retryable, next}` only), so raw exception messages, stderr, local paths and credentials never leak. Non-object runner return values yield `UNKNOWN_REMOTE`.

## Default limits and error catalog

Defaults (`DEFAULT_LIMITS`, frozen): `maxBytes: 104857600` (100 MiB), `maxEntries: 100`, `maxStdoutBytes: 4194304` (4 MiB); default `timeoutMs` 30000 ms.

| code | retryable | meaning / Host next step |
| --- | --- | --- |
| `UNCONFIGURED` | false | rclone binary missing (ENOENT), malformed config section, unbound `remoteKey`/`stagingKey` or missing `executable`; bind Host paths/targets |
| `DENIED` | false | write to read-only staging, OS `EACCES`/`EPERM`, permission/HTTP 401/403 stderr; pick writable staging or least-privilege access |
| `OUT_OF_SCOPE` | false | non-`probe/list/pull/put` op (incl. `sync`/`bisync`/`delete`/`purge`), free flags/unknown keys, unsafe `relativePath`/`remoteKey`/`executable`/entry name, symlink escape |
| `LIMIT` | false | `timeoutMs`/limit outside hard bounds, `max-transfer` exit 8, disk exit 11, `stdout` byte cap, `bytes > maxBytes` or `expect.size > maxBytes` |
| `PARTIAL` | true | exit 0 `lsjson` invalid/wrong JSON shape, malformed entry fields, exit 9 |
| `STALE` | true | `expect` `id`/`size`/`modTime` no longer matches probe/pull observation; re-list and refresh |
| `CONFLICT` | false | duplicate `id`/`name`, case-fold/NFC name collision, existing pull target, `--immutable` refusal |
| `INTEGRITY` | true | malformed hash metadata, expected SHA-256 missing/mismatch (MD5 never accepted), checksum error |
| `TIMEOUT` | true | timer elapsed, `timedOut` outcome or exit 10 `--max-duration`; probe remote before retrying writes |
| `UNKNOWN_REMOTE` | true | network/unclassified non-zero exit, runner transport exception or invalid runner return; run `probe`/`list` first |
| `CANCELLED` | false | caller `AbortSignal` or `aborted` outcome; no remote cleanup performed |
| `NOT_FOUND` | false | exit 3/4 missing remote directory/file, or missing local `put` source |
| `INVALID_REQUEST` | false | non-object request/outcome, wrong field type, missing required field for operation, field not applicable to operation |

## Boundaries (avoid)

No shell, no free flags, no `sync`/`bisync`/`delete`/`purge`/`move`/`rmdir`, no recursive listing (`-R`/`--fast-list`), no public sharing, no automatic download of executables, no daemon/watch mode (manual refresh only; polling off by default), no overwrite of conflicting local or remote files, no remote cleanup after cancel, no network call from planning/parsing. Not a substitute for Host approval, idempotency persistence, manifest verification (E02) or exchange state reduction (E03).
