// R6 03B controlled Node 24 JSON bridge for pinned @kaicreator/de-exchange.
//
// Protocol (one request on stdin, one response on stdout, exit code 0):
//   request  = {schema: "xmodel.r6.exchange-bridge.v1", op, ...}
//   response = {schema: "xmodel.r6.exchange-bridge.response.v1", ok: true, result}
//           or {schema: "xmodel.r6.exchange-bridge.response.v1", ok: false, error: {code, retryable, next, message}}
//
// Boundaries:
// - Uses ONLY vendored/pinned de-exchange index.mjs (rclone plan/parse/execute).
// - Never executes instructions from README, manifest or model output.
// - Never uses a shell. Real rclone spawn is disabled unless the trusted Host
//   explicitly passes options.allow_real_spawn === true; fake runner scripts
//   never spawn processes at all.
// - Errors are rebuilt from frozen static catalogs so stderr, paths and
//   credentials never leak into responses.
import {createHash} from 'node:crypto'
import {existsSync, readFileSync, realpathSync, statSync} from 'node:fs'
import {fileURLToPath, pathToFileURL} from 'node:url'
import nodePath from 'node:path'

const REQUEST_SCHEMA = 'xmodel.r6.exchange-bridge.v1'
const RESPONSE_SCHEMA = 'xmodel.r6.exchange-bridge.response.v1'
const MAX_STDIN_BYTES = 4 * 1024 * 1024
const BRIDGE_DIR = nodePath.dirname(fileURLToPath(import.meta.url))
const DEFAULT_VENDOR_DIR = nodePath.join(BRIDGE_DIR, 'vendor')
const PIN_COMMIT = 'eb6610ed0610a1f6faf5e6b8c85e3e66b8c53747'

const ENTRY = (message, retryable, next) => Object.freeze({message, retryable, next})
const BRIDGE_ERRORS = Object.freeze({
  INVALID_REQUEST: ENTRY('Invalid exchange bridge request', false,
    'Send a single JSON envelope with the documented schema and operation'),
  PROTOCOL_LIMIT: ENTRY('Exchange bridge input or output exceeded the configured limit', false,
    'Split the request into smaller bounded batches'),
  NODE_VERSION_UNSUPPORTED: ENTRY('Node 24 or newer is required for the exchange bridge', false,
    'Run the bridge with Node >= 24'),
  PIN_MISSING: ENTRY('Pinned de-exchange manifest pin.json is missing', false,
    'Provide the pinned vendored de-exchange snapshot with pin.json'),
  PIN_MISMATCH: ENTRY('Pinned de-exchange file SHA-256 differs from pin.json', false,
    'Restore the exact pinned de-exchange snapshot; do not silently upgrade'),
  EXPORT_MISSING: ENTRY('Pinned de-exchange index.mjs does not export required rclone functions', false,
    'Check the pinned package index.mjs export surface before calling plan or parse'),
  DE_EXCHANGE_LOAD_FAILED: ENTRY('Unable to load the pinned de-exchange module', false,
    'Verify de_exchange_dir points to a readable package containing index.mjs'),
  REAL_SPAWN_DISABLED: ENTRY('Real rclone process execution is disabled for this bridge call', false,
    'Use folder handoff, provide a fake runnerScript, or explicitly enable Host allow_real_spawn'),
  OUTCOME_REQUIRED: ENTRY('parse operation requires an outcome object', false,
    'Pass the rclone process outcome {exitCode, stdout, stderr} to parse'),
  INVALID_BATCH: ENTRY('Batch request must contain 1..200 bounded steps', false,
    'Reduce steps to a bounded non-empty array')
})

const PROTO_KEYS = new Set(['__proto__', 'constructor', 'prototype'])
const plainObject = value => value !== null && typeof value === 'object' && !Array.isArray(value) &&
  (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null)

const checkObject = (obj, allowed, required = []) => {
  if (!plainObject(obj)) throw bridgeFail('INVALID_REQUEST')
  for (const key of Object.keys(obj)) {
    if (PROTO_KEYS.has(key) || !allowed.includes(key)) throw bridgeFail('INVALID_REQUEST')
  }
  for (const key of required) if (!Object.hasOwn(obj, key)) throw bridgeFail('INVALID_REQUEST')
  return obj
}

function bridgeFail(code, extra) {
  const spec = Object.hasOwn(BRIDGE_ERRORS, code) ? BRIDGE_ERRORS[code] : BRIDGE_ERRORS.INVALID_REQUEST
  const err = new Error(spec.message)
  err.bridgeCode = code in BRIDGE_ERRORS ? code : 'INVALID_REQUEST'
  if (extra !== undefined) err.bridgeExtra = extra
  return err
}

const sha256Hex = bytes => createHash('sha256').update(bytes).digest('hex')

const isAbsolutePath = p => typeof p === 'string' && (nodePath.isAbsolute(p) || /^[A-Za-z]:[\\/]/.test(p))

function verifyPinnedDirectory(dirRaw) {
  if (!isAbsolutePath(dirRaw)) throw bridgeFail('PIN_MISSING')
  let dir
  try {
    dir = realpathSync(dirRaw)
    if (!statSync(dir).isDirectory()) throw bridgeFail('PIN_MISSING')
  } catch (err) {
    if (err && err.bridgeCode) throw err
    throw bridgeFail('PIN_MISSING')
  }
  const pinPath = nodePath.join(dir, 'pin.json')
  if (!existsSync(pinPath)) throw bridgeFail('PIN_MISSING')
  let pin
  try {
    pin = JSON.parse(readFileSync(pinPath, 'utf8'))
  } catch {
    throw bridgeFail('PIN_MISMATCH')
  }
  if (!plainObject(pin) || pin.schema !== 'xmodel.r6.vendored-element.v1' || !plainObject(pin.files)) {
    throw bridgeFail('PIN_MISMATCH')
  }
  for (const name of ['index.mjs', 'rclone.mjs']) {
    if (!Object.hasOwn(pin.files, name) || !plainObject(pin.files[name])) throw bridgeFail('PIN_MISMATCH')
    const expected = pin.files[name].sha256
    if (typeof expected !== 'string' || !/^[0-9a-f]{64}$/.test(expected)) throw bridgeFail('PIN_MISMATCH')
    let actual
    try {
      actual = sha256Hex(readFileSync(nodePath.join(dir, name)))
    } catch {
      throw bridgeFail('PIN_MISMATCH')
    }
    if (actual !== expected) throw bridgeFail('PIN_MISMATCH', {file: name})
  }
  return {dir, commit: typeof pin.commit === 'string' ? pin.commit : null, pinVerified: true}
}

async function loadDeExchange(deExchangeDir) {
  const pinned = verifyPinnedDirectory(deExchangeDir || DEFAULT_VENDOR_DIR)
  const nodeMajor = Number(process.versions.node.split('.')[0])
  if (!Number.isSafeInteger(nodeMajor) || nodeMajor < 24) throw bridgeFail('NODE_VERSION_UNSUPPORTED')
  let mod
  try {
    mod = await import(pathToFileURL(nodePath.join(pinned.dir, 'index.mjs')).href)
  } catch {
    throw bridgeFail('DE_EXCHANGE_LOAD_FAILED')
  }
  const required = ['planRclone', 'parseRcloneResult', 'executeRclone']
  const missing = required.filter(name => typeof mod[name] !== 'function')
  if (missing.length > 0) throw bridgeFail('EXPORT_MISSING', {missing_exports: missing})
  const errorCatalog = mod.ERROR_CATALOG && typeof mod.ERROR_CATALOG === 'object' ? mod.ERROR_CATALOG : {}
  return {mod, pinned, nodeMajor, errorCatalog}
}

function normalizeError(err, catalog) {
  const rawCode = err && typeof err.code === 'string' ? err.code : null
  if (rawCode && Object.hasOwn(catalog, rawCode)) {
    const spec = catalog[rawCode]
    return {
      code: rawCode,
      retryable: Boolean(spec.retryable),
      next: String(spec.next),
      message: String(spec.message)
    }
  }
  const bcode = err && typeof err.bridgeCode === 'string' && Object.hasOwn(BRIDGE_ERRORS, err.bridgeCode)
    ? err.bridgeCode : 'INVALID_REQUEST'
  const spec = BRIDGE_ERRORS[bcode]
  const out = {code: bcode, retryable: spec.retryable, next: spec.next, message: spec.message}
  if (err && plainObject(err.bridgeExtra)) {
    const safeExtra = {}
    for (const [k, v] of Object.entries(err.bridgeExtra)) {
      if (k === 'file' && typeof v === 'string' && /^[A-Za-z0-9_.-]{1,64}$/.test(v)) safeExtra.file = v
      if (k === 'missing_exports' && Array.isArray(v)) {
        safeExtra.missing_exports = v.filter(x => typeof x === 'string' && /^[A-Za-z0-9_]{1,64}$/.test(x))
      }
    }
    if (Object.keys(safeExtra).length > 0) out.details = safeExtra
  }
  return out
}

function makeFakeRunner(script) {
  const spec = plainObject(script) ? script : {}
  const responses = Array.isArray(spec.responses) ? spec.responses.slice(0, 200) : []
  const defaultOutcome = plainObject(spec.defaultOutcome) ? spec.defaultOutcome : {exitCode: 0, stdout: '', stderr: ''}
  return async (executable, argv, runOptions, context) => {
    for (const entry of responses) {
      if (!plainObject(entry)) continue
      const m = plainObject(entry.match) ? entry.match : {}
      if (m.operation !== undefined && (!context || context.operation !== m.operation)) continue
      if (m.relativePathSuffix !== undefined &&
          (!context || typeof context.relativePath !== 'string' || !context.relativePath.endsWith(String(m.relativePathSuffix)))) continue
      if (m.argvIncludes !== undefined) {
        const needle = String(m.argvIncludes)
        if (!Array.isArray(argv) || !argv.some(a => String(a).includes(needle))) continue
      }
      if (plainObject(entry.outcome)) {
        if (entry.delayMs !== undefined && Number(entry.delayMs) > 0) {
          const delay = Math.min(Number(entry.delayMs), 5000)
          await new Promise(resolve => {
            let done = false
            const finish = () => { if (!done) { done = true; resolve(undefined) } }
            const timer = setTimeout(() => {
              if (runOptions && runOptions.signal) runOptions.signal.removeEventListener('abort', onAbort)
              finish()
            }, delay)
            const onAbort = () => { clearTimeout(timer); finish() }
            if (runOptions && runOptions.signal) {
              if (runOptions.signal.aborted) { clearTimeout(timer); finish(); return }
              runOptions.signal.addEventListener('abort', onAbort, {once: true})
            }
          })
        }
        return {...entry.outcome}
      }
    }
    return {...defaultOutcome}
  }
}

function executableLooksBound(exe) {
  if (!isAbsolutePath(exe) || /[\x00-\x1f]/.test(exe)) return false
  return !/\.(cmd|bat|ps1|sh|com|lnk|py|js)$/i.test(exe)
}

function capabilitiesPayload(ctx, inputHost) {
  const host = plainObject(inputHost) ? inputHost : {}
  const exe = typeof host.executable === 'string' ? host.executable : null
  const remotes = plainObject(host.remotes) ? host.remotes : {}
  const staging = plainObject(host.staging) ? host.staging : {}
  const remoteKeys = Object.keys(remotes).filter(k => Object.hasOwn(remotes, k)).sort()
  const stagingKeys = Object.keys(staging).filter(k => Object.hasOwn(staging, k)).sort()
  const exeBound = exe !== null && executableLooksBound(exe)
  const binaryExists = exeBound ? existsSync(exe) : false
  const assumeAvailable = host.assume_available === true
  const remoteSyncAvailable = Boolean(assumeAvailable || (exeBound && binaryExists && remoteKeys.length > 0))
  return {
    node_version: process.versions.node,
    node_major: ctx.nodeMajor,
    de_exchange_commit: ctx.pinned.commit || PIN_COMMIT,
    pin_commit_expected: PIN_COMMIT,
    pin_verified: ctx.pinned.pinVerified,
    index_exports: Object.keys(ctx.mod).sort(),
    rclone_exports: ['rclone', 'planRclone', 'parseRcloneResult', 'executeRclone', 'ERROR_CATALOG', 'DEFAULT_LIMITS']
      .filter(name => Object.hasOwn(ctx.mod, name)),
    operations: ['probe', 'list', 'pull', 'put'],
    default_limits: ctx.mod.DEFAULT_LIMITS || null,
    host_rclone: {
      executable_configured: exeBound,
      binary_exists: binaryExists,
      remote_keys: remoteKeys,
      staging_keys: stagingKeys,
      remote_sync_available: remoteSyncAvailable,
      transport_fallback: remoteSyncAvailable ? null : 'FOLDER',
      remote_sync_state_when_folder: remoteSyncAvailable ? null : 'NOT_SYNCED_NO_RCLONE'
    }
  }
}

async function runStep(ctx, body) {
  const op = body.op
  const request = body.request
  const host = plainObject(body.host) ? body.host : undefined
  if (op === 'capabilities') return capabilitiesPayload(ctx, body.host)
  if (op === 'plan') return ctx.mod.planRclone(request, host)
  if (op === 'parse') {
    if (!plainObject(body.outcome)) throw bridgeFail('OUTCOME_REQUIRED')
    return ctx.mod.parseRcloneResult(request, body.outcome, host)
  }
  if (op === 'execute') {
    const options = plainObject(body.options) ? body.options : {}
    if (body.runnerScript !== undefined) {
      const runner = makeFakeRunner(body.runnerScript)
      return await ctx.mod.executeRclone(request, host, {runner})
    }
    if (options.allow_real_spawn === true) {
      return await ctx.mod.executeRclone(request, host, {})
    }
    throw bridgeFail('REAL_SPAWN_DISABLED')
  }
  throw bridgeFail('INVALID_REQUEST')
}

async function handleEnvelope(raw) {
  let input
  let catalog = {}
  try {
    input = JSON.parse(raw)
  } catch {
    return {schema: RESPONSE_SCHEMA, ok: false, error: normalizeError(bridgeFail('INVALID_REQUEST'), {})}
  }
  try {
    checkObject(input, ['schema', 'op', 'request', 'host', 'outcome', 'runnerScript', 'options', 'de_exchange_dir', 'steps'],
      ['schema', 'op'])
    if (input.schema !== REQUEST_SCHEMA) throw bridgeFail('INVALID_REQUEST')
    const ctx = await loadDeExchange(input.de_exchange_dir)
    catalog = ctx.errorCatalog
    let result
    if (input.op === 'batch') {
      checkObject(input, ['schema', 'op', 'host', 'de_exchange_dir', 'steps'], ['schema', 'op', 'steps'])
      if (!Array.isArray(input.steps) || input.steps.length < 1 || input.steps.length > 200) {
        throw bridgeFail('INVALID_BATCH')
      }
      const results = []
      for (let i = 0; i < input.steps.length; i += 1) {
        const step = input.steps[i]
        try {
          checkObject(step, ['id', 'op', 'request', 'host', 'outcome', 'runnerScript', 'options'],
            ['op'])
          if (step.op === 'batch') throw bridgeFail('INVALID_REQUEST')
          const value = await runStep(ctx, {...step, host: step.host !== undefined ? step.host : input.host})
          results.push({id: plainObject(step) && typeof step.id === 'string' ? step.id.slice(0, 128) : String(i),
            ok: true, result: value})
        } catch (err) {
          results.push({
            id: plainObject(step) && typeof step.id === 'string' ? step.id.slice(0, 128) : String(i),
            ok: false,
            error: normalizeError(err, ctx.errorCatalog)
          })
        }
      }
      result = {results}
    } else {
      result = await runStep(ctx, input)
    }
    const out = {schema: RESPONSE_SCHEMA, ok: true, result}
    if (Buffer.byteLength(JSON.stringify(out), 'utf8') > MAX_STDIN_BYTES * 4) throw bridgeFail('PROTOCOL_LIMIT')
    return out
  } catch (err) {
    return {schema: RESPONSE_SCHEMA, ok: false, error: normalizeError(err, catalog)}
  }
}

async function readStdinBounded() {
  const chunks = []
  let total = 0
  for await (const chunk of process.stdin) {
    total += chunk.length
    if (total > MAX_STDIN_BYTES) throw bridgeFail('PROTOCOL_LIMIT')
    chunks.push(chunk)
  }
  return Buffer.concat(chunks).toString('utf8')
}

async function main() {
  let out
  try {
    const raw = await readStdinBounded()
    out = await handleEnvelope(raw)
  } catch (err) {
    out = {schema: RESPONSE_SCHEMA, ok: false, error: normalizeError(err, {})}
  }
  process.stdout.write(JSON.stringify(out) + '\n', () => {
    process.exit(0)
  })
}

main()
