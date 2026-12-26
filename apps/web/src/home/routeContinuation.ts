/**
 * R6 09C legacy & modern deep-link continuation helpers (pure, SSR-safe).
 *
 * Wraps `route.ts` `parseStudioRoute` without modifying `route.ts`.
 * Review-fix invariants:
 * - Explicit hash route ALWAYS beats legacy `?page=...` query (including `?page=experience`).
 * - Legacy query-only landing (`?page=experience&project=...`, `?page=evaluation&project=...`)
 *   is canonicalized once via `history.replaceState` (`canonicalizeRouteUrl`) so subsequent
 *   home/models/datasets link clicks produce matching URL hash + rendered page.
 * - Path-based run ids (`#/legacy/runs/p1/r1`, `#/runs/p1/r1`, `#/projects/p1/runs/r1`,
 *   `#/projects/p1/plans/pl/runs/r1`) are extracted as `runId` and canonicalized so both
 *   09C deep-link cards and `parseExecutionDeepLink`/`DagExecutionPanel` select the run.
 */
import {parseStudioRoute, studioHash} from "../route.ts";
import type {StudioRoute} from "../route.ts";
import {isSafeReturnTo} from "../models/route.ts";

const legacyPagesSet = new Set(["projects", "models", "data", "generation", "recipes", "runs", "evaluation", "artifacts"]);
const legacyAliasTargets: Record<string, string> = {
  datasets: "data",
  templates: "recipes",
  plans: "runs",
};

export function splitHashRoute(hash: string): {path: string; query: string} {
  const raw = typeof hash === "string" ? hash : "";
  const i = raw.indexOf("?");
  if (i < 0) return {path: raw, query: ""};
  return {path: raw.slice(0, i), query: raw.slice(i + 1)};
}

/** Merge search + hash query, keeping one best (first non-empty) value per key. */
export function mergedRouteParams(hash: string, search: string): URLSearchParams {
  const out = new URLSearchParams();
  const sources = [
    typeof search === "string" ? search.replace(/^\?/, "") : "",
    splitHashRoute(hash).query,
  ];
  for (const src of sources) {
    if (!src) continue;
    let params: URLSearchParams;
    try {
      params = new URLSearchParams(src);
    } catch {
      continue;
    }
    params.forEach((value, key) => {
      if (!key) return;
      if (!out.has(key)) out.set(key, value);
      else if (!out.get(key) && value) out.set(key, value);
    });
  }
  return out;
}

/** Effective query string ("?..." or "") visible to components reading search only. */
export function mergedLocationSearch(hash: string, search: string): string {
  const merged = mergedRouteParams(hash, search);
  const s = merged.toString();
  return s ? "?" + s : "";
}

function cleanId(value: string | null | undefined): string | null {
  if (!value || typeof value !== "string") return null;
  const v = value.trim();
  return /^[A-Za-z0-9_-]{1,128}$/.test(v) ? v : null;
}

function cleanToken(value: string | null | undefined, max = 200): string | null {
  if (!value || typeof value !== "string") return null;
  const v = value.trim();
  if (!v || v.length > max || /[\u0000-\u001f\u007f]/.test(v)) return null;
  return v;
}

function safeDecode(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

function hashPathParts(hashPath: string): string[] {
  return hashPath.replace(/^#\/?/, "").split("/").filter(Boolean).map(safeDecode);
}

function firstParam(params: URLSearchParams, keys: string[]): string | null {
  for (const k of keys) {
    const v = cleanToken(params.get(k));
    if (v) return v;
  }
  return null;
}

/** True when hash path itself names a concrete route (not just empty/unrecognized hash). */
export function hasExplicitHashPath(hash: string): boolean {
  const parts = hashPathParts(splitHashRoute(hash).path);
  if (parts.length === 0) return false;
  if (parts[0] === "projects" && parts.length >= 2) return true;
  if (parts[0] === "legacy" && parts.length >= 2 && (legacyPagesSet.has(parts[1]!) || parts[1] === "experience")) return true;
  if (legacyPagesSet.has(parts[0]!)) return true;
  if (Object.prototype.hasOwnProperty.call(legacyAliasTargets, parts[0]!)) return true;
  if (parts[0] === "experience") return true;
  return false;
}

function isExplicitExperiencePath(parts: string[]): boolean {
  return Boolean(
    parts[0] === "experience" ||
    (parts[0] === "legacy" && parts[1] === "experience") ||
    (parts[0] === "projects" && parts[2] === "experience"),
  );
}

export function isExperienceRouteIntent(hash: string, search: string): boolean {
  const parts = hashPathParts(splitHashRoute(hash).path);
  if (isExplicitExperiencePath(parts)) return true;
  // Explicit non-experience hash route takes precedence over `?page=experience` / view markers.
  if (hasExplicitHashPath(hash)) {
    const params = mergedRouteParams(hash, search);
    return parts[0] === "legacy" && parts[1] === "artifacts" && params.get("view") === "experience";
  }
  const params = mergedRouteParams(hash, search);
  return params.get("page") === "experience" || params.get("view") === "experience";
}

function queryProjectFrom(params: URLSearchParams): string | null {
  return cleanId(params.get("project"));
}

/** StudioRoute parser with hash-first precedence over `?page=` and retired alias mapping. */
export function parseStudioRouteWithLegacy(hash: string, search = ""): StudioRoute {
  const {path} = splitHashRoute(hash);
  const params = mergedRouteParams(hash, search);
  const effectiveSearch = mergedLocationSearch(hash, search);
  const parts = hashPathParts(path);
  const queryProject = queryProjectFrom(params);

  if (isExperienceRouteIntent(hash, search)) {
    const pid = parts[0] === "legacy" ? cleanId(parts[2]) : cleanId(parts[1]);
    return {page: "legacy", project: pid ?? queryProject, legacyPage: "artifacts"};
  }

  if (parts.length >= 2 && Object.prototype.hasOwnProperty.call(legacyAliasTargets, parts[0])) {
    const legacyTarget = legacyAliasTargets[parts[0]]!;
    return {
      page: "legacy",
      project: cleanId(parts[1]) ?? queryProject,
      legacyPage: legacyTarget,
    };
  }

  // `/projects/{pid}/runs/{runId}` belongs to the modern run/plan workbench, never legacy projects.
  if (parts[0] === "projects" && parts[2] === "runs" && parts[3]) {
    return {page: "plans", project: cleanId(parts[1]), legacyPage: "runs"};
  }

  // Strip competing `page` from effective search when hash path is explicit so parseStudioRoute
  // fallback can never override an explicit hash route.
  let searchForParser = effectiveSearch;
  if (hasExplicitHashPath(hash)) {
    const sp = new URLSearchParams(effectiveSearch.replace(/^\?/, ""));
    sp.delete("page");
    const s = sp.toString();
    searchForParser = s ? "?" + s : "";
  }
  return parseStudioRoute(path, searchForParser);
}

function extractRunIdFromPath(parts: string[]): string | null {
  if (parts[0] === "legacy" && parts[1] === "runs") {
    // #/legacy/runs/{pid}/{runId} or #/legacy/runs/{pid}/runs/{runId}
    if (parts[3] === "runs" && parts[4]) return cleanToken(parts[4]);
    if (parts[3] && !["plan", "plans", "runs", "tasks", "attempt"].includes(parts[3])) return cleanToken(parts[3]);
    return null;
  }
  if (parts[0] === "runs") {
    // #/runs/{pid}/{runId} or #/runs/{pid}/runs/{runId}
    if (parts[2] === "runs" && parts[3]) return cleanToken(parts[3]);
    if (parts[2] && !["plan", "plans", "runs", "tasks", "attempt"].includes(parts[2])) return cleanToken(parts[2]);
    return null;
  }
  if (parts[0] === "projects") {
    if (parts[2] === "runs" && parts[3]) return cleanToken(parts[3]);
    if (parts[2] === "plans") {
      const ri = parts.indexOf("runs", 3);
      if (ri >= 0 && parts[ri + 1]) return cleanToken(parts[ri + 1]);
    }
  }
  return null;
}

function extractPlanIdFromPath(parts: string[]): string | null {
  if (parts[0] === "projects" && parts[2] === "plans" && parts[3] && parts[3] !== "runs") {
    if (!["plan", "plans", "tasks", "attempt"].includes(parts[3])) return cleanToken(parts[3]);
  }
  const i = parts.findIndex((s, idx) => idx > 0 && (s === "plan" || s === "plans"));
  if (i >= 0 && parts[i + 1]) return cleanToken(parts[i + 1]);
  return null;
}

function extractTaskIdFromPath(parts: string[]): string | null {
  const i = parts.indexOf("tasks");
  return i >= 0 && parts[i + 1] ? cleanToken(parts[i + 1]) : null;
}

export type DeepLinkContext = {
  hash: string;
  search: string;
  mergedSearch: string;
  route: StudioRoute;
  pathParts: string[];
  projectId: string | null;
  planId: string | null;
  planDigest: string | null;
  revision: number | null;
  runId: string | null;
  taskId: string | null;
  attempt: number | null;
  datasetId: string | null;
  modelId: string | null;
  role: string | null;
  evalId: string | null;
  viewScope: "global" | "plan" | null;
  returnTo: string | null;
  experienceIntent: boolean;
  hasExplicitObject: boolean;
};

/** Extract preserved project/object/filter/returnTo context from any legacy or modern URL. */
export function extractDeepLinkContext(hash: string, search = ""): DeepLinkContext {
  const {path} = splitHashRoute(hash);
  const pathParts = hashPathParts(path);
  const params = mergedRouteParams(hash, search);
  const route = parseStudioRouteWithLegacy(hash, search);

  const projectFromPath =
    (pathParts[0] === "projects" ? cleanId(pathParts[1]) : null) ??
    (pathParts[0] === "legacy" ? cleanId(pathParts[2]) : null) ??
    (pathParts[0] === "runs" ? cleanId(pathParts[1]) : null) ??
    (pathParts.length >= 2 && !["projects", "legacy"].includes(pathParts[0]) && legacyPagesSet.has(pathParts[0]) ? cleanId(pathParts[1]) : null);

  const modelPathId = pathParts[0] === "projects" && pathParts[2] === "models" && pathParts.length >= 4
    ? cleanToken(pathParts[3], 512) : null;
  const datasetPathId = pathParts[0] === "projects" && pathParts[2] === "datasets" && pathParts.length >= 4
    ? cleanToken(pathParts[3], 200) : null;

  let attempt: number | null = null;
  const rawAttempt = params.get("attempt");
  if (rawAttempt && /^[1-9]\d*$/.test(rawAttempt)) {
    const n = Number(rawAttempt);
    if (Number.isSafeInteger(n)) attempt = n;
  }

  const returnToRaw = params.get("returnTo");
  const returnTo = returnToRaw && isSafeReturnTo(returnToRaw) ? returnToRaw : null;
  const vs = params.get("view_scope");
  const viewScope = vs === "plan" ? "plan" : vs === "global" ? "global" : null;

  const planId = firstParam(params, ["planId", "plan_id", "plan"]) ?? extractPlanIdFromPath(pathParts);
  const runId = firstParam(params, ["runId", "run_id", "run"]) ?? extractRunIdFromPath(pathParts);
  const taskId = firstParam(params, ["taskId", "task_id", "task"]) ?? extractTaskIdFromPath(pathParts);
  const datasetId = datasetPathId ?? firstParam(params, ["version_id", "dataset_id", "datasetId"]);
  const modelId = modelPathId ?? firstParam(params, ["model_id", "modelId"]);
  const role = cleanToken(params.get("role"), 40);
  const evalId = cleanToken(params.get("eval_id"), 160);

  let revision: number | null = null;
  const rawRevision = params.get("revision");
  if (rawRevision && /^[1-9]\d*$/.test(rawRevision)) {
    const n = Number(rawRevision);
    if (Number.isSafeInteger(n)) revision = n;
  }
  const planDigest = cleanToken(params.get("plan_digest"), 64);

  return {
    hash: path,
    search: typeof search === "string" ? search : "",
    mergedSearch: mergedLocationSearch(hash, search),
    route,
    pathParts,
    projectId: projectFromPath ?? route.project ?? queryProjectFrom(params),
    planId,
    planDigest,
    revision,
    runId,
    taskId,
    attempt,
    datasetId,
    modelId,
    role,
    evalId,
    viewScope,
    returnTo,
    experienceIntent: isExperienceRouteIntent(hash, search),
    hasExplicitObject: Boolean(planId || runId || taskId || datasetId || modelPathId || evalId),
  };
}

/**
 * True only when hash path itself explicitly carries project segment equal to `pid`
 * (e.g. `#/legacy/runs/{pid}`, `#/projects/{pid}/home`, `#runs/{pid}`).
 * Query `?project=` alone does NOT make this true.
 */
export function hashPathHasProject(hashOrPath: string, pid: string | null | undefined): boolean {
  if (!pid) return false;
  const parts = hashPathParts(splitHashRoute(hashOrPath).path);
  if (parts.length === 0) return false;
  if (parts[0] === "projects") return cleanId(parts[1]) === pid;
  if (parts[0] === "legacy") return parts.length >= 3 && parts[1] !== "experience" && cleanId(parts[2]) === pid;
  if (parts[0] === "experience") return parts.length >= 2 && cleanId(parts[1]) === pid;
  if (legacyPagesSet.has(parts[0]!) || Object.prototype.hasOwnProperty.call(legacyAliasTargets, parts[0]!)) {
    return parts.length >= 2 && cleanId(parts[1]) === pid;
  }
  return false;
}

/**
 * Compute canonical relative URL (`search + hash`, ready to append to `pathname`) for
 * one-shot landing normalization via `history.replaceState`.
 * Returns `null` when URL is already canonical (no history mutation, no loop).
 * Project rule: query `project` is removed ONLY when canonical hash path already carries
 * the same project segment; when hash lacks a pid segment (`#/legacy/runs`, `#runs`,
 * `#/legacy/evaluation`), canonical hash is written back via `studioHash(route)` so an
 * explicit project never gets dropped on SPA jump or subsequent reload.
 */
export function canonicalizeRouteUrl(hash: string, search: string): string | null {
  const originalHash = typeof hash === "string" ? hash : "";
  const originalSearch = typeof search === "string" ? search : "";
  const {path, query} = splitHashRoute(originalHash);
  const parts = hashPathParts(path);
  const params = mergedRouteParams(originalHash, originalSearch);
  const route = parseStudioRouteWithLegacy(originalHash, originalSearch);

  const hadPageSelector = params.has("page") || params.has("project");
  let baseHash = originalHash;
  let replaceHash = false;
  let keepExperienceMarker = false;

  if (isExperienceRouteIntent(originalHash, originalSearch)) {
    baseHash = studioHash({page: "legacy", project: route.project, legacyPage: "artifacts"});
    replaceHash = true;
    keepExperienceMarker = true;
  } else if (parts[0] === "projects" && parts[2] === "runs" && parts[3]) {
    baseHash = `#/projects/${encodeURIComponent(parts[1]!)}/plans/runs/${encodeURIComponent(parts[3])}`;
    replaceHash = true;
  } else if (parts[0] === "legacy" && parts[1] === "runs" && parts.length === 4 && parts[3] !== "runs") {
    baseHash = `#/legacy/runs/${encodeURIComponent(parts[2]!)}/runs/${encodeURIComponent(parts[3]!)}`;
    replaceHash = true;
  } else if (parts[0] === "runs" && parts.length === 3 && parts[2] !== "runs" && cleanId(parts[1])) {
    baseHash = `#/runs/${encodeURIComponent(parts[1]!)}/runs/${encodeURIComponent(parts[2]!)}`;
    replaceHash = true;
  }

  const routeProject = route.project ?? null;
  if (routeProject && !hashPathHasProject(baseHash, routeProject)) {
    // Hash lacks a matching pid segment: write canonical hash embedding route.project.
    baseHash = studioHash(route);
    replaceHash = true;
  } else if (hadPageSelector && !hasExplicitHashPath(originalHash)) {
    baseHash = studioHash(route);
    replaceHash = true;
  }

  const staleViewMarker = params.get("view") === "experience" && !(route.page === "legacy" && route.legacyPage === "artifacts");
  if (!hadPageSelector && !replaceHash && !staleViewMarker) return null;

  const basePathHasSameProject = Boolean(routeProject && hashPathHasProject(baseHash, routeProject));
  const out = new URLSearchParams();
  // Preserve all meaningful filter/object params; drop `project` from query ONLY when the
  // canonical hash path already carries the same project id.
  mergedRouteParams(originalHash, originalSearch).forEach((value, key) => {
    if (key === "page") return;
    if (key === "project" && basePathHasSameProject) return;
    if (key === "view" && value === "experience" && !keepExperienceMarker) return;
    out.set(key, value);
  });
  if (keepExperienceMarker) out.set("view", "experience");

  // Keep hash query in hash when present (e.g. model detail hashRoute); otherwise outer search.
  if (!replaceHash && query) {
    const bp = splitHashRoute(baseHash);
    const qs = out.toString();
    baseHash = bp.path + (qs ? "?" + qs : "");
    const targetSearch = "";
    if (targetSearch + baseHash === originalSearch + originalHash) return null;
    return targetSearch + baseHash;
  }

  const qs = out.toString();
  const targetSearch = qs ? "?" + qs : "";
  if (targetSearch + baseHash === originalSearch + originalHash) return null;
  return targetSearch + baseHash;
}
