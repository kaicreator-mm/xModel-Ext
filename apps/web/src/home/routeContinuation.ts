/**
 * R6 09C legacy & modern deep-link continuation helpers (pure, SSR-safe).
 *
 * Wraps `route.ts` `parseStudioRoute` without modifying `route.ts`:
 * - Splits hash query (`#/legacy/runs/p1?runId=...`, `#runs?project=...`) so it never
 *   corrupts path segments or project IDs.
 * - Merges outer `window.location.search` and hash query so object/filter params
 *   (`run_id`, `plan_id`, `version_id`, `eval_id`, `role`, `returnTo`) are preserved
 *   regardless of which side of `#` an old link placed them on.
 * - Maps retired aliases (`#/datasets/p1`, `#/templates/p1`, `#/plans/p1`,
 *   `?page=experience`, `#/projects/p1/experience`, `#/legacy/experience/p1`) to real,
 *   mounted routes rather than dead pages or silent home fallbacks.
 */
import {parseStudioRoute} from "../route.ts";
import type {StudioRoute} from "../route.ts";
import {isSafeReturnTo} from "../models/route.ts";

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

export function isExperienceRouteIntent(hash: string, search: string): boolean {
  const {path} = splitHashRoute(hash);
  const parts = hashPathParts(path);
  if (parts[0] === "experience" || (parts[0] === "legacy" && parts[1] === "experience")) return true;
  if (parts[0] === "projects" && parts[2] === "experience") return true;
  if (parts.length === 1 && parts[0] === "experience") return true;
  const params = mergedRouteParams(hash, search);
  return params.get("page") === "experience";
}

/** StudioRoute parser resilient to hash queries and retired route aliases. */
export function parseStudioRouteWithLegacy(hash: string, search = ""): StudioRoute {
  const {path} = splitHashRoute(hash);
  const params = mergedRouteParams(hash, search);
  const effectiveSearch = mergedLocationSearch(hash, search);
  const parts = hashPathParts(path);
  const queryProject = cleanId(params.get("project"));

  // Retired modern-name 2-segment hash links -> legacy tool pages that exist.
  if (parts.length >= 2 && Object.prototype.hasOwnProperty.call(legacyAliasTargets, parts[0])) {
    const legacyTarget = legacyAliasTargets[parts[0]]!;
    return {
      page: "legacy",
      project: cleanId(parts[1]) ?? queryProject,
      legacyPage: legacyTarget,
    };
  }

  if (isExperienceRouteIntent(hash, search)) {
    const pid = parts[0] === "legacy" ? cleanId(parts[2]) : cleanId(parts[1]);
    return {page: "legacy", project: pid ?? queryProject, legacyPage: "artifacts"};
  }

  return parseStudioRoute(path, effectiveSearch);
}

export type DeepLinkContext = {
  hash: string;
  search: string;
  mergedSearch: string;
  route: StudioRoute;
  pathParts: string[];
  projectId: string | null;
  planId: string | null;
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
    (pathParts.length >= 2 && !["projects", "legacy"].includes(pathParts[0]) ? cleanId(pathParts[1]) : null);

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

  const planId = firstParam(params, ["planId", "plan_id", "plan"]);
  const runId = firstParam(params, ["runId", "run_id", "run"]);
  const taskId = firstParam(params, ["taskId", "task_id", "task"]);
  const datasetId = datasetPathId ?? firstParam(params, ["version_id", "dataset_id", "datasetId"]);
  const modelId = modelPathId ?? firstParam(params, ["model_id", "modelId"]);
  const role = cleanToken(params.get("role"), 40);
  const evalId = cleanToken(params.get("eval_id"), 160);

  return {
    hash: path,
    search: typeof search === "string" ? search : "",
    mergedSearch: mergedLocationSearch(hash, search),
    route,
    pathParts,
    projectId: projectFromPath ?? route.project ?? queryProjectFrom(params),
    planId,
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

function queryProjectFrom(params: URLSearchParams): string | null {
  return cleanId(params.get("project"));
}
