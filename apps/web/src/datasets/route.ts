/**
 * R6 03A dataset deep-link routes.
 *
 * Hash-only deep links compatible with route.ts parseStudioRoute and App's
 * hashchange listener WITHOUT modifying route.ts:
 *   #/projects/{encProject}/datasets                      -> list + import
 *   #/projects/{encProject}/datasets/{encId}[?revision=N&file=f...]
 * Because the id is a 4th path segment, parseStudioRoute keeps page="datasets".
 * A refresh (deep link) re-reads the exact revision; a missing or mismatched
 * revision is surfaced as an error, never silently replaced by "latest".
 */

import {DATASET_FILE_ID_RE, DATASET_ID_RE} from "./model.ts";

export interface DatasetDetailRouteInput {
  projectId: string;
  id: string;
  revision?: number | null;
  fileId?: string | null;
}

export interface DatasetDetailRoute {
  projectId: string;
  id: string;
  revision: number | null;
  fileId: string | null;
}

export function rfc3986Encode(value: string): string {
  return encodeURIComponent(value).replace(/[!'()*]/g, ch => "%" + ch.charCodeAt(0).toString(16).toUpperCase());
}

function validProjectId(pid: unknown): pid is string {
  return typeof pid === "string" && pid.length > 0 && pid.length <= 128 && pid.trim() === pid &&
    !pid.includes("/") && !pid.includes("\\");
}

export function datasetListHash(projectId: string): string {
  if (!validProjectId(projectId)) throw new Error("datasetListHash: invalid projectId");
  return `#/projects/${rfc3986Encode(projectId)}/datasets`;
}

export function datasetDetailHash(input: DatasetDetailRouteInput): string {
  if (!validProjectId(input.projectId)) throw new Error("datasetDetailHash: invalid projectId");
  if (typeof input.id !== "string" || !DATASET_ID_RE.test(input.id)) throw new Error("datasetDetailHash: invalid dataset id");
  if (input.revision !== undefined && input.revision !== null &&
      (typeof input.revision !== "number" || !Number.isInteger(input.revision) || input.revision < 1)) {
    throw new Error("datasetDetailHash: revision must be a positive integer");
  }
  if (input.fileId !== undefined && input.fileId !== null &&
      (typeof input.fileId !== "string" || !DATASET_FILE_ID_RE.test(input.fileId))) {
    throw new Error("datasetDetailHash: invalid file id");
  }
  const params: Array<[string, string]> = [];
  if (input.revision !== undefined && input.revision !== null) params.push(["revision", String(input.revision)]);
  if (input.fileId) params.push(["file", input.fileId]);
  let href = `#/projects/${rfc3986Encode(input.projectId)}/datasets/${rfc3986Encode(input.id)}`;
  if (params.length) href += "?" + params.map(([k, v]) => `${rfc3986Encode(k)}=${rfc3986Encode(v)}`).join("&");
  return href;
}

function safeDecode(segment: string): string | null {
  try {
    const decoded = decodeURIComponent(segment);
    return !decoded || decoded.includes("\x00") ? null : decoded;
  } catch {
    return null;
  }
}

export function parseDatasetDetailRoute(hash: string | null | undefined): DatasetDetailRoute | null {
  if (typeof hash !== "string" || !hash) return null;
  const raw = hash.startsWith("#") ? hash.slice(1) : hash;
  const qIdx = raw.indexOf("?");
  const pathOnly = qIdx >= 0 ? raw.slice(0, qIdx) : raw;
  const queryStr = qIdx >= 0 ? raw.slice(qIdx + 1) : "";
  const parts = pathOnly.replace(/^\/+/, "").split("/");
  if (parts.length !== 4) return null;
  if (parts[0] !== "projects" || parts[2] !== "datasets") return null;
  const projectId = safeDecode(parts[1]);
  const id = safeDecode(parts[3]);
  if (!projectId || !validProjectId(projectId) || !id || !DATASET_ID_RE.test(id)) return null;
  let params: URLSearchParams;
  try {
    params = new URLSearchParams(queryStr);
  } catch {
    return null;
  }
  const revRaw = params.get("revision");
  let revision: number | null = null;
  if (revRaw !== null) {
    if (!/^[1-9]\d*$/.test(revRaw)) return null;
    const n = Number(revRaw);
    if (!Number.isSafeInteger(n) || n < 1) return null;
    revision = n;
  }
  const fileRaw = params.get("file");
  let fileId: string | null = null;
  if (fileRaw !== null) {
    if (!DATASET_FILE_ID_RE.test(fileRaw)) return null;
    fileId = fileRaw;
  }
  return {projectId, id, revision, fileId};
}

/**
 * Resolves what the page should show for a hash route. A deep link naming a
 * different project than the one App selected is rejected (not re-pointed).
 */
export type DatasetRouteResolution =
  | {ok: true; view: "list"}
  | {ok: true; view: "detail"; query: {id: string; revision: number | null; fileId: string | null}; href: string}
  | {ok: false; error: string};

export function resolveDatasetRoute(projectId: string, hashRoute: string | null | undefined): DatasetRouteResolution {
  if (!hashRoute) return {ok: true, view: "list"};
  const route = parseDatasetDetailRoute(hashRoute);
  if (!route) return {ok: true, view: "list"};
  if (route.projectId !== projectId) {
    return {ok: false, error: "数据集深链指向其他项目，已拒绝跨项目展示；请从该项目打开或返回数据集列表"};
  }
  return {
    ok: true, view: "detail",
    query: {id: route.id, revision: route.revision, fileId: route.fileId},
    href: datasetDetailHash({projectId: route.projectId, id: route.id, revision: route.revision, fileId: route.fileId}),
  };
}
