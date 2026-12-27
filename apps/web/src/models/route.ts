/**
 * Model detail deep-link routes (R6 02B).
 *
 * Design: hash-only deep links compatible with route.ts parseStudioRoute and App's
 * hashchange listener WITHOUT modifying route.ts:
 *   #/projects/{encProject}/models/{encId}[?kind=...&revision=...&digest=...&returnTo=...]
 * Because the query string follows at least a 4th path segment (`{encId}`),
 * parseStudioRoute sees parts[2] === "models" and keeps page="models", project.
 */

export interface ModelDetailRouteInput {
  projectId: string;
  id: string;
  kind?: "model" | "artifact";
  revision?: number | null;
  digest?: string | null;
  returnTo?: string | null;
}

export interface ModelDetailRoute {
  projectId: string;
  id: string;
  kind: "model" | "artifact";
  revision: number | null;
  digest: string | null;
  returnTo: string | null;
}

function rfc3986Encode(value: string): string {
  // Matches Python urllib.parse.quote(value, safe="") character set.
  return encodeURIComponent(value).replace(/[!'()*]/g, ch => "%" + ch.charCodeAt(0).toString(16).toUpperCase());
}

export function isSafeInternalHref(href: string | null | undefined): href is string {
  if (typeof href !== "string" || !href || href.length > 2048) return false;
  for (let i = 0; i < href.length; i++) {
    const code = href.charCodeAt(i);
    if (code < 32 || code === 32 || code === 127) return false;
  }
  if (href.startsWith("#/")) return !href.startsWith("#//");
  if (href.startsWith("/api/")) return !href.startsWith("//");
  return false;
}

export function isSafeReturnTo(href: string | null | undefined): href is string {
  return typeof href === "string" && href.length <= 1024 && isSafeInternalHref(href) && href.startsWith("#/");
}

function validProjectId(pid: string): boolean {
  return typeof pid === "string" && pid.length > 0 && pid.length <= 128 && pid.trim() === pid && !pid.includes("/") && !pid.includes("\\");
}

export function modelDetailHash(input: ModelDetailRouteInput): string {
  if (!validProjectId(input.projectId)) throw new Error("modelDetailHash: invalid projectId");
  if (typeof input.id !== "string" || !input.id || input.id.trim() !== input.id || input.id.length > 512) {
    throw new Error("modelDetailHash: invalid model id");
  }
  if (input.revision !== undefined && input.revision !== null &&
      (typeof input.revision !== "number" || !Number.isInteger(input.revision) || input.revision < 1)) {
    throw new Error("modelDetailHash: revision must be a positive integer");
  }
  if (input.digest !== undefined && input.digest !== null && !/^[0-9a-f]{64}$/i.test(input.digest)) {
    throw new Error("modelDetailHash: digest must be 64-hex");
  }
  const params: Array<[string, string]> = [];
  if (input.kind === "artifact") params.push(["kind", "artifact"]);
  else if (input.kind !== undefined && input.kind !== "model") throw new Error("modelDetailHash: invalid kind");
  if (input.revision !== undefined && input.revision !== null) params.push(["revision", String(input.revision)]);
  if (input.digest) params.push(["digest", input.digest.toLowerCase()]);
  if (input.returnTo !== undefined && input.returnTo !== null) {
    if (!isSafeReturnTo(input.returnTo)) throw new Error("modelDetailHash: unsafe returnTo rejected");
    params.push(["returnTo", input.returnTo]);
  }
  let href = `#/projects/${rfc3986Encode(input.projectId)}/models/${rfc3986Encode(input.id)}`;
  if (params.length) {
    href += "?" + params.map(([k, v]) => `${rfc3986Encode(k)}=${rfc3986Encode(v)}`).join("&");
  }
  return href;
}

export function modelListHash(projectId: string): string {
  if (!validProjectId(projectId)) throw new Error("modelListHash: invalid projectId");
  return `#/projects/${rfc3986Encode(projectId)}/models`;
}

function safeDecode(segment: string): string | null {
  try {
    const decoded = decodeURIComponent(segment);
    if (!decoded || decoded.includes("\x00")) return null;
    return decoded;
  } catch {
    return null;
  }
}

export function parseModelDetailRoute(hash: string): ModelDetailRoute | null {
  if (typeof hash !== "string" || !hash) return null;
  const rawPathQuery = hash.startsWith("#") ? hash.slice(1) : hash;
  const qIdx = rawPathQuery.indexOf("?");
  const pathOnly = qIdx >= 0 ? rawPathQuery.slice(0, qIdx) : rawPathQuery;
  const queryStr = qIdx >= 0 ? rawPathQuery.slice(qIdx + 1) : "";
  const parts = pathOnly.replace(/^\/+/, "").split("/");
  if (parts.length !== 4) return null;
  if (parts[0] !== "projects" || parts[2] !== "models") return null;
  const projectId = safeDecode(parts[1]);
  const id = safeDecode(parts[3]);
  if (!projectId || !validProjectId(projectId) || !id) return null;

  let params: URLSearchParams;
  try {
    params = new URLSearchParams(queryStr);
  } catch {
    return null;
  }
  const kindRaw = params.get("kind");
  if (kindRaw !== null && kindRaw !== "model" && kindRaw !== "artifact") return null;
  const kind: "model" | "artifact" = kindRaw === "artifact" ? "artifact" : "model";

  const revRaw = params.get("revision");
  let revision: number | null = null;
  if (revRaw !== null) {
    if (!/^[1-9]\d*$/.test(revRaw)) return null;
    const n = Number(revRaw);
    if (!Number.isSafeInteger(n) || n < 1) return null;
    revision = n;
  }
  const digRaw = params.get("digest");
  let digest: string | null = null;
  if (digRaw !== null) {
    if (!/^[0-9a-f]{64}$/i.test(digRaw)) return null;
    digest = digRaw.toLowerCase();
  }
  const retRaw = params.get("returnTo");
  if (retRaw !== null && !isSafeReturnTo(retRaw)) return null;
  return {projectId, id, kind, revision, digest, returnTo: retRaw ?? null};
}
