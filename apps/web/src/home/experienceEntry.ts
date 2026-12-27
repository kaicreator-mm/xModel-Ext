/**
 * R6 homepage -> formal ExperienceAdvisorPanel route bridge (pure, SSR-safe).
 *
 * Formal 09B panel is already mounted on App's `templates` route
 * (`#/projects/{projectId}/templates`, with `key` bound to `current.id`). Home links
 * directly to that existing route and never mounts the panel or calls 09B APIs on home.
 */
export function buildExperienceAdvisorHref(projectId: string): string | null {
  const pid = (projectId ?? "").trim();
  if (!pid || !/^[A-Za-z0-9_-]{1,128}$/.test(pid)) return null;
  return `#/projects/${encodeURIComponent(pid)}/templates`;
}
