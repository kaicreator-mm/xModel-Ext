/**
 * R6 06E test harness entry (served by real Vite dev server at /src/exchange/harness.html).
 *
 * Used ONLY because 06E is intentionally NOT yet mounted into RunWorkbench.tsx (main session
 * mounts it later to avoid conflicts with 07C). This harness:
 *  1. mounts the real official `<App />` from apps/web/src/App.tsx (unmodified), AND
 *  2. mounts `<GenerationReturnPanel>` at a RunWorkbench-sibling test slot with the exact
 *     props documented for RunWorkbench integration.
 * Back-link clicks from `<GenerationReturnPanel>` open official `index.html` -> `main.tsx`
 * (the production App mount, not this harness) in a new tab for real 06B verification.
 */
import React from "react";
import {createRoot} from "react-dom/client";
import "antd/dist/reset.css";
import "../style.css";
import {App} from "../App.tsx";
import {parseStudioRouteWithLegacy} from "../home/routeContinuation.ts";
import {GenerationReturnPanel, InternalGenerationExecutionPanel} from "./GenerationReturnPanel.tsx";
import {createGenerationReturnHttpClient} from "./generationClient.ts";
import type {GenerationTaskContext} from "./generationTypes.ts";

declare global {
  interface Window {
    __R6_06E_INTERNAL_SUMMARY__?: Record<string, unknown> | null;
  }
}

const params = new URLSearchParams(window.location.search);
// The official <App /> mounted below canonicalizes the landing URL once
// (history.replaceState): `?project=` is folded into the hash path, so a reload no
// longer carries it. Resolve the project hash-first (the same parser App uses) so the
// harness survives that normalization; the other context params stay in the query.
const projectId = parseStudioRouteWithLegacy(window.location.hash, window.location.search).project || "";
const context: GenerationTaskContext = {
  runId: params.get("runId") || "",
  taskId: params.get("taskId") || "external_generate",
  dagHandoffId: params.get("dagHandoffId") || "",
  planId: params.get("planId") || null,
};

const sharedClient = createGenerationReturnHttpClient();

export function R6GenerationReturnHarness(): React.ReactElement {
  const internalSummary = window.__R6_06E_INTERNAL_SUMMARY__ ?? null;
  return (
    <div style={{maxWidth: "100%", overflowX: "clip", padding: 8, boxSizing: "border-box"}}>
      <section
        data-testid="r6-06e-sibling-harness"
        aria-label="06E RunWorkbench 同级测试挂载位"
        style={{maxWidth: "100%", marginBottom: 16, border: "2px dashed #91caff", borderRadius: 8, padding: 8}}
      >
        <p style={{fontSize: 12, color: "#555", margin: "0 0 6px"}}>
          测试挂载位说明：组件尚未接入 RunWorkbench.tsx（由主会话统一挂载避免与 07C 冲突）；此处以官方 props 挂载，下方同时挂载真实官方 App。
        </p>
        {projectId && context.runId && context.dagHandoffId ? (
          <GenerationReturnPanel
            key={`${projectId}:${context.runId}:${context.taskId}:${context.dagHandoffId}`}
            projectId={projectId}
            client={sharedClient}
            context={context}
          />
        ) : (
          <p data-testid="harness-missing-context">缺少 project / runId / dagHandoffId 参数</p>
        )}
      </section>

      {internalSummary && (
        <section data-testid="r6-06e-internal-harness-slot" style={{marginBottom: 16, maxWidth: "100%"}}>
          <h3 style={{fontSize: 15, margin: "8px 0"}}>内部生成路径（同一执行概览契约 · 03D 真实批次结果）</h3>
          <InternalGenerationExecutionPanel summary={internalSummary} projectId={projectId} />
        </section>
      )}

      <details open data-testid="official-app-harness-mount" style={{maxWidth: "100%", marginTop: 16}}>
        <summary style={{fontWeight: 600, padding: 8, cursor: "pointer"}}>真实官方 App（&lt;App /&gt; 未修改挂载）</summary>
        <App />
      </details>
    </div>
  );
}

createRoot(document.getElementById("harness-root")!).render(
  <React.StrictMode>
    <R6GenerationReturnHarness />
  </React.StrictMode>,
);
