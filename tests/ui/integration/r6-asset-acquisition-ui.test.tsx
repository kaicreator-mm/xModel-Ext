/**
 * R6 delta-01 · P1-01 remote acquisition UI (SSR, zero network).
 *
 * Regression guard for a defect this delta introduced and fixed: the acquire confirmation used
 * antd's static `Modal.confirm`, which never rendered in this app (React 19 + antd 5) — the
 * "获取到本地" button did nothing until the business-loop Chromium journey (J01R) clicked it for
 * real (1fc88af). The repo has no DOM test harness (no jsdom / testing-library; the lockfile is
 * frozen), so the interactive open → OK → cancel flow stays covered by J01R in the real browser.
 * What SSR can pin is pinned here:
 *   - no component in apps/web/src uses antd's static Modal methods any more;
 *   - the controlled confirmation dialog is not rendered while it is closed;
 *   - an over-budget acquisition keeps the entry button disabled and shows the budget block;
 *   - a within-budget acquisition enables the button and lists files, size and the boundary copy;
 *   - an unavailable acquisition (ALREADY_LOCAL) renders the "无需获取" block and no button.
 */
import test from "node:test";
import assert from "node:assert/strict";
import {readdirSync, readFileSync, statSync} from "node:fs";
import path from "node:path";
import {createRequire} from "node:module";
import {fileURLToPath} from "node:url";

import {AcquireSection} from "../../../apps/web/src/acquisition/AcquirePanel.tsx";
import type {AssetAcquisitionOptions, AssetPreviewFile} from "../../../apps/web/src/acquisition/types.ts";
import {ACQUIRE_BOUNDARY_COPY, ACQUIRE_REFUSAL_LABELS} from "../../../apps/web/src/acquisition/types.ts";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "..");
const webRequire = createRequire(new URL("../../../apps/web/package.json", import.meta.url));
const React = webRequire("react") as typeof import("react");
const {renderToStaticMarkup} = webRequire("react-dom/server") as typeof import("react-dom/server");

const TINY_GPT2 = 4_734_064;   // the real asset J01R acquires (9 files)

function buttonDisabled(html: string, testId: string): boolean {
  const idx = html.indexOf(`data-testid="${testId}"`);
  assert.ok(idx >= 0, `data-testid="${testId}" must exist in HTML`);
  const start = html.lastIndexOf("<button", idx);
  const end = html.indexOf(">", idx);
  assert.ok(start >= 0 && end > start, `button tag for ${testId} must exist`);
  return /\sdisabled(=|\s|>)/.test(html.slice(start, end + 1)) || html.slice(start, end + 1).includes('disabled=""');
}

const files: AssetPreviewFile[] = Array.from({length: 9}, (_, i) => ({path: `file-${i}.bin`, bytes: 100}));

function render(acquisition: AssetAcquisitionOptions, testIdPrefix = "models-acquire"): string {
  return renderToStaticMarkup(<AcquireSection acquisition={acquisition} files={files} record={null} submitting={false}
    actionError={null} onDismissActionError={() => {}} submitAcquire={async () => undefined} testIdPrefix={testIdPrefix}/>);
}

function sourceFiles(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const p = path.join(dir, name);
    if (statSync(p).isDirectory()) out.push(...sourceFiles(p));
    else if (/\.(ts|tsx)$/.test(name) && !name.endsWith(".d.ts")) out.push(p);
  }
  return out;
}

test("no component in apps/web/src uses antd's static Modal methods (they never rendered in this app)", () => {
  // The exact regression: a static call appends an empty container and no dialog (React 19 +
  // antd 5.29), so a real click does nothing. Confirmations must be controlled <Modal> elements.
  const staticCall = /\bModal\s*\.\s*(confirm|info|error|warning|success)\s*\(/;
  const offenders = sourceFiles(path.join(rootDir, "apps", "web", "src"))
    .filter(f => staticCall.test(readFileSync(f, "utf8")))
    .map(f => path.relative(rootDir, f));
  assert.deepEqual(offenders, [], "static Modal.<method>() calls found: " + offenders.join(", "));
});

test("acquire confirmation is a controlled dialog: nothing is rendered while it is closed", () => {
  const html = render({available: true, reason: null, file_count: 9, total_bytes: TINY_GPT2, budget_bytes: 1 << 30, within_budget: true, sizes_known: true});
  assert.match(html, /data-testid="models-acquire-section"/);
  assert.equal(buttonDisabled(html, "acquire-button"), false, "within budget: the entry button is enabled");
  assert.doesNotMatch(html, /data-testid="acquire-confirm"/, "closed dialog renders no confirm body");
  assert.doesNotMatch(html, /data-testid="acquire-confirm-ok"/);
});

test("over-budget acquisition: entry button disabled, budget block shown, dialog closed", () => {
  const html = render({available: true, reason: null, file_count: 9, total_bytes: TINY_GPT2, budget_bytes: 1024,
    within_budget: false, sizes_known: true});
  assert.match(html, /data-testid="acquire-budget-block"/);
  assert.match(html, /超过服务端获取预算/);
  assert.equal(buttonDisabled(html, "acquire-button"), true, "over budget: the entry button is disabled");
  assert.doesNotMatch(html, /data-testid="acquire-confirm"/);
});

test("within-budget acquisition lists file count, total size and the boundary copy", () => {
  const html = render({available: true, reason: null, file_count: 9, total_bytes: TINY_GPT2, budget_bytes: 1 << 30, within_budget: true, sizes_known: true});
  assert.match(html, /data-testid="acquire-file-total"/);
  assert.match(html, /共 9 个文件/);
  assert.match(html, /data-testid="acquire-file-list"/);
  assert.ok(html.includes(ACQUIRE_BOUNDARY_COPY), "the acquisition boundary copy is shown next to the button");
});

test("unavailable acquisition (ALREADY_LOCAL) renders the no-transfer block and no acquire button", () => {
  const html = render({available: false, reason: "ALREADY_LOCAL", file_count: 9, total_bytes: TINY_GPT2});
  assert.match(html, /data-testid="models-acquire-unavailable"/);
  assert.ok(html.includes(ACQUIRE_REFUSAL_LABELS["ALREADY_LOCAL"]!), "the refusal explains that the bytes are already local");
  assert.match(html, /无需获取/);
  assert.doesNotMatch(html, /data-testid="acquire-button"/);
  assert.doesNotMatch(html, /data-testid="models-acquire-section"/);
});

test("the same section serves the datasets page under its own testid prefix", () => {
  const html = render({available: true, reason: null, file_count: 1, total_bytes: 10, within_budget: true, sizes_known: true}, "datasets-acquire");
  assert.match(html, /data-testid="datasets-acquire-section"/);
  assert.equal(buttonDisabled(html, "acquire-button"), false);
});
