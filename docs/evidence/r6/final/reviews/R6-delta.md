# R6 增量复审 — 终审后修复提交（`28eba54` → `ac8780e`）

> 归档说明：独立增量复审员（独立只读上下文，与五组终审、与作者均无关）对终审后提交的五轮增量复审报告原文，由协调者从复审员回执原样归档（仅下调标题层级以适应本文档，文字未改）；复审员未修改仓库。探针产物位于 `_tmp\xModel-Ext-i106-r6-k3\final-review\r6-delta\`（工作区临时目录，会按策略清理）。
>
> | 轮 | 范围 | 复审结论 | 协调者处置 |
> |---|---|---|---|
> | Delta-3 | `28eba54` → `763a6af`（3 个提交） | PASS；声称的 7 项修复全部 CLOSED；P0=0 / P1=0 / P2=0 / P3=3 | 两条 P3 随后在 `bf2d947` 关闭，因该提交引入回归而在 `b6253e0` 重新落地；两条 P3 说明记录不改 |
> | Delta-4 | `763a6af` → `bf2d947`（1 个提交） | 两条 P3 CLOSED；新报 P2=1（handoffs 载荷）、P3=1（键名表）；复审员未发现回归（未跑全量套件） | 全量套件抓到 `bf2d947` 引入的 08A 节点引用回归，该提交作废；P2 与 P3 在 `b6253e0` 关闭 |
> | Delta-5 | `bf2d947` → `b6253e0`（1 个提交） | PASS；P0=0 / P1=0 / P2=0 / P3=1（既有，仅备案） | 无需处置；P3 记录不改 |
> | Delta-6 | `b6253e0` → `6761814`（1 个提交） | PASS；P0=0 / P1=0 / P2=0 / P3=1 | 发布重命名重试语义与覆盖面确认；P3（插入数据集测试时吞并旧测试 `def`）→ `ac8780e` 恢复 |
> | Delta-7 | `6761814` → `ac8780e`（1 个提交） | PASS；P0=P1=P2=P3=0 | Delta-6 P3 CLOSED，无需处置 |

## 第一轮（Delta-3）：`28eba54` → `763a6af`

**Overall: PASS — all 7 claimed fixes CLOSED. P0=0, P1=0, P2=0, P3=3 (all pre-existing residuals or hygiene notes, none introduced by this delta).**

Preconditions verified: `git rev-parse HEAD` = `763a6af776cf80fc7c276828c042af137838056b`, tree = `9710c4e1a0328c3985bd936520662807d58c0a48` — both match. Delta = exactly commits `f0d5d0b`, `0d262e8`, `763a6af`. I made zero modifications to the worktree (status at end).

#### Per-area verdicts

**1. 03B handoff replay/quarantine — CLOSED, PASS.** `src/xmodel_ext/data/handoff.py`
- Replay path now re-verifies the live directory against the *accepted* draft revision (`_live_return_drift` on `prior_key["mapping_revision"]`) before returning the stale success; drift on replay quarantines with `HandoffDriftError` (HTTP 409, code `DIRECTORY_DRIFT_QUARANTINED`, verified via `fastapi.testclient` in `tests/api/test_r6_handoff_api.py`, green).
- `_refuse_active_quarantine` runs before the request_key lookup; drift codes raise `HandoffDriftError`, others `HandoffConflict` (verified in code handoff.py:2776-2777 and by probe A12: `MANIFEST_INTEGRITY_MISMATCH` → conflict class).
- My independent attack probes (`probe_03b.py`, 34 checks): replay-with-drift quarantines with correct `changed_files` delta; active quarantine refuses replay, new-key, and same-key-different-payload accepts; **no duplicate quarantine events**; **a drifted directory can never lift a quarantine** (drifted re-preview → QUARANTINED draft, guard `draft_body["state"] != "QUARANTINED"` holds); clean lift works via **both** the idempotent branch and the non-idempotent `_persist_new_draft` path (rev-3 clean draft also clears quarantine); deleted-dir replay quarantines and lifts after recreation; cross-project manifest swap on replay → `CROSS_PROJECT_HANDOFF` code; `REQUEST_KEY_CONFLICT` preserved for payload mismatches on a pristine directory; cross-project handoff ids refused (`CROSS_PROJECT_DENIED`). `probe_03b_history.py` proved quarantine history is append-only and lift adds no events (my initial "A15 fail" was my own wrong expectation — the deliberately drifted re-preview legitimately records its own `MANIFEST_INTEGRITY_MISMATCH` event).
- P3 notes (not defects): (a) while quarantined, a same-key-different-payload replay returns the quarantine error instead of `REQUEST_KEY_CONFLICT` (refusal ordering choice, security-safe); (b) after lift, status is `READY_FOR_CONFIRMATION`, not the prior `ACCEPTED` — consistent with "needs re-confirmation" semantics.

**2. 03C typed_registry — CLOSED, PASS.** `src/xmodel_ext/data/typed_registry.py`
- Dead line `return single.get(direction)` after `return None` removed (diff line 413, unreachable code).
- `snapshot_units` wrapper: my probe threw 11 malformed byte cases (`null`, `3`, `"x"`, `{}`, CRLF, BOM, truncated JSON, bad UTF-8, duplicate-key JSON, empty, no-trailing-newline) at both `read_snapshot` and `register_multilingual_master` (bytes + file sources): every case surfaces as `ContractError`, zero decoder escapes. Author's test `test_malformed_master_snapshot_is_a_contract_error_not_a_decoder_crash` green.

**3. 01D chat draft deny-list folding — CLOSED, PASS.** `src/xmodel_ext/workflow/extension_sdk.py`
- `_FORBIDDEN_DRAFT_KEYS` = {execute, autostart, training_authorized, runnable, run_id, command, shell}; NFKD+casefold verified with my probe through all three entry points (`post_message` provider, `import_draft`, `edit_draft`): `RunNable`, `EXECUTE`, full-width `ｅｘｅｃｕｔｅ`/`ｒｕｎ＿ｉｄ`/`ＳＨＥＬＬ` (incl. full-width underscore), nested `SHELL`/`RUN_ID`/`Command` inside lists/dicts — all refused with `LLM_INVALID_STRUCTURE`/`ContractError`, `execution_started` false. Lookalikes that fold to *different* strings (`ＲｕｎＩＤ`→`runid`, `runıd`, `TOKEN`) are correctly allowed (they are not the forbidden keys; downstream matching is exact) — my probe initially flagged these wrongly. Legitimate keys unaffected.

**4. 06B/06A server-side log redaction — CLOSED, PASS.** `src/xmodel_ext/workflow/service.py:2612-2661`
- The 9 `_REDACT_LOG_PATTERNS` are pattern-for-pattern identical to the client's `redactLogText` (apps/web/src/api.ts:1760-1775, verified by reading both). Every string leaf of `_redact_dag_detail` now passes through `_redact_log_text`; wiring confirmed: `/runs/{id}` events (service.py:3567), `/runs/{id}/tasks/{task}` items+node (3629, 3637), `/runs/{id}/logs` items (3670).
- My adversarial probe: quoted/upper/JSON/Bearer/lowercase-bearer/URL-userinfo/PEM/slack/AWS secrets all redacted in place; **idempotent** on second pass; false positives clean (`rows=12 loss=0.5 tokens_per_step=256`, `total_tokens=12345`, `api_keys=5`, `tokenizer=/model/dir:v1`, `https://host:8443/`, `senha=xyz123` untouched); non-string leaves (int/float/bool/None/tuple) untouched. Author's `ServerLogRedactionParityTests` (frozen vectors) and the full `tests.api.test_r6_durable_engine_api` (9 tests, all three endpoints, idempotency + `tail-note` preserved) green.
- **P3 residual (pre-existing, NOT a delta regression):** `attempts[].error_detail` via `_dag_attempt_brief` (service.py:3581-3589) and `/runs/{id}` `stages[].receipt` do **not** route through `_redact_dag_detail`; a secret inside an engine exception string would reach server-only consumers of `/runs/{id}` and `/runs/{id}/tasks/{task}` unredacted (browser users still protected by client `redactSecrets`/api.ts:1910). Suggested fix: pass attempt briefs and receipts through `_redact_dag_detail`.
- P3: server key-based redaction lacks the client's `safeTokenCountKey` numeric exemption (cosmetic over-redaction of numeric values under `token*` keys; pre-existing).

**5. 05B/05A template_save gate + cursor — CLOSED, PASS.** `service.py:1453-1462`, `contracts/revisions.py:67-70`
- My HTTP probe (`probe_05b_http.py`, 12 checks): unknown node field → 400 `UNKNOWN_FIELD`; dangling dependency → 400; `adoption_policy=AUTO_REPLACE` → **400 `EXECUTION_AUTHORITY_FORBIDDEN` even through the `strict=False` gate** (severity=error, `valid = dag is not None and not errors`); valid r41 template saves 200; CAS mismatch → 409 (unchanged); cross-project save → 400 "cross-project revision save", nothing stored; filtered (limit=2) and unfiltered (limit=3) cursor walks reach every row; junk cursors → `ValueError` not crash; `_cursor` now base64-encodes canonical **bytes** (old str-first form demonstrated to raise `TypeError` in `_decode_cursor`; new form round-trips incl. unicode ids).
- Internal `template_save` callers de-risked by running `tests.api.test_r6_experience_advisor_api` (13/13 OK) and `tests.api.test_r6_generation_return_http` (4/4 OK) — no validation-gate regressions.

**6. 07C offline mapping — CLOSED, PASS.** `ResourceMonitorPanel.tsx:447,661`, `resourceController.ts:30`
- `offlineFromFetchState(state) = state.online === false`; grep confirms **no** remaining `online !== false` in `apps/web/src`; both mounted panels wired; view semantics correct (`offline!==false` → offline alert, `offline===false` → HTTP-error alert). `tests/ui/integration/r6-resource-eta.test.tsx`: **18/18 pass**, incl. the new mounted-panel test through the real poller+client. `harness.tsx` hash-first project resolution verified: `parseStudioRouteWithLegacy(hash, search)` exists (routeContinuation.ts:133) and harness.html is a separate test-only entry.

**7. Journey/test-only changes — no real defect can hide.**
- `r6_06e_browser.py`: `left_harness_into_official_app` still requires official root URL + absence of `r6-06e-sibling-harness` (testid really exists, harness.tsx:48) + presence of `dag-06b-panel`; allowing `gen06e-panel` is correct because the official `RunWorkbench.tsx:2992` mounts the same `GenerationReturnPanel`. Proxy-5xx carve-out tightly scoped: stage name `host_restart_continuation` (real stage, line 875) AND status=500 AND `/runs?` on `/plans/plan-` URLs, and counted/reported as `restart_window_proxy_errors` — not silently dropped.
- `r6_07c_browser.py`: stable sort (`list.sort`) moves exactly the 3 fixture path templates to the front; all three fixture paths exist verbatim in the file; production-route coverage delegated to named suites — acceptable for a fixture-fed component journey.
- `r6_08a_browser.py`: adds code-identity hashing only (strengthens). `r6_10d_browser.py`: adds run-level `native_training=false`/`training_authorized=false` assertions (strengthens). `r6_09c_browser.py`: new expectation matches the real product (`ObjectiveSummaryDashboard.tsx:446-449` enabled-link branch), still asserts no home advisor API calls and no advisor panel on home. `r6-execution-detail-06b.test.tsx`: **strengthens** — now requires the server itself to redact inline values (`hunter2-inline`, `sk-…` gone from raw HTTP) while keeping `visible audit line`; ran green.

#### Commands and results (all from worktree root; probes in `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\final-review\r6-delta\`)
- `git rev-parse HEAD` / `HEAD^{tree}` / `log --oneline -6` / `status --short` — match, 3 commits, clean of tracked changes.
- `git diff 28eba54 763a6af -- src apps/web/src tests` (1197 lines) — read in full.
- `.venv\Scripts\python.exe -I probe_03b.py` → pass=34 fail=1 (fail = my wrong expectation, explained by next probe).
- `.venv\Scripts\python.exe -I probe_03b_history.py` → OK (append-only history, lift adds no events).
- `.venv\Scripts\python.exe -I probe_unit.py` (01D/03C/06B-direct/05B-cursor) → pass=108 fail=1 (fail = my bad expected-substring; output `token="***REDACTED***"` verified correct).
- `.venv\Scripts\python.exe -I probe_05b_http.py` → pass=12 fail=1 (fail = my arithmetic: 4 needles seeded, all 4 found).
- `python -m unittest tests.api.test_r6_handoff_api` → 1 OK; `tests.data.test_r6_handoff` (2 methods) → OK; `tests.data.test_r6_multilingual_admission -k malformed` → 1 OK; `tests.workflow.test_r6_chat + tests.contracts.test_r6_revision_store + tests.api.test_r6_template_api` → 12 OK; `tests.workflow.test_r6_durable_engine_review.ServerLogRedactionParityTests` → 2 OK; `tests.api.test_r6_durable_engine_api` → 9 OK (31s); `test_manifest_integrity_mismatch_and_post_preview_drift_quarantined` → OK; `tests.api.test_r6_experience_advisor_api` → 13 OK (58s); `tests.api.test_r6_generation_return_http` → 4 OK (15s).
- `apps/web: npx tsx --test ../../tests/ui/integration/r6-resource-eta.test.tsx` → 18 pass / 0 fail; `r6-execution-detail-06b.test.tsx` → 19 pass / 0 fail (incl. REAL FastAPI live HTTP redaction section).

**NOT_RUN** (out of scope per constraints): Chromium journeys `r6_06e/07c/08a/09c/10d_browser.py` (audit was by code reading only), full test suite, Vite production build, `docs/` content verification, RecursionError-style pathological JSON depth in 03C.

**Zero modifications to the worktree.** Final `git status --short`: no modified/staged tracked files; the only untracked files are evidence artifacts of the concurrently running gate chain, not produced by me. All my scripts/logs live under `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\final-review\r6-delta\`.

### 协调者处置（Delta-3）

- 复审提出的两条 P3（`attempts[].error_detail` / `stages[].receipt` 不经服务端脱敏；键名脱敏缺 token 计数豁免）由第四个提交 `bf2d947` 关闭。`bf2d947` 的全量门禁抓到一个新回归（08A 节点引用评测经脱敏后的任务详情读到 `***REDACTED***`，见第二轮处置），该提交因此作废；两项修复在 `b6253e0` 重新落地，复审见第三轮。
- 两条 P3 说明（隔离期间同键异载返回隔离错误而非 `REQUEST_KEY_CONFLICT`；解除隔离后状态为 `READY_FOR_CONFIRMATION` 而非 `ACCEPTED`）记录不改：前者是拒绝顺序的安全取舍，后者与「需重新确认」语义一致。
- 候选 `763a6af` 的全门禁全绿（Python 1506/1506、前端 335/335、13 条 Chromium 旅程、`check.py`）。其后的提交只为关闭复审发现、全量套件与 soak 重跑抓到的回归。

## 第二轮（Delta-4）：`763a6af` → `bf2d947`

### R6 Delta-4 复审 — base `763a6af` → head `bf2d947`（1 个提交）

**总体结论：一条 P3 CLOSED，一条 P3 CLOSED，但发现 1 个新的 P2（handoffs 行的取舍留下真实泄露通道）→ 该提交本身质量良好、无回归，但 (c) 问题的答案是：handoffs 不脱敏确实留下比 P3 更严重的缺口。P0=0，P1=0，P2=1，P3=1（既有分歧记录）。**

前置确认：`git rev-parse HEAD` = `bf2d947bd6ce92ff96a2f020390aa94e35476765`，tree = `c044cf1a89513b3056f1a7f68aa38d3367e5eceb`，均匹配。delta = 1 个提交，4 文件（src/service.py +40-16，tests +43，两处 docs）。对工作树零修改。

#### (a) 两条 P3 是否关闭

**P3-1（attempts[].error_detail 与 stages[].receipt 不经服务端脱敏）— CLOSED。**
- `_dag_attempt_brief`（service.py:3583-3594）整行走 `_redact_dag_detail`；`view["stages"][].receipt`（:3581-3584）同样。
- 我的探针（probe_d4_unit.py）：`error_detail="RuntimeError: hf_token=supersecret123"` → `"RuntimeError: hf_token=***REDACTED***"`；`artifact_path` 内 URL userinfo 被脱敏、hex digest/时间戳/id 原样保留、幂等；receipt 中 `max_tokens=512`/`tokens_used=7`/`output_digest`(64hex) 保留、`note` 内嵌秘密脱敏且保留 `tail-note`。
- 作者新测试 `test_run_read_models_redact_secrets_in_outputs_receipts_and_attempt_errors` 通过（含对 `_dag_attempt_brief` 的直测断言）。
- **receipt_digest 校验路径不受影响**：`store.dag_stage_receipts`（state.py:2003-2015）在 **store 层用原始 receipt** 做 `digest(rc)==receipt_digest` 校验后才返回；脱敏只发生在 view 层（service.py:3581）。`_dag_run_view` 的全部 11 个调用点均为只读 read model（响应组装/base 视图），无任何用 view 值做 digest 对比或下游绑定的路径（3892/3958 的 HANDOFF 校验都在拿 view 之前对原始 `h` 行完成）。

**P3-2（键名脱敏缺 safeTokenCountKey 数值豁免）— CLOSED，且与客户端逐案一致。**
- `_DAG_SAFE_TOKEN_COUNT_KEYS`（service.py:2667-2669）与客户端 `safeTokenCountKey`（api.ts:1755-1757）的 8 个键**完全相同**；豁免条件 `v is None or type(v) in (int,float)` 与客户端 `typeof v==="number"||v===null` 语义一致——我用 13 个矩阵用例逐案验证：数值/0/float/null 豁免；**bool**（Python `type(True) is bool`，JS `typeof true==="boolean"`）两侧都整值脱敏；**字符串**（含纯数字串、裸秘密串）两侧都整值脱敏（秘密无法藏在 counter 键的字符串值里）；dict/list 两侧都整值脱敏（我最初预期"递归"，实测两侧行为一致，是我的预期错）。非 counter 敏感键（password/api_key）数值/null 仍整值脱敏。

#### (b) 扩大脱敏面是否引入回归 — 未发现回归

- **消费方核查**：`outputs`/`output`/`task`/`parameters`/`input_refs`/`bound_inputs` 的所有读取方都是 (1) HTTP read model（本 delta 改的），(2) 浏览器解析器（api.ts 对同名字段本来就有 `redactSecrets` 第二层，见 api.ts:2108-2111、1925 —— 服务端现在输出与客户端二次脱敏结果一致，浏览器可见内容不变）；(3) 执行/绑定/06E dataset-id 读取全部走 `store.dag_tasks()` 原始行，不经 view。
- hex digest、`ds-*`/`md_*` id、64hex 全部原样通过 `_redact_log_text`（无 pattern 命中），`receipt_digest`/`handoffs[0].cursor` 等 tsx 断言不受影响。
- 实测：`tests.api.test_r6_durable_engine_api` 全套 **19/19 OK**（62s，含新测试，经我的探针子类继承运行）；`r6-execution-detail-06b.test.tsx` **19/19 pass**（含 REAL FastAPI live HTTP，task detail/outputs/06E dataset id 断言全绿）；`ServerLogRedactionParityTests` 2/2 OK。

#### (c) handoffs 不脱敏的取舍 — 留下 1 个 P2 缺口（建议修一行）

- `/runs/{id}` 顶层的 `handoffs` 是 id/state/digest 投影（service.py:3533-3536），**安全**（实测无 payload 字段、响应体干净）。
- 但 `/runs/{id}/tasks/{task}` 的 `handoffs` 是**整行原始** `dag_handoffs`（service.py:3654，含 `cursor/preview/return`）。其中：
  - `cursor`/`preview_digest`/`mapping_revision` 等：服务端计算的 id/digest —— 作者"需原样回传"的理由**成立**；
  - **`return` = `canonical(receipt.outputs)`（state.py:2681-2685）= worker 产出的 outputs**；
  - **`preview.payload` = 外部调用方 payload 原文**（service.py:3829-3831 `preview_body={...,"payload":payload_clean}`）。
- **复现（probe_d4_handoff_return.py，真实 HTTP 外部交接流）**：preview/accept `payload={"note":"token=supersecret123 password=hunter2 visible-tail",...}` 后，同一响应里 `output.outputs.note` 已脱敏为 `"token=***REDACTED*** password=***REDACTED*** visible-tail"`，而 **`handoffs[-1]["return"]` 原样返回 `{"note": "token=supersecret123 password=hunter2 visible-tail", ...}`** —— 同一份 worker 文本在同一响应的一个字段被脱敏、另一个字段裸奔。且客户端对 `handoffs` 是 `recArray` **透传、无二次脱敏**（api.ts:2111；UI 只渲染 cursor 存在性标签，不渲染内容，但原始字节已送达浏览器和一切非浏览器消费方）。`preview.payload` 同理（同一行内的第二个载体）。
- **定级 P2**：触发前提与本次修复目标完全相同（worker/外部输出中嵌秘密），暴露面限 external-wait 任务的 task-detail 端点；UI 不直接渲染，故不到 P1。
- **建议修复**：把 `_06a_task_detail` 的 handoffs 行包一层 `_redact_dag_detail`（hex/ids/digest 不受 pattern 命中，`cursor` 契约与 tsx 的 `handoffs[0].cursor` 断言不受影响）；或至少只对 `return` 与 `preview.payload` 两个字段应用。

**P3（既有分歧，仅记录，非本 delta 引入）**：服务端键名脱敏列表 `_REDACT_SUBSTRINGS`（8 项）窄于客户端 `SENSITIVE_KEY_PARTS`（15 项+auth/pwd/bearer 精确匹配）——`cookie`/`access_key`/`privatekey`/`authorization`/`client_secret`/`passwd` 等键名在服务端不整值脱敏（其字符串值仍受 value-pattern 覆盖）。两处 delta 均未改动此表，属防御纵深建议。

#### 执行的命令与结果
1. `git rev-parse HEAD`/`HEAD^{tree}`/`log --oneline -4`/`diff --stat 763a6af bf2d947` — 匹配。
2. `git diff 763a6af bf2d947 -- src tests`（139 行）— 全文细读；另核 service.py:3509-3594/3645-3654、state.py:1516-1521/1637-1642/1743-1762/2003-2015/2678-2690、api.ts:1746-1790/1997/2100-2111 及 view 的全部调用点。
3. `.venv\Scripts\python.exe -I probe_d4_unit.py` → pass=21 fail=2（两个 fail 是我预期写错：dict/list 在 counter 键下两侧都整值脱敏，实测一致）。
4. `.venv\Scripts\python.exe probe_d4_handoff_return.py`（继承 DurableEngineApiTests 的 unittest）→ **19/19 OK**（含作者新测试）+ 我的 7 项断言：6 PASS、1 **LEAK**（handoffs[].return）。
5. `python -m unittest tests.workflow.test_r6_durable_engine_review.ServerLogRedactionParityTests` → 2 OK。
6. `apps/web: npx tsx --test ../../tests/ui/integration/r6-execution-detail-06b.test.tsx` → 19 pass / 0 fail。

**NOT_RUN**：Chromium 旅程（06E/08A/09C/10D 等）、全量 Python 套件、Vite build、`r6-resource-eta.test.tsx`（本 delta 未触及该面板）、`preview_dag_handoff` 的 HTTP 级 `preview.payload` 独立泄露复现（代码路径已核，与 `return` 同源同性质）。

**零修改工作树声明**。结束时 `git status --short`（HEAD=`bf2d947bd6ce92ff96a2f020390aa94e35476765`）：
```
?? docs/evidence/r6/final/reviews/
```
唯一未跟踪项为并发流程/归档产生的 `docs/evidence/r6/final/reviews/` 目录，非本人写入；全部探针与日志仅位于 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\final-review\r6-delta\`（probe_d4_unit.py、probe_d4_handoff_return.py、delta4.diff）。

### 协调者处置（Delta-4）

- (a)(b) 两条 P3 判定 CLOSED。
- (b)「消费方不经 view」的结论不完整：`bf2d947` 的全量 Python 分片 3 有 1 个失败——`tests/api/test_r6_independent_evaluation_api.py::IndependentEvaluationApiTests::test_model_library_and_dag_nodes_share_same_service`（`POST /evaluation/compare` 的 `node_output` 引用 → 400 `invalid resource measurement`）。`src/xmodel_ext/evaluation/independent.py` 的 `_node_resolver` 正是经 `dag_run_task_detail()` 在进程内读取节点输出。复审员按约束未跑全量套件与 Chromium 旅程，故未见到；全量门禁不能由代码审读替代。
- (c) P2（任务详情 `handoffs` 行的 `return` / `preview.payload` 未脱敏）：在 `b6253e0` 关闭。协调者复核时另发现 `GET /api/v1/projects/{pid}/dag-handoffs/{handoff_id}` 返回同一原始整行，一并经 `_redact_handoff_row` 脱敏；`cursor`（含 `handoff_contract`）、ids、digests 原样。`handoff/preview` 响应对调用方刚提交 payload 的回显保留（回显而非泄露）。
- P3（服务端键名表窄于客户端）：在 `b6253e0` 关闭，键名表与 `sensitiveDagKey` 逐键一致，并加冻结奇偶测试。
- `bf2d947` 不作为候选。

## 第三轮（Delta-5）：`bf2d947` → `b6253e0`

### R6 Delta-5 复审 — base `bf2d947` → head `b6253e0`（1 个提交，4 文件）

**Overall: PASS。Delta-4 的 P2 与 08A 回归均已 CLOSED；未发现新回归。P0=0，P1=0，P2=0，P3=1（既有潜在分歧记录，非本 delta 引入）。**

前置核对：`git rev-parse HEAD` = `b6253e0e329dda306793062b5f0ecf84b8d57ee5`，tree = `765faec8c35da0a78473a72a8d812187a0f18615`，均匹配。delta = 1 提交（service.py +71-24、independent.py +5-2、两个测试文件 +109）。对工作树零修改（见末尾 status）。

#### (a) 08A 回归关闭 + redact=False 受信面审计 — CLOSED

- **回归机制核实**：`directional.py:515-517` 对 `generated_tokens` 等 `require(_finite(o[k]))` —— bf2d947 上默认脱敏把键名含 `token` 的数值计数器变成 `"***REDACTED***"` 字符串 → `_finite` 失败 → 400 "invalid resource measurement"。协调者的根因描述属实。
- **修复**：`_node_resolver`（independent.py:2472）显式 `redact=False`；实测 `tests.api.test_r6_independent_evaluation_api` **6/6 OK**（含此前失败的 `test_model_library_and_dag_nodes_share_same_service`）。
- **全仓调用点审计**（grep `dag_run_task_detail(` / `_06a_task_detail(`，src+web）：仅 3 处 —— ① HTTP 路由 `api/__init__.py:1395-1399`，签名只有 `attempt/after/limit`，**不接受也不传递 `redact`**（我用 `?redact=false` 查询参数实测无效，响应仍无原始秘密）；② `_node_resolver`（唯一 `redact=False`）；③ service 方法体本身。`_dag_attempt_brief` 的 `redact` 参数只在 run view（恒 True）与 task detail（跟随 redact）两处使用。`_dag_run_view`/`_06a_run_logs` 无 opt-out。**结论：HTTP 面不存在任何获取原始执行文本的途径**；受信读取仅 08A 评分进程内使用，其输出是分值而非原文（evaluation 响应不含 resolved payload 原文）。

#### (b) handoffs 载荷脱敏 — CLOSED（我的 Delta-4 P2 关闭）

- `GET /runs/{id}/tasks/{task}` 的 `handoffs` 与 `GET /dag-handoffs/{id}`（`dag_handoff_detail`）现在都经 `_redact_handoff_row`，只对 `preview`/`return` 应用 `_redact_dag_detail`。
- 我的独立探针（probe_d5_handoff_contract.py，真实外部交接 HTTP 流，12/12 PASS）：`handoffs[].return` 与 `preview.payload` 中 `token=supersecret123 password=hunter2` 均脱敏为 `token=***REDACTED*** password=***REDACTED***`（Delta-4 的泄露不复现）；`visible-tail` 保留。
- **契约逐字节不变（实测）**：redacted 行与 `redact=False` 原始行在全部 14 个非载荷字段（handoff_id/run_id/task_id/attempt/project_id/state/channel/manifest_digest/mapping_revision/return_digest/preview_digest/created_at/updated_at/**cursor**）逐一相等；`preview` 内的 `payload_digest`（64hex）原样。
- **cursor/base64 误伤问题：不存在** —— `cursor` 在任何面都不经过任何脱敏函数（`_redact_handoff_row` 只 touch preview/return；run view 顶层 cursor 与 handoff-detail cursor 均原样），探针含 base64/嵌套 JSON 的 cursor 字节相等。
- **06E 面板字段不受影响**（代码核实）：`isGeminiExchangeHandoff`（RunWorkbench.tsx:27-33）只读 `channel` 与 `cursor.handoff_contract.channel`（cursor 原样）；`parseDagHandoffDetail`（generationTypes.ts:189-228）的严格字段是 ids/state/digests/cursor/mapping_revision（全部原样），`preview`/`return` 仅作宽松 `reqObj` 解析，脱敏后的 dict 仍通过解析；`contractFromDagHandoff` 只用 cursor。
- **`_06a_handoff_preview` 响应不脱敏的判断成立**：`"preview": cur["preview"] or preview_body` 只在两种情况下回显 —— ① PENDING 分支：先写入调用方**本次提交**的 payload 再回显；② ACCEPTED 重放分支：`prev_id=f(handoff_id,manifest,mr,digest(payload))` 必须逐字节匹配已存 preview_digest，否则 409 `HANDOFF_ALREADY_ACCEPTED`（实测：不同 payload → 409；相同 payload → 200 replayed）。即回显对象永远是已证明知晓该 payload 的请求方，非跨方泄露。**全仓面扫描**：raw preview/return 到达 HTTP 的路径仅此一处回显；其余（task detail、dag_handoff_detail、data_factory status 的 `"dag_handoff"` 字段——它此前也经 `dag_handoff_detail` 拿到了修复后的脱敏行）均已脱敏；data_factory 其余 `store.dag_handoff` 原始读取全部是 id/scope 校验与绑定验证（服务端必须用原始值，正确保留）。

#### (c) 键名表扩大的过度脱敏审计 — 无回归

- 独立 grep（不采信协调者）：src 中含新敏感子串的**真实响应键**仅 2 处 —— ① `six_direction.py:2132` `"data_admission_is_not_execution_authorization": True`（receipt 声明字段）：该 receipt 只经 `GET .../six-direction/admission-receipts`（api:1308）返回，该端点**不做** `_redact_dag_detail`，且 `list_directional_admission_receipts` 的 `digest(body)==receipt_digest` 校验在**原始行**上完成（six_direction.py:2154-2157）→ 无校验破坏、无脱敏命中；② `deepseek.py:27` 的 `"Authorization": "Bearer ..."` 是出站请求头 dict，从不进入 run read model（若真泄漏进日志，脱敏正是期望行为）。apps/web/src 中零命中。精确 `auth/pwd/bearer`：src 与 web 均无真实键（`authority*`/`training_authorized`/`authenticity_basis` 均为子串不含 "authorization" 或非精确 "auth"，冻结测试里它们的 False 判定与客户端 `sensitiveDagKey` 的 exact-match 语义一致，我逐条人工核对了 5 个边界键）。
- 新冻结奇偶测试 `test_server_key_redaction_matches_frozen_client_decisions`（60 键决策表）通过；我抽查其与 api.ts:1746-1757 的语义（exact auth/pwd/bearer、substring 表、safe counters 仅数值/null 豁免、`generated_tokens` 这类"含 token 但非 counter 键"数值整值脱敏）逐条一致。

#### (d) 套件运行结果（全部绿）

| 套件 | 结果 |
|---|---|
| `tests.api.test_r6_independent_evaluation_api` | 6/6 OK（9.4s，含此前失败用例） |
| `tests.api.test_r6_durable_engine_api` | 11/11 OK（36.5s，含新 handoff 脱敏测试） |
| `tests.api.test_r6_generation_return_http` + `tests.api.test_r6_unified_web_integration_api` | 12/12 OK（34.1s） |
| `tests.workflow.test_r6_durable_engine_review` | 10/10 OK（9.6s，含新冻结奇偶测试） |
| `tests.api.test_r6_experience_advisor_api` | 13/13 OK（62s） |
| tsx `r6-execution-detail-06b` + `r6-generation-return` | 30 pass / 0 fail（26s） |
| 我的探针 `probe_d5_handoff_contract.py` | 12/12 断言 PASS（并继承重跑 durable engine 全套 21 tests OK） |

未发现任何回归：advisor（经 `dag_handoff_detail`/`template_save`）、generation return（`dag_handoff_detail` 消费方，仅读 `state` 与嵌入脱敏行）、unified web、08A 评分全绿。

#### P3 记录（既有，非本 delta 引入，仅备案）
- `six_direction.py:2132` 的 `data_admission_is_not_execution_authorization` 键名若未来被路由进 `_redact_dag_detail` 面，其布尔声明值会显示为 `***REDACTED***`（当前端点不脱敏、digest 校验在原始行上完成，今日无影响）。同理 `deepseek.py` 的 Authorization 头 dict 属出站配置而非 read model。均不构成缺陷。

**NOT_RUN**：全量 Python 套件（并发门禁链负责）、Chromium 旅程、`npm run build`（按约束禁跑）、`r6-resource-eta.test.tsx`（本 delta 未触及）、08A evaluation 响应是否含被评模型原文的深度审计（属 08A 自身契约，非脱敏修复范围）。

**零修改工作树声明**。结束时 `git status --short`（HEAD=`b6253e0e329dda306793062b5f0ecf84b8d57ee5`）：
```
?? docs/evidence/r6/final/reviews/
```
唯一未跟踪项为归档目录（协调者/门禁链产物），非本人写入。本轮新增探针仅 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\final-review\r6-delta\probe_d5_handoff_contract.py` 与 `delta5.diff`。

### 协调者处置（Delta-5）

- PASS，P0=P1=P2=0，没有需要处置的新发现。复审员独立确认：HTTP 面不存在获取原始执行文本的途径（`?redact=false` 实测无效）；handoff 行 14 个非载荷字段与 `cursor` 逐字节不变；`handoff/preview` 回显对象只能是已证明知晓该 payload 的请求方。
- P3（`six_direction.py` 的 `data_admission_is_not_execution_authorization` 键名若未来被路由进脱敏面会被整值脱敏；`deepseek.py` 的出站 Authorization 头属配置而非读模型）为既有备案项，记录不改：前者当前端点不经 `_redact_dag_detail`，digest 校验在原始行上完成。
- 候选 `b6253e0` 的全量门禁全绿（Python 1509/1509、前端 335/335、17 条 Chromium 旅程各有通过记录、`check.py`）。其后的 soak 重跑发现 02A 发布重命名的 Windows 瞬时锁（第四轮）与一条未隔离根因的 390 宽间歇溢出（10C 回执 §10）。

## 第四轮（Delta-6）：`b6253e0` → `6761814`

### R6 Delta-6 复审 — base `b6253e0` → head `6761814`（1 个提交，4 文件）

**总体结论：通过（可接受）。重试语义正确且安全，与既有实现一致，发布点覆盖已完备，全部指定套件绿。发现 1 个 P3：数据集测试文件中新测试的 def 行意外吞掉了旧测试 `test_commit_requires_clean_external_admission_and_blocks_bad_data` 的 def（旧测试体并入新测试尾部，断言仍在执行但作为独立具名测试消失，且作者自己的证据文档仍引用旧名）。P0=0，P1=0，P2=0，P3=1。**

前置核对：`git rev-parse HEAD` = `67618146bf02275279b3f5a920328ba0a6aa22de`，tree = `d32fcbcd5c7e86f5b00b355eec9b5fb927013c62`，匹配；delta = 1 提交 4 文件（两处 src 各 +11/-1 含新增 `import time`，models 测试纯插入 +44，data 测试 +35/-1）。对工作树零修改（见末尾 status）。

#### (a) 重试语义 — 正确且安全

- **只重试 `PermissionError`**：`except PermissionError` 之外的一切（含 `FileExistsError`/`OSError(28)` 磁盘满）立即原样传播。作者测试实测 `OSError(28)` → rename 恰 1 次、sleep 0 次。
- **终止条件不吞错**：`if attempt == 5 or not stage_dir.exists(): raise` 用裸 `raise` 保留原异常。`not stage_dir.exists()` 防的是"stage 目录已被移走后无意义重试"——我用独立探针（probe_d6_stage_vanish.py：patch os.rename 为"先删 stage 再抛 PermissionError"）验证：**1 次 rename、0 次 sleep、立即 re-raise、无暂存残留、request_key 事后可用**（5/5 PASS）。
- **无重复/部分发布**：`published_dir`（含 `uuid4().hex[:12]` 唯一后缀）在循环外只计算一次；`os.rename` 目录操作原子，失败时目标不存在，重试复用同一目标；成功即 `break`。若 rename 成功后后续 DB 步骤失败：既有 `finally`（非本 delta 改动）在 `committed=False` 时同时清理 stage 与 published 两棵树（models:1153-1155 `published_dir=None` 初始化、typed_registry:3532 同构，均核读）；`with conn:`（sqlite3 连接上下文）异常回滚。**request_key 幂等保持**：`model_requests`/`dataset_requests` 的 INSERT 位于 rename 之后、同一事务内，失败即回滚、键未消费——两个新测试的"持续拒绝后同 key 重新提交成功"断言实测通过。
- 上限 6 次尝试、sleep 0.05+0.1+…+0.25（≤0.75s）有界，恰与 `_CHECKPOINT_RENAME_ATTEMPTS = 6`（state.py）一致。

#### (b) 与既有实现一致性 + 覆盖面扫描 — 一致，目录发布现已全覆盖

既有三处对照：`_rename_no_replace`（state.py:133-150，检查点发布，6 次、参数化、每次尝试前显式 non-overwrite 检查）；`candidates.py:367`（08B 候选发布，20 次 + 内容幂等 return-False）；`candidates.py:2463`（15 次 + `_copy_tree_immutable` 兜底）。新两处内联循环与该家族语义相同（仅 PermissionError、有界退避、fail-closed），次数与检查点一致；未复用 `_rename_no_replace` 是为避免 models/data 层反向依赖 workflow 层——可接受（轻微重复，至多 P3 卫生项）；无 copy 兜底与检查点行为一致（candidates 的兜底源于其自身幂等语义）。

**全量 `os.rename(`/`os.replace(` 清点（12 处）+ pathlib `.rename(/.replace(` 补扫（无新增）**：
- 目录"暂存→发布"类：typed_registry.py:3619、models/registry/__init__.py:1231（本 delta 补齐）；candidates.py:369、2465（已有重试）；service.py:5948（range(30)）、8589（range(25)）、5313（os.replace，range(25)）——**全部已具备重试，无遗漏**。
- 不重试且合理的小**文件**原子写：handoff.py:845（prompt 文件 tmp→p）、engine.py:847（receipt tmp→final）、state.py:2136、2171（terminal artifact tmp→target，先做 `target.exists()` 碰撞检查）。文件级 tmp 写不具备"新建目录树被 AV/索引器爬持"这一暴露面，失败即任务失败（fail closed），不重试合理；如需统一可作为后续 P3 事项，非必需。

#### (c) 测试是否绑定真实行为 — 绑定真实，无永真；但发现 1 个 P3

- `mock.patch("xmodel_ext.models.registry.os.rename")` 解析到该模块命名空间里的**真实 os 模块**并全局 patch `os.rename` → 生产代码 `os.rename(...)` 调用点确被命中；`real_rename = os.rename` 在 patch 前捕获、fallback 真做 rename。断言均为实义：rename/ sleep 次数（3/2、5、1/0）与实现（6 次尝试 → 最多 5 次 sleep）精确对应；staging glob 断言无残留；修订数恰 1；同 key 事后提交成功断言键未消费。`time.sleep` 同理全局 patch（单线程测试内安全）。无永真断言。
- **P3（def 意外吞并）**：`tests/data/test_r6_dataset_imports.py:242` 新 def 替换了旧 `def test_commit_requires_clean_external_admission_and_blocks_bad_data`。证据：`git show b6253e0:...` 该 def 在第 242 行存在，head 上 grep 计数 0；旧测试体（`p_file = self.src / "bad.jsonl"` 起，现 277-321 行）并入 `test_publish_rename_retries_transient_windows_lock_only` 尾部；文件内 `def test_` 计数 17→17（1:1 换名）。影响：断言**一条未丢**且实测通过（我逐条读过旧体 9 组断言——BLOCKED admission、原始 blob 字节、坏行号 [2,4]、`require_training_eligible` ValueError、clean candidate trainable——均与前置状态无关），但坏数据/清洁候选覆盖现在与 rename 探针耦合在同一个测试里（前置失败会遮蔽后续断言），且旧具名测试从清单消失。作者自己的证据文档 `docs/evidence/r6/03A-dataset-import.md:59` 仍引用旧测试名（"实测断言"），证明这是编辑失误且文档引用已过期。**建议修复**：在 `self.assertEqual(self.reg.commit(p2, ...).ref.revision, 1)` 与 `p_file = ...` 之间补回一行 `def test_commit_requires_clean_external_admission_and_blocks_bad_data(self):` 即可（一行拆分）。models 文件为纯插入（def 计数 12→13），无此问题。

#### (d) 实际运行结果（全部绿）

| 命令 | 结果 |
|---|---|
| `python -m unittest tests.models.test_r6_model_imports tests.models.registry.test_registry` | 23 OK（3.5s） |
| `python -m unittest tests.data.test_r6_dataset_imports tests.data.test_typed_registry` | 22 OK（13.0s，含合并后的重试+坏数据测试） |
| `python -m unittest discover -s tests/models -p "test_r6_model_import*.py"`（按给定命令原文） | 17 OK（3.8s）。注：加 `-t .` 会报 "Start directory is not importable"（tests/ 无 `__init__.py`），按原命令不加 `-t` 即可 |
| `python -m unittest tests.api.test_r6_import_environment_api` | 3 OK（8.2s） |
| `python -m unittest tests.api.test_r6_10d_cpu_journey_api` | 13 OK（127.6s） |
| 我的探针 `probe_d6_stage_vanish.py` | 5/5 PASS（含继承的 model imports 基建） |

**NOT_RUN**：10D soak 15×真实重跑（协调者所做）、Chromium 旅程、全量 Python 套件、`npm run build`（按约束禁跑）、真实 AV 句柄竞争复现（以故障注入替代，WinError 5 与 `PermissionError(13)` 同类映射已核）。

**零修改工作树声明**。结束时 `git status --short`（HEAD=`67618146bf02275279b3f5a920328ba0a6aa22de`）：仅 22 个未跟踪的 `docs/evidence/r6/final/*-b6253e0.json/.txt` + `reviews/`（并发门禁链/归档产物，非本人写入）。本轮新增探针仅 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\final-review\r6-delta\probe_d6_stage_vanish.py` 与 `delta6.diff`。

### 协调者处置（Delta-6）

- PASS，P0=P1=P2=0。复审员确认：只重试 `PermissionError`、终止条件不吞错（含「暂存目录已消失」探针）、无重复 / 部分发布、`request_key` 幂等保持；12 处 `os.rename` / `os.replace` 清点后目录发布点已全覆盖，文件级原子写不重试判定合理（备案，不改）。
- P3 属实，是协调者的编辑失误：插入数据集测试时把旧测试 `test_commit_requires_clean_external_admission_and_blocks_bad_data` 的 `def` 行当作锚点吞掉。`ac8780e` 补回该行（模块具名测试 17 → 18，相对 `b6253e0` 为纯插入），Delta-7 复核 CLOSED。
- 真实的杀毒句柄竞争未做定向复现，以故障注入替代；如实记录。

## 第五轮（Delta-7）：`6761814` → `ac8780e`

### R6 Delta-7 复审 — base `6761814` → head `ac8780e`（1 个提交，1 文件，+2/-0）

**Overall: PASS。Delta-6 的 P3 CLOSED，无新发现。P0=0，P1=0，P2=0，P3=0。**

前置核对：`git rev-parse HEAD` = `ac8780e8d9b452546c07e30aa939d831bbaf4e8e`，tree = `c482b8641c5e383ebcda4ad6111c1c52272ca0e5`，匹配。对工作树零修改（见末尾）。

#### (a) Diff 形态 — 符合
- `git diff 6761814 ac8780e --stat`：仅 `tests/data/test_r6_dataset_imports.py`，`1 file changed, 2 insertions(+)`（+2/-0）✓。
- 插入内容恰为空行 + `    def test_commit_requires_clean_external_admission_and_blocks_bad_data(self):`，位置在 `self.assertEqual(self.reg.commit(p2, ...).ref.revision, 1)` 之后、`p_file = self.src / "bad.jsonl"` 之前 ✓。
- `git diff b6253e0 ac8780e -- tests/data/test_r6_dataset_imports.py` 现为**纯插入**（+35 行 = 整个新重试测试，旧 def 及其函数体不再被改动）✓。

#### (b) 函数体与计数 — 全部符合
- `    def test_` 计数：b6253e0 = 17 → HEAD = 18 ✓。
- 旧测试函数体（def 行至下一个 `# ---` 分节注释前，51 行）与 b6253e0 版本 **byte-identical**（提取两侧行范围 `diff` 为空，提取物存于探针目录 `old_body_b6253e0.txt` / `old_body_head.txt`）✓。
- 新测试 `test_publish_rename_retries_transient_windows_lock_only` 以 `self.assertEqual(self.reg.commit(p2, project_id="proj", request_key="lock-2").ref.revision, 1)` 结束（head 273 行）✓。

#### (c) 运行结果
`PYTHONPATH=src .venv/Scripts/python.exe -m unittest tests.data.test_r6_dataset_imports -v` → **Ran 18 tests ... OK**（8.6s），且逐名确认两个关键测试均 ok：`test_commit_requires_clean_external_admission_and_blocks_bad_data ... ok`、`test_publish_rename_retries_transient_windows_lock_only ... ok`。

#### (d) 结论
- Delta-6 P3（def 被吞并）：**CLOSED** —— 具名测试恢复、函数体逐字节一致、18 个具名测试全绿，且全范围 diff（b6253e0→ac8780e）退化为纯插入。
- 新发现：无。
- 备注（非阻塞，沿用 Delta-6 备案）：`docs/evidence/r6/03A-dataset-import.md:59` 对旧测试名的引用现在重新有效，无需改动。

**NOT_RUN**：全量套件/门禁链其余部分、Chromium 旅程（均由并发门禁链负责；本轮按约定只跑指定单文件套件）。

**零修改工作树声明**。结束时 `git status --short`（HEAD=`ac8780e8d9b452546c07e30aa939d831bbaf4e8e`）：仅 22 个未跟踪项，全部为并发门禁链/归档产物（`docs/evidence/r6/final/*-b6253e0.json/.txt` 与 `reviews/`），非本人写入。本轮新增文件仅探针目录下两个函数体提取物（`old_body_b6253e0.txt`、`old_body_head.txt`）。

### 协调者处置（Delta-7）

- PASS，P0=P1=P2=P3=0，没有需要处置的新发现。最终候选 `ac8780e` 的全量门禁结果见 `docs/evidence/r6/10C-integration-delivery.md` 与 `final/full-python-regression-ac8780e.txt`。
