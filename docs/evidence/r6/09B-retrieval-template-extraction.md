# R6 09B 检索与提取模板 — 实现与验证证据

> **独立审查状态：FAIL（P0=0、P1=10、P2=10，审查对象 `11a085d` / 后继 `6bfd3f1`）。** 原 Python/TS/Chromium 通过数不能覆盖脱敏、硬件新鲜度、objective 相似性、Chat 可恢复性、原子幂等和正式入口不变量。修复与新一轮复审完成前，本文件只记录 Builder 实现和独立负例，不构成 Gate PASS。
> **勘误与后继状态（09B 修复轮）**：第 3 行的 FAIL 结论对应历史提交 `11a085d`（审查失败记录于 `59e0f6b`）。下方正文中 Phase 1 的测试数（09B Python 25、合并 124、TS 9、Chromium 58、`npm test` 267）与挂载方式（手动 `include_router`、临时 Vite 宿主）均为 Phase 1 历史快照，不是当前状态。
> **当前权威状态**：09B P1/P2 修复提交 **C1 = `799072b528db89327afda98552667581c833309c`**（分支 `task/i106-r6-local`，已推送并核验 GitHub 远端 SHA 一致）已将 router 内建于 `create_app`、面板内建于 `App.tsx` `templates` 路由，并完成新一轮 C1 隔离工位全量验证。逐项修复映射、精确 C1 验证结果（09B Python 37、合并 136/136、TS 13/13、`npm test` 288/288、`probe_pure` 12/12、probe_service 11/11（#3 测试脚本缺少 try/except 说明见专节）、真实 `App.tsx` Chromium 64/64）与源文件指纹见 **`docs/evidence/r6/09B-review-fix-evidence.md`** 及随证据提交更新的 **`09B-browser-report.json`**。
> **git 状态勘误（对应 P2-10）**：第 42 行与第 163 行描述的是 Phase 1 构建会话当时的动作（构建者本人未执行 commit/push），并非文件自身的版本状态——本文件本身已随 `11a085d` 提交并推送到 `task/i106-r6-local`；修复轮 C1 亦已提交并推送。详见 `09B-review-fix-evidence.md` 的 git 核验记录。

> **第二轮独立复审：CHANGES_REQUIRED（P0=0、P1=2、P2=6，审查对象 C2=`30f1e1d`）。** 默认跨领域降级与“无相似项”矛盾，提取幂等键漏绑 session/persist；另有摘要墙钟、拒绝崩溃一致性、预校验和 refs/元数据边界。修复完成并再次复审前，C1/C2 的 Builder 全绿不构成 Gate PASS。

## 1. 范围、任务卡与落点

- 任务卡：`docs/implementation/0.1.0/R6/L3.md` §09B（`09B 检索与提取模板`），`dag.json` 节点 `09B`（`depends_on: ["09A","05B","08A","01D"]`，资源标签 `LLM`，`review: required`）。
- 接口：`objective + facts → Advice + refs`；`run → draft`。
- 已核读前置：
  - **L3 / L2**：`docs/implementation/0.1.0/R6/L3.md` §01D/05B/08A/09A/09B/09C、`L2.md`（数据与身份、API 拟定增量、执行语义第 4 条「观察、假设、复验、推荐、矛盾、失效分别存依据与适用条件，推荐必须可追溯和可拒绝」「保存模板时移除绝对路径、凭据、运行状态和样本正文」「排除瞬时…时间」）。
  - **09A（独立 PASS `3852c9d`）**：`src/xmodel_ext/contracts/experience.py`（`Fact`、`RunExperience`、`validate_fact`、`validate_run_experience`、`fact_from_attempt_event`、`experience_from_run_terminal`）与 `src/xmodel_ext/workflow/state.py` 只读接口（`experience_facts`、`experience_fact`、`run_experiences`、`run_experience`）。证据 `docs/evidence/r6/09A-experience-ledger.md`。
  - **08A**：`src/xmodel_ext/evaluation/independent.py`（`IndependentEvaluationService`、`IndependentEvaluationService.list_runs/get_run` 的底层表 `independent_eval_runs`、`verify_scorecard_digest`、`scenario_catalog`、`evaluate_model_refs`）及 `docs/evidence/r6/08A-independent-evaluation.md`。
  - **`contracts/advisor.py`**：既有 R4.5 / T06B（`advise_goal`、`advise_parameters`、`apply_parameter_suggestions` 等）语义全部保留。
  - **`ChatStore`**：`src/xmodel_ext/workflow/extension_sdk.py`（`post_message`、`import_draft`、`current_draft`、`_chat_proposal`、`_chat_refs`、`_FORBIDDEN_DRAFT_KEYS`、`_CHAT_INTENTS`）。
  - **05B / 05A**：`apps/web/src/templates`（`model.ts` 的 `normalizeTemplateProposal`、`cleanChatProposal`、`sanitizeTemplateForSave`、`sessionForEntity`，`client.ts`，`controller.ts`，`TemplateDesigner.tsx`），`src/xmodel_ext/contracts/template_graph.py`（`validate_template`、`sanitize_template`、`DEFAULT_EXECUTION`、`TemplateRevision`）与 `src/xmodel_ext/contracts/revisions.py`（`RevisionStore` CAS 与只增不改触发器）。

### 文件清单与权限遵守

| 文件 | 变更类型 | 说明 |
|---|---|---|
| `src/xmodel_ext/contracts/advisor_r6.py` | 新增独立纯合同模块 | 纯确定性检索/建议/拒绝过滤与 diff/正反例 Chat 内容/`run→draft` 脱敏与校验，无 SQL/网络副作用 |
| `src/xmodel_ext/contracts/advisor.py` | 仅文件末尾追加（+58 行） | re-export 与薄封装 `advise_experience`、`retrieve_experiences`、`extract_template_from_run`、`build_advice_chat_content`、`diff_experience_advice`、`verify_advice_digest`、`describe_experience_advisor` 等；既有代码 0 行删除/修改 |
| `src/xmodel_ext/workflow/experience_advisor.py` | 新增独立后端模块 | `ExperienceAdvisorService`、`get_experience_advisor_service`、`create_experience_advisor_router`、`ExperienceAdvisorError` |
| `apps/web/src/IterationPanel.tsx` | 仅文件末尾追加（+6 行） | 原 `IterationPanel`（第 1–65 行）0 改动；追加 `ExperienceAdvisorPanel`、类型与 client 工厂 re-export |
| `apps/web/src/templates/ExperienceAdvisorPanel.tsx` | 新增正式 UI 组件 | React + Ant Design + de-ui（`ElementChat`）正式组件，内嵌真实 `TemplateDesignerPanel` 桥接 |
| `apps/web/src/templates/experienceAdvisorTypes.ts` | 新增 | TS 契约、严格解析器、跨项目/执行权/Chat 禁键 fail-closed 校验 |
| `apps/web/src/templates/experienceAdvisorClient.ts` | 新增 | `ExperienceAdvisorClient` 与 HTTP client（自带 JSON Content-Type，不改 `api.ts`） |
| `apps/web/src/templates/experienceAdvisorModel.ts` | 新增 | 纯请求/过滤/目标构造、幂等键、标签与 `summarizeRejectDiff` |
| `apps/web/src/templates/TemplateDesigner.tsx` | 最小向后兼容增量（`+25/-1`） | 新增可选 `initialSessionId?: string` prop 与桥接 effect；不传该 prop 时执行原 `controller.refresh()`，行为与 05B 完全一致 |
| `apps/web/src/templates/controller.ts` | 最小向后兼容增量（可选第三参） | `setSessionId(tab, sessionId, opts?: {force?: boolean})`；2 参数调用行为与旧版一致 |
| `apps/web/src/templates/index.ts` | 仅文件末尾追加 re-export（+17 行） | 05B 原有导出 0 改动 |
| `apps/web/src/templates/EXPERIENCE_ADVISOR_MOUNT.md` | 新增挂载说明 | 后端/前端正式挂载代码片段、Props 表、路由表、语义契约、边界与复跑命令 |
| `tests/contracts/test_r6_experience_advisor.py` | 新增测试 | 21 项纯合同先测 |
| `tests/api/test_r6_experience_advisor_api.py` | 新增测试 | 4 项真实 `ApplicationService`+`TestClient`+SQLite 集成测试 |
| `tests/contracts/r6_09b_web_fixture.py`、`tests/contracts/fixtures/r6_09b_web_fixtures.json` | 新增 fixture 生成器与输出 | 固定 `now` 与 run id，重跑字节级一致 |
| `tests/ui/integration/r6-experience-advisor.test.tsx` | 新增 TS 测试 | 9 项（纯模型/解析器、SSR 零调用、真实 uvicorn TCP 原生 fetch） |
| `tests/ui/integration/r6_09b_browser.py` | 新增浏览器验证脚本 | 真实 Chromium 1280/390 旅程，零 route mock，临时 Vite 包隔离输出 |

**明确未写**（遵守「不要改」约束）：
- 本代理从未对以下文件执行写入：`apps/web/src/App.tsx`、`apps/web/src/ToolWorkspace.tsx`、`apps/web/src/RunWorkbench.tsx`、`apps/web/src/api.ts`、`src/xmodel_ext/workflow/service.py`、`src/xmodel_ext/api/__init__.py`、`src/xmodel_ext/workflow/state.py`。
- 未修改 08A（`independent.py`、`directional.py`、`data_evolution.py`、`QualityPanel.tsx`）、08B（`candidates.py`、`apps/web/src/models/**`、`selection.py`）或 FIT 相关文件。
- 【Phase 1 构建会话历史记录】会话开始时共享工作区已存在其他代理的未提交修改与后续提交（会话起点 HEAD 为 `6243439`）；Phase 1 构建者本人当时未执行 `git commit`/`git push`，随后由协调者提交并推送为 `11a085d`（因此本文件实际已在 git 历史与远端分支中）。当前修复轮 C1=`799072b528db89327afda98552667581c833309c` 已提交并推送。

## 2. 核心语义与硬门禁

1. **双查看范围与五维过滤**：
   - 计划内查看（`scope="plan"`，支持 `plan_id` 或 `plan_digest`；服务解析时校验计划属于当前项目，不存在或跨项目统一 404 `PLAN_NOT_FOUND`）与项目内全局检索（`scope="global"`，**仅限当前项目**，跨项目不可见也不合并）。
   - 过滤字段：`model`（模型 id / digest 子串）、`language`（语言码或方向如 `zh`、`zh-my`）、`domain`、`hardware`（GPU 名、设备 UUID、`resource_kind` 如 `cpu`、`capability_level`）、`deployment`，外加 `method`、`template_id`、`outcome` 与自由文本 `query`。
   - 所有排除项给出精确原因码（`MODEL_MISMATCH`、`LANGUAGE_MISMATCH`、`DOMAIN_MISMATCH`、`HARDWARE_MISMATCH`、`DEPLOYMENT_MISMATCH`、`OUTSIDE_PLAN_SCOPE` 等）并汇总于 `exclusion_reason_counts`。
2. **跨项目 fail-closed**：
   - 纯函数输入的 Fact/RunExperience（`CROSS_PROJECT_EVIDENCE`）、objective 信封或扁平字段（`CROSS_PROJECT_OBJECTIVE`）、rejection（`CROSS_PROJECT_REJECTION`）、08A evaluation（`CROSS_PROJECT_EVALUATION`）、run/plan_body（`CROSS_PROJECT_RUN`/`CROSS_PROJECT_PLAN`）一旦 `project_id` 不符立即抛 `FieldError`（子类 `ContractError`），HTTP 映射 400。
   - URL 路径跨项目资源统一 404（`RUN_NOT_FOUND`、`PLAN_NOT_FOUND`），不泄露资源是否存在；`ChatStore._chat_refs` 的项目一致性再次由 01D 自身触发器/检查把关。
   - 前端解析器对响应 `project_id` 不一致或携带 `runnable=true` / `training_authorized=true` / `execution_started=true` 等权限标志的响应直接抛错拒绝渲染。
3. **正反证据、单次观察不直升推荐、相反证据**：
   - 正向支持只取 `status=="SUCCEEDED"`、`settled`、显式 `metrics.negative_result is False` 或 `quality_status=="POSITIVE"` 且环境快照未过期的 09A Fact。`SUCCEEDED` 本身、`policy_skip`、`negative_result=None`、`FAILED` 均不作正向支持（策略跳过实测 `polarity_kind="POLICY_SKIP"`）。
   - 晋级门槛：同一参数取值须由 `>= min_distinct_runs`（默认 **2**）个不同 `run_id` 支持；同一 `run_id` 的多次 attempt / 多条 Fact 不增加 `distinct_run_count`。不足时仅进入 `hypotheses`（`promoted=false`），`suggestions=[]`、`state="UNKNOWN"`、`keep_preset=true`。
   - 相反证据：同一参数同一取值在匹配条件下同时存在正例与新鲜负例 → `contradictions` + `CONTRADICTED_EVIDENCE`，该参数 `UNKNOWN` 保留基线并同时引用正反 `refs`；不同取值的负向事实及非晋级 08A Decision 进入 `counterexamples` 并提升不确定性（双向相反 `PARTIAL_IMPROVEMENT` → `RETAIN_BASELINE` 已实测进入反例）。
   - 08A Scorecards/Decision 只读接入并逐张验证 `scorecard_digest`、重算验证 `decision_digest`（篡改即 400 fail-closed）；`PENDING_REVIEW` 计入 `pending_reviews`、绝不算正例，在 `require_semantic_complete=true` 时拦截建议（`EVALUATION_SEMANTIC_PENDING`）。所有 09B 建议固定 `adoption="NOT_DETERMINED"`、`model_replaced=false`。
4. **过期硬件**：
   - 快照 `stale=True`、HOLD+UNKNOWN，或 `now - sampled_at > ttl_seconds`（含 `< -5s` 时钟偏移）判为 `STALE`。过期硬件的正向事实进入 `stale_hardware` 列表并在 `refs` 标 `usable_for_support=false`（`reason="STALE_HARDWARE_SNAPSHOT"`），**不作为正向支持**（即使其观测取值原本够 2 个运行也不晋级，已用 `lr=0.006` 两条过期正向运行实证未晋级）。
5. **无相似项明示**：
   - 0 匹配时 `no_similar_experience=true`、`state="NO_SIMILAR_EVIDENCE"`、`suggestions=[]`、`hypotheses=[]`、`keep_preset=true`、`reason_codes` 含 `NO_SIMILAR_EXPERIENCE`，`recommendation_notice` 与 UI Alert 明示「无相似经验（明示无相似项）」，绝不编造。
6. **拒绝建议与前后差异**：
   - `POST /reject` 强制 `confirmed===true`、非空 `reason`（脱敏后存储）与 `request_key` 幂等；`experience-advisor.sqlite3` 中 `advisor_decisions` 与 `advice_snapshots` 两张表均带 SQLite `BEFORE UPDATE` / `BEFORE DELETE` `RAISE(ABORT)` 触发器（测试直接 SQL 执行 UPDATE/DELETE 均抛 `sqlite3.IntegrityError`）。
   - 拒绝范围 `rejection_scope_digest` 绑定 `project_id + 核心目标（languages/directions/domain/deployment）`，不受 `quality_priorities` 表示差异或普通过滤微调影响；粒度绑定 `suggestion_key`（含参数值）与 `suggestion_id`，其他取值或其他目标不受影响（均有测试）。
   - 响应返回 `before`（优先取服务端 `advice_snapshots` 原始快照，严格 `verify_advice_digest` 校验客户端传来的 advice）、`after`（同一 `objective/filters/now` 重算）与 `diff`（状态变化、建议移除列表、参数建议值与回退值前后、`changed_fields`、`facts_unchanged`、`evidence_preserved`）。09A Fact 摘要前后逐项一致，拒绝不抹除正反证据引用。
   - 跨语言 JSON 摘要稳定：Python `60.0` 与 JS `60` 的整数值浮点差异经 `_canon_numbers` 规范化消除；瞬时 `evaluated_at` 与相对 `age_seconds` 按 L2「排除瞬时时间」规则排除在 `advice_digest` 之外，语义新鲜度判定字段全部保留在摘要内；实测浏览器 JS 回传 advice 可正常通过拒绝校验与 Chat `request_key` 幂等回放（不触发 409）。
7. **Chat 引用正反例**：
   - 写入 01D `ChatStore`（复用 `app_service._chat_store()` 同一个 `chat.sqlite3`），建议对话 `intent="diagnostic"`（可选 `objective`），模板草案 `intent="template"`。
   - `proposal` 递归不含 ChatStore 禁键（`run_id` 键改名为 `source_run_id` 后再过 `_chat_proposal`），< 262144 字节；`positive_examples` 与 `counterexamples` 携带精确 `fact_id`/`fact_digest`；用户消息 `text` 同时列出 `正例（N 条）` 和 `反例（M 条）` 及完整 `fact_id`（0 反例明示 `反例（0 条）`）。`refs` 仅传严格通过 `RevisionRef` 的 `{project_id, kind, id, revision, digest}`（≤32）。
   - 全部写入 `execution_started=false`、`training_authorized=false`；重复同内容 Chat 请求由后端默认 `adv-<advice_digest[:32]>` 幂等回放，不重复追加消息。
8. **`run → draft` 移除路径与密钥后提取模板**：
   - 从运行持久化的真实 06A DAG `graph` 提取节点与边（矩阵展开 `base_id` 去重、边端点归一化、去除矩阵 `consumers` 的槽位 port 规范化），产出标准 `TemplateRevision` 与 05B 可直接加载的 `chat_proposal`。
   - 递归移除密钥键（`api_key`/`hf_token`/`password`/`access_token` 等）、路径键（`*_path`、`*_dir` 等）、运行态键（`run_id`/`attempt_id`/generation/`recovery` 等）、脚本键、样本正文键（`sample_text`/`predictions` 等）与自动晋级/权限字段；任何绝对路径字符串值或含内联密钥的参数值**整字段删除**并记入 `unbound_fields`（要求计划期绑定），不在可执行参数中留占位串。自由文本内联密钥/路径替换为 `<REDACTED_SECRET>` / `<REDACTED_PATH>`。移除报告绝不回显原始密钥或路径值（`removed_values_recorded=false`）。`seed=0` 完整保留。
   - `validate_template` 实测 `valid=true`；`save_template=true` 时先校验后走真实 `service.template_save`（CAS `expected_revision` 冲突 409，05B `GET /templates/{id}` 与 `POST /templates/validate` 复核 revision 1 可读可验）。模板草案会话可由内嵌正式 `TemplateDesignerPanel`（经可选 `initialSessionId`）或 05B 侧栏手动输入会话 ID 打开。

## 3. 先测（红）与后绿证据

遵循 L3「先测」要求，先编写测试再写实现，并在模块尚不存在时运行取得真实失败（红）日志：

| 阶段 | 命令 / 结果 | 日志位置（临时目录，会按策略清理） |
|---|---|---|
| 纯合同先测（红） | `python -m unittest tests.contracts.test_r6_experience_advisor -v` → `ModuleNotFoundError: No module named 'xmodel_ext.contracts.advisor_r6'`，`FAILED (errors=1)`，`exit=1` | `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-red-pure.log` |
| API 集成先测（红） | `python -m unittest tests.api.test_r6_experience_advisor_api -v` → `ModuleNotFoundError: No module named 'xmodel_ext.workflow.experience_advisor'`，`FAILED (errors=1)`，`exit=1` | `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-red-api.log` |
| 实现后中间迭代 | 修复了测试断言过窄（`dirty_run` 同为正向 lr 导致独立运行数为 3 而非 2）、拒绝范围绑定完整 objective 导致跨表示拒绝失效等问题（拒绝范围已改为核心目标绑定并全绿） | 会话实测记录 |

## 4. 最终验证计数（冻结代码实测）

环境：Windows win32，Python `.venv`（Python 3.13），Node v24.21.0（tsx 4.21.0 / TypeScript 5.9.3 / Vite 7.2.2），Playwright Chromium `chromium-1234`（`C:\Users\cc\AppData\Local\ms-playwright\chromium-1234\chrome-win64\chrome.exe`）。

| 检查 | 结果 | 实测计数与证据 |
|---|---|---|
| 09B 纯合同 `tests/contracts/test_r6_experience_advisor.py` | PASS | 21/21（相反证据、未知指标/策略跳过不计正例、单 run 多次尝试不晋级、2 独立运行晋级与摘要确定性、无相似明示、五维过滤与原因码、计划内/全局范围、过期硬件排除与显式 stale 标志、4 类跨项目拒绝、拒绝前后 diff 与范围隔离、Chat 正反例与 ChatStore 规则、08A 正反/待审/篡改摘要、run→draft 脱敏/矩阵去重/跨项目） |
| 09B 真实服务/API `tests/api/test_r6_experience_advisor_api.py` | PASS | 4/4（真实 05C 两次计划回放→1 次只出假设→2 次 `SUGGESTED`→Chat 正反例真实 01D 路由可读→拒绝前后 diff、幂等回放/409/未确认 400/篡改 400、重启后仍抑制、跨项目 404/400、L2 路由；真实脏运行提取脱敏并写入 ChatStore + `RevisionStore` 且可经 05B 现有路由读取校验；真实 07A 过期快照经 09A 投影后排除；真实持久化 08A 读取；注入 provider 正常/超时/泄漏三态；拒绝账本 SQL 触发器拒改与 Windows `rmtree` 句柄释放） |
| 既有 T06B advisor 回归 `tests/contracts/test_r45_advisor.py` | PASS | 23/23 |
| 邻域回归：09A `test_r6_experience_ledger`（41）+ 01D `test_r6_chat`（7）+ 08A `test_r6_independent_eval`（28） | PASS | 76/76 |
| **最终 Python 合并运行**（以上 6 个模块一次执行） | **PASS** | **`Ran 124 tests ... OK`，exit 0**（日志 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-final-all-py.log`） |
| TypeScript `pnpm exec tsc --noEmit` | PASS | exit 0（`09b-final-tsc.log`） |
| 09B TS / SSR / 真实 uvicorn TCP `r6-experience-advisor.test.tsx` | PASS | 9/9（`exit=0`，`09b-ts-test.log`） |
| 前端全套 `npm --prefix apps/web test`（无并发负载实测） | PASS | **`tests 267, pass 267, fail 0`，exit 0**（`09b-final-frontend-all.log`；包含全部 05B/其他模块测试，证明 `IterationPanel`、`TemplateDesigner` 可选参数与 `templates/index.ts` 追加导出零回归）。补充：一次有并发负载运行时曾为 257/258，唯一失败为他方 03B `r6-exchange.test.tsx` `executeRclone` 超时计时抖动（与 08A 证据记录过的已知抖动相同）；单独重跑 `exchange + 09B` 为 25/25 PASS，随后无并发全套 267/267 PASS。 |
| 生产 Vite 构建（隔离输出目录，不覆盖共享 `apps/web/dist`） | PASS | `pnpm exec vite build --outDir D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09b-vite-dist-final` → exit 0（`09b-final-vite.log`，仅既有 chunk 体积警告） |
| **真实 Chromium 1280×900 / 390×844** | **PASS** | **1280: 29/29，390: 29/29，合计 58/58，exit 0** |

### 真实 Chromium 1280 / 390 细节（无 route mock、非演示页）

- 复跑脚本：`tests/ui/integration/r6_09b_browser.py`；正式运行工作目录 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-browser-final`（所有临时产物均在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-*` 下）。
- 挂载方式（诚实边界说明）：
  - 因按权限约束不改 `App.tsx`/`ToolWorkspace.tsx`/`RunWorkbench.tsx`，脚本用 Vite 将**正式未改动的 `ExperienceAdvisorPanel`（从 `apps/web/src/IterationPanel.tsx` 导入，验证 L3 落点 re-export）** 打包到 `--work/mount-dist`（绝不读写 `apps/web/dist`），由同源真实 `create_app(svc)` FastAPI（`include_router(create_experience_advisor_router(...))`）通过 `uvicorn` loopback TCP 提供静态包与 `/api/v1`；挂载页本身仅是提供 `project` 查询参数给正式组件的薄宿主（与 08B 验证方式相同），并在组件内真实嵌套打开**正式未改动的 `TemplateDesignerPanel`**。
  - **0 次 `page.route` 调用**（`mock_routes_used=false`、`playwright_route_calls=0`），无前端响应 mock。
- 服务端与种子（全部真实存储）：
  - 真实 `ApplicationService` + SQLite；环境探针 `svc.environments.probe` 被替换为「调用即抛错」，全程 `environment_probe_calls=0`（证明 0 GPU 探测）。
  - 每个宽度使用**同服务下独立的新项目**（1280 与 390 项目隔离互不污染）：真实保存目标；真实 05C `plans/preview`→`POST /templates`/`plans`→`confirm`→HOLD→`background=True` dispatch 完成正例计划运行 #1 与负例计划运行；真实 `StateStore.start_dag_run` + `run_dag_graph` 在进程内完成 1 条带绝对路径/密钥/命令字符串/样本原文的运行（`engineering.cpu_scripted` 只读取声明的 `emit`，从不执行 `command` 字符串）；2 条绑定 07A 真实环境行但快照 `sampled_at` 为 2 小时前（`ttl_seconds=60`）的真实运行（快照在执行入库时未手改 `stale` 标志，纯粹按运行时刻采样年龄自然过期）；以及经 `IndependentEvaluationService.evaluate` 真实持久化的 2 条 08A 评测（`bidirectional_improve` 与 `semantic_degraded`）。
- 每个宽度浏览器实测旅程（两宽度均独立完整走通）：
  1. 打开正式面板自动真实检索与 08A `Scorecards/Decision` 页签（显示真实 outcome 与 `adoption=NOT_DETERMINED`）。
  2. `计划内查看` 切计划检索（仅返回该计划运行）+ 其他项目路径查本计划返回 404；恢复全局。
  3. 五维过滤（model/language/domain/hardware/deployment）同时匹配真实事实；`hardware=NO_SUCH_GPU_999` 触发 `无相似项明示` Alert。
  4. 单次观察：仅 1 个新鲜正向运行（`lr=0.002`）→ `state=UNKNOWN`、`suggestions=[]`、假设显示 `learning_rate ... 1/2` 独立运行；Chat 写入 01D `ChatStore`，UI transcript 与既有 `GET /chats/{session}/messages` 路由均含正反 `fact_id` 与 `positive_examples`/`counterexamples`。
  5. **第二次同计划回放**（真实 HTTP 再跑一次同一 `plan_digest` 到 `COMPLETE`，新 `run_id`）→ UI `state=SUGGESTED`、`learning_rate=0.002` 且 2 个独立运行。
  6. **拒绝前后差异**：UI 选择 `learning_rate`、填原因、勾选确认（`confirmed=true`）→ 提交拒绝 → `SUGGESTED → UNKNOWN`、建议数 `1 → 0`、`facts_unchanged=true`、`evidence_preserved=true`、拒绝原因可见；再点 `生成建议` 仍抑制。最后脚本用 `store.experience_facts` 核对最初所有 Fact 的 `fact_id→fact_digest` 逐项未变。
  7. **过期硬件**：`hardware=V100` 过滤显示「过期快照（不作正向支持）」标签；`stale_hardware` 非空且其 Fact 在 `refs` 中 `usable_for_support=false`，过期取值 `lr=0.006` 未晋级。
  8. **相反证据**：追加一条同值 `lr=0.002` 的真实负向运行后点击生成建议 → UI 显示 `相反证据冲突` Alert、`CONTRADICTED_EVIDENCE` 且 `learning_rate` 不晋级，正例与反例引用均非空。
  9. **提取模板与 05B 接续**：对含密钥与绝对路径的真实运行执行提取并勾选保存模板版本 → `valid=true`、移除密钥/路径计数非零、`model_path`/`api_key` 在 `unbound_fields`、页面渲染 JSON 与返回 `template` 中均无原始密钥/路径/样本正文；05B `GET /templates/{tid}` 确认 revision 1 持久化；点击「在 05B 模板设计器中打开此会话」→ 内嵌正式 `TemplateDesignerPanel` 显示 `session: tpl_...`、`Chat 草案 r2` / `已从 Chat 恢复共享草案 revision 2`、`模板 ID` 输入框值精确等于提取的 `template_id`（如 `tpl-09b-ex-390`）。
  10. 跨项目隔离（浏览器内 `fetch`）：跨项目提取运行 404、跨项目计划查询 404、其他项目全局列表 `matched_total=0`（对应预期的 404 浏览器资源 console 提示单独记入 `console_expected_404s`，不计入非预期错误）；键盘 `Tab` 焦点可到达控件；刷新页面后持久账本恢复检索；`09A` 原始 Fact 摘要前后不变。
  11. 布局与零错误：每次关键步骤检查 `document.documentElement.scrollWidth <= width`（1280 与 390 全程满足）且所有可见 `.ant-card`/`.ant-alert` 不越出视口；最终断言 `page_errors=0`、`console_errors_unexpected=0`、`request_failures_unexpected=0`、`http_5xx_responses=0`（两宽度均为 0，请求 abort 也为 0）。

### 持久证据文件（`docs/evidence/r6/`）

- `09B-browser-report.json`：完整 58 项 check 明细、错误/响应统计与边界声明（已检索确认不含任何测试密钥/路径原文）。
- 两宽度各 5 张截图（共 10 张，来自最终 `09b-browser-final` 这一次 PASS 运行）：
  - `09B-advice-suggested-1280.png` / `09B-advice-suggested-390.png`（两次回放后 SUGGESTED 与过期硬件提示）
  - `09B-reject-diff-1280.png` / `09B-reject-diff-390.png`（拒绝前后差异、已拒绝项与正反例引用）
  - `09B-contradiction-1280.png` / `09B-contradiction-390.png`（相反证据阻止晋级）
  - `09B-extract-template-1280.png` / `09B-extract-template-390.png`（run→draft 脱敏提取与模板保存）
  - `09B-designer-opened-1280.png` / `09B-designer-opened-390.png`（05B 正式设计器打开提取的 ChatStore 草案）
- 临时完整截图（每宽度 8 张，含单次观察、无相似项、过期硬件过滤等）保留在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-browser-final\evidence\`（临时目录，可能按周期清理，不作为长期唯一依赖）。

## 5. 关键文件指纹（SHA-256 前 16 位，冻结核对用）

| 文件 | sha256[:16] |
|---|---|
| `src/xmodel_ext/contracts/advisor_r6.py` | `2f3ca6dfcfc6245b` |
| `src/xmodel_ext/workflow/experience_advisor.py` | `3313782376606272` |
| `src/xmodel_ext/contracts/advisor.py` | `60cfe3607755d845` |
| `apps/web/src/IterationPanel.tsx` | `d972a4f64750461a` |
| `apps/web/src/templates/ExperienceAdvisorPanel.tsx` | `a68e24a210fa60b6` |
| `apps/web/src/templates/experienceAdvisorTypes.ts` | `62acb9f4e07d2b00` |
| `apps/web/src/templates/experienceAdvisorClient.ts` | `15c938212c6e216c` |
| `apps/web/src/templates/experienceAdvisorModel.ts` | `aee8191b9ac5e803` |
| `apps/web/src/templates/TemplateDesigner.tsx` | `d3db6022500ba67b` |
| `apps/web/src/templates/controller.ts` | `8b19a09b4abb2ef3` |
| `apps/web/src/templates/index.ts` | `49cd3e369c6b11a0` |

> 上述 11 个源文件哈希均取自最终冻结状态实算；10 张归档 PNG 已逐字节比对确认与最终一次 PASS 运行目录 `09b-browser-final/evidence/` 中的截图完全一致。

## 6. 证据边界 / What was NOT proven（明示 NOT_RUN）

1. **真实外部 LLM、付费 API、真实本地大模型推理：NOT_RUN**。未调用任何外部/付费 API，未加载本地 LLM 权重做推理，未发送任何外部网络请求。默认 advisor 为纯确定性离线规则引擎（`real_llm="NOT_RUN"`、`mode="DETERMINISTIC_OFFLINE"`）。注入 provider 测试仅证明「注入回调有界接线」语义（只影响辅助文本、不改参数与 refs、超时保留事实、密钥/路径脱敏），测试回调是 Python 测试替身/注入本地函数，**不是**真实 LLM 证据。
2. **真实 GPU / V100 训练与吞吐、真实手机端质量：NOT_RUN / NOT_PROVEN**。全程 CPU 工程执行与 CPU 测试；环境探针被禁用为抛错（`environment_probe_calls=0`）。正/负例事实来自 `engineering.cpu_scripted` 工程回执的声明 `emit` 指标与 08A 受控 fixture 评测（`engineering_fixture`），只证明账本检索、门禁、引用、模板脱敏和拒绝状态机，不证明真实模型质量提升。过期硬件新鲜度检查验证的是快照 TTL/陈旧门禁逻辑，不代表 V100 实测吞吐。
3. **真实 COMET 与人工盲审语义认证：NOT_RUN**。09B 只读引用 08A 已持久化 Scorecards/Decision 的摘要与状态门禁（08A 自身 `real_comet`/受控标注边界沿用 08A 声明）；`PENDING_REVIEW` 一律不当作质量收益，所有 `adoption="NOT_DETERMINED"`，未执行人工采纳、未替换模型、未部署、未自动启动训练。
4. **付费外部模型生成样本、真实训练运行准入：NOT_RUN**。09B 的草稿、建议、模板保存和确认均不授予 `runnable`、`training_authorized`、`training_admission_granted`（全为 `False`），不预检、不启动执行；保存模板只写 `RevisionStore` 不可变行。
5. **治理 Gate 与提交**：
   - `dag.json` 09B 声明 `review: required`。本报告是 Builder 证据，**不是独立审查 PASS**；独立代码审查在本 Builder 上下文中 **NOT_RUN**（协调者已安排在独立上下文进行审查，由独立审查者给出结论）。
   - 【勘误后当前状态】Phase 1 构建会话内按当时任务要求未由构建者本人执行 `git commit`/`git push`，但随后协调者已将 Phase 1 提交为 `11a085d` 并推送（远端写入 `NOT_RUN` 仅对 Phase 1 会话时刻成立，对本文件当前的 git 状态不成立）。09B 修复轮 C1 `799072b528db89327afda98552667581c833309c` 已提交并推送至 GitHub `origin/task/i106-r6-local`（经 `ls-remote` 核验一致；未强推、未重写历史），证据文件由紧随的证据提交 C2 入库。

## 7. 复跑命令（仓库根 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`）

```bash
# Python 09B + T06B + 邻域回归
PYTHONPATH=src .venv/Scripts/python.exe -m unittest \
  tests.contracts.test_r6_experience_advisor \
  tests.api.test_r6_experience_advisor_api \
  tests.contracts.test_r45_advisor \
  tests.workflow.test_r6_experience_ledger \
  tests.workflow.test_r6_chat \
  tests.evaluation.test_r6_independent_eval

# fixture 可复现核对（覆盖写出，内容字节级一致）
PYTHONPATH=src .venv/Scripts/python.exe tests/contracts/r6_09b_web_fixture.py

# 前端检查与测试
cd apps/web
pnpm exec tsc --noEmit
pnpm exec tsx --test ../../tests/ui/integration/r6-experience-advisor.test.tsx
cd ..
npm --prefix apps/web test

# 真实 Chromium 1280/390（--work 必须是不存在的新目录且以 09b- 开头，位于指定 _tmp 根下）
.venv/Scripts/python.exe tests/ui/integration/r6_09b_browser.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09b-browser-rerun \
  --archive-evidence docs/evidence/r6 \
  --summary-json docs/evidence/r6/09B-browser-report.json
```
