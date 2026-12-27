# R6 09B 检索与提取模板 · 正式组件与挂载说明

本说明对应 `docs/implementation/0.1.0/R6/L3.md` §09B（`09B 检索与提取模板`）：
- **接口**：`objective + facts → Advice + refs`；`run → draft`。
- **实现**：计划内查看及列表全局检索；按模型、语言、领域、硬件和部署过滤；Chat 引用正反例；移除路径与密钥后提取模板。
- **异常**：单次观察不直升推荐；无相似项明示。
- **验收证据**：两次计划回放及拒绝前后差异；真实 Chromium 1280 / 390 宽度验证。

> 集成状态（09B 独立审查 FAIL P1=10/P2=10 修复后）：**后端路由已在 `src/xmodel_ext/api/__init__.py` 的 `create_app` 内建挂载**（`app.include_router(create_experience_advisor_router(get_experience_advisor_service(service)))`），**前端已内建挂载到 `apps/web/src/App.tsx` 的 `templates` 页面路由**（`#/projects/<pid>/templates`，与 09C 的 `TemplateDesignerPanel` / `ToolWorkspace` 并列，09C 的 `home`/`legacy` 块未改动）。宿主无需手动 `include_router`；请**不要**重复挂载同名 router。`api.ts`、`service.py`、`state.py`、08A/08B/FIT 生产文件仍未改动。

---

## 1. 新增/变更文件清单

### 后端
| 文件 | 变更类型 | 说明 |
|---|---|---|
| `src/xmodel_ext/contracts/advisor_r6.py` | 新增（纯合同/纯函数模块） | 归一化、五维过滤、计划内/全局检索、硬件新鲜度、正反证据与晋级/矛盾规则、拒绝过滤与前后 diff、Chat 引用内容构造、`run→draft` 脱敏与校验。无 FastAPI/SQLite 网络副作用。 |
| `src/xmodel_ext/contracts/advisor.py` | 仅文件末尾追加（既有 T06B/R4.5 代码 0 改动） | 追加 re-export 与薄封装：`advise_experience`、`retrieve_experiences`、`extract_template_from_run`、`build_advice_chat_content`、`diff_experience_advice`、`verify_advice_digest`、`describe_experience_advisor` 等。 |
| `src/xmodel_ext/workflow/experience_advisor.py` | 新增（服务 + 独立 APIRouter） | `ExperienceAdvisorService`（只读消费 09A/08A/05C/07A，写自有追加式 `experience-advisor.sqlite3` 拒绝账本、调用真实 01D `ChatStore` 与 05B `template_save`）、`get_experience_advisor_service(app_service)` 单例工厂、`create_experience_advisor_router(...)`。 |

| `src/xmodel_ext/api/__init__.py` | 仅 `create_app` 内追加内建 `include_router`（既有路由与异常处理 0 改动） | 在 `return app` 前挂载 `create_experience_advisor_router(get_experience_advisor_service(service))`，`create_app(svc)` 开箱即含 `/experience-advisor/...` 路由。 |

### 前端
| 文件 | 变更类型 | 说明 |
|---|---|---|
| `apps/web/src/App.tsx` | 仅 `templates` 路由分支内追加 `<ExperienceAdvisorPanel>`（09C `home`/`legacy`/导航块 0 改动） | `route.page==="templates"` 时并列渲染 `ExperienceAdvisorPanel`（`key` 绑定 `current.id`，外层容器 `data-testid="app-09b-experience-section"`）。 |
| `apps/web/src/templates/experienceAdvisorTypes.ts` | 新增 | TS 契约与严格边界解析器：顶层 `project_id` 必须非空（缺失抛 `MISSING_PROJECT_ID`），任意层级 `project_id` 不得与期望项目不一致，`adoption` 必须为 `NOT_DETERMINED`，顶层与 `llm.real_llm` 均须 `NOT_RUN`，嵌套禁止标志（`runnable`/`auto_promote`/`training_authorized` 等）递归 fail-closed，`chat_proposal` 递归禁键检查。 |
| `apps/web/src/templates/experienceAdvisorClient.ts` | 新增 | `ExperienceAdvisorClient` 接口与 `createExperienceAdvisorHttpClient(fetcher?, basePath?)`（`AdviceRequestInput` 含 `current_parameters?`，`RejectRequestInput` 含 `session_id?`；`listDecisions` 校验每条 `project_id`）。 |
| `apps/web/src/templates/experienceAdvisorModel.ts` | 新增 | 纯函数：过滤/目标/请求构造、`canSubmitReject`、确定性幂等键、`summarizeRejectDiff`，以及纯函数 `projectScopedResetSnapshot`（项目切换完整重置快照）与 `planTemplateSessionBridge`（会话桥决策：仅挂载/项目切换允许 `force`，非挂载 prop 变更遇本地 `dirty` 时 `force=false`）。 |
| `apps/web/src/templates/ExperienceAdvisorPanel.tsx` | 新增（正式 UI 组件） | 含过滤检索、正/反例引用、建议/假设/矛盾/过期硬件展示、拒绝表单与前后 diff、同步拒绝后的 01D Chat（`res.chat`）、`run→draft` 提取与内嵌 `TemplateDesignerPanel`；项目切换清空全部 plan/run/filter/advice/reject/extract/designer 状态并取消旧请求（epoch/seq/projectRef 守卫）；`adoption` 标签由 `advice.adoption` 渲染；Alert 按钮放入 description（无 `action` 挤压），内置 390px 换行样式。 |
| `apps/web/src/IterationPanel.tsx` | 仅文件末尾追加 re-export（原 `IterationPanel` 行 1–65 0 改动） | 追加导出 `ExperienceAdvisorPanel`、`ExperienceAdvisorPanelProps`、`createExperienceAdvisorHttpClient`、`ExperienceAdvisorHttpError`、`ExperienceAdvisorClient`。 |
| `apps/web/src/templates/index.ts` | 仅文件末尾追加 re-export（05B 导出 0 改动） | 追加导出上述 09B 组件、客户端、解析器、类型与纯辅助函数。 |
| `apps/web/src/templates/TemplateDesigner.tsx` | 新增可选 prop `initialSessionId?: string` 与串行会话桥 effect | 不传时行为与 05B 一致；挂载/项目切换走 `reset/project` 后串行 `setSessionId` 与 `refresh`（token + `sessionQueueRef` 串行队列，无并发 `loadChat` 竞争，卸载只 `dispose` 一次）；非挂载 `initialSessionId` prop 变更且本地 `dirty` 时不强制覆盖本地修改（`force=false`）。 |
| `apps/web/src/templates/controller.ts` | `loadChat` 会话/序号守卫与 `setSessionId` 可选 `{force}` | `loadChat` 在响应返回时校验 `op.isLatest()` 且当前 `sessionId === requestedSessionId`（乱序旧会话响应直接丢弃）；reducer `chat/loaded` 在 `force !== true && t.dirty` 时保留本地 proposal。既有 2 参数调用 100% 兼容。 |

### 测试与证据
- 纯合同测试：`tests/contracts/test_r6_experience_advisor.py`（35 项）。
- 真实服务/HTTP 集成测试：`tests/api/test_r6_experience_advisor_api.py`（13 项，直接使用内建挂载的 stock `create_app(svc)` + `TestClient` + SQLite，FRESH 07A 环境快照绑定的真实 05C/06A 运行、真实 08A 持久化评测、真实 01D `ChatStore`、真实 05B `RevisionStore`；合计 09B Python **48** 项）。
- 确定性 Python 生成前端 fixture：`tests/contracts/r6_09b_web_fixture.py` → `tests/contracts/fixtures/r6_09b_web_fixtures.json`。
- TS/SSR/真实 TCP 测试：`tests/ui/integration/r6-experience-advisor.test.tsx`（14 项，含嵌套权限/项目/real_llm 解析负例、严格 09B Chat `RevisionRef` kind/schema 校验、reset/bridge 纯函数、`loadChat` 乱序会话守卫、真实 uvicorn TCP 全链路）；全量 `npm --prefix apps/web test` **306** 项（含 09C 等邻域增长）。
- 真实 Chromium 1280/390 旅程：`tests/ui/integration/r6_09b_browser.py`（真实 `App.tsx` 生产包 + stock `create_app` 零手动挂载，70/70 检查项，含跨领域严格默认与显式 opt-in UI 警示）。

---

## 2. 后端挂载（已内建于 `create_app`）

09B 后端不新增数据库引擎、不复制权重/语料库：
- 09A `Fact` / `RunExperience` 通过 `StateStore.experience_facts(project_id)`、`run_experiences(project_id)` 只读读取。
- 08A Scorecards/Decision 只读读取，强制要求 `decision_digest`（hex64）且重算匹配、DB 列 `decision_digest`/`project_id` 交叉一致、内部 `project_id` 归属一致（含 `model_ref.project_id` 等内层归属）；篡改返回 409 `EVALUATION_LEDGER_INTEGRITY_ERROR`。纯函数 `_normalize_rejections`/evaluations 缺 `project_id` 一律 fail-closed。
- 05C `plan_records` 以 `mode=ro` 短连接只读读取（`ORDER BY run_id` 保证输入顺序无关性）。
- 09B 自有落盘文件 `Path(app_service.root) / "experience-advisor.sqlite3"` 共 **4 张只增不改表**（均有 SQLite trigger 拒绝 `UPDATE`/`DELETE`）：`advisor_decisions`（用户拒绝账本）、`advice_snapshots`（服务端签发 `advice_digest → advice` 快照）、`extraction_requests`（`run→draft` 幂等预留与结果缓存）、`chat_request_index`（Chat 幂等键 → 非 wall 语义 basis 摘要，防 `evaluated_at` 时钟抖动造成同 key 409）。
- Chat 直接复用 `ApplicationService._chat_store()`（01D `<root>/chat.sqlite3`）。

### 内建装配代码（已在 `create_app` `return app` 前生效，宿主无需再写）

```python
from ..workflow.experience_advisor import (
    create_experience_advisor_router as _create_exp_adv_router,
    get_experience_advisor_service as _get_exp_adv_service,
)
app.include_router(_create_exp_adv_router(_get_exp_adv_service(service)))
```

如需自定义 `authorize_project` / `narrative_provider`（仅注入本地 provider，不接外部付费 LLM），请直接替换 `create_app` 内默认工厂参数，不要再次 `include_router` 同名前缀路由。

### 路由清单

命名空间前缀：`/api/v1/projects/{project_id}/experience-advisor`

| 方法 | 子路径 | 输入 | 输出要点 |
|---|---|---|---|
| GET | `/capabilities` | — | 合同、五维过滤、复验门槛、拒绝与提取规则、`boundaries.real_llm="NOT_RUN"`、`real_gpu="NOT_RUN"` |
| GET | `/experiences` | query：`scope`(`global`/`plan`)、`plan_id`、`model`、`language`、`domain`、`hardware`、`deployment`、`outcome`、`method`、`template_id`、`q`、`limit`、`cursor` | `items`（匹配 09A Fact 及关联 `experience_id`/`run_outcome`）、`run_experiences`、`scorecards`（08A 摘要）、`matched_total`、`no_similar_experience`、`exclusion_reason_counts`、`notice` |
| GET | `/plans/{plan_id}/experiences` | query 过滤参数 | 计划内查看（未知或跨项目 `plan_id` 统一 404 `PLAN_NOT_FOUND`） |
| POST | `/advice` | `{objective?, objective_id?, filters?, scope?, plan_id?, persist_chat?, session_id?, chat_intent?, request_key?, include_evaluations?, require_semantic_complete?, baseline_parameters?, current_parameters?, allow_domain_fallback?}`（客户端 `now` 一律忽略并在响应标 `client_now_ignored`，服务端墙钟决定 FRESH/STALE） | `{advice, chat, text}`；`advice` 含 L2 语义 `advice_digest`（默认严格领域） |
| POST | `/chat` | 同 `/advice`（强制 `persist_chat=true`） | 同上，始终写入 01D `ChatStore`（`intent` 默认 `diagnostic`） |
| POST | `/reject` | `{advice 或 advice_digest, suggestion_id? 或 suggestion_key?, reason, confirmed:true, request_key, session_id?}`（`before` 必须是服务端已签发快照；未签发 `advice_digest` → 404 `ADVICE_NOT_ISSUED`） | `{decision, before, after, diff, chat, chat_session_id, facts_unchanged, replayed}`；同步刷新 ChatStore 后返回最新 `chat` |
| GET | `/decisions` | `limit`, `cursor` | 追加式拒绝审计列表（读取时重算 `record_digest` 校验防篡改） |
| POST | `/runs/{run_id}/extract-template` | `{template_id?, title?, session_id?, persist_chat?, chat_request_key?, save_template?, expected_revision?}` | `{template, chat_proposal, validation, valid, removed_fields, unbound_fields, redaction_summary, chat, saved_template}`；跨项目/未知 `run_id` → 404 |

同时挂载 L2 拟定非冲突路径（已在 `api/__init__.py` 核对无同名路由）：
- `GET /api/v1/projects/{project_id}/experiences`
- `GET /api/v1/projects/{project_id}/plans/{plan_id}/experiences`
- `POST /api/v1/projects/{project_id}/plans/{plan_id}/derive-template`（body 需含 `run_id`；若 `run_id` 不属于该计划 → 404 `RUN_NOT_IN_PLAN`，输出「去绑定草案」）

---

## 3. 核心语义契约（审查要点 · 含 FAIL 修复加固）

1. **项目隔离与归属**：
   - 存储读取严格按 `project_id`；Fact / RunExperience / 08A evaluation（含内层 `sc.project_id`/`model_ref.project_id`/`dec.project_id`）/ rejection（缺 `project_id` 直接 `REJECTION_PROJECT_MISSING`）/ objective / run 跨项目或缺归属一律 fail-closed。
   - TS 解析器要求响应顶层 `project_id` 非空（`MISSING_PROJECT_ID`），且所有嵌套 `project_id`、`chat.draft.project_id`、`reject.before/after.project_id` 必须一致；`adoption` 恒为 `NOT_DETERMINED`；`runnable`/`training_authorized`/`auto_promote`/`auto_execute`/`adoption_authorized` 等嵌套标志 `=== true` 一律拒绝展示。
2. **过滤与目标默认约束**：
   - 目标（`objective` 或已存 `objectives/default`）默认约束 `model`（含 08A 空 `model_hay` 永不 fail-open）、`language`、`domain`、`hardware`、`deployment`，叠加显式 `filters`。
   - **领域严格默认**：当目标领域匹配为 0 时，`search`（`no_similar_experience=true`）与 `advice`（`state="NO_SIMILAR_EVIDENCE"`、`no_similar_experience=true`、`suggestions=[]`、`keep_preset=true`）保持一致，绝不自动跨领域降级产生 `SUGGESTED`。
   - **显式跨领域 opt-in**：仅当显式传 `allow_domain_fallback=true`（默认 `false`）且未指定 `filters.domain`、严格领域匹配为 0 时，才把跨领域 FRESH 正向事实以**参考假设**形式列入 `hypotheses`（`domain_fallback=true`、`promoted=false`、`suggested=false`、`CROSS_DOMAIN_REFERENCE_ONLY`）；`state` 仍为 `NO_SIMILAR_EVIDENCE`、`no_similar_experience` 仍为 `true`、`suggestions` 恒为 `[]`、`positive_refs`/`positive_examples` 不混入跨域事实；UI 显示专属橙色徽标与 `09b-domain-fallback-alert` 警告条，并提供默认不勾选的 opt-in 复选框。显式 `filters`（含 `filters.domain`）永不被放宽。
   - `run_contexts` 按稳定键排序、`revision_refs` 去重后按 key 排序（输入事实顺序变化不改变输出）；`in_scope_fact_count` 在统一过滤循环内精确计数。
   - 无相似项时 `state="NO_SIMILAR_EVIDENCE"`、`no_similar_experience=true`，明示中文提示，不编造证据。
3. **硬件新鲜度（仅 FRESH 晋级）与 HTTP `now` 防护**：
   - `FRESH` 必须同时满足：绑定 07A 环境快照 `status="OBSERVED"`、`env.status != "UNKNOWN"`、有有效 `sampled_at` 与评估 `now`、`age_seconds` 在 `[−5s, ttl_seconds]` 内且未标 `stale`。
   - 显式 `stale=true`、快照 `status!="OBSERVED"` 或 `age > ttl` / `age < -5s` → `STALE`；无快照、`now` 缺失或新鲜度不可判定 → `UNKNOWN`。`UNKNOWN`/`STALE` 正向事实**一律不作晋级支持**（进入 `stale_hardware` 或 UNKNOWN 上下文，`refs` 标 `usable_for_support=false`）。
   - HTTP `/advice`、`/chat` 弹出并忽略请求体 `now`（返回 `client_now_ignored` 标记），防客户端伪造 `now` 让过期快照变 FRESH。纯函数单测仍可显式传固定 `now`。
4. **单次观察、按值+同条件反例、任务分组与 `seed`**：
   - 晋级要求同一 `(task_id, 参数)` 取值获得 `≥ min_distinct_runs`（默认 2）个不同 `run_id` 的 **FRESH** 正向支持。内部键（`graph_digest`、`*_digest`、`scope` 等）不参与建议目标；`seed` 不作为建议参数，但保留在 `candidate_parameters` 并在建议中统计 `seed_count`/`seeds`。
   - 分组键为 `(task_id, param)`，`parameter_assessments` 的 `assess_key` **恒为** `"task_id.param"`（不随任务数在 `p` 与 `task_id.p` 之间变化）；`suggestion_key = "param:{task_id}:{param}={value}"`；建议携带 `task_id`、`task_overrides`、`overrides`（仅参数本身）。`diff.parameters`/`changed_fields` 仍以参数 `field` 名索引并另附 `parameters_by_task`。
   - 反例按**参数取值 + 同条件**（同 `task_id`、模型、GPU 名/`resource_kind`、`protocol_digest`（若存在）、预算签名 `max_steps/token_budget/max_tokens/batch_size`）判定：同值且同条件的 FRESH 负例才阻断该取值晋级（不字段级扩散）；其余负例如实标注 `MATCHED_CONDITIONS_DIFFERENT_VALUE` 或 `DIFFERENT_CONDITION_RISK_CONTEXT` 进入 `counterexamples` 供参考。
   - 当 `changes_current=false`（建议值 == 当前值）时进入 `UNCHANGED`（`keep_preset=true`、`VALUE_ALREADY_CURRENT`），**绝不产生 `SUGGESTED`**；所有状态的参数行 `value` 保持当前值 `cur_v`，建议值放在 `suggested_value`。
5. **拒绝建议、L2 语义摘要与先账本后投影 Chat**：
   - `advice_digest` 遵循 **L2 规范摘要规则**：剔除 `advice_digest` 自身、`evaluated_at`、`age_seconds` 墙钟字段以及 Chat 投递路由元数据（`chat_session_id`/`chat_intent`），对规范化后的其余全部语义内容哈希；墙钟变化但新鲜度状态不变时摘要稳定，`chat.draft.proposal.advice_digest` 与 envelope 返回的 `advice.advice_digest` 一致。`verify_advice_digest` 重算校验，语义篡改返回 400 `ADVICE_DIGEST_MISMATCH`。
   - Chat 幂等使用同一个规范摘要（`_advice_semantic_basis_digest` 与 `advice_digest` 同一算法，无双重摘要），默认 Chat `request_key` 按内容寻址为 `"adv-" + advice_digest[:32]`；同 `request_key` 且同 basis 直接回放已存 Chat 响应（不新增 revision、不 409），basis 不同返回 409 `REQUEST_KEY_CONFLICT`。
   - `POST /reject` 强制 `confirmed===true`、非空 `reason`、`request_key` 幂等；`before` 必须是 `advice_snapshots` 中存在的服务端签发快照（未签发 `advice_digest` → 404 `ADVICE_NOT_ISSUED`）。
   - `rejection_scope_digest` 的 `objective_core` 包含 `model`、`hardware`、`languages`/`directions`、`domain`、`deployment`（跨模型/跨硬件不误伤）。
   - `after` 显式继承 `before` 的 `baseline_parameters_input`、`current_parameters_input`、`include_evaluations`、`require_semantic_complete` 与原 `evaluated_at` 评估时点。
   - **先写权威账本、后做可重放 Chat 投影**：拒绝先把决策行插入不可变 `advisor_decisions`（临时拒绝记录携带与落盘后完全一致的 `decision_digest`，故 `after` 与随后重算的 `advice_digest` 一致），提交成功后再投影 ChatStore（内容寻址键 `"adv-" + after.advice_digest[:32]`）。同 `request_key` 重放会先核对账本行，再从持久化 `after` 幂等补做/回放 Chat 投影：账本未提交前崩溃则账本与 Chat 均未生效；账本提交后 Chat 前崩溃则新 `advice` 已抑制、Chat 未虚假宣告生效，同 key 重试自愈且不膨胀 Chat 版本。前端使用 `res.chat` 渲染。
   - 被拒绝值若后来出现同值反例导致矛盾，`rejected_suggestions` 仍保留用户拒绝记录与原因（不会静默消失），同时 `state` 保持非 `SUGGESTED` 并保留基线。
6. **Chat 引用、崩溃恢复与 `run→draft` 原子幂等**：
   - 写入 01D ChatStore 的 `refs` 只包含 `kind ∈ {template, plan, objective, environment}`（均为合法 studio `RevisionRef` kind）且经各自权威源实际验证的版本引用：`template` 经 `RevisionStore.get` 核对 `digest`；`plan` 经只读 `plan-authority` 记录核对 `plan_id/revision/plan_digest`；`objective` 经 `StateStore.objective` 核对 `digest` 与 `revision`；`environment` 经环境注册表 `registry.get` 核对 `EnvironmentRef.digest` 与 `revision`（`proposal.revision_refs` 与 `refs` 一致）；`save_template=true` 保存成功后已存 `template_ref` 优先放入 `refs`。TS 解析器严格校验 ref 5 字段、kind 白名单、hex64 digest 与项目归属。`search()` 的 08A scorecards 在 `model` 过滤（含目标默认 `model`）存在且 `model_hay` 为空时不 fail-open。
   - Chat 崩溃重试：若 01D `chat_requests` 存在 `response_json IS NULL` 的占位 pending 行，`_post_chat_recoverable` **先比较原行 `payload_digest` 与本次重算 `pdg`**：不等立即 409 `REQUEST_KEY_CONFLICT` 且**绝不 UPDATE `payload_digest`**、不完成请求；相等才重新执行确定性 provider 原 `proposal` 经 `ChatStore._finish` 完成恢复；已完成行同 basis 幂等回放。
   - `run→draft` 幂等与原子：`extraction_requests` 的 `request_digest` 覆盖规范化 `session_id`（含按模板派生默认 session）、`persist_chat` 及实际预留 `revision`（默认 `ik` 亦绑定 `session_id`/`persist_chat`）；改 `session_id` 或 `persist_chat` 走新默认 key 或显式同 key 409 `REQUEST_KEY_CONFLICT`，绝不回放旧会话句柄。所有预校验（`session_id` 格式、会话 intent、模板 `valid`、Chat 已存在 `request_key` 的 `payload_digest` 冲突）都在插入 `IN_PROGRESS` 预留行**之前**完成，预校验失败零预留残留；恢复只用预留的 `target_revision`/`expected_revision`。`_extraction_row` 仅保留单一方法定义。
7. **`run→draft` 去绑定与脱敏**：
   - 支持 camelCase 键归一（`accessToken`/`clientSecret`/`hfToken`/`privateKey` 等识别为 secret），数组元素逐项检查路径/内联密钥并在 `unbound_fields` 记录父字段，自由文本密钥与 `./`、`../`、绝对路径同样脱敏；`credential` 归入 secret 而 `max_tokens`/`token_budget` 不误伤；`unbound_fields` 完整覆盖被移除字段。
   - 节点参数中的具体绑定键（`model_id`、`protocol_digest`、`*_digest` 等）作为 `binding` 类别从参数移除并记录在 `removed_fields`（类别 `binding`），模板 `protocol` 置空，不在模板里写死 `model_id`/`protocol_digest`；`unbound_fields` **仅收 `secret`/`path` 类别的真实需重绑定字段**（数组部分删除路径仍回填父键），脚本 `command`、样本 `sample_text`、运行时字段与 `binding` 类 `model_id`/`protocol_digest` 不再混入 `unbound_fields`。
   - 实际使用传入的 `base_template`（缺省时继承其 `slots` 与经脱敏的 `notes` 等结构）；`seed=0` 完整保留；`chat_proposal` 满足 05B `normalizeTemplateProposal` 与 01D `_chat_proposal` 禁键合同。

## 4. LLM / Provider 注入与真实边界

- **默认**：确定性离线规则引擎，不发起任何网络/外部 LLM/付费 API/GPU 调用，`real_llm="NOT_RUN"`、`real_gpu="NOT_RUN"`。
- **可选注入本地 narrative provider**：构造 `ExperienceAdvisorService(app_service=svc, narrative_provider=fn, provider_label="local-label")`。
  - 仅向 provider 传递已脱敏的有界摘要上下文（`objective`、建议摘要字段/取值/独立运行数、正反例计数，不传原始路径、密钥或样本正文）。
  - provider 返回值**只能作为补充说明文本**追加在 Chat `text` 末尾（经路径/密钥正则脱敏并限长 1500 字），**绝不参与数值建议、参数选择或 refs 构造**（最终 `advice` 仍由纯函数重新计算并携带 `llm.mode="INJECTED_LOCAL_PROVIDER"` 的 `llm_descriptor` 后签名）。
  - provider 抛 `TimeoutError` 或异常时不丢事实、不阻塞建议：`provider_warning` 分别记 `LLM_TIMEOUT_FACTS_PRESERVED` / `PROVIDER_ERROR_FACTS_PRESERVED`，Chat 仍写入完整确定性正反例引用。
  - 在 09B 本次验证中，未调用真实外部 LLM 或付费 API，亦未在本任务内加载本地大模型权重做推理：**真实 LLM = `NOT_RUN`**。

---

## 5. 前端挂载方式（正式组件）

### 导出位置（任选其一，均为同一组件引用）
1. `import {ExperienceAdvisorPanel, createExperienceAdvisorHttpClient} from "./IterationPanel.tsx";`
2. `import {ExperienceAdvisorPanel, createExperienceAdvisorHttpClient} from "./templates/index.ts";`
3. `import {ExperienceAdvisorPanel} from "./templates/ExperienceAdvisorPanel.tsx";`

### Props
| Prop | 类型 | 默认 | 说明 |
|---|---|---|---|
| `project` / `projectId` | `string \| null` | — | 项目 ID（二者传其一即可）；为空时不发请求、显示面板壳 |
| `client` | `ExperienceAdvisorClient` | `createExperienceAdvisorHttpClient()` 单例 | 测试可注入自定义 client；默认直连 `/api/v1` 同源接口 |
| `initialPlanId` | `string` | `""` | 初始计划内查看计划 ID（配合 `initialViewScope="plan"`） |
| `initialViewScope` | `"global" \| "plan"` | `"global"` | 初始查看范围 |
| `initialRunId` | `string` | `""` | 初始提取运行 ID（为空时自动用首次检索首条事实的 `run_id` 填充） |
| `initialObjective` | `Partial<ObjectiveFormState>` | 服务端 `/objectives/default` 预填 | 目标表单初始覆盖（语言逗号文本/领域/部署/模型） |
| `defaultAdviceSessionId` | `string` | `"experience-advisor"` | 建议写入 ChatStore 的默认会话 ID |
| `onOpenTemplateSession` | `(sessionId: string, templateId: string) => void` | — | 点击「在模板设计器中打开」时额外回调（如宿主跳转 hash 路由；内嵌设计器仍正常渲染） |

### 方式 A：正式 App 页面（已内建生效）

`App.tsx` 的 `templates` 路由（`#/projects/<pid>/templates`）已内建并列挂载：
- 05B `TemplateDesignerPanel`（09C 集成原样保留）
- 09B `ExperienceAdvisorPanel`（`<div data-testid="app-09b-experience-section">` 包裹，`key` 随 `current.id` 变化）
- `ToolWorkspace`（`page="recipes"`）

如需在其他页面复用，直接 `import {ExperienceAdvisorPanel} from "./templates/index.ts";` 后 `<ExperienceAdvisorPanel project={current.id} />` 即可（不要改 09C `home`/`legacy` 块）。

### 方式 B：嵌入 `ToolWorkspace.tsx`（协调者决定具体 tab/page）

`IterationPanel.tsx` 当前在 `ToolWorkspace.tsx` 的 legacy 数据迭代视图挂载。09B 不改 `ToolWorkspace.tsx`；协调者若要挂到某个既有 page（如 `artifacts` 或 `recipes`），直接：
```tsx
import {ExperienceAdvisorPanel} from "./templates/ExperienceAdvisorPanel.tsx";
// JSX 中：
<ExperienceAdvisorPanel project={project} />
```
（`ToolWorkspace` 内现有 `project` 变量为 `string`，直接传入即可；09B 组件使用自己的 HTTP client，不需要 `api.ts` 的 `ToolClient` 增改任何方法。）

### 09B ↔ 05B 模板设计器直接接续

09B 组件内部已通过新增的**可选** `initialSessionId` 调用正式 `<TemplateDesignerPanel project={project} initialTab="template" tab="template" initialSessionId={sessionId} />` 完成内嵌接续。宿主也可直接在任意位置使用：

```tsx
<TemplateDesignerPanel project={current.id} initialTab="template" initialSessionId="tpl_my-extracted-template" />
```
或者完全不传新 prop：用户在既有 `TemplateDesignerPanel` 右侧「共享草案 · 保存与校验」卡片的 **`Chat 会话 ID`** 输入框填入 09B 返回的 `session_id`（形如 `tpl_<template_id>`），点击 **「打开会话」** 即可（09B 面板同时给出可复制的会话 ID 与说明）。

---

## 6. 验证与复跑命令

所有临时产物（数据库、运行目录、Vite 临时挂载包、截图原始集）均写入 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-*`（Windows 句柄释放经 `rmtree` 实测）。

```bash
cd D:/xDev/xModel-Ext/xModel-Ext-i106-r6-k3

# 后端 09B 纯合同（35）+ 真实服务/API（13）+ T06B/邻域回归（99）= 147（第三轮基线 136 + 新增 11 项）
PYTHONPATH=src .venv/Scripts/python.exe -m unittest   tests.contracts.test_r6_experience_advisor   tests.api.test_r6_experience_advisor_api   tests.contracts.test_r45_advisor   tests.workflow.test_r6_experience_ledger tests.workflow.test_r6_chat   tests.evaluation.test_r6_independent_eval

# 重新生成确定性 Python→TS fixture
PYTHONPATH=src .venv/Scripts/python.exe tests/contracts/r6_09b_web_fixture.py

# TypeScript 检查、09B TS/SSR/真实 TCP 测试（14 项）与全量前端测试（306 项）
cd apps/web
pnpm exec tsc --noEmit
pnpm exec tsx --test ../../tests/ui/integration/r6-experience-advisor.test.tsx
cd ../..
npm --prefix apps/web test

# 真实 Chromium 1280 / 390（真实 App.tsx 生产包 #/projects/<pid>/templates + stock create_app 零手动 include_router）
# 临时 Vite 输出写入 --work/app-dist，不覆盖 apps/web/dist
.venv/Scripts/python.exe tests/ui/integration/r6_09b_browser.py   --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09b-browser-app-run   --archive-evidence docs/evidence/r6   --summary-json docs/evidence/r6/09B-browser-report.json
```
