# R6 09B 检索与提取模板 · 正式组件与挂载说明

本说明对应 `docs/implementation/0.1.0/R6/L3.md` §09B（`09B 检索与提取模板`）：
- **接口**：`objective + facts → Advice + refs`；`run → draft`。
- **实现**：计划内查看及列表全局检索；按模型、语言、领域、硬件和部署过滤；Chat 引用正反例；移除路径与密钥后提取模板。
- **异常**：单次观察不直升推荐；无相似项明示。
- **验收证据**：两次计划回放及拒绝前后差异；真实 Chromium 1280 / 390 宽度验证。

> 共享工位文件边界：本次**未修改** `App.tsx`、`ToolWorkspace.tsx`、`RunWorkbench.tsx`、`api.ts`、`service.py`、`api/__init__.py`、`state.py`，未改 08A/08B/FIT 当前文件，未执行 `git commit`。
> 统一入口挂载由集成者后续串行完成；按下列步骤接线即可，无需修改本组件内部逻辑。

---

## 1. 新增/变更文件清单

### 后端
| 文件 | 变更类型 | 说明 |
|---|---|---|
| `src/xmodel_ext/contracts/advisor_r6.py` | 新增（纯合同/纯函数模块） | 归一化、五维过滤、计划内/全局检索、硬件新鲜度、正反证据与晋级/矛盾规则、拒绝过滤与前后 diff、Chat 引用内容构造、`run→draft` 脱敏与校验。无 FastAPI/SQLite 网络副作用。 |
| `src/xmodel_ext/contracts/advisor.py` | 仅文件末尾追加（既有 T06B/R4.5 代码 0 改动） | 追加 re-export 与薄封装：`advise_experience`、`retrieve_experiences`、`extract_template_from_run`、`build_advice_chat_content`、`diff_experience_advice`、`verify_advice_digest`、`describe_experience_advisor` 等。 |
| `src/xmodel_ext/workflow/experience_advisor.py` | 新增（服务 + 独立 APIRouter） | `ExperienceAdvisorService`（只读消费 09A/08A/05C/07A，写自有追加式 `experience-advisor.sqlite3` 拒绝账本、调用真实 01D `ChatStore` 与 05B `template_save`）、`get_experience_advisor_service(app_service)` 单例工厂、`create_experience_advisor_router(...)`。 |

### 前端
| 文件 | 变更类型 | 说明 |
|---|---|---|
| `apps/web/src/templates/experienceAdvisorTypes.ts` | 新增 | TS 契约与严格边界解析器：跨项目 `project_id` 拒绝展示、禁止执行/采纳标志（`runnable`/`training_authorized`/`execution_started` 等）fail-closed、`real_llm="NOT_RUN"` 校验、`chat_proposal` 递归禁键检查。 |
| `apps/web/src/templates/experienceAdvisorClient.ts` | 新增 | `ExperienceAdvisorClient` 接口与 `createExperienceAdvisorHttpClient(fetcher?, basePath?)`（自带同源 JSON 请求头与 `detail.code` 错误解析，不依赖 `api.ts`）。 |
| `apps/web/src/templates/experienceAdvisorModel.ts` | 新增 | 纯函数：过滤/目标/请求构造、`canSubmitReject`、确定性幂等键 `deterministicRequestKey`、正反例标签与 `summarizeRejectDiff`。 |
| `apps/web/src/templates/ExperienceAdvisorPanel.tsx` | 新增（正式 UI 组件） | `ExperienceAdvisorPanel`（默认导出同名组件），含过滤检索、正/反例引用列表、建议/假设/相反证据/过期硬件展示、拒绝表单与前后差异卡片、01D ChatStore 结果（含 de-ui `ElementChat` 与可读原文）、`run→draft` 提取与内嵌真实 `TemplateDesignerPanel` 接续。 |
| `apps/web/src/IterationPanel.tsx` | 仅文件末尾追加 re-export（原 `IterationPanel` 行 1–65 0 改动） | 追加导出 `ExperienceAdvisorPanel`、`ExperienceAdvisorPanelProps`、`createExperienceAdvisorHttpClient`、`ExperienceAdvisorHttpError`、`ExperienceAdvisorClient`。 |
| `apps/web/src/templates/index.ts` | 仅文件末尾追加 re-export（05B 导出 0 改动） | 追加导出上述 09B 组件、客户端、解析器、类型与纯辅助函数。 |
| `apps/web/src/templates/TemplateDesigner.tsx` | 仅新增可选 prop `initialSessionId?: string` 与对应 effect | 纯增量、向后兼容：不传 `initialSessionId` 时行为与 05B 完全一致；传入时挂载初始化后顺序执行 `setSessionId("template", sid, {force: true})` 再 `refresh()`（单流程无并发 loadChat 竞争，强制采纳该会话的持久化 proposal），后续 prop 变化也走同一路径。 |
| `apps/web/src/templates/controller.ts` | `setSessionId` 追加可选第三参数 `opts?: {force?: boolean}` | 既有 2 参数调用 100% 兼容（`opts` 为 `undefined` 时 `loadChat(tab, undefined)` 与旧 `loadChat(tab)` 行为一致）；仅 09B `initialSessionId` 桥传 `{force: true}`。 |

### 测试与证据
- 纯合同先测：`tests/contracts/test_r6_experience_advisor.py`（21 项）。
- 真实服务/HTTP 集成测试：`tests/api/test_r6_experience_advisor_api.py`（4 项，真实 `ApplicationService`+`create_app(svc)`+`include_router`+`TestClient`+SQLite，真实 05C/06A 运行与 09A outbox 投影、真实 08A 持久化评测、真实 01D `ChatStore`、真实 05B `RevisionStore`）。
- 确定性 Python 生成前端 fixture：`tests/contracts/r6_09b_web_fixture.py` → `tests/contracts/fixtures/r6_09b_web_fixtures.json`（固定 `now` 与 run id，重跑字节级一致）。
- TS/SSR/真实 TCP 测试：`tests/ui/integration/r6-experience-advisor.test.tsx`（9 项，含 Node `fetch` 直连真实 uvicorn TCP 服务）。
- 真实 Chromium 1280/390 旅程：`tests/ui/integration/r6_09b_browser.py`（无 `page.route` mock、同源生产包挂载正式组件）。
- 证据文档与报告：`docs/evidence/r6/09B-retrieval-template-extraction.md`、`docs/evidence/r6/09B-browser-report.json` 与 `docs/evidence/r6/09B-*.png`。

---

## 2. 后端挂载（由集成者串行执行）

09B 后端不新增数据库引擎、不复制权重/语料库：
- 09A `Fact` / `RunExperience` 通过 `StateStore.experience_facts(project_id)`、`experience_facts(project_id, run_id=...)`、`run_experiences(project_id)` 只读读取（09A 自带只读接口与完整性校验）。
- 08A Scorecards/Decision 以 SQLite `mode=ro` 短连接只读读取 `independent-evaluations.sqlite3`，并在纯函数内逐张调用 08A `verify_scorecard_digest`、重算 `decision_digest` 验证后才引用；篡改摘要在服务端 fail-closed 返回 400。
- 05C `plan_records` 同样以 `mode=ro` 短连接只读读取 `plan-authority.sqlite3`（严格 `WHERE project_id=?` + `storage_digest` 校验），不实例化持久 `PlanAuthorityStore`、不持有文件锁。
- 09B 唯一的自有落盘文件为 `Path(app_service.root) / "experience-advisor.sqlite3"`，内含 `advisor_decisions`（**追加式用户拒绝决策表**）与 `advice_snapshots`（服务端发布的 `advice_digest → 原始 advice` 快照索引，供拒绝前后对比取用）两张表，均有 SQLite trigger 拒绝 `UPDATE` / `DELETE`，与 09A 事实账本完全分离；拒绝绝不修改或删除 09A 事实。
- Chat 直接复用 `ApplicationService._chat_store()`（即 01D 同一个 `<root>/chat.sqlite3`），因此 09B 写入的建议对话和模板草案**立即可通过既有路由** `GET /api/v1/projects/{pid}/chats/{session_id}/messages` 与 05B 模板设计器读取。

### 集成者在 `create_app(service)` 装配后追加（片段）

```python
from xmodel_ext.workflow.experience_advisor import (
    get_experience_advisor_service,
    create_experience_advisor_router,
)

# svc 为 ApplicationService 实例（参数名按 api/__init__.py create_app(service) 的形参替换）
advisor_service = get_experience_advisor_service(svc)
app.include_router(create_experience_advisor_router(
    advisor_service,
    # 09B 内部始终先执行 service._authorize_project(project_id)（不存在返回 404）；如需额外角色/归属校验可在此叠加（返回 False/抛错→404）。
    authorize_project=None,
))
```

`create_experience_advisor_router` 自带参数白名单、`detail={"code","message"}` 结构化错误映射（400/404/409），并继承 `create_app` 的 `origin_guard`（Host/Origin 同源校验与非 GET `/api/` JSON Content-Type 强制校验）。

### 路由清单

命名空间前缀：`/api/v1/projects/{project_id}/experience-advisor`

| 方法 | 子路径 | 输入 | 输出要点 |
|---|---|---|---|
| GET | `/capabilities` | — | 合同、五维过滤、复验门槛、拒绝与提取规则、`boundaries.real_llm="NOT_RUN"`、`real_gpu="NOT_RUN"` |
| GET | `/experiences` | query：`scope`(`global`/`plan`)、`plan_id`、`model`、`language`、`domain`、`hardware`、`deployment`、`outcome`、`method`、`template_id`、`q`、`limit`、`cursor` | `items`（匹配 09A Fact 及关联 `experience_id`/`run_outcome`）、`run_experiences`、`scorecards`（08A 摘要）、`matched_total`、`no_similar_experience`、`exclusion_reason_counts`、`notice` |
| GET | `/plans/{plan_id}/experiences` | query 过滤参数 | 计划内查看（未知或跨项目 `plan_id` 统一 404 `PLAN_NOT_FOUND`） |
| POST | `/advice` | `{objective?, objective_id?, filters?, scope?, plan_id?, persist_chat?, session_id?, chat_intent?, request_key?, include_evaluations?, require_semantic_complete?}` | `{advice, chat, text}`；`advice` 含 `Advice + refs`、`positive_refs`、`negative_refs`、`suggestions`、`hypotheses`、`rejected_suggestions`、`contradictions`、`stale_hardware`、`advice_digest` |
| POST | `/chat` | 同 `/advice`（强制 `persist_chat=true`） | 同上，始终写入 01D `ChatStore`（`intent` 默认 `diagnostic`） |
| POST | `/reject` | `{advice 或 advice_digest, suggestion_id? 或 suggestion_key?（皆空=全部激活建议）, reason, confirmed:true, request_key}` | `{decision, before, after, diff, facts_unchanged, replayed, execution_started:false}`；同 `request_key` 同载荷回放 `replayed=true`，异载荷 409 |
| GET | `/decisions` | `limit`, `cursor` | 追加式拒绝审计列表（读取时重算 `record_digest` 校验防篡改） |
| POST | `/runs/{run_id}/extract-template` | `{template_id?, title?, session_id?, persist_chat?, chat_request_key?, save_template?, expected_revision?}` | `{template, chat_proposal, validation, valid, removed_fields, unbound_fields, redaction_summary, chat, saved_template}`；跨项目/未知 `run_id` → 404 |

同时挂载 L2 拟定非冲突路径（已在 `api/__init__.py` 核对无同名路由）：
- `GET /api/v1/projects/{project_id}/experiences`
- `GET /api/v1/projects/{project_id}/plans/{plan_id}/experiences`
- `POST /api/v1/projects/{project_id}/plans/{plan_id}/derive-template`（body 需含 `run_id`；若 `run_id` 不属于该计划 → 404 `RUN_NOT_IN_PLAN`，输出「去绑定草案」）

---

## 3. 核心语义契约（审查要点）

1. **项目隔离（跨项目拒绝）**：
   - 所有存储读取按 `project_id` 过滤；纯函数输入的 Fact / RunExperience / 08A evaluation / rejection / objective / run 的 `project_id` 与当前上下文不符时抛 `FieldError`（code：`CROSS_PROJECT_EVIDENCE` / `CROSS_PROJECT_OBJECTIVE` / `CROSS_PROJECT_EVALUATION` / `CROSS_PROJECT_REJECTION` / `CROSS_PROJECT_RUN`），映射 HTTP 400（`CROSS_PROJECT_*`）。
   - URL 路径中的资源属于其他项目（或不存在）时统一返回 404，不泄露其他项目资源是否存在。
   - 前端解析器二次校验 `project_id`，跨项目响应直接抛错不渲染。
2. **过滤与查看范围**：
   - `scope="plan"`（计划内查看）与 `scope="global"`（列表全局检索，**仅限当前项目内全部计划/运行**，绝不跨项目）。
   - 过滤字段：`model`（子串、不区分大小写匹配模型 id/digest 集合）、`language`（支持 `"zh"`、`["zh","my"]`、`"zh-my"` 方向；支持逗号分隔）、`domain`、`hardware`（匹配 GPU 名称、设备 UUID、`resource_kind`（如 `cpu`/`gpu`）、`capability_level`）、`deployment`，另支持 `method`、`template_id`、`outcome` 与自由文本 `query`。
   - 每个未命中项记录精确排除原因（`MODEL_MISMATCH`、`LANGUAGE_MISMATCH`、`DOMAIN_MISMATCH`、`HARDWARE_MISMATCH`、`DEPLOYMENT_MISMATCH`、`OUTSIDE_PLAN_SCOPE` 等），汇总进 `exclusion_reason_counts`。
   - 零匹配时 `no_similar_experience=true`、`state="NO_SIMILAR_EVIDENCE"`、`suggestions=[]`、`hypotheses=[]`、`keep_preset=true`，并附中文「无相似经验（明示无相似项）」说明；**绝不编造相似项**。
3. **事实极性与硬件过期（stale）**：
   - 正向质量支持只认 09A Fact 显式正向信号（`status=="SUCCEEDED"`、`settled` 且 `metrics.negative_result is False` 或 `quality_status=="POSITIVE"`）且环境快照未过期。`status=="SUCCEEDED"` 本身、`policy_skip`、未知指标（`negative_result=None`）、`FAILED` 均不作正向支持。
   - 硬件新鲜度：`snapshot.stale==True`、HOLD+UNKNOWN 状态，或 `now - sampled_at > ttl_seconds`（或时钟偏移 `< -5s`）→ `freshness.state="STALE"`。过期硬件上的正向事实进入 `stale_hardware` 并在 `refs` 标 `usable_for_support=false`（`STALE_HARDWARE_SNAPSHOT`），**不作为当前硬件正向支持**；不同参数取值/陈旧硬件的负向结果作为风险反例引用。
4. **单次观察不直升推荐与相反证据**：
   - 参数候选值必须获得 `>= min_distinct_runs`（默认 **2**）个**不同 `run_id`** 的正向支持（同一 run 的多次 attempt 或多个 Fact 不会增加 `distinct_run_count`），且该取值无同取值新鲜负向反例、未受用户拒绝抑制、未被严格语义门禁拦截。
   - 仅 1 个独立运行支持时只进入 `hypotheses`（`promoted=false`），`state="UNKNOWN"`、`keep_preset=true`。
   - 同一取值在相同匹配条件下同时有正例和新鲜负例 → `contradictions` + `reason_codes` 含 `CONTRADICTED_EVIDENCE`，该参数 `UNKNOWN`、保留基线；同时不同取值的负向事实进入 `counterexamples` 并抬高不确定性。
   - 08A Scorecards/Decision：验签后引用 `scorecard_digest` 与 `decision_digest`；`IMPROVED`+`RECOMMEND_CANDIDATE` 作为指标层正例佐证（`adoption` 仍 `NOT_DETERMINED`），`DEGRADED`/`HARD_CONSTRAINT_FAILED`/`NO_GAIN`/`PARTIAL_IMPROVEMENT`（双向相反）进入 `SCORECARD_DECISION` 反例，`PENDING_REVIEW` 不计正例且默认记入 `pending_reviews`（当 `require_semantic_complete=true` 时拦截建议）。09B 自身永远 `adoption="NOT_DETERMINED"`、`model_replaced=false`。
5. **拒绝建议与前后差异**：
   - `POST /reject` 强制 `confirmed===true`、非空 `reason`（落盘前对密钥/路径做文本脱敏）与 `request_key` 幂等。
   - 传入 `advice` 时校验 `advice_digest`（防篡改；wall 瞬时值 `evaluated_at` 与瞬时相对年龄 `age_seconds` 按 L2 排除瞬时时间规则排除在内容摘要之外，语义新鲜度状态 `stale`/`state`/`sampled_at`/`ttl_seconds`/`reasons` 仍纳入摘要，整数值浮点规范化避免 Python `60.0` 与 JS `60` 表示差异）。服务端同时将每次计算的 advice 原文以 `advice_digest` 为键存入只增不改的 `advice_snapshots` 表，HTTP 拒绝时优先加载服务端原始快照作为权威 `before`（抗客户端 JSON 数字格式重排）。
   - 拒绝范围：`rejection_scope_digest` = `(project_id, 核心目标 languages/directions/domain/deployment)`；拒绝粒度默认到 `suggestion_key`（含参数值，如 `param:learning_rate=0.002`）与 `suggestion_id`。因此后续新运行、过滤微调或不同取值不会意外使拒绝失效，也不会误伤其他目标或其他取值。
   - 响应给出同一 `objective/filters/now` 下的 `before`（拒绝前原 advice）与 `after`（拒绝后 advice）及结构化 `diff`（`state`、建议增删、`parameters` 前后值、`changed_fields`、`evidence_preserved`、`facts_unchanged`）。
6. **Chat 引用正反例（01D ChatStore 合同）**：
   - 09B 写入的 `proposal` 递归不含 `execute/autostart/training_authorized/runnable/run_id/command/shell`（`run_id` 字段投影为 `source_run_id`），并满足 `< 262144` 字节上限；`refs` 参数只传通过 `RevisionRef` 校验的 `{project_id, kind, id, revision, digest}`（≤32 个）。
   - `proposal.positive_examples` 与 `proposal.counterexamples` 存放带 `fact_id`/`fact_digest` 的正反例结构化引用；用户消息 `text` 同时列出 `正例（N 条）` 与 `反例（M 条）` 及完整 `fact_id`（0 反例时明确写 `反例（0 条）`，绝不伪造反例）。
   - 通过 `ChatStore.post_message(..., provider=lambda _: proposal, source_override="DETERMINISTIC_ADVISOR")` 写入，`source` 明示为确定性 advisor，返回 `execution_started=false`、`training_authorized=false`。
7. **`run → draft` 移除路径与密钥后提取模板**：
   - 从该运行真实持久化的 06A DAG `graph`（去矩阵展开 `base_id` 去重、`edges` 归一化）重建 `TemplateRevision` 结构，绑定资源（模型/数据/环境/协议/检查点路径）转为**计划期绑定**而非写死进模板。
   - 键级过滤：密钥（`api_key`/`hf_token`/`access_token`/`password` 等）、路径（`model_path`、`*_path`、`*_dir` 等）、运行态（`run_id`/`attempt_id`/`lease_id`/generation/`recovery` 等）、脚本（`command`/`shell`/`argv` 等）、样本正文（`sample_text`/`predictions` 等）、自动晋级与执行权限字段。
   - 值级过滤：任何绝对路径值（Windows/UNC/Unix/`file://` 及内嵌路径字符串）或含内联密钥字符串的参数值**整体删除**（模板参数中绝不保留可执行的 `<REDACTED>` 占位串），并把字段名记入 `unbound_fields` 提示用户在计划绑定时提供；移除报告只记字段路径、键名、类别和原因码，**不回显密钥或原始路径值本身**（`removed_values_recorded=false`）。自由文本（标题/说明）中的内联密钥与路径替换为 `<REDACTED_SECRET>` / `<REDACTED_PATH>`。
   - 保留合法标量参数（`seed=0` 因假值检查规避而完整保留）；`execution` 固定 `DEFAULT_EXECUTION`（`approval="explicit_run"`, `autostart=false`, `adoption_policy="HUMAN_DECISION_ONLY"`）。
   - 返回 `template`（标准 `TemplateRevision.to_dict()`，已通过 `validate_template`）与 `chat_proposal`（05B `normalizeTemplateProposal` 可直接加载的模板字段 + 去掉根 `execution` 的 ChatStore 安全对象）；写入 `ChatStore` 时 `intent="template"`，可在 05B 模板设计器中通过「Chat 会话 ID」打开并继续编辑/保存（确认不代表执行授权）。
   - `save_template=true` 时先过 `validate_template`（`valid=false` 直接 400 拒绝保存），再走 `service.template_save`（`RevisionStore` CAS `expected_revision` 冲突 → 409），只新增不可变模板版本行，不自动预检、不启动运行。

---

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

### 方式 A：挂到工作台首页或计划页（推荐给集成者）

例如 `App.tsx` 的 `templates` 页（模板页与经验模板提取天然同处）或 `plans` 页，在 `<TemplateDesignerPanel>` 旁边挂：

```tsx
import {ExperienceAdvisorPanel} from "./IterationPanel.tsx"; // 或 "./templates/index.ts"

// 在已选中项目 current 的分支内：
<ExperienceAdvisorPanel project={current.id} />
```

若希望从独立参数跳转（如 `?plan_id=...#/legacy/...` 或 hash query）：
```tsx
const sp = new URLSearchParams(window.location.search);
<ExperienceAdvisorPanel
  project={current.id}
  initialViewScope={sp.get("view_scope") === "plan" ? "plan" : "global"}
  initialPlanId={sp.get("plan_id") ?? undefined}
  initialRunId={sp.get("run_id") ?? undefined}
/>
```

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

# 后端 09B 纯合同 + 真实服务/API 集成 + 既有 T06B advisor 回归
PYTHONPATH=src .venv/Scripts/python.exe -m unittest \
  tests.contracts.test_r6_experience_advisor \
  tests.api.test_r6_experience_advisor_api \
  tests.contracts.test_r45_advisor

# 邻域回归（09A 经验账本、01D Chat、08A 独立评测）
PYTHONPATH=src .venv/Scripts/python.exe -m unittest \
  tests.workflow.test_r6_experience_ledger tests.workflow.test_r6_chat \
  tests.evaluation.test_r6_independent_eval

# 重新生成确定性 Python→TS fixture（可选；字节级可复现）
PYTHONPATH=src .venv/Scripts/python.exe tests/contracts/r6_09b_web_fixture.py

# TypeScript 检查、09B TS/SSR/真实 TCP 测试与生产构建
cd apps/web
pnpm exec tsc --noEmit
pnpm exec tsx --test ../../tests/ui/integration/r6-experience-advisor.test.tsx
cd ../..
npm --prefix apps/web run build

# 真实 Chromium 1280 / 390（正式 ExperienceAdvisorPanel + 真实 TemplateDesignerPanel，临时 Vite 包不覆盖 apps/web/dist）
.venv/Scripts/python.exe tests/ui/integration/r6_09b_browser.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09b-browser-run1 \
  --archive-evidence docs/evidence/r6 \
  --summary-json docs/evidence/r6/09B-browser-report.json
```
