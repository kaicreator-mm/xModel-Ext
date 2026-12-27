# R6 09C 首页与旧入口接续 · 实施与验证证据

- **节点**：`R6_NODE_ID=09C`（Issue #140，review policy: `recommended`，review 类型 `concern`）
- **基线 HEAD**：`6bfd3f1`（`feat(r6): integrate unified model and execution workbench`，共享工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`）。工作期间协调者另行将分支 HEAD 推进至 `59e0f6b`（中间 `a9493b7`；两者均为协调者记录 09B 审查/回归的提交，非 09C 提交）。**09C 全部源码、测试与证据文件均未提交，保留在工作树。**
- **状态**：终轮复审 P1×1 / P2×3 小修与本地回归已完成，**09C 最新修复部分保留在工作树未提交**（初版 `a9e1547`、首轮修复 `a190d0e` 均由协调者提交；本轮修复时分支 HEAD 已被协调者推进至 `2575e1a`；09B 的 `templates` `ExperienceAdvisorPanel` 挂载仍在 HEAD 中并由 09C 原样保留，`git diff apps/web/src/App.tsx` 不含该行）。
- **独立审查历史记录：FAIL（P0=0、P1=2、P2=5，审查对象 `a9e1547`）**。跨项目 objective 残留可覆盖新项目目标，`?page=experience` 可劫持后续显式 hash 路由；另发现计划 key、文案、深链和刷新边界问题。首轮修复 `a190d0e` 复审又发现 **P1=1、P2=3**：无项目段 hash 规范化会丢失显式 `project` 并静默落到当前他项目，目标重读按钮未真正重读 objective，旧 revision 与加载态展示仍有边界问题。修复并重新复审前，本文件不构成 Gate PASS。
- **审查修复后自测结论**：首轮复审遗留的 P1×1 / P2×3 已逐项小修并补齐 tsx 与真实 Chromium 回归（见 §5B/§5）；本轮本地验证全绿（`tsc`/build、09C 两组 tsx 34/34（含原 29 项全部通过）、非 09B 测试 292/292、全量 `npm test` 305/305、Python21、01C27、09C88、首轮审查复现 68/68、终轮审查复现 56/56），**独立复审仍待审查者执行，本 Builder 不自审宣称审查 PASS**。
- **独立 Review / 远端验收**：未执行（Builder 不自审宣称 PASS；09C 结果以协调者串行集成与独立验收为准）。

---

## 1. 边界与 09B 处理（按协调者最新指令执行）

实施过程中协调者先后给出两条指令，**以后者（最新指令）为准**：
1. 早先指令要求按 `EXPERIENCE_ADVISOR_MOUNT.md` 接入 09B router 与面板；曾临时在 `api/__init__.py` 试挂后，协调者随即通知 **09B 独立审查 FAIL（脱敏/硬件/相似性/Chat/原子性严重问题）**，明确要求：
   - **09C 不接入 `ExperienceAdvisorPanel` 或 09B router，等 09B 修复复审**；
   - **首页经验入口明确标「不可用 / 修复中」，不链接到 404**；
   - 其他首页目标/模型/计划/阻塞工作继续。
2. 收到最新指令后**立即撤销了 09C 临时写入 `src/xmodel_ext/api/__init__.py` 的全部内容**。因此 **09C 净后端改动 = 0**，未改 `service.py` / `state.py` / 数据库迁移 / `09A` / `08B` / `FIT` / `09B` 核心文件，也未改 `route.ts`、`api.ts`、`RunWorkbench.tsx`、`ModelsPage.tsx`。
3. 共享工位说明：09C 工作期间及收尾时，并行 **09B 修复者**在本工作树自行改动了 `src/xmodel_ext/api/__init__.py`（09B 自行挂载 router）、`src/xmodel_ext/contracts/advisor_r6.py`、`src/xmodel_ext/workflow/experience_advisor.py`、09B 测试与 09B 证据文档。这些改动**均非 09C 所为，09C 未修改、未回退、未依赖它们**（09C 前端不调用任何 `/experience-advisor/*` 路由）。
4. 首页「经验」处理：
   - 09B 检索/建议/模板提取：明确标签 `修复中 · 暂不可用` + 说明文字 + **禁用 `<button disabled>`（无 `href`）**；计划行的「计划内经验」同样禁用。浏览器实测 **0 次 `/experience-advisor` 网络请求、0 个含 `experience-advisor` 的链接、0 个指向 09B 的 404**。
   - 如实说明：09A 运行事实账本在服务端 SQLite 持久化，但统一 `create_app` 未开放 09A 事实/经验 HTTP 查询接口，首页**不展示编造的经验条数或相似推荐**。
   - 互跳所需的可用经验入口：提供**明确标注为旧版内置种子库（`EXPERIENCE_LIBRARY`，非本项目运行事实）**的既有可用路由 `#/legacy/artifacts/{pid}`（200 可用，页面内既有 `ExperiencePanel` 查询 `/studio/experience`），并注明 `SCOPED_SUCCESS` 为历史限定范围工程记录、不代表本项目模型达标。
   - 旧经验链接（`?page=experience&project=...`、`#/experience/{pid}`、`#/legacy/experience/{pid}`、`#/projects/{pid}/experience`）接续到该既有可用页 `#/legacy/artifacts/{pid}`，并显示说明 Alert（含 09B 修复中说明与种子库边界），不落到 404 或未挂载路由。

## 2. 09C 文件清单（本任务实际改动/新增）

| 文件 | 类型 | 说明 |
|---|---|---|
| `apps/web/src/App.tsx` | 修改（允许；09B 的 `templates` `ExperienceAdvisorPanel` 挂载原样保留） | 首页接入 `ObjectiveSummaryDashboard`；旧链接解析改用 `parseStudioRouteWithLegacy` 并以 `canonicalizeRouteUrl` 一次性 `replaceState` 规范化落地 URL；`navigate` **保留** `window.location.search` 与原生 hash push 历史，依靠 hash-first 解析使显式 hash 优先于 `?page=`；`objective` 采用 `{projectId, record, error, loading}` 绑定状态与 epoch/Abort 竞态保护，切换/catch 立即清空、渲染/保存/refs 仅匹配 `current.id`、未知时禁保存；`chatView` 同样受 epoch 保护并随全局「刷新」重读；URL 项目不存在时在所有页面显示显式警告且不静默换用他项目；`mobile-nav` 增加 `legacy` 中文标签选项；保留 01C 全部必需表单标签、`revision {n}`、`从目标开始 · 可接续草案`、`最近项目`、`流程概览，非运行记录` 与三个旧入口按钮。 |
| `apps/web/src/ToolWorkspace.tsx` | 修改（允许） | 可选向后兼容 prop `locationOverride`（SSR 测试用）；跟踪 hash/search 变化生成 `dlCtx`；`role` 合法深链筛选预填到 `role` state；深链 `run_id`/`runId` 预填到旧 `运行 ID` 输入框；`evaluation` 页的 `IndependentEvaluationPanel` 接收合并后的 `initialSearch`（hash 内 query 与外层 search 均可）并按其 key 隔离；顶部挂载 `LegacyContinuationBar`（含跨入口互跳与 `returnTo` 返回按钮）。原各面板、表单、测试 testid 全部保留。 |
| `apps/web/src/home/routeContinuation.ts` | 新增（独立路由接续纯函数模块） | 不修改 `route.ts`：剥离 hash query 后调用 `parseStudioRoute` 并合并外层/哈希 query；修复 `#/legacy/runs/p1?runId=...`、`#/projects/p1/plans?planId=...`、`#runs?project=...` 原先落到 legacy projects 或 home 且丢 project 的问题；支持退役别名 `#/datasets|templates|plans/{pid}` 与旧经验链接接续到 `artifacts`；`extractDeepLinkContext` 保留 project/plan/run/task/dataset/model/role/evalId/viewScope，`returnTo` 仅允许经 `isSafeReturnTo` 验证的内部 `#/` 链接（拒绝 `https://`、`//`、`javascript:`）。 |
| `apps/web/src/home/objectiveSummary.ts` | 新增（纯模型与契约） | `ObjectiveSummary` 类型与纯构造函数 `buildObjectiveSummary`、`deriveNextActions`（L3 契约 `ObjectiveSummary → 下一步操作`）、`classifyRunRecord`（执行/质量/评价/采纳/训练状态严格分列）。零 fetch/DOM/时钟副作用。 |
| `apps/web/src/home/summaryClient.ts` | 新增（只读组合客户端） | 只发既有生产只读 GET：`candidate-models`（overview 与采纳模型 detail）、`models`、`evaluation/runs`、`plans`、`runs`、`environments`、07C `resource-devices/{uuid}/monitor`（仅对已观测 GPU UUID、最多 2 个）。**绝不请求 `/experience-advisor`**。分源独立容错、跨项目 `project_id` 拒绝、非 JSON（SPA HTML 回退）拒绝。 |
| `apps/web/src/home/ObjectiveSummaryDashboard.tsx` | 新增（首页仪表盘组件） | 展示目标、最佳已采用模型（无则诚实无）、对照与基线保留、GPU 与阻塞、最近计划与运行、下一步操作、经验修复中状态与模型/数据/经验互跳；卡片/按钮 `data-testid` 完整，窄屏 `minmax(0,1fr)` + 文本换行适配 390。 |
| `apps/web/src/home/LegacyContinuationBar.tsx` | 新增（独立旧入口接续组件） | 深链上下文标签（运行/计划/任务/数据/角色/评测）、`returnTo` 安全返回按钮、跨现代与旧版入口互跳、旧经验链接接续 Alert；深链目标运行与数据集经**项目级只读 GET** 自动加载并校验归属，跨项目 404 显式报错不展示他项目数据，`data_admission UNKNOWN` 原样展示。 |
| `tests/ui/integration/r6-home-summary-09c.test.tsx` | 新增测试 | 17 项 tsx 测试：纯模型边界、保留基线、旧未知不标成功、下一步契约、旧链接解析与 `parseExecutionDeepLink` 互操作、显式 mock fetcher 的 HTTP 组合契约（GET-only、不调 09B、失败隔离、跨项目拒绝、非 JSON 拒绝）、SSR 挂载断言。 |
| `tests/ui/integration/r6_09c_browser.py` | 新增测试/证据脚本 | 真实 Vite 生产构建（输出仅在 `--work/dist`）+ 真实 `ApplicationService`/`create_app` + uvicorn TCP + Playwright Chromium（零 `page.route` mock），1280 与 390 新旧项目全旅程。`--work` 目录名强制 `09c-` 前缀；仅在整体 PASS 时复制证据到 `--archive-evidence`。 |
| `docs/evidence/r6/09C-*` | 新增证据 | `09C-browser-report.json`、`09C-home-new-project-1280/390.png`、`09C-home-existing-project-1280/390.png`、`09C-legacy-run-deeplink-1280/390.png` 与本文件。 |

## 3. 关键语义实现对照 L3 09C

- **目标**：目标卡与编辑卡展示语言/领域/部署/质量优先级/comparator；`revision===0` 或无 digest 明确为 `目标草稿（尚未保存版本）`，持久化后为 `已持久化目标版本`；跨项目 `comparator` 拒绝并提示。
- **最佳已采用模型**：
  - 只取 08B 手工采纳槽位指针 `adoption.adopted_ref`（且 `current.decision === "ADOPT"`），**不取** `ModelRevision.is_current`、未采纳候选或 08A `RECOMMEND_CANDIDATE`（08A `adoption=NOT_DETERMINED`）。
  - 无生效采纳显示 `无已采用模型`（撤回 `REVOKE` 后同样显示无，并如实给出历史决定条数）；有候选/有已导入模型但未采纳时也显示 `无已采用模型`。
  - 跨项目 `adopted_ref`、`current` 非 `ADOPT` 冲突、详情 `ref` 与指针 digest/id/revision 不一致时**不展示为有效已采用**（隐藏未核实指标），且不谎报为「正常无采纳」。
  - 采纳接口 500 时显示 `已采用模型读取失败（未知）`（区别于「无」）；详情读取失败时回退指针与列表已核实字段并说明。
  - 详情链接使用 `modelDetailHash`（`#/projects/{pid}/models/{id}?...&returnTo=...`），携带回首页的 `returnTo`。
- **对照与无达标候选保留基线**：取 `/evaluation/runs` 最新一条 08A 记录；`RETAIN_BASELINE`、`HOLD`、`comparable=false`、非 `IMPROVED` 或任何未知 `decision` 均 `keepBaseline=true`，横幅 `无达标候选保留基线` 并给出保留模型标签（`retained_model_digest` 回退 `baseline_model_digest`），`base_replaced=false` 明示。无评测记录时同样显示保留基线/现状，不推断候选更优。即便 `RECOMMEND_CANDIDATE + IMPROVED`，也显示 `指标推荐候选（未采纳，基线未替换）` 并保持 `adoption=NOT_DETERMINED`。同时原样展示 `含工程夹具证据` 与 `real_comet`/`real_gpu` 标签。
- **最近计划与运行**：`/plans`（05C）显示 `预检状态 X（非运行结果）` 与关联最近运行（无运行写 `尚未派发运行（既非失败也非成功）`）。运行列表同时展示执行、质量（`质量未评` 等）、采纳（`未决定采纳`/`归档候选（非当前手工采纳）`）与训练（`非实训（CPU 工程验证）`）标签。DAG `COMPLETE` 仅当 `outcome=SUCCEEDED` 才标执行完成（蓝色非绿色通过色）；旧非 DAG `COMPLETE` 用默认灰标签 `工程流程结束 COMPLETE（旧记录不按质量成功计）`；`UNKNOWN`/缺失/`NOT_RUN`/未识别状态一律 `不标成功`。
- **GPU 与阻塞**：环境 `latest_snapshot` 由后端 `evaluate_capability_snapshot` 实时算 `stale`；全过期时首页 `GPU 环境快照全部过期（STALE）`，绝不把 STALE/HOLD 当作可用 CUDA。新鲜 `READY`+`OBSERVED`+`cuda_available=true`+`capability_level=GPU_CUDA` 才标 `观测到新鲜 CUDA 环境（仍非训练执行授权）`。有观测设备 UUID 时读 07C `monitor` 展示空闲/租约占用/队列（区分全局队列与本项目排队），并原样展示 `workspace.resources` 的 `GPU=UNKNOWN` 服务租约摘要。阻塞覆盖外部回传等待（06E）、恢复/中断、暂停/阻塞任务、GPU STALE/HOLD/监控失败/排队、计划预检 HOLD/BLOCKED、目标草稿及旧未知运行状态，均带可点击处理链接（或聚焦目标表单）。
- **下一步操作**：纯函数 `deriveNextActions(ObjectiveSummary)` 按优先级输出可执行动作（`navigate_hash` / `navigate_page` / `focus_objective`），无任何指向 09B 的链接；浏览器实测点击目标动作后焦点落在 `目标领域` 输入框。

## 4. 旧链接 / 旧入口 / 刷新 / 跨项目浏览器验证要点（1280 与 390 各跑一遍）

- 新项目旅程：多项目下 `#/projects/new/home` 不强制替用户选项目 → UI 创建新项目 → 空模型/空候选/空计划/GPU UNKNOWN 全如实显示 → 下一步聚焦目标编辑器 → 保存目标 `revision 1` → 无模型发 Chat 产生非执行草案（`execution_started=false`, `training_authorized=false`）→ **`page.reload()` 后目标 r1、草案与「无已采用模型」全部保持**。
- 互跳旅程：首页 → 现代模型库（`models-cross-bar`）→ 现代数据集（`LegacyContinuationBar`）→ 现代模型库 → 回首页（同项目往返）；首页 → 旧版内置经验库（`#/legacy/artifacts/{pid}`，真实点击「查询历史经验」`/studio/experience` 200 且出表）→ 回首页。
- 旧项目旅程（B 项目真实种子：02A 导入两个模型 + 08B HTTP 手工采纳 `m-cand` + 08A `no_gain` 持久化 `RETAIN_BASELINE` + 05C `READY` 计划与 06A `gemini_exchange` `WAITING_EXTERNAL` 运行 + FIT 数据集 `UNKNOWN` + 过期 `CapabilitySnapshot` + SQL 种子旧 `UNKNOWN`/`COMPLETE` 运行行）：
  - 首页显示已采纳模型（非「无」）、`无达标候选保留基线`、计划 `预检 READY` 与运行 `等待外部回传` 分离、旧 `COMPLETE` 与旧 `UNKNOWN` 均不标成功、STALE GPU 与交接阻塞项。
  - 已采纳详情链接含 `returnTo` 并打开真实模型详情；「打开 08A 评测详情」打开真实 08A 持久化详情且 `indep-decision-value` 自动加载为 `RETAIN_BASELINE`。
  - 点击阻塞项「打开运行处理」跳到现代 `plans` 对应运行 `WAITING_EXTERNAL`，并看到 07C `r07c-eta-panel` 与 06E `dag-generation-return-mount`。
  - `page.reload()` 后采纳模型与保留基线结论仍由服务端恢复。
- C 项目（导入模型但未手工采纳 + 新鲜 CUDA 快照）：首页诚实 `无已采用模型` 且 `观测到新鲜 CUDA 环境` + 07C 监控显示 `设备空闲`（同时原样显示服务 `GPU=UNKNOWN`）。
- 旧链接矩阵：
  - `#/legacy/runs/{pid}?run_id={legacyUnknownId}&returnTo=...`：上下文标签保留、`运行 ID` 输入框值自动预填为该 ID、深链运行卡显示 `UNKNOWN（不标成功）`、点「返回来源路径」回该项目 home。
  - `#/legacy/data/{pid}?role=FIT&version_id={vid}`：数据版本自动加载且显示 `数据准入 UNKNOWN`，`role=FIT` 预填到「数据角色」Select（`.ant-select-selection-item[title="FIT"]` 可见）。
  - `?page=evaluation&project={pid}` → 旧版 `evaluation` 页（非现代首页，无 `目标领域` 编辑器）；`#/datasets/{pid}` → 旧版 `data` 页；`?page=experience&project={pid}` → 可用旧版经验页 + 09B 修复说明 Alert。
  - 跨项目深链（C 的页面 URL 带 B 的 `run_id`）→ 深链卡显式报 `HTTP 404`，不展示 B 运行状态（该请求为脚本唯一主动触发的预期 404，已精确加入 `expected_negative_http` 白名单）。
  - 不存在项目 `#/projects/nonexistent09cxyz/home` → 显式警告，`目标领域` 编辑器不渲染（未静默替换为 B），且**零 chat 404 请求**；随后用顶部「当前项目」选择 B 恢复正常首页。
- 网络与控制台审计：除上述 1 个预期跨项目 404 外，**0 非预期 HTTP 4xx/5xx、0 `pageerror`、0 非预期 console error、0 非 abort 请求失败、0 `/experience-advisor` 请求**。所有测量页面（含 390 的 legacy `artifacts` 页）`document.documentElement.scrollWidth === window.innerWidth`（390 实测 `390`）。

## 5A. 独立审查 P1/P2 逐项修复对照（供复审）

初版（`a9e1547`）审查结论 P0=0 / P1=2 / P2=5。本次只改 09C 相关块与 09C 自有模块，未回退、未触碰 09B 在 `App.tsx` 的 `ExperienceAdvisorPanel` 挂载（已随 `799072b` 进入 HEAD，本修复 diff 不含该行）。

| 审查项 | 根因 | 修复内容（文件） | 回归验证 |
|---|---|---|---|
| **P1-1** objective 切换/失败不清空、A 目标可 PUT 覆盖 B、慢响应竞态 | `objective` 单值无 project 归属绑定；effect 开始未清空、`catch` 只设全局 error 保留旧值；旧响应仅靠 `abort.signal`（忽略 signal 的 client 可迟到写入）；`buildObjectivePart` 不校验 `project_id` | `App.tsx`：`objState={projectId,record,error,loading}`；派生 `objective` 仅在 `objState.projectId===current.id` 且 `record.project_id===current.id` 且无 error 时非空；effect 起始与切项目立即清空；`objectiveEpoch` + `AbortController` 双保险丢弃迟到响应并校验返回 `value.project_id`；`saveObjective` 捕获保存时 `epochAtSave`/`pid`，迟到保存响应在项目已切或 epoch 变化时不写入，并做 `objectiveEpoch`/`objState.error`/`loading` 多重前置守卫；`editObjective` 按 `pid` 函数式更新；`sendDraft` `refs` 仅在目标绑定当前项目时携带，否则 `[]`；`objectiveRef` 同源守卫；编辑器错误显示 `目标读取失败（未知），已禁止保存`、输入隐藏、保存按钮 `disabled`（程序化 click 也无法发 PUT）。`objectiveSummary.ts`：`buildObjectivePart` 第 5 参可选 `readError`，跨项目 `rec.project_id!==projectId` 直接返回 `verified=false` 未知部分（不泄露对方领域/digest/语言）；`readError`/`!rec` 返回 `verified=false` 未知而非伪造 DRAFT；`nextActions` 目标未知时只给 `retry_objective`（重读）不给 `focus_objective`；仪表盘同步渲染未知 Alert 与「重新读取目标」。 | tsx：`r6-home-summary-09c-review.test.tsx` R1 P1-1 三项。Chromium：`r6_09c_review_browser.py`（两宽度）——A 目标 GET 延迟 2s（真实响应只延迟送达）后 B→A→B 快切，迟到 A 响应到达后仍为 B 目标；B→A 加载中旧 B 输入立即清空且保存禁用；B 目标 GET 500（fault window）后 catch 清空、无输入、保存禁用、摘要未知、无保存下一步、JS 程序化点击保存 **0 PUT**、未知目标发 Chat `draft.refs == []`、恢复刷新后正常绑定且只带 B 的 objective refs、服务端 A 目标 revision/domain 未被改动。 |
| **P1-2** `?page=experience` 劫持后续显式 hash | `parseStudioRouteWithLegacy` 先判 `isExperienceRouteIntent`（其读合并 query 的 `page=experience`），盖过显式 hash；URL 未规范化导致点链接后 hash 变而页不变 | `routeContinuation.ts`：新增 `hasExplicitHashPath` 与显式 experience path 判定，`isExperienceRouteIntent` 在显式非 experience hash 下恒 `false`；`parseStudioRouteWithLegacy` 在显式 hash 下同时剔除解析用 search 的 `page`（双重保险），并支持 `/projects/{pid}/runs/{id}` 映射 `plans`；新增纯函数 `canonicalizeRouteUrl` 一次性规范化旧 query 落地 URL 与路径型 run 裸段 URL（`replaceState`，干净 URL 返回 `null` 不循环；模型详情 hash query 原样保留；非路由 filter 参数保留）。`App.tsx`：mount/`hashchange`/`popstate` 统一走 `applyWindowLocation` 做 `replaceState` 规范化。 | tsx：hash-first 7 种显式 hash + 规范化/model detail hash query/不循环 4 项。Chromium（两宽度）：`?page=experience&project=...` 落地后 `location.hash` 为 `/legacy/artifacts/` 且 search 无 `page`；直接带 `?page=experience...#/projects/.../models` 打开即为 `模型库`；从该 URL 依次点击工作台、模型库、数据集链接后 `location.hash` 与 `h2`/页面全部一致。 |
| P2-1 非 DAG 训练标签暗示实训 | `trainingLabel` 写 `"训练执行记录 " + trainingStatus`（含 `COMPLETE`/`UNKNOWN`） | `objectiveSummary.ts`：非 DAG 改为 `旧记录 training_status=X（不推断实训）`，DAG 非 CPU 工程值也写 `training_status=X（不推断实训资格）`，全函数无 `训练执行` 字样；CPU 工程值仍为 `非实训（CPU 工程验证）`。 | tsx R1 P2 非 DAG 测试；Chromium `legacy-training-label-never-implies-training`（两宽度，真实 65+1 旧运行列表文本断言无 `训练执行` 且含 `不推断实训`）。 |
| P2-2 已采纳横幅仍写未采纳；数据准入无查询硬编码 UNKNOWN | 对照横幅只看 08A 历史 `decision` 写死 `（未采纳）`，未结合当前手工采纳指针；`LegacyContinuationBar` `dataset.data_admission ?? "UNKNOWN"` 缺字段补 UNKNOWN；下一步文案硬编码 `保持 UNKNOWN` | `objectiveSummary.ts`：`buildComparisonSummary` 新增可选 `currentAdopted` 入参（取当前手工采纳指针 `present/verified/digest`）；`metricRecommended` 还要求 `recommendedDigest` 非空（缺摘要回退保留基线）；推荐模型 digest 等于当前已采纳 digest 时横幅 `指标推荐模型已手工采纳（当前采纳指针生效）`（不含 `未采纳`），当前已采纳另一模型时写 `指标推荐候选（未替换当前已采纳模型）`，只有确认槽位无采纳时才写 `未手工采纳`；`adoption` 一律说明为评估时点快照；下一步对照动作标题/原因联动；跨数据集动作不再硬编码 UNKNOWN。`LegacyContinuationBar.tsx`：仅当 payload 含非空字符串 `data_admission` 才显示 `数据准入 {原值}`（附「来自后端返回原值」），否则显示 `数据准入：未查询/未返回` 并注明「不补写 UNKNOWN」。 | tsx R1 P2 横幅 4 场景与数据准入 3 场景 + 文案断言。Chromium：FIT 数据集真实返回字段显示 `数据准入 UNKNOWN` 且附「来自后端返回原值」证明（字段缺失显示 `未查询` 由 tsx SSR 覆盖）。 |
| P2-3 plan 未按 `plan_digest` 去重、key/href 不带 revision、全局 >50 运行断言未派发 | 按原数组 map、`key=planId`、href 无 revision；`runs` 截断到 50 后无匹配即 `hasRuns=false` 显示「尚未派发」；下一步文案也硬编码「尚未派发运行」 | `objectiveSummary.ts`：先按 `plan_digest` 去重再取前 5；`hasRuns` 改为 `boolean \| null` 三态（有匹配运行恒 `true`；仅 `planRunStates` 明确 `none`（该计划运行查询为空）才 `false`；未匹配样本/查询失败均 `null` + `runCheckNote` 明确「不断言未派发」）；`planHref` 携带 `revision=` 与 `plan_digest=`；下一步计划原因按 `hasRuns`/`runCheckNote` 生成不再硬编码。`summaryClient.ts`：全局 `/runs` 不再截断为 50（保留服务端至多 200 条用于匹配和阻塞）；对已展示计划并发做权威只读 `dagPlanRuns(projectId, plan_id, {limit:1})`（`/plans/{id}/runs` 仅返回 DAG 运行，符合严格解析器）写入 `planRunStates`（失败进 `unknown` 绝不落 `none`）。仪表盘 `key={p.planDigest}` 并带 `data-plan-digest`，显示 `plan_digest` 摘要与三态文案。 | tsx：plan 去重/revision 测试 + `SummaryClient` 模拟 80 条他计划全局运行的三场景（per-plan 有运行→`hasRuns===true`、空→核验空、503→`null` 且 SSR 行内无「尚未派发运行」）。Chromium（两宽度）：B 真实 DAG 运行之后注入 65 条更新 rowid 旧运行，首页计划行仍显示 `最近运行：DAG 执行完成（COMPLETE · outcome=SUCCEEDED）` 而非未派发，digest 唯一、href 含 `revision=`/`plan_digest=`。 |
| P2-4 路径 runId 未提取；不存在项目非首页无提示 | `extractDeepLinkContext` 只查 query `runId`；`missingRouteProject` Alert 只放在 home 分支 | `routeContinuation.ts`：`extractRunIdFromPath` 覆盖 `#/legacy/runs/{pid}/{runId}`、`#/runs/{pid}/{runId}`、`#/projects/{pid}/plans/{planId}/runs/{runId}`、`#/projects/{pid}/plans/runs/{runId}`、`#/projects/{pid}/runs/{runId}`，并提取路径 `planId`/`taskId`；`parseStudioRouteWithLegacy` 与 `canonicalizeRouteUrl` 规范化 `/projects/{pid}/runs/{id}` 为 plans run 路径。`App.tsx`：将 `missing-route-project-alert` 提升到所有页面分支之前，描述带目标页面与旧入口名；`current` 为 null 不挂载任何项目级组件。 | tsx：6 种路径 runId + 规范化往返解析。Chromium（两宽度）：旧路径 `#/legacy/runs/{pid}/{runId}` 深链卡真实加载目标运行且 URL 保留 runId（如实说明：legacy `runs` 页上既有 06B `DagExecutionPanel.syncUrl` 会将 URL 改写为其自身 `?page=runs...#/legacy/runs/{pid}` 形式，`replaceState` 不发事件，09C 深链卡与运行输入预填保持原目标）；现代 `#/projects/{pid}/runs/{dagRunId}` 自动规范化进 `plans` 并加载目标 DAG 运行（`dag-run-state=COMPLETE`）；不存在项目 URL 在 `datasets` 与 `legacy/runs` 非首页均显示显式警告且不渲染他项目工具组件。 |
| P2-5 legacy mobile 标签、全局刷新不刷 chat 草稿、`navigate` 丢 search | `mobile-nav` options 无 `legacy`，390 旧页显示裸值 `legacy`；`chatView` effect 不依赖 `revision`；`navigate` 用 `replaceState` 清空 `window.location.search` | `App.tsx`：`mobile-nav` 增加 `value:"legacy"` 选项（标签 `旧版工具 · {legacyPage}` 或 `旧版工具`）；已采纳卡增加中文 `手机实机可用`/`质量资格` 标签。`chatView` effect 依赖加入 `revision` 并加 `chatEpoch` 竞态保护与 `value.project_id===targetId` 校验，全局「刷新」触发重新读取消息与草案。`navigate` 去掉 `replaceState` 清 search 逻辑，直接 `window.location.hash = targetHash` 保留 search 并原生 push 历史。 | tsx：既有 shell/SSR 回归通过。Chromium（两宽度）：1280/390 `mobile-nav` 选中标签含 `旧版工具` 非裸 `legacy`（390 额外截图）；后端经 HTTP `POST /drafts/objective/edit` 外部推进草案 revision 后，不刷新页面只点全局「刷新」，浏览器 `草案 JSON` 自动变为新 marker 内容；带 `?keep_param=persistMe` 经菜单 `navigate` 两次后 search 保留，浏览器 `go_back()` 恢复上一次 models URL 与页面。 |

## 5B. 首轮修复（`a190d0e`）复审遗留 P1×1 / P2×3 最终小修对照（供复审）

首轮修复后复审结论为 P1×1 / P2×3。本轮仅做以下小修，未触碰 09B 挂载、后端或其他 agent 文件：

| 复审项 | 修复内容（文件） | 回归验证 |
|---|---|---|
| **P1×1** 无 pid 段 hash 规范化丢显式 `project`（如 `#/legacy/runs?project=A`、`#runs?project=A`、`#/legacy/evaluation?project=A` 或外层 `?project=A`），从 B SPA 跳 A 后 URL 无 pid，reload 后落到当前/他项目 | `routeContinuation.ts` 新增导出纯函数 `hashPathHasProject(hashOrPath, pid)`（仅检查路径段是否确实含同一 pid）。`canonicalizeRouteUrl`：先按路由计算 `baseHash`；若 `route.project` 非空而 `baseHash` 路径不含该 pid，则写回 `studioHash(route)`（把 project 嵌入规范 hash 路径，如 `#/legacy/runs/{pidA}`）并令 `replaceHash=true`；`out` 参数中**仅当 `hashPathHasProject(baseHash, route.project)` 为真才删除 query 的 `project`**，否则保留；非路由筛选参数继续保留。规范化幂等（第二次返回 `null` 不循环）。 | tsx 新增 R2 测试覆盖 7 种 hash query / 外层 query 无 pid 组合（含 `#/legacy/runs`、`#runs`、`#/legacy/evaluation`），均断言 `hashPathHasProject` 为真、用结果重新 `parseStudioRouteWithLegacy`（模拟 reload）得到同一 `pidA` 与原 `legacyPage`、二次规范化返回 `null`，以及路径已有同 pid 才删 query。Chromium 新脚本 `r6_09c_review2_browser.py`（两宽度各 6 变体 × 2 检查 = 12 检查/宽度）：从 B 首页用 SPA 跳转（`location.hash` 或 `pushState`+`popstate`，设置 `window.__spaKeepMarker` 证明未整页刷新）到 6 种无 pid 段 URL，断言未刷新即选中 A 且 URL hash 含 A 的 pid，再 `page.reload()` 后仍选中 A 且仍是目标 `runs`/`evaluation` 旧入口。 |
| **P2-a** 三个「重新读取目标」只 reload sources 不发 objective GET；加载中显示警告/retry | `App.tsx`：`objectiveLoading` 改为 `current && (objState.projectId!==current.id || objState.loading)`（切项目当帧即为 loading 无闪烁），传 `objectiveLoading={objectiveLoading}` 与 `onRetryObjective={()=>reload(n=>n+1)}`（递增 App `revision` 同时触发 App `client.objective` GET 与仪表盘 `refreshNonce` 重读 sources）。`ObjectiveSummaryDashboard.tsx` 新增 `objectiveLoading` / `onRetryObjective` props 与 `handleRetryObjective`（优先调 `onRetryObjective`，缺省回退本地 `reload`），统一接到三个入口（卡片 `summary-retry-objective-btn`、下一步 `act-retry-objective`、阻塞项「重新读取目标与摘要」）。模型 `buildObjectivePart` 增加可选第 6 参 `loading`（`ObjectiveSummaryPart.loading`），`loading` 态 `stateLabel="目标读取中"`、不产生 `objective-unknown` 阻塞与 `retry_objective` 下一步；仪表盘加载中只渲染 `role="status"` 的 `objective-summary-loading`（内含 Spin），不渲染 `summary-objective-error` 警告、任何 retry 按钮或编辑按钮。 | tsx R2 测试：`objectiveLoading=true` 且带陈旧 `errors.objective` 时模型与 SSR 均只有 Spin、无警告/三类 retry/编辑按钮；错误态 SSR 三个重试入口齐全。Chromium `r6_09c_review2_browser.py`（两宽度）：fault window 500 保持目标错误态，逐一用 `page.expect_request` 点击卡片、下一步、阻塞项三个重试按钮，全部捕获到对当前项目 `/objectives/default` 的真实 GET 且计数递增；去掉故障后卡片重试成功恢复真实目标值；注入 2.5s 延迟目标 GET 切换项目，加载中 `objective-summary-loading` 含 `.ant-spin` 可见且 `summary-objective-error`、卡片/下一步 retry 均不存在、保存禁用，延迟结束后 Spin 消失目标显示。 |
| **P2-b** 计划预检 blocker `id` 用 `planId` 易与同 `plan_id` 多 revision 冲突 | `objectiveSummary.ts` 计划 blocker `id` 改为 `plan-preflight-${p.planDigest}`（计划本已按 `plan_digest` 去重）。 | tsx R2：同一 `plan_id` 不同 `plan_digest` 的两个 HOLD 计划产生两个互不相同的 `plan-preflight-{digest}` id。 |
| **P2-c** 旧 revision 链接只是 URL 带 `revision`，通用工作台仍按 `plan_id` 取最新版且文案可能暗示钉住 r1 | 新增导出组件 `PlanRevisionDeepLinkCard`（在 `LegacyContinuationBar.tsx` 内，随 `LegacyContinuationBar` 在 `page==="runs"` 且深链含 `planId` 与 `revision` 时自动挂载，覆盖现代 `plans` 与旧 `runs` 页）：调用 **`dagClient.dagPlan(project, planId, {revision})`**（`api.ts` 既有方法，真实请求 `GET /plans/{plan_id}?revision={revision}`），严格核对返回 `project_id`、`d.revision === revision` 与 `d.plan_digest === planDigest`；任何不一致、404 或异常均显示 `plan-revision-error`（「未用最新版本顶替」），绝不回退展示最新版。`routeContinuation.ts` 的 `extractDeepLinkContext` 新增 `planDigest`、`revision` 字段。文案与链接：计划行链接改「查看计划版本 r{revision} 快照」，`plan-revision-note` 明确说明「本卡按 revision 精确请求并核对 plan_digest；下方通用计划工作台按 plan_id 加载与选择版本，其当前版本以面板内显示为准，本卡不表示下方通用工作台已钉住 r…」；`deriveNextActions` 计划下一步标题改为「查看最近计划版本 r… 详情」并注明通用工作台版本口径。 | tsx SSR：精确版本卡显示 `r1` 与完整 `plan_digest` 及「下方通用工作台按 plan_id / 不表示已钉住」说明；错误卡只显示「未用最新版本顶替」不显示版本 digest。Chromium（两宽度，真实同 `plan_id` 的 **r1 与 r2 两个 pinned revision、两个不同 plan_digest**）：首页两行 `data-plan-digest` 同时包含 r1/r2 且互不重复；点击 r1 行「查看计划版本 r1 快照」后 `plan-revision-loaded-value` 显示 `已加载精确版本 r1`、`plan-revision-digest` 等于 r1 的 digest（非最新 r2），且捕获到真实 HTTP 请求 URL 带 `revision=1`；伪造不匹配 `plan_digest` 链接显示摘要不一致错误且不显示版本；`revision=999`（真实后端 404）显示错误卡不显示最新 r2。 |

## 5. 实测命令与结果（本轮修复后本机执行，非引用历史结果）

当前基线 HEAD：`2575e1a`（协调者持续推进后的工作树 HEAD；09C 本轮小修未提交，工作区另有并行 agent 未提交的 `native_hf.py`/`df13_cuda.py` 等训练文件，09C 未触碰）。下表全部为本轮源码定稿后重新实测结果：

| 验证项 | 命令 | 本轮实测结果 |
|---|---|---|
| 类型检查与官方构建 | `./node_modules/.bin/tsc --noEmit`；`npm --prefix apps/web run build` | 均 **PASS**（build exit 0，`built in 16.90s`；`apps/web/dist/index.html` SHA-256 与本轮 `09C88` 包一致） |
| 09C 两组 tsx（原 29 项 + 新增 5 项 R2 回归） | `tsx --test r6-home-summary-09c.test.tsx r6-home-summary-09c-review.test.tsx`（在全量 `npm test` 中亦通过） | **34/34 PASS**（其中原 29 项全部 PASS） |
| 非 09B 前端测试 | `tsx --test tests/ui/shell/*.test.tsx`（`integration` 排除 `r6-experience-advisor.test.tsx`） | **292/292 PASS** |
| 全量 `npm test` | `npm --prefix apps/web test` | **305/305 PASS，0 fail** |
| Python 21 相邻 API `unittest` | `test_r6_unified_web_integration_api.py` + `test_r6_objective_api.py` + `test_workspace.py` | **21/21 PASS**（27.96s） |
| 01C 27（真空库 + 最终官方 `apps/web/dist`） | 清空 `_tmp` state 后 `r6_shell_browser.py` | **27/27 PASS** |
| `09C88` | `r6_09c_browser.py --work .../09c-browser-final-r1 --archive-evidence docs/evidence/r6` | **88/88 PASS**（1280 44/44、390 44/44） |
| 首轮审查复现 `68` | `r6_09c_review_browser.py --work .../09c-review-final-r1 --archive-evidence docs/evidence/r6` | **68/68 PASS**（1280 34/34、390 34/34） |
| 终轮审查复现 `r6_09c_review2_browser.py`（新） | `r6_09c_review2_browser.py --work .../09c-review2-r1 --archive-evidence docs/evidence/r6` | **56/56 PASS**（1280 28/28、390 28/28；报告 `09C-review2-browser-report.json` 与截图 `09C-review2-home-1280/390.png` 已归档） |
| diff 空白与报告哈希核对 | `git diff --check`；三份报告 `source_sha256` 对磁盘文件复核 | PASS；三份 JSON 报告均为 LF，`source_sha256` mismatches 均为 `[]` |

## 6. 恢复/复跑方式与未证明边界

复跑 09C 浏览器旅程（在仓库根目录）：
```bash
# 09C 基础 88 检查（零 route mock）
.venv/Scripts/python.exe tests/ui/integration/r6_09c_browser.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09c-browser-rerun \
  --archive-evidence docs/evidence/r6

# 首轮审查 P1/P2 复现 68 检查
.venv/Scripts/python.exe tests/ui/integration/r6_09c_review_browser.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09c-review-browser-rerun \
  --archive-evidence docs/evidence/r6

# 终轮 P1x1/P2x3 复现 56 检查
.venv/Scripts/python.exe tests/ui/integration/r6_09c_review2_browser.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09c-review2-rerun \
  --archive-evidence docs/evidence/r6
```
- 所有临时产物（Vite 构建、SQLite 库、运行目录、原始截图与日志）均写入 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09c-*`，不在仓库内遗留临时数据库或构建目录；`apps/web/dist` 为 `.gitignore` 忽略的官方构建输出。
- 未证明边界见第 1 节与两份报告 `boundaries_not_proven` / `fault_injection_declared`：
  - 首页 09B 卡片仍保持禁用「修复中」展示以维持 `09C88` 断言契约；09B 自身的正式 `ExperienceAdvisorPanel` 由协调者挂在 `templates` 页（09C 完整保留未回退），09C 未对 09B 修复后效果单独背书；09A 本次运行事实 HTTP 读取仍未由 09C 使用；
  - 未运行真实 GPU 训练/推理、真实 COMET、真实 Gemini/Drive 外部回传；
  - 08A `no_gain` 对照使用服务端协议场景（页面明确标含工程夹具证据、`real_comet/real_gpu=NOT_RUN`）；
  - 手工采纳不等于质量、手机可用或部署资格（页面明确标 `mobile_usable=false`、`quality_qualified=false`、`base_replaced=false`）；
  - 09C 独立 Review（`recommended`）未在本 Builder 上下文内执行或自审宣称通过。

## 旅程对齐 09C P2 收尾后的行为（`0d262e8`）

`r6_09c_browser.py` 仍断言 P2 收尾（`ea8c1c6`）之前的首页经验卡片：`experience-repairing-tag` 含「修复中」且入口按钮禁用。该占位自 `ea8c1c6` 起已被「正式入口可用」的启用链接取代（见 `09C-p2-closure.md` 与 `r6_09c_review2_browser.py`），旧脚本在当前树必然失败。断言改为：经验卡片可见、入口为启用的 `<a>` 且 `href` 指向正式面板路由、卡片文本不含「修复中 / 暂不可用」、首页不挂载经验面板且零 09B advisor 请求。此后 1280 / 390 两宽全部检查 PASS。
