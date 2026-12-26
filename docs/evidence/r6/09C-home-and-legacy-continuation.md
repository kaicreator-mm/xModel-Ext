# R6 09C 首页与旧入口接续 · 实施与验证证据

- **节点**：`R6_NODE_ID=09C`（Issue #140，review policy: `recommended`，review 类型 `concern`）
- **基线 HEAD**：`6bfd3f1`（`feat(r6): integrate unified model and execution workbench`，共享工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`）。工作期间协调者另行将分支 HEAD 推进至 `59e0f6b`（中间 `a9493b7`；两者均为协调者记录 09B 审查/回归的提交，非 09C 提交）。**09C 全部源码、测试与证据文件均未提交，保留在工作树。**
- **状态**：本地实现与本地验证完成，**未执行 `git commit` / `git push`**（按协调者指令保留在工作树）。
- **独立审查：FAIL（P0=0、P1=2、P2=5，审查对象 `a9e1547`）**。跨项目 objective 残留可覆盖新项目目标，`?page=experience` 可劫持后续显式 hash 路由；另发现计划 key、文案、深链和刷新边界问题。修复并重新复审前，本文件不构成 Gate PASS。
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
| `apps/web/src/App.tsx` | 修改（允许） | 首页接入 `ObjectiveSummaryDashboard`；旧链接解析改用 `parseStudioRouteWithLegacy`；`navigate` 清理陈旧 `?page=`/`?runId=` 搜索参数并保留原生 hash 历史与 `hashchange`；监听 `hashchange` + `popstate`；无项目参数链接保留当前选中项目；URL 项目不存在时显示显式警告且**不静默换用其他项目冒充**；`objective`/`chatView` 仅在项目经 `workspace` 验证存在（`current` 非空）时请求（消除不存在项目的 chat 404）；全局「刷新」同步刷新目标与摘要；现代模型库页加 `models-cross-bar`（回首页/现代数据集/旧版经验库互跳）；保留 01C 全部必需表单标签、`revision {n}`、`从目标开始 · 可接续草案`、`最近项目`、`流程概览，非运行记录` 与三个旧入口按钮。 |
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

## 5. 实测命令与结果（本机执行，非引用历史结果）

| 验证项 | 命令 | 实测结果 |
|---|---|---|
| 类型检查 | `cd apps/web && ./node_modules/.bin/tsc --noEmit` | **PASS**（exit 0） |
| 官方生产构建 | `npm --prefix apps/web run build`（`tsc --noEmit && vite build`） | **PASS**（exit 0，`built in 15.71s`；仅既有 antd `"use client"` 与 chunk 大小警告）。`apps/web/dist/index.html` SHA-256 = `54da7b0ecbe1eae25985442de5b681b1d048028344ebc0e5031233aa78fa8dd7`，与浏览器报告中的构建产物 SHA-256 **完全一致**。 |
| 新增 09C tsx 测试 | `tsx --test ../../tests/ui/integration/r6-home-summary-09c.test.tsx` | **17/17 PASS** |
| 非 09B 前端全量（shell + integration 排除 09B 自有 `r6-experience-advisor.test.tsx`） | `tsx --test ../../tests/ui/shell/*.test.tsx`（排除该 09B 文件后的 `integration/*.test.tsx`） | **275/275 PASS**（258 既有非 09B + 17 新增 09C，0 fail） |
| 官方 `npm test` 全量（含并行 09B 修复中的自有测试） | `npm --prefix apps/web test` | **280 pass / 1 fail（共 281）**；09C 17 项全部 PASS，其余非 09B 全 PASS。唯一失败为 **09B 自己的** `C1. live TCP HTTP client...`（`tests/ui/integration/r6-experience-advisor.test.tsx` 内嵌 Python `store.claim(dirty_rid, ...)` 抛 `StateConflict: run not queued`，live server 提前退出）。该文件与 `advisor_r6.py`/`experience_advisor.py` 属于共享工位中并行 09B 修复者正在改动的文件，**非 09C 代码路径，09C 首页也不调用 09B**。 |
| 相邻 Python API 回归 | `.venv/Scripts/python.exe -m unittest tests/api/test_r6_unified_web_integration_api.py tests/api/test_r6_objective_api.py tests/api/test_workspace.py` | **21/21 PASS**（24.13s） |
| 既有 01C 浏览器回归（空库冷启动 + 官方 `apps/web/dist`） | 启动空库 `ApplicationService` + `create_app` + 静态服务后跑 `tests/ui/integration/r6_shell_browser.py` | **27/27 PASS**（`state: PASS`，含空库建项目、目标 r1、Chat 草案编辑/确认/刷新保持、`为手机做中缅离线翻译` 计数=1、`流程概览`/`最近项目` 计数=1、模型导入详情 Card+Lineage、390 无溢出、`?page=evaluation` 旧深链、0 page error）。原始输出在 `_tmp/xModel-Ext-i106-r6-k3/09c-shell-check/out`。 |
| 09C 真实 Chromium 1280 / 390 | `.venv/Scripts/python.exe tests/ui/integration/r6_09c_browser.py --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09c-browser-r5 --archive-evidence docs/evidence/r6` | **PASS**：1280 **44/44 PASS**、390 **44/44 PASS**（共 88/88），退出码 0。 |
| diff 空白检查 | `git diff --check -- apps/web/src/App.tsx apps/web/src/ToolWorkspace.tsx` | **PASS**（无输出） |

浏览器报告绑定源文件 SHA-256（本报告文件与最终源文件逐项核对 `MATCH`）与构建产物 SHA-256。`git commit` 未执行。

## 6. 恢复/复跑方式与未证明边界

复跑 09C 浏览器旅程（在仓库根目录）：
```bash
.venv/Scripts/python.exe tests/ui/integration/r6_09c_browser.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09c-browser-rerun \
  --archive-evidence docs/evidence/r6
```
- 所有临时产物（Vite 构建、SQLite 库、运行目录、原始截图与日志）均写入 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09c-*`，不在仓库内遗留临时数据库或构建目录；`apps/web/dist` 为 `.gitignore` 忽略的官方构建输出。
- 未证明边界见第 1 节与报告 `boundaries_not_proven`：
  - 09B 检索/建议/提取与 09A 本次运行事实 HTTP 读取不在本节点验证范围（09B 修复复审后由协调者决定是否接入）；
  - 未运行真实 GPU 训练/推理、真实 COMET、真实 Gemini/Drive 外部回传；
  - 08A `no_gain` 对照使用服务端协议场景（页面明确标含工程夹具证据、`real_comet/real_gpu=NOT_RUN`）；
  - 手工采纳不等于质量、手机可用或部署资格（页面明确标 `mobile_usable=false`、`quality_qualified=false`、`base_replaced=false`）；
  - 09C 独立 Review（`recommended`）未在本 Builder 上下文内执行或自审宣称通过。
