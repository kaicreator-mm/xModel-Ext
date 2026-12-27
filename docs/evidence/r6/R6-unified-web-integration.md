# R6 统一正式 Web 集成（06E / 07C / 08B / 08A 入口接线与审查 P2 闭环）

> 状态：统一正式 Web 集成已提交为 `6bfd3f1`；本文保留 Builder 阶段的实测记录。最终候选仍以 10C 的精确 SHA/TREE 和安静树复跑结果为准。
> 基线工作区：`D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（共享工位；本文不修改候选内部实现、经验账本或 FIT credential 语义）。

## 1. 生产代码最小改动清单

| 文件 | 改动性质 | 内容 |
|---|---|---|
| `src/xmodel_ext/api/__init__.py` | 纯追加为主（`fastapi` import 增加 `Body`） | `create_app` 内挂载 08B `CandidateModelService` + `create_candidate_router`；新增 `GenerationReturnError` 异常处理器（精确 `status_code` + `code` + `repair_prompt` 信封）；新增 3 条只读 07C 路由 |
| `src/xmodel_ext/workflow/service.py` | 8 行插入（仅 `handoff_accept`） | stock `service.handoff_accept` 在调用 `accept_return` 前调用 `enforce_stock_exchange_accept_gate`（透传 `clock`/`request_key`/`license`/`name`） |
| `src/xmodel_ext/workflow/data_factory.py` | 纯追加（`enforce_stock_exchange_accept_gate` 等辅助函数） | stock 03B accept 服务端权威 06E TTL / `06E:` 标签绑定 / 项目归属门禁；纯 03B 交接零行为变化 |
| `src/xmodel_ext/workflow/recovery.py` | 仅改 07C 区块（`_compute_accounts`、`_intervals_from_lease_events`、`estimate_resource_eta` 07C 段） | 07C 审查 P2 修复：未知活动不默认 training 的分账一致性配合、attempt/restart 计数、terminal 无 `finished_at` 记录时不展示 `TERMINAL`/0s 且墙钟守恒 |
| `apps/web/src/environments/resourceEta.ts` | 07C 模块内修改 | 与 `recovery.py` 镜像同步（墙钟守恒、attempt/restart 计数、terminal record 门禁）；`buildTelemetryFromTaskDetail` 不再把 unknown 活动写成 `training`（保持 `null` 进入未分类分账与 UNKNOWN 样本匹配），`unit` 缺省交回样本/历史推断，无 `finished_at` 且非 RUNNING 的 attempt 不伪造到当前时刻的区间 |
| `apps/web/src/environments/resourceController.ts` | 07C 控制器修改 | `ResourcePoller` 用 `isOfflineFetchError`（或注入 `isOffline`）分类；`reduceFetchState` 4xx 时 `online=true`；`describeFetchFreshness` 区分「离线（连接中断）」与「请求未通过（HTTP 4xx / 非离线）」 |
| `apps/web/src/environments/resourceClient.ts` | 微调 | `isOfflineFetchError` 仅 `status===0` 或 `>=500` 判离线；对象 `detail.message` 提取 |
| `apps/web/src/environments/ResourceMonitorPanel.tsx` | 07C 组件修改 | `disabled` 时不发起轮询、不渲染 `Spin`（无缓存时显示已禁用空态，有缓存时静态展示且刷新按钮禁用/不转圈）；区分 `r07c-offline-alert` 与 `r07c-http-error-alert`（monitor 同理）；`hasTerminalRecord` UI 兜底门禁（即使直接传 `result` prop 伪造 `basis=TERMINAL` 而 `expected_finish` 为 null 也不展示「已结束」） |
| `apps/web/src/RunWorkbench.tsx` | 追加挂载（既有视图/测试 props 兼容） | `gemini_exchange` handoff（`channel` 或 `cursor.handoff_contract.channel`）且具真实 `handoff_id` 时在任务详情挂载 `<GenerationReturnPanel>`（模块级 `createGenerationReturnHttpClient()` 单例，可经 props 注入替换）；有真实 `td` 且 `td.project_id===state.project` 时挂载 `<ResourceEtaPanel projectId taskDetail run environmentDetail>`（无样本诚实 `ETA UNKNOWN`）；任务详情提供「在该节点打开独立评测（08A）」深链按钮（`?source=node&scenario=bidirectional_improve&run_id=...&task_ids=...#/legacy/evaluation/<pid>`） |
| `apps/web/src/models/ModelsPage.tsx` | 仅入口挂载（20 行插入） | 列表视图（非 `detailRoute`）挂载 `<CandidateModelsPanel projectId={project} onOpenModelRevision=...>`（跳 02B `modelDetailHash`），以及「进入模型库独立评测（08A）」按钮切换内嵌 `<IndependentEvaluationPanel initialSearch="source=library">` + 可刷新深链。未改 `models/` 下任何其他文件 |

## 2. 新增后端路由与挂载细节

### 08B 候选路由（`create_app` 内 `include_router(create_candidate_router(...))`）

- 复用 `service._model_import_registry()` 同一个 `ModelImportRegistry`（同一 `model-imports.sqlite3`，不建第二套权重库），与 02A/02B `service.model_revision` / `model_revisions` 直接互通。
- `CandidateModelService` 缓存在 `service.__dict__["_candidate_model_service_08b"]`，重复 `create_app(svc)` 复用同一实例。
- `authorize_project` 双侧 fail-closed：经 `service.store.project(pid)` 校验项目存在（`KeyError` -> False -> 路由 404 `PROJECT_FORBIDDEN`），服务实例与 router 传同一函数（不触发 builder 的 `authorize_project=None` 报错）。
- `output_root`：默认 `service.root/candidate-assets`；当 `approved_roots`（含 `registry.cache_roots`）非空且 `service.root` 不在其内时自动落到 `approved[0]/candidate-assets`，满足 `CandidateModelService` 的 `output_root` 必须在 approved/cache roots 内的校验。
- `CandidateTransformError` 全局 handler 保证即使 `_run` 之外的异常也按状态码映射返回带 `detail.code/receipt` 的 JSON。

### 07C 三条只读路由（接 `recovery.py` 真实 store/manager 遥测）

- `GET /api/v1/projects/{pid}/jobs/{job_id}/resource-eta` → `collect_job_resource_eta(service.store, job_id, project_id=pid)`；先 `service.store.project` 与 `leases.get_job` 校验归属，未知/跨项目 job 统一 **404**（不泄露跨项目存在性）。
- `GET /api/v1/projects/{pid}/resource-devices/{device_uuid}/monitor` → `collect_device_resource_monitor(service.store, device_uuid, project_id=pid)`；未知项目 404，非法 device_uuid 400。
- `POST /api/v1/projects/{pid}/resource-eta/estimate` → 纯函数 `estimate_resource_eta`（body 即 telemetry dict，绝不碰队列/GPU）；校验项目存在，拒绝 body 内 `job.project_id`/`project_id` 与路径不一致（400 `CROSS_PROJECT_DENIED`）。
- 只读证明：`ResourceEtaRoutesTests` 对 3 类请求前后做 SQLite `iterdump` SHA-256 对比完全一致；并用真实 `uvicorn` + 原生 Node fetch 验证 `createResourceEtaClient` 严格解析器全部通过（`jobEta`/`deviceMonitor`/`estimateTelemetry`/404 `ResourceEtaHttpError.status`）。

### stock `/handoffs/accept` 服务端 06E 门禁（保留 03B 兼容）

`service.handoff_accept` 先执行 `enforce_stock_exchange_accept_gate` 再调 `accept_return`：

- **纯 03B 兼容**：`export.name` 不以 `06E:` 开头且 sidecar `generation_links` 中无该 `exchange_handoff_id` 行时直接放行（连 `bridge.sqlite3` 都不创建、不打开写事务）。03B 参数校验顺序、跨项目 `HandoffError` 400 信封完全不变（`test_03_http_cross_project_status_codes...` 原断言不改通过）。因此浏览器客户端守卫（仅存在浏览器）不再是唯一防线，直接 `curl` / Python 调 stock accept 同样受门禁约束。
- **标签与项目绑定（`06E:` 前缀包）**：
  - 从标签解析 `dhid`，必须在 `store.dag_handoff` 中存在且 `dag_h.project_id == path project_id`（跨项目标签 → 404 `CROSS_PROJECT_DENIED`；不存在 → 409 `EXCHANGE_HANDOFF_TASK_MISMATCH`）。
  - 复用 `verify_exchange_binding_for_dag_handoff` 强制精确 `export.name == "06E:" + dhid`、`channel=="gemini_exchange"`、`prompt_digest`、`schema_type`、`direction` 一致（防拿别人/他任务的 `06E:` 标签套在篡改 prompt_digest 的包上绕过）。
  - 侧车一致性（若有 sidecar 行）：拒绝跨项目绑定行、跨任务复用同一 exchange 包、与该任务已绑定 `exchange_handoff_id` 不符（409 `HANDOFF_ID_MISMATCH` / `EXCHANGE_HANDOFF_ALREADY_BOUND`）。
- **TTL 权威门禁**：`draft_ttl_seconds` 取自持久化 06A `cursor.handoff_contract.draft_ttl_seconds`（侧车缺失也能执行，不依赖易失 sidecar）；调共享纯函数 `evaluate_draft_acceptance_gate`（含 `mapping_revision`、active draft、TTL `now-created_at>ttl`、manifest、复核状态），失败抛 `GenerationReturnError`（`DRAFT_EXPIRED` 为 **409** 且携带 `repair_prompt`）。时钟与 `accept_return` 一致（HTTP 用 `time.time`，bridge 调用透传 `self.clock`）。
- **幂等重放保护**：若 `(project_id, request_key)` 已在 `acceptances` 表落库且 `payload_digest` 相同，跳过 TTL 拒绝交给 `accept_return` 原样回放（03B 重试语义保留），但项目与标签绑定校验始终执行。
- **侧车自定义名绑定分支**（Python `bind_exchange_handoff` 允许非 `06E:` 名）：仍强制 `prompt_digest`/`schema`/`direction`/项目与 `draft_ttl_seconds` 门禁。

## 3. 07C 审查 P2 闭环对照

1. **活动默认不把 unknown 当 training**：`buildTelemetryFromTaskDetail` 删除 `if (!activity) activity = "training"`，保留 `null`；`metadata` 不写入空 `activity` 覆盖，RUNNING 区间活动未知计入 `unclassified_seconds`（`training=0`），`unit` 缺省交由 `estimate_resource_eta` 从样本/历史推断。
2. **attempt/restart 计数**：不再用非 winner 不可见段或 `("seg", b0)` 段起点把单任务多个无 `lease_generation` 的区间算成多次重启；改为综合区间显式 `lease_generation>=1` 去重数、显式 `attempt` 去重数与 `job.attempt`（及 `telemetry.attempts`）得出 `attempt_count`，`restart_count=max(0, attempt_count-1)`（无活跃执行且无代数信息不虚构）。`terminal` 尾段计入 `unclassified` 残差桶，移除手工覆盖 `wall_seconds` 补丁，保证 `training+generation+scoring+wait+unclassified == wall` 恒成立。
3. **4xx 不冒充离线**：`isOfflineFetchError` 对 4xx 返回 false；reducer `online` 在收到 4xx 时恢复为 `true`（证明服务可达）；poller 传 `offline:false`；新鲜度标签与 Alert 分「离线/连接中断」与「HTTP 4xx/请求未通过（非离线）」两种文案与 testid。
4. **disabled 不转圈**：`disabled` 时清理/不创建 poller、无缓存数据渲染空态（`r07c-disabled-empty` / `r07c-monitor-disabled-empty`）无 `Spin`；有缓存静态展示、刷新按钮 `disabled` 且不 `loading`。
5. **无 terminal record 不展示**：`estimate_resource_eta` 仅在终态且 `finished_at` 非空时给 `basis="TERMINAL"` / `0s` / `expected_finish`；`state` 称终态但无 `finished_at` 时给 `status="UNKNOWN"`, `basis="TERMINAL_RECORD_MISSING"`, 全部边界/预计完成时刻 `null`，不生成到 `now` 的假 SUCCEEDED 区间，`idle_reason_label` 也不称「任务已结束」。UI 另有 `hasTerminalRecord` 兜底拦截外部直传 `result` prop 的情况。
6. **冻结 parity 可再生成**：新增 `tests/ui/integration/export_r6_07c_parity.py`（内置规范 `PARITY_INPUTS`），一键从 Python `estimate_resource_eta` 重新生成 `tests/ui/integration/fixtures/r6_07c_parity_cases.json`（8 个向量：原 4 个 + terminal record 有/无 + 无 lease_gen 段计数 + 多代/多 attempt 计数 4 个）。TS 测试从该 JSON 读取（`npm test` 不需要 Python），Python `test_frozen_parity_fixture_regenerates_byte_identically_from_python` 断言提交内 JSON 与内存实时重生成逐字节一致，TS 测试用严格解析器 + `deepApprox`（1e-10 容差）验证 Python↔TS 完全同构。

## 4. 测试与构建实测结果（全部本地实测，非引用历史结果）

- 新增正式 API 测试 `tests/api/test_r6_unified_web_integration_api.py`：**8/8 PASS**（16.33s）：
  - 08B `create_app` 挂载 2 项（注册表复用、未知/跨项目 404、400 `detail.code`、重复 `create_app` 单例复用、`approved_roots` 外 `state_root` 回退）。
  - 07C 3 路由 3 项（冷任务/运行中 0 样本 UNKNOWN、跨项目/未知 404、DB digest 只读不变、monitor 结构、estimate 与 Python 一致、跨项目 400）。
  - stock accept 06E 门禁 3 项（过 TTL stock HTTP 409 `DRAFT_EXPIRED` 带 repair_prompt 且账本 acceptances 零增长、进程内 `clock` 同样拒绝、fresh 200 +1、同 `request_key` 幂等回放 +0；伪造标签配篡改 prompt 409 `EXCHANGE_HANDOFF_PROMPT_MISMATCH`、跨项目标签 404 `CROSS_PROJECT_DENIED`、不存在标签 409、合法标签 200；纯 03B 同名兼容 200 + 真实 `GenerationReturnBridge.bind_exchange_handoff` 自定义名分支 TTL 拦截/fresh 放行）。
- 07C 单测与 parity：`tests/workflow/test_r6_resource_eta.py` **19/19 PASS**；`tests/ui/integration/r6-resource-eta.test.tsx` **17/17 PASS**。
- 新增入口 tsx 测试 `tests/ui/integration/r6-unified-web-integration.test.tsx`：**4/4 PASS**（`gemini_exchange` 挂载与非 gemini 拒绝挂载、task detail `ResourceEtaPanel` UNKNOWN、08A 节点链接、`ModelsPage` 列表挂载候选面板/详情路由不挂）。
- 相邻 Python 回归联合复跑：`unified_web_integration_api + resource_eta + leases + environments + handoff_api + generation_return_http + generation_return(workflow 11) + independent_evaluation_api` 共 **114/114 PASS**（95.92s）。
- FIT credential 未改回归：`tests/api/test_r6_fit_credential_loop_api.py` **4/4 PASS**（56.11s）。
- 前端全量 `npm --prefix apps/web test`：**267/267 PASS（0 fail, 0 skipped，36.05s）**。
- 生产构建 `npm --prefix apps/web run build`（`tsc --noEmit && vite build`）：**PASS（exit 0，最终 `built in 14.20s`）**；仅既有 antd `"use client"` 与 chunk 大小警告。`git diff --check` 我方文件 PASS。
- 真实 Chromium 1280/390 冒烟（`tests/ui/integration/r6_unified_web_browser.py`）：
  - 正式 Vite 打包 `apps/web/index.html` → `main.tsx` → **`App.tsx`**（非 harness 页），写入 `_tmp` 独立 `dist`（不碰 `apps/web/dist`），后端为真实 `create_app(svc)`（脚本不额外 `include_router`，直接证明生产 `create_app` 自带全部所需路由），uvicorn loopback TCP 同源服务，Playwright Chromium `--disable-gpu` 零 mock。
  - 结果 **PASS**：1280 与 390 各 **21/21 检查 PASS**（合计 42/42），`dist/index.html` SHA-256 `ce147198890562e79b76ca52abe5ba65559c9bcac3149c5527869dcfdc705003`，报告内绑定最终源文件 SHA-256。浏览器网络错误响应严格白名单校验（只出现脚本主动触发的 3 个负例 404/400/409，零非预期 4xx/5xx），0 `pageerror`，0 应用 console error，所有页面 `scrollWidth <= innerWidth`（390 无横向溢出）。
  - 验证路径：`#/projects/{pA}/models` 候选面板渲染 + overview 200 + 08A 展开选到真实 `/models` 选项；`#/projects/{pA}/plans` 加载真实 `WAITING_EXTERNAL` run 与任务 → 任务详情 `ResourceEtaPanel` UNKNOWN + `GenerationReturnPanel` 实时读到 `run.state=WAITING_EXTERNAL`、`handoff.state=PENDING` → 点击节点 08A 入口进入 `IndependentEvaluationPanel` node 模式且 `run_id`/`task_id` 预填一致 → B 项目候选隔离。
  - 最终报告：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\integration-browser-q2_0ik6r\evidence\r6-unified-web-browser-report.json`，截图同目录 `screenshots\`（1280/390 各 4 张）。临时构建/状态目录全部位于 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\integration-*`。

## 5. 未证明边界与共享工位说明

- 未运行 GPU 训练/推理、真实 COMET、真实 Drive/Gemini 网络同步（沿用各域本地合成/CPU 工程验证边界）；本冒烟不重复跑 08B LoRA 合并与量化训练全流程（由 08B 自身测试覆盖），验证的是正式 `create_app` 路由挂载、候选面板入口与项目隔离。
- `Attempt/restart` 语义为窗口内观测代数/显式 attempt 与 `job.attempt` 的保守最大值口径；纯显式 `intervals` 未给 `activity` 时保持 unknown（未分类）而不回退 training。
- 共享工位中 `IterationPanel.tsx`、`templates/*`、`contracts/advisor.py`、`experience_advisor*` 等改动/未跟踪文件均属并行 09B builder；`candidates.py` 的 P2 修复由 08B builder 完成并已在本工作树验证兼容。本任务未对上述文件做任何写入。

## 后续更正：07C 审查 P2 修复引入的离线告警接线反转

本文件 §3 记录的 07C P2 修复（`6bfd3f1`）在挂载面板处以 `offline={st.online !== false}` 接线，语义反转：网络中断渲染「HTTP 4xx / 服务拒绝，服务在线」告警，4xx 渲染「离线 / 连接中断」告警。当时的 19/17 用例只覆盖 reducer 与直接传 prop 的视图，未覆盖接线；能够到达接线的 `r6_07c_browser.py` 又因生产路由先注册而被遮蔽，故该缺陷未被本文件的自验证发现。已在 `0d262e8` 修复并补回归，详见 `07C-resource-eta.md` 末节。
