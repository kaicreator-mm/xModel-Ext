# R6 06E · 生成计划与回传集成工程证据

- 任务：06E 生成计划与回传集成（L3：`GenerationPlan+ReturnManifest→DatasetRevision`；内外生成共用执行页；下载提示词、选回传目录、核对字段差异、发起修复、回链详情；外部等待释放显卡/执行槽；错交接 ID、跨项目、过期草案、重启接续负例）。
- 审查与提交状态：基线 `740e640` 独立审查 PASS；Hardening 已提交为 `77b8f4b11db5e378fc472efc500df2c9c8a60022`，原审查者对该 delta 复核 **PASS 维持（P0=0、P1=0）**。默认确认、桥接错误信封、W1/W2/W3 恢复、重复行与数量钳制均关闭；真实 Drive/Gemini 与统一挂载仍为独立后续边界。

## 0. 独立审查绑定与小范围 Hardening 增补（`77b8f4b` 已提交并复核 PASS）

- **独立审查基线**：提交 `740e640f329fb273100e742988445bbf7c192ab0`（`feat(r6): integrate generation return exchange`）上的独立审查结论为 **PASS（P0=0、P1=0、P2=9）**。审查基线版本对应本文件下方原 §1 表中的 13 个源/测试文件 SHA-256 与 `740e640` 内提交内容。
- **后续 Hardening 主体身份（本轮新增、未提交）**：分支 `task/i106-r6-local`，hardening 验证时仓库 `HEAD=3852c9d09309a5e854006ca939cf2a1e8ba5ff5b`（共享工作区分支上有其他并行提交，**这些未提交 hardening 不在该 HEAD commit 内**；精确主体由下表 13 个文件的 SHA-256 与 git blob SHA-1 绑定）。
- **改动边界（严格圈定，不扩大）**：仅修改 `src/xmodel_ext/workflow/data_factory.py`、`tests/workflow/test_r6_generation_return.py`、`tests/ui/integration/r6-generation-return.test.tsx` 与本证据 md；其余 10 个源/fixture 文件内容与 `740e640` 相同（`fixture.json` 仅工作区 CRLF 存储与 git blob LF 的换行差异，内容一致）。未改 `service.py`、`state.py`、`api/__init__.py`、`plan_compiler.py`、`RunWorkbench.tsx`、`api.ts` 或任何 TS 运行时源文件；未执行 `git commit` / `git push`，未回滚任何并行改动。当前 `RunWorkbench.tsx`、`api.ts`、`service.py`、`api/__init__.py` 在工作区的 `M` 状态均属并行 FIT 集中代理的未提交工作。
- **提交前门禁提示**：本 hardening delta 在独立审查 PASS（`740e640`）之后产生，提交前请协调者/独立审查上下文确认本小 delta（或直接按下表 SHA-256 审查 delta）。

### 0.1 已修复项（#1 / #3 / #4 / #6 / #8）

1. **#1 `export_prompt` 默认显式确认门禁**
   - `GenerationReturnBridge.export_prompt(..., *, confirmed=False, ...)` 默认由 `True` 改为 `False`；未传参、`confirmed=False`、`confirmed=None` 均抛 `GenerationReturnError(code="CONFIRMATION_REQUIRED", status_code=400)`，且不写任何 outbox 目录、不改绑定。桥内部需要导出的调用点（`start_external(export_package=True)`、恢复后按需导出、`_export_missing_download`）均显式传 `confirmed=True`。
   - 测试：`test_08_export_prompt_default_confirmed_false_explicit_gate`（Python）覆盖默认省略、`None` 拒绝及显式 `confirmed=True` 成功（既有用例另覆盖 `confirmed=False`）；TS 既有导出测试内补 `exportForDagHandoff(projectId, dagPending)`（完全省略 `opts`）拒绝断言。
2. **#3 `HandoffError` → `GenerationReturnError` 统一错误信封**
   - `_gr_error` 改为**永不返回 `None`**：`GenerationReturnError` 原样返回；`HandoffError` 子类保留 `.code`（`CROSS_PROJECT_DENIED`/`HANDOFF_NOT_FOUND` 404、`STALE_MAPPING_REVISION`/`REQUEST_KEY_CONFLICT`/`MANIFEST_DIGEST_MISMATCH`/quarantine/drift 409、`CONFIRMATION_REQUIRED` 400、其他 `HandoffError` 400），完整保留 `details` 与 `repair_prompt`；`_HandoffConflict`/`_HandoffDriftError` 一律 409；`PlanCompilerGateError` 保留 `status_code` 与 `reasons`；`StateConflict` → `STATE_CONFLICT` 409；`KeyError` → `NOT_FOUND` 404；其他 `ValueError`（含非 `HandoffError` 的 `ContractError`）→ `INVALID_VALUE` 400；未知异常 → `BRIDGE_DOWNSTREAM_ERROR` 500。
   - 新增 `self._svc_call(fn, ...)` 统一调用出口；原先未包装的 `handoff_get` 裸抛点（`initiate_repair`、`_draft_expiry_and_staleness`、`download_prompt`、`status` 等）以及 `bind_exchange_handoff`、`accept` 中的 `handoff_get`/`handoff_accept`/`dataset_revision_detail` 全部接入，桥内 7 处 `service.handoff_get` 调用已全部经 `_svc_call` 包装（grep 可核）。已去掉无意义的 `try/except: raise` 包装。
   - `GenerationReturnError.body` 固定 8 键：`detail, code, reasons(=[code]), details, repair_prompt, training_authorized=False, runnable=False, autostart=False`；`details` 经 JSON 序列化清洗，`.body` 保证 `json.dumps(..., allow_nan=False)` 可直接序列化。
   - 测试：`test_09_handoff_error_normalized_envelope_no_raw_leak` 用真实 03B 未知交接 `HandoffError`（零 mock）+ `mock.patch` 注入 `HandoffError`/`HandoffConflict`/`ContractError`/`RuntimeError`，逐字段断言只抛 `GenerationReturnError` 且信封精确。
3. **#4 dispatch 成功 → sidecar 绑定写入崩溃窗口：可恢复/重绑入口 + `status` 文案与行为一致**
   - **新增公共恢复入口 `recover_binding(project_id, run_id, task_id, *, exchange_handoff_id=None, dag_handoff_id=None, supervise=True, lease_ttl=30, request_key=None, request_digest=None)`**：从 06A 持久表（`dag_runs` 的 `public_request_key`/`graph`、`dag_tasks`、`external_handoffs.cursor.handoff_contract`）重建或补齐缺失/不完整（`dag_handoff_id=NULL`）的 sidecar `generation_links` 行；校验项目（跨项目 `CROSS_PROJECT_DENIED` 404）、任务存在与外部属性、`dag_handoff_id` 匹配（不符 `DAG_HANDOFF_ID_MISMATCH` 409）、`handoff_contract.channel == "gemini_exchange"`（否则 `NOT_GENERATION_EXCHANGE_TASK` 409）。对尚未进入外部等待的任务只通过真实 06A 接口驱动：`QUEUED` → `supervise_dag_run`；`INTERRUPTED`/`RECOVERY_REQUIRED` → `dag_run_action(..., "resume")` 后按需 `supervise_dag_run`；用户主动暂停 `PAUSED` 不擅自恢复（报 `RUN_PAUSED_REQUIRES_RESUME` 409）；`supervise=False` 时未就绪报 `HANDOFF_NOT_READY` 409。Upsert 冲突分支只回填 `dag_handoff_id`/`state`/`updated_at`，**保留原 `history_json`、`last_accept_json`、`repair_count` 和原 `request_digest`**。传入 `exchange_handoff_id` 时走完整 `bind_exchange_handoff` 校验，失败绝不把错 ID 留在 link 行。
   - **`start_external` 对 W1/W2/W3 自愈**：同 `request_key` 已存在 sidecar 行时核对 `request_digest` 后调用 `recover_binding` 推进未完成的外部停泊/回填 `dag_handoff_id`（不再对已崩溃但未停泊的 run 只读返回未推进状态）；sidecar 无行但 `dag_runs` 已有 `(project_id, public_request_key=request_key)`（W1：dispatch 提交后、sidecar `INSERT` 前崩溃）时，核对持久 graph 节点的 `kind="external"`、`generation_plan_digest`、`draft_ttl_seconds` 一致后**直接认领该 durable run** 调 `recover_binding` 恢复并保留原 `req_digest`，**绝不重复 dispatch 出第二个 run**（`IDEMPOTENCY_KEY_CONFLICT` 保护异计划同键）。
   - **`status` 指引与行为一致**：新增 `recover=False` 参数；当 `link` 不存在且显式 `recover=True` 或传入 `exchange_handoff_id` 时，真实调用 `recover_binding`；当 `link` 存在但 `exchange_handoff_id` 列为 `NULL` 且传入 `exchange_handoff_id` 时也调用 `bind_exchange_handoff` 真正落库（而非只在返回字典临时回显）；未显式要求恢复时报 `GENERATION_LINK_NOT_FOUND` 404，错误消息与 `details.recovery_method="recover_binding"` 明确指向真实存在的恢复入口。
   - 测试：`test_10_dispatch_sidecar_crash_windows_recoverable_and_rebindable` 用真实 `supervise_dag_run` 故障注入模拟 W1（无 sidecar 行、run `QUEUED`）与 W2（部分行 `dag_handoff_id=NULL`）以及 W3（已 `WAITING_EXTERNAL` 已导出但丢 sidecar 行），断言 `start_external` 重试认领同一 `run_id` 且 `dag_runs` 计数恒为 1、第三次重试仍幂等命中、`status(..., exchange_handoff_id=...)` 把 `exchange_handoff_id` 真正写进 DB link 行，并覆盖跨项目/错 `dag_handoff_id`/错 `exchange_handoff_id` 负例。
4. **#6 去重复行**
   - 删除 `initiate_repair` 中连续重复的 `run_row=self.service.store.run(run_id)` 行。
   - 去掉 `accept` 中已被 `evaluate_draft_acceptance_gate` 覆盖的重复 `manifest_digest` 与 `state/verification` 后置重复检查块（将 `manifest_digest=explicit_md` 直接传入 `_draft_expiry_and_staleness` 一次判定）；移除未使用的 `_row_public` 死代码辅助（由 `_svc_call` 取代）。
5. **#8 内部生成 `count>80` 显式拒绝、不静默截断**
   - 新增 `_enforce_studio_count`（仅允许 `1..80`）：`count>80` 报 `GenerationReturnError(code="COUNT_EXCEEDS_STUDIO_LIMIT", status_code=400, details={"count": ..., "max_count": 80})`，非正整数报 `INVALID_STUDIO_COUNT`。
   - 在 `start_internal` 入口（`prior` 回放判定与任何写库之前）同时校验 `pv["count"]` 与 dict 输入 `scenarios` 的 `count` 合计（防止“顶层 `count` 写小、`scenarios` 和写大”绕过），并删除 `_studio_proposal` 中的 `min(80, pv["count"])` 静默截断。
   - 测试：`test_11_internal_count_over_80_rejected_not_silently_clamped` 覆盖 `count=81/120` 拒绝且 `status_internal` 查无落库记录、`count=50` 但 `scenarios` 和为 95 拒绝，以及边界 `count=80` 持久化模板 `scenarios` 合计恰为 80（无本地 teacher 时真实 `HOLD`）。

### 0.2 仅记录、留待主会话集中处理项（#2 / #5 / #7，按要求本轮不改）

1. **#2 stock 服务端 TTL（仅记录）**：`draft_ttl_seconds` 的 `DRAFT_EXPIRED` 过期拦截目前只在 06E Python `GenerationReturnBridge.accept` 与浏览器 `GenerationReturnClient.acceptTaskReturn` 门禁内执行；stock 03B `POST /api/v1/projects/{pid}/handoffs/accept` 服务端本身只强制 `latest_mapping_revision` 与实时目录/manifest/字节复核，不读取 sidecar TTL。绕过 06E 客户端/桥直接调 stock 路由时，超龄但未换 `mapping_revision` 且字节未漂移的草案仍可能被 stock 接口接受。**主会话集成建议**：集中写正式 06E 服务端 accept 路由时，在服务端事务内读取并强制 `draft_ttl_seconds`（或在 03B accept 服务端钩子统一支持 `draft_expires_at`），使 TTL 成为服务端权威门禁而非客户端自觉。
2. **#5 标签约束（仅记录）**：`name == "06E:<dag_handoff_id>"` 标签目前由 Python `bind_exchange_handoff`（对 `06E:` 前缀强制匹配，对非 `06E:` 自定义名采用 prompt_digest/schema + sidecar 唯一约束）与浏览器纯 HTTP 守卫（强制精确标签匹配）执行；stock 03B 服务端 `/handoffs/preview` 与 `/handoffs/accept` 不理解也不强制 `06E:` 任务绑定标签。**主会话集成建议**：在正式 06E 服务端 preview/accept 路由内把“任务 ↔ exchange handoff”绑定关系作为服务端持久字段/外键或事务内强制标签校验，避免依赖调用方自觉走 06E 入口。
3. **#7 私有 DB（仅记录）**：`GenerationReturnBridge` 当前自建独立 sidecar SQLite 文件 `service.root/generation-exchange/bridge.sqlite3`（独立连接与事务，不纳入 `StateStore` `workspace.sqlite3` 的事务、schema migration、备份/回滚生命周期）。核心绑定行丢失时本轮已可通过 `recover_binding` 从 06A `external_handoffs` 游标重建，但 sidecar 内的本地 `history_json` / `last_repair` 审计序列在 sidecar 文件物理丢失时无法从 06A 重建。**主会话集成建议**：集中把 `generation_links` 表并入 `StateStore` 统一迁移/事务与备份，或明确 sidecar 的所有权、备份包含关系、孤儿行清理与多实例并发写入策略。

### 0.3 Hardening 后的验证结果（绑定下方最终文件哈希）

| 验证项 | 结果 | 日志 / 工件（均位于 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\`） |
|---|---|---|
| Python 06E 两个文件（`test_r6_generation_return.py` 11 项 + `test_r6_generation_return_http.py` 4 项） | **PASS 15/15**（exit 0，64.12s） | `06e-final-py15.log` |
| Python 相关联合回归（上述 2 文件 + 03D studio、03B handoff、handoff API、generation-studio API、06A durable engine、data_factory preflight 共 8 文件） | **PASS 113/113**（exit 0，189.83s） | `06e-final-py-regression.log` |
| 前端 06E 测试（最终哈希） | **PASS 11/11** | `06e-final-ts11.log` |
| 前端全套串行 `--test-concurrency=1`（TS 时钟修复后、最后一次纯空白清理前运行；空白清理不改语义） | **PASS 232/232**（exit 0） | `06e-hardening-ts-serial.log` |
| TypeScript 类型检查 | `src/exchange/**` 定向 `tsc` **PASS（exit 0）**；最终检查时全量 `tsc -p tsconfig.json` 有 1 个错误，但**全部来自并行 08B 文件** `src/models/CandidateModelsPanel.tsx(222,82)`（`quality_status` 不在 `EvaluationInfo`），`src/exchange/**` 与 `RunWorkbench.tsx`/`api.ts` 均为 0 错误；且 7 个 exchange 运行时文件与曾全量 `tsc` exit 0 的 `740e640` 逐字节相同 | `06e-final-tsc.log` |
| `git diff --check`（我方变更文件）与 SHA-256 漂移复核 | **PASS（exit 0，无行尾空白；测试/回归后 SHA-256 与下表零漂移）** | — |
| 真实 Chromium 1280/390 | 原审查基线 `740e640` 上实测 **PASS 100/100** 的报告（§8）保持有效对应不变；**7 个 TS/HTML 运行时文件与 `r6_06e_browser.py` 脚本均与 `740e640` 相同**，但**本轮 hardening 后的 Python bridge 未重新执行浏览器 E2E**（协调者指示 15 项与相关回归通过后立即冻结、不扩大）。如需把 Chromium 报告也直接绑定到 hardening 后 Python bridge 哈希，提交前可用 §9 命令一键重跑（约 1 分钟，脚本未改、桥内部导出均显式 `confirmed=True`） | 原报告 `06e-browser-evidence-final/r6-06e-browser-report.json`（SHA-256 见 §8） |

**验证期间的共享环境外部事件（如实记录，未回滚他人）**：
- 运行恢复前后宿主机曾出现瞬时内存耗尽峰值（pytest 与 `filelock` 抛 `MemoryError`；事后检查物理内存空闲恢复至约 58 GB、Windows commit charge 约 42%，非持续内存不足）。因该中断产生的未完整报告目录未复用，最终验证均使用新状态/日志。
- 验证中途工作区 `src/xmodel_ext/workflow/state.py` 曾被并行经验账本改动把 `LeaseHeartbeat.__init__` 误植为 `StateStore` 构造函数体，导致 06A 子进程 worker 报 `TypeError: LeaseHeartbeat.__init__() got an unexpected keyword argument 'ttl'`。本代理未修改/回滚 `state.py`，立即通报协调者；对应代理恢复 `LeaseHeartbeat` 原 `__init__` 签名实现后，上方 **15/15** 与 **113/113** 均在该恢复后环境、下方最终文件哈希上串行实测通过。
- TS 测试时钟固定化说明：原 TS 测试部分用例用墙钟 `Date.now()` 调 `acceptTaskReturn`，而静态 fixture 的 `draft_ttl_seconds=3600`（1 小时）；跨时段复跑时 fixture 草案自然超 1 小时触发 `DRAFT_EXPIRED`（3 项失败）。已将 TS 测试中的时钟统一固定为 `FIX_NOW = created_at + 60s`（专门测试 `DRAFT_EXPIRED` 的用例仍显式传自己的过期 `nowEpoch`），消除测试时间炸弹；TS 运行时代码未因此改动。

### 0.4 Hardening 后 13 个源/测试文件精确身份（SHA-256 + git blob SHA-1）

| 文件 | 字节 | 相对 `740e640` | SHA-256 | `git hash-object` |
|---|---:|---|---|---|
| `src/xmodel_ext/workflow/data_factory.py` | 119864 | `本轮变更` | `0ee0154d067d5cdc2368d76af7b22acfc3bf6273a39336888e246bb8f7b3e7b6` | `fb55ddf365b758d581039b38aeb9b310867745da` |
| `apps/web/src/exchange/index.ts` | 292 | `相同` | `6334e98ca7f6197e60c2399720f8e66dba9018a45feeb60dc4cbadd8faf74cc7` | `53d7fd51f57f527b0d5392b50548ec2eebf9b250` |
| `apps/web/src/exchange/generationTypes.ts` | 30202 | `相同` | `0d26fab8611ec3a91ed8e0d5e09e6496a46d215981931ced887db1423a1cf7bb` | `b9b5f7b478095ba65d436843229042cb9e76ff4f` |
| `apps/web/src/exchange/generationClient.ts` | 27676 | `相同` | `e6e293fe0fd8aa2474d4de80b9ac423243938997057ecc220a58b8b8bf91457a` | `b15804b7b0ce8b0995180669156d4a9c350e2697` |
| `apps/web/src/exchange/generationController.ts` | 31847 | `相同` | `4917b695128c61876d2a26f023a0465997e551b9b9d592101444c47b5753b64e` | `c5a08620971161e8ec83d9b03ac607cae81531f7` |
| `apps/web/src/exchange/GenerationReturnPanel.tsx` | 37046 | `相同` | `0417b16677e5c62c159c4e0879acae3ba3a913e454839b1f5997932c4a12c8b5` | `3d7dba22884c823c9230538fea160389a053b1b2` |
| `apps/web/src/exchange/harness.tsx` | 3592 | `相同` | `bc08d4537b32e9294c39c425a36607c78c29d2cddb71c2df7f145ebd24d65c1a` | `eba018f32632d12d0b7027c6d5f43592e4aea006` |
| `apps/web/src/exchange/harness.html` | 347 | `相同` | `12677b82873f1ccc7a2b94d39048fd982fa4016ee9fe4fca9b63d94b21efff47` | `7a02eec54992cad768595f9d0613853c8f456118` |
| `tests/workflow/test_r6_generation_return.py` | 50584 | `本轮变更` | `ff3b1701b147c88039330ed471245b32c6e4dc54f37dd891d66bbc9bf635bd02` | `6225e90e58f26e0ab2e65e889bcf0ff036c6435f` |
| `tests/api/test_r6_generation_return_http.py` | 21530 | `相同` | `f8572336ee247effbe1b382a440f306641f153c11ae8c8363b07eeb05161b8f6` | `85a93ff89575f6700f253b876673060f2fbed92e` |
| `tests/ui/integration/r6-generation-return.test.tsx` | 33032 | `本轮变更` | `1580fd8eff6eaaa5bea4dddccac31d343498f66d07c6442dd8f72f38863c8573` | `1fde2d0817df3e4131dafe6963a08740d3a3536b` |
| `tests/ui/integration/r6_06e_browser.py` | 57256 | `相同` | `5390172f7f2331937bea596c383ee00cfcdef06c5e0d3d8e8a92d3804d2c8a15` | `051125ddcca2c289ba61dd8af15fc3a5b7a085d4` |
| `tests/ui/integration/fixtures/r6_06e_fixture.json` | 118431 | `相同` | `a080295b2bc634979c5e30ee06ec2dfcfd0390a741df3b153ab48380a34eca7b` | `e63d780305d3945fc2b2b81424a5bbe9146961ed` |

（本 md 文件自身不参与上表自引用哈希；核对命令：`git hash-object <file>` 或对文件原始字节做 SHA-256。）

---

## 1. Exact subject（Validation Tuple）

因按要求未提交，精确被测主体用 `git HEAD` + 下表全部源/测试文件的工作区 SHA-256 绑定：

- 仓库/工位：`kaicreator-mm/xModel-Ext` · `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`
- 分支：`task/i106-r6-local`；基线 `git HEAD = d8414c1e8b0a96e22683f5e28f9067e283ad0213`
- 平台：Windows x64（win32）；Chromium：`151.0.7922.34`（`C:\Users\cc\AppData\Local\ms-playwright\chromium-1234\chrome-win64\chrome.exe`，Playwright `1.66.1`）
- Python：工位 `.venv`（CPython `3.13.12`，含 fastapi/uvicorn/filelock/datasets/playwright）；`pytest 8.4.2` 通过 `PYTHONPATH=C:/Users/cc/AppData/Local/Temp/pytest_py313_shim` 引用本机既有纯 Python pytest 缓存（未下载/安装任何运行时或依赖）。
- Node 工具链：`apps/web/node_modules/.bin/{tsc,tsx}` 与 `vite`（只读使用现有 `node_modules`；生产构建输出到 `_tmp` 隔离目录，**未覆盖共享 `apps/web/dist`**）。
- 并行工位说明：同一工位内有其他代理并行修改 `api/__init__.py`、`QualityPanel.tsx`、`recovery.py`、`environments/*` 等文件。本代理**从未修改/回滚**这些文件；`apps/web/src/RunWorkbench.tsx` 与 `apps/web/src/api.ts` 的 `git status --short` 已验证为**完全干净（空输出）**。以下 SHA-256 对应最终冻结文件（已做行尾空白与 EOF 单换行规范化；规范化后重跑了 Python 06E 11 项、tsc、tsx 11 项、串行全套 tsx 与隔离 `vite build`，哈希复核零漂移）。

| 文件（相对仓库根） | 字节 | SHA-256 |
|---|---:|---|
| `src/xmodel_ext/workflow/data_factory.py` | 109281 | `7e5ae842d11d4043116dcc484f5fc5c11f1a2f853023c28a1ef87f142718247b` |
| `apps/web/src/exchange/index.ts` | 292 | `6334e98ca7f6197e60c2399720f8e66dba9018a45feeb60dc4cbadd8faf74cc7` |
| `apps/web/src/exchange/generationTypes.ts` | 30202 | `0d26fab8611ec3a91ed8e0d5e09e6496a46d215981931ced887db1423a1cf7bb` |
| `apps/web/src/exchange/generationClient.ts` | 27676 | `e6e293fe0fd8aa2474d4de80b9ac423243938997057ecc220a58b8b8bf91457a` |
| `apps/web/src/exchange/generationController.ts` | 31847 | `4917b695128c61876d2a26f023a0465997e551b9b9d592101444c47b5753b64e` |
| `apps/web/src/exchange/GenerationReturnPanel.tsx` | 37046 | `0417b16677e5c62c159c4e0879acae3ba3a913e454839b1f5997932c4a12c8b5` |
| `apps/web/src/exchange/harness.tsx`（测试 harness，仅测试用） | 3592 | `bc08d4537b32e9294c39c425a36607c78c29d2cddb71c2df7f145ebd24d65c1a` |
| `apps/web/src/exchange/harness.html`（测试 harness，仅测试用） | 347 | `12677b82873f1ccc7a2b94d39048fd982fa4016ee9fe4fca9b63d94b21efff47` |
| `tests/workflow/test_r6_generation_return.py` | 35348 | `2db7196685771e284f83a1ce63ab3016ca5986102b921f7f9e94df90ecacf610` |
| `tests/api/test_r6_generation_return_http.py` | 21530 | `f8572336ee247effbe1b382a440f306641f153c11ae8c8363b07eeb05161b8f6` |
| `tests/ui/integration/r6-generation-return.test.tsx` | 33316 | `8dd8736118bf8c60fa82a7ffae5d2c82919470f80501be4e7de80048f9132507` |
| `tests/ui/integration/r6_06e_browser.py` | 57256 | `5390172f7f2331937bea596c383ee00cfcdef06c5e0d3d8e8a92d3804d2c8a15` |
| `tests/ui/integration/fixtures/r6_06e_fixture.json`（真实 Python 输出投影） | 118431 | `a080295b2bc634979c5e30ee06ec2dfcfd0390a741df3b153ab48380a34eca7b` |

`docs/evidence/r6/06E-generation-return.md` 为本文件。`r6_06e_browser.py` 在浏览器实测后仅做过行尾空白清理（逻辑等价）；浏览器报告 JSON 的 SHA-256 对实际运行产物直接固定（见 §8）。

## 2. 架构与接口实现

### 2.1 Python 侧：`GenerationReturnBridge`（`src/xmodel_ext/workflow/data_factory.py` 尾部新增段）

未改动文件内既有 DF11/03D 函数签名与行为。新增公共接口：

- `normalize_generation_plan(plan, *, project_id=None)`：统一支持 `typed_methods.GenerationPlan`（`plan.identity`）、03D `GenerationTemplate`（`tpl.digest`）与 plain dict/draft；校验跨项目（`CROSS_PROJECT_PLAN`）、direction、count、schema。外部 `prompt_spec` 只由 **brief + 目标 schema + 方法标签 + 03B 协议附录** 生成，`private_seed_embedded=false`——**不把私有 parent seed 行写进外部 Gemini 提示词**（测试用含 `PRIVATE-SEED-SOURCE` 的 parent 编译 typed `GenerationPlan`，确认 `requests[].generation.prompt` 含私有句而导出的 `PROMPT.md` 不含）。
- `generation_exchange_dag_nodes(...)`：生成 `prepare_generation`（allowlisted `engineering.cpu_scripted`，无 GPU）→ `external_generate`（`kind="external"`、`channel="gemini_exchange"`、`auto_accept=false`、`preview_required=true`、`output_ports.dataset.type="DatasetRevision"`）DAG 节点。`handoff` 契约写入 `cursor.handoff_contract`（含 `target_schema`、`prompt_input`、`prompt_digest`、`generation_plan_digest`、`draft_ttl_seconds` 等）。
- `GenerationReturnBridge(service, *, clock, draft_ttl_seconds)`：
  - `start_external`：走真实 05C `template_save → plan_compiler_preview（READY）→ save → confirm → run_submit（HOLD）→ plan_compiler_dispatch`，再由真实 `service.supervise_dag_run`（RunSupervisor 子进程）停泊到 `WAITING_EXTERNAL`，把 `(project_id, run_id, task_id, dag_handoff_id, exchange_handoff_id, request_key, draft_ttl_seconds, history...)` 持久化到 `service.root/generation-exchange/bridge.sqlite3`。`request_key` 同键同内容幂等返回、异内容报 `IDEMPOTENCY_KEY_CONFLICT`（409）。
  - `start_internal` / `status_internal`：真实 03D 内部生成路径，见 §2.3。
  - `export_prompt` / `download_prompt`：显式 `confirmed=True` 后调 03B `export_handoff`，固定 `request_key="exp-06e-"+dag_handoff_id`、`name="06E:"+dag_handoff_id`（确定性、可跨重启幂等恢复同一 `ho...`）；下载 `PROMPT.md`/`schema.json`/`request-manifest.json` 时核对磁盘字节数与清单 SHA-256（不符报 `PROMPT_FILE_DRIFT` 409）。
  - `preview_return` / `revise_mapping`：委托 03B `preview_return` / `revise_mapping_draft`（保留 03B 实时 `field_diff`、`mapping_diff`、`manifest_diff`、`verification`、quarantine 与 `repair_prompt`）；03B 的 `clock` 统一用 bridge 时钟保证 TTL 同源。
  - `initiate_repair`：只允许 `task.status=="WAITING_EXTERNAL"` 的任务发起；生成/复用 `generate_repair_prompt`，返回可下载文件名与正文，同时重新读取真实 run/task 状态确认仍处 `WAITING_EXTERNAL`、`owner=None`，`auto_sent_to_gemini=false`、`uploaded_to_drive=false`。
  - `accept(...)`：**GenerationPlan + ReturnManifest → DatasetRevision**。`return_manifest` 支持 03B `MappingDraft`、显式草案引用 `{manifest_digest, mapping_revision, draft_id?, draft_digest?}` 或原始 Gemini `manifest.json` 对象（带 `return_dir` 时先走 `preview_return`）。严格顺序：
    1. `confirmed is True`；校验绑定与 run/task/project/dag_handoff_id/exchange_handoff_id；`ReturnManifest.handoffId` 不符报 `HANDOFF_ID_MISMATCH`（409），`projectId` 不符报 `CROSS_PROJECT_DENIED`（404）。
    2. `evaluate_draft_acceptance_gate`（纯函数，无 I/O）：依次检查 project/handoff → `latest_mapping_revision`（`STALE_MAPPING_REVISION` 409）→ `active_draft` 的 `draft_id`/`draft_digest`（`STALE_DRAFT` 409）→ TTL（`DRAFT_EXPIRED` 409，附修复提示，`now-created > ttl` 过期、恰等于边界未过期）→ `manifest_digest` → `state=="READY_FOR_CONFIRMATION"` 与 `verification.ok`（否则 quarantine code 或 `MAPPING_NOT_VERIFIED` 409）。
    3. 调 `service.handoff_accept`（03B `accept_return` 在写库前再次实时核对目录字节、manifest、ready 标记、role/方向与跨项目隔离，并把结果写入真实 03A `DatasetImportRegistry` 的 `DatasetRevision`），用稳定 `request_key`（默认 `06e-acc-` + `draft_digest` 摘要前 40 位）保证幂等。
    4. 立即通过 `service.dataset_revision_detail(project_id, dataset_id, revision)` 读回 `DatasetRevision` 详情并核对 `ref.digest`，证明 `GET /datasets/{id}?revision=...` 可直接回查。
    5. 构造固定字段 `payload`（`schema="xmodel.r6.generation-return-task-output.v1"`，含 `dataset_ref`、`dataset_id`、`dataset_revision`、`content_digest`、行数、`exchange_handoff_id`、`return_manifest_digest`、`draft_digest`、`generation_plan_digest` 等，不含易变 `idempotent_replay` 字段），依次调用 `service.dag_handoff_preview` 与 `service.dag_handoff_accept`，把 `DatasetRevision` 引用写入 06A 外部任务回执。外部节点为末端时 run 同步 `COMPLETE`；有下游 CPU 节点时 `QUEUED` 并由 `supervise_dag_run` 完成（可配置）。重复接收返回 `duplicate=true` 且不新增事件/版本，异内容 409。
  - `status` / `slot_and_gpu_status`：统一读模型，从 SQLite `runs`/`job_queue`/`device_leases` 计算真实 `run_owner`、`active_lease_count`、`active_gpu_lease_count`、`execution_slot_released`、`holds_gpu`，不调用 CUDA。
  - 模块级 `release_generation_gpu_for_external_wait` / `resume_generation_external_lease_job`：包装 07B `DeviceLeaseManager.wait_external`（先 `seal_cursor` 封存游标再释放租约进 `WAITING_EXTERNAL`）与带 `verify_cursor` 的 `resume`。
  - 所有领域异常统一封装为 `GenerationReturnError`（带 `.code`、`.status_code`、`.details`、`.repair_prompt` 与可直接给 FastAPI 用的 `.body`）。

### 2.2 浏览器侧：只走现有 stock HTTP 路由（不改 `api.ts` / `RunWorkbench.tsx` / `api/__init__.py`）

`createGenerationReturnHttpClient(fetchImpl?, basePrefix="/api/v1", exchangeClient?)` 在 `apps/web/src/exchange/generationClient.ts`，由 `exchange/index.ts` 导出。仅调用以下已存在的真实路由：

- 03B（经既有 `ExchangeClient`）：`POST /handoffs/prompts`、`/handoffs/export`、`/handoffs/preview`、`/handoffs/{id}/mapping-drafts`、`/handoffs/accept`；`GET /handoffs/{id}`。
- 06A（新增薄封装）：`GET /dag-handoffs/{dagHandoffId}`、`GET /runs/{runId}`、`POST /runs/{runId}/tasks/{taskId}/handoff/preview`、`POST /runs/{runId}/tasks/{taskId}/handoff/accept`。
- 03A（详情与文件下钻）：`GET /datasets/{datasetId}?revision=...`、`GET /datasets/{datasetId}/files/{fileId}?revision=...`（不传被禁的 `path` 查询参数）。

关键机制与层间语义（诚实说明）：

1. **绑定守卫（`verifyExchangeBindingForDagHandoff`）**：浏览器端不写 bridge sidecar DB，因此比 Python sidecar 更严格——要求 `dag_handoff.project_id` 与 `channel=="gemini_exchange"`、`exchange_detail.project_id==projectId`、`prompt_digest` 与 `cursor.handoff_contract.prompt_digest` 一致、`export.name == "06E:<dag_handoff_id>"`、`schema_type`/`direction` 匹配。每次 preview/revise/accept 都实时 `verifyBinding`，不信任 `sessionStorage` 中仅作恢复提示的 `exchangeHandoffId`。Python `bind_exchange_handoff` 则额外允许非 `06E:` 自定义 `name` 的同 prompt 外部交接（由 sidecar DB `UNIQUE(project_id, exchange_handoff_id)` 保证一个交接只能绑一个任务），两者对 06E 导出包（`name="06E:<dag_handoff_id>"`）完全一致。
2. **提示词 SHA-256 核验与下载**：`exportForDagHandoff` 先经 `configurePrompt` 重算 `prompt_spec` 并核对 `digest==contract.prompt_digest`，再幂等 `exportHandoff`；按服务端同一规则替换 `{{HANDOFF_ID}}`/`{{PACKAGE_ID}}` 生成文本并补末尾换行，用 WebCrypto SHA-256 与导出清单 `PROMPT.md.sha256` 比对，一致才置 `promptSha256Verified=true` 允许下载（单测与 Chromium 均验证下载文件与 Host outbox 的 `PROMPT.md` 逐字节一致）。
3. **纯门禁 `evaluateDraftAcceptanceGate`** 与 Python 同名纯函数判定顺序/错误码一致。**TTL 边界说明**：`DRAFT_EXPIRED` 由 06E Python bridge 与 06E 浏览器客户端门禁执行；stock 03B `/handoffs/accept` 本身强制的是 `latest_mapping_revision` + 实时目录/manifest/字节复核/quarantine（HTTP 409 且返回 `code="STALE_MAPPING_REVISION"`），不知道自定义 `draft_ttl_seconds`。两层均已分别实测。
4. **HTTP 错误码映射**：`HandoffConflict`/`HandoffDriftError` 经 API 专用 handler 返回 **409** 且 body 带 `code` 与 `repair_prompt`；非 conflict 的 `HandoffError`（如 `CROSS_PROJECT_DENIED`）落到 `create_app` 通用 `ValueError` handler 返回 **400**（body 为 `{"detail": "跨项目交接不可见…"}`），06A 跨项目 `dag-handoffs` 查询抛 `KeyError` 返回 **404**。`generationClient.ts` 将 HTTP 400 且服务端明示跨项目的读取拒绝归一映射为客户端 `code="CROSS_PROJECT_DENIED"`（保留原 `message` 与 `status`），并在 `verifyBinding` 中在发任何写请求前拦截。
5. **06A `mapping_revision` 字符串兼容**：`external_handoffs.mapping_revision` 是 SQLite TEXT 列，`dag_handoff_detail` 返回 `"3"` 形式字符串。`parseDagHandoffDetail` 兼容安全整数字符串与数字并归一为 `number`，拒绝非数字字符串（真实 Chromium 首轮曾抓到此处解析失败并已修复+回归）。`dag_preview` 绑定严格校验 `project_id/run_id/task_id/handoff_id`。
6. **内外生成共用执行页**：共享 `GenerationSharedExecutionHeader`（`data-testid="gen-shared-execution-header"`），`GenerationReturnPanel`（外部 06A+03B 路径）与 `InternalGenerationExecutionPanel`（03D 内部路径）共用同一执行摘要契约（`state`、`training_authorized=false`、`data_admission`、`plan_digest`、执行引擎标识与回链入口）。
7. **React StrictMode 安全**：`GenerationReturnPanel` 对 owned controller 在 effect 中检测 `disposed` 后重建新实例并动态从 `ctrlRef.current` 派发回调，兼容官方 `main.tsx` 的 `<React.StrictMode>`（已在 StrictMode harness 实测）。

### 2.3 内部生成路径（03D）验证事实

- `start_internal(provider=None, approved=True)`：走 `service.generation_studio_plan` + `service.generation_studio_execute(..., allow_remote=False)` 的真实服务端路径。本环境未绑定本地 teacher，实测返回 `state="HOLD"`、`hold_reason="LOCAL_TEACHER_NOT_CONFIGURED"`、`version_id=null`、`candidate=null`、`training_authorized=false`，未伪造任何候选（并记录数据经验与内部 ledger，跨 `run_key` 异内容报 `RUN_KEY_CONFLICT`）。
- `start_internal(provider=OfflineTeacherAdapter(...), approved=True)`：显式注入离线 fixture 适配器（identity `ModelRef("offline-fixture-teacher", ...)`）时，走真实 03D `GenerationStudio` 试产→分批→去重/复核→修复→typed 发布状态机，产出真实 Parquet + SQLite typed FIT 候选 `version_id` 与 `TypedDatasetRef`（浏览器种子内部批次 `version_id=8b25861fda3d78d01e06a4c9569bebacee7b4536ab703aa6a6fa32c313ccba23`）。内部摘要明确标注 `execution_engine="generation_studio_batch_state_machine"` 与 `execution_disclaimer`（“非 05A/06A DAG CPU 节点直接执行”）。该离线 fixture 仅证明 03D 批次/持久化/去重链路，**不代表真实大模型生成质量**。相同 `GenerationTemplate` 的 `tpl.digest` 与外部路径归一化 `plan_digest` 相等（单测断言相等）。
- 外部 `allow_remote=True` 一律在桥入口拒绝（`REMOTE_EXECUTION_FORBIDDEN`）；`approved=False` 拒绝执行（`CONFIRMATION_REQUIRED`）。

## 3. 主会话挂载说明（`RunWorkbench.tsx` 稍后由主会话统一挂载，本任务未改）

所有组件/客户端/类型已由 `apps/web/src/exchange/index.ts` 统一导出。建议挂载位置：`RunWorkbench.tsx` 内 06B `DagExecutionView` 的任务详情区域（`dag-task-handoffs` 附近或选中任务详情底部），仅对 `channel === "gemini_exchange"` 的外部交接渲染，避免普通非生成外部节点显示契约错误。

```tsx
// 文件顶部 import（RunWorkbench.tsx 与 exchange 无循环依赖：exchange 不 import RunWorkbench.tsx）
import {createGenerationReturnHttpClient, GenerationReturnPanel} from "./exchange/index.ts";

// 模块级单例（不要在组件 render 内每次 new）
const generationReturnClient = createGenerationReturnHttpClient();

// 在任务详情组件内：从 run / taskDetail 找到当前任务的 gemini_exchange 交接
// run 为 DagExecutionView 的 run（DagRunView）；selectedTaskId 为当前选中任务 id。
const genHandoff = (run?.handoffs ?? []).find(
  (h: any) => h.channel === "gemini_exchange"
    && (!state.selectedTaskId || h.task_id === state.selectedTaskId),
) as {handoff_id: string; task_id: string; channel: string} | undefined;

{genHandoff && run && (
  <GenerationReturnPanel
    key={`${project}:${run.id}:${genHandoff.task_id}:${genHandoff.handoff_id}`}
    projectId={project}
    client={generationReturnClient}
    context={{
      runId: run.id,
      taskId: genHandoff.task_id,
      dagHandoffId: genHandoff.handoff_id,
      // state.planId 为 06B 当前 planId；也可 run.plan_revision_id（dag_run_view 返回字段）
      planId: state.planId || null,
    }}
    // 可选：不传时面板使用原生 <a href="/?page=plans&project=...&planId=...&runId=...&taskId=...">，
    // 点击即进入官方生产 index.html → main.tsx → <App/> → DagExecutionPanel（已实测）。
    // onOpenExecution={(deepLink) => { /* 如需 SPA 内无刷新跳转可在此接 controller.applyDeepLink */ }}
  />
)}
```

补充说明：

- `context.dagHandoffId` 也可以从 `taskDetail.handoffs[0].handoff_id`（`GET /runs/{runId}/tasks/{taskId}` 返回 `handoffs` 数组）或 `task.handoff_id`（`run.tasks` 项上的 `handoff_id`）取得，三者是同一个 06A `external_handoffs.handoff_id`（32 位 hex），**不是** 03B 的 `exchange_handoff_id`（`ho...`，导出后组件自动填入/恢复）。`GenerationReturnPanel` 挂载时 `loadInitial` 会再次校验 `run_id`/`task_id`/`project_id` 一致。
- 内部生成摘要可选挂载：`<InternalGenerationExecutionPanel projectId={project} summary={internalSummary} />`（`summary` 接 03D run view 或 Python bridge `start_internal` 返回值均可）。
- 若主会话后续希望浏览器直接调用 Python `GenerationReturnBridge`（可选、非当前链路所需）：在 `api/__init__.py` 注册 `@app.exception_handler(GenerationReturnError)` 返回 `JSONResponse(exc.body, status_code=exc.status_code)` 即可把 bridge 方法映射为 HTTP 路由；当前交付的浏览器链路不需要任何新增后端路由。

## 4. 自动化测试与构建结果（全部真实执行）

| 层级 / 范围 | 命令（关键参数） | 结果 | 证据日志 |
|---|---|---|---|
| Python 06E 新增（最终规范化后精确哈希复跑） | `.venv` Python + `PYTHONPATH=…pytest_py313_shim` `pytest tests/workflow/test_r6_generation_return.py tests/api/test_r6_generation_return_http.py -q` | **PASS 11/11**（workflow 7 + HTTP 4，60.95s） | `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06e-python-06e-final.log` |
| Python 相关联合回归 | `pytest` 上述 2 文件 + `tests/data/test_r6_generation_studio.py`、`tests/data/test_r6_handoff.py`、`tests/api/test_r6_handoff_api.py`、`tests/api/test_r6_generation_studio_api.py`、`tests/workflow/test_r6_durable_engine.py`、`tests/workflow/test_data_factory_preflight.py` | **PASS 109/109**（222.31s，exit 0） | `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06e-python-regression.log` |
| 前端 06E 新增（最终哈希） | `apps/web` 下 `tsx --test ../../tests/ui/integration/r6-generation-return.test.tsx` | **PASS 11/11** | 终端实跑输出 |
| 前端全套（串行文件） | `tsx --test --test-concurrency=1 ../../tests/ui/shell/*.test.tsx ../../tests/ui/integration/*.test.tsx` | **PASS 232/232**（exit 0；含并行代理当时已加入的测试） | `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06e-frontend-serial.log` |
| 前端全套（默认并行文件） | 同一 glob 不加 `--test-concurrency=1` | 两次均仅 1 项 03B 既有墙钟竞态测试失败：默认并发 `230/231`、稍后 `231/232`（用例 `Node24 bridge executeRclone with fake runnerScript exercises real timeout/cancel/catalog`，断言 `executeRclone timeout race must not wait full runner delay`）。该文件只 import 未改动的 `types/client/controller/ExchangePanel`，单文件复跑 **PASS 16/16**（exit 0）。 | `06e-frontend-all.log`、`06e-frontend-all-final.log`、`06e-exchange-rerun.log` |
| TypeScript 全量类型检查 | `apps/web` 下 `tsc --noEmit -p tsconfig.json` | **PASS（exit 0）**；另跑 `src/exchange/*.ts(x)` 定向 tsc 亦 exit 0 | 终端实跑 |
| 生产构建（隔离输出目录） | `vite build --outDir D:/xDev/_tmp/xModel-Ext-i106-r6-k3/06e-dist-final --emptyOutDir` | **PASS（exit 0，17.46s）**；最终冻结哈希构建后文件哈希复核零漂移。产物仅 `index.html` 与 `assets/index-*.{js,css}`，harness 未进生产 bundle | `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06e-vite-build-final.log` |
| 空白与边界检查 | `git diff --check`（我方 tracked 修改）+ `py_compile` 全部 Python 源/测试 | **PASS** | — |
| 真实 Chromium 1280/390 | `.venv/Scripts/python.exe tests/ui/integration/r6_06e_browser.py --evidence …/06e-browser-evidence-final --state-dir …/06e-browser-state-final` | **PASS 100/100**（1280 48/48 + 390 48/48 + 跨宽度/公共 4/4，58.856s，exit 0） | 见 §8 |

pytest 运行环境说明：本工位 `.venv` 未安装 `pytest` 包（无网络下载），复用宿主机已存在的 `C:\Users\cc\AppData\Local\Temp\pytest_py313_shim` 作为 `PYTHONPATH`。仅有一条 Starlette 对第三方 `BlockingPortal` 的 `DeprecationWarning`，无测试警告失败。

## 5. 真实 Chromium 100/100 覆盖明细（无 jsdom、无 HTTP mock）

运行架构：真实 `create_app(ApplicationService)`（uvicorn TCP，监听 127.0.0.1）+ 真实 Vite dev server（`changeOrigin=false` 代理 `/api`，Host==Origin 通过 `origin_guard`）。`svc.environment_probe` 与 `svc.environments.probe` 被设为抛错函数，**实测 0 次调用**（`gpu_or_cuda_probed=false`）。

挂载方式（满足“未挂载时同级测试 harness + 真实官方 App mount”）：

1. `/src/exchange/harness.html` 内同时挂载：
   - **真实官方 `<App />`**（`apps/web/src/App.tsx` 未修改，加载真实 `/api/v1/workspace`，渲染官方布局与项目列表）；
   - **RunWorkbench 同级测试挂载位** `<section data-testid="r6-06e-sibling-harness">` 内的 `<GenerationReturnPanel>`（外层 `<React.StrictMode>`），以及真实 03D 内部摘要驱动的 `<InternalGenerationExecutionPanel>`。
2. **回链目标不使用 harness**：点击面板内 `回链执行任务详情（06B）` 原生 `<a>` 后，浏览器进入 Vite 提供的官方 `index.html` → `/src/main.tsx` → `<App />`（生产入口）→ `ToolWorkspace(page="runs")` → `RunWorkbenchPanel` → `DagExecutionPanel`，断言选中 `external_generate` 且状态 `SUCCEEDED`、输出 JSON 含刚生成的 `dataset_id`，且页面中不存在 harness 的 `gen06e-panel`。

两个宽度（1280×900、390×844）各自独立 run 均完成下列步骤（每宽度 48 项检查全过）：

- 初始 `WAITING_EXTERNAL`：UI 显示 `run.owner=null`（执行槽已释放）、`gpu_allocated=false`（未持有 GPU）；未导出前不渲染提示词下载按钮；未勾选确认前导出按钮禁用。
- 勾选确认导出 → 幂等导出并生成具体 `handoffId` 的提示词（不含 `{{HANDOFF_ID}}` 占位符）；远程标签显示 `文件夹交接 · 远程未同步`、`real_drive_verified=false`；Playwright `expect_download` 真实下载 `PROMPT.md`，落盘字节与 Host outbox 文件**逐字节相等**。
- 错交接 ID 负例 1：粘贴同项目、同 `GenerationPlan`（同 `prompt_digest`）但属于另一 run 的 twin `exchange_handoff_id` → 显示 `EXCHANGE_HANDOFF_TASK_MISMATCH`（证明拦截来自任务标签绑定而非 prompt 不同），原已核验绑定不变。
- 跨项目负例：粘贴另一项目的 `exchange_handoff_id` → 显示 `CROSS_PROJECT_DENIED`；服务端确认本交接 `dataset_ref` 仍为 `None`、run 仍 `WAITING_EXTERNAL`、`owner=None`。随后幂等导出恢复干净无错状态。
- 坏回传目录（缺 `target` 映射、清单外 `stray.jsonl`、README 含 `<script>alert('xss')</script>` 与 shell 指令）：`field_diff` 显示未映射必填 `target`、`manifest_diff` 非 VERIFIED，接收按钮禁用；点击“发起修复”生成含 `handoffId` 与目标字段的修复提示并真实下载 `.md`；`<script>` 仅作为转义文本未执行（0 pageerror）；外部任务仍 `WAITING_EXTERNAL` 不自动推进。
- 干净目录（列 `zh`/`zh_alt`/`my`）预览 `READY_FOR_CONFIRMATION` → 用户把 `source` 改选为 `zh_alt` → 出现 dirty 标记且即使勾选接收确认也禁止接收 → 提交改选生成新 `mapping_revision`、dirty 清除、映射差异显示 `变更 1`。
- 过期 mapping revision 负例（真实 HTTP）：用旧 `mapping_revision` 调 stock `/handoffs/accept` → 返回 **HTTP 409** 且 `code="STALE_MAPPING_REVISION"`。
- 确认接收 → 03B 生成真实 `DatasetRevision`（r1），06A 外部任务回执提交后 run `COMPLETE`、handoff `ACCEPTED`；UI 明示 `training_authorized=false`、`data_admission=UNKNOWN`、`real_drive_verified=false`；内嵌“读取版本详情/文件列表”并点击“预览文件内容”显示真实数据行。
- 重复回传（新 `request_key`、同内容）幂等返回 `idempotent_replay=true` 并复用同一 `dataset_id`、同 revision，`version_count` 仍为 1；06A 外部任务只有 1 个 `resource_kind="external"` 尝试且 `lease_generation=0`（外部回调不持 CPU/GPU 租约）。
- 刷新页面：`sessionStorage` 仅作提示，重新走 `verifyBinding` + 幂等导出恢复 `exchange_handoff_id` 与已核验提示词，并从服务端恢复 `dataset_ref` 与 `ACCEPTED` 状态。同项目 twin run 仍保持 `WAITING_EXTERNAL`（跨 run 不级联完成）。
- 回链与浏览器导航：点击回链进入官方生产入口 `DagExecutionPanel` 定位 `SUCCEEDED` 与 `dataset_id`；再验证 hash 深链 `#/projects/{pid}/plans/{planId}/runs/{runId}/tasks/{taskId}` 同样定位成功；返回 harness 后状态仍在。页面 `scrollWidth`：1280 时 `doc=1280 / harness=1260`；390 时 `doc=390 / harness=370`（零横向溢出）。
- **真实 Host 重启接续（每宽度独立 run）**：停止 uvicorn 线程、关闭旧 `ApplicationService`，在同一 state root 与同一端口新建 `ApplicationService` + `create_app` + uvicorn；浏览器先确认重启后 run 仍 `WAITING_EXTERNAL` 且 `owner=None`，并**清空 `sessionStorage`**（不依赖浏览器本地缓存），打开 harness 后通过幂等导出恢复出**完全相同**的 `exchange_handoff_id`（`ho...`），再预览回传目录、确认接收并生成新的 `DatasetRevision` r1、run 达到 `COMPLETE`。

跨宽度额外 4 项检查（全过）：

- 两个内部路径种子断言：默认未绑定本地 teacher 真实 `HOLD / LOCAL_TEACHER_NOT_CONFIGURED`（0 候选）；离线适配器产出真实 typed FIT 候选 `version_id`。
- 目录漂移 HTTP 隔离负例：预览后篡改 `data.jsonl` 字节，再调 stock `/handoffs/accept` → **HTTP 409**，交接被 quarantine，`dataset_ref` 仍为 `None`，run 仍 `WAITING_EXTERNAL`。
- 浏览器错误汇总断言计入各宽度检查内：0 `pageerror`；HTTP `response` 监听确认全部非 2xx 响应仅为负例故意触发的 1 次跨项目 `/handoffs/{other_ehid}` 400；`Failed to load resource` console 计数不超过该预期 400 数；无其他 console error；无非预期 `requestfailed`。

## 6. 负例覆盖矩阵（Python / HTTP / TS / Chromium 交叉证明）

| 负例 | 预期语义与精确错误码 / 状态 | 验证层与测试 |
|---|---|---|
| 外部等待释放执行槽 / 不持 GPU（06A） | run `WAITING_EXTERNAL`、`runs.owner=NULL`、`runs.expires=NULL`、`device_leases` ACTIVE=0、`gpu_allocated=false`；外部接收回执 `resource_kind="external"`、`lease_generation=0`；其他 run 可独立推进/完成 | `test_01`、`test_05`（Python）、`test_01`（HTTP 测试中的 attempt 断言）、Chromium 每宽度 slot/GPU UI 与 HTTP 核对 |
| 外部等待释放已持有的 07B GPU 租约（游标先封存、后释放） | `release_generation_gpu_for_external_wait` 调 07B `wait_external`：释放时游标已封存，`job_queue.state=WAITING_EXTERNAL`，`device_status(device_uuid).idle=true`；另一项目立即获得同一 device UUID 且 `lease_generation` 递增；旧代 `can_commit=false`；旧代幂等 release no-op 不影响新租约；跨项目带 `project_id` 释放被拒（`StateConflict`）；错误 `expected_cursor` 恢复失败且保持 `WAITING_EXTERNAL`，正确游标恢复 `QUEUED` | `test_06_external_wait_releases_gpu_lease_cursor_fencing_and_cross_project`。**边界**：此处为 07B 真实 SQLite 租约状态机 + 离线 stub `DeviceObservation` inspector，**未触碰 CUDA / nvidia-smi，非真实显卡测量** |
| 错 exchange handoff ID（同项目他任务） | Python sidecar：`HANDOFF_ID_MISMATCH`（409）；浏览器 HTTP 守卫：`EXCHANGE_HANDOFF_TASK_MISMATCH`（若 prompt 也不同则先命中 `EXCHANGE_HANDOFF_PROMPT_MISMATCH`），均在写 preview/accept 前拒绝，绑定不变、零数据集生成 | `test_03`（Python）、TS 负例测试、Chromium twin run 实测 `EXCHANGE_HANDOFF_TASK_MISMATCH` |
| 错 `dag_handoff_id`（06A 外部交接 ID） | `DAG_HANDOFF_ID_MISMATCH`（Python）/ `DAG_HANDOFF_SCOPE_MISMATCH`（TS 客户端校验 run/task 归属）；`previewDagHandoff` 回执 handoff 不符亦拒绝 | `test_03`、TS `generation HTTP client negatives` |
| `ReturnManifest` 内错 `handoffId` / 错 `projectId` | `HANDOFF_ID_MISMATCH`（409）/ `CROSS_PROJECT_DENIED`（404）；目录内 `manifest.json` 填他人 `handoffId` 时 03B 预览隔离，`accept` 拒绝并附修复提示 | `test_03` |
| 跨项目访问 / 绑定 / 计划 | Python：`CROSS_PROJECT_PLAN` / `CROSS_PROJECT_DENIED`（404）；HTTP：他项目 `dag-handoffs` GET 404，他项目 `/handoffs/{id}` GET 与 `/handoffs/preview` POST 返回 400（通用 `ValueError` handler 丢弃 code、保留“跨项目”detail 文本）；Chromium UI 显示 `CROSS_PROJECT_DENIED` | `test_03`（Python）、`test_03`（HTTP 精确状态码断言）、TS parser/guard、Chromium 每宽度实测 |
| 过期/陈旧草案（revision 过期） | `STALE_MAPPING_REVISION`（409）。03B stock `/handoffs/accept` 也独立返回 409 + `code` | `test_01`（Python）、HTTP `test_02`（HTTP 409）、TS 纯门禁与客户端测试（拒绝前 0 POST accept）、Chromium 每宽度 HTTP 409 实测 |
| 过期草案（同 revision 但非当前 draft_id/draft_digest） | `STALE_DRAFT`（409），不接收 | `test_04`（Python）、TS 纯门禁向量测试 |
| 过期草案（超 TTL） | `DRAFT_EXPIRED`（409，附含 `DRAFT_EXPIRED` 的修复提示）；`now-created == ttl` 边界通过，`> ttl` 拒绝；**注意**该 TTL 在 06E 桥/客户端层执行，不在 stock 03B accept 内 | `test_04`（Python 推进时钟 3700s > 3600s TTL）、HTTP `test_04` 纯函数精确边界向量、TS 纯门禁与客户端向量测试 |
| 预览后目录字节漂移 / quarantine | 03B 返回 409（`DIRECTORY_DRIFT_QUARANTINED`），写入隔离事件与修复提示，`dataset_ref` 为 `None`，源文件不被平台修改，run 仍 `WAITING_EXTERNAL` | `test_04`（Python）+ Chromium 末尾真实 HTTP 漂移测试（两次全过） |
| 重复回传 / 幂等 / 键冲突 | 同内容重复回传 `idempotent_replay=true` 或 06A `duplicate=true`，复用同 `DatasetRevision` 与回执，不新增版本/事件；异内容冲突 409（`IDEMPOTENCY_KEY_CONFLICT` / `HANDOFF_RETURN_CONFLICT` / 06A preview mismatch 409） | `test_01`/`test_05`/`test_07`（Python）、HTTP `test_01`/`test_02`、TS 客户端顺序测试、Chromium 幂等重复回传实测 |
| 重启接续 | 新 `ApplicationService` / 新 uvicorn TCP 服务后 `status` 与草稿、run 外部停泊状态完整恢复；接受后完成；二次重启后读状态与迟到重复接收仍幂等 | `test_05`（Python 两次重启）、HTTP `test_04`（`TestClient` 跨新 app 实例重启）、Chromium **真实停启 uvicorn + 清 sessionStorage** 恢复同一 `ehid` 并接收 COMPLETE |
| 跨 run 取消隔离 | `WAITING_EXTERNAL` 运行取消后 run `CANCELLED`、handoff `CANCELLED`，后续接收拒绝且不会复活 run | `test_07`（Python） |

## 7. NOT_RUN 与“未证明什么”（What was NOT proven）

| 项目 | 状态 | 说明 |
|---|---|---|
| 真实 Gemini API 生成 / 任何付费 API 调用 | **NOT_RUN** | 未使用任何 Gemini/DeepSeek 凭据，未产生付费请求；浏览器与 Python 全部外部回传数据为本机合成的本地目录 fixture。内部路径的候选来自明确标注的 `OfflineTeacherAdapter` 离线合成器或真实 `HOLD`，不是真实 LLM。 |
| 06E 真实 Drive 上传 / Drive 回传拉取 / 远程读回校验 | **NOT_RUN** | 本次 06E 全部交接均为本地文件夹交接，断言 `remote_sync_state == "NOT_SYNCED_NO_RCLONE"`、`remote_synced=false`、`real_drive_verified=false`。03B evidence 中既有的 `gdrive:` 真实 rclone `PROMPT.md` 推送读回是 **03B 的提示包传输证据**，本任务不将其冒充为 06E 的 Drive 回传或 Gemini 生成证据。未上传任何私有数据。 |
| 真实 GPU / CUDA / V100 推理或训练 | **NOT_RUN** | 外部路径只运行 CPU 工程准备节点与外部回调；测试禁止 environment/GPU probe（注入即抛错且实测 0 调用）。GPU 租约释放验证仅证明 07B 租约管理器状态机语义（stub inspector），未测真实显存释放。 |
| 数据训练准入 / 模型质量 | **NOT_RUN** | 外部 03B DatasetRevision 与内部 typed 候选均为 `data_admission="UNKNOWN"`、`training_authorized=false`；本任务不做语义质量评分或训练准入升级。 |
| 在 `RunWorkbench.tsx` 正式挂载点直接渲染 | **未执行（按任务要求不改动该文件）** | 按要求由主会话稍后挂载；已用真实官方 `<App />` 挂载 + RunWorkbench 同级 `<StrictMode>` harness 验证组件，并用官方生产 `main.tsx` 入口实测回链进入 `DagExecutionPanel`（query 与 hash 深链均成功）。主会话挂载后仍应在其正式布局上下文做一次快速目视确认。 |
| Independent Review（L3 06E `review: required`） | 基线 `740e640` **PASS**（P0=0、P1=0、P2=9）；本轮 hardening delta 待提交前确认 | 见文首 §0：基线审查已过，hardening 仅改 3 个源/测试文件与本 md 并按后续 SHA-256 绑定 |
| commit / push / 远端 checkpoint | **NOT_RUN** | 遵循用户“不要提交”指示。 |

## 8. 证据工件与 SHA-256

临时工件统一存放于协调者指定根 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\`（未新建其他 `_tmp` 任务根；单元测试临时目录用系统 `tempfile` 自动清理）。

- Chromium 报告 JSON：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06e-browser-evidence-final\r6-06e-browser-report.json`
  - SHA-256：`fa640cee2d20593f355ca694b074d58066da1ee3d460fd3462cf0e1bdedc0dbf`
  - `state="PASS"`，`summary={checks_total:100, checks_passed:100, checks_failed:0}`，`jsdom_used=false`，`real_drive_verified=false`，`gemini_api_called=false`，`drive_sync_attempted=false`。
- 截图（均在该 evidence 目录内，PNG）：

| 文件 | 宽度 | SHA-256 |
|---|---:|---|
| `06E-draft-diff-1280.png` | 1280 | `3fcc02b92001aacc49861b596cc613632530da45236b936d7eca7cef934cb56a` |
| `06E-accepted-1280.png` | 1280 | `78dfbc0a9d3535a9f0a92d9717e6d6808d9d503bc9991ec14994cd30578328d7` |
| `06E-backlink-official-06b-1280.png` | 1280 | `1ab3e6b8233db943aa44f32d07dc41fe55e69f450eb3afb026774824b466b915` |
| `06E-after-restart-accepted-1280.png` | 1280 | `a5a64ec7fdefbc4be14d825092cbf2a783cbd7f5d15fa84af643641e360e3766` |
| `06E-draft-diff-390.png` | 390 | `cbf8a035b06c09b78b5c7c69ff0a107e902bdf022019303540e533e6dbf1e316` |
| `06E-accepted-390.png` | 390 | `388d19964f2bd4ebaad3460a87b23975cfbf212b8ea06ddcada3a947187f699b` |
| `06E-backlink-official-06b-390.png` | 390 | `b59e17f670e59e950f658e8fab247c44f6f9502d00a8d4d302749b7930556b3c` |
| `06E-after-restart-accepted-390.png` | 390 | `b2a8c12e44252251a7f4108650deaad3152a349e0719472b1e6f819d0c4a8e39` |

- 浏览器真实下载并落盘核验的文件（均在上述 evidence 目录）：

| 文件 | 类型 | SHA-256 | 核验 |
|---|---|---|---|
| `PROMPT-1280-ho681920f5cf2dffbb.md` | 浏览器下载 PROMPT.md | `2d423fc10121edf388b6300a3bdbffa15adfa29333028778fb94408865db2a22` | 与 Host outbox `PROMPT.md` 逐字节相等 |
| `repair-1280-ho681920f5cf2dffbb.md` | 浏览器下载修复提示 | `ca54bd97251b8717415405cba73a53ab026ae8eabe4824a00b90ed4024428cb2` | 非空且含绑定 `handoffId` |
| `PROMPT-390-ho8296481d73e76c41.md` | 浏览器下载 PROMPT.md | `fc5b8bc1463fa525387c976cd4ab0d058a5b0ccec31b4a56caadf136f6f9eb5a` | 与 Host outbox `PROMPT.md` 逐字节相等 |
| `repair-390-ho8296481d73e76c41.md` | 浏览器下载修复提示 | `57bc6daa7f0eec9928468bd5a415c59b52664e72e41d097bc610eab738ea285c` | 非空且含绑定 `handoffId` |

## 9. 复跑命令

```bash
# 在 D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3 下
# 1) Python 06E 测试（11 项）
PYTHONPATH="C:/Users/cc/AppData/Local/Temp/pytest_py313_shim" \
  .venv/Scripts/python.exe -m pytest \
  tests/workflow/test_r6_generation_return.py \
  tests/api/test_r6_generation_return_http.py -q

# 2) 前端 06E 测试与类型检查
(cd apps/web && ./node_modules/.bin/tsx --test ../../tests/ui/integration/r6-generation-return.test.tsx)
(cd apps/web && ./node_modules/.bin/tsc --noEmit -p tsconfig.json)

# 3) 真实 Chromium（需全新空的 evidence 与 state 目录；无需 pytest、无需 Drive/Gemini 凭据）
.venv/Scripts/python.exe tests/ui/integration/r6_06e_browser.py \
  --evidence "D:/xDev/_tmp/xModel-Ext-i106-r6-k3/06e-browser-evidence-rerun" \
  --state-dir "D:/xDev/_tmp/xModel-Ext-i106-r6-k3/06e-browser-state-rerun"
```

## 旅程对齐统一集成后的行为（`0d262e8`）

`r6_06e_browser.py` 上次通过绑定 `740e640` / `77b8f4b`；在当前树重跑时三处陈旧期望被纠正，无产品缺陷：

- **harness 项目恢复**：官方 `<App />` 挂载在 harness 内会对落地 URL 做一次性规范化（`history.replaceState`），把 `?project=` 折进 hash 路径，刷新后 harness 读不到项目而显示「缺少 project / runId / dagHandoffId 参数」。harness 现与 App 用同一解析器 hash 优先取项目，其余上下文参数仍在 query 中保留。
- **「离开 harness」断言**：统一集成后官方 App 自身为 Gemini 交接任务挂载同一 `GenerationReturnPanel`，页面内出现 `gen06e-panel` 是预期；断言改为证明官方根 URL、harness 专属挂载位不存在、官方 06B 面板存在。
- **重启窗口内的只读查询**：统一首页会对每个最近计划发 `GET /plans/{id}/runs?limit=1`；在旅程刻意做的后端原地重启窗口内，Vite 开发代理对重启窗口内的这些只读请求返回自身的 500（生产构建无此代理；条数随重启窗口内首页加载次数变化，候选复跑为每宽 6 条）。它们按 `stage` 标记单独计数并写入报告 `restart_window_proxy_errors`，其余任何非 2xx 仍视为意外。旅程另在失败时记录阶段名、harness 面板文本与离开断言的诊断字段。

重跑（1280 / 390）100 项全部 PASS，`state=PASS`；真实 Drive / Gemini / GPU 仍为 NOT_RUN，边界不变。
