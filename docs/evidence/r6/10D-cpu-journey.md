# R6 10D · 先行 CPU 全流程浏览器旅程与集成证据

对应 L3 任务 **10D 先行 CPU 全流程**（`WEB`，`review recommended`；前置 06B、09A、10A）。在共享工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3` 实施，**未执行 git commit**，未修改任何共享生产代码；只新增允许范围内的 4 个文件（3 个测试文件 + 本证据文档）。

## 1. 范围与 fixture 边界（明确不计实训）

- 所有执行均为 **CPU 工程 fixture**：06A handler 仅来自服务端白名单 `engineering.cpu_scripted` / `engineering.pass`，运行目录 `submission.json` 均为 `namespace="engineering_fixture"`、`native_training=false`、`training_authorized=false`；运行读模型均满足 `training_status="NOT_TRAINING_CPU_ENGINEERING"`、`quality_status="UNEVALUATED"`、`adoption_status="NOT_DETERMINED"`、`training_authorized=false`、`native_training=false`、`gpu_allocated=false`、`cuda_allocated=false`（在 API 测试与浏览器旅程中逐项断言）。
- **原生 R41 图同样只做 CPU 工程执行**：`builtin_r41_template` 的 12 节点及原 `capability`（如 `training.j_continue`）保留在实例化图与 `dag_runs.graph` 中用于核对拓扑/条件/屏障，但 06A dispatch 显式传 `handler_bindings` 把原 capability 映射到白名单 `engineering.pass`（不调用任何训练后端、不分配 GPU、不产生 adapter、不宣称任何模型质量或 R41 实训）。
- 全程 0 GPU/CUDA 环境探针（把 `svc.environment_probe`、`svc.plan_preflight`、`svc.environments.probe` 设为记录并抛错的守卫，最终 `probe_calls` 均为空）、无 torch/CUDA 训练、无付费 API、无外部模型下载、无 Drive/Gemini 外呼。
- 环境快照仅用于 05C 预检元数据核对：向真实 `environment_registry` 写入测试快照记录（`sampled_at=time.time()`、`ttl=3600`），预检/派发不探测或驻留 CUDA，不据此声称硬件实训能力。

## 2. 真实栈、官方 Web mount 与精确主体身份

- **真实后端与存储**：`ApplicationService` + `create_app(svc)`，真实 SQLite（`workspace.sqlite3`、05C `PlanAuthorityStore`、`plan-run-intents.sqlite3`、`dataset-registry.sqlite3`、`evaluation-protocols.sqlite3` 等）。API 套件覆盖 `TestClient` 与真实 `uvicorn` 监听 `127.0.0.1` TCP；浏览器旅程全程由 uvicorn 在 loopback TCP 上提供 HTTP 服务。
- **隔离执行器**：06A `RunSupervisor` 以 `subprocess.Popen([sys.executable, "-m", "xmodel_ext.workflow.service", "--run-worker", spec])`（`shell=False`）启动独立 Python 子进程 worker，配合 07B CPU 设备租约、06A 事务领取与磁盘回执摘要核验；测试断言 handler 子进程 PID ≠ 测试父进程 PID，并断言结束后子进程退出且 supervisor 回收清理 `worker-process.json`（无孤儿 worker）。
- **官方 Web mount（同源生产构建）**：仅用现有 `apps/web/node_modules`（**未安装任何新依赖**）运行 `tsc --noEmit` 和 `vite build --outDir <隔离目录>`，在 `create_app(svc)` 同一 FastAPI 实例上 `app.mount("/assets", StaticFiles(...))` + SPA `FileResponse(index.html)` fallback（与已提交的 `r6_06b_browser.py`、`r45_t05b_browser_service.py` 相同挂载方式）。不拦截/mock 任何 HTTP 响应。
- **真实 Chromium**：Playwright 1.66.1 驱动 `C:\Users\cc\AppData\Local\ms-playwright\chromium-1234\chrome-win64\chrome.exe`，版本 **`151.0.7922.34`**。1280×900 与 390×844 是两个独立 `browser.new_context`；390 上下文从创建起即为 390×844 视口并独立录像，非桌面页面事后缩放冒充。
- **精确代码身份与稳定性**：
  - 浏览器运行开始与结束分别计算被测源码 sha256，10 个关键文件首尾完全一致（`tracked_code_stable_during_run=True`、`changed_during_run=[]`）。运行当时仓库 HEAD 为 `ff43590cf50aeb6be975dad1907c25489a67396b`（共享树有其他代理未提交改动，故以文件哈希绑定主体）。
  - API 严格套件运行前后 5 个后端文件（`service.py`、`api/__init__.py`、`plan_compiler.py`、`experience.py`、`state.py`）sha256 完全一致（`api-hash-stability.json` `stable=True`），且与后续 67 项 Python 回归结束时哈希一致（`regression-summary.json` `backend_hashes_match_frozen_api_run=True`）——API、浏览器与 67 项回归均跑在**同一冻结后端快照**上。
  - 浏览器所加载隔离生产包：`dist/index.html` sha256 = `2331f2b5321a9cd58bce110ca090ae5fb7b9275173bbf00cd746203cc2715b34`，JS 产物 `index-CWk7TLDJ.js`，由脚本现场执行 `vite build` 生成（`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-dist-browser-final`）。
  - 关键源码 sha256（最后一列为本次文档生成时对该文件的复核）：

| 文件 | 浏览器运行绑定 sha256 | 文档生成时复核 |
|---|---|---|
| `src/xmodel_ext/workflow/service.py` | `326be908af992068afef40f66818e8c0c6368e10a4c867d5bef1ea965685a048` | 运行后至今未变 |
| `src/xmodel_ext/api/__init__.py` | `7f21408c29d5db99da5b017e90067531f1c4daf0375feccd1fbb35774b306b58` | 运行后至今未变 |
| `src/xmodel_ext/workflow/plan_compiler.py` | `4efeedef4b5b3a7146dff2412c48a4ae7a6e3a99cfe9463e2dc00afadd3a3775` | 运行后至今未变 |
| `src/xmodel_ext/workflow/engine.py` | `606003a4320579d4281539469c0e4bf212108de4daaef0331a5c96ad926527e9` | 运行后至今未变 |
| `src/xmodel_ext/workflow/state.py` | `9434e5c41aa6ec2fba2e4c8757558863c43d2282062a544c5f8416ac55f18f1a` | 浏览器运行后又被其他代理改动（以运行前后一致值为准） |
| `src/xmodel_ext/contracts/experience.py` | `9aa55788168f1c129e16b201142e6aeefb2f9484196399073cc02cf3634d78a4` | 浏览器运行后又被其他代理改动（以运行前后一致值为准） |
| `apps/web/src/RunWorkbench.tsx` | `6f6ca5437cd69f8a4cd8bc20ebba8b928da44b9c87f86a8d5197e154ca71f0f3` | 浏览器运行后又被其他代理改动（以运行前后一致值为准） |
| `apps/web/src/RunPreflight.tsx` | `e48bbda7339d73891ff95743bbb534360e73e2237eef7ea587fe0314c2abae27` | 浏览器运行后又被其他代理改动（以运行前后一致值为准） |
| `apps/web/src/api.ts` | `cd1ef8548f0c3e785676e316c109ccbf48b558a2237349eb612c91452092d266` | 浏览器运行后又被其他代理改动（以运行前后一致值为准） |

## 3. 交付文件（仅限允许写集）

| 相对路径 | 行数 | 用例/check 数 | 文件 sha256 | 内容 |
|---|---:|---:|---|---|
| `tests/api/test_r6_10d_cpu_journey_api.py` | 1374 | 13 | `95167699522968c58638580b6e1fb59af3679b864d3290463102816b43355598` | API 严格测试（unittest，13 项全 PASS，0 expectedFailure/skip） |
| `tests/ui/integration/r6-cpu-journey-10d.test.tsx` | 453 | 2 | `08e57a335aeec15a412002f5ea30064bfbc190a3ffb12c33ca400a2511d9772b` | 前端 tsx 测试（SSR + 真实 uvicorn HTTP 客户端/控制器集成，2 项 PASS） |
| `tests/ui/integration/r6_10d_browser.py` | 1492 | 82 | `13199fa65e86632115d76ab58d50bfd6fe2677d3c79c19fbfad43dd0c1849b56` | Chromium 1280/390 全流程与录像证据脚本（82 项 check 全 PASS） |
| `docs/evidence/r6/10D-cpu-journey.md` | — | — | 本文档自身 | 本证据说明（自哈希不适用） |

以上均为**新增未跟踪文件**（`git status --short` 中对应路径均为 `??`）；未 `git add`、未 `git commit`、未 `git push`。全量发现脚本 `tests/run_full_suite.py` 的按路径加载逻辑已单独验证可发现 `test_r6_10d_cpu_journey_api.py` 的 **13** 个测试（模块导入期无服务启动副作用）。

## 4. 命令、计数与退出码（最终冻结快照正式运行）

所有 Python 测试/脚本均用仓库 `.venv`（Python 3.13.12，Playwright 1.66.1），cwd 为仓库根（`tsc`/`tsx` 命令 cwd 为 `apps/web`）。Windows Git Bash 下设置 `HF_DATASETS_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1` 仅为隐藏第三方进度条，不影响测试断言。

| # | 命令（简写路径） | 退出码 | 结果与计数 | 耗时 |
|---|---:|---|---:|---|
| 1 | `.venv/Scripts/python.exe tests/api/test_r6_10d_cpu_journey_api.py -v` | 0 | **Ran 13 tests — OK**：13/13 PASS、0 FAIL、0 ERROR、0 skipped、**0 expectedFailure** | 124.395s |
| 2 | `cd apps/web && ./node_modules/.bin/tsc --noEmit` | 0 | **0 类型错误**（输出日志为空，0 字节） | — |
| 3 | `cd apps/web && ./node_modules/.bin/tsx --test ../../tests/ui/integration/r6-cpu-journey-10d.test.tsx ../../tests/ui/integration/r6-plan-workbench-05c.test.tsx ../../tests/ui/integration/r6-preflight.test.tsx` | 0 | **tests 20 / pass 20 / fail 0**：10D 新增 2 项 + 相邻 05C 工作台与 RunPreflight 既有回归共 18 项（合计 20 项） | 24.805s（duration_ms 24809.0236） |
| 4 | `cd apps/web && ./node_modules/.bin/tsx --test --test-name-pattern="SSR" ...`（10D SSR + `r6-preflight.test.tsx` + `tests/ui/shell/*.test.tsx`） | 0 | 纯前端补充回归 **5/5 PASS**（10D SSR、`RunPreflight` SSR、shell `api`/`factory`/`r6-shell`） | 10.904s |
| 5 | `.venv/Scripts/python.exe tests/ui/integration/r6_10d_browser.py --evidence D:/xDev/_tmp/xModel-Ext-i106-r6-k3/10d-browser-evidence-final --dist D:/xDev/_tmp/xModel-Ext-i106-r6-k3/10d-dist-browser-final`（脚本内部先执行 `vite build` 再跑 Chromium） | 0 | **state=PASS，82/82 checks PASS**（1280 与 390 同一报告）；0 探针调用 | 含现场 `vite build`（16~20s） |
| 6 | 相关 Python 回归 7 文件（串行 `unittest` loader）：`tests/api/test_r6_plan_compiler_api.py`、`tests/workflow/test_r6_r41_boundary_replay.py`、`tests/workflow/test_r6_experience_ledger.py`、`tests/api/test_r6_multilingual_api.py`、`tests/api/test_r6_evaluation_api.py`、`tests/api/test_r6_template_api.py`、`tests/api/test_r6_durable_engine_review_api.py` | 测试全部 OK（见注） | **67/67 PASS**（13 + 14 + 35 + 1 + 1 + 1 + 2），0 failures / 0 errors；各套件单独 `Ran N tests ... OK` | 合计约 66.5s |

注：第 6 项的外层包装脚本 `10d-work/run_regressions.py` 在 7 个测试套件全部跑完后写汇总 JSON 时，脚本内相对路径笔误把输出路径拼到了 `D:\xDev\xModel-Ext\_tmp\...`（不存在的父目录），导致包装进程最后一步 `FileNotFoundError`；`regression-run.log` 中 7 个套件各自的 `Ran N tests ... OK` 与统计行在报错前均已打印且全部通过，随后已用相同计数与实测后端哈希写入 `regression-summary.json`（未改动任何测试文件或断言）。未由 10D 单独重跑全仓 1200+ 全量 Python 或全量前端 `npm test`（见「未证明项」）。

### API 13 项覆盖点

1. `test_01`：空库 HTTP 断言 `projects=[]` → 纯 preview 不写 `plan_records` → 未 pin confirm 404 → pin → confirm → 未确认提交 409 → 202 HOLD（`autostart=false` 且不物化 06A run）→ 显式 dispatch → 隔离子进程 COMPLETE、回执产物在磁盘存在、子进程退出且 `worker-process.json` 被回收 → 09A Fact/终态 Experience 对账。
2. `test_02`：双击/同键 dispatch 幂等 `replayed=True` 且事件数不增；直接 plan dispatch 同键同内容幂等、异内容 409；`execution_mode="gpu_training"` 409、未确认 409。
3. `test_03`：**断电级恢复**：`kill_before_commit="b"` + `half_write_task="b"` 硬杀子进程 → run `INTERRUPTED`、`a` SUCCEEDED、`b` attempt 1 `INTERRUPTED`、磁盘留有未提交孤儿产物 → **关闭整个 `ApplicationService` 并在同一 SQLite 路径新建第二个 `ApplicationService`** → HTTP `/actions` `resume` 后台子进程续跑至 `COMPLETE`；`a` 尝试次数仍为 1（已提交前缀不重跑）、`b` 尝试为 `[(1,INTERRUPTED),(2,SUCCEEDED)]` 且新 `job_id`/更高 `worker_generation`、孤儿产物路径绝不进入已提交回执；09A 记录 `b` 的 INTERRUPTED 与 SUCCEEDED 两条 attempt Fact 且 `reconcile` ok。
4. `test_04`：运行中 `wait_marker` 任务通过 HTTP `/actions` 取消 → run `CANCELLED`、`prep` 已完成为 SUCCEEDED、`slow` CANCELLED、可用动作仅 `retry`；从 handler 自写标记文件读取的真实子进程 PID 在取消后死亡且 `worker-process.json` 被 supervisor 清理；09A 记录 `CANCELLED` Experience 与 CANCELLED Fact；已 COMPLETE 的运行再次取消绝不覆盖终态。
5. `test_05`：暂停 → `PAUSED`（可用 `resume`/`cancel`）→ 写放行文件 → 恢复 → `COMPLETE`；失败精确定位：`flaky` `FAILED`（`error_type=DagTaskFailed`、`wait_marker_timeout` 出现在 attempt 详情与 `/logs`）、`down` `BLOCKED`、独立分支 `keep` `SUCCEEDED`；先产生 1 条 `FAILED` 终态 Experience，修复标记后按 `task_id="flaky"` 重试 → `COMPLETE`，`flaky` 两个 attempt Fact（1 FAILED、2 SUCCEEDED），`keep` 仅 1 个 attempt Fact，同一 run 有 `FAILED` 与 `SUCCEEDED` 两个不同 `experience_id` 的不可变终态 Experience。
6. `test_06`：R41 CPU 拓扑与 `compile_template(builtin_r41_template)` 的 `join`/`required_parents`/`conditional_parents`/`condition` 逐节点一致；同一 `plan_digest` 不同 dispatch `facts` 下演练 `799`（FAILED，C0/C25/C50 SKIPPED，`C_select` BLOCKED 原因含 `C25`，`D1/D2/E1/E2` BLOCKED，`A1/A2/B1/C_smoke` SUCCEEDED）、`800` 与 `1599`（COMPLETE，policy_skipped 恰为 `["C50","D1","D2"]`，C0/C25/E1 SUCCEEDED）、`1600` 全开启（12 节点全 SUCCEEDED、0 skip）、`1600+c25_safe=False`（C25 显著退化 → C50 条件跳过，C_select/E1 仍 COMPLETE）；并验证 `/templates/r41-preview` 入口 `scope=PLANNING_FIXTURE_ONLY`、`training_admitted=false`、`autostart=false`。
7. `test_07`：R41 的 C50 节点在真实引擎中分别作为外部任务进入 `WAITING_EXTERNAL`（run 停泊 `WAITING_EXTERNAL`、`park_reason=EXTERNAL_HANDOFF`、C50 `policy_skip=false` 且无回执、`C_select` 保持 PENDING，取消后 CANCELLED）和长 `wait_marker` 保持 `RUNNING`（run `RUNNING`、C50 非 SKIPPED、`C_select` PENDING，取消后 CANCELLED），证明运行中/外部等待绝不冒充 policy skip。
8. `test_08`：跨项目隔离：A/B 使用相同公开 `request_key` 产生不同 `run_id` 且各自 COMPLETE；11 个跨项目 HTTP 读写/动作/日志/确认/派发请求全部 404 且不改变 A 运行；09A `experience_facts`/`run_experiences`/`run_experience`/`experience_fact` 跨项目读取均抛 `KeyError`。
9. `test_09`：重开 `ApplicationService` 后启动补偿已运行且手动重复 `compensate_experience_ledger` 幂等（第二次 `processed_outbox=0`、`backfilled_outbox=0`、`pending=0`，Facts/Experience 与重开前逐字段相等），HTTP 深链数据仍在；同时验证 legacy `/studio/experience` 及 `?outcome=NEGATIVE` 过滤范围。
10. `test_09b`：严格断言 `/studio/experience` 外层 `training_authorized=false`、`runnable=false` 及内层 `experience.training_authorized=false`（验证协调者已补的外层字段）。
11. `test_10`：**真实 DatasetRegistry + 真实 HMAC `TrainingAdmissionVerifier` + 真实 Parquet 投影准入**（不替换 `_dataset_registry`）下验证请求级 `credential` 闭环与零落盘（详见第 6 节）。
12. `test_10b`：针对协调者刚修复的 generation-studio 懒初始化锁的严格压力回归（16 个全新独立 SQLite state root × 每 trial 24 并发 = **384 个并发首载请求**全部 200，`training_authorized=false`、`runnable=false`）。
13. `test_11`：真实 `uvicorn` TCP socket 上从空库创建新项目走通 preview → pin → confirm → HOLD → dispatch → 隔离子进程 COMPLETE 与 09A 账本对账。

## 5. 浏览器旅程（Chromium 151.0.7922.34，1280×900 与 390×844）覆盖明细

以下对应 `10D-browser-report.json` 中 82/82 PASS 的 checks（每项含 `name/state/detail`）：

1. **空库新建与入口检查（1280）**：服务启动前 SQLite `projects` 为空；浏览器在首页填 `项目名称`/`特化领域` 点击 `创建并进入工作台`，经真实 `POST /api/v1/projects`（201）创建项目 A，URL 跳到 `#/projects/{pidA}/home` 且服务端只有该项目；依次点击桌面菜单 `模型库`、`数据集`、`训练模板`、`训练环境`、`设置`、`工作台`（其中 `数据集` 页加载验证了 generation-studio 并发初始化锁修复）以及 `执行计划`。
2. **05C UI 资产选择与预检确认（1280）**：通过真实模板 API 登记 R41 12 节点 CPU 拓扑模板 `t10d-r41-cpu-journey`；在 05C 面板点击 `读取项目真实资产候选（只读）`（标签显示读取到模板候选数且 `plan-05c-asset-error` 为 0），先用 `05C bindings JSON 草稿` 写 `task_type="data"`，再通过 `05C 选择真实模板引用` 下拉选择真实候选模板自动填入 `template` ref，点击 `应用绑定到 05C 预检表单` → `运行计划预检` → `READY`、`plan-digest-text` 64 位 hex、无 blocker、预览图含 `C_select`；pin/确认前 `run-preflight-submit-btn` 禁用 → `固定当前计划版本`（捕获真实 `POST /plans` 200）→ 勾选 `确认当前预检计划`（捕获真实 `POST .../confirm` 200 且返回 `confirmation_id`，`server-confirmation-tag` 显示、checkbox 选中）→ 提交按钮变为可用（截图 `01`）。
3. **HOLD 不自动跑 → 显式 dispatch → 06B UI 闭环（1280）**：点击 `run-preflight-submit-btn` 捕获真实 `POST .../runs` 202，响应 `state=HOLD`、`runnable=false`、`training_authorized=false`、`autostart=false`；确认服务端 `store.dag_run(run_id)` 尚未物化且 06B 运行列表不含该 run_id（截图 `02`）；在页面内通过真实 `fetch` 显式 `POST .../dispatch`（返回 202 且保留同一 HOLD `run_id`）；在 06B 填 `runId 输入` 点击 `加载 runId` → 自动轮询到 `run.state=COMPLETE`、面板显示 `training_authorized=false` 与 `gpu_allocated=false`；点击 `C50` 节点显示 `SKIPPED` 且 skip reason 原文出现在任务详情中；点击 `A1` 显示 `SUCCEEDED`、真实回执 stage 列表非空且指标曲线 SVG `dag-curve-metric-0-svg` 渲染（截图 `03`）。
4. **R41 同拓扑条件分支（1280 UI 展示）**：
   - `capacity=800`：COMPLETE，C50/D1/D2 为 policy SKIPPED（3 个 policy-skip Fact）。
   - `capacity=1600` 全开启：深链打开 C50，`COMPLETE`，C0/C25/C50/D1/D2/C_select/E1/E2 全部 SUCCEEDED（截图 `04`）。
   - `capacity=799`：深链打开 `C_select`，`run.state=FAILED`，`C_select` `BLOCKED` 且详情含上游 `C25` 原因，`C25` SKIPPED、`E1` BLOCKED、独立分支 `A1` SUCCEEDED（截图 `05`，失败定位到屏障节点）。
5. **原生 `builtin_r41_template`（原 `training.j_continue` 等能力）双路径（1280）**：
   - 用共享 helper 经真实 HTTP 导入本地微型模型（J@3200 manifest pin）、真实多语 JSONL 导入/投影 FIT 视图、内存生成 HMAC 密钥并配置 `configure_training_admission`、经 `/datasets/multilingual/admission` 真实签发准入（`admitted=true` 且 `training_authorized=false`），再配真实环境快照、真实协议和原生 `builtin_r41_template`。
   - **UI 表单无凭证**：在 05C 面板填入 bindings 与 `附加参数覆盖 JSON`（点 `应用附加覆盖`）→ 点 `运行计划预检` → 捕获真实 `POST /plans/preview` **200** 但 `preflight.state="BLOCKED"`、`blockers=["FIT_ADMISSION_REJECTED"]`，`run-preflight-blocker-alert` 显示且提交按钮保持禁用（截图 `05b`）——证明 UI 不会伪造 READY，缺凭证 fail-closed。
   - **请求级凭证 `fetch` 闭环**：页面内 `fetch` 携带按 ViewRef digest 键控的 `credential` selector map → preview READY → pin 200 → confirm 200 → HOLD 202（`autostart=false`）→ **dispatch 不带 credential 返回 409**（fail-closed 负例）→ 带 credential + `handler_bindings`（所有 R41 capability 映射到 `engineering.pass`）dispatch 202 → 06B 深链 `C50` 自动恢复至 `run.state=COMPLETE`，C25 SUCCEEDED、C50 SKIPPED、D2 SKIPPED、E1 SUCCEEDED，并通过真实 `GET /runs/{rid}/tasks/C50` 验证该节点 `node.capability == "training.j_continue"`（截图 `05c`）。
6. **UI 取消与动作门控（1280）**：含 `wait_marker` 的运行在 `slow` 任务 RUNNING 且 URL 深链选中 `slow` 时，`dag-action-cancel` 可用；点击后捕获 `POST .../actions`（请求体 `action="cancel"`）200；等待 `busyAction` 结束后的稳定门控：run `CANCELLED`、`dag-available-actions` 为 `[retry]`、重试按钮可用而取消按钮禁用（截图 `06`）。
7. **失败定位 → 刷新恢复 → UI 任务重试 → 二次刷新（1280，核心恢复段全程录像）**：
   - 模板含独立健康分支 `keep`、短超时 `flaky`（1.5s `wait_marker` 超时）和下游 `down`；运行 `FAILED` 后深链定位 `flaky`：`dag-task-status=FAILED`，attempt 表含 `DagTaskFailed`，`down` 为 `BLOCKED`、`keep` 为 `SUCCEEDED`（截图 `07`）。
   - **页面刷新**：`page.reload()` 后 URL 仍以 `/runs/{fail_rid}/tasks/flaky` 结尾，`dag-run-state`、`dag-selected-task-id`、`dag-task-status` 均恢复，attempt 行文本 reload 前后完全一致（各 1 行），HTTP `/runs/{id}` 各任务状态一致（保存 DOM 快照 `recovery-after-reload-failed.html` 与截图 `07b`）。
   - **UI 重试恢复**：测试侧在 run_dir 写入放行标记 `browser-fix.flag`（模拟运维解除外部前置条件），点击真实按钮 `重试选中任务`（`dag-retry-task`）捕获 `POST .../actions` 200，06B 自动轮询到 `run.state=COMPLETE`；attempt 表变为 **2 行**（含 `attempt 1 FAILED` 与 `attempt 2 SUCCEEDED` 文本），`keep` 与 `down` 均 SUCCEEDED，且 SQLite 核对 `keep` 仍只有 **1 次** attempt（健康分支未重跑）；`flaky` 两个 attempt 的 `job_id` 不同（截图 `08` 与 DOM 快照 `recovery-retry-2-attempts.html`）。
   - **二次刷新**：再次 `page.reload()` 后仍为 `COMPLETE`、选中 `flaky`、2 行历史 attempt（截图 `08b`）。
8. **跨项目隔离（1280 UI + 网络）**：真实 HTTP 创建项目 B 后点顶栏刷新加载工作区；在 A 的 05C 草稿写入标记后通过 `当前项目` Select 切换到 B → 草稿重置为 `{}` 且 A 的 run 不在 B 的运行列表 DOM 中；在 B 的 06B `runId 输入` 输入 A 的 runId 点击加载 → 真实 404，显示 `dag-run-error` 且 `dag-run-state` 不为 A 的 COMPLETE；在页面内 `fetch` 对 B 路径请求 A 的 run 详情/取消 action/plan/logs 全部 **404**，A 的运行仍为 COMPLETE（截图 `09`）。
9. **经验入口与 09A 真实账本核对**：
   - 浏览器从首页按钮 `产物与经验旧入口` 进入 `#/legacy/artifacts/{pidA}`，点击 `查询历史经验` 捕获真实 `GET /studio/experience` 200 且卡片表格渲染出数据行；外层 `runnable=false`、`training_authorized=false`，内层 `experience.training_authorized=false`、`runnable=false`，每条 record `runnable=false` 且 `training_authorized=false`（截图 `10`）；在 `经验结果筛选` 选 `NEGATIVE` 再查询，捕获真实 `?outcome=NEGATIVE` 请求且返回记录全部为 `NEGATIVE`（截图 `11`）。390 下同页面亦加载成功（截图 `16`）。
   - **09A 账本在真实 SQLite 上逐运行核对**（重要边界：当前树 09A 账本尚无 HTTP/UI 读面，浏览器「经验」UI 展示的是 legacy 内置种子经验库 `scope=EXPERIENCE_LIBRARY`，并非本次运行产生的事实；因此 09A 本次浏览器运行的账本通过 `StateStore`/SQLite 直接核对，并把关闭后的 SQLite 文件复制到证据目录离线重开复核一致）：

| run_id 前缀 | 06A run 状态 | 09A 终态 Experience outcomes | policy-skip Fact 数 | Fact 状态分布（合计 56 行） | `submission.json` namespace |
|---|---|---|---:|---|---|
| `bc7f2fcd411e…` | COMPLETE | SUCCEEDED（1 条） | 3 | SUCCEEDED=9, SKIPPED=3 | `engineering_fixture` |
| `fc5e01b851bc…` | COMPLETE | SUCCEEDED（1 条） | 0 | SUCCEEDED=12 | `engineering_fixture` |
| `c47644078318…` | FAILED | FAILED（1 条） | 3 | SUCCEEDED=4, SKIPPED=3, BLOCKED=5 | `engineering_fixture` |
| `6c9728deefe3…` | COMPLETE | SUCCEEDED（1 条） | 3 | SUCCEEDED=9, SKIPPED=3 | `engineering_fixture` |
| `9f89e5349de5…` | CANCELLED | CANCELLED（1 条） | 0 | SUCCEEDED=1, CANCELLED=2 | `engineering_fixture` |
| `9afb27b145a5…` | COMPLETE | SUCCEEDED, FAILED（2 条） | 0 | SUCCEEDED=3, FAILED=1, BLOCKED=1 | `engineering_fixture` |

   - 汇总核验：6 个浏览器物化 run 的 `reconcile_experience_events` **全部 `ok=True`**；`experience_ledger` 共 **7** 条不可变终态 Experience（含重试 run 的 `SUCCEEDED` 与 `FAILED` 两条不同 `experience_id`）、`experience_facts` 共 **56** 行（其中 SKIPPED policy Fact 合计 9 条：3 个 R41 policy-skip 组各 3 条）、`experience_outbox` PENDING = **0**（复制出的 DB 以只读 SQLite 重开实测 `experience_facts=56`、`experience_ledger=7`、`pending=0` 完全一致）；项目 B 的 `run_experiences` 与 `experience_facts` 均为 `[]` 且跨项目读 A 事实抛 `KeyError`；连续两次 `compensate_experience_ledger` 后第二次 `processed_outbox=0`、`backfilled_outbox=0`、`pending=0`。

## 6. 请求级 FIT `credential` 闭环与零落盘证据

共享服务原先 `_05c_compiler` 调 `compiler_for_service` 不传 `credential`，导致真实 FIT 准入已通过后 05C 仍报 `FIT_CREDENTIAL_MISSING`。本任务先行阶段即发现并上报了该问题（附最小真实 registry 复现），由协调者组织专门代理实现并冻结了「请求内使用、绝不入 plan/preflight/confirmation/request_digest/日志/SQLite」的方案。10D 针对最终冻结实现做了严格测试：

- **API `test_10`（16 秒级子进程闭环）**：
  - 无 `credential` preview → 200 `BLOCKED`（唯一 blocker `FIT_ADMISSION_REJECTED`，两个 FIT `fit_admission` 条目的 reasons 均含 `FIT_CREDENTIAL_MISSING`）；错密钥 HMAC `bad_selector_map` preview → 200 `BLOCKED`；`credential` 传字符串 → 400 或 422（非 500）。
  - 有效 `credential` selector map（键为精确 ViewRef `digest`，值分别为 zh-my 与 my-zh 各自真实签发的 HMAC 凭证）→ 原生 `builtin_r41_template` preview **READY**，12 节点原 `training.j_continue` 等能力及 `C_select` 的 `conditional_parents=["C50"]`、`E1` 的 `conditional_parents=["D2"]` 保留入图 → pin 200 → confirm 200（签发 `confirmation_id`）→ HOLD 202（不物化运行）。
  - 实时复核负例：`/runs` 提交无凭证或错凭证 → 均 **409**；同一 `request_key` 幂等重放带有效凭证 → 202 `replayed=True` 同 `run_id`，无凭证重放 → **409**；`/dispatch` 无凭证或错凭证 → 均 **409**（全部为干净 JSON 错误，无一 500）。
  - 正路径：`/dispatch` 带有效凭证 + `handler_bindings`（所有 R41 capability → `engineering.pass`）→ `background=True` 隔离子进程执行至 **COMPLETE**：`C0/C25/C50/E1` 等 SUCCEEDED，`D1/D2` 按 `arm.d_branch_enabled=False` policy SKIPPED；`dag_runs.graph` 中仍保留 `training.j_continue` 原能力。
  - **零落盘/零泄漏扫描**：测试密钥用 `os.urandom(32)` 在内存生成（绝不写入 Git、日志或证据文件；断言只比较其 `signature` 字符串是否存在）。扫描全部 `*.sqlite3*`（**包括 WAL/SHM 原始字节**）、`run_dir` 下所有 `.json/.log/.txt` 文件（含 worker stdout/stderr 日志）、所有 05C/06A HTTP 响应正文和 `/logs` 响应，所有凭证 `signature` 字符串 **0 次出现**。
- **浏览器内零落盘扫描**：浏览器 Phase 5b 通过页面 `fetch` 发送带凭证请求后，扫描服务端 workspace/authority/intent 等 SQLite 文件（含 WAL/SHM）与原生 R41 `run_dir` 文件共 **25** 个文件，`leak_count = 0`；UI 无凭证 BLOCKED 的 `/plans/preview` 响应正文亦逐个断言不含 `signature`。
- 浏览器网络日志**只记录 `method/url/status`（URL 截断 220 字符），从不记录请求 body 或凭证字段**，因此 HMAC 凭证不会进入 `10D-browser-report.json` 或截图（凭证仅经 `page.evaluate(fetch)` 内存变量传递，从不填入 DOM 输入框）。

## 7. 控制台、网络与窄屏指标（如实全量记录）

- **API 网络请求（Playwright 监听同源 `/api/` 响应）**：共 **271** 次，状态分布 `{"200": 258, "201": 1, "202": 4, "409": 1, "404": 7}`（合计 258+1+4+1+7=271，0 个 5xx；`http_5xx_all` 为 `[]`）。
- **4xx 分布**：共 8 个 4xx，**全部在显式开启的负例窗口内并被 `expected_negative_http_responses` 逐条记录**，`http_4xx_non_window_urls` 为 `[]`（非窗口 4xx 为 0）：
  - 1 个 **409**：原生 R41 测试显式触发的「dispatch 不带 credential 应返回 409」负例（`.../dispatch`）；
  - 7 个 **404**：跨项目负例窗口内以项目 B 路径访问项目 A 的 run/plan/logs/actions 请求（含 06B 面板对该跨项目 run 的跟随重试读请求）。
- **控制台与页面错误**：`page_errors = 0`，`console_errors_unexpected = 0`，`request_failures_unexpected = 0`，导航取消类 `request_failures_aborted_navigation = 0`。`console_all_errors` 共 **8** 条，全部是 Chromium 对上述 8 个负例 4xx HTTP 响应自动输出的 `Failed to load resource` 资源行（`console_errors_expected_negative` 共 8 条，通过**精确请求 URL 匹配已记录的负例响应**归类，避免控制台晚到消息的时间窗竞态；应用自身的 `console.error`/JS 异常为 0）。
- **390×844 窄屏布局**：首页、06B/05C 面板、深链恢复、取消动作门控、legacy 经验页（含协调者刚为 `ExperienceTable` 增加的 `scroll={x:640}` 修复，实测 `mobile-390-experience` 严格 `scrollWidth<=390` 通过）均断言 `scrollWidth<=390` 且 `innerWidth==390`。移动端通过 `页面导航` Select 逐一访问全部五个业务入口与首页的实测 `document.documentElement.scrollWidth` 为：`mobile-390-模型库`=390、`mobile-390-数据集`=390、`mobile-390-训练模板`=390、`mobile-390-训练环境`=390、`mobile-390-执行计划`=390、`mobile-390-工作台`=390（即全部实测值为 390，无横向页面溢出）。
- **环境/GPU 探针**：浏览器全程 `probe_calls` 为空（任何探针调用都会抛错并使测试失败）；API 套件每个测试的 `tearDown` 同样断言 `probe_calls == []`。

## 8. 恢复证据（截图、DOM、SQLite、WebM 录像）

L3 10D 要求「Chromium 控制台、网络和恢复录像」。本次每个浏览器 context 都开启了 Playwright 连续录像（`record_video_dir`），覆盖完整 1280 会话（含失败→reload→UI 重试→二次 reload 全段）与完整 390 会话：

- 1280 录像：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-browser-evidence-final\video\10d-journey-recovery-1280.webm`，19,967,021 字节，sha256 `0d9676641aa065ab1baf3350a57ff6e4edcf8b0c8d958ea8fdcb50d935943070`，文件头 EBML magic `1a45dfa3`（断言通过）。
- 390 录像：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-browser-evidence-final\video\10d-journey-recovery-390.webm`，2,289,246 字节，sha256 `5fbfa3365a24c0f4253e5c5427a6fdfbd44be89351af54fb86113ec2dd5194b4`，文件头 EBML magic `1a45dfa3`（断言通过）。
- 录像零下载准备：Playwright 1.66.1 编码参数使用 `-c:v libvpx-vp9`，而本机 `ms-playwright` 缓存只有旧版 `ffmpeg-1011`（最小 VP8-only 构建，实测报 `Option not found`）。脚本通过 `_ensure_pw_browsers_env()` 在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-pw-browsers\ffmpeg-1013\` 下用本地**硬链接**指向系统已有的 `D:\Application\ffmpeg\bin\ffmpeg.exe`（FFmpeg 8.1 静态版，实测支持 `libvpx-vp9`），`network_downloads=0`，未下载或安装任何新二进制。
- 恢复前后结构化快照：报告内 `recovery.failed_reload`（reload 前后 `run.state`、URL、attempt 行文本对比）、`recovery.retry_after_reload`（最终 `COMPLETE`、2 行 attempt 文本、`keep_attempts=1`、`flaky` 两个不同 `job_id` 的 attempt 记录），以及 `dom/` 下两份 reload 后与重试后的完整 DOM HTML 快照和 `sqlite/` 下复制保留的关闭态 SQLite 文件。

## 9. 产物路径与全量 SHA256 清单

- **自包含浏览器证据根目录**：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-browser-evidence-final`
  - 汇总报告：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-browser-evidence-final\10D-browser-report.json`（sha256 `311db79c983f0b3294b65bc2bb7dae621cce949083a5eb5b043e9619a19c6cbe`）
  - 全文件哈希清单：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-browser-evidence-final\artifact-manifest.json`（含目录内每个文件的 `bytes` 与完整 `sha256`；本清单共 37 个文件）
  - 关闭态复制的真实 SQLite：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-browser-evidence-final\sqlite`（共 11 个 `.sqlite3` 副本，来自原运行状态目录 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-browser-state-1j205xb5`，离线只读核对 `projects=2`、`runs=6`、`experience_facts=56`、`experience_ledger=7`、`experience_outbox PENDING=0`）
- 现场构建的隔离生产包：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-dist-browser-final`（构建日志 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-dist-browser-final-vite-build.log`）。
- 提示：按协调者与工作区规则，证据与临时 DB 均放在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-*` 下；`_tmp` 目录会按工作区保留策略定期清理，不是永久发布物，核对哈希请在保留期内进行。本仓库 `docs/` 下未新增任何 PNG/JSON/SQLite 文件，严格只改允许的 4 个路径。

### 报告、截图、DOM、录像与复制 DB 清单（直接取自 `artifact-manifest.json` 的逐字节哈希）

| 相对证据根路径 | 字节数 | sha256 |
|---|---:|---|
| `10D-browser-report.json` | 48,717 | `311db79c983f0b3294b65bc2bb7dae621cce949083a5eb5b043e9619a19c6cbe` |
| `dom/recovery-after-reload-failed.html` | 598,934 | `ce2b3215954add8f62f7f17b95339b951489ec5eb79cdf04fc0ea9bf002f4996` |
| `dom/recovery-retry-2-attempts.html` | 613,967 | `482d02111a1d1d0a2b5282d5779153dbb7b6b06fa70f9225471b149429c8b8ad` |
| `screenshots/00-1280-home-before-plans.png` | 64,383 | `7ea8960b91d164d4a006ddddc5d6a9cc01687cc93f25466bd45bd44a8c957fe0` |
| `screenshots/01-1280-preflight-ready-confirmed.png` | 1,058,968 | `1519a5f41892be5f6123bce338880809e3e50171901c377b44e18e315f2d0620` |
| `screenshots/02-1280-hold-intent-not-autostarted.png` | 1,061,411 | `6f0feac2efa57a5bf845217cf92145227e43e0fa56ff8a49fb6b6cd64e908ae2` |
| `screenshots/03-1280-06b-complete-policy-skip-detail.png` | 1,266,303 | `eae1a5962ec332d21edf98dd7a82d6bac23a71350a9c7e48f5292ce7e1ce4919` |
| `screenshots/04-1280-r41-1600-all-succeeded.png` | 1,281,309 | `881fb8895632c23f4b6618502d5f12c3b8a476b2c3e42c3642977de8c1915b27` |
| `screenshots/05-1280-r41-799-failed-at-c_select-barrier.png` | 1,240,043 | `7f886ea8e291ae924aae5e27b6a6c799ac0860a3a1927c567bb1ee6179180e18` |
| `screenshots/05b-1280-authentic-r41-ui-blocked-without-credential.png` | 1,264,143 | `005b755f6e4291be1b95b8a59c96c09f6a4972ab5c512fa04559099f76836e1a` |
| `screenshots/05c-1280-authentic-r41-with-credential-complete-skip.png` | 1,493,478 | `1b4dce493e89fd9b89f311b672ba0945fcb66094bc540ccdf425469ab1efa84f` |
| `screenshots/06-1280-cancelled-by-ui-button.png` | 1,401,003 | `401f49142d7f9d14fa8211f920046c82ff1b46882335eb2d402e67fa8ff545dd` |
| `screenshots/07-1280-failed-flaky-before-reload.png` | 1,396,101 | `b5ed966b6722a7d92a2fe171c0267b9c74aab8f5c8c3c63d4e107a36eb1fc86b` |
| `screenshots/07b-1280-failed-after-reload.png` | 994,821 | `c2e016ee2548f261d9207d6da4b59a13ffb2985163dbe05a799f432140d9c776` |
| `screenshots/08-1280-retry-recovered-2-attempts.png` | 1,026,081 | `f335c6d6645a3d71625e8712526da1aab5f12cc0a5e0e6357d2d454ab239d611` |
| `screenshots/08b-1280-retry-recovered-after-second-reload.png` | 1,015,153 | `4fc29c6b79c3e974b72bd3ed8c0d3ffeffc75146f87bf4c5b21ee1f73ff0e3c4` |
| `screenshots/09-1280-cross-project-B-rejects-A-run.png` | 876,225 | `2c9f50b331e5bff149b096382a1def85fc6fb7d3339035920f0ed0c21810fcdf` |
| `screenshots/10-1280-experience-library-entry.png` | 138,355 | `d1f682e8882b4d95930e2ab14e989618098c1e9b88f1bac6f9d6a9ccda1a2aac` |
| `screenshots/11-1280-experience-negative-filter.png` | 162,193 | `b8d9d5f62ec349ee3d0820cc84bf7526a6977a3b449bae945045772a49748788` |
| `screenshots/12-390-mobile-preflight-ready-card.png` | 27,902 | `44640e6efa1ba146a97d2281bdb235f6eb7738f1337352d0349a745c4ef656ec` |
| `screenshots/13-390-deep-link-reload-C50-skipped.png` | 954,895 | `aafacb3aaf613dbd80c8d5cbbe458ff01f5c5f7f33520a18b5eab88535a823da` |
| `screenshots/14-390-retry-recovered-two-attempts.png` | 933,839 | `cd24523333d759994d5bf8095706b1197a5bdc90f836ed96b01877ca1bcc1a32` |
| `screenshots/15-390-cancelled-actions-gated.png` | 906,557 | `f40f34b62ae01917197f47f81d081982011b1aa6a2fdd3ebb2b1fd5eaf2aac60` |
| `screenshots/16-390-experience-library.png` | 95,862 | `daa19152f76dcaec4a6bc8b7fe6222fa8b3476f7908d9f3336623f80fc31839c` |
| `sqlite/app__chat.sqlite3` | 53,248 | `97ad1a71fb8c652b05884478020a1dcf81316904c57768d0ae2339e8124c84bd` |
| `sqlite/app__dataset-registry.sqlite3` | 188,416 | `d11e1e513b298eadd51bbfcfa3f196ced7e11ae19a163726878b89b931191dc3` |
| `sqlite/app__directional-partitions.sqlite3` | 20,480 | `e0e07eaabb741fe39cd8b33c5862b9646ece7be28585a241a744f30feb0aa124` |
| `sqlite/app__evaluation-protocols.sqlite3` | 94,208 | `a6d769dd39aec3f2e89069c3061065c433bd0227ef74d8dfdda29b77b7565b53` |
| `sqlite/app__generation-studio-ledger.sqlite3` | 40,960 | `655a90538f246aa29c4c2d1adb8fa29b008952c22ccf9116a21c3eca0d6de326` |
| `sqlite/app__generation-studio.sqlite3` | 65,536 | `d1ae8e0596a3803aee46130a9ce42efb05fbf7a75c912c85e70711dc68fc66e6` |
| `sqlite/app__model-import__model-imports.sqlite3` | 57,344 | `581b9e1c193b7901853561874e6eb79467794581554793ac5022f692eed133cf` |
| `sqlite/app__plan-authority.sqlite3` | 286,720 | `0e7db9439d57a222c8b80ce38404153aa13cb96c5c540313ac0f317fcc95890d` |
| `sqlite/app__plan-run-intents.sqlite3` | 28,672 | `a9fc06f47807e5604261bac964786c86d9186b61d0a3c0955bc84bd464e56677` |
| `sqlite/app__r6-revisions.sqlite3` | 90,112 | `7e8d8e593ba3f202b801baed670df9ddb96602bf0fe354dcbc6286065e1c4cdd` |
| `sqlite/app__workspace.sqlite3` | 1,454,080 | `117715af0533566db8a23fd23513900289b58acfbc79f268490ed5334d342001` |
| `video/10d-journey-recovery-1280.webm` | 19,967,021 | `0d9676641aa065ab1baf3350a57ff6e4edcf8b0c8d958ea8fdcb50d935943070` |
| `video/10d-journey-recovery-390.webm` | 2,289,246 | `5fbfa3365a24c0f4253e5c5427a6fdfbd44be89351af54fb86113ec2dd5194b4` |

### 命令与回归日志文件清单

| 绝对路径 | 字节数 | sha256 |
|---|---:|---|
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\api-final-strict.log` | 2,646 | `285460aa250103392a9f35012eb9ba6bc1c75ffa1bb047060d8fc1ad974ece9a` |
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\tsc-final-pass.log` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\tsx-final-pass.log` | 2,218 | `de6529eb16713be59397755f1e2f1402a2a4b7a28dda9d74f4c7b1856e6a1769` |
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\browser-final-strict2.log` | 4,520 | `f2d0130e86a018cb8ff4b254d916a28c18170dc5a03f19a5fed9310273b815cd` |
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\regression-run.log` | 2,742 | `127648e978627ad058d7192a3ca13e0f9a9e92ee2f7037b7e99b09b6bf93c269` |
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\regression-summary.json` | 1,193 | `44909a50134ddc9d5cf5898436fd1d20543ab3d30fdaa695dc1f069638aeccdb` |
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\api-hash-stability.json` | 619 | `e04c7c2eb207710ea29294face8b458dae6da532daff9f052d9ad473e8374366` |
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\pre-api-hashes.json` | 534 | `68e119a8f9101118bb8084f65b800648b66c569c14e325b82175c71370fc9901` |
| `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10d-work\tsx-pure-regression.log` | 489 | `b4055466a69675d44df5367e20cad24d855d80310c890bb761ebb4909936229d` |

## 10. 发现的问题台账与处理结果

| 类型 | 问题与最小复现要点 | 处理与最终验证状态 |
|---|---|---|
| 生产缺口（已修复，10D 验证通过） | 05C `_05c_compiler` 调 `compiler_for_service` 未传 `credential`，`compiler_for_service` 的 `verify_fit` 在 `credential=None` 时不转发 → 即使真实 FIT parquet + 真实 HMAC 凭证通过 `/datasets/multilingual/admission`（`admitted=True`），原生 R41 `05C /plans/preview` 唯一 issue 仍为 `FIT_ADMISSION_REJECTED`（reasons `["FIT_CREDENTIAL_MISSING"]`），且严格模型拒绝请求体 `credential`（422）。 | 已上报协调者；由专门代理实现请求级 `credential`（6 个 Plan/Dispatch 严格模型可选 `credential` 字段、支持按 ViewRef digest/direction/id 的 selector map、submit/replay/dispatch 实时复核且不入 `request_digest`/存储/日志）。10D `test_10` 与浏览器 Phase 5b 对该冻结实现做严格闭环及零落盘验证，全部 PASS。 |
| 生产并发 bug（已修复，10D 验证通过） | `GET /api/v1/projects/{pid}/generation-studio/runs` 在全新项目首次并发请求时偶发 HTTP **500**。根因：`_generation_studio_instance` 懒加载缓存无锁，两线程同时构造 `GenerationStudio` 并在 `studio.py` 迁移逻辑中并发执行 `ALTER TABLE ... ADD COLUMN last_batch_attempt_id`，后提交线程抛 `sqlite3.OperationalError: duplicate column name: last_batch_attempt_id`（实测 24 并发 burst 间歇 1 个 500，紧随其后的串行请求 200）。最小复现：`ThreadPoolExecutor(max_workers=12)` 在新建 `ApplicationService` 项目上并发提交 24 个 `GET .../generation-studio/runs`。 | 浏览器入口 sweep 首次捕获该 500/console error 后立即上报；协调者在 `_generation_studio_instance` 加 service 级双检 RLock。10D 将复现测试改为严格 `test_10b`（16 个全新 SQLite state root × 24 并发 = 384 请求全 200，实测 PASS），浏览器最终全程 `http_5xx_all=0`、generation-studio 500 console 为 0（严格检查 PASS）。 |
| 生产旧入口外层信封字段不一致（已修复，10D 验证通过） | `GET .../studio/experience`（`service.experience_library`）原先外层只有 `runnable=false`，缺顶层 `training_authorized`（内层 `experience.training_authorized` 与每条 record 均为 `false`）。 | 已上报；协调者补外层 `training_authorized=False`。10D 由 expectedFailure 转为严格测试 `test_09b` 并在浏览器中同步断言外层 `training_authorized is False`，均 PASS。 |
| 生产窄屏布局缺陷（已修复，10D 验证通过） | legacy `#/legacy/artifacts/{pid}`（`产物与经验旧入口`）在 390×844 下查询经验后实测 `document.documentElement.scrollWidth = 532`（>390）。来源：`StudioPanels.tsx` 的 `ExperienceTable` 使用 `<Table>` 未配置横向滚动。 | 已上报；协调者为 `ExperienceTable` 增加 `scroll={{x:640}}`。10D 将 legacy 经验页恢复为严格 `scrollWidth<=390` 断言，最终实测 `390` PASS。 |
| 非产品失败：并行代理写文件中途的模块版本错配（不记为产品缺陷） | (a) 09A 代理修改 `experience.py`/`state.py` 期间，`state.py` 在 17:36:09 于我们一轮 API 测试中途落盘：先启动的子进程 worker 按旧模块写 Fact，而后续加载新代码/读取方口径变化，出现 `stored experience fact integrity mismatch`（10D 不修改也不回滚 09A 文件）。(b) FIT 代理保存 `api/__init__.py`（17:49:19）晚于 `service.py`（17:49:01）期间，浏览器 uvicorn 进程恰在两次保存之间启动，加载到「路由已传 `credential=` + 旧 `_05c_plan_run_submit` 尚无该形参」的混合内存版本报 `TypeError`（该混合进程导入失败/报错不记为产品行为）。 | 诊断文件 mtime 与导入时序后确认均为并发保存窗口的测试进程版本错配，**不记为产品 bug**；待文件稳定/协调者确认 FIT 冻结后重跑，并加运行首尾文件 sha256 一致性守卫。最终正式 API 与浏览器运行 `hash_stable_during_api_run=True`、`tracked_code_stable_during_run=True`。 |
| 测试脚本/本机工具环境适配（非生产代码问题，已修正） | (1) 本机 `ffmpeg-1011` 仅支持 VP8，Playwright 1.66.1 视频编码要求 `libvpx-vp9`，导致 `ffmpeg` 报 `Option not found` 无 `.webm` 输出。(2) 测试脚本初版断言的小细节：AntD 两汉字按钮自动插空格（`刷 新`/`重 试`）、05C 勾选确认是异步 `/confirm` 后才置 `checked`（不能用 `.check()` 同步断言）、`run.state` 在子进程退出/reap 前先提交导致立即读 PID/文件竞态、`RunSupervisor` 后台线程抢先 claim 需要手动 `supervise_run` 的 `background=False` 测试 run、负例窗口函数漏算尚未关闭的 `fault["open"]` 导致窗口内响应被归到非窗口。 | 全部在**测试代码内部**修正（本地硬链接已有 ffmpeg 并验 EBML magic、按钮标签去空格断言、改用 `.click()`+等待服务端回执、读取 handler 自写标记文件的 PID 并等待退出+supervisor 回收、手动 supervisor 测试前先 `stop_run_supervisor`、窗口判断纳入 open 窗口并采用精确 URL 匹配）。最终全部严格通过，未删除或放宽任何业务/安全断言（唯一曾用 expectedFailure 的两项在协调者修复后均已转为严格测试并 PASS）。 |

## 11. 未证明项（What was NOT proven）

1. **不证明任何真实模型训练或质量结果**：全程 CPU 工程 fixture（`engineering_fixture` namespace、`training_authorized=false`、`native_training=false`），未验证 GPU/V100、真实基座模型微调、J 热启动真实训练回执、模型指标提升、合并量化或移动端可用性；R41 原生图在本测试中经 `handler_bindings` 跑的是 `engineering.pass`，不是 `training.j_continue` 训练后端。真实 R41 训练与 10B 实机验收均不属于本次范围。
2. **09A 本次运行账本未在浏览器 DOM 中直接展示**：当前冻结树没有 09A `experience_facts`/`run_experiences` 的 HTTP 查询接口或计划内经验列表 UI（09B/09C 范围，且 L2/README 中计划内经验展示由后续节点接线）。浏览器「经验」步骤只证明 legacy `/studio/experience` 内置种子经验库（`scope=EXPERIENCE_LIBRARY`，非本次运行事实、明确非实训）在 UI 的查询与筛选；09A 本次浏览器运行产生的 Facts/Experience 是通过 `StateStore` 与复制出的真实 SQLite 离线核对证明的。
3. **09A LLM 离线分析与经验检索/建议未验证**：10D 只验证事实与终态经验的持久化、不可变性、幂等和重开补偿；未调用任何本地或外部 LLM 生成经验分析（账本保持事实、`analysis_status` 不伪造完成），也未验证 09B 正反例检索、Chat 引用、拒绝建议或模板提取。
4. **05C 浏览器 UI 表单本身不发送 `credential` 字段**：当前 `createRunPreflightClient` 的 `previewPlan` 请求体只包含 `{bindings, overrides}`，05C UI 表单也无凭证输入项（这避免了凭证残留在 `localStorage`/组件持久化草稿中，但意味着 UI 表单直接预检需要 FIT 的 R41 模板只能得到诚实的 `BLOCKED`）。10D 中带凭证的 R41 浏览器预检/pin/confirm/HOLD/dispatch 是通过**同一浏览器页面内的 `fetch`** 走真实同源 HTTP API 完成、再回到 06B UI 验证执行与恢复；带凭证的纯 UI 表单输入交互不在本次已证明范围内。
5. **浏览器内暂停/恢复按钮点击未单列在 10D 脚本**：10D 在真实浏览器 UI 点击验证了 `取消运行`（`dag-action-cancel`）与 `重试选中任务`（`dag-retry-task`），以及页面刷新/二次刷新恢复；`暂停`（`dag-action-pause`）与 `恢复`（`dag-action-resume`）在 10D 中由 API `test_05`（真实 HTTP `/actions` + 子进程）和 `test.tsx` 的 SSR/门控检查覆盖，未单独在 10D 浏览器脚本里点击这两个按钮。另 10D 的「断电恢复」是测试进程内硬杀 worker 子进程后**新建 `ApplicationService` 进程对象重开同一 SQLite 文件**（API `test_03`），未在浏览器测试里 kill 整个 uvicorn OS 进程再重启新端口服务。
6. **不是多租户/多用户权限模型证明**：跨项目隔离验证基于当前单机本地服务的 `project_id` 边界（HTTP 404、UI 草稿/选择隔离、09A `KeyError`、相同 `request_key` 项目内幂等），不代表跨 OS 用户、远端共享服务或鉴权多租户安全审计结论。
7. **未跑全仓全量门禁与独立 Review**：按共享工位并行约定与协调者串行安排，10D 未单独重跑全量 `tests/run_full_suite.py`（1200+ 项）或完整前端 `npm test` 全量，也未在本任务内执行 Woodpecker 远程 CI、GPU 实机门禁或 10C 总交付；本任务 L3 策略为 `review recommended`，最终独立复核由协调者统一安排。此外 `tsc --noEmit` 在开发早期曾因其他代理 WIP 文件（`resourceEta.ts`、`generationController.ts`）短暂报错，最终正式运行时已 `exit 0`（以第 4 节最终日志为准）。

## 最终独立复审（候选 `28eba54`）

独立复审（只读、独立执行）：**PASS（P0=0 / P1=0 / P2=0 / P3=1）**。复审方通读浏览器脚本（1492 行）与 API 套件，独立复跑 `tests/api/test_r6_10d_cpu_journey_api.py` 13/13 OK，核对归档报告 82/82、`probe_calls=[]`、`http_5xx_all=0`、`page_errors=0`、6 个运行 `namespace=engineering_fixture` / `training_status=NOT_TRAINING_CPU_ENGINEERING`，凭证 25 文件零落盘；确认脚本 `check()` 一失败即 raise、不存在「未运行却标成功」的结构可能，并确认证据文档 §11.5 如实披露「暂停/恢复由 API 真实 `/actions` 覆盖、浏览器内未单列点击」。

唯一 P3（已收）：`native_training=False` 此前只在 API 测试 `_assert_fixture_not_training` 断言，浏览器脚本本身未断言；已在 `r6_10d_browser.py` 增加 `fixture-runs-native-training-false-and-training-unauthorized`（逐运行断言 `native_training is False` 与 `training_authorized is False`），复跑 Chromium 1280/390 **83/83 PASS**（报告 `docs/evidence/r6/final/10D-browser-report.json`）。
