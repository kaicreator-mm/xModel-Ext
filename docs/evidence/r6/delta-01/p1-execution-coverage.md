# P1-02 执行计划完整性（R6 delta-01）

> 父任务 #106 · PR #108 · 分支 `task/i106-r6-local`。
> 核心原则：**一项 handler 匹配不代表计划可执行**；已知缺 handler 的计划不得启动后无限等待；允许保存不完整草稿。

## 1. 缺陷（独立验收）

- 执行计划只检查“有没有任意一个 handler 匹配”，就判定可执行；A1/A2/B1/C_smoke/C_select/E1/E2 没有默认 handler，计划照样派发。
- 缺 handler 的就绪任务停在 `NO_CPU_HANDLER` 无限等待，运行永不结束。
- 用户在界面上看不到每个节点为什么不能执行、缺什么、怎么解决。

## 2. 交付

### 2.1 执行路径覆盖（`src/xmodel_ext/workflow/coverage.py`，新）

- `coverage(graph, execution_mode, handler_bindings, available_handlers, preflight, facts, policy, worker)` 沿**整条必经子图**逐节点复核：节点类型、handler 是否存在、I/O 契约（上游必须产出被消费的端口）、上游依赖、后端、模型/数据集绑定、FIT 数据准入、环境能力（设备授权 / 快照过期 / 环境不匹配）、worker 在线、外部依赖。
- 五态区分：`template_savable`（可存模板）、`plan_creatable`（可建计划：预检未 BLOCKED 即可，handler 缺口不阻止保存草稿）、`plan_startable`（可派发）、`WAITING_RESOURCE`（等待外部资源：GPU / 数据准入 / worker）、`MISSING_IMPLEMENTATION`（缺实现）。条件分支（C50/D1/D2）按 facts 判定：本次不需要则 `POLICY_SKIP_EXPECTED`，不阻塞；需要而缺 handler 则阻塞。
- 每个缺口带机器码 + 中文原因 + 解决方式（`_RES`），如 `HANDLER_NOT_AVAILABLE`、`IO_CONTRACT_INPUT_MISSING`、`FIT_NOT_ADMITTED`、`TRAINING_DEVICE_NOT_GRANTED`、`ENVIRONMENT_MISMATCH`、`WORKER_OFFLINE`、`PLACEHOLDER_HANDLER`。
- `coverage_matrix(graph, executed)` 产出 `xmodel.r6.handler-coverage-matrix.v1`（node_id / required_capability / handler / backend / dependencies / inputs / outputs / implementation_status / verification_status）。
- 可扩展：`HANDLER_CATALOG` + `register_handler_spec` 允许服务端登记新能力规格而不改遍历逻辑；引擎里没有 R41/Hy-MT3/V100 的硬编码。

### 2.2 真实 handler（`src/xmodel_ext/workflow/handlers.py`，新，~1000 行）

| 能力 | handler | 后端 | 真实行为 |
|---|---|---|---|
| data.admit_fit | `data.admit_fit` | cpu | 通过训练入口的 FIT 准入读取各视图行，写 `fit-rows.jsonl` 与逐视图准入回执 |
| model.batch_equivalence | `model.batch_equivalence` | cpu | 同一批样本 batch-1 与 batch-N 生成，`check_batch_equivalence` 判定，给出可准入 batch size |
| evaluation.score_candidates | `evaluation.score_candidates` | cpu | 用 A1 准入的 batch size 做真实 chrF++ 评测（`score(..., extended=True)`，带 directions/rows） |
| model.reload_smoke | `model.reload_smoke` | native_hf | 真实隔离冒烟：`stop_after_steps=1` 受控停 → 发布 checkpoint（状态 PAUSED 是受控停的预期结果）→ 同一 EffectiveConfig 续训到 COMPLETE；回执含 `reload_verified`、`checkpoint_published`、`resume{verified,...}`；产物 `in_selection=False` |
| training.j_continue | `training.j_continue` | native_hf | 走注册的 `native_hf.train`（服务端门禁全部生效），真实优化器步、checkpoint、按臂数据池（`_arm_pool` 两个方向都必须有，否则 `ARM_DATA_INSUFFICIENT`） |
| selection.winner | `selection.winner` | cpu | 冻结规则 `decide()` + 完整归因（P1-03），C0 只作对照；归档 reference/winner 报告与训练身份；顶层 `evaluation`/`negative_result` 供经验账本读取；确认阶段（E1）继承上游决策的质量结论 |
| model.merge_quantize | `model.merge_quantize` | cpu | 保留基线时如实记录 RETAIN_BASELINE；否则真实 `REGISTER_ADAPTER → MERGE(merge_and_unload) → 回归评测 → QUANTIZE 尝试`，三个实体各自命名，量化不支持时如实记 UNSUPPORTED |

没有任何空 handler、固定成功返回或伪造指标：每个 handler 的失败都是带机器码的 `HandlerError`，记录在任务上。

### 2.3 接线与 fail-fast

- `service.py`：`PlanCompilerGateError(extra=...)`；内置注册块把 7 个 handler 注册为 native DAG handler（worker 子进程里同样生效——之前子进程导入两份模块导致注册表不一致的问题已修）；`ApplicationService.execution_coverage()`；preview / save / get 计划都附带 `execution_coverage`；`_06a_plan_dispatch` 对 `handler_bindings` 做精确目标校验（未知目标 400 `HANDLER_BINDING_TARGET_UNKNOWN`），覆盖不完整 409 `EXECUTION_COVERAGE_INCOMPLETE`、等待资源 409 `EXECUTION_WAITING_RESOURCE`，响应体携带逐节点覆盖。
- `engine.py`/`state.py`：就绪任务无 handler → `fail_dag_gate_error(..., code="NO_CPU_HANDLER", origin="handler")`，任务 FAILED、运行 FAILED、下游 `UPSTREAM_FAILED` 阻塞，不分配 GPU 租约。
- `hymt.py`/`r41_preference.py`：clip/dropout/weight_decay 转 float、dtype 规范化（`fp16`→`float16`），消除契约校验假失败。
- 前端 `apps/web/src/executionCoverage.tsx`（新）+ `RunPreflight.tsx`：05C 面板新增“2b. 执行路径覆盖”卡片（摘要 + 可存模板/可建计划/可派发 + 逐节点 handler/后端/实现/状态/原因/解决方式；≥ md 用表格、窄屏用堆叠列表，不产生页面级横向溢出）；派发被拒时在错误下方显示按本次派发模式复核的覆盖。

## 3. 验证

| 测试 | 结果 | 覆盖的验收场景 |
|---|---|---|
| `tests/workflow/test_r6_execution_coverage.py`（19 项，含复审 R-03 条件不可判定、R-04 真实 handler 必须声明 outputs 各 1 项） | PASS | 所有 handler 存在；缺失单个 handler 阻塞并点名节点；CPU 工程模式把全部真实能力报缺；显式工程绑定标为占位而非真实；可选分支不需要时不阻塞；facts 开关的分支按需计入；契约不匹配的绑定算缺实现；环境不匹配 / 设备未授权 / 数据未准入 / worker 离线 → 等待资源；外部与人工节点等待但不阻塞；上游必须产出被消费端口；覆盖矩阵列齐全；服务端可扩展目录 |
| `tests/workflow/test_r6_execution_handlers.py`（5 项） | PASS | 引擎 fail-fast（运行 FAILED、下游 BLOCKED、0 GPU 租约、事件 `NO_CPU_HANDLER`）；臂数据池组成与不足；缺方向拒绝；评测行校验；7 个 handler 以各自能力名注册且目录为 real |
| `tests/api/test_r6_real_cpu_closed_loop_api.py`（4 项，**真实 CPU 闭环**） | PASS | 见下表与 `real-cpu-closed-loop.json` |
| `tests/api/test_r6_durable_engine_api.py` 更新 | PASS | 原来的 Case B 由“停等”改为派发 409 `EXECUTION_COVERAGE_INCOMPLETE`，不产生 DAG 运行 |
| `tests/ui/integration/r6-execution-coverage.test.tsx`（7 项） | PASS | Python 真实输出 ↔ TypeScript 解析一致（ready/missing/waiting/blocked）；畸形覆盖块不破坏 preview；409 体顶层与 detail 嵌套都能取到；reucer 携带 preview/save 与派发拒绝的覆盖；面板逐节点渲染 handler/实现/原因码/解决方式且不声明执行权限；完整视图仅在服务端下发覆盖时渲染卡片 |

真实 CPU 闭环（`real-cpu-closed-loop.json`，R41 12 节点，`native_hf` 模式、无 handler_bindings，worker 子进程）：

| 节点 | 结果 | 证据 |
|---|---|---|
| A1 | SUCCEEDED | batch-1 vs batch-2 等价（`equivalent=true`） |
| A2 | SUCCEEDED | 真实 chrF++ |
| B1 | SUCCEEDED | 4 个 FIT 视图真实准入检查 |
| C_smoke | SUCCEEDED | 真实步数 + checkpoint + 续训验证 |
| C0 / C25 / C50 | SUCCEEDED | 各自真实优化器步（CPU_FIXTURE），3 个不同 adapter，按臂 chrF++ 报告 |
| D1 / D2 | SKIPPED | `d_branch_enabled=false` 策略跳过 |
| C_select | SUCCEEDED | `REGRESSION_RETAIN_J`，C0 只作对照，归因 `SINGLE_VARIABLE` |
| E1 | SUCCEEDED | 确认（无候选，继承决策的负向结论） |
| E2 | SUCCEEDED | `RETAIN_BASELINE`，未采纳任何模型 |
| 经验账本 | — | C_select 事实 `negative_result=true`，运行经验 `has_negative_result=true`，可被下一轮模板检索 |

整轮 33.9 s，10 成功 / 2 策略跳过。`test_02` 证明中断恢复不重跑已提交的真实任务；`test_03` 证明缺 handler 的派发在物化任何运行之前被拒；`test_04` 在真实 C25 adapter 上完成真实的 REGISTER_ADAPTER → MERGE → 回归评测 → QUANTIZE 尝试。

R41 全节点能力覆盖矩阵见 `handler-coverage.json`（10 个节点 `EXECUTED_REAL: run c7ad9a5b…`，D1/D2 `IMPLEMENTED_NOT_EXECUTED`——它们在本次 facts 下被策略跳过）。

## 4. 范围声明

- 闭环里的训练是**真实 CPU 训练**（真实优化器步、真实 checkpoint、真实续训），但模型是 tiny llama 夹具、`evidence_scope=CPU_FIXTURE`：它证明链路真实，**不是** GPU 训练，也**不是**模型质量证据。
- GPU 训练（Hy-MT3 1.8B / 7B）见 `hardware-validation.md`（本轮 BLOCKED）。
