# 增量独立评审（R6 delta-01）

> 评审人：独立增量评审 agent（只读；不编辑仓库、不改 git 状态）。评审对象为增量提交；评审期间仅定向复跑指定测试，不运行浏览器旅程与全量套件（全门禁链由实施方在本机单独运行，见 `regression.md`）。
> 三轮评审原文逐字保存；对第一轮 R-01..R-06、第二轮 R2-01..R2-03、第三轮 R3-01..R3-03 的处置见 `delivery.md` §3。

## 第一轮（评审对象 `ca16226d34a1684c1747319c9cfb49474cd010e4`）

# XMODEL_EXT_V010_R6_DELTA-01_INDEPENDENT_INCREMENT_REVIEW

- **审查对象（increment）**：`ca16226d34a1684c1747319c9cfb49474cd010e4` "feat(r6-delta): close the three P1 gaps from R6 independent acceptance"，单提交。
- **基线（acceptance base）**：`686eb4417c8f0a6955c2ee8fe3bc5e7d768769e9`（tree `4f4c46c`，独立验收 HOLD / ACCEPT_SCOPED 注释 #issuecomment-8114036427）。
- **审查方式**：只读。逐 hunk 阅读 `git diff 686eb44…ca16226`（56 文件，+10130/−167），并从工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`）定向复跑指定测试；`docs/evidence/r6/delta-01/` 下 10 个未跟踪 draft 文档按“诚实性”审查（可能仍在编辑）。

## 总体结论：**ACCEPT_WITH_P2_P3**

三个 P1 都在根因层修复，不是遮盖：P1-02 用全必经子图覆盖预检（`coverage.py`）+ 7 个真实默认 handler（`handlers.py`，全部复用既有 native_hf / 08B / evaluation 组件）+ 派发前 409 门 + 引擎 fail-fast（无 handler 的就绪任务 FAILED，不再无限停等）；P1-01 按 URL 声明的资产类型解析（`sources.py`）、只读元数据 provider 与“显式确认后才传输”的 `AssetAcquirer`，preview 仍零下载；P1-03 把 C0 接为 `comparison_only` control（模板、编译器校验、`decide()` 三层强制）、严格可比门、未知条件上报而非假设相等、嵌套 `training_receipt.budget_digest` 正确读取。未发现 P0/P1。发现 1 个 P2（UI 覆盖摘要文案在占位 handler 场景下措辞失实）和 4 个 P3。

## Findings

| id | 级别 | 领域 | 位置 | 问题 | 为何重要 | 建议修复 |
|---|---|---|---|---|---|---|
| R-01 | P2 | UI 诚实性 | `apps/web/src/executionCoverage.tsx:157-161` | `coverageSummaryText` 在 `startable=true` 时恒输出“执行路径完整：**所有必经节点均有真实 handler**，可派发执行”，即使 `placeholder_nodes` 非空（全部节点绑定 `engineering.*` 时 coverage 也是 READY/startable=true）。 | 与“禁止用 engineering.pass 顶替”的验收红线冲突的措辞：占位 handler 不是真实 handler。当前产品路径不可达（preview/get 固定 `execution_mode="native_hf"`，native 可用集不含占位；占位 READY 只在 `cpu_engineering` 显式绑定派发时产生，而派发成功不渲染 coverage，仅拒绝时渲染非 READY 块），故降为 P2 而非 P1；但任何把 cpu 模式 coverage 接入 UI 的改动都会让这句变成对工程回放的失实宣传。 | `placeholder_nodes.length > 0` 时改述为“工程回放可启动（占位 handler，不代表真实执行）”，并加对应 UI 断言。 |
| R-02 | P3 | UI/journey | `apps/web/src/style.css:3`（`.r6-shell .ant-layout-content{overflow-x:clip}`）、`tests/ui/integration/r6_delta_business_loop_browser.py:680-690` | 390px 溢出的缓解是**裁剪**而非修复：`documentElement.scrollWidth` 恒 ≤390 后，`measure_overflow` 的 offender/ culprit 扫描（以 `scrollWidth>390` 为条件）在 R6 页面上永不触发；真实的内容性溢出元素会被静默裁掉。缓解措施本身是诚实的：作用域仅限 layout content、journey 记录 `contentScrollWidth` 并在超 390 时写入 clip 说明（“scoped hardening for the 2-8px Chromium layout artifact with no offender element”），legacy 页溢出仍以 `tracked_legacy_ui_defects`（P3）如实记录。 | `mobile-390-*-no-overflow` 检查的 detail 只含 `scrollWidth/passes`，不含 `contentScrollWidth`；若未来出现真实 offender（如宽表格），journey 仍报 pass，缺陷只藏在一处 note 里。 | 当 `contentScrollWidth > 390 + 容差（如 8px）` 时让该检查 soft-fail（或至少把 `contentScrollWidth` 放进 check detail），使真实 offender 无法躲在 clip 后面。 |
| R-03 | P3 | 覆盖语义 | `src/xmodel_ext/workflow/coverage.py:184-193,306` | 条件不可判定时（`evaluate_condition` 因缺 fact 抛 `ConditionFactMissing` → `_condition_state` 返回 None），仅经条件边可达的节点被判 `optional` 不阻塞；而引擎 `evaluate_task_gate`（`contracts/template_graph.py:1198-1206`）对缺 fact 是 `WAIT/PENDING/CONDITION_FACT_MISSING`。派发时省略 fact 会让覆盖判 READY、运行后在该节点可见地等待。 | 不是假成功（等待带原因、引擎语义是既有验收行为），但覆盖判定与引擎语义不一致：覆盖认为“本次不需要”，引擎认为“缺 fact 等待”。 | 条件不可判定且节点仅条件可达时，报 `WAITING_RESOURCE` + `CONDITION_FACT_MISSING` 而非 optional。 |
| R-04 | P3 | 扩展点 | `src/xmodel_ext/workflow/coverage.py:349-355,371-377` | `register_handler_spec` 允许服务端注册 outputs 为空的 REAL 扩展 handler：`lacking_out` 检查被 `spec.outputs` 真值条件跳过，上游消费检查同样因 `pspec.outputs` 为空而放行。 | 一方 handler（catalog 内 9 个）都声明了 outputs，不受影响；仅第三方扩展可绕过 I/O 契约校验。 | REAL spec 强制非空 outputs，或对空 outputs 的 REAL spec 显式降级为“未验证契约”行。 |
| R-05 | P3 | 证据完整性 | `docs/evidence/r6/delta-01/p1-import.md:23`（引 `regression.md`）、`p1-execution-coverage.md:26`（引 `regression.md`）、`p1-import.md:26`（`business-journeys.md` 标“待 D04 回填”） | 两处引用的证据文件在本目录尚不存在（draft 阶段）。 | 终稿回执若仍引用不存在的文件即为不可追溯的 PASS 声明。 | 收尾前补齐 `regression.md` 与 `business-journeys.md`，或把引用改为指向实际归档路径。 |
| R-06 | P3 | 归因分组 | `src/xmodel_ext/workflow/attribution.py:148-166` | `data_composition` 组把 `manifest_digest`（哪份数据池）与 `mobile_fraction/scope/actual_tokens`（池内构成）并为一个实验变量：切换数据集 + 改构成仍会报 `SINGLE_VARIABLE`。设计上可辩护（“数据这条变量”对“训练流程”，`condition_differences` 逐字段保留全部细节，真实闭环中 C0/C25 差异确实逐项落在该组），但结论文本“增量来自数据组成”在此情形下颗粒度偏粗。 | 多侧面合一组是有意取舍；审计细节不丢失。 | 可选：`manifest_digest` 独立成 `data_pool` 子组，或结论文本在字段数 >1 时列出全部差异字段。 |

## 三个 P1 的逐项核实（根因层）

**P1-01 远程资产导入 — 已修复。** `sources.py` 的 `_parse_remote_url(text, kind_hint, asset_type)` 现按 URL 自身声明类型（`/datasets/` 前缀 vs 裸路径）与导入方 `asset_type` 双向核对，`spaces/collections` 显式拒绝，`audit/example` 这类不存在源返回 200 预览 + `REMOTE_NOT_FOUND` + `acquisition.available=False`、acquire 409 `REVISION_UNRESOLVED`（`test_r6_asset_acquisition_real.py::test_real_nonexistent_dataset_is_reported_not_found` 正对验收反例）。取件只在 `confirm is True` 且基于已持久化 preview（`acquisition.py:196-210`），pin 40-hex revision、逐文件 size/LFS sha256/git blob id 校验（`verify_snapshot`）、服务端字节预算、`LOCALIZED ≠ usable`（`result_usable` 由注册表 re-preview 决定）。preview 零下载有断言（`test_r6_asset_acquisition_real.py:99-100`）。注册表从 `remote-cache` 读回时 `_check_approved` 把 cache_roots 并入 allowed 集合（`models/registry/__init__.py:689-696`），approved-root 语义未被放宽。真实 HF 全生命周期与“URL/ID 同一 revision/manifest”由真实网络测试覆盖（本轮未由我复跑，见下）。

**P1-02 执行覆盖与真实 handler — 已修复。** ①“任一匹配即执行”已删：`_06a_plan_dispatch` 现要求每个绑定键精确命中本计划的 node id/capability（未知目标 400），并在物化任何 Run 之前跑 `_06a_execution_coverage`，非 READY 一律 409（`EXECUTION_COVERAGE_INCOMPLETE`/`EXECUTION_WAITING_RESOURCE`），响应体携带逐节点原因+解决方式；refused 派发不产生 DAG run（`test_03` 断言 `dag_run(rid) is None` 且无 GPU 租约）。②`coverage.required_subgraph` 从汇点回溯非条件边构成必经闭包，`startable/plan_startable` 只由该闭包全 READY 决定；条件分支按 facts 判 `POLICY_SKIP_EXPECTED`。③占位不会被算作真实：CPU 工程模式可用集仅 3 个 `engineering.*`，真实能力节点全部 `HANDLER_NOT_AVAILABLE`；显式占位绑定被逐节点标 `engineering_placeholder`+`PLACEHOLDER_HANDLER`（见 R-01 的文案例外）。④不再有 NO_CPU_HANDLER 停等：`engine.py:1015-1027` 改为 `fail_dag_gate_error(code="NO_CPU_HANDLER", origin="handler")` → 任务 FAILED、下游 `UPSTREAM_FAILED` BLOCKED、运行 FAILED、0 GPU 租约（`test_r6_execution_handlers.py::test_ready_task_without_handler_fails_fast_instead_of_parking`）。⑤7 个默认 handler 全部做真实工作（真实准入读行、真实 batch-1/2 生成对比、真实 chrF++、真实优化器步+checkpoint+续训、真实归因选择、真实 REGISTER_ADAPTER→MERGE→回归→QUANTIZE 尝试），失败以带机器码的 `HandlerError` 记录；训练复用注册的 `native_hf.train`（`_run_native` → `_native_dag_handler_factory("native_hf.train")`，服务端门禁全部生效），无重复训练栈。

**P1-03 训练归因 — 已修复。** ①C0 三层不可被采纳：模板 `control: "C0.report"` + `metadata.comparison_only:["C0"]` + 编译器诊断 `COMPARISON_ONLY_IS_CANDIDATE`/`COMPARISON_ONLY_NOT_UPSTREAM`；`decide()` 对 control 出现在候选中直接 `raise ValueError`，`candidates_considered` 只含 C25/C50，真实闭环断言 `winner != "C0"`。②未知条件上报：`_differing_conditions` 对任一侧缺失的训练身份字段记入 `unknown_conditions`，`_causal_strength` 有 unknown 即 `MULTI_VARIABLE_OBSERVATIONAL`；恰一组且无 unknown 才 `SINGLE_VARIABLE`。③`actual_tokens` 归入 `data_composition` 的理由（“同步数不同行”的从变量）成立且有真实闭环支撑（198 vs 190 tokens，见 p1-attribution.md）。④嵌套回执读取正确：外层 `TrainReceipt` 顶层带 `base_digest/manifest_digest/actual_updates/actual_tokens/seed`，`budget_digest` 仅在嵌套 `training_receipt`（`contracts.TrainingReceipt`，`native_hf.py:3166-3176`）；`training_identity` 顶层优先、嵌套兜底（`attribution.py:79-86`），真实闭环据此判得 `SINGLE_VARIABLE`（我在 batch1/batch2 复现通过）。⑤固定的 `manifest_digest:"fit_dataset"` 已被真实 `data_digest` 取代。

## 其余关注点核查结果

- **假本地化（UI）**：`executionCoverage.tsx` 的原因/解决方式逐字来自服务端 coverage 行（`CoverageReason{code,message,resolution}`），UI 不生成任何乐观判断；面板不渲染 `runnable/training_authorized/gpu_allocated`（tsx 测试第 195 行断言 HTML 不含这些词）；409 拒绝体中的 coverage 按本次派发模式展示（`coverageFromErrorBody`）。
- **既有能力回归**：`test_r6_durable_engine_api.py` Case B 由“202 + PAUSED/TASKS_HELD 停等”改为“409 拒绝 + 无 DAG run + `store.run` KeyError”——这是 P1-02 的**预期语义变更**且断言更强；`test_r6_native_execution_integration.py`、contracts 三个测试、dataset/model imports、r41_boundary_replay 的改动全部是**收紧**（新增 C0 边断言、新增 `spaces` 与 `..%2Fescape` 反例、secret guard 覆盖全部内置 handler）。未发现任何弱化断言。`hymt.py/r41_preference.py` 的 float/dtype 规范化是消除契约假失败的修正。
- **重复造轮**：merge/quantize 走既有 08B `CandidateModelService.execute`；训练走注册的 `native_hf.train`（smoke 直接用共享的 `execute_native_hf_attempt`）；评分复用 `evaluation.directional.score/generate_batched`；经验账本经既有 outbox 键（`_quality_signals` 实测读取）。`coverage.py` 与 `engine.py` 内无 R41/Hy-MT3/V100 硬编码（R41 冻结臂策略只存在于 handler 层，按 node scope 键控且可被服务端 `arm_policy`/`r41_settings` 绑定整体替换）。
- **安全**：凭据只从进程 env（HF token 由 huggingface_hub 读取、GitHub 走 `GITHUB_TOKEN/GH_TOKEN`）或服务端内存 callable 进入；持久化 static options 有 `credential/secret/hmac/...` 提示词全拒绝 + callable 拒绝（`fit_credentials` 命中 "credential" 提示）；`safe_repo_rel` 拒绝绝对路径/反斜杠/`..`/控制字符，fetcher 逐路径强制、GitHub 重定向钉死官方主机、release 资产 URL 前缀校验；4173 server 的 SPA 静态服务有 `is_relative_to(dist_dir)` 防穿越且把 GPU/环境探针替换为显式 `AssertionError`；Drive 测试用用户自身 `gdrive:` 远端、env 门控、只写时间戳隔离目录并 purge 验证 `probe_folders_left=[]`；所有 subprocess 均为列表参数（无 shell=True）。未发现伪造 authority 字段：coverage/decision/dispatch 全链 `training_authorized=False`、`auto_promote=False`、`adoption="HUMAN_DECISION_ONLY"`。
- **Fixture 标注**：代码（receipts `evidence_scope="CPU_FIXTURE"`、`candidate_only=True`、`device cpu/float32`）、测试（`test_01` 逐臂断言 `(evidence_scope, execution_device, dtype)==("CPU_FIXTURE","cpu","float32")`、`_fit_rows` 对服务端工程行强制 `fixture=True`+CPU_FIXTURE）、UI（AcquirePanel “training_authorized 恒为 false”）、journey（`REAL_CPU_TRAINING_CPU_FIXTURE_TINY_LLAMA`、`model_quality: FIXTURE_NOT_QUALITY_EVIDENCE`、`honest_loop_outcome: NEGATIVE (winner J@3200, REGRESSION_RETAIN_J)`）、证据文档（“不是 GPU 训练、不是模型质量证据”）与硬件记录（V100 BUSY → V100_1_8B/7B **BLOCKED**、MODEL_QUALITY **NOT_RUN**、不抢占研究队列）全部一致。闭环胜者是 J@3200 的**负结果**如实进入 09A 账本并可检索——没有任何把夹具指标包装成质量证据的句子。
- **证据诚实性抽查**：`real-cpu-closed-loop.json`（run `c7ad9a5b…`，33.9s，三臂 zh-my 0.5388/my-zh 0.0——随机 tiny 模型的真实量级）与 md/narrative、测试断言一致；`real-hf-model-import.json`（9 文件 4,734,064 B 全传、9/9 verified、LFS 3）与 `real-hf-dataset-import.json`（1 parquet 9,192,059 B、73 行）与 `test_r6_asset_acquisition_real.py` 写出的字段一一对应；`external-integrations.json` 中 COMET/LLaMA-Factory = BLOCKED、LLM 生成 = NOT_RUN，md 同步如实分列，无“不可用标 PASS”。

## 实际运行验证（逐条原样结果）

1. `PYTHONPATH=src .venv/Scripts/python.exe D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/run_tests.py tests/workflow/test_r6_execution_coverage.py tests/workflow/test_r6_execution_handlers.py tests/workflow/test_r6_attribution.py tests/api/test_r6_durable_engine_api.py tests/api/test_r6_native_execution_integration.py`
   → `SELECTED modules=7/154 tests=57`；`Ran 57 tests in 58.132s`；`OK`；`RESULT run=57 failures=0 errors=0 skipped=0`；`EXIT=0`
2. `PYTHONPATH=src .venv/Scripts/python.exe D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/run_tests.py tests/api/test_r6_real_cpu_closed_loop_api.py`
   → `Ran 4 tests in 96.820s`；`OK`；`RESULT run=4 failures=0 errors=0 skipped=0`；`EXIT=0`（真实 CPU 训练，含完整 R41 12 节点闭环、中断恢复、缺 handler 拒绝派发、真实 adapter REGISTER/MERGE）
3. `apps/web`: `fnm exec --using=24 -- node node_modules/typescript/bin/tsc --noEmit -p .`
   → 无输出，`EXIT=0`

测试计数与文档声明一致（coverage 17、handlers 5、attribution 13、closed-loop 4）。

## 无法验证（及原因）

- **浏览器 journey（`r6_delta_business_loop_browser.py` J01-J07）与 390px 溢出的实测值**：按审查约束未运行任何 `*_browser.py`（全门禁链在本机并发运行）。我审查了其测量/记录逻辑（offender 扫描、clip note、legacy 缺陷跟踪、`state:"FAIL"` 起步、scope 标签），结论基于代码而非运行结果；`business-journeys.md` 尚未回填。
- **真实网络/外部集成**：`test_r6_asset_acquisition_real.py`（真实 HF）、`DriveRealRoundtripTests`（真实 rclone）、真实 COMET/LLaMA-Factory/LLM 未由我执行；相关 JSON 证据仅核对为“与测试写出的字段结构一致、与 md 声明一致”，无法在本会话复现其数值。
- **全量套件与远程 Woodpecker**：未运行（约束禁止全量）；`regression.md` 尚不存在，全量回归结论暂只有 builder 侧声明。
- **33.9s 单闭环耗时**：我的 batch2 为 4 测试 96.8s（含两个完整闭环+merge），单轮 33.9s 量级合理但未单独复现。

## 无 P0/P1 的明确声明

本次增量审查**未发现任何 P0（假成功/数据丢失/安全）或 P1（复验前必须修复）问题**。三个 P1 均为根因修复并有可复现的定向测试与真实 CPU 闭环支撑；所有对既有测试的修改都是收紧而非放宽；夹具训练在代码、测试、UI、journey、证据文档五个层面一致标注且从不冒充 GPU/正式/质量证据。

**会改变上述结论的事实**：① journey 归档显示 `mobile-390-*` 在 R6 页面出现 `contentScrollWidth` 超出 8px 容差的真实 offender 元素却仍记 pass（R-02 升级）；② 全量套件或远程门禁出现本增量引入的回归（尤其 durable engine / 05C / 07B 租约路径）；③ 最终回执引用的证据文件（`regression.md`、`business-journeys.md`）缺失或其中出现与测试断言不符的 PASS；④ `cpu_engineering` coverage 被接入 UI 而未先修 R-01 文案；⑤ 真实 HF/Drive 复验失败或其 JSON 与 md 出现无法解释的偏差。

## 第二轮（评审对象 `7fcfb95..88a7b49` 共 5 个提交 + 完整证据，2026-12-28）

- **评审人**：独立增量评审 agent（第二轮，只读）。工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`，分支 `task/i106-r6-local`，HEAD `88a7b4916bd5fdd6c0638618c0114069303209bc`（tree `eb562d6`，评审全程未改动，结束后 `git status --porcelain` 仍只有未跟踪的 `docs/evidence/r6/delta-01/`）。逐 hunk 阅读了 `git diff ca16226..88a7b49`（14 文件，+537/−81）与 5 个提交各自的 `git show`；证据目录按终稿逐文件核对；定向复跑指定测试并亲自跑了 2 条浏览器旅程。

## 总体结论：**ACCEPT**（无 P0/P1/P2；3 个新发现均为 P3 观察项）

第一轮 R-01..R-04 全部在根因层修复并有针对性测试；R-05 证据文件已齐且数字可追溯；R-06 在 `delivery.md` §3 如实保留为设计取舍。两个新产品质量修复（受控确认弹窗、05C 保存锁）方向正确：都是收紧门禁，不放松任何既有检查，未发现回归。我自己的复跑（Python 76、tsx 344、tsc、05C 旅程 13/13、业务闭环 135/135）与归档报告一致。

## 第一轮发现逐项复核

| id | 结论 | 证据 |
|---|---|---|
| R-01（P2，占位 handler 被称“真实 handler”） | **FIXED（根因层）** | `apps/web/src/executionCoverage.tsx:170-176` 新增 `coveragePlaceholderSummary`：`startable && placeholder_nodes>0` 时摘要改述为“工程占位 handler（不代表真实执行）/工程回放可启动”，且 alert 降为 warning（`:210`）；`coverageSummaryText:157` 优先采用。新 tsx 断言（`r6-execution-coverage.test.tsx` “placeholder-bound coverage is never summarised as real handlers (PY_REAL)”）：`assert.match(text, /工程占位 handler/)`、`assert.doesNotMatch(text, /真实 handler，可派发/)`、HTML `assert.doesNotMatch(/所有必经节点均有真实 handler/)`，且夹具来自真实 Python coverage（PY_REAL 双端 parity），不是手写 JSON。已跑过，通过。残留小项见 R2-03（mixed 情形文案无测试）。 |
| R-02（P3，clip 掩盖真实溢出） | **FIXED（测量层，两条旅程都改）** | 业务闭环 `measure_overflow`（`r6_delta_business_loop_browser.py:616-662`）与 10D `MEASURE_AND_SCAN_JS`/`assert_mobile_no_overflow`（`r6_10d_browser.py:616-710`）：每次记录 `contentScrollWidth`，`>398` 即 FAIL；`.r6-shell .ant-layout-content` 自身的 clip 不再算合法裁剪祖先；spilling 盒列出伸出后代的叶子元素；都查不出时做子树二分（逐个 `display:none` 后重测 `content.scrollWidth`，深度 16）。10D 的 entries sweep 也记录并检查 `contentScrollWidth`。该度量的残余风险我逐一推演过：伪元素会进 `contentScrollWidth` 并由二分归因到宿主元素；transform 参与 Chromium 的 scrollable overflow 与 getBoundingClientRect，可测；fixed 定位元素不参与滚动范围、且只有超阈值才触发扫描，理论上可漏（本应用未见）；`overflow:hidden` 的内层盒按“合法裁剪”放行（与内层滚动容器同等对待）；≤8px 的真实 offender 按容差放行。结论：对一条 P3 级跟踪度量，残余风险可接受，但见 R2-02 的书面确认。06B 根因声明成立：token = `/runs/`(6) + 32 hex + `/tasks/`(7) = 45 字符，Chromium 在 `/`+数字/字母间无断行机会，实测盒宽 324/内容宽 375 > 栏宽；`overflow-wrap:anywhere`（`RunWorkbench.tsx:2882`）消灭整个“不可断记号”类。 |
| R-03（P3，覆盖判定与引擎 WAIT 语义不一致） | **FIXED（根因层）** | `coverage.py:184-198` `_condition_state` 改为返回 `(state, missing_facts)`，捕获 `ConditionFactMissing`（`contracts/template_graph.py:849,984` 确认缺 fact 抛此异常）；`:316` `expected="UNDECIDED"`；`:417-422` 报 `CONDITION_FACT_MISSING`（含 facts 与解决方式）；`require_decidable_conditions=True` 时 `:423-424` 置 `WAITING_RESOURCE` 且 `:432` 不再因 optional 跳过累计。派发门 `service.py:_06a_execution_coverage:3549` 传 `True`，预览 `_05c_coverage` 保持 `False`（informational）。与引擎语义对齐核实：`evaluate_task_gate`（`template_graph.py:1198-1206`）对缺 fact 返回 `WAIT/PENDING/CONDITION_FACT_MISSING`，引擎只等待不跳过（`engine.py:1092` park 原因同码）。新 Python 测试 `test_undecidable_condition_is_informational_at_preview_but_blocks_dispatch` 断言：preview READY、gate WAITING_RESOURCE、`plan_startable=False`、提供 fact 后 READY。已跑过，通过。 |
| R-04（P3，REAL 扩展 handler 可空 outputs） | **FIXED（根因层）** | `coverage.py:128-129`：`register_handler_spec` 在写入 catalog **之前**拒绝 `kind==REAL && !outputs`（I/O 契约不可校验即拒绝）；新测试 `test_real_handler_spec_must_declare_outputs` 断言 ValueError 且 `custom.noout` 未入 `HANDLER_CATALOG`。9 个内置 REAL spec 全部声明 outputs（逐一核对 `coverage.py:75-94`），注册路径不破裂。已跑过，通过。 |
| R-05（P3，引用的证据文件缺失） | **FIXED** | `regression.md`、`business-journeys.md` 已存在；`p1-import.md:23,26,27`、`p1-execution-coverage.md` 的引用全部指向实际文件。数字抽查全部可追溯：tree SHA `eb562d6…`/`4f4c46c…`（`git rev-parse` 核对一致）；业务闭环 135 项 = 逐旅程计数（`business-journeys-report.json` `journey_counts` 与 md 表逐项相等）；10D 83/83、“7 个 390 页面” = 归档报告中 7 个 `*-scrollWidth-le-390` 标签 + 6 项 entries sweep，`contentScrollWidth` 出现 14 处全部 390；371 次 API 调用、0 mock/0 付费/0 5xx、`tracked_legacy_ui_defects=[]` 均在报告中原样可查；`gate-chain-summary-delta-01.txt` 的 29 行与 `regression.md` 表逐条一致。唯一 nuance 见 R2-01。 |
| R-06（P3，归因分组设计取舍） | **FIXED（如实记录）** | `delivery.md` §3 末行明确“未修复、如实保留的观察项：R-06（`data_composition` 把 `manifest_digest` 与构成参数并为一组，设计取舍，细节在 `condition_differences` 里不丢失）”。诚实，无需改码。 |

## 新发现

| id | 级别 | 领域 | 位置 | 问题 | 为何重要 | 建议修复 |
|---|---|---|---|---|---|---|
| R2-01 | P3 | 证据溯源 | `docs/evidence/r6/delta-01/regression.md:49`、`_tmp/delta-01/gate/10d-verify1..5` | “修复后连续 5 次运行全部 390” 的 5 次验证（01:35–01:44）运行于 HEAD=`1fc88af`、`dirty=6` 的**未提交工作树**（40d946f 于 01:47 提交；`git rev-parse 1fc88af^{tree}` = verify 记录的 tree `32d0be0b`，即链脚本记录的是 HEAD 的 tree，无法从 git 侧证明工作树内容）。修复代码在**已提交 SHA** 上的直接证据是 final-4（head=40d946f）与 final-5（head=88a7b49）各一次 10D PASS 83/83，且归档报告（head=88a7b49）含新字段 `contentScrollWidth` 全 390。 | “5×green”声称与运行记录的对应关系不是字面成立的；若不知情会误读为“提交后连跑 5 次”。 | 无需重跑；建议在 `regression.md:49` 补一句“5 次为提交前工作树验证，提交后由 final-4/final-5 各一次复验”，使叙述与日志严格一致。 |
| R2-02 | P3 | UI 测试缺口 | `apps/web/src/acquisition/AcquirePanel.tsx:199-218,245` | 受控确认 Modal 无任何 tsx 级测试（`tests/ui/**.test.tsx` 中 grep 不到 `AcquireSection/acquire-button/acquire-confirm`）：open/close、`submitting` 期间取消被拒、`overBudget` 时按钮与 OK 键 disabled，都只有 J01R 浏览器旅程覆盖；而 `overBudget` 路径旅程未走到（4.7MB 资产在预算内），服务端预算拒绝只有 API 级测试。本次 Modal.confirm 静默失效正是“无单元测试 + 旅程缺失”叠加的结果。 | 防回归依赖整条门禁链里的业务闭环旅程；`pnpm test` 单独跑时该组件零覆盖。 | 补一个 tsx 测试：正常 + `within_budget:false` 两个夹具，断言按钮 disabled、modal 打开、OK disabled、`submitting` 时 onCancel 不关闭。 |
| R2-03 | P3 | 文案/打磨 | `src/xmodel_ext/workflow/coverage.py:197-198`、`apps/web/src/executionCoverage.tsx:170-176` | (a) 条件**畸形**（非缺 fact 的 ContractError 等）时 `_condition_state` 返回 `missing_facts=["?"]`，预览/派发都会产出“缺少事实 ？…提供 fact ?”这种无意义的 fact 名（行为本身是收紧：畸形条件派发现在被 WAITING_RESOURCE 拦下，可接受）；(b) `coveragePlaceholderSummary` 的 mixed 分支（占位+真实混合，`real>0` 文案）没有任何测试触及（PY_REAL 夹具只覆盖全占位）。 | 用户可见文案出现字面 "？"；mixed 文案无回归保护。 | (a) 对畸形条件返回独立 issue 码（如 `CONDITION_MALFORMED`）或复用既有契约错误文案；(b) tsx 测试加一个 mixed 夹具。 |

## 两个产品质量修复的逐项核实（1fc88af / 40d946f）

**AcquirePanel 受控 Modal —— 修复成立，无回归。** `open` 由 `confirmOpen` state 控制（`:199`）；请求只在用户点击 OK 后由 `onConfirmOk` → `submitAcquire()` 发出（client 层 `acquisition/client.ts:32,86` 强制 `confirm:true`，未确认无请求路径）；`submitting` 期间 OK 键 `loading`、取消/ESC/遮罩关闭全部被 `if (!submitting)` 拦住（`:216`）；预算阻塞双保险：入口按钮 `disabled={overBudget}`（`:245`）+ OK `disabled/danger`（`:214`），预算文案与边界声明原样保留；无乐观状态、无客户端持久化（记录状态全部来自服务端轮询）；testid `acquire-confirm`/`acquire-confirm-ok`/`acquire-confirm-cancel` 可被旅程点击；`submitAcquire` 失败时 `.then` 不执行、Modal 保持打开、错误经 `actionError` 呈现——与旧版吞异常模式一致，非回归。**数据集页覆盖确认：是**——`datasets/DatasetsPage.tsx:405` 与 `models/ModelsPage.tsx:103` 用的是同一个 `AcquireSection`（`testIdPrefix` 分别为 `datasets-acquire`/`models-acquire`），修复同时覆盖两页。

**CandidateModelsPanel 换行按钮 —— 无回归。** testid `open-official-model-detail` 未变，`r6_08b_browser.py:733` 仍按 testid 点击（final-5 上 92/92，log 原样：`BROWSER_SUMMARY {"checks_total": 92, "checks_passed": 92, "checks_failed": 0}`）；1280 宽下标签本就短于栏宽，`whiteSpace:normal + maxWidth:100%` 只在窄栏生效。

**RunPreflight 保存锁 —— 无死锁、两条确认路径都已封死，合法流不受影响。** `save()`（`RunPreflight.tsx:1735-1783`）：入口 `state.busy !== null` 即拒；`save/start`（busy="save"）→ `finally` 无条件 `save/end`（disposed 除外）。死锁逐一排查：所有会 bump epoch 的 reducer 路径（`touchPlanInputs:1147`、`credential/set:1279`、`credential/clear:1287`、`reset/project:1293` 全量重置）都同时把 `busy` 置 null，故 `save/end` 因 epoch 失配变 no-op 时锁已被释放；保存成功路径内部 dispatch 的 `preview/success`（`:1767-1771`，带 `next.epoch`）本身置 `busy:null`，随后 `save/end` 保持 null；保存失败路径 `save/end` 释放。复选框路径：`runConfirm:1635` 的 `busy !== null` 早于任何 dispatch 直接 return false——这正是测试断言“忽略的确认不得释放保存锁”的原因；`actions.confirm()` 走同一 `runConfirm`。两条路径都不可能再对未保存计划发 `/confirm`。LIVE HTTP 测试（Part B，`r6-plan-workbench-05c.test.tsx:445-560`）仍完整覆盖 preview→404 负例→save（带 `preview_digest`）→checkbox 确认→submit，以及第二轮 preview→save→`actions.confirm()`→submit，且本轮实测通过。凭证重绑/项目切换在途保存：epoch bump 或全量重置，锁释放且 `isPreflightCurrent` 拦下陈旧响应。TEST DOUBLE 测试（`:217-286`）逐项断言锁行为，已实测通过。

**RunWorkbench 加载行 —— 无副作用。** `overflowWrap:"anywhere"` 只加在 `dag-task-loading` 瞬态行（`RunWorkbench.tsx:2882`）；不改变布局盒模型的其他属性，10D/06B/业务闭环全部 390 度量为实测佐证。

## Journey / 测试诚实性

- **J01R**：不可能在无真实传输/无真实弹窗的情况下通过——1280 路径要求 `acquire-confirm` testid 真实出现后点击 OK，`expect_response` 捕获 202、逐文件 `integrity.verified`、commit `REGISTERED`+`bytes_verified`；NOT_RUN 闸门可达且诚实（preview 不达 `REMOTE_METADATA_ONLY/acquisition.available` 时写入 `not_run_steps` 并携带实际响应，返回 None，不计 PASS）。**@390 already-localized 不是同义反复**：它真实断言 ①请求监听器计数 `POST /imports/acquire == 0`、②`models-acquire-unavailable` 含“无需获取”、③无获取按钮、④commit 经真实 HTTP 返回 `REGISTERED/bytes_verified` 且 id+revision 与 1280 pass 幂等——服务端仍做真实缓存登记工作。我本轮亲跑复现了这 2/2。390 的异常路径走 `soft_check(..., False, ...)` 显式记 FAIL，无静默吞没。
- **10D**：裁剪后的真实溢出现在硬 FAIL（`scrollWidth>390` 或 `contentScrollWidth>398` 都触发 FAIL + 元素清单 + 二分），且 legacy 页例外仍以 `tracked_legacy_ui_defects` 记录（本轮未复现 → 空数组，`business-journeys.md` §4 如实写“未复现、仍跟踪、出现记 P3 不静默通过”）。5×-green 可溯源到 `gate/10d-verify1..5`（5 份 `gate-chain-summary.txt` 均 `10d exit=0`、log 尾 `{"state": "PASS", "checks": 83, "passed": 83}`）——但见 R2-01 的运行时点 nuance。
- **r45 tearDown**：`svc.close()` 是本仓既有模式（`test_r6_durable_engine_api.py:98` 等至少 10 个 API 测试文件同款；`service.py:96-99` = 停 run supervisor + 关 eval store）。setUp 每测试新建 `ApplicationService`，tearDown 关闭不影响测试体断言；修复后 shard-2 在链上连续两次 435/435。无行为变化。
- **第一轮关注面复扫（仅限 4 个提交触及处）**：无假可执行状态（确认弹窗修复反而补上了“显式确认才传输”的真实 UI 路径）；无假本地化（覆盖摘要文案改述仍逐字来自服务端行）；归因/夹具标注/重复构建未被本轮触及，原核结论不变；安全面无新增（testid、CSS wrap、reducer 锁均无攻击面；预算阻塞、显式确认、request_key 语义全部保留）；证据诚实——四个产品缺陷（弹窗不渲染=本增量自引入自修复 P1、08B 407px、05C 竞态 P2、06B 408-410px）与 390 溢出章节在 `business-journeys.md` §3-§4 / `delivery.md` §3 / `regression.md` §3 三处交叉一致，且明确区分“本增量引入”与“验收基线已有”，中断的 final-5 首段链（外部终止、无法证实归因）如实记录并不计入结论。

## 实际运行验证（逐条原样结果）

1. `cd D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3 && PYTHONPATH=src .venv/Scripts/python.exe D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/run_tests.py tests/workflow/test_r6_execution_coverage.py tests/workflow/test_r6_execution_handlers.py tests/workflow/test_r6_attribution.py tests/api/test_r6_durable_engine_api.py tests/api/test_r6_real_cpu_closed_loop_api.py tests/data/test_r6_asset_acquisition.py tests/api/test_r45_six_direction_api.py`
   → `SELECTED modules=9/154 tests=76 filters=[…]`；`Ran 76 tests in 157.011s`；`OK`；`RESULT run=76 failures=0 errors=0 skipped=0`；`EXIT=0`
2. `cd apps/web && pnpm test` → `ℹ tests 344`、`ℹ pass 344`、`ℹ fail 0`、`EXIT=0`；其中新测试均实际运行：`✔ placeholder-bound coverage is never summarised as real handlers (PY_REAL)`、`✔ save() locks the confirm gate while POST /plans is in flight (TEST DOUBLE: deferred savePlan)`
3. `pnpm exec tsc --noEmit -p .` → 无输出，`EXIT=0`
4. `.venv/Scripts/python.exe D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/gate_chain.py --label review-r2-plan --only plan` → `03:25:59 plan exit=0 11.5s`、`DONE failed_steps= []`；log 尾 `{"state": "PASS", "checks": 13, "output": …\journeys\plan}`（自带 4173 服务、全新状态目录）
5. 业务闭环一次（链上构建的 dist，`--skip-build`，真实网络取 4.7MB HF 资产）：`EXIT=0`，`{"state": "PASS", "checks": 135, "passed": 135, "failed": 0, "evidence": …\review\business-loop-r2}`。与归档 `business-journeys-report.json` 对比：`git_head` 均 `88a7b49`；逐旅程计数完全一致（J01R@1280 5/5、J01R@390 2/2，其余同）；15 个 390 度量标签 doc/content 全 390（逐项相等）；0 page error / 0 非预期 console / 0 请求失败 / 0 5xx / 0 mock / 0 付费；`honest_loop_outcome` 同为 winner `J@3200` / `NO_GAIN_RETAIN_J`（归因到 `HUMAN_DECISION_ONLY`）；唯一差异 API 调用 371→375（运行间正常波动）。

## 无法验证（及原因）

- **GPU 训练（V100 1.8B/7B）**：任何人未验证。`hardware-validation.md` 记录 4 次只读探测全程被 `mt44` 研究租约占用，BLOCKED，未抢占。**正式 FIT 准入**（BLOCKED，测试凭证）、**真实 COMET / LLM 对话生成 / teacher / LLaMA-Factory**（BLOCKED/NOT_RUN）、**模型质量**（NOT_RUN，两份报告 `model_quality` 均为 `FIXTURE_NOT_QUALITY_EVIDENCE`）、远程 Woodpecker（NOT_RUN）同样未验证。核对过 `delivery.md` §2/§4、`acceptance-delta.md` §5：**没有任何文档把上述项声明为完成**，分列结论如实写“实机未通过/BLOCKED、模型质量未评估/无任何提升声明”。
- 我按约束未运行：Python 全量 1579、其余 16 条旅程、真实 HF/Drive 复验（仅核对其 JSON 字段与 md/测试声明一致）、远端主机上的任何操作。
- 5 次 10D 验证运行所用的未提交工作树内容无法从 git 侧逐字节复原（R2-01）。

## P0/P1 明确声明

本轮复审**未发现任何 P0（假成功/数据丢失/安全）或 P1（复验前必须修复）问题**，也未发现 P2。三个新发现全部为 P3（1 个证据叙述 nuance、2 个测试/打磨缺口），不阻塞再验收。

**会改变上述结论的事实**：① AcquirePanel 受控 Modal 在无旅程运行的场景下再 silently 失效且无 tsx 测试拦截（R2-02 升级）；② 提交后连续多次 10D/业务闭环运行重现 >398px 的真实 offender（R-02 度量失效）；③ `require_decidable_conditions` 在 facts 已提供的合法派发流上误拒（本轮 targeted 测试与全量链均未见）；④ 归档报告与 md 声明出现无法追溯的数字（本轮未发现）；⑤ V100 空闲后 GPU 有界真跑失败或其记录与 `hardware-validation.md` 恢复条款不符。

## 第三轮（评审对象 `10dd831`、`183aec5` 两个 test 提交 + 终稿证据，2026-12-28）

### 总体结论：**ACCEPT**（无 P0/P1/P2；3 个新 P3 观察项 R3-01..R3-03，均不阻塞）

仓库状态核验：`git status --porcelain` 仅 `?? docs/evidence/r6/delta-01/`，HEAD=`183aec5c29442a0f06b8b06a269dc665cb0c03d8`，`git rev-parse HEAD^{tree}` = `2d3721b86c0dc2027394628504f5a2caf26e68f5`，与 delivery.md 的 TESTED_SHA/TESTED_TREE 一致。本轮评审全程只读，未改动仓库任何文件。

### 两个提交的逐项审查

**`183aec5`（tests/api/test_r6_10d_cpu_journey_api.py，+16/-2）**：diff 只做一件事——把 `worker-process.json` 的读取从 “等待 COMPLETE 之后” 移到 “202 派发返回后立即轮询（50ms 间隔、15s 上限）”，并对 `FileNotFoundError`/`JSONDecodeError`（半写/已被 reap）重试。**断言清单逐条未动**：`proc_info["pid"] != os.getpid()`（隔离子进程真的执行）、COMPLETE 后 `assertFalse(service_mod._pid_alive(...))`（子进程退出）、`assertFalse(proc_path.exists())`（supervisor 收尾删除文件）、tasks/stages/receipts/09A Experience 断言全部原样。测试含义不减反增：文件“出现过且后来消失”现在都被显式证明，且“从未出现”会带明确消息失败而不是抛裸 FileNotFoundError。残余竞态推演过：若整个子进程生命周期在首个 50ms 轮询前完成，测试会大声失败（语义与旧 FileNotFoundError 相同，不是静默弱化），而两阶段真实 CPU 闭环在 202 后 50ms 内跑完不现实。**不弱化任何断言，接受。** 失败声称核实：final-6 shard-2 日志第 285-298 行正是 `test_01_empty_db_preview_pin_confirm_hold_dispatch_complete_and_09a` 第 536 行 `proc_info = json.loads(proc_path.read_text(...))` 抛 `FileNotFoundError: ...\runs\c8f9bf8034ca8a8b895e2053bcbb15e9\worker-process.json`，与提交消息严格对应；“Python 源码与 final-5 完全相同”核实：`git diff 88a7b49 10dd831 --stat` 仅 AcquirePanel.tsx +7/-2 与新 tsx 测试 108 行，Python 零改动。

**`10dd831`（AcquirePanel.tsx +7/-2、新测试文件 108 行）**：代码 diff 是纯 JSX 搬迁——`overBudget && <Alert>` 从 `confirmContent`（Modal 内）提出为 `budgetBlock`，渲染在区块内按钮上方。预算内流程行为保持：`overBudget` 为 false 时该表达式前后都渲染 null，区块与弹窗内容逐字节等价；无新 state、无新请求、无任何客户端持久化。超预算流程严格变好：入口按钮 `disabled` 保持（弹窗本就打不开），OK 键 `danger+disabled` 保持（该状态不可达，属一致性的死代码），用户从“只有禁用按钮”变为“能看到超预算原因与运维调高预算的指引”。弹窗内不再重复显示预算块——那是打不开的状态，无损失。

**新测试文件诚实性**：头注释逐条与 6 个测试对得上（静态 Modal 守卫 / 关闭时不渲染 / 超预算按钮禁用+预算块 / 预算内清单与边界文案 / ALREADY_LOCAL 无需获取 / datasets 前缀），并如实声明“仓库无 DOM 测试环境、锁文件冻结，open→OK→cancel 交互流程仍由 J01R 真浏览器覆盖”。`buttonDisabled` 辅助函数检查 SSR 序列化里按钮开标签的 `disabled` 属性，`aria-disabled`/`data-disabled` 不会误匹配。单跑该文件 6/6 通过。交互路径我另跑了业务闭环旅程复核：`J01R-1280-confirm-modal-states-files-and-size`、`acquire-202-ACQUIRING`、`LOCALIZED-integrity-verified` 全部 PASS（见下），即弹窗在真实浏览器里点击→确认→登记仍然走通。

### 第二轮发现处置复核

| 发现 | 处置 | 证据 |
|---|---|---|
| R2-01（P3，5× 10D 验证的提交时点叙述） | **DISPOSITION_CORRECT** | `regression.md:49`（（定位）行）现含逐字建议的补正：“修复后的 5 次连续验证（01:35–01:44）运行于提交前的工作树（HEAD 仍为 `1fc88af`，改动未提交——第二轮评审 R2-01 指出），提交后的直接复验来自门禁链 final-4（`40d946f`）、final-5（`88a7b49`）各一次 10D PASS 83/83，归档报告的 7 个 390 内容宽度全部 390”。`business-journeys.md` §3 仍保留短句“修复后连续 5 次运行（每次 83 项检查）”，该句只陈述测量结果、不断言提交身份，权威叙述在 regression.md——可接受，不另立 finding |
| R2-02（P3，受控确认 Modal 无 tsx 测试） | **DISPOSITION_CORRECT** | `10dd831` 新增恰好 6 项 SSR 测试并单跑全绿；交付范围如实窄于我建议的交互断言（open/OK/cancel、submitting 期间取消被拒仍只有 J01R 覆盖）——但测试头注释与 delivery.md §3 都明说了这一点，无夸大。补测试暴露的超预算说明不可见问题同提交修复（上面已核），弹窗 OK 禁用保持。我的业务闭环复跑证实 J01R 交互链仍绿 |
| R2-03（P3，畸形条件 "?" fact 名；mixed 文案无测试） | **DISPOSITION_CORRECT** | 如实声明为未修复的保留观察项：`src/xmodel_ext/workflow/coverage.py` `_condition_state` 的 `except (ContractError, ...): return None, ["?"]` 原样未动；`git diff 88a7b49 HEAD -- src/xmodel_ext/workflow/coverage.py apps/web/src/executionCoverage.tsx` 为空；delivery.md §3 末段照实记录，未声称修复 |

### 新发现

| # | 级别 | 位置 | 问题 | 为什么重要 | 建议 |
|---|---|---|---|---|---|
| R3-01 | P3 | `tests/ui/integration/r6-asset-acquisition-ui.test.tsx:63` | 静态 Modal 守卫的正则 `\bModal\s*\.\s*(confirm|info|error|warning|success)\s*\(` 只覆盖 `Modal.*`；antd 其余同类静态命令式 API（`message.*`、`notification.*`）、`Popconfirm` 之外的绕过写法（`import modal from "antd/es/modal"` 后小写调用、别名导入）不在守卫内 | 今天**不构成实际风险**：我 grep 过 `apps/web/src` 全部 .ts/.tsx，`message.*`/`notification.*`/`Popconfirm`/`antd/es/modal`/`useModal` 零命中，应用只用受控 `<Modal>`（AcquirePanel 一处）；测试名与头注释也只声明 "static Modal methods"，不算夸大。但该守卫的防腐价值取决于未来改动者是否恰好绕这种写法，静默失效正是本轮修过的缺陷类别 | 正则扩为同时匹配 `\b(message|notification)\s*\.\s*(open|info|success|error|warning|loading)\s*\(`，并在 lint/约定里禁止 `antd/es/modal` 直连导入；一行改动即可 |
| R3-02 | P3 | `docs/evidence/r6/delta-01/regression.md:52`（final-6 行括号） | “（提交前该模块连续 2 次 13/13）”**在归档中不可溯源**：我在 `D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/` 全树（含 gate/10d-hunt1..3、10d-trial1..6、py-1、review、evidence）grep `R6TenDCpuJourneyApiTests|test_r6_10d_cpu_journey`，唯一命中是 final-6 的 shard-2 日志；更广 `_tmp` 树只有本增量之前的旧产物，没有这两次运行的日志 | 修复本身不依赖该声称（final-7 shard-2 发现该模块 13 项且 435/0/0 全绿；我另单跑模块 13/13），但按 R2-01 的同类溯源标准，门禁历史里的数字声称应可追溯到归档 | 删掉该括号，或改注“控制台运行、未归档”；此类支持性声称今后要么归档要么不写 |
| R3-03 | P3 | `docs/evidence/r6/delta-01/regression.md:21`（§2 09B 行） | “报告 git head `88a7b49`”**已过期**：final-7 的 09B 产物 `D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/journeys/09b-summary.json`（mtime 04:34，与链 04:33:31–04:34:49 步骤吻合）记录 `git.head_sha = 183aec5c…`、70/70 PASS、`mock_routes_used=False` | 这是 §2 数字抽查中唯一对不上的引用（其余行核对全部一致，见下）；结果是真绿（head 已是候选），只是引用头写成了 final-5 时代的值，属陈旧而非虚报 | 该行改为 `183aec5` 或删去括注；§2 其余行无此问题 |

### 实际运行验证（逐条原样结果）

- `git status --porcelain=v1 -b` → `## task/i106-r6-local...origin/task/i106-r6-local [ahead 8]` / `?? docs/evidence/r6/delta-01/`；`git rev-parse HEAD` → `183aec5c29442a0f06b8b06a269dc665cb0c03d8`；`git rev-parse HEAD^{tree}` → `2d3721b86c0dc2027394628504f5a2caf26e68f5`
- `cd apps/web && pnpm test` → `ℹ tests 350` / `ℹ pass 350` / `ℹ fail 0`（与 regression.md §2 的 350/350 一致；335+8+1+6=350 算术核对成立）
- `pnpm exec tsc --noEmit -p .` → 无输出，`tsc exit=0`
- `pnpm exec tsx --test ../../tests/ui/integration/r6-asset-acquisition-ui.test.tsx` → 6 项全 ✔，`ℹ tests 6` / `ℹ pass 6` / `ℹ fail 0`
- `PYTHONPATH=src PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m unittest tests/api/test_r6_10d_cpu_journey_api -v`（单模块，非全量）→ `Ran 13 tests in 126.815s` / `OK`
- 业务闭环旅程复跑（链构建产物，`dist/index.html` SHA-256 `0c939e01b59739beae5e2dd0a84c160cc50fedcbd22ab2431616f9c6cad63e1b` 与归档报告 `dist_index_sha256` 一致）：`PYTHONPATH=src PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe tests/ui/integration/r6_delta_business_loop_browser.py --evidence D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/review/business-loop-r3 --dist D:/xDev/_tmp/xModel-Ext-i106-r6-k3/delta-01/dist --skip-build` → 末行 `{"state": "PASS", "checks": 135, "passed": 135, "failed": 0, "evidence": "D:\\xDev\\_tmp\\xModel-Ext-i106-r6-k3\\delta-01\\review\\business-loop-r3"}`；复跑报告 `git_head=183aec5…`、`mocks=0`、`paid_api_calls=0`、`tracked_legacy_ui_defects=[]`、J01R 7 项检查全 PASS（API 调用 376 次，与终稿 379 的差异属网络抖动，md 未引用复跑值）
- final-7 分片日志尾行：`RESULT run=394 failures=0 errors=0 skipped=2`、`run=357 ... skipped=2`、`run=435 ... skipped=0`、`run=393 ... skipped=0`（合计 1579/0/0/4，与 §2 一致）；`web-test.log` → `ℹ tests 350` / `pass 350` / `fail 0`；`10d.log` 尾行 `{"state": "PASS", "checks": 83, "passed": 83, ...}`；`business-loop.log` 尾行 `{"state": "PASS", "checks": 135, "passed": 135, "failed": 0, ...}`
- 证据刷新核验：`docs/evidence/r6/delta-01/gate-chain-summary-delta-01.txt` 与 `gate/final-7/gate-chain-summary.txt` **逐字节相同**（label `final-7`、`head=183aec5c…`、`tree=2d3721b8…`、28 步 04:22:15–04:51:20 全部 `exit=0`、`failed_steps=[]`）；`business-journeys-report.json` 与 final-7 输出 `journeys/business-loop/report.json` **SHA-256 相同**，`10D-browser-report-delta-01.json` 与 `journeys/10d/10D-browser-report.json` **SHA-256 相同**，两者 `git_head` 均为 `183aec5c…`
- 终稿数字抽查全部对上：135 = checks 列表逐项计数（1280 共 75、390 共 30、横切 30）全 PASS；`network_api_calls_count=379`、`mocks=0`、`paid_api_calls=0`、`http_5xx_all=[]`、`tracked_legacy_ui_defects=[]`；390 溢出度量 15 个页面状态 16 次测量 `scrollWidth`/`contentScrollWidth` 全 390；10D 83/83、7 项检查 detail + 6 项 entries_sweep 的 `contentScrollWidth` 全 390；§2 各旅程计数 61/61、21、70/70、44、34、29、83、23、25/28、100、18、654、27、8、13、9、92 逐一与 final-7 日志/报告核对一致（唯一例外见 R3-03 的 head 引注）

### 无法验证（及原因）

- “提交前该模块连续 2 次 13/13”（R3-02）：无归档日志可查。
- Python 全量 1579 与其余 16 条旅程未由我重跑（按约束）：依据是 final-7 单进程链日志 28 步全 `exit=0`、四个分片 RESULT 行、以及 10D/业务闭环两份归档报告与 final-7 输出逐字节相同；03A/09C 系报告不含 git head 字段，其“确为 final-7 所产”依赖链日志退出码与 mtime。
- final-5 中途外部终止的归因（第二轮已记“无法证实”）：本轮无新证据，维持原叙述。

### P0/P1 明确声明

**无 P0、无 P1、无 P2。** `183aec5` 与 `10dd831` 两个提交均不引入产品代码风险（一个纯测试时序修正且断言不减，一个纯 JSX 搬迁且预算内渲染等价）；证据编辑的三处 P3（守卫覆盖面、两处陈旧/未归档引注）都不影响任何 PASS 结论的可追溯主体。候选 `183aec5` 的门禁链（final-7）我已按可核对的数字逐项复核，并独立复跑了前端 350、类型检查、10D API 单模块与业务闭环旅程，全绿。
