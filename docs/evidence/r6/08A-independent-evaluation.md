# R6 08A 独立评测和选优 — 实现与验证证据

## 范围与合同

- 任务卡：`docs/implementation/0.1.0/R6/L3.md` §08A，`dag.json` node `08A`（depends_on `06B, 04C, 02B`，`review: required`，DAG 资源标签 `GPU`）。
- 接口：`modelRefs + protocol -> Scorecards + Decision`。
- 落点与文件：
  - `src/xmodel_ext/evaluation/directional.py`：`score()` 向后兼容可选扩展（`extended`/`comet_scores`/`comet_info`/`run_timing`；不传时报告字节级保持旧 schema-1 结构），新增 `generate_batched` 与 `check_batch_equivalence`。
  - `src/xmodel_ext/evaluation/data_evolution.py`：新增 `select_data_evolution_models` 桥接到同一共享评测/选优逻辑；原 `compare_data_arms` 与既有测试未改。
  - `src/xmodel_ext/evaluation/independent.py`（新增）：纯函数 `evaluate_model_refs`、共享状态服务 `IndependentEvaluationService`、`get_independent_evaluation_service(app_service)` 单例工厂、`verify_scorecard_digest`、场景预设与能力描述。
  - `src/xmodel_ext/api/__init__.py`：仅追加 `IndependentEvalCompareInput` 与 5 条路由（0 行删除，追加 hunk）。
  - `apps/web/src/QualityPanel.tsx`：保留原 `QualityPanel` 规则筛选组件与 props 不变（除 import 行扩展外组件体 0 改动），追加 `IndependentEvaluationPanel`、HTTP client 与纯辅助函数。
  - `apps/web/src/ToolWorkspace.tsx`：仅追加 3 行（import、legacy `models` 页跳转链接、`page==="evaluation"` 挂载 `<IndependentEvaluationPanel>`），0 行删除。
  - 未修改：`RunWorkbench.tsx`、`state.py`、`training/config.py`、`native_hf.py`、`llama_factory.py`、`App.tsx`、`ModelsPage.tsx`、`api.ts`、`protocol.py`、`lab.py`。（共享工作树中这些部分文件存在其他并发代理的改动/未跟踪文件；本次会话首次 `git status` 时已记录 `config.py`/`state.py` 等为他人预先修改，本代理从未写入它们。）
  - 未执行 `git commit`、`git push` 或 GitHub Issue/PR 状态写入（遵守「不要提交」）。

## 已核读的依赖与输入证据

- **04C 证据**：`docs/evidence/r6/04-methods-config-evaluation.md`（core `ac07aece`、integration `ecf6f2d`）+ 源码 `protocol.py` / `lab.py` / `templates`：
  - 复用 04C 原语而不改其语义：`ProtocolDigest`、`compile_protocol`、`score(..., ProtocolDigest)`、`scorecard_for`、`compare_with_protocol`（`lab.py`）、`protocol_comparability`、`decide_pair_from_summaries`、`rank_candidates`、`resolve_batch_size`（`protocol.py` 明示 08A hook）、`human_adoption_decision`（04C 门禁：非 `IMPROVED` 或 `gate.passed=False` 不可 ADOPT_CANDIDATE）。
  - 已保存协议存于 `EvaluationProtocolStore`；08A 支持 `protocol_digest` hex64、`{protocol_id, revision}`、带 `specification` 的对象或 inline `EvalMethod + SelectionPolicy` 解析，且按项目隔离查询（跨项目查不到 → HTTP 404）。
- **02B 证据**：仓库无独立 `02B-*.md`；本地事实为 commit `097b64dfcf92e505c8460d6e164e94f6cd2d0946`（`feat(r6): deliver 02B model details and lineage`）+ `src/xmodel_ext/models/lineage.py`（`build_model_detail` 的 `card.identity`：`artifact_digest`/`manifest_digest`/`record_digest`、`card.ref`）+ `apps/web/src/models/client.ts`（`listModels`/`summaryFromModelRevisionSnapshot`）+ `tests/models/test_r6_lineage.py`。
  - 模型库引用 `{"kind":"model","id","revision","digest","label"}` 由 08A 共享服务通过 `service.model_revision`（02B Card+Lineage）解析真实模型摘要；Scorecard `model_ref.source="MODEL_LIBRARY"`。
- **06B 证据**：`docs/evidence/r6/06B-execution-detail.md` + commit `e23177cd30a4909ec751e0f99b85eae9862b30b8`（`feat(r6): deliver durable execution workbench`；注意另有 `70c6261` 将 06B 证据临时路径指向 `_tmp`）+ `dag_run_task_detail`（`_06a_task_detail` 调 `_project_run_row` 校验 run 属于当前 project）。
  - 节点引用 `{"kind":"node_output","run_id","task_id"}`（或 legacy `run_id + stage_id`）由共享服务经 `dag_run_task_detail` / 先 `project_run_status` 校验归属后 `stage_result` 读取真实持久化节点输出；跨项目 run_id → 404，未知 task → 404。
- **#100 本地证据**：`D:\xDev\_tmp\r6-01a\issue-100-full.json`（`issue.number=100`，title `R40.2: benchmark and improve batched translation evaluation throughput`，0 comments，本地快照 `D:\xDev\_tmp\r6-01a\issue-100.json` 内容一致；`docs/implementation/0.1.0/R6/sources.md` 明示 #100 批量评测归 08A）。
  - 要点映射到代码：先比 batch 1/4/8（16 需显式请求）；按提示长度分桶（`length_band = len(source)//64`）和输出预算分桶；context 声明左侧 padding `padding_side="left"`、`attention_mask=True`、逐样本 EOS/预算处理；固定分层集分母；测 load/generation/persist/score 分项与端到端耗时、句/秒、token/秒、峰值显存（未测为 `None`，不补 0）；保留逐条 ID 与结果（服务端 `batch_items` 表持久化完整输出供恢复，公开响应给 `id/status/eos_reached/generated_tokens/output_sha256/text_length`）与断点恢复（`row_digest` 绑定整行+controls，恢复时跳过已完成项）；核对截断、重复惩罚（controls/`actual_controls`）、chrF++（分方向）、COMET（测量时）、关键事实（`fact_missing` 域规则逐行 flags 与聚合计数）、EOS；以实测质量平价与吞吐选择配置，批量异常 `resolve_batch_size(pd, batch_anomaly=True)` 回退 1；`2–5x` 仅标注为待验证估计。

## 核心语义与硬门禁

1. **按域与按方向 Scorecard**：每张卡同时给 `directions[d]`（方向汇总）与 `domains[d][dom]`（`direction × domain`），每格包含 `chrfpp`（sacrebleu 2.6.0 `char_order=6, word_order=2, beta=2` 严格语料分母）、`chrf`、`chrfpp_sentence_mean`、`comet`（+`comet_status`/`comet_observed_n`/`comet_missing_count`/`comet_provenance`）、`semantic`（`status`/`severe_rate`/`disputed_rate`/`adjudicated`/`adjudication_complete`）、`performance`（`completion_rate`/`eos_rate`/`length_cap_rate`/`latency_ms_mean`/`generated_tokens_mean`/`peak_vram_bytes`）以及协议声明指标的 `metrics`/`missing_metrics` 与分母 `n`/`reference_count`/`missing_reference_count`/`row_ids_digest`。模型级给分项耗时 `performance`。
2. **严格分母与缺失不补零**：
   - 缺失样本输出留在固定 `n` 分母（`score()` 记 `MISSING`/strict 空假设），不挑有效子集；预计算报告 `n`/row ids 不一致 → `DENOMINATOR_MISMATCH` → `INCOMPARABLE`；预测含参考集外 ID → 拒绝（HTTP 400），不静默取交集。
   - COMET 仅在某切片全部 `n` 行都有有限分数时给出均值；部分覆盖为 `comet=None, comet_status="PARTIAL"`，全未测为 `None, "NOT_MEASURED"`，绝不补 0、绝不用部分均值冒充切片均值。排序或硬约束依赖 COMET 而缺失时 `MISSING_METRIC` + `MISSING_METRIC:comet` + 协议 `on_missing_metric`（`RETAIN_BASELINE` 或 `HOLD`）；COMET 仅报告不进排序时与 chrF++ 指标建议分开呈现并列入 `missing_metrics`。
   - 协议/解码 controls/分母/参考集/角色/命名空间不匹配，或 COMET 模型/资产版本不匹配（`COMET_ASSET_MISMATCH`）：`comparable=False`，`outcome="INCOMPARABLE"`（角色预检不匹配时 Scorecards 直接 `REJECTED` 不打分），Decision 非晋级，所有方向与领域 `deltas` 一律置 `None`（即使单模型自身 Scorecard 仍如实显示自身测量值）。额外严格检查 `report.controls_digest == digest(pd.controls)` 和 `report.role == pd.role`，防止伪造报告声称匹配 `protocol_digest`。
3. **语义与采纳隔离**：
   - 语义标签只来自显式输入的评审标注（或受控 fixture profile 声明的 fixture 标签），绝不由 chrF++/COMET/字符串相等自动推断。缺标注或不完整标注默认 `PENDING_REVIEW`。
   - 任一必需方向或领域 `PENDING_REVIEW` → `outcome=PENDING_REVIEW, decision=RETAIN_BASELINE`；`DEGRADED` → `HARD_CONSTRAINT_FAILED, RETAIN_BASELINE`（04C `compare_with_protocol` 结果，且测试证明 `human_adoption_decision(..., ADOPT_CANDIDATE)` 拒绝）。
   - 即使指标建议 `RECOMMEND_CANDIDATE`（`outcome=IMPROVED`），Decision 仍固定 `adoption="NOT_DETERMINED"`、`auto_promote=False`、`model_replaced=False`、`human_adoption_required=True`、`training_authorized=False`、`deployment_authorized=False`。UI 用蓝色 `info` 而非绿色成功展示「指标层建议（不等于人工采纳）」。
4. **单独比较 / 双向相反 / 无收益**：
   - 单方向协议候选提升 → `IMPROVED`（指标建议）；单模型无对照 → 完整 Scorecard + `SINGLE_MODEL_ONLY` / `HOLD`。
   - 双向相反（zh-my 升、my-zh 降）→ `PARTIAL_IMPROVEMENT`（`DIRECTION_MIXED_OUTCOME:chrfpp`）→ `RETAIN_BASELINE`（不取平均掩盖退化）；部分方向涨其余持平 → `PARTIAL_GAIN` 同样保留基线。
   - 无收益（增量未超阈值）→ `NO_GAIN`（`NO_SCORE_MARGIN`）→ `RETAIN_BASELINE`，`retained_model_digest` 指向基线。
5. **FIT / holdout / Test 与角色分母隔离**：
   - 评测 `role` 只允许 `DEV_SELECTION`/`INDEPENDENT_EVAL`/`RETENTION`；`FIT` 角色或行 `split` 为 `fit/train/holdout/test` → 400 拒绝；路径名含 `holdout`/`test` 标记在调用文件读取器之前以 `FORBIDDEN_DATASET_PATH` 400 拒绝（不存在路径也返回 400 而非 404，证明未碰文件系统）；`path` 读取经 `ApplicationService.asset` 强制 `approved_roots` 内解析。
   - 提供 `fit_lineage`（FIT row/group ids）时做互斥核对，重叠 → 400 `FIT_EVAL_OVERLAP`；所有结果 `fit_data_used_for_scoring=False`、`holdout_accessed=False`、`test_accessed=False`。
   - 只有 `DEV_SELECTION` 允许指标层候选建议；`INDEPENDENT_EVAL`（L2 盲评角色）和 `RETENTION` 只出报告，`selection_permitted=False`、Decision 非晋级（`RETAIN_BASELINE`，带 `INDEPENDENT_EVAL_REPORT_ONLY` / `RETENTION_REPORT_ONLY` 理由）。
   - `namespace="application"` 的评测集要求协议钉住 `references.manifest_digest` 与 `source_digest`（`UNPINNED_APPLICATION_REFERENCE`），否则 400。HTTP 客户端仅在 `engineering_fixture` 数据集上允许显式传 `severe_labels`（fixture 测试用途），`application` 语义标注必须来自服务端/进程内可信来源（`CLIENT_SEMANTIC_LABELS_FORBIDDEN`）。
   - `data_evolution.select_data_evolution_models` 默认优先以 `J` 为基线（也可传 `baseline="C0"`），将 `TrainingReceipt.artifact_digest` 绑入模型 `model_digest` 并核对 budget digest；`feedback` 固定 `HOLD`、空请求，绝不自动回灌 FIT；`retention_dataset` 单独评测并只在 `retention` 报告中列出退化标记。
6. **共享服务实例与规范身份摘要**：
   - `get_independent_evaluation_service(app_service)` 在 `app_service.__dict__["_r6_independent_eval_service"]` 缓存同一 `IndependentEvaluationService` 实例；HTTP 模型库路由（`/models/compare-evaluation` 与 `/evaluation/compare` 叠加在同一视图函数上）、HTTP 通用路由、进程内节点调用、`data_evolution` 桥接都调用同一实例。
   - `scorecard_digest` 是规范身份摘要（`scorecard_digest_scope="MODEL_PROTOCOL_DENOMINATOR_QUALITY_METRICS"`）：绑定 `model_digest`、协议/参考/controls 摘要、状态、方向与领域质量指标投影（`metrics_digest`），显式排除展示 label、基线/候选角色标记、外部 ref 包装、wall 计时与恢复计数；`verify_scorecard_digest` 同时校验 `scorecard_digest` 与独立保存的 `execution_telemetry_digest`。Decision 内 `scorecard_digests` 引用规范摘要，因此同输入/同分母/同指标结果跨入口 `scorecard_digest` 与 `decision_digest` 完全相同。
   - 持久化：`independent-evaluations.sqlite3` 保存每次运行的公开 Scorecards+Decision（无参考/假设原文）与逐条批量输出（服务端供恢复），每次操作使用短生命周期 SQLite 连接（`contextlib.closing`），`ApplicationService.close()` 后无文件句柄锁，Windows `shutil.rmtree` 实测成功。支持 `request_key` 幂等重放（同键同内容返回原 `evaluation_id` 并 `replayed=True`，同键异内容 409）。
   - HTTP 仅返回聚合指标、分母、计数、哈希和 row id，永不返回参考文本或模型输出原文（`includes_reference_text=False`、`includes_output_text=False`，测试扫描原文字符串零泄漏）。

## 路由与 UI 入口

HTTP（前缀 `/api/v1/projects/{project_id}`，全部同源 + origin guard + JSON content-type guard）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/evaluation/capabilities` | 合同、共享服务标识、角色/指标/batch 规则、真实边界（NOT_RUN）与 13 个场景预设 |
| POST | `/evaluation/compare` | `modelRefs`（兼容 `model_refs`）+ `protocol` → Scorecards + Decision；亦支持 `scenario` 展开缺省字段 |
| POST | `/models/compare-evaluation` | 与上一行同一视图函数、同一服务实例（模型库命名空间别名） |
| GET | `/evaluation/runs` | 持久化运行摘要列表（`limit`/`cursor` 分页） |
| GET | `/evaluation/runs/{evaluation_id}` | 按项目读取持久化回执（跨项目/不存在 → 404） |

前端（`apps/web/src/QualityPanel.tsx` 导出 `IndependentEvaluationPanel`）：

- 挂载在正式 `App` shell 的 `ToolWorkspace` `page==="evaluation"` 路由：`#/legacy/evaluation/<project_id>`；legacy `models` 页顶部有链接跳到 `?source=library#/legacy/evaluation/<project_id>`；面板头部有回 `模型库`、`执行计划` 的现代路由链接。
- 三种对象来源：`固定对照场景`、`模型库版本`（通过 02B client 调真实 `GET /models`，未勾选受控样例预测时无本地执行器如实显示 `NOT_RUN`，勾选时明确标注 `fixture_only`）、`执行计划节点输出`（填 `run_id` 与逗号分隔 `task_id`）。
- 三种协议来源：场景固定协议（inline `EvalMethod`+`SelectionPolicy`）、04C 已保存协议版本（下拉选择 `protocol_digest`）、手工 `protocol_digest`。
- 深链：`?eval_id=ie-...#/legacy/evaluation/<pid>` 冷加载/刷新直接从 GET 回执恢复 Scorecards+Decision，0 次新 `/evaluation/compare` POST；`?source=node&run_id=...&task_ids=...` 与 `?source=library` 初始化模式与参数。
- 输入改变即清除旧结果（失效隔离）；表单本地校验失败（如重复 `task_id`）不发网络 POST。所有长 hex 用 `word-break: break-all`，表格 `scroll={{x: ...}}` 内部横向滚动，`390px` 文档 `scrollWidth` 不超限。

## 自动化验证计数（实测）

环境：Windows 10/11（win32），Python `.venv`（sacrebleu 2.6.0），Node `v24.21.0`（tsx 4.21.0），Playwright Chromium `151.0.7922.34`。

| 检查 | 结果 | 计数/证据 |
|---|---|---|
| 08A 后端纯合同/批量/边界单测 `tests/evaluation/test_r6_independent_eval.py` | PASS | 28/28（在原 23 项基础上新增 5 项 P2 加固用例：批量网格白名单与 configured batch 区分、checkpoint output schema 校验拒绝坏恢复、request_key 并发 IntegrityError 同内容回放/异内容 409、request_key 可调用对象指纹与指纹失败零落库、DEGRADED 场景高 chrF++ 不采纳；覆盖严格额外预测 ID 拒绝、部分 COMET、COMET 资产不匹配、协议/controls 篡改不匹配、角色隔离、FIT/holdout/Test/FIT 重叠拒绝、batch 1/4/8/16、质量漂移与运行时异常回退 1、repetition_penalty 漂移、budget 超限、断点恢复与 SQLite 逐条持久化、J/C 数据演化桥接） |
| 08A 后端 HTTP 集成 `tests/api/test_r6_independent_evaluation_api.py` | PASS | 6/6（真实 TestClient + SQLite：真实 02A safetensors 导入、真实 06A `background=True` supervisor DAG 执行与节点 output 解析、共享单例与规范摘要一致、close 后重开无锁读取、`request_key` 重放/409、04C 保存协议解析、application JSONL 钉参考加载、原文零泄漏、HTTP 负例含 `[3]/[7]/[512]/[1,2]` 批量网格 400 `INVALID_BATCH_SIZE`） |
| 08A 后端合计 | PASS | 34/34（最终代码一次合并运行实测 `Ran 34 tests in 12.331s ... OK`） |
| 全部 evaluation 单测 `tests/evaluation` | PASS | 101/101（最终代码实测 `Ran 101 tests in 14.295s ... OK`，含既有 04C/DF13/方向合同无回归） |
| 08A 前端 `tests/ui/integration/r6-independent-eval.test.tsx` | PASS | 9/9（纯函数/列渲染、SSR 0 fetch、原 QualityPanel 不变、ToolWorkspace 挂载、真实 uvicorn TCP 原生 fetch 覆盖全部 13 个场景预设矩阵、重放与跨路由规范摘要一致、跨项目 404；包含在下方全套运行内） |
| 前端全套 `npm --prefix apps/web test` | PASS | 最终代码实测 `tests 238, pass 238, fail 0`（exit 0，`duration_ms 32012.7`）。附注：更早一次与其他工作并行高负载运行时曾出现 1 项他方 `r6-exchange.test.tsx` 的 `executeRclone` timeout race 计时抖动（当时 231/232），单独重跑 exchange+08A 25/25 PASS，最终无并发测试负载全套 238/238 PASS；该文件非本任务改动。 |
| TypeScript 与生产构建 `npm --prefix apps/web run build` | PASS | 最终 `tsc --noEmit && vite build` exit 0（`✓ built in 19.88s`；仅既有 antd `"use client"` 与 chunk size 警告，无 TS 错误） |
| Python 全套 `tests/run_full_suite.py`（共享工作树多代理并发运行/并发改动的移动候选上的一次实测） | FAIL（1 个他方错误，0 failure） | `INVENTORY files=134 tests=1326`，`Ran 1326 tests in 1206.677s`，`RESULT run=1326 failures=0 errors=1 skipped=1`。唯一 ERROR 为他方 09A 评审回归用例 `tests/workflow/test_r6_experience_ledger.py:1880`（`ExperienceRound2ReviewRegressionTests.test_review2_P1_1_byte_fork_full_digest_equal_and_cross_project_guard`：`AttributeError: 'ExperienceRound2ReviewRegressionTests' object has no attribute 'store'`），与 08A 文件无关；本任务 08A 用例在全量中无 failure/error。运行期间有其他代理同时运行 `run_full_suite.py`、10D durable 测试与 preference TRL 训练测试，且源码持续被并发修改；最终集成稳定基线上的全量复跑留待协调者统一执行（当前候选全量待最终集成复跑，不把本次并发结果标成全量 PASS）。日志：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08a-work\full-suite.log`。 |

## 独立审查 P1/P2 修复闭环

最终独立复审绑定 **`0bc8f2ff9055fef50974d126d34e6613ca028bad`：PASS（P0=0、P1=0）**。共享 HTTP 路由位于父提交 `8580afd`，终态树已核验完整。上轮 P1 占位与 P2 批量网格、checkpoint schema、request_key 并发/指纹、DEGRADED 场景均逐项关闭；审查者独立复跑后端34、evaluation101、前端9及全套248，Chromium 23+23。残留低优先级记录：超大 in-process 载荷的指纹截断标记可后续改为 fail-closed；最终安静树全量回归另行执行。真实 COMET/GPU/采纳与移动部署不因此获得资格。

1. **P1 证据占位**：全量结果占位符已替换为上表真实全量实测结果（`run=1326 failures=0 errors=1 skipped=1`、他方 09A 错误定位、并发移动候选边界与待最终集成复跑声明），全文检索占位符计数为 0。
2. **P2 batch 白名单与合同明确**：`ALLOWED_BENCHMARK_BATCH_SIZES=(1,4,8,16)` 在 `_benchmark_model` 中活代码强制校验 —— 比较网格只接受 `1/4/8`，`16` 仅显式请求时允许，`[3]/[7]/[512]/[2]` 抛 `FieldError(code="INVALID_BATCH_SIZE")`（HTTP 400）；协议 `decoding.batch_size` 作为 `configured` 参考单独纳入执行核对并在返回 `batch_grid_contract` 字段明确合同。测试：单测 `test_benchmark_grid_restricted_to_1_4_8_plus_explicit_16`（含配置 `batch_size=2` 区分）+ API 负例 4 组网格 400。
3. **P2 checkpoint schema 校验**：`directional._valid_checkpoint_output` 在 `row_digest` 匹配之外强制校验 `output` 为 dict、`id==当前行 id`、`text` 为 str、`status∈STATUSES`、可选 `eos_reached` 为 bool、可选资源值有限且非负；任何不满足的 checkpoint 条目不恢复、重新执行。测试：`test_checkpoint_output_schema_validated_before_resume`（含 `{}`、非 str text、错误 id、非法 status、非 dict 共 5 类坏条目混在有效条目里，精确断言仅合法条目恢复、坏条目重新生成且最终输出全部合法）。
4. **P2 request_key 指纹与并发 IntegrityError**：
   - `_fingerprintable` 改为全函数、确定性（无内存地址 `repr`）：路径栈循环检测（`cycle_ref`）、深度上限 6、节点预算 8192（防止自引用闭包/共享 DAG 指数爆炸）、排序 dict 键、callables 用 module+qualname+受限闭包标量摘要且不递归 callable 闭包（自引用函数安全）、集合规范排序。
   - `request_key` 请求必须先算出合法 hex64 指纹；指纹失败抛 `FieldError(code="REQUEST_FINGERPRINT_FAILED")`（HTTP 400），**绝不写库、绝不回放**。
   - 最终 `INSERT` 捕获 `sqlite3.IntegrityError`：同 `request_key` 且同 `request_digest` 的并发赢家结果直接回放（`replayed=True`），其余唯一键冲突一律抛 `StateConflict`（既有 API handler 映射 409，绝不泄露 500）。
   - 测试：`test_request_key_integrity_race_maps_to_conflict_or_replay_not_500`（利用 `domain_rules` 回调在预检之后、最终 INSERT 之前真实向 SQLite 插入并发同键行，覆盖同指纹回放赢家与异指纹 `StateConflict` 两分支，断言无 `IntegrityError` 逃逸且临时目录清理无文件锁）和 `test_request_key_fingerprint_callable_and_fail_closed_no_write`（可调用 `domain_rules` 参数指纹幂等回放、异函数同键 `StateConflict`、`mock.patch` 强制指纹失败验证 0 新增行落库）。
5. **P2 `candidate_semantic_degraded` 场景**：`scenario_catalog` 新增 `semantic_degraded`（`语义退化不采纳`），预设总数 `12 → 13`，UI 下拉由 `capabilities.scenarios` 自动加载无需改 TS 源。断言候选 `chrfpp` 增量 `>0` 但 `semantic_status="DEGRADED"`、`outcome="HARD_CONSTRAINT_FAILED"`、`decision="RETAIN_BASELINE"`、`SEMANTIC_DEGRADED` 在 reasons、`adoption="NOT_DETERMINED"`。覆盖于纯单测、API capabilities 计数、前端真实 TCP 13 场景矩阵与最终真实 Chromium 两个宽度 UI 点击。

补充测试稳定性说明：种子 DAG 执行辅助（API `_run_plan` 与浏览器 `seed_server`）对“尚未开始任何任务（全部 task 仍为 `PENDING`）即因进程启动瞬时失败进入 `INTERRUPTED`”的情况，通过真实 06A `POST /runs/{run_id}/actions`（`action="resume"`、携带 `expected_generation`、最多 3 次）触发真实恢复并**仍严格断言最终 `state == COMPLETE`**；任何任务执行失败（`FAILED`/`CANCELLED` 或已完成部分任务后的异常）立即原样失败、绝不吞错。最终 Chromium 运行的 `seed.startup_resumes_for_worker_launch=0`（种子一次通过未触发 resume）。

## 真实 Chromium 1280 / 390 证据（无 route mock、非演示页）

- 可复跑脚本：`tests/ui/integration/r6_08a_browser.py`（`--evidence` 新空目录，`--summary-json` 输出摘要）。
- 服务端：真实 `ApplicationService` + SQLite + `uvicorn` loopback TCP，同源挂载真实生产 `apps/web/dist`；环境探针替换为调用即抛错（证明零 GPU 探测）。
- 种子（均经真实服务/HTTP 路径）：
  - 真实项目创建；2 个本地小 safetensors 目录经 `/imports/preview` + `/imports/commit` 真实导入模型库；经 `POST /studio/eval/protocols` 真实保存 04C 协议并核对 `protocol_digest`。
  - 真实 05C/06A plan preview → pin → confirm → HOLD → `background=True` dispatch → supervisor 子进程执行至 `COMPLETE` 的 DAG run（`base-node`/`cand-node` 持久化 `predictions`）。
- 结果（`docs/evidence/r6/08A-browser-report.json` 摘要；完整 JSON 与 PNG 在临时目录 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08a-evidence-final2\`，临时目录会清理）：
  - **1280**：23/23 checks PASS；**390**：23/23 checks PASS（最终代码 + 最终构建 dist `index-D7I0ytUB.js` 上实测，`exit 0`）。
  - 两个宽度均点击执行 12 个场景预设（13 个预设中的 11 个走场景矩阵循环 + `双向一致提升` 在已保存协议步骤点击；仅 `缺 COMET（仅报告不排序）` 未单独在浏览器点击、已由纯单测和真实 TCP 测试覆盖）：单方向提升、双向一致提升、双向相反、缺 COMET 全部 6 格 `未测量 (null)` 断言、语义待审保留基线、**语义退化 DEGRADED 高 chrF++ 仍 `HARD_CONSTRAINT_FAILED`/`RETAIN_BASELINE` 且 `SEMANTIC_DEGRADED` 原因可见**、无收益、截断硬约束、协议不匹配不可比且 `protocol_matches_request=false`、单模型 HOLD、batch 1/4/8 等价不回退、批量异常仅异常候选回退 `batch_size=1`；带 `?eval_id` 刷新从持久化回执恢复且 `compare` POST 计数为 0；最近回执只读打开；下拉选择已保存 04C 协议按 `protocol_digest` 评测并显示完整 digest；从 legacy 模型库链接进入 `source=library` 选择 2 个真实模型库条目比较（`IMPROVED`）再取消受控样例预测验证真实 `NOT_RUN`/`HOLD` 全 null；深链进入真实 06A 节点引用比较（Scorecards `SCORED`、语义 `PENDING_REVIEW`、`RETAIN_BASELINE`）；客户端重复 `task_id` 校验零网络 POST。
  - 两个宽度均验证 `document.documentElement.scrollWidth <= width` 且面板内全部卡片不越出视口；`page_errors=0`、`console_errors_unexpected=0`、`request_failures=0`，Playwright `route` mock 数 `0`。
  - 同一真实服务器上额外 HTTP 边界检查：`role=FIT` → 400 `INVALID_EVAL_ROLE`，不存在的 `holdout.jsonl` 路径 → 400 `FORBIDDEN_DATASET_PATH`（未打开文件），跨项目 run 读取 → 404。
  - 临时截图（`08a-evidence-final2\`）：`08a-1280-single-direction.png`、`08a-1280-batch-parity.png`、`08a-1280-batch-anomaly.png`、`08a-1280-library.png`、`08a-1280-node.png`、`08a-1280-full-page.png` 及同名 `08a-390-*` 共 12 张。

## 证据边界 / What was NOT proven

以下事项明确 **NOT_RUN** 或 **NOT_PROVEN**，本任务不作超出证据的声明：

1. **真实本地 COMET 模型推理：NOT_RUN**。未下载 COMET 权重、未加载真实 COMET checkpoint。测试/浏览器中的非 null COMET 数值来自明确标注 `provenance="CONTROLLED_FIXTURE_COMET"` 的确定性 difflib 样例；注入 `comet_evaluator` 的单测只证明本地离线评估器接线与 `LOCAL_COMET_OFFLINE` 来源传播，不是真实 COMET 校准。zh-my 的 COMET 有效性校准（L2 §5）仍未证明。未测量时所有结果保持 `null` 且 `real_comet="NOT_RUN"`。
2. **真实 GPU / V100 模型推理与吞吐：NOT_RUN**。无真实 GPU 前向生成、无真实显存测量（浏览器/CPU fixture 运行 `peak_vram_bytes=None`，`real_gpu=False`/`real_gpu="NOT_RUN"`）。计时为受控 Python 函数在 CPU 上的墙钟（或单测注入时钟并标注 `CONTROLLED_FIXTURE_CLOCK`），不能外推为真实模型推理吞吐或 #100 的 2–5x 加速；#100 的 2–5x 仍属未验证估计。DAG 资源标签 `GPU` 的硬件验收留待具备资源窗口的设备验证节点。
3. **真实预训练模型权重加载/生成：NOT_RUN（受控样例范围内）**。`profile` 预测属于 `CONTROLLED_LOCAL_FIXTURE` / `engineering_fixture`，`contains_controlled_fixture_evidence=true`、`real_application_quality_proven=false`；未选择受控样例的模型库引用返回 `NOT_RUN`，从未给出模拟分数。真实本地模型的独立推理执行器绑定与原生运行资格不在本任务内伪造。
4. **真实人工盲审/独立语义认证：NOT_RUN**。`severe_labels` 为声明标注，`authenticity="DECLARED_NOT_AUTHENTICATED"`，`independent_human_certification` 在底层报告为 `False`；fixture 的 `REVIEWED` 只证明状态机与门禁逻辑，不是中缅双语人工质量结论。所有 Decision 均 `adoption="NOT_DETERMINED"`，未做人工采纳回执、未替换任何模型、未部署、未训练。
5. **数据与外部系统边界**：未读取 holdout/Test，未将 FIT 用作评分分母，未下载模型/数据集，未调用付费 API，未向外部主机发送数据（仅 loopback HTTP）。`namespace=engineering_fixture` 的样例比较在协议层拒绝与 `application` 命名空间混比。
6. **UI 集成边界**：08A Builder 阶段未改 `RunWorkbench.tsx`、`App.tsx`、`ModelsPage.tsx`；后续统一集成 `6bfd3f1` 已将同一 `<IndependentEvaluationPanel>` 接入现代模型库和执行节点入口。统一正式 Web 的 Chromium 1280/390 共 42/42 检查通过，见 `R6-unified-web-integration.md`。这不改变真实 COMET/GPU/语义认证 NOT_RUN 的边界。
7. **治理 Gate**：最终独立复审已对精确提交 `0bc8f2ff9055fef50974d126d34e6613ca028bad` 给出 **PASS（P0=0、P1=0）**，复审记录见提交 `fd180b7`。本节的 Builder 阶段 NOT_RUN 记录已被上述终审结论取代；最终候选 SHA 的全量回归与设备验收仍分别由 10C/10B 核对，不由该代码复审替代。

## 复跑命令

```bash
# 后端 08A 与 evaluation 回归（仓库根）
PYTHONPATH=src .venv/Scripts/python.exe -m unittest tests/evaluation/test_r6_independent_eval.py tests/api/test_r6_independent_evaluation_api.py
PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests/evaluation -p 'test_*.py'
.venv/Scripts/python.exe tests/run_full_suite.py

# 前端测试与构建
npm --prefix apps/web test
npm --prefix apps/web run build

# 真实 Chromium 1280 / 390（先确保生产 dist 已构建；evidence 目录须不存在或为空）
.venv/Scripts/python.exe tests/ui/integration/r6_08a_browser.py \
  --dist apps/web/dist \
  --evidence D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08a-evidence-rerun \
  --summary-json <临时路径>/08A-browser-report.json
```

## 浏览器报告代码身份绑定与最终候选复跑

- 独立复审（R5）P3-b：此前 `08A-browser-report.json` 没有任何代码身份字段。`r6_08a_browser.py` 现把 `git_head` / `git_tree` / `git_dirty_tracked_files` / 脚本与 `dist/index.html` 的 SHA-256 / 相关前后端源文件 SHA-256 写入报告 `code_identity`，摘要 JSON 同步携带。
- 在候选 `f0d5d0b`（tree `70772dd2…`）复跑：1280 **23/23**、390 **23/23**，HTTP 边界 3 项（FIT 角色数据集 400 `INVALID_EVAL_ROLE`、holdout 路径 400 `FORBIDDEN_DATASET_PATH`、跨项目 run 404），`route_mocks=0`。真实 COMET / GPU / 模型下载 / 付费 API 均 NOT_RUN，边界不变。最终候选上的复跑结果见 `10C-integration-delivery.md`。

## 终审后增量：读模型脱敏引入的节点引用回归与修复（`b6253e0`）

- **现象**：终审后第四个提交 `bf2d947`（把读模型里全部由执行产生的字段纳入服务端脱敏）在全量 Python 分片 3 上出现 1 个失败：`tests/api/test_r6_independent_evaluation_api.py::IndependentEvaluationApiTests::test_model_library_and_dag_nodes_share_same_service`——`POST /evaluation/compare` 用 `node_output` 引用读取 DAG 任务输出时返回 400 `invalid resource measurement`。同一用例在 `28eba54`、`f0d5d0b`、`763a6af` 均通过。`bf2d947` 因此作废，不作为候选；独立增量复审（Delta-4）对该提交「消费方不经 view」的结论不完整，这个失败是反例。
- **根因**：`src/xmodel_ext/evaluation/independent.py` 的 `_node_resolver` 经 `app_service.dag_run_task_detail()` 在进程内读节点输出。`bf2d947` 起该方法默认把 `output` / `task` / `parameters` 整体脱敏，键名含 `token` 的数值 `generated_tokens`（不在客户端安全 token 计数键集合内）被整体替换为 `***REDACTED***`，`evaluation/directional.py` 对 `latency_ms` / `generated_tokens` / `peak_vram_bytes` 的资源测量校验随之失败。
- **修复**：`dag_run_task_detail(..., redact=True)` 保留 HTTP 默认脱敏；只有受信任的进程内消费方（08A 节点解析器）显式 `redact=False` 读取真实产出。HTTP 路由 `GET /api/v1/projects/{pid}/runs/{run_id}/tasks/{task_id}` 只传显式分页参数，客户端无法请求原始文本。
- **回归**：原失败用例恢复通过；新增 `tests/api/test_r6_durable_engine_api.py::test_task_detail_redacts_handoff_payloads_while_trusted_read_keeps_real_values`，直接断言节点解析器读到真实的 `generated_tokens` 与预测文本，同时任务详情与 `GET /dag-handoffs/{id}` 的载荷已脱敏。
- **边界**：`redact=False` 只服务于进程内评测读取；评测结果（scorecard / decision）沿用原有不变量，不回显原始预测文本。真实 COMET、GPU 与模型质量仍未评估。
