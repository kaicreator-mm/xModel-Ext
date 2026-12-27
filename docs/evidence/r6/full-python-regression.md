# R6 全量 Python 分片回归证据

候选后端：截至 `a190d0e0fb274f8440b07761d987426a81550bbe` 的稳定工作树。执行时无生产文件改动。

使用与 `tests/run_full_suite.py` 相同的 `discover_suite` 加载全部 `test_*.py`，按目录分片执行，避免单命令超时和内存峰值。日志：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\final-regression\`。

| 分片 | 结果 |
|---|---:|
| api | 157/157 PASS（603.019s） |
| workflow | 449/449 PASS，1 个既有环境 SKIP（401.208s） |
| adapters | 105/105 PASS（138.203s） |
| evaluation | 101/101 PASS（14.862s） |
| models | 100/100 PASS（51.395s） |
| contracts | 244/244 PASS（11.556s） |
| data | 252/252 PASS（86.818s） |
| teacher | 12/12 PASS（2.426s） |
| toolchain | 6/6 PASS（0.084s） |
| **合计** | **1426/1426 PASS，1 SKIP，0 FAIL，0 ERROR** |

`tests/ui` 没有 Python `test_*.py`，其分片为 0，不冒充浏览器验证；前端由独立 tsx 和真实 Chromium 套件验证。此次回归使用分片而非单次 `tests/run_full_suite.py` 命令，但复用其同一发现与模块加载实现，覆盖全部 Python 测试文件。

## 候选 `28eba54` 全量回归（2026-12-27）

- 对象：`28eba543f2ed9b06b56fbb169c77a8b65a43c9b6`（tree `454fe3c1b97d9fa44ade6b83139c5681b68ae26e`），干净工作树。
- 方式：同一 `discover_suite`，4 个并行分片（`shard_runner.py <i> 4`，第 i 个分片执行每个第 4 个模块套件，4 片合起来恰好是官方套件）。
- 结果：**1500/1500 PASS，0 FAIL，0 ERROR，3 SKIP**（分片 386 / 372 / 406 / 336）。摘要归档：`final/full-python-regression-28eba54.txt`。
- 独立复审（R5）指出上表 `a190d0e` 基线落后 16 个提交；本节取代上表作为该候选的全量回归记录。

## 候选 `f0d5d0b` 全量回归（2026-12-27，终审修复后）

- 对象：`f0d5d0bb483df0bd8dd282f62251cf142ff3a5ee`（tree `70772dd2d47209006d8afaa6a69b0c1492259f80`），执行时 `git status --short --untracked-files=no` 为空（`dirty=0`，见归档文件头）。
- 方式：同上，4 个并行分片；4 片分别 374 / 344 / 423 / 365。
- 结果：**1506/1506 PASS，0 FAIL，0 ERROR，3 SKIP**（同一组既有环境相关 SKIP）。相对 `28eba54` 的 +6 为终审修复新增的回归用例（同键漂移重放、畸形多语快照、修订列表游标遍历、模板保存拒绝、服务端脱敏奇偶 ×2）。摘要归档：`final/full-python-regression-f0d5d0b.txt`。
- 分片并未按目录切分，分片大小随套件内部顺序变化；以 4 片 `RESULT` 行之和为准，不以单片数字对比。

## 候选 `763a6af` 全量回归（2026-12-27，终审后第三个提交）

- 对象：`763a6af776cf80fc7c276828c042af137838056b`（tree `9710c4e1a0328c3985bd936520662807d58c0a48`），干净工作树（`dirty=0`）。
- 方式：同上，4 个并行分片；374 / 344 / 423 / 365。
- 结果：**1506/1506 PASS，0 FAIL，0 ERROR，3 SKIP**。同一候选的前端 335/335、`tsc` 0 错误、生产构建成功、13 条 Chromium 旅程与 `check.py` 全部通过。

## 候选 `bf2d947` 全量回归（2026-12-27，终审后第四个提交——作废）

- 对象：`bf2d947bd6ce92ff96a2f020390aa94e35476765`（tree `c044cf1a89513b3056f1a7f68aa38d3367e5eceb`），干净工作树。
- 结果：**1507 个用例，1 FAIL**（分片 3：`tests/api/test_r6_independent_evaluation_api.py::IndependentEvaluationApiTests::test_model_library_and_dag_nodes_share_same_service`——`POST /evaluation/compare` 的 `node_output` 引用返回 400 `invalid resource measurement`）；其余三分片 0 失败。门禁链在该失败后由协调者中止，未产出完整旅程结果。
- 处置：`bf2d947` 不作为候选。根因是读模型脱敏把进程内消费方（08A 节点解析器）读到的 `generated_tokens` 换成了 `***REDACTED***`；修复见 `08A-independent-evaluation.md` 的终审后增量一节与 `b6253e0`。

## 候选 `b6253e0` 全量回归（2026-12-27，终审后第五个提交）

- 对象：`b6253e0e329dda306793062b5f0ecf84b8d57ee5`（tree `765faec8c35da0a78473a72a8d812187a0f18615`），干净工作树。
- 分片 374 / 346 / 423 / 366；**1509/1509 PASS，0 FAIL，0 ERROR，3 SKIP**。同一候选的前端 335/335、`tsc` 0 错误、生产构建成功、17 条 Chromium 旅程（13 条主链 + 4 条补充）各有通过记录、`check.py` 通过。
- soak 重跑 10D 旅程 15 次：14 次 83/83；1 次在播种阶段因发布重命名的 Windows 瞬时锁（`PermissionError [WinError 5]`，`POST /imports/commit` → 500）失败——02A / 03A 发布路径的真实健壮性缺陷，`6761814` 修复。另有 1 次（门禁链首次运行）在 390 宽测得 `scrollWidth` 403 的间歇溢出，其后的 14 次未再复现，根因未隔离（10C 回执 §10）。

## 候选 `6761814` 全量回归（2026-12-27，终审后第六个提交——链中止）

- 对象：`67618146bf02275279b3f5a920328ba0a6aa22de`（tree `d32fcbcd5c7e86f5b00b355eec9b5fb927013c62`），干净工作树。
- Python 四分片 374 / 346 / 424 / 366：**1510/1510 PASS**（相对 `b6253e0`：模型与数据集注册表各 +1 个瞬时锁回归用例，数据集导入模块有 1 个具名测试被并入新用例，净 +1）；前端三项通过。旅程链在 Delta-6 复审报告测试编辑失误后由协调者中止（03A 之后停止），未产出完整旅程结果。

## 候选 `ac8780e` 全量回归（2026-12-27，最终候选）

- 对象：`ac8780e8d9b452546c07e30aa939d831bbaf4e8e`（tree `c482b8641c5e383ebcda4ad6111c1c52272ca0e5`），干净工作树（`dirty=0`）。
- 分片 374 / 346 / 424 / 367；**1511/1511 PASS，0 FAIL，0 ERROR，3 SKIP**（同一组既有环境相关 SKIP）。相对 `6761814` 只恢复了一个被吞并的具名测试（数据集导入模块 17 → 18；其断言此前也在执行）。摘要归档：`final/full-python-regression-ac8780e.txt`；门禁链摘要与备注：`final/gate-chain-summary-ac8780e.txt`、`final/gate-chain-notes-ac8780e.md`。
