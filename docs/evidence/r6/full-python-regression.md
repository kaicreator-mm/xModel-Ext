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
