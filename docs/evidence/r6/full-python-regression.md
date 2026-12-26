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
