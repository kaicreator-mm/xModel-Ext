# R6 01A · 基线整合清单证据（refs → SourceMap）

## 1. 节点合同、测试主体与边界

- L3 卡：`docs/implementation/0.1.0/R6/L3.md` §01A；`dag.json` node `01A`：`depends_on=[]`，`resource=CPU`，`review=recommended`，`paths=["docs/implementation"]`。
- 合同：`refs → SourceMap`。实现要求：核实 `#93→#97` 父链与 `#105` 预览，逐项给出等价实现、冲突、迁移、回退；`#98/#104` 只取研究输入。异常：不覆盖本地修改或整体搬入旧脚本。验收证据：源树、旧库与差异表。
- 本轮测试主体（Validation Tuple）：
  - 工位：`D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`），HEAD `ab2c973b73524e6df87991ee9fda3e7e1ba54204`。
  - 共享工作树含其他任务未提交改动；`docs/implementation/0.1.0/R6/SOURCE_MAP.md` 在工作树仅有 2 处行尾空格去除（非本轮修改），其余内容同 HEAD。本轮未 stash、未改生产代码、未提交。
  - 环境：Windows 10.0.26300 x64，`.venv` Python 3.13.12（stdlib `unittest`），torch 2.10.0+cpu（`torch.cuda.is_available()=False`）。
  - 本文是 Builder 自测补证据，**不宣称独立 review**；远端 GitHub PR review 状态本轮未查询（NOT_RUN）。

## 2. 实现提交

|提交 SHA|说明|落点|
|---|---|---|
|`60b01fd79f4d1b5e5ed4ca7daf8214f3a015f9ff`|docs(r6): complete 01A source integration inventory|`docs/implementation/0.1.0/R6/SOURCE_MAP.md`（+73 行）、`tests/contracts/test_r6_source_map.py`（+59 行）|

上游冻结与审计基准：`FREEZE.md` 冻结规划提交 `1be0c55…`、集成基线 `b6284cb2f256845c89157672deaf5297f89455cb`（`version/v0.1.0`），`SOURCE_MAP.md` 记录 Freeze 提交 `46e3c040a4cc7f81b97c37694d9a69503312c708`。

## 3. 输入输出摘要

- **输入**：`docs/implementation/0.1.0/R6/sources.md` 中 6 个开放来源 PR 固定 SHA（`#93/#97/#98/#102/#104/#105`）、本地 git 对象库与 ancestry、基线 `b6284cb…`。
- **输出**：`SOURCE_MAP.md`（`refs → SourceMap` 文档产物）：
  - 判定规则：`MERGED`（PR 已合且 commit 是基线 ancestor，如 `#90` `f2c81cf…` 是 `b6284cb…` ancestor）/`OPEN`（如 `#93` `7d6f68a…`、`#97` `62a2f60…`）/`DRIFT`（固定 SHA 与远端 HEAD 或本地 blob/tree 不一致，fail-closed，不得静默改用新 HEAD）。
  - 来源快照表（精确 commit/tree、状态、采用边界）：R4.5 `#90/#91` 直接继承；`#93` 仅作 `#97` 底层差异；`#97` 20 个变更文件逐项吸收；`#98`/`#104` 只取研究输入；`#105` 仅迁移配置预览合同与测试意图，研究预览 HTML/脚本不进生产。
  - `#93→#97` 文件迁移表（`b6284cb → 7d6f68a (#93) → 2e89be3 → 62a2f60 (#97)`）、`#105` 精确写集、既有等价实现与冲突（`state.py`/`service.py`/API/App 由集成者串行修改）、迁移与回退 5 条规则（只读快照、侧表事务、独立不可变目录、失败回滚重开备份、de-ui 固定 SHA-256 离线快照）。

## 4. 本轮真实运行的 focused 测试

在仓库根执行（仅本地 git 与文件读取，无外呼）：

```
PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests/contracts -p "test_r6_source_map.py" -v
```

结果：**4/4 PASS（OK），Ran 4 tests in 0.525s，failures=0，errors=0，skipped=0**。

|测试|实测覆盖|
|---|---|
|`test_open_and_merged_examples_match_git_ancestry`|真实执行 `git merge-base --is-ancestor`：`f2c81cf…` 对 `b6284cb…` 返回 0，`62a2f60…` 返回 1；断言文档含 `MERGED`/`OPEN`/`实际漂移为 0`|
|`test_drift_case_is_explicit_and_fail_closed`|断言文档写明 `DRIFT`、假设 HEAD 变化即判 DRIFT、不得静默改用新 HEAD、HEAD 漂移须重审 diff|
|`test_all_source_pins_resolve_to_exact_commits`|从 `sources.md` 提取 6 个 40 位 pin，逐一验证 `git cat-file -e <pin>^{commit}` 返回 0 且全部写入 `SOURCE_MAP.md`|
|`test_research_scripts_are_not_product_execution_path`|断言禁止搬入外部训练脚本作为产品执行器、真实训练须从平台计划与适配器启动、研究预览 HTML/脚本不进生产|

证据层级：**本地 git 对象库/ancestry 实测 + 文档条款断言**。测试不启动训练、不加载模型、不访问网络。

## 5. 故障/回滚覆盖

- 漂移（DRIFT）与错误覆盖：以规则条款和文本断言覆盖（fail-closed，要求重新审 diff，不静默换 HEAD）；本轮未构造远端 HEAD 真实漂移注入。
- 不覆盖本地修改/不整体搬入旧脚本：由迁移规则（只读快照、侧表事务、显式写集迁移、研究脚本不进执行路径）及 `test_research_scripts_are_not_product_execution_path` 约束；`SOURCE_MAP.md` 指向的实际旧库回滚执行证据见 01B `tests/workflow/test_r6_state_revisions.py`（本轮已跑 7/7 PASS，见 `01B-objective-store.md`）。
- `test_all_source_pins_resolve_to_exact_commits` 间接防呆：若本地对象库缺任一固定来源 commit 或清单漏列 pin 即失败。

## 6. 未证明项与 NOT_RUN 边界

- **远端实时状态 NOT_RUN**：`SOURCE_MAP.md` 中“审查时状态”“六项远端 HEAD 与 `sources.md` 全部一致，实际漂移为 0”是 01A 编写时（2026-12-26）的远端核查记录；本轮**未联网重查 GitHub**，不能证明当前时刻远端 PR HEAD/merge 状态未漂移。
- **DRIFT 分支测试为规则断言**：`test_drift_case_is_explicit_and_fail_closed` 不运行真实远端漂移样本，仅检查文档写明 DRIFT 处理规则。
- **L3“旧库”验收证据**：`SOURCE_MAP.md` 给出旧库只读快照/行数摘要核对与回退规则，但 01A 文档本身不含旧库行数/摘要实测数值表；可执行旧库行数/备份/回滚验证由 01B 测试承担（已通过）。
- **独立 review**：`review=recommended`。本地 git/docs 未检索到 01A 专项独立审查记录，远端 PR review 状态本轮未核实（NOT_RUN）；本文不作任何独立 review PASS 声明。

## 最终独立复审（候选 `28eba54`）

独立复审（只读）：**PASS（P0=0 / P1=0 / P2=0 / P3=0）**。复审方独立用 git 复核 `SOURCE_MAP.md` 的全部关键主张：`f2c81cf5`(#90) 是 `b6284cb` 的祖先（MERGED 判定正确）；#97 / #98 / #102 / #104 / #105 五个固定 SHA 均非祖先（OPEN 判定正确）；父链 `b6284cb → 7d6f68a(#93) → 2e89be3 → 62a2f60(#97)` 与文档逐字吻合；MERGED / OPEN / DRIFT 三态规则齐备且 fail-closed。上文「独立 review NOT_RUN」为历史声明，由本节取代；远端 PR 实时状态仍未在本轮查询。
