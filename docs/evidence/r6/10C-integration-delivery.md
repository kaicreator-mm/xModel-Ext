# R6 10C · 一次集成交付总回执（交独立验收）

`OUTPUT_LABEL=XMODEL_EXT_V010_R6_DELIVERY_FOR_INDEPENDENT_ACCEPTANCE`

> **本回执不宣告整轮验收完成，不发布，不关闭总任务 #106。** 前置节点 10B（实机垂直验收，required）自身 Gate 为 **BLOCKED**：真实 GPU 训练、正式外部准入 FIT、真实 Gemini、06F 上游 LLaMA-Factory 均未运行。按 L3 §10C「必需项未过不报全量完成，不发布」，本轮只交付候选精确提交、逐任务状态与可复核证据，交回独立验收裁定。

## 0. 交付身份

| 项 | 值 |
|---|---|
| 受测候选（candidate，全部门禁在其上运行） | `ac8780e8d9b452546c07e30aa939d831bbaf4e8e` |
| 候选 tree | `c482b8641c5e383ebcda4ad6111c1c52272ca0e5` |
| 最终提交（final） | 在候选之上只新增 / 更新 `docs/evidence/r6/` 证据的提交。本回执是该提交的一部分，无法写入自身 SHA；精确 final SHA / tree 写在 Issue #106 的回执评论里 |
| 核对 final 只含证据 | `git diff --stat ac8780e HEAD -- . ':(exclude)docs/evidence/r6'` 输出为空；`git diff --stat ac8780e HEAD` 只列 `docs/evidence/r6/` |
| 分支 / PR | `task/i106-r6-local` → PR #108（draft，base `version/v0.1.0`，未合并） |
| 版本分支基线 | `b6284cb`（merge-base）；`b6284cb..ac8780e` 共 110 个提交；终审候选 `28eba54` 之后 7 个提交（`f0d5d0b`、`0d262e8`、`763a6af`、`bf2d947`、`b6253e0`、`6761814`、`ac8780e`） |
| 规划 PR（01A 已核） | #88、#92、#99–#101、#103；来源 PR 的合并状态以 `docs/implementation/0.1.0/R6/SOURCE_MAP.md` 为准 |
| 总任务 | #106（OPEN，未关闭）；子任务 #109–#142 |

候选 `ac8780e` 之后的提交只新增/更新 `docs/evidence/r6/` 下的回执与归档报告，门禁结果以候选为准。终审后的 7 个提交里：`bf2d947` 作废（全量套件抓到它引入的 08A 回归，修复在 `b6253e0` 重新落地）；`6761814` 修复 soak 发现的发布重命名 Windows 瞬时锁；`ac8780e` 只恢复一个被编辑失误吞并的测试定义（Delta-6 P3），不改产品代码。

## 1. 分列结论（工程 / 实机 / 数据 / 模型质量 / 部署）

| 维度 | 结论 | 依据 |
|---|---|---|
| **工程** | **通过（候选 `ac8780e`）**：Python 全量、前端测试/类型/生产构建、17 条真实 Chromium 旅程（13 条主链 + 4 条补充，1280 与 390）在候选上各有通过记录；五组独立终审的全部 P2 与全部代码级 P3 已关闭；终审后的修复经五轮独立增量复审，最后两轮 PASS（P0=P1=P2=0）。soak 重跑发现并修复了 02A / 03A 发布重命名的 Windows 瞬时锁。遗留一条未隔离根因的间歇现象：10D 旅程在 390 宽出现过一次横向溢出（在 `b6253e0` 上 15 次运行 1 次失败（门禁链首跑），其后 14 次（含 3 次逐帧监视）通过；`ac8780e` 上门禁链首跑 83/83 通过），记为 P3 观察项（§10） | §2、§4、§5、§10 |
| **实机** | **未通过 / BLOCKED**：V100 仍被既有研究队列占用（只读观测：`mt-r39-dense-r1` 进程，约 13.9 GiB / 16 GiB，利用率约 66%，观测时间 2026-12-27 12:28 主机时间；同日 09:21 的观测为约 8.8 GiB、72%），按约束不抢占；1.8B FP16 / 7B NF4 / J 热启的任何 GPU 步数均 **NOT_RUN** | §8 |
| **数据** | **工程路径通过，正式准入未完成**：合成样例上的导入、检查、版本、映射、漂移隔离与多语视图/准入凭据链路全部经真实 HTTP 与浏览器验证；带 `mt_corpus_v1_projection` 来源的正式 FIT 不存在，发行方 HMAC verifier 未配置 | §6 |
| **模型质量** | **未评估 / 无任何提升声明**：没有执行任何训练步；没有 COMET、语义或人工盲审；离线 LLM 建议质量实跑一次为 **FAIL**（建议「下载应用并保持网络稳定」，与离线特化目标相悖，已拒绝、未执行） | §7 |
| **部署** | **未验证**：无手机实机、无发布、无 tag；PR 保持 draft | §7 |

## 2. 候选上的门禁（candidate SHA → 验收矩阵）

环境：Windows 10.0.26300 x64，Python 3.13（`.venv`），Node 24（fnm），Chromium 151.0.7922.34（Playwright）。全部命令在干净工作树（`git status --short --untracked-files=no` 为空）上运行，输出摘要归档于 `docs/evidence/r6/final/`。

| 门禁 | 命令 / 脚本 | 结果 |
|---|---|---|
| Python 全量回归 | `PYTHONPATH=src .venv/Scripts/python.exe shard_runner.py <i> 4（i=0..3；复用 tests/run_full_suite.py 的 discover_suite）` | 1511/1511 PASS，0 FAIL，0 ERROR，3 SKIP |
| 前端测试 | `npm --prefix apps/web test` | 335/335 PASS，0 FAIL |
| 类型检查 | `tsc --noEmit` | 0 错误 |
| 生产构建 | `npm --prefix apps/web run build` | 成功 |
| 03A 数据集导入与文件页 | `r6_03a_browser.py` | PASS；1280: 61/61，390: 61/61 |
| 统一正式工作台 | `r6_unified_web_browser.py` | PASS；1280: 21/21，390: 21/21；API 5xx 0，page error 0 |
| 09B 检索与提取模板 | `r6_09b_browser.py` | PASS；1280: 35/35，390: 35/35；mock 路由 0 次，head ac8780e，证据目录外的未提交改动 0 行 |
| 09C 首页与旧入口 | `r6_09c_browser.py` | PASS；1280: 44/44，390: 44/44；首页 09B advisor 请求 0 |
| 09C P2 收尾复审旅程 | `r6_09c_review2_browser.py` | PASS；1280: 29/29，390: 29/29 |
| 09C 首轮复审旅程 | `r6_09c_review_browser.py` | PASS；1280: 34/34，390: 34/34 |
| 10D 先行 CPU 全流程 | `r6_10d_browser.py` | PASS；83/83（1280 与 390 合计）；probe 调用 0，HTTP 5xx 0，page error 0，受测源码运行期稳定=True，git_head ac8780e |
| 08A 独立评测和选优 | `r6_08a_browser.py` | passed=True；1280: 23/23，390: 23/23；HTTP 边界 3；code_identity git_head ac8780e，脏文件 0 |
| 06B 执行计划与任务详情 | `r6_06b_browser.py` | PASS；1280: 25/25，390: 28/28 |
| 06E 生成计划与回传集成 | `r6_06e_browser.py` | PASS；100/100（两宽合计）；重启窗口内 Vite 开发代理 5xx 6/6（单独计数）；page error 0 |
| 07C 资源监控和估时 | `r6_07c_browser.py` | PASS；1280: 18/18，390: 18/18 |
| 06C FIT 凭证闭环 | `r6_fit_credential_browser.py` | 654/654；page error 0；停机后磁盘扫描 47 文件、密钥泄漏 0；探针文件未出现=True |
| 01C/02 工作台外壳 | `r6_shell_browser.py（真实 uvicorn + 官方 dist，127.0.0.1:4173）` | PASS；27/27；page error 0，请求失败 0 |
| 04A–04C 训练方式 / 后端配置 / 评测方式 | `r6_method_browser.py` | PASS；8/8；page error 0，console error 0，请求失败 0 |
| 05C 计划预览、确认与失效 | `r6_plan_browser.py` | PASS；13/13；page error 0，console error 0，请求失败 0 |
| 03D 生成规划与 HOLD 执行 | `r6_generation_browser.py` | PASS；9/9；page error 0，console error 0，请求失败 0 |
| 08B 候选登记、合并与量化 | `r6_08b_browser.py（未改动的正式 CandidateModelsPanel + 真实 FastAPI + 真实 CPU LoRA 4 步 / INT8 PTQ / GGUF Q4_0）` | completed=True；92/92；route mocks False，GPU 使用 False，holdout 使用 False，下载 False，错误 0 |
| 任务图校验 | `check.py` | PASS 34 tasks, 69 edges, 10 groups, 34 L3 cards, 12 R41 nodes, 4 boundaries, 2 joins |
| 空白检查 | `git diff --check` | 通过 |

门禁链备注（全文见 `final/gate-chain-notes-ac8780e.md`）：

- 本链 17 条旅程中 16 条首次通过。外壳旅程首次 `exit=1` 是链脚本缺陷（服务器「批准根目录」传错，旅程按路径导入夹具模型时到不了预览就绪），按主链最初的写法重跑后 27/27 通过；与仓库代码无关。全程未触发驱动重试。
- 10D 旅程的间歇现象：`mobile-390-preflight-ready-scrollWidth-le-390` 曾在上一候选 `b6253e0`（前端代码与 `ac8780e` 相同）的门禁链首次运行中测得 `scrollWidth` 403（上限 390）。同一未改动的旅程脚本在 `b6253e0` 上共运行 15 次：14 次 83/83 通过，仅门禁链首次运行失败；其中 3 次带逐帧溢出监视器（390 宽页面每帧记录任何越过 390px 且未被滚动容器裁剪的元素，各约 1450 帧、60 次心跳）均未记录到任何瞬时溢出。`ac8780e` 上门禁链首跑 83/83 通过。根因未隔离，按间歇现象如实记录为 P3 观察项（§10），不冒充已解决。
- 归档的 `10D-browser-report-ac8780e.json` 来自 `ac8780e` 门禁链的首跑（83/83，`code_identity.tracked_code_stable_during_run=true`）；那次间歇失败的溢出清单归档为 `final/10D-intermittent-overflow-first-run-offenders.json`。

- `check.py`：`PASS 34 tasks, 69 edges, 10 groups, 34 L3 cards, 12 R41 nodes, 4 boundaries, 2 joins`。
- `git diff --check`：通过。
- Woodpecker：**NOT_RUN**。本仓库无 `.woodpecker` 配置，流水线仅在 main push 与 tag 触发；本轮未合并、未打 tag，因此没有远端 CI 运行记录。本地 `tools/task-check.sh` 亦未执行（工位保留给独立验收，未回收）。

### 2.1 L3 §10C「先测」五项

| 项 | 结果 | 证据 |
|---|---|---|
| 全新安装 | 通过 | 每条旅程均以全新空状态目录启动真实 `ApplicationService` + `create_app`；10D 断言初始工作区 `projects==[]`；shell 旅程以空库首启并断言「请先创建或选择项目」 |
| 历史迁移 | 通过（SQLite 层） | 01B：`test_old_database_double_upgrade_and_append_only_revisions`、`test_interrupted_schema_upgrade_rolls_back_and_keeps_snapshot`、`test_transaction_failure_rolls_back_revision_and_pointer`；10D 含断电硬杀→重开 SQLite→续跑不重跑已提交前缀 |
| 回退 | 通过（SQLite 层） | 01B：首次打开生成 `.pre-r6` 备份，二次升级与追加 revision 后备份 SHA-256 逐字节不变；`test_old_program_can_reopen_unmigrated_backup`。**真实 pre-R6 二进制重开 = NOT_RUN**（仅用旧 schema SQL 查询验证兼容） |
| 无卡首启 | 通过 | 主链 13 条旅程与补充旅程 method / plan / generation 共 16 条均把 `environment_probe` / `environments.probe` 替换为「调用即抛错」的守卫；首页显示 `GPU UNKNOWN`，未登记环境时训练入口禁用并给出原因。补充旅程 08B 未设该守卫（其流程不含环境探测，浏览器以 `--disable-gpu` 启动） |
| 回归 | 通过 | Python 1511/1511、前端 335/335、`tsc` 0 错误、生产构建成功 |
| 重试规则 | 如实记录 | 旅程只有在 Playwright 驱动未启动（`Connection closed while reading from the driver`，0 项检查）时才允许从干净工作目录重跑一次，并在门禁链摘要里记一行。本次运行：未触发——摘要中没有 `retry=1` 行 |

## 3. 三十四节点状态

图：`check.py` PASS（34 节点 / 69 边 / 10 组）。`review` 为 `required` 的 26 个节点中 25 个有独立审查 PASS 记录；**10B 无独立 PASS（自declared BLOCKED）**。

| 节点 | Issue | review | 独立审查（最终轮） | 状态 |
|---|---|---|---|---|
| 01A 基线整合清单 | #109 | recommended | R1 PASS（0/0/0/0） | 完成 |
| 01B 目标和版本存储 | #110 | required | 基础节点复审 PASS（修复 `a2d87d4`） | 完成 |
| 01C 工作台外壳与 Element | #111 | recommended | R1 PASS（P3=1，已重跑 shell 旅程 27/27） | 完成 |
| 01D 可接续 Chat | #113 | required | 独立终审 PASS（`d4870f0`+`67a6865`）+ R1 PASS（P3=2：P3-1 已修复，P3-2 记录） | 完成；离线 LLM 建议质量 FAIL 如实记录 |
| 02A 模型导入 | #112 | required | 基础节点复审 PASS；soak 发现的发布重命名 Windows 瞬时锁 → 修复 `6761814`（Delta-6 PASS） | 完成；远端 HF / GitHub 导入 NOT_RUN |
| 02B 模型详情与血缘 | #114 | recommended | R1 PASS（P3=1 记录） | 完成 |
| 03A 数据集导入与文件页 | #115 | required | 基础节点复审 PASS + delta 复审 PASS（P3=9 全关）；与 02A 同源的发布重命名重试 → 修复 `6761814`，测试定义恢复 `ac8780e`（Delta-6 / Delta-7） | 完成 |
| 03B Gemini 与 Drive 交接 | #117 | required | R2 CHANGES_REQUIRED（P2=1）→ 修复 `f0d5d0b`/`763a6af` → 增量复审 PASS | 完成；真实 Gemini NOT_RUN，真实 Drive 仅提示包一次往返 |
| 03C 多语视图与准入 | #118 | required | R2 PASS（P3=2 已修复） | 完成；正式 FIT 准入 BLOCKED |
| 04A 训练方式与预设 | #119 | required | R3 PASS | 完成（仅收录，不可执行） |
| 04B 后端配置编译 | #121 | required | R3 PASS（P2 纵深防御 1 条记录） | 完成 |
| 04C 评测方式与选择策略 | #122 | required | R3 PASS（P3=2 记录） | 完成 |
| 05A 模板图编译器 | #123 | required | R3 PASS | 完成 |
| 05B 模板设计器 | #124 | recommended | R4 PASS（P3=3：2 已修复，1 记录） | 完成 |
| 05C 实例化与预检 | #126 | required | focused 独立复审 PASS | 完成 |
| 06A 持久执行引擎 | #127 | required | 独立复核 PASS（P0=P1=P2=0） | 完成（CPU 工程执行） |
| 06B 执行计划与任务详情 | #129 | recommended | R4 CHANGES_REQUIRED（P2=1）→ 修复 `f0d5d0b`；增量复审 Delta-3 两条 P3、Delta-4 一条 P2（handoffs 载荷）与一条 P3（键名表）→ 修复 `bf2d947`（作废）/`b6253e0` → Delta-5 PASS | 完成 |
| 06C Native HF 与 J 热启动 | #130 | required | 三份 PASS（native-hf `6e68ba5` / 入口+R41 handler / 队列准入 `3f608b5`） | 工程完成；GPU 步数 NOT_RUN |
| 06D 偏好样本与 TRL | #133 | required | 独立复审 PASS（`81de5cf`） | 工程完成（CPU 规格）；D2 GPU / D1 盲审 BLOCKED |
| 06E 生成计划与回传集成 | #134 | required | 基线 PASS `740e640` + 加固 delta PASS `77b8f4b` | 完成；旅程对齐后 100/100 |
| 06F 隔离后端适配 | #131 | required | 独立复审 PASS（`6124355`） | 工程完成；真实上游 LLaMA-Factory NOT_RUN |
| 07A 环境注册与探测 | #116 | required | 基础节点复审 PASS | 完成 |
| 07B 队列与租约恢复 | #120 | required | 基础节点复审 PASS | 完成 |
| 07C 资源监控和估时 | #135 | recommended | R4 PASS（P3=1 记录）；旅程复活后发现并修复离线告警接线反转 | 完成 |
| 08A 独立评测和选优 | #136 | required | 独立复审 PASS（`0bc8f2f`）；终审后第四个提交引入的节点引用回归由全量套件抓到并修复（`b6253e0`，Delta-5 CLOSED） | 完成；真实 COMET NOT_RUN |
| 08B 候选登记、合并与量化 | #138 | required | 安全修复复审 PASS（`9531731`） | 工程完成；E2 FP16 合并 / Q4 回归与手机实机 NOT_RUN |
| 09A 经验账本 | #132 | required | 第四轮 PASS（`3852c9d`） | 完成 |
| 09B 检索与提取模板 | #139 | required | 第三轮 PASS（`ca06c88`） | 完成 |
| 09C 首页与旧入口接续 | #140 | recommended | P2 收尾复审 PASS + delta PASS（`ab2c973`、`a3a477b`） | 完成 |
| 10A R41 模板边界回放 | #128 | required | focused 独立复审 PASS（`d688ac8`） | 完成 |
| 10B 实机垂直验收 | #141 | required | **无独立 PASS**；自declared BLOCKED | **BLOCKED**（§8） |
| 10C 一次集成交付 | #142 | required | R5 CHANGES_REQUIRED（P1-a：无总回执）→ 本回执 | 交独立验收；不报全量完成 |
| 10D 先行 CPU 全流程 | #137 | recommended | R5 PASS（P3=1 已修复）；soak：在 `b6253e0` 上 15 次运行 1 次失败（门禁链首跑），其后 14 次（含 3 次逐帧监视）通过；`ac8780e` 上门禁链首跑 83/83 通过（§10 观察项） | 完成 |

## 4. 独立审查汇总与终审后修复

五组只读独立终审在候选 `28eba54` 上执行（各自独立上下文、独立探针：R1 39、R2 51、R3 53、R4 38、R5 多项复跑），报告原文归档于 `docs/evidence/r6/final/reviews/`。终审之后的全部代码修复集中在七个提交（`f0d5d0b`、`0d262e8`、`763a6af`、`bf2d947`、`b6253e0`、`6761814`、`ac8780e`），由另一位独立复审员做五轮增量复审（`final/reviews/R6-delta.md`）。其中 `bf2d947` 的全量门禁抓到它自己引入的 08A 回归，因此作废；它关闭的两条 P3 与复审新报的 P2 / P3 一并在 `b6253e0` 重新落地。`6761814` 修复 soak 重跑发现的 02A / 03A 发布重命名 Windows 瞬时锁（Delta-6 PASS，其 P3 是协调者插入测试时的编辑失误）；`ac8780e` 只恢复被吞并的测试定义（Delta-7 PASS）。

| 轮 | 节点 | 结论 | 处置 |
|---|---|---|---|
| R1 | 01A / 01C / 01D / 02B | PASS（P3=4） | P3-1 拒绝名单折叠 → 修复 `f0d5d0b`；P3-4 shell 旅程重跑 → 27/27；P3-2、P3-3 记录 |
| R2 | 03B / 03C | CHANGES_REQUIRED（P2=1，P3=3） | 03B-F1 同键重放绕过漂移复核 → 修复并收紧（活动隔离拒绝、干净重预览解除隔离）；03B-F2 导出方向冲突、03C-F1 死代码、03C-F2 裸解码异常 → 全部修复 |
| R3 | 04A / 04B / 04C / 05A | PASS（P2 纵深防御 1，P3=3） | 04B 编译层步数上限：执行边界已强制（`native_hf.train` ≤ 64 步、D1/D2 ≤ 4 / 64 步、512 draws），编译层对 R4.5 建议流保持宽松，记录不改；其余 P3 记录 |
| R4 | 05B / 06B / 07C | CHANGES_REQUIRED（P2=1，P3=4） | 06B 服务端日志值脱敏 → 修复；05B `template_save` 服务端校验 → 修复；复审对 `RevisionStore.list` 的怀疑不成立，但复核时发现游标编码真实缺陷 → 修复；05B P3-2、07C P3-4 记录 |
| R5 | 10D / 10C | 10D PASS（P3=1）；10C CHANGES_REQUIRED（P1-a 无总回执，P3=3） | 10D 浏览器补 `native_training=false` 断言；08A 报告补代码身份绑定；全量回归基线更新；10C 回执即本文件 |
| 增量 Delta-3 | `28eba54` → `763a6af` | PASS；声称的 7 项修复全部 CLOSED；P0=P1=P2=0，P3=3 | 两条 P3（`attempts[].error_detail` / `stages[].receipt` 不脱敏；键名脱敏缺 token 计数豁免）→ `bf2d947` 关闭，随该提交作废后在 `b6253e0` 重新落地；两条说明记录不改 |
| 增量 Delta-4 | `763a6af` → `bf2d947` | 两条 P3 CLOSED；新报 P2=1、P3=1；复审未发现回归（未跑全量套件） | 协调者全量套件抓到 08A 节点引用回归，`bf2d947` 作废；P2（handoffs 载荷未脱敏）与 P3（键名表窄于客户端）→ `b6253e0` |
| 增量 Delta-5 | `bf2d947` → `b6253e0` | PASS；P0=0 / P1=0 / P2=0 / P3=1（既有，仅备案） | 无需处置 |
| 增量 Delta-6 | `b6253e0` → `6761814` | PASS；P0=0 / P1=0 / P2=0 / P3=1 | 发布重命名重试语义、12 处 rename 清点、目录发布全覆盖均确认；P3（插入数据集测试时吞并旧测试的 `def`）→ `ac8780e` |
| 增量 Delta-7 | `6761814` → `ac8780e` | PASS；P0=P1=P2=P3=0 | Delta-6 P3 CLOSED，无新发现 |

终审之外、由复活陈旧旅程发现并修复的真实缺陷：**07C 挂载面板离线告警接线反转**（`6bfd3f1` 引入，`0d262e8` 修复）。终审之后、由全量门禁发现并修复的真实回归：**08A 节点引用评测读到脱敏后的任务输出**（`bf2d947` 引入，`b6253e0` 修复）——增量复审员按约束不跑全量套件，未发现该回归；全量门禁不能由代码审读替代。终审之后、由 soak 重跑（10D 旅程 15 次）发现并修复的真实缺陷：**02A / 03A 发布重命名的 Windows 瞬时锁**（06A 检查点与 08B 候选发布早已重试，两处注册表发布漏掉；`6761814` 修复）。同一轮 soak 还留下一条未隔离根因的间歇现象（10D 390 宽横向溢出，§10）。三条旅程（06E / 07C / 09C）自统一集成或 P2 收尾后未再被执行，已对齐当前行为并全部通过。

## 5. P0 / P1 / P2 / P3 汇总

- **P0**：无。
- **P1**：R5-10C P1-a「无一次总回执」→ 本回执关闭。
- **P2（已修复）**：R2-03B-F1 同键重放绕过漂移复核、R4-06B 日志值脱敏缺失、Delta-4 任务详情 handoff 载荷未脱敏（协调者复核时把同源的 `GET /dag-handoffs/{id}` 一并修复）；旅程复活发现的 07C 离线告警接线反转（审查后）。
- **终审后引入并已修复的回归**：`bf2d947` 的读模型脱敏让 08A 节点引用评测读到 `***REDACTED***`（全量套件抓到，`b6253e0` 修复并加回归用例）。
- **P2（记录不改）**：R3-04B 编译层步数上限为纵深防御记录项（执行边界已强制）。
- **P3（已修复）**：R1 P3-1、R2 03B-F2 / 03C-F1 / 03C-F2、R4 05B P3-1、R4 05B P3-3（复核中发现的真实游标缺陷）、R5 10D P3、R5 P3-b、R1 P3-4、Delta-3 两条（读模型脱敏面、token 计数豁免）、Delta-4 键名表对齐、Delta-6 测试定义被吞并（`ac8780e`）；soak 发现的 02A / 03A 发布重命名 Windows 瞬时锁（`6761814`，Delta-6 判定重试语义安全）。
- **P3 观察项（未修复，根因未隔离）**：10D 旅程 390 宽间歇性横向溢出（在 `b6253e0` 上 15 次运行 1 次失败（门禁链首跑），其后 14 次（含 3 次逐帧监视）通过；`ac8780e` 上门禁链首跑 83/83 通过；§10）。
- **P3（记录未改）**：R1 P3-2（响应快照 256KB 容量随历史增长）、R1 P3-3（试用禁用原因码粒度）、R3 04B P3（设备能力自报缺 `capability_basis` 标注）、R3 04C P3×2（审计标签）、R4 05B P3-2（模板顶层未知字段折叠进 metadata）、R4 07C P3-4（未知设备视图与跨项目队列展示）、R5 P3-c（部分早期 PASS 记录未写绑定 SHA、证据指向 `_tmp`）、Delta-3 两条说明（隔离期间同键异载的拒绝顺序；解除隔离后的 `READY_FOR_CONFIRMATION` 状态）、Delta-5 一条（`six_direction.py` 的 `data_admission_is_not_execution_authorization` 键名若未来进入脱敏面会被整值脱敏；`deepseek.py` 的出站 Authorization 头属配置）。

## 6. 产品验收矩阵（README 十组）

| 组 | 用户可完成的工作 | 任务 | 工程（浏览器 1280 / 390 + HTTP） | 实机 / 数据 / 质量 / 部署 |
|---|---|---|---|---|
| 1 | 工作台切换项目，查看目标、最佳已采用模型、在途任务、阻塞与下一步；首启无模型可浏览、建草案 | 01A–D、09C | 通过（shell 27/27、09C 两轮、统一旅程、10D） | 无设备依赖；离线 LLM 建议质量 FAIL |
| 2 | 模型库列表与导入页，登记本地及远端模型，详情追溯层/父模型/训练/试用/比较 | 02A–B、08B | 本地导入与血缘通过（shell 27、unified、10D）；候选登记 / 合并 / 量化通过（08B 92/92：真实 CPU LoRA 4 步、onednn INT8 PTQ、GGUF Q4_0 打包与子进程重载，零 route mock）；**远端 HF / GitHub 导入 NOT_RUN**（禁联网下载） | 候选合并与量化仅工程夹具；E2 FP16 合并 / Q4 回归与手机实机 NOT_RUN |
| 3 | 数据集列表 → 导入页、Chat 内部生成与 Gemini 交接；详情到具体文件 | 03A–D、06E | 通过（03A 61×2、06E 100、03D generation 9/9：离线规划 → 模板校验 → 显式批准 → HOLD、10D） | 合成样例；真实 Gemini NOT_RUN；Drive 仅提示包一次往返；正式 FIT 准入 BLOCKED；无本地 teacher，未生成任何候选 |
| 4 | 训练模板页进入训练方式、评测方式与预设；Chat 形成有来源草案 | 04A–C | 通过（method 旅程 8/8：来源解析写入共享草案、EffectiveConfig 编译、同步到 Chat、保存独立评测版本；`npm test` 内 04A–C 用例） | 未执行任何训练 |
| 5 | 创建/复用/导入/编辑/版本化模板；选资源后看编译结果、实际参数、成本与不可执行原因 | 05A–C | 通过（plan 旅程 13/13：预览 → 显式确认 → `HOLD` 意图且 `training_authorized=false` → 改 seed 使确认失效并产生新摘要；`npm test` 内 r6-templates 13、05C 4；09B 旅程含设计器打开步骤；R3/R4 探针）。候选上未单独跑设计器浏览器旅程 | R41 模板仅规划夹具 |
| 6 | 计划卡片含历史与在途；图内看节点输入/输出/日志与恢复动作，等待外部回传 | 06A–F、06B | CPU 工程执行通过（06B 19 含 live HTTP、10D 83、unified） | **Native HF / J 热启 / D2 GPU 步数 NOT_RUN**；06F 上游 NOT_RUN |
| 7 | 环境卡片与详情：设备能力、在途队列、空闲原因、资源峰值、预计结束时间 | 07A–C | 通过（07C 36 + 18 前端、07B 28、07A 28） | 无真实探测（只读 SQLite，不调用 `nvidia-smi`） |
| 8 | 从模型库或在计划内比较选优；保留基线理由；候选量化/导出/设备验证状态 | 08A–B | 通过（08A 23×2 + 3 HTTP 边界；`node_output` 引用评测回归用例在全量套件内） | 真实 COMET NOT_RUN；人工采纳未执行 |
| 9 | 每次执行保留经验；跨计划检索；新对话借用正反例；从旧计划提取无私有路径的新模板 | 09A–C | 通过（09B 70、09C 两轮、真实 Python fixture） | 无真实 LLM 生成质量评估 |
| 10 | 先通浏览器最短闭环，再验真实硬件与历史迁移；工程通过与模型是否更优分开结论 | 10A–D | 通过（10D 83 + API 13；历史迁移 SQLite 层）。10D soak：在 `b6253e0` 上 15 次运行 1 次失败（门禁链首跑），其后 14 次（含 3 次逐帧监视）通过；`ac8780e` 上门禁链首跑 83/83 通过（§2 备注、§10） | **真实硬件 BLOCKED**；模型质量未评估 |

## 7. 与旧版本（R4.5 / R5）的差异

R6 在保留 R4.5 / R5 实现与 Git 单仓的基础上新增：

- **统一正式 Web 工作台**（`apps/web`，现有 React / Ant Design / TypeScript / Vite 技术栈与固定 Element）：首页目标看板与旧入口接续（09C）、模型库与详情血缘（02A/02B）、数据集导入/检查/文件页（03A）、模板设计器（05B）、执行计划与任务详情（06B/06A）、环境与资源监控（07A–C）、独立评测（08A）、经验检索与提取（09A/09B）。此前这些能力只有分散的旧版页面或后端 API。
- **可接续 Chat（01D）**：持久化消息/引用/草案、本地隔离 LLM 工作进程、确认不等于执行权。
- **持久执行引擎（06A/06B）**：SQLite 持久化 DAG 运行、租约 fencing、暂停/恢复/取消/断线重连、外部回传等待（06E）。
- **03B Gemini/Drive 交接工程**：提示包导出、回传目录预览、映射稿版本、漂移隔离与修复提示、真实 rclone 往返一次（合成提示包）。
- **03C 多语视图与准入凭据链**、**06C 原生 HF / R41 偏好 handler 的服务端自有注册**（队列准入 PASS @ `3f608b5`）、**06D 偏好 TRL CPU 规格**、**06F 隔离后端适配规格**。
- **不变**：R41 模板冻结拓扑（12 节点）、R4.5 建议流步数范围、原产品与原生镜像均未被覆盖；`training_authorized` 在所有新增路径恒为 false。

## 8. GPU 回执（实机）

| 项 | 状态 | 原因 |
|---|---|---|
| 1.8B FP16 LoRA 小步 / 7B NF4 QLoRA 小步 | NOT_RUN | V100 由既有研究队列占用（只读观测仍忙），约束禁止抢占；正式准入 FIT 缺失 |
| J 热启独立四步 | NOT_RUN | 同上 |
| 由浏览器真实启动的 GPU 训练流程 | NOT_RUN | 浏览器提交的 05C 计划只运行 CPU 工程 handler（如实标 `NOT_TRAINING_CPU_ENGINEERING`）；原生 handler 已注册并经队列准入复审，但未执行任何 GPU 步 |
| 外部队列意图 / 空闲窗口 | 未接线完成 | 07B 外部队列意图在子进程 worker 链的 `queue_idle_probe` 仍为 10B 记录的未决项 |

本轮**没有运行任何真实训练**，因此没有任何「模型质量提升」的证据；也没有调用 MT-Pruning 或任何外部研究脚本代替训练。

## 9. 回退实测

- 升级前自动生成 `.pre-r6` 备份；重复升级与追加 revision 不改动备份（SHA-256 逐字节对照，01B）。
- 中断的 schema 升级整体回滚（DDL 随事务），原库旧行保留。
- 事务失败回滚 revision 与 current 指针；CAS 冲突返回 409 且原版本不变。
- 真实 pre-R6 历史二进制对升级后库做完整业务流程重开：**NOT_RUN**。
- 代码回退：PR #108 未合并，`version/v0.1.0` 未被改动；回退即丢弃该分支，无需数据库回退（R6 侧表为追加式）。

## 10. 未完成项与下一恢复命令

| 未完成 | 性质 | 解除条件 |
|---|---|---|
| 10B 真实 GPU 训练（三种）与浏览器启动的 GPU 流程 | 授权 / 资源 / 结构 | V100 研究队列空闲窗口；发行方正式 FIT 凭证与 HMAC verifier 配置；外部队列空闲探针接入 worker 链 |
| 真实 Gemini 调用 | 无凭据 + 禁付费 API | 获准凭据 |
| 真实 Drive 回传数据往返 | 对外传输授权 | 用户授权合成目录 |
| 06F 真实上游 LLaMA-Factory | 运行时未安装 | 按 fnm / JDK 同类方式获准安装 |
| 08A 真实 COMET、08B E2 合并与 Q4 回归、手机实机 | 设备 / 数据 | 正式 DEV_SELECTION 与实机 |
| 真实 pre-R6 二进制重开旧库 | 环境 | 检出历史提交的运行时 |
| Woodpecker 远端 CI | 仅 main / tag 触发 | 合并或打 tag 时 |
| 390 宽间歇性横向溢出（10D `mobile-390-preflight-ready`，`scrollWidth` 403 > 390） | UI 观察项 P3，根因未隔离。在 `b6253e0` 上 15 次运行 1 次失败（门禁链首跑），其后 14 次（含 3 次逐帧监视）通过；`ac8780e` 上门禁链首跑 83/83 通过；旅程自带的溢出清单只列出被滚动容器包住的宽表格，真正多出 13px 的元素未进前 40 条 | 独立验收方循环运行 `.venv/Scripts/python.exe tests/ui/integration/r6_10d_browser.py --evidence <新的空目录>`（每次约 2–3 分钟）复现并抓取元素后定位；失败时旅程把溢出清单写到 `<目录>/mobile-390-preflight-ready-overflow-offenders.json`（只含前 40 条且按 DOM 顺序，建议先调大该上限再复现）；修 UI 需新候选并重跑门禁 |

下一恢复命令（独立验收方执行；工位保留未回收）：

```bash
cd /d/xDev/xModel-Ext/xModel-Ext-i106-r6-k3
git status --short                                   # 应为空
git rev-parse HEAD 'HEAD^{tree}'                     # 应等于 Issue #106 回执评论所列 final SHA / tree
git diff --stat ac8780e HEAD                  # 只应列出 docs/evidence/r6/
PYTHONPATH=src .venv/Scripts/python.exe tests/run_full_suite.py
npm --prefix apps/web test && npm --prefix apps/web run build
.venv/Scripts/python.exe -I docs/implementation/0.1.0/R6/check.py
```

GPU 项的恢复入口：先只读确认 V100 空闲（`ssh cc@192.168.100.200 nvidia-smi`），再由获准的正式 FIT 凭证走 05C 预检 → 06A `handler_bindings`（`native_hf`）→ 06C 原生 worker，小步上限由服务端 `max_engineering_steps` 强制；任何路径都不得绕过 xModel-Ext 直接调用研究脚本。

## 11. 旧库复开与清理

- 旧库复开：见 §9。所有旅程与测试使用临时状态目录，结束后随 `_tmp` 清理；未触碰任何用户生产库。
- 清理状态：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\` 保留至验收结束（按工作区策略超期自动清理）；工位 `xModel-Ext-i106-r6-k3` 保留，未执行 `task-done`，未推送删除任何分支。
- 未关闭 #106，未合并 PR，未创建 release / tag。
