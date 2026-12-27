# 全门禁回归（R6 delta-01 · D07）

> 验收基线 `686eb4417c8f0a6955c2ee8fe3bc5e7d768769e9`（tree `4f4c46c129b6a814b7378639f1aa28578eae29d7`）→ 受测候选 **`183aec5c29442a0f06b8b06a269dc665cb0c03d8`（tree `2d3721b86c0dc2027394628504f5a2caf26e68f5`）**，分支 `task/i106-r6-local`，共 8 个提交：
> `ca16226` feat（三个 P1）→ `7fcfb95` fix（第一轮独立评审 R-01..R-04）→ `d15774b` test（J01R 远程获取旅程）→ `1fc88af` fix（获取确认弹窗不渲染、390 宽 08B 按钮溢出）→ `40d946f` fix（05C 保存/确认竞态、06B 瞬态提示行溢出、10D 度量、R45 测试清理）→ `88a7b49` test（06B 旅程等待运行级游标）→ `10dd831` test（获取面板 SSR 回归测试 + 超预算说明可见）→ `183aec5` test（10D API 测试在派发后即读取 worker-process.json）。
> 本文件只陈述在候选上实际运行过的门禁与结果；远程 Woodpecker **NOT_RUN**（本轮未合并、未打 tag，流水线只在 main push 与 tag 触发）。

## 1. 环境

Windows 10.0.26300 x64；Python 3.13（工位 `.venv`）；Node 24（fnm）；Chromium 151.0.7922.34（Playwright）；Chrome 频道可执行文件用于业务闭环旅程。全部命令在工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3` 上运行，运行期间已跟踪文件无改动（工作树只有未跟踪的 `docs/evidence/r6/delta-01/` 证据草稿，不含代码）。门禁链由工作区临时脚本逐门禁起独立进程执行并记录退出码与分步日志（归档摘要：`gate-chain-summary-delta-01.txt`；标签 `final-7`，2026-12-28 04:22–04:51，单次不间断运行）。

## 2. 候选上的门禁结果（全部 PASS）

| 门禁 | 命令 / 脚本 | 结果 |
|---|---|---|
| Python 全量回归 | `shard_tests.py --shard <i> --of 4`（复用 `tests/run_full_suite.py` 的 `discover_suite`，4 分片并行，官方发现） | **1579 run，0 failures，0 errors，4 skipped**（394+357+435+393；skip = 3 个既有 skip + 1 个需真实 Drive 门控的用例，见 `external-integrations.md`） |
| 前端测试 | `pnpm test`（`tsx --test`，`tests/ui/shell/*.test.tsx` + `tests/ui/integration/*.test.tsx`） | **350/350 PASS**（基线 335 + 本增量 15：覆盖面板 8、05C 保存锁 1、获取面板 6） |
| 类型检查 | `pnpm exec tsc --noEmit -p .` | 0 错误 |
| 生产构建 | `pnpm exec vite build` | 成功 |
| 03A 数据集导入与文件页 | `r6_03a_browser.py` | PASS；1280: 61/61，390: 61/61 |
| 统一正式工作台 | `r6_unified_web_browser.py` | PASS；1280: 21/21，390: 21/21 |
| 09B 检索与提取模板 | `r6_09b_browser.py` | PASS；70/70（每宽 35）；mock 路由 0 次；报告 git head `183aec5` |
| 09C 首页与旧入口 | `r6_09c_browser.py` | PASS；1280: 44/44，390: 44/44 |
| 09C 首轮复审旅程 | `r6_09c_review_browser.py` | PASS；1280: 34/34，390: 34/34 |
| 09C P2 收尾复审旅程 | `r6_09c_review2_browser.py` | PASS；1280: 29/29，390: 29/29 |
| 10D 先行 CPU 全流程 | `r6_10d_browser.py` | PASS；83/83；**新增**：7 个 390 页面/状态都记录未裁剪主内容宽度，全部 390（`10D-browser-report-delta-01.json`） |
| 08A 独立评测和选优 | `r6_08a_browser.py` | passed；1280: 23/23，390: 23/23 |
| 06B 执行计划与任务详情 | `r6_06b_browser.py` | PASS；1280: 25/25，390: 28/28 |
| 06E 生成计划与回传集成 | `r6_06e_browser.py` | PASS；100/100（两宽合计） |
| 07C 资源监控和估时 | `r6_07c_browser.py` | PASS；1280: 18/18，390: 18/18 |
| 06C FIT 凭证闭环 | `r6_fit_credential_browser.py` | PASS；654/654；page error 0 |
| 01C/02 工作台外壳 | `r6_shell_browser.py`（真实 uvicorn + 官方 dist，127.0.0.1:4173） | PASS；27/27 |
| 04A–04C 训练方式 / 后端配置 / 评测方式 | `r6_method_browser.py` | PASS；8/8 |
| 05C 计划预览、确认与失效 | `r6_plan_browser.py` | PASS；13/13 |
| 03D 生成规划与 HOLD 执行 | `r6_generation_browser.py` | PASS；9/9 |
| 08B 候选登记、合并与量化 | `r6_08b_browser.py` | completed；92/92 |
| **业务闭环 J01–J07 + J01R（新）** | `r6_delta_business_loop_browser.py`（真实栈、零 mock、真实网络获取 4.7 MB HF 资产） | PASS；**135/135**；15 个 390 页面/状态文档与内容宽度全部 390；0 page error / 0 非预期 console error / 0 非预期请求失败 / 0 HTTP 5xx（`business-journeys-report.json`） |
| 任务图校验 | `docs/implementation/0.1.0/R6/check.py` | PASS 34 tasks, 69 edges, 10 groups, 34 L3 cards, 12 R41 nodes, 4 boundaries, 2 joins |
| 空白检查 | `git diff --check` | 通过 |
| `tools/task-check.sh` | Git Bash 调用 | 退出 0——**如实说明**：仓库根目录没有 `package.json`，脚本按“无可运行检查（通过）”直接返回；前端真实门禁是上表的 `pnpm test` / `tsc` / `vite build`，本仓库没有 lint 脚本 |

journeys 全部在独立新状态目录上运行（4173 服务旅程的状态目录在每次门禁链前清空；本轮之前外壳旅程的一次失败就是链脚本把旧状态目录复用造成的，与仓库代码无关）。

## 3. 门禁链运行历史与每次发现的问题（如实）

| 标签 | 候选 | 结果 | 发现与处置 |
|---|---|---|---|
| final-2 | `7fcfb95` | Python 1579/0/0/4，前端 343，tsc/构建通过，16 条旅程 PASS，check-py / diff-check PASS；**FAIL**：外壳旅程、业务闭环旅程、task-check | 外壳旅程：链脚本复用了旧的服务状态目录（“空项目首页”检查失败）→ 链脚本修正为每次清空；task-check：裸 `bash` 解析到 WSL（无 `/bin/bash`）→ 显式用 Git Bash；业务闭环旅程：**真实产品缺陷**——J01R 的真实点击发现本增量新增面板里的静态 `Modal.confirm` 不渲染（基线中没有该面板），以及 R-02 容差检查发现 390 宽 08B 面板按钮把主内容撑到 407 px → 修复在 `1fc88af` |
| final-3 | `1fc88af` | 其余全绿；**FAIL**：py-shard-2（1 error）、05C plan 旅程 | py-shard-2：`test_r45_six_direction_api` 测试体通过，`tearDown` 清理临时目录时 `WinError 32`（后台运行让共享 run supervisor 持续访问状态库，而该测试清理前不关闭服务；本仓其他 API 测试模块都有关闭或 `ignore_cleanup_errors`）→ `40d946f` 加 `svc.close()`，之后 shard-2 连续两次全量 435/435；05C：**真实产品竞态**——`save()` 不置 busy，确认勾选框在 `POST /plans` 在途时可点，确认打到未保存的预览计划 → 404 且不重试（把保存请求延迟 500 ms 可稳定复现；修复后同一探针勾选框在保存期间禁用、保存后确认 200）→ `40d946f` 加 `save/start`/`save/end` 与 tsx 测试 |
| （定位）| `40d946f` 之前 | — | 用同一 JS 任务测量+扫描+子树二分，定位了**长期跟踪的 10D `mobile-390-preflight-ready` 间歇溢出**（上一轮回执 403 px，本轮 408/410 px）：06B 面板读取任务详情的瞬态提示行 `正在从 /runs/<32 位 id>/tasks/<task> 读取任务详情…`，不可断行记号 45 字符，盒宽 324 / 内容宽 375；同一元素解释 06B 页的 2–8 px 现象 → `40d946f` 加 `overflow-wrap: anywhere`。修复前同一 10D 脚本 3 次运行 2 次失败（408/410）；修复后的 5 次连续验证（01:35–01:44）运行于提交前的工作树（HEAD 仍为 `1fc88af`，改动未提交——第二轮评审 R2-01 指出），提交后的直接复验来自门禁链 final-4（`40d946f`）、final-5（`88a7b49`）各一次 10D PASS 83/83，归档报告的 7 个 390 内容宽度全部 390 |
| final-4 | `40d946f` | 其余全绿（Python 1579/0/0/4、前端 344）；**FAIL**：06B 旅程 | 旅程在任务级请求落地后立即读一次“检查点”区块，而该区块由运行级请求填充；读时 `run` 仍为空 → 断言失败（单独重跑 3/3 通过）→ `88a7b49` 改为轮询等待两个封存游标（测试脚本改动） |
| final-5 | `88a7b49` | 全部 PASS（当时的候选；§2 表现已是 final-7 的结果） | 前 24 步（web-test → 08b）在第一个链进程里 02:25–02:50 全部退出 0；02:52 链进程与业务闭环子进程被外部终止（两者均无 traceback、退出码 1；Windows 应用/系统事件日志无崩溃、休眠或关机事件；02:56:51 机器上出现另一个项目的自动化进程 `python.exe …/dh-py010-controller/tools/gh_event.py`——是否由它或其清理动作终止本链**无法证实**，如实记为外部终止）→ 在同一 SHA 上续跑剩余 4 步（business-loop、check-py、diff-check、task-check）03:00:39–03:00:41 全部退出 0 |
| final-6 | `10dd831` | 其余全绿（Python 1579/0/0/4 中 shard-2 除外、前端 350、17 条旅程 + 业务闭环 135/135）；**FAIL**：py-shard-2（1 error） | `test_r6_10d_cpu_journey_api.test_01` 在等待 COMPLETE 之后才读 `worker-process.json`，而该文件由 supervisor 在派发时写出、在收尾（reap）时删除：子进程退出快且收尾快时文件已不存在（`FileNotFoundError`）；该测试文件未被本增量改动，Python 源码与全绿的 final-5 完全相同 → `183aec5` 改为派发后立即轮询读取（提交前在控制台单跑该模块 2 次 13/13，未归档——第三轮评审 R3-02 指出；可溯源的证据是 final-7 的 shard-2 435/0/0 与第三轮评审的单跑 13/13） |
| **final-7** | **`183aec5`** | **全部 PASS**（§2 表即此结果；单个链进程一次跑完，28 步全部退出 0） | 无 |

说明：final-5 的业务闭环结果来自续跑的那一次（199.7 s，`code_identity.git_head = 88a7b49`），其报告曾被归档、现已由 final-7 的报告取代（`business-journeys-report.json` 的 `git_head = 183aec5`）；被终止的那次业务闭环在 J06-1280 之后中断，没有产生报告，不计入任何结论。

## 4. 与基线的差异（只收紧，不放宽）

- 既有 17 条旅程脚本中，本轮只改了 3 个，且都是**让检查更严格或更稳**：`r6_10d_browser.py`（记录未裁剪内容宽度、超 8 px 容差即失败并写出元素清单与二分）、`r6_06b_browser.py`（等待运行级游标后再读）、`r6_delta_business_loop_browser.py`（新；含 R-02 的扫描修正）；其余 14 个未改动。检查数与上一轮回执一致（03A 61、统一 21、09B 35、09C 44/34/29、10D 83、08A 23、06B 25/28、06E 100、07C 18、FIT 654、外壳 27、方式 8、05C 13、03D 9、08B 92）。
- Python：基线 1511 → 1579（+68，来自本增量新增的测试模块与既有模块中新增的用例）；skip 3 → 4（新增的 Drive 真实往返用例按门控 skip）。既有测试的改动见第一轮独立评审的核对（`independent-review.md`）。

## 5. 复验命令

```bash
cd D:/xDev/xModel-Ext/xModel-Ext-i106-r6-k3
# Python 全量（4 分片）
PYTHONPATH=src .venv/Scripts/python.exe tests/run_full_suite.py
# 前端
cd apps/web && pnpm test && pnpm exec tsc --noEmit -p . && pnpm exec vite build && cd ../..
# 任务图 / 空白
.venv/Scripts/python.exe docs/implementation/0.1.0/R6/check.py && git diff --check
# 业务闭环旅程（真实网络；--evidence 目录必须是新的空目录；--dist 为官方 Vite 产物目录）
PYTHONPATH=src PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe tests/ui/integration/r6_delta_business_loop_browser.py \
  --evidence <新目录> --dist <vite build 输出目录> --skip-build
# 其余 17 条旅程：见 tests/ui/integration/r6_*_browser.py 各自的 --help；4173 服务旅程用
# tests/ui/integration/r6_4173_server.py --dist apps/web/dist --approved-root <旅程输出目录> --state-root <新目录> --port 4173
```
