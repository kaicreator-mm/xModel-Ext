# R6 增量整改回执 · delivery（delta-01，交独立再验收）

`OUTPUT_LABEL=XMODEL_EXT_V010_R6_DELTA_FOR_REACCEPTANCE`

> **本回执不宣告整轮验收完成，不合并 PR，不关闭总任务 #106，不发布。** 三个 P1 在根因层修复并有真实运行支撑；硬件（V100）与外部 LLM/COMET 仍未运行，按约束如实标 BLOCKED / NOT_RUN。

## 0. 交付身份

| 项 | 值 |
|---|---|
| REPO / VERSION / ROUND | `kaicreator-mm/xModel-Ext` · 0.1.0 · R6（增量 delta-01） |
| PARENT_ISSUE / PR / BRANCH | #106（OPEN，未关闭） · PR #108（Draft，base `version/v0.1.0`，未合并） · `task/i106-r6-local` |
| BASE_SHA（独立验收基线） | `686eb4417c8f0a6955c2ee8fe3bc5e7d768769e9` |
| BASE_TREE | `4f4c46c129b6a814b7378639f1aa28578eae29d7` |
| 独立验收结论 | HOLD / ACCEPT_SCOPED：[#issuecomment-8114036427](https://github.com/kaicreator-mm/xModel-Ext/issues/106#issuecomment-8114036427) |
| **TESTED_SHA**（全部门禁在其上运行） | `183aec5c29442a0f06b8b06a269dc665cb0c03d8` |
| **TESTED_TREE** | `2d3721b86c0dc2027394628504f5a2caf26e68f5` |
| FINAL_SHA / FINAL_TREE | 在 TESTED_SHA 之上只新增 `docs/evidence/r6/delta-01/` 证据的提交；提交无法写入自身 SHA，精确值写在 Issue #106 的回执评论里 |
| 核对 final 只含证据 | `git diff --stat 183aec5 HEAD -- . ':(exclude)docs/evidence/r6/delta-01'` 输出为空 |
| 增量提交 | `ca16226` feat（三个 P1）· `7fcfb95` fix（第一轮评审 R-01..R-04）· `d15774b` test（J01R）· `1fc88af` fix（获取确认弹窗、390 宽 08B 按钮）· `40d946f` fix（05C 保存/确认竞态、06B 瞬态提示行溢出、10D 度量、R45 测试清理）· `88a7b49` test（06B 旅程等待运行级游标）· `10dd831` test（获取面板 tsx 回归测试 + 超预算说明可见）· `183aec5` test（10D API 测试读取时机） |

## 1. 回执字段

| 字段 | 值 |
|---|---|
| P1_01_IMPORT | **PASS**——远程资产只读预览 → 显式确认获取（固定 revision、字节预算、逐文件完整性、`LOCALIZED`≠可用）→ 校验登记；真实 HF 模型与数据集导入实测；点击级旅程 J01R 1280 5/5、390 2/2（`p1-import.md`） |
| P1_02_EXECUTION | **PASS**——全必经子图逐节点覆盖、五态区分、7 个真实默认 handler、派发前 409 门（带逐节点覆盖）、引擎 fail-fast；真实 CPU 闭环 4/4（`p1-execution-coverage.md`、`handler-coverage.json`、`real-cpu-closed-loop.json`） |
| P1_03_ATTRIBUTION | **PASS**——C0 只作对照（三层强制）、严格可比门、未知条件上报、单变量仅在恰一组变化时成立、真实清单摘要（`p1-attribution.md`） |
| PYTHON_TESTS | **PASS**：1579 run，0 failures，0 errors，4 skipped（`regression.md`） |
| FRONTEND_TESTS | **PASS**：350/350；`tsc --noEmit` 0 错误；`vite build` 成功 |
| BROWSER_JOURNEYS | **PASS**：既有 17 条旅程全部通过（1280 与 390，检查数与上一轮回执一致）+ 新业务闭环旅程 J01–J07/J01R 135/135（`business-journeys.md`） |
| REAL_CPU_TRAINING | **PASS（CPU 夹具）**：`native_hf.train` 在 worker 子进程里真实执行优化器步、checkpoint、续训（`evidence_scope=CPU_FIXTURE`）；不是 GPU 训练，不是模型质量证据 |
| REAL_HF_IMPORT | **PASS（真实网络）**：`sshleifer/tiny-gpt2`（9 文件 4 734 064 B，完整性 9/9）、`hf-internal-testing/librispeech_asr_dummy`（1 parquet 9 192 059 B，73 行） |
| REAL_LLM | **NOT_RUN**：本机无本地 CausalLM、无 LLM API 凭证（对话生成计划 / 辅助创建方式 / 内部 teacher 生成均未运行；失败关闭路径已验证） |
| REAL_DRIVE | **PASS（真实）**：用户自己的 `gdrive:` 远端上完成导出→读回→上传→拉回→登记→清理的完整往返（时间戳隔离目录，事后确认无残留） |
| REAL_COMET | **BLOCKED**：`No module named 'comet'`，本机无 COMET 模型缓存 |
| V100_1_8B | **BLOCKED**：V100 被 MT-Pruning 研究队列连续租约占用（回执前最后一次只读探测 2026-12-28 06:24:38 CST：新租约 batch `dev-mobile` 已运行 7 分 47 秒、上限 175 分钟，4529 MiB、27 %），按约束不抢占；未启动任何运行 |
| V100_7B | **BLOCKED**：同上 |
| FORMAL_FIT | **BLOCKED**：发行方正式 FIT 凭证与 HMAC verifier 配置不在本轮范围（闭环使用测试签发的 FIT 凭证） |
| MODEL_QUALITY | **NOT_RUN**：没有任何 GPU 训练，不作任何质量提升或下降声明；CPU 闭环里的夹具指标不是质量证据 |
| INDEPENDENT_REVIEW | 第一轮（对 `ca16226`）：**ACCEPT_WITH_P2_P3，无 P0/P1**，R-01..R-04 已在 `7fcfb95` 修复；第二轮（对 `7fcfb95..88a7b49` 与完整证据）：**ACCEPT，无 P0/P1/P2**，3 个 P3（R2-01 证据叙述、R2-02 获取面板缺 tsx 测试、R2-03 文案/测试打磨）——处置：R2-01 补正 `regression.md` 叙述，R2-02 新增 6 项 tsx 测试并修复其暴露的“超预算说明不可见”问题（`10dd831`），R2-03 如实保留为 P3；第三轮（对 `10dd831`、`183aec5` 与终稿证据）：**ACCEPT，无 P0/P1/P2**，3 个 P3（R3-01 静态 Modal 守卫只覆盖 `Modal.*`；R3-02 一处提交前单跑次数未归档；R3-03 一处陈旧的 git head 引注）——处置：R3-02、R3-03 已补正 `regression.md`，R3-01 如实保留为 P3 |
| ENGINEERING_STATUS | **PASS**（候选 `183aec5` 全部门禁通过；遗留只有下文列出的 P3 观察项） |
| HARDWARE_STATUS | **BLOCKED**（见 `hardware-validation.md`） |

## 2. 分列结论

| 维度 | 结论 | 依据 |
|---|---|---|
| **工程** | **通过（候选 `183aec5`）**：Python 全量、前端测试/类型/生产构建、17 条既有 Chromium 旅程 + 新业务闭环旅程、check.py、diff-check、task-check 在候选上全部通过（`regression.md`）。门禁链与前几个候选的旅程暴露并修复了 4 个产品缺陷（1 个由本增量新增的获取面板引入，3 个为验收基线已有）与 3 处测试脚本/链脚本问题（§3） | §1、`regression.md` |
| **实机** | **未通过 / BLOCKED**：V100 全程被研究队列占用，1.8B / 7B 的任何 GPU 步数均 NOT_RUN | `hardware-validation.md` |
| **数据** | **工程路径通过，正式准入未完成**：导入、版本、多语视图/准入凭据、远程 HF 数据集、Drive 往返均经真实链路验证；正式 FIT 不存在，发行方 verifier 未配置 | `p1-import.md`、`external-integrations.md` |
| **模型质量** | **未评估 / 无任何提升声明**：没有 GPU 训练、没有 COMET、没有人工盲审 | — |
| **外部集成** | Drive、README 解析、外部提示导入、旧库兼容：真实 PASS；COMET / LLM / teacher / LLaMA-Factory：BLOCKED / NOT_RUN，缺失条件与复验命令逐项记录 | `external-integrations.md` |

## 3. 本增量发现并修复的缺陷

| # | 缺陷 | 来源 | 修复提交 | 级别 |
|---|---|---|---|---|
| 1 | 模型库/数据集页“获取到本地”点击后无反应：静态 `Modal.confirm` 在 React 19 + antd 5.29.3 下不渲染，远程获取在 UI 里走不通 | J01R 真实点击（面板为本增量新增，缺陷由本增量引入） | `1fc88af` | P1（P1-01 的 UI 路径） |
| 2 | 390 宽模型库页主内容 407 px：08B 候选面板不换行按钮，被容器裁剪加固掩盖 | R-02 容差度量 | `1fc88af` | P3 |
| 3 | 05C 保存计划与确认的竞态：确认勾选框在 `POST /plans` 在途时未锁定，确认打到未保存的预览计划 → 404 且不重试 | 门禁链 05C 旅程（冷服务器） | `40d946f` | P2（用户可重试，但确认会“没反应”） |
| 4 | 长期跟踪的 10D `mobile-390-preflight-ready` 间歇溢出（上一轮 403 px）与 06B 页 2–8 px 现象：06B 瞬态提示行里 45 字符不可断行记号 | 10D 同任务测量 + 子树二分 | `40d946f` | P3（已定位并修复） |
| 5 | `test_r45_six_direction_api` 清理临时目录时的 Windows 瞬态文件锁（`WinError 32`） | 门禁链 py-shard-2 | `40d946f` | 测试脚本 |
| 6 | 06B 旅程在运行级请求落地前读一次检查点区块 | 门禁链 06B 旅程 | `88a7b49` | 测试脚本 |
| 7 | 门禁链脚本自身：服务旅程复用旧状态目录；裸 `bash` 解析到 WSL | final-2 | 链脚本（不在仓库内） | 工具 |
| 8 | 超预算远程资产的说明只写在确认弹窗里，而超预算时入口按钮禁用、弹窗打不开：用户只看到禁用按钮，没有原因 | 第二轮评审 R2-02 补测试时暴露 | `10dd831`（预算说明移到面板内；弹窗 OK 仍禁用） | P3（UX） |
| 9 | `test_r6_10d_cpu_journey_api.test_01` 在等待 COMPLETE 之后才读 `worker-process.json`（supervisor 在收尾时删除该文件），子进程退出快时读到已删除的文件 | 门禁链 final-6 py-shard-2 | `183aec5`（派发后立即读取） | 测试脚本 |

未修复、如实保留的观察项：R-06（`data_composition` 把 `manifest_digest` 与构成参数并为一组，设计取舍，细节在 `condition_differences` 里不丢失）；R2-03（条件畸形时覆盖判定给出无意义的 fact 名“?”——行为是收紧的，派发被拦下；占位+真实混合时的摘要文案没有测试；均不影响正确性）；R3-01（静态 Modal 守卫只匹配 `Modal.*`，不覆盖 antd 的 `message.*` / `notification.*` 或别名导入——当前代码库中这些写法为零命中，不构成现实风险）。第二轮评审 R2-02 指出获取面板没有 tsx 级测试：本仓库没有 DOM 测试环境且锁文件冻结，新增的 6 项 SSR 测试只能钉住非交互部分（不得再使用 antd 静态 Modal 方法、弹窗关闭时不渲染任何内容、预算内/超预算/不可用三种状态），打开→确认→取消的交互流程仍只由 J01R 真实浏览器旅程覆盖。

## 4. 剩余阻塞（不在本轮标成功）

- **GPU 训练**（Hy-MT3 1.8B 阶段 1 / 7B 阶段 2）：V100 被研究队列占用。
- **正式 FIT 准入**、**模型质量评估**：没有任何 GPU 训练。
- **真实 COMET、真实 LLM（对话生成计划 / 辅助创建方式）、内部 teacher 生成、06F 上游 LLaMA-Factory**：本机不可用（未安装 / 无凭证 / 无本地模型）。
- **远程 Woodpecker**：未合并、未打 tag，NOT_RUN。

## 5. 恢复命令

```bash
# V100 只读复探（空闲后只经 xModel-Ext 派发有界真跑，不用独立脚本，不手动回填）
ssh cc@192.168.100.200 "nvidia-smi --query-compute-apps=pid,used_memory --format=csv; ps -eo pid,etime,cmd | grep -E 'lease-idle|dispatch.py gpu' | grep -v grep"
# 外部集成整文件（Drive 用例只在门控打开时触碰真实远端，且只写一个时间戳隔离目录并在结束时删除）
XMODEL_R6_REAL_INTEGRATIONS=1 XMODEL_EVIDENCE_DIR=<dir> PYTHONPATH=src .venv/Scripts/python.exe -m unittest tests.api.test_r6_delta_external_integrations
# COMET / LLaMA-Factory / LLM 的缺失条件
.venv/Scripts/python.exe -c "import comet"          # BLOCKED: 安装 comet 并下载 Unbabel/wmt22-comet-da 需用户确认
.venv/Scripts/python.exe -c "import llamafactory"   # NOT_RUN: 独立环境安装并配置 06F 后端
.venv/Scripts/python.exe tools/llm_draft_worker.py --model <本地 CausalLM 目录> < request.json   # NOT_RUN: 需用户确认下载的本地模型或 API worker
# 全门禁
cd D:/xDev/xModel-Ext/xModel-Ext-i106-r6-k3 && PYTHONPATH=src .venv/Scripts/python.exe tests/run_full_suite.py && (cd apps/web && pnpm test && pnpm exec tsc --noEmit -p . && pnpm exec vite build)
PYTHONPATH=src PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe tests/ui/integration/r6_delta_business_loop_browser.py --evidence <新目录> --dist <vite 产物目录> --skip-build
```

## 6. 证据索引

见 `acceptance-delta.md`（范围、索引、核心闭环状态）。
