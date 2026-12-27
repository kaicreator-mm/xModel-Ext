# R6 增量整改回执 · delta-01（独立验收 HOLD / ACCEPT_SCOPED 之后）

- `OUTPUT_LABEL=XMODEL_EXT_V010_R6_DELTA_FOR_REACCEPTANCE`
- 仓库 `kaicreator-mm/xModel-Ext` · 版本 0.1.0 · 轮次 R6 · 父任务 #106 · PR #108（保持 Draft，不合并、不关闭、不发布）
- 分支 `task/i106-r6-local` · 验收基线 `686eb4417c8f0a6955c2ee8fe3bc5e7d768769e9`（tree `4f4c46c129b6a814b7378639f1aa28578eae29d7`）· 受测候选 `183aec5c29442a0f06b8b06a269dc665cb0c03d8`（tree `2d3721b86c0dc2027394628504f5a2caf26e68f5`）
- 独立验收结论：[#issuecomment-8114036427](https://github.com/kaicreator-mm/xModel-Ext/issues/106#issuecomment-8114036427)
- 精确 SHA/树、回执字段、剩余阻塞与复验命令见 `delivery.md`

## 1. 范围

保留既有工程成果，只修三个 P1 并补齐可执行的剩余验证；不重做设计、不重做已通过的规划评审、不开 R7、不整体迁移 domain-harness。

| P1 | 缺陷 | 本轮交付 | 证据 |
|---|---|---|---|
| P1-01 远程资产导入 | README 的 HF/GitHub 导入入口在产品里不存在 | 用户确认的远程资产获取（固定 revision、字节预算、逐文件完整性、`LOCALIZED`≠可用）、`/imports/acquire*` 端点、模型库/数据集页远程导入 UI；真实 HF 导入实测 + 点击级浏览器旅程 J01R（发现并修复确认弹窗不渲染） | `p1-import.md`、`real-hf-model-import.json`、`real-hf-dataset-import.json`、`business-journeys.md`（J01R） |
| P1-02 执行计划完整性 | 一项 handler 匹配即判可执行；缺 handler 的任务无限停等 | 全必经子图逐节点覆盖与五态区分、7 个真实 handler、派发门禁（409 带逐节点覆盖）、引擎 fail-fast、05C 覆盖面板；真实 CPU 闭环 | `p1-execution-coverage.md`、`handler-coverage.json`、`real-cpu-closed-loop.json` |
| P1-03 训练归因 | C0 不是对照、多变量当单变量、固定 `manifest_digest` | C0 只作对照、严格可比门、条件分组（未知上报）、单变量仅在恰一组变化时成立、真实清单摘要 | `p1-attribution.md` |

## 2. 证据索引（`docs/evidence/r6/delta-01/`）

| 文件 | 内容 |
|---|---|
| `acceptance-delta.md` | 本文件：范围与索引 |
| `p1-import.md` / `p1-execution-coverage.md` / `p1-attribution.md` | 三个 P1 的交付与验证 |
| `handler-coverage.json` | R41 全节点能力覆盖矩阵（node_id / required_capability / handler / backend / dependencies / inputs / outputs / implementation_status / verification_status） |
| `real-cpu-closed-loop.json` | 真实 CPU 闭环一次运行的结论（节点、指标、等价性、负向结论） |
| `real-hf-model-import.json` / `real-hf-dataset-import.json` | 真实网络 HF 模型 / 数据集导入记录 |
| `business-journeys.md` + `business-journeys-report.json` + `business-*.png` | 产品 Chromium 旅程 J01–J07 + J01R（远程 HF 资产点击级获取，1280/390）；含旅程与 390 度量发现的三个产品缺陷及修复 |
| `10D-browser-report-delta-01.json` | 10D 旅程在候选上的归档报告（83/83，7 个 390 页面内容宽度全部 390） |
| `external-integrations.md` + `external-integrations.json` | 外部集成实测（Drive 真往返、README 解析、提示导入、旧库兼容；COMET/LLM/teacher/LLaMA-Factory 如实记录） |
| `hardware-validation.md` + `v100-probe.json` | V100 只读探测（含回执前最后一次复探）与结论（BLOCKED） |
| `regression.md` + `gate-chain-summary-delta-01.txt` | 全门禁结果（Python 全量、前端、构建、18 条旅程、check.py、diff-check、task-check）与门禁链运行历史 |
| `independent-review.md` | 增量独立评审：第一轮原文 + 第二轮复审 |
| `delivery.md` | 回执字段、分列结论、发现并修复的缺陷、剩余阻塞、恢复命令 |

## 3. 核心闭环状态

用户现在可以在 xModel-Ext 内完成：模型 + 数据集导入（本地路径，以及 Hugging Face / GitHub 远程资产的只读预览 → 显式确认获取 → 校验登记，点击级旅程 J01R 实测）→ 训练模板（R41）→ 执行计划（预检 + 逐节点覆盖，可存草稿，保存期间确认门锁定）→ 真实训练（CPU 真实步数已实测；GPU 待 V100 空闲）→ 评测/筛选（含 C0 对照归因）→ 模型登记（真实 REGISTER_ADAPTER→MERGE→QUANTIZE 尝试，详情显示训练来源 run_id）→ 经验沉淀（正/负经验可被下一轮检索）→ 下一轮模板。

## 4. 本轮发现并修复的缺陷

均由本轮新增的旅程 / 更严格的度量 / 门禁链暴露，逐项见 `delivery.md` §3：

- 远程获取面板“获取到本地”点击后无反应（本增量新增面板里的静态 `Modal.confirm` 不渲染）——P1-01 的 UI 路径，修复后 J01R 真实点击通过。
- 05C 保存计划与确认之间的竞态（确认在 `POST /plans` 在途时可发出并打到未保存的计划）——保存期间锁定确认门。
- 两处 390 宽真实内容溢出（08B 面板不换行按钮 407 px；06B 瞬态提示行 408–410 px，即上一轮记录的 10D 间歇溢出的根因）——修复后 390 宽内容宽度全部为 390；旅程现在每次都记录未裁剪内容宽度并在超容差时写出元素清单。
- 四处测试脚本 / 链脚本问题（R45 测试的 Windows 瞬态文件锁、06B 旅程读取时机、10D API 测试读取 `worker-process.json` 的时机、链脚本的状态目录与 shell 解析）。
- 超预算远程资产的说明不可见（只写在打不开的确认弹窗里）——预算说明移到面板内；获取面板补 6 项 SSR 回归测试（第二轮评审 R2-02）。

## 5. 未完成 / 阻塞（不在本轮标成功）

- GPU 训练（Hy-MT3 1.8B / 7B）：V100 被 MT-Pruning 研究队列占用，按约束不抢占 → BLOCKED（回执前最后一次只读探测 2026-12-28 06:24:38 CST，见 `hardware-validation.md`）。
- 正式 FIT 准入、模型质量评估：NOT_RUN / BLOCKED（没有任何 GPU 训练，不作质量声明）。
- 真实 COMET、真实 LLM（对话生成计划 / 辅助创建方式）、内部 teacher 生成、06F 上游 LLaMA-Factory：本机不可用 → NOT_RUN / BLOCKED，缺失条件与复验命令见 `external-integrations.md`。
- 远程 Woodpecker：未合并、未打 tag → NOT_RUN。
