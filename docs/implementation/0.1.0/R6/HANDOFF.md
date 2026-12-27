# XMODEL_EXT_V010_R6_LOCAL_IMPLEMENTATION

你是本地实施协调者及 Builder。仓库 kaicreator-mm/xModel-Ext，总任务 #106，目标 version/v0.1.0。按总任务置顶或最新有效交接回执核对规划 PR、精确 HEAD、tree 与版本分支。若有更新，先读差异，保留用户工位和其他任务。一次完成十组工作并提交一个集成候选，允许多个小 PR。不要用十轮重新规划替代实施。

## 接手与开工

1. 读取 AGENTS.md、.dev-standard/VERSION、PROJECT_OVERRIDES.md 及固定 ADS 4.19.0 @ 933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c。按 README.md、sources.md、L2.md、dag.json、L3.md、r41.json 顺序读取，先执行本目录 python3 check.py。核验 #88、#92、#99–101、#103 及来源 PR。不得把开放分支当已合入功能。
2. 本轮产品增量属于实质变化。检查是否已有对应精确内容的独立 Product Review 和有权冻结的记录。缺失时使用不同上下文先完成范围审查与 L2/图/L3 一致性确认，按项目已有授权记录相应冻结；无冻结权限时将需裁定的具体差异集中一次提交给负责人。不得自审、假设通过或重复已覆盖的评审。同期完成只读差异核对、环境检查和测试基线。生产编码按生效基线执行。
3. 图冻结后复用或创建每个任务 Issue，记录 node_id、父任务、输入、验收、负责人、review 和证据。以 GitHub 原生 blocked-by 同步每条 depends_on，回读核对 34 节点 69 边，子任务只表达归属。示例命令为 gh api --method POST repos/kaicreator-mm/xModel-Ext/issues/CHILD_NUMBER/dependencies/blocked_by -F issue_id=PARENT_DATABASE_ID。使用真实数字，先查现有边，防止重复。差异先修复，避免凭正文推断可领取。版本分支模式按任务即时建工位，不改 main。

## 执行

- 从 01A 开始，按可领取节点连续推进，完成一个就回写一个，不逐个等待用户回复。同层可并行，避免多人同时改同一入口。实现前写失败用例，按卡片接口开发，再跑正反例。GPU、Drive 等实测与代码实现分别记账。必要时把设备验证单独挂在 10B 并记录未决范围，缺证据不得把上游标成整体验收通过。先完成 10D 浏览器闭环，设备忙时推进无依赖的工作。
- 页面直接使用现有 Web 技术栈与固定 Element，功能以真实用户操作为准。不得新建与正式应用断开的演示站。GitHub、HF、Drive 只用获准资源；外部验证用隔离样例目录，任何对外传输遵循用户授权，不上传私有数据。开发期间不调用付费 API、不接触受保护测试内容、不冒充 Gemini 生成或正式准入。
- V100 只用现有资源队列的小步验证，检查当前任务、服务器时间、时区和窗口。禁止抢占、变更现有研究队列或启动 800 步等长训。aliyun-sg 仅跳转。GPU 真实训练须通过 xModel-Ext 执行，不允许调用研究脚本替代。1.8B FP16 LoRA、7B NF4 QLoRA 分别至少两步，J 热启独立四步，覆盖一条由浏览器真实启动的流程。已准入数据与工程样例分开验收。
- 测试从仓库根运行 python3 tests/run_full_suite.py。前端按锁文件安装，执行 npm --prefix apps/web test 和 npm --prefix apps/web run build。按仓库实际脚本补 lint、类型、集成、打包与项目标准验证。执行 git diff --check 和既有 Woodpecker；失败核对 Drive 的 Logs/项目/pipeline 目录。真实 Chromium 1280 和 390 宽度分别跑首页、五入口、计划、日志、取消、恢复、比较、经验回流与旧链接。验证损坏拒绝、无配置及无 GPU 首启。不能以快照、mock 或单测替代设备证据。
- 每任务回执含逻辑角色/会话、issue、base/head/tree、输入版本、命令、通过/失败/跳过、输出摘要、失败原因、恢复位置、未证明项、经验及审查链接。代码修复导致 SHA 改变时对 required 项复审。最终独立验收以候选精确提交为准。不得直接发布、覆盖原模型或自行宣布质量提升。

## 最终交回

OUTPUT_LABEL=XMODEL_EXT_V010_R6_DELIVERY_FOR_INDEPENDENT_ACCEPTANCE

在 #106 汇总精确候选、PR 和逐任务状态、产品验收矩阵、独立审核、浏览器及 GPU 回执、与旧版本差异、回退实测、P0/P1/P2、未完成项及下一恢复命令。分列工程、实机、数据、模型质量和部署结论。阻塞时保留现场并完成其他可做工作。不得用部分完成冒充整轮验收。交回 ChatGPT 最终验收，不自行关闭总任务。
