# R6 05C · 独立审查 CHANGES_REQUIRED

- 基准：HEAD `c9a5a56d47a97cea1a4527826247eece7863c235` 加未提交 05C 工作树。
- 审查时 `plan_compiler.py` SHA-256：`ca7b124ead9bff5d7d1b38b07b821528b2136bd0199d0a40f11ab1b3e760c0e0`。
- 独立审查：31/31 核心测试复跑通过，并运行额外篡改/旁路负例；未加载 torch/CUDA。
- Issue 记录：#126 comment `8083756538`。

## 已通过的事实

- 常规微调编译路径不加载 torch/CUDA；seed=0 保留，正常参数变化会派生摘要和差异。
- 前端合同测试 13/13、全套 165/165 与协调者全量 Python 963/963 PASS。

## P0 阻塞

1. BLOCKED preflight 删除摘要并改 READY 后可通过运行校验；合成 plan/preflight 与 `confirmed=True` 可冒充授权，确认 actor 可自铸。
2. `plan_digest` 只取缓存的 `graph.bound_digest` 与 `effective_config.identity`，篡改实际 seed、max_steps 或图输入后确认仍有效。
3. `confirmation_valid/confirmed` 和计划状态可由不可信输入伪造，未由可信服务端记录唯一推导。

## 其他主要阻塞

- DatasetManifest FIT 槽、省略 bindings、无 verifier 三条路径可绕过注册表实时 FIT 重验。
- `task_type=data` 可重分类训练 DAG，绕过模型、FIT 与 EffectiveConfig。
- 模型/objective/method/preset 引用可不经验证或不进入摘要；J pin 可缺字段或误用 config digest。
- 04B blockers 被丢弃、后端参数与图参数不一致；HOLD 环境可 READY；显式槽可跨项目或混用 DEV_SELECTION。
- 可选参数、稳定摘要、验收协议引用、FIXED 版本状态等仍需修复。

## 处置

service/API/RunWorkbench 接续已暂停。必须优先修正可信边界：运行接口只能按 digest 读取服务端计划、预检和确认记录，客户端正文不能作为授权依据；无实时注册表验证时只能预览/HOLD。现有“confirmed=True 即放行”和“自铸 Admission 可信”测试预期必须改写。新增负例并独立复审前，05C 不得关闭。
