# R6 05C · 实例化、可信预检与独立复审证据

## 核心合同

- `bindings + overrides → PlanRevision + Preflight`，按任务/DAG 能力绑定目标、模板、模型、视图、环境、验收和配置。
- 微调缺基模、adapter 错基模/缺父级、错 J、无权重或不可用模型均阻塞；from_scratch 要求真实结构维度和分词器证据；数据任务免模型但不豁免数据/配置约束。
- `plan_digest` 绑定规范图、EffectiveConfig、参数、绑定和父引用；`preflight_digest` 绑定权威预检状态、环境新鲜度与规范化输入上下文。
- `PlanAuthorityStore` 保存完整服务端计划/预检正文，支持 CAS、不可变触发器、项目隔离、过期/撤销确认和唯一版本约束。运行校验只按 digest 联查服务端记录，不接受客户端正文或 `confirmed=True` 自证授权。
- FIT 必须精确 ViewRef 并在确认和提交时实时重验；训练 DAG 不能用 `task_type=general/data` 绕过。HOLD/UNKNOWN 环境、过期快照、跨项目槽、DEV_SELECTION 训练输入均 fail-closed。
- 预检纯 CPU，不 import torch、不探测或驻留 CUDA，不授权训练或自动执行。

## 独立审查历史与最终结论

`05C-review-changes-required.md` 保留了早期 P0/P1：删摘要改 READY、图/EffectiveConfig 篡改、伪造确认、FIT 绕过、task_type 重分类等。后续复审继续发现并修复模型槽基座、canonical 输入上下文、DataFactoryConfig、显式槽角色与未知槽问题。

最终 focused 独立复审：**PASS**。

- 模型槽提升、冲突拒绝与 UNKNOWN_SLOT 规范化全部通过。
- 视图别名/自定义 map key 在真实 PlanAuthorityStore 与 InMemory store 的 48/48 组合均完成 preview→confirm→submit，摘要和存储正文固定一致。
- 主动冲突注入仍抛 StateConflict/PlanRevisionConflict，不吞冲突、不回放冒名旧记录。

## 验证

- compiler + authority：96/96 PASS（82 + 14）。
- 全部 R6 workflow：174/174 PASS。
- 前端：175/175 PASS；TypeScript 与 production build PASS。
- 构建代理全量 Python 报告：1058/1058 PASS（核心最终 A/B 修复前的上一轮基线）；最终全仓回归在正式集成后重跑。
- 预检无 torch/CUDA 子进程断言通过。

## 集成边界

本提交是已通过独立复审的核心与 UI 合同库。正式 ApplicationService/API/RunWorkbench 接续、实时 Chromium 和 06A 持久执行是后续集成步骤；核心 PASS 不等于 GPU 训练、模型质量或发布验收。
