# R6 10A · R41 模板边界回放与独立复审证据

## 回放范围

- 内置 `BUILTIN_R41_JSON` 与冻结 `r41.json` canonical 完全一致；每次调用重新解析，外部修改不污染后续 fixture。
- 799/800/1599/1600 arms 精确为 `[]`、`C0+C25`、`C0+C25`、`C0+C25+C50`，取双向较小合格数。
- C50 真正延迟、RUNNING、WAITING_EXTERNAL、PAUSED、INTERRUPTED 与 RESOURCE_WAIT 均不能冒充 policy skip；只有带理由的显式 `policy_skip_receipt` 才能放行条件父屏障。
- D2 FAILED/CANCELLED/裸 SKIPPED 阻断 E1；明确 policy skip 才可经 `success_or_explicit_policy_skip` 放行。C_select 与 E1 的必需父项不可跳过。
- LR2 无节点、无恢复路径；起点固定 J@3200 与内容摘要，错步数/hash/adapter 均拒绝。无 holdout/Test、付费 API、外部训练脚本、torch/CUDA 或长训练。

## 独立臂与候选图修正

- C0/C25/C50 的模型输入统一 `input.base`，各臂从 J 独立；depends_on 仅保留顺序/比较屏障，不串接前一臂权重。
- C_select 的 candidate 是 multiple 输入，包含 C25.report 与条件 C50.report；C50 执行时是真实候选，显式跳过时产生策略回执。
- Roundtrip `graph_digest` 稳定；删除 C50 候选输入会触发 PREMATURE_SELECTION，不能只删 depends_on 绕过屏障。
- D1/D2 预算进入 plan.parameters 与图节点，超上限拒绝；parameter_preview 明确 `runtime_consumed=false`，不宣称后端已消费训练超参。

## 验证

- R41 boundary replay：14/14 PASS。
- template graph + plan compiler + R41 联合：138/138 PASS。
- 独立 focused 复审：**PASS**，覆盖独立 J 输入、C50 候选、roundtrip、缺候选防护、预算边界、无 holdout/Test 与无外部训练/CUDA。
- 精确提交 `d688ac8159fd3edebbe80252f9d66ef092bb4310`（tree `61ae91138e22d90a4a47cbceba1fca3b6cb486ff`）在隔离 detached worktree 的干净全量回归：**1091/1091 PASS**（637.102 秒），未包含当时未提交的 06A 文件。
- 相关旧 supervisor/recovery 与 template API 回归保持通过。
- 摘要：fixture `e29305409897bd5136311cc2e372fadc092e33ba8e4e646364f3ec6f652ea8a7`；template `56f9a527e66f0c0b6795bcf81c6d6943f44db71aef6f9814d3a3dffea9668056`；graph `f686b0e28ce984510bbbc512dac2a27715879be3d3bea7a6ae5884de7b7a54c5`；DAG `8658e0d24e9a67ead88ae56a599fa9fdfe61e7b822adc59eae0c68b917057e05`。

## 边界

本证据是 CPU gate-only 与 05C 实例化回放，不证明 R41 长训练、真实模型质量、GPU、移动部署或发布就绪。`template_graph.py` 与相关契约/API 测试由协调者纳入 10A 集成范围。
