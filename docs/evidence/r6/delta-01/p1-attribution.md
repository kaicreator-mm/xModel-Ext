# P1-03 训练归因（R6 delta-01）

> 父任务 #106 · PR #108 · 分支 `task/i106-r6-local`。

## 1. 缺陷（独立验收）

- C0（纯历史对照臂）在模板里不是对照：归因没有“数据增益”这一项，C0 甚至可能被当成候选采纳。
- 多个条件同时变化时仍给出单变量结论；训练参数里混入结果字段；“token 数”被当成独立的预算变量，使 C0 vs C25 的纯数据差异被判成多变量。
- 训练归因里的 `manifest_digest` 写成固定的 `"fit_dataset"`，不是真实清单摘要。

## 2. 交付

| 文件 | 内容 |
|---|---|
| `src/xmodel_ext/workflow/attribution.py`（新） | `report_identity` / `training_identity` / `arm_evidence`（训练身份含 base、数据清单、方法参数、步数、seed、预算摘要）；`comparability` 严格可比门（协议审计 + 同一评测集 manifest + 同一角色 + 指标完整）；`_differing_conditions` 显式条件优先、再训练身份，任一侧未知的条件**上报而非假设相等**；`_CONDITION_GROUPS` 把同一实验变量的多个侧面归为一组（`mobile_percent/history_draws/mobile_draws/mobile_fraction/actual_mobile_share/rows_in_pool/requested/scope/manifest_digest/actual_tokens → data_composition`，`steps/max_steps/actual_updates/budget_digest → training_budget`，seed / base / adapter / rank / lr 各自成组）；`_causal_strength`：无差异 `NO_CONDITION_DIFFERENCE`，有未知条件或多组 `MULTI_VARIABLE_OBSERVATIONAL`，恰一组 `SINGLE_VARIABLE`；`compare_arms` / `attribute_training_effect`（data_gain = C25 vs C0，net_gain = C25 vs J@3200，dose_gain = C50 vs C25 仅当 C50 运行）；`decide()` 冻结规则 + 负向经验块；原生 HF 回执里嵌套的 `contracts.TrainingReceipt.budget_digest` 现在被正确读取（之前顶层为空导致所有比较被判 MULTI） |
| `src/xmodel_ext/contracts/builtin.py` | R41 模板 C_select 增 `control_inputs: ["C0.report"]`、`comparison_only: ["C0"]`、三条 `attributions`（data_gain / net_gain / dose_gain 及含义） |
| `src/xmodel_ext/contracts/template_graph.py` | 编译器校验对照边：对照必须是上游、且不能同时是候选；对照边不进入候选集合 |
| `src/xmodel_ext/workflow/handlers.py`（selection.winner） | 用模板的 control/candidate/reference 引用构造证据，`decide(...)` 的 `comparison_only=["C0"]`，归因记录写入决策；训练参数只含条件字段，臂事实与 `manifest_digest`/`actual_tokens` 全部归入 `data_composition` |

## 3. 验证

`tests/workflow/test_r6_attribution.py`（13 项，PASS）：指标按行加权且完整；三项归因在单变量数据增益下计算；只改 C0 只改数据增益；缺 C0 不产生数据增益归因（`CONTROL_MISSING`）；C0 得分最高也不能获胜；获胜遵循 J-or-safe-winner 规则；任一方向回退即不安全；对照报告不匹配拒绝比较；不同评测集永不比较；回退成为负向经验而无增益保持中性；多个条件变化记为 observational；模板把 C0 接成只作对照；拒绝“对照同时是候选或不是上游”的模板。

真实 CPU 闭环（`tests/api/test_r6_real_cpu_closed_loop_api.py::test_01`）在真实训练产物上复核：C0 vs C25 的 `condition_differences` 全部落在 `data_composition` 一组（`actual_mobile_share` 0.33 vs 0.0、`mobile_fraction` 0.25 vs 0.0、`requested`、`scope`、两份不同的真实 `training.manifest_digest`、`param.actual_tokens` 198 vs 190、`param.manifest_digest`），`changed_variables == ["data_composition"]`，`causal_strength == "SINGLE_VARIABLE"`；结论文本含 `C25−C0`；C0 只作对照、决策 `REGRESSION_RETAIN_J`、`training_authorized=false`、`adoption=HUMAN_DECISION_ONLY`；负向结论进入经验账本并可被下一轮模板检索（`ExperienceAdvisorService.search` 的 `items` 与 `run_experiences[].has_negative_result`）。

R41 边界回放（`tests/workflow/test_r6_r41_boundary_replay.py`，更新后 PASS）与模板图测试（`tests/contracts/test_r6_template_graph.py`、`test_r41_template_enrichment.py`）保持通过。

## 4. 边界

归因只在报告可比时计算；不可比、缺对照、剂量未运行分别如实记 `REFUSED` / `NOT_COMPUTABLE` / `NOT_APPLICABLE`，不补写结论。
