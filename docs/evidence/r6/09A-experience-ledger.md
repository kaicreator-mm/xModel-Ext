# R6 09A · 经验账本证据

## 实现边界

- `attemptEvent → Fact`：按 attempt 聚合开始、提交、失败、取消、中断与 receipt 失效事件；无 attempt 的策略跳过、阻塞和条件错误使用独立 task subject，不伪造执行尝试。
- `runTerminal → Experience`：终态同事务先结算此前事实，再写运行经验；同一终态 epoch 去重，真实 retry/resume 保留历史并开启新 epoch。
- SQLite outbox 与 06A events 同事务写入；提交前失败一起回滚，提交后未投影的 PENDING 行由重启补偿处理。Fact、Experience 事实核心及摘要是 append-only；异步 LLM 分析不修改事实。
- 六维记录版本、参数、环境、资源、指标与恢复位置。缺失 receipt、快照、指标或历史字段保持 `None/{}` 并进入 `unknown_fields`，不从完成状态推断质量收益。
- 所有事实、经验和 outbox 均按项目隔离；跨项目读取和原始 SQL 跨项目写入被拒绝。

## 验证

- 二次修复后 09A 专项：**35/35 PASS**（新增 6 个延迟切片/字节分叉/审计完备性公开 API 回归）；reviewer 同集 15 文件：**219/219 PASS**，追加 06A API/review API/V100 experience：13/13 PASS，合计 **232/232 PASS**。
- 首次修复后 09A 专项：29/29 PASS；06A/07B/05C/经验相关组合：203/203 PASS。
- 首轮 reviewer 原始 `repro.py`（A/B/C/C2/D/E/F）与 `envcheck.py` 原样复跑及逐字段断言全部 PASS；删除 Experience/终态 outbox、错接 fact_id、篡改 attempt 状态均使 audit `ok=False`。
- 事件逐项审计覆盖：混合终态 15 条事件、3 个 attempt Fact、2 个 task Fact、1 个终态 Experience；失败后重试成功与注入重复事件保留 2 个 attempt Fact、2 个终态 Experience，重复终态指向同一经验而不新增记录。
- pre-09A 数据库升级前生成 `workspace.sqlite3.pre-r6-experience`；冲突 VIEW 导致 SCHEMA 整体回滚，原 runs/events/task_attempts 内容不变。

## 独立审查

首轮独立审查 **FAIL（P0×2、P1×4、P2×3）** 后，九项直接问题及其复现均已修复。绑定 `6f7c777` 的二次独立复审在干净提交树上仍为 **FAIL（新 P0×1、P1×2、P2×1）**，发现延迟投影跨终态错链、后续 epoch receipt 污染、attempt 口径混排与 span 元数据问题。二次修复已改为确定性 as-of 事件切片、禁止读取当前 `dag_tasks` 借回执、统一截至终态的全 attempt 口径并补严格任务完备性审计；同一 SQLite 字节级分叉的即时/延迟 Fact full-body digest 完全一致，不同 project/run digest 必不同。35 项专项和 232 项相关回归通过，待新 SHA 的第三轮独立复审。

## 未证明项

本节点只证明离线 CPU 事实持久化与恢复语义。未调用真实 LLM，未启动 GPU 训练，也不构成模型质量提升证据。检索、Chat 引用、模板提取和首页展示由 09B/09C 另行验证；最终稳定候选仍需全量 Python 回归。
