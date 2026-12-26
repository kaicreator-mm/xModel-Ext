# R6 09A · 经验账本证据

## 实现边界

- `attemptEvent → Fact`：按 attempt 聚合开始、提交、失败、取消、中断与 receipt 失效事件；无 attempt 的策略跳过、阻塞和条件错误使用独立 task subject，不伪造执行尝试。
- `runTerminal → Experience`：终态同事务先结算此前事实，再写运行经验；同一终态 epoch 去重，真实 retry/resume 保留历史并开启新 epoch。
- SQLite outbox 与 06A events 同事务写入；提交前失败一起回滚，提交后未投影的 PENDING 行由重启补偿处理。Fact、Experience 事实核心及摘要是 append-only；异步 LLM 分析不修改事实。
- 六维记录版本、参数、环境、资源、指标与恢复位置。缺失 receipt、快照、指标或历史字段保持 `None/{}` 并进入 `unknown_fields`，不从完成状态推断质量收益。
- 所有事实、经验和 outbox 均按项目隔离；跨项目读取和原始 SQL 跨项目写入被拒绝。

## 验证

- 第四轮纯确定性投影后 09A 专项：**41/41 PASS**（新增 6 个重复事件/abort 中间态/审计防自洽篡改/启动顺序回归）；reviewer 同集 15 文件：225/225 PASS，追加 06A API/review API/V100 experience：13/13 PASS，合计 **238/238 PASS**。
- 二次修复后 09A 专项：35/35 PASS；reviewer 同集与追加组合：232/232 PASS。
- 首次修复后 09A 专项：29/29 PASS；06A/07B/05C/经验相关组合：203/203 PASS。
- 首轮 reviewer 原始 `repro.py`（A/B/C/C2/D/E/F）与 `envcheck.py` 原样复跑及逐字段断言全部 PASS；删除 Experience/终态 outbox、错接 fact_id、篡改 attempt 状态均使 audit `ok=False`。
- 事件逐项审计覆盖：混合终态 15 条事件、3 个 attempt Fact、2 个 task Fact、1 个终态 Experience；失败后重试成功与注入重复事件保留 2 个 attempt Fact、2 个终态 Experience，重复终态指向同一经验而不新增记录。
- pre-09A 数据库升级前生成 `workspace.sqlite3.pre-r6-experience`；冲突 VIEW 导致 SCHEMA 整体回滚，原 runs/events/task_attempts 内容不变。

## 独立审查

前三轮独立审查均为 FAIL；第三轮 `bc4d59b` 暴露重复事件回放、启动 backfill 前抢跑、无证据 abort 和自洽篡改审计盲区。第四轮已改为**纯确定性事件投影**：重复事件按内容规范化，Fact body/span/版本不依赖 PENDING 子集；启动先 backfill 再 drain；无状态证据保持 UNKNOWN/PENDING；审计独立重算精确 Fact 与 attempt 集合。Reviewer 第三轮原脚本逐项转绿，同一字节分叉的全量版本与最新行一致，合法重签但漏 attempt 的 Experience 会审计失败。41 项专项和 238 项相关回归通过，待第四轮独立复审。

## 未证明项

本节点只证明离线 CPU 事实持久化与恢复语义。未调用真实 LLM，未启动 GPU 训练，也不构成模型质量提升证据。检索、Chat 引用、模板提取和首页展示由 09B/09C 另行验证；最终稳定候选仍需全量 Python 回归。
