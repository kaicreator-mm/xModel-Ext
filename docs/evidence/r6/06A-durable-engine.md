# R6 06A · 持久执行引擎与故障恢复证据

## 实现

- `planDigest + requestKey → Run + Attempt + Event`，复用 runs/events/stage_receipts、RunSupervisor 与 07B lease generation，不建立第二套执行系统。
- 双击同键幂等、异内容冲突、跨项目隔离；事务领取、按输出摘要提交、条件跳过与外部等待、终态事件和分支独立推进。
- 断电/硬杀恢复只重放已验证产物；删除或篡改产物会 fail-closed，只有显式 retry 才能以新 attempt 重跑。历史 stage_receipts 不覆盖，当前回执按 task_attempts 追加保存。
- 过期/旧代 worker 的 commit/fail/abort 均被 run owner、attempt generation 与 07B lease 双围栏拒绝；外部 live 租约不被强释，子进程自然退出码 0。
- 取消与完成按事务先后裁决，run 终态事件恒为账本最后一条；条件异常按任务隔离，健康分支继续，修正 facts 可重试。
- 05C HOLD 仅通过显式 dispatch 和 live FIT/环境/确认复核进入白名单 CPU 工程 handler；训练能力无 handler 时停泊，不自动训练或分配 GPU。

## 独立审查

最终独立复核：**P0=0、P1=0、P2=0**。

曾发现并修复：首次 handoff 未预览内容绕过、过期 worker 写状态、取消被完成覆盖、恢复不核磁盘产物、条件异常拖垮全图、StateConflict NameError、外部租约强释、worker 误杀、重试/handoff 映射、stage 深链旧 runs 回归等。每项均追加负例后关闭。

## 验证

- 06A 专项：36/36 PASS（双击、断电、重复回传、取消、条件跳过、外部等待、lease 竞争、P2 closeout）。
- 旧 stage 深链与 native fixture/local evaluation 联合：41/41 PASS。
- 受影响恢复/07B/05C 回归：138/138 PASS；独立故障注入：31/31 PASS。
- 最终稳定候选全量 Python：**1127/1127 PASS**（731.565 秒）。

## 边界

仅证明 CPU 工程执行、持久恢复和准入语义。真实 GPU/V100 训练、06C 后端适配、模型质量、Drive/Gemini 和 06B 浏览器旅程均另行验证。HOLD/显式 dispatch 不构成训练授权或发布就绪。
