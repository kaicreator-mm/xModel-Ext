# R6 03D · 独立审查 CHANGES_REQUIRED

- 基准：HEAD `c9a5a56d47a97cea1a4527826247eece7863c235` 加未提交 03D 工作树。
- 独立审查：只读，使用额外负例脚本；未调用付费 API、真实大模型或 GPU。
- Issue 记录：#125 comment `8083725759`。

## 已通过的事实

- 原有 03D 测试 20/20、相关回归及协调者全量 Python 963/963 PASS。
- 在受信进程内适配器边界下，付费/远程三门未发现绕过；候选版本保持 `data_admission=UNKNOWN`、`training_authorized=false`。

## 阻塞结论

独立负例实际复现了主路径测试未覆盖的问题：

1. Chat 草案缺键可跳过 digest 重算，篡改 proposal 仍冒名原摘要。
2. run/status/retry/repair/candidate 读取与操作缺少完整项目隔离。
3. 终态分两段事务，崩溃后可永久重放空 COMPLETE；RUNNING 可返回旧结果。
4. 取消与完成无事务裁决；最后一批执行中取消仍可 COMPLETE 并发布。
5. 多实例无 owner/generation fencing，存在误中断、seq 冲突和旧 attempt 覆盖。
6. retry 绕过预算和选择器约束，可重做健康批次。
7. pilot 通过只保存布尔值，更换教师可跳过重新试产。

另有审核合并、跨批去重、候选血缘与失败状态、标准 TemplateRevision 编译、模板 parent/digest、来源清洗和 prompt 行注入等 P2。

## 处置

API/UI 集成已暂停，核心退回修复；必须将上述负例纳入正式测试并独立复审。全量测试 PASS 不等于本审查 PASS，03D 不得关闭。
