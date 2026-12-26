# R6 09B · 独立复审记录（三轮）

对象：检索与经验建议（`advisor_r6.py`、`experience_advisor.py`、`ExperienceAdvisorPanel` 及其严格 TS 解析、正式 `App.tsx` templates 挂载）。DAG 策略 `review: required`。

## 轮次与结论

| 轮次 | 审查对象 | 结论 | 记录 |
|---|---|---|---|
| 第一轮 | `11a085d` | CHANGES_REQUIRED：P1=10 / P2=10 | `59e0f6b`、`09B-retrieval-template-extraction.md` |
| 第二轮 | `30f1e1d`（代码 = `799072b`） | CHANGES_REQUIRED：P1=2 / P2=6 | `75836da` |
| 第三轮 | **`ca06c885c759db0231c8e6f6bf62c785f045903c`** | **PASS：P0=0 / P1=0 / P2=4（均非阻塞）** | 本文 |

第三轮为独立上下文的只读复审，逐项独立构造负例、崩溃窗口与重放探针，未采信 Builder 自测。

## 第三轮独立验证要点

1. **默认严格领域**：目标领域无精确匹配时，即使跨领域正例达到多运行门槛，`retrieve_facts` matched=0 且 advice 为 `NO_SIMILAR_EVIDENCE`、`suggestions=[]`、`domain_fallback_used=False`；检索与建议一致。显式 `allow_domain_fallback=true` 仅附列 `CROSS_DOMAIN_REFERENCE_HYPOTHESIS`（`promoted=False`、`suggested=False`、不入 `positive_refs`），仍不晋级；非布尔标志被拒。
2. **提取幂等**：`request_digest` 绑定规范化 `session_id`、`persist_chat` 与实际预留 revision；session/persist/title 翻转均 409；全部预校验先于预留写入；崩溃于预留后保存前，重试 409 `REVISION_CONFLICT` 而不重读 head。
3. **Pending Chat 恢复**：不同语义重试 409，原 `payload_digest` 逐字节不变、`response_json` 仍为 NULL；源码无任何 `SET payload_digest`。
4. **拒绝账本优先**：临时记录与账本发射同一 decision digest；`after.advice_digest` 等于纯账本重算；每个建议状态恰一个 Chat revision（重放、跨时钟 +10s 均不膨胀）；账本篡改 `DECISION_LEDGER_INTEGRITY_ERROR`。两个崩溃窗口重启后一致且同键重试自愈。
5. **advice_digest 稳定**：跨墙钟相等；篡改 `evaluated_at`、嵌套 `age_seconds`、`chat_session_id` 仍通过验证（按 L2 规则排除），篡改状态/建议值/原因码均失败；已提交 fixtures 逐字节重算一致。
6. **引用与脱敏**：Chat refs 恒为 5 键 RevisionRef，kind ∈ {template, plan, objective, environment}，project 锁定，伪造 id/digest/revision/跨项目全部丢弃；空 `model_hay` + model 过滤 fail-closed；`unbound_fields` 仅含 secret/path。
7. **正式应用**：`r6_09b_browser.py` 在正式 `App.tsx` 生产包 + stock `create_app` 上 1280/390 各 35/35，共 **70/70**，无 mock 路由、无环境探针调用、无 5xx/pageerror；跨项目 404、项目切换重置、刷新后账本抑制恢复。

独立运行：探针 22/22；focused Python 48/48；全量前端 315/315（09B 专属 14/14）；浏览器 70/70。

## 非阻塞 P2（保留跟踪）

- `_strip_volatile_wall_fields` 在任意嵌套层排除五个易变键名；若用户参数恰与这些键同名会脱离摘要覆盖（当前无校验禁止）。可选加固：限定排除位置。
- in-domain `PARAMETER_HYPOTHESIS` 的 `OBJECTIVE_DOMAIN_FALLBACK` 附加码为死分支，无行为影响。
- `diff_advice.parameters` 跨任务按字段合并，歧义由 `parameters_by_task` 消除。
- 拒绝后 `advice_with_chat` 复用内容寻址键会重放带拒绝前缀的草稿文本，属披露设计。

## 边界

`real_llm=NOT_RUN`、`real_gpu=NOT_RUN`、`adoption=NOT_DETERMINED`。建议、拒绝与模板提取均不授予执行、训练、采纳或部署权限。
