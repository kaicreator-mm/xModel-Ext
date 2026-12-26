# R6 03D · 内部生成工作流交付与独立复审证据

## 交付范围

- 数据集 Chat / 表单 proposal → 不可变 `GenerationTemplate` → 试产、审核、分批、去重、定向修复 → typed FIT 候选版。
- 付费/hosted 默认禁止；服务未绑定本地 teacher 时真实返回 `HOLD LOCAL_TEACHER_NOT_CONFIGURED`，候选与版本均为空，不伪造生成。
- `pilot_only` 成功进入 `PAUSED_AFTER_PILOT`，不发生产、不发布；`resume_after_pilot` 同教师复用试产回执，换教师必须重新试产。
- run/status/retry/repair/candidate 全部项目隔离；owner + lease_generation fencing、原子终态、取消事务裁决、retry/repair 预算、批次来源和 append-only attempt 证据完整。
- registry 采用待发布日志与对账；物理孤儿保留但标为 `ORPHANED / complete=false / published=false`，重试复用同一 version_id，不重复发布。
- 真实 source 采用数据集级 `DERIVED` 与池级 `source_pool` 声明，不伪造逐行单父关系。候选仍 `data_admission=UNKNOWN`、`training_authorized=false`。
- 正式 `/generation-studio` service/API 与数据集页已接入；模板声明可被 05A/05C 编译，但实际生成执行明确标注为 studio 批次状态机，不冒充直接执行 05A DAG 节点。

## 验证

- 核心：46/46 PASS，覆盖试产不通过、定向修复、批次重放、并发 fencing、预算、教师切换、发布对账与血缘。
- 真实 ApplicationService + FastAPI TestClient + SQLite/Parquet：10/10 PASS。
  - form / confirmed Chat 规划、普通 DRAFT 拒绝、执行与读取、跨项目 404。
  - request_key 异常重放保持相同 HTTP 状态和正文且零重新执行。
  - ORPHANED 物理记录保留展示，绝不显示为正常绿色 COMPLETE。
- 前端：175/175 PASS；`tsc --noEmit` PASS；production build PASS。
- 真实 Chromium：`03D-generation-browser-report.json` 9/9 PASS，1280×900 与 390×844。
  - 表单规划、模板和 DAG 摘要、独立校验、显式批准、HOLD 零候选。
  - 390px `scrollWidth=390`，console/page/request errors 均为 0。
- 联合相关回归：261/261 PASS（构建代理报告）。
- 最终 focused 独立复审：**PASS**。六项剩余问题全部独立重放通过，审查哈希与当前最终 03D 文件一致。

## 重要审查历史

最初及第二轮独立审查发现的项目越权、摘要绕过、取消竞争、多实例冲突、教师切换、集成断链、试产预算与孤儿展示等问题均记录于 `03D-review-changes-required.md`。这些问题没有被全量测试的高通过数掩盖；全部修复并追加负例后才取得最终 PASS。

## 未证明范围

- 默认 CLI 未注入本地 teacher，因此浏览器中的真实生成是 `NOT_RUN_LOCAL_TEACHER_NOT_CONFIGURED`；HOLD 不是生成成功。
- 未调用真实 DeepSeek、未使用 GPU、未声称本地大模型生成质量或 FIT 语义准入。
- 03D 候选不会自动写入 legacy v1 JSONL 表，不自动获得训练资格；v2 typed FIT 候选在专属列表预览和导出。
- 全仓最终集成回归与后续 05C/06A/10B 验收按各自节点重新执行。
