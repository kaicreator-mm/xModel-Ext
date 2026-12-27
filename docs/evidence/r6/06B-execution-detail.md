# R6 06B · 执行计划与任务详情证据

## 正式 Web 实现

- 现代 plans 与 legacy runs 共用执行详情：真实 ElementDag、列表和按阶段折叠视图，保留跨组/跨阶段边及上下游跳转。
- 运行按 `created_at DESC`、同时间 `id DESC` 稳定排序；深链包含 project/plan/run/task/attempt，支持刷新、浏览器 Back、query-only 与 legacy 路由。
- 任务详情包含输入、绑定、参数、输出、环境引用、预检快照、全部尝试、检查点/恢复游标和指标曲线；无快照时明确只可重试，不虚构检查点。
- 日志使用服务端游标、limit 分页、断流退避和暂停/恢复跟随；断流保留最后更新时间与游标，重连去重补拉。诊断 Chat 发送前脱敏并持久化。
- 暂停、取消、恢复、重试通过 `/runs/{id}/actions` 携带 `expected_generation` CAS；409 重读，不盲目重放。复制深链、任务详情与日志时脱敏。

## 自动化验证

- 前端全套：198/198 PASS，其中 06B 19 项。
- TypeScript `tsc --noEmit`：PASS；生产 `npm run build`：PASS。
- 06B 包含真实 uvicorn FastAPI TCP 测试：稳定排序/keyset、日志游标、脱敏、CAS 409、真实 CPU 执行、诊断对话和断流恢复。

## 真实 Chromium

环境：Playwright Chromium 151.0.7922.34、真实 FastAPI + SQLite + CPU supervisor 子进程，生产 dist 同源挂载。

- 1280：25/25 PASS；390：28/28 PASS，页面 scrollWidth 不超过 390。
- 两种真实网络故障均验证：route connection reset 与浏览器 offline/online。断流期间写入真实账本事件，恢复后从原游标补拉，序列零重复并收敛至服务端 last_sequence。
- 实测深链冷加载、ElementDag shadow 点击、Back、刷新、复制/新标签页、诊断 Chat 脱敏、日志分页、暂停→恢复产生新 attempt、取消、legacy/query-only 和无效任务深链。
- 两个宽度均 0 pageerror、0 非预期 console error、0 非预期请求失败。
- 可复跑脚本：`tests/ui/integration/r6_06b_browser.py`；临时截图和 JSON：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06b-evidence\evidence\`（临时目录会清理，不是永久发布物）。

## 边界

仅证明 CPU 工程执行和真实 Web 交互。未运行 GPU/V100 训练、模型质量评价或 Drive 回传接收；外部节点只验证真实 WAITING_EXTERNAL、handoff 游标与执行控制。后续 06E/07C/08A/10D 与最终独立代码审查继续覆盖集成边界。

## 最终独立复审（候选 `28eba54`）

独立复审（只读；16 个探针中 15 PASS、1 FAIL 即下述 P2；另跑 `r6-execution-detail-06b.test.tsx` 19/19（含 live FastAPI）、`test_r6_durable_engine*.py` 7+14 全绿）：06B **P0=0 / P1=0 / P2=1**，已修复。

- **P2-1（已修复，`f0d5d0b`）**：服务端日志脱敏只按敏感键名匹配，值内嵌密钥（`token=…`、`api_key=…`、Bearer、`sk-` / `ghp_` / `AKIA`、URL userinfo、PEM 块）从 `/runs/{id}/logs`、`/runs/{id}/tasks/{task}`、`/runs/{id}` 原样返回。浏览器端有 `redactLogText` 第二层补偿（UI 实测安全），但脚本、导出等非浏览器消费方可见明文。现服务端在 `_redact_dag_detail` 的字符串叶子上套用与客户端逐 pattern 等价的脱敏。回归：`tests/api/test_r6_durable_engine_api.py`（三端点九类密钥零泄漏、非密文保留）；`tests/workflow/test_r6_durable_engine_review.py::ServerLogRedactionParityTests`（冻结自 `redactLogText` 的向量，Python / TS 输出逐字一致且幂等）；前端 live 用例的前置断言同步改为「原始 HTTP 已不含密钥」。
- 复审确认：数据全部来自真实持久状态；动作绑定不可伪造（项目边界 404、`expected_generation` 事务内 CAS、双 cancel 幂等、过期 retry 拒绝、重复 request_key 幂等）；URL 同步不改写精确版本深链；派发选项白名单、不夹带授权 / 凭证；工程 CPU 夹具恒 `training_authorized:false`；全库无 `dangerouslySetInnerHTML` / `innerHTML` / `eval`。
