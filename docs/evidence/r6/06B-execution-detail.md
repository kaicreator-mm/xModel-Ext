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

### 增量复审后的补全（终审后第四个提交）

独立增量复审判定 P2-1 关闭，同时指出同类残留（P3）：`attempts[].error_detail` 与 `/runs/{id}` 的 `stages[].receipt` 不经服务端脱敏，引擎异常串里的密钥会到达非浏览器消费方；另指出服务端按键脱敏缺少客户端 `safeTokenCountKey` 的数值豁免（装饰性过度脱敏）。处理：

- 服务端脱敏覆盖面扩到读模型里全部由执行产生的文本：任务 `outputs` / `output`、`stages[].receipt`、`attempts`（经 `_dag_attempt_brief` 单点）、任务详情的 `task` / `parameters` / `input_refs` / `bound_inputs`；`handoffs` 行刻意保持原样（其中的 payload 与 cursor 是需要原样回传的服务端数据，不是执行日志）。
- 键名脱敏加入与客户端一致的 token 计数豁免：`supervised_tokens` / `max_tokens` / `token_count` / `tokens` / `n_tokens` / `num_tokens` / `tokens_used` / `total_tokens` 为数值或 `null` 时保留，其余敏感键名仍整体脱敏。
- 回归：`tests/api/test_r6_durable_engine_api.py::test_run_read_models_redact_secrets_in_outputs_receipts_and_attempt_errors`（真实 CPU 运行后在 `/runs/{id}`、`/runs/{id}/tasks/{task}`、`/runs/{id}/logs` 三处零泄漏，计数键保留数值，attempt 错误串脱敏）。

### 第五个提交后的补充（`b6253e0`）

- 第四个提交 `bf2d947` 的全量门禁发现它把 08A 的节点引用评测打坏（进程内消费方经脱敏后的任务详情读到 `***REDACTED***`，详见 `08A-independent-evaluation.md` 的终审后增量一节）。第五个提交把「是否脱敏」做成 `dag_run_task_detail` 的显式开关：HTTP 默认脱敏不变，只有受信任的进程内读者关闭；`node` / `task` / `input_refs` / `bound_inputs` / `parameters` / `output` / `events` / `attempts` 走同一开关。
- 独立增量复审（Delta-4，在 `bf2d947` 上）另报 1 个 P2：任务详情的 `handoffs` 行是原始整行，`return`（worker 产出）与 `preview.payload`（外部载荷）在同一响应里未脱敏，而相邻的 `output.outputs` 已脱敏。`b6253e0` 让任务详情与 `GET /api/v1/projects/{pid}/dag-handoffs/{handoff_id}`（协调者复核时发现的同源面）都经 `_redact_handoff_row`：只脱敏 `preview` 与 `return` 两个载荷载体，`cursor`（含 `handoff_contract`）、ids、digests、`mapping_revision` 逐字节不变。**未改**：`handoff/preview` 响应对调用方刚提交的 `payload` 的原样回显——这是对请求方的回显而非泄露，重放路径要求调用方提交同一 payload 才能匹配 `preview_digest`。
- Delta-4 的 P3：服务端键名脱敏表（8 个子串）窄于客户端 `sensitiveDagKey`（15 个子串 + `auth` / `pwd` / `bearer` 精确匹配）。`b6253e0` 起两侧逐键一致（`cookie`、`authorization`、`passwd`、`access_key`、`client_secret`、`privatekey`、`apikey` 等键名在服务端也整值脱敏）。Delta-5 复审对真实响应键做了独立 grep：唯一含新增子串的读模型键是 `six_direction.py` 准入回执里的 `data_admission_is_not_execution_authorization`——该回执端点不经 `_redact_dag_detail`，digest 校验在原始行上完成，当前无影响；若未来被路由进脱敏面，其布尔值会显示为 `***REDACTED***`，记为 P3 备案。
- 回归：`tests/workflow/test_r6_durable_engine_review.py::ServerLogRedactionParityTests::test_server_key_redaction_matches_frozen_client_decisions`（期望值由 tsx 运行 `apps/web/src/api.ts` 的 `redactSecrets` 对同一键表导出后冻结）；`tests/api/test_r6_durable_engine_api.py::test_task_detail_redacts_handoff_payloads_while_trusted_read_keeps_real_values`；`r6-execution-detail-06b.test.tsx` 19/19（含 live FastAPI，`handoffs[0].cursor` 契约断言不变）。
