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
