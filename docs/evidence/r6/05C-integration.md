# R6 05C · 正式 plans 集成与 Chromium 证据

## 正式集成

- `POST /plans/preview`：纯 `compile_plan` 无写预览，不进入可信计划存储。
- `POST /plans`：校验 preview digest 后固定当前计划版本，写入 PlanRevision/Preflight；不同模板/输入使用独立 lineage，不扫描全项目最新计划作父版本。
- `POST /plans/{plan_id}/confirm`：显式确认，服务端 actor 签发可过期/可撤销记录；撤销或过期后重放拒绝，不谎报 `confirmation_valid=true`。
- `POST /plans/{plan_id}/runs`：严格请求并携带有效 confirmation_id，按 digest 做 live FIT/环境/输入上下文复核；仅写入 append-only HOLD 运行意向，失效确认重放同样拒绝。
- RunWorkbench 正式 plans 页复用 RunPreflight，提供真实资产只读选择、bindings 草稿、图/参数/差异/成本预览和显式确认。旧 `/runs` 路径保持兼容。
- 不启动 supervisor、不分配 CUDA、不自动训练：`state=HOLD`、`runnable=false`、`training_authorized=false`、`autostart=false`。

## 验证

- 真实 FastAPI：12/12 PASS（含一个真实 uvicorn TCP 用例），覆盖跨项目、快照过期、确认过期/撤销、live FIT 撤销、seed/binding/digest 漂移、SQLite 正文篡改、幂等重放、未固定计划和严格权限字段拒绝。
- 相关 Python：124/124 PASS；追加 environment/objective/method API 9/9 PASS。
- 前端：178/178 PASS；TypeScript 与 production build PASS。
- 核心独立 focused 复审：PASS（见 `05C-plan-compiler.md`）。
- 真实 Chromium：`05C-plan-browser-report.json` 12/12 PASS，1280×900 与 390×844。
  - 通过正式模板 API 登记数据模板，预检 READY。
  - 显式确认后提交返回真实 run_id 和 `state=HOLD`，未自动执行。
  - 改 seed 后旧确认失效、提交禁用；重预检产生新 plan_digest，可重新确认。
  - 390px `scrollWidth=390`，console/page/request errors 均为 0。

## 边界

HOLD 只是通过复核的运行意向，不是训练执行。06A 负责持久执行引擎，06C/07B 负责训练适配和设备租约。数据任务浏览器路径不证明真实模型微调、GPU、模型质量或发布就绪。
