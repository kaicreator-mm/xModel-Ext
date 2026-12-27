# FIT 请求级凭证闭环 · 独立安全审查回执

绑定提交：`8580afd8b51f90a36487b7112f2f26b36ae5420d`；后续 `0dc8adc` 仅稳定 direct-dispatch 测试等待。

**独立安全审查：PASS，P0=0、P1=0、P2=0。**

- 凭证只随请求进入 verifier，不进入 plan/preflight/confirmation/run intent/digest、SQLite/WAL/events/logs、DOM/URL/localStorage/sessionStorage/cookie；HMAC key 不离开服务端。
- selector 按 ViewRef digest→direction→id 精确解析，缺/错/跨 view/跨项目/错 authority/异密钥均 fail-closed；单凭证不会借给另一视图。
- preview/save/confirm/HOLD/显式 dispatch 及所有 replay 都实时复核，服务重启后不记忆凭证；`request_digest` 不含 secret。
- abort/dispose/清除/项目切换中止在飞请求并清除内存，迟到响应按 epoch 丢弃；非 FIT 无凭证路径保持兼容。
- 仅 CPU 工程 handler，GPU/环境探针零调用。GenerationStudio 首载并发 RLock 与旧经验入口 `training_authorized=false` 同时验证。

独立复跑：FIT API 4/4、非 FIT plan compiler 82/82、UI 6/6、live HTTP 1/1；实现方总验证为 Python 137/137、相关 TypeScript 52/52、Chromium 654/654（1280 与 390 均 COMPLETE、页面宽 390）。证据：`fit-credential-browser-report.json` 与 8 张无 secret 截图。

边界：未接外部 KMS/远程签名服务，测试使用真实 HMAC 临时密钥和真实 parquet/view；未启动真实训练或 GPU。测试专用 fixture 材料仅在临时目录，不能视为生产凭证或外部机构授权。
