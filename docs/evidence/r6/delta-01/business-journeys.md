# 业务闭环 Chromium 旅程 J01–J07 + J01R（R6 delta-01 · D04）

> 脚本：`tests/ui/integration/r6_delta_business_loop_browser.py`（新；既有 17 条旅程脚本未改动）。真实栈、零响应 mock：真实 uvicorn + 官方 Vite 产物、真实 worker 子进程（真实 CPU 优化器步、checkpoint、续训、chrF++ 评测、真实合并/登记、经验账本）、真实 Playwright Chromium，1280×900 与 390×844，视频录制、console/network/pageerror 全捕获。
> 机器可读报告：`business-journeys-report.json`；截图 `business-*.png`；390 溢出度量的元素清单在同目录 `business-*-overflow-pass*.json`（仅溢出时产生）。
> J01R 需要真实网络（Hugging Face）：远端不可达时如实记 NOT_RUN 并保留实际响应，绝不计为 PASS。

## 1. 范围声明（夹具 / 真实 CPU 训练 / GPU 训练 / 正式研究训练严格区分）

| 类别 | 本旅程 |
|---|---|
| 夹具 | tiny llama（随机初始化）与 4 条句对级的合成 FIT/DEV 数据，仅用于让链路真实跑通 |
| 真实 CPU 训练 | **是**：`native_hf.train` 在 worker 子进程里执行真实优化器步、真实 checkpoint 发布与续训（`evidence_scope=CPU_FIXTURE`），整轮约 30 s |
| GPU 训练 | **NOT_RUN**（见 `hardware-validation.md`） |
| 正式研究训练 | **NOT_RUN** |
| 模型质量 | **FIXTURE_NOT_QUALITY_EVIDENCE**：选择结果是夹具的真实结论（本轮 `J@3200` / `NO_GAIN_RETAIN_J`，不同运行可能为 `REGRESSION_RETAIN_J` 负向结论），不是任何质量提升或下降的证据 |
| 远端资产 | J01R 获取的是公开的小型测试资产 `sshleifer/tiny-gpt2`（9 文件 4.7 MB），只用于证明“导入 → 获取 → 登记”链路真实可用，不进入训练 |

## 2. 旅程与检查（1280 / 390）

| 旅程 | 1280 | 390 | 真实 UI 步骤 |
|---|---|---|---|
| J01 模型导入（本地路径） | 7/7 | 7/7 | 模型库页本地路径导入：preview 状态标签 → commit → 自动进入详情；详情显示真实身份（manifest digest、文件列表）且不声明可训练/可运行；列表按实体过滤并可点开 |
| J01R 远程模型导入（P1-01） | 5/5 | 2/2 | **1280**：输入 HF 标识 → 只读 preview（`REMOTE_METADATA_ONLY`、`usable=false`、远端可达、revision/文件数/字节数可见，零下载）→ 点击“获取到本地” → **确认弹窗**（文件数、总大小、写入服务端本地缓存）→ 确认 → `POST /imports/acquire` 202 `ACQUIRING` → 页面轮询记录直到 `LOCALIZED` 且逐文件完整性 verified → 从本地缓存重新 preview（`PREVIEW_READY`、`usable=true`）→ 显式 commit → `REGISTERED`、`bytes_verified`。**390**：字节已在应用缓存（1280 步骤获取），页面显示“获取不可用：文件已在本地：无需获取，可直接校验并登记”、无获取按钮、本步骤 **0 次** `POST /imports/acquire`，commit 幂等（同一实体、同一 revision） |
| J02 数据集导入 | 6/6 | 3/3 | 数据集页导入历史/手机两份 FIT JSONL：preview 与详情都标明“登记 ≠ FIT 准入”（`data_admission UNKNOWN`）、方向 zh-my/my-zh 可见、不授予训练权；4 个视图的 HMAC 准入经真实 HTTP 完成（产品当前没有准入的 UI 面，如实说明） |
| J03 训练模板 | 3/3 | 3/3 | 训练模板页列出项目内 R41 模板，臂节点 C0/C25/C50 与 D 分支可见，参数可见 |
| J04 执行计划 | 16/16 | 9/9 | 执行计划页：读取真实资产目录 → bindings/overrides → 预检 READY → **执行路径覆盖卡片**（摘要“路径完整”、12 个节点、各节点 handler 可见、必经节点全部“真实实现”、D 分支按策略跳过）→ 保存（POST /plans 200 且带 coverage）→ 确认（服务端回执）→ 提交 202 HOLD（不自动启动）→ 负向子检查：以 `cpu_engineering` 派发被 409 拒绝，UI 显示“派发被拒绝”的逐节点覆盖（缺失节点、`HANDLER_NOT_AVAILABLE`），且未物化任何 DAG 运行 |
| J05 成功闭环 | 21/21 | 5/5 | `native_hf` 派发 202 → 真实 CPU 闭环 COMPLETE（12 个节点状态齐全、无 GPU 标志）→ 06B 面板逐节点 attempts/receipts（C_smoke、C0）→ C_select 决策与 E2 结果可见、D1 跳过原因可见 → 真实 REGISTER_ADAPTER→MERGE（merge 回执）→ 模型库出现 adapter 与 merged 两个实体 → merged 详情：身份、血缘父链、**训练来源 run_id** → 09B 经验面板能检索到本次运行的经验与 C_select 事实 |
| J06 失败闭环 | 8/8 | （由 J05/J07 的 390 视图覆盖） | handler 产物落盘、选择报告归档存在、E2 保留基线未错误采纳、`adoption=HUMAN_DECISION_ONLY`/`training_authorized=false`、经验账本镜像决策、可被 advisor 检索、UI 处处显示未授权训练、0 GPU 租约 |
| J07 执行恢复 | 9/9 | 1/1 | 新 HOLD + 派发 → `kill_before_commit=C0` → UI 显示 `INTERRUPTED`，已提交任务各 1 次 attempt → 06B 真实“恢复”按钮可用 → 恢复后 COMPLETE：A1/A2/B1/C_smoke 未重跑，C0 attempt 1 INTERRUPTED + attempt 2 SUCCEEDED（UI 两行 attempt） |

合计 **135 项检查全部 PASS**（J01–J07 + J01R：1280 共 75、390 共 30；横切检查 30：项目创建、390 导航、15 个页面的 390 溢出度量、page error / console error / 请求失败 / HTTP 5xx 全零、视频有效）；0 page error、0 非预期 console error、0 非预期请求失败、0 HTTP 5xx；`paid_api_calls=0`、`mocks=0`；真实 HTTP API 调用 379 次（全部记录于报告 `network_api_calls`）。

非 UI 完成并如实说明的步骤：FIT 视图创建（手机域视图无 HTTP 字段，用与 API 测试相同的服务调用）、两次运行的在进程监督、以及 test_04 式的合并 handler 调用（产品没有对应 UI 面；UI 验证的是其登记结果）。390 宽度未重复执行计划保存/确认/提交/派发（只断言 preview 与覆盖卡片）；这些步骤在 390 的覆盖来自既有 fit-credential 旅程（1280/390）。

## 3. 旅程发现并修复的产品缺陷（本轮增量内）

| 缺陷 | 发现方式 | 修复 |
|---|---|---|
| 模型库/数据集页“获取到本地”点击后**没有任何反应**：静态 `Modal.confirm` 在 React 19 + antd 5.29.3 下不渲染（只追加一个空容器，没有对话框），远程获取在产品 UI 里走不通 | J01R 1280 的真实 Chromium 点击（等待 `acquire-confirm` 超时；DOM 中无 `.ant-modal`） | `apps/web/src/acquisition/AcquirePanel.tsx`：改为受控 `<Modal>`（`open` state、确认/取消按钮带 testid）；修复后同一旅程通过（弹窗文案 → 202 → LOCALIZED → 登记） |
| 390 宽模型库页主内容宽 **407 px**（视口 390）：08B 候选面板的 `跳转正式 02B 模型详情页（<模型 id>）` 是不换行按钮，宽 391 px，超出 358 px 的栏；被 `.ant-layout-content` 的 `overflow-x: clip` 加固裁掉，文档级 `scrollWidth` 仍为 390，所以之前的度量没有暴露它 | 复审 R-02 的容差检查（`contentScrollWidth > 390 + 8` → soft FAIL）+ 对旅程保留状态做子树二分定位 | `apps/web/src/models/CandidateModelsPanel.tsx`：标签改为两行可换行；修复后 390 内容宽 390 |
| 06B 运行页 390 宽间歇溢出 **2–8 px**（早期运行测得 395/397/392/398），以及 10D 旅程里长期记录的 `mobile-390-preflight-ready` 间歇溢出（上一轮回执 403 px；本轮 408/410 px）：根因是 06B 面板读取任务详情时的**瞬态提示行** `正在从 /runs/<32 位 run_id>/tasks/<task> 读取任务详情…`，其中 `/runs/<32 位十六进制>/tasks/` 是 45 个字符的不可断行记号（`/` 后面紧跟数字时没有断行机会），比 390 宽的栏宽；提示行只在请求在途时出现，所以时有时无 | 10D 旅程改为在同一 JS 任务里测量并扫描（见 `regression.md`），子树二分直接定位到 `data-testid="dag-task-loading"`（盒宽 324、内容宽 375） | `apps/web/src/RunWorkbench.tsx`：该行加 `overflow-wrap: anywhere`；修复前同一 10D 脚本 3 次运行中 2 次测得 408/410，修复后连续 5 次运行（每次 83 项检查）七个 390 页面的内容宽度全部为 390 |

来源说明（如实）：第 1 处（确认弹窗不渲染）是**本增量新增**的远程获取面板（`apps/web/src/acquisition/`，基线中不存在）自身引入、在同一增量内由 J01R 发现并修复的；第 2、3 处是验收基线（`686eb44`）已有的缺陷，不是本轮引入。journeys 的元素扫描同时修正：不再把主内容自身的 `overflow-x: clip` 当作合法裁剪祖先，并对每个“内容超出自身盒子”的元素列出伸出盒子的后代元素；10D 旅程在元素盒都在视口内、也没有盒子溢出时再做子树二分，真实溢出元素不能再躲在裁剪后面。

门禁链另外发现并修复了两处（与旅程脚本无关的产品/测试缺陷），见 `regression.md`：05C 保存计划与确认之间的竞态（确认勾选框在 `POST /plans` 在途时未锁定），以及一个既有 R45 API 测试在 Windows 上清理临时目录时的瞬态文件锁。

## 4. 390 宽横向溢出度量

- 终稿运行（归档报告）在 390 宽度量了 15 个页面/状态（首页、模型库列表 ×2、远程获取后、数据集 preview、两个数据集详情、模板、执行计划覆盖、06B 运行页 ×3、merged 详情、09B 经验、旧版经验页 ×2）：文档 `scrollWidth` 与主内容 `scrollWidth` **全部为 390**。
- 每次度量都同时记录文档宽度与**未裁剪的主内容宽度**（`contentScrollWidth`）：文档宽度被容器裁剪加固（`.r6-shell .ant-layout-content{overflow-x:clip}`）限制在 390 以内，单看它会掩盖真实的内容溢出；内容宽度超过 390 + 8 px 容差即判失败并写出元素清单（复审 R-02）。§3 的两个 390 缺陷（407 px、408–410 px）正是靠这项度量暴露并定位的。
- 旧版经验页（`/legacy/artifacts`）的历史溢出：终稿运行未复现（`tracked_legacy_ui_defects` 为空）；旅程仍以 `allow_legacy_defect` 跟踪该页，出现时记为 P3 而不是静默通过。
