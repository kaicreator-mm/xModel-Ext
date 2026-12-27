# 门禁链备注 — 最终候选 `ac8780e`

对应摘要：`gate-chain-summary-ac8780e.txt`；回归摘要：`full-python-regression-ac8780e.txt`。本文件如实记录门禁链上出现过的脚本缺陷、候选更替与未隔离根因的现象，供独立验收对照。

## 1. 本链（`ac8780e`）

- Python 四分片 **1511/1511**（0 FAIL / 0 ERROR / 3 个既有 SKIP），前端测试 335/335、`tsc` 0 错误、生产构建成功，`check.py` PASS，`git diff --check` 通过。
- 17 条 Chromium 旅程中 16 条首次通过（03A、统一工作台、09B、09C ×3、10D、08A、06B、06E、07C、06C FIT、method、plan、generation、08B）。
- **外壳旅程首次 `exit=1`（10:51:03）——链脚本缺陷**：`run.sh` 的 `retry_server` 给 4173 服务器传的「批准根目录」是独立的 `shell-approved`，而该旅程把夹具模型写进自己的 `--output` 目录（`shell/`）再按路径导入，批准根必须是那个目录，于是导入预览到不了 `PREVIEW_READY`（15s 超时，0 项检查）。按主链最初的写法（批准根 = `--output` 目录）重跑后 **27/27 通过**（10:54:41）。首次日志为 `shell.wrong-approved-root.log`（工作区临时目录）。不涉及仓库代码。
- 未触发重试规则：没有任何旅程出现 Playwright 驱动启动失败，摘要中没有 `retry=1` 行。

## 2. 终审后的候选更替

| 候选 | 结局 | 原因 |
|---|---|---|
| `bf2d947` | 作废 | 全量 Python 分片 3 抓到它引入的 08A 节点引用评测回归（读模型脱敏让进程内解析器读到 `***REDACTED***`）；增量复审员未跑全量套件，未见到 |
| `b6253e0` | 被 `6761814` 取代 | 全门禁全绿（Python 1509/1509、17 条旅程各有通过记录）。其链上另有两处**脚本缺陷**：四条 4173 服务旅程首次 `exit=2`（嵌套 bash 函数丢失参数，旅程没拿到 `--output`）；外壳旅程第一次重跑 `exit=1`（同上「批准根目录」问题）。均与仓库代码无关 |
| `6761814` | 被 `ac8780e` 取代 | 修复 soak 发现的发布重命名 Windows 瞬时锁；Python 1510/1510 与前端三项通过后，链因 Delta-6 复审报告测试编辑失误而中止 |
| `ac8780e` | 最终候选 | 只恢复一个被吞并的测试定义（+2 行，不改产品代码）；全门禁见 §1 |

## 3. 间歇现象：10D 旅程 390 宽横向溢出（根因未隔离）

- 现象：`mobile-390-preflight-ready-scrollWidth-le-390` 测得 `document.documentElement.scrollWidth` = 403（上限 390）。前后相邻检查（`mobile-390-plans`、home）测得恰为 390。
- 频次：`b6253e0`（前端代码与 `ac8780e` 相同）上共 15 次运行——门禁链首次运行失败，其后 14 次 83/83 通过。`ac8780e` 上门禁链首跑 83/83 通过。
- 已做的定位：旅程自带的溢出清单（归档为 `10D-intermittent-overflow-first-run-offenders.json`）只列出被滚动容器包住的宽表格（06B attempts 表 820px、绑定表 560px，均被 `overflow` 容器裁剪，不是文档级溢出源），真正多出 13px 的元素不在前 40 条。3 次带逐帧监视器的运行（390 宽页面每帧记录任何越过 390px 且未被滚动容器裁剪的元素，各约 1450 帧、60 次心跳）均 0 条。
- 结论：间歇现象，未隔离根因，不排除与运行时负载相关的时序因素。归类 UI 观察项 P3（10C 回执 §10）。复现：循环运行 `.venv/Scripts/python.exe tests/ui/integration/r6_10d_browser.py --evidence <新的空目录>`（每次约 2–3 分钟），失败时旅程把溢出清单写到 `<目录>/mobile-390-preflight-ready-overflow-offenders.json`（只含前 40 条且按 DOM 顺序，建议先调大该上限再复现）。

## 4. soak 发现并修复的真实缺陷：发布重命名的 Windows 瞬时锁

`b6253e0` 上 10D soak 第 14 次运行在播种阶段失败：`POST /imports/commit` → 500，服务端 `PermissionError: [WinError 5] 拒绝访问`，位置是 02A 模型发布把暂存目录原子改名为发布目录的 `os.rename`（Windows 杀毒 / 索引器短暂持有新写入目录的句柄）。06A 检查点发布与 08B 候选发布早已对这种瞬时 `PermissionError` 做有界重试，02A 与 03A 两处注册表发布漏掉。`6761814` 补齐（只重试 `PermissionError`，最多 6 次，其他错误不重试，持续拒绝失败关闭），Delta-6 复审确认重试语义安全且 12 处 rename 清点后目录发布点已全覆盖。
