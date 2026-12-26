# R6 09C · 独立复审 P2 收尾证据

## 背景

09C 独立复审对 `ab2c973b73524e6df87991ee9fda3e7e1ba54204` 给出 **PASS（P0=0 / P1=0 / P2=1）**。唯一 P2：`RunWorkbench` 自身 URL 同步（`syncUrl → history.replaceState`）会把带 `?revision&plan_digest` 的计划深链改写成只含 plan 的地址，偶发使 `PlanRevisionDeepLinkCard` 在测试导航竞态下卸载。同时 10B 实机验收发现首页经验卡仍硬编码「修复中 · 暂不可用」，而同一服务 `#/projects/{pid}/templates` 页的正式 `ExperienceAdvisorPanel` 已可用（09B 已于 `ca06c88` 通过第三轮独立复审）。

## 修复

1. **保留外部精确版本深链参数**（`apps/web/src/RunWorkbench.tsx`）：新增纯函数 `mergeRunWorkbenchExternalQuery`，`syncUrl` 在 `buildExecutionDeepLink` 生成目标地址后，把当前地址（外层 query 或 hash query）中的 `revision`、`plan_digest` 原值带回。只搬运、不校验、不放宽：`PlanRevisionDeepLinkCard` 仍按 `project_id / revision / plan_digest` 严格核对，不匹配显式报错、404 不以最新版本顶替。
2. **首页经验入口接到正式面板**（`apps/web/src/home/objectiveSummary.ts`、`ObjectiveSummaryDashboard.tsx`、`experienceEntry.ts`）：`buildExperienceAdvisorHref` 仅在项目 ID 合法时返回既有正式路由 `#/projects/{pid}/templates`；首页经验卡状态由硬编码「修复中」改为 `AVAILABLE / UNAVAILABLE` 的真实可用性，仅在可用时渲染入口；首页自身不调用任何 `/experience-advisor` 接口、不预取、不自动执行。
3. **旧入口接续提示同步**（`apps/web/src/home/LegacyContinuationBar.tsx`）：旧经验链接接续提示不再声称 09B 未挂载，改为说明正式面板位置并提供「前往正式经验检索与提取面板」链接；仍明确旧版种子库不代表本项目运行事实或模型达标。
4. `App.tsx` 保持零改动（09B 面板挂载原样保留）。

## 验证（当前工作树实测）

| 检查 | 结果 |
|---|---|
| 09C focused tsx（`r6-home-summary-09c.test.tsx`、`r6-home-summary-09c-review.test.tsx`） | 37/37 PASS |
| 全量前端 `npm test` | 315/315 PASS |
| `tsc --noEmit` | 0 错误 |
| 正式 `App.tsx` 生产包 + 真实服务 Chromium（`r6_09c_review2_browser.py`） | 1280×900 **29/29**、390×844 **29/29** |

浏览器报告 `09C-p2-sync-and-10b-browser-report.json` 绑定的 8 个源文件 SHA-256 与提交内容逐一一致（`MATCH`）。覆盖：

- `#/legacy/runs?project=A`、`#runs?project=A`、`#/legacy/evaluation?project=A` 从项目 B 进入 A 且刷新后仍为 A（回归保持）。
- 三个目标重试按钮各自发出真实 objective GET；500 故障窗口内重试恢复；2.5 秒延迟窗口内仅显示加载 Spin，无警告与重试按钮。
- 计划深链：`revision=1` 加载并显示 r1 摘要（非最新 r2）；伪造 `plan_digest` 显示「不一致」且不展示版本；`revision=999` 真实 404 显式报错、不显示 r2。此前在该步偶发的卡片卸载竞态在双宽度各 29 项中不再出现。
- 首页经验卡显示「正式入口可用」，点击进入 `#/projects/{pid}/templates` 并渲染正式 `ExperienceAdvisorPanel`；切换项目后仅请求新项目接口、面板状态随项目重置；首页 `/experience-advisor` 请求数为 0。

截图：`09C-p2-home-experience-card-{1280,390}.png`、`09C-p2-experience-advisor-{1280,390}.png`、`09C-p2-plan-revision-r1-{1280,390}.png`。

## 边界

本证据为 Builder 自测，独立 delta 复审结论见下节。首页不展示 09A 事实条数或相似推荐（首页不读取经验接口）；建议、检索与模板提取均在正式面板内由用户显式触发，且不授予执行、训练、采纳或部署权限。

## 独立 delta 复审

独立复审（只读、独立执行；对象为工作树 HEAD `a3a477b` + 本收尾改动）：**PASS（P0=0 / P1=0 / P2=0）**。复审方独立复跑浏览器脚本 1280×900 与 390×844 各 29/29，自建深链竞态探针双宽 26/26（伪造 digest 12 次/宽度、延时 0–780ms 扫过 workbench 同步各阶段），两套 09C tsx 37/37，`tsc --noEmit` 0 错误；本目录 `09C-p2-sync-and-10b-browser-report.json` 绑定的 8 个源文件 SHA-256 与复审时工作树逐项 MATCH；`App.tsx` 相对 `ab2c973` 零改动。

非阻断观察（不计缺陷）：

1. `mergeRunWorkbenchExternalQuery` 原值携带：在 06B 工作台把深链计划 X 切到计划 Y 时，Y 的地址会继承 X 的 `revision`/`plan_digest`，09C 卡对 Y 显式报「不一致」——诚实拒绝、无错误数据、通用工作台不受影响，属文案噪音级。
2. 归档浏览器报告缺 `script_sha256` 键（8 个源 hash 均正确绑定）——证据元数据小瑕疵。
