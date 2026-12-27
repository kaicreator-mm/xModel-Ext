# R6 01C · 工作台外壳与 Element 证据（project + route → view）

## 1. 节点合同、测试主体与边界

- L3 卡：`L3.md` §01C；`dag.json` node `01C`：`depends_on=["01B"]`，`resource=WEB`，`review=recommended`，落点 `apps/web/src/App.tsx`、`ToolWorkspace.tsx`、`elements`。
- 合同：`project + route → view`。实现：接入 de-ui List/Chat/Dag，首页、五入口、项目切换、目标编辑、设置与旧路由迁移。异常：组件失败保留只读入口，卸载释放订阅。验收证据：双宽度截图、焦点和依赖来源。
- 测试主体：
  - 工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`），HEAD `ab2c973b73524e6df87991ee9fda3e7e1ba54204`。
  - 共享树中 `apps/web/src/App.tsx` 在本轮 tsx 测试执行时无未提交修改（含后续 `a9e1547`/`a190d0e`/`ab2c973` 等 09C 路由/首页演进）；本轮测试完成后，其他并行任务又在工作树修改了 `App.tsx`（+21/-2 左右）并新增 `apps/web/src/home/experienceEntry.ts`（非本轮改动，本轮未重跑受其影响的测试）。其他并行任务另有 `EvaluationStudioPanel.tsx`、`templates/*` 等未提交改动。本轮未改生产代码、未安装依赖、未提交。
  - 环境：Windows 10.0.26300 x64，Node v24.21.0，`apps/web/node_modules` 内 tsx v4.21.0；Python 3.13.12（API `TestClient`）。全部测试为本地 SSR/纯函数/进程内 API，无外呼、无 GPU。
  - 本文不宣称独立 review。

## 2. 实现与后续演进提交

|提交 SHA|说明|与 01C 关系|
|---|---|---|
|`c65fee73c9fb6b1797fe072a6e6165c29b4e05d0`|feat(r6): deliver 01C studio shell and element integration|主实现：`App.tsx`、新增 `route.ts`、`elements/index.tsx`、`elements/vendor/*`（de-ui 离线快照与 `pin.json`）、`api.ts`、`api/__init__.py`、`service.py`、`test_r6_objective_api.py`、`r6-shell.test.tsx`、`r6_shell_browser.py`|
|`71dd8ea0b0ac4581965fa1960ebf35c65f00f000`|feat(r6): integrate wave four services and browser journeys|接入 wave 4 服务与模型/环境/数据导入 API 路由，更新 `App.tsx` 导航|
|`097b64dfcf92e505c8460d6e164e94f6cd2d0946`、`6bfd3f19bf62b44c614406c94a70e2a970fa870d`|02B 模型详情页与统一工作台集成|将 `App.tsx` 模型入口接到 `ModelsPage`（`6bfd3f1` 增加 08B/08A 挂载）|
|`a9e15472a0096c6b647ba5e3404ee0922a1ddeb8`、`a190d0e0fb274f8440b07761d987426a81550bbe`、`ab2c973b73524e6df87991ee9fda3e7e1ba54204`|09C 首页与旧入口接续及其审查修复|更新 `App.tsx` 首页/旧路由迁移与项目链接保持（本轮测试已包含这些 HEAD 改动）|

## 3. 输入输出摘要

- **纯路由映射 `apps/web/src/route.ts`**：
  - 输入：`parseStudioRoute(hash, search)`（如 `#/projects/p1/datasets`、`#runs?project=p1`、`?page=evaluation&project=p1`、`#/legacy/artifacts/p2`、畸形 URI `#/projects/%E0%A4%A/models`）；输出 `StudioRoute{page: StudioPage, project: string|null, legacyPage: string}`，`page` 属于 `home/models/datasets/templates/plans/environments`（`studioPages`）+ `settings/legacy`。
  - `studioHash(route)` 输出 `#/projects/{project??"new"}/{page}` 或 `#/legacy/{legacyPage}[/{project}]`。现代页别名映射到旧页：`datasets→data`、`templates→recipes`、`plans→runs`、`home→projects`；非法 project 段（非 `[A-Za-z0-9_-]{1,128}` 或畸形百分号编码）归一为 `null`；`projects/new/...` 解析 `project=null`。
- **Element 包装 `apps/web/src/elements/index.tsx`**：
  - 导出 `ElementList` / `ElementChat` / `ElementDag`，内部 `useElement` 在 `useEffect` 挂载 `mountList`/`mountChat`/`mountDag` 到本地 DOM host，卸载时调用 `handle.destroy()` 并置空引用；`value` 变化只调 `handle.update(value)`，订阅/事件回调通过 ref 保持最新。
  - 输入：标题、列/行（`DeRow`）、消息（`DeMessage`）、任务（`DeTask`）与 `onOpen/onSend/onSelect` 回调；输出 React 视图。挂载抛错时 `failed=true`，隐藏原 host 并渲染 `<div role="status" className="element-fallback">Element 挂载失败，已保留只读内容。</div>` 加只读 `<ul>/<ol>` 回退列表（保留行/消息/任务文本）。
- **de-ui 依赖来源**：`apps/web/src/elements/vendor/pin.json` 锁定 `kaicreator-mm/domain-elements` 的 `@kaicreator/de-ui` `0.1.0-alpha.4`，commit `b0a047437a0cc9efb9d621861cffa2593d8a2e81`，commit_tree `aac0cc9a02f0932ae3d7e9dc82b22bfb2ad761b2`，subtree `dad73bd418550e959a3c8a31a2838b01e286b826`（`packages/ui`）；`registry=NOT_PUBLISHED_NPM_404`，`license.status=NOT_DECLARED_UPSTREAM`（`INTERNAL_VALIDATION_ONLY_NO_DISTRIBUTION_CLAIM`），逐文件 SHA-256 记录在 `pin.json`（5 个文件）。
- **外壳与目标编辑**：`App.tsx` 提供首页（工作台）、五个菜单入口（模型库、数据集、训练模板、执行计划、训练环境）、项目选择/创建（`项目名称`、`特化领域`）、目标编辑器（`目标领域`、`保存新目标版本`）与设置页（不保存令牌提示）；`project` 切换通过 `key={`${current.id}:${route.page}`}` 重置页面子树；`service.objective/save_objective` 接 01B 侧表。

## 4. 本轮真实运行的 focused 测试

|cwd|命令|实测结果|
|---|---|---|
|`apps/web`|`./node_modules/.bin/tsx --test ../../tests/ui/shell/r6-shell.test.tsx`|pass **5/5**，fail 0，skipped 0；`duration_ms 6571.8711`|
|`apps/web`|`./node_modules/.bin/tsx --test ../../tests/ui/shell/api.test.tsx`（外壳 `api.ts` 客户端相邻测试）|pass **3/3**，fail 0；`duration_ms 626.6083`|
|仓库根|`PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests/api -p "test_r6_objective_api.py" -v`|OK，**3/3 PASS**（`Ran 3 tests in 1.911s`）|

tsx 明细（`r6-shell.test.tsx` 5 项）：
1. `R6 modern routes and old deep links retain project and return path`：现代/旧深链、`?project=`、`#/legacy/...`、非法/畸形 project 归一。
2. `de-ui snapshot matches pinned SHA-256 and real exports`：读取 `pin.json` 校验 commit、`license.status`、5 个 vendored 文件逐一 SHA-256 匹配，`chatPage/dagPage/listPage` 均为函数。
3. `real de-ui pure views handle empty, filtering and dependencies`：真实 vendored de-ui 纯视图处理空配置、过滤与依赖输入。
4. `objective parser rejects invalid or cross-shape responses`：`parseObjective` 对非法/异构响应 fail-closed。
5. `formal shell renders home, five entries and settings without a demo server`：用 React `renderToStaticMarkup`（SSR，无浏览器 DOM 点击）渲染正式 `App` 外壳的首页、五入口与设置结构。

Python `test_r6_objective_api.py` 3 项与 01B 相同（目标草稿→revision 1/2→409、严格字段与跨项目隔离），覆盖 01C 目标编辑调用的后端接口。

**证据边界**：以上为 Node 纯函数 + React SSR + 真实 vendored JS 纯视图 + 进程内 ASGI `TestClient`；不是真实浏览器布局、点击焦点或视口滚动测量。

## 5. 故障/回滚覆盖

- **组件挂载失败保留只读入口**：`elements/index.tsx` 的 `try/catch` + `Fallback` 代码路径实现只读回退；`r6-shell.test.tsx` 验证了正常挂载与纯视图空数据，**本轮未在 jsdom/浏览器中注入 mount 抛错**验证 `failed=true` 分支渲染（该异常分支本轮单测未直接触发，见 §6）。
- **卸载释放订阅/句柄**：`useElement` cleanup 调用 `handle.destroy()`；`ElementChat` 以 `onSend?"write":"readonly"` 作 `resetKey`，切换只读/写入时先销毁旧 handle 再重建。浏览器脚本 `r6_shell_browser.py` 含重复切换菜单后检查 `Element 挂载失败` 不出现的用例（`element-remount-no-fallback`），但**本轮未执行该浏览器脚本**。
- **空配置与深链异常**：空项目/无 demo server SSR 渲染、畸形 hash project 归一 `null`、旧深链保留 `project` 与 `legacyPage` 均有本轮 PASS 测试；`api.test.tsx` 验证 503、HTML 响应、非法 JSON 结构不被当成回退数据（显式 reject）。

## 6. 未证明项与 NOT_RUN（L3 验收证据逐项对照）

- **双宽度截图（1280 / 390）**：**本轮 NOT_RUN**。本轮未启动 Chromium、未生成新的 01C 截图。仓库内存在脚本 `tests/ui/integration/r6_shell_browser.py`（含 `home-1280.png`、`home-390.png`、390 宽度 `scrollWidth <= 390` 检查）；`docs/evidence/r6/09C-home-and-legacy-continuation.md` 第 110 行记录他任务曾以 `r6_shell_browser.py` 跑出“01C 27 / 27 PASS”，但这是**历史记录转引，不是本轮实测**，且 `App.tsx` 此后已有 `a190d0e`、`ab2c973` 改动，本轮未在 HEAD 重跑确认。
- **焦点（focus）**：`App.tsx` 有 `focusObjectiveEditor`（目标编辑聚焦回调），vendored `browser.mjs` 有 `:focus-visible` 样式与 Chat 发送后 `draft.focus()`，但本轮测试**未在真实浏览器测量键盘焦点顺序/焦点可见性** → **NOT_RUN**（SSR HTML 不含焦点行为）。
- **真实浏览器挂载/卸载与 Element 异常回退**：`mountList/mountChat/mountDag` 的浏览器 DOM 挂载、`destroy()` 清理监听器、以及 `failed` 只读回退在真实浏览器中的渲染，本轮均未跑浏览器验证 → **NOT_RUN**（仅代码审阅与 SSR/纯视图测试）。
- **独立 review**：`review=recommended`。本文不宣称独立 review；本地 git/docs 未见 01C 专项独立审查记录，远端 PR review 状态未查询（NOT_RUN）。

## 最终独立复审（候选 `28eba54`）

独立复审（只读；12 个路由纯函数探针全部 PASS，另含 Chat 15 / 血缘 12）：01C **PASS（P0=0 / P1=0 / P2=0 / P3=1）**。上文「本文不宣称独立 review」为历史声明，由本节取代。

- 复审确认：project+route→view 完整；五入口、项目切换（`key={id:page}` 重置子树 + epoch/abort 防跨项目泄漏）、目标编辑、旧路由迁移全部在位；hash 严格优先于 `?page=`，alias 与 run 深链映射正确，非法 ID（`..`、`p%2F%2Fx`、`<script>`）一律归一为 null。
- **P3-4（已处理）**：本文件此前如实声明双宽度 390 截图本轮 NOT_RUN、27/27 为历史转引。终审后在候选 `f0d5d0b` 以真实 uvicorn + 官方 `apps/web/dist` 重跑 `r6_shell_browser.py`：**27/27 PASS**（1280 / 390，含 `mobile-no-page-overflow`、`element-remount-no-fallback`、`model-import-card-lineage`、旧深链与回到现代首页），零 page error / console error / 请求失败。最终候选上的复跑结果见 `10C-integration-delivery.md`。
