# R6 02B · 模型详情与血缘证据（modelRef → Card + Lineage）

## 1. 节点合同、测试主体与边界

- L3 卡：`L3.md` §02B；`dag.json` node `02B`：`depends_on=["01C","02A"]`，`resource=WEB`，`review=recommended`，落点 `apps/web/src/models`、`src/xmodel_ext/models/inspector.py`。
- 合同：`modelRef → Card + Lineage`。实现：列表、独立导入页、逐层参数及精度、文件、训练参数、数据、评测、版本、试用和导出链接。异常：未知结构不猜测，拒绝错误基模，未接通操作显示原因。验收证据：结构对照、详情深链和试用回执。
- 测试主体：
  - 工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`），HEAD `ab2c973b73524e6df87991ee9fda3e7e1ba54204`。本轮测试时 `src/xmodel_ext/models/lineage.py`、`apps/web/src/models/` 下 02B 文件无未提交改动（`ModelsPage.tsx` 含 `6bfd3f1` 挂载的 08B/08A 面板）；其他并行任务未提交改动不涉及本轮断言。本轮未改生产代码、未提交、未安装依赖。
  - Windows 10.0.26300 x64，`.venv` Python 3.13.12，Node v24.21.0 + tsx v4.21.0；torch 2.10.0+cpu。测试仅离线 CPU/SSR/mock fetcher，无外呼、无 GPU、不加载权重执行推理。
  - 本文不宣称独立 review。

## 2. 实现与集成提交

|提交 SHA|说明|落点/作用|
|---|---|---|
|`097b64dfcf92e505c8460d6e164e94f6cd2d0946`|feat(r6): deliver 02B model details and lineage|主实现：新增 `src/xmodel_ext/models/lineage.py`（3110 行）、`apps/web/src/models/{ModelDetail.tsx,ModelsPage.tsx,client.ts,index.ts,model.ts,route.ts,sections.tsx,types.ts}`、`tests/models/test_r6_lineage.py`（1113 行）、`tests/ui/integration/r6-models.test.tsx`（651 行）；修改 `service.py`/`api/__init__.py` 使 `GET /models/{id}` 走 `build_model_detail`|
|`71dd8ea0b0ac4581965fa1960ebf35c65f00f000`|feat(r6): integrate wave four services and browser journeys|前置提供 `GET /models`、`GET /models/{id}` 与 `/imports/preview|commit` 基础路由和 `service.model_revision`|
|`6bfd3f19bf62b44c614406c94a70e2a970fa870d`|feat(r6): integrate unified model and execution workbench|后续在 `ModelsPage.tsx` 挂载 08B 候选面板与 08A 独立评测入口（非 02B 主实现，本轮测试环境已含）|

注：L3 首选落点列了 `models/inspector.py`；02B 主实现将详情/血缘构建集中在新增模块 `src/xmodel_ext/models/lineage.py`（复用 02A `ModelImportRegistry` 与 inspector 结果做 parity 校验，`test_complete_model_card_and_lineage_parity_with_inspector` 实测两者一致）。

## 3. 输入输出摘要

- **后端纯函数/服务接口**（`lineage.py`）：
  - `build_model_detail(model_ref, *, project_id=None, registry=None, artifact_registry=None, ...)`：输入 `modelRef`（`{project_id, kind, id, revision?, digest?}`，也接受规范化 ref），输出 `dict`（顶层含 `ref`、`card`、`lineage`、`layers`、`files`、`training`、`data`、`evaluation`、`versions`、`trial`、`export`、`links`，可选 `comparison` 对应字段由比较函数给出）。HTTP `GET /api/v1/projects/{p}/models/{model_id}?revision=&digest=` 由 `service.model_revision` 直接返回该结构。
  - `list_model_summaries(project_id="default", *, registry=None, records=None, ...)` → 列表摘要；`GET /api/v1/projects/{p}/models` 返回 `{"items":[ModelRevision...]}`（02A 原始快照列表；TS `listModels` 兼容该 snapshot items 并拒绝跨项目项）。
  - `compare_model_details(left, right)` → 结构对照（`comparison`：`config` 字段左右值/changed、`layers` 按模块或唯一索引配对、`changed_count`、`only_left/only_right`、`family` 是否相同、`cross_project` 等）。
  - `model_detail_href(ref, *, return_to=None)` → `#/projects/{p}/models/...` 深链（保留 project、id、kind、revision、digest 与 `return_to`）。
- **Card / Lineage 关键事实与硬约束**：
  - `card.artifact_kind`（`BASE_WEIGHTS`/`ADAPTER` 等）、`card.structure.family`（稠密/MoE 等）、`lineage.complete`、`lineage.base_state`（如 `REJECTED_WRONG_BASE`、缺父状态）、逐层 `precision`/`dtypes`/`stored_elements`/`expert_count`。
  - Adapter 父链：显式声明 `parent`/`base` 或 LoRA 形状校验；缺父 Adapter 保持断链（不fallback 到其他模型或跨项目基座）；显式声明错误基模标记 `REJECTED_WRONG_BASE` 并隔离展示（不给可点击链接）；成环拒绝且边保持 DAG；GitHub 代码线索（`ModelClue`）可展示但 `never runnable or exportable`。
  - 精度与量化：从 GGUF KV / tensor type、GPTQ config、config `torch_dtype` 等实测文件头读取；未知 bits 标 `UNAVAILABLE`/未知，不猜位数；未知 `model_type` 或有观测层但非 MoE 结构不猜成 MoE；`.bin` 权重不解析结构时如实标未知；已删除分片标记 live missing 并阻断 trial/export 链接。
  - 试用与导出：`_build_trial_block` 校验证据中的 `trial_receipts`（伪造或模型不符回执拒绝、坏基座不可试用）；未接通动作链接 `links.trial/export/compare/train` 带 `enabled/reason/reasons`，前端 `linkButtonDecision` 强制无 handler/未就绪时不给可点按钮并显示原因。
- **前端 TS / React**：
  - `createModelDetailHttpClient()` 只发同源 GET：`/models` 与 `/models/{id}?...`，严格用 `parseModelDetail`/`parseModelSummary` 校验 schema 与跨项目一致性（跨项目 payload 抛错、HTTP 404 显式报错）；`ModelDetailView` 顶部展示可复制深链与 10 个区块跳转按钮（Card/血缘/逐层参数/文件/训练/数据/评测/版本/试用/导出，有 `comparison` 时加结构对照）。
  - `ModelsPage.tsx`：无 `detailRoute` 时显示“独立模型导入”卡片 + `ModelSummaryList` + 08B/08A 挂载；有 `detailRoute` 时渲染 `<ModelDetailPanel projectId hashRoute client onNavigate/>`。

## 4. 本轮真实运行的 focused 测试

|cwd|命令|实测结果|
|---|---|---|
|仓库根|`PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests/models -p "test_r6_lineage.py" -v`|**26/26 PASS（OK）**，`Ran 26 tests in 6.185s`（0 failures / 0 errors / 0 skipped）|
|`apps/web`|`./node_modules/.bin/tsx --test ../../tests/ui/integration/r6-models.test.tsx`|**19/19 PASS**，fail 0，skipped 0；`duration_ms 8554.1926`|

测试数据真实性说明：
- Python 测试内嵌合成但格式真实的本地 safetensors / GGUF / `.bin` 文件头与张量元数据（通过 02A `ModelImportRegistry` 真实落库/扫描），不加载权重计算；离线无网络/GPU。
- tsx `PY_FIXTURES` 注释与测试声明为 Python `build_model_detail`/`compare_model_details`/`list_model_summaries`/`model_detail_href` 对同类合成 fixture 的真实输出快照，TS 端用 `parseModelDetail` 严格解析并断言跨语言一致；后端 client 测试用显式标注的 mock fetcher（非真实 HTTP 服务器/浏览器会话）。后端真实 HTTP 路由由 `test_r6_import_environment_api.py::test_model_import_list_and_detail`（本轮同批已跑 PASS，断言 `detail.json()["card"]["ref"]["revision"]==1` 等）覆盖。

## 5. 故障/回滚覆盖（26 项 Python + 19 项 tsx 中的异常与拒绝用例）

- **完整模型与实时文件丢失**（`CompleteModelTests` 5 项）：Card/Lineage 与 `inspector` 逐项 parity；版本历史与深链生成/解析；文件链接受控 `href`；运行期删除分片后实时标记 missing 并阻断 trial/export；列表摘要与摘要链接。tsx 验证完整模型全区块渲染含精度、版本、深链与已校验试用回执。
- **缺父 Adapter 与拒绝错误基模**（`AdapterAndWrongBaseTests` 7 项）：
  - 已解析基座的完整血缘链；缺父 Adapter 不 fallback 到其他模型或跨项目基座（也不链接干扰项）；未声明基座仍为缺父；显式声明错误基模判 `REJECTED_WRONG_BASE` 不 fallback。
  - 显式 `parent_revision`/digest/项目/clue 守卫；父链成环拒绝、边保持 DAG；LoRA attention shape 不匹配拒绝错误基模。
  - tsx 验证缺父断链 UI 不链接干扰项/跨项目基座、拒绝错误基模只出现在隔离区且不可点击。
- **量化与 MoE 不猜测**（`QuantizedAndMoeTests` 4 项、`UnknownStructureTests` 2 项）：GPTQ 参数量与精度、GGUF 量化 tensor type 与 KV config；量化 bits 未知时不猜位数；MoE 专家/共享专家计数及不匹配检测；`.bin` 未知结构标不可用而非填 0；未知 `model_type` 不误判 MoE。tsx 验证量化/MoE 不猜激活参数量、未知结构渲染 `UNAVAILABLE` 与原因。
- **证据链接、试用回执与线索模型边界**（`EvidenceLinksAndReceiptsTests` 5 项）：训练/数据/评测链接与证据核对；试用回执摘要校验，伪造或错误模型回执拒绝；`ar01` 训练记录中的 Adapter 血缘与缺父入库；导出/受控链接与未接通原因；代码仓 clue 根可展示但不可运行/导出。
- **跨项目守卫与深链/比较**（`ContractGuardAndComparisonTests` 3 项 + tsx 5 项）：`normalize_ref` 与跨项目根守卫、显式 `parent` 钉到较旧 revision、字符串 ref 规范化；`compare_model_details` 比较层/精度/MoE。tsx 验证 `resolvePanelTarget` 在调用 client 前拒绝跨项目深链、`createModelDetailHttpClient` 拒绝跨项目 payload 与处理 404、`ModelDetailPanel` 首渲染跨项目守卫与 loading 态、HTTP client 对 snapshot-only `{model,versions}` 给可操作错误而对合并 Card+Lineage 正常解析。

**回滚边界**：02B 详情与血缘为**只读投影/组装**（除 02A 导入落库外），自身不写权重库、不执行训练/导出/试用计算，因此无“回滚业务状态”需求；删除分片/坏回执时的处理是 fail-closed 阻断动作链接，该阻断已由上述测试验证。

## 6. 未证明项与 NOT_RUN

- **正式 `ModelsPage` 挂载下的试用/比较回调未接线**：`ModelsPage.tsx` 渲染 `<ModelDetailPanel .../>` 时未传 `handlers` 与 `compareTarget`（`compareTarget` 默认 `null`），因此默认正式模型详情页上：需要 handler 的动作（如试用执行、训练跳转回调等）按设计禁用并显示原因；结构对照 `StructureComparisonView` 仅在传入 `compareTarget` 时渲染（`compare_model_details`/`compareModelStructures` 纯函数与组件本身已由 Python/tsx 单测验证）。真实页面上点击“试用”触发重载执行 = **NOT_RUN（未接线，非故障）**。
- **试用回执不是本轮真实模型推理**：测试中的 `trial_receipts` 来自合成 fixture 证据并做摘要/归属校验；本轮未加载 1.8B/7B 权重做真实重载推理，L3“试用回执”在本轮证明的是**回执校验、展示与防伪拒绝**，真实推理回执产生过程不在 02B 测试内（真实模型推理 = **NOT_RUN**）。
- **真实浏览器详情深链与点击刷新本轮 NOT_RUN**：tsx 为 React `renderToStaticMarkup` SSR 与纯路由/mock fetcher 测试；本轮未启动 Chromium 验证浏览器地址栏深链直达、点击复制深链、跨页返回。`r6_shell_browser.py` 含 `model-import-card-lineage` / `model-card-layers` 浏览器断言，但本轮未执行该脚本。
- **真实大模型/外部血缘存储边界**：测试权重为合成小 safetensors/GGUF 头；未扫描生产级数十 GB 分片集，未接外部 artifact registry 远端服务（`artifact_registry` 参数仅用本地/测试 stub）。
- **独立 review**：`review=recommended`。本文不宣称独立 review；本地 git/docs 未检索到 02B 专项独立审查记录，远端 PR review 状态本轮未查询（NOT_RUN）。

## 最终独立复审（候选 `28eba54`）

独立复审（只读；12 个血缘负例探针全部 PASS）：**PASS（P0=0 / P1=0 / P2=0 / P3=1）**。上文「本文不宣称独立 review」为历史声明，由本节取代。

- **P3-3（记录，未改）**：错基模被拒时试用链接的原因码为泛化的 `BASE_MODEL_UNRESOLVED`（文案同时覆盖「父基模缺失或引用被拒绝」），精确原因 `REJECTED_WRONG_BASE` / `DECLARED_BASE_MISMATCH` 仍在血缘块、父链接（BLOCKED）与详情 banner 中可见；无失实陈述。后续建议：按 `base_state` 分流 `BASE_MODEL_UNRESOLVED` / `REJECTED_WRONG_BASE` 两个原因码。
- 复审确认：缺父只给 MISSING 占位节点，**无任何自动替代**（项目内有无关基模也不顶替）；错基模按声明基模 / 父版本 / 父摘要 / hidden_size / adapter 维度五类拒绝；成环报 `LINEAGE_CYCLE` 且成环边被拒保持 DAG；跨项目父引用拒绝且不泄漏其他项目条目；revision 钉版精确到旧版本；试用 / 导出 / 比较 / 训练链接未接通一律禁用并给原因。
