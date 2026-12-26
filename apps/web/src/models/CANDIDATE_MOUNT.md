# R6 08B 候选登记、合并与量化 UI · 独立正式组件与挂载说明

本目录新增文件（均在 `apps/web/src/models` 允许落点内；`index.ts` 仅追加 re-export，未改 02B 既有导出）：

- `candidateTypes.ts`：08B API 读写 TypeScript 契约与 `CandidateModelsClient` 接口。
- `candidateModel.ts`：严格解析器（复用 02B `parseModelDetail`/`parseModelRef`）、动作可用性判断与失败回执摘要。拒绝伪造的 `mobile_usable=true` / `quality_qualified=true` / `base_replaced=true` 与非受控导出链接。
- `candidateClient.ts`：`createCandidateModelsHttpClient` + `CandidateApiError`（保留服务端 `detail.code` / `receipt` / `details` / `replayed`）。
- `CandidateModelsPanel.tsx`：正式 React + Ant Design 组件，导出：
  - `CandidateModelsPanel`（完整列表 + 派生表单 + 详情/血缘/三动作分离 + 成功失败运行账本）
  - `CandidateDetailSections`、`CandidateFailureAlert`（纯展示子组件，可独立挂载或单测）
  - `buildCandidateTransformRequest`、`makeCandidateRequestKey`

未修改 `App.tsx`、`ToolWorkspace.tsx`、`RunWorkbench.tsx`、`api.ts`、`service.py`、`api/__init__.py`、`route.ts` 或 02B 其他文件。

## 1. 后端挂载（由协调者/集成者串行执行）

08B 领域服务复用 `ModelImportRegistry` 同一 `model-imports.sqlite3` 库（不可变 `model_revisions` 行 + 08B 侧表），不引入第二套权重库，不覆盖基座。

```python
# 在应用装配处（例如 service 组合层或 api create_app 装配后）：
from xmodel_ext.models.registry.candidates import CandidateModelService, create_candidate_router

# 假设 svc 为现有 ApplicationService；output_root 必须在 svc.approved_roots 之内（已存在或可创建）。
candidate_service = CandidateModelService(
    svc._model_import_registry(),                      # 或集成者显式持有的同一 ModelImportRegistry
    output_root=Path(svc.root) / "candidate-assets",   # 需位于 approved_roots 内
    authorize_project=lambda pid: bool(svc.store.project(pid)),
)

# 在 create_app 内挂载路由（与 07C/06E 协调者接线方式相同）：
app.include_router(create_candidate_router(
    candidate_service,
    authorize_project=lambda pid: _project_exists_or_404(svc, pid),  # 校验项目存在并返回 True；越权抛异常或 False -> 404
))
```

路由前缀：`/api/v1/projects/{project_id}/candidate-models`（与现有 `/models` 不冲突）：

|方法|子路径|说明|
|---|---|---|
|GET|`""`|overview：候选 items、当前 slot 采纳、最近成功/失败运行、boundaries|
|GET|`/transform-runs`|最近候选变换运行（含 FAILED 回执与 `base_unchanged`）|
|POST|`/transform`|`{candidate, transform, expected_revision?, request_key?}` → `ModelRevision+Lineage` 结果|
|GET|`/{model_id}`|`?revision&digest&slot` → 08B `CandidateDetail`（内含 02B `model_detail`、08B `lineage`、`adoption`、`trials`、`exports`）|
|POST|`/{model_id}/trial`|`{revision, expected_digest, prompt, mode, max_length?}` → 只读重载试用回执（`in_process`/`new_process`）|
|POST|`/{model_id}/adopt`|`{revision, expected_digest, slot, decision, confirmed, expected_adoption_seq?, note?}` → 手工采纳 CAS 决定|
|POST|`/{model_id}/export`|`{revision, expected_digest, confirmed, format?}` → 不可变导出副本回执（幂等）|
|GET|`/exports/{export_id}/files/{file_name:path}`|逐文件 sha256/manifest 校验后的受控下载（越界文件名拒绝）|

错误码映射：重名 / `request_key` 异载荷 / CAS 冲突 → 409；模型或导出记录不存在 / 项目越权 → 404；缺父、错基模、合并不等价、量化退化、缺确认 → 400。失败响应 `detail.receipt` 已持久化到 `candidate_transform_runs`（输入字段/角色越界等在运行前拒绝的直接抛错，不产生模型行）。

## 2. 前端挂载（两种推荐方式，任选其一）

### 方式 A：挂到现有模型库页面 `ModelsPage.tsx`（推荐）

在 `ModelsPage.tsx` 中 import 并通过项目页 hash 参数或 tab/折叠区块挂载（组件只请求 `/api/v1/projects/{projectId}/candidate-models...`）：

```tsx
import {CandidateModelsPanel} from "./models/index.ts"; // 或 "./models/CandidateModelsPanel.tsx"

// 在 ModelsPage 列表视图（非 detailRoute 分支）内合适位置加入：
<CandidateModelsPanel
  projectId={project}
  initialForm={{ /* 可选：name, adapterPath, parentRef, precisions */ }}
  onOpenModelRevision={ref => {
    window.location.hash = modelDetailHash({
      projectId: ref.project_id, id: ref.id, kind: "model",
      revision: ref.revision, digest: ref.digest,
    });
  }}
/>
```

02A 的 `registry.get_model` / `model_revisions` 与 `service.model_revision`（`build_model_detail(ref, registry=...)`）可直接读取本模块发布的 `ModelRevision`：snapshot 写入 `parent_ref`（02B `_LineageBuilder` 的 `EXPLICIT_REF_FIELD`），因此 `GET /api/v1/projects/{pid}/models/{id}` 返回的 `lineage.base_state` 为 `RESOLVED`、`card.quantization` 对 FP16/Q8/Q4 分别显示 FP16、`dynamic_int8_ptq` (8 bit)、`gguf_q4_0` (4 bit)，无需改 `service.py` 的 `model_revision`。

### 方式 B：在工作台或独立子路由中以 props 直挂

```tsx
<CandidateModelsPanel
  projectId={projectId}
  // client 可选：默认 createCandidateModelsHttpClient() 使用同源 fetch；
  // 测试可注入自定义 CandidateModelsClient。
  initialSlot="candidate-slot"
/>
```

组件自带加载、空列表、过滤空态、读取失败重试、表单错误回执展示、`AbortController` 卸载取消、请求序号防乱序覆盖与 `inFlightRef` 防双击并发提交。`request_key` 默认处于自动键模式：编辑派生表单字段会生成新键（避免与上一次失败键冲突），不修改表单直接再次提交则复用当前键实现幂等重放；用户手工编辑 `request_key` 输入框进入手动键覆盖模式（便于显式测试同键异载荷 409），点击「新键」恢复自动键模式。

## 3. 真实浏览器验证（不改共享入口）

- 单测（真实 Python 输出 fixture + 纯函数/静态渲染）：`tests/ui/integration/r6-candidate-models.test.tsx`（9 项 PASS），Python fixture 摘要校验：`tests/models/registry/test_r6_08b_web_fixture.py`。
- 真实 Chromium 1280/390 旅程脚本：`tests/ui/integration/r6_08b_browser.py`。
  脚本在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-*` 下用 Vite 把正式 `CandidateModelsPanel` 打包为临时挂载页（不覆盖 `apps/web/dist`），挂载真实 `ApplicationService` + 真实 `ModelImportRegistry` + `create_candidate_router`（通过 `create_app(svc)` 的真实 FastAPI 应用 `include_router` 挂载，同源 loopback HTTP），用 Playwright 驱动真实 Chromium。
