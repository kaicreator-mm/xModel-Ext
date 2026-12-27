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
from pathlib import Path
from xmodel_ext.models.registry.candidates import CandidateModelService, create_candidate_router

# 项目授权器必须返回真值（True）才放行；返回 False/None 或抛异常均拒绝（service -> PROJECT_FORBIDDEN，router -> HTTP 404）。
def _project_allowed(svc, pid: str) -> bool:
    try:
        svc.store.project(pid)
        return True
    except Exception:
        return False

# output_root 必须在某个可写的 approved_roots 目录内（fail-closed 校验）。
out_dir = Path(svc.approved_roots[0]) / "candidate-assets"
candidate_service = CandidateModelService(
    svc._model_import_registry(),                      # 或集成者显式持有的同一 ModelImportRegistry
    output_root=out_dir,                              # 必须在 approved_roots 内
    authorize_project=lambda pid: _project_allowed(svc, pid),  # 必填可调用；authorize_project=None 会在构造时拒绝（fail-closed）
    # 可选服务端策略（均有默认安全值）：
    # allow_adapter_path=True,      # False 则仅允许已登记 adapter_ref（ref-only 模式）
    # threshold_policy=None,        # 服务端自定义阈值基准；客户端 thresholds 仍只能在其基础上收紧
)

app.include_router(create_candidate_router(
    candidate_service,
    authorize_project=lambda pid: _project_allowed(svc, pid),  # 必填可调用；router 构造时拒绝 None（fail-closed）
))
```

授权与存储安全契约（P2 复审后强制）：
- `CandidateModelService` 与 `create_candidate_router` 均要求显式 `authorize_project` callable；传 `None` 在构造时立即抛 `CandidateTransformError(code="PROJECT_AUTHORIZER_REQUIRED")`（纯离线脚本如需无项目授权模式，必须显式传 `allow_unscoped_projects=True`，该参数对 router 不适用）。
- 外部目录输入 `adapter_path` 必须解析后位于 `registry.approved_roots` 之内（解析真实路径防中间符号链接逃逸；空 `approved_roots` 一律拒绝），否则报 `ADAPTER_PATH_NOT_APPROVED`（HTTP 400，且错误消息不回显外部路径）。可用 `allow_adapter_path=False` 开启「仅 `adapter_ref`」策略（报 `ADAPTER_PATH_DISABLED`）。导出源和受控下载路径也限制在批准存储/候选受控导出根内（`EXPORT_SOURCE_NOT_APPROVED` / `EXPORT_PATH_NOT_APPROVED`）。

路由前缀：`/api/v1/projects/{project_id}/candidate-models`（与现有 `/models` 不冲突）：

|方法|子路径|说明|
|---|---|---|
|GET|`""`|overview：候选 items、当前 slot 采纳、最近成功/失败运行、boundaries|
|GET|`/transform-runs`|最近候选变换运行（含 FAILED 回执与 `base_unchanged`）|
|POST|`/preflight`|只读元数据精度预检 `{candidate, transform}` → `supported_precisions` / `recommended_default_precisions` / `unsupported_precisions` / `threshold_policy`（`weights_loaded=false`，不加载权重、不写暂存）|
|POST|`/transform`|`{candidate, transform, expected_revision?, request_key?}` → `ModelRevision+Lineage` 结果|
|GET|`/{model_id}`|`?revision&digest&slot` → 08B `CandidateDetail`（内含 02B `model_detail`、08B `lineage`、`adoption`、`trials`、`exports`）|
|POST|`/{model_id}/trial`|`{revision, expected_digest, prompt, mode, max_length?, timeout?}` → 只读重载试用回执（`in_process`/`new_process`）|
|POST|`/{model_id}/adopt`|`{revision, expected_digest, slot, decision, confirmed, expected_adoption_seq?, note?}` → 手工采纳/撤回 CAS 决定（`decision`：`ADOPT`/`REJECT`/`REVOKE`）|
|POST|`/{model_id}/export`|`{revision, expected_digest, confirmed, format?}` → 不可变导出副本回执（幂等）|
|GET|`/exports/{export_id}/files/{file_name:path}`|逐文件 sha256/manifest 与受控根路径复核后的下载（越界文件名或越界路径拒绝）|

错误码映射：重名 / `request_key` 异载荷 / CAS 与 REVOKE 目标冲突（`REVOKE_TARGET_MISMATCH`）/ 存储冲突（`TRANSFORM_RUN_CONFLICT`、`PUBLISH_INTEGRITY_CONFLICT`）→ 409；模型、导出记录不存在 / 路径越界 / 项目越权 → 404；`new_process` 试用子进程超时 `TRIAL_TIMEOUT` → **504**；缺父、错基模、阈值放宽（`THRESHOLD_RELAXATION_FORBIDDEN`）、精度不支持（`PRECISION_UNSUPPORTED`）、合并不等价、量化退化、缺确认 → 400。所有运行期失败响应 `detail.receipt` 持久化到 `candidate_transform_runs`（输入字段/阈值/holdout 角色等在运行前拒绝的直接抛错，不产生模型行）。

关键策略细节：
- **阈值只许收紧**：客户端 `transform.thresholds` 的上限型误差阈值（如 `mean_abs_error`、`max_abs_error`、`max_nll_increase`）必须 `0 <= v <= 服务端基准`，下限型（`min_cosine`、`min_token_agreement`）必须 `服务端基准 <= v <= 1`；设为 `1e9` 等放宽一律拒绝 `THRESHOLD_RELAXATION_FORBIDDEN`（设 `0` 收紧仍允许）。服务端基准由 `DEFAULT_THRESHOLDS` 或服务端构造参数 `threshold_policy` 决定。
- **非 Qwen3 / 精度预检不静默降级**：`MERGE` 显式传 `precisions` 且包含当前基座不支持的精度（如非 Qwen3 传 `Q8`）在加载权重前于 `PREFLIGHT` 阶段报 `PRECISION_UNSUPPORTED`，`details` 给出 `supported_precisions`（如 `["FP16","Q4"]`）、`recommended_default_precisions`、`unsupported_precisions`（含 `Q8_ARCH_UNSUPPORTED` 原因）。若省略 `precisions`（默认自动），服务端按基座支持列表解析默认精度（Qwen3 为 `["FP16","Q8","Q4"]`，非 Qwen3 通常为 `["FP16","Q4"]`）并在回执 `precision_selection.omitted_unsupported` 与 `precisions_effective` 显式列出排除项及原因（UI notice 同步明示，绝不静默丢弃）。UI 提供「预检可选精度与支持列表」按钮与「采用推荐默认精度」快捷按钮。
- **REVOKE 绑定当前采纳**：`decision="REVOKE"` 要求槽位当前确有 `ADOPT` 记录（否则 `NO_ACTIVE_ADOPTION_TO_REVOKE`），且传入 `expected_digest` 必须等于当前槽位 `adopted_ref.digest`（否则 `REVOKE_TARGET_MISMATCH` HTTP 409）；决定的 `ref` 永远写当前已采纳版本，绝不写正在查看的其他版本。UI 的 REVOKE 按钮也自动取 `detail.adoption.adopted_ref` 作为目标。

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

- 单测（真实 Python 输出 fixture + 纯函数/静态渲染）：`tests/ui/integration/r6-candidate-models.test.tsx`（10 项 PASS），Python fixture 摘要校验：`tests/models/registry/test_r6_08b_web_fixture.py`（4 项 PASS）。
- 真实 Chromium 1280/390 旅程脚本：`tests/ui/integration/r6_08b_browser.py`。
  脚本在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-*` 下用 Vite 把正式 `CandidateModelsPanel` 打包为临时挂载页（不覆盖 `apps/web/dist`），挂载真实 `ApplicationService` + 真实 `ModelImportRegistry` + `create_candidate_router`（通过 `create_app(svc)` 的真实 FastAPI 应用 `include_router` 挂载，同源 loopback HTTP），用 Playwright 驱动真实 Chromium。
