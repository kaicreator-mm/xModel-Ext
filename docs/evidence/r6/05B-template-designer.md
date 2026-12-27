# R6 05B · 模板设计器与 04A–04C 浏览器接续证据

## 范围

- 四页签共享 Chat / proposal：模板、训练方式、评测方式、预设。
- de-ui Chat / List / DAG 只负责显示；结构编辑位于宿主侧栏。
- DraftRevision、TemplateRevision、MethodRevision、Preset 与独立 EvaluationProtocol 均为追加版本；保存、校验、确认均不授予执行、训练或采纳权限。
- 本次补齐训练方式页签的 EffectiveConfig 编译入口，并用真实服务验证 04A–04C 与 05B 的接续。

## 自动化验证

- 前端 Node 测试：152/152 PASS。
- `pnpm exec tsc --noEmit`：PASS。
- `pnpm build`（含第二次 `tsc --noEmit` 与 Vite production build）：PASS。
- EffectiveConfig 方法草案回归：`test_method_designer_draft_envelope_compiles_as_method_not_parameter_dict` PASS。
- 真实 Chromium 生产包旅程：`05B-method-browser-report.json` 中 7/7 PASS，1280×900 与 390×844 截图均已归档。
  - 方法来源解析并写入 Chat。
  - 方法 Schema 与参数范围显示。
  - EffectiveConfig 返回实际 backend、参数 trace 与资源范围，且仍非执行授权。
  - 共享草案同步为 append-only Chat DraftRevision。
  - 离线评测要求解析、独立协议 revision 1 持久化，未替换模型。
  - 390px 页面 `scrollWidth=390`；宽表只在自身容器横向滚动。
  - console error、page error、非预期 request failure 均为 0。

## 集成中修复的实际问题

1. 最终页签不是旧面板的“生成有来源草案 / 保存到 Chat / 保存独立协议版本”，浏览器测试已改为真实 DOM 标签，不恢复旧面板来迎合测试。
2. EffectiveConfig 卡片必须使用 `{method_revision: draft}` Envelope；编译器新增对 `proposal_type=method` 草案的分类，避免把 `catalog_method_id` 误当训练参数。
3. 项目 ID 来自设计器宿主 `state.project`，不存在于共享 proposal；修复了 `/projects/undefined/studio/effective-config`。
4. 旧 Studio 只读专家参数表缺少横向滚动容器，导致 390px 页面宽度膨胀到 1678px；增加表内滚动后页面宽度为 390px。

## 边界

- 本证据是 CPU / 浏览器配置与持久化验证，不是 GPU 训练、模型质量、真实 Gemini 生成或发布验收。
- R41 图编译只生成规划草案；05C 实例化与准入、06A 持久执行、08A 独立评测另行验证。

## 最终独立复审（候选 `28eba54`）

独立复审（只读；16 个探针中 15 PASS、1 FAIL 属 06B 的日志值脱敏；另 Web 探针 12/12、`r6-templates.test.tsx` 13/13）：05B **无 P0 / P1 / P2，P3=3**，处置如下。

- **P3-1（已修复，`f0d5d0b`）**：`template_save` 不做服务端语义校验，含未知节点字段的模板可入库（Web 层先验后存，05C / 06A 编译再次把关，不可执行）。现服务端保存前执行 `validate_template`，error 级诊断拒绝保存（HTTP 400，`field_errors` 携带 `UNKNOWN_FIELD` 等诊断码）。回归：`tests/api/test_r6_template_api.py::test_server_refuses_to_store_a_template_that_fails_validation`。
- **P3-2（记录，未改）**：模板顶层未知字段被静默折叠进 `metadata`，不报 `UNKNOWN_FIELD`；节点 / 边 / 执行字段的未知键均拒绝。Web 生成的载荷键集固定，不受影响。后续建议：对顶层未知键补诊断或拒绝。
- **P3-3（已修复，`f0d5d0b`）**：复审怀疑 `RevisionStore.list` 的 SQL 分页窗口先于 Python 侧 filter 截断。实读代码：SQL 不带 LIMIT，filter 与游标位置在全量行上应用，该怀疑不成立；但复核时发现真实缺陷——游标编码把 canonical JSON 先 `.decode()` 再 base64，任何第二页都抛 `TypeError`（Web 未使用列表游标，故此前未暴露）。已修复并补回归 `tests/contracts/test_r6_revision_store.py::test_filtered_listing_walks_every_matching_row_across_pages`（过滤与不过滤、limit 1 / 7 / 29 / 30 / 31 的全量游标遍历）。
