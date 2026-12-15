# xModel-Ext 0.1.0 — R4 UI_PLATFORM_FIRST / TOOLCHAIN_FIRST

Status: OWNER_DIRECTION_RECORDED / AFFECTED_PRODUCT_AND_L2_DELTA_PROPOSED / NOT_FROZEN. Owner explicitly states xModel-Ext is not a CLI tool, it is an easy-to-use platform with UI. Current frozen PRD exact blob 9437a941809533b3aa6e386812ee856cddc3f49b, Freeze #1/7728788304; R3 base ccd13f663480a1c7f90a54afe30fab672f97b67e, R11 candidate source 80cfa857b170c385bd98261158842fc75fb17377 and evidence ad7dc07ef4c7ac0b4324538ed7af353f6e7afe4f. R3 plan and original frozen PRD are retained unchanged; this delta explicitly changes affected product interaction requirement F10, not an implicit rewrite or new release approval. No prototype or UI implementation claimed in this document.

## 1. Product correction

**Primary product is a graphical model-specialization platform, not a command-line wrapper.** CLI is optional developer/automation consumer of the same services; it is not an accepted substitute for the primary UI. 0.1.0 requires a usable UI. Proposed affected PRD replacement F10: graphical project creation, model/recipe selection, data intake, generation, training, evaluation, progress/log/cancellation/resume and export in one guided workflow; simple default configuration, expandable advanced native parameters, visible constraints and actionable errors. No need for users to type CLI commands or write training scripts for the supported main path. AC01 and AC07 explicitly exercise UI with real tool results, compare equivalent manual upstream workflow and disclose measured benefit; no fake progress. Other frozen functional requirements, 8 AC denominator, domain/quality/actual runtime obligations and compression/quantization later 0.1.x remain unchanged. Owner requirement is confirmed by current instruction, exact affected delta qualification/freeze remains pending.

## 2. Proposed architecture, not yet technology freeze

Default recommendation: self-hosted local-first Web UI in browser, usable from Windows while Python computation runs on owned Linux/CPU/GPU host. Avoid desktop-only distribution, multi-tenant service, complex cloud architecture, and generic workflow editor. Proposed React + TypeScript with mature component library (e.g. Ant Design) and Vite, Python FastAPI thin API, existing Python package/services and native worker adapters. These framework names are implementation candidates, not tested/pinned dependencies; validate build/API composition once and choose minimum sufficient stack. Alternative Streamlit/Gradio for quick demo; simpler initial setup but less control over stateful workflow, job recovery, navigation and long-running task UX. Alternative native desktop app adds packaging and remote worker complexity. No new database service required initially; one local service owns project/asset/run manifests and stage journal; atomic writes, single active writer, explicit run identity and resource admission; use SQLite only if measured need. Service defaults to loopback; remote access only explicit configured authenticated route/Tailscale/SSH tunnel, not public binding. Browser cannot read arbitrary server paths or run shell; server validates user-selected approved roots and actions, no credentials in frontend. Existing model directories registered, not copied by default. API checks and backend workers control side effects, no implicit download, no GPU queue when unavailable. UI displays actual observable status not invented percentages. Stop/resume and exact checkpoint handling remain worker responsibilities. No new generic training/serving engine.

Monorepo: apps/web for graphical frontend; src/xmodel_ext for shared contracts, model/data/eval/generation/training/export adapters, application service/API/workflow, CLI optional. Tests under tests/ by concern. One canonical application service; no parallel CLI/UI workflow implementations. Current R11 CLI package is a reusable starting point, not disposable or already full product. Use installed native HF/TRL/PEFT/Datasets/SacreBLEU and existing llama.cpp where qualified. No model download or model-specific experiment required for UI construction.

## 3. Main UI journey and screens

1. Projects / workspace: create/open, specialization objective and domain, hardware/resource profile, supported and unsupported target types. Default 0.1.0 teaching-assisted fine-tuning; compression/quantization visible as not yet available.
2. Model library and selection: existing paths/cache, metadata-only online discovery when explicitly requested, role-specific candidate filter, actual model evaluation comparison, release/source/format/license/identity status, resource and backend compatibility, user selection confirmation; never automatic acquisition.
3. Data workspace: import or reuse, preview sample/role counts, scenario groups, lineage, validation/overlap flags, evaluation/fit role separation, generation coverage gaps. No automatic data-role promotion.
4. Data generation: choose supported teacher/recipe, preview prompts, sample generation, inspect accept/reject reason, cache identity, batch generation and curated artifact. Actual output and finish reason, not simulated content.
5. Specialization configuration: target model, teacher, data, native recipe/parameters; guided presets and advanced configuration; preflight resources/backend/model availability; explicit plan and run.
6. Runs: stage timeline, actual sample/update counts, loss when available, CPU/GPU status and native logs, cancel/resume, failed reason and next action, retained artifacts.
7. Evaluation & comparison: BASE/ordinary SFT/teacher SFT and teacher, directional/semantic/completion metrics, resource usage and uncertainty, compare actual results; no scientific claim if not measured.
8. Artifacts & experience: export base+adapter/manifest/report, exact identities, actual reload result, previous runs and recipe reuse, negative results preserved.

UI composition: left navigation by workflow, project context and resource indicator, main work area with forms/tables/comparisons, clear primary next action and detailed advanced options. No fabricated benchmark, charts, progress or selectable unsupported backend. Empty project, missing inputs, GPU busy, incompatible model, invalid data, canceled/failed runs all actionable. Native tools remain behind service. Use browser actual end-to-end test of common path with small engineering fixtures and real API/native calls; actual selected-model FP16/E3 and full product use in application phase. No complex drag/drop DAG editor or simultaneous desktop/CLI/Web product implementations.

## 4. R4 DAG

16 nodes / 23 dependencies; static ID/ref/acyclic validation PASS. 10 toolchain nodes: common contract, model registry/check, data/evaluation, inference/generation, training/export, W01 application service, U01 UI shell, U02 integrated platform. U01 parallel after C01; U02 waits on W01 + U01, M03 uses U02 + D02. D02 may prepare actual data in parallel but not block toolchain/UI. D03 and X01 then actual application validation, V01 and Z01. V100 unavailable does not block toolchain or UI. All 8 formal product AC remain; 0/8 currently.

| Node | Title | Predecessors |
|---|---|---|
| C01 | 公共合同、工具适配与项目身份 | — |
| M01 | 模型注册、发现与检查工具 | C01 |
| M02 | 模型兼容性与筛选工具 | M01 |
| D01 | 数据管理、导入、角色隔离与清洗工具 | C01 |
| E01 | 评价工具与领域协议 | C01 |
| D02 | 应用案例数据复用与缺口补充 | D01, E01 |
| G01 | 推理与数据生成工具适配 | C01 |
| M03 | 应用案例模型比较及用户选择 | U02, D02 |
| T01 | 训练、断点恢复与导出工具适配 | C01 |
| D03 | 应用案例教师生成与训练数据 | M03 |
| W01 | 工具链集成、应用服务与执行状态 | M02, D01, E01, G01, T01 |
| V01 | 应用案例真实闭环与产品验收 | D03, X01 |
| Z01 | 经验收敛与0.1.0交付 | V01 |
| X01 | 选定模型后端实际E3资格 | M03 |
| U01 | UI 产品骨架与公共交互 | C01 |
| U02 | UI 全流程集成与易用性验证 | U01, W01 |

Machine readable [task-dag-r4.json](task-dag-r4.json). Layers: C01 → M01/D01/E01/G01/T01/U01 → M02/D02 → W01 → U02 → M03 → D03/X01 → V01 → Z01. Existing R3 and R11 preserved. No live native issues/claims or implementation merge in this design round. Next smallest step: finalize affected UI/service contracts and minimal stack with actual browser/API smoke, develop U01 alongside native tools, then U02 connects actual operations. Do not spend this phase on optimizing particular models. No GPU or model downloads.

## 5. Evidence and experience

Actual current repo readback confirmed frozen PRD F10 previously allowed CLI or minimal local form, R3 W01 CLI-first, R11 only candidate CLI code; conflict with explicit Owner UI requirement is real. Correction is materially affected product interaction and architecture, not a cosmetic label. Prior R5–R11 native CPU, install/build and tool evidence retained. Proposed 16-node topology validated only statically; no frontend/backend build or browser test performed, technology selection not frozen. No user research or UI usability measurement claimed. This round design checkpoint only, not full Product/L2/Task freeze.
