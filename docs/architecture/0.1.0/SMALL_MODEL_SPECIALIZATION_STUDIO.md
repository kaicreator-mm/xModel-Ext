# Small Model Specialization Studio (R4.3)

Owner-approved product objective: easy, extensible small-model specialization, local-first, data-driven; not a distributed training platform. Inherit R4.1 actual qualification and R4.2 engineering-first overlay. Tracking #48, original 10/16 remains; R4.3 0/16 completed, partial evidence inherited.

## Product journey
1. Goal: domain/task, target quality, parameter or deployment size, hardware, existing assets.
2. Inspector: inspect local config/tensor metadata and compatible methods without weight acquisition; separate estimated from measured facts.
3. Advisor: rule-first recommendation with rationale, unknowns, prerequisites, data needs and possible method sequence. Optional LLM assistance later; no automatic execution or paid calls.
4. Dataset Factory: acquire/preview/map/import, extract knowledge, generate, augment, annotate, clean, repair, evaluate, fill gaps, register and reuse versions. Training, calibration and evaluation use distinct roles and formats; synthetic FIT is never independent reference.
5. Recipe Studio: select templates, edit allowed parameters and data bindings; reuse existing typed RecipeDefinition and native execution service. Planning proposal is not an execution grant. Four families: response/logits KD where supported, SFT/LoRA, physical structured pruning, PTQ/quantization. Exact backend identity and support evidence before runnable status.
6. Evaluation Lab: comparable domain and retention scores, completion, parameters/bytes/latency/resources, errors, coverage feedback; no fake metrics. Reuse directional protocol and original acceptance denominators.
7. Asset Registry: local references and exact content identities, parents, dataset/recipe/result provenance, export and reload evidence; no redundant weight copies.
8. Extension and Experience: Python typed capabilities, adapter registration, templates, evaluator and data methods, versioned successful/failed experience. No arbitrary code loading from imported recipes, no plugin marketplace.

## Architecture boundaries
- UI is thin React/AntD over existing FastAPI ApplicationService. Reuse SQLite state and sequential explicit execution; no cluster manager or distributed scheduler.
- Existing contracts/recipe.py remain the executable recipe source of truth. Advisor plans and dataset demands compile into supported capabilities only after validation; don't bypass matched FIT, teacher qualification or protected role isolation.
- Model backend adapters own actual runtime calls; inspector and advisor do not load weights. Dataset tools run on CPU independent of chosen student. No model downloads, paid calls or V100 occupation while current GPU unavailable.
- P0 common workflows first. Candidate external libraries are not guaranteed compatible until native small fixture and target-specific evidence. No production claims from fixture alone.

## Expanded DAG
- DF01 数据需求、覆盖与配方输入契约 — dependencies: inherited baseline; PARTIAL
- DF02 数据发现、导入、检索与知识源 — dependencies: DF01; PARTIAL
- DF03 数据生成方法池 — dependencies: DF01; PARTIAL
- DF04 数据清洗、质量评价及修正 — dependencies: DF02, DF03; PARTIAL
- DF05 需求驱动迭代数据建设 — dependencies: DF04; OPEN
- DF06 数据资产与版本管理 — dependencies: DF04; OPEN
- ST01 蒸馏工具适配 — dependencies: DF01; PARTIAL
- ST02 微调工具适配 — dependencies: DF01; PARTIAL
- ST03 剪枝工具适配 — dependencies: DF01; OPEN
- ST04 量化工具适配 — dependencies: DF01; OPEN
- UX01 统一 Recipe、易用 UI 与平台验收 — dependencies: DF05, DF06, ST01, ST02, ST03, ST04, ST06, EV01, AR01, EX01; OPEN
- ST05 Model Inspector：模型结构与可特化性分析 — dependencies: inherited baseline; PARTIAL
- ST06 Specialization Advisor：目标分析与方法推荐 — dependencies: ST05, DF01; PARTIAL
- EV01 Evaluation Lab：统一评价、实验比较与反馈 — dependencies: DF01; PARTIAL
- AR01 Model & Artifact Registry：资产交付与复用 — dependencies: DF06, ST05; PARTIAL
- EX01 Method & Adapter SDK / Experience Library — dependencies: ST01, ST02, ST03, ST04, EV01, AR01; PARTIAL

16 nodes, 31 edges, 7 layers. UX01 is the integrated engineering gate; Z01 retains original V01 plus UX01. No added full design review. Track actual evidence and blockers in #48.

## Initial implementation evidence
- `contracts/studio.py`: deterministic goal proposal, canonical ordered methods, teacher selection, numeric target checks, data needs and explicit non-runnable status; `/studio/proposal` and Recipe page entry. It does not replace the executable RecipeDefinition or claim native capability.
- Actual 3/3 planner tests and service/API compilation: job_01M9Z2VBDQ00FVGXBA2RBP1TA4. Actual frontend production build and 15/15 tests: job_01M9Z2XG16007VV73H4P6BPXHR. Existing bundle-size warning retained.
- ST06 remains PARTIAL. Inspector, actual backend capability results, concrete dataset needs and executable recipe binding still to be integrated. HTTP service runtime test not executed (FastAPI absent on jump host). No actual model/GPU/paid provider call. Planner uses user-declared numbers, not measured model parameters; calibration needs described as FIT representative inputs, not a new admitted evaluation role.
