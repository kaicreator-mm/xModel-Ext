# R4.3 — Dataset Factory & Specialization Toolchain First

Active scope per Owner 2026-12-16. Tracking #48; parent #1. Preserve prior R4.1 frozen obligations and R4.2 engineering-first execution. PR44–47 inherited, not reimplemented. No large-scale scheduling: only existing local sequential batch handling, status and recovery. No distributed queue or cluster manager.

## Priority
1. Rich, usable dataset construction: demand presets, discovery/import/retrieval, generation methods, quality/revision, feedback, versioned assets and guided UI.
2. Four tool adapter families: distillation, fine-tuning, pruning, quantization. Mature tools first, common adapter interface and compatibility probes. Candidate tools in prior capability catalog are not yet verified; choose exact versions and native paths at implementation. Distinguish remote response KD from local logits KD; distinguish physical pruning from masks and quantized artifact bytes from parameter count.
3. Recipe integration: declare required data roles/formats/coverage/calibration, resolve existing data first, generate missing FIT candidates, evaluate and select version, configure backend, show real outputs and comparison. No GPU/actual model dependency for engineering start.

## DAG
- DF01 — 数据需求、覆盖与配方输入契约; depends on inherited baseline; PARTIAL; PR47
- DF02 — 数据发现、导入、检索与知识源; depends on DF01; PARTIAL; PR44/45
- DF03 — 数据生成方法池; depends on DF01; PARTIAL; PR46/47
- DF04 — 数据清洗、质量评价及修正; depends on DF02, DF03; PARTIAL; PR44/46/47
- DF05 — 需求驱动迭代数据建设; depends on DF04; OPEN; PR47基础
- DF06 — 数据资产与版本管理; depends on DF04; OPEN; PR46/47基础
- ST01 — 蒸馏工具适配; depends on DF01; PARTIAL; 既有 G01/T01 及 PR42/46
- ST02 — 微调工具适配; depends on DF01; PARTIAL; 既有 T01
- ST03 — 剪枝工具适配; depends on DF01; OPEN; 既有能力目录候选
- ST04 — 量化工具适配; depends on DF01; OPEN; 既有能力目录候选
- UX01 — 统一 Recipe、易用 UI 与平台验收; depends on DF05, DF06, ST01, ST02, ST03, ST04; OPEN; 既有 W01/U02 及 PR44–47

11 nodes / 16 edges, 5 layers. Original formal DAG 10/16 unchanged; new toolchain 0/11 complete, inherited partial evidence. R4.3 adds 0.1.0 pruning/quantization adapter scope (not production qualification of every model); supersedes only conflicting tool-scope deferral in previous capability catalog. Final delivery requires R4.3 engineering scope and original application qualification. Maintain separate progress denominators.

Actual provider calls and target model tests remain unexecuted; no extra organizational review. Keep native tool availability and scope explicit. All attempts and experience in tracking issue.
