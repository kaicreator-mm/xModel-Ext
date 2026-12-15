# xModel-Ext 0.1.0 — R3 TOOLCHAIN_FIRST (proposed L2 delta and Task DAG)

Status: PROPOSED_L2_DELTA / PLANNING_DAG_NOT_FROZEN_NOT_MATERIALIZED. Owner asks whether toolchain should precede model-specific training and requests continuing development. This is a proposed architecture/sequence correction, not a new Product Freeze or claimed Owner approval of the exact delta. Frozen product PRD R2 blob 9437a941809533b3aa6e386812ee856cddc3f49b, freeze #1/7728788304, remains unchanged. L2 R2 source fd5347f456bf54a84f1b514bb3bb56c2066d1f25; R2 planning DAG blob d6bb090eb2a20bea0214d584502078b1ab97cd7b retained as history. [R3 machine topology](task-dag-r3.json) exact commit 8b756a7054e143a0402c27e82ba4c7a9ae55f583, blob 7357b6b0c404d121600b416d66f0b90ff0bd128d.

## 1. Architecture correction

xModel-Ext is a reusable toolchain for large-model-assisted small-model specialization, not a model-specific translation research project. R2 unnecessarily placed actual model comparison M03 and real corpus D02 before W01 toolchain integration, and treated old #3 selected-model E3 as a global architecture gate. R5/R7/R8/R9/R10 already provide actual native CPU training, dataset/metric/generation, metadata/tokenizer and existing GGUF inference evidence. Remaining target model identity, GPU FP16, data quality and scientific results are application/route-specific unknowns, not evidence that the model-independent interfaces cannot be implemented.

Use ADS 4.19.0 Architecture Design Standard (exact 933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c, blob 51fad2c5b35779bcd402eb62cab9a6e563e6dd93 §4): when full physical execution is not feasible, identify unproven seam and assign bounded representative integration check at first legal dependency-complete point; do not demand full release demo before L2 Freeze. Architecture Research Demo Standard blob acf9be390a3cad77abbcccc9ce3b953cc1acad2a preserves real E3 when material. Proposed focused qualification of CPU/common-toolchain architecture based on actual inherited evidence; selected-model GPU E3 remains required for enabling that route and release, as X01. Explicitly assess whether any unresolved high-impact issue affects the common architecture itself; if so resolve narrowly or keep that scope HOLD. No assertion that exact L2 is already frozen or that existing #3 E3 has been waived. Stop new model-specific probes and tuning until tools exist; no new weights.

## 2. Toolchain design (first milestone)

One Python monorepo, local CLI/project, thin adapters, one native backend per capability first. Shared contracts are small, typed/versioned, use existing Python libraries, original native options/outputs remain inspectable. No general distributed scheduler, no new training engine, no custom inference kernel, no large dashboard. 
| Tool | First supported route | Reuse and boundary |
|---|---|---|
| Project/config/contracts | local JSON/JSONL manifests, typed requests and receipts | Stable artifact refs, roles, tool and environment identities; no separate metadata service |
| Model registry/selection | huggingface_hub, Transformers AutoConfig/Tokenizer, Safetensors headers, existing GGUF inspection | metadata-only remote discovery; no implicit weight fetch; model availability and verified capabilities separate; manual user choice; actual rank later |
| Data toolkit | HF Datasets import/map/filter, native file formats; existing MT-Pruning source-validation methods | provenance, grouping, overlap/quality flags, dataset manifests, no teacher output as independent reference |
| Inference/generation | Transformers generate, optional existing llama.cpp inference route if needed | backend-native chat template, token policy, decoding and structured finish reason; teacher generation as batch consumer; caching and cleaning; EasyDistill/Distilabel only if measured gap |
| Training | TRL SFTTrainer + PEFT + Transformers/Accelerate | native LoRA, optimizer and checkpoint/reload; no custom trainer; unsupported routes explicitly unavailable |
| Evaluation | SacreBLEU and domain profile interfaces | raw/strict completion metrics, errors, direction, resource evidence, consistent denominators; no mandatory external judge |
| Export | PEFT/Transformers native save/reload | base + adapter manifest and bytes; no claim of merged/quantized outputs before supported |
| Workflow/CLI | one guided local CLI and stage journal | preview/plan/check before actual execution, no hidden downloads, serial GPU stages, native logs and safe resume; project-owned Woodpecker validation where applicable |

Proposed CLI use (names not frozen): init, models scan/inspect/check, data import/check, plan, generate, train, evaluate, export, run/status/resume. Commands must work as independent tools and one composable workflow. Tool-chain integration uses actual native functions on small synthetic engineering fixtures with explicit evidence labels, not mock-only acceptance. Exact existing CPU runtime and results reused, no repetitive model-specific experiment campaign. Native Transformers/TRL/PEFT/Datasets/SacreBLEU prior proven; no mandatory new packages. Toolchain completion is engineering milestone only, not 0.1.0 release.

## 3. Revised topology

14 nodes / 20 edges; static check unique IDs, dependency existence, no cycles PASS.
| Node | Concern | Lane | Predecessors |
|---|---|---|---|
| C01 | 公共合同、工具适配与项目身份 | TOOLCHAIN | — |
| M01 | 模型注册、发现与检查工具 | TOOLCHAIN | C01 |
| M02 | 模型兼容性与筛选工具 | TOOLCHAIN | M01 |
| D01 | 数据管理、导入、角色隔离与清洗工具 | TOOLCHAIN | C01 |
| E01 | 评价工具与领域协议 | TOOLCHAIN | C01 |
| D02 | 应用案例数据复用与缺口补充 | APPLICATION_VALIDATION | D01, E01 |
| G01 | 推理与数据生成工具适配 | TOOLCHAIN | C01 |
| M03 | 应用案例模型比较及用户选择 | APPLICATION_VALIDATION | W01, D02 |
| T01 | 训练、断点恢复与导出工具适配 | TOOLCHAIN | C01 |
| D03 | 应用案例教师生成与训练数据 | APPLICATION_VALIDATION | M03 |
| W01 | 工具链集成与可用CLI | TOOLCHAIN | M02, D01, E01, G01, T01 |
| V01 | 应用案例真实闭环与产品验收 | APPLICATION_VALIDATION | D03, X01 |
| Z01 | 经验收敛与0.1.0交付 | RELEASE | V01 |
| X01 | 选定模型后端实际E3资格 | APPLICATION_VALIDATION | M03 |

```mermaid
flowchart TD
  C01["C01 公共合同、工具适配与项目身份"]
  M01["M01 模型注册、发现与检查工具"]
  M02["M02 模型兼容性与筛选工具"]
  D01["D01 数据管理、导入、角色隔离与清洗工具"]
  E01["E01 评价工具与领域协议"]
  D02["D02 应用案例数据复用与缺口补充"]
  G01["G01 推理与数据生成工具适配"]
  M03["M03 应用案例模型比较及用户选择"]
  T01["T01 训练、断点恢复与导出工具适配"]
  D03["D03 应用案例教师生成与训练数据"]
  W01["W01 工具链集成与可用CLI"]
  V01["V01 应用案例真实闭环与产品验收"]
  Z01["Z01 经验收敛与0.1.0交付"]
  X01["X01 选定模型后端实际E3资格"]
  C01 --> M01
  M01 --> M02
  C01 --> D01
  C01 --> E01
  D01 --> D02
  E01 --> D02
  C01 --> G01
  W01 --> M03
  D02 --> M03
  C01 --> T01
  M03 --> D03
  M02 --> W01
  D01 --> W01
  E01 --> W01
  G01 --> W01
  T01 --> W01
  D03 --> V01
  X01 --> V01
  V01 --> Z01
  M03 --> X01
```

Layers: C01 → M01/D01/E01/G01/T01 → M02/D02 → W01 → M03 → D03/X01 → V01 → Z01. Toolchain milestone W01 depends only on common tool outputs; D02 actual domain data preparation may proceed in parallel if existing eligible assets available, but cannot block W01. M03 explicitly consumes finished toolchain and actual domain data, D03 and X01 then independently provide data generation and selected-model E3 evidence. V01 requires both, Z01 release convergence. Actual GPU availability is runtime constraint, not an edge. All original PRD F01–F07/F09–F11 and AC01–07/10 remain, no physical pruning/quantization in 0.1.0; later 0.1.x tools may add ModelOpt/LLM Compressor or other validated backend after actual need.

## 4. Mutation and evidence record

Initial R2 was planning only. R3 proposed: change concern boundaries M01/M02/D01/E01/G01/T01 to reusable tools; W01 no longer depends on M03 or D02, instead consumes M02/D01 and existing G01/T01/E01. M03 depends on W01/D02 (former separate M02/E01 are transitive), D03 depends on M03 (former G01/D02 are transitive), add X01 after M03, V01 requires D03 and X01 (W01 transitive). No actual readiness manufactured, no production issue dependency graph was written. No new version scope or reduced quality/validation requirement. Task Packs/write sets remain proposals. Focused L2 delta review/Freeze and native dependency materialization/readback needed before formal dispatch. Existing #3 Qwen route remains stopped and superseded; proposed X01 carries all selected-model E3 obligations. Until this change is approved, old E3 not formally closed or moved. Prior actual CPU evidence can satisfy matching bounded interface checks with currentness proof; actual target GPU route still UNKNOWN, never shown as verified. 
Next work: finalize common contract and executable composition path, then implement M01/D01/E01/G01/T01 in parallel after C01; M02 then W01. No more isolated candidate screening or training before the toolchain is usable. Existing research R5–R10 evidence retained; no new inference/training/data/weight acquisition this planning round. Formal product AC0/8. 
