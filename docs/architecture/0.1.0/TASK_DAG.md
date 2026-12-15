# xModel-Ext 0.1.0 — TASK_DAG R2 selection & generation first

**DRAFT PLANNING / NOT FROZEN / NOT MATERIALIZED**. Owner directs adding model selection and data generation, prioritizing mature/existing tools. Frozen PRD R2 unchanged (F01–F07/F09–F11; 8 AC). Source L2 0767e462d4b832cce99fe5ef0d7c87fd82d2fe7b and [selection design](L2-model-selection-evaluation.md). ADS 4.19.0 Task Decomposition blob 13ded16f7c0a69d16ceb41561ce5e026a49d81bf and DAG Governance d1ce81f9b66b6b9d9b7005928609a55a0f3d8b94. This is the initial proposed planning topology, not a materialized live DAG or dispatch authority. [Machine-readable DAG](task-dag.json).

## 1. Reuse policy and data generation contract
- REUSE first: MT-Pruning eligible data/generation, bilingual error/coverage, cache/provenance, existing generation recipes and code where actual source/role/license/compatibility qualified. Domain-Harness simulation experience for scenario families and independent reference isolation, not automatic corpus transfer. No protected panels; no new corpus merely to fill quota.
- Default data route: existing eligible JSONL/Parquet -> Hugging Face Datasets native processing -> grouped partition/manifest -> actual gap report -> generation only for missing seeds/training examples. Dataset library operations do not guarantee group isolation; thin platform contract does.
- Tool selection G01: existing validated generation route first; EasyDistill pipeline (augmented instruction and teacher response SFT) or Distilabel steps (synthetic/AI-feedback) as candidate **one** adapter. Native Transformers teacher generation fallback if it is the simpler already installed route. NeMo Data Designer/Curator only if real scale/dedup gap warrants and compatible resource evidence; no mandatory RAPIDS/GPU distributed stack. Upstream source docs: [EasyDistill](https://github.com/modelscope/easydistill/blob/main/docs/pipelines.md), [Distilabel](https://huggingface.co/docs/hub/main/datasets-distilabel), [HF Datasets](https://huggingface.co/docs/datasets/package_reference/main_classes), [NeMo Curator](https://docs.nvidia.com/nemo/curator/v26.09/curate-text/synthetic). Docs evidence only, not tool installation or compatibility PASS. Pin exact version/license/format at actual adapter admission. No paid API or auto model download.
- Separate **scenario/seed coverage generation** (D02, role-bound before selecting teacher, optional existing approved generator) and **teacher supervision generation** (D03 after M03). Independently verified DEV/EVAL references are not outputs of the model being assessed. Independent reference may be reused or separately authored and bilingual adjudicated. If unknown or insufficient, hold corresponding comparison, not synthetic teacher-as-ground-truth.
- GenerationSpec: domain profile, source group/role/coverage gap, generator and exact model/backend/recipe/seed, prompt and decoding, schema, input/output artifact digests, dedup policy, validators, budget, cache identity and acceptance. Each output retains group/source lineage, direction, generation metadata, raw/normalized text, quality/accept or rejection reasons, count and failure. Cache key includes model identity, input, template, decode, schema and validators. FIT group split before generation; descendants inherit parent group/role. No final blind test output or labels into FIT or teacher.
- First profile zh↔my: numbers/units, negation, names/POIs, omissions, language/EOS and Unicode handling; quality reference separate; matched normal reference-SFT and teacher-SFT use same group prompts, student, token/update budget and report unavoidable target differences. D03 actually emits usable data and evidence, not just another dataset design. If exact eligible existing teacher cache available, reuse as actual output with lineage; otherwise run one bounded batch with selected teacher. Sample counts and evaluation floors determined before outcomes, not arbitrary large quota.
- Model discovery follows L2 R2: local inventory and metadata-only, recent releases prioritized (180d configurable), capability hard gates, staged domain evaluation, actual pair confirmation. Excluded Qwen3 pair not a fallback. No new weights without explicit user approval.

## 2. Proposed topology
13 nodes, 22 directed edges. All P0 for first core loop, not 13 parallel agents. True dependencies below.
| ID | Concern | Required predecessors | Resource | Deliverable / acceptance |
|---|---|---|---|---|
| C01 | 共同合同与可复用工具适配边界 | — | CPU | ProjectSpec、ModelRef、DatasetManifest、GenerationSpec、EvaluationProtocol、SelectionReceipt、RunSpec 版本化合同；统一身份、角色、禁下载和错误语义；合同正负例、真实上游接口映射；不自行实现训练器/生成框架 |
| M01 | 模型注册与候选发现 | C01 | CPU | 本地已有资产及 HF 缓存只读盘点；显式 metadata-only Hub 检索；日期来源、精确身份、架构/精度/许可证；真实本地元数据扫描；缺失/旧模型/拒绝项可见，无下载副作用；HfApi/cache 复用 |
| M02 | 模型兼容性及角色筛选 | M01 | CPU | 教师/学生分别资格和候选过滤；适配真实设备、格式、后端、资源估算，输出理由；拒绝不支持格式、缺失资产和旧拒绝组合；不把 metadata-only/估计当运行支持 |
| D01 | 领域数据资产复用与角色盘点 | C01 | CPU | 复用 MT-Pruning 等既有数据的允许角色/来源/许可/场景族/哈希清单，实际覆盖矩阵和缺口；实际可用数据清单或明确 NO_ELIGIBLE_DATA；不读取被排除/保护集、不重复生成 |
| E01 | 领域评价协议与评价器 | C01 | CPU | 通用评价合同、首个 zh↔my profile；SacreBLEU chrF/chrF++、完成率、严重语义错误、必要能力、资源证据、配对不确定性；实际指标库、已知结果测试、完整分母/方向/场景族；独立参考角色；不下载 judge |
| D02 | 领域场景与独立参考缺口补充 | D01, E01 | CPU/可选现有生成器 | 基于覆盖缺口复用或补充 FIT_SEED、DEV_SELECTION、INDEPENDENT_EVAL、RETENTION；按组隔离，独立参考不由被评教师提供；实际角色资格与预声明协议；若无缺口可据实 REUSE_ONLY，不强制造数据；无法独立核定则 HOLD 相应评价 |
| G01 | 数据生成工具适配 | C01 | CPU; 实测小样本按资源 | 优先接入已有 MT-Pruning 生成/缓存/清洗工具；验证 EasyDistill 或 Distilabel 之一，必要时直接原生 Transformers；结构化输入输出、缓存与失败恢复；实际已存在工具的可用接口/许可/版本验证及一次有限原生生成或工具调用；无模型下载/付费依赖；不重写生成框架 |
| M03 | 候选模型比较及配对选择 | M02, E01, D02 | CPU/GPU按实际资源 | 分级 baseline 评价、教师独立领域优势、学生资源/适配潜力比较；SelectionReceipt 绑定明确选择；至少一个实际可用组合的对照证据或 NO_ELIGIBLE_PAIR/INCONCLUSIVE；没有用户选择不执行、不下载；失败不冒充完成正结果 |
| T01 | 原生训练与断点导出适配 | C01 | CPU; GPU验收按资源 | 复用已安装 TRL/PEFT/Transformers 与 R5 CPU 原生微调证据，薄训练、checkpoint、export/reload 接口；实际 native 调用、恢复/导出合同；选定模型对应实际 E3 证据，不能把小型CPU probe 当 V100 通过 |
| D03 | 实际教师生成、清洗及训练集封存 | D02, G01, M03 | CPU/已选教师推理资源 | 用已选教师生成或复用 exact cache；覆盖缺口导向、样本验证/去重、教师和普通参考 matched FIT 双臂清单；至少一批实际生成及质量筛选回执，记录原始/接受/拒绝与失败；已存在同身份合法产物可复用，禁止测试泄漏、教师输出当独立参考 |
| W01 | 统一引导式工作流与运行日志 | M03, G01, T01, E01, D02 | CPU | 一个 CLI/本地工作流组合模型选择、数据、生成、微调、评价、导出；取消/恢复/缓存/资源协调；真实本地端到端接口、未支持状态不启动；不依赖 D03 完成才可做 wiring；Woodpecker/实际验证依冻结合规入口 |
| V01 | 实际产品闭环与易用性验证 | W01, D03 | CPU/GPU按资源 | 固定协议/数据/选定模型的 BASE、普通SFT、教师SFT、教师基线，真实导出重载及手工等价流程对照；AC01–07/10 八项逐项实证、科学负结果单列、必要能力与严重错误门槛不降、真实取消/恢复和资源释放 |
| Z01 | 经验继承与0.1.0限定交付收敛 | V01 | CPU | 综合实际结果、版本候选资格与经验账本；0.1.x压缩/量化义务保留；复核8项实际验收和适用发布门槛；缺证 HOLD；不宣称未证实质量提升 |

```mermaid
flowchart TD
  C01["C01 共同合同与可复用工具适配边界"]
  M01["M01 模型注册与候选发现"]
  M02["M02 模型兼容性及角色筛选"]
  D01["D01 领域数据资产复用与角色盘点"]
  E01["E01 领域评价协议与评价器"]
  D02["D02 领域场景与独立参考缺口补充"]
  G01["G01 数据生成工具适配"]
  M03["M03 候选模型比较及配对选择"]
  T01["T01 原生训练与断点导出适配"]
  D03["D03 实际教师生成、清洗及训练集封存"]
  W01["W01 统一引导式工作流与运行日志"]
  V01["V01 实际产品闭环与易用性验证"]
  Z01["Z01 经验继承与0.1.0限定交付收敛"]
  C01 --> M01
  M01 --> M02
  C01 --> D01
  C01 --> E01
  D01 --> D02
  E01 --> D02
  C01 --> G01
  M02 --> M03
  E01 --> M03
  D02 --> M03
  C01 --> T01
  D02 --> D03
  G01 --> D03
  M03 --> D03
  M03 --> W01
  G01 --> W01
  T01 --> W01
  E01 --> W01
  D02 --> W01
  W01 --> V01
  D03 --> V01
  V01 --> Z01
```

Topological layers (not scheduler/resource slots): 1: C01 → 2: M01/D01/E01/G01/T01 → 3: M02/D02 → 4: M03 → 5: D03/W01 → 6: V01 → 7: Z01.

Compare rejected serial alternative: choose model → generate all data → implement train → evaluate. It creates circular selection if reference quality depends on the not-yet-selected teacher, and wastes available CPU. Chosen graph has shared contracts first, parallel M01/D01/E01/G01/T01; D02 only needs inventory and evaluation protocol; M03 waits on real references and compatible candidates; G01 does not require selected model to implement thin interface; D03 consumes confirmed pair and role-bound data, W01 wiring need not wait for actual large generation batch, V01 joins both. Actual shared GPU availability is a dispatch constraint, not a fake dependency edge. No native execution claims.

## 3. Planning authority and materialization
Before L2 Freeze, existing #3 E3 research may consume already eligible model/DEV evidence under exact current L2 research scope; old pair canceled, no automatic download. Model discovery/eligibility and data-role inventory/evaluation protocol design can proceed as bounded read-only/pre-freeze preparation; not production Task dispatch. Once selected model actual E3 is qualified, L2 freeze and Task Pack freeze required, then native issues and blocked-by write+readback; no live edges currently. This avoids circular dependency requiring the production M03 task to finish before L2: pre-freeze research is bounded technical evidence, production M03 delivers reusable product selection and qualified actual comparison, consumes matching prior evidence rather than rerunning it. D03 generation product capability and actual dataset output remain required under product scope. No release or model quality claim.
Proposed write sets in JSON are **not granted**; resolve actual package paths, source/scaffold if needed, task ownership, accepted Claims, exact baseline, validation, risk-based independent Review, merge target version/v0.1.0 during Task Pack freeze. Shared wiring W01 only; no concurrent shared writers. All nodes retain all attempt experience under exact task evidence; failed/blocked attempts preserved, do not promote partials. Formal AC=0/8 at design time. No model/data generation or downloads executed this round. Physical pruning and quantization later 0.1.x, outside this first-version denominator.
