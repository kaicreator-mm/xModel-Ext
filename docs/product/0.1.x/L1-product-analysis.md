# xModel-Ext — ADS L1 Product Evidence / 0.1.x research validation

Status: DRAFT / PRODUCT_RESEARCH_INITIAL / NOT_FROZEN
Scope: 0.1.x only. No implementation, model training, release qualification, or Product Freeze is asserted.
Source intent: Owner specifies existing repository xModel-Ext; use larger open models to improve smaller open models below 50B; validate with models of a few billion parameters; remain in 0.1.x validation; analyze literature and practice before L2.

## 1. Problem and user
The intended user is a local open-model researcher/engineer who wants to transfer capabilities from larger teacher models to deployable small students, with measurable gains rather than a generic fine-tuning UI. Current alternatives can perform SFT/LoRA/KD; the product question is whether evidence-driven selection of teacher, examples, supervision, and retention produces more useful students under constrained compute, with reusable experiment knowledge. Avoid a second generic trainer or a large management platform.
Long-term student target: fewer than 50B total parameters, including Dense/MoE eventually. This is a target range, not a compatibility or V100 capacity claim. Teacher size is not limited by student cap; teachers must be suitable and their model/data/output permissions must allow the intended use. Distinguish fully open-source from open-weight licensing.
Initial proposed validation: one 1–4B text causal-LM student, one stronger 7–15B teacher (or already available compatible larger teacher), actual local capability measured before selection, a second student family only after first closure. No paid API dependency. No simultaneous teacher/student residency required.

## 2. Literature and implementation evidence (initial desk research, checked 2026-12-15)
- [QLoRA, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html): frozen 4-bit model with trainable low-rank adapters; demonstrated large memory savings. Not evidence that arbitrary GGUF, architecture, or 50B can be trained on V100. Adopt existing PEFT backend as a candidate.
- [Distilling Step-by-Step, ACL Findings 2023](https://aclanthology.org/2023.findings-acl.507/): teacher rationales as additional multi-task supervision can improve data efficiency on specific tasks. Test answer-only vs concise verifiable explanations; do not equate long reasoning traces with quality.
- [MiniLLM, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8ac015d409635f196f9e3e9dcfb9a94e-Abstract-Conference.html): white-box generative distillation motivates reverse KL; loss choice depends on student capacity. Defer loss sweep until sequence baseline established.
- [GKD, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/5be69a584901a26c521c2b51e40a4c20-Paper-Conference.pdf): student-generated prefixes address train/inference distribution shift; teacher next-token feedback. Distinguish frozen cached student rollouts (off-policy after updates) from fresh on-policy. Product hypothesis for error correction.
- [DistiLLM, ICML 2024](https://proceedings.mlr.press/v235/ko24c.html): skew KL and adaptive off-policy reuse reduce distillation expense in reported settings. Research cached trajectories before expensive online generation; do not promise reported speedup.
- [OpenMathInstruct-2, ICLR 2025](https://arxiv.org/abs/2410.01560) and [reproducible implementation](https://github.com/NVIDIA-NeMo/Skills/blob/main/docs/releases/openmathinstruct2/index.md): question diversity, stronger teacher and response format matter; overlong answers can harm SFT. Do not reproduce 14M-example scale.
- [DeepSeek-R1 official repository, 2025](https://github.com/deepseek-ai/DeepSeek-R1): sequence distillation into Qwen/Llama students including 1.5B, 7B and 32B, with curated generated data. Useful practice evidence, not a claim of our student performance.
- [Cross-tokenizer likelihood scoring, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html): cross-tokenizer KD is a researchable approach, not interchangeable raw token IDs.
- [Byte-prefix marginalization, July 2026 preprint](https://arxiv.org/abs/2607.22334): emerging mass-preserving cross-tokenizer OPD; exploratory only, no validation here.
- [OPD data efficiency/data selection, September 2026 preprint](https://arxiv.org/abs/2609.05198): reported selected difficult examples can be efficient on evaluated models. Motivates budget-matched difficult-example selection; does not justify universal tiny datasets.
- [Sparse-to-dense reward principle, EMNLP Findings 2026](https://aclanthology.org/2026.findings-emnlp.639/): teacher capability exploration vs dense teacher supervision; prioritize transferring verified capability over RL infrastructure in 0.1.x.

Practice alternatives: [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory), [TRL distillation](https://huggingface.co/docs/trl/en/distillation_trainer), [NeMo RL](https://github.com/NVIDIA-NeMo/RL), [bitsandbytes compatibility](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes). Existing tools already cover much of the trainer/OPD functionality. NeMo RL includes same-tokenizer multi-teacher OPD and cross-tokenizer off-policy examples; GPU/platform requirements differ. Reuse rather than reimplement; actual versions/kernel compatibility remain UNKNOWN. Volta supports NF4/FP4 in documented compatible bnb builds, but not all LLM.int8 or newer fused kernels. Pin and validate FP16 path on V100.

Evidence limits: initial abstracts/official implementation documentation, not exhaustive systematic review or reproduced paper results. 2026 preprints lower evidence maturity. No claimed benchmark superiority. Additional literature review is driven by unresolved product decisions, not indefinite collection.

## 3. Inherited internal evidence
MT-Pruning Issue #30 and R38-R4 exact DAG blob 4969bce697b60dc0fb1b407a45fd600e69bd12c9 in research/r38-r4-design.
- [W1 terminal](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7670344677): 84 updates across independent mechanisms; capped generation invalidates apparent gain, error-CE not proven.
- [L02 readiness](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7674608024): synthetic engineering evidence does not establish actual fit or quality. Prior specific fit restriction remains; do not transfer it or attempt to circumvent it in a new project.
- [Matched Loop and retention](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7679122460) and [selective activation](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7679159546): correct-case preservation, matched parameters/compute, separately calibrated decisions.
- [Transfer and hard contrasts](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7702753140): directional memory benefit inconsistent, teacher-forced gains insufficient, actual generation essential.
- [Robust synthetic state comparison](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7703460032): direct nonloop control matches robust state; no incremental Loop claim.
- [Routing and original traceback](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7703578852): routing association not causal, exact identities and logs matter.
- Domain-Harness: candidate applicability boundaries, simulated scenarios with family-based split, abstention/calibration and role-specific evaluation. Exact code and data portability not audited. Reuse knowledge/metadata only initially; import data/weights only after source identity, rights and role compatibility. Do not use held-out or protected data for training.
Product consequence: identity/provenance, matched controls, outcome/retention evaluation, bounded experiments, resource-aware serialized queue, and structured negative experience are P0. Loop/Engram/MoE structural research is not a prerequisite to knowledge transfer.

## 4. Product options and decision
A generic fine-tuning UI: REJECT for initial scope (existing ecosystem; low differentiation).
B teacher-response SFT + evaluation and evidence: ADOPT as proposed validation baseline, not a claim of benefit.
C student-error-directed teacher correction and retained capability: CONTINUE research after B; this is main differentiating hypothesis.
D token/feature distillation and cross-tokenizer alignment: CONTINUE conditional research; start same-tokenizer when possible, distinguish offline and live teacher.
E architecture modification/quantized custom GGUF backprop/structural compression: DEFER until a capability gap cannot be resolved economically by B–D.
F multi-teacher selection/automated strategy recommendation: DEFER until measured teacher specialization and repeatable single-teacher benefits.
No new control plane or general agent scheduler.

## 5. 0.1.x scope and user journeys
P0: register exact teacher/student model and license, detect capability/fit; import existing labeled datasets with train/dev/cal/test/retention family isolation; evaluate frozen teacher/student on same task; generate/cache verified teacher responses (record token and wall cost); actual SFT LoRA/QLoRA; matched controls and independent evaluation; save/reload checkpoint; retain raw outcomes and lessons; simple local CPU/GPU queue; CLI/SDK sufficient.
P1: error-driven teaching, answer vs explanation, retention mix, same-tokenizer token KD, offline student-rollout cache, repeated seed evaluation.
Conditional P1: cross-family student, cross-tokenizer likelihood method, multi-teacher quality-aware selection only when evidence supports.
Out of initial scope: full automated evolution agent, web UI, distributed service/multi-GPU product, generalized RL, full-parameter 50B training, arbitrary GGUF training, mandatory Loop/Engram/MoE changes. No new 0.2/1.0 roadmap until validation evidence.

Core journeys: (1) existing data -> teacher responses -> baseline and matched actual fine-tunes -> independently scored student -> load/export; (2) diagnose student errors -> teacher correction on training-only families -> retrain -> evaluate fresh and retention -> retain positive/negative evidence; (3) interrupted job -> resume exact optimizer/RNG checkpoint -> reconcile completed steps and results.

## 6. Product research questions and falsifiable evidence plan (NOT_RUN)
R1 teacher capability: teacher must outperform frozen student on selected target by a meaningful predeclared margin, with independently scored outputs. If not, change teacher/task or reject teaching hypothesis.
R2 teacher-value: BASE, equal-budget reference-label SFT, verified teacher-answer SFT; same training prompt families, effective updates/token budget and PEFT settings, compare paired fresh results. Teacher SFT must beat BASE and meaningful matched SFT control before claiming teacher-specific gain.
R3 targeted teaching: random or stratified equal-budget teacher data vs student-error-targeted teacher data; fixed teacher-call and student-training budget (report unavoidable mismatches). Compare correction rate and damage-to-correct cases. Wrong model output not a positive target.
R4 reasoning supervision: answer-only vs concise checkable explanation on same questions, control response token budget and length. Optional only if R2/R3 evidence supports.
R5 retention: with/without training-role retention mix; evaluate separate held-out retention set; do not tune on it.
R6 token KD: same tokenizer/vocabulary/special-token contract, same causal prefix, CE vs CE+KD and cached vs fresh student rollouts; preserve top-k/tail mass; no raw token-ID matching across vocabularies. Cross-tokenizer only separate hypothesis.
R7 portability: repeat successful sequence-level recipe on one distinct student architecture or task, not merely new seed. Record failure boundaries.
R8 practical feasibility: load teacher sequentially or remote authorized open-weight inference, cache teacher outputs, release, train student on V100 16GB FP16; actual peak VRAM/time and checkpoint round-trip required. No simultaneous residency assumption.

Suggested primary tasks: structured classification/extraction with exact/schema validator and deterministic math/logic reasoning; choose one for first end-to-end proof, second for portability. Chinese–Burmese translation is optional later/parallel if existing dataset permitted and reference quality established, not universal benchmark.
Suggested initial development set 256–512 training groups, 64–128 development groups; 200–400 independent test groups and 100–200 retention groups for next evidence stage, adapt to asset availability and statistical precision. These are planning assumptions not minimum blockers or guarantees. Group by scenario/problem family and near duplicates, freeze test split before generation. Prefer licensed existing data; reserve at least one fresh independent panel for selected final candidate. No test-derived teaching labels. Use exact-match/validator pass rate, per-family accuracy, schema validity, EOS/completeness and paired family bootstrap intervals. Track teacher tokens, student train tokens, optimizer updates, walltime, peak VRAM, deployed bytes. No universal score claim.
Suggested decision threshold for research candidate: >=3 percentage points target gain over equal-budget matched SFT and frozen BASE, paired CI supports positive difference for stronger claim; retention regression <=2pp and no material new severe errors, report per-task/per-family. Thresholds require owner scope decision and sample-size calibration; an inconclusive interval is not proof of no effect. Negative/inconclusive experiments are valid research deliverables, not proof of capability improvement. Engineering success = actual teacher artifact, actual student parameter update, reproducible inference/checkpoint, exact evaluation; capability success separate.

## 7. Validation line only
0.1.0: smallest actual sequence-distillation loop, one student/teacher/task, matched SFT and actual evaluation; CLI, checkpoint, resource report.
0.1.1: targeted teaching and quality selection, matched random vs error-aware comparison, retention and seed replication IF evidence supports.
0.1.2: token KD/rollout cache or cross-task/family validation (choose by actual gaps, not release obligation).
0.1.x subsequent patches: improve proven methods, portability and failure handling; research iterations r0/r1 are not automatically product versions. No fixed 0.2+ plan, no 50B compatibility claim.
Each stage can end positive, negative or inconclusive; make next decision from evidence. No product version advance for documentation alone.

## 8. Material intent and unknowns
USER_INTENT: project name, larger open teacher to smaller open student, below 50B target, few-B validation, 0.1.x research, ADS L1 first.
ASSUMPTION: 1–4B dense text student, 7–15B teacher, one GPU/CPU staged inference, classification or math primary, CLI/SDK first, suggested thresholds. Owner may revise before scope freeze.
UNKNOWN: exact teacher/student checkpoints/license, actual local compatibility, dataset allowed reuse and teacher advantage, comparable teacher budget, statistical power, cross-task portability, source adoption pin.
DECISION_REQUIRED before Product Freeze: accept or revise primary validation task and product success definition; choose teacher/student based on capability and resource evidence; decide qualified ADS revision.
Product research can continue to refine these without committing to L2 architecture. No claim that this draft is accepted.

## 9. ADS stage disposition
Read ADS Development Workflow Stage 1, Intent & Assumption Governance Standard, repository VERSION 4.19.0 and README. README describes 4.19 source candidate; release task #1378 closed, but exact qualified adoption revision has not been verified for xModel-Ext. Do not equate VERSION with adoption. L1 is semantic product evidence, not L2 architecture; initial desk research complete, research questions NOT_RUN; draft scope requires applicable Product Review and Owner Product Freeze before L2. Do not create implementation Task DAG or launch training on this draft. Use one Product exploration index if further research is needed, not one issue per experiment. GitHub stores durable evidence; no runtime per-step GitHub authorization. Initial document commit only, no code or release.
