# ST01.4 — Advanced distillation and ST01 scoped aggregate closeout

ADS 4.19.0; exact base 0282491a7d9d5ce9dec2848e9b09c981c081f959; 2026-12-16. Scoped completion effective on merge.

## Scope

- Existing advisory method pool reused; five ST01.4 methods include explicit extension contracts and backend candidate. GKD uses actual native TRL DistillationTrainer with student on-policy completions, pure divergence only, explicit beta (0 forward KL, 1 reverse KL, intermediate generalized JSD), temperature and bounded completion length. Reuse existing TokenKDSpec, CPU resource checks, local teacher/student identity, FIT prompt-only view, actual tokenizer alignment checks. No custom optimization engine.
- Feature KD requires aligned hidden states/projection; progressive KD requires ordered artifacts; multi-teacher requires distinct identities and aggregation; self KD requires frozen prior snapshot. These four are advisory candidate contracts, not implementations. All remain nonrunnable catalog entries; RecipeDefinition remains sole execution contract. Caller must authenticate loaded assets and data; no new runtime admission or service endpoint.
- Aggregate ST01 closes only the frozen representative capability scope: ST01.1 hosted versus local capability and sealed probe, ST01.2 hard supervision + native SFT, ST01.3 fixed FIT sequence masked CE/KL, ST01.4 native on-policy experiment and extension contracts. Explanation verifier unavailable; no cross-tokenizer mapping, live paid teacher, selected-model quality, GPU, resume or full project regression claim. No broad production capability claim.

## Attempts and evidence

1. Checked exact version branch and all four subnodes. Host job job_01M9ZKZX8200N4KY2143XZVWMA: project Python 3.13.18, GPU idle 0 MiB/0%; CPU one thread sufficient for subsecond tiny-model optimization, no GPU reservation or downloads. aliyun-sg only jump.
2. Reused ST01.3 installed TRL inspection; examined actual DistillationTrainer constructor/generate in job_01M9ZM08J4000HJ7H61D9XZTQR. Native on-policy route is distinct from fixed sequence, no hard CE; do not force the existing fixed sequence trainer to implement it.
3. Staged 14 inherited source/test files via exact GitHub connector, verified every Git blob on target in jobs job_01M9ZM10A400E81H7638SRR58X and job_01M9ZM1HPH00Q24818P1SYWM2Q (7 each); previous Git clone issue avoided.
4. Actual job_01M9ZM2QR400PPN1E6C88VVP9Z exit 0: compileall staged subset, 2/2 new advanced tests + 2/2 inherited fixed sequence tests. Actual native TRL on-policy CPU FP32: 2 updates, loss 0.001038 and 0.0007707 (mean 0.0009042), teacher unchanged/no gradients, student changed, finite saved GPT2 reload. Both completions hit four-token bound (clipped_ratio=1, zero terminated length); Transformers attention-mask warning observed. Record these as limitations, not successful generation quality. No production correctness claim; native backend owns generated sequence masking. Existing fixed-sequence loss/gradient and native training regressions passed. No full project suite.
5. Exact tested blobs advanced.py c281d1582f4579549f0449e69e7a37cfc12531b1; test_advanced.py f975bf9e100ec6938b36d0bf9d49e3a32199aa09.

KEEP native upstream trainer, explicit objective and teacher freeze, one shared method catalog. ADAPT on-policy evidence is a training-path witness; retain clipped completions and warning as negative/limited evidence, defer completion-quality validation and remaining method implementations. DROP equating a candidate catalog with runnable support, duplicating upstream optimizer, or implying domain quality from synthetic losses. ST01 aggregate completion does not qualify all algorithms or real deployment.
