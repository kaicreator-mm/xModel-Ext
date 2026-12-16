# ST01.1 — Teacher output discovery, first native tensor witness

Date: 2026-12-16. ADS 4.19.0. Base: bfab4fd9857503dfa63b43e18b5b518d11e71b7f. Scope: PARTIAL, not native Transformers or execution qualification.

## Implementation and actual witness

- Reuse existing DeepSeek chat response-only adapter boundary, distinguish hosted output declarations from measured local outputs. Other hosted providers UNKNOWN rather than blanket claims.
- New bounded CPU FP32 causal teacher tensor probe on already-loaded caller-owned model. Finite logits/last-layer hidden-state shape witness, identity-bound synthetic token fixture digest; no returned tensors or IDs, no network calls, no weight acquisition. Restore original module modes.
- Exact declared tokenizer digest equality is a conservative candidate criterion only: service-authenticated tokenizer and student output compatibility, FIT view lineage, explanation verification, actual Transformers route and Recipe integration remain open. No training authorization, FIT admission or GPU route claimed.

## Attempts and experience

1. Read exact PR58 merge and R4.3 DAG. Confirmed the active version branch is version/v0.1.0, not main (main lacks version DAG). No source on main modified. Reuse existing G01/T01 and ST00 boundaries.
2. Gateway job job_01M9ZE7DMA00Q1HXGYETN31X9D: V100 host system Python 3.14.4, torch/transformers/trl/peft/tokenizers not discoverable; no python3.12/3.13 found on PATH. nvidia-smi observed 4675 MiB, 10% utilization. No GPU task dispatched; no global installation. This is a system-interpreter observation, not a claim that all existing project environments are unavailable.
3. Current isolated execution environment Python 3.13.5 / torch 2.10.0+cpu, Transformers/TRL/PEFT not installed. Chose native PyTorch tensor fixture (not an LLM), embedding + linear, no downloads. PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests/adapters -v: five tests passed (hosted contract, actual forward and mode restore, tokenizer mismatch/nonfinite, inventory not qualification, FP16 rejected). python -m compileall -q src tests: exit 0. Isolated two-file fixture; no full-repo suite claim.
4. Tested file Git blob IDs: teacher_probe.py a087f16bc3162751f53d41573ac09a3240069d07; test_teacher_probe.py 9d459b0db9d43b7a6bf0625b8808bd959b547acd.

KEEP: separate transport declaration, actual tensor observation, tokenizer alignment and executable qualification. ADAPT: inspect pre-existing project environment before installing; use supported local CPU for generic tests. DROP: interpreting package presence, synthetic output or equal vocabulary sizes as qualified teacher. Next: service-bound local Transformers teacher probe and actual FIT manifest binding using existing typed contracts, then ST01.2 and ST01.3. No paid calls or GPU work.

## Native continuation — 2026-12-16

Actual supported project environment rediscovered, no installation: `~/venvs/xmodel-ext-v010-volta/bin/python` Python 3.13.18, torch 2.10.0+cu126, transformers 5.24.1, trl 1.18.0, peft 0.21.2, tokenizers 0.23.3, safetensors 0.8.0. GPU was in use 13477 MiB / 57% (job_01M9ZEEFF700M9DJE01JDSRME4), CUDA_VISIBLE_DEVICES empty and one CPU thread throughout. Native GPT2 forward succeeded job_01M9ZEEXNY00PVJYJN9F6D435N (initial fixture default BOS/EOS warning; final fixture explicit valid ids).

Implementation reuses existing model registry, seal verification, native local loading and typed FIT_PROMPTS_ONLY DataView. Sequential teacher/student loading, actual prompt tokenization and finite logits shape agreement, same-size altered tokenizer rejection; model, routes, FIT manifest/source, row and evidence digests bound. No raw text/tensors emitted; candidate only, no admitted data, training or actual provider quality claim.

Attempts:
- Branch lookup successful job_01M9ZEFKNH0060ZTCGQ9754TT4; normal and sparse clone failed due to connection reset (job_01M9ZEHCV700TZB3BNKKMEVHB5 and job_01M9ZEJT3V00MN3RTBJ3XPGWN7). No retry of model workload occurred.
- Switched to exact GitHub connector snapshot of relevant Python files; 27 unchanged files individually git-hash verified, batches job_01M9ZEM9GS007YEG4FF2FKYFTT, job_01M9ZEMJM90042B6KVPPJNM9TA, job_01M9ZEP4BS00QNQHG9EYJEE00R, job_01M9ZEPJFA00ZCT29QTTA87RFZ. First staging orchestration hit tool-call cap after batches 0/1; resumed only missing batches.
- Final native job_01M9ZEQ1GS007MZSBAEKS90EQD exit 0: compileall on staged subset, 8/8 teacher probe (3 new native saved-and-reloaded model tests), 4/4 existing local runtime incl actual generation, 8/8 controlled DeepSeek transport and FIT binding. Total 20/20, no full-repo suite or live paid provider calls. Tested changed source blob e8369380a39ab0d4fc2d0f5f5e9cf64ea3adb7a7; native test blob 1b7770742a88f80100a3bf23f7db9a81e506c3aa. Actual logits [1,2,5], final hidden state [1,2,16], same-vocab tokenizer drift blocked.
- KEEP: reuse project-specific supported interpreter and sealed native local route. ADAPT: use exact blob-verified staging when Git transfer fails; do not install duplicate native environments. DROP: treating system Python as all host environments; treating same vocabulary size as tokenizer alignment.

ST01.1 scoped acceptance: actual hosted response-only adapter contract (controlled transport) vs native local teacher logits/hidden states, explicit incompatibility, FIT prompt lineage and sealed models. No service-facing execution endpoint, real selected-model qualification or KD training is implied. Trusted registry/view identities remain the caller/service responsibility; synthetic test cannot authenticate production data. ST01.2/1.3 own actual KD execution and ST06/UX01 own UI integration. Completion is effective after PR merge, not before.
