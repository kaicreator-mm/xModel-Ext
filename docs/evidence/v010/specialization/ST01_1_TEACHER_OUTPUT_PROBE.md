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
