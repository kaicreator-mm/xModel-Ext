# ST01.2 — Response and sequence distillation

ADS 4.19.0; version 0.1.0 R4.3; exact base 34f80832956c00cc1089d0b94578b77f05cfafbd; date 2026-12-16. Scoped completion on actual merge.

## Implemented scope

- Reuse G01 teacher_responses, TransformersAdapter and DeepSeek Flash adapter; immutable generation artifact, selected teacher/student, qualification and FIT prompt/source identities bound to DF06 registry source. Service must authenticate caller-issued receipts; these are consistency checks, not runtime admission or semantic qualification.
- Only complete, nonempty, bounded teacher answers become hard supervision; missing/truncated/failed generations exclude entire scenario family. Denominator and reasons retained; original reference targets not passed to teacher or used as generated answers. Response KD and sequence KD use the same hard-supervision objective. Preserve original G01/T01 matched LoRA path; generic candidate builds existing ST02.1 FullSFTSpec.
- Explanation KD explicitly HOLD with INDEPENDENT_EXPLANATION_VERIFIER_NOT_AVAILABLE; no verified-explanation claim or spec emitted. No explanation extraction/verifier implemented. Token/logits KD remains ST01.3. Initial candidate conversion supports existing FIT translation schema; general instruction generation is future extension. UI/service recipe integration follows downstream scope.

## Actual attempts and evidence

1. Previous turn inspected G01/T01/ST02.1 and method catalog; no implementation or testing then. This turn exact version branch verified; reused those contracts instead of creating a second engine.
2. Host job job_01M9ZJGG4J00ZWX0Q6CYE3QF8M: existing project Python 3.13.18, GPU idle 0 MiB / 0%; use one CPU thread/offline native venv because tiny workload does not justify GPU contention or provisioning. No GPU task or paid request. aliyun-sg only jump.
3. Exact GitHub connector staged 18 inherited files, individually git hash verified: jobs job_01M9ZJH4ST001C5GWS02D6F6FC, job_01M9ZJHNA900RF6TD92QNZ8R8E, job_01M9ZJJ4ET00XKJYGJTWHPSZT3 (6 each). Prior git clone failure experience reused, no repeated clone.
4. Native job job_01M9ZJKVY1004MKRJPEVMH06J6 exit 0: compileall staged subset, 3/3 new response tests + 5/5 existing generation tests. Local deterministic tiny GPT2 synthetic oracle: 3/3 completed teacher outputs; exact sequence -> immutable registry -> FullSFTSpec -> 2 actual student updates, loss 1.708, changed weights, actual finite reloaded export. Controlled DeepSeek transport: 3 inputs, 1 truncated, 2 excluded as family, 1 retained; no real network. Negative checks for tampered output, mismatched teacher/student, failed family, unverified explanations. Existing native generation/cache/selection tests pass. Native gradient_checkpointing deprecation warning retained; do not change pinned versions. No full project suite, paid calls, actual translation competence or real-model qualification.
5. Exact tested blobs response.py bfb149dfe6ad5706810287dd0b7ba06827275499; test_response.py 203afb6777144420128f5aacdd2635034afa0503.

KEEP: G01, DF06 and ST02.1 integration; hard supervision from complete teacher answers. ADAPT: preserve family exclusion and exact lineage for nonmatched generic SFT, reject explanation training absent verifier. DROP: treating teacher prose as independently verified reasoning or inventing hosted logits.
