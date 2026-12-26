# R6 05A · 模板 DAG 编译与 R41 回放证据

## Exact subjects

- Compiler: `827df0d978e444d277bae2508da551974ee9a273`
- Validation/R41 API: `ab04d5317677999e2f9762623a025bfb60e01d94`
- Adoption guard: `06de8003d3c6c8d06112b836dda980a944391e53`
- Independent review: PASS with follow-up notes.

## Verified

- 42/42 compiler tests and 426 related checks have no source failures (archive-only git-context failures were separately reproduced as environment-only).
- Covers cycles, typed port mismatches, cross-version references, premature selection, arbitrary expressions, unbounded retries and dangling dependencies.
- Finite matrices, human/external tasks, topological joins and `success_or_explicit_policy_skip` are implemented. D1/D2 policy-skip receipts are preserved when D is not triggered; failures/cancellation cannot masquerade as skips.
- R41 799/800/1599/1600 boundaries, delayed C50, D2 failure, E1 join and legal roundtrip are covered.
- Real API preview returns all 12 nodes with `autostart=false` and `training_admitted=false`; removing C50 is rejected. `execution.adoption_policy=AUTO_REPLACE` is also rejected.
- Template validation never executes a graph. Candidate completeness and condition facts must still be bound and verified in 05C/08A.
