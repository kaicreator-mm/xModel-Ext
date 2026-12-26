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

## 最终独立复审（候选 `28eba54`）

独立复审（只读、独立执行）：**PASS（P0=0 / P1=0 / P2=0 / P3=0）**。复审方独立运行 `tests/contracts/test_r6_template_graph.py` 42 项与 `test_r6_revision_store.py` 2 项全部 OK，负例探针覆盖：重复 id、悬空依赖/引用、环、端口类型/role/view 不匹配、任意表达式（expr/eval/exec/script/sql）、无限重试（`MAX_RETRY_ATTEMPTS=16`）、提前选优（无父/无协议/绕过 human 门/条件分支未 barrier join）、human/external 任务语义、join 模式不匹配、R41 冻结拓扑（删除 C50 → 编译拒绝；合法 12 节点编译 authority 全 False）、CAS（`expected_revision` 严格相等、revision 必须 +1、SQLite 不可变触发器在触发器层直接阻断篡改 UPDATE）。无发现。
