# Project Overrides — xModel-Ext
Status: A1 manual initial adoption; effective only on exact validated merge of PR #2.
Based on pinned ADS templates/project/.dev-standard/PROJECT_OVERRIDES.md and PROJECT_ADOPTION.md.
Repository: kaicreator-mm/xModel-Ext. Product: 大模型辅助的小模型特化平台. Current line: 0.1.x only.
Standard revision: .dev-standard/VERSION; update preference PINNED/MANUAL.
Qualified ADS source: https://github.com/kaicreator-mm/ai-development-standard/issues/1378#issuecomment-7048354001.

## Structure and integration
Repository profile: monorepo (proposed; docs only currently); actual module boundaries pending L2.
Integration mode: version-branch for substantial 0.1.0 implementation; version/vX.Y.Z; trunk-fast-path only eligible maintenance per standard.
Issue-based execution DAG: enabled for future frozen implementation DAG; none currently. Canonical Task Issue profile; stacked PR only real code-baseline dependency. JIT branches. GitHub is canonical durable evidence, not GPU runtime scheduler.

## Execution and adoption
execution_foundation.profile: materiality-driven
execution_foundation.dependency_toolchain: applicable
execution_foundation.git_execution: applicable
execution_foundation.configuration_secrets: applicable
execution_foundation.workspace_artifact: applicable
execution_foundation.external_systems: applicable when connecting worker/model sources
execution_foundation.execution_context: when-material
- `v4.adoption_level`: `A1_MANUAL_PROTOCOL`
- `v4.compatibility_mode`: `native-v4`
v4.assurance.default: manual-minimum
v4.model_diversity.default_basis: none
v4.interchange: disabled
v4.reducer: disabled
v4.controllers: disabled
v4.fast_path: canonical
No automation is claimed. Manual truthful exact-subject validation/required review remain binding. No extra workflow or machine gates.
evolution.compatibility: materiality-driven
evolution.compatibility_window: determined per material change
evolution.migration: materiality-driven
evolution.runtime_evidence: required when material
v4.delivery.build: CONDITIONAL — actual artifact build when implementation exists, NOT_RUN
v4.delivery.packaging: CONDITIONAL — local installable artifact when defined, NOT_RUN
v4.delivery.distribution: NOT_APPLICABLE — internal validation scope, no public publication committed
v4.delivery.deployment: CONDITIONAL — supported local runtime and GPU validation, NOT_RUN
v4.runtime: APPLICABLE — real training/inference and resource measurements, NOT_RUN
v4.incident: APPLICABLE — failure diagnosis, recovery and experience, NOT_RUN
v4.maintenance: APPLICABLE — 0.1.x only, baseline/support policy pending, NOT_RUN
v4.ai_native.intent_assumption: materiality-driven
v4.ai_native.context_currentness: canonical
v4.ai_native.skill_admission: materiality-driven
v4.ai_native.durable_truth_surface: GitHub/repository refs

## Review and validation
Review profile: risk-based; material new Product scope requires independent Product Review. Required Review on exact subject by independent context, no self-approval. Task policy per frozen scope. All applicable validation mandatory; no release claim on partial evidence.
Validation execution: local CPU and self-owned GPU environments as appropriate, actual capability required; current implementation and runners NOT_RUN. No private test reused as training. Synthetic evidence does not substitute actual model training/inference. Pre-PR lint/test where applicable.
CI profile: disabled for docs-only planning checkpoint; no executable project source or registered runner. Exact clean checkout + pinned verifier + git diff --check and applicable risk-based review are the manual fallback. Planned implementation CI: Woodpecker minimal; resolve actual backend/runner/runtime/workflow before enabling; no GitHub Actions default. Implementation CI and real runtime Validation remain NOT_RUN; this does not remove future obligations.
Required Commands:
- Lint: NOT_RUN — no source/toolchain yet
- Typecheck: NOT_RUN — L2 pending
- Unit tests: NOT_RUN — source/tests not established
- Build: NOT_RUN — no package/source yet
- Integration tests: NOT_RUN — actual backend choice pending
- Validation: NOT_RUN — PRD and L2 pending
- Project adoption verifier: python3 <exact-standard-checkout>/scripts/verify_project_standard.py <project-root> --standard-repo <exact-standard-checkout> --require-resolution; resolve exact pinned revision first. Actual result recorded on PR #2.
Runtime / platform: first candidate V100 16GiB and CPU; exact Python/PyTorch/CUDA versions pending L2 actual compatibility. Windows/local and Linux worker compatibility as actually supported. No claim all <50B models run on V100.

## Hard boundaries
Integration-first, do not duplicate upstream algorithms. 0.1.x validation only. Domain specialization and compression first-class objectives; 0.1.0 exact Owner Product Freeze #1/7728788304: F01–F07/F09–F11, AC01–AC07/AC10; zh-my/my-zh candidate, 1–4B student, V100 16GiB. AC08/09 excluded from 0.1.0, retained for 0.1.x. Data role isolation, native logs, checkpoints and all attempts experienced. No secrets in Git. GitHub stores evidence; actual GPU execution via resource-aware local worker; no GitHub per-step authorization. Do not occupy V100 when unused. aliyun-sg only jump/temporary build, /tmp not durable. Woodpecker CI when established.
Required Release Gates: applicable frozen PRD/L2/Task, real Validation, selected independent Review, Candidate Freeze, Release Qualification, integration exact identity per ADS. No current candidate or release. Owner Product authority remains owner, no implicit Freeze from this proposal.

## Initial repository governance
Private main observed unprotected; branch-rules endpoint returned HTTP 403 (plan restriction). No server-side protection is claimed or bypassed; retain private visibility. A1 controller uses exact expected HEAD, current base, applicable review and validation, normal PR merge and post-merge readback; no direct main pushes. Reassess native protection and CI when implementing. Full product gates are unchanged.
