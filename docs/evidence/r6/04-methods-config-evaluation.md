# R6 04A–04C · 方法、后端配置与评测协议证据

## 04A MethodRevision + Preset

- Core `42398eb79072277410133555c0aa198db5a425af`; integration `d4b6c3ba8ea9b70dd1725a4b2bd84208a0157c21`.
- 24 method tests and 131 contract tests pass. Eight dimensions are rendered by the real templates page with sourced drafts, presets, conflicts, support levels and adaptation requirements.
- Cross-project use needs an explicit import: full project-bound draft records are required. Chat confirmation is never execution.
- Independent review: PASS with integration notes, now wired.

## 04B EffectiveConfig

- Core `2b60db2bec5811a82bcb467407d1f5cfe9f68b53`; integration `ba5058bacffe0be6a01a73b6488459eaa9b6d45a`.
- 36/36 compiler/consumption tests and 3/3 method API tests pass. Independent review: PASS, no new failures.
- HF/TRL projections differ by actual backend. SM70 BF16 is rejected with HTTP 400; unknown compute capability is not silently downgraded. `seed=0` survives parameters, trace and identity. Unconsumed/unknown parameters and forged receipts are rejected.
- The UI compiles against CPU by default. Real Trainer/kernel construction, GPU measurement and native consumption receipts are NOT_RUN and belong to 05C/06C/06F.

## 04C EvaluationProtocol

- Core `ac07aece08096d17625ee50d6350d646c53048ed`; integration `ecf6f2d35420308df97d1fd832ffd23bb040edf3`.
- 26 protocol tests and related evaluation regressions pass. Evaluation drafts, protocol digest and independent version persistence are connected to the templates page and survive reopen.
- Missing directions, same-name/different-content protocols, denominator changes and unreviewed semantics are not zero-filled and cannot auto-promote. Metrics, human adoption and deployment are separate decisions.
- `ApplicationService.close()` closes protocol SQLite connections; a Windows reopen/cleanup test confirms no file lock remains.
- Real COMET/GPU execution, mobile quality and adoption are NOT_RUN.
