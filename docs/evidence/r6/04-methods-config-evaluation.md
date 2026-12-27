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

## 最终独立复审（候选 `28eba54`）

独立复审（只读、独立执行；覆盖 04A/04B/04C）：**PASS（P0=0 / P1=0）**。复审方独立运行 13 个 focused 测试文件共 326 项全部 OK，并执行 53 个负例探针（超预算步数、未知参数、别名冲突、未消费参数、伪造 cuda/CC 声明、`runnable/training_authorized=True` 构造、无达标候选采纳、非人工采纳、`auto_promote`、并发 compare、跨项目、模板图悬空/环/类型/重复 id/表达式/无限重试/提前选优、R41 改写、CAS 冲突），51 项按预期拒绝、2 项为探针自身断言字符串不匹配（实际均正确拒绝）。

| 节点 | 结论 | 发现 |
|---|---|---|
| 04A | PASS，无发现 | 八维 schema、范围 ∩ 原生边界、来源「未联网核验」标注、`runnable=False` + support_level、20 条冲突规则实测全部触发 |
| 04B | PASS，P2=1（纵深防御）、P3=1 | 见下 |
| 04C | PASS，P3=2 | 见下 |

处置：

- **04B P2（纵深防御，记录不改）**：`compile_effective_config({"max_steps": 999999}, "cpu")` 可编译且无步数类 blocker。复审方亦判定「非合同违反」。工程小步硬闸位于全部**执行边界**而非参数编译层：`native_hf.train` 处理器对预编译或节点参数编译出的配置一律按服务端 `max_engineering_steps`（默认 `R41_ENGINEERING_MAX_STEPS=4`，上限 64）拒绝 `LONG_TRAINING_BUDGET_REFUSED`（`workflow/service.py` `_make_native_hf_train_handler`）；R41 D1/D2 另有 4 / 64 步 / 512 draws 上限（含 `_compile_d2_pair_specs` 下沉层）；05C 预检需显式准入、06A 仅执行白名单 CPU 处理器；`EffectiveConfig` 数据类级恒 `runnable=False`、`training_authorized=False`。编译层保持宽松是有意保留 R4.5/R5 行为：方法池默认 `max_steps=100`、参数建议与研究方向预览使用 80–300 步并被冻结固定样本绑定。若未来新增直接消费 `EffectiveConfig` 的执行路径，必须像 06C 一样在处理器内施加步数上限。
- **04B P3（记录）**：设备 CC 可由调用方自报；声明/实测分离本身诚实（`observation_never_authorizes_execution=True`、`requires_fresh_preflight=True`，真实授权在 07A 注册 + 05C 绑定），可在 device 段增加 `capability_basis: caller_claimed|snapshot_observed` 便于审计，列为后续改进。
- **04C P3（记录）**：MISSING_REFERENCE 分支的审计归因键取自 `on_missing_metric`（行为正确，默认 RETAIN_BASELINE）；`lab.py` 的 `fallback_applied` 语义略宽。均为审计可读性，列为后续改进。
