# R6 03C · 多语视图与准入证据

## Exact subjects

- Core and 03A selection fix: `dc63e35c4a4b2b459e5988a041e50c52a1efaacd`
- API/FIT admission integration: `3c9fd246acb5a03e2fa9b4f70bb77cdaf77fb13c`
- Independent review: PASS with minor follow-ups.
- Final independent review (round 2) on candidate `28eba54`: PASS on substance (P0=0 / P1=0 / P2=0), P3=2 hygiene items closed in `f0d5d0b`; see the last section.

## Contract and API evidence

- 21 multilingual tests, 17 dataset tests, 31 six-direction tests and 29 adjacent tests pass. Broader related suite: 207/207.
- Real FastAPI journey: import a three-record multilingual master, project zh-my and my-zh, issue an external FIT credential, then receive `admitted=true` with `training_authorized=false`. Replaying the same credential is accepted without changing the version.
- DatasetRegistry is cached per project in ApplicationService so verifier configuration is not lost between projection and admission. Empty optional credential fields are filtered rather than passed as unsupported arguments.

## Engineering regression corpus

`resources/translation-corpus/references/regression_cases.jsonl` was evaluated with the deterministic quality rules:

| Case | Expected | Observed |
|---|---|---|
| time-001 (calendar vs workday) | disputed | rejected |
| currency-001 (currency changed) | disputed | rejected |
| percent-001 (percentage points vs percent) | disputed | rejected |
| addition-001 (added fabrication meaning) | disputed | **not rejected — coverage gap** |
| negation-001 (negation deleted) | disputed | rejected |

The addition case is retained as a negative/coverage result. The heuristic checks are not a semantic proof and cannot catch every fabrication or unsupported addition. Semantic review remains a separate 04C/08A concern and is never inferred from these rules alone.

## Not established

No real protected body was read. Protected isolation uses metadata-only commitments. Real large-corpus behavior, semantic review completeness, production training-path enforcement and model quality are NOT_RUN. 05C/06A/06C must call the same FIT admission path before training; no protected holdout/Test content was accessed.

## 最终独立复审（候选 `28eba54`，第 2 轮）

独立复审（只读；独立探针 21 个，全部 PASS）：**无 P0 / P1 / P2，P3=2（卫生类）**，两项均已在 `f0d5d0b` 关闭。

- **03C-F1（已修复）**：`typed_registry.py::_ml_pick_dir_cred` 尾部 `return None` 之后有一行永不可达的 `return single.get(direction)`，已删除。行为不变（错向隔离凭据仍被拒绝充当 FIT 凭据）。
- **03C-F2（已修复）**：`register_multilingual_master` 的 bytes / 文件来源直接 `read_snapshot`，畸形输入以裸 `json.JSONDecodeError` / `UnicodeDecodeError` 逃出合同面。现包成 `ContractError("malformed master snapshot: …")`。回归：`tests/data/test_r6_multilingual_admission.py::test_malformed_master_snapshot_is_a_contract_error_not_a_decoder_crash`（json / utf8 / 结构 / 空行四种坏输入 × bytes / 文件两种来源，均 fail-closed 且不落库）。
- 复审确认无需修改：准入密钥仅来自启动 env / key 文件；HTTP 只接受已签名凭据（伪造签名、多余字段、未配置 verifier、自签 authority 全部 fail-closed）；保护集只验 HMAC 与 commitment ledger、不读母记录体；反向重叠、金额不一致、缺方向均拒绝；`training_authorized` 在交接、投影、准入、训练加载各处恒 False。
