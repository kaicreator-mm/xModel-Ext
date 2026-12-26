# R6 03C · 多语视图与准入证据

## Exact subjects

- Core and 03A selection fix: `dc63e35c4a4b2b459e5988a041e50c52a1efaacd`
- API/FIT admission integration: `3c9fd246acb5a03e2fa9b4f70bb77cdaf77fb13c`
- Independent review: PASS with minor follow-ups.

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
