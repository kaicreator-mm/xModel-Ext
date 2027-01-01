# R47.15–20 local runner (A77 offline implementation)

Offline, CPU-only, no network, no credentials, no model load. Implements the
entry task A77 of `../hy-mt3-r47-dag.json` plus the authorised parallel work
(local constructor, scoring tests, deterministic scheduler) required by
`../hy-mt3-r47-agent.md` §2 when no remote host is reachable.

**Status: A77 BLOCKED on private inputs.** The real recompute (read-only unzip
of `R47-HyMT3-A73-A76.zip`, v3 re-score, 31 pending-review audit) did **not**
run: the package, the `a61_64` training cache, the R47.10 action sources, the
real dev pool and verified natural template families are all absent from this
isolated checkout. Nothing here claims a PASS for that work.

## Files

| file | role |
|---|---|
| `PROGRESS.md` | round progress log (first artefact of this round) |
| `state.json` | 24-node DAG status; A77 `BLOCKED`, A78–A100 `LOCKED`, `parallel_work` list |
| `progress.jsonl` | private atomic receipts (git-ignored, single writer) |
| `scorer.py` | frozen offline scorer: strict tier + v3 tier (Chinese numerals), pending rule `reimpl_v1`. Package scorer stays authoritative for the A73–76 recompute. |
| `audit.py` | A77 audit: ledger SHA check, read-only zip extract, `SHA256SUMS`/`manifest.json` verification, offline recompute, leakage check, `audit.json` + `lock.json` |
| `d15.py` | D15 constructor: 144-item structure, isolation/leakage checks, honest `PARTIAL` on shortfalls |
| `scheduler.py` | deterministic queue: DONE/SKIPPED unlock only, est-desc then id-asc, 2-worker cap, mutex + stale reclaim, gate `skip_on_negative`, atomic receipts |
| `fixtures/` | synthetic package builder, synthetic training reference, synthetic D15 config — all labelled SYNTHETIC, never evidence |
| `tests/` | 67 pytest cases (positive/negative/Chinese-numeral, tamper, leakage, counts, ordering, mutex, gates) |
| `test_report.txt` | captured pytest output recorded into `audit.json` |

## Run

```bat
python -m pytest docs\research\hy-mt3-r47-15\tests -q
python docs\research\hy-mt3-r47-15\d15.py --config docs\research\hy-mt3-r47-15\fixtures\d15_config_synthetic.json --out d15_offline.json --train-ref docs\research\hy-mt3-r47-15\fixtures\train_ref_synthetic.json --allow-synthetic
python docs\research\hy-mt3-r47-15\audit.py --d15 d15_offline.json --test-log test_report.txt --base-sha b6899a75c5e09e018a637cdda03f8992cfb1303c
python docs\research\hy-mt3-r47-15\scheduler.py plan
```

`audit.py` exits non-zero while anything required is missing — that is the
expected offline result (`audit_status=BLOCKED`, `lock_status=PARTIAL`,
`a77_verdict=NOT_PASS`).

## When the private package arrives

```bat
python audit.py --package <path>\R47-HyMT3-A73-A76.zip ^
  --train-ref <a61_64 training-source export.json> ^
  --d15 d15.json --test-log test_report.txt
```

`audit.py` compares the zip SHA-256 with the R47.14 entry of
`../hy-mt3-r47.jsonl`, verifies every file against `SHA256SUMS`, recomputes the
counts with `scorer.py`, reports any divergence from the package-reported
scores instead of silently picking a side, and only then can the A77
acceptance (`lock.json` + `audit.json` + leakage 0 + tests green) be evaluated.

## Honesty boundaries

* Offline `v3` / pending numbers are labelled `reimplementation` /
  `reimpl_v1`; the authoritative rules live in the private package scorer.
* `d15_offline.json` is `PARTIAL` (SYNTHETIC templates, naturalness
  NOT_VERIFIED, synthetic action/dev fill under `--allow-synthetic`). It can
  never be mistaken for the real D15 lock: `evaluate_status` refuses `LOCKED`
  for fixture configs.
* No GPU, no paid API, no MiniCPM scheduling, no independent Test, no remote
  operations were performed.
