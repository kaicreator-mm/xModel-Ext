# Dataset Factory — lessons from the Hy-MT3 existing-corpus local admission (V1 → V1.1)

Source: `kaicreator-mm/mt-pruning-platform`, deliveries `MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1` and
`MT_CORPUS_LOCAL_ADMISSION_V1_1_FOCUSED_DELTA` (33,416 zh/en/my records; 32,326 admitted). Transferable to the
Dataset Factory intake → quality → registry path for any zh-en-X corpus. All semantic review in that run was
model-assisted, not native-speaker review; the lessons below are about process, not about Burmese quality.

## 1. Existing data first: verify, then admit, then register

- The intake step that matters most is independent re-verification of a producer's claims. Every count the
  producer published (near-duplicates 0, "byte-verified", reviewed n) was re-derived; three of them were wrong
  (in-dataset splice duplicates, an unverified hard_v2 source chain, a reviewed-sample count with no row records).
- Registry entries must carry the *verifiable* source chain (file hashes of real files), not the path a producer
  wrote down. For hard_v2 the registered file did not exist anywhere; the real chain was 12 audit shards plus a
  patch file on the training host.
- `DF06_DATASET_REGISTRY` should store `source_files_sha256` as a list of located files plus a
  `source_verification_status` (BYTE_VERIFIED / TEXT_MATCHED / UNVERIFIED), and admission must depend on it.

## 2. One matrix, every report derived from it

V1 published four reports with four slightly different counts (33,404 vs 33,416; 992 vs 979; 109 vs 97; 4 vs 6
minor findings). The cause was hand-summarised numbers next to derived ones. V1.1 has one rule: the admission
matrix is the only source; manifests, inventories and receipts are computed from it by one function, which also
emits the distinction between *raw hits*, *overlapping hits* and *final mutually exclusive status*.

- Factory reports should be generated, never typed. A reconciliation file (`v1_reported` vs `recomputed`) makes
  the correction auditable.

## 3. The consumer's loader is the admission contract

The pools passed our own checks and were unloadable by the real trainer: the trainer wants a plain `fit.jsonl`
next to `admission.json` (six flags, `sha256`, **`review_sha256`**) and `review.md`, and only accepts two
directions. A missing key was enough to make every pool fail with `KeyError`.

- Validate new datasets with the **actual** consumer code on CPU (tokenizer only), never with a re-implementation.
  The real loader had a row rule our tokeniser pass did not model (response < 512 tokens): 2,338 admitted rows
  would have crashed the first step that read them.
- Negative tests belong in the intake gate: wrong fit hash, wrong review hash, a false flag, a missing key, an
  unadmitted row, an illegal direction, a family present in the dev panel, a source equal to a dev text — each
  must be refused by the real code (8/8 refused here).
- Where the consumer accepts a subset (here zh-my / my-zh), publish a consumer-shaped pool separately and mark the
  wider pool "requires consumer change". Do not silently widen the consumer.

## 4. Model-assisted review needs row-level records

- A review count without per-row verdict files cannot be inherited. When V1.1 started, the "83 reviewed rows"
  had a 130-id list and no verdicts; the only honest option was to re-read the whole planned sample (245) with a
  per-row record. Cost: about ten parallel batch reads; benefit: a real rate (197 OK / 44 minor / 4 severe).
- Strata must be read as planned. V1 read only the clean stratum; every severe finding in V1.1 came from the
  lead stratum or from cluster extension.
- Store for each row: verdict, issue type, language, note, offending quote, proposed fix, reviewer identity,
  whether the fix was applied. Proposed fixes that nobody verified stay proposals.

## 5. Systematic errors live in templates, not in rows

Compositional dialogues are assembled from shared turns, so one bad turn appears in dozens of records. The
three real defects were each one turn: a misspelt verb in 24 records, a negation particle inside a request in 9,
one mistranslated term. Rule: when a sampled row is severe, locate the exact offending span across the corpus and
adjudicate the whole cluster; do not re-review everything and do not fix only the sampled row.

Conversely, a shared turn can be right in one host dialogue and wrong in another ("the 车 finally moved" →
"train", correct in metro contexts). Rate it by the cluster, not by the first row you saw.

## 6. Minimal repair discipline

- Repair only what is objectively determined: a code/number present verbatim in the source and altered elsewhere,
  a canonical-order (NFC) fault, a negation particle that contradicts the source, a misspelling with one
  correct form. Anchor on the declared source language of the pair.
- Spell-outs (T2 → Terminal 2), unit equivalents (千兆 → 1000M → gigabit), unit-spacing and standard script
  sequences are not errors. Two of our own V1 rules produced false positives (a `cm` space, a Burmese
  asat + medial-ya sequence); rules need a regression file of known-good examples.
- When neither variant can be confirmed (18,000 vs 108,000 kyat; an unintelligible Chinese unit word), leave the
  record pending with the reason. 34 pending rows became 32 admitted + 2 still pending; nothing was lowered.
- Every change records sample_id, semantic_family_id, field, old text hash, new text hash, reason, review
  result. Rows whose text changed make every downstream derivative stale (see 7).

## 7. Incremental admission as a delta on a frozen baseline

- Keep the parent release frozen; the new release is the parent matrix plus a decisions file plus a change
  ledger with mutually exclusive classes (UNCHANGED / REPAIRED / NEWLY_ADMITTED / ADMISSION_REVOKED /
  QUARANTINED / PENDING). Sample ids and family ids never change.
- For parallel producers (here: English backfill running elsewhere), publish a *merge contract* keyed by the
  current text hashes: a candidate is mergeable only if the record is still admitted and its zh/my hashes equal
  the contract; otherwise it is STALE. Records repaired after the producer read them are flagged in advance.
- Do not issue admission for data that has not been verified (no trilingual upgrade here).

## 8. What this means for the Factory DAG

| Factory step | Add |
|---|---|
| intake / DF02 | independent hash + schema + set-algebra verification; locate the real source chain |
| quality / DF04 | deterministic rules with a known-good regression set; stratified sample with row-level verdict files; cluster extension for severe rows |
| registry / DF06 | `source_verification_status`, per-direction/model eligibility, consumer rule that produced it |
| export | consumer-shaped pools with the consumer's own contract files; CPU dry-run with the real loader plus negative tests |
| iteration | delta ledger on a frozen baseline; hash-keyed merge contracts for parallel producers |
