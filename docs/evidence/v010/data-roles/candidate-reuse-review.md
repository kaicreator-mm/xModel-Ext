# D02 — actual non-ALT synthetic candidate review and reuse proposal

R4.2 owner-approved engineering-first overlay. PR32 M03 engineering closed scope; actual application qualification stays open.

## Actual source and review
Located exact candidate source at kaicreator-mm/mt-pruning-platform@1a9dfce8b7a8b184fe8eec49a09eb138aeda2f60, two JSONL blobs c1c1f403c8c23cf51d0736b737f4e477ed01b065 (24 groups), 55667b7d5efe677efa8c70752a451fa580f8e4f4 (36 groups). Original manifests explicitly restrict their MT-Pruning scope to candidate preparation; no historical FIT or protected evaluation data accessed. Existing Google Drive source inventory search found historical MT-Pruning folders; FT/review-v2/review-v3.1/pilot320 listings returned no visible files. Switched to exact original candidate source, not to a previously refused actual fit-binding operation. Read all 60 original synthetic bilingual candidate pairs. No source text copied into this repository.

Actual first-pass bilingual review: 53 ACCEPT_CANDIDATE_NONINDEPENDENT, 7 HOLD_CORRECTION. All 60 unique group IDs and 60 unique NFC-normalized Chinese and Myanmar strings verified; both directions kept together. Review by current assistant, not independent reference or human certification. All historical isolation remains unverified. Candidate-specific correction issues and exact prospective role mapping in candidate-reuse-review.json.

## Proposed scoped allocation
36 FIT candidates (72 directional examples), 12 exposed DEV candidates (24 directions, one per family), 5 reserve, 7 hold. Round-robin family allocation after semantic holds; 12 families represented in FIT and DEV. These are proposed metadata assignments, not actual materialized role manifests or training data; no actual fit binding performed. Current exposed candidate pool must not be used as independent blind evaluation. No new data generation on this turn.

Fresh gap for the limited pilot: 6 independent evaluation groups plus 6 retention groups, both directions (24 directional examples total). Author fresh examples separately, without selected model outputs, do not expose reference labels to training or selection; independently verify actual role/group/source isolation and reference quality. Reuse any already-established eligible clean references if available first. A separate organizational reviewer is not required by R4.2, but source scope and evaluation independence still matter. Pilot size does not imply statistical final quality qualification.

## Remaining
Actual application source role materialization/provenance, clean reference availability, predeclared evaluation protocol and selected-model route not established. D02 and M03 application qualifications remain open. No GPU, no model acquisition, no protected corpus access, no actual training. Do not repeat candidate review or rebuild this pool; focus on 12 fresh groups and applicable actual role evidence.
