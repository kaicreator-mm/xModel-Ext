"""Historical evidence index, generated from exact verified source files."""
SEED_JSON = '[{"artifact_digests":[],"condition":"Local tiny teacher and native SFT; whole family excluded on failed responses.","lesson":"Use immutable FIT lineage and retain failed denominators.","methods":["response_kd","sequence_kd"],"outcome":"SCOPED_SUCCESS","source_commit":"b71210d5d8f9cb5578388e6a6bd9baa6fe156b8e","source_path":"docs/evidence/v010/specialization/ST01_2_RESPONSE_SEQUENCE_KD.md","source_sha256":"22863c0bf9f542538c6528c8db0278ab5a677fd8811cf6e3239a9b92e2b58d1b","witness_id":"job_01M9ZJKVY1004MKRJPEVMH06J6"},{"artifact_digests":[],"condition":"Independent explanation verifier unavailable.","lesson":"Do not admit unverified explanations.","methods":["explanation_kd"],"outcome":"BLOCKED","source_commit":"b71210d5d8f9cb5578388e6a6bd9baa6fe156b8e","source_path":"docs/evidence/v010/specialization/ST01_2_RESPONSE_SEQUENCE_KD.md","source_sha256":"22863c0bf9f542538c6528c8db0278ab5a677fd8811cf6e3239a9b92e2b58d1b","witness_id":"job_01M9ZJKVY1004MKRJPEVMH06J6"},{"artifact_digests":[],"condition":"Local aligned tokenizer and CPU fixed sequence KL/CE.","lesson":"Hosted logits and cross-tokenizer mapping not qualified.","methods":["logits_kd"],"outcome":"SCOPED_SUCCESS","source_commit":"0282491a7d9d5ce9dec2848e9b09c981c081f959","source_path":"docs/evidence/v010/specialization/ST01_3_TOKEN_LOGITS_KD.md","source_sha256":"493694412a3ca28b5416f27631843c06ae64c73c0c385bf5e42a07c43c35a5ff","witness_id":"job_01M9ZKN31500DXAD529YXG3AD8"},{"artifact_digests":[],"condition":"Native on-policy run completed; clipped ratio 1.0.","lesson":"Separate training-path proof from completion quality.","methods":["gkd"],"outcome":"NEGATIVE","source_commit":"be2f87d14fa06f8ab69fb22e6375bd05c3810bfa","source_path":"docs/evidence/v010/specialization/ST01_4_ADVANCED_KD.md","source_sha256":"9628731427c3cd28009f7688ca82a9a47f9facf96fa7e4abe90a3c25e8f5c4d2","witness_id":"job_01M9ZM2QR400PPN1E6C88VVP9Z"},{"artifact_digests":[],"condition":"Exact targets, frozen base, actual CPU SFT and V100 FP16 LoRA smoke.","lesson":"Reuse native training lifecycle; do not infer full GPU trainer qualification.","methods":["lora_sft","selective_training"],"outcome":"SCOPED_SUCCESS","source_commit":"ee2f05d47a5f3602da9e440d1e15fe3e89bbf77c","source_path":"docs/evidence/v010/specialization/ST02_2_EFFICIENT_SFT.md","source_sha256":"586943d9bcf644c84712237454a8509cf8647168e96a8328d7ea07e803b1b1c7","witness_id":"job_01M9ZMFWYV00P4419HCDJEBAS2"},{"artifact_digests":[],"condition":"bitsandbytes absent; native NF4 backward unverified.","lesson":"Ordinary FP16 LoRA does not establish QLoRA support.","methods":["qlora"],"outcome":"BLOCKED","source_commit":"ee2f05d47a5f3602da9e440d1e15fe3e89bbf77c","source_path":"docs/evidence/v010/specialization/ST02_2_EFFICIENT_SFT.md","source_sha256":"586943d9bcf644c84712237454a8509cf8647168e96a8328d7ea07e803b1b1c7","witness_id":"job_01M9ZMFWYV00P4419HCDJEBAS2"},{"artifact_digests":["b18d190b4f9ed378de70c2483fae81a0a9de76107cdb6618d71f84be4c1107d7","7778786388524b59fb644625b9c8b0194f6f6d1ba2ea706396c57e4cb50b87b1","5e5c22e25fd6014eb4eae45b56e4f6b605f844823f1cfd864ca1c382376be4ea"],"condition":"Tiny Qwen3/Qwen3MoE physical reconstruction and native x86 INT8 reload.","lesson":"Scope to architecture and actual format; evaluate quality separately.","methods":["layer_prune","expert_prune","int8_ptq"],"outcome":"SCOPED_SUCCESS","source_commit":"67bdce694b1a47fbc764c12b2c7d9960e7b789d4","source_path":"docs/evidence/v010/specialization/R43_ST032_ST033_ST042_BATCH.md","source_sha256":"cc405d526a4065c4e577db9a6c0105c1dcb75a20f695b07fa82b435a40f68b60","witness_id":"job_01M9ZNWSR1003W64D6N66PY7N8"},{"artifact_digests":[],"condition":"Mixed candidate 133686 bytes vs 84660 bytes, negligible tiny fixture PPL improvement.","lesson":"Do not default-promote mixed precision without representative benefit.","methods":["mixed_precision"],"outcome":"NEGATIVE","source_commit":"353d7198981ee904c828a7156d5db6070d63874e","source_path":"docs/evidence/v010/specialization/R43_ST034_ST043_ST06_BATCH.md","source_sha256":"18d7ef83ad8627266b17347370840b2be0f2eb1daf371a215d3a4ef92dba7f16","witness_id":"job_01M9ZPNPX5004PW6AE4428E0KB"},{"artifact_digests":[],"condition":"Typed Recipe native recovery returned ROLLBACK_TO_BASELINE.","lesson":"Preserve baseline and receipt; no automatic candidate adoption.","methods":["prune_recovery"],"outcome":"NEGATIVE","source_commit":"238dd4fea7c9e4d08652a7ced69efa7b06259d21","source_path":"docs/evidence/v010/specialization/R43_ST034_ST044_POOL_CLOSEOUT.md","source_sha256":"7bdc3d99200def90ab35fbc1650057aefd0e84c1f1cc7db83f67de7265a7f226","witness_id":"job_01M9ZQ89KA00TZSY942K3TQ3QC"},{"artifact_digests":[],"condition":"Native x86 Linear fake quant training and conversion only.","lesson":"Full language model QAT remains unqualified.","methods":["qat"],"outcome":"SCOPED_SUCCESS","source_commit":"238dd4fea7c9e4d08652a7ced69efa7b06259d21","source_path":"docs/evidence/v010/specialization/R43_ST034_ST044_POOL_CLOSEOUT.md","source_sha256":"7bdc3d99200def90ab35fbc1650057aefd0e84c1f1cc7db83f67de7265a7f226","witness_id":"job_01M9ZQ89KA00TZSY942K3TQ3QC"}]'

# External V100 observations and the local DF13 result remain advisory evidence.
V100_TRANSFER_JSON = r'''[
  {
    "methods": [
      "lora_sft",
      "qlora"
    ],
    "outcome": "SCOPED_SUCCESS",
    "condition": "External MT-Pruning R39-R1 P02: V100, Hy-MT3 1.8B FP16 LoRA and 7B NF4/FP16 QLoRA, three real steps each. No xModel-Ext backend qualification.",
    "lesson": "Check actual gradients, frozen weights, adapter changes and reload parity; measure peak memory and step time for the exact environment.",
    "witness_id": "mt-pruning@c72a0f1cb111abcdfc05caa9619ba0b9784405d:P02",
    "source_commit": "d447ca4dbe52f7e6749430ed04ea715d92a48f79",
    "source_path": "docs/evidence/v010/specialization/V100_PRACTICE_TRANSFER.md",
    "source_sha256": "162efc1589e83f09f105057b73dab13b36d46343f7ed27d52287eaea73a2984b",
    "artifact_digests": []
  },
  {
    "methods": [
      "lora_sft",
      "qlora"
    ],
    "outcome": "NEGATIVE",
    "condition": "External R39-R1 F02, Hy-MT3 7B NF4 with LoRA: mechanical dev scores rose, blind readers found fewer correct translations in both directions.",
    "lesson": "Report semantic errors and direction-specific outcomes alongside chrF++; a completed run or lower loss cannot authorize adoption.",
    "witness_id": "mt-pruning@c72a0f1cb111abcdfc05caa9619ba0b9784405d:F02",
    "source_commit": "d447ca4dbe52f7e6749430ed04ea715d92a48f79",
    "source_path": "docs/evidence/v010/specialization/V100_PRACTICE_TRANSFER.md",
    "source_sha256": "162efc1589e83f09f105057b73dab13b36d46343f7ed27d52287eaea73a2984b",
    "artifact_digests": []
  },
  {
    "methods": [
      "lora_sft"
    ],
    "outcome": "NEGATIVE",
    "condition": "External R39-R2 volume320: two 320-step arms, 563727 versus 563806 supervised tokens; both failed full development gates.",
    "lesson": "Match and report steps, supervised tokens, unique examples and direction mix. Audit source and pair overlap before claiming added coverage.",
    "witness_id": "mt-pruning@748da1983fc263971b99d21037c8dbd643bd6049:volume320",
    "source_commit": "d447ca4dbe52f7e6749430ed04ea715d92a48f79",
    "source_path": "docs/evidence/v010/specialization/V100_PRACTICE_TRANSFER.md",
    "source_sha256": "162efc1589e83f09f105057b73dab13b36d46343f7ed27d52287eaea73a2984b",
    "artifact_digests": []
  },
  {
    "methods": [
      "lora_sft"
    ],
    "outcome": "NEGATIVE",
    "condition": "External R39-R2 sentence-mean seed2: my-zh sentence chrF++ +0.1574, corpus −2.3624; mechanical gate failed.",
    "lesson": "Compare sentence and corpus metrics per direction and retain seed and family-level uncertainty. Treat loss weighting as an experiment.",
    "witness_id": "mt-pruning:issue154:7951501099",
    "source_commit": "d447ca4dbe52f7e6749430ed04ea715d92a48f79",
    "source_path": "docs/evidence/v010/specialization/V100_PRACTICE_TRANSFER.md",
    "source_sha256": "162efc1589e83f09f105057b73dab13b36d46343f7ed27d52287eaea73a2984b",
    "artifact_digests": []
  },
  {
    "methods": [
      "response_kd",
      "sequence_kd"
    ],
    "outcome": "NEGATIVE",
    "condition": "External R39-R1 K02: same-source teacher and reference training comparisons did not establish an accepted student; Gemini and reference arms failed different gates.",
    "lesson": "Qualify teacher responses on shared sources and compare student generation against reference SFT. Teacher identity alone does not establish benefit.",
    "witness_id": "mt-pruning:issue152:7907022631",
    "source_commit": "d447ca4dbe52f7e6749430ed04ea715d92a48f79",
    "source_path": "docs/evidence/v010/specialization/V100_PRACTICE_TRANSFER.md",
    "source_sha256": "162efc1589e83f09f105057b73dab13b36d46343f7ed27d52287eaea73a2984b",
    "artifact_digests": []
  },
  {
    "methods": [
      "lora_sft"
    ],
    "outcome": "NEGATIVE",
    "condition": "xModel-Ext R4.4 DF13: Qwen3-1.7B matched 60-step arms completed and reloaded; candidate DEV my-zh chrF++ −3.203939, adoption not determined.",
    "lesson": "Keep negative DEV results and separate retention, training completion and adoption. Feed only permitted DEV aggregates into candidate data requests.",
    "witness_id": "xModel-Ext@ad9bce0928ad34c3f50aa5757f052661535c1f5a:R44-DF13",
    "source_commit": "d447ca4dbe52f7e6749430ed04ea715d92a48f79",
    "source_path": "docs/evidence/v010/specialization/V100_PRACTICE_TRANSFER.md",
    "source_sha256": "162efc1589e83f09f105057b73dab13b36d46343f7ed27d52287eaea73a2984b",
    "artifact_digests": []
  }
]'''
SEED_JSON = SEED_JSON[:-1] + "," + V100_TRANSFER_JSON[1:]

# Canonical witness/commit provenance for the 16 historical experience_ids.
# Appended metadata only: SEED_JSON and historical experience_id values are unchanged.
HISTORICAL_EXPERIENCE_IDS = (
    "78a7818f3a3b0b0268737a5cee8608c4bea75b4d2838ee6bd987817d8805f758",
    "fbbbdc42cef1a1f9c591b60fc02cb6fbe4c489e1ea91e8f03530bfb1e19e1e14",
    "160e949355597fb5d75d66e574b675544b23267c032551ed2dff90c357c4bdc2",
    "1a936e0e0b214be1ded7b88f208280f99f12f716fed0ea258cd4e8245b4d46a4",
    "ca78b36f5e792fb482c36000658ecbb39f1e874efc9bd562387208773189f1ee",
    "ba3b47a100133971b7a9f73b6707968e6fdfb72b1ffccfbdf0067f7211f1cb43",
    "208678a435481f56d97b930913f38e2b3a30d27414f3eaddf3c8b78e6fe304af",
    "75d5dec1e2ecfebfde7f8b7e9be01d86b631551c32122ac56210fdb5eff42741",
    "dbe959a7044124856a995eb91ff76ac9e2451498610ee7c1888610de680b2707",
    "774c13285e4cbe01bdb1872f158c45555b1bc248061d4ebf6b3c6db6f76d0ae3",
    "5b9954b34fc3bb1847770bf80bba203dbcc6e4848705a636a1f8d76873bd34cf",
    "6fd255aadabe788d81fd4993852c772cd0482a81eebefa624aa682ad6de61914",
    "626222b4ad97004c3fda77dacbf54020c467c5c6468240c5b3ecebb3c54e3fcb",
    "ddd195f9a9fe776b00f6a40792fc81c2155565bee78becd34f74fda6e77ae183",
    "35d5665d9dadf59ae19c318184d241f8519a44bcd12df65c63d4e548ff7e0e3c",
    "581a152d67720af6b795ca3da75ea4fc6d8545f1ba8acd996875f75e9540117d",
)

WITNESS_MAP_JSON = r'''[
{
  "experience_id": "78a7818f3a3b0b0268737a5cee8608c4bea75b4d2838ee6bd987817d8805f758",
  "witness_id": "job_01M9ZJKVY1004MKRJPEVMH06J6",
  "canonical_witness_id": "job_01M9ZJKVY1004MKRJPEVMH06J6",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZJKVY1004MKRJPEVMH06J6",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "fbbbdc42cef1a1f9c591b60fc02cb6fbe4c489e1ea91e8f03530bfb1e19e1e14",
  "witness_id": "job_01M9ZJKVY1004MKRJPEVMH06J6",
  "canonical_witness_id": "job_01M9ZJKVY1004MKRJPEVMH06J6",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZJKVY1004MKRJPEVMH06J6",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "160e949355597fb5d75d66e574b675544b23267c032551ed2dff90c357c4bdc2",
  "witness_id": "job_01M9ZKN31500DXAD529YXG3AD8",
  "canonical_witness_id": "job_01M9ZKN31500DXAD529YXG3AD8",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZKN31500DXAD529YXG3AD8",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "1a936e0e0b214be1ded7b88f208280f99f12f716fed0ea258cd4e8245b4d46a4",
  "witness_id": "job_01M9ZM2QR400PPN1E6C88VVP9Z",
  "canonical_witness_id": "job_01M9ZM2QR400PPN1E6C88VVP9Z",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZM2QR400PPN1E6C88VVP9Z",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "ca78b36f5e792fb482c36000658ecbb39f1e874efc9bd562387208773189f1ee",
  "witness_id": "job_01M9ZMFWYV00P4419HCDJEBAS2",
  "canonical_witness_id": "job_01M9ZMFWYV00P4419HCDJEBAS2",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZMFWYV00P4419HCDJEBAS2",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "ba3b47a100133971b7a9f73b6707968e6fdfb72b1ffccfbdf0067f7211f1cb43",
  "witness_id": "job_01M9ZMFWYV00P4419HCDJEBAS2",
  "canonical_witness_id": "job_01M9ZMFWYV00P4419HCDJEBAS2",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZMFWYV00P4419HCDJEBAS2",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "208678a435481f56d97b930913f38e2b3a30d27414f3eaddf3c8b78e6fe304af",
  "witness_id": "job_01M9ZNWSR1003W64D6N66PY7N8",
  "canonical_witness_id": "job_01M9ZNWSR1003W64D6N66PY7N8",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZNWSR1003W64D6N66PY7N8",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "75d5dec1e2ecfebfde7f8b7e9be01d86b631551c32122ac56210fdb5eff42741",
  "witness_id": "job_01M9ZPNPX5004PW6AE4428E0KB",
  "canonical_witness_id": "job_01M9ZPNPX5004PW6AE4428E0KB",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZPNPX5004PW6AE4428E0KB",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "dbe959a7044124856a995eb91ff76ac9e2451498610ee7c1888610de680b2707",
  "witness_id": "job_01M9ZQ89KA00TZSY942K3TQ3QC",
  "canonical_witness_id": "job_01M9ZQ89KA00TZSY942K3TQ3QC",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZQ89KA00TZSY942K3TQ3QC",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "774c13285e4cbe01bdb1872f158c45555b1bc248061d4ebf6b3c6db6f76d0ae3",
  "witness_id": "job_01M9ZQ89KA00TZSY942K3TQ3QC",
  "canonical_witness_id": "job_01M9ZQ89KA00TZSY942K3TQ3QC",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": null,
  "witness_ref": "job_01M9ZQ89KA00TZSY942K3TQ3QC",
  "witness_path": null,
  "witness_url": null
},
{
  "experience_id": "5b9954b34fc3bb1847770bf80bba203dbcc6e4848705a636a1f8d76873bd34cf",
  "witness_id": "mt-pruning@c72a0f1cb111abcdfc05caa9619ba0b9784405d:P02",
  "canonical_witness_id": "mt-pruning@c72a0f1cb111abcdfc05caa9619ba0b9784405d1:P02",
  "origin": "EXTERNAL",
  "origin_repo": "kaicreator-mm/mt-pruning-platform",
  "witness_commit": "c72a0f1cb111abcdfc05caa9619ba0b9784405d1",
  "witness_ref": "P02",
  "witness_path": "docs/research/r39-specialization/results/P02/receipt.json",
  "witness_url": "https://github.com/kaicreator-mm/mt-pruning-platform/blob/c72a0f1cb111abcdfc05caa9619ba0b9784405d1/docs/research/r39-specialization/results/P02/receipt.json"
},
{
  "experience_id": "6fd255aadabe788d81fd4993852c772cd0482a81eebefa624aa682ad6de61914",
  "witness_id": "mt-pruning@c72a0f1cb111abcdfc05caa9619ba0b9784405d:F02",
  "canonical_witness_id": "mt-pruning@c72a0f1cb111abcdfc05caa9619ba0b9784405d1:F02",
  "origin": "EXTERNAL",
  "origin_repo": "kaicreator-mm/mt-pruning-platform",
  "witness_commit": "c72a0f1cb111abcdfc05caa9619ba0b9784405d1",
  "witness_ref": "F02",
  "witness_path": "docs/research/r39-specialization/results/F02/experience/r39-r1-f02-sft-20261220.yaml",
  "witness_url": "https://github.com/kaicreator-mm/mt-pruning-platform/blob/c72a0f1cb111abcdfc05caa9619ba0b9784405d1/docs/research/r39-specialization/results/F02/experience/r39-r1-f02-sft-20261220.yaml"
},
{
  "experience_id": "626222b4ad97004c3fda77dacbf54020c467c5c6468240c5b3ecebb3c54e3fcb",
  "witness_id": "mt-pruning@748da1983fc263971b99d21037c8dbd643bd6049:volume320",
  "canonical_witness_id": "mt-pruning@748da1983fc263971b99d21037c8dbd643bd6049:volume320",
  "origin": "EXTERNAL",
  "origin_repo": "kaicreator-mm/mt-pruning-platform",
  "witness_commit": "748da1983fc263971b99d21037c8dbd643bd6049",
  "witness_ref": "volume320",
  "witness_path": null,
  "witness_url": "https://github.com/kaicreator-mm/mt-pruning-platform/blob/748da1983fc263971b99d21037c8dbd643bd6049/docs/research/r39-r2-execution/results/T01/receipt-training.md"
},
{
  "experience_id": "ddd195f9a9fe776b00f6a40792fc81c2155565bee78becd34f74fda6e77ae183",
  "witness_id": "mt-pruning:issue154:7951501099",
  "canonical_witness_id": "mt-pruning:issue154:7951501099",
  "origin": "EXTERNAL",
  "origin_repo": "kaicreator-mm/mt-pruning-platform",
  "witness_commit": null,
  "witness_ref": "issues/154#issuecomment-7951501099",
  "witness_path": null,
  "witness_url": "https://github.com/kaicreator-mm/mt-pruning-platform/issues/154#issuecomment-7951501099"
},
{
  "experience_id": "35d5665d9dadf59ae19c318184d241f8519a44bcd12df65c63d4e548ff7e0e3c",
  "witness_id": "mt-pruning:issue152:7907022631",
  "canonical_witness_id": "mt-pruning:issue152:7907022631",
  "origin": "EXTERNAL",
  "origin_repo": "kaicreator-mm/mt-pruning-platform",
  "witness_commit": null,
  "witness_ref": "issues/152#issuecomment-7907022631",
  "witness_path": null,
  "witness_url": "https://github.com/kaicreator-mm/mt-pruning-platform/issues/152#issuecomment-7907022631"
},
{
  "experience_id": "581a152d67720af6b795ca3da75ea4fc6d8545f1ba8acd996875f75e9540117d",
  "witness_id": "xModel-Ext@ad9bce0928ad34c3f50aa5757f052661535c1f5a:R44-DF13",
  "canonical_witness_id": "xModel-Ext@ad9bce0928ad34c3f50aa5757f052661535c1f5a:R44-DF13",
  "origin": "LOCAL",
  "origin_repo": "kaicreator-mm/xModel-Ext",
  "witness_commit": "ad9bce0928ad34c3f50aa5757f052661535c1f5a",
  "witness_ref": "R44-DF13",
  "witness_path": "docs/evidence/v010/dataset-factory/R44_DF13_MATCHED_EVOLUTION.md",
  "witness_url": "https://github.com/kaicreator-mm/xModel-Ext/blob/ad9bce0928ad34c3f50aa5757f052661535c1f5a/docs/evidence/v010/dataset-factory/R44_DF13_MATCHED_EVOLUTION.md"
}
]'''
