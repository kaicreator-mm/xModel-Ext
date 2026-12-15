# V100 native SFT E3 — CPU preparation R1
Parent #1; research Issue [#3](https://github.com/kaicreator-mm/xModel-Ext/issues/3).
Base b5ecf62ab40d74e6af04074ed40644b3b12f438f, L2 blob 039aa9d537a1087c452997daa40cf6da919d9272, frozen PRD R2 9437a941809533b3aa6e386812ee856cddc3f49b. ADS 4.19.0 active. CPU-only bounded research preparation under existing L2 admission/owner authorization; no production implementation. Research branch research_v010_volta_sft. No GPU admission or E3 terminal claimed.

## Actual observations
1. Gateway job job_01M9WFFJFC00K8GVF549Y6J2Z8 exit 0: current host V100 16384 MiB total, 11495 MiB used, 31% utilization, existing PID 39195 11492 MiB. Disk 117G available, 92% used. No heavy execution, no device context, no process killed. GPU actual E3 remains BLOCKED_BUSY at this snapshot.
2. Gateway job job_01M9WFGH1600EYZ8P5VC91047W exit 0: on aliyun-sg lightweight temporary metadata/source read, downloaded and SHA256 verified official TRL 1.18.0 wheel (1065446 bytes; 15bfd33bb5f0139a2596159b0e1dd4d89bce6097f02527ef3a35656124bd0cf3) and PEFT 0.21.2 (835427 bytes; 106ab6077ff72c54d21577f9af5970e34bac7582cb14209f7b2b511e322a4eae). Parsed actual wheel Python source via ast, no install. TRL SFTTrainer accepts processing_class/peft_config; SFTConfig exposes max_length, packing, completion_only_loss, eos_token, padding_free. _prepare_dataset for prompt-completion computes common_prefix_length rather than necessarily exact prompt length, warns on mismatch but still builds completion_mask. Then generates labels=-100 for masked tokens and truncates; drops fully masked examples. Native collator pads labels with -100. Existing labels are left as is. PEFT LoraConfig has target_modules, r, lora_alpha, dropout, bias; PeftModel.save_pretrained supports safe_serialization; from_pretrained supports is_trainable and autocast_adapter_dtype (default true). Source evidence, not executed training.
3. Gateway job job_01M9WFH89D005MJ52W6YCXW451 exit 0: actual Transformers 5.24.1 wheel 13556588 bytes; hash 505b39d3e45a3715f3acb81b858eb245ce1a462373b7f99e26f0dcd41ed4cd0f verified. AST inspection confirms required TrainingArguments fp16/bf16/tf32/max_steps/save_steps/save_strategy/save_only_model/gradient_checkpointing/optim/report_to/per_device_train_batch_size/gradient_accumulation_steps/seed/data_seed/ignore_data_skip/logging_steps/eval_strategy/output_dir/max_grad_norm/remove_unused_columns. Native Trainer.train(resume_from_checkpoint=...) loads checkpoint/trainer state. _save_checkpoint persists optimizer, scheduler, scaler, RNG if save_only_model=false. _load_from_checkpoint recognizes adapter files; optimizer/RNG native restore functions exist. Qwen3Attention constructs q_proj and v_proj. No install or execution of these APIs; source only.
4. Gateway job job_01M9WFJC7D00NX506W4A9N4M6H exit 1: actual CPU-only tokenizer attempt with read-only existing Transformers 5.24.1 venv on target host (CUDA_VISIBLE_DEVICES empty) failed at first HF HTTPS redirect/TLS handshake timeout. No tokenizer instantiated, no weights, no GPU. Network failure not model incompatibility.
5. Gateway job job_01M9WFKJDX00Y7ADEFB8AMNEGQ exit 0: retrieved exact public student revision Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e three JSON files on jump host, transferred temporary copies via existing verified SSH route, compared source and destination digests, ran native AutoTokenizer on CPU through existing read-only Python3.13.18 / Transformers5.24.1 (CPU torch) environment, local_files_only=True, trust_remote_code=False, CUDA_VISIBLE_DEVICES empty. Both temporary dirs cleaned by trap; no model weights downloaded or loaded, no package/environment change.
Actual output:
```
ASSET config.json 726 1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197
ASSET tokenizer_config.json 9732 d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101
ASSET tokenizer.json 11422654 aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
RECEIVED config.json 1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197
RECEIVED tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
RECEIVED tokenizer_config.json d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101
EOS '<|im_end|>' 151645 PAD 151643
CASE 0 prefix True prompt 16 total 31 eos True candidate True
CASE 1 prefix True prompt 28 total 31 eos True candidate True
NATIVE_TOKENIZER_PREFLIGHT=PASS; MODEL_WEIGHTS_NOT_LOADED; GPU_NOT_USED
```
Input independently authored toy strings (engineering fixture only; no domain evidence or protected dataset):
```python
cases=[("Translate Chinese to Burmese.\nChinese: 你好\nBurmese:"," မင်္ဂလာပါ"),("Translate Burmese to Chinese.\nBurmese: မင်္ဂလာပါ\nChinese:"," 你好")]
for p,c in cases:
    pi=t(p,add_special_tokens=False)["input_ids"]
    fi=t(p+c+t.eos_token,add_special_tokens=False)["input_ids"]
    assert fi[:len(pi)]==pi and len(fi)>len(pi) and fi[-1]==t.eos_token_id and len(fi)<=128
```
This proves exact native student tokenizer prefix/EOS feasibility for these two plain-text prompts only. No actual TRL prepared dataset/collator executed, no teacher response/translation quality proof, no negative-case tests run. Teacher tokenizer/weights and CUDA tuple NOT_RUN.

## Result and next smallest E3 work
KEEP candidate native TRL/PEFT/Transformers route, with targeted ADAPT to preflight and checkpoint contract. No L2 Freeze or product AC pass.
- Before heavy stage, enforce exact tokenized prompt prefix, nonempty completion, explicit terminal EOS, length<=configured limit (reject rather than silently truncate). Use prompt/completion plain format for bounded spike; no implied general chat template support. Assert actual TRL dataset labels and batch after preparation: every prompt token -100; completion tokens and EOS active; padding -100; row count unchanged. Native warning alone insufficient. Include negative mismatch/empty/truncated case and corrupt checkpoint case in same E3, no separate expanded research project.
- Native resume: keep max_steps=4 and same scheduler/seed/recipe throughout both processes; stop at committed step 2 using native callback (save+stop), rather than run max_steps=2 then change it, which would alter schedule. save_only_model=false, native adapter + optimizer/scheduler/scaler (when FP16 scaler applicable)/RNG/trainer state required, manifest hashes checked; fresh process resumes same exact config to 4. Compare step counters, trainable change and frozen base digests; do not claim bitwise uninterrupted trajectory without matched run.
- Use verified public exact assets; direct HF on target timed out, small tokenizer transfer through jump proven. Large model weights must not be stored/built on jump; choose permitted artifact transfer or approved local cache with verified identity and disk reservation. Actual transitive lock, GPU wheel installation and sm70 execution remain open. No new heavyweight task while GPU occupied.
- U1/U2 runtime status NOT_RUN / BLOCKED_BUSY; U3 independent eligible data/teacher competence still UNKNOWN; actual PRD AC=0/8. CPU source and tokenizer preparation complete for bounded evidence, not E3. Next: resolve isolated runtime lock and obtain fresh GPU availability/lease, then execute one native teacher/SFT 2→4/resume/export spike per #3. Preserve all attempts, including TLS failure. No repeat of unchanged source reads.
