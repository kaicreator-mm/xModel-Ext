# R4.3 batch — ST02.4, ST02, ST03.1, ST04.1

ADS 4.19.0; base 3fc567d3f4f2de723f22fa74f85dc0581f2ce595; 2026-12-16. Completion scoped and effective on merge.

## ST02.4 and ST02 aggregate

Reuse method pool and shared ST02.1/2.2 native SFT lifecycle. Explicit preference pairs and reward task/verifier identities are distinct FIT candidate schemas, not verified reward or preference quality. Native PEFT DoRA (rank 4, exact q_proj) two updates on tiny Qwen3, 288/9936 trainable, finite loss 1.5831525, frozen weights unchanged, adapter checkpoint/export and finite reload. DPO/ORPO/AdaLoRA/trainable tokens/adapter composition/GRPO remain candidate-only. Aggregate ST02 inherits ST02.1–2.3 actual Full/LoRA/selective/DAPT/TAPT and previous V100 SM70 FP16 PEFT step. QLoRA missing bitsandbytes and NF4 witness; generic resume, integrated GPU trainer, MoE-specialized selection, real quality and service/UI remain unqualified. DoRA resource screening heuristic, not peak bound.

## ST03.1

Native Qwen3 Dense and Qwen3MoE nonmutating FIT prompt calibration: 2 tokens; actual layer ranking and linear weight/input activation mean square, 7 dense and 4 MoE linear observations. Qwen3MoE fused gate/up/down expert tensors and router rows mapped; actual top-k route counts by expert 0:1, 1:2, 2:1, 3:0; total 4. GQA 4 query/2 KV heads; tied dense embeddings and untied MoE detected. Preserve GQA groups, tied embeddings, FFN paired channels and router/expert alignment; keep at least top-k. No mutation, physical pruning, per-channel/head ranking or architecture-general support. A zero hit on this tiny calibration is not evidence of a redundant expert. Only supported Qwen3 family; more architectures and representative calibration remain downstream.

## ST04.1

Backend inventory distinguishes installed packages from actual witnesses. Native x86 torch.ao dynamic INT8 linear forward: FP32 weight payload 2048 bytes vs 512 INT8 weight payload bytes, output shape [2,16], MAE 0.00589229. Excludes scales/bias/packed metadata; not whole-model compression or performance. GGUF 0.19.0 Q8_0/Q4_0 actual pack/write/read/dequantize of 2x32 fixture: payloads 68/36 bytes, mean absolute errors .00192545/.03075397, combined file 320 bytes. No llama.cpp executable, no full-model GGUF runtime. Safetensors export/load inherited from previous native training routes. V100 SM70 hardware observed, FP16 PEFT forward/backward inherited from ST02.2 job_01M9ZMHGRZ001N14MV61F61NG2, not GPU quantization qualification. bitsandbytes, llmcompressor, nvidia-modelopt, torchao, autoawq, auto-gptq absent. CPU INT8 torch.ao works on pinned torch 2.10.0 despite upstream deprecation warning; prefer torchao successor when available, no automatic install. RTN/PTQ actual model conversion next ST04.2.

## All attempts

1. Exact version/DAG checked; host job_01M9ZNEC39000AM5A6Y3VXB5Z0: V100 14605 MiB / 68% occupied, compute capability 7.0; pinned Torch 2.10.0+cu126, TRL 1.18.0, PEFT 0.21.2 and GGUF 0.19.0. Use existing CPU native environment, single thread, offline, no paid calls, model downloads, or competing GPU allocation. aliyun-sg jump only.
2. Exact 20 inherited blobs staged and verified, jobs job_01M9ZNF0A300RVEHY1GG05JKQ9 (6), job_01M9ZNFN0B009D2PGCGZCXEFBM (7), job_01M9ZNG8E6003AF55H8M05GMRS (7). Reused previous reliable connector snapshot route.
3. Inspected actual Qwen3MoE fused expert/router tensor shapes and module signatures, native GGUF quant/dequant signatures, CPU quantization engine list in job_01M9ZNGPHH00JDGQB82GK2Q16E. Do not assume ModuleList layout or infer native kernel support from package metadata.
4. Actual batch job_01M9ZNJV1R00YW4PM2FWP3NZFF exit 0, staged compileall, 3/3 new tests. Results above. Deprecation warnings (Transformers gradient_checkpointing and torch.ao) retained.
5. Actual inherited training regression job_01M9ZNKGJ0008DPN13328M9GFZ exit 0, 4/4 Full/efficient SFT tests. Total 7/7 targeted tests; no full suite.
6. Exact tested blobs advanced.py fb8433bd4ef86a6e9a9d0dc1ee7db44796ec916e; importance.py 57df1693f9335b7f6492daf6d409ee91581c4537; backends.py 71bd60c0701c4deb73ad5f07042dc60e5d4c5d66; test_r43_batch.py 51a7a60326d44f3182f19decda32a5e343ff6ccd.

KEEP native backend reuse, actual parameter and payload counts, architecture-specific mappings and input role separation. ADAPT scope to hardware availability; torchao migration and model-level conversion to ST04.2 when available; extend channel/head rankings during physical pruning. DROP declaring installed packages or fixture losses as production readiness, interpreting zero-route expert from tiny inputs as prune authorization, or claiming 75% whole-model compression from tensor payload alone.
