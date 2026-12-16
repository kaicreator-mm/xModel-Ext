# R4.3 batch — ST03.2, ST03.3, ST04.2

ADS 4.19.0; exact base c8a009d96018ae2ede8b736736756172c06d8dde; 2026-12-16. Scoped completion effective on merge.

## Physical pruning

- Qwen3 dense: fresh native model with exact selected layer indices and strict state_dict shape/dtype remap; config layer count and layer_types consistent. Retain layer 1 of two, 74432 -> 37408 unique parameters (37024 removed), actual full export 302696 -> 153450 bytes. GQA and tied embedding storage preserved, base unchanged. Finite native reload and equivalent logits to pruned in-memory model. No FFN/head pruning implementation, mixed attention architectures or automatically selected optimum. Caller provides indices; ST03.1 advisory importance does not confer quality authorization.
- Qwen3MoE: exact fused expert gate_up/down tensors and router row slicing on every layer, keep original indices 1 and 3, map 1->0 and 3->1; 4->2 experts, top-k=2 remains. 75264 -> 50432 parameters, 308457 -> 207801 full export bytes. Strict shape/dtype reconstruction, actual router width and finite equivalent native reload. Mixed/shared experts and sliding-window MoE explicitly unsupported. Not a universal architecture pruner or target-model qualification.

## Native model INT8

- Native PyTorch x86 dynamic quantize_dynamic for all 14 Linear modules in Qwen3 decoder layers; preserve embeddings, LM head, norms and other float tensors. XModel-specific safetensors int8 payload and per-tensor scale/zero-point metadata; not a standard Transformers or GGUF interchange artifact. Reload reconstructs actual torch.ao dynamic Linear packed weights using native set_weight_bias, validates artifact digest, config, shapes, types, and target/payload sets. No custom quantization kernel or pickle. Base unchanged.
- Actual complete fixture file bytes 302696 -> 84731 (72.0% reduction), 73728 int8 weight payload bytes, finite CPU model inference, logits MAE 0.0023828698322176933 versus original. These numbers only describe synthetic tiny model. No speed or domain-quality assertion. Metadata/backend availability inherited from ST04.1: bitsandbytes, torchao, ModelOpt, LLM Compressor, GPTQ/AWQ backends unavailable, llama.cpp runtime unavailable; no INT4/GPU/real-model qualification. torch.ao deprecation warnings retained; future torchao integration needed. Native low-level GGUF Q4/Q8 encoding evidence from ST04.1, not whole-model runtime.

## All attempts

1. Exact version/DAG checked. Host job_01M9ZNRK8600QNN14EBM5N2QYD: V100 14655 MiB / 64% occupied; project Python 3.13.18. CPU single-thread/offline existing environment, no GPU contention, model downloads or paid calls. aliyun-sg jump only.
2. Staged 12 inherited files and individually checked Git blob hashes in jobs job_01M9ZNS2JJ00VVRRRG1FPNFNPK (7) and job_01M9ZNSGXN00M1VSFG48A6BGTQ (5). Reuse exact connector transfer instead of retrying historic clone failures.
3. Actual native config/state_dict/quantized module capability probe job_01M9ZNT8X200DP9PG7RKCGP4M2: Qwen3 layer_types, native x86 per_tensor_affine qint8 dynamic Linear, full tiny Qwen3 forward [1,3,16], fused expert layout verified. torch.ao deprecation recorded.
4. First native batch job_01M9ZNW7GC009P6HNGCZNF1QMY exit 1, 2/3 pass: dense depth and INT8 succeeded; MoE raised AttributeError because Qwen3MoeConfig lacks layer_types. Root cause architecture-specific config assumption. Fix branch-specific checks, require non-sliding-window MoE; no fake successful first run.
5. Second native batch job_01M9ZNWSR1003W64D6N66PY7N8 exit 0, 3/3 pass; staged compileall. Re-executed all three tests, physical parameter counts and byte sizes above, native reload and inference, invalid keep subset/top-k and artifact mismatch rejected. Exact tested blobs physical.py 999d0d176c76e3d0272a355dcfbeaca7f74fc625, ptq.py 79118017d7b7d3fe4f86e93f09e875c65a2f3f52, test_physical_ptq.py 52671a37f40c1d7284d7de4f0a7d62dfecf92a8c. No full project suite or real target evaluation.

KEEP actual physical reconstruction, strict native state mappings, distinct artifact format and native inference. ADAPT architecture-specific configuration checks; retain failure and retry evidence, evaluate recovery against real baselines at ST03.4/EV01; calibrate mixed precision at ST04.3. DROP mask-only claims, inferring all architecture support from one class, or calling a private packed format interoperable. Current scope CPU Qwen3 only, manual indices and no performance/quality conclusion.
