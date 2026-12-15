# R10 — existing model CPU inference and bilingual diagnostic comparison

Authority: Owner continuation of xModel-Ext 0.1.0, selection first, reuse existing models and tools, no automatic model downloads. Previous R9 ffeb503954a6da5f0f96d28c46227c9a6e3d1220; L2 R2 / planning DAG 13 nodes, 22 edges unchanged. Bounded research evidence for M02/M03/G01/E01. No production claim, selected model pair, actual teacher supervision generation, or product acceptance.

## Attempt ledger (all actual)

1. Current GitHub branch/parent readback confirmed R9 current. Gateway job_01M9WY68M20067126MR3KYDYTQ exit0: reachable, GPU 11497MiB used /29%, PID16791 11494MiB; rejected download directory absent. No GPU job dispatched.
2. job_01M9WY6WQF00BFWV9WVNVKVA30 exit0: CPU16, available RAM59967MiB, load1.06/1.95/2.76. Located existing Domain-Harness llama-cli and llama-server in /home/cc/.cache/domain-harness/v01110/m154-minicpm5-runtime/build-sm70/bin, MT-Pruning existing native CLI, existing 2B Q4 GGUF 1561318368 bytes and Hy-MT3 K64 11294002976 bytes. Metadata/stat only. No model download or copied assets. job_01M9WY7CJA00RP5QWKC3BY1H04 and job_01M9WY7Z8M00GVHYFVEA159X0X exit0: actual existing CLI --help checked CPU device/layer/no-offload/thread/context/token/seed/single-turn/template options.
3. First real CPU inference job_01M9WY92F8002RVP64W58Q6231 exit0: existing MiniCPM5-2B Q4 GGUF, 2 CPU threads, CUDA_VISIBLE_DEVICES="", --device none -ngl 0 --fit off --no-op-offload, nice12/idle IO, context256, max output24, greedy temp0 seed42, no warmup, single turn, simple IO. New toy zh-my prompt "Translate the Chinese sentence into Burmese. Return only the translation: 请喝水。". Native CLI ran actual model, 45.5 prompt tokens/s and 12.8 generation tokens/s; default thinking consumed the generation allowance and no translation was produced. Failure retained; CLI exit0 does not imply task success. Native log reports no CUDA device because intentionally hidden; GPU readback shows existing unrelated PID16791 unchanged. No full weight digest or exact native build hash; CLI reports b0-unknown. This is a local observed runtime/asset route, not an exact verified model identity.
4. job_01M9WY9MW500PR5JZQSER5Z069 exit0: checked only existing HF MiniCPM5 template reasoning policy (enable_thinking=false supplies closed thinking tags) and native CLI help supporting --reasoning off. Changed diagnostic decoding profile explicitly, not an unrecorded retry or altered final test. Default thinking run remains negative.
5. job_01M9WYAMNZ00VA3RD8SPJNJ4KN exit0: MiniCPM5-2B Q4, same CPU/resource settings, --reasoning off, max output32, 2 separate processes, both generated visible answers. Native CLI emitted no structured finish_reason or token count; do not assert EOS or full completion solely from exit0. Exact diagnostic inputs/results below.
6. job_01M9WYBH5S00R0YZ9Q7VDVJB9W exit0 after actual terminal readback: existing MiniCPM5-15B-A2.5B-Q4_K_M.gguf (prior metadata 9115883936 bytes) under the same native runtime, CPU/thread/profile and two same prompts, max32 each. Native CLI warnings due to hidden CUDA, no GPU inference. Actual generation outputs below. End-of-job GPU readback unchanged PID16791 11494MiB. Each invocation independently bounded by timeout (45s for 2B, 65s for 15B), no persistent process, no queue. These are actual native quantized model inference attempts, not tiny random-model fixtures. Neither quantized weight provenance nor actual full-precision student training was verified.

## Observed diagnostic results

Only two newly authored, intentionally simple prompt fixtures, not a frozen domain benchmark, no historical corpus/protected content and no independent human bilingual adjudication. Reference glosses are assistant-authored diagnostic anchors, not admitted DEV/INDEPENDENT_EVAL data. The original prompt wording was identical across models per direction; default-thinking first run excluded from the matched non-thinking comparison, retained separately. Prompt generation used native model chat template (template implementation identity not fully pinned).

| Fixture | Source | Expected meaning |
|---|---|---|
| diag-r10-01 zh-my | 请喝水。 | ရေသောက်ပါ။ (please drink water) |
| diag-r10-02 my-zh | မနက်ဖြန် လာပါ။ | 请明天来。 (please come tomorrow) |

| Model / direction | Actual output | Prompt t/s | Generation t/s | Preliminary semantic assessment |
|---|---|---:|---:|---|
| 2B Q4 zh-my | ပင်ကျတဲပြန်မ္ဂျာ | 46.6 | 12.6 | no faithful drink-water meaning apparent; negative |
| 2B Q4 my-zh | 再见。 | 51.0 | 12.8 | wrong meaning; omits tomorrow/come |
| 15B MoE Q4 zh-my | ကဲ့သို့ မီးသေးကိ | 28.9 | 10.9 | no faithful drink-water meaning apparent; negative |
| 15B MoE Q4 my-zh | 明天再来。 | 29.9 | 10.2 | core tomorrow/come retained; "再" adds nuance; provisional partial/near-appropriate, not exact semantic PASS |

Actual per-direction prompt prefixes: "Translate the Chinese sentence into Burmese. Return only the translation: " and "Translate the Burmese sentence into Chinese. Return only the translation: ". Two matched outputs per model, four native generations plus one default-thinking attempt (five actual calls total). No claim of quality ranking or statistically significant teacher advantage, no aggregate chrF++ on two examples, no extrapolation from quantized GGUF to full BF16/FP16 student. Native t/s display is per-call not full wall latency; no GPU estimate. CLI finish status is UNKNOWN at token level; a structured inference adapter should use native server/chat response finish reason and separate reasoning from content, not parse terminal banners or assume EOS from exit0.

## Decisions and next smallest work
- M02/G01: existing llama.cpp native CPU route actually generates for both MiniCPM5 variants without download; use thin native inference adapter for GGUF screening if justified, not a custom engine. Native Transformers remains training/generation default for compatible HF weights. Capture model/runtime identity, template, thinking policy, output budget, content/finish reason separately before actual model comparison. Default thinking must not silently consume translation budget.
- M03: both tested Q4 candidates fail the zh-my diagnostic; 2B also fails the reverse; 15B retains core reverse meaning but does not establish bilingual teacher suitability. Keep conditional candidate status, no selection or teacher-generated FIT. Test an existing translation-specialized Hy-MT3 teacher using its documented native prompt/backend under equivalent eligible comparison, and separately verify exact student FP16 route on actual available GPU; no automatic new download.
- D01/E01: still need eligible and representative DEV_SELECTION group manifest, separate independent final reference and actual bilingual quality adjudication. No new raw corpus import, no protected labels read, no data roles granted. Avoid spending more time on repeated toy prompts once actual evaluation data exists.
- L2 freeze pending selected-model native FP16 E3, planning DAG not materialized, actual product AC0/8. All attempts/negative results preserved; no GPU allocation, new package/model acquisition or training. 
