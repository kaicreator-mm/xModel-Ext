# R4.2 application teacher route adjustment — DeepSeek

Owner decisions, 2026-12-16: 教师模型用deepseek；默认采用deepseek-flash.

Supersedes only the active teacher candidate and route from PR39. Retain previous model metadata and negative resource result as historical evidence, not an active blocker. Student candidate remains Hy-MT3-1.8B pinned at 3e6f986e50bc409f31168973183bf653b236174d. No automatic weight acquisition, no reinstatement of rejected Qwen pair, no local Hy-MT3-7B download or low-memory teacher implementation needed for this route.

## Active route
- Teacher: DeepSeek remote HTTPS API; default API model deepseek-flash (documented DeepSeek-V4.1-Flash-1214, updated Dec 14), explicitly selected by Owner. Optional deepseek-v4-pro (DeepSeek-V4-Pro-0813) requires explicit selection and separate evaluation; no automatic fallback or silent switching. Source: https://api-docs.deepseek.com/quick_start/pricing/ and https://api-docs.deepseek.com/updates/.
- Initial translation mode disables thinking using the supported request parameter; deterministic-intent controls and bounded output, translation-only text. Remote provider variability remains possible. Source: https://api-docs.deepseek.com/api/create-chat-completion/.
- Existing Gateway parameter inventory returned a DeepSeek secret name (no value read); do not assume cross-project credential scope or actual endpoint availability. Server-side runtime secret injection only, no secret storage in source, logs, UI, artifacts or URLs. The current no-paid-API rule is not silently overridden; no billable request or actual external transmission executed in this adjustment.
- Existing local model content digest contract describes verified bytes. A hosted teacher cannot supply them. Add provider-specific model/version and route identity evidence, bind requested model and returned model/version where available, explicitly represent unknown remote weight identity, reject silent provider version drift for comparisons. Do not synthesize a weight or tokenizer checksum.
- Extend G01 generation transport and M03 mixed-route evaluation, reuse existing E01, matched supervision and Recipe machinery; keep local teacher support. UI exposes provider/model and connection state, never key or raw secret. Persist response ID, finish reason, usage, route identity and actual returned text; incomplete/failed/filtered outputs remain incomplete, no fallback to another model.
- DeepSeek performs teacher generation, not independent reference authorship or final judge. D02 candidate bundle 120 rows remains nonblind/partially unqualified; use only applicable DEV/FIT roles for actual service, never held-out reference labels. Existing separate reference gap remains.
- X01 tests student native FP16 LoRA on V100, D03 consumes exact matched FIT supervision. Eight AC and 16 original nodes remain, formal 10/16. No new review or DAG node.

Actual work this turn: verified live GitHub baseline and generation/selection contracts; official API model documentation checked; Gateway secret metadata only inspected; adjusted machine-readable overlay and preserved historical PR39. No actual DeepSeek call, pretrained model download or native application qualification.

## Owner default-model delta

The subsequent explicit Flash preference supersedes the implementer's original Pro default. All adapter and evaluation defaults must use the exact `deepseek-flash` API model ID; Pro remains optional. No live API request, model acquisition, or qualification change in this delta. Preserve the student candidate, identity evidence rules, and existing execution DAG.
