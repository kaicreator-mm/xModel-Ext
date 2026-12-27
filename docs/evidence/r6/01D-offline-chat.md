# R6 01D · 可接续 Chat、取消与真实离线模型证据

## Exact subjects

- Chat core: `7293e5eb1b904431596cf06b785a06364e25f90c`
- Worker/default-path fix: `edaae1d48d89fa5b78f083606a2b96fb227519a9`
- Cancellation/fencing: `d4870f0ba6dc9bbdee450cc65772268f802b60f2`
- First-object parser: `67a686572bdd696ca2f0abe2b8828a24a77cc54d`
- Browser coverage: `8703bfab6280bcac97d799fe30b2298e9043140f`
- Independent final review: PASS on `d4870f0` + `67a6865` (separate reviewer context).

## Offline generation tuple

- Host: LAN200 / V100 machine, but generation ran on CPU and did not use the GPU research queue.
- Runtime: isolated copy of the native environment; torch 2.10.0 / transformers 5.24.1, offline flags enabled.
- Model: independent Qwen3 1.7B cache at `$HOME/.cache/domain-harness/v01110/qwen3-1p7b/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; not an R41 model.
- Worker: `tools/llm_draft_worker.py` through `LocalDraftProvider`, `python -I`, isolated cwd, `trust_remote_code=False`, 128 max new tokens, 300 second timeout.

The real invocation loaded 311 weight components and returned a versioned proposal:

```json
{"goal":"中缅离线翻译","suggested_steps":["下载并安装中缅离线翻译应用","确保网络连接稳定并启动应用"]}
```

**Engineering result: PASS.** The real offline model returned a structurally valid proposal through the xModel-Ext worker.

**Advice quality result: FAIL / rejectable.** The suggestion to download an app and use a stable network contradicts the offline specialization goal. It is not accepted as a useful recommendation, not executed, and not evidence of model quality. No product mechanism currently promotes such a proposal to a recommendation or run.

## Failures retained as experience

1. Initial `python -I` invocation used `PYTHONPATH`, which isolated mode ignores; `xmodel_ext` was not importable. The invocation was corrected to an explicit isolated `sys.path` insertion. This was an assembly failure, not a model result.
2. The first real generation loaded the weights but failed with `JSONDecodeError: Extra data` because the parser joined the first `{` to the last `}` across multiple JSON objects/additional text. `parse_generated_proposal` now uses `raw_decode` for the first object, rejects top-level arrays, and leaves trailing content inert. Two parsing tests pass.
3. The output is not treated as a run, credential, shell command or training instruction. Execution fields remain forbidden recursively by ChatStore.

## Cancellation and recovery

- ChatStore tests: 7/7 PASS, including `test_cancel_wins_against_late_llm_result`.
- Local provider tests: 3/3 PASS, including default worker path and `subprocess.TimeoutExpired` conversion.
- Worker parser tests: 2/2 PASS.
- API tests: 3/3 PASS, including the DELETE cancellation route.
- Cancellation writes its terminal response in a transaction before late provider output. Late output cannot create another draft or overwrite CANCELLED. Same-key replay returns the stored cancellation. Completed-request cancellation conflicts; unknown request IDs return `record not found` after the follow-up guard.
- The current provider uses a blocking `subprocess.run`: cancellation is **fencing and cooperative notification**, not an immediate process kill. The worker may run to completion/timeout while its late result is discarded. This limitation is explicit and is not described as immediate process termination.

## Browser evidence

`tests/ui/integration/r6_shell_browser.py` completed 27/27 real Chrome 159 checks at 1280 and 390 widths: objective and draft persistence, edit/confirm revisions 2/3, refresh recovery, model import and Card+Lineage, five entries, legacy links and no console/page/real-request errors. Expected route AbortController cancellations are logged separately. The raw report is temporary test output and is not represented as a committed artifact; this document is the durable summary.

## Not established

- No offline advice quality PASS, model-quality improvement, mobile readiness or release claim.
- No immediate subprocess kill on cancellation.
- No real Drive/GPU training evidence is implied by this Chat-specific evidence.

## 最终独立复审（候选 `28eba54`）

独立复审（只读；39 个负例探针：Chat 15 / Lineage 12 / 路由 12，全部 PASS）：01A / 01C / 01D / 02B 四节点合计 **PASS（P0=0 / P1=0 / P2=0 / P3=4）**，其中 01D 两条：

- **P3-1（已修复，`f0d5d0b`）**：Chat 草案拒绝名单 `_FORBIDDEN_DRAFT_KEYS` 为精确小写匹配，`{"Execute": true}` 可被接受并入库（聊天层无执行权，仅纵深防御）。现对键做 NFKD + casefold 折叠，`RunNable` / `EXECUTE` / 全角 `ｅｘｅｃｕｔｅ` 同样落 `LLM_INVALID_STRUCTURE` 且不入库。回归：`tests/workflow/test_r6_chat.py::test_cross_project_refs_and_forbidden_payload_rejected`。
- **P3-2（记录，未改）**：`_finish` 把全量消息历史存入 `chat_requests.response_json`，受 256KB 上限约束；历史累计增大后（实测约 11 条 20000 字符消息后）新消息以 `400 chat payload too large` 失败并整体回滚。失败诚实、不留半行，但 API 声明的单条上限未标注历史容量。后续建议：响应快照只存增量或摘要，或对历史分页 / 在错误中给出剩余容量。
- 复审确认：revision CAS、digest 绑定 revision+parent+state、确认后编辑重开 DRAFT、取消 fencing（晚到 LLM 结果被丢弃、重放幂等返回 CANCELLED、已完成请求取消 409）、`payload_digest` 绑定全 payload、执行权三重隔离（响应恒 `execution_started:false` / `training_authorized:false`、递归拒绝名单、下游 CONFIRMED+revision+digest 三重绑定）、05C 消费端全行验证。
