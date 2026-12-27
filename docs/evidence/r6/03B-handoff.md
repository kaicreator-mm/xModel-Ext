# R6 03B · Gemini / Drive 交接工程证据

## Exact subjects

- Core contracts: `acfc5b4fb18af8d3f2cefbdf29da6fcfcbddd2dd`
- Service/API/App and drift fix: `16ce33640d542225844e4559f7e53011d8569025`
- Independent review: PASS on core, with vendor line-ending and evidence-retention notes.
- Final independent review (round 2) on candidate `28eba54`: CHANGES_REQUIRED (P2=1, P3=1), both closed in `f0d5d0b`; see the last section.

## Implemented and verified

- Fixed de-exchange `eb6610ed0610a1f6faf5e6b8c85e3e66b8c53747`; actual exported rclone functions are called through a Node 24 JSON subprocess. Unexported manifest/exchange functions are host-adapted rather than assumed to exist.
- Confirmed prompt export, README-missing inventory/sample fallback, user-selected mapping revisions, idempotent preview/accept, immutable DatasetRevision handoff, manifest/field/mapping diffs and deterministic repair prompts.
- Document text is untrusted data. Command/shell/exec/training fields are not executed. Browser requests cannot carry Host rclone/staging/credential fields.
- Folder exchange remains available without rclone and is explicitly labeled `NOT_SYNCED_NO_RCLONE`, not a remote Drive success.
- 15/15 Python handoff tests and 16/16 TypeScript exchange tests pass. A real FastAPI folder journey passes: configure → export → preview → mapping revision 2 → accept revision 1 → idempotent replay → dataset list/detail.

## Negative result fixed during integration

The first integrated API test found that content-idempotent replay happened before live directory re-verification. A modified directory could return the previous success receipt. The implementation now performs live manifest/directory checks before every successful replay. The regression passes with HTTP 409 and quarantine evidence for changed bytes, followed by a clean recovery test.

The independent review also identified Windows `core.autocrlf` conversion breaking vendored SHA-256. `.gitattributes` now fixes all de-ui/de-exchange vendor paths as `-text`, so clean Windows checkouts preserve the pinned bytes.

## Not established

- No real Gemini call, real Drive synchronization, remote readback or real rclone evidence is claimed. Current evidence is isolated folder exchange, a controlled Node bridge and fake remote runners.
- Real remote sync requires a separately authorized synthetic directory and post-upload integrity verification. It must not upload private corpus, holdout/Test content or credentials.

## Real Drive supplement — 2026-12-26

Two initial exports returned `SYNC_FAILED / UNCONFIGURED`; they remain negative results, not PASS. Diagnosis found a Git-Bash `/d/...` path being resolved as `D:\d\xDev\...` and the controlled child environment omitting Windows `APPDATA`, so rclone could not find its configured remote. The state path was normalized and `APPDATA`/`RCLONE_CONFIG` were added to the child allowlist without forwarding API keys.

The third xModel-Ext export returned `handoff_id=hoeeb392ecb2ced2ca`, `remote_synced=true`, `remote_sync_state=SYNCED`. Independent `rclone cat` readback then matched local and remote SHA-256 for all three files:

- `PROMPT.md`: `628a07888b60d0b7ea3c4e541350b29ad901ac77408593d9e2685a92dab512c8`
- `schema.json`: `ceb0edbbd52f7ee7e4dcb40c7cbf2b73af31e0987120d4183094e78778cf8c9f`
- `request-manifest.json`: `f3bfc5770927903613ba5f0dce7f5bdb7441d8e97a788732a9d0177b9f954d79`

This proves the real rclone/Drive transfer and readback for a synthetic prompt package. No real Gemini generation was invoked and no Gemini output is claimed; that boundary remains NOT_RUN. Remote files are limited to the synthetic `gdrive:xModel-Ext/r6-handoff-16ce336-03` directory.

## 最终独立复审（候选 `28eba54`，第 2 轮）

独立复审（只读；独立探针 51 个：03B 23 / 03C 21 / HTTP 7）：**CHANGES_REQUIRED（P0=0 / P1=0 / P2=1 / P3=1）**。两项均已在 `f0d5d0b` 关闭。

- **03B-F1（P2，已修复）**：同 `request_key` 的幂等重放直接返回旧成功，跳过 live 目录漂移复核，与本文件、docstring 及代码注释声明的「每次成功重放之前都做 live 复核」矛盾。HTTP 探针 H03 用前端真实键模式 `acc-<draft_id>` 端到端复现：漂移后重放得到 `200 idempotent_replay=true`、无隔离事件、无修复提示。修复：漂移复核与隔离写入抽成 `_live_return_drift` / `_quarantine_return_drift`，重放路径同样执行，漂移则 `409 DIRECTORY_DRIFT_QUARANTINED`。顺带收紧：活动隔离期间拒绝一切 accept（同键、新键），直到干净目录重新预览，且不叠加重复隔离事件。回归：`tests/data/test_r6_handoff.py::test_same_key_replay_after_accept_reverifies_directory_and_quarantines`；`tests/api/test_r6_handoff_api.py`（同键漂移 409、状态 `QUARANTINED`、数据集版本数不变、恢复字节后仍拒绝、隔离事件数 = 1）。
- **03B-F2（P3，已修复）**：`export_handoff(direction=...)` 与提示词已绑定方向矛盾时静默重绑 schema，而 `PROMPT.md` 仍写原方向，交接包自相矛盾。修复：矛盾方向拒绝 `DIRECTION_REBIND_CONFLICTS_PROMPT`；提示词未绑定方向时仍可显式指定。Web 端导出不传 direction，不受影响。
- 复审确认无需修改：导出与接收强制 `confirmed=True`、prompt digest 绑定、回传目录越界/符号链接/隐藏目录拒绝、指令性 README 只打标不执行、敌意 LLM 映射提议全拒、非 FIT 行隔离、坏行默认拒绝、rclone 三重门、Node 桥仅 pin 校验后加载、子进程环境白名单不带 API key。
- NOT_RUN 不变：真实 Gemini 调用（代码中不存在 Gemini 客户端）；真实 Drive 往返仅由上文 2026-12-26 补充段记载，本轮未复跑。

### 03B-F1 修复的收紧（`0d262e8`）

复审方自己的探针在其持久化 state 目录上重放时暴露了首版修复的一个可用性死角：目录恢复为原字节后，内容幂等的预览不会新建设计稿，交接仍停留在 `QUARANTINED`，于是同键重放被一律拒绝、无法再成功。处理：

- 干净的内容幂等预览现在同样解除 accept 期漂移隔离（不新建设计稿版本，不改写隔离历史）；
- 活动隔离期间的拒绝按原隔离类别抛出：漂移类抛 `HandoffDriftError`（与首次检测同类、同码），其余抛 `HandoffConflict`；
- 复审方 23 个 03B 探针（含 P11 / P11b）与 7 个 HTTP 探针在其原 state 目录上重放：缺陷复现用例 H03 不再复现（重放得 409 `DIRECTORY_DRIFT_QUARANTINED`），其余全部 PASS。
