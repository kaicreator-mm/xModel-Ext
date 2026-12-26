# R6 01B · 目标和版本存储证据（Project + Objective → Revision）

## 1. 节点合同、测试主体与边界

- L3 卡：`L3.md` §01B；`dag.json` node `01B`：`depends_on=["01A"]`，`resource=CPU`，`review=required`，落点 `src/xmodel_ext/contracts/studio.py`、`src/xmodel_ext/workflow/state.py`。
- 合同：`Project + Objective → Revision`。实现：侧表、索引、不可变引用；目标含语言、领域、部署、质量优先级、对照；保留旧 ID 和未知字段。异常：失败回滚并用旧程序重开备份。验收证据：行数和摘要对照。
- 测试主体：
  - 工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`），HEAD `ab2c973b73524e6df87991ee9fda3e7e1ba54204`。共享树有其他任务未提交改动（不涉及 `studio.py`、`state.py` 的 01B 逻辑；`state.py` 整文件工作树 SHA-256 前 16 位 `69b5cfdb85a93de8`），本轮未改生产代码、未提交。
  - Windows 10.0.26300 x64，`.venv` Python 3.13.12（`unittest`），SQLite 真实临时文件库；torch 2.10.0+cpu，无 GPU、无外呼。
  - 本文不宣称独立 review（详见 §6）。

## 2. 实现提交

|提交 SHA|说明|落点|
|---|---|---|
|`da0dfe35fc36f6dcf253af76251f326803959228`|feat(r6): implement 01B immutable objective revisions|`contracts/studio.py`（+92）、`workflow/state.py`（+67）、`test_r6_studio_revisions.py`（+74）、`test_r6_state_revisions.py`（+81）|
|`4d057a9afeaf01dc37709919dcfa083a7f73908a`|fix(r6): harden 01B migration and identity verification|`workflow/state.py`（+29/-4）、`test_r6_state_revisions.py`（+31/-3）|

后续共享 `state.py` 扩展提交（07A `a914711`、07B `caedd8f`、06A `037bdf7`、09A `6f7c777` 等）在同一 `StateStore` 上叠加侧表与升级前快照标签（`.pre-r6-environments`、`.pre-r6-leases` 等），未删除 01B 表；HTTP 目标接口由 `c65fee7` 接入 `api/__init__.py` / `service.py`。

## 3. 输入输出摘要

- **领域输入**：`Objective(languages: tuple[str,...] (1..16，去重，正则校验), domain: str (≤120), deployment: str (≤120), quality_priorities: tuple[str,...] (1..8，去重), comparator: RevisionRef|None)`；`RevisionRef` 为 `{project_id, kind, id, revision(≥1), digest(64 hex)}`。`Objective.from_dict` 要求 5 个键精确齐全且拒绝任何额外键；`new_objective_revision` 要求 `comparator.project_id == project_id`（禁跨项目对照）。
- **存储输入/输出**：`StateStore.save_objective(project_id, objective_id, objective, *, expected_revision=None) -> ObjectiveRevision`。首次保存要求 `expected_revision=None`（当前 revision 为 0），后续保存必须带匹配的 `expected_revision`（CAS）。写入在同一 `BEGIN IMMEDIATE` 事务内完成：
  - 侧表 `objective_revisions(project_id, id, revision, objective_json, digest)`（PK `(project_id,id,revision)`）、`objective_current(project_id, id, revision)` 及索引 `objective_revision_order`。
  - SQLite 触发器 `objective_revisions_no_update` / `objective_revisions_no_delete` 拒绝 UPDATE/DELETE（抛 `sqlite3.IntegrityError`）。
  - 输出 `ObjectiveRevision(ref=RevisionRef(project_id,"objective",id,rev,digest), objective)`；`to_dict()` 为 `{project_id,kind,id,revision,digest,objective}`。`digest` 对含 `project_id/kind/id/revision/objective` 的 canonical JSON 求摘要；`objective_id` 与 `project_id` 改变均改变身份摘要。
- **读取与校验**：`objective()` / `objective_revisions()` 重算 canonical JSON 与 `digest` 并比对存储值，不一致抛 `ContractError`（拒绝被篡改或身份不符的落库行）。
- **HTTP（`c65fee7` 接线）**：`GET/PUT /api/v1/projects/{p}/objectives/{oid}`、`GET .../revisions`。未保存时 GET 返回 `revision=0, digest=None, state="DRAFT"`（默认值含 `zh/my` 等）；保存后返回 `state="FROZEN_REVISION"`；过期 `expected_revision` 返回 HTTP 409，跨项目 comparator 返回 400，未知字段/错误类型返回 422，非 JSON 返回 415。

## 4. 本轮真实运行的 focused 测试

在仓库根执行（全部使用临时目录真实 SQLite，进程内 FastAPI `TestClient`，无外呼/GPU）：

|命令（前缀均为 `PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover`）|实测结果|
|---|---|
|`-s tests/workflow -p "test_r6_state_revisions.py" -v`|**7/7 PASS（OK）**，`Ran 7 tests in 0.876s`|
|`-s tests/contracts -p "test_r6_studio_revisions.py" -v`|**5/5 PASS（OK）**，`Ran 5 tests in 0.001s`|
|`-s tests/api -p "test_r6_objective_api.py" -v`|**3/3 PASS（OK）**，`Ran 3 tests in 1.911s`|
|`-s tests/workflow -p "test_state.py"`（相邻旧 StateStore 回归）|**6/6 PASS（OK）**，`Ran 6 tests in 1.667s`|

合计 01B 专项 15/15 PASS，相邻 StateStore 回归 6/6 PASS；0 failures、0 errors、0 skipped。

## 5. 故障/回滚覆盖

- **旧库双次升级与行数/摘要对照**（`test_old_database_double_upgrade_and_append_only_revisions`）：先手工建仅有 `projects` 表（含 `legacy`、`other` 两行旧 ID）的旧库；`StateStore` 首次打开生成 `.pre-r6` 备份；第二次打开及追加 revision 1、2 后，`.pre-r6` 备份文件 SHA-256 逐字节不变，旧 `project("legacy")["name"]=="Legacy"` 保留；`UPDATE`/`DELETE` `objective_revisions` 被触发器以 `IntegrityError` 拒绝。
- **跨项目隔离**（`test_cross_project_reads_and_writes_are_isolated`、`test_cross_project_comparator_is_rejected`、`test_cross_project_read_is_not_visible`）：跨项目读/写他项目 objective_id 或不存在项目抛 `KeyError`（HTTP 404），跨项目对照拒绝；他项目 objective 列表为空、默认 revision 0，互不可见。
- **事务失败回滚**（`test_transaction_failure_rolls_back_revision_and_pointer`）：注入 `BEFORE INSERT ON objective_revisions ... RAISE(ABORT)` 触发器，`save_objective` 抛 `IntegrityError` 后 `objective_revisions` 仍为空、`objective_current` 指针未推进；移除触发器后同目标可正常写入 revision 1。
- **并发/版本冲突**（`test_expected_revision_conflict_preserves_current`、`test_draft_save_version_and_stale_conflict`）：错误 `expected_revision=9` 或缺省覆盖已有版本均抛 `StateConflict`（HTTP 409），原 revision 与 current 指针不变；版本列表倒序 `[2,1]`。
- **中断的 schema 升级回滚**（`test_interrupted_schema_upgrade_rolls_back_and_keeps_snapshot`）：预建同名 VIEW `objective_revisions` 使升级失败，`StateStore` 抛 `OperationalError`；原库旧 `projects` 行保留、`objective_current` 表不存在（DDL 随事务回滚），`.pre-r6` 备份文件存在且内容可读。
- **篡改/身份不符拒绝**（`test_read_rejects_stored_identity_mismatch`）：直接 SQL 写入伪造 `digest="0"*64` 后，读取抛 `ContractError`。
- **备份与旧结构兼容重开**（`test_old_program_can_reopen_unmigrated_backup`）：`.pre-r6` 备份经原始 `sqlite3.connect` 查询验证只含旧表结构（无 `objective_revisions`），升级后原库 `SELECT id,name,domain FROM projects` 旧列与旧 ID 原样可读。

## 6. 未证明项、边界差异与 NOT_RUN

- **“未知字段保留”口径边界**：01B 对**旧库表/行/旧 ID** 采用纯侧表追加、原行不动（有实测保留证据）；但对**目标 JSON 内的未知字段**采用严格拒绝（`Objective.from_dict` 精确键集、HTTP `extra` 422，测试 `test_unknown_and_nonfinite_values_fail_closed` 与 `test_unknown_project_cross_project_and_strict_fields`），并非把未知键原样存入 `Objective`。若 L3“保留未知字段”指 payload 未知键透传保留，则当前实现与该解释不一致；本证据如实记录，不改冻结语义。
- **“旧程序重开”验证层级**：`test_old_program_can_reopen_unmigrated_backup` 使用 `sqlite3.connect` 执行旧 schema SQL 查询验证兼容性，**未检出/启动真实 pre-R6 历史提交的可执行程序**对升级后库做完整业务流程重开；真实历史二进制回开 = **NOT_RUN**。
- **多进程真实并发写竞争**：CAS 冲突在单进程多调用与 SQL 触发器注入下验证，未做独立多进程高并发压测（NOT_RUN）。
- **独立 review**：`review=required`。后续基础节点独立复审（覆盖 01B/02A/03A/07A/07B）结论 **PASS（P0=0 / P1=0）**：01B「未知字段」判定不构成合同违反；P3-a（`INSERT INTO projects` 未写未知旧列时插入失败）已修复为仅写 `id/name/domain`（提交 `a2d87d4`，测试 `test_create_project_preserves_unknown_legacy_columns`）并经复审方独立 VERIFIED；遗留 1 条措辞说明级 P3（非阻断）。本文其余内容仍为 Builder 测试证据。
