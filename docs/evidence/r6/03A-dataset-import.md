# R6 03A · 数据集导入与文件页证据（SourceSpec → DatasetRevision + FileRefs）

## 1. 节点合同、测试主体与边界

- L3 卡：`L3.md` §03A；`dag.json` node `03A`：`depends_on=["01C","02A"]`，`resource=IO`，`review=required`，落点 `src/xmodel_ext/data/registry.py`、`src/xmodel_ext/data/typed_registry.py`、`apps/web/src/DatasetRegistryPanel.tsx`。
- 合同：`SourceSpec → DatasetRevision + FileRefs`。实现：复用解析器，支持 JSONL/CSV/Parquet/TXT，详情展示字段、分布、生成模型、提示词、版本和使用历史，文件链接分页预览。异常：保留原始版和行号，坏数据禁训。验收证据：逐来源样本和文件边界。
- 测试主体：
  - 工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`），HEAD `ab2c973b73524e6df87991ee9fda3e7e1ba54204`。本轮测试时 `registry.py`、`typed_registry.py`、`intake.py`、`DatasetRegistryPanel.tsx` 均无未提交改动（`typed_registry.py` 含后续 03C `dc63e35` 已提交内容，本轮测试在其之上运行并通过）。本轮未改生产代码、未提交、未安装依赖。
  - Windows 10.0.26300 x64，`.venv` Python 3.13.12，torch 2.10.0+cpu；离线临时目录真实 SQLite + CAS 文件 blob，无外网、无 GPU。
  - 本文不宣称独立 review。

## 2. 实现与集成提交

|提交 SHA|说明|落点/作用|
|---|---|---|
|`dbc39b11830036539490dbf54a70ddfb3d790633`|feat(r6): implement 03A dataset imports and bounded file views|主实现：新增/扩展 `src/xmodel_ext/data/intake.py`（+394，含 `parse_import_data`）、`registry.py`（+103，`DatasetRegistry` 改为 `TypedRegistryMixin, DatasetImportMixin` 并新增 `DatasetImportRegistry` facade 与模块级函数）、`typed_registry.py`（+1762，`DatasetImportMixin`）、`tests/data/test_r6_dataset_imports.py`（745 行）|
|`71dd8ea0b0ac4581965fa1960ebf35c65f00f000`|feat(r6): integrate wave four services and browser journeys|在 `service.py`/`api/__init__.py` 接 `imports/preview`、`imports/commit`（`kind="dataset"`）、`GET /datasets?studio=true`、`GET /datasets/{id}`、`GET /datasets/{id}/files/{file_id}` 并新增 `test_r6_import_environment_api.py`|
|`dc63e35c4a4b2b459e5988a041e50c52a1efaacd`|feat(r6): implement 03C multilingual views and admission（后续 03C 已提交）|在 `DatasetRegistry`/`typed_registry.py` 叠加多语视图与准入逻辑；本轮 03A 测试包含该叠加代码并通过|

**前端落点事实（重要）**：`dbc39b1` **未修改** `apps/web/src/DatasetRegistryPanel.tsx`（`git log` 显示该文件最近一次提交为 03D `2fa7135`，内容为 03D 内部生成工作流与旧 FIT 登记 UI，不含 03A SourceSpec 导入或新文件分页视图）。当前 `App.tsx` 的现代 `#/projects/{p}/datasets` 页挂载 `ExchangePanel` + `ToolWorkspace page="data"`，其中 `ToolWorkspace.tsx` 第 279 行仍渲染旧 `DatasetRegistryPanel`（走 legacy `client` 列表/登记）。03A 文件分页 GET 端点在前端的实际调用方是 `apps/web/src/exchange/generationClient.ts`（06E 生成回传交换使用），不是 03A 专属数据集详情页。

## 3. 输入输出摘要

- **复用 SourceSpec 解析**：`DatasetImportMixin.preview` 复用 02A `data/sources.py::normalize_source`（测试 `test_sourcespec_normalization_reused_without_breaking_02a` 验证不破坏 02A 归一）。
- **支持格式与限制**（`data/intake.py`、`typed_registry.py`）：
  - `parse_import_data` 解析 JSONL / CSV / Parquet / TXT（后缀集合 `IMPORT_SUFFIXES`；单文件上限 `MAX_IMPORT_FILE_BYTES = 64 MiB`，`MAX_IMPORT_ROWS = 200000`）。解析在本地 CPU 真实执行（`test_parse_import_data_jsonl_csv_txt_parquet` 含真实 Parquet 读取并通过）。
  - 行号与原始记录：预览索引 sidecar（`.rows.jsonl` blob，按内容寻址 `index_sha256` 存于 `blobs/`）为每条记录保留 `line_number`、`valid`、`record` 等；坏 JSONL 行（语法错误、`NaN`、重复键）或越界/非法行计入 `bad_row_count` 并隔离，不静默丢弃行号。
- **`preview(...) -> DatasetImportPreview`**（`preview_digest` 属性由内容 canonical 摘要得到）与 **`commit(...) -> DatasetRevision`**：
  - `commit` 写 `dataset_revisions`（PK `(project_id,id,revision)`，UNIQUE `(project_id,id,digest)`）、`dataset_current` 指针、`dataset_requests`（`request_key` 幂等）等侧表，原始 blob 内容寻址不可变，CAS 重开保留。
  - 输出 `DatasetRevision.to_dict()` 含 `ref`/`project_id`/`id`/`revision`/`digest`、`files`（每个文件含 `file_id`、`path`、`sha256`、`format`、`row_count`、`bad_row_count`、`fields`、`index_sha256`、`index_bytes` 等 `FileRef` 信息）、`row_count`、`trainable`、`training_authorized`（预览/详情恒为 `False`，`training_authorized_note="preview only; never training admission"`）、`data_admission`、字段/分布/生成模型/提示词等 `metadata`（`description`/`prompt`/`mapping`/`metadata` 参数进入详情）、`source` 等。
  - 多语言/准入协同：详情含 `data_admission`（坏行或未完成外部准入时 `BLOCKED`、`trainable=False`）；训练准入依赖 03C `TrainingAdmissionVerifier` 的 HMAC 服务端凭据（密钥来自服务端环境变量/受限 key 文件，绝不来自 HTTP payload），03A 导入提交不等于训练准入。
- **列表、详情与文件分页预览**：
  - `list_datasets(project_id, limit=50, *, cursor=None, filter=None)`（HTTP `GET /datasets?studio=true`；注意 `GET /datasets` 不带 `studio=true` 时仍返回旧 `versions` 表 `.list()`）。
  - `get_dataset_detail(project_id, dataset_id, revision=None)`（HTTP `GET /datasets/{id}?revision=`；`KeyError` 时路由回退旧 registry `.get()`）：在 `DatasetRevision` 上附加 `scope="DATASET_REVISION_DETAIL"`、`usage_history`、`repair_history`、`versions`（倒序含 revision/digest/created_at/row_count/trainable/base_revision）、`version_count`、`current_revision`。
  - `preview_file(project_id, dataset_id, file_id, *, revision=None, offset=0, limit=50)`（HTTP `GET /datasets/{dataset_id}/files/{file_id}?revision=&offset=&limit=`）：
    - 仅接受 ID（`dataset_id`、`file_id` 正则白名单），HTTP 层若带 `path` query 参数直接抛 `ValueError`（HTTP 400）；`limit` 上限 `_MAX_FILE_PREVIEW_LIMIT = 100`，`offset >= 0`。
    - 钉住 `revision`（未传则用 `dataset_current` 当前版本）和 `dataset_digest`，读取前核对 sidecar 大小与 `index_sha256`（漂移即拒绝）。
    - 输出 `{scope:"DATASET_FILE_PREVIEW", revision, dataset_digest, file_id, offset, limit, total/returned, items（含 line_number、valid、record/text）, next_offset, has_more, bad_row_count, training_authorized: False, download_authorized: False}`。

## 4. 本轮真实运行的 focused 测试

在仓库根执行：

|命令（`PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover`）|实测结果|
|---|---|
|`-s tests/data -p "test_r6_dataset_imports.py" -v`|**17/17 PASS（OK）**，`Ran 17 tests in 8.346s`|
|`-s tests/api -p "test_r6_import_environment_api.py" -v`|整文件 **3/3 PASS（OK）**，`Ran 3 tests in 7.043s`；其中 03A 专项为 `test_dataset_import_detail_file_boundaries_and_cross_project`|
|`-s tests/data -p "test_registry.py"`（相邻旧 `DatasetRegistry` 回归）|**4/4 PASS（OK）**，`Ran 4 tests in 1.103s`|

0 failures、0 errors、0 skipped。

**03A HTTP 实测输入输出（`test_dataset_import_detail_file_boundaries_and_cross_project`，本轮真实通过）**：
- 输入本地 `rows.jsonl`（第 1 行合法 `zh-my` FIT 记录，第 2 行 `not-json`）→ `POST /imports/preview {"kind":"dataset","source":...,"role":"FIT"}` 返回 200，`bad_row_count=1`、`trainable=false`；`POST /imports/commit` 返回 200，`revision=1`、`training_authorized=false`、`files[0].file_id` 存在。
- `GET /datasets?studio=true` 返回该项；`GET /datasets/{id}` 返回 `data_admission="BLOCKED"`；`GET .../files/{file_id}?offset=0&limit=1` 返回第 1 行 `line_number=1`、`next_offset=1`；`?offset=1&limit=1` 返回第 2 行 `line_number=2`、`valid=false`（原始行号与坏行保留）。
- 边界拒绝：`?path=/etc/passwd` 返回 **400**；另一项目访问该 `file_id` 返回 **404**。

## 5. 故障/回滚覆盖

- **坏行隔离与禁训、原始字节保留**（`test_commit_requires_clean_external_admission_and_blocks_bad_data`，实测断言）：
  - 构造 4 行 JSONL（第 1 行合法 FIT，第 2 行非法 JSON，第 3 行与第 1 行完全重复，第 4 行 `role="RETENTION"` 非 FIT）：preview 返回 `usable=True`（可导入保留原始件）但 `trainable=False`、`bad_row_count=2`、`training_blockers` 含 `"BAD_ROWS_PRESENT"`。
  - `commit` 成功存为候选 revision（**允许登记坏版本以便查看与修复，但禁训**）：原始字节 blob 写入 `blobs/<sha256>.*` 且与输入 `raw` **逐字节相等**；`rev` 为 `training_authorized=False`、`trainable=False`、`training_eligible=False`、`data_admission="BLOCKED"`；`preview_file` 返回 `total_rows=4`，坏项 `line_number` 恰为 `[2, 4]` 且每项带 `error` 与非空 `raw`。`require_training_eligible` 抛 `ValueError`；该导入候选**不写入**旧 FIT `versions`（`reg.get` 抛 `KeyError`）或已准入 typed 表（`reg.load_typed` 抛 `KeyError`）。
  - 干净对照集（2 行合法样本）：`trainable=True`、`training_blockers=[]`、`require_training_eligible` 通过质量门但仍返回 `training_authorized=False`（候选不自签训练授权）。
  - `test_jsonl_nan_and_duplicate_keys_quarantined`：`parse_import_data` 对含 `NaN`、重复键 `"text"`、`Infinity` 的 4 行文件给出 `valid_row_count=1`、`bad_row_count=3`，`bad_rows` 行号恰为 `[2, 3, 4]`；commit 后 `trainable=False` 且 `require_training_eligible` 拒绝。
  - sidecar 篡改检测见 `test_csv_shard_bad_rows_and_tampered_sidecar_detected`（CSV 分片坏行与越界引用、`index_sha256`/字节校验失败拒绝预览）。
- **源字节漂移、preview 伪造与 DB 事务回滚**（`test_byte_drift_and_db_failure_rollback`，实测断言）：
  - preview 后修改源文件内容，再 `commit(pv)` 抛 `DatasetImportConflict`，`list_datasets` 为空；`expected_revision=5` 版本冲突抛 `ValueError`。
  - 重新 preview 得 `pv2` 后篡改 dict（`license="forged"`）使 `commit` 抛 `ValueError`（preview_digest 摘要不符）。
  - 注入 SQLite 触发器 `BEFORE INSERT ON dataset_revisions ... RAISE(ABORT)`：`commit` 抛 `sqlite3.DatabaseError` 后，`list_datasets` 仍为空（版本行与 current 指针均回滚）、`staging` 下 `.staging-*` 目录**零残留**；删除触发器后用同一 `request_key="rk-tx"` 重试成功且 `revision=1`（证明回滚未消耗 `request_key`）。
- **多分片完整/缺失/选择**（`test_multishard_complete_missing_and_selection`）：多分片齐全可识别；缺分片拒绝可用/登记；显式 `selection` 只导入选定文件并反映在 `FileRefs`。
- **CAS 幂等与不可变**（`test_cas_idempotency_immutable_rows_and_content_dedup`）：相同内容 blob 去重共享；同 `request_key` 重放幂等返回同版本；不可变行触发器拒改；`expected_revision` 冲突保护当前指针。
- **跨项目隔离与显式重导入**（`test_cross_project_isolation_and_explicit_reimport`）：跨项目读详情/预览文件拒绝；同内容重复导入走显式 revision 递增，不覆盖旧版本；`preview_revision_binding_and_embedded_ref_consistency` 校验 preview 与内嵌 ref 一致性。
- **HF ref 移动与精确 pin、远端/GitHub 离线路径**（`test_hf_cache_commit_ref_move_and_exact_pin`、`test_remote_metadata_only_and_github_paths_offline`）：HF `refs/main` 移动后按精确 commit 目录读取，不漂移到新 ref。远端/GitHub 离线测试实测行为：`fake_provider` 返回 parquet 元数据（`sha=SHA_C`、`license=mit`）时 preview 为 `state="REMOTE_METADATA_ONLY"`、`usable=False`、`download_authorized=False`，`commit` 抛 `ValueError` 且缓存目录无 `datasets--org--remote-ds`；裸 GitHub URL（无本地路径）`usable=False` 且 `commit` 抛 `ValueError`；传入 approved 路径下 GitHub 本地 checkout（含 `data/part1.jsonl` 与干扰 `train.py`）则 `usable=True`，commit 锁 `commit=SHA_A`、`locator="owner/dataset-repo"`、`rows=2`，`files` 只含 `data/part1.jsonl`（代码文件不导入为数据）。
- **分页边界与预览边界**（`test_file_preview_pagination_revision_pinning_and_bounds`）：`offset/limit` 越界、`limit>100`、跨版本 file_id、错误 `revision` pin 全部拒绝；分页游标不越界不串版本。

## 6. 未证明项与 NOT_RUN

- **03A 专属前端 UI 页面未接线且无专项 tsx 测试**：`DatasetRegistryPanel.tsx` 未实现 03A `SourceSpec → preview → commit` 导入表单，也未渲染 03A `get_dataset_detail` 的分布/生成模型/提示词/使用历史与 `preview_file` 分页组件（现代 `datasets` 页仍是 `ExchangePanel` + 旧 FIT 登记面板）。仓库中不存在 03A 专项 `*.test.tsx` 文件；**03A 前端 tsx 测试 = NOT_RUN（无测试可跑）**，03A 浏览器导入与文件页旅程 = **NOT_RUN**。03A 后端 HTTP 契约（preview/commit/list/detail/file 分页/跨项目/禁 path）本轮已由 TestClient 实测 PASS；`files` GET 在真实前端由 06E `generationClient.ts` 消费（其自身属于 06E 范围）。
- **真实远端 HF / GitHub / 远程源下载 NOT_RUN**：`test_hf_cache_commit_ref_move_and_exact_pin` 用本地合成 HF cache 目录结构；`test_remote_metadata_only_and_github_paths_offline` 为离线 fake/本地路径；未访问真实 `huggingface.co`、`github.com` 或远程 URL 下载数据。真实远端来源在线拉取清单 = **NOT_RUN**。
- **训练准入不等于已放行**：所有导入与预览响应恒为 `training_authorized=False`；03A 只证明“坏数据禁训/未准入不标可训”的阻断面。合法数据经服务端 HMAC verifier 真实准入后放行训练属于 03C/05C/06C 链路，不在本卡测试中证明。
- **大规模真实数据集未测**：本轮为合成小样本 JSONL/CSV/Parquet/TXT（上限逻辑 64 MiB / 200000 行 / limit≤100 已测边界拒绝，但未用真实 20 万行全量性能压测）。
- **独立 review**：`review=required`。本地 `docs/` 与 git log 未检索到绑定当前 exact SHA 的 03A 独立审查 PASS 回执；远端 GitHub PR review 状态本轮未联网核实（**NOT_RUN**）。本文不宣称独立 review 通过。
