# R6 02A · 模型导入证据（SourceSpec → Preview → ModelRevision）

## 1. 节点合同、测试主体与边界

- L3 卡：`L3.md` §02A；`dag.json` node `02A`：`depends_on=["01B"]`，`resource=IO`，`review=required`，落点 `src/xmodel_ext/models/registry`、`models/inspector.py`、`data/sources.py`。
- 合同：`SourceSpec → Preview → ModelRevision`。实现：三选一入口（HF ID / HF URL / GitHub 等）加本地及远程扫描，锁 revision、来源许可、体积、分片和摘要，暂存校验再登记。异常：缺分片拒绝可用，代码仓仅登记线索。验收证据：各来源实测清单和断传恢复。
- 测试主体：
  - 工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`），HEAD `ab2c973b73524e6df87991ee9fda3e7e1ba54204`。本轮测试时 02A 三个核心落点文件均无未提交修改；共享树其他任务改动不涉及 02A 逻辑。本轮未改生产代码、未提交、未安装依赖。
  - Windows 10.0.26300 x64，`.venv` Python 3.13.12（`unittest`），torch 2.10.0+cpu，无外网、无 GPU、不加载模型权重到计算图。
  - 本文不宣称独立 review。

## 2. 实现与集成提交

|提交 SHA|说明|落点/作用|
|---|---|---|
|`27a53db39df62612e1e3209bd2c1c5414b685846`|feat(r6): implement 02A verified model imports|主实现：`data/sources.py`（+283）、`models/inspector.py`（+396）、`models/registry/__init__.py`（+1300）、`tests/models/test_r6_model_imports.py`（+647）|
|`97391a7ca53727a170e8ec6807449b3f7a0c69e6`|fix(r6): close 02A import review edge cases|HF `/file/` 链接 revision 与文件路径拆分、dict scan path 处理、远端代码不登记为可用权重等；新增 `test_r6_model_import_regressions.py`|
|`148c578bdc2ae824b50aa86a90c974f1a6f0f7cc`|fix(r6): persist import authorization roots before preview commit|修复授权根目录在 preview 持久化、重开后再 commit 的边界（`registry/__init__.py` + 回归测试）|
|`71dd8ea0b0ac4581965fa1960ebf35c65f00f000`|feat(r6): integrate wave four services and browser journeys|在 `service.py`/`api/__init__.py` 接 `imports/preview`、`imports/commit`、`models` 列表与详情 HTTP 路由，新增 `test_r6_import_environment_api.py`|

## 3. 输入输出摘要

- **SourceSpec 归一（`data/sources.py` `normalize_source`）**：
  - HF ID（如 `org/model`）、HF URL（含 `http://`、`www.`、query `#fragment`、尾部 `/`、`/tree/<rev>`、`/resolve/<rev>/<file>`）统一为 `kind="huggingface"`、`locator="org/model"`，revision 与文件子路径正确拆分；拒绝 `datasets/...` 前缀混用、内嵌凭据 URL（`user:secret@...`）、非白名单域名、显式 `revision` 参数与 URL pin 冲突。
  - GitHub URL/`.git`/`/tree/<sha>` 归一为 `kind="github"`。
- **`ModelImportRegistry(root, *, approved_roots=(), cache_roots=(), remote_cache_roots=(), provider=None)`**（SQLite `root/model-imports.sqlite3`）：
  - `preview(source, project_id=..., kind="model", revision=..., selection=..., path=..., ...)` → `ModelImportPreview`（`to_dict()` 含 `preview_digest`、`state`、`usable`、`runnable`、`clue_only`、`commit`、`license`、`total_bytes`、分片/文件清单与 sha256/lfs oid、`missing_shards`、`errors`、`acquisition_policy` 等）。
  - `commit(preview_digest=..., project_id=..., request_key=..., ...)` → `ModelRevision`（可用权重）或 `ModelClue`（代码仓线索）；`get_model` / `list_models` / `list_clues` / `verify_model` 按项目隔离读取与复核。
  - 策略：GitHub 代码仓 `clue_only=True`、`usable=False`、`runnable=False`、`acquisition_policy="NEVER"`，commit 只进 `list_clues`（幂等去重），`list_models` 为空。仅远端 HF 元数据（`provider` 返回 `model_info`）输出 `state="REMOTE_METADATA_ONLY"`、`usable=False`、`runnable=False`、`download_authorized=False`，**`commit` 直接拒绝（`ValueError`）且不下载任何文件**；平台不执行远程模型下载（本地已有缓存或本地授权目录才可登记为可用权重）。
  - 授权根约束：本地路径必须在 `approved_roots` 内；HF 缓存扫描锁定 `snapshots/<commit>` 精确提交，拒绝 `refs/main` 移动后静默换版本（commit 前校验 ref/commit 绑定）， approved roots 随 preview 持久化，重开 registry 后仍可核验 commit。
  - HTTP 接线：`POST /api/v1/projects/{p}/imports/preview`、`POST .../imports/commit`、`GET .../models`、`GET .../models/{id}`（详情已由 02B `097b64d` 改为 `build_model_detail`）。前端 `apps/web/src/models/ModelsPage.tsx` 有“独立模型导入”卡片（`kind:"model"` preview → commit → 跳详情 hash）。

## 4. 本轮真实运行的 focused 测试

在仓库根执行：

|命令（`PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover`）|实测结果|
|---|---|
|`-s tests/models -p "test_r6_model_import*.py" -v`（同时匹配 `test_r6_model_imports.py` 12 项 + `test_r6_model_import_regressions.py` 4 项）|**16/16 PASS（OK）**，`Ran 16 tests in 3.091s`|
|`-s tests/api -p "test_r6_import_environment_api.py" -v`（3 项分别覆盖 02A 模型 HTTP 导入、03A 数据集 HTTP 导入、07A 环境 HTTP）|**3/3 PASS（OK）**，`Ran 3 tests in 7.043s`（其中 02A 对应 `test_model_import_list_and_detail`）|
|`-s tests/models -p "test_inspector.py"`（相邻旧 inspector 回归）|**4/4 PASS（OK）**，`Ran 4 tests in 0.095s`|

0 failures、0 errors、0 skipped。

02A 单测实际输入输出样例（来自 PASS 断言）：
- 归一输入 `https://huggingface.co/org/model/tree/main` vs 显式冲突 `revision`：拒绝；`https://user:secret-token@huggingface.co/org/model`：拒绝。
- 本地 2 分片模型 + `README.md` license `apache-2.0`：preview 锁定 commit、license、各文件 size 与 sha256，`usable=True`；commit 返回 `ModelRevision`（`revision=1`），`verify_model` 返回 `ok=True`。
- GitHub `https://github.com/owner/code-repo`：preview `clue_only=True/usable=False`，commit 返回 `kind="model_clue"`，`clue_id` 重开持久化且重复 commit 不新增行，`get_model` 对该 clue 抛 `KeyError`。
- 远端 `fake_provider`（模拟 `HfApi.model_info` 返回 `sha`、`card_data.license`、`siblings` LFS 元数据）：preview 锁 `commit=SHA_C`、`license=apache-2.0`、`total_bytes=364`，`state=REMOTE_METADATA_ONLY`，`cache` 目录无 `models--org--remote-only` 落盘；若缓存缺 `model-00002-of-00002.safetensors` 则列入 `missing_shards`、`usable=False`。

**边界**：所有权重文件均为测试在临时目录合成的真实格式 safetensors 头/小负载（KB 级），不是 1.8B/7B 真实大模型；所有 HF `provider` 均为测试内 fake callable（默认生产路径为 `HfApi().model_info`，本轮未调用真实 `HfApi` 外呼）。

## 5. 故障/回滚覆盖

- **HF ID/URL 归一与伪造来源**（`test_hf_id_and_url_normalization`、`test_hf_file_links_split_revision_from_file_path`）：URL query/fragment/大小写 host/`tree`/`resolve`/`file` 链接归一；evil 域名、内嵌 token、`datasets/` 链接、revision 冲突全部拒绝。
- **缺分片 / 零字节权重 / 无权重 / 截断权重拒绝可用**（`test_no_weights_and_zero_byte_weights_rejected`、`test_missing_shards_and_incomplete_selection_rejected`、`test_interrupted_transfer_and_recovery`）：只放 `model-00001-of-00002`、0 字节 safetensors、`.safetensors.incomplete`、safetensors 末尾截断 4 字节均 `usable=False` 且 `commit` 抛 `ValueError`；部分选择遗漏分片亦拒绝。
- **断传恢复（本地/HF 缓存完成传输后重预览）**（`test_interrupted_transfer_and_recovery`）：
  - 本地 staging 缺第 2 分片（仅 `.incomplete`）时 preview `p1` 不可 commit；补齐分片并删除 `.incomplete` 后，**旧 preview `p1` 再 commit 抛 `ModelImportConflict`**（源状态已变，旧摘要失效），`list_models` 仍为空；重新 preview 得 `p2`（`preview_digest` 不同、`usable=True`）后 commit 成功且 `verify_model` 通过。
  - HF 缓存 `blobs/<sha>.incomplete` 未原子 rename 到目标 blob 时同样拒绝可用；写入完整字节并 `os.replace` 后，旧 preview commit 抛 `ModelImportConflict`，新 preview commit 成功且绑定精确 `commit=SHA_A`。
- **暂存/事务失败全量回滚**（`test_staging_transaction_failure_rolls_back_everything`）：注入 SQLite `BEFORE INSERT ON model_revisions` ABORT 触发器，commit 抛 `sqlite3.DatabaseError`；断言 `list_models` 与版本列表为空、`staging` 下 `.staging-*` 临时目录**零残留**、`request_key` 未被消耗（删触发器后用同一 `request_key="tx-fail"` 重试成功且 `revision=1`）。
- **幂等与重复/冲突**（`test_request_key_idempotency_duplicate_remote_and_conflicts`）：同 `request_key` 同负载重放返回同一 `digest`/`revision`，版本行数保持 1；同 `request_key` 换不同 preview 内容抛 `ModelImportConflict`；不同 `request_key` 但模型内容相同则去重到已有 revision（仍为 `revision=1`，不新增版本）；`preview_digest` 绑定 `selection`，commit 时夹带不同 `selection` 参数抛 `ValueError`（防止借旧 preview 偷换文件选择）。
- **GitHub 远程代码与 HF dict 扫描边界**（`test_remote_code_is_not_registered_as_usable_weights`、`test_hf_dict_scan_path_is_used_and_missing_path_is_not_ignored`）：远端代码文件不充当可用权重；`hf_cache` dict 指定 `path` 时按指定路径核对，缺失不静默忽略；`pathlib`/本地扫描与 GGUF/Adapter license 授权根规则见 `test_license_lock_approved_roots_gguf_adapter_and_local_scan` 与 `test_hf_cache_scan_commit_binding_and_ref_move`。
- **授权根重启持久化**（`test_preview_approved_roots_survive_reopen_for_commit`）：preview 后关闭并新建 `ModelImportRegistry` 实例，原 preview 仍能 commit（`148c578` 修复点）。

## 6. 未证明项与 NOT_RUN（代码/本地 fixture 与真实远端边界）

- **真实 HF / GitHub 网络与远端扫描 NOT_RUN**：本轮所有 HF 元数据来自注入的 `fake_provider` 或本地合成 `cache_roots` 目录布局；未调用真实 `HfApi().model_info`、未访问 `huggingface.co`/`github.com`、未做真实远端 HEAD/LFS 指纹网络核对。L3“各来源实测清单”在本轮仅覆盖**本地文件、合成 HF 缓存布局、fake 远端元数据、本地 GitHub 无权重 checkout fixture**，真实远端在线清单 = **NOT_RUN**。
- **真实网络断点续传（HTTP Range resume）NOT_RUN**：产品策略不下载远端权重（`REMOTE_METADATA_ONLY` 不可 commit），“断传恢复”已证明的范围是**本地目录 / 本地 HF cache 的 `.incomplete` 补齐 + 原子落盘后重新 preview commit**；从远端断网恢复字节流下载的能力不存在于该设计，不作为已证明项。
- **大模型真实规模与权重加载 NOT_RUN**：分片体积/摘要核对基于合成小 safetensors；未扫描真实 1.8B/7B 多 GB 模型目录，未做模型前向加载或 GPU 验证。
- **浏览器端导入点击流程本轮未重跑**：`ModelsPage.tsx` 导入卡片有实现，且他任务 `r6_shell_browser.py` 含浏览器导入断言，但本轮未启动 Chromium（浏览器点击级导入证据本轮 NOT_RUN；HTTP 层已由 `test_model_import_list_and_detail` 实测 PASS）。
- **独立 review**：`review=required`。后续基础节点独立复审结论 **PASS（P0=0 / P1=0）**。P3-b：远端元数据预览曾把「未扫描」写成 `missing_shards` 非空，已改为 `missing_shards=[]`（仅本地扫描能确立缺失；提交 `a2d87d4`，测试 `test_r6_model_imports.py`）并经复审方独立 VERIFIED。本文其余内容仍为 Builder 测试证据。

## 8. 终审后增量：发布重命名的 Windows 瞬时锁重试（`6761814`）

- **现象**：最终候选 soak 期间（10D 旅程在 `b6253e0` 上重跑 15 次），1 次在播种阶段失败：`POST /imports/commit` → 500，服务端 `PermissionError: [WinError 5] 拒绝访问`，位置是 `_publish_model_revision` 里把暂存目录原子改名为发布目录的 `os.rename(stage_dir → published_dir)`。Windows 的杀毒 / 索引器会短暂持有新写入目录树的句柄。
- **既有做法**：`workflow/state.py::_rename_no_replace`（06A 检查点发布）与 `models/registry/candidates.py` 两处（08B 候选发布）已对这种瞬时 `PermissionError` 做有界重试；02A 模型发布与 03A 数据集发布（`data/typed_registry.py` 同一模式）此前没有。
- **修复**：两处发布点改为最多 6 次尝试，只对 `PermissionError` 退避重试（0.05s × n，总计 ≤ 0.75s），暂存目录复用；其他 `OSError` 不重试；持续拒绝仍原样抛出——事务回滚、`finally` 清理暂存与发布目录、`request_key` 不被消费。
- **回归**：`tests/models/test_r6_model_imports.py::test_publish_rename_retries_transient_windows_lock_only`（前 2 次拒绝后成功：rename 3 次、sleep 2 次、恰 1 个修订、无暂存残留；持续拒绝：sleep 5 次、无残留、同 `request_key` 事后可提交；`OSError(28)`：rename 1 次、sleep 0 次）。数据集侧的同构用例见 `03A-dataset-import.md`。
- **独立复审**：Delta-6 判定重试语义正确且安全，12 处 `os.rename` / `os.replace` 清点后目录发布点已全覆盖（P0=P1=P2=0）；复审报的 P3 是协调者插入数据集测试时吞掉了旧测试的 `def` 行，已在 `ac8780e` 恢复并经 Delta-7 复核。
- **边界**：真实的杀毒句柄竞争未做定向复现（以故障注入替代）；文件级 `os.replace` / `os.rename`（回执、提示包文件）仍不重试，失败即任务失败（fail closed），复审员判定为合理。
