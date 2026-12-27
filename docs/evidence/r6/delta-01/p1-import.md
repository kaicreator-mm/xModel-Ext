# P1-01 远程资产导入（R6 delta-01）

> 父任务 #106 · PR #108 · 分支 `task/i106-r6-local` · 独立验收结论 HOLD / ACCEPT_SCOPED（[#issuecomment-8114036427](https://github.com/kaicreator-mm/xModel-Ext/issues/106#issuecomment-8114036427)）。
> 本文件只陈述本轮增量整改在 P1-01 上实际完成与实测的内容；未运行的项如实标 NOT_RUN / BLOCKED。

## 1. 缺陷（独立验收）

用户只能在本地路径上导入模型与数据集；README 里“从 Hugging Face / GitHub 导入”的入口在产品里不存在，业务闭环的第一步（导入）无法在 xModel-Ext 内完成。

## 2. 交付

| 层 | 文件 | 内容 |
|---|---|---|
| 后端 | `src/xmodel_ext/data/hub.py`（新） | Hugging Face 快照与 GitHub 的只读元数据获取（树、LFS sha256、git blob id、40 位不可变 revision），网络不可用时抛 `RemoteSourceError`，绝不回退为假数据 |
| 后端 | `src/xmodel_ext/data/acquisition.py`（新） | `AssetAcquirer`：`ACQUIRING → LOCALIZED / VERIFY_FAILED / FAILED` 生命周期；只在 `confirm=True` 且基于已持久化的元数据 preview 之后传输；服务端字节预算；逐文件对照远端 manifest（大小、LFS sha256、git blob id）；`LOCALIZED` 仅表示字节在本地且完整，是否**可用**由各注册表重新 preview 决定（`result_usable`），GitHub 仓库不含权重时列为 LOCALIZED 且不可用并给出缺失项与下一步 |
| 后端 | `src/xmodel_ext/data/registry.py`、`sources.py`、`typed_registry.py`、`models/inspector.py`、`models/registry/__init__.py`、`api/__init__.py`、 `contracts/builtin.py`、`contracts/template_graph.py` | preview 接受 `hf://`/`github://` 来源并缓存远端 manifest；`POST /imports/acquire`（202）、`GET /imports/acquisitions`、`GET /imports/acquisitions/{id}`；注册表从应用自有的缓存根读取并复核字节 |
| 前端 | `apps/web/src/acquisition/{types,parse,client,AcquirePanel}.tsx\|ts`（新）+ `models/`、`datasets/` 页面 | 模型库与数据集页的“远程资产”入口：输入 HF/GitHub 标识 → 只读 preview（显示 revision、文件、大小、完整性）→ 显式确认 → 轮询 acquisition 记录直到 LOCALIZED/FAILED；409 映射、凭据不落盘、不自动下载未经确认的大型资产 |

## 3. 验证

| 项 | 结果 | 证据 |
|---|---|---|
| 离线契约测试 `tests/data/test_r6_asset_acquisition.py` | PASS（19 项：URL 与 id 解析到同一 revision/manifest、资产类型错配拒绝、远端不存在/受限如实上报、必须显式确认、预算超限拒绝、离线源全禁用、模型/数据集完整生命周期、缓存复用零重复传输、传输失败后恢复、截断/同尺寸损坏检出、完整性不依赖远端可达、本地删除同步状态、记录跨重启且按项目隔离、GitHub 无权重仓库列出缺失项、GitHub release 使模型可用、GitHub 仓库文件作为数据集） | 全量套件日志（见 `regression.md`） |
| 真实 HF 导入 `tests/data/test_r6_asset_acquisition_real.py` | **PASS（真实网络，非 mock）** | `real-hf-model-import.json`：`sshleifer/tiny-gpt2` @ `5f91d94b`，9 文件 4 734 064 B 全部传输，完整性 9/9 verified，LFS 3 文件校验，REGISTERED，架构 `GPT2LMHeadModel`，9.93 s；`real-hf-dataset-import.json`：`hf-internal-testing/librispeech_asr_dummy` @ `5be91486`，1 个 parquet 9 192 059 B，73 行，REGISTERED，6.32 s |
| 真实不存在的数据集 | 如实报告 NOT_FOUND，不登记、不伪造 | 同上测试 `test_real_nonexistent_dataset_is_reported_not_found` |
| 浏览器点击级导入旅程（J01 模型 / J02 数据集，1280 与 390） | PASS：模型库/数据集页真实点击完成本地路径 preview → commit → 详情 | `business-journeys.md`、`business-journeys-report.json`、`business-*.png` |
| **浏览器点击级远程获取旅程 J01R（1280 与 390，真实网络）** | **PASS**：1280 5/5——输入 HF 标识 → 只读 preview（`REMOTE_METADATA_ONLY`、`usable=false`、远端可达）→ 点击“获取到本地” → **确认弹窗**（文件数、总大小、写入服务端本地缓存）→ `POST /imports/acquire` 202 → 页面轮询到 `LOCALIZED` 且逐文件完整性 verified → 从本地缓存重新 preview（`PREVIEW_READY`、`usable=true`）→ commit → `REGISTERED`、`bytes_verified`；390 2/2——字节已在缓存：页面显示“获取不可用：文件已在本地：无需获取，可直接校验并登记”、无获取按钮、本步骤 0 次 `POST /imports/acquire`，commit 幂等（同一实体、同一 revision） | `business-journeys.md`、`business-journeys-report.json`、`business-j01r-1280-remote-acquired-registered.png`、`business-j01r-390-remote-already-local-registered.png` |

J01R 在首次运行时发现了一个真实产品缺陷并已修复（远程获取面板是本增量新增的，该缺陷由本增量引入）：模型库/数据集页的“获取到本地”点击后没有任何反应——静态 `Modal.confirm` 在 React 19 + antd 5.29.3 下不渲染（只追加空容器），远程获取在 UI 里走不通（后端与真实网络测试都是通的，所以此前未被发现）。修复：`AcquirePanel.tsx` 改为受控 `<Modal>`（提交 `1fc88af`）。修复前旅程在该步骤失败（等待弹窗超时 / 1 项 NOT_RUN），修复后同一旅程 135/135 通过。

网络不可用时如实记录、不使用 mock 冒充真实导入：真实测试在远端不可达时整类 skip 并记录实际错误（`XMODEL_EVIDENCE_DIR` 下写出 transcript）。

## 4. 边界

- 真实导入的资产是公开的小型测试资产（tiny-gpt2、librispeech_asr_dummy），用于证明导入链路真实可用；它们**不是**训练质量证据，也未被用于任何训练。
- 不自动下载未经用户确认的大型模型：acquire 只在显式 `confirm=True` 后传输，且受服务端字节预算约束。
