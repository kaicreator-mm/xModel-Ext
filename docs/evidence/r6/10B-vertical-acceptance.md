# R6 10B 实机垂直验收（非 GPU 实机服务与浏览器垂直验证 + 训练/外部系统阻塞实证）

> **结论先行（严格按证据边界）**：
> - **非 GPU 可执行范围已用真实服务实测通过**：真实模型导入（含真实 Hy-MT3 1.8B、7B、J adapter、GitHub 线索、HF 离线不下载、缺分片拒绝、TOCTOU 拒绝、UI preview→commit）、J@3200 身份 pin 与真实 preflight 校验、非训练运行断电恢复与全服务/TCP 重启恢复、运行取消/失败重试与 09A 账本对账、真实模型纯 CPU 推理输出经 08A HTTP 服务对比（`RETAIN_BASELINE` / `PENDING_REVIEW`，基线保留）、09A→09B 经验检索/建议/拒绝/提取模板→进入下一模板与下一计划、09B 提取幂等缺陷隔离复现、旧 DF13 历史实跑回执/检查点/adapter 重载与参数审计、官方 `App.tsx` 生产包在真实 Chromium 1280×900 与 390×844 下的 14/14 检查。
> - **10B 整体任务 Gate：不通过 / BLOCKED（绝不报 PASS）**。真实 GPU 训练（1.8B FP16 小步、7B NF4 小步、J 独立四步热启、06C GPU 断点精确恢复、D2 GPU）、正式准入 FIT、真实 Drive 往返、真实 Gemini、06F 上游 LLaMA-Factory、stock `create_app` 浏览器启动真实训练均未执行（NOT_RUN / BLOCKED），不得由本文件的非 GPU 证据替代。
> - **无质量、移动、发布宣称**：`adoption="NOT_DETERMINED"`、无模型被替换/手工采纳、无部署、无手机实机验证。所有浏览器 UI 导入的新模型均为本地构造 tiny 模型（非预训练大模型、非实训）；真实 1.8B/7B/J 导入与真实 CPU 推理输出对比均明确标注来源与边界。
> - **未执行 `git add` / `git commit` / `git push`**；未修改任何 `src/` 生产文件；未触碰既有 V100 研究队列与既有 8765 端口服务。

---

## 1. 精确主体身份与实证边界

| 项 | 精确值 / 事实 |
|---|---|
| 任务指定精确提交 | `a190d0e0fb274f8440b07761d987426a81550bbe`（`fix(r6): isolate objectives and canonicalize legacy routes`） |
| 精确 git tree | `153ea56ec5b14f3cbbcb3326a9442f46b9931ea9`（`git rev-parse a190d0e^{tree}`） |
| 测试源码来源 | 不经共享工作树（测试期间有并行 agent 对 `App.tsx`、`native_hf.py`、`hymt.py`、`experience_advisor.py` 等做未提交修改），一律使用 `git archive a190d0e` 导出的隔离源树：本地 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10b-exact-tree`（另建 `10b-exact-tree-2575e1a` 用于后继提交独立复验），V100 `/home/cc/tmp/xmodel-r6-10b-a190d0e/src-tree` |
| 源树逐字节一致性 | 本地与 V100 归档树中 `src/`、`apps/web/src/`、`tests/`、`pyproject.toml` 共 **401 个文件** 的相对路径→SHA-256 字典序列化后 SHA-256 完全相同 = **`6ee487c2aaa7046d770267d2a0bd4a4f8f4bdf0ab1dc8ffe02207d5f7184db35`** |
| 运行时源码一致性复核 | V100 `run2` 报告内嵌 8 个核心后端源文件（`api/__init__.py`、`workflow/service.py`、`engine.py`、`native_hf.py`、`preference_trl.py`、`template_graph.py`、`advisor_r6.py`、`experience_advisor.py`）SHA-256 与本地 `a190d0e` 归档树逐文件一致（见 `10B-runtime-report.json` `source_identity_verification`） |
| 前端生产包身份 | 在精确 `a190d0e` 归档树执行 `tsc --noEmit`（0 错误）与 `vite build` 生成；`dist` 3 个文件（`index.html`、`index-Dwqns-pV.js`、`index-BXQSl3QQ.css`）scp 到 V100 后 `sha256sum` 与本地 **3/3 完全一致**。V100 服务将该 `dist` 挂载在 stock `create_app(svc)` 上（与 10D 挂载方式一致），零 route mock |
| 执行中分支后续移动（不在本次 `a190d0e` 结论内） | 本任务执行期间分支先推进到 `2575e1a`（`preference_steps` alias 修复，已单独在精确 `2575e1a` 归档树复验，见 §6.2），随后到 `ab2c973`（09C 路由/目标重读修复）；共享工作树另有多个并行 agent 正在修改 `native_hf.py`、`df13_cuda.py`、`hymt.py`、`advisor_r6.py`、`experience_advisor.py` 等未提交内容。**除明确标注 `2575e1a` 的专项复验外，所有结果只绑定 `a190d0e`，不外推到新 SHA 或未提交修改。** |
| 归档文件指纹复核 | `10B-browser-report.json` 内每张截图记录仓库相对路径、SHA-256、字节数；14 张 PNG 落盘后已逐一复核 SHA-256 与浏览器运行时记录一致。3 份 JSON 均做过全递归脱敏检查（不含 `/home/`、`D:\`、`C:\`、用户名目录绝对路径） |

---

## 2. V100 实时机状态、外部队列与我们的隔离措施

### 2.1 只读 `nvidia-smi` 与 `ps` 时间线（V100 时区 `Asia/Shanghai` +08:00）

| V100 时刻 / 阶段 | GPU 显存 used / free (MiB) | GPU Util | 当前 GPU 计算进程与队列（全部外部资产，未触碰） |
|---|---:|---:|---|
| `2026-12-27T01:50:10+08:00`（首次只读检查） | 4301 / ~12083 | 31% | PID `2048833`（`r402-luna-v1/decode.py` mobile m64）约 4298 MiB；`/home/cc/.cache/mt-pruning/r42-queue-v1/dispatch.py`（PID `2034824`）在跑，`worker.py mobile:m64:j` 持 `lease-idle-baseline.sh` 租约 `mt42` |
| `01:55:25` | — | — | 外部 `dispatch.log`：`mobile:m64:j` PASS（含外部 COMET 结果），`legacy:m64:j` START |
| `01:56`–`02:10` | 4349 / 11796 | 29–31% | PID `2054809`（legacy decode）约 4346 MiB；`r42-queue-v1/dispatch.py` 常驻，队列后续仍有 `lr2:j`、`j2:j` 与 3 个训练项 |
| `run2` 运行前（约 `02:58:40`） | **11329 / 4816** | **67%** | PID `2063337`（外部已切到 **`r42-queue-v2`**）占 **11326 MiB**；即使瞬时无进程，`dispatch.py` 常驻也不等于研究队列空闲 |
| `run2` 完成时刻 `03:00:25`（报告文件 mtime，7 阶段合计约 101.3s） | 11329 / 4816 | 46–63% | 全程外部占用未变；我们的服务/推理子进程全部 `CUDA_VISIBLE_DEVICES=""`，`torch.cuda.is_available()=False`、`device_count()=0`（CPU 推理产物落盘 `02:42:04`，资产核验落盘 `02:38:55`） |
| 最终清理时（`03:32:32`，`final_cleanup_status.json` mtime） | **14017 / 2128**（温度 81°C） | 42–100% | 外部 **`/home/cc/.cache/mt-pruning/r42-queue-v2/dispatch.py`**（PID `2063238`，已运行约 1h19m）→ `worker.py m64clip2`（PID `2063240`）→ 外部 `train.py ... m64clip2 ... --execute`（PID `2063337`）占 **14014 MiB**。外部正在跑 1.8B 长训练任务 |

补充：V100 上另有先前 R4.5.1 遗留服务 `tests/ui/integration/r45_t05b_browser_service.py --mode df13 --port 8765 ...`（PID `1108599`，运行 2 天+，`XMODEL_EXT_HYMT_RECIPE` 指向 `r451-acceptance-hymt-1.8b/recipe.json`，环境变量中**无** `XMODEL_EXT_TRAINING_ADMISSION_*` 或 `XMODEL_EXT_HYMT_TOKENIZER` 等配置——只读取了变量名和非密钥路径名，未读取任何密钥值）。该服务属旧 checkout，本次**未调用其变更接口、未停改该进程**，也不把它当作 `a190d0e` 证据。

### 2.2 隔离与清理核验

- 所有在 V100 上由我们启动的 Python 服务、推理和测试进程均显式设置 `CUDA_VISIBLE_DEVICES=""`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`；服务进程断言 `torch.cuda.is_available() is False` 且 `torch.cuda.device_count() == 0`。
- 所有 `ApplicationService` 实例用哨兵替换 `service.environment_probe`、`service.plan_preflight`、`service.environments.probe`，调用即抛错并计数。
- `run2` 运行结束环境/GPU 探针计数 = **0**（`environment_or_gpu_probe_calls=0`，`probe_guard_ok=true`）。
- 浏览器专用服务在整个生命周期（含全部 Chromium 旅程与后台自动请求）探针计数 = **0**（关闭前 `/api/__10b_guard` 返回 `probe_calls: 0`，关闭时 `browser-probe-calls.json` 为 `{"probe_calls": [], "count": 0}`）。
- 我们启动的远端浏览器服务器（PID `2088175`）和本地到 V100 的 SSH 转发隧道均已停止并核实：远端进程 `pids_remaining=[]`，`127.0.0.1:18765` 端口已关闭（`port_18765_still_listening=false`）。V100 上既有外部进程（`r42-queue-v2`、外部租约脚本、8765 旧服务）零修改、零抢占。

---

## 3. 模型、J、FIT、环境与外部凭据可用性盘点（实测）

### 3.1 模型权重与 J@3200

| 资产 | 位置 / 身份 | 实测可用性 | 缺口 / 边界 |
|---|---|---|---|
| Hy-MT3 1.8B 基座 | V100 `/home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b`；HF `tencent/Hy-MT3-1.8B` revision `3e6f986e50bc409f31168973183bf653b236174d`（来自同目录 `manifest.json` `pins`） | 7 文件共 `3,591,897,869` B；`model.safetensors` SHA-256 = `60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6`；354 张量，权重 dtype **`BF16`**（config `torch_dtype=bfloat16`，架构 `HunYuanDenseV1ForCausalLM`）；`student_ref.content_digest` = `93467e6ec8c6169af49e4d290578040f05f6d5ef374e1fdb3678059ee2fe7509`；平台导入回执 `usable=true`、7 文件完整、`manifest_digest` 可核 | 本地目录**无 LICENSE 文件**，导入回执 `license=null`、`license_source=null`、`warnings=["LICENSE_UNDECLARED"]`（L3 02A「锁来源许可」只落为告警，仍登记 `usable` 权重，`runnable=false`）。加载 FP16 是运行时显式转精度（磁盘是 BF16）。`config` rope dynamic 扩展键在 `transformers 5.24.1` 下打印 `Unrecognized keys in rope_parameters` 告警（非致命，CPU 加载与推理均成功） |
| Hy-MT3 7B 基座 | `/home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-7b`；HF `tencent/Hy-MT3-7B` revision `769b1a2c00af445807aa1b623a43f21549b9feae` | 10 文件共 `15,025,636,387` B；4 分片全部在盘（`shard_count=4`、`expected_shard_count=4`、`missing_shards=[]`），dtype `BF16`；`student_ref.content_digest` = `7a14624666369363a85101b4a8fabc37c3e8bac94b3df192d5c59e2c8e56d38d`；导入成功 | 磁盘是 BF16 全量权重而非预量化 NF4；7B NF4 profile 需运行时 bitsandbytes 4bit 量化加载（`load_quantization="nf4"`），`minimum_free_gib=12`。同样 `license=null`、`LICENSE_UNDECLARED`。当前 V100 外部占用下 free VRAM 仅 4.8 GiB（最低时 2.1 GiB），远低于 12 GiB 下限 |
| 上游 pin 总核验 | `r39-r1-hf/manifest.json`（`status=HF_FILES_VERIFIED`、`verified=18`） | 独立脚本对 **18/18** 文件实测通过：字节数匹配；大权重 `expected_sha256` 匹配；小文件 `expected_git_blob_sha1`（按 `sha1("blob <len>\0"+bytes)` 实测）匹配；`manifest` 记录状态全为 `VERIFIED` | 平台经本地路径导入（`source_kind=LOCAL`）时回执 `commit=null`、`requested_revision=null`：内容摘要（`manifest_digest` + 文件 sha256）已验证，HF revision 来自外部 `manifest.json` 离线 pins，本地路径导入不会在线向 HF 核验 commit（`acquisition_policy=NEVER`）。若给本地路径传 `revision` 参数，`commit_sha` 只是记录调用方传入的 40 hex（`_preview_local`），不是远端 attest |
| J@3200 候选实物 | `/home/cc/.cache/mt-pruning/hij-18b-20261224/J/train/`（adapter 子目录 `adapter/`） | `plan.json` `steps=3200`（`per_direction=8`）、`receipt.json` `status=COMPLETE_UNEVALUATED` `steps=3200`（耗时 9163.1s）、`checkpoint.pt` `step=3200`、`steps.jsonl` 末行 step 3200。adapter `r=32`、`lora_alpha=64`、`dropout=0`、**七投影**（q/k/v/o/gate/up/down）共 448 个 LoRA 张量（有限性、rank 形状检查通过），`dir_digest=9a09f6517b07a4547606d3399c503569f6d5fb3b766ed8f47070fb2e25fe745d`，`weights_sha256=dd1491c928e71dd6a4074639b48f4a7058c3a3c13e02bc63ba51f64fefd3f1d8`；`adapter_config.base_model_name_or_path` 指向 `hy-mt3-1.8b` 且 `student_ref` base 摘要匹配。平台导入识别 `artifact_kind="ADAPTER"`、`usable=true`（warnings：`CONFIG_MISSING`——adapter 目录无基模 `config.json`，`LICENSE_UNDECLARED`） | ① adapter 目录**没有** `adapter-binding.json` 或 `binding.json`，也没有 `manifest.json`，故 `inspect_start_adapter` 给出 `global_step=None`：06C 内嵌 step 元数据缺失，step=3200 只能靠 `StartRef.content_digest` 强 pin 加外部 `checkpoint.pt`/`receipt.json` 佐证（`verify_start_ref_pins` 已实测通过）；② `checkpoint.pt` 是外部训练器格式（含 `params/optimizer/scaler/rng`），**不是** 06C `save_training_checkpoint` 原生快照：作 `resume_from` 实测抛 `SnapshotCorruptionError`（`code=SNAPSHOT_CORRUPT`），只能在将来按 `adapter_dir` 热启（重置优化器）；③ J 自身的训练 recipe 为 `lr=5e-5`、`warmup_share=0.05`（外部 `plan.json`），R41 是热启后续训参数（`peak_lr=1e-5`），二者不可混为一谈；④ J 产物外部 trainer sha256 = `966d7dc...`、`plan_sha256=acf0b4db...`，目录未提供把 `source_commit=893e3f88...`（R41 JSON 声明值）与该外部 J 目录绑定的正式平台准入回执 |

### 3.2 模型身份摘要跨模块对比（实测，重要正负结论）

| 字段 | legacy `hymt.py` plan / `training.json` | 05C `plan_compiler` / `student_ref` | 06C `native_hf` | 实测一致性 |
|---|---|---|---|---|
| 基座 `model_digest` / `content_digest` | 1.8B `93467e6e...`、7B `7a146246...` | `student_ref.content_digest` 同为 `93467e6e...` / `7a146246...` | `train_native_hf` 用同一 `student_ref(...).content_digest` | **一致**（true） |
| 导出 adapter `adapter_digest` | 历史 1.8B/7B `training.json` 为 `ae2673d5...` / `584e949d...` | `inspect_start_adapter` `dir_digest`（`digest(files)`）同值 | `inspect_start_adapter` 同函数 | **一致**（true） |
| `tokenizer_digest`（同一 1.8B 目录） | legacy plan `5721d98d30f35159aad49010658ba50d74011ddfd5138ae022bc7ef1be8ec940` | `student_ref.tokenizer_digest` = `5721d98d...`；**但 05C `plan_compiler._tokenizer_from_files` = `e8043cb40b6b82e1eeb2cdc214e1af45d058a65f74651b03addb2aa565be35d2`** | `_tokenizer_obj_digest(tok)` = `711982e1f5b1be6f9e4251d8b3c69736bdb4705b39b5f5dcbf200ccc5bb1bc70` | **三套两两不等（全 false）**！根因：legacy `student_ref` 取 `path.startswith("tokenizer")` + `special_tokens_map.json` + `chat_template.jinja` 共 4 个文件的列表 digest（含 `tokenizer_config.json`）；05C `_tokenizer_from_files` 只取 `role=="tokenizer"` 的文件（inspector 把 `tokenizer_config.json` 归为 `role="config"`，因此只含 `chat_template.jinja`、`special_tokens_map.json`、`tokenizer.json` 3 个文件）且外层包 `{"tokenizer_files":...}`；06C 则 hash 内存对象 `{vocab, eos_token_id, bos_token_id, pad_token_id, chat_template}` |

**`StartRef.tokenizer_digest` 双向 live 后果（真实 1.8B + J 实测，见 `10B-runtime-report.json`）**：
- `StartRef.tokenizer_digest = 05C 文件摘要 e8043cb4...` → 06C `_preflight_native_hf` 抛 **`StartRefVerificationError code=WRONG_START_J`**（`StartRef tokenizer_digest disagrees with actual tokenizer`）。
- `StartRef.tokenizer_digest = legacy/student_ref 摘要 5721d98d...` → 06C 同样 **`WRONG_START_J`**。
- `StartRef.tokenizer_digest = 06C 对象摘要 711982e1...` → 06C preflight 通过。
- 反向把 `06C 对象摘要` 的 `StartRef` 放入 05C `_compare_start_to_model`（`tok_digest` 为 05C 文件摘要）→ 同样报 **`WRONG_START_J`**。
- 结论：**`tokenizer_digest` 默认跨 05C / legacy `student_ref` / 06C 不互通**，默认从模型卡/文件生成的 `StartRef` 带 tokenizer pin 会在 06C native preflight 被拒。只有调用方在 `bindings.tokenizer.tokenizer_digest` / 模型卡显式钉入与 06C 相同的对象摘要（或不设 `tokenizer_digest` pin）才能跨两边一致——根上需统一算法或显式桥接。这是协调者已立项修复项之一，在 `a190d0e` 实证存在。

### 3.3 FIT 数据与准入凭证

| 来源 | 实测数量 / 元数据（未读保护集正文） | 真实准入验证结果 |
|---|---|---|
| `pilot-v1` / `r451-acceptance/pilot` 工程候选池 | `pilot-v1/manifest.json`：`status="MATERIALIZED_CANDIDATES_NOT_APPLICATION_ADMISSION"`、`namespace="engineering_fixture"`，72 FIT（每向 36）、24 `DEV_SELECTION`、12 `RETENTION`、12 `INDEPENDENT_EVAL`；`source_provenance=ORIGINAL_ASSISTANT_AUTHORED_SYNTHETIC_20261213`，明示「非独立作者、非盲、不授予训练或选择角色」。`r451-acceptance` pilot 为子集（8 FIT / 4 DEV_SELECTION / 4 RETENTION，`origin=fixture...`） | 明确为合成工程候选，非正式外部准入 FIT。我们只读取了 `fit` / `dev_selection` 相关文件用于非训练验证与 DEV 候选行推理，**从未读取 `independent_eval.candidate.jsonl`、holdout 或 Test 正文**。DEV 行缺 `domain` 字段，我们在派生副本上补中性 `"domain":"general"` 并在报告注明 |
| V100 R44 `/home/cc/tmp/xmodel-r44-live-state/dataset-registry.sqlite3` | 10 个 `typed_versions`（`project` 为 `df13` 或 `e68c1fb6...`），全部 `asset.data_admission="UNKNOWN"`、`training_authorized=false`、`row_provenance_status="TRUSTED_INTERNAL_DECLARATION_NOT_ADMISSION"`、`provenance.kind="IMPORT"`（operation 非 `mt_corpus_v1_projection`）。`typed_partitions` 只有 `FAMILY`(38)、`ROW`(76)、`TEXT`(74)，**`GROUP` 记录 0 条**（`kinds` 实测计数） | 复制 DB 到隔离目录用 a190d0e `DatasetRegistry` 实测 `verify_training_admission`：① 未配置启动 verifier → `ContractError("training admission verifier is not configured at startup")`；② 配置测试用内存 HMAC `TrainingAdmissionVerifier`（临时随机 key，不持久化、不落证据）后逐个验 10 个 vid → **10/10 全部拒绝**，原因 `corpus projection provenance required (missing mapping provenance)`。对 `service._dataset_registry` 走 06C 生产 CUDA preflight `fit_credentials=[{"vid":...}]` 也在加载基座权重前抛 `ContractError`，`output_dir` 未创建 |
| 新导入合成 FIT 数据集（HTTP `kind="dataset"`） | 自造 8 行 `role="FIT"` JSONL 在 `approved_roots` 内导入：preview 200 `PREVIEW_READY`；commit 用 `{"kind":"dataset","preview_digest":...,"request_key":...}` 实测 **HTTP 200** | 登记后数据集回执 `data_admission="UNKNOWN"`、`training_authorized=false`（`role="FIT"`）。**数据集注册成功不等于 FIT 训练准入**。附 API 小观察：`ImportPreviewInput` 接受 `role`，而 `ImportCommitInput`（StrictBody）不接受 `role` 键，commit 多传 `role` 会得 HTTP 422（role 由 preview 锁定） |
| `mine_fit_errors` 对未准入内存 FIT | 传入 8 行合法双方向 `fit_rows`、不传 `allow_cpu_fixture`、带 `reviewer` 回调 | 抛 `PreferenceContractError code="FIT_ADMISSION_REQUIRED"`，盲审 `reviewer` **调用 0 次** |
| 启动准入密钥 / 外部 authority | 本地 shell、V100 非交互 shell、`~/.bashrc`/`~/.profile` 等（按文件名 grep）、既有服务进程环境变量名中均未配置 `XMODEL_EXT_TRAINING_ADMISSION_KEY_HEX/FILE` 或 `AUTHORITIES` | 无正式外部发行方与 HMAC 凭证；测试内自签 HMAC 只能证明代码门禁工作，不能冒充外部 FIT 授权 |

### 3.4 运行环境与外部服务

- **V100 venvs**：`/home/cc/venvs/xmodel-ext-v010-volta` 与 `/home/cc/.cache/xmodel-ext/r6-native`：Python `3.13.18`、`torch 2.10.0+cu126`（CUDA 12.6）、`transformers 5.24.1`、`trl 1.18.0`、`peft 0.21.2`、`accelerate 1.13.0`、`datasets 5.2.0`、`sacrebleu 2.6.0`、`bitsandbytes`（在 `xmodel-ext-v010-volta` 中 `find_spec` 为 True；本机历史 `final-smoke-7b/environment.json` 记 `bitsandbytes 0.46.1`）。`xmodel-ext-v010-volta` 同时具备 `fastapi`、`uvicorn`、`httpx`、`pyarrow`，可直接运行精确 `a190d0e` `create_app`（已实测，185 个路由）。`xmodel-ext-v010-volta` 无 `playwright`（故浏览器在本地 Windows 运行，经 SSH 隧道访问 V100 loopback 服务）。`mt-comet-eval-v1` venv 有 `comet` 包，`/home/cc/.cache/mt-pruning/comet-eval-v1/hf/hub` 有 `Unbabel/wmt22-comet-da` 缓存，但 **08A stock `get_independent_evaluation_service` 未挂 `comet_evaluator`**（实测 HTTP 路径 `real_comet="NOT_RUN"`）。另外 bnb 在 `CUDA_VISIBLE_DEVICES=""` 下打印「compiled without GPU support」提示是因为 CUDA 被隐藏，NF4 CUDA kernel 实跑仍 NOT_RUN。
- **LLaMA-Factory**：本地 `.venv` 与 V100 已查全部 6 个 venv（含上述两个和 `mt-r39-dense-r1`）及常见目录均无 `llamafactory` → **06F 真实上游训练仍 BLOCKED / NOT_RUN**（既有代码负例为 `BLOCKED / CLI_MISSING`、`launched=False`）。
- **本地 Windows `.venv`**：Python `3.13.12`、`torch 2.10.0+cpu`（`cuda.is_available()=False`、`device_count=0`），无 `llamafactory`、无 `bitsandbytes`；`fastapi`/`uvicorn`/`httpx`/`playwright`/`pyarrow`/`sacrebleu`/`trl` 齐全；Playwright Chromium `C:\Users\cc\AppData\Local\ms-playwright\chromium-1234\chrome-win64\chrome.exe`（版本见 `10B-browser-report.json` `browser_version`）可用。
- **Drive**：V100 有 `/usr/bin/rclone`，`~/.config/rclone/rclone.conf` 配置了 remote `gdrive`（解析 ini 仅看布尔与类型：`type=drive`、`scope=drive`、token/client_id/client_secret 字段均非空，未打印任何凭据内容）。**本任务无对外 Drive 写入授权**（约束「真实 Drive 仅用合成数据且需授权」）→ 真实 Drive 传输**未执行，列为授权阻塞**。本地目录交接 / 隔离 manifest 往返不属于真实 Drive 证据，本报告不拿它冒称真实 Drive。
- **Gemini**：本地与 V100 环境变量名无 `GEMINI_API_KEY`/`GOOGLE_API_KEY`，用户目录无 `~/.gemini` OAuth 目录（V100 仅有与本平台无关的其他项目目录名匹配），且硬约束禁付费 API → 真实 Gemini 调用 **BLOCKED（无凭据 + 无授权 + 禁付费 API）**。

---

## 4. L3 10B 五项「先测」逐项实测结果

| L3 10B 先测项 | 本次是否执行 | 结果 | 边界 |
|---|---|---|---|
| **真实导入** | **已执行（真实服务 HTTP + 真实 Chromium UI）** | **PASS（非训练导入语义）**：1.8B、7B、J adapter、本地 tiny 模型经 preview→commit 全部 `REGISTERED`；UI 真实点击「生成导入预览」「校验并登记不可变版本」在 1280 与 390 各导入一个全新本地模型，`ModelRevision` r1 落库并跳转详情；GitHub 仓为 `CODE_CLUE_ONLY` 不进 `/models` 权重列表；HF URL 离线 preview `REMOTE_METADATA_ONLY`、`usable=false`、`errors=["NO_WEIGHTS","WEIGHTS_NOT_LOCAL"]` 不下载；真实 7B 用 `selection` 排除第 4 分片 → `missing_shards=["model-00004-of-00004.safetensors"]`、`MISSING_SHARDS`、commit 400 拒绝；TOCTOU 改文件后 commit 400 `re-preview required`；同 `request_key` 同载荷幂等回放不增版本、异载荷 4xx 冲突 | 导入通过 ≠ 训练准入 / 许可锁定 / 模型质量。Hy-MT 目录缺 LICENSE 文件（`license=null` 告警）。UI 导入的浏览器新模型是本地 tiny 构造模型 |
| **训练** | **未执行（硬约束禁止 + 门禁拒绝验证）** | **BLOCKED / NOT_RUN**。只做了**训练前 preflight 拒绝与参数绑定验证（零模型训练、零 GPU）**：CUDA `approve_gpu=False` → `EXPLICIT_GPU_APPROVAL_REQUIRED`；raw `fit_rows` → `FIT_ROWS_REQUIRE_ADMISSION`；未启动 verifier 的 `fit_credentials` → `ContractError` 且在基座 loader spy 计数为 0 时拒绝；以上 `output_dir` 均未创建 | 绝不拿 CPU fixture / 历史 R4.5.1 训练冒充本轮 `a190d0e` 实训。真实 GPU 小步（1.8B FP16 ≥2 步、7B NF4 ≥2 步、J 独立 4 步）全未跑 |
| **恢复** | **已执行（非训练工程运行真实断电级恢复 + 真实模型/J 快照与回执重载校验）** | **PASS（非训练恢复语义）**：① 06A 隔离子进程 CPU 工程 handler 在任务 `b` 硬杀（`kill_before_commit` + `half_write_task`）→ `INTERRUPTED`、孤儿半写文件存在、`a` 1 次 attempt；关闭整个 uvicorn TCP 服务与 `ApplicationService`，验证旧 socket 拒绝连接后同一 SQLite 全新开 `svc2` 与新 TCP server → `GET /runs/{id}` 仍 `INTERRUPTED` → HTTP `/actions` resume → `COMPLETE`；`a` 仍 1 次 attempt（未重跑）、`b` 为 `[(1,INTERRUPTED),(2,SUCCEEDED)]`、新 `job_id`、更高 `worker_generation`、孤儿产物不在已提交回执；09A `reconcile ok` 且事实含 `a@1 SUCCEEDED / b@1 INTERRUPTED / b@2 SUCCEEDED`。② HTTP 取消运行中 worker → `CANCELLED`，二次取消不改终态。③ 故障定位 `flaky` FAILED、`down` BLOCKED、无关 `keep` SUCCEEDED → HTTP retry 指定任务 → `COMPLETE`，产生 `FAILED` 与 `SUCCEEDED` 两个不同 `experience_id` 的不可变终态 Experience，`keep` 仍 1 条 Fact。④ 历史 checkpoint `load_checkpoint` 与 adapter `inspect_start_adapter` 在 `a190d0e` 下重载校验通过 | 恢复的是 CPU 工程运行（`native_training=false`），不是 GPU 训练 optimizer/RNG 精确续训。06C `train_native_hf` 的原生训练 checkpoint 精确恢复实步未执行（需真实 GPU 训练窗口）；外部 J `checkpoint.pt` 不能作 06C `resume_from` 已证 |
| **对比** | **已执行（真实模型纯 CPU 推理 → 08A stock HTTP 对比服务 + 浏览器持久化回执展示 + 历史 DF13 comparison）** | **PASS（对比流程与边界合同；无质量结论）**：真实 `hy-mt3-1.8b` 基座 vs 同一基座挂 J@3200 LoRA 在 4 条 `DEV_SELECTION` 候选行上生成，提交 stock `/evaluation/compare` → HTTP 200，严格分母一致（双向 `n=2`、`consistent_n=true`），`decision="RETAIN_BASELINE"`、`outcome="PENDING_REVIEW"`、`comparable=true`，`reasons=["COMET_NOT_MEASURED","HARD_CONSTRAINT_FAILED:min_completion_floor","NO_PROMOTABLE_CANDIDATE","SEMANTIC_PENDING_REVIEW"]`，`base` 未替换、`adoption="NOT_DETERMINED"`。UI 打开持久化回执显示 `RETAIN_BASELINE`、`real_comet=NOT_RUN`、`已从持久化回执读取/已持久化`。历史 DF13 `GET /runs/{id}/comparison` 在 `a190d0e` 服务上 200 且 `base_replaced=false`、`adoption_decision=ARCHIVE_ONLY_NO_BASE_REPLACEMENT` | 样本是 fixture 来源 DEV 候选行（n=2/向），`namespace="engineering_fixture"`、`contains_controlled_fixture_evidence=true`、`real_comet=NOT_RUN`、语义未审 → **不证明 J 或 base 的翻译质量更优，不作任何模型质量结论**。08A `real_comet` 在 stock HTTP 服务恒 NOT_RUN（未接 `comet_evaluator`） |
| **经验复用** | **已执行（真实 09A 账本 → 09B HTTP → 05B 模板 → 下一 05C 计划 + Chromium UI）** | **PASS（确定性离线 advisor 链路；含已知缺陷负例复现）**：两次不同 `run_id` 后 `learning_rate=0.002` 进入 `SUGGESTED`（单次仅 `UNKNOWN`、0 建议、1 假设），拒绝后抑制且 `facts_unchanged=true`，提取模板保存 05B r1，提取模板节点 `learning_rate=0.002` 进入下一 `plans/preview` 图节点（`next_plan_nodes_carry_extracted_learning_rate=true`、预检 `READY`、`autostart=false`）。UI `templates` 页真实点击建议/检索/提取模板，`tpl-10b-browser-{w}` 经 `GET /templates/{tid}` 核实已存为 r1，截图显示 `validate_template valid=true（非执行资格）`、`已保存模板 revision 1`、`Chat DraftRevision r2` | `real_llm="NOT_RUN"`、无外部 LLM 调用；09B 硬件正向快照为测试构造的 `CapabilitySnapshot` 元数据（非实测 GPU probe），且其 TTL 字段在首页后续读取中被判为 `STALE`（首页如实显示过期）；09B review `required` 仍未 PASS（见下） |

---

## 5. 真实 CPU 推理与 08A 对比数值明细（非训练、非质量证据）

- 加载：`load_native_hf_base(base18, dtype="float32", load_quantization="none", profile="1.8b", device="cpu")`，再 `PeftModel.from_pretrained(base, j_dir, is_trainable=False)`；模型加载墙钟（含缓存）见 `10B-asset-and-supplement-evidence.json`（约数十秒内，全部在 54 GiB 可用 RAM 内），进程峰值 RSS `VmHWM = 11,531,575,296` B（约 **10.74 GiB** 内存，**0 GPU**）。CPU 为 8 物理核 / 16 线程低功耗 Intel（@1.80GHz 标称）。
- 推理方式：`model.eval()`、`model.config.use_cache=True`、`torch.inference_mode()`，输入使用平台 `native_hf.encode_translation(tok, row, 512, False)` 的精确 prompt token ID，`max_new_tokens=24`、`do_sample=False`、`eos_token_id=120020`、`pad_token_id=120002`。
- 冻结核验：基座组先用 `with model.disable_adapter():`，之后两臂 LoRA 启用；**全部 448 个 LoRA 参数张量字节哈希（另加基座抽样张量）前后完全相等**，全程 `requires_grad=False`，adapter 文件目录 `dir_digest` 推理后不变。
  - **PEFT 陷阱实测（供 D1 冻结学生注意）**：在 `peft 0.21.2` 上，`with model.disable_adapter(): model.generate(...)` 退出上下文会把全部 **448** 个 LoRA 参数的 `requires_grad` 从 False 翻回 **True**（`training` 仍 False）。本次通过 `finally` 显式 `requires_grad_(False)` 并在 `inference_mode` 内执行，实测张量哈希未变、无梯度无更新；但若未来 D1 只用「`requires_grad` 全 False」作前置检查而在采错前调用过 `disable_adapter()`，需留意该副作用。
- 生成计时（每臂 4 行）：
  - base 臂总墙钟 **18.949 s**；逐行（tokens / EOS / wall_ms）：`my-zh` 7 tok EOS 2749.8ms（生成文本长度 11 字符，输出「会议将于下午三点开始。」类），`zh-my` 24 tok 未 EOS 7445.2ms（21 字符），另一 `my-zh` 5 tok EOS 1855.6ms，`zh-my` 24 tok 未 EOS 6898.1ms（18 字符、末字符截断呈现替换符）。详见 JSON `timing_detail`（仅含 `text_sha256`、长度与计数，不在归档 JSON 中保留文本正文）。
  - base+J 臂总墙钟 **19.712 s**；tokens 分别为 6（EOS）、24（非 EOS）、5（EOS）、24（非 EOS），输出与 base 在 2 行上不同（逐行 text sha256 不同）。
- 08A 评分摘要（chrF++ 字段取自 scorecard `directions[d]`，2 行/向极小样本，仅作流程核对）：
  - base 臂（`model_digest` 前缀 `93467e6ec8c6169a…`）：`my-zh chrfpp=73.45116035667573`，`zh-my chrfpp=0.0`（两条 zh-my 输出因 24 token 截断/不完整而句级/corpus 得分极低，且 `completion` 未达协议 `min_completion_floor>=1.0` 硬约束）。
  - base+J 臂（`model_digest` 前缀 `9a09f6517b07a454…`，摘要基础 `INSPECT_START_ADAPTER_DIR_DIGEST`）：`my-zh chrfpp=100.0`，`zh-my chrfpp=0.0`。
  - 决策 `RETAIN_BASELINE`（`PENDING_REVIEW`）完全合理且符合规则：COMET 未测、硬约束 `min_completion_floor` 未过、候选不可晋级、语义待审。**尽管某方向 chrF 数值看起来更高，平台没有按单一 chrF 或训练指标晋级候选**，且公开持久化 JSON 不含参考或输出正文（已做子串断言）。
- 08A 负例（真实 stock HTTP / 精确代码）：`request_key` 同键同载荷 `replayed=True` 不新增行、同键异载荷 400/409、跨项目读运行 404、FIT role 评测 400、`application` namespace 传客户端 `severe_labels` 400、`REFERENCE_SET_MISMATCH` 进入 `preflight_reasons`；holdout 路径拒绝在补齐「独立新 `request_key` + 同项目 `protocol`」后实测 **HTTP 400 `field_errors[0].code="FORBIDDEN_DATASET_PATH"`**（文件不存在即被拒绝，证明未读文件）。
  - 诚实勘误说明：`run2` 原报告 `negatives.holdout_path` 一条记录了 HTTP 409（原因是测试脚本复用了主请求的 `request_key`，先触发幂等冲突）；`run2` `dataset_commit_status=422` 一条是测试脚本在 `ImportCommitInput` 上多传了 `role` 键。两项均已在 `10B-asset-and-supplement-evidence.json` `corrected_harness_probes` 中补做独立修正复测并记录真实结果（分别为 400 `FORBIDDEN_DATASET_PATH` 与 200 导入成功 `data_admission=UNKNOWN`），不拿原测试脚本笔误当产品行为结论。

---

## 6. 逐项参数比对：提交值 vs 编译值 vs 运行解析/实收值

### 6.1 R41 `settings` → `parse_r41_hymt_settings` → `EffectiveConfig` → 06C loop 解析

R41 `r41.json` / `BUILTIN_R41_JSON` / `builtin_r41_template().metadata["settings"]` 三者 `settings` 字典一致；但 `template_from_r41`（`template_graph.py`）是另一构建函数，其 `metadata` 只有 `source_fixture_id` 和 `excluded`（**不含 `base:"J@3200"` 或 `settings`**）。

在 `device={"device_type":"cuda","compute_capability":[7,0]}`、`project_id="p10b"` 下对 `1.8b` 与 `7b` 逐项核对（`test_r6_10b_vertical_non_gpu.py` `test_01` 断言全过）：

| R41 `settings` 键（提交值） | `EffectiveConfig.parameters` 键与实际值 | 06C `resolve_hymt_params` 解析值 | 一致性 / 备注 |
|---|---|---|---|
| `rank=32` | `rank=32` | `rank=32` (int) | 一致 |
| `alpha=64` | `alpha=64` | `alpha=64` (int) | 一致 |
| `peak_lr=1e-5` | 映射为 `learning_rate=1e-5` | `learning_rate=1e-5` (float) | 键名映射，值一致 |
| `end_lr=1e-6` | `end_lr=1e-6` | `end_lr=1e-6` (float) | 一致（`schedule != constant` 才写入） |
| `steps=800` | 映射为 `max_steps=800` | `max_steps=800` | R41 长训预算本身不得直接跑（本任务只测改为 4 步的工程小步配置对象） |
| `warmup_steps=40` | `warmup_steps=40` | `warmup_steps=40`（要求 `< max_steps`） | 800 步下 5% 预热，与 J 外部 recipe `warmup_share=0.05` 比例一致 |
| `clip=1` | 映射为 `max_grad_norm=1` | `max_grad_norm=1.0` | 键名映射，数值一致（int→float 规范化） |
| `decay="cosine"` | 映射为 `lr_scheduler_type="cosine"` | `lr_scheduler_type="cosine"` | 键名映射一致 |
| `dtype="fp16"` | `dtype="float16"`，`config.model_loading.dtype="float16"` | `dtype="float16"` | 与 `model_loading` 交叉校验一致；磁盘权重 BF16 |
| `projections=7` | `targets="all"` | `target_modules` 展开为 7 个（q/k/v/o/gate/up/down） | 一致 |
| `per_direction_per_step=8` | `per_direction_per_step=8` 且 `gradient_accumulation_steps=16` | 二者均在，`2*pdir==accum` 强校验（不一致抛 `AMBIGUOUS_PARAMETER`） | 每步双向共抽 16 行（每向 8） |
| `loss_weights={"my-zh":0.25,"zh-my":0.75}` | 同值，`loss_weighting="mean_of_sentence_means"` | 同值 | 一致（方向加权在 native loop 内实现） |
| `seed=0` | `seed=0`（`type` 为 `int`，未因 0 假值丢失） | `seed=0` | 一致 |
| `dropout=0` / `weight_decay=0` | `0` / `0` | `0.0` / `0.0` | 一致 |
| `adapter="continue_J_weights_reset_optimizer"` | **不在 `parameters`，也不在 `non_training_parameters`** | 不在 `resolve_hymt_params` 内（运行 `train_native_hf` 由 `adapter_mode` 参数提供） | 仅在包装返回顶层 `parsed["adapter_mode"]`；若按 L3 06C 接口只把 `EffectiveConfig+StartRef` 传给 `train_native_hf` 而不另传 `adapter_mode`，该字段不会自动生效 |
| `snapshots=[400,800]` | **不在 `parameters`，`non_training_parameters={}`** | 不在 `resolve_hymt_params` 内 | 仅在包装返回顶层 `parsed["snapshot_steps"]=[400,800]`；`EffectiveConfig` 单独传递会丢失快照步数，必须另传 `snapshot_steps`（`make_dag_handler` 若接此路径只从自己的 `b.get("snapshot_steps")` 取，不从 R41 模板 settings 自动取） |

未出现在 `eff.parameters` 但 loop 有默认值的运行参数：`micro_batch_size=4`、`max_supervised_tokens_per_microbatch=512`、`minimum_free_gib=8`（1.8b）/ `12`（7b）。`_verify_runtime_consumption` 的 `actual_map` 只覆盖 `for k in eff.parameters` 的键，因此这两个微批参数依赖 loop 内部值而非 `eff.parameters` 对账（在 `native_hf` 自定义循环中二者一起使用，当前一致）。
7b profile 编译的 `EffectiveConfig.blockers` 额外含 `BITSANDBYTES_NF4_BACKEND_UNVERIFIED`、`NATIVE_4BIT_KERNEL_AND_BACKWARD_UNVERIFIED`、`HYMT_NATIVE_ROUTE_REQUIRES_ADMITTED_FIT_AND_WORKER_BINDING` 等——与实际 `native_hf` worker 尚未接入 stock service DAG 一致。

### 6.2 D1 / D2 模板参数 vs `mine_fit_errors` / `PreferenceTrainSpec`（含 `2575e1a` 复核）

| 项 | `a190d0e` 实测 | `2575e1a`（精确归档树）实测 | 剩余缺口（在 `a190d0e` 与 `2575e1a` 均需知悉） |
|---|---|---|---|
| D2 节点参数 | `template_from_r41` `budget_params["D2"]` 映射为 `{"effective_batch_size": 8, "preference_steps": 64}`；`compile_preference_spec("cpo", node_params)` 抛 `PreferenceTrainError code=UNKNOWN_PARAMETER`（`unknown=['preference_steps']`）。`parameter_preview` 对 `preference_steps` 标 `targets=[]`、`non_training_or_graph_param=True`、`runtime_consumed=False` | 精确 `2575e1a` 实测：`preference_steps=64` → `max_steps=64` 且 spec `digest` 与直接传 `max_steps=64` 完全相同；两键同值同时传 → 同 digest；`max_steps=32`+`preference_steps=64` → `AMBIGUOUS_PARAMETER`；`"64"` / `0` / `True` → 全部 `INVALID_PARAMETER`（`field=max_steps`）。我们的 `test_02` 在该树上通过 | **即使 alias 修复后**，D2 模板节点只提交 `effective_batch_size` 和步数（缺 `learning_rate`、`warmup_steps`、`lr_scheduler_type`、`max_length`、`beta`、`cpo_alpha` 等模板参数入口），这些会落入 `PreferenceTrainSpec` 默认：`learning_rate=5e-6`、`warmup_steps=4`、`lr_scheduler_type="linear"`（不同于 R41 SFT 的 cosine）、`max_length=256`（不同于 R41 SFT 的 512）、`beta=0.1`、`cpo_alpha=1.0`。另 D2 `rank=32, lora_alpha=64, target_modules=all` 默认与 J LoRA 配置匹配 |
| D2 设备与执行模式 | `PreferenceTrainSpec.__post_init__`：`device != "cpu"` 直接 `PreferenceTrainError code="CUDA_NOT_ADMITTED"`（`device="cuda"` 实测拒绝）；`compile_preference_spec` 不在 04B `TRAINING_BACKENDS`（无 `trl_preference`）；无 optimizer/RNG 精确 resume；`run_d2_comparison` 在调用进程内同步依次跑 SFT、CPO 两次 `train_preference` | 同样 `device="cpu"` 硬限制、无 `trl_preference`、无精确 resume、无 DAG handler | D2 在代码层不能跑 CUDA；也没有 07B GPU lease 子进程隔离与 `TrainReceipt`（06C 版）包装 |
| D1 参数与槽位 | `budget_params["D1"]` 键名 `max_fit_per_direction`（上限 1000）与 `target_pairs_per_direction`（默认 256）与 `mine_fit_errors` 形参名一致。但 `layouts["D1"]` 输入为 `{"selection":"C_select.decision","fit":"input.fit"}`，而 C0/C25/C50 也绑 `"fit":"input.fit"` | 同左 | 与 `builtin.py` `d1.separate_fit_only=True` / `dev_replay_forbidden=True` 存在输入槽位张力：若只给一个 `input.fit`，D1 需另行提供独立未用于 C 的 FIT 输入或显式 `c_fit_exclusions`，否则同源互斥会把候选全部排除（fail-closed 但无可用对）或误用 C 池。且 `mine_fit_errors` 必须传 Python `reviewer` callable 和 `registry`/准入资产，无法直接由 JSON DAG 参数实例化 |
| C 节点参数 | `j_params` 仅映射 `rank`、`learning_rate`、`max_steps` 三项（且 `max_steps` 默认来自 `steps=800`）；`template_from_r41` `parameters` 也只有 7 个键 | 同左 | alpha、warmup、end_lr、decay、loss_weights、pdir、seed、clip、projections、adapter、snapshots 不在 C 图节点 `parameters` 中，需后端从 EffectiveConfig/其他绑定取得，不能靠节点 `parameters` 核对 |

### 6.3 执行链与资源互斥接线核对（`a190d0e`）

1. **06A DAG 服务端只有 3 个白名单工程 handler**：`default_cpu_engineering_handlers()` = `{"engineering.cpu_scripted","engineering.merge","engineering.pass"}`；`service._06a_validate_handler_bindings` 强制只准这三个值（HTTP 传入其他 handler 名被拒，纯函数实测 `ValueError: handler_bindings only allow server CPU engineering handlers: native_hf.train`）。未绑定时 `_resolve_task_handler({"capability":"training.j_continue"}, handlers, {})` 返回 `(None, None)`，引擎走 `note_dag_task_wait(..., "NO_CPU_HANDLER", "no server CPU engineering handler bound; training/GPU not auto-started")` 把任务保持 `PENDING`（不会自动启动训练，但也意味着原生 R41 能力在 stock DAG 上不可执行）。
2. **stock `create_app` 无 06C native_hf / D1 / D2 DAG handler 注册，也无 `hymt.install` 路由挂载**：`create_app` 的 185 个路由中不含 `hymt` 原生 recipe 执行路由（`hymt.install` 是 opt-in 且 `api/__init__.py` 未调用）；`hymt.make_dag_handler` docstring 明确写「Coordinator serially registers ... in server handler tables」，但 `service.py` / `engine.py` 未注册（其 HTTP `handler_bindings` 也只允许 `engineering.*`）。因此 **HANDOFF 要求的「一条由浏览器真实启动的（真实训练）流程」在当前 `a190d0e` stock `create_app` + `App.tsx` 下结构上不可达**（不只是 V100 忙的问题）。
3. **`queue_idle_probe` 在 CUDA 子进程路径默认 None**：
   - `df13_cuda.native_hf_gpu_admission` 仅在 `queue_idle_probe is not None` 时调用并检查 `raw_q.get("idle") is True`（否则抛 `GPU_QUEUE_NOT_IDLE`）；`queue_idle_probe=None` 时不做外部研究队列空闲检查，只查显存下限与 NF4 依赖，返回 `queue_idle=None`。
   - `make_dag_handler` 的 CPU 分支把 `queue_idle_probe` 传给进程内 `execute_native_hf_attempt`；但 CUDA 子进程 `job_keys`（615–621 行）和 `hymt.py --job` CLI `allowed_job`（838–845 行）均不含 `queue_idle_probe`（callable 无法 JSON 序列化）。用 `launch_fn` 捕获（不启动子进程）实测：即便在 handler `bindings` 传入 `queue_idle_probe` lambda，捕获的 JSON `job` 中**无 `queue_idle_probe` 字段**（序列化 JSON 不报错，只丢了这个可调用对象），子进程 `execute_native_hf_attempt` 将收到默认 `queue_idle_probe=None`。
   - 07B `gpu_lease` 的 `DeviceLeaseManager` 自身会经 `nvidia-smi` 核对 GPU 进程、显存与 unit 身份（当前外部 14 GiB 进程在跑时 07B lease 进程/显存门会挡住外部 PID），但它看不到外部 `r42` 调度器「当前任务间隙但队列后面还有任务」的排队意图。协调者已安排 06C owner 改为「父进程只读 probe 并绑定回执、缺/忙拒绝、伪造 idle 不放行」，需在新提交复验。

---

## 7. 旧 DF13 与历史 1.8B / 7B 实跑审计（历史产物，非本轮新训）

> 以下全部是 **2026-12-24 的 R4.5.1 历史运行产物**（在 V100 磁盘上找到），本次只做**复制到隔离目录后的只读/重载校验与参数比对**（运行目录 `df13-state-final` 334MB 复制件，`final-smoke-*` 原目录只读），不计入 `a190d0e` 新训练次数。

### 7.1 历史 `final-smoke-1.8b` / `final-smoke-7b`（legacy #97 `hymt.py` 路线）与 R41/10B 目标参数对比

两者 `plan.json` 都 `state` 由 `status.json` 证实 `COMPLETE`（PID 1096996 / 1097738），`route` 分别为 `fp16-lora` / `nf4-double-fp16-qlora`，`scope="PILOT_ONLY"`，`pilot` 为本地候选目录（非正式准入 FIT），`semantic="UNVERIFIED"`、`adoption="NOT_DETERMINED"`、`holdout_read=false`。adapter 经 `inspect_start_adapter` 复核与 `training.json` 摘要一致。

| 参数 | 历史 1.8B / 7B smoke 提交与实际（`plan.parameters` + `adapter_config.json` 实测） | R41 / 10B 目标参数 | 差异结论 |
|---|---|---|---|
| `rank` / `alpha` | `16` / `32`（`adapter_config.r=16, lora_alpha=32`） | `32` / `64` | 历史 smoke 不是 R41 rank/alpha |
| `targets` / 投影数 | `attention`：仅 `q,k,v,o` **4** 个（adapter `target_modules` 实测 4 个） | `all` / **7** 投影 | 投影范围不同；可训练参数 1.8B 为 `6,815,744`、7B 为 `13,631,488`（非七投影规模） |
| `lr` | `5e-5` | `peak_lr=1e-5`、`end_lr=1e-6` | 不同 |
| `accumulation` / `per_direction` | `accumulation=4` | `per_direction_per_step=8` → `gradient_accumulation_steps=16` | 有效批量/方向抽样不同 |
| `seed` | `42` | `seed=0` | 不同 |
| `steps` | `2`（`training.json.steps=2`；监督 token 数 1.8B=107、7B=151，`unique_rows=8`） | R41 长训 800；10B/HANDOFF 工程小步要求 ≥2 步 | 步数符合「2 步 smoke」但不是 R41 配置、也不是 R6 06C `TrainReceipt` |
| `max_length` / `max_new_tokens` | `512` / `64` | SFT `max_length` 512（`parse_r41_hymt_settings` 默认） | max_length 同，decode 上限 64 |
| 实测 `minimum_free_gib` 与峰值显存 | `environment.json` 记空闲 `16,926,113,792` B（约 15.76 GiB，卡内空闲时测得），`minimum_free_gib` 8（1.8B）/12（7B）；`peak_bytes` 1.8B `3,794,039,808`（约 3.53 GiB）、7B `7,148,337,152`（约 6.66 GiB） | 1.8B FP16 / 7B NF4 在 V100 16GiB 的显存下限 | 历史证明空闲卡上这两条 legacy 路线能跑 2 步；**但不能外推 R6 06C 新集成路径已实测** |
| 结果 | 1.8B `M1` vs `M0` 在 DEV zh-my corpus chrF++ `44.66→57.32`（Δ+12.65），my-zh Δ0；7B `M1` 与 `M0` 在 DEV/RETENTION 的 `delta` 全为 `0.0`（输出 digest 相同，zh-my 有 `truncated=1`），`semantic=UNVERIFIED` | 无质量晋级 | 7B 2 步 greedy 输出零变化；小样本工程 smoke 数值不作质量结论 |

### 7.2 历史 DF13 native 运行 `9fad96a726df4a9fa52dbe953a9477c7`

- `submission.json`：`namespace="engineering_fixture"`、`admission_scope="DF13_CANDIDATE_FIXTURE_CONFIRMED"`、`native_training=true`（历史真实模型训练，但工程 fixture 数据）、`training_authorized=false`、`application_runnable=false`、`candidate_only=true`；`route="trl-peft-cuda-fp32-v1"`、`dtype="float32"`（不是 06C FP16 `hymt_hf`）。
- 提交 `build_kwargs`：`learning_rate=1e-4`、`max_steps=2`、`rank=8`（**未提交 `alpha`**）、`seed=42`、`max_length=128`、`max_new_tokens=256`。
- 实际重载（a190d0e `inspect_start_adapter` 对复制件两臂 `export/adapter` 实测）：
  - `reference_sft`：实际 `r=8`（与提交 rank 一致）、实际 **`lora_alpha=16`**（提交未给 alpha，落到默认 16）、**7 投影** 448 张量；`dir_digest=5c6da763...` 等于 stage `artifact_digest`。
  - `teacher_sft`：实际 `r=8`、`lora_alpha=16`、7 投影 448 张量；`dir_digest=21623b6e...` 等于 stage `artifact_digest`。
- 回执哈希链：`native-terminal-receipt-1.json` 的字节数与 sha256 与 `native-terminal-1.json` 完全相符；两臂 stage JSON 文件 sha256 与终态回执 `stages[].sha256` 完全相符；`load_checkpoint` 在 a190d0e 下通过，`manifest_digest=8098b2ba...` 与终态 `checkpoint_digest` 一致。
- **步数/token 汇总口径核对（重要）**：
  - `reference_sft`：`actual_updates=2`、`actual_tokens=59`（`updates=[1,2]`）；`teacher_sft`：`actual_updates=2`、`actual_tokens=80`（`updates=[1,2]`）。两臂合计 **`actual_updates=4`、`actual_tokens=139`**。
  - 运行级 `native-terminal-1.json` 写的是 **`step=2`、`supervised_tokens=80`**——它只是**最后一个阶段（teacher_sft）**的局部步数/token 数，不是整次 DF13 运行的累计更新数与累计监督 token 数。审计或经验聚合若直接读运行级 `step/supervised_tokens` 会少算一半更新和 59 个 token（06C `TrainReceipt` 有 `cumulative_supervised_tokens` 区分，历史 DF13 终态摘要无此字段区分）。
- 历史对比与 a190d0e 服务读取（复制 DB 上 `ApplicationService` + stock `create_app`）：
  - `GET /api/v1/workspace`、`/runs`、`/runs/{id}`、`/runs/{id}/comparison` 全部 **HTTP 200**，历史项目在列表中且原 `run_id` 可查到（09A 之前的库迁移到 a190d0e `StateStore` 在副本上可打开）。
  - `/comparison` 返回：`comparable=true`、`base_replaced=false`、`adoption_decision="ARCHIVE_ONLY_NO_BASE_REPLACEMENT"`、`adoption_status="ARCHIVED_NEGATIVE"`、`evaluation_status="EVALUATED"`、`artifact_status="MISSING_OR_CHANGED"`（复制件 `root` 路径与原绝对路径不同且受 `approved_roots`/归档链接校验影响，服务如实标产物链接状态，不伪造可用）。底层 `ledger.json` `development_gate.passed=false`，原因 `["CANDIDATE_OUTPUTS_INCOMPLETE","CORPUS_CHRFPP_NOT_IMPROVED","SEMANTIC_PENDING_REVIEW","SENTENCE_MEAN_NOT_IMPROVED"]`。平台保留了负向/未过门结论与基线，符合 L3「无达标候选保留基线」「旧未知不标成功」。

---

## 8. 09B 已知审查项在精确 `a190d0e` 上的实测探针（OBSERVED，不自签修复）

09B 第二轮独立复审记录（`75836da` 写入 `09B-retrieval-template-extraction.md`）为对 `C2=30f1e1d`：`CHANGES_REQUIRED (P0=0, P1=2, P2=6)`，摘要提到「默认跨领域降级与“无相似项”矛盾，提取幂等键漏绑 session/persist」等。我们在精确 `a190d0e` 代码上做了最小复现（结果全部为 OBSERVED 事实）：

1. **提取幂等键漏绑 `session_id` / `persist_chat`（最小隔离复现成立）**：
   - `a190d0e` `draft_from_run` 的 `logical_input` 仅含 `project_id, run_id, template_id, title, save_template, expected_revision, plan_id`（`experience_advisor.py` 约 1306–1311 行），**不含 `session_id` 与 `persist_chat`**。
   - 最小成对探针（`work/session_isolate_probe.json` 原文见补充 JSON）：对同一真实 run、`template_id="tpl-sess-iso"`、`title="session isolate"`、`persist_chat=True`、`save_template=True`、`expected_revision=0`、同一 `chat_request_key="10b-iso-sess-key-1"`，**仅改 `session_id`** 从 `"sess_iso_alpha"` 改为 `"sess_iso_beta"`：
     - A 请求 HTTP 200（首次建会话与模板 r1）；
     - B 请求 **HTTP 200，`replayed=true`**，返回的 **`chat.session_id = "sess_iso_alpha"`**（`requested_B_session_id="sess_iso_beta"`，`B_session_matches_request=false`）——B 静默拿到 A 会话的结果。
   - 另：非持久预览（`save_template=False, persist_chat=False`）即使传入表里已存在的显式 `chat_request_key` 也直接返回 200 `replayed=false`（`needs_persist=False` 分支不做已有 key 冲突检查）；而当同时改变了 `run_id` 或 `save_template` 等已入 `logical_input` 的字段时，持久分支会正确抛 HTTP **409 `REQUEST_KEY_CONFLICT`**（`detail.code="REQUEST_KEY_CONFLICT"`，`message="extraction idempotency key bound to different request"`）。
2. **默认跨领域降级仍形成 `SUGGESTED`（与「无相似项」提示口径张力成立）**：
   - 把已持久化目标的 `objective.domain` 改为 `"domain-not-in-facts-10b"`（其他语言/部署/模型条件不变），HTTP `POST /experience-advisor/advice` 200 返回：
     - `advice.state = "SUGGESTED"`，`suggestions` 1 条（`field="learning_rate"`、`value=0.002`、`state="SUGGESTED"`、**单条 suggestion 上 `domain_fallback=true`**）；
     - 顶层 `reason_codes` 同时含 `["MULTI_RUN_POSITIVE_VERIFIED", "OBJECTIVE_DOMAIN_FALLBACK", "COUNTEREXAMPLES_CITED"]`，`no_similar_experience=false`；
     - `recommendation_notice` 明确披露了「本次使用了明示的目标领域降级（domain_fallback）：目标领域无精确匹配，已降级到同模型/语言/部署兼容的其他领域事实，须人工核对领域差异」。
   - 评价：有明示降级披露（优于静默降级），但在目标领域 0 精确匹配时仍给出 `SUGGESTED` 且 `state` 晋级、`no_similar_experience=false`，与「无相似项明示/领域隔离」语义是否相容仍需 09B 独立复审裁定。

以上两条与协调者「09B 另行修复」分工一致：本次**未改 `experience_advisor.py` 或 `advisor_r6.py`**。

09C 上游状态：在 `a190d0e` 上 09C 复审有 `P1=1、P2=3`（`74387c6` 记录：无项目段 hash 规范化丢显式 `project` 而静默落到他项目、目标重读按钮未真正重读 objective 等）；分支后续 `ab2c973`（`fix(r6): preserve project links and objective reload`）针对该类问题提交，不在本次 `a190d0e` 验证绑定内。

---

## 9. 真实 Chromium 浏览器验证（官方 `App.tsx` 生产包 + stock `create_app`，1280/390）

### 9.1 方式与审计

- 在精确 `a190d0e` 隔离源树构建的 `dist` 挂载到 V100 上 stock `create_app(svc)` 的同一 FastAPI 实例；服务以 `CUDA_VISIBLE_DEVICES=""` 在 V100 `127.0.0.1` 运行，环境/GPU 探针替换为抛错哨兵（全程 **0 次**）。本地 Windows Playwright 经 SSH 本地端口转发访问，与浏览器同进程对 Python 只做了只读 `urllib` GET 交叉核对（不写状态）。
- 每个宽度各用独立 `browser.new_context(viewport=...)`（1280×900 与 390×844，非事后缩放），**未注册任何 `page.route` / mock**（`mock_policy.playwright_route_registered=false`）。
- 后端 state 是 `runtime-run2/state` 的全新隔离副本（含真实导入的 1.8B、7B、J adapter、已恢复运行、经验运行、拒绝记录和持久化 08A 回执），不影响已归档 `run2` 原库。
- 结果：**14/14 检查全部 PASS（`10B-browser-report.json` `state="PASS"`）**，两种宽度均 **0 pageerror、0 console error、0 非预期 HTTP 4xx（`http_4xx=[]`）、0 HTTP 5xx**，所有 `layout_samples` 实测 `scrollWidth == innerWidth`（1280 与 390 均无横向溢出）。

### 9.2 每宽度通过的 7 个步骤（共 14 项）与实测值

| 步骤 | 1280 实测 | 390 实测 | 截图（仓库相对路径，`docs/evidence/r6/` 下） |
|---|---|---|---|
| `home_initial_and_reload` | `无已采用模型`、`无达标候选保留基线`、`RETAIN_BASELINE`、`GPU 环境快照全部过期（STALE）` 均在；`目标领域` 编辑输入（`input[aria-label="目标领域"]`）经点击「编辑目标版本」打开且值为 `translation`；刷新后保持；首页 `/experience-advisor` 请求 = **0**；同时首页仍带 `修复中` 标签 | 同左（`innerWidth=390, scrollWidth=390`） | `10B-home-1280.png` / `10B-home-390.png` |
| `models_list_and_ui_preview_commit_import` | 初始模型列表计数 4 → UI 真实输入路径预览 `PREVIEW_READY` → 点击提交 HTTP 200 → URL 跳到该 `ModelRevision` 详情、`model-card-section` 可见，后端列表计数 5 | 初始 5 → 6（另一个全新模型目录，互不影响） | `10B-models-list-*.png`、`10B-model-import-detail-*.png` |
| `j_adapter_model_detail` | 打开 J adapter `ModelRevision` 详情，`card-model-id` 文本 `adapter`（源目录名），`clue-alert` 数为 0（未误标代码线索） | 同左 | `10B-j-adapter-detail-*.png` |
| `run_workbench_recovered_run_and_reload` | `RunWorkbench` 填 `runId` 点「加载 runId」→ `dag-run-state` 为 `run.state=COMPLETE`；`page.reload()` 后仍为 `run.state=COMPLETE`（即便 URL 不含 `runId` 参数）；有 `training_authorized=false` 非实训标识 | 同左 | `10B-run-recovery-*.png` |
| `independent_eval_persisted_comparison_ui` | 点「模型对照」打开 `IndependentEvaluationPanel`，点 `indep-open-run-{evaluation_id}` 打开持久化回执：`indep-decision-value` = `RETAIN_BASELINE`、`indep-real-comet-tag` = `real_comet=NOT_RUN`、`evaluation_id=ie-e09b425a4dc849dc91760b4b（已从持久化回执读取/已持久化）` | 同左 | `10B-independent-eval-*.png` |
| `experience_advisor_advice_search_extract_ui` | 在 `templates` 页点击「生成建议」得到 `09b-advice-state=UNKNOWN`（此前 `lr` 建议已被人工拒绝，符合预期）、`adoption=NOT_DETERMINED`、无错误 Alert；点击检索显示 `匹配 13 条 · 扫描 13 条 · 过滤排除 0 条 · 过期硬件 0 条`；填写真实 run ID 与新模板 ID 后点「提取脱敏模板草案」，后端核实 `tpl-10b-browser-1280` 已保存为 `revision=1`（截图同时显示 `validate_template valid=true`、`Chat DraftRevision r2`、已移除 `model_id` 字段提示） | 同左，`tpl-10b-browser-390` 已存 r1 | `10B-experience-advisor-*.png` |
| `network_and_page_error_audit` | `page_errors=0`、`http_5xx=0`、`http_4xx=0`、`console_errors=0` | 同左 | — |

**浏览器证实的产品展示断层**：`a190d0e` 首页经验入口全部禁用并显示「修复中 / 暂不可用」（如「经验检索与提取（09B 修复中，暂不可用）」，截图与 DOM 文本均证实），而同一服务的 `#/projects/{pid}/templates` 页面中 `ExperienceAdvisorPanel` 已挂载且建议/检索/提取/保存模板全部真实工作。属协调者已知「09C 展示」待修项。

---

## 10. 测试、回归与静态检查汇总

| 检查项（均在精确 `a190d0e` 归档树执行，除另标 `2575e1a` 外） | 实测结果 | 说明 |
|---|---|---|
| 新增 `tests/workflow/test_r6_10b_vertical_non_gpu.py` 在本地 Windows（无真实路径环境变量） | **6 PASS + 1 SKIP**（SKIP 仅为真实 J/基座路径环境变量未设），0 FAIL/ERROR | 全程零模型训练、零 GPU、零下载 |
| 同一测试文件在 V100 精确 `a190d0e` 源树并设 `XMODEL_10B_BASE_MODEL`、`XMODEL_10B_J_ADAPTER` | **7/7 PASS、0 SKIP、0 FAIL、0 ERROR**（16.064s，rc=0） | 真实 Hy-MT 1.8B + J 的 `StartRef` pin、`parent_step=3200`、错 rank `ADAPTER_CONFIG_MISMATCH`、错 base `WRONG_BASE`、外部 `checkpoint.pt` `resume_from` 拒绝且不留目录全实测 |
| 同一测试文件在精确 `2575e1a` 归档树（本地） | **通过**（6 PASS + 1 env SKIP；D2 alias 接受分支断言全过） | 验证 `2575e1a` 下 `preference_steps` alias 接受路径断言正确 |
| `2575e1a` D2 alias 专项脚本 | alias→`max_steps` 同 digest、相等双写同 digest、冲突 `AMBIGUOUS_PARAMETER`、字符串/0/bool 全 `INVALID_PARAMETER` | 独立于 `2575e1a` 自带测试的复算核对 |
| 精确 `a190d0e` `tsc --noEmit` 与 `vite build` | `tsc` **0 错误**；`vite build` **PASS**（约 17s） | 产物只在 `_tmp`，未改仓库 `apps/web/dist` |
| 精确 `a190d0e` 全量 TSX（`shell/*.test.tsx` + `integration/*.test.tsx`） | **300/300 PASS，0 fail，0 skip**（46.32s，rc=0） | 在隔离树 cwd 运行（`node_modules` 仅用 junction 指向既有只读依赖，未装包、未改锁文件） |
| 官方 `tests/run_full_suite.py` `discover_suite(root)` 兼容性 | 发现 **143 个测试文件、共 1433 个测试**（原 1426 + 本次新增 7），加载器正常加载新增文件且导入期零服务启动副作用 | 未跑 1433 全量（内含大量模型训练测试，遵守本任务忙时「不启动训练」约束） |
| 从 `discover_suite` 中选出的**非训练** Python 子集（`test_r6_10b_vertical_non_gpu` 7 + `test_r6_r41_boundary_replay` 14 + `test_r6_experience_advisor_api` 7 + `test_r6_experience_ledger` 41） | **运行 69 项：68 PASS + 1 既有环境 SKIP、0 failure、0 error、`wasSuccessful=True`** | 已预先 grep 确认这 4 个文件不调用 `train_native_hf`/`train_preference`/`train_cpu`/`fit_adapter` |
| 精确 Hy-MT 1.8B tokenizer 历史 SKIP 用例（`test_hymt.py` 仅 `test_real_hymt_tokenizer_when_configured` 单测，非整文件训练测试） | **PASS**（设 `XMODEL_EXT_HYMT_TOKENIZER` 指向真实 `hy-mt3-1.8b`，token 编码/EOS/掩码/模板前缀断言全过） | 只跑该单测，刻意不跑 `test_hymt.py` 中含训练调用的其他用例以守「不启动训练」 |
| `python docs/implementation/0.1.0/R6/check.py` | `PASS 34 tasks, 69 edges, 10 groups, 34 L3 cards, 12 R41 nodes, 4 boundaries, 2 joins`（rc=0） | 未修改任何 R6 规划/DAG 文件 |

---

## 11. 阻塞与未证明清单（逐项单列，不模拟替代）

| 编号 | 阻塞 / NOT_RUN / NOT_PROVEN 项 | 性质与精确原因 |
|---|---|---|
| B1 | **真实 GPU 训练：1.8B FP16 LoRA 小步、7B NF4 QLoRA 小步、J@3200 独立四步热启、连续对照、GPU OOM 保留与原生 optimizer/scheduler/RNG 精确断点续训、GPU 峰值显存/token 实收** | **NOT_RUN / BLOCKED**：① V100 外部研究队列（现为 `r42-queue-v2` `m64clip2` 训练，占 14 GiB、100% 峰值、调度器常驻）持续占用，硬约束禁止抢占/修改队列，忙时只准非 GPU 且不启动训练；② 正式准入 FIT 缺失（B2）；③ 06C 训练未接入 stock 06A DAG handler / `create_app`（B4）；④ 07B 外部队列意图在子进程 worker 链缺 `queue_idle_probe`（协调者正修）；⑤ `queue_idle_probe` 外当空闲时 `minimum_free_gib` 8/12 GiB 当前也不满足（free 仅 2.1–4.8 GiB） |
| B2 | **正式外部准入 FIT 与发行方凭证** | **BLOCKED**：无 `mt_corpus_v1_projection` provenance 的已登记 FIT（R44 10/10 实测拒绝）；`typed_partitions` 缺 `GROUP` 账本记录；启动 HMAC verifier 未在环境配置（无外部 authority 密钥与外部签发的 `credential`）。测试用自生成 HMAC 或 `allow_cpu_fixture` 均不能替代正式准入。另外 R41 `D1` 要求的「另批未用于 C 的 FIT」在输入槽位层未独立接线 |
| B3 | **06D 偏好 D2 GPU 与 D1 盲审真实性** | **BLOCKED / NOT_RUN**：`PreferenceTrainSpec` 硬拒 `device!="cpu"`；D2 无 DAG handler、无 04B `trl_preference`、无精确 resume；D1 `reviewer` 只支持同进程回调接口级盲审（`independent_human_certification=False`），没有认证人工盲审或独立进程盲审服务接入 |
| B4 | **浏览器 / stock service 启动真实训练** | **BLOCKED（结构缺口）**：stock `create_app` 无 06C native_hf handler 注册、未挂 `hymt.install`；06A HTTP `handler_bindings` 只允许 3 个 `engineering.*` handler。浏览器提交 05C 计划只能跑 CPU 工程 handler（如实标 `NOT_TRAINING_CPU_ENGINEERING`），不能启动 06C GPU worker |
| B5 | **06F 真实上游 LLaMA-Factory** | **BLOCKED / NOT_RUN**：所有已查本地与 V100 venv 无 `llamafactory`；按硬约束本任务未自行安装大运行时。06F 真实小模型结果导入仍为 NOT_RUN |
| B6 | **真实 Drive 往返** | **BLOCKED（授权）**：远端 `gdrive:` rclone 配置与 token 字段存在，但无用户对外传输授权（且只允许合成数据）。未上传/下载任何外部 Drive 文件 |
| B7 | **真实 Gemini 调用** | **BLOCKED（无凭据 + 禁付费 API）**：未发现 Gemini API key 或 OAuth 配置；硬约束禁付费 API。所有 Chat/advisor 均为本地确定性或 fixture，`real_llm="NOT_RUN"` |
| B8 | **真实本地 COMET 指标接入 08A** | **NOT_RUN**：V100 有 `comet` 包与 `wmt22-comet-da` 缓存，但 08A stock HTTP 服务未接 `comet_evaluator`；本报告 08A `real_comet="NOT_RUN"`，未把静态自报分数当本地 COMET 实测 |
| B9 | **许可证锁定与发布来源锁** | **PARTIAL**：导入锁定文件 sha256 与 `manifest_digest`（精确内容身份），但 Hy-MT 本地目录无 LICENSE 文件导致 `license=null`、`LICENSE_UNDECLARED` 仅 warning；本地路径导入 `commit` 字段不自动等于上游 HF commit（需外部 pins 交叉核验）。来源许可以及上游 revision 绑定要满足发布前要求仍需补齐 |
| B10 | **模型质量、移动实机可用、手工采纳、候选替换、部署、发布资格** | **NOT_PROVEN / 未执行**：DEV 候选行样本极小且 fixture 来源、COMET/语义未审；E1 正式 DEV_SELECTION 复核与 seed 复验、E2 FP16 合并与 Q4 独立回归（L3 08B）未在本次执行；手机实机（L3 08B「无实机不宣称手机可用」）未验证；无 `model_replaced`、无手工采纳 |
| B11 | **上游与 10B 独立审查 Gate** | **OPEN**：09B `review: required` 在 `a190d0e` 二审 `CHANGES_REQUIRED`（且本次最小复现证实 session 漏绑与领域降级行为）；09C 在 `a190d0e` 复审有 `P1=1/P2=3`；06C/06D/06F 的 required review 虽对各自历史代码 PASS，但各自明确写明设备/上游 NOT_RUN 不关闭；**10B 自身 `review: required` 未执行**（Builder 证据不自签独立 PASS）。`09B-review-fix-evidence.md` 自标「Builder 证据不构成独立 Review PASS」，同理本文件也**不构成独立 Review PASS 或 Gate PASS** |

---

## 12. 交付文件清单（全部新增、未提交、未改 `src/`）

| 路径（仓库相对） | 类型 | 内容 |
|---|---|---|
| `tests/workflow/test_r6_10b_vertical_non_gpu.py` | 新增测试（unittest） | 7 项非 GPU/非训练测试（R41 参数逐项核对、D2 参数/后端边界、GPU preflight 门禁与 FIT loader spy、engine 白名单与 CUDA job 捕获、HTTP 导入正反例、未准入 FIT 盲审零调用、环境门控真实 Hy-MT J pin 与外部 checkpoint resume 拒绝） |
| `tests/ui/integration/r6_10b_vertical_runtime.py` | 新增真实服务运行时验证脚本 | 真 uvicorn loopback TCP + `httpx trust_env=False` 跑 7 阶段（导入/FIT、J pin/参数 preflight、handler 边界、断电恢复+TCP 重启、09A/09B 经验到下一模板、08A 对比、历史 DF13 审计），支持 `--keep-serving` 与 `--dist` 供浏览器复用；产出脱敏 JSON |
| `tests/ui/integration/r6_10b_browser.py` | 新增真实 Chromium 验证脚本 | 连接已在运行的 stock `create_app` 服务（本轮为经 SSH 隧道连 V100 真实资产库副本），在独立 1280/390 context 中零 mock 驱动首页、UI 导入、J 详情、恢复运行、持久化对比、09B 面板并归档截图 sha256 |
| `docs/evidence/r6/10B-vertical-acceptance.md` | 本文档 | 完整证据、参数比对、阻塞与复跑说明 |
| `docs/evidence/r6/10B-runtime-report.json` | 脱敏 JSON 报告 | `run2` 7 阶段全 PASS 的脱敏回执细节、`source_sha256` 与精确归档树一致性核对、探针 0 次证据 |
| `docs/evidence/r6/10B-browser-report.json` | 脱敏 JSON 报告 | Chromium 14/14 检查详情、0 4xx/5xx/console/page error、布局尺寸与截图 sha256 索引 |
| `docs/evidence/r6/10B-asset-and-supplement-evidence.json` | 脱敏 JSON 证据包 | 18/18 上游 pins、身份/摘要三方对比、非文本 CPU 推理计时与 token/哈希摘要、09B 提取 session 隔离复现、领域降级探针、修正后的 08A holdout 路径与数据集 commit 验证、回归计数、V100 时间线与收尾未触碰队列证据 |
| `docs/evidence/r6/10B-*.png`（14 张） | 脱敏浏览器截图 | `home`、`models-list`、`model-import-detail`、`j-adapter-detail`、`run-recovery`、`independent-eval`、`experience-advisor` 各 1280/390 一张；内容已人工抽查看过，无凭据/密钥，截图文件名与 JSON 索引一致 |

未提交声明：上述文件在共享工作树中均为未跟踪新文件（`??`），未执行 `git add` / `git commit` / `git push`。共享工作树中其他 `M` 状态文件均为并行 agent 的改动，本任务未修改或回退它们。

---

## 13. 可复跑命令

以下命令都遵守非 GPU / 不训练边界（除了明确标注「需空闲 V100 + 授权 + 准入 FIT 后才可在未来执行」的子集，本任务未运行它们）。

### 13.1 精确导出 `a190d0e`（或指定新 SHA）隔离源树

```bash
cd /d/xDev/xModel-Ext/xModel-Ext-i106-r6-k3
git rev-parse a190d0e0fb274f8440b07761d987426a81550bbe^{tree}
# 本地隔离目录（避免共享工作树并行未提交改动干扰）：
python - <<'PY'
import io, subprocess, tarfile
from pathlib import Path
sha = "a190d0e0fb274f8440b07761d987426a81550bbe"
dest = Path(r"D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10b-repro-tree")
dest.mkdir(parents=True, exist_ok=True)
raw = subprocess.check_output(["git", "archive", "--format=tar", sha])
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
    tf.extractall(dest, filter="data")
print(dest)
PY
```

### 13.2 本地非训练工作流测试（本地 `.venv`）

```bash
TREE=/d/xDev/_tmp/xModel-Ext-i106-r6-k3/10b-repro-tree
# 把本任务新增的 3 个脚本/测试复制到该树对应 tests/ 路径（未提交文件不会出现在旧 git archive 内）
mkdir -p "$TREE/tests/workflow" "$TREE/tests/ui/integration"
cp /d/xDev/xModel-Ext/xModel-Ext-i106-r6-k3/tests/workflow/test_r6_10b_vertical_non_gpu.py "$TREE/tests/workflow/"
cp /d/xDev/xModel-Ext/xModel-Ext-i106-r6-k3/tests/ui/integration/r6_10b_vertical_runtime.py "$TREE/tests/ui/integration/"
cp /d/xDev/xModel-Ext/xModel-Ext-i106-r6-k3/tests/ui/integration/r6_10b_browser.py "$TREE/tests/ui/integration/"

cd "$TREE"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  /d/xDev/xModel-Ext/xModel-Ext-i106-r6-k3/.venv/Scripts/python.exe -m unittest tests.workflow.test_r6_10b_vertical_non_gpu -v
# 预期：6 PASS + 1 env SKIP（不设真实路径环境变量时）

# 非 GPU 运行时全流程冒烟（本地 tiny 模型 + 合成非模型预测，真 TCP 重启恢复 + 09B/08A）：
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  /d/xDev/xModel-Ext/xModel-Ext-i106-r6-k3/.venv/Scripts/python.exe \
  tests/ui/integration/r6_10b_vertical_runtime.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/10b-repro-runtime \
  --evidence-json D:/xDev/_tmp/xModel-Ext-i106-r6-k3/10b-repro-runtime-report.json \
  --context-json D:/xDev/_tmp/xModel-Ext-i106-r6-k3/10b-repro-context.json
# 预期：7 阶段 PASS，RUNTIME_REPORT_STATE PASS（rc=0）
```

### 13.3 V100 精确归档源树 + 真实资产非 GPU 测试与运行时（V100 忙时可跑）

本轮已准备好在 V100 `/home/cc/tmp/xmodel-r6-10b-a190d0e/` 下的：
- `src-tree/`（`a190d0e` 精确 `git archive` 提取，已加入上述 3 个本任务测试文件）
- `dist/`（精确 `a190d0e` Vite 生产包，与本地 sha256 一致）
- `v100_asset_and_cpu_infer.py`（含早期断言 bug 的旧版，勿整跑；正式 CPU 推理用下方 `v100_cpu_infer_only.py`）
- `v100_cpu_infer_only.py`（纯 CPU 推理、全 448 LoRA 哈希与 `requires_grad` 守护，生成 `work/cpu_predictions.json` 与 `work/tokenizer_digest_matrix.json`）
- `v100_supplement.py`、`v100_session_probe.py`（补充探针脚本，均只读源资产、写隔离复制 DB）

复跑单元与运行时（用全新 `--work` 路径避免 `OUTPUT_EXISTS`/旧库冲突）：

```bash
ssh cc@192.168.100.200 '
cd /home/cc/tmp/xmodel-r6-10b-a190d0e/src-tree && \
PYTHONPATH=src XMODEL_10B_BASE_MODEL=/home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b \
XMODEL_10B_J_ADAPTER=/home/cc/.cache/mt-pruning/hij-18b-20261224/J/train/adapter \
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMP=/home/cc/tmp/xmodel-r6-10b-a190d0e/test-tmp \
/home/cc/venvs/xmodel-ext-v010-volta/bin/python -m unittest tests.workflow.test_r6_10b_vertical_non_gpu -v

# 若需重生成 CPU 推理预测（纯 CPU 非训练）：
PYTHONPATH=/home/cc/tmp/xmodel-r6-10b-a190d0e/src-tree/src CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/home/cc/venvs/xmodel-ext-v010-volta/bin/python -u /home/cc/tmp/xmodel-r6-10b-a190d0e/v100_cpu_infer_only.py

# 完整真实资产运行时（新 work 路径）：
PYTHONPATH=src CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/home/cc/venvs/xmodel-ext-v010-volta/bin/python -u tests/ui/integration/r6_10b_vertical_runtime.py \
  --work /home/cc/tmp/xmodel-r6-10b-a190d0e/runtime-repro \
  --dist /home/cc/tmp/xmodel-r6-10b-a190d0e/dist \
  --evidence-json /home/cc/tmp/xmodel-r6-10b-a190d0e/work/runtime-repro-report.json \
  --context-json /home/cc/tmp/xmodel-r6-10b-a190d0e/work/runtime-repro-context.json \
  --base-model /home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b \
  --model-7b /home/cc/.cache/mt-pruning/r39-r1-hf/hy-mt3-7b \
  --model-manifest /home/cc/.cache/mt-pruning/r39-r1-hf/manifest.json \
  --j-adapter /home/cc/.cache/mt-pruning/hij-18b-20261224/J/train/adapter \
  --r44-db /home/cc/tmp/xmodel-r44-live-state/dataset-registry.sqlite3 \
  --predictions-json /home/cc/tmp/xmodel-r6-10b-a190d0e/work/cpu_predictions.json \
  --historical-df13-run /home/cc/tmp/xmodel-r451-p1-validation/df13-state-final/runs/9fad96a726df4a9fa52dbe953a9477c7
'
```

### 13.4 浏览器复跑（需先起一个常驻服务进程）

1. 在 V100 用 `/home/cc/tmp/xmodel-r6-10b-a190d0e/browser_serve.py` 或同模式 `uvicorn` 命令启动服务（**保持 SSH 会话常驻**，否则 systemd 会话回收可能结束后台进程；脚本内含 `browser_serve.py` 路径，注意先清理旧的 `browser_serve.py` 进程避免端口 18765 冲突）：
```bash
# 本地保持连接的前台 ssh（可放独立终端/后台任务，结束后 Ctrl-C）：
ssh -n cc@192.168.100.200 'exec env PYTHONPATH=/home/cc/tmp/xmodel-r6-10b-a190d0e/src-tree/src:/home/cc/tmp/xmodel-r6-10b-a190d0e/src-tree/tests/ui/integration CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/cc/venvs/xmodel-ext-v010-volta/bin/python -u /home/cc/tmp/xmodel-r6-10b-a190d0e/browser_serve.py'
```
2. 本地另一条终端保持转发并运行浏览器脚本：
```bash
ssh -N -L 18765:127.0.0.1:18765 cc@192.168.100.200 &
TUNNEL_PID=$!
cd /d/xDev/xModel-Ext/xModel-Ext-i106-r6-k3
.venv/Scripts/python.exe tests/ui/integration/r6_10b_browser.py \
  --base-url http://127.0.0.1:18765 \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/10b-browser-repro
kill $TUNNEL_PID
# 最后通过单独 ssh 对精确 browser_serve.py PID 发 SIGTERM 清理远端服务
```
预期：`BROWSER_REPORT_WRITTEN PASS checks=14/14`。注意若要对同一 `--work` 再次重跑全新计数断言，需重新生成 `browser-isolated/state` 副本（`browser_serve.py` 启动时会自动从 `runtime-run2/state` 重建）。

### 13.5 精确 `2575e1a` D2 alias 复跑

在导出的 `2575e1a` 归档树上把本任务 `test_r6_10b_vertical_non_gpu.py` 放到 `tests/workflow/` 后运行 13.2 的 `unittest` 命令（实测通过），另可直接调 `compile_preference_spec("cpo", {"effective_batch_size": 8, "preference_steps": 64})` 复核 §6.2 断言。

---

## 14. 在新 SHA（协调者修复合入后）必须重跑的子集

协调者/各 owner 正在修：tokenizer 摘要统一/桥接、stock handler 与 06C/09B/09C 接线、D1/D2 参数与后端、R41 参数与模板 metadata、`queue_idle_probe` 子进程门禁、09B 二审 P1/P2、09C 复审 P1/P2。建议在新候选精确 SHA 上按下面优先级重跑（全部先确认外部 V100 队列与授权状态）：

| 优先级 | 必跑子集 | 触发重跑原因 / 通过判据 |
|---|---|---|
| P0（非 GPU，先跑） | 本任务 `tests/workflow/test_r6_10b_vertical_non_gpu.py`（更新预期为新行为的断言）+ 新的跨 05C/06C `StartRef` 端到端 preflight 用例 | **tokenizer_digest 算法已改或桥接**：验证 05C 默认模型卡/计划 `tokenizer_digest` 与 06C `_preflight_native_hf` 一致（或明确桥接绑定通过），错值仍拒绝；R41 `adapter`/`snapshots` 若移入 `EffectiveConfig` 或非训练参数，更新 `test_01` 断言 |
| P0（非 GPU） | 子进程 `queue_idle_probe` 新门禁专项 + 本任务 `test_04` job 捕获检查 | **06C `queue_idle_probe` 修复提交后**：验证父进程只读 probe 结果/摘要绑定进子进程 job 与回执；缺 probe、队列忙、`idle=False`、调用方伪造 `idle=True` 参数注入均 fail-closed 且 `output_dir` 不建、子进程不起 |
| P0（非 GPU） | D1/D2 与 stock handler 接线测试：05C preview/pin/confirm/HOLD/dispatch（先 HOLD 不自动跑）→ handler 注册表 → 输入/输出端口与回执映射 | **stock handler / D1/D2 / R41 模板参数修复后**：验证 `training.j_continue` / `data.mine_fit_errors` / `training.preference_pair` 不再依赖客户端 `engineering.*` 映射就能由服务端绑定受控 handler；验证 D2 不再 `UNKNOWN_PARAMETER`，提交 `max_steps`/lr/warmup/max_length 等被显式消费而非落默认；验证 D1 槽位绑定独立 FIT 与 `c_fit_exclusions` |
| P0（非 GPU） | 09B 独立复审探针 + `tests/api/test_r6_experience_advisor_api.py`、`tests/contracts/test_r6_experience_advisor.py` + 本任务 `phase_experience_reuse` 与 `v100_session_probe.py` | **09B 修复后**：最小 session 隔离探针必须不再出现「请求 `sess_iso_beta` 却返回 `sess_iso_alpha` 的 Chat 且 `replayed=true`」（要么同会话幂等回放，要么跨 session 409 `REQUEST_KEY_CONFLICT`）；领域降级与 `no_similar_experience` / `state` 语义一致；再过 09B `review: required` 独立复审 |
| P1（非 GPU） | 09C tsx 全量 + `r6_09c_browser.py` / `r6_09c_review_browser.py`（不写归档覆盖他人证据，传独立 `--work`）+ 本任务 `tests/ui/integration/r6_10b_browser.py` | **09C 修复（`ab2c973` 及后续）后**：验证无项目段 hash 保留显式 `project` 或拒绝歧义、目标重读按钮真重读；首页经验入口与 `templates` 页 09B 实际可用状态一致（不再错误显示「修复中」），或保持与 review 裁定一致的明示状态 |
| P1（非 GPU） | `tsc --noEmit`、`npm --prefix apps/web test`、`npm --prefix apps/web run build`、官方 `tests/run_full_suite.py`（在非训练阶段按协调者统一窗口跑全量） | 候选精确 SHA 变化后的常规门禁；需绑定精确 commit/tree 而非共享脏工作树 |
| P2（需授权与空闲窗口的 **真实 GPU**） | ① Hy-MT3 1.8B FP16 LoRA ≥2 步（经 xModel-Ext 06C / stock 集成路径，非外部 MT-Pruning 脚本）；② Hy-MT3 7B NF4 QLoRA ≥2 步；③ J@3200 独立四步热启（重置优化器）+ J 连续对照与零更新对照；④ 一段 06C 原生 checkpoint 精确断点恢复实步（先跑前段暂停产生原生 `manifest.json` 快照，再 `resume_from` 后段，核对 optimizer/scheduler/RNG/sampler/游标恢复与连续对照）；⑤ 一条**由真实浏览器 UI 启动**的受控小步训练并回读 `TrainReceipt`/`Adapter`/`consumption_verified` | 必须先满足：V100 外部队列经授权窗口/调度机制确认可分配（不抢占）；拿到正式 `mt_corpus_v1_projection` FIT + 外部 authority HMAC credential；`queue_idle_probe` 父进程门禁修复 PASS；06C 经 stock service/DAG 接入；`queue_idle` 回执与 07B lease 落证据。判据含 `effective_config` 提交值 vs `consumption` 回执逐项一致、`dtype=float16`/`load_quantization` 实收一致（1.8b `none`、7b `nf4`）、`peak_allocated_bytes` 实测、EOS/掩码与 token 对账、adapter 重载 `Adapter.verify()` 通过 |
| P3（真实数据准入与后续环节，需各自授权/环境） | D1 另行准入独立 FIT 采错 + 盲审（明确人工/reader 来源限制）→ D2 06D 在允许的 device 后端跑最小预算对照（若 GPU 需先解除 `CUDA_NOT_ADMITTED` 并实现 GPU 后端）→ E1 `DEV_SELECTION` 冻结协议评价（绝不访问 holdout/Test/`INDEPENDENT_EVAL` 明文）→ E2 合并与 Q4 重载回归；真实 Drive（仅合成数据 + 用户显式授权隔离目录）与 Gemini（仅用户授权的非付费/已授权渠道）往返 | 这些环节在 `a190d0e` 本任务中全部 NOT_RUN/BLOCKED，新 SHA 若只修非 GPU 代码也不自动解锁它们；各自需要授权、凭据与环境解锁后独立验收 |
| 独立 Review（`review: required`） | 10B 及修复触及的 required 节点（09B 等）在新精确候选 commit/tree 上由**独立上下文**复验 | Builder 自测（含本文件与任何新复跑结果）一律不构成独立 Review PASS；不能因非 GPU 部分通过就把 10B 整体标 PASS |

---

## 15. 保留现场说明

- 本地共享工作树：只新增上述 §12 未跟踪文件，未改 `src/`、未改他人未提交文件、未提交 git。临时目录（`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\10b-*` 与 `10b-exact-tree*`）保留供复核，按 `_tmp` 规则清理即可。
- V100 `/home/cc/tmp/xmodel-r6-10b-a190d0e/`：保留精确 `src-tree`（含本任务 3 个测试文件）、`dist`、脱敏/原始测试日志与 JSON、`runtime-run2/state`（未跑浏览器的干净原库）、推理/单元/运行时脚本，供协调者直接复核。我们启动的常驻服务器与 SSH 隧道已全部停止（`pids_remaining=[]`、`port_18765_still_listening=false`）。原有 `r42-queue-v2` 研究队列与 8765 端口 R4.5.1 服务未做任何改动，保持其原运行状态。
