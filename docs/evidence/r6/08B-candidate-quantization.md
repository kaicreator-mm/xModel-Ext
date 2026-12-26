# R6 08B 候选登记、合并与量化 — 实现与验证证据

状态：`IMPLEMENTED_AND_CPU_BROWSER_VERIFIED`；绑定 `9531731090452101ddfd71f93fd8777d3eaffe6e` 的安全修复独立复审 **P0=0、P2=0，批准合并**。首轮 P1 正式入口挂载由统一集成任务闭环，真实设备/模型质量资格仍为 NOT_RUN。
任务卡：`docs/implementation/0.1.0/R6/L3.md` §08B；接口 `candidate + transform -> ModelRevision + Lineage`
Git 操作：实现方未自行提交，协调者统一提交；证据绑定精确源文件 SHA-256，见 §4 与 `08B-engineering-summary.json`。

## 1. 范围与文件清单

本次会话实际写入的文件（全部位于允许范围：`models/registry`、`workflow/selection.py`、`apps/web/src/models`、onednn 量化兼容修复及关联 tests/evidence）：

### 后端与既有文件修改（最小增量）

|文件|变更|
|---|---|
|`src/xmodel_ext/models/registry/candidates.py`（新增）|`CandidateModelService`（Adapter 登记、合并等价验证、FP16/Q8/Q4 派生、双重独立重载再测、预声明退化门、单事务原子发布不可变 `ModelRevision` + 侧表元数据/账本、08B `Lineage` + 02B `ModelDetail`、分离的 `trial`/`adopt`/`export_candidate` 与受控下载）；`create_candidate_router`（可挂载 FastAPI `APIRouter` 工厂）；`new_process` 子进程重载入口 `python -m xmodel_ext.models.registry.candidates --candidate-trial ...`|
|`src/xmodel_ext/workflow/selection.py`（追加 29 行，0 删除）|追加 `get_candidate_service` 与 `run_candidate_transform`（`candidate+transform` 入口，返回 `CandidateTransformResult`：`.revision` / `.lineage` / `.revisions` / `.receipt`，可直接解包 `rev, lin = result`）。原 `evaluate_fixture_candidates` 0 改动|
|`src/xmodel_ext/adapters/quantization/engine.py`|新增 `is_x86_quant_engine(engine)`；`require_x86_quant_engine` 复用之，明确 `x86`/`onednn` 为同一 x86 族后端别名（见 §3）|
|`src/xmodel_ext/adapters/quantization/ptq.py`|导出 `quantization.json` 记录真实 `engine`、`engine_family="x86"`、`method="dynamic_int8_ptq"`，返回回执带 `engine`；`reload_int8_cpu` 改为接受 `meta["engine"] in {"x86","onednn"}` 且当前运行时引擎属于同族，兼容历史固定写 `"x86"` 的导出在仅暴露 `onednn` 机器上的重载，并仍拒绝 `qnnpack` 等非本族引擎|
|`src/xmodel_ext/adapters/quantization/advanced.py`|QAT 回执新增 `"engine": engine`（记录实际执行引擎），其余逻辑不变|

### 前端与测试 / 证据文件

|文件|说明|
|---|---|
|`apps/web/src/models/candidateTypes.ts`（新增）|08B TS 契约与 `CandidateModelsClient`|
|`apps/web/src/models/candidateModel.ts`（新增）|严格解析器（嵌入 02B `parseModelDetail`/`parseModelRef`）、三动作可用性、失败回执摘要 `failureViewFromReceipt`|
|`apps/web/src/models/candidateClient.ts`（新增）|`createCandidateModelsHttpClient` + `CandidateApiError`（保留结构化 `code`/`receipt`/`details`/`replayed`）|
|`apps/web/src/models/CandidateModelsPanel.tsx`（新增）|正式 React+AntD 组件 `CandidateModelsPanel`、纯展示 `CandidateDetailSections` / `CandidateFailureAlert`、请求构造器 `buildCandidateTransformRequest`|
|`apps/web/src/models/index.ts`（仅追加 re-export）|0 行删除，追加 55 行导出 08B 类型/解析器/client/组件|
|`apps/web/src/models/CANDIDATE_MOUNT.md`（新增）|后端 router 挂载、前端 `ModelsPage` / 独立 props 挂载说明、错误码与路由表|
|`tests/models/registry/fixtures/r6_08b_web_fixtures.json`（新增）|真实 Python `CandidateModelService` 输出（保留原 `path` 字符串使所有 canonical digest 自校验成立）|
|`tests/models/registry/r6_08b_engineering_probe.py`（新增，非 `test_*` 收集）|真实 tiny CPU 工程量化/重载与 SOURCE_MAP 四域探针脚本|
|`tests/adapters/test_r6_onednn_compat.py`（新增，2 tests）|onednn QAT 回执引擎与跨 `x86`/`onednn` 别名重载、`qnnpack` 拒绝（自包含夹具）|
|`tests/models/registry/test_r6_08b_candidates.py`（新增，22 tests）|缺父、错基模/跨项目/digest 钉、合并不等价、Q4 退化原子回滚、重名/`request_key` 幂等与冲突、holdout/权限声明拒绝、FP16/Q8/Q4 正例全链、三动作分离、不可变触发器/环防护、独立 `QUANTIZE`、FastAPI router + 受控下载|
|`tests/models/registry/test_r6_08b_web_fixture.py`（新增，4 tests）|共享 fixture 的 Python canonical digest / `ModelRevision` / 三动作分离事实校验（仅读仓内 fixture，跨机器可跑）|
|`tests/workflow/test_r6_selection_08b.py`（新增，2 tests）|`workflow/selection.py` 入口与授权/三动作分离（自包含夹具）|
|`tests/ui/integration/r6-candidate-models.test.tsx`（新增，9 tests）|严格解析器反例、三动作独立 enablement、失败回执无补零、请求构造、纯展示组件逐 checkbox disabled 状态渲染、mock fetch 仅作 HTTP 包络测试替身（明确标注）|
|`tests/ui/integration/r6_08b_browser.py`（新增）|真实 Chromium 1280/390 旅程脚本（临时目录 Vite 打包正式组件，真实 `create_app(svc)` + `include_router`）|
|`docs/evidence/r6/08B-engineering-summary.json`（新增）|脱敏工程探针汇总（`<WORK>` 相对路径），自包含 `report_digest`|
|`docs/evidence/r6/08B-browser-report.json`（新增）|脱敏浏览器回执摘要（含 PNG sha256、临时完整报告路径与原始 `report_digest`），自包含 `report_digest`|

### 未修改与共享工位声明

- 本代理**从未写入**：`RunWorkbench.tsx`、`api.ts`、`service.py`、`api/__init__.py`、`workflow/state.py`、`contracts/experience.py`（experience/state 全部）、`evaluation/`（含 08A 的 `directional.py`/`data_evolution.py`/`independent.py`/`QualityPanel.tsx`）、06C/06F/06D 文件、`App.tsx`、`ToolWorkspace.tsx`、`ModelsPage.tsx`、`models/lineage.py`、`models/registry/__init__.py`、`models/registry/artifacts.py`。
- 共享工位 `git status` 中上述部分文件存在其他并发代理（FIT、08A、10D、06D/06E 等）的修改或未跟踪文件；`git diff --stat` 核验本代理修改的 5 个已跟踪文件合计 `106 insertions(+), 9 deletions(-)`（`index.ts` +55/-0、`selection.py` +29/-0、量化三文件净增其余行）。
- 临时产物（模型权重目录、SQLite 状态库、staging、Vite `mount-dist`、下载文件、浏览器截图与原始 JSON）**全部**位于 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-*`。
- `apps/web/dist` 未被覆盖：全量 `vite build` 使用 `--outDir D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-official-dist`，构建前后 `apps/web/dist` 全部文件的 `路径+大小+mtime` 清单 diff 为空（字节与修改时间均未变）。

## 2. 已核读的依赖与设计对齐

- **L3 08B / L2**：`candidate+transform→ModelRevision+Lineage`；登记 Adapter，验证合并后派生 FP16、Q8、Q4，重载再测；试用、手工采纳、导出分离；异常保留基座，无实机不宣称手机可用。L2「ModelRevision 区分基础权重、Adapter、合并、量化、剪枝和 checkpoint，边记录父版本、变换和产出任务，禁止环」「版本行只增不改，当前指针用 expected_revision 条件更新」「所有引用包含 project_id、kind、id、revision、digest」「失败只入事实，不自动晋级」。
- **02A `ModelImportRegistry` / `ModelRevision`**：直接复用其 `model-imports.sqlite3` 中 `model_revisions`（自带 `BEFORE UPDATE`/`BEFORE DELETE` 不可变触发器）、`model_current` 与 `ModelRevision` 类，使 02A 现有 `list_models` / `get_model` / `verify_model` 及现有 HTTP `GET /api/v1/projects/{pid}/models` 无需任何修改即可读出 08B 派生版本（浏览器实测 count=5 含基座）。
- **02B `lineage.py`**：snapshot 写标准 `parent_ref`（02B `_parent_claims_for` 的 `EXPLICIT_REF_FIELD`），所以**现有未修改的** `ApplicationService.model_revision`（`build_model_detail(ref, registry=...)`）和 HTTP `GET /models/{id}` 直接解析出 `lineage.base_state="RESOLVED"` 并沿链追溯到基座。`service.detail()` 额外传 `records` / `edges` / `evidence` / `capabilities` 给 `build_model_detail`（仅作参数调用，不改 `lineage.py`），填充 `training.producing`（变换标签 `PEFT_ADAPTER_REGISTER` / `MERGE_FP16` / `PTQ_INT8_Q8` / `GGUF_Q4_0`）、`evaluation`、`trial`、`export` 区块。Q8 `quantization.json` 带 `method: "dynamic_int8_ptq"`、`bit_width: 8`，Q4 带 `method: "gguf_q4_0"`、`bit_width: 4`，因此 02B `card.quantization` 显示 `bits=8/4`、`state=DECLARED_AND_OBSERVED`，`weight_dtypes` 分别观测到 `I8` / `Q4_0`。
- **R4.5 archive/reload**：核读 `workflow/service.py` 的 `_archive_project_run_artifact` / `_artifact_reload_probe` 与 `models/registry/artifacts.py` `ArtifactRegistry`（不可变目录 staging+原子 rename、`archive_receipt_digest`、项目隔离、`mode="new_process"` 子进程重载与重载前后字节复核、`selected_model_qualified=False`、`base_replaced=False`）。08B 将同样的 staging+原子 rename、重载前后字节复核、新进程重载回执绑定模式用于 `ModelRevision` 派生；R4.5 `ArtifactRegistry` 代码保持 0 改动（作为独立对照探针实测通过）。
- **SOURCE_MAP 01A 记录**：`docs/implementation/0.1.0/R6/SOURCE_MAP.md` 是 01A 固定基线审计快照，本任务**不改写历史基线文档**；其中「后续 08B 必须修复并实测」的 4 项量化兼容缺陷在 §3 逐项闭环。

## 3. torch onednn QAT/PTQ 兼容修复与实测

### 根因与现状核对

1. **SOURCE_MAP 记录根因**：基线 `torch 2.10.0+cpu` 在 Windows 仅暴露 `torch.backends.quantized.engine == "onednn"`、`supported_engines == ['onednn']`，旧实现硬编码 `engine == "x86"` / `get_default_qat_qconfig("x86")` / `quantization.json` 固定写 `"engine": "x86"` 并要求重载时字符串完全相等。
2. **工位已有部分前置修复**：HEAD 上已有 `463b289 fix(r6): support native oneDNN quantization backends`（引入 `engine.py` `require_x86_quant_engine` 并改 `ptq`/`mixed`/`advanced`/`advisor` 接受 `x86` 或 `onednn`）。该提交修复了 QAT/PTQ/mixed 在 onednn 运行时的主路径，本代理在其上补齐而非重写。
3. **463b289 遗留的真实跨别名缺陷**：其 `reload_int8_cpu` 要求 `meta["engine"] == 当前 engine 字符串`。在 463b289 之前导出的历史 `xmodel-qwen3-dynamic-int8-v1` 产物 `quantization.json` 固定写 `"engine": "x86"`，在仅暴露 `onednn` 的机器上重载会被 `"backend or format mismatch"` 拒绝；反向（`"onednn"` 元数据在 `"x86"` 别名视图下重载）同理。本任务改为 x86 族别名集合判定（`is_x86_quant_engine`），仍严格拒绝 `qnnpack` 等其它后端，并用新进程 `ArtifactRegistry` 实测了真实重载。

### 四域真实实测（本机 `engine="onednn"`, `supported_engines=['onednn']`）

|SOURCE_MAP 域|真实探针 / 测试|实测结果|
|---|---|---|
|Advanced QAT|`probe_qat_cpu()`（原生 `prepare_qat` 2 步 AdamW 更新 + `convert` 为 `torch.qint8`）|PASS；回执 `engine="onednn"`，`actual_steps=2`，权重 scale 数 `16`，float 权重载荷 `2048 B` → int8 `512 B`，`mean_abs_error_to_fake_quant=0.0019833333790302277`，`native_model_qat_qualified=false`（仅 Linear 探针）|
|Dynamic PTQ|`export_int8_cpu` / `reload_int8_cpu`（tiny Qwen3 14 个 Linear）+ `probe_cpu_int8()`|PASS；`engine="onednn"`，14 个原生 `torch.ao.nn.quantized.dynamic.Linear` 执行；`probe_cpu_int8` 权重 `2048→512 B`，`mean_abs_error=0.005892271641641855`。另有跨别名测试：同一产物把 `meta.engine` 改写为 `"x86"` 后在真实 `"onednn"` 进程重载，logits 与原重载 `torch.equal`（0 差异），并模拟当前 engine 报告 `"x86"` 视图重载 `"onednn"` 元数据同样通过；`"qnnpack"` 拒绝|
|Mixed calibration|`calibrate_mixed_cpu`（真实 FIT-source `DataView` 4 条工程句，`keep_fp32=4`）+ `export_mixed_cpu` + `reload_int8_cpu` + `export_int8_cpu` 对照|PASS；10 个模块量化 INT8、4 个保留 FP32；full INT8 目录 `99,174 B` vs mixed `184,923 B`；全量 INT8 MAE `0.003848845139145851`、mixed MAE `0.0042771268635988235`（对 FP32 logits），重载有限|
|Native asset registry|`ArtifactRegistry.register` + `reload_probe_checked_mode(..., mode="new_process")`（base / PEFT adapter / merged FP16 `FULL_MODEL` / Q8 `XMODEL_INT8` / legacy `"x86"` 元数据 Q8 共 5 项）|全部 `process_isolated=True`（`child_pid != server_pid`）、`exit_code=0`、`finite=True`、`logits_shape=[1,2,32]`；legacy `"x86"` 元数据 INT8 在 `"onednn"` 运行时子进程重载成功（`reloaded_in_new_process=True`）|

## 4. 真实本地 tiny CPU 工程合并、派生、重载指标与 digest

### Validation Tuple 与夹具披露

- Python `3.13.12`，torch `2.10.0`（`+cpu`），transformers `5.24.1`，peft `0.21.2`，gguf `0.19.0`，safetensors `0.8.0`；平台 Windows（`platform.machine()` AMD64/x86_64 类），`torch.get_num_threads()=1`（探针内固定），`quantized_engine="onednn"`，`supported_engines=["onednn"]`，`cuda_available=False`、`cuda_initialized=False`、`gpu_used=false`。
- 夹具：本地随机初始化 tiny Qwen3（`vocab=32, hidden=64, intermediate=128, layers=2, tie_word_embeddings=False`），对 LoRA（`r=8, alpha=16, target_modules=[q_proj,v_proj]`，`fork_rng` 固定 seed 1234 初始化）在 32 词 WordLevel tokenizer 的本地合成工程句对上跑 4 步真实 CPU AdamW（`lr=0.03`），loss 序列 `[3.5943837761878967, 3.273011267185211, 3.093314528465271, 3.08290296792984]`。
- 数据角色：仅本地合成 `ENGINEERING_SMOKE` 字符串前向推理（`eval_prompts = ["hello world", "model merge q4", "q8 quant lora", "merge lora fp16 weights"]`）；**未使用 FIT 准入训练**（探针 LoRA 是构造夹具而非平台训练产物，明确披露）、**未使用 holdout**（`holdout_used=false`），`fit_admission_granted=false`。
- 基座 `ModelRevision`：`id="tinyQwen3Base"`, `revision=1`, `digest="9d13e8683fdfaea1885981584a1f23cb0021b46e0173882c4eb01322e469d3d7"`；基座目录 `_files` 清单摘要 `1324c4c0a6d64f0f933641ddc9594b49c3b475eade3c1a3eddb38ee6714a47a1`（基座目录文件字节 `318,439 B`），**端到端开始与结束逐文件 sha256 完全一致**（`unchanged_end_to_end=True`）。
- 9 个核心源/测试文件 SHA-256 记录于 `08B-engineering-summary.json` `validation_tuple.source_sha256`，生成后再次核对 **9/9 MATCH**。
- 原始回执（含临时路径）：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-engineering-r6\engineering-probe.json`，原始 `report_digest="a56a90cbe7b8f49edb079339d950f0626e94180c4fd828a965bc999a9677c10e"`；脱敏仓内 `08B-engineering-summary.json` 自校验 `report_digest="4f0407cd3366edf1b811c26e318b1699cd0544048b6658ec2ab5e83acb61fb2f"`（`raw_report_digest` 同时记录上值）。

### 合并等价门（参照 = 同一基座上未合并的 `PeftModel` FP32 前向 logits）

|指标|实测值|预声明默认阈值|结论|
|---|---|---|---|
|LoRA ΔW L2 范数和 / 模块数|`4.504124817255321` / `4`（非零真实适配权重）|模块数 > 0|通过|
|合并后 vs Adapter+基座 平均绝对误差 MAE|`2.8837652266133773e-08`|`mean_abs_error ≤ 1e-5`|通过|
|最大绝对误差 max_abs_error|`1.4901161193847656e-07`|`max_abs_error ≤ 1e-4`|通过|
|cosine / top-1 token 一致率|`1.0` / `1.0`|—|完全一致|
|合并后 prompt NLL / 相对参照 nll_increase|`3.072064310312271` / `0.0`|—|等价|

### FP16 / Q8 / Q4 派生 + 重载再测（均从 FP32 合并母本派生；Q8、Q4 先于 FP16 原地转半精度执行，避免 FP32 母本被二次舍入污染）

每个精度都从暂存目录**独立重载两次**（Q8 走 `reload_int8_cpu` 原生量化 Linear；Q4 走 `GGUFReader` 重新读文件 → 每个 Q4 张量 packed 字节 sha256 核对 → `gguf.dequantize` 装入 `strict=True` 的模型 → CPU 前向），比较两次独立重载的 logits 偏差（`reload_max_abs_error`）和与 FP32 合并母本参照的误差：

|精度|artifact_kind / 类型|mean_abs_error (MAE)|max_abs_error|cosine|top-1 token 一致率|nll_increase|reload_max_abs_error（两次重载）|产物目录总字节|相对 FP16 目录比|
|---|---|---|---|---|---|---|---|---|---|
|FP16|`MERGED`，safetensors 头 dtype `["F16"]`|`3.8592312193941325e-05`|`0.00015000253915786743`|`1.0`（精确打印值）|`1.0`|`9.357929229736328e-06`（NLL `3.072073668241501`）|**`0.0`**|`162,146`（162.1 KiB）|`1.0`|
|Q8|`QUANTIZED`，`method=dynamic_int8_ptq`，14 个原生 INT8 Linear|`0.0021847530733793974`|`0.011151716113090515`|`0.9999150037765503`|`1.0`|`-0.0016331076622009277`（NLL 未升高）|**`0.0`**|`99,320`（97.0 KiB）|`0.6125`（INT8 载荷显著压缩）|
|Q4|`QUANTIZED`，`method=gguf_q4_0`，GGUF Q4_0 14 个张量 + 非量化 F32 张量|`0.012622092850506306`|`0.0534278005361557`|`0.9972867965698242`|`1.0`|`0.0031341910362243652`|**`0.0`**|`69,450`（67.8 KiB）|`0.4283`（42.83%）|

Q4 结构不变量实测：`q4_tensor_count=14`，`q4_block_size=32`（每 32 权重一块），`q4_block_bytes=18`（4 bit 码 + FP16 scale），每个 Q4 张量 `nbytes == (elements//32)*18` 硬校验通过，`q4_effective_bits_per_weight=4.5`（仅 Q4 量化权重部分；目录总字节还含 F32 嵌入/范数与 JSON/tokenizer），`packed_bytes_verified=true`，`packed_tensors_verified=14`，`ggml_types=["F32","Q4_0"]`。

**Q4 实测边界（必须如实阅读）**：
- Q4 执行的是**真实 GGUF Q4_0 容器打包→写盘→`GGUFReader` 文件重载→packed 字节 sha256 逐张量核验→`gguf.dequantize` 反量化→CPU FP32 矩阵乘前向**（`q4_runtime="GGUF_Q4_0_RELOAD_DEQUANTIZED_TORCH_CPU"`）。
- 本机无 `llama-cli` / `llama-cpp-python`（探测均为 None/False），因此**未执行 llama.cpp / GGML 原生 Q4_0 整数内核**：`native_q4_kernel_executed=false`、`llama_cpp_runtime="NOT_RUN"`、`inference_runtime_qualified=false`。不能由此宣称 llama.cpp 推理吞吐、原生 Q4 内核数值路径或移动端加速已验收。
- Q8 的量化矩阵乘是原生 PyTorch `torch.ao.nn.quantized.dynamic.Linear`（onednn 引擎）执行；Q8 打包容器为 XModel 自有 `packed.safetensors + quantization.json`（非 GGUF），范围限定 Qwen3 dense FP32（沿用 ST04.2 `ptq.py` 既有边界，非 Qwen3 时明确报 `Q8_ARCH_UNSUPPORTED` 而不静默换算法）。

### 发布的 `ModelRevision` 与产物 digest

|版本|precision|`ModelRevision.digest`|`artifact_digest`（`digest(_files)`）|
|---|---|---|---|
|Adapter（`id` 见 summary）|ADAPTER|`86a11e7c0c180ddee70ac117bb365ebcf4d083255e6473674872b6a054e9c42e`|`89d2d430de13d6dcc916e6e5d92d9bda253ec0ad5f4d832dea25b195ffc865b3`|
|FP16 合并主版本（`revision.digest`）|FP16|`0825245651674a9d1fc562ee588122760a4c9c261c8ef434f05767eb662e9bcf`|`24c54a37f67583c92fac7fc52126e2ff50a9c167c46cb2c7e201d876d2472e17`|
|Q8|Q8|`1b5798aab6b4dfb2f9dbb7a2365c5de24daa4a04b30ba828fdce9f39eb12fd9e`|`9b4d93cd22cba9e00874087532b73a5437382ce6d7e477f1d769bbe810da93a7`|
|Q4|Q4|`bd98517a9de7122321fa8d2eb1bc4f3793e05e8c3df24806b8b5bbdaad2537db`|`aaa5ad26cac8bf4b7733a42771371ab8c1db0b06855777aed4ddd8906a233060`|

`ModelRevision.digest` 含本次 `run_id` 血缘（故不同运行的新发布记录 `ModelRevision.digest` 不同；相同 `request_key` 重放返回原记录）。`artifact_digest` 由文件内容决定，跨重复运行稳定（例如两次 Q4 文件 `artifact_digest` 均为 `aaa5ad26...`）。

08B `Lineage`（`schema="xmodel-ext-candidate-lineage-v1"`）记录 `chain`（如 Q4 → FP16 → Adapter → Base，4 个节点）、每条边的 `transform` / `transform_digest` / `run_id` / `task_id` / `parent_ref` / `child_ref`、`base_ref`、`base_state="RESOLVED"`、`complete=true`、`cycles=[]`、`dag=true`，并内嵌标准 02B `model_lineage`；独立 `QUANTIZE` 变换（从已登记 FP16 `source_ref` 再派生 Q4）亦实测通过（`parent_ref` 为源 FP16，链追溯至基座）。

## 5. 负例与「失败保留基座」实测

工程探针负例（真实进程运行，非 mock 评分）：

|负例|参数构造|结果 code / failed_stage|实测误差证据|基座未变 / 新发布行数|失败回执 `receipt_digest`|
|---|---|---|---|---|---|
|缺父（项目内有基座 A 但引用不存在实体）|`parent_ref.id="missingBaseEntity"`|`PARENT_NOT_FOUND`（`CandidateParentError`）|—（未做量化，不伪造 0 误差）|`base_unchanged=true` / `0` 发布|`96a03f17c0cf062e7e8dbc48f4610206991737eaa5e627cb399ff33afd4f3d8a`|
|合并不等价（LoRA 合并缩放放大 1.5×，与未改适配器参照真实不等价）|`merge_scale_multiplier=1.5`|`MERGE_NOT_EQUIVALENT`，stage=`MERGE`|实测 `mean_abs_error=0.017018795013427734`、`max_abs_error=0.09364884346723557`，违约 `["max_abs_error","mean_abs_error"]`|`base_unchanged=true` / `0` 发布（Adapter/FP16 均未落库）|`3aa3bbb303c661e739c6fd4e9e5fc528d30614e95d17444b821a50d288277ff8`|
|量化退化（Q4 真实 MAE 大于 0，预声明 `mean_abs_error ≤ 0`）|`thresholds={"Q4":{"mean_abs_error":0.0}}`（`precisions=["FP16","Q4"]`）|`QUANTIZATION_DEGRADATION`，stage=`Q4`|实测 Q4 `mean_abs_error=0.012622092850506306`、`max_abs_error=0.0534278005361557`，违约 `["mean_abs_error"]`|`base_unchanged=true` / `0` 发布（**原子整批回滚，FP16 也未部分发布**）|`da58cd28fcca901124631f0bc42b23a63b9b0295346d33274a992e9caf8d629c`|
|重名（用已存在的候选 `model_id` 注册不同实体）|`name="cand-eng-merged"` 新实体|`DUPLICATE_MODEL_NAME`（`CandidateConflictError` / HTTP 409）|—|`base_unchanged=true` / `0` 发布|`7216af471d5d97371d54812083fd2e8667019b56b010146877b1a8be667e6bd6`|
|Holdout 角色输入混入评估提示|`eval_prompts=[{"prompt":"hello","role":"HOLDOUT"}]`|`EVAL_PROMPT_ROLE_FORBIDDEN`（运行前拒绝，未触碰任何测试集）|—|基座未访问写入 / `0` 发布|输入预检拒绝（无运行行）|

补充单测覆盖的拒绝路径（均含基座文件前后 sha256 比对不变断言）：
- `parent_ref` 缺省且 Adapter 声明的 `base_model_name_or_path` 无法解析到项目内唯一模型 → `MISSING_PARENT`，**绝不挑选项目内已有基座 A 顶替**；Adapter 声明基模路径与 `parent_ref` 基座不符 → `DECLARED_BASE_MISMATCH`；跨项目 `parent_ref` → `CROSS_PROJECT_PARENT`；父 `digest` 钉不符 → `PARENT_DIGEST_MISMATCH`；父 `revision` 不存在 → `PARENT_REVISION_MISMATCH`；父为未合并 ADAPTER 或已打包量化格式 → `PARENT_KIND_INCOMPATIBLE`。
- `request_key` 相同载荷幂等重放返回原 `ModelRevision` 且行数不变；同键异载荷 → `REQUEST_KEY_CONFLICT`（HTTP 409）；同实体 `expected_revision` CAS 不符 → `REVISION_CONFLICT`；`entity_id` 换名 → `ENTITY_NAME_CONFLICT`。
- 客户端伪造 `mobile_usable` / `quality_qualified` / `runnable` / `auto_adopt` 等权限或质量字段 → `FORBIDDEN_CLAIM_FIELD`；非允许字段 → `UNSUPPORTED_*_FIELD`；`eval_prompts` 带 `role` 非 `ENGINEERING_SMOKE`（含 `FIT`/`DEV`/`HOLDOUT` 等）一律拒绝。
- 08B 侧表 `candidate_transform_runs` / `candidate_revision_meta` / `candidate_trials` / `candidate_exports` / `candidate_adoption_decisions` 均有 `BEFORE UPDATE` 与 `BEFORE DELETE` `RAISE(ABORT)` 触发器，实测 `UPDATE` / `DELETE` 抛 `sqlite3.DatabaseError` 并回滚；侧表 `record_json` 读取时均做 `*_digest` 自哈希完整性校验（不符报 `META_INTEGRITY`）；父链遍历带环检测（`LINEAGE_CYCLE` 单测覆盖），所有新边严格指向已存在的父版本，拓扑顺序构造保证 DAG。
- 暂存发布安全：失败时暂存目录与本次已 rename 未提交的目录全部清理（`staging_cleaned=true`）；`BEGIN IMMEDIATE` 单事务内插入 `model_revisions`、CAS 更新 `model_current`、写入不可变 `candidate_revision_meta` 与 `SUCCEEDED` 运行行（同键 `UNIQUE(project_id, request_key)` 由 SQLite 约束兜底），只有整批通过才提交；提交前在事务内再次比对基座 `_files` 与运行前一致（外部篡改基座则拒绝提交）。

## 6. 试用 / 手工采纳 / 导出分离证据

三个动作在后端使用**独立表与接口**，前端使用**独立卡片、独立勾选框、独立按钮与原因文案**，互不回填：

1. **试用 `trial`**：只读重载与有限前向。支持 `in_process`（两次全新加载比对）与 `new_process`（固定 argv `sys.executable -P -m xmodel_ext.models.registry.candidates --candidate-trial <spec>` 子进程，环境强制 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`CUDA_VISIBLE_DEVICES=""`、`PYTHONDONTWRITEBYTECODE=1`）。回执内嵌符合 02B `_build_trial_block` 规则的 `ARTIFACT_NATIVE_RELOAD` 探针（`finite=true`、`logits_shape` 正整数、`selected_model_qualified=false`、`receipt_digest` 自校验、外层 `model_ref` 钉住精确 revision/digest），因此 02B `model_detail.trial.state` 变为 `VERIFIED_RECEIPT` 且 `rejected_receipts` 为空。工程 r4 中 Q4 与 Q8 的 `new_process` 试用 `reload_max_abs_error=0.0`、FP16 `in_process` 试用 `0.0`，试用后采纳指针不变、导出为空。试用要求 `expected_digest` 精确匹配，错 digest 拒绝；不会自动触发采纳。
2. **手工采纳 `adopt`**：必须 `confirmed=True`（`confirmed=False` 实测报 `CONFIRMATION_REQUIRED` 且采纳状态不变）、必须给精确 `expected_digest`（64-hex）与可选 `expected_adoption_seq` CAS；写入只增不改的 `candidate_adoption_decisions` 历史（`decision_digest` 自校验）与 CAS 更新的 `candidate_adoption_current` 指针（按 `slot` 隔离，`UNIQUE(project_id,slot,adoption_seq)` 唯一约束）。过期 `expected_adoption_seq` 实测报 `ADOPTION_CONFLICT`。采纳回执明确 `export_created=false`、`base_replaced=false`、`mobile_usable=false`、`deployment_authorized=false`、`scientific_adoption="HUMAN_CHOICE_RECORDED"`。采纳**不修改** `model_current` 或任何基座 `ModelRevision`。
3. **导出 `export_candidate`**：必须 `confirmed=True`；只允许导出该版本**当前已核验的原生格式字节**（`peft_adapter` / `safetensors_fp16` / `packed_int8` / `gguf_q4_0`，客户端指定其它转换格式报 `EXPORT_FORMAT_UNSUPPORTED`——格式转换属于 `transform` 而非 `export`）。先 `_copy_tree_immutable` 复制到新目录并核对 `_files` 一致，导出前后均核验源文件未变；同内容重复导出幂等返回原 `export_id`（`replayed=true`）。受控下载路由 `/exports/{export_id}/files/{file_name}` 每次服务前重新核对目录 `_files` 与导出清单完全一致（被篡改则拒绝）、文件名必须在已验证 manifest 内且防路径穿越；非 manifest 文件名返回 404。

工程 r4 生命周期回执：手工采纳 FP16 决定 `decision_digest="c6a903d18f7384e2b5ea3288218185e11fc0c0840431750f7c22673387fa9b0c"`；随后导出 Q8（`artifact_digest=9b4d93cd...`）与 Q4（`artifact_digest=aaa5ad26...`）后，`adoption_state` 的 `adopted_ref` 仍为原 FP16（`unchanged_by_export=True`），采纳历史未增删，基座未替换；`detail(q4)` 的 02B `trial.state=VERIFIED_RECEIPT`、`export.state=AVAILABLE`。

## 7. 独立正式 models UI 与挂载说明

- 正式组件 `CandidateModelsPanel`（`apps/web/src/models/CandidateModelsPanel.tsx`）直接调用 `/api/v1/projects/{pid}/candidate-models...` 真实接口（默认 `createCandidateModelsHttpClient`，也可注入 client）。复用 02B 正式展示组件 `ModelCardView` 与 `LineageView`（折叠块内挂载，可展开查看层精度、I8/Q4_0/F16 头部精度与父链边表）。
- 挂载说明全文见 `apps/web/src/models/CANDIDATE_MOUNT.md`：
  - 后端：`CandidateModelService(svc._model_import_registry(), output_root, authorize_project=...)` + `app.include_router(create_candidate_router(...))`（协调者串行挂载到正式应用；`output_root` 须在 `approved_roots` 内）。路由前缀 `/api/v1/projects/{pid}/candidate-models` 与既有 `/models` 不冲突。
  - 前端方式 A：在 `ModelsPage.tsx` 列表视图内渲染 `<CandidateModelsPanel projectId={project} onOpenModelRevision={...}/>`；方式 B：在允许的工作台子区域以 props 直挂。现有 `GET /api/v1/projects/{pid}/models/{id}` 已能直接返回 08B 版本的 02B `ModelDetail`（无需改 `service.model_revision`）。
- 组件细节：
  - 三动作分离 UI：①试用（提示词、`new_process`/`in_process` 单选、运行按钮）②手工采纳（slot 输入、`expected_adoption_seq` CAS 展示、确认 checkbox、ADOPT/REVOKE 按钮、当前槽位采纳 digest 与历史数）③导出（确认 checkbox、导出按钮、导出列表与 `/api/` 受控下载 `<a download>` 链接）。
  - `request_key` 交互（由真实浏览器测试暴露问题后完善的真实 UX 修复）：默认自动键模式——编辑派生表单字段自动换新键，避免用户修正失败参数后误撞上一次失败运行留下的同键不同载荷 409；不修改表单再次点击则复用当前键实现幂等重放；用户手工编辑 `request_key` 输入框进入手动键覆盖模式（可显式测 409 冲突），点击「新键」回到自动键模式。
  - 防双击与竞态：`inFlightRef` 同步锁阻止双击产生第二个 POST；`AbortController` 在卸载与切换选择时取消在途请求；详情请求序号 `detailSeqRef` 防止慢响应覆盖新选择；读取错误展示重试按钮，路由未挂载时显示明确挂载提示而不崩溃。
  - 窄屏：卡片网格使用 `repeat(auto-fit, minmax(min(100%, 360px), 1fr))`、`maxWidth:100%`、digest `wordBreak:break-all`，Descriptions 响应式 `xs:1`；02B 内嵌表格块设独立横向滚动容器。

## 8. 真实 Chromium 1280 / 390 验证（无路由 mock、同源真实服务）

### 运行方式

- 脚本：`tests/ui/integration/r6_08b_browser.py`。
- 在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-browser-r4\mount-dist` 用 Vite production build（`NODE_ENV=production`）直接编译仓内正式 `apps/web/src/models/CandidateModelsPanel.tsx`（未复制组件代码、未改组件源码）；挂载页透明标注「独立挂载位：共享入口由协调者接入」，读取 `/__08b/meta` 获取真实项目、真实本地 Adapter 路径与真实已登记基座 `parent_ref`。
- 服务端是真实 `create_app(svc)`（真实 `ApplicationService` + `StateStore workspace.sqlite3`）并通过 `app.include_router(create_candidate_router(...))` 挂载本任务路由（**不修改** `api/__init__.py` / `service.py`），在 `127.0.0.1` 随机空闲端口同源提供 uvicorn HTTP、JSON API 与静态包；启动前用 `TestClient` 预检 200。
- Chromium：Playwright 驱动本机 `chrome.exe`（ms-playwright chromium-1234），版本 **`151.0.7922.34`**，`headless=True`，`args=["--disable-gpu"]`；每个宽度独立 BrowserContext（`device_scale_factor=1`）与**独立真实项目**（1280 与 390 各自完整跑全流程，互不共享候选行）。
- `route_mocks=0`（未注册任何 `page.route`）；0 外部网络请求（所有请求均打向本机 loopback 端口或 data/blob）。

### 每个宽度均实测通过的内容（1280 与 390 对称执行）

1. 真实数据库空态（`candidate-empty-overview`）→ 中文候选名输入、本地 Adapter 路径、点击 `known-base-tag` 钉住精确父基模 ref。
2. UI 内依次触发并展示**真实失败回执**（服务端持久化为 FAILED 运行行）：
   - 缺父 → `PARENT_NOT_FOUND`、`base_unchanged=true`、候选列表仍空（不拿项目基座顶替）；
   - 合并缩放 2.0 → `MERGE_NOT_EQUIVALENT`，界面显示实测 `mean_abs_error`/`max_abs_error` 及阈值、`本次发布 ModelRevision 行数=0`；
   - Q4 零均值误差阈值 → `QUANTIZATION_DEGRADATION`、`failed_stage=Q4`、实测 MAE 超出阈值，原子回滚列表仍空。
3. 成功 `MERGE`（FP16+Q8+Q4）：对提交按钮执行真实 `dblclick()`，`POST /candidate-models/transform` 网络请求计数增量 **精确为 1**；成功后正式现有接口 `GET /api/v1/projects/{pid}/models` 返回 **5** 个当前 `ModelRevision`（基座 + Adapter + FP16 + Q8 + Q4）。
4. 点击列表 Q4 项 → 显示 `bits=4`、`q4_tensor_count=14`、`q4_effective_bits_per_weight=4.5`、`packed_bytes_verified=true`、`llama.cpp=NOT_RUN`、`native_q4_kernel=false`、两次重载偏差 `0`；展开内嵌 02B Card 与 Lineage → `lineage-complete-banner` 可见、`rejected-edges-section` 计数为 **0**。
5. 现有未改接口 `GET /api/v1/projects/{pid}/models/{id}?revision&digest`（02B `service.model_revision`）返回 HTTP 200，`card.quantization.bits==4` 且 `lineage.base_state=="RESOLVED"`、`lineage.base_ref.id` 等于正确基座 id。
6. 三动作浏览器分离验证：
   - 初始：trial `NO_VERIFIED_RECEIPT`、采纳 digest `NONE`、导出数 `0`、采纳/导出按钮均 disabled；
   - 点试用（默认 `独立子进程重载` `new_process`）→ 真实子进程完成，`trial.state=VERIFIED_RECEIPT`、回执数 `1`、重载最大误差 `0`，而采纳 digest 仍 `NONE`、导出数仍 `0`；
   - 仅勾「手工采纳确认」→ 采纳按钮可用且**导出按钮仍 disabled**；点 `手工采纳 ADOPT` → 当前槽位采纳 digest 变为 Q4 精确 digest、`adoption_seq=1`，导出数仍 `0`；
   - 勾「导出确认」→ 导出按钮独立可用；点导出 → 导出数 `1`，采纳 digest 与 `adoption_seq=1` 不变；点导出卡片里的真实 `<a download>` 触发 Chromium `download`，保存后用 Python 比对 sha256 与服务端 Q4 `model.gguf` **逐字节一致**；重复点导出幂等保持导出数 `1`。
7. 重名与 `request_key`：切到「仅登记 Adapter」用已存在 Adapter 名称提交 → UI 显示 `DUPLICATE_MODEL_NAME`（HTTP 409）；恢复原成功 MERGE 参数并填回原 `request_key` 提交 → `last-transform-replayed="true"`、提示幂等重放、候选列表项数保持 **4** 不增；再改合并缩放为 1.5（手动键覆盖保持同键）→ UI 显示 `REQUEST_KEY_CONFLICT`。
8. 跨项目隔离：从浏览器上下文请求 `other_pid` 项目路径读取本项目候选 id → HTTP **404**。
9. 真实 `page.reload()`：从 SQLite 恢复全部状态，重选 Q4 后 `trial=VERIFIED_RECEIPT`、采纳 digest 为 Q4、导出数 `1`；点击 `onOpenModelRevision` 外部跳转按钮 → 挂载页回调展示正确目标 ref id。
10. 健康与布局：
    - 每宽度 **0 `pageerror`**；**0 非预期 `console.error`**（原始 `console` 计数各 5 条，全部为上述 5 次故意触发的 HTTP 400/409 响应在 Chromium 自动打印的 `Failed to load resource: the server responded with a status of ...` 网络状态行；这 5 个 API 4xx/409 响应逐个核对均属预期负例 URL，非预期 API 错误响应 = 0）；
    - **0 外部请求**、**0 非 `ERR_ABORTED` 的失败请求**；
    - 在空态、三类失败回执展示时、Q4 详情及展开 02B 区块后、三动作完成后、刷新持久化后多次测量：`document.documentElement.scrollWidth` 与 `body.scrollWidth` 均等于视口宽（1280 下 `1280 <= 1280`，390 下 `390 <= 390`），**0 横向溢出**。
    - 人工查看 PNG 截图确认：布局无重叠、文字可读、Q4 边界标签与三张分离动作卡片清晰。

### 浏览器产物位置与摘要 digest

- 截图（临时目录，非永久发布物）：
  - `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-browser-r4\evidence\08B-models-1280.png`（`261,399 B`，SHA-256 `fa12fc4513920a6ebc80accc687634f98cbeed757f6f88d54b7ad30827b61309`）
  - `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-browser-r4\evidence\08B-models-390.png`（`245,999 B`，SHA-256 `06f38ac4ed689ae53ba11e236b98f7051f980a8964d0b0346d0415bff32b4ab7`）
- 原始完整浏览器回执（临时）：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-browser-r4\evidence\browser-report.json`，`report_digest="9c3345a31db77fd9642c5d2cba6ee0da9c095507f167135a3572f9ffa04e359a"`（写入前已自校验一致）。
- 仓内持久摘要：`docs/evidence/r6/08B-browser-report.json`（无绝对盘符路径，自包含 `report_digest="38c43fc500aada3e357fd09f07c898d57830184cdd36b6c6c89f161d3aa3a3d6"`，`raw_report_digest` 指向上值）。
- 宽度结果中的最终 Q4 `ModelRevision.digest` 与真实下载 sha256：
  - 1280：`q4 digest=2865525503c735fa8b82efc5d851f99e68cd282b0e64c849d4fe08f1c78190db`，下载 `model.gguf` sha256=`584f1f77027d53b98d0e751e44d1b18c221b93823101bed9b4a8a5528948ebe3`；
  - 390：`q4 digest=fd160d162979a77dcaf6c50f35156225600099c342f6419ccfd7b58ea8af4f5d`，下载 sha256=`58b28bcc4a3a35d0f349f913edb11e837f07c2dadf3f48dabbc9324df332a45c`。

> 注意：390 是桌面 Chromium 的 390px 响应式窄视口验证，**不是手机实机浏览器/WebView/原生运行时测试**，不构成手机可用性结论（`mobile_device_tested=false`，`mobile_usable=false`）。

## 9. 测试、类型与构建门禁计数汇总

所有 Python 测试均从仓库根运行，未安装 pytest（工位 `.venv` 无 pytest），使用仓内原生 `unittest` 体系（与 `tests/run_full_suite.py` 相同的 `spec_from_file_location` 唯一模块名加载语义，或 `python -m unittest` 包模式）。测试临时目录经 `TEMP`/`TMP` 指向 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-*-tmp`。

|检查项|命令 / 范围|计数与结果|
|---|---|---|
|onednn 兼容 + 量化既有测试（初验）|`test_r6_onednn_compat` + `test_r6_quant_engine` + `test_physical_ptq`|**7 / 7 PASS**（0 fail / 0 error）|
|08B 候选/合并/量化/生命周期/router 新测试|`test_r6_08b_candidates.py`|**12 / 12 PASS**|
|selection.py 08B 入口 + 02A/02B/selection 回归|Batch 前段（`test_r6_selection_08b` + `test_selection_service` + `test_registry` + `test_r6_lineage` + `test_r6_model_imports`）|**53 / 53 PASS**|
|新后端测试包模式（`python -m unittest tests.adapters...` 从仓库根）|`test_r6_onednn_compat` + `test_r6_selection_08b` + `test_r6_08b_candidates`|**16 / 16 PASS**；另有 `test_r6_08b_web_fixture` **3 / 3 PASS**（合计 19 个新 Python 测试全部覆盖 PASS）|
|不往 `sys.path` 加任何测试子目录的 `spec_from_file_location` 隔离加载|同 3 个测试文件（无跨测试 import 依赖）|**16 / 16 PASS**|
|Batch A 综合回归（`run_full_suite` 同加载语义）|全部 `tests/models/**/test_*.py`（11 文件）+ onednn/PTQ/physical_ptq/final_pools/recovery_mixed/studio_evar/r43_batch 量化测试 + `test_r45_advisor.py` + `test_r6_source_map.py`（共 20 文件）|**145 run / 145 PASS**，failures=0，errors=0，skipped=0（66.460s）|
|Batch B 邻接回归|selection、fit_search、mixed_dev + R4.5 `test_r45_artifact_registry_reload`、`test_r45_workbench_api`、`test_r45_studio_backend`、`test_r45_studio_config`、`test_r6_import_environment_api`（9 文件）|**38 run / 38 PASS**，failures=0，errors=0，skipped=0（169.666s）|
|Batch A ∪ Batch B（两批文件无交集）|**29 个测试文件**|**183 个唯一测试全部 PASS**（P2 前原 172 项回归全部包含在内且 0 删除原测试方法），含当前全部 30 个新增 Python 测试|
|前端新增单测|`apps/web/node_modules/.bin/tsx.CMD --test ../../tests/ui/integration/r6-candidate-models.test.tsx`|**10 tests / 10 pass / 0 fail**|
|前端**全量**官方测试脚本|`npm --prefix apps/web test`（官方脚本 glob 全部 shell + integration `*.test.tsx`）|**258 tests / 258 pass / 0 fail / 0 skipped**（0 cancelled，exit 0）|
|TypeScript 严格类型检查|`tsc --noEmit -p apps/web/tsconfig.json`（覆盖全 `src`）|**exit 0，0 错误**|
|正式前端 Vite 生产构建（输出到临时目录）|`vite build --outDir D:/xDev/_tmp/xModel-Ext-i106-r6-k3/08b-official-dist --emptyOutDir`|**exit 0**，1488 modules transformed；`apps/web/dist` 前后清单 0 差异|
|真实 Chromium 1280/390 旅程|`tests/ui/integration/r6_08b_browser.py --work .../08b-browser-r4`|**92 / 92 checks PASS**（`checks_failed=0`，`completed=True`，`base_files_unchanged_end=True`）|
|R6 规划图/L3 一致性|`python docs/implementation/0.1.0/R6/check.py`|**PASS**：34 tasks、69 edges、10 groups、34 L3 cards、12 R41 nodes、4 boundaries、2 joins|
|Git 空白检查|`git diff --check`（本代理 5 个已跟踪修改文件）|**clean**（exit 0；仅 Git autocrlf 换行提示）|

## 10. 边界与 NOT_RUN（如实声明，不随代码或浏览器通过而关闭）

1. **手机实机与移动部署**：未在任何 Android/iOS 手机或移动端推理运行时（llama.cpp 移动构建、MLC、ExecuTorch、MNN 等）部署或测量。`mobile_device_tested=false`、`mobile_usable=false`；UI 采纳或导出也不赋予移动可用性。
2. **llama.cpp / 原生 Q4_0 整数矩阵乘内核**：`llama-cli` 与 `llama_cpp` 均不在本机环境，**NOT_RUN**。08B Q4 已实测的是 GGUF Q4_0 文件块格式打包、packed 字节 sha256 级重载保真、反量化精确往返与 CPU 前向误差（MAE/max/cosine/token 一致率/prompt NLL）；未测原生 Q4 内核推理吞吐、峰值内存、功耗或与其它 Q4 格式的精度对比。
3. **V100 / GPU / CUDA**：按任务硬约束禁用且本机 `cuda_available=False`；`--disable-gpu` 浏览器、`cuda_initialized=False`。V100 16GiB 上 FP16/Q8/Q4 实测、显存峰值、速度均为 **NOT_RUN**。
4. **真实大模型（Hy-MT 1.8B FP16 LoRA / 7B NF4 QLoRA / J）合并与量化**：本任务按本地 tiny CPU 工程约束执行，1.8B/7B 真实训练产物的 Adapter 合并、Q8/Q4 量化及重载均为 **NOT_RUN**（可由协调者在 10B 有资源与授权 FIT 门禁后接入同一 `CandidateModelService`，非 Qwen3 的 Q8 packed PTQ 受 ST04.2 `ptq.py` 架构范围限制需显式扩展适配器而非静默降级；Q4 GGUF Q4_0 使用 `AutoConfig`/`AutoModelForCausalLM` 与标准 Linear 权重选择，但大模型路径同样未实测）。
5. **模型质量提升 / 正式评测结论**：未运行 chrF++/COMET/语义盲审，所有派生版本 `quality_status="UNEVALUATED"`、`quality_qualified=false`、`selected_model_qualified=false`；此处只证明工程变换等价、打包/重载保真与预声明 logit/NLL 误差硬门禁，**不证明模型更优**。
6. **网络下载 / 外部模型源 / holdout**：全程离线 `local_files_only=True`、`HF_HUB_OFFLINE=1`，**0 下载**；未读取任何 holdout / 受保护 Test 内容，且输入携带 `HOLDOUT` 等非 `ENGINEERING_SMOKE` 角色会被代码直接拒绝（`EVAL_PROMPT_ROLE_FORBIDDEN`）。
7. **全仓 `tests/run_full_suite.py` 全量发现（含所有并发任务 mid-edit 文件）**：**NOT_RUN**。原因是共享工位当前有多个代理并发写入 `service.py` / `api/__init__.py` / `state.py` / 10D / 06D 等其它任务测试文件，此刻全量发现会把他人半成品混入并产生非 08B 归因结果；本代理以覆盖全部自身改动与相邻依赖的 29 文件 / 183 唯一测试 + 前端全量 258 测试作为本轮可归属证据。最终 10C 干净候选检出上的全量发现仍须由集成者执行。
8. **共享正式入口的真实 App 内挂载浏览器旅程**：按任务要求「不改共享入口」，本次 Chromium 验证挂载的是以正式 props 契约挂载的未修改正式 `CandidateModelsPanel`（独立挂载页，同源真实 FastAPI/SQLite），未改 `App.tsx` / `ToolWorkspace.tsx` / `ModelsPage.tsx` / `RunWorkbench.tsx`。**集成者将组件与 `create_candidate_router` 接入正式入口后的端到端浏览器旅程为 NOT_RUN**（挂载方法已在 `CANDIDATE_MOUNT.md` 逐步给出）。
9. **独立 Review 与 GitHub 远端事实**：L3 08B `review: required`，需由与 Builder 逻辑上下文独立的审查者按精确内容（未提交工作树需先由协调者形成候选提交并记录精确 SHA/tree）进行独立审查；本报告不宣称 Review PASS、不宣称 Issue/PR 状态变化、不执行提交或推送。

## 11. 复现命令与协调者接线提示

在仓库根（`.venv` 环境）复现：

```bash
# 1) Python 后端与兼容测试（包模式，无需 pytest）
PYTHONPATH=src .venv/Scripts/python.exe -m unittest \
  tests.adapters.test_r6_onednn_compat \
  tests.workflow.test_r6_selection_08b \
  tests.models.registry.test_r6_08b_candidates \
  tests.models.registry.test_r6_08b_web_fixture

# 2) 真实 tiny CPU 工程探针（--work 传新的 08b-* 目录）
HF_HUB_OFFLINE=1 TEMP=D:/xDev/_tmp/xModel-Ext-i106-r6-k3/08b-env-tmp \
  .venv/Scripts/python.exe -I tests/models/registry/r6_08b_engineering_probe.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/08b-engineering-repro \
  --summary-json docs/evidence/r6/08B-engineering-summary.json

# 3) 前端单测与类型检查
cd apps/web
./node_modules/.bin/tsx.CMD --test ../../tests/ui/integration/r6-candidate-models.test.tsx
./node_modules/.bin/tsc.CMD --noEmit -p .
cd ../..

# 4) 真实 Chromium 1280/390（--work 传新的 08b-* 目录，不覆盖 apps/web/dist）
TEMP=D:/xDev/_tmp/xModel-Ext-i106-r6-k3/08b-env-tmp HF_HUB_OFFLINE=1 \
  .venv/Scripts/python.exe -I tests/ui/integration/r6_08b_browser.py \
  --work D:/xDev/_tmp/xModel-Ext-i106-r6-k3/08b-browser-repro
```

协调者接线提示：- 先按 `apps/web/src/models/CANDIDATE_MOUNT.md` 挂载 `create_candidate_router` 与 `<CandidateModelsPanel>`，再跑一次接入后正式入口浏览器冒烟（可用 08B 脚本中的选择器 `data-testid="candidate-*"` 直接复用断言）。
- 注意单写者串行原则：`service.py`、`api/__init__.py`、`ModelsPage.tsx` 由协调者统一编辑，本模块刻意没有触碰它们；`ModelImportRegistry` 侧表由 `CandidateModelService.__init__` 幂等 `CREATE TABLE/TRIGGER IF NOT EXISTS` 安装，与 02A 已有表互不覆盖。
- 若需要挂载到非 `ModelImportRegistry` 默认路径的 registry 实例，请与 `svc._model_import_registry()` 保持同一个实例或同一 `model-imports.sqlite3` 文件路径，以确保现有 `GET /models` 与 `GET /models/{id}` 能读到派生 `ModelRevision`。


## 13. 独立审查 P2 修复闭环（9 项安全/合同修复逐项证据）

本轮 focused fix 仅修改 08B 自身文件（`models/registry/candidates.py`、`workflow/selection.py`、`apps/web/src/models/*` 08B 文件与 `index.ts` 08B re-export、本任务新增 tests/fixture/probe/browser/evidence），未触碰共享 `service.py` / `api/__init__.py` / `api.ts` / `RunWorkbench.tsx` 或集成代理文件；未执行 git commit（提交前交回报告）。

|#|P2 问题与修复实现|新增/更新测试（方法名与验证点）|
|---|---|---|
|1|阈值只许收紧：上限型误差阈值必须 `0 <= v <= 服务端基准`，下限型 `min_cosine`/`min_token_agreement` 必须 `服务端基准 <= v <= 1`；`1e9` 放宽返回 `THRESHOLD_RELAXATION_FORBIDDEN`（设 `0` 收紧仍允许退化测试）。支持服务端构造参数 `threshold_policy`（服务端可设不同基准，客户端仍不能超过服务端基准；基准 dict 不被客户端覆盖污染）。|`test_12_threshold_relaxation_1e9_forbidden_and_server_policy_tightening`（8 种 1e9/放宽参数全拒；收紧 0.01 实跑通过；服务端 policy 0.5 下客户端 0.4 过、0.6 拒）+ `test_router_preflight_and_threshold_and_authorizer_fail_closed`（HTTP 400）|
|2|`adapter_path` 强制解析真实路径（防中间 symlink 逃逸）且位于非空 `registry.approved_roots` 内（空批准根也拒绝），否则 `ADAPTER_PATH_NOT_APPROVED`（400，不回显外部路径）；支持 `allow_adapter_path=False` 仅 `adapter_ref` 模式（`ADAPTER_PATH_DISABLED`）。纵深防御：`export_candidate` 源路径须在批准根或候选输出根（`EXPORT_SOURCE_NOT_APPROVED`），`_download_export` 目录必须严格位于受控 `output_root/<pid>/exports` 内（`EXPORT_PATH_NOT_APPROVED`），幂等回放同样只接受受控根内目录。|`test_13_adapter_path_outside_approved_roots_and_export_exfiltration_blocked`（外部有效 Adapter 目录、symlink 逃逸（OS 允许时）、HTTP 400 无路径泄露、伪造 `candidate_exports` 记录指向外部秘密目录下载仍被拒且不泄露外部字节、`allow_adapter_path=False`）|
|3|发布 `IntegrityError` 专项处理：回滚与暂存清理后按 `(project_id, request_key)` 或 `run_id` 查已存储运行；存储为 `SUCCEEDED` 且 payload digest 匹配时直接回放存储成功结果（`CandidateTransformResult(replayed=True)`，返回原存储 revision/receipt）；同键异载荷 → `REQUEST_KEY_CONFLICT` 409；`run_id` 异载荷冲突 → `TRANSFORM_RUN_CONFLICT` 409；无已提交行 → `PUBLISH_INTEGRITY_CONFLICT` 409；存储 `FAILED` 同载荷回放原类型失败；失败审计落库再遇 `IntegrityError` 也不裸抛 `sqlite3.IntegrityError`（router 另有 `sqlite3.Error`→409 JSON 兜底）。回放记录额外校验 `receipt_digest` 自哈希。|`test_14_integrity_pk_conflict_replays_succeeded_and_typed_conflict`（真实 INSERT 触发 UNIQUE 冲突回放原 SUCCEEDED；固定 `uuid4` 制造真实 `run_id` PK 冲突同载荷回放、异载荷抛类型化 `CandidateConflictError` `TRANSFORM_RUN_CONFLICT`，全程无 `sqlite3.IntegrityError` 外泄）|
|4|精度预检不静默降级：`MERGE` 省略 `precisions` 标记 `precisions_explicit=False`；`execute` 在 `PREFLIGHT` 阶段读基座 `config.json` 判定支持列表（Q8 仅 `model_type=='qwen3'` 且引擎属 x86/onednn；Q4 需层 Linear 输入维有 32 对齐块维度）。显式请求含 Q8 于非 Qwen3 → 预检阶段 `PRECISION_UNSUPPORTED`（400，`details` 列 `supported_precisions`、`recommended_default_precisions`、`unsupported_precisions` 原因码），0 行发布；省略 `precisions` 自动按支持列表解析默认（Qwen3 `FP16,Q8,Q4`；非 Qwen3 `FP16,Q4`）并在回执 `precision_selection.omitted_unsupported` / `precisions_effective` 与 UI notice 显式披露排除项及原因。新增只读元数据 `preflight_transform`（不加载权重、不写暂存）与 `POST /preflight` 路由，以及 UI「预检可选精度」按钮与「采用推荐默认精度」按钮；`failureViewFromReceipt` 把可选/推荐/不支持原因码显示进失败面板。|`test_15_non_qwen3_llama_merge_preflight_explicit_q8_rejected_and_auto_disclosed`（真实 tiny Llama + LoRA：preflight `[FP16,Q4]`、显式 `FP16,Q8` 在 `PREFLIGHT` 拒且 0 发布、自动默认实跑产出 `ADAPTER/FP16/Q4` 无 Q8 且 `omitted_unsupported.Q8` 披露、Q4 在 Llama 真实打包重载验证通过、`QUANTIZE` Q8 非 Qwen3 预检拒、非 32 对齐 Q4 拒绝纯函数用例）+ `test_preflight_fixtures_valid_and_non_qwen3_options_explicit` + TS preflight 解析/失败提示测试 + 浏览器 `preflight_ui_lists_supported_default_precisions`|
|5|`REVOKE` 绑定当前槽位 `adopted_ref`：槽位无生效 `ADOPT` → `NO_ACTIVE_ADOPTION_TO_REVOKE`；传入 `expected_digest` 必须等于当前 `adopted_ref.digest`（否则 `REVOKE_TARGET_MISMATCH` 409），拒绝按查看版本撤回；决定行 `ref`/`previous_ref`/`model_id` 全部取当前已采纳 `target_rev`，查看上下文仅另记 `requested_context_model_id` 与 `revoke_binding="CURRENT_ADOPTED_REF_AND_EXPECTED_DIGEST"`。UI `runAdoptAction("REVOKE")` 改为发送 `detail.adoption.adopted_ref` 的 id/revision/digest。|`test_16_revoke_binds_current_adopted_digest_not_viewed_rev`（空槽撤回拒、查看 Q4 传 Q4 digest 撤 FP16 拒且状态不变、查看 Q4 传当前 FP16 digest 撤回记录 ref 为 FP16 非 Q4）+ 真实浏览器 `revoke_decision_binds_adopted_q4_not_viewed_fp16`（查看 FP16 时点 UI REVOKE 撤回 Q4 且落库 `ref` 为 Q4，再 CAS seq=3 重新采纳 Q4）|
|6|`dup` 去重命中分支改用 `_dedup_meta_checked`：`meta_row` 缺失/空立即报 `ORPHAN_REVISION_MISSING_META`（绝不回退空 meta），并强制校验 `meta_digest` 自哈希、`ref.digest`、`lineage_source_digest`、entity/revision 与 `lineage_edge` 完整匹配后才放入 `built_metas`。|`test_19_dedup_meta_guard_and_content_key_dedup_without_request_key`（无 `request_key` 走真实 `content_key` 去重分支 0 新增行同 digest；`meta_row=None` 与坏 `meta_digest` 分别报 `ORPHAN_REVISION_MISSING_META` 和 `META_INTEGRITY`）；`test_14` 二次执行亦实际经过 `dup` 非空 meta 分支|
|7|`trial` 校验 `timeout` 为 `[1,1800]` 有限数（`INVALID_TIMEOUT`）；`subprocess.run` 的 `subprocess.TimeoutExpired` 捕获转为 `CandidateTransformError(code="TRIAL_TIMEOUT")`（子进程由 stdlib 终止回收、临时目录清理、不写部分 trial 行），`OSError` 转为 `TRIAL_SUBPROCESS_ERROR`；router 将 `TRIAL_TIMEOUT` 映射 **HTTP 504** 结构化 JSON，不再裸 500。|`test_17_trial_timeout_is_typed_and_router_returns_504`（显式 `TimeoutExpired` 测试替身验证 service 类型化与 DB 无部分行；router TestClient 在 `raise_server_exceptions=False` 下返回 504 与 `detail.code="TRIAL_TIMEOUT"`）|
|8|`adapter_ref` 完整 CI 覆盖（既有 `adapter_ref` 复用与 `MERGE` 派生、ref-only 策略 `allow_adapter_path=False`、非 Adapter 类型/跨项目/双来源/缺 ref 拒绝）。|`test_18_adapter_ref_ci_paths_and_ref_only_mode`（覆盖全部上述正反例）|
|9|死代码与不变量清理：清除未用导入与未用局部变量/参数（AST 局部存储扫描 0 未用项）。`authorize_project` 默认 fail-closed：`CandidateModelService` 未提供 callable 且未显式 `allow_unscoped_projects=True` → 构造时 `PROJECT_AUTHORIZER_REQUIRED`；`_authorize` 对 falsy（`False` 或 `None`）拒绝且属性被后置篡改仍 fail-closed；router `authorize_project=None` 构造时拒绝。`QUANTIZE` 源目录文件在解析后记录 `_files` 基线并核对 `artifact_digest`，在 `_publish_batch` 提交事务内再次逐文件重哈希比对（同时比对 ultimate base 与 adapter 源），源字节漂移则 `SOURCE_BYTES_CHANGED_DURING_TRANSFORM` 回滚且失败回执如实记录 `source_unchanged=false`（与 `base_unchanged=true` 区分）。|`test_20_authorize_fail_closed_and_quantize_source_byte_toctou`（service/router None 拒、False/None 返回值拒、属性篡改后仍 fail-closed；`QUANTIZE` 正常回执 `source_unchanged=true`；故障注入在真实 Q8 暂存完成后向源目录写外部漂移文件，提交前真实重哈希捕获，报 `SOURCE_BYTES_CHANGED_DURING_TRANSFORM`、0 发布、基座未变而源变化被区分记录）+ `test_r6_selection_08b.py` wrapper 默认无 authorizer 拒绝|

### P2 修复轮新增验证计数（精确日志核对）

- **Python 新测试文件**：4 文件现共 **30 tests**（原 19 项全部保留并通过 + 新增 11 个 P2 测试方法），包模式 `python -m unittest tests.adapters.test_r6_onednn_compat tests.workflow.test_r6_selection_08b tests.models.registry.test_r6_08b_candidates tests.models.registry.test_r6_08b_web_fixture` 实跑 **Ran 30 tests — OK（30/30 PASS）**；协调者亦独立复跑后端 30/30 与前端 10/10 全绿（协调者消息确认）。
- **回归套件（原 172 项回归子集 0 删除）**：与 P2 前完全相同的 29 文件集合重跑：Batch A 由 134 增至 **145 / 145 PASS**，Batch B **38 / 38 PASS**（不变）；两批文件无交集，合计 **183 个唯一测试 PASS、0 fail / 0 error**（其中原 172 项测试方法全部原样包含且全部通过）。`test_r6_08b_candidates.py` 行尾空白已清理，代码/测试文件 0 行尾空白，`git diff --check` clean。
- **前端与类型**：`r6-candidate-models.test.tsx` **10/10 PASS**；`npm --prefix apps/web test` 官方全量 **258 tests / 258 pass / 0 fail / 0 skipped**（exit 0；含本任务 10 项及并发代理新增测试）；`tsc --noEmit -p apps/web/tsconfig.json` **exit 0**。
- **真实工程探针**：最终轮 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-engineering-r6`（QAT/PTQ/mixed/AR01 重载与 FP16/Q8/Q4 指标、merge MAE `2.8837652266133773e-08`、基座不变量与 r4 完全一致；`source_sha256` 9 文件与当前磁盘逐一核对 **9/9 MATCH**，摘要自哈希校验通过）：
  - 原始 r6 `report_digest` = `a56a90cbe7b8f49edb079339d950f0626e94180c4fd828a965bc999a9677c10e`
  - 仓内 `08B-engineering-summary.json` 自校验 `report_digest` = `4f0407cd3366edf1b811c26e318b1699cd0544048b6658ec2ab5e83acb61fb2f`
- **真实 Chromium 1280/390（r4）**：版本 `151.0.7922.34`，checks **92 / 92 PASS**（0 fail，`completed=True`），新增覆盖真实 UI 精度预检按钮流程与「查看 FP16 时撤回当前采纳 Q4」落库 ref 绑定检查；原始报告 `report_digest` = `9c3345a31db77fd9642c5d2cba6ee0da9c095507f167135a3572f9ffa04e359a`（路径 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\08b-browser-r4\evidence\browser-report.json`）；仓内 `08B-browser-report.json` 自校验 `report_digest` = `ef5206068d16c114d5765661daf048780b26df90fdbf0a401e0678cf0da49580`。

## 12. 未提交工作树精确文件 SHA-256 绑定表（供独立 Review 锁定审查对象，P2 轮最新）

本任务未执行 git commit；集成/审查请以本表 21 个文件的精确字节内容为准（`08B-candidate-quantization.md` 为本表所在文档自身，不列自身哈希；若后续修改任一列出文件，SHA-256 改变须复审与重跑受影响验证）。

|文件（相对仓库根）|SHA-256|
|---|---|
| `src/xmodel_ext/models/registry/candidates.py` | `c67c88824b057baecab03eb391772329fbe96df32162418f9b27cb93f6356b7e` |
| `src/xmodel_ext/workflow/selection.py` | `5d72679cfdca6bf97604fad296942504869e90aa06548f8bafbc4e003e8cad68` |
| `src/xmodel_ext/adapters/quantization/engine.py` | `1545b81f89f1e9fed06f3f744ab8b3b84dd9ac855be411fbc116b75a80a23bbb` |
| `src/xmodel_ext/adapters/quantization/ptq.py` | `b9009e4bc62570c0db39c465055ff991456322a7ce8e1c74283405a209aaf75a` |
| `src/xmodel_ext/adapters/quantization/advanced.py` | `dc719f4e32003ccff0b5c0d1b015411bf59bc5cd711d2ae7e0020cedbc4a5ed2` |
| `apps/web/src/models/index.ts` | `641d810b5e834c602ff7d68c07213d0fa86aca63375b138e8fadcf4a0ccf675b` |
| `apps/web/src/models/candidateTypes.ts` | `e3269309e8e8d3e39a4ba2f63e279307185715b977cd6a65426bd0de42471b10` |
| `apps/web/src/models/candidateModel.ts` | `7a7cf52607afd68cd7aa319f3ed7c9572322ea56eea0511fa4ccd034f210a0ef` |
| `apps/web/src/models/candidateClient.ts` | `875e70f8df49d83f91571a555f2c19bc0e0cd978561cbffa2df166f324f41441` |
| `apps/web/src/models/CandidateModelsPanel.tsx` | `bf49e56abeb3e5a8605f6b667707df0c9330f3d633c80fbee6a0b624453597da` |
| `apps/web/src/models/CANDIDATE_MOUNT.md` | `1bb039dcb5783e0968118dc251357f87f6cc2d37fd8ce46efbcc4e51153ddfc8` |
| `tests/adapters/test_r6_onednn_compat.py` | `d2de4cf4e184c149b04937f44ceec8462c7facc3359eb5efc519e39f05c09668` |
| `tests/models/registry/test_r6_08b_candidates.py` | `6b5e06f5ea73704c4775acbe44d70b57efa7f358d53071e91880fbe73214b732` |
| `tests/models/registry/test_r6_08b_web_fixture.py` | `6966e29b189889af0181d5f7be2b37cccb501979dbcb4cb96827cdc5a1229b9c` |
| `tests/models/registry/fixtures/r6_08b_web_fixtures.json` | `0696a437851f6c6dbdeb4c95eabecaa62ac439edebf9ba584cc85b69c4e49a6f` |
| `tests/models/registry/r6_08b_engineering_probe.py` | `26d98cd0927d7b68cd67135b3fb5cc186df35a9422158a6a680a50f9ca434af2` |
| `tests/workflow/test_r6_selection_08b.py` | `ad7da0ad0c6c17c7d60d15a2c7f8d143808482f43d70c4b9b4115afb9d7ec7c3` |
| `tests/ui/integration/r6-candidate-models.test.tsx` | `484aefa40a60c92e6763ebb51d03172e8f657fc7a6f9fdea13f4a5ab73b4784f` |
| `tests/ui/integration/r6_08b_browser.py` | `532f0dd47d031bafd3d65dc46810f696c0427c401b6c48e4dc22fc7027050d7b` |
| `docs/evidence/r6/08B-engineering-summary.json` | `3dd7ca92e4d9525ee0c47c661b9470cc9fbc4de4271dddb262a96592875de8ca` |
| `docs/evidence/r6/08B-browser-report.json` | `0391741a605e9c7aef601b7f17cac819532c7eb0a3ba38c2ce6aa7db0fc94f2e` |
