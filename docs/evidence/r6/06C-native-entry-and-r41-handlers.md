# R6 06C / R41 · 正式原生训练入口与 D1/D2 处理器（独立复审证据）

## 范围

把「原生 HF 训练（Hy-MT3 1.8B FP16 LoRA / 7B NF4 QLoRA / J 续训）」与 R41 D1/D2 从研究脚本接成服务端注册、可经统一 Web 派发的正式入口，同时保持 R6 约束：仅小型工程步数、不得抢占既有 V100 研究队列、凭证不落盘、未准入不执行。

## 实现（本提交）

| 文件 | 内容 |
|---|---|
| `src/xmodel_ext/workflow/service.py` | 受控原生处理器注册表 `register_native_dag_handler` / `unregister_native_dag_handler`；内建 `native_hf.train`、`r41.d1.mine_fit_errors`、`r41.d2.preference_pair`；`execution_mode="native_hf"` 派发（浏览器只能传已注册字符串名）；服务端自有配置分两层——`native_handler_options`（JSON 静态、写入 digest 绑定的 `submission.json`、递归拒绝密钥样键）与 `native_handler_callables`（仅内存、从不序列化）；`register_native_service_configurator` + 环境变量 `XMODEL_EXT_NATIVE_WORKER_CONFIG=module:function` 让 06A 隔离 worker 子进程在启动时重建处理器；`fit_credential_provider` 在处理器执行时取凭证；R41 节点参数在无 `effective_config` 时的编译回退（步数上限 64、`LONG_TRAINING_BUDGET_REFUSED`、未知/歧义参数拒绝） |
| `src/xmodel_ext/workflow/hymt.py` | FIT 凭证 **stdin 内存通道**：生产 `fit_credentials` 永不写入 `job.json`，父进程 → 06C worker 经 stdin 管道传递（schema `xmodel.r6.fit-credentials-stdin.v1`，≤256 KiB），双来源不一致拒绝 `AMBIGUOUS_FIT_CREDENTIAL_SOURCE`；收据只记 `fit_credentials_channel=STDIN_PIPE_NOT_PERSISTED`；队列空闲探针与 `native-terminal.json` 落盘复核（`3f608b5` 已复审 PASS）保持不变 |
| `src/xmodel_ext/workflow/plan_compiler.py` | tokenizer 规范身份 = 06C `_tokenizer_obj_digest`；05C/旧版文件摘要仅在证明为同一文件时作为别名桥接（`WRONG_START_J`） |
| `src/xmodel_ext/workflow/r41_preference.py`（新） | D1 独立 FIT 挖掘（不回落 C 池）、冻结学生、盲审、J StartRef pin；D2 完整参数映射（别名/未知/冲突拒绝）、预算上限（64 步 / 512 draws）、CUDA fail-closed `CUDA_NOT_ADMITTED`、R41 冻结拓扑 `template_from_r41`（`auto_execute=False`） |
| `src/xmodel_ext/adapters/training/preference_trl.py`、`data/processing/preference.py`、`contracts/builtin.py` | D2 参数映射与预算编译、派生 warmup（默认 warmup 按小步数预算钳制并如实上报 `warmup_steps_derived`）、偏好数据处理、内建契约 |
| `apps/web/src/RunPreflight.tsx`、`api.ts` | 前端原生派发选项：注册名白名单（三个内建名）、facts 中 `approve_gpu` / 凭证 / 密钥样键一律拒绝、未知执行模式拒绝 |

## 测试（当前工作树实测）

| 套件 | 结果 |
|---|---|
| `tests/api/test_r6_native_execution_integration.py`（含真实 06A worker 子进程 E2E：服务端配置的探针在 worker pid 运行、忙队列在创建 job 目录/Popen 之前拒绝 `GPU_QUEUE_NOT_IDLE`） | 11/11 |
| `tests/adapters/training/test_native_hf.py`（含 `FitCredentialsStdinChannelTests`） | 40/40 |
| `tests/adapters/training/test_r6_preference_trl.py` | 17/17 |
| `tests/workflow/test_r41_preference_handlers.py` | 11/11 |
| `tests/workflow/test_r6_tokenizer_identity.py` + `tests/contracts/test_r41_template_enrichment.py` | 11（1 skip） |
| `tests/workflow/test_r6_r41_boundary_replay.py` | 14 |
| 前端 `r6-native-hf-dispatch.test.tsx` / `r6-preflight.test.tsx` | 4/4、16/16 |

## 独立复审

独立复审（只读、独立执行；对象为工作树 HEAD `a3a477b` 之上的本 delta）：**PASS（P0=0 / P1=0 / P2=0 / P3=5）**。复审方独立复跑上表全部套件，并自写约 90 个负例探针：

- **凭证落盘**：经 stock `create_app` 真实派发 native_hf run，请求体带标记密钥 → 扫描 runs 目录、`workspace.sqlite3` 全字节、run view events **零泄漏**；submission.json 无凭证；view 事件中 token 类键被 `***REDACTED***`。
- **提权**：native 模式下 `engineering.*`、`os:system`、模块路径、大小写变体、未注册名全部拒绝；facts / 节点参数中的 `approve_gpu`、`allow_cpu_fixture`、`device` 均不可达权限位；前端对 `__proto__`、嵌套 `approve_gpu`、`API_KEY`、list 套凭证全部拒绝。
- **worker 边界**：非法 bootstrap spec 全拒；坏 bootstrap 模块 exit 66（fail closed）。
- **D1/D2 伪造链**：即使探针收据与 LIVE_OBSERVED admission 全部伪造，终态仍是 `CUDA_NOT_ADMITTED`（绝不执行）；65 步、576 draws、字符串步数等全拒。
- **R41 冻结拓扑**：12 节点、边、slots、条件逐字保持；800 步仅出现在显式 `frozen_research_preview` 的参数默认中且服务端硬钳 ≤64 不可执行。

### P3 处置

| # | 发现 | 处置 |
|---|---|---|
| 1 | 密钥键递归拒绝可被嵌套列表 `[[{...}]]` 绕过 | **已修**：list/tuple 分支对任意元素递归（`_reject_secret_native_static_keys`，带深度上限）；测试 `test_08` 新增 `[[{"credential":…}]]`、`[[[{"private_key":…}]]]` 用例 |
| 2 | 密钥键提示表可被 Unicode 大小写折叠 / camelCase 绕过 | **已修**：键先 NFKD + casefold 并去分隔符再匹配（`_normalized_native_static_key`）；测试新增 `PrivateKey`、`credentİal`、`passwÖrd`、`api-key`、`access.token` |
| 3 | `run_d2_comparison` 自身无预算上限（仅经 `compile_d2_specs` 时受钳） | **已修**：上限下沉到 `_compile_d2_pair_specs`，对编译后的 spec 本身校验 64 步 / 512 draws；测试 `test_r6_d2_ceiling_holds_for_direct_pair_compiler_callers` |
| 4 | 前端注册名白名单硬编码，可能与服务端注册表漂移 | **接受**：漂移方向是 fail-closed（服务端新增处理器后浏览器会拒绝，需同步发版），无安全影响；记入交付遗留 |
| 5 | manifest-only tokenizer 别名路径（`model_dir=None`）不做磁盘核验 | **接受并记录**：当前仓库无生产调用方使用该组合（原生处理器恒传 `model_dir`；05C 的别名摘要来自导入时已验证的记录）；返回值已带 `mode="manifest_file_aliases_only"` 供调用方区分 |

## 未证明（NOT_RUN）

- 真实 GPU / V100 队列空闲探针与 CUDA 训练本体：本机无 GPU，V100 被外部 `r42-queue-v2` 占用（不得抢占）。
- 真实 FIT 凭证准入、D1 挖掘全流程、冻结学生 + 盲审全链路：需要真实凭证与模型权重。
- 1.8B LLaMA-Factory / TRL 大步训练：未运行（D2 CPU FP32 路径有小样本测试通过）。

本证据不含任何真实训练结果，不宣称模型质量、移动端或发布就绪。
