# 外部集成实测记录（R6 delta-01 · D05）

> 原则：能真跑的用隔离目录/隔离数据库真跑；不可用的如实记录缺失条件 / 已完成范围 / 实际错误 / 恢复步骤 / 最小复验命令，**绝不把不可用的真实集成标成 PASS**。
> 机器可读记录：`external-integrations.json`（由 `tests/api/test_r6_delta_external_integrations.py` 在 `XMODEL_EVIDENCE_DIR` 下写出）。

| 集成 | 状态 | 已完成范围 / 实际错误 | 缺失条件 → 恢复步骤 | 最小复验命令 |
|---|---|---|---|---|
| Google Drive 结果目录（rclone） | **PASS（真实）** | 在用户自己的 `gdrive:` 远端上完成一次完整往返：提示包导出（`rclone copy`，`transport_mode=RCLONE`、`runner_mode=REAL_RCLONE`、`real_drive_verified=true`、`verified_files=3`）→ 独立 `rclone lsjson -R` 读回与本地 3 个文件一致 → 把合成回传目录上传到同一远端 → 产品用 `copyto --immutable` 拉回（`REMOTE_PULL_VERIFIED`、`real_drive_verified=true`、README 上下文识别、映射 `{zh_src→my_tgt}`）→ `accept_return` 登记数据集 revision 1（`training_authorized=false`）→ `purge` 只删本次时间戳隔离目录，事后 `lsf` 确认 `probe_folders_left=[]`。rclone v1.75.1，63.1 s | — | `XMODEL_R6_REAL_INTEGRATIONS=1 PYTHONPATH=src .venv/Scripts/python.exe -m unittest tests.api.test_r6_delta_external_integrations.DriveRealRoundtripTests` |
| README 解析 | **PASS（真实文件）** | 对本机 HF 缓存里真实的 `BAAI/bge-small-zh-v1.5` 模型卡（frontmatter `license: mit`）走模型导入 preview，`license=mit`、`license_source=README_FRONTMATTER` 被识别 | — | `… -m unittest tests.api.test_r6_delta_external_integrations.OfflineRealChainTests.test_02…` |
| 外部提示词导入 | **PASS（真实链）** | 真实导出的交接包 `PROMPT.md` 作为外部提示导入 Chat 会话：草稿 `source=EXTERNAL_IMPORT`、不含 `run_id`、`execution_started=false` | — | 同上 |
| 旧版状态库兼容/恢复 | **PASS（真实）** | 用验收基线代码 `686eb44`（`git archive`）创建状态库（项目、目标、R41 模板），当前代码直接打开同一 SQLite：项目列表、目标、模板列表全部按原 id 服务；本增量未改任何表结构（`state.py` 差异仅函数签名） | — | `… -m unittest …OfflineRealChainTests.test_04…` |
| 真实 COMET | **BLOCKED** | `ModuleNotFoundError: No module named 'comet'`；本机也没有缓存 COMET 模型 | 需用户确认：安装 `comet` 并下载 `Unbabel/wmt22-comet-da`（~2.3 GB）；正式 DEV_SELECTION 集 → 确认后安装、下载、以 `XMODEL_R6_COMET=1` 运行评测测试 | `.venv/Scripts/python.exe -c "import comet"` |
| LLM 对话生成计划 | **NOT_RUN** | 本机无本地 CausalLM（HF 缓存仅 bge-small）、无任何 LLM API 凭证；真实 LLM 不可用 | 放置用户确认下载的本地 CausalLM 或配置 API worker；对话草稿链路本身已离线验证为失败关闭（见下行） | `.venv/Scripts/python.exe tools/llm_draft_worker.py --model <本地 CausalLM 目录> < request.json` |
| LLM 辅助创建方式/评测 | **NOT_RUN** | 同上；确定性 source-draft 解析（`/studio/eval/source-draft`）是已执行路径并在闭环中使用 | 同上 | `POST /api/v1/projects/{pid}/studio/eval/source-draft` |
| 内部 teacher 生成 | **NOT_RUN** | 真实调用生成工作台（无 teacher provider）：`plan` HTTP 200，`runs` HTTP 200，运行 `cancel_reason=LOCAL_TEACHER_NOT_CONFIGURED`、`candidates=[]`——如实记录，不计为生成结果 | 注册用户确认下载的本地 teacher 模型为 `teacher_provider` | `POST /api/v1/projects/{pid}/generation-studio/runs` |
| LLM 草稿 worker 失败关闭探针 | **PASS（夹具探针，非真实 LLM）** | 真实 worker 进程加载 tiny 随机权重模型，输出非 JSON 被拒绝（非零退出）；`REAL_LLM` 仍为 NOT_RUN | — | 同 test_03 |
| 06F 上游 LLaMA-Factory 后端 | **NOT_RUN** | `ModuleNotFoundError: No module named 'llamafactory'`；仓内 native HF 后端是已执行路径（真实 CPU 步数见 `p1-execution-coverage.md`，GPU 见 `hardware-validation.md`） | 在独立环境安装 llamafactory 并配置 06F 后端端点 | `.venv/Scripts/python.exe -c "import llamafactory"` |
| 真实训练后端调用 | **PASS（CPU，真实）** | `native_hf.train` 在 worker 子进程里真实执行（优化器步、checkpoint、续训），见 `p1-execution-coverage.md`；GPU 端 BLOCKED | — | `tests/api/test_r6_real_cpu_closed_loop_api.py` |

复验整文件（真实门禁打开时才会触碰 Drive，且只写一个时间戳隔离目录并在结束时删除）：

```bash
XMODEL_R6_REAL_INTEGRATIONS=1 XMODEL_EVIDENCE_DIR=<dir> PYTHONPATH=src \
  .venv/Scripts/python.exe -m unittest tests.api.test_r6_delta_external_integrations
```

未设置门禁时 Drive 用例 skip 并记录原因，其余记录照常写出；全量套件以未设置门禁的方式运行。
