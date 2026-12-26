# R6 07A · 环境注册与探测证据（EnvironmentRef → CapabilitySnapshot）

## 1. 节点合同、测试主体与边界

- L3 卡：`L3.md` §07A；`dag.json` node `07A`：`depends_on=["01C"]`，`resource=IO`，`review=required`，落点 `src/xmodel_ext/workflow/df13_cuda.py`、`apps/web/src/environments`。
- 合同：`EnvironmentRef → CapabilitySnapshot`。实现：本地及远端 SSH 配置引用，展示 CPU/GPU、存储、缓存、驱动、框架；短进程独立探测。异常：失败标未知，API 不持有 CUDA，不存裸密钥。验收证据：本地及远端快照与退出。
- 测试主体：
  - 工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`），HEAD `ab2c973b73524e6df87991ee9fda3e7e1ba54204`。
  - **共享树 `src/xmodel_ext/workflow/df13_cuda.py` 含其他并行任务（06C）的未提交改动**（`git diff --stat`：+146/-15；测试运行时工作树整文件 SHA-256 前 16 位 `a0f7c711f4b3321a`）。本轮 07A 测试直接在该工作树版本上运行并全部通过；`environments.py` 无未提交改动（SHA-256 前 16 位 `aef1bada6938cd15`）。本轮未改生产代码、未提交。
  - Windows 10.0.26300 x64，`.venv` Python 3.13.12，torch 2.10.0+cpu（`torch.cuda.is_available()=False`），Node v24.21.0 + tsx v4.21.0。未安装依赖、未做真实 SSH、未访问 GPU/远端。
  - 本文不宣称独立 review。

## 2. 实现与集成提交

|提交 SHA|说明|落点/作用|
|---|---|---|
|`a91471173ae3272b7f0534beee47a1e316527349`|feat(r6): implement 07A persistent environment probes|主实现：新增 `src/xmodel_ext/workflow/environments.py`（1576 行）、`apps/web/src/environments/{EnvironmentPanel.tsx,client.ts,controller.ts,index.ts,types.ts}`、`tests/workflow/test_r6_environments.py`（886 行）、`tests/ui/integration/r6-environments.test.tsx`（574 行）；`df13_cuda.py` 追加 07A 探测 helper（+277），`state.py` 增加 `environment_revisions` 持久化（+36/-6）|
|`71dd8ea0b0ac4581965fa1960ebf35c65f00f000`|feat(r6): integrate wave four services and browser journeys|在 `service.py`/`api/__init__.py` 接 `GET/POST /environments`、`GET /environments/{id}`、`POST .../probe`、`GET .../snapshot` 并新增 `test_r6_import_environment_api.py`|

注：`df13_cuda.py` 后续另有已提交与未提交演进（如 06C 相关），本轮测试绑定的是上述 HEAD + 工作树 `df13_cuda.py` 状态。

## 3. 输入输出摘要

- **输入（`environments.py`）**：
  - `EnvironmentRef`（`{project_id, id, kind?, revision?, digest?}` 形状校验与 roundtrip）与 `EnvironmentSpec` / `EnvironmentRecord`。
  - 传输配置：`local`（本地短进程）或 `ssh`（`SshConfigRef`：仅引用 `host_alias`、`user`、可选 `identity_file`/`config_file`/`port` 等，生成 `ssh` argv，禁止 `sshpass`、禁止密码/内联私钥字段，拒绝 shell 注入字符如以 `-` 开头的参数或非法字符）。`storage_paths`/`cache_paths` 声明存储与缓存路径。
  - 持久化：`PersistentEnvironmentRegistry` / `EnvironmentManager`（底层 `StateStore` `environment_revisions` 侧表，append-only revision + `expected_revision` CAS，`digest` 为 canonical 摘要；跨项目不可见）。
- **输出 `CapabilitySnapshot`**（`to_dict()`，字段与契约）：
  - `ref`（EnvironmentRef，含环境配置 `revision` 与 `digest`）、`state`（READY / HOLD 等；任何观测缺失/失败/过期/无 CUDA 的训练候选判定为 UNKNOWN / HOLD，不补 0）、`reasons`（如 `ENVIRONMENT_NOT_PROBED`）、`sampled_at`、`ttl`/`stale` 判定、`training_authorized=False`。
  - 能力域 `CAPABILITY_DOMAINS`：CPU/GPU、存储、缓存、驱动（driver / nvidia-smi）、框架（python/torch/CUDA 版本等）与能力 digest（`capability_digest` 排除瞬时读数如剩余显存/磁盘、采样时间与展示字段、凭据路径等易变/敏感信息，只绑稳定能力身份）。
  - `exit`（子进程退出证据）：记录执行 transport（`local`/`ssh`）、`returncode`、超时/异常信息（如 `TimeoutExpired`、`OSError`、exit 255 / 127）与 stderr 摘要等。
- **短进程与隔离机制**：
  - `build_local_probe_argv` / `build_ssh_probe_argv` 均为 list argv、`shell=False`、设置超时、干净 env；子进程脚本由 `build_environment_probe_script` 生成（内部合并 `nvidia-smi` 查询与 `torch` 能力观测）。
  - `df13_cuda.py` 07A helper：`nvidia_smi_query_argv`（白名单校验可执行名，拼 `--query-gpu=... --format=csv,noheader,nounits`）、`parse_nvidia_smi_csv` / `parse_nvidia_smi_header`、`build_cuda_probe_script`（自包含子进程源码）、`observe_cuda_subprocess(*, python_executable=None, timeout=20.0, runner=None, nvidia_smi="nvidia-smi")`（子进程内跑 nvidia-smi 与 torch，**父进程/API 不 import torch、不持有 CUDA**）、`probe_capability_snapshot`（`df13_cuda.py:359` 桥接 `environments`）。
  - 子进程执行由 `default_probe_runner` 通过 `subprocess` 短进程完成，跑完即退出，不在 API 进程驻留 CUDA context。
- **前端 `apps/web/src/environments/`**：`createEnvironmentClient` 走受控 REST（list/register/get/probe/snapshot），严格解析 `EnvironmentRecord`/`CapabilitySnapshot` 并拒绝跨项目 payload 与疑似裸密钥；`controller.ts` reducer + controller 处理加载、项目切换隔离、probe 竞态与失败；`EnvironmentPanel.tsx` 展示本地/远端快照与 `exit` 证据、HOLD 原因（stale/空/SSH 断连/无 CUDA 均不补 0）。

## 4. 本轮真实运行的 focused 测试

|cwd|命令|实测结果|
|---|---|---|
|仓库根|`PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests/workflow -p "test_r6_environments.py" -v`|**27/27 PASS（OK）**，`Ran 27 tests in 1.445s`|
|仓库根|`PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover -s tests/api -p "test_r6_import_environment_api.py" -v`|整文件 **3/3 PASS（OK）**，`Ran 3 tests in 7.043s`；07A 专项 `test_environment_register_probe_restart_and_revision_invalidation` PASS|
|`apps/web`|`./node_modules/.bin/tsx --test ../../tests/ui/integration/r6-environments.test.tsx`|**9/9 PASS**，fail 0，skipped 0；`duration_ms 5874.1768`|

0 failures、0 errors、0 skipped。

**真实执行的本地子进程证据（非纯 mock）**：
- `test_default_runner_real_short_local_python_exits_without_gpu`：真实调用默认 runner 启动**本机短寿命 Python 子进程**并正常退出（无 GPU、shell=False）。
- `test_environment_register_probe_restart_and_revision_invalidation`（TestClient + 真实 SQLite + 真实本地探测流程）：注册 `transport="local"` → `POST .../environments/local/probe {}` 在本机 CPU-only（无可用 CUDA）环境下真实执行探测并返回 `state="HOLD"`、`training_authorized=false`、`sampled_at` 非空；新建 `ApplicationService` 重开根目录后 `GET .../environments/local` 与 `GET .../snapshot` 持久化 digest 与快照仍在；无 `expected_revision` 重复注册返回 409，带 `expected_revision=1` 升到 revision 2 后旧快照失效（`reasons[0]=="ENVIRONMENT_NOT_PROBED"`）；提交 `password` 裸密钥返回 422。
- 其余 SSH / nvidia-smi / torch CUDA 观测用例均使用 `RecordingRunner`（fake runner）或 `patch` 的子进程/导入替身，**不触达真实远端或 GPU**（测试文件 docstring 明确声明）。

## 5. 故障/回滚覆盖

- **四类必测异常**（`FourRequiredFailureModesTests` 4/4 PASS）：
  - `test_empty_environment_unknown_hold_and_no_subprocess`：空环境/未探测快照标 UNKNOWN/HOLD，且不触发任何子进程调用（RecordingRunner 零调用断言）。
  - `test_ssh_disconnect_timeout_and_exec_error_unknown_hold`：模拟 SSH exit 255（`Connection timed out`）、`subprocess.TimeoutExpired`、`OSError`（找不到 ssh）、远端 `python3` 缺失 exit 127 → 全部标未知/HOLD，`snap.exit["transport"]=="ssh"` 且保留退出/错误证据，绝不返回 READY。
  - `test_no_cuda_fresh_sample_still_unknown_hold`：即使采样时间新鲜，无 CUDA 观测仍 HOLD（不被时间新鲜掩盖）。
  - `test_stale_snapshot_unknown_hold_dynamic_recheck_and_audit_retained`：过期快照判 stale/HOLD，动态重算年龄与 ttl，历史审计记录保留。
- **裸密钥与注入拒绝、不落库**（`test_raw_secret_rejection_and_never_persisted`、`test_ssh_config_reference_argv_and_injection_rejection`）：`password`、`private_key` 内联值、恶意 host/user/路径字符串在持久化前拒绝，DB 与序列化结果不含裸密钥；HTTP 422 亦实测。
- **API 进程不持 CUDA 与无 shell 隔离**（`ProbeArgvAndSubprocessIsolationTests` 4 项、`Df13CudaProbeHelperTests` 2 项）：断言跨模块导入与 fake probe 过程中 API 父进程 `sys.modules` 不引入 `torch`；`default_probe_runner` 强制 `shell=False`、timeout、干净 env；带空格 Python 路径用 list argv 正确传递；`df13_cuda` 子进程脚本合并 `nvidia-smi` UUID 与 `torch` 能力，缺 `nvidia-smi` 或 CPU-only torch 时优雅降级为未知/无 CUDA。
- **快照不变量与缓存失效**：`test_capability_snapshot_invariants_enforced`、`test_capability_digest_excludes_transient_readings_time_display_and_credentials`、`test_manager_revision_change_invalidates_old_cached_snapshot`、跨项目 ref 篡改拒绝与分页过滤（`RegistryAndIdentityTests`、`SnapshotInvariantsAndCapabilityContractTests`）全部 PASS。
- **门控与路由体**：`test_require_fresh_capability_gate` 验证训练门控拒绝 stale/非 READY 快照；`test_probe_for_route_body_shapes_and_project_binding` 验证 HTTP 请求体形状与项目绑定。
- **前端 9 项 tsx PASS**：严格解析器 fail-closed；`evaluateSnapshot` 将 stale/null/非 CUDA 观测标 UNKNOWN/HOLD 且不补 0；提交前拒绝裸密钥/注入串；HTTP client 拒绝跨项目 payload/密钥；纯视图渲染 READY 与四种 HOLD/exit 证据；reducer/controller 处理跨项目隔离、probe 竞态、断连失败与 probe 请求失败（绝不标 READY）；SSR 渲染无网络外壳。
- **回滚语义**：07A 环境注册为 append-only 侧表 revision，配置更新失败/冲突不覆盖当前 revision；探测失败不改写环境注册记录，只追加一条 HOLD/UNKNOWN 能力快照（审计保留），无破坏性回滚需求。

## 6. 未证明项与 NOT_RUN（严格区分代码/fixture 与真实远端/设备）

- **真实远端 SSH 快照 NOT_RUN**：本轮所有 SSH 探测、SSH 断连/超时均为 `RecordingRunner` / patched subprocess 的合成 `CompletedProcess`；**未对任何真实主机（包括 LAN200 `192.168.100.200` / V100）发起 SSH 连接或采集真实远端 CapabilitySnapshot**。L3“远端快照”的真实远端部分 = **NOT_RUN**。
- **真实 GPU / nvidia-smi 观测快照 NOT_RUN**：本机为 CPU-only 环境（torch 2.10.0+cpu，`cuda.is_available()=False`）。所有带 GPU/nvidia-smi CSV 的快照均来自合成 CSV/合成子进程 stdout；未运行真实 `nvidia-smi` 查询真实 GPU UUID/显存/驱动 → **NOT_RUN**。
- **本地真实快照的覆盖边界**：本机真实短子进程与本地 probe 已跑通，但因本机无 GPU，其真实快照结论是 CPU-only 下的 **HOLD（无可用 CUDA、training_authorized=False）**，**没有本机 READY GPU 能力快照实测证据**。
- **API 进程不 import torch 的范围**：测试断言覆盖 `environments`/probe 路径与 fake probes；本轮未对整个 FastAPI 应用所有路由（含 06C/08B 等其他模块懒加载路径）做长期运行 torch 驻留审计，仅就 07A 探测链路证明 API 父进程不加载 torch/CUDA。
- **前端 UI 为 mock fetcher + SSR**：`r6-environments.test.tsx` 显式声明全部 payload 为 mocked response（文件内 `MOCK_BANNER`），非真实 FastAPI + 浏览器联调；真实 Chromium 环境页渲染截图本轮 **NOT_RUN**（HTTP 后端联调已由 `test_r6_import_environment_api.py` 进程内 TestClient 覆盖）。
- **独立 review**：`review=required`。后续基础节点独立复审结论 **PASS（P0=0 / P1=0）**。P2-2：持久化环境快照曾被接受为「可解析但非规范 JSON」，已改为要求 `canonical(snap.to_dict()) == snapshot_json` 且内嵌 ref 等于完整查询到的 EnvironmentRef（提交 `a2d87d4`，`PersistentEnvironmentSnapshotIntegrityTests`）并经复审方独立 VERIFIED；遗留 1 条 P3：快照内容摘要残差（快照从不授予能力，非阻断）。本文其余内容仍为 Builder 测试证据。
