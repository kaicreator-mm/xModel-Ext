# R6 07B · 队列与租约恢复证据（job + deviceUUID → leaseGeneration）

## 1. 节点合同、测试主体与边界

- L3 卡：`L3.md` §07B；`dag.json` node `07B`：`depends_on=["07A"]`，`resource=CPU`，`review=required`，落点 `src/xmodel_ext/workflow/state.py`、`src/xmodel_ext/workflow/recovery.py`、`src/xmodel_ext/workflow/gpu_slot.py`。
- 合同：`job + deviceUUID → leaseGeneration`。实现：结合 `#99`，物理卡串行，CPU 并行，所有者心跳和进程显存核对，空闲唤醒、服务器时区和等待原因。异常：不确定则等待，不杀外部进程，旧代不可提交。验收证据：双工位并发和断电时间线。
- **核心边界声明（按任务要求置顶）**：本轮**没有**真实双物理工位并发运行证据，也**没有**真实机器断电/上电恢复证据；这两项验收证据均为 **NOT_RUN**，**绝不**由 `test_r6_leases.py` 中同名模拟测试推断通过。
- 测试主体：
  - 工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`（分支 `task/i106-r6-local`），HEAD `ab2c973b73524e6df87991ee9fda3e7e1ba54204`。本轮测试时 `state.py`、`leases.py`、`recovery.py`、`gpu_slot.py` 均无未提交改动（含后续已提交的 06A/07C/09A 叠加代码），测试在该整树状态上运行并通过。本轮未改生产代码、未提交、未安装依赖。
  - Windows 10.0.26300 x64，`.venv` Python 3.13.12，torch 2.10.0+cpu（`torch.cuda.is_available()=False`），无 GPU、无真实 SSH、无 `systemctl` 调用、无外网。`leases.py` 落点为新增模块 `src/xmodel_ext/workflow/leases.py`（L3 首选目录列了 `state.py`/`recovery.py`/`gpu_slot.py`，核心管理器在 `leases.py`，`state.py`/`recovery.py`/`gpu_slot.py` 做接线与守卫）。

## 2. 实现与集成提交

|提交 SHA|说明|落点/作用|
|---|---|---|
|`caedd8fd1344b7ced980458ca9432efcb9dcb6b7`|feat(r6): implement 07B device leases and queue recovery|主实现：新增 `src/xmodel_ext/workflow/leases.py`（2803 行）、扩展 `gpu_slot.py`（+361）、`recovery.py`（+20）、`state.py`（+98/-3，升级前 `.pre-r6-leases` 快照与 `task_attempts` 租约代际列等）、新增 `tests/workflow/test_r6_leases.py`（1535 行）|
|`037bdf7773721c234bffa9f966368de37a630930`|feat(r6): deliver durable DAG execution and recovery（06A）|在 `state.py`/`service.py` 将 06A supervisor / DAG 任务领取与 07B `DeviceLeaseManager` 租约代际围栏结合|

注：07B 与 07A 接口衔接点为 `test_07a_capability_snapshot_and_explicit_approval_required`（GPU 租约授予需 07A 新鲜能力快照且显式批准 `approve_gpu=True`）。

## 3. 输入输出摘要

- **核心组件**：`DeviceLeaseManager`（`leases.py:1117`），持久化在共享 SQLite（`StateStore` 同一 `workspace.sqlite3` 或独立路径）的队列表与租约侧表（`job_queue`、`device_leases`、`lease_events`、`device_status`、`job_receipts` 等，详见 `07C-resource-eta.md` 与 `leases.py`），按 `device_uuid`（物理卡 UUID，而非项目内逻辑别名）做互斥键；CPU 任务不占 GPU 租约，可并行。
- **输入**：
  - `enqueue(job_id, project_id, *, kind=None, device_uuid=None, priority=0, depends_on=(), deadline=..., timezone=..., stop_after=..., ...)`：项目归属、优先级、依赖、截止窗口、时区与 `stop_after` 合作边界。
  - `acquire(job_id, device_uuid=None, *, owner, ttl_seconds=None, approve_gpu=False, ...)` / `claim_next(owner, *, kind=None, device_uuid=None, project_id=None, ...)`：申请指定物理卡租约。
  - `heartbeat(job_id, owner, generation, *, ttl_seconds=None, workload_pid=None, ...)`、`commit_stage(job_id, owner, generation, stage_id, receipt, *, verify_artifact, ...)`、`release(job_id, owner, generation, *, state="SUCCEEDED", ...)`、`reconcile(*, now=None, auto_requeue=False, tracked_units=(), cache=None)`。
  - 观测器接口：`SubprocessLeaseInspector`（`leases.py:857`）以 `shell=False` list argv 调用短子进程采集 `nvidia-smi` 进程显存、PID 存活（`/proc`）、`systemctl` unit 状态/cgroup PIDs（含 `#99` 留下的 exited/active 残留 unit），通过 `build_lease_probe_script` / `build_lease_unit_action_script` 执行；测试中替换为 `FakeInspector`/`FakeRunner`。
- **输出**：
  - 授予成功返回 `LeaseGrant`（含 `lease_id`/`job_id`/`owner`/`device_uuid`/`generation`（单调递增租约代际 `leaseGeneration`）、到期时间/ttl、token 等）；不可授予抛 `LeaseUnavailable`（`StateConflict` 子类）或在队列中保持等待并写明 `wait_reason` / `effective_wait_reason` 与已等待时长。
  - `commit_stage` / `state.py` 的 stage/finish 接口同时校验 `owner` 与 `generation`：旧代（stale generation）提交被拒绝，保留 `attempt` 历史。
  - `reconcile` / 状态查询输出设备占用、`idle_reason`、队列解释（服务器时区 `server_time_context`、截止窗口与等待原因），以及 unit 回收/阻断决策记录。
  - `gpu_slot.py` 提供 `gpu_lease(...)` 上下文管理器与 `guarded(...)` 装饰器（`LeaseExecution` 封装 heartbeat/commit_stage/finish，异常与退出释放租约，含 SIGTERM handler），并保留旧 `pressure` / `slot` 锁文件检查兼容。
  - `recovery.py` 07B 追加区块（`caedd8f` +20 行）与 `state.py` 集成，把取消/外部等待/暂停转为释放租约并记录游标与 `retry_only`。

## 4. 本轮真实运行的 focused 测试

在仓库根执行：

|命令（`PYTHONPATH=src .venv/Scripts/python.exe -m unittest discover`）|实测结果|
|---|---|
|`-s tests/workflow -p "test_r6_leases.py" -v`|**38/38 PASS（OK）**，`Ran 38 tests in 8.937s`（0 failures / 0 errors / 0 skipped）|
|`-s tests/workflow -p "test_state.py"`（相邻旧 `StateStore` 回归）|**6/6 PASS（OK）**，`Ran 6 tests in 1.667s`|

`test_r6_leases.py` 文件 docstring 明确边界：所有 GPU、VRAM、进程存活、systemd unit 与 SSH 交互均使用 `FakeInspector` 或 `FakeRunner`（`shell=False` argv 契约）；无真实 SSH、无真实 `nvidia-smi`、无 GPU 分配、无真实 `systemctl` 调用、无向外部进程发信号。仅有一项 transport-only 检查运行纯 stdlib `python -I -` 读取测试进程自身的 `/proc` 存在性（与 GPU/systemctl 无关）。

主要实测分组与数量（全部 OK）：
- Schema/安全静态检查 2 项（含旧库快照与双开幂等、`leases` 模块不含 `torch`/`os.kill`/`shell=True`）。
- 跨项目同卡串行与 CPU 并行 3 项；优先级/创建时间/截止排序与依赖门控 3 项。
- 截止/时区/`stop_after` 3 项；外部 GPU 进程与 `#99` 残留 unit 6 项。
- 心跳/reconcile/旧代围栏 6 项；空闲唤醒与模拟断电时间线 4 项。
- 子进程 inspector argv/解析与 fake runner 4 项；07A 能力准入 1 项；`gpu_slot` 守卫 3 项；额外 TOCTOU/时区安全 3 项。

## 5. 故障/回滚覆盖（代码/进程内逻辑层已验证）

- **跨项目同卡串行 vs CPU 并行**：`test_job_deviceuuid_to_leasegeneration_cross_project_same_card_serial` 验证不同项目争用同一 `deviceUUID` 时按物理卡串行授予并递增 `generation`；`test_cpu_parallel_and_unblocked_by_gpu_lease_or_external_gpu_job` 验证 CPU 任务彼此并行且不被 GPU 租约或外部 GPU 作业阻塞；`test_device_status_idle_reason_and_queue_explanation` 验证空闲原因与队列解释。
- **旧租约 / 残留 unit / 外部进程保护**：
  - `test_external_gpu_process_blocks_without_kill_and_wait_duration_grows`：检测到外部 GPU 进程占卡时阻塞并累计等待时长，**不杀外部进程**。
  - `test_99_active_exited_leftover_unit_verified_and_reclaimed`、`test_orphan_unit_sweep_via_reconcile_without_new_job`：对应 `#99` 输入，已退出残留 unit 经验证可回收，reconcile 无新 job 时也能清扫孤儿 unit。
  - `test_uncertain_or_live_units_block_and_are_never_stopped`、`test_failed_unit_reset_failed_and_cleanup_failure_blocks_grant`、`test_expired_lease_vram_low_or_external_process_blocks_reclaim`：unit 状态不确定或仍存活一律阻塞且不停止；清理失败或显存仍高/有外部进程时禁止重授。
  - `test_probe_unknown_or_device_absent_never_grants`：探测返回 unknown 或设备缺席时绝不授予（不确定则等待）。
  - `test_target_server_timezone_and_untracked_foreign_unit_untouched`：未纳管的外部 unit 不被触碰。
- **心跳、TOCTOU 与旧代禁提交**：
  - `test_expired_lease_alive_process_or_unknown_waits_until_clean_exit`、`test_heartbeat_extends_ttl_and_crosschecks_process_liveness`、`test_toctou_heartbeat_during_probe_aborts_unexpired_reclaim`：租约过期但进程仍活或状态未知时等待其自然退出；心跳核对进程存活并在探测期间有并发心跳（TOCTOU）时中止回收。
  - `test_stale_generation_cannot_commit_and_attempt_history_kept`、`test_statestore_stage_and_finish_lease_generation_fence`：旧 `generation` 调 `commit_stage` 或 `StateStore` stage/finish 均被围栏拒绝，历史 attempt 保留。
  - `test_background_heartbeat_thread_stops_on_lease_loss`：后台心跳线程在租约丢失后停止，防止僵尸续约。
- **截止窗口、服务器时区与空闲唤醒**：
  - `test_deadline_timezone_and_server_timezone`、`test_deadline_dispatch_cutoff_and_running_natural_finish`、`test_stop_after_cooperative_boundary_and_resume`：服务器时区解析、派发截止后不再新派发但运行中任务自然完成、`stop_after` 合作边界与恢复。
  - `test_idle_wakeup_releases_waiting_thread_without_polling_timeout`、`test_wait_timeout_reports_server_time_reason_and_duration`：条件变量唤醒立即放行等待线程（无需等满轮询 timeout），超时报服务器时间、原因与等待时长。
- **取消/外部等待与 `gpu_slot` 释放**：
  - `test_pause_and_external_wait_release_lease_cursor_and_retry_only`、`test_guarded_cpu_passthrough_and_gpu_exception_releases_lease`、`test_gpu_lease_context_explicit_finish_unfinished_and_sigterm_handler`、`test_pressure_and_legacy_slot_checks`：暂停/外部等待释放租约并保留游标/`retry_only`；异常路径释放租约，CPU 直通不加 GPU 锁。
- **依赖失败遏制与旧表兼容**：`test_depends_on_gating_and_failure_containment`、`test_dependency_on_legacy_runs_table`、`test_legacy_db_snapshot_and_double_open_idempotent` 验证依赖门控与旧库幂等升级。

## 6. 未证明项与 NOT_RUN（必须严格区分模拟时间线与真实物理事件）

- **真实双工位并发时间线：NOT_RUN**。
  - 单测 `test_power_loss_timeline_two_workstations_and_event_order` 与 `CrossProjectAndCpuTests` 的“两工位”是在**同一 Python 进程内**用两个 manager/owner 身份 + `FakeClock` + `FakeInspector` 模拟的逻辑事件顺序，验证状态机与事件先后顺序。
  - 本轮未在两台独立物理机（或两台独立主机级 worker）上同时运行真实 GPU 作业争用同一张物理卡，未采集跨机时钟与真实进程并发时间线。不得把上述单测称为双工位并发实测。
- **真实断电/上电恢复证据：NOT_RUN**。
  - `test_power_loss_unknown_then_alive_then_clean_recovery_timeline` 与 `test_power_loss_timeline_two_workstations_and_event_order` 是通过 FakeClock 推进时间、切换 FakeInspector 预置返回值（模拟进程消失/仍存活）来重放“断电→重启”的状态序列；**未对任何真实机器拔电、强制关机、重启 OS 或中断真实 GPU 进程**。
  - 真实断电后 SQLite 崩溃恢复（WAL/fsync 在真实掉电下的持久性）、真实残留 `systemd` unit 上电状态核对均 = **NOT_RUN**。
- **真实远端 GPU / SSH / nvidia-smi / systemctl 执行 NOT_RUN**：`SubprocessLeaseInspector` 与 unit action 脚本仅用 `FakeRunner` 验证 argv 拼装与 JSON 解析失败时返回 unknown（`test_local_and_ssh_argv_and_json_parsing`、`test_runner_timeout_or_nonzero_or_bad_json_returns_unknown_observation`）；未在真实 Linux GPU 服务器上执行 `leases.py` 探测/回收脚本（`test_pure_parsers_fail_closed_and_script_sources_compile` 只编译检查脚本源码语法）。
- **真实显存压力与大模型 OOM 下租约行为 NOT_RUN**：本轮不加载模型、不分配 GPU 显存。
- **独立 review**：`review=required`。本地 `docs/` 与 git log 未检索到绑定当前 exact SHA 的 07B 独立审查 PASS 回执；远端 GitHub PR review 状态本轮未联网核实（**NOT_RUN**）。本文不宣称独立 review 通过。
