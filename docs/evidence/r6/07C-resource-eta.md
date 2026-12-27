# R6 07C · 资源监控和估时证据（telemetry → ETA range）

## 1. 范围、落点与边界

本任务在共享工位实施 07C 的只读资源监控与估时能力。L3 07C 合同：`telemetry → ETA range`；实现要求：训练、生成、打分和等待分账，按硬件、精度、输入长度、批量校准，显示吞吐、峰值、耗时和空闲原因；异常：样本不足显示未知。

实际改动（全部在授权路径内）：

- `src/xmodel_ext/workflow/recovery.py`：**纯追加** R6 07C 区块（`@@ -97,3 +97,1898 @@`，未改动任何已有深度恢复或 07B 行）。新增：
  - `estimate_resource_eta(telemetry, *, now=None) -> dict`：纯函数 `telemetry → ETA range`，无副作用、不碰队列/GPU。
  - `collect_job_telemetry(source, job_id, *, project_id=None, now=None, extra_samples=(), history=None, context=None, timeline=None, gpu_snapshot=None, ttl_seconds=None, include_history_from_same_device=False) -> dict`：从 `StateStore` / `DeviceLeaseManager` 只读读取 07B `job_queue`（经 `manager.evaluate` 获取 `effective_wait_reason`/`retry_only` 等）、`lease_events`、`device_status`、06A `task_attempts`、07B `job_receipts`、同卡同项目历史回执（可选），组装 `telemetry`。
  - `collect_job_resource_eta(...)`：采集并调用 `estimate_resource_eta`。
  - `collect_device_resource_monitor(source, device_uuid, *, project_id=None, now=None, history=None, context_by_job=None, gpu_snapshot=None, ttl_seconds=None, max_jobs=50, include_history_from_same_device=False, extra_samples_by_job=None)`：组合 07B `device_status`（`idle`、`idle_reason`、`queue`、`active_lease`）与各任务 ETA，附中文空闲原因标签。
  - `evaluate_prediction_error(pairs) -> dict`：对显式给定的预测区间/实测耗时对计算覆盖率、MAE、MAPE 与中位数；空输入返回 `null` 指标，绝不返回 0 误差。
  - `idle_reason_label(code)`：07B 等待/空闲原因码中文标签。
- `apps/web/src/environments/`：
  - 新增 `resourceEta.ts`：TS 纯函数镜像 `estimateResourceEta`、严格解析器 `parseResourceEtaResult` / `parseDeviceResourceMonitor`、06B 适配器 `buildTelemetryFromTaskDetail`、格式化函数与原因标签。
  - 新增 `resourceClient.ts`：`ResourceEtaClient` 与 `createResourceEtaClient(fetcher)`（只读 GET + 纯函数 POST `/estimate`），响应严格解析并做 `project_id` 匹配检查。
  - 新增 `resourceController.ts`：纯 reducer `reduceFetchState` + `ResourcePoller`（`epoch` 防旧响应覆盖、`AbortController` 取消、`dispose` 清理订阅；失败/离线保留最后同步数据与 `lastSyncedAt`）。
  - 新增 `ResourceMonitorPanel.tsx`：正式独立组件 `ResourceEtaPanel`、`ResourceEtaView`、`ResourceMonitorPanel`、`ResourceMonitorView`。文件头注释含挂载说明；未改 `EnvironmentPanel.tsx`。
  - `index.ts`：追加 4 行 `export *`（未改原有 4 行）。
- 新增独立测试/脚本：
  - `tests/workflow/test_r6_resource_eta.py`（`unittest.TestCase`，同时兼容 `pytest` 与 `tests/run_full_suite.py`）。
  - `tests/ui/integration/r6-resource-eta.test.tsx`（纳入 `npm --prefix apps/web test` 的既有 glob）。
  - `tests/ui/integration/r6_07c_browser.py`（真实 Chromium 可复跑脚本，非 `test_` 前缀，不被 unittest/pytest 自动收集）。
  - `tests/ui/integration/r6_07c_error_eval.py`（预测与实测误差可复跑评估脚本）。
- 新增证据文档：`docs/evidence/r6/07C-resource-eta.md`（本文件）。

明确**未修改**：

- `apps/web/src/RunWorkbench.tsx`、`apps/web/src/api.ts`：`git status` 确认完全未改动（clean）。
- `src/xmodel_ext/workflow/state.py`、`src/xmodel_ext/api/__init__.py`、`src/xmodel_ext/workflow/service.py`：本任务未对其做任何写入；工作区中这些文件的 `M` 状态来自共享工位的其他并行任务。
- 未改队列状态、未调用 GPU、未运行模型训练、未运行 `nvidia-smi` / `systemctl` / SSH 探测、未修改现有研究队列；所有 07B 队列操作均发生在测试/验证专用临时目录的独立 SQLite 文件中，检查器使用内存 `FakeInspector`。

## 2. 接口合同（telemetry → ETA range）

### 2.1 输入 `telemetry`（普通 dict，Python 与 TS 镜像同构）

| 字段 | 说明 |
|---|---|
| `now` / `ttl_seconds` | 当前 epoch 秒（也可由 `now=` 参数传入）；新鲜度 TTL 默认 60s |
| `job` | 07B `manager.evaluate(job_id)` 形态：`job_id, project_id, run_id, state, created_at, started_at, finished_at, heartbeat_at, expires_at, lease_generation/leaseGeneration, attempt, effective_wait_reason, wait_reason, wait_since, blocking_job_id, retry_only, resume_ref, metadata` |
| `hardware` / `device_uuid` / `gpu` | 目标硬件（字符串或 `{hardware_id, name/gpu_name/model, device_uuid, kind}`）。`gpu` 可传 07A 快照中设备条目用于展示整卡总/空闲显存 |
| `device` | 07B `device_status(device_uuid)`：`idle, idle_reason, active_lease, queue` |
| `context` | 目标负载上下文：`activity`（`training`/`generation`/`scoring`，缺省从参数/capability/任务名推断）、`dtype`/`load_quantization`/`precision`、`input_length`（目标输入长度，缺省从参数取，若只取到 `max_length` 上限会加 warning `INPUT_LENGTH_FROM_MAX_LENGTH`）、`batch_size`（约定为 **micro batch size**，优先 `micro_batch_size`）、`unit`（`tokens`/`supervised_tokens`/`generated_tokens`/`steps`/`samples` 等；缺省时从匹配活动的 samples+history 多数单位推断，无样本才落 `tokens`）、`total_units`/`total_tokens`/`total_steps`/`tokens_per_step`、`completed_units`、`progress_observed_at`、`remaining_units`、`min_samples`（默认 3）、`confidence_level`（就近取 0.8/0.9/0.95/0.99，默认 0.9） |
| `samples` | 本任务遥测窗口样本数组，**允许继承**本流硬件、精度、单位、活动类型与当前 `lease_generation`/`attempt`（显式指定则不继承）。每窗口关键字段：`units` + `active_seconds`（计算该窗口单位数与**纯活动耗时**，暂停/排队时间不得算入 `active_seconds`）或显式 `tokens_per_second`/`throughput`、`input_length`（亦识别 `seq_len`/`mean_length`/`max_length`）、`batch_size`（识别 `micro_batch_size`/`batch_size`）、`observed_at`、`completed_units`（或按单位识别的累计字段；`step` 只用于 `unit="steps"` 的进度，绝不把 step 数当 token 数）、`peak_allocated_bytes`/`peak_memory_bytes`/`peak_vram_bytes` 等、`lease_generation`、`sample_id` |
| `history` | 历史校准样本/回执（其它运行或其它 attempt）。**默认不继承**目标硬件与精度（可 `inherit_context: true` 显式声明继承），避免把未知硬件/精度的历史值误配到当前目标 |
| `intervals` / `timeline` | 可选显式区间 `[{start, end, state, activity, reason_code, lease_generation}]`，优先于 `lease_events` |
| `lease_events` | 可选 07B `lease_events` 记录（含 `server_time, sequence, kind, generation, detail`），采集器自动填入 |

单位卫生：校准和吞吐计算**绝不混用** `tokens`（全部 token）与 `supervised_tokens`（监督 token）；`supervised_tokens` 只能匹配 `unit="supervised_tokens"`。`batch_size` 统一指 micro batch size（内核步时由 micro batch 和序列长度决定），梯度累积通过 `total_steps`/`tokens_per_step` 或显式 `total_units` 表达，不静默混用 micro batch 与有效批量。

### 2.2 输出结构与硬不变量

顶层含 `schema_version=1`、`scope="XMODEL_R6_07C_RESOURCE_ETA_V1"`、`generated_at`、`job_state`、`job`、`activity`、`hardware`、`context`、`freshness`、`accounts`、`observed`、`idle`、`eta`，以及固定只读权限标志 `runnable=false, training_authorized=false, gpu_allocated=false, queue_mutated=false`（严格解析器对任一为 `true` 直接拒绝）。

`eta`（`conditional_compute_eta` 复用同一核心结构）：

- `status`: `"KNOWN" | "UNKNOWN"`。
- **UNKNOWN 硬不变量**：`status="UNKNOWN"` 时 `low_seconds`、`high_seconds`、`point_seconds`、`expected_finish.low_at/high_at` **全部为 `null`**（Python `canonical()` 与 TS `parseResourceEtaResult` 双重保证/校验，禁止带数值边界的 UNKNOWN）。
- **KNOWN 不变量**：`0 <= low_seconds <= point_seconds <= high_seconds`；非终态运行中任务 `expected_finish` 给出 `[now+low, now+high]` 时刻区间并附假设 `CONTINUES_RUNNING_WITHOUT_PAUSE_OR_RESTART`；终态任务剩余时间精确为 0，`basis="TERMINAL"` 并附实际 `finished_at`（失败/取消附 warning，策略跳过标 `SKIPPED`）。
- 样本数与置信边界：`sample_count`（实际用于拟合的匹配样本数）、`sample_count_breakdown`（`current_attempt + prior_attempts + other_runs == sample_count`，解析器强制校验）、`min_samples_required`、`confidence_level`、`confidence_method="log_ridge_prediction_interval"`、`interval_basis="MODEL_RESIDUAL_NOT_GUARANTEE"`（模型残差预测区间，非物理保证上下界，UI 明示）。
- `throughput_range`: 拟合的校准吞吐区间 `{low（慢吞吐）, high（快吞吐）, median, unit}`（UNKNOWN 时为 `null`）。
- `calibration`: 回写 `hardware_key, precision_key, input_length, batch_size, unit`、`observed_length_min/max`、`observed_batch_min/max`、拟合斜率 `slope_length`/`slope_batch`、`residual_std_log`、`ridge_lambda=0.05`、`duplicates_removed`。
- `reason_codes`（UNKNOWN 原因码列表）与 `warnings`（如 `EXTRAPOLATED_INPUT_LENGTH`、`EXTRAPOLATED_BATCH_SIZE`、`SMALL_SAMPLE_SIZE`、`RESTARTS_FROM_ZERO_RETRY_ONLY` 等，KNOWN 时也可有 warning）；TS 提供完整中文映射 `etaReasonLabel`/`etaWarningLabel`。
- `rejected_samples`: `total` 与 7 个互斥首因分类（`hardware_mismatch`、`precision_mismatch`、`category_mismatch`、`unit_mismatch`、`length_or_batch_missing`、`lease_generation_ahead`、`invalid_rate`），各分项之和恒等于 `total`（解析器强制校验）。
- `conditional_compute_eta`：当 `job_state` 为 `QUEUED` / `PAUSED` / `WAITING_EXTERNAL` / `BLOCKED` / `INTERRUPTED` 时给出 `basis="IF_DISPATCHED_OR_RESUMED_NOW"` 的**剩余计算耗时区间**（不含排队/暂停/外部等待时长），顶层的完成 `eta.status` 仍为 `UNKNOWN`。若 07B 标记 `retry_only`（无封存游标只能重试），条件计算按全量 `total_units` 重算并附 `RESTARTS_FROM_ZERO_RETRY_ONLY`。

`accounts` 分账与守恒：

- `training` / `generation` / `scoring`：各自 `elapsed_seconds`（活动执行时间）、`units`、`unit`、`throughput`（来自该分类同时具有 `units` 与 `active_seconds` 的样本，`sum(units)/sum(active_seconds)`，无则 `null`）、`peak_memory_bytes`（观测峰值**最大值**，绝不相加，无则 `null`）、`sample_count`。
- `wait`：`elapsed_seconds` 及 `queue_seconds`、`pause_seconds`、`external_seconds`、`blocked_seconds`、`other_seconds` 子分账与 `by_reason`（按原因码拆秒）。
- `unclassified_seconds`（含 RUNNING 但活动类型未知的区间）、`wall_seconds`、`active_seconds`（三类活动之和）、`attempt_count`/`restart_count`。
- 扫线算法对重叠区间按固定优先级取唯一获胜区间（`RUNNING` > `WAITING_EXTERNAL` > `PAUSED` > `BLOCKED` > `INTERRUPTED` > `QUEUED`），保证任意输入下 `训练+生成+打分+等待+未分类 == wall_seconds`（单测验证含 50s 重叠注入仍守恒）。终态窗口截止于 `finished_at`，不会把完成后的空挂时间计入耗时。

`observed`：当前观测吞吐（**仅当前 `lease_generation` 当前活动的最近 5 个窗口**，旧代/未来代样本不混入实时速率；给出 `value`、`low/high` 窗口极值、`window_seconds`、`sample_count`、`observed_at` 和独立 `freshness` 标签 `FRESH/STALE/UNKNOWN`——旧遥测下如实显示最后已知速率但标 `STALE`）、观测峰值显存及来源字段名、GPU 利用率（若有）、整卡快照总/空闲显存。

`idle`：`device_idle`、`idle_reason_code`、`idle_reason_label`、`job_wait_reason_code`/`job_wait_reason_label`、`waiting_seconds`、`blocking_job_id`、`queue_position_hint`（按 07B `device_status.queue` 排序的 1 基队位参考）。非运行非终态任务优先用任务自身 `effective_wait_reason`/`wait_reason`；运行中任务取 `device.idle_reason`（07B `device_status` 结果）。终态任务明确输出“任务已结束（终态，无任务级空闲/排队原因）”，不误借设备级占用原因。

## 3. 校准与估计算法（为什么这样给区间）

1. **硬维度匹配**：候选池 = 去重后的 `samples + history`。去重只按显式 `sample_id`、同一 `attempt_id`+租约代+窗口时间/单位量，或显式历史 `run_id`+窗口键去重（绝不把没有 ID 只是数值巧合的不同样本误并掉）。依次按 活动类型 → `hardware_key` → `precision_key` → `unit` → 输入长度与 micro batch 非空有效 → 租约代不超当前代（拒绝 `lease_generation_ahead` 的未来代样本）→ 速率有限且 >0 过滤；每个被拒样本只计入一个首因。`precision_key` 形如 `float16+nf4`（dtype+量化组合），与裸 `float16` 严格区分。`hardware_key` 优先取显式 `hardware_id` 或 GPU 型号名，否则取设备 UUID（同 UUID 卡校准一致）。
2. **目标样本不足即 UNKNOWN**：默认 `min_samples=3`（可配，最小 1）；`n < min_samples` 一律 `eta.status="UNKNOWN"`、全部边界 `null`、`reason_codes` 含 `INSUFFICIENT_SAMPLES`，并回写实际 `sample_count` 与 `min_samples_required`。**绝不回退到“默认经验吞吐”或常数秒数**。
3. **按输入长度与 micro batch 校准的对数岭回归**：设匹配样本速率 `r_i = units_i/active_seconds_i`（>0），协变量在对数空间中心化 `u_i = ln(L_i) - mean(ln L)`、`v_i = ln(B_i) - mean(ln B)`（零均值使截距与斜率解耦），因变量 `y_i = ln(r_i)`。解正规方程 `(XᵀX + diag(0, λ, λ))β = Xᵀy`（`λ=0.05`：对截距不惩罚，对长度/批量对数弹性施加弱岭先验，抑制共线 `(L,B)` 组合下的病态方差而不偏置良态方向），3×3 Gauss-Jordan 偏主元消元闭式求解。
4. **预测区间（样本数 + 置信水平 + 杠杆外推）**：
   - 残差标准差 `s = sqrt(SSE / max(1, n-3))`，目标杠杆因子 `h = max(1, 1 + x_tᵀ A⁻¹ x_t)`（远离样本中心时自动加宽）。
   - 临界值用精确 Student t 双侧分位数表 `T_CRITICAL_TABLES`（df=1..120 预先用不完全 Beta 连分式计算 CDF + 80 次二分反解并保留 6 位小数，计算前已对 df=1 Cauchy 闭式与 df=2 闭式校验误差 <1e-9；df>120 保守取 df=120 行）。Python 与 TS 查同一张字面量表，避免运行时 `lgamma`/`t.ppf` 跨语言实现差异。`confidence_level` 默认 0.9（就近选 0.8/0.9/0.95/0.99 并如实回写所选值）。
   - 对数半宽 `half_log = max(min_rel_uncertainty=0.05, t_mult * s * sqrt(h))`（5% 最小半宽下限防止零残差时给出假精确点区间）。
   - 长度/批量外推惩罚：`ext_L`、`ext_B` 为目标超出样本 `[min, max]` 范围的相对超出比例，区间内为 0；`half_log *= (1 + 2*max(ext_L, ext_B))`（封顶 2.5 对数单位），并加 `EXTRAPOLATED_*` warning。输入长度差异因此同时影响点估计吞吐（斜率随数据学习）与区间宽度（外推加宽）。
   - 速率区间 `[exp(ŷ-half_log), exp(ŷ+half_log)]`，对应剩余 `remaining_units` 的时间区间 `[R/rate_high, R/rate_low]`、点估计 `R/rate_mid`（`remaining_units <= 0` 时已知剩余为 0 秒）。
5. **新鲜度与旧遥测/租约规则**（区分“进度新鲜度”与“速率样本”）：
   - 只有 `RUNNING` 状态下需要新鲜进度来推导实时剩余工作：进度来自 `context.completed_units`（显式提供且未给 `progress_observed_at` 时标 `CALLER_SUPPLIED`；给了时间戳则按 TTL 判新鲜度）或最新同代匹配样本的 `completed_units` 与 `observed_at`。`age > ttl` → `STALE` + `STALE_TELEMETRY` → 完成 ETA UNKNOWN（即使校准速率区间本身可算，也不拿过期进度硬算完成时间）；时间戳超前 >5s → `TIMESTAMP_CLOCK_SKEW`；`expires_at <= now` → `LEASE_EXPIRED`；无 `expires_at` 且心跳超 TTL → `HEARTBEAT_STALE`；`job` 声称 RUNNING 但传入 `device.idle=true` 且 `active_lease=None` → `NO_ACTIVE_DEVICE_LEASE`。
   - 若主会话从实时进度游标拿到新的 `context.completed_units` + 新 `progress_observed_at`（新鲜），而速率窗口样本略旧，进度仍然新鲜，允许结合历史校准速率给出 `KNOWN` 区间（单测覆盖）。
   - `PAUSED` / `QUEUED` / `WAITING_EXTERNAL` 期间没有计算推进，计数器不会随时间老化，因此**暂停本身不触发 `STALE_TELEMETRY`**，但恢复/派发/外部返回时间未知，完成 ETA 仍 UNKNOWN（附 `conditional_compute_eta`）。
   - 重启/租约代隔离：进度只取当前 `lease_generation`（无则 `attempt` 匹配）的最新样本，旧代样本绝不覆盖新代进度；同代内样本派生计数回退触发 `PROGRESS_COUNTER_RESET` 并强制 UNKNOWN；`retry_only` 任务恢复时按全量工作量重算。

## 4. 必测场景与单元/集成测试结果

### 4.1 后端（Python）

- `tests/workflow/test_r6_resource_eta.py`：**15/15 PASS**（`.venv` Python 3.13 `unittest` 与 Python 3.14 `pytest` 均绿）。
- 07A/07B/07C 相邻聚焦回归（`tests.workflow.test_r6_leases` + `test_r6_environments` + `test_r6_resource_eta`）：**80/80 PASS**（`.venv` `unittest`，`Ran 80 tests ... OK`）。

覆盖的 L3 要求场景与额外边界：

| 场景 | 代表测试 | 验证要点 |
|---|---|---|
| 冷启动 | `test_cold_start_queued_unknown_and_elapsed_queue_time`、`test_cold_start_running_zero_samples_never_fabricates_throughput` | 排队 0 样本：ETA UNKNOWN、吞吐/峰值 `None`、排队耗时精确、不显示假 0 吞吐；运行中 0 窗口样本同样 UNKNOWN |
| 暂停排队 | `test_real_lease_pause_resume_queue_accounting_and_idle_reasons`（真实 `StateStore`+`DeviceLeaseManager`+`FakeInspector`） | 真实跨项目同卡争用 `GPU_LEASE_ACTIVE`、真实 `pause`/`resume`：`training=90s`、`pause=200s`、`queue=60s`、`wall=350s` 精确守恒；PAUSED 完成 UNKNOWN、恢复后条件区间 KNOWN；设备 `idle_reason` 与标签正确；采集前后 DB `iterdump` 摘要逐字节一致（只读证明）；跨项目 `project_id` 抛 `ContractError` |
| 输入长度差异 | `test_input_length_differences_calibrated_and_extrapolation_widens_interval` | 长度增大预测时间单调增大、相邻长度平滑无硬桶跳变、超观测范围加宽区间并告警、缺目标长度 UNKNOWN；另测单位省略时从历史正确推断 `unit` |
| 样本不足 UNKNOWN | `test_insufficient_samples_boundary_and_rejected_reconciliation` | n=0/1/2 UNKNOWN、n=3 KNOWN；`sample_count_breakdown` 和=`sample_count`；7 类拒因精确计数且分项和=`total`；同 `sample_id` 重复样本只计一次（不虚增样本数） |
| 硬件/精度/批量校准 | `test_calibration_hardware_precision_batch_input_length_matching` | 其它硬件/其它精度历史被拒并计数；`float16+nf4` 与裸 `float16` 严格隔离 |
| 旧 telemetry | `test_stale_telemetry_expired_lease_clock_skew_and_fresh_explicit_cursor` | `STALE_TELEMETRY`/`LEASE_EXPIRED`/`NO_ACTIVE_DEVICE_LEASE`/`TIMESTAMP_CLOCK_SKEW` 均 UNKNOWN；旧吞吐保留展示但标 `STALE`；新鲜显式游标+历史速率可给 KNOWN |
| 重启 / 租约代 | `test_restart_new_lease_generation_ignores_old_generation_progress` | 真实 07B 过期租约 `reconcile_device_leases` 回收为 `INTERRUPTED` 且 `retry_only`；`retry` 后新 `lease_generation` 进度取新代（忽略旧代更高未提交计数），`retry_only` 条件计算按全量重算；未来代样本拒用；同代计数回退 UNKNOWN；实时吞吐只用当前代窗口 |
| 07B/06A 回执与外部等待 | `test_task_attempt_receipt_extraction_and_commit_history`、`test_pure_07b_job_receipts_peer_history_and_cross_project_isolation`、`test_waiting_external_and_device_idle_reason_from_07b_device_status` | `task_attempts.receipt_json` 与 07B `commit_stage` 的 `job_receipts` 均可提取吞吐与峰值；`include_history_from_same_device=True` 只取同卡同项目回执（P2 数据不混入 P1 校准）；`WAITING_EXTERNAL` 秒数独立分账；`device_status` 空闲/依赖原因一致 |
| 四方分账与预测误差算术 | `test_four_way_time_and_metric_accounting_with_overlap_protection`、`test_running_unknown_activity_goes_to_unclassified_and_conserves_wall`、`test_prediction_error_arithmetic_and_empty_unknown` | 重叠区间不重复计时、峰值取 max、未知峰值 `None`；空误差输入返回 `null` 而非 0 |

### 4.2 前端 TypeScript、测试与构建

- `tsc --noEmit`（`apps/web` strict）：**PASS（exit 0）**。
- `npm --prefix apps/web test`（全仓 shell + integration 全套）：**232/232 PASS（0 fail, 0 skipped）**，其中新增 `r6-resource-eta.test.tsx` 12 项。
- `npm --prefix apps/web run build`（`tsc --noEmit && vite build`）：**PASS（exit 0）**。
- `git diff --check`（`recovery.py`、`environments/index.ts`）：**PASS（exit 0，无空白错误）**。

`r6-resource-eta.test.tsx` 覆盖：

- **Python↔TS 冻结合同向量**：4 个由 Python `estimate_resource_eta` 生成并固化的完整期望输出（运行中 KNOWN、排队 UNKNOWN+条件区间 KNOWN、暂停 `lease_events` 分账+条件区间 KNOWN、旧遥测 `STALE_TELEMETRY` UNKNOWN），在 TS 中计算并分别经 `parseResourceEtaResult` 解析后做递归比较：结构/键/数组/字符串/枚举/`reason_codes`/`warnings`/`rejected_samples` 严格相等，数值用 `1e-10` 相对容差（仅吸收 C libm 与 V8 `Math.exp/Math.log` 的 1–2 ULP 舍入差异，实测差异约 `3e-13`）。另独立跑 6 场景全字段递归对比脚本，结果 `TOTAL MISMATCHES: 0`。
- 严格解析器负例：UNKNOWN 携带非空边界、KNOWN `low>high` 或超界点估计、`sample_count` 与分项不符、`rejected` 分项和不符、`training_authorized=true`/`queue_mutated=true`、NaN 边界、错 `scope`、跨项目 `project_id` 全部拒绝。
- TS 镜像独立场景（冷启动、n=0/1/2/3 样本阈值、长度单调与缺长度 UNKNOWN、暂停/重启 `lease_events` 分账与新代进度隔离、`STALE_TELEMETRY`、`buildTelemetryFromTaskDetail` 不虚构样本、省略单位从 history 推断）。
- `ResourcePoller` / `reduceFetchState`：失败后保留 `data` 与 `lastSyncedAt`、旧 `epoch` 响应忽略、`dispose` 取消并停止后续回调。
- HTTP client（fake fetcher）：正确 URL/方法、跨项目响应拒绝、HTTP 错误抛 `ResourceEtaHttpError`。
- 组件渲染（`renderToStaticMarkup`）：KNOWN 区间与样本数/置信说明/三分账卡、UNKNOWN 原因中文与条件块、`telemetry` prop 模式与跨项目拒绝拦截、`ResourceMonitorView` 队列行与原因、barrel 导出完整性。

### 4.3 与主会话 `api.ts` 真实类型的编译集成验证

为避免主会话挂载时遇到接口类型不匹配（`api.ts` 中 `DagTaskDetail` 是 `interface`，无隐式字符串索引签名，不能直接赋给 `Record<string, unknown>`），组件 props 的只读模型参数特意类型化为 `object | null` 并在内部窄化。已在 `apps/web/src` 临时放置真实导入测试文件：

```tsx
import {ResourceEtaPanel, ResourceMonitorPanel, createResourceEtaClient} from "./environments";
import type {DagTaskDetail, DagRunView} from "./api.ts";
import type {EnvironmentRecord} from "./environments/types.ts";
// 同时挂载三种模式：taskDetail={DagTaskDetail} + run={DagRunView} + environmentDetail={EnvironmentRecord}、
// jobId+client、deviceUuid+client，全程不写 as any / as Record 强转。
```

结果：`tsc --noEmit` **exit 0**；随后删除临时文件，再跑干净 `tsc --noEmit` **exit 0**。临时文件未留在仓库中。

## 5. 真实 Chromium 1280 / 390 验证独立正式组件

### 5.1 验证方式与真实性边界

- 浏览器：Playwright **Chromium 151.0.7922.34**（可执行文件 `C:\Users\cc\AppData\Local\ms-playwright\chromium-1234\chrome-win64\chrome.exe`），`headless=True`。
- 挂载对象：直接 `import {ResourceEtaPanel, ResourceMonitorPanel, createResourceEtaClient, estimateResourceEta} from "apps/web/src/environments/index.ts"`，用 **Vite production build** 打包真实正式组件（同时链接 `apps/web/dist` 构建出的正式 CSS），由同源 **FastAPI `create_app(ApplicationService)` + 真实 uvicorn TCP 服务** 提供页面与 API。不是静态 HTML 快照，不是另写一套仿 UI，也不是 mock 组件。
- 数据来源（区分真实账本行为与合成数值输入）：
  - 使用**真实 `StateStore` SQLite + 真实 07B `DeviceLeaseManager`** 的 `enqueue` / `acquire` / `commit_stage` / `release` / `pause` / `device_status` / `evaluate` / `events` 在临时独立数据库中生成并落库 `job_queue`、`lease_events`、`device_leases`、`job_receipts`。因此分账秒数、租约代、`GPU_LEASE_ACTIVE` 跨项目物理卡争用、`APPROVAL_REQUIRED` 准入门禁、`NO_QUEUED_JOBS` 空闲原因都是 07B 真实逻辑的输出。环境探测入口 `svc.environment_probe` 被显式替换为抛错哨兵，全程 0 调用。
  - 检查器是内存 `FakeInspector`（返回构造的 `DeviceObservation`），不运行 `nvidia-smi`、不碰 CUDA、不碰真实 GPU 进程；历史回执中的数值与实时窗口样本数值是按确定性公式构造的 **fixture 输入**（标注 `SYNTHETIC_TELEMETRY_FIXTURE` / `FIXTURE 非实测卡`），用于驱动真实 07B 记录与 07C 估计管线，**不冒充 GPU 实测吞吐**。UI 卡片上也显示该 fixture 硬件名，清晰可辨。

### 5.2 结果汇总

复跑命令（仓库根，使用项目 `.venv`，Windows Python 参数传 `D:/` 路径）：

```bash
.venv/Scripts/python.exe tests/ui/integration/r6_07c_browser.py \
  --evidence D:/xDev/_tmp/xModel-Ext-i106-r6-k3/07c-browser-final
```

最终代码复跑结果（报告文件 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\07c-browser-final\07C-resource-browser-report.json`）：

| 视口 | 检查项 | 页面级 `scrollWidth` / `body.scrollWidth` | pageerror | 非预期 console error | 非预期 request failure |
|---|---|---|---|---|---|
| 1280×900 | **18/18 PASS** | 1280 / 1280（`window.innerWidth=1280`） | 0 | 0 | 0 |
| 390×844 | **18/18 PASS** | **390 / 390**（`window.innerWidth=390`） | 0 | 0 | 0 |

合计 **36/36 PASS**。两种宽度均逐项通过：

1. 页面加载，活动租约任务 ETA 卡渲染为 `ETA KNOWN`。
2. 设备监控卡显示 07B `GPU_LEASE_ACTIVE` 原因码与中文标签，并列出同卡跨项目排队任务（`p2` 的任务 `job-contention-p2` 在同一物理卡队列中显示其项目与 `GPU_LEASE_ACTIVE` 原因，而单任务跨项目 API 读取被拒绝）。
3. KNOWN 卡显示区间、点估计、校准吞吐区间、置信水平与样本数、四类分账。服务端精确值：`low_seconds=493.217764`、`high_seconds=956.153816`、`point_seconds=686.725598`、`sample_count=17`（当前代 4 / 其他运行 13，最少需 3 个匹配样本），页面渲染文本 `8 分 13 秒 – 15 分 56 秒`；观测吞吐 `253.17 tokens/s`，观测峰值显存 `7880941132 B`（7.34 GiB），置信说明明示“模型残差预测区间（非保证上下界）”。
4. 暂停卡完成 `ETA UNKNOWN`（含暂停恢复时间未知中文原因），同时 `r07c-cond-eta` 给出恢复后条件计算区间（`KNOWN`，页面 `3 分 39 秒 – 7 分 46 秒`）。
5. 冷启动卡 `ETA UNKNOWN`、`APPROVAL_REQUIRED`、匹配样本 `0`、样本不足原因、排队 `45.0 秒`（精确来自 `created_at` 与 `clock`）。
6. 旧遥测卡 `ETA UNKNOWN`、唯一原因码 `STALE_TELEMETRY`（租约 `expires_at` 仍在未来、未过期，排除了 `LEASE_EXPIRED`），进度标签与最近观测吞吐均标 `STALE`。
7. 无任务空闲设备监控卡显示 `设备空闲`、`NO_QUEUED_JOBS` 及空闲中文说明。
8. `<details>` 展开后当前租约任务完整 `ResourceEtaView` 可见。
9. 截图生成成功（全页与视口、本地模式视口均已生成并用 Read 目视检查布局）。
10. Playwright `route.abort("failed")` 网络故障下点击刷新：显示离线警示与最后同步信息，`r07c-eta-range` 文本与故障前**逐字相等**。
11. 故障恢复后点击刷新：离线警示消失，ETA 区间正确恢复/保持。
12. Chromium 原生 `context.set_offline(True)`（真实浏览器离线状态）下点击刷新：仍显示离线警示且保留最后 ETA 区间文本；`set_offline(False)` 后恢复同步。
13. 切换到本地模式后，浏览器内 TS `estimateResourceEta(telemetry)` 在 `telemetry` prop 上算出的 `low/high` 与 Python 服务端 `/resource-eta` 结果相对误差 `<1e-6`（断言通过；实测浮点一致到 ~1e-13 量级）。
14. `taskDetail` 直挂模式（无需新后端路由）渲染正常。
15. 切回 HTTP 轮询模式（组件先 unmount/dispose 再 remount）后重新拉取并显示 `ETA KNOWN`，验证轮询订阅与定时器清理正确。
16. 页面无横向溢出：`documentElement.scrollWidth <= viewport` 且 `body.scrollWidth <= viewport`（390 实测恰为 390；队列表在卡片内部 `overflow-x: auto` 容器内横向滚动，不撑宽页面）。
17. `0 pageerror`、`0` 非预期 console error、`0` 非预期 request failure（故障窗口内的网络断连报错与视图切换时 `ResourcePoller` 主动 `AbortController.abort()` 产生的 `ERR_ABORTED` 单独识别，不掩盖其它错误）。

后端 HTTP 额外断言（真实 uvicorn 端口请求）：跨项目读取他人 job ETA 返回 **HTTP 400**（`ContractError`）；`POST /api/v1/projects/{pid}/resource-eta/estimate`（body 为采集出的真实 `telemetry` dict）返回的 ETA 与按 job 采集结果完全一致（低界差 `<1e-6`）。

### 5.3 证据文件位置（临时产物，非永久发布物）

按协调者要求，截图、临时 SQLite、挂载构建产物与报告 JSON 统一放在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\07c-*`（`_tmp` 会定期清理，故不作为仓库永久证据文件；可复跑脚本已永久放入 `tests/ui/integration/r6_07c_browser.py`）：

- `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\07c-browser-final\07C-resource-browser-report.json`
- 同目录截图：
  - `07C-resource-1280.png`、`07C-resource-1280-full.png`
  - `07C-resource-390.png`、`07C-resource-390-full.png`
  - `07C-resource-local-1280.png`、`07C-resource-local-390.png`
- 浏览器状态与挂载 bundle 临时目录：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\07c-browser-state-*`（独立新建、未触碰任何外部目录）。

## 6. 预测与实测误差（L3 验收证据，严格区分实测与仿真）

**GPU / V100 模型训练 ETA 的预测与实测误差：`NOT_RUN`。** 遵守“禁止 GPU 训练”边界，本任务没有在 V100 或任何 GPU 上运行模型训练/推理，因此**不给出任何 GPU 训练误差数字，也不把下面的 CPU 算术负载误差冒充 GPU 误差**。真实 GPU 训练/生成/打分的 ETA 误差须在 10B 实机垂直验收阶段通过平台真实训练回执补测。

在此前提下，提供两类明确标注来源的误差证据，全部由 `evaluate_prediction_error` 计算，可复跑脚本为 `tests/ui/integration/r6_07c_error_eval.py`：

### 6.1 真实本机 CPU 算术负载 `perf_counter` 实测计时（REAL_CPU_ARITHMETIC_TIMING）

- 负载性质：纯 Python 浮点乘加内层循环，预生成输入向量（向量生成不计时），单次窗口固定 `40` 步、每步 `120` 次遍历 `B` 行长度 `L` 的向量；工作量为真实 CPU 指令执行，耗时用 `time.perf_counter()` **实际测量墙钟秒数**。`unit="steps"`，`total_units`/`completed_units` 显式给出剩余步数，预测与实测均为同一 `remaining_steps` 的耗时。本负载不产生 GPU 显存占用，未填 `peak_memory_bytes`（保持未知，不编造）。
- 方法：先在 `L ∈ {64,96,128,192,256,320,384,512}` 与 `B ∈ {1,2,4}` 的 30 个窗口网格上**实际执行并计时**得到 30 个校准窗口；留出 **12 个校准网格中不存在的中间 `(L, B)` 组合**（如 `L=96/160/224/448`、`B=3` 等插值/非网格点，`L=160/224` 等不在校准长度集合中），每个留出点**先调用 `estimate_resource_eta` 预测（90% 置信）再实际执行计时** `remaining_steps` 的真实秒数。共享工作机上其它进程的真实 CPU 调度干扰如实保留，未剔除异常点、未挑选单次最好成绩。
- 两轮独立完整实测 + 合并结果：

| 实测批次 | 留出点数 | 区间覆盖 | 覆盖率 Wilson 95% CI | 点估计 MAPE | 点估计中位 APE | MAE（秒） | 中位绝对误差（秒） |
|---|---|---|---|---|---|---|---|
| Run 1（独立实测） | 12 | **10/12 = 83.33%** | [55.20%, 95.30%] | **6.96%** | 4.57% | 0.0361 | 0.0234 |
| Run 2（独立复跑） | 12 | **12/12 = 100%** | [75.75%, 100%] | **6.51%** | 5.94% | 0.0702 | 0.0637 |
| 两轮合并 | **24** | **22/24 = 91.67%** | [74.15%, 97.68%] | **6.73%** | **5.64%** | **0.0531** | **0.0361** |

解读：24 个真实测量留出点的合并经验覆盖率 **91.67%**，接近名义 90% 置信水平；点估计相对误差约 5.6%–6.7%（MAE 为毫秒到几十毫秒量级，窗口本身约几十毫秒级，因此百分比误差包含真实的 CPU 计时与调度抖动）。Run 1 单轮覆盖 10/12 低于名义 90%，在 `n=12` 小样本下属于正常统计涨落（其 Wilson 95% CI 包含 90%）；如实同时报告两轮结果而不只挑 100% 的那一轮。原始数据与逐点明细保存在：

- `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\07c-error-eval\07C-prediction-vs-measured.json`
- `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\07c-error-eval-r2\07C-prediction-vs-measured.json`

### 6.2 合成已知真值回放（SYNTHETIC_GROUND_TRUTH_BACKTEST，非硬件实测）

- 设定：闭式吞吐模型 `tps(L,B) = (B·L) / (0.25 + 0.0011·B·L + 0.000003·(B·L)²)` 加固定随机种子（`seed=20261226`）的高斯乘性噪声（σ≈0.06）；80 个历史校准窗口，60 个留出目标点。
- 结果：60 点全部 `KNOWN`，点估计 **MAPE 17.17%**（中位 APE **16.80%**），名义 90% 区间覆盖 **60/60（100%）**。
- 诚实解释（不把该数字包装成完美的校准证明）：
  1. 60 个留出目标共享同一个 80 样本历史拟合，模型误差在各留出点之间**强相关**，不是 60 次独立同分布抽样，所以覆盖数不能当作独立的二项分布试验；
  2. 吞吐随 `B·L` 含二次项曲率，而模型采用对 `ln L` 与 `ln B` 的对数线性近似，在 64–512 长度跨度和批量组合下存在系统性曲率近似残差（点 MAPE ~17% 高于纯噪声 σ=6% 即来源于此）；
  3. 模型残差标准差、小样本 `t` 临界值与预测杠杆 `h` 把这些残差计入了区间宽度，使区间在该仿真下偏保守（覆盖 100%）。这正说明区间反映的是**拟合残差与外推不确定性**，而非保证精确 90% 的频率校准。

## 7. 主会话挂载说明（本任务未改 `RunWorkbench.tsx` / `api.ts` / `state.py`）

以下三种挂载方式均已通过 `tsc` 或真实 Chromium 验证。`ResourceEtaPanel` / `ResourceMonitorPanel` 只读呈现数据与发起只读 GET 请求，不提供任何启动训练、分配 GPU 或修改队列的操作。

### 方式 A：RunWorkbench 任务详情直挂（零新后端路由，立即可用）

已在 `apps/web/src` 用真实 `DagTaskDetail` / `DagRunView` / `EnvironmentRecord` 类型实测 `tsc --noEmit` 通过。主会话在 `RunWorkbench.tsx` 顶部从 `./environments` 导入组件后，放入任务详情卡片区域（例如 `dag-curves-card` 或 `dag-environment-card` 附近）：

```tsx
import {ResourceEtaPanel} from "./environments";

// 在任务详情渲染处（td 即 state.taskDetail，已保证 task_id/run_id 匹配）：
{td ? (
  <div style={{marginTop: 12}} data-testid="dag-resource-eta-07c">
    <ResourceEtaPanel
      projectId={project}
      taskDetail={td}
      environmentDetail={state.environmentDetail}
      nowSeconds={Math.floor(Date.now() / 1000)}
      title="资源监控与预计剩余时间（07C）"
    />
  </div>
) : null}
```

注意（重要诚实约定）：方式 A 仅使用 `taskDetail` 自带的参数与尝试记录时，若主会话**没有同时传入真实窗口遥测 `samples`**，运行中任务的观测吞吐与 ETA 会如实显示 **UNKNOWN（样本不足）**，不会拿任务平均墙钟伪造实时吞吐。要展示 KNOWN 区间，主会话应向 `samples` 传入真实采集的当前窗口样本（每项含 `units`+`active_seconds`+`input_length`+`batch_size`+`observed_at`+`lease_generation`+可选 `peak_allocated_bytes`），并在 `history` 传入同硬件同精度的历史回执窗口、在 `context` 传入目标 `total_units`/`input_length`/`batch_size`/`unit`：

```tsx
<ResourceEtaPanel
  projectId={project}
  taskDetail={td}
  samples={liveWindowSamples}     // 真实 worker 窗口遥测（可选但 KNOWN 必需足够样本）
  history={peerHistoryWindows}    // 同硬件/精度历史窗口（可选）
  context={{total_units: totalTokens, input_length: seqLen, batch_size: microBatch, unit: "tokens"}}
  environmentDetail={state.environmentDetail}
/>
```

### 方式 B：按 07B `job_id` / `device_uuid` HTTP 拉取（推荐环境详情与队列视图，需主会话接 3 条只读路由）

`resourceClient.ts` 已按以下固定路径实现请求与严格解析（**主会话接线时请保持路径一致，或传入自定义 `ResourceEtaClient` 对象覆盖 URL**）：

- `GET /api/v1/projects/{pid}/jobs/{job_id}/resource-eta`
- `GET /api/v1/projects/{pid}/resource-devices/{device_uuid}/monitor`
- `POST /api/v1/projects/{pid}/resource-eta/estimate`（请求体即 `telemetry` dict，纯计算无副作用）

主会话在 `api/__init__.py` 内挂接的最小参考实现（无需改 `state.py`，复用 `service.store.leases` 或 07B 现有 `DeviceLeaseManager` 实例，并把实时 worker 样本/历史按实际来源传入 `extra_samples`/`history`）：

```python
# api/__init__.py（供主会话参考，本任务未修改该文件）
from xmodel_ext.workflow.recovery import (
    collect_job_resource_eta, collect_device_resource_monitor, estimate_resource_eta,
)

@app.get("/api/v1/projects/{project_id}/jobs/{job_id}/resource-eta")
def get_job_resource_eta(project_id: str, job_id: str, now: float | None = None):
    lm = service.store.leases
    return collect_job_resource_eta(
        lm, job_id, project_id=project_id, now=now,
        include_history_from_same_device=True,   # 仅取同卡同项目 job_receipts；跨项目历史不混入
        # extra_samples=..., context=..., gpu_snapshot=...  # 主会话有实时遥测/07A 快照时传入
    )

@app.get("/api/v1/projects/{project_id}/resource-devices/{device_uuid}/monitor")
def get_device_resource_monitor(project_id: str, device_uuid: str, now: float | None = None):
    lm = service.store.leases
    return collect_device_resource_monitor(
        lm, device_uuid, project_id=project_id, now=now,
        include_history_from_same_device=True,
    )

@app.post("/api/v1/projects/{project_id}/resource-eta/estimate")
def post_estimate_resource_eta(project_id: str, telemetry: dict = Body(...)):
    if isinstance(telemetry.get("project_id"), str):
        require(telemetry["project_id"] == project_id, "cross-project telemetry rejected")
    return estimate_resource_eta(telemetry)
```

前端挂载：

```tsx
import {ResourceEtaPanel, ResourceMonitorPanel, createResourceEtaClient} from "./environments";
const resourceClient = useMemo(() => createResourceEtaClient(), []);

// 任务详情（07B job_id 可用时）：
<ResourceEtaPanel projectId={project} jobId={jobId} client={resourceClient} />

// 环境/设备详情（建议挂在 07A EnvironmentPanel 的选中环境详情卡下方，由主会话决定；物理卡队列按 device_uuid 全局解释）：
<ResourceMonitorPanel projectId={project} deviceUuid={deviceUuid} client={resourceClient} />
```

关于跨项目可见性约定（与 07B 一致）：
- 单任务接口强制 `job.project_id == 路径 project_id`（不一致服务端抛 `ContractError` → HTTP 400；前端解析器二次校验 `project_id`）。
- 物理 GPU 队列按 `device_uuid` **全局互斥**（07B 不变量），设备监控端点返回该卡全局队列项以如实解释 `GPU_LEASE_ACTIVE` 阻塞（不同项目排同一物理卡时，排队原因来自另一项目的持有者）；每条记录自带 `project_id` 列，组件 `queue_summary` 同时给出 `project_queued_count` 供前端过滤或标注展示。同卡历史吞吐回执校准默认只取**同项目**回执，不跨项目搬运训练数据。

### 方式 C：纯 `telemetry` prop（客户端 TS 镜像直接算）

```tsx
<ResourceEtaPanel projectId={projectId} telemetry={telemetryDict} nowSeconds={nowEpochSeconds} />
```

与 Python `estimate_resource_eta` 同构，已验证误差 `<1e-6`（实际到 ~1e-13 浮点舍入级），适合主会话已经持有 `telemetry` 但暂未加后端路由的场景。

## 8. 全套后端回归（`tests/run_full_suite.py`）

在共享工位最终代码上实际执行了全套后端回归（使用项目 `.venv` 的 Python 3.13，后台完整跑完至 runner 退出，日志位于临时文件 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\07c-full-regression.log`）：

- 命令：`.venv/Scripts/python.exe tests/run_full_suite.py`
- 精确汇总行：
  - `INVENTORY files=134 tests=1314`
  - `Ran 1314 tests in 1421.094s`
  - `FAILED (failures=15, errors=1, skipped=1)`
  - `RESULT run=1314 failures=15 errors=1 skipped=1`（`full_suite_exit=1`）
- 本次 runner 启动时 `test_r6_resource_eta.py` 尚未追加最后一条单位推断用例，因此全量内收集该文件 `14` 项；这 **14/14 项 07C 测试在全量运行内全部通过**（`FAIL`/`ERROR` 列表中无任何 07C 测试）。最终文件再单独运行 15/15 PASS、相邻 80/80 PASS（见第 4 节）。

**非 07C 失败归因（共享工作区并行任务在跑测期间正在改代码所致，不隐瞒、不冒充全绿）**：

全量共 16 个 `FAIL`/`ERROR` 条目，全部集中在以下 3 个与 07C 无关的模块；对全部失败 traceback 文本检索 `recovery.py`、`estimate_resource_eta`、`resourceEta`、`ResourceMonitorPanel`、`07C` 均为 **0 命中**：

1. `tests/api/test_r6_10d_cpu_journey_api.py`（并行 10D 任务新增的未跟踪测试文件）：**12 个 FAIL**。异常信息全部为 `AssertionError: 09A ledger did not converge for run ... reconcile_ok=False`（等待 09A 经验账本收敛超时，例如 `outcomes=['SUCCEEDED'] expected=['SUCCEEDED'] reconcile_ok=False`）。测试期间观察到另一进程正在并发运行并修改 `test_r6_10d_cpu_journey_api` / `service.py` / `state.py`。
2. `tests/workflow/test_r6_experience_ledger.py`（09A 经验账本，共享工位 `state.py`/`experience.py`/`service.py` 正在被并行修改）：**3 个 FAIL**（`test_duplicate_commits_skips_and_raw_duplicate_events_are_idempotent`、`test_review_A_cross_epoch_blocked_retry_two_facts_and_matching_experiences`、`test_review_B_gate_failure_and_unstarted_cancel_across_epochs`，均为 09A Fact/Experience 聚合集合断言差异）。
3. `tests/api/test_r45_six_direction_api.py`（历史 T05B 接口测试）：**1 个 ERROR**，为 Windows 清理临时目录失败 `OSError: [WinError 145] 目录不是空的`（后台 worker/进程仍占用临时目录句柄的环境竞态）。
4. 另有 `skipped=1`（runner verbosity=1 汇总数字，未单独展开跳过用例名）。

结论：07C 自身测试（后端 15/15、相邻 80/80、前端全套 232/232、TS `tsc`/build、Chromium 36/36）全绿；上述 16 项全量失败源自共享工位并行任务在运行期间的 09A 账本收敛问题与 Windows 临时目录清理竞态，需在 09A/10D 冻结后由主会话再跑 `tests/run_full_suite.py` 确认整仓全绿（本任务不越界修改它们的代码，也不把这次全量运行记为全绿 PASS）。

## 9. 未证明项（What was NOT proven）与遗留集成事项

1. **未证明 GPU/V100 真实负载下的预测精度与吞吐误差**：禁止 GPU 训练且未运行任何 CUDA/模型负载，因此 GPU 训练/生成/打分的吞吐范围、峰值显存估计与 ETA 误差全部 `NOT_RUN`。L3 07C 本身资源类型为 `WEB`（CPU/Web 工程实现），GPU 侧实测结论应留待 10B 实机垂直验收。
2. **未改训练适配器/supervisor 去产生周期性实时遥测**：现有 `native.py` / `df13_cuda.py` 的 `progress` 计数主要在 worker 进程内存与终态回执中更新；本任务边界不允许改 `service.py`/`state.py`/`native.py` 去新增周期遥测写入链路。因此主会话挂载时若没有向 `extra_samples`/`samples` 提供真实窗口遥测，运行中任务会如实显示 `INSUFFICIENT_SAMPLES` UNKNOWN，而非编造的吞吐/ETA。**要让正式运行页持续给出 KNOWN 区间，主会话/后续集成者必须接入真实的 worker 周期遥测来源**（或从真实进度游标+`history` 速率回执提供新鲜 `context.completed_units` 与 `progress_observed_at`，后者已有测试证明可在速率有校准历史时给出 KNOWN）。
3. **尚未挂入正式应用入口**：按任务分工未改 `RunWorkbench.tsx`、`api.ts`、`App.tsx`、`ToolWorkspace.tsx`、`EnvironmentPanel.tsx` 或 `api/__init__.py`。方式 B 的 HTTP 路径已在本次验证用的临时 FastAPI 应用上真实联通，但主会话的正式服务路由需由主会话按第 7 节接好后才在正式 `apps/web/dist` 中生效。`EnvironmentPanel.tsx` 挂载点建议也已给出，由主会话统一选择避免并行冲突。
4. **预测区间性质**：`eta.interval_basis = "MODEL_RESIDUAL_NOT_GUARANTEE"`，是基于匹配样本残差、样本量与长度/批量外推距离计算的概率型预测区间（含最小相对半宽下限），不是物理上界保证；极端未建模扰动（外部进程抢卡、其它项目高优先级插队、热降频、OOM 后换批）发生时，正在运行任务的剩余时间会偏离区间。暂停、排队与外部等待的完成时间不做猜测，一律 UNKNOWN 并附原因码。
5. **峰值显存口径**：`observed.peak_memory_bytes` 来自遥测/回执中的进程峰值字段（如 `torch.cuda.max_memory_allocated()` 对应的 `peak_allocated_bytes`，来源字段名在 UI 一并展示），与整卡 `total/free_memory_bytes`（快照/其它进程共享口径）分开显示；无观测值时显示 `未知`，不回退到参数估算内存冒充峰值。

## 最终独立复审（候选 `28eba54`）

独立复审（只读；10 个探针全部 PASS；Python / TS 8 组冻结向量 status / basis / reason_codes 完全一致，数值界相对差 ≤ 9.1e-16；`r6-resource-eta.test.tsx` 17/17、`test_r6_resource_eta.py` 19 OK）：07C **无 P0 / P1 / P2，P3=1（设计行为，记录）**。

- **P3-4（记录，未改）**：设备监控对未知 `device_uuid` 不返回 404，而是给出派生的空闲视图（`NO_QUEUED_JOBS`；无伪造峰值 / 任务 / 租约，authority 标志全 False）；共享设备队列按 07B 不变量全局呈现，逐任务带 `project_id` 标注。后续建议：`ResourceMonitorPanel` 显式标注 / 过滤他项目任务条目，并对完全无队列且无租约记录的 UUID 区分「未知设备」。
- 复审确认：ETA 只来自真实进度观察，无观察即 `INSUFFICIENT_SAMPLES` → `UNKNOWN`（`low/high/point=null`）；终态无 `finished_at` 绝不显示 `KNOWN 0s`；监控只读 SQLite，不调用 `nvidia-smi`，`runnable/gpu_allocated/queue_mutated` 恒 False。

## 旅程复活与挂载面板离线映射缺陷（`0d262e8`）

在当前树上重跑 `r6_07c_browser.py`（上次通过绑定 `ff43590`）暴露两层问题，均已处理：

1. **旅程自 `6bfd3f1` 起被静默遮蔽**：统一集成把 07C 生产路由注册进 `create_app`，FastAPI 按注册顺序匹配，旅程后注册的夹具路由（合成遥测喂给真实 store/manager）不再被命中，服务端 ETA 恒 `INSUFFICIENT_SAMPLES`，旅程在启动断言处失败。旅程现把三条夹具路由移到路由表前端；生产路由由 `tests/workflow/test_r6_resource_eta.py`、`r6-resource-eta.test.tsx` 与 `r6_unified_web_browser.py`（冷启动 UNKNOWN / 跨项目 / estimate 负例）覆盖。本文件 §5 的 36/36 记录自 `6bfd3f1` 起即不可复现，此事实此前未被声明。
2. **真实 UI 缺陷（已修复）**：挂载的 `ResourceEtaPanel` 与 `DeviceMonitorPanel` 以 `offline={st.online !== false}` 传参，语义反转——网络中断（`online=false`）渲染「请求未通过（HTTP 4xx / 服务拒绝，服务在线非离线）」告警，而 4xx 反而渲染「离线 / 连接中断」告警。该接线同样由 `6bfd3f1` 引入；视图层测试直接传 `offline` prop，故 18 个用例全绿却未触及接线，只有浏览器旅程能到达。现经 `offlineFromFetchState()` 单点映射（仅 `online === false` 判离线），并补回归：reducer 状态 → 映射 → 视图告警分支，以及真实 poller + client 在 `fetch` 拒绝时判离线、在 404 时判在线。修复后旅程 route-abort、Chromium 原生 `set_offline`、恢复在线三步均通过。

说明：这是在终审（R4 判 07C 仅 P3-4 记录项）之后、由复活陈旧旅程发现的缺陷，未经独立复审；处置证据为旅程与单测本身。
