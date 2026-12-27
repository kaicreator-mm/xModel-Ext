# R6 06C · CUDA 外部队列准入与独立复审

## 精确主体与结论

- 代码提交：`3f608b58132dd87482bac766c31ea31a733eba62`。
- 范围：`native_hf.py`、`hymt.py`、`df13_cuda.py`、`test_native_hf.py`。
- 独立 delta 复审：**PASS，P0=0 / P1=0 / P2=0 阻塞项**。复审者独立运行 13/13 个运行时探针，而非只采信 Builder 测试。
- 边界：全部验证均无 GPU、无训练、无 V100 队列修改。1.8B/7B/J 的真实 GPU 小步仍为 NOT_RUN。

## 门禁行为

1. CUDA 生产必须具有父进程只读 `queue_idle_probe` 生成的已验证回执；缺 probe、忙队列、双来源歧义均 fail closed。忙队列在创建 job 目录或 `Popen` 前拒绝，不杀外部进程。
2. 回执绑定 EffectiveConfig、project、StartRef、模型目录、输出目录、queue id、原始文件 SHA-256 和 TTL。worker 通过受控 argv 接收回执与文件摘要，不接收 job.json 中的 callable 或 queue idle 字段，也不重新查询调度器。
3. CLI 对称强制 `--queue-probe-json` 与 `--queue-probe-sha256`：缺文件、缺摘要、摘要不符均拒绝。自洽伪造 idle 但缺受控 SHA 参数的独立探针在创建输出目录前失败。
4. `observed_at` 必须是有限 int/float（bool 拒绝）；缺失、None、字符串、容器、NaN/Inf 均映射到干净 `ValueError` / `NativeHFContractError(QUEUE_IDLE_RECEIPT_REJECTED)`，不泄漏 KeyError/TypeError。
5. TTL 默认 60 秒；launcher 的受控 `queue_probe_max_age_seconds` 可在 `(0,3600]` 内调整，经 argv 传入 worker 并写入证据，禁止从 job.json 注入。120 秒回执在默认 TTL 下拒绝、显式 300 秒下通过的差分探针已复跑。
6. CUDA handler 成功路径从磁盘调用 `load_and_verify_native_hf_terminal(require_complete=True)` 权威重验 terminal、receipt、adapter 与配置摘要，再从原始字节生成 `native-terminal.json` 的 SHA-256 handle；不再存在未定义 `nt_handle` 的成功崩溃，queue idle evidence 完整传播。

## 独立复跑与相邻回归

- 独立运行时探针：13/13 PASS。
- `test_native_hf.py`：35/35 PASS。
- `test_hymt.py`：19 项 OK，1 个既有环境 SKIP。
- `test_r45_df13_native.py`：23/23 PASS。
- `test_df13_matched_arms.py`：11/11 PASS。
- 10B 非 GPU 垂直测试：7 项 OK，其中 1 个本地真实模型路径未配置时 SKIP。
- Builder 相邻回归另含 EffectiveConfig、plan preflight、extension SDK、environments、preference TRL，均通过。

## 信任边界

无密钥 SHA-256 不是对完全控制启动命令和文件系统的攻击者的签名机制；本门禁的信任边界是正式服务父链：父进程必须执行真实只读 probe，worker 只验证父链回执与绑定。该边界不被宣称为操作系统级安全隔离，也不替代真实 GPU、模型质量或部署验收。
