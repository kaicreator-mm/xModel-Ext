# R6 06F · 隔离后端适配证据

## 实现

- `EffectiveConfig → argv + YAML → Receipt`：纯编译生成带 `plan_digest` 的受控命令；preflight 在目标隔离 Python 中核对版本锁、模型/FIT 文件、本地安全约束及 LLaMA-Factory 自身 parser 的参数消费。
- 执行必须显式 `allow_launch=True`，使用全新 attempt 目录、私有 FIT 数据目录、受控空 cwd 和从零构造的离线环境；不继承凭证/代理/PYTHONPATH，不注册进 06A CPU 工程 handler。
- Windows Job Object + 原生进程树回收、POSIX process group；取消和超时区分，非零退出、日志脱敏、部分进度与配置偏差均形成机器可读 Receipt。
- 未验证组合默认禁用；LLaMA-Factory Hy-MT 单列硬禁用，不改变原生 HF/Hy-MT 路径。BLOCKED 不得声称 launched，SUCCEEDED 必须绑定 exit 0、参数消费与原生证据摘要。

## 验证

- 修复后 06F 两专项：27/27 PASS（91.589 秒，含 3 个审查负例）。
- extension SDK、Chat、既有训练、engine、native fixture 回归：26/26 PASS；04B EffectiveConfig：39/39 PASS；相邻 06C native_hf：23/23 PASS。合计 **115/115 PASS**。
- 新增校验：摘要字段缺失 fail-closed、parser 四个 runtime 安全键必须存在、spawn 前模型 TOCTOU 重核、16 MiB 有界日志哈希、失败映射全局去重。
- 真实当前解释器无 `llamafactory`：只读探针返回 `BLOCKED / CLI_MISSING`、`launched=False`，不是 fixture 假通过。
- fixture 覆盖 CLI 缺失、退出码 23/7、真实 Python 退出 2、取消/超时及孙进程退出、启动前配置偏差零训练、退出后 YAML/adapter 偏差、Receipt 篡改回读。
- 本地构造 tiny Qwen3 两步与 tiny HunYuan 一步通过既有 HF/TRL `train_cpu` 对照，证明不影响 HF；这些不是 LLaMA-Factory 或 GPU 结果。
- 日志：`D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06f-evidence\`。

## 独立审查

最终独立复审绑定 **`6124355ab646864bd954f691a1809ace4afe478d`：PASS，P0=0、P1=0、P2=0**。摘要缺失和 parser 安全键省略均由原探针验证转为拒绝；模型 TOCTOU、日志哈希上限和映射去重加固通过，27/27 专项在候选 SHA 独立复跑通过。探针阶段 workdir 非空窗口保持首轮 fail-closed 的接受残留；真实上游 NOT_RUN 单列。

## NOT_RUN / 边界

真实上游 LLaMA-Factory 当前未安装，真实上游训练与结果导入为 NOT_RUN；fixture 仅证明适配器、进程控制、parser 和回执合同。未下载模型、未访问 holdout/Test、未使用 GPU/V100。后续真实小步必须使用独立锁版本环境并继续核对 warmup 等参数消费，不能由 fixture 外推。
