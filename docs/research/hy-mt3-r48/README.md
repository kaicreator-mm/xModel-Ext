# Hy-MT3 R48/R49 执行实现（DAG revision 2）

按 `docs/research/hy-mt3-r48-r49-agent.md`、`hy-mt3-r48-r49-dag.md`、`hy-mt3-r48-r49-dag.json` 实现的可恢复 CPU/GPU 双队列执行框架。R48C00 独立预检 R44/R46 历史模型、数据、评分器和环境，不再等待 A100；R48C01 独立核验 R47 交接，只有 R48C14、R49C08 等最终结论显式依赖它。dry-run、单测或预检均不作为训练完成证据。

## 文件

| 文件 | 作用 |
|---|---|
| `scheduler.py` | 四逻辑队列、R47 未完时 1 个新增 CPU worker/收口后 2 个、1 个独占 GPU worker、真实 DAG 就绪刷新、条件 gate、共享 GPU 锁与占用核验、CPU CUDA/BLAS 隔离、OOM 新尝试、断点恢复与原子回执 |
| `node_runner.py` | 单节点执行器：每节点/尝试独立目录、任务锁、环境与代码摘要；CPU 节点不导入 torch 或探测 CUDA |
| `deployment.py` | 词典准入/四臂注入、整模型 Q4_K_M 导出/重载/Dev 回归、真机与独立 CPU 代理测量；缺前置条件明确 BLOCKED/UNVERIFIED |
| `handoff.py` | A100 严格交接：真实 R47.20 只读产物适配器（G19 结构化决策 + ZIP 成员摘要派生跳过证据）、独立 handoff 清单（远端提交/final.json 摘要/六阶段 ZIP 摘要绑定）、GitHub API 实读与 24 节点终态回读 |
| `recover.py` | 安全节点边界恢复：暂停旧调度器（不中断在跑子任务）、等待子任务自然结束、接管 result.json、仅重置失败节点并只启动一个调度器 |
| `preflight.py` | R44/R46、模型全分片、词表、数据、评分器与环境预检；R44 原始记录及逐行提示词/预算身份绑定 |
| `r44_prompt_verify.py` | 隔离历史 `common` 模块的 CPU 提示词/预算复核子进程 |
| `common.py` | 哈希/原子写、纯 CPU 秩预算、偏移往返、旧行冻结、双向固定分母、语义族 paired bootstrap、规则关键事实筛查、LoRA 初始化身份摘要 |
| `modeling.py` | Base/Q07/Q04/Q05/M64Clip2/7B(NF4) 加载、Dev900 固定预算贪心生成、COMET+chrF++ 调用 |
| `trainlib.py` | Q07 配方短训、LoRA 等参数预算、建 LoRA 前随机种子与初始化身份记录、SplitEmbedding 旧行冻结、TD 蒸馏、检查点/恢复 |
| `handlers_r48.py` | R48 的 22 个节点（C00–C14、G01–G07）实现；C13 区分 adaptive_rank/gradient/causal/circuit/mechanism_incremental_gain；G06/G07 建 LoRA 前设种子并记录初始化身份；终态归档使用同一不可变快照计算摘要和 ZIP，失败不得 DONE |
| `handlers_r49.py` | R49 的 20 个节点（C01–C08、G01–G12）实现；条件分支由调度器 gate 决定 SKIPPED 或执行；数值稳定与新增词元功能有效性独立判定 |
| `diag_r49g03.py` | 只读新增词元诊断：训练标签覆盖、逐行权重/重载绑定、teacher-forced logit/prob/rank/旧词元竞争、自由生成及不 step 的输入/输出梯度分解 |
| `postprocess_r49g01.py` | 只读 G01 配对 CI、截断/事实错误、双向 token 压缩与 rep512/rep1024 候选清单 sidecar；不替代冻结评分或正式配方 |
| `tests/` | 212 项单元/最小真实 handler 回归，含静态未定义名、DAG 输入可达性、归档活跃写入快照、R44 负向身份、真实 R47 格式与清单绑定、机制选层不优于梯度负向回归、参数初始化可复现、安全边界恢复、三种子、真实联合/消融资格、部署负向路径、新增词元零生成功能负向、GPU 租约竞争及 R47 未完独立执行 |

## 实现验证（非正式实验结论）

- 本地：`pytest docs/research/hy-mt3-r48/tests -q` 为 151 passed；`ruff check --select F401,F811,F821,F823` 与全包编译通过。
- LAN200 stage-two 隔离目录：编译通过，92 项标准库 unittest 通过（venv 无 pytest，未把 pytest 专用测试记为远程通过）；真实 R48C01/R49C04/R49G11 最小执行在缺少交接、上游和浮点资格时均明确 BLOCKED。
- LAN200 真实 R48C00：模型/数据/环境预检通过，Dev900 为双向各 450、两套训练 JSONL 各 58,050 条且可解析；CPU 执行未探测 CUDA。
- R44 `base` 目录已映射到 `base18`。base18 与 M64Clip2 的模型、FP16、词表、900/900 提示词/预算、原始输入及评分回执匹配，可在二次哈希绑定后复用。
- R44 7B 是 FP16，当前 7B 是 NF4，且预算复核失配，因此禁止复用并重新生成；不得把历史 FP16 结果标成 NF4。
- 此前真实冒烟覆盖模型加载/生成/COMET、R48C04/G02/G03/G04/G05/C05/C08/C09/C10 与 R49C01；这些记录不替代本轮正式 DAG 回执。
- 增量整改（f71866d 之后）：真实 R47.20 `final.json` 无顶层 status/结果 SHA、A97–A99 仅有 status+note；适配器只读原始文件并从 `a93_96/selection.json` 的结构化 `G19.decision=NO_CANDIDATE_FROM_G18:A97-A99_SKIPPED`、`candidates=[]` 与 ZIP 成员摘要派生证据，notes 不能授权跳过。结果提交由独立 `handoff/A100_READY.json` 清单绑定（GitHub API 实读分支 SHA/commit/tree/blob 内容与本地字节核对），不在 final.json 内写自身提交 SHA。
- LAN200 实测：`git ls-remote https://github.com/...` 间歇 `Recv failure: Connection reset by peer`（39s 失败），而 `gh api` 可直接读取 GitHub；因此 R48C01 优先实时 GitHub API 校验，网络不可用时仅接受清单内已绑定本地字节的具体 GitHub 证据，拒绝 `{"ok": true}` 式自签布尔证明。
- R48C13 同时输出 `adaptive_rank_supported`、`gradient_supported`、`causal_supported`、`circuit_supported`、`mechanism_incremental_gain`；因果/回路必须逐种子同时胜过 uniform、random、gradient 三种子匹配对照，缺失对照不授予机制收益，梯度获胜不视为机制分析获胜。
- R48G06/G07 在建 LoRA 前设置随机种子并记录初始化身份；旧 uniform adapter 无 `init_identity.json` 被判未验证，仅 `uniform|seed47` 受影响重跑。R48G03 梯度阶段冻结 1.8B 基座参数并启用检查点，避免全量参数梯度 OOM。
- Runtime delta 3：R48C14 attempt 2 仅重建 R48.6/R48.7，6 个合格包原样复用，8/8 回读通过；旧失败包与 `DONE + archives_verified=false` 回执保留。R49G03 实测 `binding_ok=true`、`stability_ok=true`、`effectiveness_ok=false`：9 个 run 的 zh-my 新词元生成均为 0，rows-only NTP teacher-forced 新词元 top-1 仅 0.545%，不得以数值稳定认定扩词有效。G04 不重复近似等价的 `ntp_decay`；G05 仅新增三个选层臂，身份匹配的 rows-only/all-LoRA 对照经逐 seed 校验后复用。
- G01 sidecar 保留原始评分并补全逐 seed 配对 CI、截断/事实筛查与双向 token 压缩。rep256 的优势是质量而非压缩；rep512/rep1024 仅为候选清单，1024 集合等同原 Q04 新增全集，未替代正式配方。

## 运行

```bash
python scheduler.py --root ~/.cache/mt-pruning/r48-r49-v1 \
  --dag ~/.cache/mt-pruning/r48-r49-v1/code-r5-<sha>/hy-mt3-r48-r49-dag.json \
  --runner ~/.cache/mt-pruning/r48-r49-v1/code-r5-<sha>/node_runner.py \
  --cpu-workers 2 --gpu-workers 1

# 编排端构建独立 R47.20 handoff 清单（真实 GitHub API 读取 + 本地产物绑定）
python3 handoff.py --r47-root ~/.cache/mt-pruning/r47-nnp \
  --result-sha <exact 40-hex result commit> \
  --out ~/.cache/mt-pruning/r48-r49-v1/handoff/A100_READY.json

# 安全节点边界恢复（暂停旧调度器、等待在跑节点结束、重置失败节点后只启动一个新调度器）
python3 recover.py --root ~/.cache/mt-pruning/r48-r49-v1 \
  --old-scheduler-pid <pid> --reset-tasks R48G03,R48G06 \
  --code-dir ~/.cache/mt-pruning/r48-r49-v1/code-r5-<sha> \
  --python ~/venvs/mt-r39-dense-r1/bin/python
```

私有根：`~/.cache/mt-pruning/r48-r49-v1/`（节点/种子/尝试独立目录、锁、回执、日志、私有归档）。正式结果将按合同补齐 `hy-mt3-r48.md/.jsonl`、`hy-mt3-r49.md/.jsonl` 与私有 ZIP（含 SHA256SUMS 与回读校验）。独立 Test 默认 SKIPPED，不调用付费评测接口。
