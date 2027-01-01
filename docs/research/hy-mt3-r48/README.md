# Hy-MT3 R48/R49 执行实现（DAG revision 2）

按 `docs/research/hy-mt3-r48-r49-agent.md`、`hy-mt3-r48-r49-dag.md`、`hy-mt3-r48-r49-dag.json` 实现的可恢复 CPU/GPU 双队列执行框架。R48C00 独立预检 R44/R46 历史模型、数据、评分器和环境，不再等待 A100；R48C01 独立核验 R47 交接，只有 R48C14、R49C08 等最终结论显式依赖它。dry-run、单测或预检均不作为训练完成证据。

## 文件

| 文件 | 作用 |
|---|---|
| `scheduler.py` | 四逻辑队列、R47 未完时 1 个新增 CPU worker/收口后 2 个、1 个独占 GPU worker、真实 DAG 就绪刷新、条件 gate、共享 GPU 锁与占用核验、CPU CUDA/BLAS 隔离、OOM 新尝试、断点恢复与原子回执 |
| `node_runner.py` | 单节点执行器：每节点/尝试独立目录、任务锁、环境与代码摘要；CPU 节点不导入 torch 或探测 CUDA |
| `deployment.py` | 词典准入/四臂注入、整模型 Q4_K_M 导出/重载/Dev 回归、真机与独立 CPU 代理测量；缺前置条件明确 BLOCKED/UNVERIFIED |
| `handoff.py` | A100 严格交接：实时远端结果 SHA、final.json、24 节点终态、G16/G19 跳过证据及六阶段 ZIP/SHA256SUMS 双向回读 |
| `preflight.py` | R44/R46、模型全分片、词表、数据、评分器与环境预检；R44 原始记录及逐行提示词/预算身份绑定 |
| `r44_prompt_verify.py` | 隔离历史 `common` 模块的 CPU 提示词/预算复核子进程 |
| `common.py` | 哈希/原子写、纯 CPU 秩预算、偏移往返、旧行冻结、双向固定分母、语义族 paired bootstrap、规则关键事实筛查 |
| `modeling.py` | Base/Q07/Q04/Q05/M64Clip2/7B(NF4) 加载、Dev900 固定预算贪心生成、COMET+chrF++ 调用 |
| `trainlib.py` | Q07 配方短训、LoRA 等参数预算、SplitEmbedding 旧行冻结、TD 蒸馏、检查点/恢复 |
| `handlers_r48.py` | R48 的 22 个节点（C00–C14、G01–G07）实现 |
| `handlers_r49.py` | R49 的 20 个节点（C01–C08、G01–G12）实现；条件分支由调度器 gate 决定 SKIPPED 或执行 |
| `tests/` | 151 项单元/最小真实 handler 回归，含静态未定义名、DAG 输入可达性、R44 负向身份、A100 非法交接、三种子、真实联合/消融资格、部署负向路径、GPU 租约竞争及 R47 未完独立执行 |

## 实现验证（非正式实验结论）

- 本地：`pytest docs/research/hy-mt3-r48/tests -q` 为 151 passed；`ruff check --select F401,F811,F821,F823` 与全包编译通过。
- LAN200 stage-two 隔离目录：编译通过，92 项标准库 unittest 通过（venv 无 pytest，未把 pytest 专用测试记为远程通过）；真实 R48C01/R49C04/R49G11 最小执行在缺少交接、上游和浮点资格时均明确 BLOCKED。
- LAN200 真实 R48C00：模型/数据/环境预检通过，Dev900 为双向各 450、两套训练 JSONL 各 58,050 条且可解析；CPU 执行未探测 CUDA。
- R44 `base` 目录已映射到 `base18`。base18 与 M64Clip2 的模型、FP16、词表、900/900 提示词/预算、原始输入及评分回执匹配，可在二次哈希绑定后复用。
- R44 7B 是 FP16，当前 7B 是 NF4，且预算复核失配，因此禁止复用并重新生成；不得把历史 FP16 结果标成 NF4。
- 此前真实冒烟覆盖模型加载/生成/COMET、R48C04/G02/G03/G04/G05/C05/C08/C09/C10 与 R49C01；这些记录不替代本轮正式 DAG 回执。

## 运行

```bash
python scheduler.py --root ~/.cache/mt-pruning/r48-r49-v1 \
  --dag ~/.cache/mt-pruning/r48-r49-v1/code-r2-stage1/hy-mt3-r48-r49-dag.json \
  --runner ~/.cache/mt-pruning/r48-r49-v1/code-r2-stage1/node_runner.py \
  --cpu-workers 2 --gpu-workers 1
```

私有根：`~/.cache/mt-pruning/r48-r49-v1/`（节点/种子/尝试独立目录、锁、回执、日志、私有归档）。正式结果将按合同补齐 `hy-mt3-r48.md/.jsonl`、`hy-mt3-r49.md/.jsonl` 与私有 ZIP（含 SHA256SUMS 与回读校验）。独立 Test 默认 SKIPPED，不调用付费评测接口。
