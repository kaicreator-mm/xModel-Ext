# Hy-MT3 R48/R49 执行实现（等待 R47 A100 交接）

按 `docs/research/hy-mt3-r48-r49-agent.md`、`hy-mt3-r48-r49-dag.md`、`hy-mt3-r48-r49-dag.json` 实现的可恢复 CPU/GPU 双队列执行框架。当前提交只包含**脱敏代码、测试与说明**；真实实验尚未开始，入口 `R48C01` 等待 R47 的 A100 交接（`final.json`、24 项回执、私有包与远端 R47 results commit），不把任何 dry-run/冒烟结果当作正式结论。

## 文件

| 文件 | 作用 |
|---|---|
| `scheduler.py` | 四逻辑队列（R48_CPU/G　R49_CPU/G）、2 CPU + 1 独占 GPU worker、DAG 就绪刷新、下游优先排序、条件 gate（rank/language/dict/joint/quant/device/test）、锁冲突、GPU 租约/占用核验、OOM 新尝试、断点恢复、原子回执与单写者 `progress.jsonl` |
| `node_runner.py` | 单节点执行器：每节点/尝试独立目录、任务锁、环境与代码摘要、原子 `result.json` |
| `common.py` | 哈希/原子写、偏移往返与跨边界披露、旧行冻结、双向固定分母、语义族 paired bootstrap、规则关键事实筛查 |
| `modeling.py` | Base/Q07/Q04(1025 扩词)/Q05/M64Clip2/7B(NF4) 加载、Dev900 固定预算贪心批量生成、COMET+chrF++ 调用 |
| `trainlib.py` | Q07 配方的短训库：LoRA 等参数预算（256 attn-rank units）、SplitEmbedding 旧行冻结、TD 蒸馏、组合方向响应位 `lm_head` 快路径、检查点/恢复 |
| `handlers_r48.py` | R48 的 21 个节点（C01–C14、G01–G07）实现 |
| `handlers_r49.py` | R49 的 20 个节点（C01–C08、G01–G12）实现；条件分支由调度器 gate 决定 SKIPPED 或执行 |
| `tests/` | 18 项单元测试（scheduler 10 + integrity 8） |

## 已做的实现验证（均非正式实验证据）

- `pytest docs/research/hy-mt3-r48/tests -q`：18 passed。
- V100 冒烟：模型加载/生成/COMET 链路；7B NF4 加载；R48C04（58,050 行 offsets，skipped=0，char coverage=1.0）；R48G02（256 词/938 probes 向量化抽取与可恢复率）；R48G03、R48G04、R48G05、R48C05、R48C08、R48C09、R48C10、R49C01 均可在真实私有输入上跑通；组合方向快路径与旧实现 loss 差 <3e-8。
- R44 `eval/mobile` 的 7B/base/M64Clip2 Dev900 原始记录与 R46.8 协议、panel、adapter sha 身份匹配，将在 R48G01 中复用并记录来源（省去 7B 重生成）。

## 运行

```bash
python scheduler.py --root ~/.cache/mt-pruning/r48-r49-v1 \
  --dag ~/.cache/mt-pruning/r48-r49-v1/hy-mt3-r48-r49-dag.json \
  --runner ~/.cache/mt-pruning/r48-r49-v1/code/node_runner.py
```

私有根：`~/.cache/mt-pruning/r48-r49-v1/`（节点/种子/尝试独立目录、锁、回执、日志、私有归档）。正式结果将按合同补齐 `hy-mt3-r48.md/.jsonl`、`hy-mt3-r49.md/.jsonl` 与私有 ZIP（含 SHA256SUMS 与回读校验）。
