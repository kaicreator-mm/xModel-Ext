# R47.15–20 本地进度 · hy-mt3-r47-15

- 分支：`research/r47-15-20-local`（隔离检出，只在本检出内工作）
- BASE_SHA：`b6899a75c5e09e018a637cdda03f8992cfb1303c`（本地 HEAD，未做任何远端操作）
- 依据：执行单 [hy-mt3-r47-agent.md](../hy-mt3-r47-agent.md) v2 · 决策 [hy-mt3-r47-dag.md](../hy-mt3-r47-dag.md) 修订 2 · 依赖 [hy-mt3-r47-dag.json](../hy-mt3-r47-dag.json)（24 节点，entry A77，旧 Q4 单作废）
- 私有回执：`./progress.jsonl`（本地原子追加，`.gitignore` 排除，不入库）
- 状态台账：`./state.json`（24 节点终态来源；A100 收口时更新）

## 节点状态

| 节点 | 状态 | 说明 |
|---|---|---|
| A77 复核与锁集 | **BLOCKED**（离线部分 DONE） | 私有包 `R47-HyMT3-A73-A76.zip` 在本隔离检出不可得：`~/.cache/mt-pruning/r47-nnp` 不存在，检出内无任何 zip，禁止 SSH/外部通道。离线审计与锁定代码、合成夹具、测试已实现并跑通；真实「只读解压 + 复算 v3 + 31 项待审 + 泄漏 0」**未执行**。 |
| A78–A100 | LOCKED | 依赖规则：BLOCKED / HOLD 不解锁后继。A77 未 DONE，全部下游不可启动。 |
| 并行就绪工作（非 DAG 节点） | DONE | 无远端连接时的授权工作：本地构造器 `d15.py`、评分测试 `scorer.py`（严格层 + v3 语义层重实现，含中文数词）、确定性调度器 `scheduler.py`、pytest 测试套件。 |

## A77 实测阻塞依赖（真实证据不可得，不伪造）

| 阻塞项 | 影响的验收 | 状态 |
|---|---|---|
| `R47-HyMT3-A73-A76.zip`（JSONL 台账 R47.14 `sha256=f17ce7d9f7bf207c73640296fb52574ec4fbc14855c294160480a1dd234f5a7a`） | 只读解压校验清单、复算 v3、31 项待审计对 | BLOCKED |
| a61_64 私有 48 短语训练缓存 | lock.json 冻结训练缓存哈希 | BLOCKED |
| R47.10 的 16 条动作回归源句（在私有包内） | D15 动作集 16 句 | BLOCKED → D15 PARTIAL |
| 已准入、与训练隔离的真实 Dev 20 句 | D15 dev 20 句 | BLOCKED → D15 PARTIAL |
| 已核验自然度的 4 个模板族 | D15 主集自然度核验 | BLOCKED → 模板 SYNTHETIC，自然度 NOT_VERIFIED |

## 本轮已完成（离线、可复算、无外部依赖）

1. `scorer.py` — A77 冻结评分器重实现：严格层（阿拉伯数字精确字段）+ v3 语义层（数字与单位/币种绑定、保守同义词、中文数词解析），含待审（pending）判定 `reimpl_v1`。**注明**：R47.14 的权威 v3 与待审规则在私有包评分器内，离线重实现仅用于本地测试与离线审计；包到位后以包内评分为准并逐项比对。
2. `audit.py` — A77 审计 CLI：ZIP 只读解压到临时目录、`SHA256SUMS` 与 `manifest.json` 校验、与 JSONL 台账 R47.14 条目哈希比对、离线复算、泄漏检查、生成 `audit.json` + `lock.json`。包不可得时输出 `status=BLOCKED` 并列出 `blocked_on`，不生成通过结论。
3. `d15.py` — D15 构造器（144 句结构：64 主 + 16 诊断 + 12 纠正 + 16 动作 + 16 保留 + 20 Dev），按来源/归一化句/模板族隔离，训练泄漏检查（命中即 FAIL），短缺如实报实际数 → PARTIAL。
4. `scheduler.py` — 确定性 CPU 调度器：DAG 就绪计算、`DONE/SKIPPED` 解锁、BLOCKED/HOLD 不解锁、就绪按预计耗时降序 + 编号升序、最多 2 worker、互斥锁文件、G16/G19 负结果跳过表、原子回执写入 `progress.jsonl`。
5. `tests/` — pytest：正例/反例/中文数词、截断与保留、泄漏检出（正反例）、夹具包篡改检出、台账哈希比对、D15 计数与模板族覆盖、调度排序与互斥。
6. `fixtures/` — 合成夹具（合成包、合成训练参照、合成模板表），全部标记 SYNTHETIC，不冒充真实证据。

## 验证

```bat
python -m pytest docs\research\hy-mt3-r47-15\tests -q
```

结果见下方「测试回执」。

## 测试回执

```
C:\...\> python -m pytest docs\research\hy-mt3-r47-15\tests -q
...................................................................      [100%]
67 passed, 1 warning in 1.63s          （warning 为 pytest_asyncio 弃用提示，与本仓代码无关）
```

- 覆盖：中文数词解析/回环 14 组、严格层 vs v3 层正反例、截断与保留、纠正句子句结构（含中文数词与同义词）、pending `reimpl_v1` 正反例、`score_all` 聚合与未计分集合；D15 计数 144、模板族四单位覆盖、同对谓语共享、泄漏检出、跨锁隔离、回归/同形词记账、`evaluate_status` 纯逻辑；审计无包阻塞、锁定冻结项哈希、合成包复算（27 格、严格 6/9/3、v3 6/9/9、待审 0、截断 0）、篡改检出、台账哈希匹配与不匹配、泄漏 FAIL、测试日志 PASS/FAIL；调度就绪、耗时降序+编号升序、2 worker 上限、BLOCKED/HOLD 不解锁、G16 负结果跳过、互斥与陈旧锁回收、回执与产物哈希、真实 DAG 24 节点入口。
- 完整输出：`test_report.txt`，已由 `audit.py --test-log` 记入 `audit.json.offline_tests`。

## 实际运行产物

| 产物 | 结果 |
|---|---|
| `state.json` | 24 节点；A77 `BLOCKED`（5 条 `blocked_on`），A78–A100 `LOCKED`；`parallel_work` P1–P4 记录离线并行工作 |
| `progress.jsonl` | 私有回执 2 条（init / release），本地不入库 |
| `d15_offline.json` | `PARTIAL`，counts 64/16/12/16/16/20 = 144，leakage 0，reasons：合成源、自然度未核验、fixture 不得 LOCKED |
| `audit.json` | `status=BLOCKED`，`blocked_on=[private_package:…]`，`leakage=NOT_RUN`，`offline_tests=PASS`，`a77_acceptance.verdict=NOT_PASS` |
| `lock.json` | `status=PARTIAL`，冻结 seeds/臂/16384 参数/读出 R4 协议/scorer+policy+dag 哈希；`blocked_on`：私有包、训练缓存、D15 非 LOCKED |
| `hy-mt3-r47.jsonl` | 追加 R47.15 条目：`status=BLOCKED`、`archive=null`、`sha256=null`（无包不造哈希） |

验证：`git diff --check` 通过；`git check-ignore` 确认 `progress.jsonl`、`__pycache__` 被忽略；未 fetch、未 push、未改远端、未触碰其他 worktree、无凭据访问。

## 下一步

1. 私有包到达后：`python audit.py --package <zip> --train-ref <train缓存导出> --d15 d15.json --test-log test_report.txt` → 复算 v3 与 31 项待审，与台账条目哈希及包内 `scores.json` 逐项比对；差异如实上报，匹配且训练缓存哈希可冻结后 A77 才可转 DONE 并解锁 A78/A79。
2. 训练缓存与已核验模板到位后重跑 `d15.py` 出正式 `d15.json`（去 SYNTHETIC、naturalness=VERIFIED），补动作集与真实 Dev；不足 144 句按 DAG 记 PARTIAL，先跑可用分片。
3. GitHub 台账（`hy-mt3-r47.md`）、PR 与远端 HEAD 回读需要远端操作，本轮禁令下未执行，待授权后补；本地 JSONL 已追加 BLOCKED 条目。
4. 本轮未提交任何 commit（用户未授权提交）；改动仅在本地工作区。
