# R4.3 — specialization method pools, detailed execution overlay

Owner directed split of ST01–ST04. Retain prior seven completed parent scopes and original 10/16 qualification. The canonical DAG now has 33 nodes / 81 edges / 11 layers, including ST00 plus 16 children and four aggregate parents. Original parent denominator remains 16; report both denominators. No new engine or separate scheduler. ST00 is advisory metadata and preflight only; actual routes must use CapabilityDefinition, RecipeDefinition, AdapterSupport and existing service-issued evidence. No candidate backend name implies installed API or actual compatibility.

## Detailed nodes

| ID | Scope | Dependencies | Priority |
|---|---|---|---|
| ST00 | 统一 Method / Adapter 规划契约与方法目录 | DF01, ST05 | P0 |
| ST01.1 | 蒸馏接口与教师能力识别 | ST00, DF06 | P0 |
| ST01.2 | 响应、序列与解释蒸馏 | ST01.1, ST02.1 | P0 |
| ST01.3 | Token / Logits KD | ST01.1, ST02.1 | P0 |
| ST01.4 | 高级蒸馏扩展 | ST01.3 | P1 |
| ST02.1 | 统一原生训练接口 | ST00, DF06 | P0 |
| ST02.2 | 参数高效与选择性训练 | ST02.1 | P0 |
| ST02.3 | 领域继续预训练 | ST02.1 | P0 |
| ST02.4 | 高级训练扩展 | ST02.2, ST02.3 | P1 |
| ST03.1 | 重要性分析及裁剪结构计划 | ST00, ST05, DF06 | P0 |
| ST03.2 | 物理结构化剪枝 | ST03.1 | P0 |
| ST03.3 | MoE 专家剪枝 | ST03.1 | P0 |
| ST03.4 | 迭代剪枝与能力恢复 | ST03.2, ST03.3, ST01.2, ST02.2, EV01 | P0 |
| ST04.1 | 量化格式与原生后端能力 | ST00, ST05, DF06 | P0 |
| ST04.2 | 常用 PTQ 与部署量化 | ST04.1 | P0 |
| ST04.3 | 领域校准及混合精度 | ST04.2, EV01 | P0 |
| ST04.4 | 高级量化扩展 | ST04.3 | P1 |

## Implementation policy

- Native tiny model fixtures constructed locally, no production weight downloads or selected-model training. Reuse existing T01/G01 exact evidence; validate new interfaces. V100 only where local native dependencies or hardware verification require it; CPU first, no heavy load on jump host. Candidate upstream APIs require installed-version verification before binding.
- P0 core routes: response KD + SFT, logits KD, LoRA/full/selective training, DAPT/TAPT, importance/physical dense and MoE pruning/recovery, common PTQ and calibration. Prioritize one useful real route per subtask; explicitly record unsupported alternatives. P1/P2 cataloged and extensible, only representative useful native experiment when feasible. No silently treating blockers as native results.
- Data contracts: FIT supervision, raw corpus text, preferences, reward tasks, representative inputs. Preferences/corpus/reward view adapters are not present by default; no fabricated data qualification. Independent evaluation stays separate. ST06 binds Inspector and actual lane evidence; EX01 extends this contract and experience. UX01 remains actual end-to-end acceptance.
- Composition candidates: response KD→LoRA; DAPT→SFT; pruning→KD→recovery; SFT→GPTQ/AWQ; expert prune→selective tune; prune→distill→tune→quant; calibration→mixed precision; evaluation→gap refill→retrain. These are proposals until actual typed recipe and service route exist.

ST06 starts after shared contracts and the four foundational adapter/analysis nodes, not after advanced method experiments. The final UX01 join consumes all completed family lanes. Advisory parameter ranges are product defaults, not native backend mapping or compatibility promises.
