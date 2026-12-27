# Hy-MT3 中缅特化实验索引

2026-12-27 快照 · [下一轮 R44–R47](R44-R47.md) · [训练清单](runs.csv) · [配对结果](metrics.csv) · [执行脚本索引](sources.json) · [分轮证据](evidence/)

本目录维护私有研究证据。平台代码与研究实验使用独立分支，历史来源保持不变。研究跟踪 [#92](https://github.com/kaicreator-mm/xModel-Ext/issues/92)、[#103](https://github.com/kaicreator-mm/xModel-Ext/issues/103)。R43 快照只记录开跑，后续需要用终态回执更新。无自动发布或训练触发器。

## 先读这些结论

- 早期 A–G 的 147 条 Dev 和独立测试结论存在差异。不能由小 Dev 判定 1.8B 已追平 7B。H/I/J 在旧面板上有进展，J 作为工作对照。7B 微调版 7t 在 1000 条手机 Dev 上相对 J 的中译缅、缅译中 chrF++ 分别约 +2.86、+3.09，单独看待 7B Base。
- R41 已执行 C0/C25。手机 Dev 上 C25 相对 J 中译缅 +0.399、缅译中 −0.487 chrF++，两向区间均跨零。C0 相对 J 分别为 +0.134、−0.091。不能直接从这两组相对 J 的结果推断 C25 相对 C0 显著性。R44 先用缓存做同句配对和缺陷分桶，避免重训相同配方。
- R42 v1 的 M64 两组结果位于 r402-luna-v1/eval，旧队列交接未写 A02 PASS，v2 记录两项 REUSED。v2 9 项完成。Pilot 上 M64-Clip2 双向 chrF++ 为正，M96 缅译中 COMET 回落。50 条不足以定胜负。200 条 LR2 中译缅 chrF++ 约 −2.71，区间全负，暂降优先级。
- R43 在同一训练序列上验证裁剪、MLP Rank、方向损失权重。每步两个方向各 8 句，损失权重不等于采样比例。筛选集与 R42 Pilot、Screen 按记录 ID 分离，但属于此前使用过的手机 Dev，不作为独立测试。

## 来源与覆盖

| 阶段 | 原记录及本次补充 |
|---|---|
| 早期剪枝、Loop、R38 | 原仓库 [#1](https://github.com/kaicreator-mm/mt-pruning-platform/issues/1)、[#30](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30)、[#150](https://github.com/kaicreator-mm/mt-pruning-platform/issues/150)。仅索引，不推定每个实验均已归档。 |
| R39-R1、R39-R2 | [#152](https://github.com/kaicreator-mm/mt-pruning-platform/issues/152)、[#154](https://github.com/kaicreator-mm/mt-pruning-platform/issues/154)、[恢复脚本](https://github.com/kaicreator-mm/mt-pruning-platform/tree/78404f19d70c28620596b521f6d718e2c361de65/scripts/r39_r2_v25_recovery)、[A–G 路线](../../../docs/research/hy-mt3-1_8b-bilingual-specialization-roadmap.md)。本目录提取 25K 队列 A–G 和 H/I/J 回执。未完成的历史 smoke 计划缺同哈希训练器，未纳入已完成清单。 |
| R40、R40.2、7B | [PR #98 固定版本](https://github.com/kaicreator-mm/xModel-Ext/tree/636c8cc73b3aeca5685e664d56729c07ca3f6573/research/hy-mt3) 含历史分析和方案。补充实际运行快照与 7B Dev 汇总。Curve、LR2、J2 按物理目录归入 r402-luna-v1，不重复计数。 |
| R41 | [PR #104 固定计划](https://github.com/kaicreator-mm/xModel-Ext/tree/893e3f88085fa8cdd45cc47e070bcea706508cb7/research/hy-mt3/r41)。补入 C0、C25、smoke 和执行代码。计划的 C50 未见相应回执。 |
| R42–R43 | 补入新旧队列、配方、核心脚本、事件快照、已完成的训练及配对评测。 |

## 分析与复核

1. runs.csv 32 行包含短探测和冒烟，非 32 个正式模型。用 plan_sha256 连接 evidence 内原计划哈希，trainer_sha256 连接 sources.json。所有 32 行均有相匹配的计划与训练器。训练回执中的 COMPLETE_UNEVALUATED 仅代表训练阶段，评测另查。
2. metrics.csv 92 行按方向展开。先按来源面板、基线和样本量过滤，正数为候选减基线。A–G、H/I/J 使用历史基座，R40 部分对 F，后续主要对 J。未记录的字段留空。旧 Dev、手机 Dev、Pilot、Screen 不可混算，R42 和 R43 的 Screen 样本不同。历史统计量继承原报告。
3. evidence 中 131 条记录保留原文件 SHA-256 和筛选后的字段。哈希针对原件，不针对摘要。sources.json 按 SHA-256 索引 88 个来源路径的 62 份不同文本，重复内容只存一次。快照添加 .txt 后缀，仅供审阅；可用 sha256sum 验证。历史绝对路径、持续队列与阶段脚本均代表当时环境，不能直接运行。
4. 未归档原始训练/评测文本、逐句结果、模型、凭据、机器租约及完整部署依赖。这里只支持历史追溯和汇总复算，不承诺独立重训。Drive 的 MT-Pruning 目录保留原有数据资产；未从文件名认定其有完备实验备份。
