# V100 训练实践与可迁移经验

状态为 `HISTORICAL_EVIDENCE`。本页记录外部 MT-Pruning 与本项目 R4.4 的实际训练观察，并给出 xModel-Ext 的候选改进建议。外部环境和代码不构成本项目后端的支持证明。本页不授予训练、采纳或发布资格。

## 1. 真实训练证据

| 来源 | 观察 | 结论边界 |
|---|---|---|
| MT-Pruning R39-R1 P02 | V100 上 1.8B FP16 LoRA 和 7B NF4/FP16 计算 QLoRA 各执行 3 个优化器步；7B 峰值分配 10,499 MiB。检查梯度、冻结权重、适配器开关和重载一致性 | 只证明这组模型、环境与短路径可运行，不能推出任意 7B、任意序列长度均可运行 |
| R39-R1 F02 | 7B 的 173 步方案完成；dev192 句均 chrF++ 中译缅 +7.540、缅译中 +1.841，盲读正确条数分别 86→85、78→73 | 机械分数提升未通过语义门；盲读由读数代理完成，不能视为独立人工认证 |
| R39-R2 volume320 | M1/M2 均完成 320 步，监督 token 分别 563,727 / 563,806。M1 缅译中句均 −0.171、语料级 +0.149，M2 句均 +0.286、语料级 −2.025 | 两臂均未通过完整开发门，扩充池的收益未证实。样本组成和 token 数仍有差异 |
| R39-R2 方向与损失对照 | 句均、词元均值、方向权重、目标层及种子影响结果；句均损失 seed2 的缅译中句均 +0.157、语料级 −2.362，未过完整门 | 具体配置只作实验起点。部分位置和 rank 同时变化，不能单独归因 |
| R39-R2 开发集交叉检查 | 在 24 个同源合成场景族、双向各 96 行上，双向候选相对基座缅译中句均 +4.564、中译缅 −0.847 | 原历史开发集与新集读数不同。此集已用于开发选择，不能当独立测试或发布依据 |
| R39-R2 数据重叠审计 | 已审核 ACCEPT 的 1,151 行中，720 条源句、711 条双语对与已有训练池精确重合 | 审核接受不代表新增覆盖；近重复检测也不能排除全部语义重叠 |
| R39-R1 K02 | 共同原文上的参考译文、Gemini、7B 和 K128 等路线有各自的未通过结果；参考译文臂也出现语义回退 | 教师质量与学生训练增益是两个问题，不能依据教师身份直接采纳 |
| R38-R2 L01 | 110/110 更新有回执，Loop 部分方案训练交叉熵低于匹配平行对照；正式评价曾因资源拒绝而停在部分结果 | 训练损失和局部评价不能证明翻译质量。未完成的评价保持 HOLD |
| xModel-Ext R4.4 DF13 | Qwen3-1.7B 两臂各完成 60 步并通过重载；候选相对参照 DEV 缅译中 chrF++ −3.203939，RETENTION 两方向为正 | 实际训练和比较路径通过限定工程验证，整体质量改善与采纳均未确认 |

## 2. 迁移建议

| 优先级 | 实践 | xModel-Ext 接入位置和验证 |
|---|---|---|
| P0 | 真实短训练预检 | T02/T03 在明确支持的模型、精度和后端上执行有界真实更新，检查有限 loss/梯度、参数变化、冻结基座、保存重载。记录峰值显存和实测步时；预检与质量评价分开 |
| P0 | 数据准入与覆盖 | T04 沿用场景族、来源、许可和修订账本，分别统计原始、接受、隔离、精确/近重复及新增族。检查数字、单位、否定、增漏译和术语；保留待审状态 |
| P0 | 匹配对照 | T03/T04 固定基座、分词器、训练/评价版本、种子与解码协议，记录更新数、监督 token、抽样次数、唯一行和方向分布。预算不等时披露差异，限制因果解释 |
| P0 | 方向与语义评价 | T04 分方向展示句均和语料级指标、完成率、截断、严重错误及保持集；必要时做盲读和按场景族配对区间。记录训练完成、评价通过、采纳三种独立状态 |
| P0 | 运行与故障 | T03 使用现有本地工作流，记录真实退出、检查点及身份；资源占用时等待或保留计划，不抢占。恢复前核对模型、数据、代码、后端、优化器与随机状态；不支持恢复时明确提示 |
| P1 | 参数对照 | T06 在有证据时推荐 LoRA rank、目标模块、学习率和方向权重。词元均值与句均损失仅作为可选实验，记录种子、采样及实际预算；不将外部最佳值设为通用默认 |
| P1 | 经验反馈 | T04/T06 将 DEV 的聚合错误类别转为候选补数需求，保留负结果、来源与适用条件。独立评价正文不进入训练和反馈，语义盲读及教师自审的身份与局限须明示 |
| P2 | 蒸馏与研究扩展 | 教师先做同源质量核对，再比较学生训练和生成。Loop、Engram、剪枝和量化按真实需求单独验证；功能测试或较低训练损失不足以证明收益 |

## 3. 实施边界

复用已有 Recipe、工作流、数据工厂、评价和经验库。优先完成一条中缅双向训练路径，再按证据扩展六方向与第二目标语言。模板可编辑，实际支持取决于当前模型、后端和环境的证据。

V100 的 FP16、NF4、bitsandbytes 版本及显存需逐环境核验。短训练通过不代表长序列或完整训练通过。现有外部 QLoRA 成功记录不改变本项目 QLoRA 的支持状态。当前训练尝试与数据版本应保持不可变，失败和未执行项分别记录。

## 4. 固定来源

- [R39-R1 P02 实际冒烟回执](https://github.com/kaicreator-mm/mt-pruning-platform/blob/c72a0f1cb111abcdfc05caa9619ba0b9784405d1/docs/research/r39-specialization/results/P02/receipt.json)
- [R39-R1 F02 训练与语义结果](https://github.com/kaicreator-mm/mt-pruning-platform/blob/c72a0f1cb111abcdfc05caa9619ba0b9784405d1/docs/research/r39-specialization/results/F02/experience/r39-r1-f02-sft-20261220.yaml)
- [R39-R1 蒸馏对照记录](https://github.com/kaicreator-mm/mt-pruning-platform/issues/152#issuecomment-7907022631)
- [R39-R2 训练回执](https://github.com/kaicreator-mm/mt-pruning-platform/blob/748da1983fc263971b99d21037c8dbd643bd6049/docs/research/r39-r2-execution/results/T01/receipt-training.md)
- [R39-R2 位置与开发集审计](https://github.com/kaicreator-mm/mt-pruning-platform/blob/748da1983fc263971b99d21037c8dbd643bd6049/docs/research/r39-r2-execution/results/E01/placement-and-next-20261223.md)
- [R39-R2 句均损失与复现](https://github.com/kaicreator-mm/mt-pruning-platform/issues/154#issuecomment-7951501099)
- [R39-R2 开发集交叉检查](https://github.com/kaicreator-mm/mt-pruning-platform/blob/748da1983fc263971b99d21037c8dbd643bd6049/docs/research/r39-r2-execution/results/E01/bidir-shrink-20261223.md)
- [R39-R2 数据重叠审计](https://github.com/kaicreator-mm/mt-pruning-platform/blob/748da1983fc263971b99d21037c8dbd643bd6049/docs/research/r39-r2-execution/results/D02/v2-fit-overlap-20261223.json)
- [R38-R2 实际训练与评价边界](https://github.com/kaicreator-mm/mt-pruning-platform/blob/0e9db01b16e15104af9a04b49adba22945b09a9f/docs/research/r38-r2/l01/final-training/result.md)
- [本项目 R4.4 DF13 实测](../dataset-factory/R44_DF13_MATCHED_EVOLUTION.md)
- [R4.5 候选工作台设计](../../../architecture/0.1.0/R4_5_STUDIO_CLOSURE_PROPOSAL.md)
