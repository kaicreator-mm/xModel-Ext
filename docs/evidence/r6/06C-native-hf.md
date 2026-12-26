# R6 06C · Native HF 与 J 热启动证据

## 实现

- `EffectiveConfig + StartRef → TrainReceipt + Adapter`，提供 `train_native_hf`、非抛出 worker、DAG handler 工厂与受控 `python -m xmodel_ext.workflow.hymt` 子进程入口。
- 七投影 LoRA、按句归一、方向加权、梯度裁剪、预热余弦、EOS 掩码和方向采样游标；1.8B FP16 与 7B NF4 profile 由 EffectiveConfig 显式投影。
- J 热启只继承模型/LoRA 权重并重置优化器、调度器、RNG 与采样游标；精确恢复保留全部状态到新 attempt。零更新对照不重写 seed=0。
- 错基座、跨项目、非有限 loss/梯度、字节或语义快照损坏 fail-closed；OOM 保留可加载检查点并回滚未提交步的采样/RNG 边界。
- CUDA 路径要求 typed FIT 准入、显式 GPU approve、只读外部队列空闲检查和 07B lease；CPU fixture 明确标记，不能冒充 FP16/NF4。

## 离线/CPU 验证

- `test_native_hf.py`：23/23 PASS，含真实 tiny Llama + BPE chat template + PEFT AdamW 实步、七投影、掩码、方向损失、J 热启、dropout=0.1 的暂停/精确恢复与连续 adapter digest 一致、零更新、错基座/非有限/快照/OOM、legacy 真实保存/重载、提交窗口和子进程。
- `test_hymt.py`：18 PASS + 1 SKIP；skip 是未配置历史 `XMODEL_EXT_HYMT_TOKENIZER` 真实 1.8B tokenizer 路径。
- EffectiveConfig：39/39 PASS；DF13/native/preflight：58/58；extension SDK/environments/studio：33/33；06A durable engine：14/14。
- 修复后合计 **185 PASS、1 SKIP、0 FAIL/ERROR**；协调者独立复跑核心三件套 81 项同为 PASS/SKIP。R6 文档检查 34 tasks/69 edges PASS。
- 测试证明 tiny CPU 工程语义，不是大模型质量或实机性能证据。

## 独立审查

首轮独立审查发现 **P0=0、P1=1、P2=3**：legacy #97 `fit_adapter` 漏保存产物、参数别名作用域过宽、优化器提交窗口及失败 terminal 元数据不足。已全部修复并增加真实 legacy 保存/重载、提交窗口 fail-closed 和失败证据回归；协调者复跑 native_hf + hymt + EffectiveConfig **81 项 PASS、1 SKIP**（46.005 秒）。待绑定提交 SHA 的最终独立复审。

## 集成边界与 NOT_RUN

06A 当前进程内执行器仍是 CPU 工程 handler；Native HF 提供独立 worker/07B GPU 路径，正式 service 派发须由集成者串行接入，不得把 GPU 训练塞入 CPU 租约循环。

V100 观测到其他 PID 占用约 14 GiB，未启动或修改任何队列。以下全部 **NOT_RUN**：1.8B FP16 实步、7B NF4 实步、token/峰值显存、真实模型重载、J@3200 四步热启与连续对照、浏览器真实训练启动。未访问 holdout/Test，未调用 MT-Pruning 外部研究脚本。
