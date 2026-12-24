# Hy-MT 中缅双向微调与实机验证

适用于 #88 的新增训练入口与 #92 的后续实验。独立的工作台卡片使用本机服务端配方。当前一次暴露一个计划，参数在本地 JSON 编辑。7B 是验证用扩展，产品范围和既有 T03A 策略保持不变。双语运行不结清六方向任务。

| profile | 底模和适配器 | 启动前空闲显存下限 |
| --- | --- | --- |
| 1.8b | FP16 底模、FP32 LoRA | 8 GiB |
| 7b | NF4 双重量化、FP16 计算、FP32 LoRA | 12 GiB |

显存下限是保守的准入条件，不能预测训练峰值。7B 的 M0 也采用 NF4，同计划测得的是相对量化底模的变化。不同精度或不同数据的分数不能直接用于宣称超过 7B。

## 两步实机验证

在版本固定的 Linux 原生环境中运行。使用项目支持的 Python 3.12 或 3.13 和 native 依赖，7B 加装 qlora 可选依赖。核对 CUDA、驱动及 PyTorch 实际支持 SM70，核对 bitsandbytes 可执行 NF4。优先复用已验证的离线环境，记录版本差异。仅加载本机普通文件组成的完整 safetensors 模型目录，需要 tokenizer.json、tokenizer_config.json、config.json 和有效聊天模板。避免 Hub 符号链接、远程代码、自动下载。请在仓库根目录设置 MODEL 为实际模型目录，OUT 为尚不存在的独立输出目录。分别指定 PROFILE=1.8b 和 PROFILE=7b，串行执行。

~~~bash
set -euo pipefail
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${MODEL:?}" "${OUT:?}" "${PROFILE:?}"
python3 scripts/hymt_smoke.py --model "$MODEL" --profile "$PROFILE" --out "$OUT"
args=(--state "$OUT/state" --approved-root "$MODEL" --approved-root "$OUT/pilot" --recipe "$OUT/recipe.json")
python3 -m xmodel_ext.workflow.hymt "${args[@]}" > "$OUT/plan.json"
PLAN=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["plan_id"])' "$OUT/plan.json")
cat "$OUT/plan.json"
~~~

以上只生成项目、样本和计划，无 CUDA 训练。样本为人工编写的工程输入，每方向 FIT 4 条、DEV_SELECTION 2 条、RETENTION 2 条，独立集文件为空标记。先确认模型、计划、GPU 队列与空闲显存，随后从下列两种启动方式中选择一种。

**命令行启动**

~~~bash
python3 -m xmodel_ext.workflow.hymt "${args[@]}" --approve-gpu "$PLAN"
~~~

**工作台启动**

~~~bash
export XMODEL_EXT_HYMT_RECIPE="$OUT/recipe.json"
python3 -m xmodel_ext.cli --state-root "$OUT/state" --approved-root "$MODEL" --approved-root "$OUT/pilot" serve
~~~

按项目现有方式启动 apps/web 并将 /api 代理到本机服务。选择新建的 Hy-MT smoke 项目，在运行页核对参数和数据条数，勾选单卡确认后启动。服务端仅允许已规划配方，浏览器只提交计划摘要及明确确认。检查重复提交、刷新后状态与终态。切换配方需重新规划并重启 API。工作台不承担 GPU 排队。外部作业存在、显存未知、CUDA 不可用时应保留失败记录，禁止抢占。

**两种路径都要执行磁盘复核**

~~~bash
python3 -m xmodel_ext.workflow.hymt "${args[@]}" --verify "$PLAN"
~~~

查看 OUT/state/hymt/项目ID/计划ID 下的 plan.json、environment.json、M0.json、training.json、adapter、ledger.json 和 status.json。Web 启动日志在该目录旁的 计划ID.log。核对两步、监督 token、有效可训练参数、梯度溢出重试、峰值显存、适配器摘要、同精度新底模重载和双向开发集与保留集结果。语料及句均 chrF++、空译与截断需分别报告。保留负值和零变化。运行中已逐张量核对导出和重载，verify 只复核落盘证据，不重新推理。对隔离副本改动适配器后 verify 必须失败。

失败或中断时保留目录，核对进程和 GPU 已退出。递增配方 attempt 后重新规划并从头重跑。当前独立 Hy-MT 入口无断点续训、取消按钮或自动调度。禁止将旧运行的状态改为完成。

## 正式数据路径

已有项目使用相同的 state 和项目 ID。服务环境从 XMODEL_EXT_TRAINING_ADMISSION_KEY_FILE 和 XMODEL_EXT_TRAINING_ADMISSION_AUTHORITIES 读取既有校验配置。使用既有 Registry 的 MT-Corpus 投影、授权凭据和对应映射，逐版本验证。不要自签凭据或重标独立评测集。以下 JSON 用于说明字段，空值须由服务端实际数据填充，保存在私有工作目录。

~~~json
{
  "project": "<project-id>",
  "model": "/absolute/path/to/model",
  "profile": "1.8b",
  "FIT": [
    {"vid":"<zh-my-version>", "credential":{}, "mapping":[]},
    {"vid":"<my-zh-version>", "credential":{}, "mapping":[]}
  ],
  "DEV_SELECTION": ["<dev-version>"],
  "RETENTION": ["<retention-version>"],
  "rank": 16, "alpha": 32, "targets": "attention", "lr": 0.00005,
  "steps": 2, "accumulation": 4, "seed": 42,
  "max_length": 512, "max_new_tokens": 256, "attempt": 1
}
~~~

用正式配置替换上述 args 中的工作区及配方，approved-root 指向本地模型目录。取消 pilot 字段。所有角色合并后必须各自覆盖两个方向，共用项目和命名空间。按样本 ID、场景组、祖先族和归一化文本检查跨集泄漏。重复方向源文需先在数据建设环节消歧。DEV_SELECTION 和 RETENTION 在读数据前校验清单角色。禁止提交凭据、数据正文、模型或本地日志到 GitHub。

训练采用模型聊天模板、译文及 EOS 监督、每微批 1 条、固定学习率 AdamW、梯度裁剪 1、双向均衡无放回洗牌循环。每方向展示次数为 steps × accumulation / 2，较小方向可能重复。超过长度会拒绝，禁止静默截断。正式训练应根据有效条数和 #92 的实验设计另行设定 steps。targets 接受 attention、mlp、all。以上默认参数只用于起步验证。保留样本曝光审计、领域和语义复核、多 seed 及冻结盲测的独立结论。

## 既有 DF13 回归

原生 supervisor 运行需单独验证。使用原有可信输入与批准流程，显式设置 max_new_tokens 为合适的值，例如 256。核对两个已提交训练阶段、M0、reference、teacher 各自两个评测角色和 ledger.json 的比较摘要。恢复时只复用经校验的阶段。旧路由的简化提示、数据贡献比较与新入口的原生模板底模比较分别报告。任何自动指标均不触发采纳。
