# R6 06D · 偏好样本与 TRL 证据

> 本文件由 **Builder** 编写（非独立审查自签）。首轮意见（P1/P2）已逐项修改并补负例；独立复审随后绑定最终提交 `81de5cf5e16000009b842139072743b9f13944e8`，结论 **PASS，P0=0、P1=0**。真实大模型/GPU 范围仍为 NOT_RUN。

## 1. 冻结主体与精确身份

- 工位：共享工位 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`，分支 `task/i106-r6-local`。
- 当前集成 HEAD（复验回归、最终 27 项测试与证据采集所在 HEAD）：`ff43590cf50aeb6be975dad1907c25489a67396b`。
- 写集只有 **5 个新增文件**（全部 untracked，不修改已有 tracked 文件；06C 冻结文件与 `service/api/engine/state/UI/workflow/selection.py`/`__init__.py` 均未改）：
  - `src/xmodel_ext/data/processing/preference.py`（新增）
  - `src/xmodel_ext/adapters/training/preference_trl.py`（新增）
  - `tests/data/processing/test_r6_preference.py`（新增）
  - `tests/adapters/training/test_r6_preference_trl.py`（新增）
  - `docs/evidence/r6/06D-preference-trl.md`（本文件，新增）
- 最终 27 项测试跑完后复核：下列 4 个源码/测试文件的 **SHA-256 与测试时字节完全一致**（mtime 均早于最终测试日志完成时间），且 AST 解析、`.pyc` 编译（输出到临时目录）和全新解释器 import 均通过：

|文件|SHA-256|字节数|行数|
|---|---|---:|---:|
|`src/xmodel_ext/data/processing/preference.py`|`36e3ee45edd1f2758fc33322c3e120ebcabbd967cd7f8c817023fe2cfc470b3e`|78242|1497|
|`src/xmodel_ext/adapters/training/preference_trl.py`|`b545b4aa55fa8de20399736e62bb2881823f63e5a89bc85373f03dbe138bf8d3`|121407|2375|
|`tests/data/processing/test_r6_preference.py`|`0f6d619e22630da723882e6cbe414322a134014c3b215c58234a05af8aba3e29`|44359|819|
|`tests/adapters/training/test_r6_preference_trl.py`|`23d8ae72b06dee08482bf9b3b887b93b3d8236e88b7f2d7e171e1fee2d44dc1b`|46505|810|

- 临时产物与测试缓存只放在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06d-*`（测试临时目录 `06d-tmp`、HF/datasets 缓存 `06d-hf-cache` / `06d-datasets-cache`、pycache `06d-pycache`、证据临时模型目录运行后自动清理，单测内嵌临时模型目录用 `TemporaryDirectory` 自动回收）。证据采集脚本与原始脱敏 JSON 摘要位于临时目录 `06d-collect-evidence.py` 与 `06d-evidence-data.json`（不进入仓库文档树）。

## 2. 接口与落点

|合同 / 模板能力|入口与签名要点|输出与端口身份|
|---|---|---|
|D1 `data.mine_fit_errors`（输入 `fit` + `selection`）|`xmodel_ext.data.processing.preference.mine_fit_errors(*, project_id, reviewer, fit_credentials / view_ref / fit_rows / fit_asset, registry=None, student_model / student_generator / student_candidates, tokenizer=None, student_model_digest=None, start_adapter=None, start_ref=None, selection_decision=None, c_fit_exclusions=(), other_exclusions=(), extra_references=None, policy=BlindReviewPolicy(...), directions=("zh-my","my-zh"), max_fit_per_direction=1000, target_pairs_per_direction=256, allow_cpu_fixture=False, ...)`|`PreferenceMiningResult`；READY 时 `.view` 为 `PreferenceView`（`kind="PreferenceView"`、`port_type="PreferenceView"`、`role="FIT"`、`view="FIT_PREFERENCE"`），`to_capability_outputs(fit_port)` 返回 `{"fit": ..., "pairs": consumer_view}` 对齐 `template_graph.py` 的 `fit`/`pairs` 输出端口；`PreferenceView.to_text_asset()` 产出原生 `data.processing.TextAsset(kind="preference", role="FIT")`。非 READY 返回 `status="INSUFFICIENT_PAIRS"`、`view=None` 和逐方向 shortfall。|
|D2 `training.preference_pair`（输入 `PreferenceView` + student `ModelRef`）|`xmodel_ext.adapters.training.preference_trl.train_preference(view, spec, *, model_dir=None, base_model=None, base_loader=None, tokenizer=None, start_ref=None, start_adapter=None, adapter_dir=None, reference_model=None, output_dir, project_id=None, allow_cpu_fixture=False, approve_gpu=False, probe_pairs=None)`|返回 `PreferenceTrainResult(receipt: PreferenceTrainReceipt, adapter: native_hf.Adapter)`（可二元解包）。导出目录含 `adapter/adapter_model.safetensors`、`adapter_config.json`、06C 兼容 `adapter-binding.json`，以及 `preference-receipt.json`。|
|D2 成对对照（R41.1 D2）|`run_d2_comparison(view, *, output_root, params=None, sft_overrides=None, cpo_overrides=None, simpo_overrides=None, dpo_overrides=None, run_simpo=False, run_dpo=False, **train_kwargs)`|`PreferenceD2Report`（`report_type="ComparisonReport"`）：`arms` **只含** `chosen_only_sft` 与 `cpo` 两臂（含完整 receipt 与 06C `Adapter` dict）；`matched_controls` 固化顺序/预算/chosen token/起点一致性；`separate_method_status` **单列** `simpo`、`dpo`；`winner_model=None`、`adoption="NOT_DETERMINED"`（胜者留给 E1 独立 DEV 评价，不按训练 loss 晋级）。|
|序列蒸馏投影（R5.4 / L3 序列蒸馏投影）|`project_sequence_kd(view) -> SequenceKDProjection`；`train_sequence_kd_projection(projection, spec_chosen_only_sft, **kwargs)`|`SequenceKDProjection`（`method="sequence_kd"`、`granularity="sequence_hard_target"`，绑定 `preference_view_digest` 与 `sample_order_digest`，保留 `fit_row_id`/`direction`/`source`/`group` 来源链）；`supervision_rows()` 给 `{"id","group","role","direction","source","target"}` 六字段兼容 `SupervisionInput` 的行；`training_examples()` 给精确 `sample_order` 的 `prompt/completion/pair_id`。`chosen` 来自 FIT 参考时 `teacher_generated=False`（不冒充 teacher 生成 KD）。|
|方法状态 / 配置编译辅助|`preference_method_statuses()`、`compile_preference_spec(method, params)`、`PreferenceTrainSpec(...)`、`analyze_loss_direction(model, batch, spec, reference_model=None)`|运行时依赖探测（不下载、不加载 GPU），输出四方法 `implementation`、`gpu_status="NOT_RUN"`、TRL 顶层导出标志与参考策略要求；配置编译拒绝未知参数（`UNKNOWN_PARAMETER`）与未消费/不合法变体参数。|

与既有类型的关系：`PreferenceView` 复用 `contracts.digest` / `canonical`（不另造摘要算法）；`contracts/recipe.py` 已将 `"PreferenceView"` 列入 `_R6_EXTRA_PORT_TYPES`，`contracts/template_graph.py` 已声明 `data.mine_fit_errors` 与 `training.preference_pair` 能力端口。本任务未修改这些文件，也未修改 `contracts/studio.py` / `workflow/selection.py`。

## 3. 关键执行语义与不变量

### D1：独立 FIT 采错与盲审成对

1. **仅 FIT 且另行准入**：
   - 正式路径只通过平台既有启动绑定校验器走 `registry.load_multilingual_for_training(project_id, view_ref, credential=...)`（内部调用 `verify_multilingual_training_admission`：HMAC、固定 authority、ViewRef/Parquet 摘要、映射双射、角色分区账本、防自签、金额/时间/否定/借词质量）或 `registry.verify_training_admission(...)` + `registry.load_typed(...)`。每次返回的 admission receipt 都校验 `admitted=True`、`role=="FIT"`、`data_admission="ADMITTED"`，摘要写入 `fit_admission_digest`；`verified_admission=True` 时 `to_consumer_view()` 的 `data_admission` 才是 `"ADMITTED"`，但 `training_authorized` 恒为 `False`。
   - 未走注册表准入的内存行/asset 必须显式 `allow_cpu_fixture=True`（`admission_mode="CPU_FIXTURE_EXPLICIT"`、`verified_admission=False`、`to_consumer_view()["data_admission"]="UNKNOWN"`），且永远标注 fixture 来源，绝不冒充正式准入。
   - 任一输入行 `role != "FIT"`（含 `DEV_SELECTION`/`RETENTION`/`INDEPENDENT_EVAL`）或 `split` 非 `fit/train` 在生成或审核前整体 fail-closed（`FIT_ROLE_MISMATCH` / `FIT_SPLIT_MISMATCH`）。
2. **同源串集互斥**：
   - 对 `c_fit_exclusions`（C 训练池，含跨方向行）和 `other_exclusions` 建立行 ID、`group`、`ancestor_families`、源文 `text_commitment`、语义 ID 索引；C 池文本索引**同时收录源文和译文 commitment**，因此 D1 源文撞 C 池译文（反向平行泄漏）也会被拦截（`HOMOLOGOUS_TEXT_OVERLAP_C_FIT`）。同 `group` 或同 `ancestor_families` 跨方向重叠同样拦截（`HOMOLOGOUS_GROUP_OVERLAP_C_FIT`）。
   - 非 FIT 保护集（DEV/holdout/Test）**拒绝传入明文行体**（`PROTECTED_BODY_REFUSED`）；保护集只通过 `{"kind":"commitments", ...}` 哈希承诺传入（`PROTECTED_COMMITMENT_OVERLAP` 等）。`TextAsset` 保护池仅在内存中计算 commitment，不输出保护集正文。每行 `direction` 隔离抽样，单方向抽样硬上限 `max_fit_per_direction <= 1000`（R41 D1 上限）。
3. **冻结学生采错、一次贪心解码**：
   - `generation_controls` 强制 `do_sample=False`、每行 `passes_per_fit_item=1`。
   - 当传内存 `student_model` 时：先 `.eval()`、哈希全量 state_dict（连续 `uint8` 字节视图保真哈希，bfloat16 安全），`student_model` 生成路径在 `torch.inference_mode()` 下将 `input_ids` 与显式 `attention_mask` 移到模型参数所在设备，生成后重哈希比对；权重改变抛 `STUDENT_WEIGHTS_CHANGED`，仍处于 train 模式抛 `STUDENT_NOT_EVAL_MODE`；`generate` 设备/运行异常包装为 `PreferenceContractError(code="STUDENT_GENERATION_FAILED")`。
   - **来源诚实区分**（审查 P2 修复）：`candidate_weights_verified`（及同义键 `weights_verified_during_mining`）**仅在内部直接调用被哈希的 `student_model.generate` 时**为 `True`。外部 `student_generator` 回调只如实记 `model_weights_unchanged_verified`（前后哈希未变），候选来源权重验证为 `False`；纯调用方预给 `student_candidates` 记 `candidate_weights_verified=False` 并绑定 `candidate["model_digest"] == student_model_digest`（不符抛 `STUDENT_CANDIDATE_MODEL_MISMATCH`）。`student_candidates` 与 `student_model` 同时传入直接拒绝（`AMBIGUOUS_STUDENT_INPUT`），杜绝来源含糊。
   - 非 `COMPLETE` 或空文本生成按 `STUDENT_GENERATION_NOT_COMPLETE` 计入分母与排除清单，不静默丢弃；所有抽样行满足 `selected_fit_total == excluded_after_fit_draw + accepted + surplus_qualified_not_selected` 且跨集分母对账成立（不满足抛 `DENOMINATOR_RECONCILIATION_FAILED`）。
4. **盲审与来源隐藏**：
   - `BlindReviewPolicy.reviewer_source` 仅允许 `HUMAN_BLIND` 或 `READER_AGENT_BLIND`；`TEACHER_SELF_REVIEW` 抛 `SELF_REVIEW_NOT_BLIND`。
   - 盲包严格 7 个字段（`schema, packet_id, direction, source, option_a, option_b, packet_digest`），A/B 槽位由 `(seed, fit_row_id)` 哈希奇偶随机分配；盲包不含 `origin/chosen/rejected/target/group/model/model_digest` 等标签或模型信息。盲包构造后有显式 `if set(packet.keys()) != _PACKET_KEYS: _fail(...)`（不用 `assert`，`-O` 不剥离，AST 测试固定源码零 `Assert`）。传给 reviewer 的是深拷贝副本，reviewer 原地篡改自己的入参不影响内部配对（有专门测试）。
   - reviewer 返回值必须含精确 `packet_digest`（不等抛 `BLIND_REVIEW_DIGEST_MISMATCH`）、`verdict ∈ {A_BETTER, B_BETTER, EQUIVALENT, UNCLEAR, BOTH_WRONG}`、`reviewer_id`，可选 `error_types`（限固定机器码集合）/`note_digest`；额外字段、未知 verdict 拒绝。
   - **仅保留明确优劣对且方向统一**：只有盲审判定参考译文优于学生输出（`winner_role == "reference"`）且通过伪负预检时才成对：`chosen` 恒为优选参考译文、`rejected` 恒为学生错误译文，`chosen_kind="fit_reference"`、`rejected_kind="student_error"`，每对 `error_types` 非空（审核方 `error_types` 与数值/否定/漏译确定性信号并集，为空时记 `review_confirmed_semantic_error`）。
   - **审查真实性边界（明示）**：盲审是**同进程回调的接口级盲审**（字段隔离、A/B 随机、packet_digest 绑定），不是独立进程或已认证人工身份；`independent_human_certification=False`、`reviewer_authenticity="IN_PROCESS_CALLBACK_INTERFACE_BLIND_DECLARED_NOT_AUTHENTICATED"`，`limitation` 沿用 `evaluation.directional` 的未认证/非人工认证限制码。
5. **伪负例与等价译文防线（双门）**：
   - 确定性预检：规范化文本相同（`PSEUDO_NEGATIVE_NORMALIZED_IDENTICAL`）、命中该行额外合法参考译文 `extra_references`（`PSEUDO_NEGATIVE_VALID_ALT_REFERENCE`）、在数值与否定极性均一致的前提下 chrF（`sacrebleu.CHRF(word_order=2)`）达到阈值（`PSEUDO_NEGATIVE_HIGH_SIMILARITY`）。数值或否定不同的近相似文本不会被 chrF 预检误杀（有专门测试验证带数字变化的高相似样本确实进入盲审）。预检排除项不消耗盲审调用。
   - 盲审语义门：盲审 `EQUIVALENT` / `UNCLEAR` / `BOTH_WRONG` 分别记 `BLIND_EQUIVALENT` / `BLIND_UNCLEAR` / `BLIND_BOTH_WRONG` 排除。
6. **优劣反转处理**：
   - 当盲审偏好学生输出而非参考译文（`winner_role == "student"`，`优劣反转`）时，记 `BLIND_REFERENCE_WORSE_THAN_STUDENT` 排除并计入 `reversal_count`：**既不保留 `(chosen=reference, rejected=student)`，也不自动翻转成 `(chosen=student, rejected=reference)`**（因为此处任务是采学生真实错误，学生被更优说明它不是错误样本，而参考译文更差也不能当 chosen）。
7. **不足补数，禁复制凑数**：
   - 默认目标为每向 `target_pairs_per_direction`（R41 默认 256）、方向 `("zh-my","my-zh")`。任一必需方向不足时返回 `status="INSUFFICIENT_PAIRS"`、`view=None`、`training_ready=False`、精确 `shortfall_by_direction` 与 `next_action="ADMIT_MORE_INDEPENDENT_FIT_AND_BLIND_REVIEW_NO_COPY_PADDING"`，`copied_or_padded_rows=0`（绝不重复样本、放宽等价/反转门槛凑数）。
   - `PreferenceView` 构造期即强制：`chosen` 与 `rejected` 规范化后不同；`pair_id` 与 `fit_row_id` 各自唯一（同一 FIT 源项一轮最多一对）；内容三元组与 `(source, rejected)` 不重复；`sample_order` 必须是 `pair_id` 全集的**排列**（顺序列表本身也不能重复 ID 凑数）。
   - 顺序确定性：输入 FIT 行列表乱序后（相同内容与 seed/参数）得到的 `PreferenceView.digest` 与 `sample_order` 完全一致（测试验证）。`sample_order` 按 `zh-my`/`my-zh` 轮询交错生成，保持方向覆盖（相邻样本方向交替）。

### D2：统一 chosen 顺序与预算、掩码、损失方向、重载、参数消费

1. **预算与起点绑定（建目录前 fail-closed）**：
   - 默认 `PreferenceTrainSpec` 对齐 R41 D2：`max_steps=64`、`effective_batch_size=8`、`learning_rate=5e-6`、`warmup_steps=4`、`seed=0`（`seed=0` 完整保留），`per_device_train_batch_size` 与 `gradient_accumulation_steps` 的乘积必须严格等于 `effective_batch_size`（不整除即拒绝），`0 <= warmup_steps < max_steps`。
   - 默认 `allow_sample_repeat=False`：要求 `len(unique pairs) >= effective_batch_size`（即使显式允许跨 epoch 重复，也不允许单个有效批量内凑副本）且 `max_steps * effective_batch_size <= unique pairs`。不满足抛 `INSUFFICIENT_PAIRS_NO_PADDING` 且 `output_dir` 不创建（测试确认目录不存在）。显式 `allow_sample_repeat=True` 时按完整 `SequentialSampler` 周期顺序抽取，回执如实给 `unique_pairs_drawn`、`repeated_draws`、`zero_sample_repeat=False`。
   - `train_preference` 要求传入与 `PreferenceView` 起点绑定一致的权重：D1 若从某 `start_adapter`（06C J / C-select 入选 Adapter）采错，`view.start_mode="adapter_warm_start"`、`view.start_weights_digest=dir_digest`；D2 必须传同一 `start_adapter/adapter_dir`（经 06C `inspect_start_adapter` 与 `Adapter.verify()` 校验），不一致或缺失抛 `START_WEIGHTS_MISMATCH` / `START_MODE_MISMATCH`；`start_ref` 摘要也需匹配。基座通过 `student_ref(model_dir).content_digest`（与 06C 相同的文件清单摘要）及 `nh._verify_adapter_base_for_warm`、`nh.verify_start_ref_pins` 只读校验，错基座/错基座摘要拒绝。策略 LoRA 的 `r/lora_alpha/target_modules` 必须与起点 Adapter 完全一致（`ADAPTER_CONFIG_MISMATCH`）。
   - 热启只加载 LoRA 权重（`PeftModel.from_pretrained(..., is_trainable=True)`）并新建优化器/调度器（`optimizer_reset=True`、`state.global_step==0` 起步，`parent_step` 与 `local_step`/`global_step` 分开记录），初始策略 LoRA 张量与起点文件逐字节比对（`pre_update_adapter_matches_start=True`）。caller 传入的 `base_model` / `tokenizer` 先深拷贝，不在调用方对象上训练；非 LoRA 参数 `requires_grad` 全 False，训前/训后非 LoRA 参数哈希不变（`base_unchanged=True`），`model_dir` 文件清单摘要不变，训练后 LoRA 确实移动（`adapter_moved=True`）。
   - `output_dir` 必须不存在且不与 `model_dir`/`start_adapter` 重叠；训练前合同/预算/掩码/参数消费检查失败会清理本次刚创建的空壳目录，不留下冒充 attempt 的目录。
2. **统一 chosen 顺序与跨臂精确匹配**：
   - 覆盖 `_get_train_sampler` 为 `SequentialSampler`（CPOConfig 无 `shuffle_dataset` 字段，默认 HF sampler 会打乱，必须显式固定），并在 `SFTConfig` 中设 `shuffle_dataset=False`；`remove_unused_columns=False` 且自定义 `Collator` 保留字符串 `pair_id` 到 `compute_loss` 前再剥离。
   - 每次训练微批次在 `compute_loss` 内核对 `pair_ids` 恰等于 `view.sample_order` 的期望顺序窗口（或显式重复模式的模循环窗口），不符抛 `SAMPLE_ORDER_DRIFT` 在优化器更新前中止。
   - `run_d2_comparison` 要求两臂 `max_steps/effective_batch_size/per_device/warmup/seed/lr/LoRA/max_length` 全同（否则 `MATCHED_BUDGET_MISMATCH`），训后核验 `consumed_pair_ids` 相等且等于 `view.sample_order` 预算前缀，`chosen_token_ids_digest`（按消费顺序拼接的每对监督 token ID 序列列表的 `digest`）相等、`chosen_tokens` 相等。SFT 的 `actual_tokens` 与 CPO 的 `chosen_tokens` 采用同一度量 `CHOSEN_SUPERVISED_NEXT_TOKEN_POSITIONS`（`(labels[:,1:] != -100).sum()`，首标签位恒在 prompt `-100` 内所以等于全部非掩码监督 token 数）。
3. **掩码与反静默截断**：
   - 预编码检查 `tok(prompt, add_special_tokens=False)` 是 `tok(prompt+completion+eos)` 的精确前缀（`PROMPT_PREFIX_MISMATCH`），目标非空（至少 1 个非 EOS 目标 token + EOS）、末 token 为 EOS、内部无提前 EOS、无嵌入 EOS（`EMBEDDED_EOS`），且未截断总长 `<= max_length`（`SEQUENCE_EXCEEDS_MAX_LENGTH`）。
   - Trainer 构建后先核对 `trainer.train_dataset` 行数未因 filter 减少、行序未打乱、`pair_id` 列保留，并逐行核对 `-100` 只在 prompt 前缀且非掩码标签精确等于期望监督 token（`MASK_MISMATCH` / `MASK_EOS_MISMATCH`）。
   - 每个训练/验证微批次在 forward 前按 `attention_mask` 切出非 pad 段（段外 label 必须全 `-100`，区分右侧 padding `-100` 与 prompt `-100`），核对 chosen 与 rejected 的 prompt 掩码、监督 token、末位 EOS；DPO 核对 TRL 1.18 的 `input_ids`/`completion_mask` 连续监督块、与 `attention_mask` 对齐且 chosen/rejected 的 prompt token 前缀完全一致（`PROMPT_PAIR_CONTEXT_MISMATCH`）。
4. **训练损失为原生 TRL + 损失方向验证**：
   - 训练完全调用上游 `SFTTrainer` / `CPOTrainer` / `DPOTrainer` 的 `super().compute_loss(...)`（含原生 `num_items_in_batch` 梯度累积归一），**不替换损失函数**。子类只负责剥离 `pair_id` 前做掩码/顺序/微批大小验证，返回后核对 loss 有限；`on_backward_end` 核对所有非空梯度有限（非有限抛 `NONFINITE_LOSS` / `NONFINITE_GRADIENT`）。`config_digest` 为无条件 `digest`（不短路 `seed=0`），只覆盖方法、spec 摘要与稳定 `native_config` 读回值，剔除 `output_dir` 等易变路径（不同 `output_dir` 下两次运行的 `config_digest` 相同且为 64 位 hex，回执 `__post_init__` 强制校验）。
   - 训练前在固定 batch 上同时计算**文档公式手算 loss** 与**原生 `trainer.compute_loss` loss**，差值必须小于容差（SFT/CPO/SimPO `2e-4`，DPO `5e-3`）否则抛 `LOSS_FORMULA_MISMATCH`；实际最大差在证据数值表中给出。
   - `analyze_loss_direction` 在真实模型计算图上用 `torch.autograd.grad` 对每对 `logp_chosen`/`logp_rejected` 求偏导：偏好/蒸馏目标方向必须满足 `dL/d(logp_chosen) < 0` 且（成对目标）`dL/d(logp_rejected) > 0`，保证梯度下降方向提升优选序列概率；同时验证逻辑函数交换对称项代数恒等 `L_pref(r,c) - L_pref(c,r) ≈ β*(score_c - score_r)`（实测 `swap_identity_max_abs_err = 0.0`）。训练前后在固定 probe 上再测 `chosen_nll` 与 `score_margin` 变化（有实证下降/上升对照测试，非只看公式）。
5. **参数消费核对（04B 语义，不改 `config.py`）**：
   - `PreferenceTrainSpec` 按方法解析并校验参数：`chosen_only_sft` 禁止携带 `beta/cpo_alpha/simpo_gamma` 和非零 `label_smoothing`；`cpo` 钉 `loss_type="sigmoid"`、`label_smoothing=0`（`UNSUPPORTED_LOSS_VARIANT` 拒绝非零平滑变体，避免平滑翻转方向）、`simpo_gamma=None`；`simpo` 钉 `loss_type="simpo"`、`cpo_alpha=0.0`（纯 SimPO 无 NLL 项，`SIMPO_NLL_WEIGHT_NONZERO` 拒绝非零 `cpo_alpha`）与 `label_smoothing=0`；`dpo` 钉 `loss_type=["sigmoid"]`、`label_smoothing=0`（TRL 1.18 sigmoid 分支不消费该参数）、`cpo_alpha=simpo_gamma=None`。`compile_preference_spec` 对未知参数抛 `UNKNOWN_PARAMETER`。
   - 训练前对真实 `SFTConfig/CPOConfig/DPOConfig` 读回和 `LoraConfig` 读回（r/lora_alpha/lora_dropout/target_modules）做类型严格比对（bool 不当 int、seed=0 保留、dtype/scheduler/optim/shuffle/remove_unused_columns/packing/completion_only_loss 全核对），不符抛 `PREFERENCE_CONSUMPTION_MISMATCH`，通过后 `consumption_verified=True`。`device != "cpu"` 在 Spec 层拒绝（`CUDA_NOT_ADMITTED`），`approve_gpu=True` 在 CPU 路由抛 `GPU_APPROVAL_ON_CPU_ROUTE_REFUSED`（不静默接受 GPU 批准标志）。
6. **重载与 06C Adapter 互通**：
   - `policy.save_pretrained(export)` 后写入 06C schema 的 `adapter-binding.json`（`nh._make_binding_payload`），构建 06C `nh.Adapter` 实例并调用其 `.verify()`（逐文件哈希、`binding` 摘要、safetensors 有限性）。
   - 独立 fresh base 实例 + `PeftModel.from_pretrained(..., local_files_only=True)` 重载：磁盘 safetensors 张量、内存训练张量、重载张量三方 `torch.equal`，重载 logits 与训练模型 probe logits 的最大绝对误差 `<= 1e-5`（实测 `0.0`）。
   - 06C 互通实测：D2 从真实 06C `train_native_hf` 产出的 J Adapter 热启训练通过；本适配器导出的 CPO Adapter 又能被 06C `inspect_start_adapter` 与 06C `train_native_hf`（`adapter_dir=我们的 CPO 导出`、`StartRef` 绑定）用作热启起点继续 SFT 并通过 `Adapter.verify()`（双向真实互操作，非 mock）。
7. **序列蒸馏投影**：
   - 将 `view` 中每对经盲审确认的 `chosen` 映射为序列级硬监督目标（`prompt` 不变、`target = chosen`、`rejected` 永不进入目标），`sample_order` 与源 `view` 完全一致，`preference_view_digest` 绑定源视图。
   - `train_sequence_kd_projection` 复用与 `chosen_only_sft` 完全相同的 SFT 实现与掩码路径（要求 `spec.method="chosen_only_sft"`）。在相同起点/顺序/预算下实测与 `train_preference(view, chosen_sft_spec)` 的 `consumed_pair_ids`、监督 token ID 摘要、chosen token 数完全相等，逐步 `loss_history` 最大差 `0.0`。
   - 序列硬目标为文本序列，不依赖 logits/token 对齐：另用不同词表大小的第二个 BPE tokenizer 编码投影文本验证 prompt 掩码前缀与目标+EOS 监督合法。来源标注如实：`chosen_kind="fit_reference"` 时 `teacher_generated=False`（这是优选序列监督投影，不谎称教师生成蒸馏或 token/logits KD）。

### SimPO / DPO 单列状态

- `PreferenceTrainSpec` 与 `preference_method_statuses()` 给四方法各自独立条目；`simpo` 和 `dpo` 的 `listed_separately=True`、`in_primary_d2_pair=False`、`gpu_status="NOT_RUN"`、`training_authorized=False`。
- `run_d2_comparison` 默认只运行 `chosen_only_sft` 与 `cpo`，此时 `separate_method_status["simpo"]["run_status"] == "NOT_RUN"`（理由：R41.1 SimPO 为条件臂，“若 CPO 有收益或暴露长度偏差，再做同数据 SimPO”；`r41_trigger_condition="CPO_GAIN_OR_LENGTH_BIAS_ON_DEV_E1"`，`r41_trigger_met=False`），`dpo` 默认 `run_status="NOT_RUN"`（独立对照，不进主 SFT/CPO 两臂）。
- 显式 `run_simpo=True` / `run_dpo=True` 或单独 `train_preference` 可在本地 tiny CPU 执行工程探针：成功时各条 `run_status="CPU_FIXTURE_VERIFIED"`、`engineering_probe_only=True`，SimPO 的 `r41_trigger_met` 仍为 `False`（工程探针绝不冒充质量触发条件达成）；探针自身合同失败时记录 `run_status="BLOCKED"` 与 `error_code`，不拖垮主对照也不伪造通过。
- SimPO 用 `trl.experimental.cpo.CPOTrainer(loss_type="simpo", cpo_alpha=0, label_smoothing=0)`（无参考模型，`reference_policy="NONE_REFERENCE_FREE"`，平均 token log prob）。DPO 用 `trl.DPOTrainer(loss_type=["sigmoid"])`，显式传普通（非 PeftModel）冻结参考模型（`reference_policy="FROZEN_EXTERNAL_MODEL"`、`reference_policy_frozen=True`）；热启 Adapter 的 DPO 若未显式提供普通 `reference_model` 直接拒绝 `DPO_REFERENCE_POLICY_REQUIRED`（防止 adapter-disable 把 J 权重从参考策略中抹掉）。

## 4. 锁定运行时版本与实测发现的 TRL 1.18.0 事实

运行环境（本地 `.venv`，Windows `win32`）：Python `3.13.12`、`torch 2.10.0+cpu`（`torch.cuda.is_available()=False`、`device_count=0`）、`transformers 5.24.1`、`trl 1.18.0`、`peft 0.21.2`、`accelerate 1.13.0`、`datasets 5.2.0`、`sacrebleu 2.6.0`。全程离线（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`），无网络下载。

实测核查出的 TRL 1.18.0 行为（与锁定版本绑定，版本升级须重验）：

1. **顶层无 CPO**：`from trl import CPOConfig` 抛 `ImportError`；CPO 在 `trl.experimental.cpo`（导入触发 `TRLExperimentalWarning`，上游明示 API 不稳定）。`trl` 顶层导出 `DPOConfig/DPOTrainer`、`SFTConfig/SFTTrainer` 等。
2. **CPO 是参考自由（reference-free）损失**：`CPOTrainer.cpo_loss` 不使用参考模型（注释“ignore the reference model as beta -> 0”）。`loss_type="sigmoid"` 且 `label_smoothing=0` 时：
   `L = mean_i(-log sigmoid(beta*(sum_logp_c_i - sum_logp_r_i))) + cpo_alpha * NLL_token_mean(chosen)`，其中 `NLL_token_mean` 为本批所有非 `-100` chosen token 的平均交叉熵（实测手算与原生 `compute_loss` 差 `0.0`）。
3. **SimPO 在 CPOTrainer 内的精确参数关系（重要）**：
   `CPOTrainer` 源码先算 `gamma_logratios = simpo_gamma / beta`、`logits = (avg_c - avg_r) - gamma_logratios`，再算 `beta * logits`，即实际指数项是 **`beta*(avg_c - avg_r) - simpo_gamma`（γ 本身不再乘 β）**，且 `average_log_prob=True`。`CPOConfig` 默认 `cpo_alpha=1.0`：若不显式钉 `cpo_alpha=0`，会额外加 `policy_nll_loss`，那就不是纯 SimPO。
   - 开发中我们的“手算公式 vs 原生 compute_loss”门禁真实抓到过自己初稿手算把 γ 放进 `beta*(...)` 内造成的 `0.32668` 偏差，已按上游源码精确式改正并加测试固定（现在 SimPO 手算与原生差 `0.0`）。
4. **CPOTrainer 静默截断可切掉 rejected EOS（实测复现）**：实测 prompt 121 token、rejected 使总长超过 `max_length=128` 时，TRL 截断后直接切尾，`rejected_labels` 最后一个元素变成 `41` 而非 `eos_token_id=2`（仍被当作监督目标训练！）。本适配器在 `train_preference` 建目录前对每对未截断总长做硬上限拒绝（`SEQUENCE_EXCEEDS_MAX_LENGTH`），并在 dataset 与每个微批次验证最后一个监督 token 是 EOS。测试构造了 chosen 能放下而 rejected 超长的不对称样本验证 fail-closed。
5. **BOS / 边界与采样器**：`CPOTrainer` 默认 `Trainer` 随机采样且 `CPOConfig` 无 `shuffle_dataset` 字段（须覆盖 `_get_train_sampler`）；`add_bos_token_if_needed` 会把 BOS 加在 prompt 段内，本适配器按实际 `-100` 前缀切分后比对非掩码监督 token 序列，保证 SFT 与 CPO 的监督 token 序列一致。
6. **DPOTrainer（TRL 1.18）**：
   - `loss_type` 为列表（默认 `["sigmoid"]`）；`loss_type == "sigmoid"` 分支不消费 `label_smoothing`（本适配器钉 0 并拒绝非零）；数据集行存 `prompt_ids/chosen_ids/rejected_ids`，collator 输出 `input_ids`、`attention_mask`、`completion_mask`（`[chosen | rejected]` 拼接，非旧版 `-100` label 结构）。
   - `ref_model` 不能是 `PeftModel`（抛 `ValueError: ref_model cannot be a PeftModel`）；若 `model` 是普通新模型且 `ref_model=None`，TRL 会尝试按空 `_name_or_path` 走 `AutoConfig.from_pretrained`（离线环境触发仓库名 `""` 错误）。因此本适配器**总是显式传入普通冻结 `ref_model`**，不触发任何 Hub 查找；初始 LoRA `lora_B=0` 时策略等于基座参考，实测初始 DPO loss 精确等于 `ln 2`。

## 5. 负例与先测覆盖清单

实现前先写测试并确认 RED：首轮运行报 `ModuleNotFoundError: No module named 'xmodel_ext.data.processing.preference'`（测试先于实现编写、先失败）。最终两套件共 **27 个测试方法**（数据 13 + TRL 14），覆盖：

|要求 / 风险|覆盖测试与断言要点|
|---|---|
|伪负例 / 等价译文|`test_pseudo_negative_equivalent_tie_and_near_similar_number`：规范化重复、额外合法参考译文命中不进入盲审（验证 reviewer 未见这些 source）；盲审 `EQUIVALENT` / `UNCLEAR` 排除；数字变化的高相似文本不被 chrF 误杀且进入盲审。`test_high_chrf_equivalence_prefilter_with_matching_constraints`：同数字同否定近重复被预检拦截。`PreferenceView` 构造拒绝规范化后 `chosen==rejected`。|
|同源串集|`test_homologous_cross_set_and_non_fit_refusal`：同组 C FIT、跨方向同组 C FIT（`my-zh` C 行组撞上 `zh-my` D1 组）、C 池译文等于 D1 源文的反向文本泄漏全部被排除且**不传给 `student_generator`**；保护集 `text_commitments` 承诺重叠排除；泄漏前后分母对账相等；`DEV_SELECTION`/`INDEPENDENT_EVAL`/`split="test"` 输入拒绝；保护集明文 body 拒绝（要求 commitment）；承诺池可无原文工作。|
|优劣反转|`test_preference_reversal_and_verdict_tamper`：全反转批次 `reversal_count=16`（脚本证据）/`view=None`/`INSUFFICIENT_PAIRS`，部分反转批次不混入结果，绝不自动翻转；`packet_digest` 不符、`MAYBE` 非法 verdict、缺 `reviewer_id` 拒绝；`TEACHER_SELF_REVIEW` 拒绝。|
|不足禁复制凑数|`test_insufficient_pairs_never_padded_and_budget_bounds`：盲审等价导致目标每向 3 只够 1 时 `view=None`、`shortfall={"zh-my":2,"my-zh":2}`（脚本证据为每向 shortfall 4、`BLIND_EQUIVALENT=12`）、`copied_or_padded_rows=0`、`fit_drawn` 不超实际 FIT；`max_fit_per_direction=1001` 拒绝；未显式 fixture 标志的内存 FIT 抛 `FIT_ADMISSION_REQUIRED`。`test_budget_no_padding_and_repeat_accounting`：训练预算超 unique 抛 `INSUFFICIENT_PAIRS_NO_PADDING` 且目录未建；`eff_batch > unique` 即使允许重复也拒绝；允许重复时顺序与 `unique_pairs_drawn/repeated_draws` 如实记录。`PreferenceView` 顺序非排列拒绝。|
|真实 FIT 准入与绑定|`test_registry_multilingual_fit_admission_gate`：真实 `DatasetImportRegistry` + 启动绑定 HMAC `TrainingAdmissionVerifier` + `project_multilingual_view` 双向 FIT ViewRef 准入后采错，`verified_admission=True`、`MULTILINGUAL_VIEW_REGISTRY`、`data_admission="ADMITTED"`；缺/坏凭证拒绝（即使同时传 `allow_cpu_fixture=True` 也不绕过显式注册表失败）；非 FIT ViewRef 拒绝。`test_typed_vid_non_corpus_unverified_fails_closed`：普通 `IMPORT` 非 `mt_corpus_v1_projection` provenance 的 typed 版本走 `verify_training_admission` 拒绝为 `FIT_ADMISSION_REFUSED`。|
|选择绑定与跨项目|`test_ready_provenance...`：带 `"type":"SelectionDecision"` 标签的 decision 绑定摘要；`test_reviewer_packet_mutation_isolated_and_cross_project_refused`：reviewer 原地篡改入参副本不影响结果，跨项目 selection 拒绝，无标签 dict 抛 `SELECTION_DECISION_UNTYPED`；`test_selection_receipt_typed_binding_and_candidate_origin_honesty`：真实 `SelectionReceipt` 经 `record_identity` 类型化绑定、namespace 不符拒绝、`student_candidates + student_model` 混合拒绝为 `AMBIGUOUS_STUDENT_INPUT`、预给候选 `candidate_weights_verified=False`、View 往返摘要不变。|
|冻结学生与设备/精度|`test_student_candidate_identity_and_incomplete_denominator`：候选 model_digest 不符抛 `STUDENT_CANDIDATE_MODEL_MISMATCH`、非 COMPLETE 计入分母排除。`test_in_memory_frozen_student_greedy_generation_and_06c_prompt_parity`：内存模型真实贪心生成、权重未变、`prompt` 与 06C `nh.encode_translation` prompt token 完全一致；`student_generator` 内改模型权重被 `STUDENT_WEIGHTS_CHANGED` 拦截。`test_bfloat16_state_digest_device_inputs_and_generate_error_wrap`：bfloat16 buffer/非标量/非连续切片 state 哈希不抛 TypeError 且值变化摘要变、恢复后摘要复原；`mock` 包装真实 `generate` 核验 `input_ids`/`attention_mask` 均在模型参数设备上且 `attention_mask` 传入；`generate` 抛 RuntimeError 被包装为 `STUDENT_GENERATION_FAILED` 合同错误。|
|统一 chosen 顺序与预算|`test_d2_matched_chosen_sft_vs_cpo_order_budget_reload_and_interop`、`test_r41_default_64_steps_eff_batch_8_512_pairs_zero_repeat`：真实 `consumed_pair_ids` 等于 `view.sample_order` 预算前缀、两臂完全一致、`chosen_token_ids_digest` 相等、`chosen_tokens` 相等；`test_sequence_kd_projection...` 含 `seed=0` 下跨不同 `output_dir` 的 `config_digest` 为 64 hex 且相同。|
|掩码与反截断|`test_masks_and_silent_truncation_and_eos_guards`：rejected 超长而 chosen 可放下时抛 `SEQUENCE_EXCEEDS_MAX_LENGTH` 且目录未建；内嵌 EOS 抛 `EMBEDDED_EOS`；正常 SFT 全量行与批次掩码/EOS/不截断核验通过。Chat template prompt 也实测跑 CPO（`test_chat_template_prompt_view...`）。|
|损失方向|`test_loss_direction_autograd_and_manual_cpo_formula`：手算 CPO loss 与原生 `compute_loss` 差 `<1e-5`；`dL/d(logp_c)<0`、`dL/d(logp_r)>0` 全部成立；交换恒等误差 `<1e-5`；SimPO `cpo_alpha=0` 且方向同向；`test_spec_guards...` 验证 `cpo` 非零 `label_smoothing` 拒绝；`test_d2...` 与 J 热启对照实测 SFT `chosen_nll` 下降、CPO `score_margin` 上升。|
|重载与互通|`test_d2_matched...` 与 `test_j_warm_start_pins_and_06c_verification`：全部导出 `Adapter.verify()` 通过、fresh base 重载张量相等且 logits 最大差 `<=1e-5`（实测 0.0）、非 LoRA 基座不变；本适配器 CPO 导出回喂 06C `train_native_hf` 热启 1 步成功。|
|SimPO/DPO 单列状态|`test_r41_defaults_and_method_statuses_separate`、`test_simpo_dpo_real_cpu_routes_and_separate_statuses`：主 `arms` 键集合恒为 `{chosen_only_sft, cpo}`，`simpo`/`dpo` 单独出现在 `separate_method_status`；opt-in 探针 `CPU_FIXTURE_VERIFIED` 但 `r41_trigger_met=False`；纯 SimPO 非零 `cpo_alpha`、DPO `label_smoothing`、SFT `beta` 未消费参数拒绝；warm DPO 无普通 ref 拒绝 `DPO_REFERENCE_POLICY_REQUIRED`；DPO 初始 loss = `ln 2`、参考冻结。|
|序列蒸馏投影|`test_sequence_kd_projection_and_cross_tokenizer_text_targets`、`test_sequence_kd_projection_training_matches_chosen_sft_masks_and_losses`、`test_chat_template_prompt_view...`：投影 1:1、`target==chosen` 且不含 rejected、`sample_order` 相同、`supervision_rows()` 六字段、`teacher_generated=False`、跨不同词表 tokenizer 文本编码合法、SFT 实步掩码/token 序列/loss 曲线与 chosen-only SFT 完全一致。|
|非有限/参数/旗标守卫|`test_nonfinite_weights_existing_output_and_cuda_refusal`：已存在目录拒绝、NaN 基座权重在目录创建前拒绝且目录未建、`device="cuda"` 拒绝、`approve_gpu=True` 抛 `GPU_APPROVAL_ON_CPU_ROUTE_REFUSED` 且目录未建；`test_module_import_does_not_load_torch_and_no_assert_statements`：数据模块 import 不加载 `torch` 且两源码模块 AST 无 `Assert` 节点。|

## 6. 首轮独立审查问题与修复闭环（代码+负例，非只改文档）

首轮 Builder 25/25 PASS 与协调者 25/25 复跑通过后，独立审查提出代码 P1 与多项 P2（协调者转述）。所有问题均在源码修复并补测试，最终 27 项测试全绿。**以下为 Builder 修复记录，复审状态以独立审查方最新回执为准：**

|审查意见|源码修改（不含只改文档）|新增/强化测试|
|---|---|---|
|P1：`preference.py` 状态哈希对 bfloat16 调 `.numpy()` 触发 TypeError|`preference.py` 新增 `_tensor_bytes(t)`：`detach().cpu().contiguous().reshape(-1).view(torch.uint8)` 保真字节视图并单独哈希原始 shape/dtype（支持 0 维 bf16、非连续 bf16）；`preference_trl.py` 非 LoRA 参数哈希同步改为 `uint8` 视图。|`test_bfloat16_state_digest_device_inputs_and_generate_error_wrap` 实测 bf16 buffer/非连续切片/0 维标量哈希与改动/复原摘要。|
|P1：学生 `generate` 输入未移到 `model.device`|内部生成循环确定唯一参数 `model_device`（无参数/多设备报合同错误），`input_ids` 与显式 `attention_mask` 均 `.to(model_device, torch.long)` 并验证 `device` 相等后传给 `generate`，输出移回 CPU 解码；`.generate` 与 `student_generator` 调用异常包装为 `PreferenceContractError("STUDENT_GENERATION_FAILED")`（保留原始异常链）；`provenance` 记录 `student_model_device`。同上测试用 `patch.object(model, "generate", side_effect=spy)` 逐次核验输入与 attention_mask 设备、以及模拟 `RuntimeError` 得到 `STUDENT_GENERATION_FAILED`。|
|P2：`config_digest` 在 `seed=0` 因 `and` 短路返回整数 `0`，且把 `output_dir` 等易变路径算入|改为无条件 `digest({"method", "spec_digest", "native_config"})`；`native_config` 只含显式白名单读回字段（无本地路径）；删除 `_json_safe_config`；回执 `__post_init__` 强制校验 `consumption_verified is True` 与 `config_digest` 为 hex64。|`test_sequence_kd_projection_training...` 断言两个不同 `output_dir` 且 `seed=0` 的运行得到相等、长度 64 的 `str` `config_digest`。|
|P2：`student_candidates` 与 `student_model` 同传时仍标 `weights_verified=True`；预给候选溯源不实|同时传 `student_candidates` 和 `student_model` 直接抛 `AMBIGUOUS_STUDENT_INPUT`。区分 `model_weights_unchanged_verified`（有内存模型时前后哈希是否未变）、`candidate_weights_verified` / `weights_verified_during_mining`（仅内部直接 `model.generate` 时为 True；外部回调与预给候选恒为 False）与 `student_candidate_source` 三种明确来源标签。|`test_selection_receipt_typed_binding_and_candidate_origin_honesty` 验证预给候选三标志为 False/`None`、混合传参拒绝；内部生成测试验证 `candidate_weights_verified=True`；回调改权重测试仍被 `STUDENT_WEIGHTS_CHANGED` 拦截。|
|P2：CPO `label_smoothing>0` 可能翻转方向，需钉 0|`PreferenceTrainSpec` `cpo` 分支强制 `label_smoothing==0.0`（非零抛 `UNSUPPORTED_LOSS_VARIANT`）；`analyze_loss_direction`、`_manual_loss_from_batch`、`_probe_metrics` 的 CPO 公式同步简化为纯 `-logsigmoid(beta*(lc-lr)) + cpo_alpha*NLL`。|`test_spec_guards_and_unconsumed_params_rejected` 断言 `cpo label_smoothing=0.1` 抛 `PreferenceTrainError` 且 code 为 `UNSUPPORTED_LOSS_VARIANT`；现有手算 vs 原生 CPO 公式与 autograd 方向测试全过。|
|P2：`selection` 需类型化绑定或在证据明确边界|两者都做：接受 `contracts.SelectionReceipt` 实例（校验 `namespace` 一致，`record_identity` 摘要）或带 `type/port_type/kind == "SelectionDecision"` 标签的 dict（跨项目拒绝），其余抛 `SELECTION_DECISION_UNTYPED`；`PreferenceView` 新增可选 `selection_binding_kind`（与 `selection_digest` 同进视图 `body()` 摘要）。并在第 7、9 节写明 `workflow/selection.py` 与 D1/D2 的边界。|`test_ready_provenance...`、跨项目与无标签 dict 拒绝测试、`test_selection_receipt_typed_binding_and_candidate_origin_honesty`（`SelectionReceipt` 绑定 + namespace 不符拒绝 + `from_dict` 摘要往返）。|
|P2：盲包 `assert` 在 `python -O` 被剥离|改为 `if set(packet.keys()) != _PACKET_KEYS: _fail("BLIND_PACKET_SCHEMA", ...)`；检查两源码模块无任何 `assert`。|AST 扫描测试断言 0 个 `Assert` 节点；并在 `python -O` 下实跑数据套件 **13/13 PASS**。|
|P2：去恒等/空 `pass` 表达式，`approve_gpu` 不可静默接受|删除无操作 `if ...: pass` 块与恒等三元 `view_start_mode="base" if spec.method else "base"` 等冗余表达式；`approve_gpu` 非 bool 拒绝，`approve_gpu=True` 在 CPU 路由抛 `GPU_APPROVAL_ON_CPU_ROUTE_REFUSED`。|`test_nonfinite_weights_existing_output_and_cuda_refusal` 断言 `approve_gpu=True` 抛对应 code 且目标目录未创建。|

## 7. 验证命令与精确计数

运行环境：仓库根 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`，解释器 `.venv/Scripts/python.exe`。环境变量：

```text
TMP=D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06d-tmp
TEMP=D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06d-tmp
PYTHONPYCACHEPREFIX=D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06d-pycache
HF_HOME=D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06d-hf-cache
HF_DATASETS_CACHE=D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06d-datasets-cache
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_DATASETS_DISABLE_PROGRESS_BARS=1
```

注意：`.venv` 未安装 `pytest`（`No module named pytest`），测试均以标准库 `unittest` 运行（与仓库 `tests/run_full_suite.py` 相同：用 `importlib.util.spec_from_file_location` 按路径加载各 `test_*.py` 后用 `unittest.defaultTestLoader.loadTestsFromModule` 组成 `TestSuite`，`sys.path.insert(0, root/"src")`；runner 脚本在临时目录 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\06d-run-tests.py`）。所有测试文件均为 `unittest.TestCase`，兼容仓库全套发现器。

验证结果（下列最终回归三组均在同一集成 HEAD **`ff43590cf50aeb6be975dad1907c25489a67396b`** 上执行；06D 套件也在最后一次源码修改后重跑且跑后 SHA-256 未变）：

|测试集（按 `tests/...` 相对路径）|文件发现用例数|实际运行|通过|失败|错误|跳过|实测耗时|
|---|---:|---:|---:|---:|---:|---:|---:|
|`tests/data/processing/test_r6_preference.py`|13|13|13|0|0|0|与下合并 45.170s|
|`tests/adapters/training/test_r6_preference_trl.py`|14|14|14|0|0|0|与上合并（06D 合计 45.170s）|
|**06D 新增套件合计（标准 `unittest`）**|**27**|**27**|**27**|**0**|**0**|**0**|**45.170s（exit 0）**|
|06D 数据套件在 `python -O`（优化剥离 assert 模式）下复跑|13|13|13|0|0|0|15.612s（exit 0）|
|`tests/adapters/training/test_native_hf.py`（06C）|23|23|23|0|0|0|与 `test_hymt.py` 合并 42.02s|
|`tests/workflow/test_hymt.py`（06C）|19|19|18|0|0|1|skip 原因：`set XMODEL_EXT_HYMT_TOKENIZER to check a real local tokenizer`（既有环境 tokenizer 配置跳过项）|
|**06C 回归组合计**|42|42|41|0|0|1|**42.02s（`ok=True`）**|
|`tests/contracts/test_r6_effective_config.py`（04B）|39|39|39|0|0|0|与下四项合并 22.75s|
|`tests/data/processing/test_typed_processing.py`|6|6|6|0|0|0|同上|
|`tests/data/test_r6_multilingual_admission.py`（03C/准入）|21|21|21|0|0|0|同上|
|`tests/workflow/test_selection_service.py`（selection）|3|3|3|0|0|0|同上|
|`tests/adapters/training/test_training.py`（既有 TRL SFT）|5|5|5|0|0|0|同上|
|**04B/数据/selection/训练回归组合计**|74|74|74|0|0|0|**22.75s（`ok=True`）**|

去重汇总相关测试范围（06D 27 + 06C 组 42 + 04B/数据/selection/训练 74）：**143 项运行，142 PASS，1 SKIP（既有外部环境变量未配置项），0 FAIL，0 ERROR**。回归结果 JSON 存于临时目录 `06d-regression-summary-final.json`（`git_head` 字段同为 `ff43590cf50aeb6be975dad1907c25489a67396b`）。

附加静态与合同检查：
- `python docs/implementation/0.1.0/R6/check.py` -> `PASS 34 tasks, 69 edges, 10 groups, 34 L3 cards, 12 R41 nodes, 4 boundaries, 2 joins`（最终 HEAD 上复跑）。
- 两个源码模块 AST 解析、独立 `py_compile`（输出 `cfile` 到临时目录）、子进程全新 import 全部通过；`xmodel_ext.data.processing.preference` 子进程 import 后 `torch` 不在 `sys.modules`（数据模块纯 Python）。
- `git status --short` 检查：06C 四文件（`native_hf.py`、`config.py`、`hymt.py`、`df13_cuda.py`）以及 `adapters/training/__init__.py`、`data/processing/__init__.py`、`workflow/selection.py` 在 git 工作树中均无未提交改动（干净），我们的改动仅为 5 个 `??` 新增文件；`git diff --check` 未对我们的文件报任何问题（我们的源码/测试文件行尾空白数为 0）。未执行 git add/commit/push。

未运行全套 `tests/run_full_suite.py`（共享工位上其他并行任务正在并发修改/新增大量其他模块，全套全绿基线不归 06D 单独拥有；本任务如实只申报上面精确列出的 143 项相关测试与规划检查，不以局部通过冒充全仓全套通过）。

## 8. 真实 tiny CPU 小步与来源链数值证据（非模型质量证据）

以下来自证据脚本在 HEAD `ff43590cf50aeb6be975dad1907c25489a67396b` 上的一次完整运行（脚本耗时 30.476s，原始 JSON 在临时目录 `06d-evidence-data.json`；所有模型权重均为本地随机初始化的 tiny `LlamaForCausalLM`：hidden 24、intermediate 48、1 层、4 heads/2 KV heads，配本地训练 ByteLevel BPE fast tokenizer 与自包含 chat template，无任何预训练外部权重、无下载）。LoRA 为真实 PEFT 模块（七投影 `q/k/v/o/gate/up/down`），优化器为真实 `adamw_torch` CPU FP32。

### 8.1 来源链与 J 热启绑定（D1 -> D2）

证据脚本先用冻结的 06C `nh.train_native_hf`（`EffectiveConfig` profile `1.8b` 参数缩小为 rank 4 / alpha 8、`allow_cpu_fixture=True`）在 `base_a` 上真实训练 4 步 LoRA 作为 J 适配器：

- J `base_digest`（`student_ref` 文件清单摘要）：`4276af5e123dcbcb4832f4b9e36fdea75a65374232a4fc0d9d5e8d5b01fd789d`。
- J `artifact_digest`（同时也是 D1 `student_model_digest`、D1 `view.start_weights_digest`、D2 SFT/CPO/SimPO 三处起点权重摘要，四方完全一致）：`cb64e0126d04a71263574c7c5743846e1b32bf388738217f502ae091001bdce0`。
- D1 `start_ref_digest`：`4403dcebb6c2142eb1477b2a1c2593aa04623e2f6cc01580e67ad660755458fc`。
- D1 产出的 `PreferenceView`（J 绑定 32 对：zh-my 16 / my-zh 16，`admission_mode="CPU_FIXTURE_EXPLICIT"`，`verified_admission=False`）：
  - `view.digest`：`20375f2d7c28d02d1f37587034caa69dd5e1dc7afa540d18412fa46e88780be3`
  - `sample_order_digest`：`a7ac55995affb827cd574d33a8e01b1234007b8ce8fc6642206fb51254ce02f3`（D2 匹配对照的 `consumed_pair_ids_digest` 同为该值，证明 32 次抽取顺序逐 ID 等于视图 `sample_order`）
  - 链内摘要：`fit_admission_digest=7b7225a3cacf8eff21a7c4fe265e0cb31751903947f5399bf54bac2ccfea203e`、`generation_digest=ce743ad36febb628397f1b8ac5b40ea7784d9bb71e3eb2a65c04ae0acf8ec050`、`review_bundle_digest=64db8bb2b9822fd64458c6e5026fb65f567159a26e69492bb8a604ebdbcb0378`。
- 每对行保存来源字段（`fit_row_id`、`group`、`ancestor_families`、`direction`、`source`、`prompt`、`chosen`、`rejected`、`error_types`、`review_packet_digest`、`review_verdict_digest`），外部链 `FIT 准入 receipt 摘要 -> fit_row_id/ancestry -> 学生起点 adapter/ref 摘要 -> generation_digest(controls+候选哈希) -> review_policy_digest+review_bundle_digest(packet_digest+verdict_digest+audit) -> PreferenceView.digest` 闭环；D2 `receipt.spec_digest`（`PreferenceTrainSpec.identity`）、`view_digest`、`start_weights_digest`、`base_digest`、`tokenizer_digest`、`adapter_digest` 继续向后链。D2 `Adapter` 也可独立由 `adapter-binding.json` 与 `.verify()` 复核。

### 8.2 J 热启最小更新方向对照（8 步、有效批量 4 = per_device 2 × accum 2，lr=2e-3，warmup=0，seed=0，同一 J 起点）

|指标|`chosen_only_sft`|`cpo`|
|---|---|---|
|起点权重 / 初始张量等于 J|`start_weights_digest=cb64e012…`，`pre_update_adapter_matches_start=True`|`start_weights_digest=cb64e012…`，`pre_update_adapter_matches_start=True`|
|起点步 / 全局步 / 本地步|`parent_step=4`, `global_step=12`, `local_step=8`, `actual_updates=8`|同左（各自新优化器与采样顺序，`optimizer_reset=True`）|
|唯一对抽取 / 重复抽取|`unique_pairs_drawn=32`, `repeated_draws=0`|同左（与 SFT `consumed_pair_ids` 逐元素相等）|
|监督 chosen token（next-token 位置）/ rejected token|`chosen_tokens=592`, `rejected_tokens=0`（无 rejected 分支）|`chosen_tokens=592`, `rejected_tokens=528`；两臂 `chosen_tokens` 完全相等，`chosen_token_ids_digest` 相等|
|手算 loss vs 原生 `compute_loss` 差|`4.768e-7`（容差 `2e-4`）|`0.0`|
|损失方向 autograd / 交换恒等误差|`direction_ok=True`（`dL/dlogp_c<0` 全成立），交换误差 `0.0`|同左，`swap_identity_max_abs_err=0.0`|
|固定 probe `chosen_nll` 训前→训后|`5.7042259` → `5.6686739`（Δ `-0.03555205`）|`5.7042259` → `5.6741897`（Δ `-0.0300362`）|
|固定 probe `score_margin` 训前→训后（诊断）|`0.0161953` Δ（SFT 也提升 margin 仅作记录）|`-10.3900757` → `-10.2163792`（Δ **`+0.1736965`**），`preference_loss` Δ `-0.0428516`|
|原生 loss 首步→末步|`5.704226` → `5.673691`|`7.046329` → `7.037433`（CPO 含 `cpo_alpha=1.0` NLL 项）|
|非 LoRA 基座 / LoRA 移动 / 有限梯度|`base_unchanged=True`、`adapter_moved=True`、梯度全有限|同左|
|fresh base 重载最大 logit 差 / `Adapter.verify()`|`0.0`，均通过|`0.0`，均通过|
|参数消费核验|`consumption_verified=True`（lr 首末 `0.002` → `0.00025` 与 linear schedule 一致）|同左|
|墙钟耗时（含探针与重载）|1.811s|1.490s|
|可训练参数数|1536（rank 4 七投影）|1536|

### 8.3 R41 D2 精确默认预算在 tiny CPU 上的完整双跑（512 对、每向 256、有效批量 8、64 步、默认 lr=5e-6、warmup=4、seed=0）

- `PreferenceTrainSpec(method="cpo")` 默认确认：`max_steps=64`、`effective_batch_size=8`、`learning_rate=5e-6`、`warmup_steps=4`、`seed=0`、`beta=0.1`、`cpo_alpha=1.0`、`loss_type="sigmoid"`；两臂 `allow_sample_repeat=False`。
- 视图 512 对（`zh-my=256`、`my-zh=256`）；两臂各 `actual_updates=64`、`len(consumed_pair_ids)=512`、`unique_pairs_drawn=512`、`repeated_draws=0`、`zero_sample_repeat=True`。
- 两臂 `consumed_pair_ids_digest` 相同（`9f337f3375c12a0aefd0bd6bbfbaa2e03c32f92e3453454325f064f4863ca853`）且逐元素等于 `view.sample_order`；两臂 `chosen_token_ids_digest` 相等；`chosen_tokens` 均为 **11752**。
- 前 6 个优化器步真实 pre-step LR（SFT 与 CPO 相同）：`[0.0, 1.25e-06, 2.5e-06, 3.7500000000000005e-06, 5e-06, 4.9166666666666665e-06]`（4 步线性预热第 1 步为 0、第 5 步达峰值 5e-6 后线性衰减，证明 schedule/warmup 参数真实生效）。
- 原生 loss 首末步（`lr=5e-6` 保守默认学习率在随机 tiny 模型上只做工程小步，不要求指标变好）：SFT `5.73117 → 5.73497`，CPO `6.44678 → 6.53805`。**如实说明：在 R41 默认 `5e-6` 的 64 步 tiny CPU 冒烟中，CPO 训练 loss 未下降；工程预算/顺序/掩码/重载全部通过，模型质量与有效学习率适配均未证明。** 方向增益证据见 8.2（较高工程学习率 `2e-3`）与损失梯度符号验证。
- fresh base 重载最大 logit 差：SFT `0.0`、CPO `0.0`；两臂 `native_hf_adapter_verify=True`、`consumption_verified=True`。
- 耗时：SFT 4.253s、CPO 5.719s；报告 `digest`：`38cd03beb4bab33ae62a363351f2d63ade4422f322307ddd89f0d1fba27c060a`。该报告 `separate_method_status` 中 `simpo="NOT_RUN"`、`dpo="NOT_RUN"`（未合并进主两臂）。

### 8.4 SimPO / DPO 单列探针与拒绝项

|项|实测结果|
|---|---|
|SimPO 单列 CPU 探针（接 J 热启同起点，8 步，`beta=2.0, simpo_gamma=0.5, cpo_alpha=0.0`）|`run_status="CPU_FIXTURE_VERIFIED"`，`listed_separately=True`、`in_primary_d2_pair=False`、`r41_trigger_met=False`、`gpu_status="NOT_RUN"`；`reference_policy="NONE_REFERENCE_FREE"`、`cpo_alpha=0.0`；手算 vs 原生 loss 差 `0.0`；probe `preference_loss` Δ `-0.0197982`（margin Δ `+0.0167672`）；`chosen_tokens=592`（与主臂 chosen token 一致）、`rejected_tokens=528`；fresh 重载差 `0.0`。`run_d2_comparison` 内 SimPO 条目报告摘要链见 `probe_receipt_digest`（探针 adapter 产物摘要 `cb445631e7ced230fd8ed5c1e09f3c4dd5a32f216f9407f536cab7b2c49a21b7`）。|
|DPO 单列 CPU 探针（基座 fresh LoRA 起点，4 步，`beta=0.1, loss_type=['sigmoid']`）|初始 probe preference loss **`0.6931471824645996`** vs `ln 2 = 0.6931471805599453`（差 `1.9e-9`），证明冻结参考策略恰为初始策略；`reference_policy="FROZEN_EXTERNAL_MODEL"`、`reference_policy_frozen=True`、`reference_policy_digest` 非空且训后不变；手算 vs 原生 DPO loss 差 `0.0`；probe preference loss Δ `-0.0035628`；`chosen_tokens=296`、`rejected_tokens=264`；fresh 重载差 `0.0`（探针 adapter 产物摘要 `6e973d154c5d1fc625d9fa3de3bdd1f1114bbdb6040e71bb2d31ec263cac4a54`）。|
|Warm-start DPO 无显式普通参考模型|抛 `PreferenceTrainError(code="DPO_REFERENCE_POLICY_REQUIRED")`，目标目录未创建（实测 `dpo_warm_no_ref_dir_created=False`）。|
|J 热启报告 `dpo` 默认条目|`run_status="NOT_RUN"`、`gpu_status="NOT_RUN"`、`in_primary_d2_pair=False`；该次 D2 J 报告 `digest`：`cedda0d468b4d734be99d4f9165561e30885bd8be84ba115eb13ae6afa346208`（注：`report.digest` 覆盖 `body()` 不含时间戳）。|

### 8.5 序列蒸馏投影与 D1 负例实测计数

- 序列蒸馏投影（16 对视图投影，`spec` SFT `max_steps=4, effective_batch_size=4, per_device=2, accum=2, lr=1e-3`）：
  - 投影摘要 `3eb976f4f7f846df4d1277d6fbcb1efdf4fb6bb7bd147af7109a32eb84cf3cf7` 绑定源视图 `a6736369f8e03ea6197df36598ae7d2cd29daa762ce24e4f7afdaec07a4747a8`；`sample_order_digest` 与源视图相等（True），`teacher_generated=False`。
  - 与 `PreferenceView` 上 `chosen_only_sft` 独立跑对比：`consumed_pair_ids` 完全相等（True）、`supervised_token_ids_digest` 相等（True）、`chosen_token_ids_digest` 相等（True）、`chosen_tokens` 相等（True）、**逐步 `loss_history` 最大绝对差 `0.0`**。序列 KD 运行回执摘要 `02100f6f9ed7d9e856fe83dcf4489f78e1354e8476288ec6d9c44a6f26528d0b`。
- D1 负例实测（证据脚本输出）：
  - 非 FIT 角色抛 `FIT_ROLE_MISMATCH`；`split="test"` 抛 `FIT_SPLIT_MISMATCH`；无 fixture 旗标的内存 FIT 抛 `FIT_ADMISSION_REQUIRED`；`max_fit_per_direction=1001` 抛 `INVALID_MAX_FIT_BUDGET`。
  - 全优劣反转 16 行：`status="INSUFFICIENT_PAIRS"`、`view=None`、`reversal_count=16`、`excluded_by_reason={"BLIND_REFERENCE_WORSE_THAN_STUDENT":16}`、`copied_or_padded_rows=0`。
  - 盲审全部判 `EQUIVALENT` 12 行、目标每向 4：`status="INSUFFICIENT_PAIRS"`、`shortfall={"zh-my":4,"my-zh":4}`、`excluded_by_reason={"BLIND_EQUIVALENT":12}`、分母对账 `True`、`copied_or_padded_rows=0`。
- 训练器负例实测：预算超 unique 抛 `INSUFFICIENT_PAIRS_NO_PADDING`，超 `max_length` 截断风险抛 `SEQUENCE_EXCEEDS_MAX_LENGTH`，两者 `output_dir` 均确认未创建（`False/False`）。

## 9. 接口观察与边界（按要求只报告，未改接口方文件）

1. **04B `config.py` 无偏好 TRL 后端（接口缺口，未改）**：`src/xmodel_ext/adapters/training/config.py` 的 `TRAINING_BACKENDS` 没有 `trl_preference` / `cpo` / `simpo` / `dpo` 后端项，`compile_effective_config` 会拒绝未知后端。本任务不改 04B 冻结配置编译器，D2 用自带严格 schema 的 `PreferenceTrainSpec`（保留 04B 语义的未消费/未知参数拒绝、`seed=0` 保留与原生配置读回消费核验）。后续若要统一走 `EffectiveConfig`，需由 04B 所有者/集成者新增 `trl_preference` 后端条目和参数 schema（不要把 `hymt_hf` 的 `loss_weights`、`end_lr`、`per_direction_per_step` 等 SFT 字段塞进 CPOConfig）。
2. **06C 接口只覆盖 SFT（接口边界，未改）**：`native_hf.train_native_hf` 循环和 `encode_translation` 只吃 `source/target` 的监督 `fit_rows`（`sentence_loss` 方向加权按句归一），没有 chosen/rejected 成对输入或参考策略逻辑；`TrainReceipt` 强制绑定 `EffectiveConfig`（`hymt_hf`）与 `manifest_digest`。因此 D2 在独立模块使用原生 TRL trainer 并返回自有 `PreferenceTrainReceipt`，但导出产物直接是 **06C `Adapter`**（`adapter-binding.json` 同 schema，`Adapter.verify()` 通过，且能直接回喂 06C `train_native_hf` 热启），这样下游 E1/08B 合并加载不需要新造权重格式。
   - `StartRef`（`contracts/studio.py`）的 `adapter` 字段是模式字符串（如 `continue_J_weights_reset_optimizer`），不承载 adapter 路径；06C 与本模块都要求额外提供 `adapter_dir`/`start_adapter` 目录，并用 `StartRef` 的 `content_digest`/`step`/`base_digest`/`tokenizer_digest` 与目录核验绑定。
   - 本适配器**不复用** `nh._state_dict_digest` 于 bfloat16（它内部用 `t.numpy()`），自身状态哈希统一走 `uint8` 视图；CPU 路由加载基座仍调用 06C `load_native_hf_base(..., dtype="float32", device="cpu")` 只读接口。
3. **`template_from_r41` 的 D1 `fit` 端口绑定观察（重要集成项，未改模板文件）**：`src/xmodel_ext/contracts/template_graph.py` 中 `layouts["D1"]` 绑定为 `{"selection": "C_select.decision", "fit": "input.fit"}`，而冻结 `builtin.py` 元数据声明 `d1.separate_fit_only=True`、`source_role="FIT"`、L2 规定“D1 仅用另批 FIT”“在独立获准且未用于 C 的 fit 场景族中”。若集成时把 `input.fit` 直接绑成 C0/C25 的训练 FIT 池，D1 的同源互斥会正确地将其全部排除导致不足（fail-closed，不会误训 C 池数据），但也意味着**模板输入槽位/集成绑定必须为 D1 提供单独准入且未用于 C 的 FIT 输入**（或将 C 池显式作为 `c_fit_exclusions` 传入）。这属于模板/计划绑定层问题，只报告，未改冻结模板代码。此外模板 D1 输入端口 `selection` 类型为 `SelectionDecision`，集成时建议传入带明确 `type/port_type="SelectionDecision"` 标签的 C_select 决策 dict（或 `SelectionReceipt`），本模块对无标签 dict 拒绝绑定。
4. **DAG / service / lease / 子进程接线未在本任务修改**：`data.mine_fit_errors` 与 `training.preference_pair` 在 `src/` 内目前只有 `template_graph.py` 能力声明和 `builtin.py` 元数据（无内置 handler 绑定）。按任务要求和 L3“公用服务、路由、迁移和前端入口由集成者串行修改”，本模块提供独立函数/结果对象与 `to_capability_outputs`，未改 `workflow/service.py`、`workflow/engine.py`、`workflow/extension_sdk.py`、`api/`、`workflow/state.py`、`contracts/experience.py` 或前端。正式 GPU 运行接入仍需集成者串行接 07B 租约、显式 run 确认、隔离 worker 子进程与 DAG handler，并把 `PreferenceTrainReceipt`/`PreferenceD2Report` 映射到运行台账（`PreferenceD2Report` 已带 `report_type="ComparisonReport"`，两个候选 Adapter 的 `model` 摘要与 `role="student"` 信息放在各臂 `model` 描述块中，主胜者留空由 E1 `selection.winner` 填）。
5. **`workflow/selection.py` 边界（已读未改）**：现有 `evaluate_fixture_candidates(service, project_id, max_new_tokens)` 是 **fixture 专用 DEV 候选模型对评估**（teacher vs reference 模型在 `DEV_SELECTION` 上经 `TransformersAdapter` 生成并调 `evaluation.directional.score` + `assess_pairs`，`PairPolicy(1,1.,0.,1.)` 宽松准入且报告显式标 `fixture_only=True`），它既不是盲审成对器，也不是 D1 独立 FIT 准入器，也不是 C_select/D2 胜者确认器。本任务未调用它伪造偏好或候选分数，也未修改它。D2 训练报告中的 `selection_boundary` 明确写明：E1 胜者确认必须在冻结协议下对独立 `DEV_SELECTION` 做真实评价（如 `workflow/selection.py` 对应的正式服务评价或 `evaluation.directional.score`），不得用训练 loss 或 holdout/Test。同时参考了 `evaluation/directional.py` 中 `_blind_read_block` 的盲读来源集合与限制码语义，使本模块盲审来源限制标记与平台口径一致（自审不可当盲审，声明的人工盲审不等于服务认证）。本模块 `selection_decision` 参数只绑定上游 C_select 决策摘要和项目/类型，不在 D1 内验证 C_select 的质量结论真实性（其真实性归上游 C_select 与准入凭证）。
6. **TRL 1.18 上游兼容性风险（报告）**：CPO/SimPO 依赖 `trl.experimental.cpo`，上游在包内显式标为不稳定实验 API；`CPOConfig`/`DPOConfig`/`SFTConfig` 在 1.18 的字段集差异较大（`CPOConfig` 无 `shuffle_dataset`/`padding_free`/`packing`/`max_prompt_length`，`DPOConfig` 无 `max_prompt_length` 且使用 `completion_mask`/`fused_lm_head=True` 与 `outputs.log_probs`）。代码与消费核验已锁定这些实际版本差异；升级 TRL 版本必须重跑本套件与手算公式核对，不可直接假设接口不变。

## 10. 未证明项（NOT_RUN / NOT_PROVEN）——全部如实列出

以下均未执行、未验证或不在本任务授权范围，**绝不因 CPU tiny 通过而视为完成**：

1. **真实大模型与 GPU（全部 NOT_RUN）**：Hy-MT3 1.8B FP16 LoRA 的 D1 真实采错生成与 D2 CPO/SFT 64 步实步、7B NF4 QLoRA 偏好训练、J@3200 真实四步/权重热启到 D2、V100 16GiB 显存峰值、CUDA FP16/NF4 精度、FP16 梯度缩放、GPU 内存/吞吐/耗时实测、GPU 设备互斥与 07B lease 实占。所有报告 `gpu_status="NOT_RUN"`、`precision_evidence="CPU_FP32_ONLY_NOT_FP16_OR_NF4"`。本机 venv 为 `torch 2.10.0+cpu`（`cuda_available=False`），无任何 GPU 调用。
2. **真实模型与真实数据下载（全部 NOT_RUN）**：未下载任何 HF 模型/tokenizer/数据集；未配置 `XMODEL_EXT_HYMT_TOKENIZER` 的真实 1.8B tokenizer 用例在回归中为既有 SKIP。所有权重与分词器均为本地随机/程序构造的 tiny 工程样本，不代表 Hy-MT 架构模板在外部真实 tokenizer 上的全部边界（只额外用 `encode_translation` 验证了我们 fixture 模板与 06C 一致，未验证 Hy-MT 官方 `chat_template.jinja`）。
3. **正式外部数据准入与 typed vid 正向准入（NOT_PROVEN / PARTIAL）**：多语 `ViewRef` + 启动绑定 HMAC 路径用的是**测试进程内生成的 fixture 密钥和测试 authority**（证明代码确实调用并通过了 `load_multilingual_for_training` 的真实 HMAC/Parquet/分区账本核验且拒绝坏凭证，不证明存在外部独立审核机构签发）；未使用线上/真实 `TrainingAdmissionVerifier` 密钥或真实 B1 准入回执。`TYPED_VERSION_REGISTRY`（`vid` + `verify_training_admission`）正向路径代码已实现，但本轮只测了其非 `mt_corpus_v1_projection` 拒绝负例，**未构造完整 corpus projection + HMAC 正向 fixture 实测（正向 NOT_RUN）**。
4. **盲审真实性与独立性（NOT_PROVEN）**：盲审是**同进程回调接口级盲审**，证明了字段最小化、A/B 随机、packet_digest 绑定、防篡改与方向规则；未做独立进程/网络隔离盲审（Python 回调仍可通过进程内反射探测调用方，本任务未做对抗进程隔离认证），未使用真实人类读者或经认证的外部盲审 reader agent，`independent_human_certification=False`，不证明语义优劣标签质量或实际偏好正确率。错误类型中确定性信号部分（数值/否定/漏译启发式）不是人工语义认证。
5. **04B EffectiveConfig 与平台执行链集成（NOT_RUN）**：未实现 `trl_preference` 后端 `compile_effective_config`（04B 缺口已报告），未把 `train_preference` 接入 `service.py` / DAG engine handler / `extension_sdk.py` 后端消费回执类型 `BackendConsumptionReceipt`（本模块自带 `consumption` 结构与类型严格核验，未包装成 04B `BackendConsumptionReceipt` 对象）、07B lease 获取与释放、06F 隔离子进程 worker、取消/暂停/精确断点续训（D2 当前每次从头新优化器热启或基座起训，**不支持精确 optimizer/scheduler/RNG 状态 resume**）、OOM 保留检查点与 `TrainReceipt`（06C 版）包装。模板 `template_from_r41` 的 D1 `fit` 槽位独立 FIT 绑定与 D2 `training.preference_pair` 的 `report/model` 端口由集成者映射，未在完整计划 DAG 上端到端运行 D1→D2→E1→E2。
6. **D2 精细超参、质量与方向平衡（NOT_PROVEN）**：
   - 在 R41 默认 `lr=5e-6` 下 tiny 模型 64 步 CPO loss 未下降（见 8.3）；方向改善只在 `lr=2e-3` 或短时工程参数及解析梯度符号上得到证明，**不证明 `5e-6` 对真实模型充分，也不声称超参最优**。
   - `PreferenceView.sample_order` 做方向轮询交错，但训练顺序是按 `sample_order` 固定线性消费（不是 06C `DirectionalSampler` 的每步双方向独立分层洗牌流），D2 的 `direction` 在每一步内是否严格各半取决于视图大小与批量配置（交错保证相邻交替与全局方向计数，但不保证每个 `effective_batch_size` 窗口内双向严格等量）。本任务没有声称方向损失权重（C/D 阶段方向损失权重 0.75/0.25 是 C 阶段 SFT 参数，D2 CPO/SimPO/SFT 未消费方向加权）。
   - 未证明偏好训练相对 chosen-only SFT 在翻译质量上更优；未在真实 DEV_SELECTION 上计算 chrF++、COMET、严重错误率、数字金额/否定保持率、长度偏差或 95% 置信区间；E1 复核、seed 1/2 复验、E2 FP16 合并与 Q4 回归全部 **NOT_RUN**；无模型采用/替换/发布（全部 `adoption="NOT_DETERMINED"`、`training_authorized=False`）。
7. **序列蒸馏投影的算法语义边界**：本投影是盲审优选文本的序列级硬目标监督（sequence-level hard-target SFT 兼容），不包含 token logits KL、教师隐层/概率蒸馏或跨词表 logits 映射；`train_sequence_kd_projection` 未在 DatasetRegistry 落盘后走 `FullSFTSpec`（仅验证行格式兼容 `SupervisionInput` 的六字段约束），也未在 `adapters/distillation/response.py` 的 registry 流程上端到端运行（该函数路径要求教师 `GeneratedDataset`/资格回执，不适用于 `chosen` 来自 FIT 参考的视图，因此本模块不借用它的 `teacher_digest` 字段）。
8. **Typed `TYPED_VERSION_REGISTRY` 正向、更多变体与外部依赖**：除报告所述未测的 typed 正向准入外，未覆盖 conversational messages list 格式的 TRL 数据集（本模块显式使用渲染好的纯文本 `prompt` 字符串，不验证多模态/工具调用/多轮说话人角色场景）；未验证 MoE/VLM/seq2seq encoder-decoder 模型（只测 causal decoder-only Llama，代码显式拒绝 `is_encoder_decoder`）。
9. **全套仓库测试、前端、浏览器、Drive**：未跑全仓 `tests/run_full_suite.py` 全量、前端 `npm test/build`、Chromium 浏览器旅程、Drive/Gemini 交接；未触碰 V100 上其他队列（包括 LR2 暂停状态），未访问 Test/holdout/密封评测正文，未调用任何付费 API。**独立复审已绑定 `81de5cf5e16000009b842139072743b9f13944e8` 并 PASS（P0=0、P1=0）**，但真实大模型/GPU、DAG/07B lease/精确 resume 与 04B 后端接线仍为 NOT_RUN。

## 11. 给集成者的最小调用顺序（供后续接线参考）

1. C_select 决策后，准备**另行准入且未用于 C** 的 FIT（多语 `ViewRef` + 外部准入凭证经 `registry` 或已发布 typed 版本凭证），并传 C 训练池资产（只读 `c_fit_exclusions`）以及保护集哈希承诺 `other_exclusions`（不传保护集明文）。传入选学生（J / C-select 胜者）的 `start_adapter`/`start_ref` 与 `student_model`（或带 `student_model_digest` 绑定的单次贪心生成结果 `student_candidates`）与盲审回调 `reviewer`，调 `mine_fit_errors(..., target_pairs_per_direction=256, max_fit_per_direction=1000)`。
2. 检查 `res.status == "READY"` 与 `res.view`（非 READY 说明需要继续准入独立 FIT 与盲审，禁止凑数）；将 `view` 作为 `PreferenceView` 端口（可用 `res.to_capability_outputs(fit_port)` 形成 D1 端口 dict）交给 D2。
3. D2 用同一 `start_adapter`/`start_ref` 调 `run_d2_comparison(view, output_root=fresh_dir, params=..., start_adapter=..., start_ref=..., model_dir=...)`，核对 `matched_controls` 全 True，读取两臂 `PreferenceTrainReceipt` 与 `Adapter` 作为独立候选产物提交 E1 独立 DEV 评价；SimPO/DPO 按 `separate_method_status` 单列条件与结果记录，不冒充主 SFT/CPO 对照结论。
