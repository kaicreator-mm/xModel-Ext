# 多语言平行语料规范 1.0.0　|　MT-Pruning 与 xModel-Ext

## 数据边界
原件只读。每次发布一个不可变快照，记录 release_id、parent_release、schema_version、创建时间 UTC、工具及版本。开发、训练和评价各保留历史快照。新建设只维护语义库，JSONL 训练对由确定版本导出。历史运行不改输入。任何合并、修订、补语种都发布新版本并重新绑定受影响的评价和导出。主版本改变表示破坏兼容性。

## 记录
UTF-8 无 BOM，LF，每行一个 JSON 对象，无空行、重复键、注释或 NaN。机器字段以 unit.schema.json 为准。demo.* 仅演示，禁止入库。所有 SHA-256 为小写十六进制。raw 文件按字节，表达按 JSON 解码后的原文 UTF-8（不加换行，不规范化）。规范化仅用于比对。

- semantic_id 标识同一语境下的一项完整含义，跨版本稳定。首次用 dataset.原ID（不符合字符集则用命名空间和原ID的UTF-8哈希），不含方向以外的新增派生信息，不随语言或译文修订变化。原 ID 始终留在 sources。不同原 ID 不默认合并，已证实同义才合并并保留别名。事实改变则新建 ID 并记继承关系。
- family_id 标识可泄漏的共同模板或场景族。不同数字、条件、否定、人物仍为不同单元。同一对话及改写同族。跨批次确认同模板后用同一全局族号，保留原族号。缺分组先给临时唯一族号并置 review。domain 沿用原领域，kind=text 或 dialogue。后者一条完整对话，每轮一行，speakers 按行给稳定角色如 ["A","B"]，保留原标签。不能可靠切轮则原件留待处理清单，不凭空切分。
- sources 每项绑定 dataset（稳定系列名）、version、record_id、path（Drive ID 加相对路径或版本库路径）、file_sha256、row（从1开始的逻辑记录序号）、direction、original_split、original_family、original_status。原始标签照录于映射账本，original_split 使用规范值。未知填 unknown，分区未知用 unassigned。无真实文件哈希不得伪造，留在未处理清单。新建记录先落原始分片再导入。synthetic 表示包含合成内容，混合来源也填 true，逐表达记录实际来源。
- expressions 按语言代码分组，每语言允许多种等价表达。id 在单元内唯一且不可复用，text 保留原文。origin 为 imported / generated / revised / native，producer 写来源或实际模型版本及任务号，未知如实注明。parents 引用同单元输入表达 ID，生成或修订必填。修订保留旧表达和历史关系，失效边改 rejected，不能沿用旧检查。越南语直接追加 vi。不得用空串、占位译文填语种。
- constraints 可为空对象，按需记录 amount、currency、deadline、negation、modality、entity 等字符串事实。flags 只记未解决风险。alignments 每条绑定具体 src、tgt 表达 ID。pending 未核，checked 已核对且有 evidence 指向逐条证据，disputed 有争议，rejected 不适用。反向另核，不推导传递关系。原对可 checked 而英语 pending。发现原义冲突则整条 review。数字、范围、义务程度、单位、语气、遗漏、自然度逐方向检查。
- split 取 train/cal/dev/diagnostic/test/unassigned，fit 映射 train。state 为 candidate、review、quarantine。候选必须分区明确、flags 空且无冲突。所有迁移记录固定 external_accepted=false、training_admitted=false、admission_status=PENDING_VERIFICATION。历史准入证据保留在 sources 和账本，独立发布清单决定新版本用途。封存集不放入本次母库。

## 快照与切换
units.jsonl 是按 semantic_id 排序的完整可读快照，分片时按 manifest 顺序逐字节拼接，末行保留 LF。所有领域逻辑区分，HARD 独立分片。manifest.json 列出输入输出路径、字节、行数、哈希、版本、实际覆盖与未执行检查。mapping.jsonl 按输入文件哈希和行号唯一登记原ID、单元、原族和新族、原分区、处置、原因及证据，按输入行对账，合并或拆分以数组列出目标。revision_ledger.jsonl 记录新旧表达及哈希和理由。review.jsonl、quarantine.jsonl 以 ID 引用，未能导入的原件用 unresolved.jsonl 登记定位。另存检查结果、批次进度和 SHA256SUMS（排除自身）。统计区分输入行、唯一语义、族、表达、方向边和训练样本。

Python 3.10+，依赖 jsonschema 4.x。在包目录执行 python -m unittest -q 和 python corpus.py units.jsonl。工具检查结构、表达哈希、父链、方向和候选内部的跨区族与规范化单语重复。另须对照真实原件核 hash、分组、许可、近重复、历史暴露与保留清单，检查语义。脚本不替代这些检查，不验证签发者，不能证明实际上传。

训练侧仅用受控本地审核生成的 approval.json，Gemini 不签发。格式 {"decision":"APPROVED","snapshot_sha256":"实际文件哈希","pairs":[["单元ID","源表达ID","目标表达ID"]]}。批准前排除保留族、所有非训练用途及未解决跨库重叠，检查每个方向的证据和来源；已批准旧对可按双侧哈希、方向和分区精确继承，记录依据。新语种不继承。运行 python corpus.py units.jsonl --approval approval.json --out fit.jsonl。仅导出 train + candidate + checked + 白名单交集，非法请求整批报错。多模型用不同白名单。训练消费 direction/source/target，保留其余追溯字段，模型模板和 tokenization 在下游生成。

切换前回放旧训练对，逐 ID 对比原方向、文本、分区、数量及差异清单。确认无意外增删、无保留族、无跨区泄漏后锁定快照、审核清单、导出文件、分词器、采样参数与代码版本并记录哈希。新训练只读这些版本化导出。失败保留旧快照和历史运行，修订后重新发布。此包未修改现有训练器。
