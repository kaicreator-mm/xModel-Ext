# MT-Corpus 使用说明

本目录保留 MT-Corpus 1.0.0 的字段规范、机器 Schema 和中缅错误经验，供数据建设及 Agent 使用。规范来源见 [Gemini 文件夹](https://drive.google.com/drive/folders/10uUK8OzLIQhZ4cHeZCcVW6oAfW83gLCV)。本仓库保存的来源版本由 `references/source-manifest.json` 记录，其中分别保存读取文本和规范化后文件的哈希。规范化仅统一换行并去除行尾空白。

## 本地检查

在项目根目录安装项目后运行，或在 Linux 下设置 `PYTHONPATH=src`。

```bash
python -m xmodel_ext.data.translation_corpus validate /path/to/units.jsonl
python -m xmodel_ext.data.translation_corpus project /path/to/units.jsonl \
  --family-namespace mt-r39 --source zh --target my --out /path/to/new-candidates
python -m unittest discover -s tests/data -p 'test_translation_corpus.py' -v
```

输出目录必须不存在。投影写出 `candidates.jsonl` 和 `projection.json`，后者包含逐条映射和候选身份。结果仅包含训练分区内已逐方向核对且无未解决标记的候选。输出中的 FIT 表示候选用途，`training_authorized` 始终为 false。导出不会检查历史分区账本，也不验证教师或人工审核身份。

只输入允许访问的快照。保留测试的正文不应提供给数据建设或训练流程。跨版本去重、近重复、来源许可和外部准入需按规范另行核对。需要接入现有 DF12 时，可在受控服务中调用 `legacy_typed_candidate` 构造未发布候选，并把投影清单摘要写入现有注册表的来源回执。该适配仅接受现行中缅文本方向，对话需使用保留角色的消费者。

## Agent 使用

从 [SKILL.md](SKILL.md) 开始。每轮在实际数据版本旁保存经验、修订和回归记录。Drive 中的 Gemini 文件夹与 Git 中的快照不会自动同步。变更规范时更新版本、来源清单和测试。
