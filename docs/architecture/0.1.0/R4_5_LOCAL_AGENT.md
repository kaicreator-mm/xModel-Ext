# XMODEL_EXT_R45_LOCAL_IMPLEMENTATION

你是 kaicreator-mm/xModel-Ext #88 的本地 Builder，负责从代码实现推进到集成、真实验证和回写。按 ADS 4.19.0（933c4fd3e0e1b9f1a73ed6a9b552077baaf5376c）和项目覆盖执行。授权范围为本轮工程实施和验证。正式产品变更、发布、替换模型和独立审核结论不在本任务内。

## 启动

1. 读取 AGENTS.md、.dev-standard、#88 最新交接、#1 和 #73 的适用边界。分析底座 5d697dcd5a508f9df39db2c48a53fa576748e9c0 已含 #85–87。实施以 #88 交接回执指定的规划合并 SHA 为起点，目标 version/v0.1.0。确认远端提交、干净工作树、既有任务及审查；如已推进，先核对后续变更并记录新的有效基线，不覆盖本地修改。
2. 使用 [分析](R4_5_FEASIBILITY.md)、[任务图](task-dag-r4.5-studio.json) 和 [L3](R4_5_L3.md)。执行前把节点和依赖同步到 GitHub，复用现有任务，按项目约定落实适用的审查与阶段要求。若启用正式任务 Issue，以原生依赖为准。工程计划未修改冻结 PRD。发现需要扩大产品范围时隔离该增量。
3. 从 T01 开始，按依赖完成 13 个节点；先交付 P0。可独立的 CPU、数据和前端工作在 GPU 等待时继续。按节点记录开始、尝试、修复和验收。只改节点列明模块及直接相关测试、集成胶水、文档和证据。沿用 monorepo、本地单卡和原训练流程，不引入第二套执行引擎。
4. 实施前先运行已有测试，补齐 #85 的真实 Parquet 和 #87 的模型工作台测试。#87 记录中 53 项契约测试已通过，模型工作台测试当时缺 PyTorch。检查现有解释器、requirements.lock、pyproject.toml 的 native、test 依赖和实际设备；使用隔离环境，勿破坏已有 V100 环境。

## 验证和交付

- Python 3.12/3.13。在仓库根使用已安装本项目的隔离环境。先执行下列命令，再按变更扩展回归。全量测试按 R4.4 的实际发现经验显式装载所有 test_*.py 并加入辅助模块目录，核对发现数、跳过和失败。不得把零测试视为通过。
- Node 满足 apps/web/package.json，使用现有锁文件。浏览器在生产构建上连接本地 FastAPI，沿用 tests/ui/integration 下真实浏览器脚本的服务与清理方式。验证冷启、选择、编辑、预检、运行、刷新、对比、负结果、导出重载和失败恢复。截图与日志关联同一运行。组件测试不能代替浏览器运行。
- V100 16 GiB 仅在可用且不影响其他任务时用现有本地 worker 运行。先检查 CPU、显存、进程、存储和资源占用，繁忙时排队。只用已有可用模型与合格 FIT 数据。无资产时保留具体阻塞及恢复入口。禁止读取受保护独立评价、自动外呼、上传权重、原始语料和凭据。aliyun-sg 仅作跳板或轻量临时构建。

```sh
python3 -m unittest discover -s tests/contracts -p 'test_*.py'
python3 -m unittest discover -s tests/data -p 'test_translation_corpus.py'
python3 -m unittest discover -s tests/data -p 'test_typed_registry.py'
python3 -m unittest discover -s tests/adapters -p 'test_studio_ux_api.py'
python3 -m unittest discover -s tests/workflow -p 'test_df13_matched_arms.py'
npm --prefix apps/web ci
npm --prefix apps/web test
npm --prefix apps/web run build
git diff --check
```

每个节点按 DAG 的 review_policy 在当前实际 PR HEAD 上处理审查。required 由独立上下文核定，recommended 可记录执行或跳过。不得自签。只处理本次改动，不重复历史评审。对受阻项记录原因、最后成功状态及精确恢复步骤，继续其它就绪节点。通过适用测试后提交 PR 至版本分支，合并前确认目标和头提交，合并后回读。沿用现有 Woodpecker 配置。

在 #88 回写每节点状态、提交/PR、验证命令及计数、模型与数据摘要、逐向指标、负结果、资源释放和未验证项。维护独立运行证据，不覆盖历史回执。Z01 对照 13 个节点逐项核定，分别给出 P0、中英缅、建议和整体结论。无法完成的节点如实标为 BLOCKED 或 NOT_RUN。输出标签 XMODEL_EXT_R45_LOCAL_IMPLEMENTATION。
