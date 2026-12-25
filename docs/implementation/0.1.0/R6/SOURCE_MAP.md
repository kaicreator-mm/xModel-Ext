# R6 01A · 基线整合清单

Status: VERIFIED SOURCE INVENTORY  
Audit base: `b6284cb2f256845c89157672deaf5297f89455cb` (`version/v0.1.0`)  
Freeze: `46e3c040a4cc7f81b97c37694d9a69503312c708`

## 判定规则

来源状态必须由当前 GitHub 事实和 Git ancestry 共同判定，不能由分支存在、旧回执或 diff 可读推断。

- **MERGED**：来源 PR 当前为 MERGED，且来源提交是目标基线的 ancestor。例：PR #90 的 `f2c81cf5dfff122d3b5f4854d2554971a83f3648` 执行 `git merge-base --is-ancestor … b6284cb…` 返回 0；R4.5 已由 #90/#91 合入当前版本基线。
- **OPEN**：来源 PR 当前为 OPEN，来源提交不是目标基线 ancestor；其代码只能作为显式迁移输入。例：PR #97 的 `62a2f60e…` 上述 ancestry 检查返回 1。
- **DRIFT**：`sources.md` 固定 SHA 与当前远端 PR HEAD 不一致，或本地 blob/tree 与固定提交不一致。此时固定提交仍是可审输入，但必须先审差异，不得静默改用新 HEAD。本次 #93/#97/#98/#102/#104/#105 六项远端 HEAD 与 `sources.md` 全部一致，实际漂移为 0。假设任一远端 HEAD 变为其他 SHA，即分类为 DRIFT，而不是 OPEN_CURRENT；该假设仅用于判定测试，不是实际远端事实。

## 来源快照与采用边界

|来源|精确提交 / tree|审查时状态|R6 采用决定|
|---|---|---|---|
|R4.5 #90/#91|merge `b6284cb2f256845c89157672deaf5297f89455cb`|MERGED|直接继承 ApplicationService、StateStore、RunWorkbench、Dataset Factory、directional/six_direction、类型准入、评测与归档；旧视图不等于真实训练已验收。|
|#93|`7d6f68a6a03da55da89f65a902b34f646360d4e6` / `aab3500ffe9ef37d7b072dc0fc74badd11967072`|OPEN，直接 parent 为 b6284cb|只作为 #97 的底层差异，不在 #97 之后单独覆盖。|
|#97|`62a2f60ea854b2b6929bfba41f72418d58a14b1f` / `3e9baccbe9e18ca76d20b879d96e59ff8e8b7fad`|OPEN，包含 #93 和后续 `2e89be3…`|作为 Hy-MT/DF13 迁移差异集；20 个变更文件逐项吸收，旧实测不外推到 R6 集成树。|
|#98|`636c8cc73b3aeca5685e664d56729c07ca3f6573` / `43e615b4e930dc321a2ceb41cc85b6f5abf72a84`|OPEN，research base main|只取 R40.2 队列、对照和故障输入；禁止搬入外部训练脚本作为产品执行器。|
|#102|`1d97090ca491add39b5489bb6e8f3a2a8aa99972` / `d119aa5bc268096031c2a8013e21013ac6538931`|OPEN，规划 PR|R5.1–5.9 仅作任务映射；不视为实现已合入。|
|#104|`893e3f88085fa8cdd45cc47e070bcea706508cb7` / `9d213a93cdd68ee3d20587d6adfd6db60577a37b`|OPEN，research base main|只取 R41.1 研究输入；实际执行图以冻结 `r41.json` 的两处显式汇合为准。|
|#105|`a96487f53123ff99b6a3a7227f1cd484af5238ab` / `c41968f061995559e803a934c38bc5d63ff06628`|OPEN，独立预览|仅迁移配置预览合同与测试意图到正式表单；`research/r51` 独立预览站不是正式产品，不整体接入。|

#92 是研究路线与质量边界，不是平台实现。#99 的租约恢复输入归 07B，#100 的 batch 1/4/8 评测输入归 08A。#101/#103 的开放清单不替代 R6 Task Issue。#94–#96 的结论仅作为 #97 历史证据，不能替代当前 SHA 的验证。

## #93 → #97 文件迁移表

Git 实测序列：`b6284cb → 7d6f68a (#93) → 2e89be3 → 62a2f60 (#97)`。相对 b6284cb 的精确写集为：

|路径|集成处理|
|---|---|
|`src/xmodel_ext/workflow/hymt.py`|06C 核心输入；审七投影、双向掩码、方向权重、warmup/cosine、采样游标、FP16 LoRA/NF4 QLoRA、J 热启和恢复。必须接 R6 EffectiveConfig 与正式执行 DAG。|
|`workflow/df13_cuda.py`, `df13_arms.py`, `df13_evaluate.py`, `gpu_slot.py`|分别由 07A/07B/06C/08A 吸收；保留原生回执和资源互斥，不直接信任旧 lease。|
|`adapters/training/*`, `pyproject.toml`|沿用既有适配器边界并补受控依赖；禁止 API 进程加载模型。|
|`workflow/service.py`, `api/__init__.py`|只取明确的受控路由，由协调者串行合入 R6 服务；避免覆盖 05C/06A 新合同。|
|`apps/web/src/HyMTPanel.tsx`, `RunWorkbench.tsx`, `ToolWorkspace.tsx`, `api.ts`|迁移有效交互到正式模型/计划页；不复刻独立面板或覆盖 R6 路由。|
|`docs/operations/hymt.md`|作为操作输入，运行命令和资格状态须随 R6 实测更新。|
|`scripts/hymt_smoke.py`|只作历史 smoke 输入；真实 R6 训练必须从平台计划与适配器启动。|
|`tests/workflow/test_hymt.py`, `test_r45_df13_native.py`, `tests/api/test_r45_workbench_api.py`|保留有效正反例并补 R6 合同；不得用 mock 代替双模型实步。|
|`tests/ui/integration/r451-*`, `r45_t05b_browser_smoke.mjs`|迁移参数消费和轮询停止用例到统一 Web 测试；保留旧深链。|

## #105 独立预览迁移

精确写集为 `.woodpecker.yml`、`docs/implementation/0.1.0/R5.1.md`、`research/r51/{check_browser.py,index.html,preview.py}`、`src/xmodel_ext/adapters/training_preview.py`、`tests/workflow/test_r51_preview.py`。

04B 只吸收多后端 EffectiveConfig、默认/预设/覆盖来源、未消费参数拒绝和 seed=0 等合同。研究预览 HTML/脚本不进入生产；Woodpecker 在正式 CI 范围确定后单独核对。所有预览参数仍需后端消费证明，HF/TRL 不得静默降级，SM70 不得宣称 BF16。

## 既有等价实现与冲突

- **身份/类型/准入**：`contracts/identity.py`、`recipe.py`、`studio.py` 与 Dataset typed registry 已存在，R6 新增引用必须复用 `canonical`/`digest` 和项目边界，不另造摘要算法。
- **持久化/恢复**：`workflow/state.py` 已有事务 lease、checkpoint manifest、原子目录发布、run/retry/resume；01B/06A/07B 以侧表和代际扩展，禁止删除旧库回退。
- **数据**：`data/registry.py`、`typed_registry.py`、`translation_corpus.py`、`processing/` 已有角色、方向和质量合同；03A–03D 扩展而非另建平行数据仓。
- **训练/评价/归档**：`adapters/training`、`evaluation`、`models/registry` 与 R4.5 archive/reload 已有有效实现；06C/08A/08B 先复用再补 Hy-MT 特殊边界。
- **前端**：现有 React/Ant Design 是正式应用。01C 起接入固定 de-ui 快照并统一首页、五入口、Chat、列表、DAG 和详情；不接入 Tally 服务、数据库或业务包。
- **冲突控制**：共享 `state.py`、`service.py`、API、App/ToolWorkspace/RunWorkbench 由集成者串行修改。开放 PR 不直接 merge/rebase 覆盖 R6。

## 迁移与回退

1. 对旧 SQLite 做只读快照和行数/摘要清单；侧表迁移在事务中执行，双次打开必须幂等。旧 ID 和不可识别字段保留为 UNKNOWN。
2. 新产物使用独立目录和不可变 revision；旧读路径保留。迁移失败回滚事务，并用旧程序重开备份验证，不删除用户库。
3. 回退时切回旧读路径，核对旧行数与摘要未变；新增产物单独保留，不覆盖原模型。
4. 每个开放来源只迁移列明文件；来源 HEAD 漂移时重新审 diff。研究队列、LR2 暂停和远程运行状态以运行侧为准，不由迁移脚本恢复。
5. de-ui/de-exchange 使用固定 commit/tree 与逐文件 SHA-256 的离线快照；上游 npm 未发布且 license 未声明，不伪装成 registry 包或公开分发许可。

## 基线实测与未证明项

- 规划检查：34 任务、69 边、34 L3 卡、12 R41 节点、4 边界和 2 汇合 PASS。
- Windows Python 3.13.12 隔离环境，torch 2.10.0+cpu：完整发现 80 文件/573 测试，实际运行 573，566 通过、7 errors、0 failures，419.834s。
- 其中 3 个错误是从非仓库根执行导致的 `docs/evidence` 相对路径缺失；从仓库根重跑相关合同测试共 15 个全部 PASS。其余 4 个错误为当前 torch 仅暴露 `onednn`，旧量化实现只接受 `x86`，涉及 advanced QAT、dynamic PTQ、mixed calibration 和 native asset registry。这些是后续 08B 必须修复并实测的既有兼容缺陷，不是全绿基线。
- 上述 Windows 结果与 R4.5/PR97 的 Linux 历史结果属于不同 Validation Tuple，不能互相覆盖或外推。R6 浏览器、Drive、1.8B/7B/J 实步、模型质量、移动端可用性和发布资格均为 NOT_RUN。
