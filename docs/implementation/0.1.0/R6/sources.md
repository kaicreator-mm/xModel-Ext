# R6 核对基线 · 2026-12-26

版本分支 version/v0.1.0 @ b6284cb2f256845c89157672deaf5297f89455cb。下列 PR 核对时均开放。实施以实际合入树为准。

- [#93](https://github.com/kaicreator-mm/xModel-Ext/pull/93) @ 7d6f68a6a03da55da89f65a902b34f646360d4e6
- [#97](https://github.com/kaicreator-mm/xModel-Ext/pull/97) @ 62a2f60ea854b2b6929bfba41f72418d58a14b1f
- [#98](https://github.com/kaicreator-mm/xModel-Ext/pull/98) @ 636c8cc73b3aeca5685e664d56729c07ca3f6573
- [#102](https://github.com/kaicreator-mm/xModel-Ext/pull/102) @ 1d97090ca491add39b5489bb6e8f3a2a8aa99972
- [#104](https://github.com/kaicreator-mm/xModel-Ext/pull/104) @ 893e3f88085fa8cdd45cc47e070bcea706508cb7
- [#105](https://github.com/kaicreator-mm/xModel-Ext/pull/105) @ a96487f53123ff99b6a3a7227f1cd484af5238ab

## 采用决定与未知项

- #88 的 version 代码含 RecipeDefinition、ApplicationService、StateStore、RunWorkbench、Dataset Factory、directional 和 six_direction 等路径。沿用身份、类型、准入、状态、评测与归档。旧视图存在不表示正式训练路径已验证。
- #93 与基于它的 #97 作为一个差异集。#97 的 Builder 回执提供 1.8B 原生模板、CUDA 进程边界和参数消费证据。不得在 #97 之后用 #93 覆盖。核查 #94–96 及相关测试。旧结果不外推到 7B 或当前集成树。#99 资源恢复归 07B，#100 批量评测归 08A。
- #101/#102 的 R5.1–5.9 分别映射至 04B、06C、06D、03C/06D、06F、08B、07C、条件研究、10B。#105 是独立预览，迁入生产表单需要新的端到端证据。GRPO 奖励可信度、QAT 与扩展后端保留研究条件，不因 R6 自动启动。#92 的独立质量结论另验。
- #98 和 #103/#104 用于识别 J、对照及研究约束。计划文件只作输入参考，采用本目录 r41.json 的显式汇合测试。运行中的研究队列拥有独立状态，计划不得覆盖它。
- [Tally R8.1](https://github.com/kaicreator-mm/tally/issues/780) @ d1b8a9f7dd387fc7bfbaf1645c52f70ab8e5b00b。借鉴列表、草案、工作接续、下一步动作。[R8.2](https://github.com/kaicreator-mm/tally/issues/781) 为交接参考，独立推进。不要依赖 Tally 服务、数据库或业务包。
- [de-ui R3 合同](https://github.com/kaicreator-mm/domain-elements/blob/b0a047437a0cc9efb9d621861cffa2593d8a2e81/packages/ui/SKILL.md) 提供 mountList、mountChat、mountDag，分别负责本地表格、消息呈现及图选择。宿主拥有分页请求、会话、编辑与执行。先用固定版本工作区包或可核验离线包，核包名、许可、导出、哈希与锁文件。不能直接将源码指定为已发布版本。
- [de-exchange R4](https://github.com/kaicreator-mm/domain-elements/blob/eb6610ed0610a1f6faf5e6b8c85e3e66b8c53747/packages/exchange/index.mjs) 可见 rclone 规划、解析和执行适配接口。先验实际导出与依赖，清单或其他未交付能力由宿主适配，使用真实 Drive 需单独证明。上游推进无需等待，替换固定版本前重跑合同测试。禁止跨仓直接写入。
