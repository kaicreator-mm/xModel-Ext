# R6 09B 独立审查 FAIL（P1=10 / P2=10）修复与验证证据（C1 精确提交核验）

> **第三轮复审后状态（历史文档标注）**：本文件记录的是第一轮修复提交 C1=`799072b` / C2=`30f1e1d` 时的实现与证据。第二轮独立复审（`CHANGES_REQUIRED`，P0=0/P1=2/P2=6）指出的问题已在第三轮**未提交工作区修改**中继续修复（按协调者指示 Builder 本轮不执行 git commit/push）。第三轮后的权威语义与验证结果请以 **`docs/evidence/r6/09B-r3-review-fix-evidence.md`** 为准：特别是 `advice_digest` 已恢复 L2 排除 `evaluated_at`/`age_seconds`（不再是下文历史段落所述的全正文摘要）、领域默认严格不降级、拒绝改为先写账本后投影 Chat、Chat `refs` 改为 `template`/`plan`/`objective`/`environment`、测试断言修改情况按下方准确说明而非笼统“未删改断言”。


> **性质声明**：本文档为 **Builder 修复与自测证据**，**不构成也不宣称独立 Review PASS**。09B 的 DAG 策略为 `review: required`，必须在新精确 PR HEAD 上由独立上下文重新复审判定。修复与证据提交均为普通追加提交（fast-forward），**未强推、未改写任何历史**。

## 1. 精确提交与 git 远端核验

| 项 | 值 |
|---|---|
| 审查失败对象 | `11a085d048d22a7a91ca2b64517702d8cb74c605`（FAIL 记录提交 `59e0f6b`） |
| 修复基线 | `350ed8b0b768f93a3f4c3b5ae6a7b8f07063ac5c`（C1 提交时 GitHub 远端 `task/i106-r6-local` 精确尖端） |
| **修复提交 C1** | **`799072b528db89327afda98552667581c833309c`**（message: `fix(r6): remediate 09B review P1/P2 and wire create_app/App.tsx entry`） |
| C1 父提交 | `350ed8b0b768f93a3f4c3b5ae6a7b8f07063ac5c`（纯 fast-forward） |
| C1 文件范围 | **仅 16 个 09B 文件**（15 个专属文件 + 授权的共享集成点 `src/xmodel_ext/api/__init__.py` 与 `apps/web/src/App.tsx`；`App.tsx` 在 C1 中**仅 2 行改动**——1 行 import 与 1 行 `templates` 分支挂载） |
| C1 推送状态 | **已推送到 GitHub 并核验远端 SHA**：`git push origin HEAD:refs/heads/task/i106-r6-local` → `350ed8b..799072b`；随后 `git ls-remote https://github.com/kaicreator-mm/xModel-Ext.git refs/heads/task/i106-r6-local` 返回 `799072b528db89327afda98552667581c833309c`，与本地 C1 完全一致（GitHub 访问按 AGENTS.md 走命令级 `-c http.proxy=http://127.0.0.1:10808`，未改全局 git 配置）。 |
| 证据提交 C2 | 本文件、`09B-browser-report.json`、10 张归档 PNG、`09B-retrieval-template-extraction.md` 勘误随紧随其后的**纯 `docs/evidence/r6/` 证据提交 C2** 入库（C2 自身 SHA 无法写入自身内容，精确 C2 SHA 与 `ls-remote` 核验输出见最终交付报告与 `git log`）。**C2 相对 C1 零源码/测试差异**（可用 `git diff 799072b528db89327afda98552667581c833309c <C2> -- ':!docs/evidence/r6'` 验证为空），故 C2 的代码树与本文所有在 C1 上执行的验证逐字节一致。 |
| 并行 agent 保护 | 提交时 09C agent 在同一共享工作区有未提交修改（含 `App.tsx` 中 09C 的 `objState`/`canonicalizeRouteUrl` 等改动及 `apps/web/src/home/*`）。C1 使用精确 index 写入（HEAD 版 `App.tsx` 仅替换上述 2 行），**未把 09C 未提交内容带入 C1，也未改动磁盘上 09C 的工作文件**（提交前后工作区 `App.tsx` SHA-256 校验一致）。 |

## 2. P1（10 项）逐项修复映射

| 编号 | 审查问题 | 修复要点 | 代码位置 | 固化回归测试 / 探针 |
|---|---|---|---|---|
| P1-1 | camelCase/数组/自由文本凭据与 `sample` 脱敏绕过，`unbound_fields` 漏字段 | camelCase 键名拆分（`accessToken`/`clientSecret`/`hfToken`/`secretKey`/`privateKey`）；`credential` 归 secret（不误伤 `max_tokens`）；`_SAMPLE_KEYS` 含 `sample`；数组元素逐项查路径与内联密钥并回填父键到 `unbound`；自由文本补 `token=`/`client_secret=`/`secret_key=` 等正则；部分删除的 `mix` 记入 `unbound_fields` | `src/xmodel_ext/contracts/advisor_r6.py`（`_norm_key_name`/`_key_category`/`_walk_redact`/`_SAMPLE_KEYS`） | `test_redaction_camelcase_list_sample_rel_and_binding_unbound`；`probe_pure` `template_redaction_catches_camelcase_list_and_sample_secrets` SAFE（12 个泄露串 0 泄露，`unbound_fields` 含 `mix`） |
| P1-2 | 非 FRESH 硬件也晋级、`status=UNKNOWN` 快照判 FRESH、HTTP `now` 可回拨 TTL | `positive_fresh` 严格要求 `freshness.state == "FRESH"`（`status=="OBSERVED"`、非 `UNKNOWN`、有 `sampled_at` 与有限 `now`、未超 TTL）；`now=None` 纯入口直接非 FRESH；HTTP `/advice`、`/chat` 弹出客户端 `now` 并返回 `client_now_ignored` 标记；UNKNOWN/STALE 正向事实 `usable_for_support=false` | `advisor_r6.py` `hardware_freshness` 与晋级池；`src/xmodel_ext/workflow/experience_advisor.py` `_post_advice_http` | `test_only_fresh_promotes_and_now_none_never_fresh`、`test_http_now_spoof_ignored_and_stale_default`；`probe_service` #1 `http_now_override_must_not_defeat_stale_ttl` SAFE；浏览器断言 `dirty_run`（UNKNOWN 硬件）不进 `positive_refs`/`source_run_ids` |
| P1-3 | objective 默认不约束检索，“无相似项”不触发；08A 空 `model_hay` fail-open | `retrieve_facts` 将目标 `model/language/domain/hardware/deployment` 转为约束经 `_filter_exclusions` 过滤；显式 `filters` 严格生效；目标领域严格匹配为 0 且未显式给 `filters.domain` 时启用**明示领域降级层**（`domain_fallback=true`、`OBJECTIVE_DOMAIN_FALLBACK`、通知明示「领域降级」，其余模型/语言/硬件/部署轴仍强制约束）；08A `if mfilter and not any(...)` 空 `model_hay` 不匹配 | `advisor_r6.py` `retrieve_facts`（`relax_objective_domain`/`_objective_constraint_filters`）与 `advise_from_objective_facts` | `test_objective_default_constraints_and_domain_disclosure`；`probe_pure` 目标不匹配负例与 `probe_service` 领域测试双双 SAFE |
| P1-4 | 反例未对齐硬件/协议且字段级扩散 | `_same_condition_for` 核对 `task_id`、模型集合交集、GPU 名/`resource_kind`、非空 `protocol_digest`、预算签名（`max_steps/token_budget/max_tokens/batch_size`）；仅**同取值且同条件且 FRESH** 负例阻断该取值（`n_same`/`blocks_same_value_support`），按 `vk` 独立计算，无字段级扩散；`context_match` 分三类精确标注 | `advisor_r6.py` `_same_condition_for`/`_budget_sig` 与候选循环 | `test_counterexample_scope_by_value_and_conditions`；`probe_pure` #4 系列 SAFE；浏览器新增同条件 FRESH 负例触发 `CONTRADICTED_EVIDENCE` |
| P1-5 | 候选混入 `*_digest`/`scope` 内部键、跨任务混池、`seed_count=0` | `_is_internal_param_key` 排除 `graph_digest`/`plan_digest`/`*_digest`/`scope`/`digest`；分组按 `(task_id, p)`，`assess_key` 跨任务带 `task_id.` 前缀，`suggestion_key = "param:{task_id}:{param}={value}"`，建议带 `task_id`/`task_overrides`/`overrides`（仅参数本身）；`seed` 从 `_CONTEXT_PARAM_KEYS` 移除（保留在 `candidate_parameters` 但不作建议目标），按 `sources` 中 `type(seed) is int` 计算 `seed_count`/`seeds` | `advisor_r6.py` `_is_internal_param_key`/`_is_suggest_target_key`/`_param_scalars` | `test_internal_keys_task_grouping_seed_count_and_noop_unchanged`；`probe_pure` #5 SAFE |
| P1-6 | Chat `refs` 含不存在模板版本，保存的 `template_ref` 漏入 refs | 服务层 `_resolvable_revision_refs` 只保留 `kind ∈ {template, method, preset}` 且 `RevisionStore.get` 成功且 `digest` 一致的引用；`proposal.revision_refs` 与 `refs` 一致；`draft_from_run` 保存成功后把真实 `template_ref` 放首位并写入 refs | `experience_advisor.py` `_resolvable_revision_refs`、`advice_with_chat`、`draft_from_run` | API `_assert_chat_refs_resolvable`、TS C1 HTTP GET 逐 ref 校验 `digest` 一致、浏览器逐 ref `GET` 200 + `digest` 相等 + `template_ref` 在 refs 中 |
| P1-7 | Chat 崩溃后 pending 占位永久跳过 provider，丢正反例与 proposal | `_post_chat_recoverable` 检测 `chat_requests.response_json IS NULL` 的 pending 占位行时，用确定性算出的原 `proposal` 调用 `ChatStore._finish` 原子完成（`response_json IS NULL` 条件更新 payload_digest 防并发错配），重跑 provider 恢复原 proposal | `experience_advisor.py` `_post_chat_recoverable` | `test_chat_crash_pending_recovers_after_full_app_restart`；`probe_service` #7 `interrupted_chat_summary_recovers_after_restart` 与 #8 `ui_default_request_key_recovers_after_crash_restart` 均 SAFE（`recovered_draft_rev=2`、`source=DETERMINISTIC_ADVISOR`、`has_positive_examples=true`、第三次重试同 rev） |
| P1-8 | template 保存与 Chat 非原子、固定 key 重试先加版本再 409 | `extraction_requests` 表（只增不改）先查已完成结果直接回放（零副作用）；恢复仅用预留 `target_revision`/`expected_revision`；`template_save` 前预检 `session_id` 格式、会话 intent 一致性、模板 `valid`、Chat payload_digest 冲突；新请求预留版本且固定 `chat_request_key` 幂等 | `experience_advisor.py` `draft_from_run` 与 `extraction_requests` DDL | `probe_service` #9/#10/#11 全部 SAFE（`persisted_template_revision_despite_error: null` ×2；`first_tpl_rev=1, template_rev_after_retry=1, second_error=null`；HTTP 两次均 200） |
| P1-9 | 拒绝重算 `after` 丢 `baseline/current/include_evaluations` 开关 | `advice` body 记录 `baseline_parameters_input`、`current_parameters_input`、`include_evaluations`、`require_semantic_complete`；`reject_advice` 重算 `after` 时逐项从 `before` 透传并保持原 `evaluated_at` 评估时点 | `advisor_r6.py` body 字段；`experience_advisor.py` `reject_advice` `_compute_advice` 调用 | `probe_service` #2 `reject_after_preserves_before_baseline_and_current` SAFE；浏览器断言 `after` 与 `before` 四个输入/开关逐项相等 |
| P1-10 | `create_app` 404、正式页面未渲染组件 | `src/xmodel_ext/api/__init__.py` `create_app` 在 `return app` 前内建 `include_router`；`App.tsx` `templates` 路由并列渲染 `ExperienceAdvisorPanel`（09C `TemplateDesignerPanel`/`ToolWorkspace` 与 `home`/`legacy` 未改动） | `src/xmodel_ext/api/__init__.py:1608`、`apps/web/src/App.tsx` | API 测试与 TS live server 均用 stock `create_app(svc)` 零手动 `include_router`；浏览器验证 `create_app_builtin_advisor_router_verified=true` 并在 `#/projects/<pid>/templates` 完整驱动正式 `App.tsx` |

## 3. P2（10 项）逐项修复映射

| 编号 | 审查问题 | 修复要点 | 回归验证 |
|---|---|---|---|
| P2-1 | 拒绝 scope 跨模型/硬件扩散、接受自算摘要未签发 `before` | `rejection_scope_digest` 的 `objective_core` 纳入 `model` 与 `hardware`；拒绝必须先命中服务端不可变 `advice_snapshots` 中已签发 `target_dg`（否则 404 `ADVICE_NOT_ISSUED`），提供 `advice` 时先验全正文 `verify_advice_digest`；未签发自算 hash 的伪造 body 同样 404 | `test_rejection_scope_model_and_hardware_isolation_and_counts`、`test_reject_unissued_rejected_scope_isolated_and_chat_synced`（自算有效 digest 的伪造 body → 404 且账本行数不变）；`probe_service` #3（修正测试脚本缺少 try/except 后）SAFE |
| P2-2 | `changes_current=false` 仍 `SUGGESTED` 且覆盖 `row["value"]` | `clean_value` 且 `changes_current=false` 只进 `noop_pool` → `state="UNCHANGED"`、`keep_preset=true`、`VALUE_ALREADY_CURRENT`；所有状态 `row["value"] = cur_v`（当前值），建议值放 `suggested_value` | `test_internal_keys_task_grouping_seed_count_and_noop_unchanged` |
| P2-3 | 拒绝不同步 Chat、UI 混显旧 Chat、client 缺 `current_parameters` | `reject_advice` 在落账本前经 `_post_chat_recoverable` 向同步会话写入拒绝后 `after` 的建议内容与正反例（幂等键 `rejchat-<decision_id[:32]>`，带 `last_rejection_decision_id`），响应返回 `chat`/`chat_session_id`；UI `handleReject` 传 `session_id` 并用 `res.chat` 更新 `adviceEnv`；`AdviceRequestInput` 增 `current_parameters?`，`RejectRequestInput` 增 `session_id?` | TS C1 live 断言 `res.chat.revision > before`、`last_rejection_decision_id` 一致、`ChatStore.current_draft` 同步；浏览器断言 UI 聊天含拒绝生效文本且服务端 ChatStore revision 同步 |
| P2-4 | `run_contexts` 顺序敏感、`in_scope_fact_count` 不一致 | `_dag_runs_readonly` 加 `ORDER BY run_id`；`run_contexts` 按排序后的 key 遍历、`revision_refs` 去重后按 key 排序再截断；`in_scope_fact_count` 在统一过滤循环内按 `in_plan` 精确累加 | `test_run_contexts_insertion_order_invariance`、既有 facts 乱序 `advice_digest` 一致测试、`in_scope_fact_count` 计数一致性断言 |
| P2-5 | 08A `decision_digest` 可省、DB 列与内层 `project_id` 未核、refs 缺 `project_id` | 纯函数强制 `dd` 为 hex64 且等于 `digest(dec minus decision_digest)`（缺失 `DECISION_DIGEST_MISSING`/不符 `DECISION_DIGEST_MISMATCH`）；要求 `ev.project_id` 非空及内层 `sc.project_id`/`model_ref.project_id`/`dec.project_id` 归属一致；`_normalize_rejections` 强制 `rpid`；服务 `_evaluations_readonly` 同取 `result_json, decision_digest, project_id` 交叉比对（不符 409 `EVALUATION_LEDGER_INTEGRITY_ERROR`）；`scorecard`/`decision`/`run_experience` refs 均带 `project_id` | `test_08a_decision_digest_project_and_model_hay_and_refs`（含 `EVALUATION_PROJECT_MISSING`/`REJECTION_PROJECT_MISSING`/`DECISION_DIGEST_MISSING`/`DECISION_DIGEST_MISMATCH` 负例） |
| P2-6 | TS 解析器放过嵌套权限/采纳/跨项目，UI 标签硬编码，顶层 `real_llm` 未核 | `assertNonExecuting` 递归检查禁止布尔标志、非 `NOT_DETERMINED` 的字符串 `adoption`、任意嵌套 `project_id` 必须等于期望 pid；各解析器显式要求顶层 `project_id` 为非空字符串（否则统一机器码 `MISSING_PROJECT_ID`），`before`/`after`/`chat.draft` 也按顶层 pid 校验；`parseAdvice` 强制 `raw.adoption === "NOT_DETERMINED"` 与 `raw.real_llm === "NOT_RUN"`；UI 标签改为由 `advice.adoption` / `advice.real_llm` 渲染 | TS `A3`/`A4`（缺失 `project_id` 机器码 `MISSING_PROJECT_ID`、嵌套 `auto_promote`/`adoption`/跨项目、顶层 `adoption="ADOPTED"`/`real_llm` 篡改正向拒绝） |
| P2-7 | 项目切换残留 plan/run/filters/viewScope | 纯函数 `projectScopedResetSnapshot` 完整重置全部过滤/目标/plan/run/advice/reject/extract/designer/decisions 状态并重置 `adviceSessionId`；切换时递增 `epochRef`/`searchSeqRef`、中止并清空在途 `AbortController`、释放 `busyRef`；异步回写经 `projectRef.current === pid` 守卫；`extractRunId` 不保留旧项目 run id | TS `A5` 快照测试；真实 `App.tsx` 浏览器 `project-switch-resets-stale-plan-run-filters-advice-and-extract`（1280 与 390 均实测写入脏 filter/plan/run 后经顶部 `当前项目` Select 双向切换验证全清零） |
| P2-8 | `TemplateDesigner.initialSessionId` 旧引用与并发竞态、强制覆盖 dirty | 串行化桥 effect：仅 `[controller]` 变化时 `dispose`；`planTemplateSessionBridge` 区分 `project_init`（允许 reset + `force`）与 `session_change`（`force = !localDirty`）；`setSessionId`/`refresh` 进入单一 `sessionQueueRef` 队列并以 `bridgeTokenRef` 丢弃过期步骤；恢复 `prevControlledTab` effect；`loadChat` 校验 `op.isLatest()` 且 `sessionId` 未变 | TS `A5` 桥决策纯测试、`B3` 乱序响应丢弃与 dirty 非 force 不覆盖测试；`tsc` 0 错 |
| P2-9 | 浏览器 refresh/键盘/390 文本断言过弱；Alert `action` 挤压成 1 字竖条；`./`/`../`、`model_id`/`protocol_digest` 未去、`base_template` 未用 | 浏览器升级 v2（真实 `App.tsx` 生产包 + stock `create_app`）：每次布局检查额外断言可见 Alert 文本宽度 `>=160px`、叶子文本节点在视口内（共 22 次布局检查全过）；刷新后同时断言服务端 ChatStore 仍为拒绝后 draft 且新 UI 建议仍抑制被拒项；键盘检查遍历面板全部可见按钮与 14 次 Tab 焦点计算 accName 非空；Alert 按钮移入 `description`，`.ant-tag` 允许换行；`./`/`../` 路径脱敏；节点 `model_id`/`*_digest` 与顶层 `protocol` 去绑定，`base_template` 的 `slots`/`notes` 实际使用（`notes` 先脱敏） | `test_redaction_camelcase_list_sample_rel_and_binding_unbound`；浏览器 64/64（1280: 32/32，390: 32/32），`minAlertTextWidth` 实测值记录在各 layout 检查 detail |
| P2-10 | 证据 commit 状态矛盾、截图为 `_tmp` 绝对路径 | 浏览器报告 `schema=v2`：`screenshots` 仅列仓库相对 POSIX 路径（`docs/evidence/r6/...`），附 `archived_screenshots`（SHA-256）与 `screenshots_work_temp`；`git` 记录运行时真实 `head_sha`/`origin_task_sha`/排除证据目录的脏状态；`boundaries` 动态计算 git 值，无 `NOT_RUN（按任务要求未提交）` 硬编码；`09B-retrieval-template-extraction.md` 添加显式勘误 | 本文件 §1 与 §5；`09B-browser-report.json` 的 `git` 与 `screenshots`/`archived_screenshots` 字段 |

## 4. 在精确 C1 提交上的隔离工位验证（全部实测）

为排除共享工作区中 09C 未提交改动的影响，用 `git worktree add --detach D:/xDev/_tmp/xModel-Ext-i106-r6-k3/09b-c1-verify-tree 799072b528db89327afda98552667581c833309c` 检出 **精确 C1 提交**（`node_modules` 仅以目录 junction 指向现有只读依赖缓存，未安装任何包、未修改锁文件）执行以下验证：

| 验证项 | 命令 / 方式 | 实测结果 |
|---|---|---|
| 导入来源核验 | `xmodel_ext.__file__` 断言 | `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-c1-verify-tree\src\xmodel_ext\__init__.py`（确认加载 C1 源码） |
| **09B Python 合计**（原 25） | `tests.contracts.test_r6_experience_advisor`（30）+ `tests.api.test_r6_experience_advisor_api`（7） | **37/37 PASS**（包含于下条合并运行中） |
| **6 模块 Python 合并回归**（原 124） | `unittest` 6 模块（`test_r6_experience_advisor`、`test_r6_experience_advisor_api`、`test_r45_advisor`、`test_r6_experience_ledger`、`test_r6_chat`、`test_r6_independent_eval`；cwd 为 C1，`PYTHONPATH=<C1>/src;<C1>`） | **`Ran 136 tests in 72.904s OK`，rc=0（136/136 PASS）**。非 09B 的 T06B 23 + 邻域 76 = 99 项原封不动全绿；09B 由 25 净增 12 项至 37（纯合同 21→30，API 4→7），合并总数 124→136；断言与 fixture 修改如实说明（未删除任何测试用例，且新增负例，但未做到‘所有旧断言逐字未改’）：① 旧 fixture 由无快照 UNKNOWN 硬件改为显式 FRESH 07A 快照 + 目标匹配，模板 preset 默认改为 0.0005、运行 override 0.002 以保持 changes_current；② 旧断言 `assertEqual(a1['advice_digest'], a_diff_clock['advice_digest'])` 在 C1 曾被改为 `assertNotEqual` 并加 `assertFalse(verify_advice_digest(tamper_eval_at))`——该改动在第三轮已按 L2 恢复为 `assertEqual` 并对墙钟字段单独测 `verify_advice_digest` 为 True、语义篡改字段为 False；③ 旧测试查找 `parameter_assessments['learning_rate']` 在第三轮改为按 `field=='learning_rate'` 查找（因键名改为稳定 `task_id.param`）；④ 旧 `unbound_fields` 含 `model_id` 的断言在第三轮改为断言 `model_id`/`command`/`sample_text` 不在 `unbound_fields`；⑤ 旧跨域 `domain_fallback` 自动降级断言在第三轮改为默认 `NO_SIMILAR_EVIDENCE` 与显式 opt-in 仅假设断言。旧测试函数无一删除（纯合同测试函数数 21→35，API 4→13） |
| `tsc` | `apps/web`: `pnpm exec tsc --noEmit` | **rc=0，0 错误** |
| **09B TS / SSR / live TCP** | `apps/web`: `pnpm exec tsx --test ../../tests/ui/integration/r6-experience-advisor.test.tsx`（`PYTHON` 指向主工作区 `.venv` Python） | **13/13 PASS，0 fail**（含 live TCP 全部 4 子项） |
| **全量前端 `npm test`** | `apps/web`: `npm test` | **`tests 288, pass 288, fail 0`，rc=0** |
| **`probe_pure.py`** | ① 原文件未改动直接在主工作区运行；② 在 C1 隔离树运行（仅内存中把脚本常量 `ROOT` 路径指向 C1，其余源码逐字节不变） | 两者均为 **`PURE_SUMMARY` `total=12, secure_pass=12, bugs_reproduced=0, bug_names=[]`，rc=0** |
| **`probe_service.py`（原文件逐字运行）** | 原文件未改动直接运行（及 `ROOT` 指向 C1 版本） | #1 `http_now_override_must_not_defeat_stale_ttl` **SAFE**、#2 `reject_after_preserves_before_baseline_and_current` **SAFE**，随后在脚本第 146 行（用例 #3）未捕获抛出 `ExperienceAdvisorError(404, code="ADVICE_NOT_ISSUED")` 退出 rc=1。**原因见下方专项说明（审查脚本自身测试桩缺陷，非安全门禁未生效）** |
| **`probe_service`（仅 #3 加 try/except 的 harness 副本）** | 复制件仅将 #3 未捕获调用包入 `try/except`，抛错时断言 `exc.code == "ADVICE_NOT_ISSUED"`，其余 10 项与断言一字未改（见统一 diff） | **`SERVICE_SUMMARY` `total=11, secure_pass=11, bugs_reproduced=0, bug_names=[]`，11/11 SAFE，rc=0** |
| **真实 Chromium 1280 / 390（正式 `App.tsx`）** | 在 C1 树运行 `r6_09b_browser.py`（真实 `vite build` 到临时 `app-dist`；stock `create_app(svc)` 零手动 `include_router`；访问 `#/projects/<pid>/templates`） | **`status=PASS`，1280×900 32/32 + 390×844 32/32 = 64/64 检查 PASS，rc=0**；`create_app_builtin_advisor_router_verified=true`、`mock_routes_used=false`、`playwright_route_calls=0`、`environment_probe_calls=0`、`http_5xx_responses=[]`、`page_errors=[]` |

### 关于 `probe_service.py` 原脚本在第 146 行中断的诚实说明

审查脚本 `D:\xDev\_tmp\09b-independent-review\scripts\probe_service.py` 的用例 #3（第 146–153 行）原文为：

```python
    rej_f = adv_svc.reject_advice(
        pid, advice=forged, suggestion_key="param:learning_rate=99.9",
        reason="forged unissued before", confirmed=True, request_key="rej-forged-probe",
    )
    rec("reject_must_require_server_issued_snapshot_for_advice_digest",
        False, {...})
```

其用例名正是 `reject_must_require_server_issued_snapshot_for_advice_digest`，**意图断言「必须拒绝未签发 before」**（断言条件写成了字面量 `False`，即只要上一行不抛异常就记 BUG 复现）；但作者遗漏了与其他负例一致的 `try/except` 包装。因此当修复正确抛出 `ExperienceAdvisorError(code="ADVICE_NOT_ISSUED", status=404)` 时，异常未被捕获，脚本在第 146 行终止，导致后面 #4–#11 在逐字运行中没有机会打印。**未修改审查者目录下的任何文件**（`D:\xDev\_tmp\09b-independent-review\` 零改动），而是：

1. 逐字运行原脚本并保存完整日志（`_tmp` 下 `09b-probe_service-orig-final.log` 与 `09b-c1-probe_service-orig-root-c1.log`），证明 #1、#2 已 SAFE 且 #3 确实抛出预期 `ADVICE_NOT_ISSUED`；
2. 另外生成明确标注的副本，**只对 #3 包一层 `try/except`**（若未来不抛错仍记 `rec(..., False, ...)` 判为不安全），完整统一 diff 如下，在副本上跑完 #4–#11 得到 11/11 SAFE：

```diff
--- probe_service.py (original reviewer file)
+++ 09b-probe_service_harness_fixed.py (try/except harness only)
@@ -143,14 +143,19 @@
     forged["suggestions"] = [fake_s]
     forged.pop("advice_digest", None)
     forged["advice_digest"] = _advice_digest_of(forged)
-    rej_f = adv_svc.reject_advice(
-        pid, advice=forged, suggestion_key="param:learning_rate=99.9",
-        reason="forged unissued before", confirmed=True, request_key="rej-forged-probe",
-    )
-    rec("reject_must_require_server_issued_snapshot_for_advice_digest",
-        False, {"accepted_unissued_advice": True, "decision_id": rej_f["decision"]["decision_id"],
+    try:
+        rej_f = adv_svc.reject_advice(
+            pid, advice=forged, suggestion_key="param:learning_rate=99.9",
+            reason="forged unissued before", confirmed=True, request_key="rej-forged-probe",
+        )
+        rec("reject_must_require_server_issued_snapshot_for_advice_digest",
+            False, {"accepted_unissued_advice": True, "decision_id": rej_f["decision"]["decision_id"],
                 "suppressed_keys_stored": rej_f["decision"]["suppressed_keys"],
                 "forged_digest_verifies": verify_advice_digest(forged)})
+    except Exception as exc:
+        rec("reject_must_require_server_issued_snapshot_for_advice_digest",
+            getattr(exc, "code", "") == "ADVICE_NOT_ISSUED",
+            {"raised": type(exc).__name__, "code": getattr(exc, "code", "")})
```

## 5. 归档截图（仓库相对路径索引 + SHA-256）

以下 PNG 均由 **C1 精确提交上的真实 `App.tsx` 生产包 + stock `create_app`** 本次运行生成，覆盖 Phase 1 旧图，已核验文件字节与报告内 `sha256` 一致：

| 宽度 | 仓库相对路径 | SHA-256 |
|---|---|---|

| 1280 | `docs/evidence/r6/09B-advice-suggested-1280.png` | `f8898e1932aa4011cf94481d130e86e5ee3c2a06d26a2da3c3eb3870fdaf823b` |
| 1280 | `docs/evidence/r6/09B-reject-diff-1280.png` | `0a5526161f321de6171fea25a92baee586727d89831a9f32aa7c288cbf97a3f1` |
| 1280 | `docs/evidence/r6/09B-contradiction-1280.png` | `dc4bfd955e51747195b3ecd273b9e616c7d59b6856d075d0d719e401b21e8998` |
| 1280 | `docs/evidence/r6/09B-extract-template-1280.png` | `51e36c56b775b95f3485108d02a95a1c190e0fadcce310c7e3fb82671f0dc6ad` |
| 1280 | `docs/evidence/r6/09B-designer-opened-1280.png` | `3d1b3fa2e6cf7b4918c1d19185bca315a88140a8f0fd893d86d8d9a6f9e70f4e` |
| 390 | `docs/evidence/r6/09B-advice-suggested-390.png` | `b51f5577f14cd8cdc084e7e5526cdf78779e2f2386a05768fc90fa209879a5e5` |
| 390 | `docs/evidence/r6/09B-reject-diff-390.png` | `3af7aeb97fb9ae0d25f5a8ba746af9d2ff9fd5a6aeff49cf5bb5910c75b80e0a` |
| 390 | `docs/evidence/r6/09B-contradiction-390.png` | `304b4a0e08e0c01c44c6dc1df0b1252245654e2228dbb0c14376a349b264dd3e` |
| 390 | `docs/evidence/r6/09B-extract-template-390.png` | `387bbe28015c087153018cc056cdde16a841a1cf9b3af0ef0769cabd5222db1f` |
| 390 | `docs/evidence/r6/09B-designer-opened-390.png` | `b1bea84a0ab5c53e32cb25bf816b92fdef2cbda1fe2ee5409b3fef51a9f7d15f` |

`09B-browser-report.json` 中 `git` 快照说明（消除字段歧义）：浏览器运行结束时 `head_sha` 与 `origin_task_sha` 均为 `799072b528db89327afda98552667581c833309c`；`worktree_dirty_at_run=true` **仅因为运行最后一步刚把上述 10 张 PNG 写入同一工作树的 `docs/evidence/r6/`**（`porcelain_line_count=10` 恰为 10 张 PNG，报告 JSON 在统计之后写出），同一快照中 `worktree_dirty_excluding_evidence_dir=false`、`non_evidence_porcelain=[]` 证明非证据路径零脏文件。

## 6. C1 全部 16 个文件 SHA-256 指纹（按 git 提交 blob 精确内容计算）

| 文件（仓库相对路径） | 字节数（blob） | SHA-256 | 备注 |
|---|---|---|---|

| `src/xmodel_ext/contracts/advisor_r6.py` | 128955 | `e3ee9a56a143437b9103a2288dbc7c49389bc8d54622b431e1460c46cec94f56` | 与 C1 blob 文本内容完全一致（仅 CRLF/LF 换行差异） |
| `src/xmodel_ext/workflow/experience_advisor.py` | 96342 | `a6d7aee56d005040818d7c3ccb9bc8a32d5d6c79035c5e855681037d29e649e6` | 与 C1 blob 文本内容完全一致（仅 CRLF/LF 换行差异） |
| `src/xmodel_ext/api/__init__.py` | 86198 | `4e442514686c0ae7449399478276f16e93bf3d1510f7ce10587c29886927129f` | 与 C1 blob 文本内容完全一致（仅 CRLF/LF 换行差异） |
| `apps/web/src/App.tsx` | 22287 | `b2fcf811e659f9af253f643366b212c3554a872f2af59dc00afdd7609ba20298` | 主工作区另有并行未提交改动；本哈希为 C1 提交 blob 精确内容 |
| `apps/web/src/templates/ExperienceAdvisorPanel.tsx` | 55498 | `b8e14a77bef61f0f7b36818ac192cfc965ce85e91b88cde6c45a2d0efe8d7751` | 主工作区文件与 C1 blob 逐字节一致 |
| `apps/web/src/templates/TemplateDesigner.tsx` | 28635 | `1d7167b5864496c6373104a3c10f73c936aaa208bedc9628e8b44dddc39d59dc` | 主工作区文件与 C1 blob 逐字节一致 |
| `apps/web/src/templates/controller.ts` | 98168 | `1ee22be8a661df9bb48bb35a7d8a4519972694c8cc37166eac825ed95816e07a` | 主工作区文件与 C1 blob 逐字节一致 |
| `apps/web/src/templates/experienceAdvisorClient.ts` | 11325 | `2090f4b1906a32fda0e33de48bee5177402c8624f19a0623afb5d6f4585c7a81` | 主工作区文件与 C1 blob 逐字节一致 |
| `apps/web/src/templates/experienceAdvisorModel.ts` | 11083 | `5af74eded35d8833805ca6a1096a7d27e789a7870223a6f638ba9e7820c13500` | 主工作区文件与 C1 blob 逐字节一致 |
| `apps/web/src/templates/experienceAdvisorTypes.ts` | 23511 | `ebef5566b47c857e009aa3d0d6f9f34fbfc07b35b35621f2fc51ffb01131e312` | 主工作区文件与 C1 blob 逐字节一致 |
| `apps/web/src/templates/EXPERIENCE_ADVISOR_MOUNT.md` | 25288 | `0d3d0cc73a2e7f66a91cd5f480268f5f28cdc32fd2c2301185186c8036532cfb` | 与 C1 blob 文本内容完全一致（仅 CRLF/LF 换行差异） |
| `tests/contracts/test_r6_experience_advisor.py` | 67691 | `bfe1963e5f1ad8333fd2e89183425a5adbe1629f7ad770b80ce78c6a5c6c2f8f` | 与 C1 blob 文本内容完全一致（仅 CRLF/LF 换行差异） |
| `tests/api/test_r6_experience_advisor_api.py` | 49631 | `e4d5447c5d94df964d8791d6b962f0055310bc08f29c23c97ac1bb0272f16f3c` | 与 C1 blob 文本内容完全一致（仅 CRLF/LF 换行差异） |
| `tests/contracts/fixtures/r6_09b_web_fixtures.json` | 113695 | `18309c6d9cd4e3898af009313abf62872e94c7764d4dcdb6bd9fcdcf791cd5b6` | 与 C1 blob 文本内容完全一致（仅 CRLF/LF 换行差异） |
| `tests/ui/integration/r6-experience-advisor.test.tsx` | 39327 | `9590207a38ed00e2786ab45ff8284c2c779075be45b770e684bf5177aa00c113` | 主工作区文件与 C1 blob 逐字节一致 |
| `tests/ui/integration/r6_09b_browser.py` | 72252 | `c0f34d6b7cf72a56a0a2166e97d065759920e4ed9c54e7f31005aaa2c4d33d52` | 主工作区文件与 C1 blob 逐字节一致 |

## 7. 边界与安全声明（继续严格遵守）

- **确定性离线 advisor**：默认无 LLM 调用；`advice.real_llm="NOT_RUN"`、`llm.real_llm="NOT_RUN"`、Chat/提取返回 `real_llm="NOT_RUN"`；本轮**未调用任何真实外部 LLM、付费 API 或本地大模型推理权重**（`real_llm=NOT_RUN` 明示）。
- **零 GPU / 零环境探针**：`real_gpu=NOT_RUN`；浏览器运行把 `svc.environments.probe` 替换为调用即抛错，全程 `environment_probe_calls=0`。FRESH/STALE 判定基于 07A 持久化 `CapabilitySnapshot`（正例绑定显式 OBSERVED 新鲜快照；过期与 UNKNOWN 快照验证不晋级），不代表 GPU 实测质量（`gpu_hardware_quality_claim=NOT_PROVEN`）。
- **零 mock 路由、零外部网络**：浏览器 `mock_routes_used=false`、`playwright_route_calls=0`，数据来自真实 `ApplicationService`、SQLite、05C/06A 计划运行、09A Fact 账本、08A 持久化评测、01D `ChatStore`、05B `RevisionStore`。
- **权限与采纳**：所有 Advice/Decision/Chat 均 `adoption="NOT_DETERMINED"`、`runnable=false`、`training_authorized=false`、`execution_started=false`；未执行人工采纳、未替换模型、未启动训练、未部署。
- **独立复审**：09B DAG 策略 `review: required`。**本 Builder 证据不宣称独立 Review PASS 或 Gate PASS**。复审建议绑定包含本修复与证据的精确分支尖端（C2，代码与 C1 完全一致）；C1 与 C2 的精确 SHA 均在最终交付消息中给出。
