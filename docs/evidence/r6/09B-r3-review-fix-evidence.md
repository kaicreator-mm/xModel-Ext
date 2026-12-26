# R6 09B 第二轮复审 CHANGES_REQUIRED（P0=0/P1=2/P2=6）第三轮修复证据（未提交工作区版本）

> **状态与门禁声明**：按协调者第三轮明确指示，本轮 Builder **未执行 `git commit` 或 `git push`**，全部代码/测试/证据以未提交工作区改动保留在 `D:\xDev\xModel-Ext\xModel-Ext-i106-r6-k3`，供协调者独立复审后统一提交。本文档为 Builder 自测证据，**不构成也不宣称独立 Review PASS**；09B `review: required` 需协调者提交后由独立上下文在精确 commit SHA 上复审。
>
> **并行保护**：验证基线为 `git archive ab2c973b73524e6df87991ee9fda3e7e1ba54204` 展开到隔离快照 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-r3-snapshot` 后，叠加本轮 **11 个 09B 源/测试文件**（见 §6 工作区逐字节指纹）。共享工作树中其他代理（09C/10B/native 等）的未提交改动（`App.tsx`、`home/*`、`controller.ts`、`EvaluationStudioPanel.tsx` 等）**未纳入快照、未被覆盖或回退**。浏览器 70/70 运行所用的快照 11 文件已复验与当前主工作区对应 11 文件**逐字节一致**（0 差异）。

## 1. 第三轮复审对象与修复基线

- 第二轮复审报告：`agent_b57b7fee`（`C:\Users\cc\.zcode\cli\agents\sess_81cb3b54-d88a-4c71-b018-8f4f040962fe\agent_b57b7fee-efce-4c66-8997-7423292f925c\output.txt`），结论 `CHANGES_REQUIRED`（P0=0、P1=2、P2=6，原 C2=`30f1e1d`）；协调者已将简报写入 `75836da`（`09B-retrieval-template-extraction.md` 顶部横幅）。
- 第二轮复现脚本目录（只读，本轮**未修改其中任何文件**）：`D:\xDev\_tmp\09b-independent-review-r2\scripts\` 与 `D:\xDev\_tmp\09b-independent-review\scripts\`。

## 2. P1（2 项）逐项修复与严格测试

### P1-1 默认严格领域，跨领域仅显式 `allow_domain_fallback` opt-in 且只列假设 + UI 警示
- 纯合同 `advise_from_objective_facts`（`src/xmodel_ext/contracts/advisor_r6.py`）：
  - 新增参数 `allow_domain_fallback=False`（非 `bool` 抛 `FieldError` `INVALID_FLAG`）；主 `retr` 永远使用严格检索 `retr_strict`，`no_similar` 由严格 `matched_count == 0` 决定。
  - 默认（不传 `allow_domain_fallback`）目标领域无匹配时：`state="NO_SIMILAR_EVIDENCE"`、`no_similar_experience=true`、`suggestions=[]`、`keep_preset=true`、`domain_fallback_used=false`，`hypotheses=[]`（无跨域内容），与 `search()` 的 `matched_total=0`、`no_similar_experience=true` 完全一致（stock HTTP `create_app` 无手动挂载实测一致）。
  - 显式 `allow_domain_fallback=True` 且未指定 `filters.domain` 且严格领域匹配为 0 时：仍 `state="NO_SIMILAR_EVIDENCE"`、`no_similar_experience=true`（不改变“目标无相似”语义）、`suggestions=[]`、`keep_preset=true`、`similar_count=0`、`positive_refs=[]`、`positive_examples=[]`；仅将跨领域 FRESH 正向事实生成参考假设列表入 `hypotheses`（`kind="CROSS_DOMAIN_REFERENCE_HYPOTHESIS"`、`domain_fallback=true`、`cross_domain_reference_only=true`、`promoted=false`、`suggested=false`、`reason_codes` 含 `OBJECTIVE_DOMAIN_FALLBACK`/`CROSS_DOMAIN_REFERENCE_ONLY`），`domain_fallback_used=true` 并在 `recommendation_notice` 明确写「仅作参考假设、非参数建议、不激活 SUGGESTED」。显式 `filters.domain` 永不放宽。
  - 服务层 `_compute_advice`/`advice`/`advice_with_chat`/HTTP `_ADVICE_ALLOWED` 全链路贯通 `allow_domain_fallback`；`reject_advice` 的 `after` 也透传该标志。
- UI `ExperienceAdvisorPanel.tsx`：
  - 新增默认不勾选的复选框 `09b-allow-domain-fallback-check`（勾选才在请求体传 `allow_domain_fallback: true`；项目切换重置为 `false`）。
  - `advice.domain_fallback_used` 时显示 `<Tag color="orange" data-testid="09b-domain-fallback-tag">` 与 `<Alert type="warning" data-testid="09b-domain-fallback-alert">` 专属警告条（说明仅参考假设、目标领域无相似）；同时 `09b-advice-state` 为 `NO_SIMILAR_EVIDENCE` 与 `no_similar_experience=true` 标签一致显示，不再出现“上方无相似、下方 SUGGESTED”的矛盾。
- 严格测试：
  - 纯 `test_strict_domain_default_and_opt_in_fallback_hypotheses_only`（重写原自动降级断言为更严格契约，覆盖默认、opt-in、显式 domain 不放宽、非 bool 拒绝）、API `test_r3_strict_domain_http_and_opt_in_fallback_hypotheses_only`、TS C1 新增子测试 `strict domain default NO_SIMILAR and opt-in ... over HTTP`、真实 Chromium `cross-domain-strict-default-and-optin-http-hypotheses-only` 与 `cross-domain-ui-optin-warning-alert-and-strict-no-similar`（1280/390 双宽度实测勾选/取消复选框、警示条出现/消失与状态一致）。

### P1-2 提取幂等 `request_digest` 绑定 `session_id`/`persist_chat`/实际 `revision`，预校验前移，去重复 `_extraction_row`
- 服务 `draft_from_run`（`src/xmodel_ext/workflow/experience_advisor.py`）：
  - `logical_input`（`base_logical`）纳入规范化 `session_id`（去空白；缺省用按模板派生的默认 `session_for_template_entity`）、`persist_chat`（`bool` 规范化）以及 `expected_revision`/`requested_revision`，并与实际预留 `revision`（`target_rev`）组成完整 `request_digest = digest({**base_logical, "revision": target_rev})`；默认键 `ik = "x-" + digest(base_logical)[:40]` 也含 `session_id`/`persist_chat`，改会话或改 `persist_chat` 默认走新 key，绝不回放旧会话。
  - 已存在 `extraction_requests` 行时先用存储的 `ex["target_revision"]` 重算完整 `request_digest` 并与 `ex["request_digest"]` 比对：**不等直接 409 `REQUEST_KEY_CONFLICT`（在任何回放前）**；DONE 行回放时二次断言返回 `chat.session_id` 与本次请求 `sid` 一致。
  - 非持久预览（`save_template=False` 且 `persist_chat=False`）若显式传 `chat_request_key`/`request_key` 且与既有 `extraction_requests` 行 `request_digest` 不同，也返回 **409 `REQUEST_KEY_CONFLICT`**（不再静默返回非预期 payload）。
  - **预校验全部前移到插入 `IN_PROGRESS` 预留行之前**：`session_id` 格式、`_precheck_chat_session` intent 一致性、模板 `valid`、既有 Chat `request_key`（含 pending 和 completed 行）的 `payload_digest` 冲突全部先算先验，失败零预留行写入；因此后续同名模板被外部推进到 r1 也不会遗留旧 `exp_rev` 毒化重试。真正中途崩溃的 `IN_PROGRESS` 恢复仍只用预留 `target_rev`/`exp_rev` 并在模板已按同 digest 保存时幂等跳过。
  - 删除重复的 `_extraction_row` 定义，仅保留 1 个（测试用 `inspect.getsource` 断言 `count == 1`）。
- 严格测试：`test_r3_extraction_session_persist_revision_binding_and_prevalidation_before_reservation`（默认 key 改 session 新建 B 会话且 `replayed=false`、同输入重放仍 `replayed=true` 返回 A；显式 key 改 `persist_chat` 或 `session_id` 服务与 HTTP 均 409 `REQUEST_KEY_CONFLICT`；非法 session 与 intent 冲突预检后 `_extraction_row(...) is None`；外部写 r1 后自动版本两次重试均成功且第二次 `replayed=True`、模板 revision 为 2；`_extraction_row` 定义唯一）。

## 3. P2（6 项）逐项修复与严格测试

| 编号 | 修复实现 | 固化测试 / 验证 |
|---|---|---|
| P2-1 pending Chat 恢复改写原 `payload_digest` | `_post_chat_recoverable` 查询同时取 `payload_digest`；pending 分支先比 `row["payload_digest"] != pdg`，不等立即抛 409 `REQUEST_KEY_CONFLICT`，**删除全部 `UPDATE chat_requests SET payload_digest` 语句**，也不调用 `_finish`；只有 `payload_digest` 相等才经 `cs._finish` 恢复原 proposal | `test_r3_pending_chat_payload_digest_mismatch_409_no_rewrite_and_positive_recovery`（断言 `payload_digest` 不变、`response_json` 仍 NULL、user 消息仍为 1 条、原载荷恢复成功）；reviewer `probe_r2_residual` #5 与 `clean_r2_checks` CASE 1 均 SAFE（`payload_digest_overwritten: false`） |
| P2-2 预校验后于预留导致 `IN_PROGRESS` 毒化与重复 `_extraction_row` | 见上方 P1-2（预校验全部在预留插入前完成；无失败预留残留；删除重复方法定义） | 同上 API 测试 + reviewer `probe_r2_residual` #9 与 `probe_r2_part2` E（`retry_errs=["OK","OK"]`）均 SAFE |
| P2-3 临时拒绝 `decision_digest` 不一致致 `after` 与重算不等、Chat 版本膨胀 | `pub_row` 先构造并用 `_decision_core_digest` 算出 `rec_dg`，`decision_digest` 写入 `new_rej_for_pure`（字段与 `_rejections_readonly` 输出逐项一致，按 `(created_at, decision_id)` 同序排列）；`_strip_volatile_wall_fields` 同时排除 Chat 投递路由元数据 `chat_session_id`/`chat_intent`；Chat 投影改用与 `advice_with_chat` 默认相同的内容寻址键 `ck = "adv-" + after.advice_digest[:32]` 和相同 `basis_digest`（= `advice_digest`），投影后紧接同会话语义相同的 `advice_with_chat` 直接幂等回放同一 Chat 草稿（不新增 revision） | `test_r3_reject_after_digest_and_chat_revision_no_inflation_and_after_recompute_match`（断言 `after` digest == `advice()` 重算、`advice_with_chat` digest == `after` 且 `proposal.advice_digest` 一致、`chat.revision` 不变、同 `request_key` 重放 `replayed=true` 且 `chat.revision` 不变）；reviewer `probe_r2_residual` #4 `same_digest=true` SAFE |
| P2-4 `advice_digest` 含墙钟导致 Chat 内嵌旧 digest 不一致；证据“未删断言”不准 | 恢复 **L2 规范摘要**：`_strip_volatile_wall_fields` 递归剔除 `advice_digest`、`evaluated_at`、`age_seconds`（及投递元数据 `chat_session_id`/`chat_intent`），语义字段与新鲜度状态/参数/证据全保留；`_advice_semantic_basis_digest` 直接复用同一 `_advice_digest_of`（消除双重摘要补丁）；`test_two_distinct_runs_promote_and_advice_digest_is_deterministic` **恢复 `assertEqual(a1["advice_digest"], a_diff_clock["advice_digest"])`**，墙钟字段改动 `verify_advice_digest` 为 True、语义篡改（参数/通知/state）为 False。`09B-review-fix-evidence.md` 中“未删改任何旧测试断言”不实表述已替换为逐项准确的修改清单与历史标注横幅 | `test_advice_digest_wall_exclusion_and_semantic_tamper` 等纯测试；reviewer `probe_r2_residual` #1 `replayed_chat_proposal_digest_matches_returned_advice_digest`（时钟推进 10s）实测 `env1` 与 `env2` `advice_digest` 相同、Chat 同 rev 且 proposal 内嵌 digest 一致 SAFE |
| P2-5 先写 Chat 后写账本崩溃窗口导致 Chat 声称生效但账本 0 | 改为**先账本后投影/重放**：`reject_advice` 先在 `self._db(write=True)` 事务中插入 `advisor_decisions` 权威行（不可变 trigger 不变，从不 UPDATE 账本）并提交，再调用 `_project_rejection_chat` 做可重放 Chat 投影。同 `request_key` 重放分支不直接信旧 Chat 字段，而是从持久化账本行里的 `after` 重新幂等执行 `_project_rejection_chat` 补齐/回放投影。保证：账本未提交前崩溃 → 账本 0 新增且 Chat 完全未写（仍显示原建议，不声称拒绝）；账本提交后 Chat 前崩溃 → 新 `advice` 已按账本抑制，Chat 未虚假声称拒绝，同 key 重试补齐 Chat 且不增账本行、后续 `advice_with_chat` 不膨胀 Chat 版本 | `test_r3_rejection_ledger_first_and_crash_windows_converge_without_chat_leading_ledger`（两个独立窗口分别注入故障并新建服务实例验证重启后收敛）；reviewer `probe_r2_residual` #7 与 `probe_r2_part2` #7（修正测量口径为相对崩溃前账本增量后）均 SAFE（账本增量 0、Chat 草稿仍有原建议、无拒绝 id） |
| P2-6 引用/过滤/元数据小项 | ① `_resolvable_revision_refs` 支持并验证 `template`（RevisionStore）、`plan`（plan-authority 只读记录 `plan_id`/`revision`/`plan_digest`）、`objective`（`StateStore.objective` `digest`+`revision`）、`environment`（`registry.get` `EnvironmentRef.digest`+`revision`），全部为合法 studio `RevisionRef` kind，Chat `refs` 保留计划/目标/环境来源；TS 解析器新增严格校验（恰 5 字段、kind 严格白名单 `template/plan/objective/environment` 非任意字符串、hex64 digest、`revision>=1`、`project_id` 一致），TS/Python/browser 测试对每种 kind 经 HTTP GET 实查 digest 验证并断言非模板 ref 存在。② `search()` 08A `model` 过滤（含目标默认 `model`）在 `model_hay` 为空时跳过（与 advice 一致）。③ `unbound_fields` 只收 `secret`/`path` 删除项（含数组父键），`command`/`sample_text`/`model_id`/`protocol_digest` 均不入 `unbound_fields`（`binding` 仍记 `removed_fields`）。④ `_normalize_rejections` 在 `scope_digest` 为 `None`/空串时直接返回空集合不抑制任何目标；rejection 缺 `scope_digest` 也不匹配。⑤ `assess_key` 恒为 `f"{task_id}.{p}"`，不随任务数变化 | `test_r3_refs_preserve_plan_objective_environment_and_search_model_hay_empty_fail_closed`、TS `A4` 严格 ref kind/digest/跨项目拒绝负例、TS C1 与 browser 对 4 类 ref HTTP 实查 digest、`test_unbound_fields_only_secret_and_path_bindings` 与 API/browser unbound 负例、`test_normalize_rejections_scope_none_or_missing_never_suppresses`、`test_assess_key_stable_across_task_counts` |

## 4. 冻结源/测试上的全量验证结果（Round 3 隔离快照实测）

验证快照 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-r3-snapshot` 的 11 个 09B 源/测试文件与当前主工作区冻结文件 SHA-256 **全部一致**（已断言 0 差异）：

| 门禁 | 命令 / 范围 | 实测结果 |
|---|---|---|
| **09B Python**（基线参考 136 中的 37 项） | `tests.contracts.test_r6_experience_advisor`（35）+ `tests.api.test_r6_experience_advisor_api`（13），`PYTHONPATH=<SNAP>/src;<SNAP>` | **48/48 PASS，rc=0**（纯 35 项 1.4s OK；API 13 项 OK；合并一次运行 `Ran 48 tests ... OK`；协调者亦在主共享树独立复跑 **48/48** 通过） |
| **6 模块 Python 合并**（基线参考 136） | 上述 2 模块 + `test_r45_advisor` + `test_r6_experience_ledger` + `test_r6_chat` + `test_r6_independent_eval` | **`Ran 147 tests in 104.861s OK`，rc=0（147/147）**（136 基线 + 第三轮新增 11 个测试方法；T06B 23 与邻域 76 未改动） |
| `tsc` | `apps/web` `pnpm exec tsc --noEmit` | **rc=0，0 错误**（协调者亦在共享树通过） |
| Vite 生产构建 | `apps/web` `pnpm exec vite build --outDir <_tmp>/09b-r3-vite-dist-check --emptyOutDir` | **rc=0**（`✓ built in 16.56s`；输出至 `_tmp` 未覆盖 `apps/web/dist`；仅常规 chunk size 提示） |
| **09B 专属 tsx** | `pnpm exec tsx --test ../../tests/ui/integration/r6-experience-advisor.test.tsx`（`PYTHON` 指向主 `.venv` Python） | **`tests 14, pass 14, fail 0`，rc=0**（含 C1 全部 5 个子测试：四类 refs 逐个 HTTP 解析 + 非模板 ref 断言、严格 ref kind 负例等） |
| **全量 `npm test`**（基线参考 288） | 快照 `apps/web` `npm test` | **`tests 306, pass 306, fail 0`，rc=0**（含 environment ref 测试回归已全部通过，严格 kind 白名单生效；协调者在共享树亦独立复跑 **306/306 PASS**） |
| **正式 App 双宽度真实 Chromium**（基线参考 64） | 快照上 `tests/ui/integration/r6_09b_browser.py`（真实 `App.tsx` 生产 `vite build` 到全新 `--work/app-dist`，stock `create_app` 零手动 `include_router`，`#/projects/<pid>/templates`） | **`status=PASS`，1280×900 35/35 + 390×844 35/35 = 70/70 检查 PASS，rc=0**（原 32×2 + 新增跨领域 HTTP/opt-in 与 UI 警示及布局共 3 项/宽度）；`create_app_builtin_advisor_router_verified=true`、`mock_routes_used=false`、`playwright_route_calls=0`、`environment_probe_calls=0`、`page_errors=[]`、无 5xx |

## 5. 所有探针运行结果与测试脚本适配说明（零隐瞒、全部 diff 留档）

所有探针脚本在**各自独立子进程**运行（避免 monkeypatch 交叉污染），运行日志、生成的脚本和与仅路径重定向基线的统一 diff 全部保存在 `D:\xDev\_tmp\xModel-Ext-i106-r6-k3\09b-r3-probe-results\`。审查者目录下原脚本**零修改**；为避免向审查者目录写临时 DB，仅将脚本中的 `SNAP`/`ROOT` 与 `BASE_TMP` 临时目录路径重定向到本轮快照与 `_tmp` 目录。

### 5.1 直接可全绿的原探针

- **R1 `probe_pure.py`**：
  - 完全未修改文件直接执行（`python -I .../probe_pure.py`）：`PURE_SUMMARY {"total": 12, "secure_pass": 12, "bugs_reproduced": 0, "bug_names": []}`，rc=0。
  - 仅 `ROOT` 路径重定向到隔离快照：同样 **12/12 SAFE，0 bugs，rc=0**。

### 5.2 R1 `probe_service.py` 与 R2 `probe_service_harness_r2.py`（逻辑逐字、仅路径重定向时）

- 两文件仅路径重定向运行均在 #1 SAFE 后于第 121 行 `b_row = before_c["parameter_assessments"]["learning_rate"]` 抛 `KeyError: 'learning_rate'`（rc=1，日志 `r1_probe_service_orig_paths_only.log` / `r2_probe_service_harness_r2_paths_only.log`）。原因：
  1. 两项 P2-6 要求 `assess_key` 不随任务数变化，现 `parameter_assessments` 键恒为 `"train.learning_rate"`，原脚本硬编码字典键 `"learning_rate"` 失效（`diff.parameters` 仍以 `"learning_rate"` 索引，已保持兼容）；
  2. 脚本第 135 行（`domain="forged-domain"`）与第 173/180 行（`domain="persist-rej-domain"`）刻意写了与 facts 真实领域 `translation` 不同的目标领域，依赖第二轮刚判为 P1 的“自动跨领域降级给建议”才能取到 `suggestions[0]`——默认严格领域修复后这些目标领域正确返回 `suggestions=[]`（属脚本夹具对新正确契约的陈旧假设）。

- **setup-only harness 副本**（基线为 reviewer 自己的 R2 `probe_service_harness_r2.py`）：
  - 仅改 **5 行夹具/查找语句**：2 行 `parameter_assessments` 改为按 `field=="learning_rate"` 取值；#3 基础 advice 改用 `objective=OBJ, filters={"hardware": "NVIDIA V100"}`；#5 两处改用 `objective=OBJ, filters={"hardware": "V100"}`（均匹配真实 FRESH facts 但提供互不相同的拒绝作用域，不再依赖跨域降级）。
  - 脚本用 AST 校验了副本与 reviewer R2 原版的所有 **11 处 `rec(...)` 第 2 个断言布尔参数 AST dump 完全一致（0 个 `rec` 条件改动）**；统一 diff 见 `r2_probe_service_setup_only_harness.diff`。
  - 结果：**`SERVICE_SUMMARY {"total": 11, "secure_pass": 11, "bugs_reproduced": 0, "bug_names": []}`，11/11 SAFE，rc=0**。

### 5.3 R2 `probe_r2_residual.py`、`probe_r2_part2.py`、`clean_r2_checks.py`

| 脚本 | 逐字（仅路径重定向）原始运行结果 | 最小测试桩修正后结果与精确改动（diff 均在留档目录） |
|---|---|---|
| `probe_r2_residual.py` | 9 项 SAFE；#7 未执行到（`reject_crash_window_precondition` 记 False，`state="UNKNOWN"`）：#3 与 #7 共用完全相同的 `translation` 默认拒绝作用域，#3 已拒绝唯一建议导致 #7 基线无激活建议 | `r2_probe_r2_residual_setup_and_delta_fix.diff`：① #3 `before` 加 `filters={"hardware": "NVIDIA V100"}` 使其拒绝作用域独立（1 行 setup）；② #7 账本计数改用相对崩溃前增量 `len(decisions) == led_before_crash`（原硬编码 `==0` 忽略了 #3 已在同项目账本写入的 1 条合法历史决策，实测崩溃后账本 1 条正是那条历史记录，崩溃新增为 0，Chat 草稿仍保留原建议且无拒绝 id）。其余断言不变 → **`R2_RESIDUAL_SUMMARY {"total": 10, "secure_pass": 10, "bugs_reproduced": 0}`**，rc=0 |
| `probe_r2_part2.py` | 脚本磁盘文件第 435 行存在 **`IndentationError: unexpected indent`**（`healed["kw_diffs"] = []` 后 `import` 块多缩进 4 空格），路径重定向运行 0.21s 即 rc=1 无法解析；单修缩进后跑到 #7 因 `adv.store` 未随 `svc.store` 重绑更新在 line 365 `IndexError` | `r2_probe_r2_part2_full_setup_harness.diff`：① 仅修 435–438 行缩进（纯空白字符 diff）；② 在 `adv` 创建后每次 `svc.store = StoreProxy(...)` 重绑后加一行 `adv.store = svc.store`（纯夹具绑定 setup，使 `pending-diff-dom`/`reject-crash-dom` 真正读到对应 facts，修正后 pending 测试真实跑在 `SUGGESTED` `learning_rate=0.003` 上）；③ #7 账本计数同样改为相对崩溃前增量。断言逻辑不变 → **`R2_PART2_SUMMARY {"total": 7, "secure_pass": 7, "bugs_reproduced": 0}`**，rc=0 |
| `clean_r2_checks.py`（审查过程诊断脚本） | CASE 1 `pending_chat_different_payload_same_key_must_409` 直接 **true（SAFE）**（`payload_digest_rewritten=false`）；CASE 2 的 `rec` 条件写死了旧 Chat-first 不一致态 `len(cd_before_retry["proposal"]["suggestions"]) == 0`（账本 0 但 Chat 草案已删建议），与先账本后投影语义相反 | `r2_clean_r2_checks_case2_consistency_fix.diff`：仅把该 `rec` 条件中这一处 `== 0` 改为与账本一致的 `== 1`（CASE 1 `rec` AST 断言未变）→ **`CLEAN_CHECK_SUMMARY {"pending_chat_different_payload_same_key_must_409": true, "rejection_crash_window_and_post_reject_chat_idempotency": true}`** |

## 6. 归档截图与第三轮工作区文件 SHA-256 指纹

归档 PNG 为本次快照真实 `App.tsx` 运行产出，复制到主工作区 `docs/evidence/r6/`（未提交，待协调者统一提交），报告中以仓库相对路径索引且已核验 SHA-256：

| 宽度 | 仓库相对路径 | SHA-256 |
|---|---|---|
| 1280 | `docs/evidence/r6/09B-advice-suggested-1280.png` | `635df3073ae5f8bcec038cb6a58094e11b711d495f4fdf1b90a5d7152c2a8818` |
| 1280 | `docs/evidence/r6/09B-reject-diff-1280.png` | `ff70524b511c8eb66e9f91192daf6b1cc21483a5afde69a709b27c8ffce1cb5a` |
| 1280 | `docs/evidence/r6/09B-contradiction-1280.png` | `7fe49f04f780e69eb4235ad8eb4c6c9650ecf7143ad9b2d8bd17bd62b8487f72` |
| 1280 | `docs/evidence/r6/09B-extract-template-1280.png` | `e877ebd64e1f3e22fc3d9f9557208c1f9784a01690a9194c98eecd333043a746` |
| 1280 | `docs/evidence/r6/09B-designer-opened-1280.png` | `249a06e579377f2f1084a0e09bfa65fcc8b72b8536a7cf50797bebaff65bbe43` |
| 390 | `docs/evidence/r6/09B-advice-suggested-390.png` | `8b8438346b947dd92b0147fc8821d67619c0c9c48046ec49b8280a28a149f5a8` |
| 390 | `docs/evidence/r6/09B-reject-diff-390.png` | `96ff08a86b12de5ef7d751264002cb61de47ef4865a1e2b7f273ee411f97421d` |
| 390 | `docs/evidence/r6/09B-contradiction-390.png` | `758760fc1ed80efef8aef57323b13663f1b6d5aa5f311352bd4cd5944de4d1ac` |
| 390 | `docs/evidence/r6/09B-extract-template-390.png` | `bfe43e682fb43f984bf2e0ffb412b55dc9dee7782a34d70595060575519f572d` |
| 390 | `docs/evidence/r6/09B-designer-opened-390.png` | `69f2df8f04a47eaf321c6d4124df25538a50759d6f8d719890de8e393f16b734` |

第三轮修改的 11 个源/测试文件（当前主工作区未提交内容字节 SHA-256，与浏览器 70/70 快照逐字节一致）：

| 文件（仓库相对路径） | 字节数 | SHA-256 |
|---|---|---|
| `src/xmodel_ext/contracts/advisor_r6.py` | 135894 | `0ecd72ca3232b85d27f023a31795914836952024154244862d162ab81b65faae` |
| `src/xmodel_ext/workflow/experience_advisor.py` | 103561 | `fd4a646a777c9aa1e2d3fbbdcc415bb03c808a9d64255eddc94da03cde616aed` |
| `apps/web/src/templates/ExperienceAdvisorPanel.tsx` | 57981 | `2a2b55e342e85e5f590c2829f910a1f3be885a3791389f354ba92c088b92ddeb` |
| `apps/web/src/templates/experienceAdvisorClient.ts` | 11629 | `77d06bd25127006b4e85ab3beea388af602bf6cf5198fcce9e9a71f610c0403d` |
| `apps/web/src/templates/experienceAdvisorModel.ts` | 11396 | `832f9a6e10f98448939c3308d25c9784432571c7cb676b5748ede4814f3f9a25` |
| `apps/web/src/templates/experienceAdvisorTypes.ts` | 26029 | `f09a1bba0e104978f066235ee402692c7eec8b1559dd4907113f471ac95652c2` |
| `tests/api/test_r6_experience_advisor_api.py` | 74214 | `0233e389c18aebaf190b9db09f55b099d89180996847193cca7364d35ad28ea1` |
| `tests/contracts/fixtures/r6_09b_web_fixtures.json` | 118046 | `21bed196fabe67201486c08634cd2c18cd07af5abcef167fcf20be73ff564688` |
| `tests/contracts/test_r6_experience_advisor.py` | 77889 | `6eda3721ea0c48e08348d6b6a12e997c02cf8aaa67abc4f8314080866444272a` |
| `tests/ui/integration/r6-experience-advisor.test.tsx` | 43958 | `fb2efa29fdfc19a79de1bffdcb32fd55aa373b039517aa08b2b300cc01444c70` |
| `tests/ui/integration/r6_09b_browser.py` | 78358 | `b0171a995b0f946da563c6fd3a07ab190d78ac0fe9510b97a24d1d86a752e7e1` |

## 7. 边界

- `real_llm="NOT_RUN"`、`real_gpu="NOT_RUN"`、`adoption="NOT_DETERMINED"`；零付费 API、零外部 LLM、零 GPU（环境探针抛错保护，`environment_probe_calls=0`）、零 Playwright route mock。
- 本轮 Builder **未提交、未推送、未强推**；未回退或覆盖 09C 及其他并行任务改动。09B 源/测试已按要求冻结；是否提交、何时提交以及第三轮独立复审 PASS 结论均由协调者与独立 reviewer 决定。
