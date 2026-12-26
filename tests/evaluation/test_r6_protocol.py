"""R6 04C fixed-protocol tests: EvalMethod+SelectionPolicy -> ProtocolDigest.

Pure CPU and offline. All rows/references/outputs are synthetic contract fixtures
used to verify metric recomputation, protocol identity and policy gates; they are
never model-quality evidence and never grant training or adoption authority.
"""
import base64
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from xmodel_ext.contracts import (
    DatasetManifest, EvaluationProtocol, EvaluationReport, canonical, digest, loads,
)
from xmodel_ext.contracts.directional import DirectionSetContract, six_directions
from xmodel_ext.data.processing.multilingual import (
    Admission, ProjectionSpec, ViewRef, ml_partition_digest,
)
from xmodel_ext.evaluation.directional import (
    protocol_comparability, protocol_for, score,
)
from xmodel_ext.evaluation.lab import compare_pair, compare_with_protocol
from xmodel_ext.evaluation.protocol import (
    CHAT_INTENT, EVAL_ROLES, OUTCOME_STATES, EvalMethod, EvalProtocolStore,
    EvaluationProtocolStore, ProtocolDigest, SelectionPolicy, compile_protocol,
    draft_eval_method_from_source, eval_form_contract, eval_method_from_draft,
    eval_method_schema, evaluation_protocol, human_adoption_decision,
    import_eval_method, import_selection_policy, metric_value, new_eval_method,
    new_selection_policy, persist_eval_chat_draft, protocol_digest,
    protocol_digest_from_draft, protocol_from_draft, rank_candidates,
    resolve_batch_size, scorecard_for, selection_policy_from_draft,
)
from xmodel_ext.contracts import method_pool
from xmodel_ext.workflow.extension_sdk import ChatConflict, ChatStore
from xmodel_ext.workflow.state import StateConflict

PID = "proj-eval"
OTHER_PID = "proj-other"
NS = "engineering_fixture"
H = "a" * 64
B_MD = "b" * 64
C_MD = "c" * 64
D_MD = "d" * 64
E_MD = "e" * 64
VIEWS = {"DEV_SELECTION": "DEV_SELECTION_EVAL_ONLY",
         "INDEPENDENT_EVAL": "INDEPENDENT_EVAL_ONLY",
         "RETENTION": "RETENTION_ONLY"}
ROUTE_H = "9" * 64


def make_rows(directions=("zh-my", "my-zh"), per_dir=4, role="DEV_SELECTION",
              domains=("medical", "general"), prefix="r"):
    rows, i = [], 0
    for d in directions:
        for k in range(per_dir):
            dom = domains[i % len(domains)] if domains else "general"
            rows.append({"id": f"{prefix}-{i}", "group": f"{d}-fam-{k % 2}",
                         "role": role, "direction": d, "domain": dom,
                         "source": f"{d} 源句 {i}", "target": f"{d} 参考译文 {i} 号文本内容"})
            i += 1
    return rows


def manifest_for(rows, source_digest=H):
    role = rows[0]["role"]
    md = digest({"namespace": NS, "role": role, "view": VIEWS[role],
                 "source": source_digest, "rows": rows})
    return DatasetManifest(md, role, VIEWS[role], NS)


def outputs_for(rows, quality="base", *, partial_latency=False, partial_cap=False):
    outs = []
    for i, r in enumerate(rows):
        if quality == "exact":
            text, status = r["target"], "COMPLETE"
        elif quality == "wrong":
            text, status = "完全无关的输出 xyz", "COMPLETE"
        elif quality == "partial_fail":
            text, status = r["target"], "COMPLETE"
            if i % 2 == 1:
                text, status = "截断", "LENGTH"
        else:
            t = r["target"]
            text, status = t[:3] + "差异尾", "COMPLETE"
        o = {"id": r["id"], "text": text, "status": status,
             "generated_tokens": 6}
        if not (partial_latency and i % 3 != 0):
            o["latency_ms"] = 4 if quality == "exact" else 12
        o["peak_vram_bytes"] = 2048
        outs.append(o)
    return outs


def clear_labels(rows):
    return {r["id"]: "CLEAR" for r in rows}


def run_score(protocol, rows, outputs, model_digest, *, labels="CLEAR", controls=None,
              role=None, source_digest=H, route_digest=ROUTE_H, contract=None, resamples=0,
              extra_rows_manifest=None):
    role = role or rows[0]["role"]
    manifest = extra_rows_manifest or manifest_for(rows, source_digest)
    if labels == "CLEAR":
        labels = clear_labels(rows)
    kw = {}
    if controls is not None:
        kw["controls"] = controls
    elif isinstance(protocol, ProtocolDigest):
        controls = protocol.controls
    else:
        controls = {"max_new_tokens": 64, "do_sample": False}
    return score(manifest, rows, source_digest, protocol, model_digest, outputs,
                 route_digest=route_digest, controls=controls, severe_labels=labels,
                 family_resamples=resamples, family_seed=0, direction_contract=contract)


def resign_score(scored, mutate):
    report = loads(scored.report_json)
    mutate(report)
    raw = canonical(report).decode("utf-8")
    receipt = EvaluationReport(report["namespace"], report["role"], report["protocol_digest"],
                               report["model_digest"], report["manifest_digest"], digest(report))
    from xmodel_ext.evaluation.directional import Scored
    return Scored(receipt, raw)


def make_view(direction="zh-my", domain="general", *, project_id=PID, role="DEV_SELECTION",
              dataset_digest=None, mapping_seed="map-a"):
    dd = dataset_digest or ("7" * 64)
    return ViewRef.create(
        project_id=project_id, id=f"view-{direction}-{domain}", revision=1,
        dataset_id="ds-mt", dataset_revision=2, dataset_digest=dd,
        direction=direction, domain=domain, role=role,
        sampling={"method": "all"}, partition="dev",
        partition_digest=ml_partition_digest(role, "dev"),
        mapping_digest=digest({"mapping": mapping_seed}))


def make_admission(directions=("zh-my", "my-zh"), *, role="DEV_SELECTION", admitted=True):
    reasons = () if admitted else ("ISOLATION_CREDENTIAL_MISSING",)
    return Admission.create(
        project_id=PID, role=role, dataset_digest="7" * 64, projection_digest="8" * 64,
        directions=directions, admitted=admitted, reasons=reasons,
        view_digests=[], checks={"isolation_verified": admitted})


class ProtocolDigestContractTests(unittest.TestCase):
    def setUp(self):
        self.em = EvalMethod(
            project_id=PID, method_id="mt-eval", revision=1, title="同名评测协议",
            role="DEV_SELECTION", metrics=["chrfpp", "comet", "severe_rate", "completion_rate"],
            references={"normalization": "NFC", "reference_version": "1"},
            decoding={"max_new_tokens": 64, "do_sample": False, "batch_size": 2},
            domains=["medical", "general"], directions=["zh-my", "my-zh"])
        self.sp = SelectionPolicy(
            project_id=PID, policy_id="sel-pol", revision=1,
            hard_constraints={"min_completion_rate": 0.95, "max_severe_rate": 0.05},
            ranking=[{"metric": "chrfpp", "direction": "higher", "min_delta": 0.5},
                     {"metric": "comet", "direction": "higher"}],
            fallback={"on_no_gain": "RETAIN_BASELINE", "on_missing_metric": "RETAIN_BASELINE"})

    def test_eval_method_plus_selection_policy_to_protocol_digest(self):
        pd = compile_protocol(self.em, self.sp)
        self.assertIsInstance(pd, ProtocolDigest)
        self.assertRegex(pd.protocol_digest, r"^[0-9a-f]{64}$")
        self.assertEqual(pd.digest, pd.protocol_digest)
        self.assertEqual(str(pd), pd.protocol_digest)
        self.assertEqual(pd.role, "DEV_SELECTION")
        self.assertIsInstance(pd.evaluation_protocol, EvaluationProtocol)
        self.assertEqual(pd.evaluation_protocol.protocol_digest, pd.protocol_digest)
        self.assertEqual(pd.evaluation_protocol, protocol_for(pd.role, pd.specification))
        self.assertEqual(pd.controls_digest, digest(pd.controls))
        self.assertEqual(pd.controls["batch_size"], 2)
        self.assertEqual(protocol_digest(self.em, self.sp), pd.protocol_digest)
        self.assertEqual(evaluation_protocol(self.em, self.sp), pd.evaluation_protocol)
        self.assertEqual(pd.directions, ("my-zh", "zh-my"))
        self.assertEqual(pd.domains, ("general", "medical"))
        self.assertFalse(pd.fallback["on_no_gain"] == "PROMOTE")
        # Hard constraints, ranking and fallback are all inside the signed spec.
        self.assertIn("hard_constraints", pd.specification)
        self.assertIn("ranking", pd.specification)
        self.assertIn("fallback", pd.specification)

    def test_digest_binds_all_seven_sections_excludes_display_name_and_version_row(self):
        base_pd = compile_protocol(self.em, self.sp)
        # Only title, version row revision and parent lineage change -> same semantic digest.
        renamed = self.em.derive(title="另一个完全不同的显示名")
        self.assertNotEqual(renamed.digest, self.em.digest)
        self.assertEqual(renamed.revision, self.em.revision + 1)
        self.assertEqual(compile_protocol(renamed, self.sp.derive()).protocol_digest,
                         base_pd.protocol_digest)

        variants = [
            # 1 metrics params
            self.em.derive(metrics=[{"name": "chrfpp", "params": {"word_order": 0}},
                                    "comet", "severe_rate", "completion_rate"]),
            # 2 references normalization/version
            self.em.derive(references={"normalization": "NFKC"}),
            # 3 decoding
            self.em.derive(decoding={"max_new_tokens": 256}),
            # 4 domains
            self.em.derive(domains=["legal", "medical"]),
            # 5 hard constraints (via policy)
            None,
            # 6 ranking
            None,
            # 7 fallback
            None,
        ]
        sps = [
            self.sp,
            self.sp,
            self.sp,
            self.sp,
            self.sp.derive(hard_constraints={"max_severe_rate": 0.2}),
            self.sp.derive(ranking=[{"metric": "comet", "direction": "higher"},
                                    {"metric": "chrfpp", "direction": "higher"}]),
            self.sp.derive(fallback={"on_missing_metric": "HOLD"}),
        ]
        digests = {base_pd.protocol_digest}
        for em_v, sp_v in zip(variants[:4], sps[:4]):
            dg = compile_protocol(em_v, sp_v).protocol_digest
            self.assertNotEqual(dg, base_pd.protocol_digest)
            digests.add(dg)
        for sp_v in sps[4:]:
            dg = compile_protocol(self.em, sp_v).protocol_digest
            self.assertNotEqual(dg, base_pd.protocol_digest)
            digests.add(dg)
        self.assertEqual(len(digests), 8, "every one of the 7 sections must change protocol_digest")

    def test_serialization_tamper_and_input_order_invariance(self):
        pd = compile_protocol(self.em, self.sp)
        rt = ProtocolDigest.from_dict(pd.to_dict())
        self.assertEqual(rt, pd)
        tampered = pd.to_dict()
        tampered["specification"]["decoding"]["max_new_tokens"] = 999
        with self.assertRaises(ValueError):
            ProtocolDigest.from_dict(tampered)
        bad_dg = pd.to_dict()
        bad_dg["protocol_digest"] = "0" * 64
        with self.assertRaises(ValueError):
            ProtocolDigest.from_dict(bad_dg)

        em_rev = EvalMethod(project_id=PID, method_id=self.em.method_id, title=self.em.title,
                            metrics=list(reversed(list(self.em.metrics))),
                            decoding={"batch_size": 2, "do_sample": False, "max_new_tokens": 64},
                            domains=list(reversed(list(self.em.domains))),
                            directions=list(reversed(list(self.em.directions))),
                            references={"reference_version": "1", "normalization": "NFC"})
        sp_rev = SelectionPolicy(
            project_id=PID, policy_id=self.sp.policy_id,
            hard_constraints=list(reversed(list(self.sp.hard_constraints))),
            ranking=self.sp.ranking["criteria"], fallback=self.sp.fallback)
        # Ranking criteria order IS semantic (priority order), so sp_rev with reversed hc only matches.
        self.assertEqual(compile_protocol(em_rev, sp_rev).protocol_digest, pd.protocol_digest)

    def test_invalid_definitions_fail_closed(self):
        for fb in ({"on_no_gain": "PROMOTE"}, {"batch_size_fallback": 4},
                   {"batch_size_fallback": 0}, {"on_batch_anomaly": "KEEP_BATCH"},
                   {"on_missing_metric": "AUTO_PROMOTE"}, {"unknown_field": 1}):
            with self.subTest(fb=fb), self.assertRaises(ValueError):
                SelectionPolicy(fallback=fb)
        with self.assertRaises(ValueError):
            SelectionPolicy(hard_constraints={"require_reviewed_semantics": False})
        for dec in ({"do_sample": False, "temperature": 0.7}, {"max_new_token": 32},
                    {"max_new_tokens": 0}, {"do_sample": True, "temperature": float("nan")},
                    {"seed": -1}, {"do_sample": True, "top_p": 1.5}, {"unknown_k": 1}):
            with self.subTest(dec=dec), self.assertRaises(ValueError):
                EvalMethod(decoding=dec)
        self.assertEqual(EvalMethod(decoding={"seed": 0}).controls["seed"], 0)
        for ref in ({"missing_reference_policy": "IMPUTE"}, {"zawgyi_conversion": True},
                    {"normalization": "ZAWGYI"}, {"api_key": "secret"}):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                EvalMethod(references=ref)
        with self.assertRaises(ValueError):
            EvalMethod(role="FIT")
        with self.assertRaises(ValueError):
            EvalMethod(domains=["*", "medical"])
        for bad_dirs in (["zh-zh"], ["zh_my"], ["zh-my", "zh-my"]):
            with self.subTest(bad_dirs=bad_dirs), self.assertRaises(ValueError):
                EvalMethod(directions=bad_dirs)
        with self.assertRaises(ValueError):
            SelectionPolicy(hard_constraints=[{"metric": "chrfpp", "mode": "DELTA",
                                               "value": 0.5, "scope": "overall"}])
        with self.assertRaises(ValueError):
            compile_protocol(self.em, {"auto_promote": True})
        try:
            compile_protocol(self.em, {"auto_adopt": True})
            self.fail("auto_adopt must be rejected")
        except ValueError as exc:
            self.assertEqual(getattr(exc, "code", None), "AUTO_PROMOTION_FORBIDDEN")
        # Custom metric referenced by policy must be declared on EvalMethod.
        with self.assertRaises(ValueError):
            compile_protocol(EvalMethod(project_id=PID),
                             SelectionPolicy(project_id=PID,
                                             ranking=[{"metric": "mystery_xyz", "direction": "higher"}]))
        # Cross-project method+policy pairing without import refused.
        with self.assertRaises(ValueError):
            compile_protocol(self.em, SelectionPolicy(project_id=OTHER_PID))

    def test_missing_metric_optimization_direction_rejected(self):
        for policy_kw in (
            {"ranking": [{"metric": "custom_score_q"}]},
            {"hard_constraints": [{"metric": "custom_score_q", "mode": "DELTA", "value": 0.1}]},
            {"hard_constraints": [{"metric": "custom_score_q", "mode": "ABSOLUTE", "value": 1.0}]},
        ):
            with self.subTest(policy_kw=policy_kw), self.assertRaises(ValueError) as ctx:
                SelectionPolicy(**policy_kw)
            self.assertIn(getattr(ctx.exception, "code", ""), ("METRIC_DIRECTION_MISSING",))
        # Explicit direction resolves it (accepts maximize/minimize aliases too).
        sp = SelectionPolicy(
            hard_constraints=[{"metric": "custom_score_q", "mode": "DELTA", "value": 0.0,
                               "direction": "minimize"}],
            ranking=[{"metric": "custom_score_q", "direction": "maximize"}])
        self.assertEqual(sp.ranking["criteria"][0]["direction"], "higher")
        self.assertEqual(sp.hard_constraints[0]["value"], 0.0)
        em = EvalMethod(metrics=["chrfpp", {"name": "custom_score_q", "direction": "lower"}])
        pd = compile_protocol(em, sp)
        self.assertIn("custom_score_q", [m["name"] for m in pd.metrics])


class ChatEvaluationDraftTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.refs = [{"project_id": PID, "kind": "objective", "id": "obj1",
                      "revision": 1, "digest": H}]

    def test_offline_text_chat_covers_all_seven_sections(self):
        text = ("中英缅六向评测，指标用 chrf++、chrf 和 comet，贪心解码，max_new_tokens=64，"
                "领域: medical,general，硬约束 完成率不低于0.95，严重错误率不超过0.05，"
                "按 chrfpp 和 comet 排序，无收益保留基线，批量异常回退1")
        draft = draft_eval_method_from_source(
            "评测规范", project_id=PID, session_id="evals1", method_id="chat-mt-eval",
            title="Chat 评测", text=text, refs=self.refs)
        self.assertEqual(draft["intent"], CHAT_INTENT)
        self.assertEqual(draft["intent"], "evaluation")
        self.assertEqual(draft["state"], "DRAFT")
        self.assertFalse(draft["execution_started"])
        self.assertFalse(draft["training_authorized"])
        self.assertFalse(draft["runnable"])
        self.assertFalse(draft["auto_execute"])
        prop_raw = canonical(draft["proposal"]).decode("utf-8")
        for forbidden in ("execute", "autostart", "training_authorized", "runnable",
                          "run_id", "command", "shell"):
            self.assertNotIn(forbidden, prop_raw)

        em = eval_method_from_draft(draft)
        sp = selection_policy_from_draft(draft)
        self.assertEqual(set(em.directions), set(six_directions("my")))
        self.assertEqual(em.domains, ("general", "medical"))
        self.assertEqual(em.decoding["do_sample"], False)
        self.assertEqual(em.decoding["max_new_tokens"], 64)
        mnames = {m["name"] for m in em.metrics}
        self.assertTrue({"chrfpp", "chrf", "comet"} <= mnames)
        self.assertEqual([c["metric"] for c in sp.ranking["criteria"]], ["chrfpp", "comet"])
        hcs = {(c["metric"], c["op"], c["value"]) for c in sp.hard_constraints}
        self.assertIn(("completion_rate", ">=", 0.95), hcs)
        self.assertIn(("severe_rate", "<=", 0.05), hcs)
        self.assertEqual(sp.fallback["on_no_gain"], "RETAIN_BASELINE")
        self.assertEqual(sp.fallback["batch_size_fallback"], 1)
        self.assertEqual(compile_protocol(em, sp).protocol_digest, draft["protocol_digest"])
        # Field provenance tracks text extraction vs caller input without claiming verification.
        self.assertEqual(em.field_sources["decoding"]["origin"], "TEXT_EXTRACTION")
        self.assertFalse(em.field_sources["decoding"]["verified"])
        # Caller structured overrides win over text extraction.
        d2 = draft_eval_method_from_source("评测规范", project_id=PID, text=text,
                                           decoding={"max_new_tokens": 33}, method_id="chat-mt-eval2")
        self.assertEqual(eval_method_from_draft(d2).decoding["max_new_tokens"], 33)
        self.assertEqual(d2["proposal"]["field_sources"]["decoding"]["origin"], "CALLER_INPUT")
        # Contradictory explicit decoding params rejected, never silently merged.
        with self.assertRaises(ValueError):
            draft_eval_method_from_source("x", decoding={"do_sample": False, "temperature": 0.7})

    def test_chatstore_persist_edit_confirm_idempotency_and_llm_provider(self):
        store = ChatStore(Path(self.tmp.name) / "chat.sqlite3")
        draft = draft_eval_method_from_source(
            "中缅双向 chrf++ greedy max_new_tokens=32", project_id=PID,
            session_id="evalchat1", method_id="mt-eval-chat", refs=self.refs)
        r1 = persist_eval_chat_draft(store, draft, session_id="evalchat1", request_key="req-1")
        self.assertEqual(r1["draft"]["intent"], "evaluation")
        self.assertEqual(r1["draft"]["state"], "DRAFT")
        self.assertFalse(r1["execution_started"])
        self.assertFalse(r1["training_authorized"])

        # Same request_key + identical payload is idempotent; different payload conflicts.
        r1_again = persist_eval_chat_draft(store, draft, session_id="evalchat1", request_key="req-1")
        self.assertEqual(r1_again["draft"]["revision"], r1["draft"]["revision"])
        with self.assertRaises(ChatConflict):
            store.import_draft(PID, "evalchat1", "evaluation", self.refs,
                               {**draft["proposal"], "title": "other payload"},
                               "changed text", "req-1")

        pd_before = protocol_digest_from_draft(r1)
        em1 = eval_method_from_draft(r1)
        self.assertEqual(em1.origin["chat_state"], "DRAFT")
        prop2 = copy.deepcopy(r1["draft"]["proposal"])
        prop2["decoding"]["max_new_tokens"] = 96
        prop2["selection_policy"]["fallback"]["on_missing_metric"] = "HOLD"
        edited = store.edit_draft(PID, "evalchat1", r1["draft"]["revision"], prop2)
        self.assertFalse(edited["execution_started"])
        pd_edited = protocol_digest_from_draft(edited)
        self.assertNotEqual(pd_edited, pd_before)
        self.assertEqual(eval_method_from_draft(edited).decoding["max_new_tokens"], 96)
        self.assertEqual(selection_policy_from_draft(edited).fallback["on_missing_metric"], "HOLD")

        conf = store.confirm_draft(PID, "evalchat1", edited["draft"]["revision"])
        self.assertEqual(conf["draft"]["state"], "CONFIRMED")
        self.assertFalse(conf["execution_started"])
        self.assertFalse(conf["training_authorized"])
        # Confirmation changes chat origin state, not semantic protocol identity.
        self.assertEqual(protocol_digest_from_draft(conf), pd_edited)
        schema = eval_method_schema(eval_method_from_draft(conf), selection_policy_from_draft(conf))
        self.assertTrue(schema["chat_confirmed"])
        self.assertTrue(schema["config_valid"])
        self.assertFalse(schema["confirmation_grants_adoption"])
        self.assertFalse(schema["confirmation_grants_execution"])
        self.assertFalse(schema["auto_promote"])
        self.assertFalse(schema["runnable"])

        # Wrong intent (training method draft) or forbidden authority rejected.
        with self.assertRaises(ValueError):
            eval_method_from_draft({"project_id": PID, "intent": "method", "proposal": prop2})
        for bad in ({"execute": True}, {"training_authorized": True}, {"auto_promote": True},
                    {"runnable": True}, {"command": "x"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                eval_method_from_draft({"project_id": PID, "intent": "evaluation",
                                        "proposal": {**prop2, **bad}})
        with self.assertRaises(ValueError):
            eval_method_from_draft({"project_id": PID, "intent": "evaluation",
                                    "proposal": prop2}, project_id=OTHER_PID)
        # Cross-project chat ref rejected at draft build and at ChatStore.
        bad_ref = [{**self.refs[0], "project_id": OTHER_PID}]
        with self.assertRaises(ValueError):
            draft_eval_method_from_source("x", project_id=PID, refs=bad_ref)

        # 01D local LLM provider callback producing an evaluation proposal.
        llm_proposal = {
            "proposal_type": "eval_method", "method_id": "llm-eval", "title": "LLM 评测",
            "metrics": ["chrfpp"], "decoding": {"max_new_tokens": 48, "do_sample": False},
            "directions": ["zh-my", "my-zh"],
            "hard_constraints": [{"metric": "chrfpp", "op": ">=", "value": 20.0}],
            "ranking": [{"metric": "chrfpp", "direction": "higher"}],
        }
        resp = store.post_message(PID, "evalchat-llm", "evaluation", self.refs,
                                  "用 chrF++ 评估双向", "req-llm-1",
                                  provider=lambda ctx: llm_proposal)
        self.assertFalse(resp["execution_started"])
        self.assertEqual(resp["draft"]["intent"], "evaluation")
        self.assertEqual(eval_method_from_draft(resp).decoding["max_new_tokens"], 48)
        self.assertEqual(len(protocol_from_draft(resp).directions), 2)

    def test_form_schema_non_raising_errors_and_cross_project_import(self):
        fc = eval_form_contract()
        self.assertEqual(fc["chat_intent"], "evaluation")
        self.assertEqual(fc["section_keys"], ["metrics", "references", "decoding", "domains",
                                             "hard_constraints", "ranking", "fallback"])
        self.assertFalse(fc["auto_promote"])
        bad_schema = eval_method_schema({"method_id": "m1", "decoding": {"max_new_tokens": -1}})
        self.assertFalse(bad_schema["config_valid"])
        self.assertTrue(bad_schema["field_errors"])
        self.assertIsNone(bad_schema["protocol_digest"])

        em = new_eval_method(PID, "imp-eval", directions=["zh-my", "my-zh"])
        sp = new_selection_policy(PID, "imp-pol", hard_constraints={"max_severe_rate": 0.1})
        pd = compile_protocol(em, sp)
        em_i = import_eval_method(OTHER_PID, em)
        sp_i = import_selection_policy(OTHER_PID, sp)
        self.assertEqual(em_i.project_id, OTHER_PID)
        self.assertEqual(em_i.revision, 1)
        self.assertEqual(em_i.imported_from, em.ref)
        self.assertNotEqual(em_i.ref, em.ref)
        # Semantic protocol identity survives explicit import; cross-project raw reuse refused.
        self.assertEqual(compile_protocol(em_i, sp_i).protocol_digest, pd.protocol_digest)
        with self.assertRaises(ValueError):
            compile_protocol(em, sp_i)
        with self.assertRaises(ValueError):
            compile_protocol(em, project_id=OTHER_PID)


class Multilingual03CBindingTests(unittest.TestCase):
    def test_view_projection_admission_and_direction_contract_binding(self):
        contract = DirectionSetContract("my", directions=("zh-my", "my-zh"))
        v1 = make_view("zh-my", "general")
        v2 = make_view("my-zh", "general")
        adm = make_admission(("zh-my", "my-zh"), admitted=True)
        proj = ProjectionSpec(directions=("zh-my", "my-zh"), domain="general")
        em = new_eval_method(PID, "bound-eval", role="DEV_SELECTION", projection=proj,
                             direction_contract=contract, view_refs=[v2, v1], admission=adm,
                             metrics=["chrfpp"])
        self.assertEqual(set(em.directions), {"zh-my", "my-zh"})
        self.assertEqual(em.domains, ("general",))
        self.assertEqual(em.references["admission_digest"], adm.digest)
        self.assertEqual(em.references["projection_digest"], proj.spec_digest)
        self.assertEqual(em.references["dataset_digest"], v1.dataset_digest)
        self.assertEqual(em.direction_contract_digest, contract.contract_digest)
        pd = compile_protocol(em, SelectionPolicy(project_id=PID))

        rows = make_rows(["zh-my", "my-zh"], per_dir=2, domains=("general",))
        outs_b = outputs_for(rows, "base")
        outs_c = outputs_for(rows, "exact")
        sb = score_directional_contract(pd, rows, outs_b, B_MD, contract)
        sc = score_directional_contract(pd, rows, outs_c, C_MD, contract)
        # Explicit view binding matching pins passes view check.
        ok = compare_with_protocol(sb, sc, pd, view_refs=[v1, v2])
        self.assertNotIn("REFERENCE_VIEW_MISMATCH", ok["reasons"])
        self.assertTrue(ok["gate"]["passed"])
        # Swapped/mismatched ViewRef identity fails closed without promotion.
        v_bad = make_view("zh-my", "general", mapping_seed="map-changed")
        bad = compare_with_protocol(sb, sc, pd, view_refs=[v_bad, v2])
        self.assertIn("REFERENCE_VIEW_MISMATCH", bad["reasons"])
        self.assertFalse(bad["arms_matched"])
        self.assertEqual(bad["outcome"], "INCOMPARABLE")
        self.assertNotEqual(bad["decision"], "RECOMMEND_CANDIDATE")
        # Canonical proposal round-trip preserves pinned views/contract/references digest.
        sp_round = SelectionPolicy(project_id=PID)
        pd_round = compile_protocol(em, sp_round)
        prop = em.to_proposal(sp_round)
        em_rt = eval_method_from_draft({"project_id": PID, "proposal": prop})
        sp_rt = selection_policy_from_draft({"project_id": PID, "proposal": prop})
        self.assertEqual(compile_protocol(em_rt, sp_rt).protocol_digest, pd_round.protocol_digest)
        # score() itself requires the pinned direction contract and rejects drifted controls.
        with self.assertRaises(ValueError):
            run_score(pd, rows, outs_b, B_MD)  # missing pinned direction_contract
        with self.assertRaises(ValueError):
            run_score(pd, rows, outs_b, B_MD, controls={"max_new_tokens": 999, "do_sample": False},
                      contract=contract)

    def test_invalid_03c_bindings_rejected(self):
        v_zh = make_view("zh-my")
        v_en = make_view("zh-en")
        fit_view = make_view("zh-my", role="FIT")
        with self.assertRaises(ValueError):
            new_eval_method(PID, "m", view_refs=[fit_view])
        pending_adm = make_admission(admitted=False)
        with self.assertRaises(ValueError):
            new_eval_method(PID, "m", admission=pending_adm)
        ret_adm = make_admission(admitted=True, role="RETENTION")
        with self.assertRaises(ValueError):
            new_eval_method(PID, "m", admission=ret_adm)
        other_p_view = make_view("zh-my", project_id=OTHER_PID)
        with self.assertRaises(ValueError):
            new_eval_method(PID, "m", view_refs=[other_p_view])
        with self.assertRaises(ValueError):
            new_eval_method(PID, "m", view_refs=[v_en], directions=["zh-my", "my-zh"])
        v_other_ds = make_view("my-zh", dataset_digest="6" * 64)
        with self.assertRaises(ValueError):
            new_eval_method(PID, "m", view_refs=[v_zh, v_other_ds])
        contract = DirectionSetContract("my", directions=("zh-my", "my-zh"))
        with self.assertRaises(ValueError):
            new_eval_method(PID, "m", directions=["zh-my"], direction_contract=contract)


def score_directional_contract(pd, rows, outs, model_digest, contract):
    from xmodel_ext.evaluation.directional import score_directional
    return score_directional(manifest_for(rows), rows, H, pd, model_digest, outs,
                             contract=contract, route_digest=ROUTE_H, controls=pd.controls,
                             severe_labels=clear_labels(rows), family_resamples=0)


class EvaluationVersionStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "eval_versions.sqlite3"
        self.store = EvaluationProtocolStore(self.db_path)
        self.addCleanup(self.store.close)

    def test_append_only_versions_isolated_from_training_and_triggers(self):
        em1 = new_eval_method(PID, "ver-eval", revision=1, title="显示名",
                              decoding={"max_new_tokens": 32})
        em2 = em1.derive(decoding={"max_new_tokens": 64})
        self.store.save_eval_method(em1)
        # Immediate identical replay is idempotent (row count unchanged).
        self.store.save_eval_method(em1)
        self.assertEqual(len(self.store.history_eval_method(PID, "ver-eval")), 1)
        self.store.save_eval_method(em2, expected_revision=1)
        self.store.save_protocol(em2, new_selection_policy(PID, "trig-pol"), protocol_id="trig-pl")
        self.assertEqual(len(self.store.history_eval_method(PID, "ver-eval")), 2)
        self.assertEqual(self.store.get_eval_method(PID, "ver-eval").digest, em2.digest)
        self.assertEqual(self.store.get_eval_method(PID, "ver-eval", 1).digest, em1.digest)

        # Stale fork / replay of older revision cannot overwrite current pointer.
        fork = em1.derive(decoding={"max_new_tokens": 128})
        with self.assertRaises(StateConflict):
            self.store.save_eval_method(fork, expected_revision=1)
        with self.assertRaises(StateConflict):
            self.store.save_eval_method(em1)
        self.assertEqual(len(self.store.history_eval_method(PID, "ver-eval")), 2)

        # Own tables only; training method_revisions / model tables never created here.
        raw_db = sqlite3.connect(str(self.db_path))
        try:
            tables = {r[0] for r in raw_db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertIn("eval_method_revisions", tables)
            self.assertIn("protocol_revisions", tables)
            self.assertNotIn("method_revisions", tables)
            self.assertNotIn("runs", tables)
            # Immutable triggers block SQL UPDATE and DELETE on version rows.
            with self.assertRaises(sqlite3.IntegrityError):
                raw_db.execute("UPDATE eval_method_revisions SET title='mutated'")
            with self.assertRaises(sqlite3.IntegrityError):
                raw_db.execute("DELETE FROM eval_method_revisions")
            with self.assertRaises(sqlite3.IntegrityError):
                raw_db.execute("UPDATE protocol_revisions SET protocol_digest='" + "0" * 64 + "'")
        finally:
            raw_db.close()
        self.assertEqual(len(self.store.history_eval_method(PID, "ver-eval")), 2)
        # Training method catalog untouched.
        self.assertEqual(len(method_pool.catalog()["methods"]), 46)

    def test_protocol_versions_reopen_cursor_and_same_title_difference(self):
        sp = new_selection_policy(PID, "store-pol")
        em0 = new_eval_method(PID, "store-eval", decoding={"max_new_tokens": 32})
        r1 = self.store.save_protocol(em0, sp, protocol_id="pline", title="同名评测协议")
        em1 = em0.derive(decoding={"max_new_tokens": 64})
        r2 = self.store.save_protocol(em1, sp, protocol_id="pline", expected_revision=1,
                                      title="同名评测协议")
        self.assertEqual((r1["revision"], r2["revision"]), (1, 2))
        self.assertEqual(r1["title"], r2["title"])
        self.assertNotEqual(r1["protocol_digest"], r2["protocol_digest"])
        self.assertEqual(r2["parent_record_digest"], r1["digest"])
        # EvalMethod and SelectionPolicy versions pinned by the protocol are persisted too.
        self.assertEqual(self.store.get_eval_method(PID, "store-eval", 1).digest, em0.digest)
        self.assertEqual(self.store.get_selection_policy(PID, "store-pol").digest, sp.digest)

        # Persisted protocol can be loaded back as ProtocolDigest and verifies integrity.
        pd1_loaded = self.store.get_protocol_digest(PID, "pline", 1)
        self.assertEqual(pd1_loaded.protocol_digest, r1["protocol_digest"])
        self.assertEqual(pd1_loaded.controls["max_new_tokens"], 32)

        # Same-title search finds both; digest lookup finds exact semantic matches only.
        by_title = self.store.find_protocol_versions(PID, title="同名评测协议")
        self.assertEqual(len(by_title), 2)
        self.assertEqual(len({x["protocol_digest"] for x in by_title}), 2)
        by_dg = self.store.find_protocol_versions(PID, protocol_digest_value=r1["protocol_digest"])
        self.assertEqual(len(by_dg), 1)
        self.assertEqual(by_dg[0]["protocol_digest"], r1["protocol_digest"])

        # Add several separate protocol lines and paginate current heads.
        for i in range(5):
            em_i = new_eval_method(PID, f"list-eval-{i}", decoding={"max_new_tokens": 10 + i})
            self.store.save_protocol(em_i, sp, protocol_id=f"pline-{i}")
        page1 = self.store.list_protocols(PID, limit=2)
        self.assertEqual(len(page1["items"]), 2)
        self.assertIsNotNone(page1["next"])
        decoded = json.loads(base64.urlsafe_b64decode(
            page1["next"] + "=" * (-len(page1["next"]) % 4)).decode("utf-8"))
        self.assertIsInstance(decoded, list)
        self.assertEqual(len(decoded), 2)  # cursor carries exactly (created_at, id)
        self.assertTrue(all(isinstance(x, str) for x in decoded))

        seen, cur, pages = [], None, 0
        while True:
            pg = self.store.list_protocols(PID, cursor=cur, limit=2)
            seen.extend(x["id"] for x in pg["items"])
            pages += 1
            cur = pg["next"]
            if cur is None:
                break
        self.assertGreaterEqual(pages, 3)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(set(seen), {"pline", "pline-0", "pline-1", "pline-2", "pline-3", "pline-4"})

        # Durable reopen from same SQLite file preserves all version rows.
        self.store.close()
        reopened = EvaluationProtocolStore(self.db_path)
        try:
            hist = reopened.history_protocol(PID, "pline")
            self.assertEqual([h["revision"] for h in hist], [2, 1])
            self.assertEqual(hist[0]["protocol_digest"], r2["protocol_digest"])
            self.assertEqual(reopened.list_protocols(PID)["next"], None)
            self.assertEqual(len(reopened.list_protocols(PID)["items"]), 6)
            self.assertIsNotNone(reopened.list_protocols(PID, limit=2)["next"])
        finally:
            reopened.close()

    def test_cross_project_isolation_and_multi_instance_optimistic_concurrency(self):
        em1 = new_eval_method(PID, "conc-eval")
        self.store.save_eval_method(em1)
        with self.assertRaises(KeyError):
            self.store.get_eval_method(OTHER_PID, "conc-eval")
        self.assertEqual(self.store.list_protocols(OTHER_PID)["items"], [])

        other = EvaluationProtocolStore(self.db_path)
        try:
            fork_a = em1.derive(decoding={"max_new_tokens": 50})
            fork_b = em1.derive(decoding={"max_new_tokens": 90})
            self.store.save_eval_method(fork_a, expected_revision=1)
            with self.assertRaises(StateConflict):
                other.save_eval_method(fork_b, expected_revision=1)
        finally:
            other.close()
        self.assertEqual(len(self.store.history_eval_method(PID, "conc-eval")), 2)
        self.assertEqual(self.store.get_eval_method(PID, "conc-eval").digest, fork_a.digest)


class FixedProtocolComparisonTests(unittest.TestCase):
    def setUp(self):
        self.em = EvalMethod(
            project_id=PID, method_id="std-eval", title="固定中缅协议",
            metrics=["chrfpp", "chrf", "severe_rate", "completion_rate", "latency_ms_mean"],
            decoding={"max_new_tokens": 64, "do_sample": False, "batch_size": 1},
            directions=["zh-my", "my-zh"], domains=["*"])
        self.sp = SelectionPolicy(project_id=PID, policy_id="std-pol")
        self.pd = compile_protocol(self.em, self.sp)
        self.rows = make_rows(per_dir=3, domains=("general",))

    def test_positive_fixed_protocol_and_protocol_bound_score(self):
        outs_b = outputs_for(self.rows, "base")
        outs_c = outputs_for(self.rows, "exact")
        b = run_score(self.pd, self.rows, outs_b, B_MD)
        c = run_score(self.pd, self.rows, outs_c, C_MD)
        self.assertEqual(b.report["protocol_digest"], self.pd.protocol_digest)
        self.assertEqual(b.report["controls_digest"], self.pd.controls_digest)
        self.assertTrue(b.report["direction_coverage_complete"])
        self.assertEqual(b.report["missing_directions"], [])
        audit = protocol_comparability(b, c, protocol=self.pd)
        self.assertTrue(audit["comparable"])
        self.assertTrue(audit["arms_matched"])

        res = compare_with_protocol(b, c, self.pd)
        self.assertEqual(res["outcome"], "IMPROVED")
        self.assertEqual(res["decision"], "RECOMMEND_CANDIDATE")
        self.assertTrue(res["gate"]["passed"])
        self.assertEqual(res["adoption"], "NOT_DETERMINED")
        self.assertFalse(res["auto_promote"])
        self.assertFalse(res["model_replaced"])
        self.assertTrue(res["human_adoption_required"])
        # Evidence never leaks reference or hypothesis text.
        raw = canonical(res).decode("utf-8")
        self.assertNotIn("参考译文", raw)
        self.assertNotIn("差异尾", raw)

        # compare_pair still returns legacy schema and accepts optional pinned protocol.
        pair = compare_pair(b, c, baseline_asset={"model_digest": B_MD, "file_bytes": 100},
                            candidate_asset={"model_digest": C_MD, "file_bytes": 80},
                            protocol=self.pd)
        self.assertEqual(pair["protocol_digest"], self.pd.protocol_digest)
        self.assertEqual(pair["scientific_adoption"], "NOT_DETERMINED")
        # Plain EvaluationProtocol from protocol_for interoperates too.
        ep = protocol_for("DEV_SELECTION", self.pd.specification)
        b2 = run_score(ep, self.rows, outputs_for(self.rows, "base"), B_MD, controls=self.pd.controls)
        c2 = run_score(ep, self.rows, outputs_for(self.rows, "exact"), C_MD, controls=self.pd.controls)
        res2 = compare_with_protocol(b2, c2, self.pd)
        self.assertEqual(res2["outcome"], "IMPROVED")
        self.assertTrue(res2["comparable"])
        self.assertEqual(res2["directions"], res["directions"])
        self.assertEqual(res2["gate"], res["gate"])
        # Explicit from_dict round-trips of EvalMethod and SelectionPolicy.
        self.assertEqual(EvalMethod.from_dict(self.em.to_dict()).to_dict(), self.em.to_dict())
        self.assertEqual(SelectionPolicy.from_dict(self.sp.to_dict()).to_dict(), self.sp.to_dict())

    def test_reference_text_change_changes_manifest_and_blocks_comparison(self):
        # Same n, same ids, same direction/domain — only reference text differs.
        rows_b = self.rows
        rows_c = [dict(r) for r in self.rows]
        rows_c[1] = {**rows_c[1], "target": "被悄悄改写的参考译文内容完全不同"}
        b = run_score(self.pd, rows_b, outputs_for(rows_b, "base"), B_MD)
        c = run_score(self.pd, rows_c, outputs_for(rows_c, "exact"), C_MD)
        self.assertNotEqual(b.report["manifest_digest"], c.report["manifest_digest"])
        self.assertEqual(b.report["directions"]["zh-my"]["n"], c.report["directions"]["zh-my"]["n"])
        audit = protocol_comparability(b, c, protocol=self.pd)
        self.assertFalse(audit["comparable"])
        self.assertIn("REFERENCE_SET_MISMATCH", audit["reasons"])
        res = compare_with_protocol(b, c, self.pd)
        self.assertEqual(res["outcome"], "INCOMPARABLE")
        self.assertFalse(res["gate"]["passed"])
        self.assertIsNone(res["directions"]["zh-my"]["delta_chrfpp"])

    def test_chat_text_reference_hints_bound(self):
        d = draft_eval_method_from_source(
            "评测规范", project_id=PID, method_id="ref-hint-eval",
            text=f"中缅双向 chrf++ NFKC 规范化 至少 5 条参考 manifest={H}")
        em = eval_method_from_draft(d)
        self.assertEqual(em.references["normalization"], "NFKC")
        self.assertEqual(em.references["min_reference_count"], 5)
        self.assertEqual(em.references["manifest_digest"], H)
        self.assertEqual(em.field_sources["references"]["origin"], "TEXT_EXTRACTION")
        self.assertIn("references", em.field_sources)

    def test_same_name_protocol_differences_never_comparable_or_promoted(self):
        cases = [
            (self.em.derive(title="固定中缅协议", decoding={"max_new_tokens": 128}), self.sp),
            (self.em.derive(title="固定中缅协议",
                            metrics=[{"name": "chrfpp", "params": {"word_order": 0}}]), self.sp),
            (self.em.derive(title="固定中缅协议", references={"normalization": "NFKC"}), self.sp),
            (self.em, self.sp.derive(hard_constraints={"max_severe_rate": 0.5})),
        ]
        for em_b, sp_b in cases:
            pd_b = compile_protocol(em_b, sp_b)
            self.assertEqual(em_b.title, self.em.title)
            self.assertNotEqual(pd_b.protocol_digest, self.pd.protocol_digest)
            b = run_score(self.pd, self.rows, outputs_for(self.rows, "base"), B_MD)
            c = run_score(pd_b, self.rows, outputs_for(self.rows, "exact"), C_MD)
            audit = protocol_comparability(b, c, protocol=self.pd)
            self.assertFalse(audit["comparable"])
            self.assertFalse(audit["arms_matched"])
            self.assertIn("PROTOCOL_MISMATCH", audit["reasons"])
            self.assertEqual(len(audit["protocols"]), 2)
            res = compare_with_protocol(b, c, self.pd)
            self.assertEqual(res["outcome"], "INCOMPARABLE")
            self.assertFalse(res["comparable"])
            self.assertFalse(res["gate"]["passed"])
            self.assertEqual(res["decision"], "RETAIN_BASELINE")
            self.assertFalse(res["auto_promote"])
            self.assertEqual(res["adoption"], "NOT_DETERMINED")
            for d, dv in res["directions"].items():
                self.assertIsNone(dv["delta_chrfpp"])
                self.assertIsNone(dv["deltas"]["chrfpp"])
            with self.assertRaises(ValueError):
                compare_pair(b, c, baseline_asset={"model_digest": B_MD},
                             candidate_asset={"model_digest": C_MD}, protocol=self.pd)

        # Defense in depth: same protocol_digest claimed, but decoding/manifest drifted.
        b = run_score(self.pd, self.rows, outputs_for(self.rows, "base"), B_MD)
        c = run_score(self.pd, self.rows, outputs_for(self.rows, "exact"), C_MD)
        c_bad_ctrl = resign_score(c, lambda r: r.update(controls_digest=digest({"other": 1})))
        r_ctrl = compare_with_protocol(b, c_bad_ctrl, self.pd)
        self.assertEqual(r_ctrl["outcome"], "INCOMPARABLE")
        self.assertIn("DECODING_CONTROLS_MISMATCH", r_ctrl["reasons"])
        c_bad_man = resign_score(c, lambda r: r.update(manifest_digest="f" * 64))
        r_man = compare_with_protocol(b, c_bad_man, self.pd)
        self.assertEqual(r_man["outcome"], "INCOMPARABLE")
        self.assertIn("REFERENCE_SET_MISMATCH", r_man["reasons"])

    def test_denominator_change_and_row_swap_never_compared_or_zero_filled(self):
        b = run_score(self.pd, self.rows, outputs_for(self.rows, "base"), B_MD)
        # Case A: missing row -> n changes from 3 to 2 on zh-my.
        sub_rows = [r for r in self.rows if r["id"] != "r-0"]
        sub_ids = {r["id"] for r in sub_rows}
        sub_outs = [o for o in outputs_for(sub_rows, "exact") if o["id"] in sub_ids]
        c_sub = run_score(self.pd, sub_rows, sub_outs, C_MD)
        res = compare_with_protocol(b, c_sub, self.pd)
        self.assertFalse(res["comparable"])
        self.assertEqual(res["outcome"], "INCOMPARABLE")
        self.assertIn("DENOMINATOR_MISMATCH", res["reasons"])
        self.assertEqual(res["decision"], "RETAIN_BASELINE")
        d = res["directions"]["zh-my"]
        self.assertEqual(d["baseline_n"], 3)
        self.assertEqual(d["candidate_n"], 2)
        self.assertIsNone(d["n"])
        self.assertIsNone(d["delta_chrfpp"])
        # Audit denominator block uses None for inconsistent n, never 0.
        audit = protocol_comparability(b, c_sub, protocol=self.pd)
        self.assertIsNone(audit["denominators"]["zh-my"]["n"])
        self.assertEqual(audit["denominators"]["zh-my"]["n_by_model"][B_MD], 3)
        self.assertEqual(audit["denominators"]["zh-my"]["n_by_model"][C_MD], 2)

        # Case B: same n, same claimed manifest_digest, but swapped row id or group family.
        def swap_id(rep):
            rep["rows"][0]["id"] = "r-substituted-new-id"
        c_swap = resign_score(run_score(self.pd, self.rows, outputs_for(self.rows, "exact"), C_MD), swap_id)
        res_swap = compare_with_protocol(b, c_swap, self.pd)
        self.assertFalse(res_swap["comparable"])
        self.assertIn("DENOMINATOR_MISMATCH", res_swap["reasons"])
        self.assertEqual(res_swap["outcome"], "INCOMPARABLE")

        def swap_group(rep):
            rep["rows"][0]["group"] = "different-family"
        c_grp = resign_score(run_score(self.pd, self.rows, outputs_for(self.rows, "exact"), C_MD), swap_group)
        self.assertIn("DENOMINATOR_MISMATCH", compare_with_protocol(b, c_grp, self.pd)["reasons"])

        # Case C: missing reference coverage keys tampered (imputed references) never pass.
        def drop_ref(rep):
            sd = rep["directions"]["zh-my"]
            sd["missing_reference_count"] = 1
            sd["reference_count"] = sd["n"] - 1
        b_miss = resign_score(b, drop_ref)
        c_miss = resign_score(run_score(self.pd, self.rows, outputs_for(self.rows, "exact"), C_MD), drop_ref)
        r_ref = compare_with_protocol(b_miss, c_miss, self.pd)
        self.assertFalse(r_ref["gate"]["passed"])
        self.assertFalse(r_ref["reference_complete"])
        self.assertEqual(r_ref["outcome"], "MISSING_REFERENCE")
        self.assertNotEqual(r_ref["decision"], "RECOMMEND_CANDIDATE")
        # Reference floor min_reference_count enforced without fabricating rows.
        em_floor = self.em.derive(references={"min_reference_count": 10})
        pd_floor = compile_protocol(em_floor, self.sp)
        b_f = run_score(pd_floor, self.rows, outputs_for(self.rows, "base"), B_MD)
        c_f = run_score(pd_floor, self.rows, outputs_for(self.rows, "exact"), C_MD)
        r_floor = compare_with_protocol(b_f, c_f, pd_floor)
        self.assertIn("REFERENCE_COUNT_BELOW_MIN", r_floor["reasons"])
        self.assertFalse(r_floor["gate"]["passed"])

    def test_missing_direction_even_when_both_arms_lack_it_blocks_promotion(self):
        sub_rows = [r for r in self.rows if r["direction"] == "zh-my"]
        sub_ids = {r["id"] for r in sub_rows}
        outs_b = [o for o in outputs_for(sub_rows, "base") if o["id"] in sub_ids]
        outs_c = [o for o in outputs_for(sub_rows, "exact") if o["id"] in sub_ids]
        b = run_score(self.pd, sub_rows, outs_b, B_MD)
        c = run_score(self.pd, sub_rows, outs_c, C_MD)
        self.assertEqual(b.report["missing_directions"], ["my-zh"])
        self.assertFalse(b.report["direction_coverage_complete"])
        res = compare_with_protocol(b, c, self.pd)
        self.assertTrue(res["arms_matched"])
        self.assertFalse(res["comparable"])
        self.assertFalse(res["direction_coverage_complete"])
        self.assertEqual(res["outcome"], "MISSING_DIRECTION")
        self.assertIn("MISSING_REQUIRED_DIRECTION", res["reasons"])
        self.assertFalse(res["gate"]["passed"])
        self.assertEqual(res["decision"], "RETAIN_BASELINE")
        self.assertEqual(res["missing_directions"], ["my-zh"])
        self.assertIsNone(res["directions"]["my-zh"]["baseline_chrfpp"])
        self.assertIsNone(res["directions"]["my-zh"]["candidate_chrfpp"])
        self.assertIsNone(res["directions"]["my-zh"]["delta_chrfpp"])
        # Positive remaining direction really improved, proving gate not vacuous.
        self.assertGreater(res["directions"]["zh-my"]["delta_chrfpp"], 1.0)
        with self.assertRaises(ValueError):
            compare_pair(b, c, baseline_asset={"model_digest": B_MD},
                         candidate_asset={"model_digest": C_MD}, protocol=self.pd)
        # Asymmetric direction set also fails closed.
        b_full = run_score(self.pd, self.rows, outputs_for(self.rows, "base"), B_MD)
        r_asym = compare_with_protocol(b_full, c, self.pd)
        self.assertFalse(r_asym["comparable"])
        self.assertFalse(r_asym["gate"]["passed"])
        self.assertEqual(r_asym["decision"], "RETAIN_BASELINE")
        # score with pinned pd rejects undeclared direction rows rather than ignoring them.
        bad_rows = list(self.rows) + [dict(self.rows[0], id="extra-dir", direction="zh-en")]
        with self.assertRaises(ValueError):
            run_score(self.pd, bad_rows, outputs_for(self.rows, "base") + [
                {"id": "extra-dir", "text": "x", "status": "COMPLETE"}], B_MD)


class SemanticsMissingMetricAndAdoptionTests(unittest.TestCase):
    def setUp(self):
        self.rows = make_rows(per_dir=4, domains=("medical", "general"))

    def pd(self, metrics=("chrfpp", "severe_rate", "completion_rate"), hc=None, rk=None, fb=None,
           refs=None):
        em = EvalMethod(project_id=PID, method_id="sem-eval", metrics=list(metrics),
                        decoding={"max_new_tokens": 64, "do_sample": False},
                        directions=["zh-my", "my-zh"], references=refs or {})
        sp = SelectionPolicy(project_id=PID, policy_id="sem-pol", hard_constraints=hc,
                             ranking=rk, fallback=fb)
        return compile_protocol(em, sp)

    def test_unreviewed_partial_disputed_and_degraded_semantics_never_promote(self):
        pd = self.pd()
        b = run_score(pd, self.rows, outputs_for(self.rows, "base"), B_MD, labels="CLEAR")
        c_exact = outputs_for(self.rows, "exact")
        # Candidate completely unreviewed -> severe_rate None (never 0) and PENDING_REVIEW.
        c_unrev = run_score(pd, self.rows, c_exact, C_MD, labels=None)
        self.assertEqual(c_unrev.report["directions"]["zh-my"]["semantic_status"], "PENDING_REVIEW")
        self.assertIsNone(c_unrev.report["directions"]["zh-my"]["severe_rate"])
        r1 = compare_with_protocol(b, c_unrev, pd)
        self.assertEqual(r1["outcome"], "PENDING_REVIEW")
        self.assertFalse(r1["gate"]["passed"])
        self.assertIn("SEMANTIC_PENDING_REVIEW", r1["reasons"])
        self.assertNotEqual(r1["decision"], "RECOMMEND_CANDIDATE")
        self.assertIsNone(r1["directions"]["zh-my"]["candidate_severe_rate"])
        self.assertIsNone(r1["directions"]["zh-my"]["candidate_metrics"]["severe_rate"])

        # Partial adjudication.
        partial_lbl = {self.rows[0]["id"]: "CLEAR"}
        c_part = run_score(pd, self.rows, c_exact, C_MD, labels=partial_lbl)
        self.assertEqual(compare_with_protocol(b, c_part, pd)["outcome"], "PENDING_REVIEW")
        # Disputed adjudication.
        disp_lbl = clear_labels(self.rows)
        disp_lbl[self.rows[0]["id"]] = "DISPUTED"
        c_disp = run_score(pd, self.rows, c_exact, C_MD, labels=disp_lbl)
        self.assertEqual(compare_with_protocol(b, c_disp, pd)["outcome"], "PENDING_REVIEW")
        # Baseline unreviewed while candidate reviewed -> also cannot promote.
        b_unrev = run_score(pd, self.rows, outputs_for(self.rows, "base"), B_MD, labels=None)
        c_rev = run_score(pd, self.rows, c_exact, C_MD, labels="CLEAR")
        r_base = compare_with_protocol(b_unrev, c_rev, pd)
        self.assertEqual(r_base["outcome"], "PENDING_REVIEW")
        self.assertFalse(r_base["gate"]["passed"])
        # Severe semantic degradation is a failed gate, not 'pending'.
        sev_lbl = clear_labels(self.rows)
        sev_lbl[self.rows[0]["id"]] = "SEVERE"
        c_sev = run_score(pd, self.rows, c_exact, C_MD, labels=sev_lbl)
        r_sev = compare_with_protocol(b, c_sev, pd)
        self.assertEqual(r_sev["outcome"], "HARD_CONSTRAINT_FAILED")
        self.assertIn("SEMANTIC_DEGRADED", r_sev["reasons"])
        self.assertFalse(r_sev["gate"]["passed"])

    def test_missing_comet_and_partial_latency_never_zero_filled(self):
        pd = self.pd(metrics=["chrfpp", "comet"], hc={"min_comet": 0.6})
        b = run_score(pd, self.rows, outputs_for(self.rows, "base"), B_MD)
        c = run_score(pd, self.rows, outputs_for(self.rows, "exact"), C_MD)
        self.assertIsNone(c.report["directions"]["zh-my"]["metric_values"]["comet"])
        sc_card = scorecard_for(c, pd)
        self.assertIsNone(sc_card["directions"]["zh-my"]["metrics"]["comet"])
        self.assertIn("comet", sc_card["directions"]["zh-my"]["missing_metrics"])

        r_missing = compare_with_protocol(b, c, pd)
        self.assertEqual(r_missing["outcome"], "MISSING_METRIC")
        self.assertFalse(r_missing["gate"]["passed"])
        self.assertNotEqual(r_missing["decision"], "RECOMMEND_CANDIDATE")
        hc_res = r_missing["hard_constraints"]["results"][0]
        self.assertIsNone(hc_res["candidate"])
        self.assertIsNone(hc_res["passed"])

        # Partial COMET supply (one direction only) still fails without zero-fill.
        half_extra = {"zh-my": {"comet": 0.9}}
        r_half = compare_with_protocol(b, c, pd, baseline_extra=half_extra, candidate_extra=half_extra)
        self.assertEqual(r_half["outcome"], "MISSING_METRIC")
        # Full external local COMET measurements -> can pass gate (still not adopted).
        b_extra = {d: {"comet": 0.70} for d in pd.directions}
        c_extra = {d: {"comet": 0.85} for d in pd.directions}
        r_full = compare_with_protocol(b, c, pd, baseline_extra=b_extra, candidate_extra=c_extra)
        self.assertTrue(r_full["gate"]["passed"])
        self.assertEqual(r_full["outcome"], "IMPROVED")
        self.assertEqual(r_full["adoption"], "NOT_DETERMINED")
        # Low candidate COMET fails numeric hard constraint with actual value shown.
        c_low = {d: {"comet": 0.4} for d in pd.directions}
        r_low = compare_with_protocol(b, c, pd, baseline_extra=b_extra, candidate_extra=c_low)
        self.assertEqual(r_low["outcome"], "HARD_CONSTRAINT_FAILED")
        self.assertEqual(r_low["hard_constraints"]["results"][0]["candidate"], 0.4)
        # Native chrF++ cannot be spoofed via extra_metrics.
        with self.assertRaises(ValueError):
            compare_with_protocol(b, c, pd, candidate_extra={"zh-my": {"chrfpp": 100.0}})

        # Partial latency observations (only 1 of 4 rows timed, low ms) must NOT pass ceiling.
        pd_lat = self.pd(hc={"max_latency_ms_mean": 50.0})
        b_lat = run_score(pd_lat, self.rows, outputs_for(self.rows, "base"), B_MD)
        c_lat = run_score(pd_lat, self.rows, outputs_for(self.rows, "exact", partial_latency=True), C_MD)
        self.assertIsNone(c_lat.report["directions"]["zh-my"]["metric_values"]["latency_ms_mean"])
        r_lat = compare_with_protocol(b_lat, c_lat, pd_lat)
        self.assertEqual(r_lat["outcome"], "MISSING_METRIC")
        self.assertFalse(r_lat["gate"]["passed"])
        self.assertIsNone(r_lat["hard_constraints"]["results"][0]["candidate"])

    def test_metric_vs_human_adoption_separation(self):
        pd = self.pd()
        b = run_score(pd, self.rows, outputs_for(self.rows, "base"), B_MD)
        c = run_score(pd, self.rows, outputs_for(self.rows, "exact"), C_MD)
        comp = compare_with_protocol(b, c, pd)
        self.assertEqual(comp["decision"], "RECOMMEND_CANDIDATE")
        self.assertEqual(comp["adoption"], "NOT_DETERMINED")
        self.assertFalse(comp["auto_promote"])
        self.assertFalse(comp["auto_adopt"])
        self.assertFalse(comp["model_replaced"])
        self.assertFalse(comp["training_authorized"])
        before = canonical(comp)

        rec = human_adoption_decision(comp, choice="ADOPT_CANDIDATE", actor="user:alice", confirmed=True)
        self.assertEqual(rec["choice"], "ADOPT_CANDIDATE")
        self.assertEqual(rec["target_model_digest"], C_MD)
        self.assertFalse(rec["applied"])
        self.assertFalse(rec["model_replaced"])
        self.assertTrue(rec["separate_from_metrics"])
        self.assertEqual(canonical(comp), before)
        self.assertEqual(comp["adoption"], "NOT_DETERMINED")

        for kw in ({"confirmed": False}, {"confirmed": 1}, {"actor_kind": "LLM"},
                   {"actor": "system"}, {"actor": "auto"}, {"choice": "AUTO"}):
            args = {"choice": "KEEP_BASELINE", "actor": "user:alice", "confirmed": True}
            args.update(kw)
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                human_adoption_decision(comp, **args)

        tampered = dict(comp, decision="HOLD")
        with self.assertRaises(ValueError):
            human_adoption_decision(tampered, choice="KEEP_BASELINE", actor="user:a", confirmed=True)

        # Unreviewed or incomparable comparisons reject ADOPT_CANDIDATE even for humans.
        c_unrev = run_score(pd, self.rows, outputs_for(self.rows, "exact"), C_MD, labels=None)
        comp_unrev = compare_with_protocol(b, c_unrev, pd)
        with self.assertRaises(ValueError):
            human_adoption_decision(comp_unrev, choice="ADOPT_CANDIDATE", actor="user:a", confirmed=True)
        keep = human_adoption_decision(comp_unrev, choice="KEEP_BASELINE", actor="user:a", confirmed=True)
        self.assertEqual(keep["target_model_digest"], B_MD)


class OutcomesFallbackAndDomainTests(unittest.TestCase):
    def setUp(self):
        self.rows = make_rows(per_dir=4, domains=("medical", "general"))

    def test_distinct_outcomes_and_baseline_fallback(self):
        pd = compile_protocol(
            EvalMethod(method_id="out-eval", directions=["zh-my", "my-zh"],
                       decoding={"max_new_tokens": 64, "do_sample": False}),
            SelectionPolicy())
        b_out = outputs_for(self.rows, "base")
        b = run_score(pd, self.rows, b_out, B_MD)

        # Exact tie -> NO_GAIN -> RETAIN_BASELINE (never switch on equal score).
        c_tie = run_score(pd, self.rows, b_out, C_MD)
        r_tie = compare_with_protocol(b, c_tie, pd)
        self.assertEqual(r_tie["outcome"], "NO_GAIN")
        self.assertEqual(r_tie["decision"], "RETAIN_BASELINE")
        self.assertIsNone(r_tie["recommended_model_digest"])
        self.assertEqual(r_tie["retained_model_digest"], B_MD)
        self.assertIn("NO_SCORE_MARGIN", r_tie["reasons"])

        # Partial improvement: only zh-my rows exact, my-zh unchanged base.
        mixed_texts = [r["target"] if r["direction"] == "zh-my" else r["target"][:3] + "差异尾"
                       for r in self.rows]
        c_mix_outs = [{"id": r["id"], "text": t, "status": "COMPLETE"}
                      for r, t in zip(self.rows, mixed_texts)]
        c_mix = run_score(pd, self.rows, c_mix_outs, C_MD)
        r_mix = compare_with_protocol(b, c_mix, pd)
        self.assertEqual(r_mix["outcome"], "PARTIAL_IMPROVEMENT")
        self.assertEqual(r_mix["decision"], "RETAIN_BASELINE")
        self.assertIsNone(r_mix["recommended_model_digest"])
        # Positive delta on zh-my is visible alongside flat my-zh; never averaged into a fake win.
        self.assertGreater(r_mix["directions"]["zh-my"]["delta_chrfpp"], 0)
        self.assertAlmostEqual(r_mix["directions"]["my-zh"]["delta_chrfpp"], 0.0, places=6)

        # Pure regression -> REGRESSED -> RETAIN_BASELINE.
        c_reg = run_score(pd, self.rows, outputs_for(self.rows, "wrong"), C_MD)
        r_reg = compare_with_protocol(b, c_reg, pd)
        self.assertEqual(r_reg["outcome"], "REGRESSED")
        self.assertEqual(r_reg["decision"], "RETAIN_BASELINE")
        self.assertLess(r_reg["directions"]["zh-my"]["delta_chrfpp"], 0)

        # Hard constraint failure on completion despite high chrF++ -> RETAIN_BASELINE.
        pd_comp = compile_protocol(
            EvalMethod(method_id="hc-eval", directions=["zh-my", "my-zh"]),
            SelectionPolicy(hard_constraints={"min_completion_rate": 1.0}))
        b2 = run_score(pd_comp, self.rows, outputs_for(self.rows, "base"), B_MD)
        c2 = run_score(pd_comp, self.rows, outputs_for(self.rows, "partial_fail"), C_MD)
        r_hc = compare_with_protocol(b2, c2, pd_comp)
        self.assertEqual(r_hc["outcome"], "HARD_CONSTRAINT_FAILED")
        self.assertEqual(r_hc["decision"], "RETAIN_BASELINE")

        # Fallback policy HOLD on incomparable and on missing metric (both non-promoting).
        pd_hold = compile_protocol(
            EvalMethod(method_id="h-eval", metrics=["chrfpp", "comet"],
                       directions=["zh-my", "my-zh"]),
            SelectionPolicy(hard_constraints={"min_comet": 0.5},
                            fallback={"on_incomparable": "HOLD", "on_missing_metric": "HOLD"}))
        b_h = run_score(pd_hold, self.rows, b_out, B_MD)
        c_h = run_score(pd_hold, self.rows, outputs_for(self.rows, "exact"), C_MD)
        r_hold_miss = compare_with_protocol(b_h, c_h, pd_hold)
        self.assertEqual(r_hold_miss["outcome"], "MISSING_METRIC")
        self.assertEqual(r_hold_miss["decision"], "HOLD")
        self.assertFalse(r_hold_miss["auto_promote"])
        other_pd = compile_protocol(EvalMethod(method_id="other", directions=["zh-my", "my-zh"]))
        b_other = run_score(other_pd, self.rows, b_out, B_MD)
        r_hold_inc = compare_with_protocol(b_other, c_h, pd_hold)
        self.assertEqual(r_hold_inc["outcome"], "INCOMPARABLE")
        self.assertEqual(r_hold_inc["decision"], "HOLD")
        self.assertIsNone(r_hold_inc["recommended_model_digest"])

        # Batch anomaly fallback resolves to batch size 1.
        pd_b = compile_protocol(EvalMethod(method_id="b-eval", decoding={"batch_size": 8}))
        self.assertEqual(pd_b.decoding["batch_size"], 8)
        rb = resolve_batch_size(pd_b, batch_anomaly=True)
        self.assertEqual(rb["batch_size"], 1)
        self.assertTrue(rb["fallback_applied"])
        rn = resolve_batch_size(pd_b, batch_anomaly=False)
        self.assertEqual(rn["batch_size"], 8)
        self.assertFalse(rn["fallback_applied"])

    def test_domain_breakdown_regression_and_missing_domain(self):
        pd = compile_protocol(
            EvalMethod(method_id="dom-eval", domains=["medical", "general"],
                       directions=["zh-my", "my-zh"]),
            SelectionPolicy(hard_constraints=[
                {"name": "no-domain-chrfpp-drop", "metric": "chrfpp", "mode": "DELTA",
                 "value": 0.0, "scope": "domain"}]))
        b = run_score(pd, self.rows, outputs_for(self.rows, "base"), B_MD)
        # Candidate: general exact (improves), medical wrong (regresses).
        outs = []
        for r in self.rows:
            t = r["target"] if r["domain"] == "general" else "错误医疗翻译xyz"
            outs.append({"id": r["id"], "text": t, "status": "COMPLETE"})
        c = run_score(pd, self.rows, outs, C_MD)
        self.assertTrue(c.report["domain_coverage_complete"])
        self.assertEqual(c.report["domain_metrics"]["zh-my"]["medical"]["n"], 2)
        self.assertIn("metric_values", c.report["domain_metrics"]["zh-my"]["medical"])
        res = compare_with_protocol(b, c, pd)
        self.assertFalse(res["gate"]["passed"])
        self.assertNotEqual(res["decision"], "RECOMMEND_CANDIDATE")
        # Domain detail exposes per-domain regression and gain separately (never averaged away).
        self.assertLess(res["domain_comparisons"]["zh-my"]["medical"]["deltas"]["chrfpp"], 0)
        self.assertGreater(res["domain_comparisons"]["zh-my"]["general"]["deltas"]["chrfpp"], 0)
        med_fails = [x for x in res["hard_constraints"]["results"]
                     if x["scope"] == "domain" and "|medical" in x["scope_key"] and x["passed"] is False]
        self.assertTrue(med_fails)

        # Missing required domain in domain_metrics (with matching row denominators) -> MISSING_DOMAIN.
        def drop_dom(rep):
            for d in rep["domain_metrics"]:
                rep["domain_metrics"][d].pop("medical", None)
        c_nodom = resign_score(c, drop_dom)
        # Use an all-improved candidate for clean comparison (semantics reviewed, only domain key removed).
        c_all_good = resign_score(run_score(pd, self.rows, outputs_for(self.rows, "exact"), C_MD), drop_dom)
        r_nd = compare_with_protocol(b, c_all_good, pd)
        self.assertEqual(r_nd["outcome"], "MISSING_DOMAIN")
        self.assertFalse(r_nd["domain_coverage_complete"])
        self.assertFalse(r_nd["gate"]["passed"])
        self.assertIsNone(r_nd["domain_comparisons"]["zh-my"]["medical"]["candidate_metrics"]["chrfpp"])

    def test_rank_candidates_gate_first_pareto_and_missing_ranking_metric(self):
        pd = compile_protocol(
            EvalMethod(method_id="rk-eval", metrics=["chrfpp", "comet", "latency_ms_mean"],
                       directions=["zh-my", "my-zh"]),
            SelectionPolicy(ranking=[{"metric": "chrfpp", "direction": "higher"},
                                     {"metric": "latency_ms_mean", "direction": "lower"}]))
        b = run_score(pd, self.rows, outputs_for(self.rows, "base"), B_MD)
        c1 = run_score(pd, self.rows, outputs_for(self.rows, "exact"), C_MD)
        # c2 has unreviewed semantics -> ineligible despite perfect chrfpp.
        c2 = run_score(pd, self.rows, outputs_for(self.rows, "exact"), D_MD, labels=None)
        # c3 has intermediate quality and faster latency -> tradeoff on Pareto frontier.
        c3_outs = []
        for r in self.rows:
            c3_outs.append({"id": r["id"], "text": r["target"][:-2], "status": "COMPLETE",
                            "latency_ms": 2, "generated_tokens": 6})
        c3 = run_score(pd, self.rows, c3_outs, E_MD)
        rk = rank_candidates([c1, c2, c3], pd, b)
        self.assertIn(C_MD, rk["ranked"])
        self.assertIn(E_MD, rk["ranked"])
        self.assertNotIn(D_MD, rk["ranked"])
        e2 = next(e for e in rk["entries"] if e["model_digest"] == D_MD)
        self.assertFalse(e2["eligible"])
        self.assertIn("SEMANTIC_PENDING_REVIEW", e2["reasons"])
        self.assertEqual(rk["adoption"], "NOT_DETERMINED")
        self.assertFalse(rk["auto_promote"])
        self.assertEqual(set(rk["pareto_frontier"]), {C_MD, E_MD})
        self.assertIn(rk["best_metric_candidate"], rk["ranked"])

        # Missing COMET in ranking criteria keeps candidate ineligible (never ranked as 0).
        pd_comet = compile_protocol(
            EvalMethod(method_id="rk-comet", metrics=["comet"], directions=["zh-my", "my-zh"]),
            SelectionPolicy(ranking=[{"metric": "comet", "direction": "higher"}]))
        b_co = run_score(pd_comet, self.rows, outputs_for(self.rows, "base"), B_MD)
        c_co = run_score(pd_comet, self.rows, outputs_for(self.rows, "exact"), C_MD)
        rk_co = rank_candidates([c_co], pd_comet, b_co)
        self.assertEqual(rk_co["ranked"], [])
        self.assertIn("MISSING_RANKING_METRIC:comet", rk_co["entries"][0]["reasons"])
        # Supplying declared external COMET makes it eligible once it beats baseline.
        b_extra = {d: {"comet": 0.7} for d in pd_comet.directions}
        c_extra = {d: {"comet": 0.9} for d in pd_comet.directions}
        rk_co2 = rank_candidates([c_co], pd_comet, b_co, candidate_extra={C_MD: c_extra},
                                 baseline_extra=b_extra)
        self.assertEqual(rk_co2["ranked"], [C_MD])

    def test_metric_value_and_vocabulary_closed(self):
        from xmodel_ext.evaluation.protocol import DECISION_STATES
        # Missing/partial summaries return None, never 0.
        self.assertIsNone(metric_value({}, "chrfpp"))
        self.assertIsNone(metric_value({"n": 4, "severe_rate": None}, "severe_rate"))
        partial_res = {"n": 4, "resources": {"latency_ms_total": 2.0, "latency_n": 1}}
        self.assertIsNone(metric_value(partial_res, "latency_ms_mean"))
        full_res = {"n": 4, "resources": {"latency_ms_total": 20.0, "latency_n": 4}}
        self.assertEqual(metric_value(full_res, "latency_ms_mean"), 5.0)
        # Every decision/outcome produced across our scenarios belongs to declared vocabulary.
        pd = compile_protocol(
            EvalMethod(method_id="vocab", metrics=["chrfpp", "comet"], directions=["zh-my", "my-zh"]),
            SelectionPolicy(hard_constraints={"min_comet": 0.5}))
        b = run_score(pd, self.rows, outputs_for(self.rows, "base"), B_MD)
        scenarios = [
            run_score(pd, self.rows, outputs_for(self.rows, "exact"), C_MD),  # missing comet
            run_score(pd, self.rows, outputs_for(self.rows, "base"), D_MD, labels=None),  # unreviewed
        ]
        for s in scenarios:
            r = compare_with_protocol(b, s, pd)
            self.assertIn(r["outcome"], OUTCOME_STATES)
            self.assertIn(r["decision"], DECISION_STATES)
            self.assertNotEqual(r["decision"], "RECOMMEND_CANDIDATE")


if __name__ == "__main__":
    unittest.main()
