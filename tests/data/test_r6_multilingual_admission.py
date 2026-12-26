"""R6 03C multilingual master views, isolation and FIT/protected admission tests.

CPU-only offline synthetic fixtures. Never touches network, GPU or sealed evaluation
bodies; protected-set assertions prove verification consumes signed commitments only.
"""
from __future__ import annotations

from hashlib import sha256 as hash_sha256
from contextlib import closing
import hmac as hmac_mod
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from xmodel_ext.contracts import ContractError, canonical, digest
from xmodel_ext.contracts.directional import DirectionSetContract
from xmodel_ext.data.processing.multilingual import (
    Admission,
    ViewRef,
    check_pair_quality,
)
from xmodel_ext.data.registry import DatasetImportRegistry
from xmodel_ext.data.translation_corpus import (
    derive_multilingual_snapshot,
    isolate_role_master,
    project_multilingual_view as corpus_project_multilingual_view,
    read_snapshot,
    verify_multilingual_training_admission as corpus_verify_fit_admission,
)
from xmodel_ext.data.typed_registry import (
    ENV_ISOLATION_AUTHORITIES,
    ENV_ISOLATION_KEY_HEX,
    IsolationCredentialVerifier,
    TrainingAdmissionVerifier,
    configure_multilingual_admission,
    configure_training_admission,
    load_startup_isolation_admission_from_env,
)

PROJECT = "p-r6-03c"
FAMILY_NS = "mt-r6-03c"
FIT_KEY = b"fit-startup-admission-key-32bytes!!"
ISO_KEY = b"iso-startup-isolation-key-32bytes!!!"
SELF_KEY = b"candidate-self-signing-key-32bytes!"
FIT_AUTHORITY = "external-fit-review-board"
ISO_AUTHORITY = "external-isolation-board"


def _h(text: str) -> str:
    return hash_sha256(text.encode("utf-8")).hexdigest()


def expr(eid, text, *, origin="imported", parents=(), producer="fixture-human"):
    return {
        "id": eid, "text": text, "sha256": _h(text), "origin": origin,
        "producer": producer, "parents": list(parents), "speakers": [],
    }


def make_unit(sid, family, texts, *, split="train", state="candidate", directions=None,
              statuses=None, constraints=None, producer="fixture-human", flags=(),
              original_split=None):
    eids = {lang: lang + "_e1" for lang in texts}
    langs = sorted(texts)
    allowed = None if directions is None else set(directions)
    statuses = statuses or {}
    alignments = []
    for a in langs:
        for b in langs:
            if a == b:
                continue
            pair = a + "-" + b
            if allowed is not None and pair not in allowed:
                continue
            alignments.append({
                "src": eids[a], "tgt": eids[b],
                "status": statuses.get((a, b), "checked"),
                "evidence": f"review {sid} {pair}",
            })
    if not alignments:
        a, b = langs[0], langs[1]
        alignments.append({"src": eids[a], "tgt": eids[b], "status": "pending",
                           "evidence": f"unreviewed {sid} {a}-{b}"})
    return {
        "schema_version": "1.0.0", "semantic_id": sid, "family_id": family,
        "domain": "business", "kind": "text", "split": split, "state": state,
        "synthetic": True, "training_admitted": False, "external_accepted": False,
        "admission_status": "PENDING_VERIFICATION",
        "sources": [{
            "dataset": "fixture_mt", "version": "1", "record_id": sid,
            "path": "fixture.jsonl", "file_sha256": "a" * 64, "row": 1,
            "direction": "parallel", "original_split": original_split or split,
            "original_family": family, "original_status": state,
        }],
        "expressions": {
            lang: [expr(eids[lang], text, producer=producer)] for lang, text in texts.items()
        },
        "alignments": alignments, "constraints": dict(constraints or {}), "flags": list(flags),
    }


def clean_texts(i, langs=("zh", "en", "my")):
    base = {
        "zh": f"请核对货物{i}的交付地址",
        "en": f"Please verify delivery address for item {i}",
        "my": f"ကုန်ပစ္စည်း {i} ၏ လိပ်စာကို အတည်ပြုပါ",
        "vi": f"Vui lòng xác nhận địa chỉ giao hàng mặt hàng {i}",
    }
    return {k: base[k] for k in langs}


def raw_jsonl(units):
    return b"".join(json.dumps(u, ensure_ascii=False).encode("utf-8") + b"\n" for u in units)


def six_train_units(n=4, producer="fixture-human"):
    return [make_unit(f"s{i}", f"f{i}", clean_texts(i), producer=producer)
            for i in range(1, n + 1)]


class QualityCheckTests(unittest.TestCase):
    def test_amount_currency_percent_and_number_checks(self):
        r = check_pair_quality("付款金额为5000元。", "付款金额为5000缅元。",
                               source_language="zh", target_language="zh")
        self.assertFalse(r["ok"])
        self.assertFalse(r["checks"]["amount"])
        self.assertTrue(any("CURRENCY" in c for c in r["codes"]))

        r2 = check_pair_quality("提高两个百分点。", "提高百分之二。",
                                source_language="zh", target_language="zh")
        self.assertFalse(r2["ok"])
        self.assertTrue(any("PERCENT" in c for c in r2["codes"]))

        ok = check_pair_quality("付款金额为5000元。", "ငွေပမာဏ ၅၀၀၀ ယွမ်ကို ပေးချေပါ။",
                                source_language="zh", target_language="my")
        self.assertTrue(ok["ok"], ok)

        bad_amt = check_pair_quality("支付300元。", "支付500元。",
                                     source_language="zh", target_language="zh")
        self.assertFalse(bad_amt["ok"])
        self.assertFalse(bad_amt["checks"]["amount"])

    def test_time_calendar_vs_workday_and_value_checks(self):
        r = check_pair_quality("请在五天内回复。", "请在五个工作日内回复。",
                               source_language="zh", target_language="zh")
        self.assertFalse(r["ok"])
        self.assertFalse(r["checks"]["time"])
        self.assertTrue(any("WORKDAY" in c or "TIME" in c for c in r["codes"]))

        r_en = check_pair_quality("Reply within five days.", "Reply within 5 working days.",
                                  source_language="en", target_language="en")
        self.assertFalse(r_en["ok"])
        self.assertFalse(r_en["checks"]["time"])

        r_val = check_pair_quality("请在3天内回复。", "Please reply within 7 days.",
                                   source_language="zh", target_language="en")
        self.assertFalse(r_val["ok"])
        self.assertFalse(r_val["checks"]["time"])

        ok = check_pair_quality("请在3天内回复。", "ကျေးဇူးပြု၍ ၃ ရက်အတွင်း အကြောင်းပြန်ပါ။",
                                source_language="zh", target_language="my")
        self.assertTrue(ok["ok"], ok)

    def test_negation_presence_and_removal_checks(self):
        for src, tgt, sl, tl in (
            ("请勿继续联系。", "请继续联系。", "zh", "zh"),
            ("Do not close the power.", "Close the power.", "en", "en"),
            ("请勿继续联系。", "ဆက်သွယ်ပါ။", "zh", "my"),
            ("请继续联系。", "请勿继续联系。", "zh", "zh"),
        ):
            r = check_pair_quality(src, tgt, source_language=sl, target_language=tl)
            self.assertFalse(r["ok"], (src, tgt, r))
            self.assertFalse(r["checks"]["negation"])
            self.assertIn("NEGATION_MISMATCH", r["codes"])

        ok_my = check_pair_quality("请勿继续联系。", "ကျေးဇူးပြု၍ မဆက်သွယ်ပါနဲ့။",
                                   source_language="zh", target_language="my")
        self.assertTrue(ok_my["checks"]["negation"], ok_my)
        ok_hello = check_pair_quality("你好，世界。", "မင်္ဂလာပါ။",
                                      source_language="zh", target_language="my")
        self.assertTrue(ok_hello["checks"]["negation"], ok_hello)

    def test_loanword_required_and_unexpected_borrowing_checks(self):
        missing = check_pair_quality(
            "请连接Wi-Fi网络。", "网络ကို ချိတ်ဆက်ပါ။",
            source_language="zh", target_language="my",
            constraints={"loanwords": "Wi-Fi"})
        self.assertFalse(missing["ok"])
        self.assertFalse(missing["checks"]["loanword"])
        self.assertTrue(any(c.startswith("LOANWORD") for c in missing["codes"]))

        borrowed_en = check_pair_quality(
            "Check the payment deadline now.",
            "payment deadline ကို စစ်ဆေးပါ။",
            source_language="en", target_language="my")
        self.assertFalse(borrowed_en["ok"])
        self.assertFalse(borrowed_en["checks"]["loanword"])

        han_in_my = check_pair_quality("请关闭电源。", "请关闭电源 ပိတ်ပါ။",
                                       source_language="zh", target_language="my")
        self.assertFalse(han_in_my["ok"])
        self.assertFalse(han_in_my["checks"]["loanword"])

        allowed = check_pair_quality(
            "插入SIM卡后重试。", "SIM ကတ်ကို ထည့်ပြီး ပြန်ကြိုးစားပါ။",
            source_language="zh", target_language="my",
            constraints={"loanwords": "SIM"})
        self.assertTrue(allowed["ok"], allowed)


class MasterAndProjectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.reg = DatasetImportRegistry(self.base / "reg", approved_roots=[self.base])
        self.fit_verifier = TrainingAdmissionVerifier(FIT_KEY, authorities=[FIT_AUTHORITY])
        self.iso_verifier = IsolationCredentialVerifier(ISO_KEY, authorities=[ISO_AUTHORITY])
        configure_multilingual_admission(self.reg, fit_verifier=self.fit_verifier,
                                         isolation_verifier=self.iso_verifier)

    def register_master(self, units, dataset_id="mlmaster"):
        return self.reg.register_multilingual_master(
            PROJECT, raw_jsonl(units), dataset_id=dataset_id, name="Master corpus")

    def issue_fit_cred(self, vr, *, authority=FIT_AUTHORITY, credential_id="cred-1", pairs=None):
        subj = self.reg.get_view_admission_subject(PROJECT, vr)
        return self.fit_verifier.issue(**subj, authority=authority,
                                       credential_id=credential_id, pairs=pairs)

    def test_register_from_03a_imported_dataset_revision(self):
        path = self.base / "units.jsonl"
        path.write_bytes(raw_jsonl(six_train_units(3)))
        pv = self.reg.preview(str(path), project_id=PROJECT, license="CC-BY-4.0")
        self.assertTrue(pv["usable"], pv["errors"])
        rev = self.reg.commit(pv, project_id=PROJECT)
        self.assertEqual(rev.ref.kind, "dataset")
        res = self.reg.project_multilingual_view(
            PROJECT, rev, ["zh-my", "my-zh"], "FIT", family_namespace=FAMILY_NS)
        self.assertEqual(len(res.view_refs), 2)
        self.assertEqual(res.missing_directions, [])
        for d in ("zh-my", "my-zh"):
            self.assertEqual(len(res.direction_rows[d]), 3)
            self.assertEqual(res.view_refs[d].direction, d)
            self.assertEqual(res.view_refs[d].role, "FIT")
            self.assertIsInstance(res.view_refs[d], ViewRef)
            self.assertIsInstance(res.admission_for(d), Admission)

    def test_malformed_master_snapshot_is_a_contract_error_not_a_decoder_crash(self):
        # Independent review (R2 03C P3): bytes and file sources alike fail closed.
        broken = self.base / "broken.jsonl"
        for label, raw in (("json", b'{"semantic_id": \n'), ("utf8", b'{"a":"\xff\xfe"}\n'),
                           ("structure", b'[]\n'), ("blank", b'{}\n\n{"a":1}\n')):
            with self.subTest(label):
                broken.write_bytes(raw)
                for source in (raw, broken):
                    with self.assertRaises(ContractError) as ctx:
                        self.reg.register_multilingual_master(PROJECT, source, dataset_id="ml-bad")
                    self.assertNotIsInstance(ctx.exception, json.JSONDecodeError)
        self.assertEqual(self.reg.list_datasets(PROJECT)["items"], [])

    def test_zh_my_bidirectional_candidate_viewref_and_pending_admission(self):
        rev = self.register_master(six_train_units(4))
        proj = DirectionSetContract("my", directions=("zh-my", "my-zh"))
        res = self.reg.project_multilingual_view(PROJECT, rev, proj, "FIT",
                                                 family_namespace=FAMILY_NS, domain="business")
        self.assertEqual(set(res.view_refs), {"zh-my", "my-zh"})
        self.assertFalse(res.admission.admitted)
        self.assertIn("FIT_CREDENTIAL_MISSING", res.admission.reasons)
        for d in ("zh-my", "my-zh"):
            vr = res.view_refs[d]
            self.assertEqual(vr.project_id, PROJECT)
            self.assertEqual(vr.dataset_digest, rev.digest)
            self.assertEqual(vr.dataset_revision, rev.revision)
            self.assertEqual(vr.direction, d)
            self.assertEqual(vr.domain, "business")
            self.assertEqual(vr.role, "FIT")
            self.assertEqual(vr.directions, (d,))
            self.assertTrue(vr.partition)
            self.assertRegex(vr.mapping_digest, r"^[0-9a-f]{64}$")
            self.assertEqual(len(res.direction_rows[d]), 4)
            self.assertEqual(len(res.direction_mappings[d]), 4)
            self.assertEqual(res.coverage["by_direction"][d]["mapping_digest"], vr.mapping_digest)
            self.assertFalse(vr.to_dict().get("training_authorized", False))
            self.assertFalse(res.admission_for(d).admitted)
            self.assertEqual(ViewRef.from_dict(vr.to_dict()), vr)

        res2 = self.reg.project_multilingual_view(PROJECT, rev, proj, "FIT",
                                                  family_namespace=FAMILY_NS, domain="business")
        self.assertEqual({d: v.to_dict() for d, v in res2.view_refs.items()},
                         {d: v.to_dict() for d, v in res.view_refs.items()})

        spec_s = {"directions": ["zh-my"], "sampling": {"method": "seeded", "count": 2, "seed": 11}}
        sres = self.reg.project_multilingual_view(
            PROJECT, rev, spec_s, "FIT", family_namespace=FAMILY_NS)
        self.assertEqual(len(sres.direction_rows["zh-my"]), 2)
        self.assertEqual(sres.view_ref.sampling["method"], "seeded")
        sres_again = self.reg.project_multilingual_view(
            PROJECT, rev, spec_s, "FIT", family_namespace=FAMILY_NS)
        self.assertEqual(sres_again.view_ref, sres.view_ref)
        self.assertNotEqual(sres.view_ref.digest, res.view_refs["zh-my"].digest)

    def test_six_direction_projection_counts_mappings_and_fit_credentials(self):
        units = six_train_units(5)
        units[0] = make_unit("s1", "f1", {"zh": units[0]["expressions"]["zh"][0]["text"],
                                          "my": units[0]["expressions"]["my"][0]["text"]},
                             directions=("zh-my", "my-zh"))
        rev = self.register_master(units)
        contract = DirectionSetContract("my")
        res = self.reg.project_multilingual_view(PROJECT, rev, contract, "FIT",
                                                 family_namespace=FAMILY_NS)
        self.assertEqual(len(res.view_refs), 6)
        self.assertEqual(res.missing_directions, [])
        self.assertEqual(len(res.direction_rows["zh-my"]), 5)
        self.assertEqual(len(res.direction_rows["my-zh"]), 5)
        for d in ("zh-en", "en-zh", "en-my", "my-en"):
            self.assertEqual(len(res.direction_rows[d]), 4, d)
        self.assertTrue(res.coverage["complete"])
        self.assertEqual(res.coverage["totals"]["rows"], 5 + 5 + 4 * 4)

        creds = {d: self.issue_fit_cred(vr, credential_id="fit-" + d)
                 for d, vr in res.view_refs.items()}
        checked = self.reg.verify_view_admission(PROJECT, res.view_refs["zh-my"],
                                                 credential=creds["zh-my"])
        self.assertTrue(checked.admitted, checked.to_dict())
        self.assertEqual(checked.decision, "ADMITTED")
        loaded = self.reg.load_multilingual_for_training(
            PROJECT, res.view_refs["zh-my"], credential=creds["zh-my"])
        self.assertEqual(len(loaded["rows"]), 5)
        self.assertFalse(loaded["admission"]["training_authorized"])

        for d, vr in res.view_refs.items():
            self.assertTrue(self.reg.verify_multilingual_training_admission(
                PROJECT, vr, credential=creds[d]).admitted)

        res_adm = self.reg.project_multilingual_view(PROJECT, rev, contract, "FIT",
                                                     family_namespace=FAMILY_NS, credentials=creds)
        self.assertTrue(res_adm.admission.admitted, res_adm.admission.to_dict())
        for d in contract.directions:
            self.assertTrue(res_adm.admission_for(d).admitted)

    def test_missing_language_missing_alignment_and_direction_gaps(self):
        units = [
            make_unit("s1", "f1", clean_texts(1, ("zh", "my"))),
            make_unit("s2", "f2", clean_texts(2, ("zh", "my"))),
        ]
        rev = self.register_master(units)
        res = self.reg.project_multilingual_view(PROJECT, rev, DirectionSetContract("my"),
                                                 "FIT", family_namespace=FAMILY_NS)
        self.assertEqual(set(res.present_directions), {"zh-my", "my-zh"})
        self.assertEqual(set(res.missing_directions), {"zh-en", "en-zh", "en-my", "my-en"})
        for d in ("zh-en", "en-zh", "en-my", "my-en"):
            self.assertIn(d, res.gaps)
            self.assertEqual(res.gaps[d]["reason"], "MISSING_LANGUAGE", res.gaps[d])
            self.assertIn("en", res.gaps[d]["missing_languages"])
            self.assertNotIn(d, res.view_refs)
        self.assertFalse(res.coverage["complete"])
        with self.assertRaises(ContractError):
            res.require_complete()
        single_missing = self.reg.project_multilingual_view(
            PROJECT, rev, "en-my", "FIT", family_namespace=FAMILY_NS)
        vr, adm = single_missing
        self.assertIsNone(vr)
        self.assertFalse(adm.admitted)
        self.assertFalse(single_missing.admission.admitted)

        rev_units = [
            make_unit("r1", "rf1", clean_texts(11), directions=("zh-my",)),
            make_unit("r2", "rf2", clean_texts(12), directions=("zh-my",)),
        ]
        rev2 = self.register_master(rev_units, dataset_id="reversed-only")
        rres = self.reg.project_multilingual_view(PROJECT, rev2, ["zh-my", "my-zh"], "FIT",
                                                  family_namespace=FAMILY_NS)
        self.assertIn("zh-my", rres.view_refs)
        self.assertNotIn("my-zh", rres.view_refs)
        self.assertIn(rres.gaps["my-zh"]["reason"], ("MISSING_ALIGNMENT", "UNCHECKED_ALIGNMENT"))

        vres = self.reg.project_multilingual_view(PROJECT, rev, ["zh-vi"], "FIT",
                                                  family_namespace=FAMILY_NS)
        self.assertEqual(vres.missing_directions, ["zh-vi"])
        self.assertEqual(vres.gaps["zh-vi"]["reason"], "MISSING_LANGUAGE")

    def test_add_language_derives_revision_and_preserves_old_views_and_pairs(self):
        units = six_train_units(3)
        rev1 = self.reg.register_multilingual_master(
            PROJECT, raw_jsonl(units), dataset_id="multirev", name="Master")
        res1 = self.reg.project_multilingual_view(
            PROJECT, rev1, ["zh-my", "my-zh"], "FIT", family_namespace=FAMILY_NS)
        vr_old = res1.view_refs["zh-my"]
        cred_old = self.issue_fit_cred(vr_old, credential_id="old-fit-cred")
        self.assertTrue(self.reg.verify_multilingual_training_admission(
            PROJECT, vr_old, credential=cred_old).admitted)

        explicit_add = {}
        for i, st in ((1, "checked"), (2, "pending"), (3, "checked")):
            vid = f"vi_e{i}"
            explicit_add[f"s{i}"] = {
                "expressions": {"vi": [{
                    "id": vid, "text": f"Xác nhận địa chỉ {i}", "origin": "imported",
                    "producer": "native-vi-reviewer", "parents": [], "speakers": [],
                }]},
                "alignments": [{"src": "zh_e1", "tgt": vid, "status": st,
                                "evidence": f"vi alignment evidence {i}"}],
            }
        orig_snap = read_snapshot(raw_jsonl(units))
        pure_snap = derive_multilingual_snapshot(orig_snap, explicit_add)
        self.assertEqual(orig_snap.units, units)  # pure derivation never mutates input
        self.assertEqual(len(pure_snap.units), len(orig_snap.units))
        for old_u, new_u in zip(orig_snap.units, pure_snap.units):
            for lang, old_exprs in old_u["expressions"].items():
                self.assertEqual(new_u["expressions"][lang][:len(old_exprs)], old_exprs)

        rev2 = self.reg.derive_multilingual_master(PROJECT, rev1, explicit_add)
        self.assertEqual(rev2.revision, rev1.revision + 1)
        self.assertNotEqual(rev2.digest, rev1.digest)
        self.assertEqual(rev2["base_revision"], rev1.revision)
        self.assertIn("vi", rev2["multilingual_master"]["languages"])

        again_rev1 = self.reg.get_dataset(PROJECT, rev1.id, revision=rev1.revision)
        self.assertEqual(again_rev1.to_dict(), rev1.to_dict())
        self.assertEqual(self.reg.get_dataset(PROJECT, rev1.id).revision, rev2.revision)

        self.assertEqual(self.reg.get_view_ref(PROJECT, vr_old.id, vr_old.revision).to_dict(),
                         vr_old.to_dict())
        old_recheck = self.reg.verify_multilingual_training_admission(
            PROJECT, vr_old, credential=cred_old)
        self.assertTrue(old_recheck.admitted, old_recheck.to_dict())

        res2 = self.reg.project_multilingual_view(
            PROJECT, rev2, ["zh-my", "zh-vi"], "FIT", family_namespace=FAMILY_NS)
        old_zh_my = {(m["semantic_id"], m["src"], m["tgt"]): (r["source"], r["target"])
                     for r, m in zip(res1.direction_rows["zh-my"], res1.direction_mappings["zh-my"])}
        new_zh_my = {(m["semantic_id"], m["src"], m["tgt"]): (r["source"], r["target"])
                     for r, m in zip(res2.direction_rows["zh-my"], res2.direction_mappings["zh-my"])}
        self.assertEqual(old_zh_my, new_zh_my)
        self.assertEqual(len(res2.direction_rows["zh-vi"]), 2)
        self.assertEqual({m["semantic_id"] for m in res2.direction_mappings["zh-vi"]}, {"s1", "s3"})
        cross_cred = self.reg.verify_multilingual_training_admission(
            PROJECT, res2.view_refs["zh-vi"], credential=cred_old)
        self.assertFalse(cross_cred.admitted)


class IsolationAndAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.reg = DatasetImportRegistry(self.base / "reg", approved_roots=[self.base])
        self.fit_verifier = TrainingAdmissionVerifier(FIT_KEY, authorities=[FIT_AUTHORITY])
        self.iso_verifier = IsolationCredentialVerifier(ISO_KEY, authorities=[ISO_AUTHORITY])
        configure_multilingual_admission(self.reg, fit_verifier=self.fit_verifier,
                                         isolation_verifier=self.iso_verifier)

    def issue_fit_cred(self, vr, *, authority=FIT_AUTHORITY, credential_id="cred-1", pairs=None):
        subj = self.reg.get_view_admission_subject(PROJECT, vr)
        return self.fit_verifier.issue(**subj, authority=authority,
                                       credential_id=credential_id, pairs=pairs)

    def test_family_and_semantic_isolation_happen_before_projection(self):
        units = [
            make_unit("s1", "f1", clean_texts(1)),
            make_unit("s2", "f-shared", clean_texts(2)),
            make_unit("d1", "f-shared", clean_texts(20, ("zh", "my")), split="dev", state="review"),
            make_unit("d2", "f-dev-only", clean_texts(21, ("zh", "my")), split="dev", state="review"),
            make_unit("s3", "f-dev-only", clean_texts(3)),
        ]
        path = self.base / "cross_family.jsonl"
        path.write_bytes(raw_jsonl(units))
        pv = self.reg.preview(str(path), project_id=PROJECT, license="CC-BY-4.0")
        rev = self.reg.commit(pv, project_id=PROJECT)
        res = self.reg.project_multilingual_view(
            PROJECT, rev, ["zh-my", "my-zh"], "FIT", family_namespace=FAMILY_NS)
        fit_sids = {m["semantic_id"] for m in res.direction_mappings["zh-my"]}
        fit_fams = {m["family_id"] for m in res.direction_mappings["zh-my"]}
        self.assertEqual(fit_sids, {"s1"})
        self.assertNotIn("f-shared", fit_fams)
        self.assertNotIn("f-dev-only", fit_fams)
        self.assertTrue(res.isolation_summary["excluded_count"] == 2)
        self.assertEqual({e["semantic_id"] for e in res.isolation_summary["exclusions"]},
                         {"s2", "s3"})
        self.assertEqual(len(res.direction_rows["zh-my"]), 1)

        iso = isolate_role_master(units, role="FIT")
        self.assertEqual({u["semantic_id"] for u in iso.units}, {"s1"})
        self.assertTrue(any("FAMILY_CROSS_ROLE" in r for ex in iso.exclusions for r in ex["reasons"]))

    def test_reverse_leakage_detected_across_roles_and_credentials(self):
        # Reversed-side normalized text overlap between master FIT train unit and test unit.
        zh_shared = "请核对货物777的交付地址"
        my_shared = "ကုန်ပစ္စည်း 777 ၏ လိပ်စာကို အတည်ပြုပါ"
        train_u = make_unit("tr-1", "fam-tr-1", {"zh": zh_shared, "my": my_shared}, split="train")
        test_u = make_unit("te-1", "fam-te-1", {"zh": zh_shared, "my": my_shared},
                           split="test", state="review")
        units = six_train_units(2) + [train_u, test_u]
        path = self.base / "reverse_leak.jsonl"
        path.write_bytes(raw_jsonl(units))
        pv = self.reg.preview(str(path), project_id=PROJECT, license="CC-BY-4.0")
        rev = self.reg.commit(pv, project_id=PROJECT)
        # Also external protected credential whose my-zh prompt text equals FIT my target.
        clean_res = self.reg.project_multilingual_view(
            PROJECT, rev, "zh-my", "FIT", family_namespace=FAMILY_NS)
        vr = clean_res.view_ref
        fit_sids = {m["semantic_id"] for m in clean_res.direction_mappings["zh-my"]}
        self.assertNotIn("tr-1", fit_sids)  # excluded before projection due to cross-role text
        self.assertTrue(any("REVERSE_LEAKAGE" in ex["reasons"] or
                            "CROSS_ROLE_TEXT_LEAKAGE" in ex["reasons"]
                            for ex in clean_res.isolation_summary["exclusions"]
                            if ex["semantic_id"] == "tr-1"))

        cred = self.issue_fit_cred(vr)
        self.assertTrue(self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=cred).admitted)
        fit_row = clean_res.direction_rows["zh-my"][0]
        iso_cred = self.iso_verifier.issue(
            project=PROJECT, role="INDEPENDENT_EVAL", direction="my-zh",
            dataset_digest=digest("external-protected-manifest"),
            mapping_digest=digest("external-protected-mapping"),
            partition="test", domain="business",
            semantic_ids=["ext-sem-1"], family_ids=["ext-fam-1"],
            direction_texts={"my-zh": {"source": [fit_row["target"]], "target": ["翻译目标句"]}},
            row_count=1, authority=ISO_AUTHORITY, credential_id="iso-reverse-leak")
        adm = self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=cred, protected_credentials=[iso_cred])
        self.assertFalse(adm.admitted, adm.to_dict())
        self.assertIn("REVERSE_LEAKAGE", adm.reasons)

    def test_quality_rejected_pairs_excluded_and_reported_with_direction_gaps(self):
        u_clean = make_unit("q-ok", "fq-ok", {
            "zh": "请核对交付地址。", "my": "လိပ်စာကို အတည်ပြုပါ။"})
        u_cur = make_unit("q-cur", "fq-cur", {
            "zh": "付款金额为5000元。", "my": "ငွေ ၅၀၀၀ ကျပ် ပေးပါ။"})
        u_neg = make_unit("q-neg", "fq-neg", {
            "zh": "请勿继续联系。", "my": "ဆက်သွယ်ပါ။"})
        u_time = make_unit("q-time", "fq-time", {
            "zh": "请在五天内回复。", "my": "ရုံးဖွင့်ရက် ၅ ရက်အတွင်း အကြောင်းပြန်ပါ။"})
        rev = self.reg.register_multilingual_master(
            PROJECT, raw_jsonl([u_clean, u_cur, u_neg, u_time]), dataset_id="quality-master")
        res = self.reg.project_multilingual_view(PROJECT, rev, ["zh-my", "my-zh"], "FIT",
                                                 family_namespace=FAMILY_NS)
        self.assertEqual(len(res.direction_rows["zh-my"]), 1)
        self.assertEqual(res.direction_mappings["zh-my"][0]["semantic_id"], "q-ok")
        rejected_codes = {c for r in res.quality_rejections for c in r["codes"]}
        self.assertIn("CURRENCY_MISMATCH", rejected_codes)
        self.assertIn("NEGATION_MISMATCH", rejected_codes)
        self.assertTrue(any("WORKDAY" in c or "TIME" in c for c in rejected_codes), rejected_codes)
        self.assertGreaterEqual(res.coverage["by_direction"]["zh-my"]["quality_rejected_count"], 3)

        rev_bad = self.reg.register_multilingual_master(
            PROJECT, raw_jsonl([u_cur, u_neg]), dataset_id="quality-all-bad")
        res_bad = self.reg.project_multilingual_view(PROJECT, rev_bad, "zh-my", "FIT",
                                                     family_namespace=FAMILY_NS)
        self.assertIsNone(res_bad.view_ref)
        self.assertEqual(res_bad.missing_directions, ["zh-my"])
        self.assertEqual(res_bad.gaps["zh-my"]["reason"], "QUALITY_CHECK_REJECTED")
        self.assertIn("CURRENCY_MISMATCH", res_bad.gaps["zh-my"]["quality_reasons"])

    def test_training_reverifies_fit_and_detects_parquet_and_mapping_tampering(self):
        rev = self.reg.register_multilingual_master(PROJECT, raw_jsonl(six_train_units(3)))
        res = self.reg.project_multilingual_view(PROJECT, rev, "zh-my", "FIT",
                                                 family_namespace=FAMILY_NS)
        vr = res.view_ref
        cred = self.issue_fit_cred(vr, pairs=[
            (m["semantic_id"], m["src"], m["tgt"]) for m in res.direction_mappings["zh-my"]])
        adm = self.reg.verify_multilingual_training_admission(PROJECT, vr, credential=cred)
        self.assertTrue(adm.admitted, adm.to_dict())
        self.assertFalse(adm.to_dict()["training_authorized"])

        narrow_pairs = [(m["semantic_id"], m["src"], m["tgt"])
                        for m in res.direction_mappings["zh-my"][:1]]
        narrow_cred = self.issue_fit_cred(vr, credential_id="narrow", pairs=narrow_pairs)
        narrow_adm = self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=narrow_cred)
        self.assertFalse(narrow_adm.admitted)
        self.assertIn("PAIR_NOT_IN_CREDENTIAL_WHITELIST", narrow_adm.reasons)

        manifest = self.reg.get_view_manifest(PROJECT, vr)
        pq_path = Path(self.reg.root) / manifest["parquet_relpath"]
        original = pq_path.read_bytes()
        self.assertTrue(pq_path.is_file())
        try:
            pq_path.write_bytes(original + b"tamper")
            bad = self.reg.verify_multilingual_training_admission(PROJECT, vr, credential=cred)
            self.assertFalse(bad.admitted, bad.to_dict())
            with self.assertRaises(ContractError):
                self.reg.load_multilingual_for_training(PROJECT, vr, credential=cred)
        finally:
            pq_path.write_bytes(original)
        self.assertTrue(self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=cred).admitted)

        bad_mapping = [dict(m, alignment_evidence="forged evidence")
                       for m in res.direction_mappings["zh-my"]]
        m_adm = self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=cred, mapping=bad_mapping)
        self.assertFalse(m_adm.admitted)

    def test_candidate_cannot_self_sign_and_wrong_credentials_fail_closed(self):
        units = six_train_units(2, producer="teacher-generator-x")
        rev = self.reg.register_multilingual_master(PROJECT, raw_jsonl(units))
        res = self.reg.project_multilingual_view(PROJECT, rev, "zh-my", "FIT")
        vr = res.view_ref
        self.assertFalse(res.admission.admitted)

        # Master/candidate self-declaring training_admitted=True is rejected at ingestion.
        self_decl = six_train_units(1)
        self_decl[0]["training_admitted"] = True
        with self.assertRaises(ContractError):
            self.reg.register_multilingual_master(
                PROJECT, raw_jsonl(self_decl), dataset_id="self-declared-bad")
        with self.assertRaises(ContractError):
            self.reg.project_multilingual_view(
                PROJECT, rev, {"directions": ["zh-my"], "training_admitted": True}, "FIT")

        self_verifier = TrainingAdmissionVerifier(SELF_KEY, authorities=["candidate-self"])
        subj = self.reg.get_view_admission_subject(PROJECT, vr)
        self_cred = self_verifier.issue(**subj, authority="candidate-self", credential_id="self-1")
        adm_self = self.reg.verify_multilingual_training_admission(PROJECT, vr, credential=self_cred)
        self.assertFalse(adm_self.admitted)
        with self.assertRaises(ContractError):
            self.reg.require_view_admission(PROJECT, vr, credential=self_cred)

        with self.assertRaises(ContractError):
            self.reg.verify_multilingual_training_admission(
                PROJECT, vr, credential=self_cred, verifier=self_verifier)
        with self.assertRaises(ContractError):
            self.reg.project_multilingual_view(
                PROJECT, rev, "zh-my", "FIT", verifier=self_verifier)
        with self.assertRaises(ContractError):
            self.reg.project_multilingual_view(
                PROJECT, rev, {"directions": ["zh-my"], "verifier": "x"}, "FIT")

        forged_body = dict(subj)
        forged_body.update({
            "schema": "xmodel-ext-training-admission-v1", "decision": "APPROVED",
            "project": PROJECT, "role": "FIT", "manifest_sha256": subj["version_id"],
            "authority": "candidate-self", "credential_id": "forged-1",
            "key_id": self.fit_verifier.key_id,
        })
        forged_body["signature"] = hmac_mod.new(FIT_KEY, canonical(forged_body),
                                               hash_sha256).hexdigest()
        self.assertFalse(self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=forged_body).admitted)

        # Pinned startup key signing for an issuer equal to candidate generator producer.
        self.assertEqual("teacher-generator-x",
                         self.reg.get_master_units(PROJECT, rev)[0]["expressions"]["zh"][0]["producer"])
        producer_verifier = TrainingAdmissionVerifier(FIT_KEY, authorities=["teacher-generator-x"])
        configure_training_admission(self.reg, producer_verifier)
        prod_cred = producer_verifier.issue(**subj, authority="teacher-generator-x",
                                            credential_id="prod-self")
        adm_prod = self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=prod_cred)
        self.assertFalse(adm_prod.admitted)
        self.assertIn("SELF_SIGNED_ADMISSION_FORBIDDEN", adm_prod.reasons)
        configure_training_admission(self.reg, self.fit_verifier)

        good_cred = self.issue_fit_cred(vr)
        tampered = dict(good_cred, signature=("0" if good_cred["signature"][0] != "0" else "1")
                        + good_cred["signature"][1:])
        self.assertFalse(self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=tampered).admitted)
        other_cred = self.fit_verifier.issue(
            **dict(subj, version_id=digest("another-view")),
            authority=FIT_AUTHORITY, credential_id="other-v")
        self.assertFalse(self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=other_cred).admitted)
        p2_cred = self.fit_verifier.issue(**dict(subj, project="p-other"),
                                          authority=FIT_AUTHORITY, credential_id="p-other")
        self.assertFalse(self.reg.verify_multilingual_training_admission(
            PROJECT, vr, credential=p2_cred).admitted)
        self.assertFalse(self.reg.verify_multilingual_training_admission(
            "p-other", vr, credential=good_cred).admitted)

        fresh = DatasetImportRegistry(self.base / "fresh", approved_roots=[self.base])
        fresh_rev = fresh.register_multilingual_master(PROJECT, raw_jsonl(six_train_units(1)))
        fresh_res = fresh.project_multilingual_view(PROJECT, fresh_rev, "zh-my", "FIT")
        fresh_vr = fresh_res.view_ref
        c_f = self.fit_verifier.issue(**fresh.get_view_admission_subject(PROJECT, fresh_vr),
                                      authority=FIT_AUTHORITY, credential_id="f-1")
        unconf = fresh.verify_multilingual_training_admission(PROJECT, fresh_vr, credential=c_f)
        self.assertFalse(unconf.admitted)
        self.assertIn("FIT_VERIFIER_NOT_CONFIGURED", unconf.reasons)

    def test_ref_dict_inputs_and_module_level_helpers(self):
        rev = self.reg.register_multilingual_master(PROJECT, raw_jsonl(six_train_units(2)))
        res = corpus_project_multilingual_view(self.reg, PROJECT, rev, "zh-my", "FIT",
                                               family_namespace=FAMILY_NS)
        vr, adm = res
        self.assertIsInstance(vr, ViewRef)
        self.assertIsInstance(adm, Admission)
        cred = self.issue_fit_cred(vr, credential_id="ref-cred")
        ref5 = vr.ref()
        via_ref = corpus_verify_fit_admission(self.reg, PROJECT, ref5, credential=cred)
        self.assertTrue(via_ref.admitted, via_ref.to_dict())
        loaded = self.reg.load_multilingual_for_training(PROJECT, ref5, credential=cred)
        self.assertEqual(len(loaded["rows"]), 2)
        self.assertEqual(len(loaded["consumer_rows"]), 2)

        bad_ref = dict(ref5, digest=digest("wrong-view-digest"))
        bad_adm = self.reg.verify_multilingual_training_admission(PROJECT, bad_ref, credential=cred)
        self.assertFalse(bad_adm.admitted)
        self.assertIn("VIEW_DIGEST_MISMATCH", bad_adm.reasons)
        with self.assertRaises(ContractError):
            self.reg.verify_multilingual_training_admission(
                PROJECT, {"project_id": PROJECT, "kind": "dataset", "id": rev.id,
                          "revision": 1, "digest": rev.digest}, credential=cred)

        iso_cred = self.iso_verifier.issue(
            project=PROJECT, role="DEV_SELECTION", direction="zh-my",
            dataset_digest=rev.digest, mapping_digest=digest("dev-map"),
            partition="dev", domain="*", semantic_ids=["ext-dev-s"], family_ids=["ext-dev-f"],
            row_count=1, authority=ISO_AUTHORITY, credential_id="iso-dev-alias")
        pview = self.reg.project_multilingual_view(
            PROJECT, rev, "zh-my", "DEV_SELECTION", isolation_credential=iso_cred, partition="dev")
        self.assertTrue(pview.admission.admitted)
        p_adm = self.reg.verify_view_admission(PROJECT, pview.view_ref.ref(), credential=iso_cred)
        self.assertTrue(p_adm.admitted, p_adm.to_dict())


class ProtectedIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.reg = DatasetImportRegistry(self.base / "reg", approved_roots=[self.base])
        self.fit_verifier = TrainingAdmissionVerifier(FIT_KEY, authorities=[FIT_AUTHORITY])
        self.iso_verifier = IsolationCredentialVerifier(ISO_KEY, authorities=[ISO_AUTHORITY])
        configure_multilingual_admission(self.reg, fit_verifier=self.fit_verifier,
                                         isolation_verifier=self.iso_verifier)
        self.units = six_train_units(4)
        self.units.append(make_unit("dev-1", "fam-dev-1", clean_texts(101), split="dev", state="review"))
        self.units.append(make_unit("test-1", "fam-test-1", clean_texts(102), split="test", state="review"))
        self.rev = self.reg.register_multilingual_master(PROJECT, raw_jsonl(self.units))

    def test_protected_view_never_reads_body_and_checks_isolation_credential(self):
        iso_cred = self.iso_verifier.issue(
            project=PROJECT, role="INDEPENDENT_EVAL", direction="zh-my",
            dataset_digest=self.rev.digest, mapping_digest=digest("protected-mapping-v1"),
            partition="test", domain="business",
            semantic_ids=["test-1"], family_ids=["fam-test-1"],
            language_texts={"zh": ["封存测试中文正文绝不读取"], "my": ["စာသားကိုမဖတ်ပါနဲ့"]},
            row_count=1, authority=ISO_AUTHORITY, credential_id="iso-valid-1")
        pview = self.reg.project_multilingual_view(
            PROJECT, self.rev, "zh-my", "INDEPENDENT_EVAL",
            isolation_credential=iso_cred, domain="business", partition="test",
            family_namespace=FAMILY_NS)
        self.assertIsNotNone(pview.view_ref, pview.admission.to_dict())
        self.assertTrue(pview.admission.admitted, pview.admission.to_dict())
        self.assertEqual(pview.admission.decision, "ISOLATION_VERIFIED")
        self.assertEqual(pview.direction_rows, {})
        self.assertEqual(pview.direction_mappings, {})
        pvr = pview.view_ref
        self.assertEqual(pvr.role, "INDEPENDENT_EVAL")
        self.assertEqual(pvr.mapping_digest, iso_cred["mapping_digest"])

        manifest = self.reg.get_view_manifest(PROJECT, pvr)
        self.assertEqual(manifest["storage"], "METADATA_ONLY")
        self.assertNotIn("parquet_relpath", manifest)
        self.assertNotIn("封存测试中文正文绝不读取", canonical(manifest).decode())

        with mock.patch.object(self.reg, "_ml_read_sidecar_records",
                               side_effect=AssertionError("protected sidecar read")) as sidecar_mock, \
             mock.patch.object(self.reg, "_ml_load_fit_asset",
                               side_effect=AssertionError("protected parquet asset load")) as asset_mock, \
             mock.patch("datasets.Dataset.from_parquet",
                        side_effect=AssertionError("Dataset.from_parquet called")) as pq_mock:
            adm = self.reg.verify_view_admission(
                PROJECT, pvr, isolation_credential=iso_cred)
            self.assertTrue(adm.admitted, adm.to_dict())
            adm2 = self.reg.verify_protected_isolation(
                PROJECT, pvr, isolation_credential=iso_cred)
            self.assertTrue(adm2.admitted, adm2.to_dict())
            adm_ref = self.reg.verify_view_admission(
                PROJECT, pvr.ref(), isolation_credential=iso_cred)
            self.assertTrue(adm_ref.admitted, adm_ref.to_dict())
            fit_cred = self.fit_verifier.issue(
                project=PROJECT, version_id=digest("x"), asset_id=digest("a"),
                logical_digest=digest("l"), file_sha256=digest("f"),
                mapping_digest=pvr.mapping_digest, authority=FIT_AUTHORITY, credential_id="fit-bogus")
            tr_adm = self.reg.verify_multilingual_training_admission(
                PROJECT, pvr, credential=fit_cred)
            self.assertFalse(tr_adm.admitted)
            sidecar_mock.assert_not_called()
            asset_mock.assert_not_called()
            pq_mock.assert_not_called()

        self.assertFalse(self.reg.verify_view_admission(
            PROJECT, pvr, isolation_credential=None).admitted)
        self.assertFalse(self.reg.verify_view_admission(
            PROJECT, pvr, isolation_credential={"schema": "wrong"}).admitted)
        other_key_iso = IsolationCredentialVerifier(b"x" * 40, authorities=[ISO_AUTHORITY])
        bad_key_cred = other_key_iso.issue(
            project=PROJECT, role="INDEPENDENT_EVAL", direction="zh-my",
            dataset_digest=self.rev.digest, mapping_digest=pvr.mapping_digest,
            partition="test", domain="business",
            semantic_ids=["test-1"], family_ids=["fam-test-1"], row_count=1,
            authority=ISO_AUTHORITY, credential_id="wrong-key")
        self.assertFalse(self.reg.verify_view_admission(
            PROJECT, pvr, isolation_credential=bad_key_cred).admitted)
        wrong_role_cred = self.iso_verifier.issue(
            project=PROJECT, role="DEV_SELECTION", direction="zh-my",
            dataset_digest=self.rev.digest, mapping_digest=pvr.mapping_digest,
            partition="dev", domain="business",
            semantic_ids=["dev-1"], family_ids=["fam-dev-1"], row_count=1,
            authority=ISO_AUTHORITY, credential_id="wrong-role")
        self.assertFalse(self.reg.verify_view_admission(
            PROJECT, pvr, isolation_credential=wrong_role_cred).admitted)
        with self.assertRaises(ContractError):
            self.iso_verifier.issue(
                project=PROJECT, role="FIT", direction="zh-my",
                dataset_digest=self.rev.digest, mapping_digest=pvr.mapping_digest,
                partition="train", domain="business", row_count=1,
                authority=ISO_AUTHORITY, credential_id="iso-fit-role")

        # Protected role without isolation credential refuses without fabricating a ViewRef.
        missing_iso = self.reg.project_multilingual_view(
            PROJECT, self.rev, "zh-my", "RETENTION")
        self.assertIsNone(missing_iso.view_ref)
        self.assertIn("ISOLATION_CREDENTIAL_REQUIRED", missing_iso.admission.reasons)

        # Unconfigured isolation verifier fails closed; cross-project rev not visible.
        fresh = DatasetImportRegistry(self.base / "fresh-iso", approved_roots=[self.base])
        with self.assertRaises((KeyError, ContractError)):
            fresh.get_dataset(PROJECT, self.rev.id)
        fresh_rev = fresh.register_multilingual_master(PROJECT, raw_jsonl(self.units))
        res_unconf = fresh.project_multilingual_view(
            PROJECT, fresh_rev, "zh-my", "INDEPENDENT_EVAL",
            isolation_credential=iso_cred, domain="business", partition="test")
        self.assertIsNone(res_unconf.view_ref)
        self.assertFalse(res_unconf.admission.admitted)
        self.assertIn("ISOLATION_VERIFIER_NOT_CONFIGURED", res_unconf.admission.reasons)

    def test_protected_isolation_conflict_with_fit_commitments_blocks_admission(self):
        fit_res = self.reg.project_multilingual_view(
            PROJECT, self.rev, "zh-my", "FIT", family_namespace=FAMILY_NS)
        overlap_cred = self.iso_verifier.issue(
            project=PROJECT, role="DEV_SELECTION", direction="zh-my",
            dataset_digest=self.rev.digest, mapping_digest=digest("m-overlap"),
            partition="dev", domain="business",
            semantic_ids=["external-only-sem"], family_ids=["f1"],
            row_count=1, authority=ISO_AUTHORITY, credential_id="iso-overlap-fam")
        bad = self.reg.project_multilingual_view(
            PROJECT, self.rev, "zh-my", "DEV_SELECTION",
            isolation_credential=overlap_cred, domain="business", partition="dev")
        self.assertFalse(bad.admission.admitted)
        self.assertIsNone(bad.view_ref)

        ok_cred = self.iso_verifier.issue(
            project=PROJECT, role="DEV_SELECTION", direction="zh-my",
            dataset_digest=self.rev.digest, mapping_digest=digest("m-clean-dev"),
            partition="dev", domain="business",
            semantic_ids=["dev-1"], family_ids=["fam-dev-1"],
            language_texts={"zh": ["独立开发集中文承诺"], "my": ["လုံခြုံစစ်ဆေးမှု"]},
            row_count=1, authority=ISO_AUTHORITY, credential_id="iso-clean-dev")
        good = self.reg.project_multilingual_view(
            PROJECT, self.rev, "zh-my", "DEV_SELECTION",
            isolation_credential=ok_cred, domain="business", partition="dev")
        self.assertTrue(good.admission.admitted, good.admission.to_dict())
        self.assertTrue(self.reg.verify_view_admission(
            PROJECT, good.view_ref, isolation_credential=ok_cred).admitted)

    def test_ml_view_tables_are_immutable_and_cross_project_scoped(self):
        fit_res = self.reg.project_multilingual_view(
            PROJECT, self.rev, "zh-my", "FIT", family_namespace=FAMILY_NS)
        vr = fit_res.view_ref
        with closing(sqlite3.connect(str(self.reg.db_path))) as db:
            with self.assertRaises(sqlite3.DatabaseError):
                db.execute("UPDATE ml_views SET role='DEV_SELECTION' WHERE view_id=?", (vr.id,))
            with self.assertRaises(sqlite3.DatabaseError):
                db.execute("DELETE FROM ml_views WHERE view_id=?", (vr.id,))
            db.rollback()
        with self.assertRaises(KeyError):
            self.reg.get_view_ref("p-other", vr.id)
        self.assertIsNone(self.reg.get_view_ref("p-other", vr.id, required=False))
        adm_other = self.reg.verify_multilingual_training_admission("p-other", vr)
        self.assertFalse(adm_other.admitted)

    def test_isolation_startup_env_key_loading(self):
        fresh = DatasetImportRegistry(self.base / "env-iso", approved_roots=[self.base])
        env = {ENV_ISOLATION_KEY_HEX: ISO_KEY.hex(), ENV_ISOLATION_AUTHORITIES: ISO_AUTHORITY}
        verifier = load_startup_isolation_admission_from_env(fresh, env=env)
        self.assertEqual(verifier.key_id, self.iso_verifier.key_id)
        configure_training_admission(fresh, self.fit_verifier)
        rev = fresh.register_multilingual_master(PROJECT, raw_jsonl(self.units))
        cred = verifier.issue(
            project=PROJECT, role="RETENTION", direction="zh-my",
            dataset_digest=rev.digest, mapping_digest=digest("ret-mapping"),
            partition="cal", domain="*", semantic_ids=["ret-ext-sem"], family_ids=["ret-ext-fam"],
            row_count=1, authority=ISO_AUTHORITY, credential_id="iso-env-1")
        res = fresh.project_multilingual_view(
            PROJECT, rev, "zh-my", "RETENTION", isolation_credential=cred, partition="cal")
        self.assertTrue(res.admission.admitted, res.admission.to_dict())


class RemoteSelectionAndHistoryTests(unittest.TestCase):
    def test_selection_still_verifies_remote_lfs_sha_and_size_and_blocks_commit(self):
        base = Path(tempfile.mkdtemp(prefix="r6-03c-hf-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(base, ignore_errors=True))
        cache = base / "hf-cache"
        commit = "b" * 40
        repo = cache / "datasets--org--corpus"
        snap = repo / "snapshots" / commit
        (snap / "data").mkdir(parents=True)
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(commit, encoding="utf-8")

        rows_a = [{"text": "alpha item one"}, {"text": "alpha item two"}]
        rows_b = [{"text": "beta item one"}, {"text": "beta item two"}]
        raw_a = "".join(json.dumps(r) + "\n" for r in rows_a).encode("utf-8")
        raw_b = "".join(json.dumps(r) + "\n" for r in rows_b).encode("utf-8")
        (snap / "data" / "a.jsonl").write_bytes(raw_a)
        (snap / "data" / "b.jsonl").write_bytes(raw_b)
        real_sha_a = hash_sha256(raw_a).hexdigest()
        real_sha_b = hash_sha256(raw_b).hexdigest()
        forged_sha_b = hash_sha256(b"different-remote-lfs-blob").hexdigest()
        self.assertNotEqual(real_sha_b, forged_sha_b)

        def provider_wrong_sha(locator, revision=None, files_metadata=True):
            self.assertEqual(locator, "org/corpus")
            return SimpleNamespace(
                sha=commit, card_data={"license": "mit"},
                siblings=[
                    SimpleNamespace(rfilename="data/a.jsonl", size=len(raw_a),
                                    lfs={"oid": real_sha_a, "size": len(raw_a)}),
                    # Forged remote LFS oid with correct size.
                    SimpleNamespace(rfilename="data/b.jsonl", size=len(raw_b),
                                    lfs={"oid": forged_sha_b, "size": len(raw_b)}),
                ], gated=False, private=False)

        reg = DatasetImportRegistry(base / "state", approved_roots=[base], cache_roots=[cache])
        # Control: clean partial selection of a.jsonl alone is usable and committable.
        clean_sel = {"files": ["data/a.jsonl"]}
        pv_clean = reg.preview("org/corpus", project_id=PROJECT, selection=clean_sel,
                               provider=provider_wrong_sha)
        self.assertTrue(pv_clean["usable"], pv_clean["errors"])
        committed_clean = reg.commit(pv_clean, project_id=PROJECT)
        self.assertEqual(committed_clean["valid_row_count"], 2)

        # Forged sha on selected b.jsonl (single-file selection): preview AND commit refuse.
        for sel in ({"files": ["data/b.jsonl"]},
                    {"files": ["data/a.jsonl", "data/b.jsonl"]}):
            pv_bad = reg.preview("org/corpus", project_id=PROJECT, selection=sel,
                                 provider=provider_wrong_sha, persist=False)
            self.assertFalse(pv_bad["usable"], pv_bad)
            self.assertIn("REMOTE_FILE_MISMATCH", pv_bad["errors"])
            with self.assertRaises(ContractError):
                reg.commit(pv_bad, project_id=PROJECT)

        # Size mismatch with matching sha on selected file is also refused (not downgraded).
        def provider_wrong_size(locator, revision=None, files_metadata=True):
            return SimpleNamespace(
                sha=commit, card_data={"license": "mit"},
                siblings=[
                    SimpleNamespace(rfilename="data/a.jsonl", size=len(raw_a) + 10,
                                    lfs={"oid": real_sha_a, "size": len(raw_a) + 10}),
                ], gated=False, private=False)

        pv_sz = reg.preview("org/corpus", project_id=PROJECT, selection=clean_sel,
                            provider=provider_wrong_size, persist=False)
        self.assertFalse(pv_sz["usable"])
        self.assertIn("REMOTE_FILE_MISMATCH", pv_sz["errors"])
        with self.assertRaises(ContractError):
            reg.commit(pv_sz, project_id=PROJECT)
        # Only clean selection ever became a dataset revision for its dataset id.
        self.assertEqual(len(reg.dataset_revisions(PROJECT, committed_clean.id)), 1)

    def test_cross_snapshot_history_relabeling_blocks_fit_training_reverification(self):
        reg = DatasetImportRegistry(Path(tempfile.mkdtemp(prefix="r6-03c-hist-")) / "reg")
        self.addCleanup(lambda: __import__("shutil").rmtree(reg.root, ignore_errors=True))
        fv = TrainingAdmissionVerifier(FIT_KEY, authorities=[FIT_AUTHORITY])
        configure_training_admission(reg, fv)

        old_u = make_unit("h1", "shared-hist-fam", clean_texts(301), split="dev", state="review")
        new_u = make_unit("h1", "shared-hist-fam", clean_texts(301), split="train", state="candidate")
        snap_old = read_snapshot(raw_jsonl([old_u]))
        rev_new = reg.register_multilingual_master(PROJECT, raw_jsonl([new_u]), dataset_id="hist-new")
        res = reg.project_multilingual_view(PROJECT, rev_new, "zh-my", "FIT",
                                            history=[snap_old])
        self.assertIsNotNone(res.view_ref)
        vr = res.view_ref
        cred = fv.issue(**reg.get_view_admission_subject(PROJECT, vr),
                        authority=FIT_AUTHORITY, credential_id="hist-cred")
        adm = reg.verify_multilingual_training_admission(PROJECT, vr, credential=cred)
        self.assertFalse(adm.admitted, adm.to_dict())
        self.assertIn("CROSS_SNAPSHOT_HISTORY_CONFLICT", adm.reasons)
        with self.assertRaises(ContractError):
            reg.load_multilingual_for_training(PROJECT, vr, credential=cred)


if __name__ == "__main__":
    unittest.main()
