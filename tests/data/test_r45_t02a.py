"""T02A corpus -> projection -> legacy typed candidate -> real registry roundtrip and admission tests."""
import hashlib
import hmac
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from xmodel_ext.contracts import ContractError, DIRECTIONS, canonical, digest, loads
from xmodel_ext.data.processing import (
    TextAsset, import_rows, read_arrow, read_parquet, write_arrow, write_parquet,
)
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.data.translation_corpus import (
    CandidateProjection, check_cross_snapshot_history, corpus_provenance,
    legacy_typed_candidate, mapping_digest, overlap_report, project_candidates,
    publish_corpus_candidate, read_snapshot,
)
from xmodel_ext.data.typed_registry import (
    ENV_ADMISSION_AUTHORITIES, ENV_ADMISSION_KEY_FILE, ENV_ADMISSION_KEY_HEX,
    TrainingAdmissionVerifier, configure_training_admission,
    load_startup_training_admission_from_env,
)

NS = "engineering_fixture"
FAMILY_NS = "mt-r45"
KEY = b"t02a-external-admission-authority-secret-key"
PROJECT = "p"
AUTHORITY = "mt-corpus-admission-board"


def expr(eid, text, *, origin="imported", parents=(), speakers=()):
    return {"id": eid, "text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "origin": origin, "producer": "t02a synthetic fixture",
            "parents": list(parents), "speakers": list(speakers)}


def unit(sid="s1", family="f1", split="train", *, zh=None, my=None, en=None,
         original_split=None, bidirectional=True):
    zh = "七天内付款。" + sid if zh is None else zh
    my = "ငွေပေးပါ။ " + sid if my is None else my
    en = "Pay within seven days. " + sid if en is None else en
    original_split = split if original_split is None else original_split
    return {
        "schema_version": "1.0.0", "semantic_id": sid, "family_id": family,
        "domain": "business", "kind": "text", "split": split, "state": "candidate",
        "synthetic": True, "training_admitted": False, "external_accepted": False,
        "admission_status": "PENDING_VERIFICATION",
        "sources": [{"dataset": "fixture", "version": "1", "record_id": sid,
                     "path": "fixture.jsonl", "file_sha256": "a" * 64, "row": 1,
                     "direction": "zh-my", "original_split": original_split,
                     "original_family": family, "original_status": "candidate"}],
        "expressions": {
            "zh": [expr("z", zh)],
            "en": [expr("e", en, origin="generated", parents=["z"])],
            "my": [expr("m", my)],
        },
        "alignments": [
            {"src": "z", "tgt": "m", "status": "checked", "evidence": "fixture review zh->my"},
            {"src": "m", "tgt": "z", "status": "checked" if bidirectional else "pending",
             "evidence": "fixture review my->zh" if bidirectional else "reverse not reviewed"},
            {"src": "e", "tgt": "m", "status": "checked", "evidence": "fixture review en->my"},
        ],
        "constraints": {"deadline": "7 days"}, "flags": [],
    }


def raw(*units):
    return "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units).encode("utf-8")


def project(snapshot, src="zh", tgt="my", family_namespace=FAMILY_NS):
    return project_candidates(snapshot, family_namespace=family_namespace,
                              source_language=src, target_language=tgt)


class T02ATests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "db.sqlite"
        self.data_root = self.root / "data"
        self.verifier = TrainingAdmissionVerifier(KEY, authorities=(AUTHORITY,))
        self.reg = configure_training_admission(DatasetRegistry(self.db_path, self.data_root), self.verifier)

    def reopen(self):
        return configure_training_admission(DatasetRegistry(self.db_path, self.data_root), self.verifier)

    def mint(self, vid, asset, projection, **overrides):
        published = self.reg.get_typed(PROJECT, vid)
        kwargs = dict(
            project=published["asset"]["project"],
            version_id=vid,
            asset_id=asset.identity,
            logical_digest=asset.logical_digest,
            file_sha256=published["file_sha256"],
            mapping_digest=mapping_digest(projection.mapping_json),
            authority="mt-corpus-admission-board",
            credential_id="cred-" + vid[:12],
            role="FIT",
        )
        kwargs.update(overrides)
        return self.verifier.issue(**kwargs)

    def test_parquet_arrow_roundtrip_and_reopen_identity(self):
        snap = read_snapshot(raw(unit("s1", "f1"), unit("s2", "f2")))
        for src, tgt in (("zh", "my"), ("my", "zh")):
            projection = project(snap, src, tgt)
            self.assertTrue(projection.rows)
            self.assertFalse(projection.manifest["training_authorized"])
            candidate = legacy_typed_candidate(projection, project=PROJECT, namespace=NS)
            self.assertEqual(candidate.role, "FIT")
            self.assertEqual(candidate.source_digest, snap.file_sha256)
            self.assertFalse(candidate.metadata()["training_authorized"])

            with TemporaryDirectory() as td:
                td = Path(td)
                pq = td / "candidate.parquet"
                pq_receipt = write_parquet(candidate, pq)
                self.assertEqual(hashlib.sha256(pq.read_bytes()).hexdigest(), pq_receipt["file_sha256"])
                self.assertEqual(list(read_parquet(candidate, pq, pq_receipt)), candidate.rows)
                arrow_dir = td / "arrow"
                arrow_receipt = write_arrow(candidate, arrow_dir)
                self.assertEqual(list(read_arrow(candidate, arrow_dir, arrow_receipt)), candidate.rows)

            pub = publish_corpus_candidate(self.reg, projection, project=PROJECT, namespace=NS,
                                           name="corpus-" + src + "-" + tgt)
            self.assertFalse(pub["training_authorized"])
            self.assertEqual(pub["data_admission"], "UNKNOWN")
            self.assertFalse(pub["asset"]["training_authorized"])
            self.assertEqual(publish_corpus_candidate(self.reg, projection, project=PROJECT, namespace=NS,
                                                     name="corpus-" + src + "-" + tgt), pub)

            reg2 = self.reopen()
            loaded = reg2.load_typed(PROJECT, pub["version_id"])
            self.assertEqual(loaded, candidate)
            self.assertEqual(loaded.identity, candidate.identity)
            self.assertEqual(loaded.logical_digest, candidate.logical_digest)
            self.assertEqual(loaded.schema_digest, candidate.schema_digest)
            self.assertEqual([r["ancestor_families"] for r in loaded.rows],
                             [r["ancestor_families"] for r in candidate.rows])
            self.assertEqual([r["group"] for r in loaded.rows], [r["group"] for r in projection.rows])
            parquet_path = self.data_root / PROJECT / "v2" / (pub["file_sha256"] + ".parquet")
            self.assertTrue(parquet_path.is_file())
            self.assertEqual(hashlib.sha256(parquet_path.read_bytes()).hexdigest(), pub["file_sha256"])
            self.assertEqual(reg2.get_typed(PROJECT, pub["version_id"])["asset"], candidate.metadata())

    def test_bidirectional_reverse_pending_dialogue_and_legacy_directions(self):
        snap = read_snapshot(raw(unit("s1", "f1", bidirectional=False)))
        self.assertEqual(len(project(snap, "zh", "my").rows), 1)
        self.assertEqual(project(snap, "my", "zh").rows, [])
        self.assertEqual(DIRECTIONS, {"zh-my", "my-zh"})

        en_my = project(snap, "en", "my")
        self.assertEqual(len(en_my.rows), 1)
        with self.assertRaisesRegex(ContractError, "direction unsupported"):
            legacy_typed_candidate(en_my, project=PROJECT, namespace=NS)

        # Add an explicit global-direction case to ensure no T07A/global expansion happened.
        vi_item = unit("s9", "f9")
        vi_item["expressions"]["vi"] = [expr("v", "Thanh toán.", origin="generated", parents=["e"])]
        vi_item["alignments"].append({"src": "z", "tgt": "v", "status": "checked", "evidence": "vi check"})
        vi_proj = project(read_snapshot(raw(vi_item)), "zh", "vi")
        self.assertEqual(len(vi_proj.rows), 1)
        with self.assertRaisesRegex(ContractError, "direction unsupported"):
            legacy_typed_candidate(vi_proj, project=PROJECT, namespace=NS)

        dlg = unit("sd", "fd")
        dlg["kind"] = "dialogue"
        for variants in dlg["expressions"].values():
            old = variants[0]
            variants[0] = expr(old["id"], old["text"] + "\n第二轮", speakers=["A", "B"])
        dlg_proj = project(read_snapshot(raw(dlg)))
        self.assertEqual(dlg_proj.manifest["mapping"][0]["source_speakers"], ["A", "B"])
        self.assertEqual(dlg_proj.manifest["mapping"][0]["kind"], "dialogue")
        with self.assertRaisesRegex(ContractError, "role-aware"):
            legacy_typed_candidate(dlg_proj, project=PROJECT, namespace=NS)

    def test_stable_family_namespace_and_same_text_different_ids(self):
        first = read_snapshot(raw(unit("s1", "f1", zh="相同源句。", my="译文一。")))
        updated_unit = unit("s1", "f1", zh="相同源句。", my="修订译文。", )
        updated_unit["constraints"]["note"] = "v2 metadata only"
        second = read_snapshot(raw(updated_unit))
        other_ns = project(first, family_namespace="other-mt")

        p1 = project(first)
        p2 = project(second)
        self.assertNotEqual(p1.snapshot_sha256, p2.snapshot_sha256)
        self.assertEqual(p1.rows[0]["group"], p2.rows[0]["group"])
        a1 = legacy_typed_candidate(p1, project=PROJECT, namespace=NS)
        a2 = legacy_typed_candidate(p2, project=PROJECT, namespace=NS)
        self.assertEqual(a1.rows[0]["ancestor_families"], a2.rows[0]["ancestor_families"])
        v1 = publish_corpus_candidate(self.reg, p1, project=PROJECT, namespace=NS, name="v1")
        v2 = publish_corpus_candidate(self.reg, p2, project=PROJECT, namespace=NS, name="v2")
        reg2 = self.reopen()
        self.assertEqual(reg2.load_typed(PROJECT, v1["version_id"]).rows[0]["ancestor_families"],
                         reg2.load_typed(PROJECT, v2["version_id"]).rows[0]["ancestor_families"])
        a_other = legacy_typed_candidate(other_ns, project=PROJECT, namespace=NS)
        self.assertNotEqual(a1.rows[0]["ancestor_families"], a_other.rows[0]["ancestor_families"])

        # Same normalized source, different semantic_id / family / target in same train split.
        s_dup = read_snapshot(raw(unit("s1", "f1", zh="同源句", my="译A"),
                                  unit("s2", "f2", zh="  同源句  ", my="译B")))
        dup = project(s_dup)
        self.assertEqual(len(dup.rows), 2)
        self.assertNotEqual(dup.rows[0]["id"], dup.rows[1]["id"])
        base = project(read_snapshot(raw(unit("s0", "f1", zh="同源句", my="译A"))))
        rep = overlap_report(base, dup)
        self.assertEqual(rep["dimensions"]["source_sentence"]["overlap"], 1)
        self.assertEqual(rep["dimensions"]["bilingual_pair"]["overlap"], 1)
        self.assertEqual(rep["dimensions"]["scenario_family"]["overlap"], 1)
        self.assertEqual(rep["dimensions"]["bilingual_pair"]["net_new"], 1)
        self.assertEqual(rep["dimensions"]["scenario_family"]["net_new"], 1)

    def test_overlap_net_new_report_across_dimensions_and_versions(self):
        u1 = unit("s1", "f1", zh="甲", my="A1")
        u2_old = unit("s2", "f2", zh="乙", my="B1")
        u3_old = unit("s3", "f3", zh="丙", my="C1")
        s1 = read_snapshot(raw(u1, u2_old, u3_old))
        b_proj = project(s1)

        u2_new = unit("s2", "f2", zh="乙", my="B2_new")
        u3_dev = unit("s3", "f3", split="dev", zh="丙", my="C1")
        u5_new = unit("s5", "f5", zh="丁", my="D1")
        s2 = read_snapshot(raw(u1, u2_new, u3_dev, u5_new))
        c_proj = project(s2)

        rep = overlap_report(b_proj, c_proj)
        dims = rep["dimensions"]
        self.assertEqual((dims["source_sentence"]["overlap"], dims["source_sentence"]["net_new"],
                          dims["source_sentence"]["removed"]), (2, 1, 1))
        self.assertEqual((dims["bilingual_pair"]["overlap"], dims["bilingual_pair"]["net_new"],
                          dims["bilingual_pair"]["removed"]), (1, 2, 2))
        self.assertEqual((dims["scenario_family"]["overlap"], dims["scenario_family"]["net_new"],
                          dims["scenario_family"]["removed"]), (2, 1, 1))
        self.assertFalse(rep["training_authorized"])
        self.assertEqual(overlap_report([b_proj], [c_proj]), rep)
        self.assertEqual(overlap_report(c_proj, b_proj)["dimensions"]["bilingual_pair"]["net_new"], 2)
        # Aggregate report carries digests/counts, not raw normalized sentence strings.
        self.assertNotIn("A1", json.dumps(rep, ensure_ascii=False))
        self.assertNotIn("B2_new", json.dumps(rep, ensure_ascii=False))

        # Compare historical registered TextAsset loaded after reopen against a new projection.
        pub = publish_corpus_candidate(self.reg, b_proj, project=PROJECT, namespace=NS, name="baseline-fit")
        loaded_asset = self.reopen().load_typed(PROJECT, pub["version_id"])
        rep2 = overlap_report(loaded_asset, c_proj)
        self.assertEqual(rep2["dimensions"], rep["dimensions"])

        # Bidirectional aggregate across zh-my and my-zh projections in one report.
        rev_base = project(s1, "my", "zh")
        rev_cand = project(s2, "my", "zh")
        bi = overlap_report([b_proj, rev_base], [c_proj, rev_cand])
        self.assertEqual(set(bi["by_direction"]), {"zh-my", "my-zh"})
        self.assertEqual(bi["by_direction"]["zh-my"]["source_sentence"]["net_new"],
                         dims["source_sentence"]["net_new"])
        self.assertEqual(bi["dimensions"]["bilingual_pair"]["overlap"], 2)

    def test_cross_snapshot_history_and_historical_family_collisions(self):
        s1 = read_snapshot(raw(unit("s1", "f1", zh="历史甲", my="M1")))
        s1_same = read_snapshot(raw(unit("s1", "f1", zh="历史甲", my="M1b")))
        hist = check_cross_snapshot_history([s1, s1_same])
        self.assertEqual(hist["status"], "CONSISTENT")
        self.assertFalse(hist["training_authorized"])

        s2_dev_family = read_snapshot(raw(unit("s9", "f1", split="dev", zh="另一个句子", my="X")))
        with self.assertRaisesRegex(ContractError, "family"):
            check_cross_snapshot_history([s1, s2_dev_family])

        s2_dev_text = read_snapshot(raw(unit("s8", "f8", split="test", zh="历史甲", my="Y")))
        with self.assertRaisesRegex(ContractError, "normalized text"):
            check_cross_snapshot_history([s1, s2_dev_text])

        # Historical held-out original_split recorded in lineage cannot project to FIT train.
        leaked = unit("s7", "f7", split="train", original_split="test")
        with self.assertRaisesRegex(ContractError, "original_split|historical source"):
            project(read_snapshot(raw(leaked)))

        # Publish FIT candidate, then try held-out role on same family keys after reopen.
        pub = publish_corpus_candidate(self.reg, project(s1), project=PROJECT, namespace=NS, name="fit-v1")
        asset = self.reg.load_typed(PROJECT, pub["version_id"])
        reg2 = self.reopen()
        # Same ancestor family in RETENTION is refused by durable FAMILY ledger.
        held_same_anc = import_rows(PROJECT, NS, "translation", "RETENTION", "b" * 64,
                                    [{"id": "h1", "group": "different-group", "role": "RETENTION",
                                      "origin": "fixture", "direction": "zh-my",
                                      "source": "完全不同的源句", "target": "held target"}])
        held_rows = [{**r, "ancestor_families": asset.rows[0]["ancestor_families"]} for r in held_same_anc.rows]
        held_asset = TextAsset(PROJECT, NS, "translation", "RETENTION", "b" * 64, (),
                              asset.operation_digest, tuple(canonical(r).decode() for r in held_rows))
        with self.assertRaises(ValueError):
            reg2.publish_typed(PROJECT, held_asset, name="ret-collision",
                               provenance={"kind": "IMPORT"})

        # Same namespace-bound scenario group via import_rows in another namespace and different text.
        held_by_group = import_rows(PROJECT, "application", "translation", "RETENTION", "c" * 64,
                                    [{"id": "h2", "group": asset.rows[0]["group"], "role": "RETENTION",
                                      "origin": "fixture", "direction": "zh-my",
                                      "source": "另一段未曝光文本", "target": "held target 2"}])
        with self.assertRaisesRegex(ValueError, "cross-role"):
            self.reopen().publish_typed(PROJECT, held_by_group, name="ret-group-collision",
                                        provenance={"kind": "IMPORT"})

    def test_cross_project_and_corrupted_files_fail_closed(self):
        proj = project(read_snapshot(raw(unit("s1", "f1"))))
        asset = legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        pub = publish_corpus_candidate(self.reg, proj, project=PROJECT, namespace=NS, name="fit")
        vid = pub["version_id"]
        cred = self.mint(vid, asset, proj)

        with self.assertRaises(ValueError):
            self.reg.publish_typed("other_project", asset, name="bad", provenance={"kind": "IMPORT"})
        with self.assertRaises(KeyError):
            self.reg.load_typed("other_project", vid)
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission("other_project", vid, credential=cred, projection=proj)

        parquet_path = self.data_root / PROJECT / "v2" / (pub["file_sha256"] + ".parquet")
        original_bytes = parquet_path.read_bytes()
        try:
            parquet_path.write_bytes(b"corrupted parquet bytes")
            with self.assertRaises(ValueError):
                self.reopen().load_typed(PROJECT, vid)
            with self.assertRaises(ValueError):
                self.reopen().verify_training_admission(PROJECT, vid, credential=cred, projection=proj)
            parquet_path.write_bytes(original_bytes[: max(1, len(original_bytes) // 2)])
            with self.assertRaises(ValueError):
                self.reopen().load_typed_for_training(PROJECT, vid, credential=cred, projection=proj)
        finally:
            parquet_path.write_bytes(original_bytes)

        # Corrupt stored manifest row: manifest digest must equal version_id.
        import sqlite3
        db = sqlite3.connect(self.db_path)
        try:
            row = db.execute("SELECT manifest FROM typed_versions WHERE id=?", (vid,)).fetchone()
            m = loads(row[0])
            m["name"] = "tampered-name"
            db.execute("UPDATE typed_versions SET manifest=? WHERE id=?", (canonical(m).decode(), vid))
            db.commit()
        finally:
            db.close()
        with self.assertRaises(ValueError):
            self.reopen().verify_training_admission(PROJECT, vid, credential=cred, projection=proj)

    def test_training_admission_positive_binding_across_reopen_and_whitelist(self):
        proj = project(read_snapshot(raw(unit("s1", "f1"), unit("s2", "f2"))))
        asset = legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        pub = publish_corpus_candidate(self.reg, proj, project=PROJECT, namespace=NS, name="fit-admit")
        vid = pub["version_id"]
        cred = self.mint(vid, asset, proj)

        # Reopen registry and bind an independently configured verifier from the external key.
        verifier2 = TrainingAdmissionVerifier(KEY, authorities=(AUTHORITY,))
        reg2 = configure_training_admission(self.reopen(), verifier2)
        receipt = reg2.verify_training_admission(PROJECT, vid, credential=cred, projection=proj)
        self.assertTrue(receipt["training_authorized"])
        self.assertTrue(receipt["admitted"])
        self.assertEqual(receipt["role"], "FIT")
        self.assertEqual(receipt["project"], PROJECT)
        self.assertEqual(receipt["version_id"], vid)
        self.assertEqual(receipt["manifest_sha256"], vid)
        self.assertEqual(receipt["file_sha256"], pub["file_sha256"])
        self.assertEqual(receipt["asset_id"], asset.identity)
        self.assertEqual(receipt["mapping_digest"], mapping_digest(proj.mapping_json))
        self.assertEqual(receipt["projection_id"], proj.manifest["projection_id"])
        # Secret key must not leak into credentials or receipts.
        self.assertNotIn(KEY.decode(), json.dumps(cred))
        self.assertNotIn(KEY.decode(), json.dumps(receipt))

        mapping_only = [loads(x) for x in proj.mapping_json]
        reg3_asset = self.reopen().load_typed_for_training(
            PROJECT, vid, credential=cred, mapping=mapping_only)
        self.assertEqual(reg3_asset, asset)

        # External approval whitelist: exact (semantic_id, src, tgt) pairs.
        pairs = sorted({(m["semantic_id"], m["src"], m["tgt"]) for m in mapping_only})
        wl_cred = self.mint(vid, asset, proj, pairs=pairs)
        ok = self.reopen().verify_training_admission(PROJECT, vid, credential=wl_cred, projection=proj)
        self.assertTrue(ok["training_authorized"])
        # Narrow whitelist that omits one row rejects the whole admission.
        partial_wl = self.mint(vid, asset, proj, pairs=pairs[:1])
        with self.assertRaises(ValueError):
            self.reopen().verify_training_admission(PROJECT, vid, credential=partial_wl, projection=proj)

    def test_unadmitted_and_client_self_declaration_rejected(self):
        proj = project(read_snapshot(raw(unit("s1", "f1"))))
        asset = legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        pub = publish_corpus_candidate(self.reg, proj, project=PROJECT, namespace=NS, name="candidate")
        vid = pub["version_id"]

        # Candidate publication, metadata, exports and legacy views never self-authorize.
        self.assertFalse(pub["training_authorized"])
        self.assertEqual(pub["data_admission"], "UNKNOWN")
        self.assertFalse(self.reg.get_typed(PROJECT, vid)["training_authorized"])
        exp = self.reg.export_typed(PROJECT, vid, "FIT_SUPERVISION")
        self.assertFalse(exp["training_authorized"])
        self.assertEqual(exp["data_admission"], "UNKNOWN")

        # Unadmitted candidate has no training admission even with a correct mapping.
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, vid, projection=proj)
        with self.assertRaises(ValueError):
            self.reg.load_typed_for_training(PROJECT, vid, credential=None, projection=proj)

        cred = self.mint(vid, asset, proj)
        # Plain self-declared dict / export receipt / legacy view are not external credentials.
        for fake in ({"decision": "APPROVED", "version_id": vid, "project": PROJECT, "role": "FIT"},
                     {**cred, "decision": "PENDING"},
                     {**cred, "signature": "0" * 64},
                     {**cred, "training_authorized": True},
                     exp):
            with self.subTest(fake_kind=type(fake).__name__), self.assertRaises(ValueError):
                self.reg.verify_training_admission(PROJECT, vid, credential=fake, projection=proj)

        # Per-call verifier injection is impossible: parameter no longer exists.
        for bad_verifier in (True, lambda c: True, {"verify": True}, "trusted", self.verifier):
            with self.assertRaises(TypeError):
                self.reg.verify_training_admission(PROJECT, vid, credential=cred, verifier=bad_verifier, projection=proj)
            with self.assertRaises(TypeError):
                self.reg.load_typed_for_training(PROJECT, vid, credential=cred, verifier=bad_verifier, projection=proj)

        # Wrong signing key fails HMAC verification.
        other_verifier = TrainingAdmissionVerifier(b"a-completely-different-external-secret-key-32b", authorities=(AUTHORITY,))
        forged = other_verifier.issue(project=PROJECT, version_id=vid, asset_id=asset.identity,
                                      logical_digest=asset.logical_digest, file_sha256=pub["file_sha256"],
                                      mapping_digest=mapping_digest(proj.mapping_json),
                                      authority="mt-corpus-admission-board", credential_id="forged")
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, vid, credential=forged, projection=proj)

        # Extra non-contract field is rejected even when an attacker re-signs it in tests (extra-field check).
        body = {k: v for k, v in cred.items() if k != "signature"}
        body["training_authorized"] = True
        extra_sig = hmac.new(KEY, canonical(body), hashlib.sha256).hexdigest()
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, vid, credential={**body, "signature": extra_sig}, projection=proj)

        # Non-FIT credential role refused at issuance and at verification.
        with self.assertRaises(ValueError):
            self.mint(vid, asset, proj, role="DEV_SELECTION")

        # Replay across another FIT version in the SAME project is refused by exact version digest binding.
        proj2 = project(read_snapshot(raw(unit("s2", "f2"))))
        asset2 = legacy_typed_candidate(proj2, project=PROJECT, namespace=NS)
        pub2 = publish_corpus_candidate(self.reg, proj2, project=PROJECT, namespace=NS, name="candidate-2")
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, pub2["version_id"], credential=cred, projection=proj2)

        # Correctly signed credential with wrong project binding is refused.
        cross_proj_cred = self.mint(vid, asset, proj, project="different_project")
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, vid, credential=cross_proj_cred, projection=proj)

        with self.assertRaises(ValueError):
            TrainingAdmissionVerifier(b"short-key", authorities=(AUTHORITY,))

    def test_missing_mapping_and_legacy_path_bypass_rejected(self):
        snap = read_snapshot(raw(unit("s1", "f1"), unit("s2", "f2")))
        proj = project(snap)
        asset = legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        manifest = proj.manifest

        # Forged projection objects with missing/partial/tampered mapping cannot form legacy candidates.
        for bad_mapping in ((), proj.mapping_json[:1],
                            (canonical({**loads(proj.mapping_json[0]), "row_id": "b" * 64}).decode(), proj.mapping_json[1])):
            forged = CandidateProjection(proj.snapshot_sha256, proj.family_namespace, "zh", "my",
                                         proj.rows_json, tuple(bad_mapping))
            with self.subTest(bad_mapping=bad_mapping), self.assertRaises(ValueError):
                legacy_typed_candidate(forged, project=PROJECT, namespace=NS)

        bad_hash_mapping = []
        for m_raw in proj.mapping_json:
            m = loads(m_raw)
            if m["row_id"] == proj.rows[0]["id"]:
                m["src_sha256"] = "0" * 64
            bad_hash_mapping.append(canonical(m).decode())
        with self.assertRaises(ValueError):
            legacy_typed_candidate(CandidateProjection(proj.snapshot_sha256, proj.family_namespace,
                                                       "zh", "my", proj.rows_json, tuple(bad_hash_mapping)),
                                   project=PROJECT, namespace=NS)

        # Legacy generic IMPORT provenance bypasses projection/mapping binding: publish_typed refuses.
        with self.assertRaisesRegex(ValueError, "provenance|mapping|projection"):
            self.reg.publish_typed(PROJECT, asset, name="bypass-import", provenance={"kind": "IMPORT"})
        wrong_prov = {"kind": "IMPORT", "operation": "mt_corpus_v1_projection",
                      "receipt_digests": [manifest["projection_id"]],
                      "projection_id": manifest["projection_id"],
                      "snapshot_sha256": "0" * 64,
                      "mapping_digest": mapping_digest(proj.mapping_json),
                      "family_namespace": proj.family_namespace}
        with self.assertRaises(ValueError):
            self.reg.publish_typed(PROJECT, asset, name="bypass-wrong-snapshot", provenance=wrong_prov)

        # Properly published candidate still requires complete exact mapping at training entry.
        pub = publish_corpus_candidate(self.reg, proj, project=PROJECT, namespace=NS, name="fit-bound")
        vid = pub["version_id"]
        cred = self.mint(vid, asset, proj)
        with self.assertRaisesRegex(ValueError, "mapping"):
            self.reg.verify_training_admission(PROJECT, vid, credential=cred)
        partial_mapping = [loads(x) for x in proj.mapping_json[:1]]
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, vid, credential=cred,
                                               mapping=partial_mapping)
        swapped_mapping = [loads(x) for x in proj.mapping_json]
        swapped_mapping[0], swapped_mapping[1] = swapped_mapping[1], swapped_mapping[0]
        # Reordering is fine because mapping_digest canonicalizes order and matching is by row_id.
        ok = self.reg.verify_training_admission(PROJECT, vid, credential=cred,
                                                mapping=swapped_mapping)
        self.assertTrue(ok["training_authorized"])

        # Non-corpus typed FIT assets lack corpus mapping provenance and cannot be admitted here.
        generic = import_rows(PROJECT, NS, "translation", "FIT", "d" * 64,
                              [{"id": "g1", "group": "gg", "role": "FIT", "origin": "fixture",
                                "direction": "zh-my", "source": "通用句", "target": "通用译"}])
        gpub = self.reg.publish_typed(PROJECT, generic, name="generic-fit", provenance={"kind": "IMPORT"})
        gcred = self.verifier.issue(project=PROJECT, version_id=gpub["version_id"],
                                    asset_id=generic.identity, logical_digest=generic.logical_digest,
                                    file_sha256=gpub["file_sha256"], mapping_digest="e" * 64,
                                    authority="mt-corpus-admission-board", credential_id="generic-cred")
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, gpub["version_id"], credential=gcred, mapping=[])

        # Legacy consumer paths refuse candidate source manifest or return non-authorized data only.
        with self.assertRaises(ValueError):
            self.reg.legacy_typed_view(PROJECT, vid, "FIT_SOURCE_MANIFEST")
        with self.assertRaises(ValueError):
            self.reg.export(PROJECT, vid)
        legacy_prompt_view = self.reg.legacy_typed_view(PROJECT, vid, "FIT_PROMPTS_ONLY")
        self.assertTrue(all("target" not in r for r in legacy_prompt_view.rows))
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, vid, credential=legacy_prompt_view, projection=proj)

        # Legacy v1 registration path cannot mint a typed admitted version or authorized export.
        v1rows = [{"id": r["id"], "group": r["group"], "role": "FIT", "origin": r["origin"],
                   "direction": r["direction"], "source": r["source"], "target": r["target"]}
                  for r in asset.rows]
        v1 = self.reg.register(PROJECT, v1rows, name="legacy-v1", schema="translation",
                               source={"kind": "LOCAL_FILE"})
        self.assertFalse(v1["training_authorized"])
        self.assertFalse(self.reg.export(PROJECT, v1["version_id"], view="training")["training_authorized"])
        with self.assertRaises((KeyError, ValueError)):
            self.reg.verify_training_admission(PROJECT, v1["version_id"], credential=cred, projection=proj)

    def test_admission_revalidates_mapping_and_ancestry_beyond_storage(self):
        proj = project(read_snapshot(raw(unit("s1", "f1"))))
        asset = legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        base_entry = loads(proj.mapping_json[0])
        base_prov = corpus_provenance(proj)

        # Even when a candidate reaches storage with signed provenance/credential digests,
        # training entry re-checks mapping hash, group, dialogue/speakers and family ancestry.
        cases = []
        bad_hash = {**base_entry, "src_sha256": "0" * 64}
        cases.append(("hash", [bad_hash], asset, "hash mismatch"))
        bad_group = {**base_entry, "family_id": "other-family"}
        cases.append(("group", [bad_group], asset, "group mismatch"))
        speaker_entry = {**base_entry, "source_speakers": ["A"]}
        cases.append(("speakers", [speaker_entry], asset, "dialogue or speaker"))
        custom_anc = digest("detached-ancestry")
        anc_rows = [{**r, "ancestor_families": [custom_anc]} for r in asset.rows]
        anc_asset = TextAsset(PROJECT, NS, "translation", "FIT", asset.source_digest, (),
                              asset.operation_digest, tuple(canonical(r).decode() for r in anc_rows))
        cases.append(("ancestry", [base_entry], anc_asset, "ancestor family binding"))

        for label, entries, cand_asset, pattern in cases:
            with self.subTest(case=label):
                mdig = mapping_digest(entries)
                prov = {**base_prov, "mapping_digest": mdig}
                pub = self.reg.publish_typed(PROJECT, cand_asset, name="stored-" + label,
                                             provenance=prov)
                self.assertFalse(pub["training_authorized"])
                cred = self.mint(pub["version_id"], cand_asset, proj, mapping_digest=mdig)
                with self.assertRaisesRegex(ValueError, pattern):
                    self.reopen().verify_training_admission(PROJECT, pub["version_id"],
                                                            credential=cred,
                                                            mapping=entries)

    def test_pinned_issuer_authority_and_startup_only_trust(self):
        proj = project(read_snapshot(raw(unit("s1", "f1"))))
        asset = legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        pub = publish_corpus_candidate(self.reg, proj, project=PROJECT, namespace=NS, name="pin-fit")
        vid = pub["version_id"]
        cred = self.mint(vid, asset, proj)
        self.assertEqual(self.verifier.authorities, frozenset({AUTHORITY}))
        self.assertNotIn(KEY.hex(), repr(self.verifier))
        self.assertNotIn(KEY.decode(), repr(self.verifier))

        # Verifier construction pins a strict non-empty, non-wildcard authority allowlist.
        for bad_auth in (None, [], (), set(), {"*"}, {"ALL"}, [""], [" "], [" leading"],
                         ["trailing "], [123], AUTHORITY):
            with self.subTest(bad_auth=bad_auth), self.assertRaises(ValueError):
                TrainingAdmissionVerifier(KEY, authorities=bad_auth)

        # issue enforces pinned issuer allowlist.
        for bad_issuer in ("unpinned-board", "*", AUTHORITY + " "):
            with self.subTest(bad_issuer=bad_issuer), self.assertRaisesRegex(ValueError, "authority"):
                self.mint(vid, asset, proj, authority=bad_issuer)

        # Even with a correctly HMAC-signed body from the same key, verify rejects unpinned authority.
        body = {k: v for k, v in cred.items() if k != "signature"}
        body["authority"] = "rogue-board"
        sig = hmac.new(KEY, canonical(body), hashlib.sha256).hexdigest()
        rogue_cred = {**body, "signature": sig}
        with self.assertRaisesRegex(ValueError, "authority"):
            self.verifier.verify(rogue_cred, expected={})
        with self.assertRaisesRegex(ValueError, "authority"):
            self.reg.verify_training_admission(PROJECT, vid, credential=rogue_cred, projection=proj)

        # Arbitrary caller-minted authorities/keys are never trusted by the registry.
        attacker_key = b"attacker-controlled-secret-key-32bytes-long"
        rogue_verifier = TrainingAdmissionVerifier(attacker_key, authorities=("rogue-board",))
        rogue_minted = rogue_verifier.issue(
            project=PROJECT, version_id=vid, asset_id=asset.identity, logical_digest=asset.logical_digest,
            file_sha256=pub["file_sha256"], mapping_digest=mapping_digest(proj.mapping_json),
            authority="rogue-board", credential_id="rogue-cred")
        with self.assertRaises(ValueError):
            self.reg.verify_training_admission(PROJECT, vid, credential=rogue_minted, projection=proj)

        # Impersonating the allowed authority name with an attacker key still fails signature/key_id.
        impersonator = TrainingAdmissionVerifier(attacker_key, authorities=(AUTHORITY,))
        fake_cred = impersonator.issue(
            project=PROJECT, version_id=vid, asset_id=asset.identity, logical_digest=asset.logical_digest,
            file_sha256=pub["file_sha256"], mapping_digest=mapping_digest(proj.mapping_json),
            authority=AUTHORITY, credential_id="impersonated-cred")
        self.assertNotEqual(fake_cred["key_id"], cred["key_id"])
        with self.assertRaisesRegex(ValueError, "signature"):
            self.reg.verify_training_admission(PROJECT, vid, credential=fake_cred, projection=proj)

        # Per-call verifier argument is not accepted at all (even the legitimate verifier).
        with self.assertRaises(TypeError):
            self.reg.verify_training_admission(PROJECT, vid, credential=cred, verifier=self.verifier, projection=proj)
        with self.assertRaises(TypeError):
            self.reg.load_typed_for_training(PROJECT, vid, credential=cred, verifier=self.verifier, projection=proj)

        # Unconfigured registry fails closed at training entry.
        unbound = DatasetRegistry(self.db_path, self.data_root)
        with self.assertRaisesRegex(ValueError, "not configured at startup"):
            unbound.verify_training_admission(PROJECT, vid, credential=cred, projection=proj)
        with self.assertRaisesRegex(ValueError, "not configured at startup"):
            unbound.load_typed_for_training(PROJECT, vid, credential=cred, projection=proj)
        self.assertFalse(unbound.get_typed(PROJECT, vid)["training_authorized"])

    def test_startup_env_and_key_file_configuration_paths(self):
        proj = project(read_snapshot(raw(unit("s1", "f1"))))
        asset = legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        pub = publish_corpus_candidate(self.reg, proj, project=PROJECT, namespace=NS, name="env-fit")
        vid = pub["version_id"]
        cred = self.mint(vid, asset, proj)

        reg = DatasetRegistry(self.db_path, self.data_root)
        with self.assertRaisesRegex(ValueError, "startup"):
            reg.verify_training_admission(PROJECT, vid, credential=cred, projection=proj)

        loaded_verifier = load_startup_training_admission_from_env(
            reg, env={ENV_ADMISSION_KEY_HEX: KEY.hex(), ENV_ADMISSION_AUTHORITIES: f"{AUTHORITY}, secondary-board"})
        self.assertEqual(loaded_verifier.authorities, frozenset({AUTHORITY, "secondary-board"}))
        self.assertTrue(reg.verify_training_admission(PROJECT, vid, credential=cred, projection=proj)["training_authorized"])

        # Both listed authorities are allowed; an unlisted authority is refused.
        secondary = TrainingAdmissionVerifier(KEY, authorities=("secondary-board",)).issue(
            project=PROJECT, version_id=vid, asset_id=asset.identity, logical_digest=asset.logical_digest,
            file_sha256=pub["file_sha256"], mapping_digest=mapping_digest(proj.mapping_json),
            authority="secondary-board", credential_id="secondary-cred")
        self.assertTrue(reg.verify_training_admission(PROJECT, vid, credential=secondary, projection=proj)["training_authorized"])
        body = {k: v for k, v in cred.items() if k != "signature"}
        body["authority"] = "unlisted-board"
        unlisted = {**body, "signature": hmac.new(KEY, canonical(body), hashlib.sha256).hexdigest()}
        with self.assertRaisesRegex(ValueError, "authority"):
            reg.verify_training_admission(PROJECT, vid, credential=unlisted, projection=proj)

        # Key file path variant (hex file with trailing newline) works through startup config.
        key_file = self.root / "admission.key"
        key_file.write_text(KEY.hex().upper() + "\n", encoding="ascii")
        reg_file = DatasetRegistry(self.db_path, self.data_root)
        load_startup_training_admission_from_env(
            reg_file, env={ENV_ADMISSION_KEY_FILE: str(key_file), ENV_ADMISSION_AUTHORITIES: AUTHORITY})
        self.assertTrue(reg_file.verify_training_admission(PROJECT, vid, credential=cred, projection=proj)["training_authorized"])

        # Malformed/ambiguous environment configs fail closed without binding trust.
        oversized = self.root / "oversized.key"
        oversized.write_text("a" * 5000, encoding="ascii")
        bad_envs = [
            {},
            {ENV_ADMISSION_KEY_HEX: KEY.hex(), ENV_ADMISSION_KEY_FILE: str(key_file), ENV_ADMISSION_AUTHORITIES: AUTHORITY},
            {ENV_ADMISSION_KEY_HEX: "zz", ENV_ADMISSION_AUTHORITIES: AUTHORITY},
            {ENV_ADMISSION_KEY_HEX: "abc", ENV_ADMISSION_AUTHORITIES: AUTHORITY},
            {ENV_ADMISSION_KEY_HEX: "00" * 16, ENV_ADMISSION_AUTHORITIES: AUTHORITY},
            {ENV_ADMISSION_KEY_HEX: KEY.hex()},
            {ENV_ADMISSION_KEY_HEX: KEY.hex(), ENV_ADMISSION_AUTHORITIES: ""},
            {ENV_ADMISSION_KEY_HEX: KEY.hex(), ENV_ADMISSION_AUTHORITIES: " , "},
            {ENV_ADMISSION_KEY_HEX: KEY.hex(), ENV_ADMISSION_AUTHORITIES: "*"},
            {ENV_ADMISSION_KEY_HEX: KEY.hex(), ENV_ADMISSION_AUTHORITIES: AUTHORITY + ","},
            {ENV_ADMISSION_KEY_FILE: str(self.root / "missing.key"), ENV_ADMISSION_AUTHORITIES: AUTHORITY},
            {ENV_ADMISSION_KEY_FILE: str(self.root), ENV_ADMISSION_AUTHORITIES: AUTHORITY},
            {ENV_ADMISSION_KEY_FILE: str(oversized), ENV_ADMISSION_AUTHORITIES: AUTHORITY},
        ]
        for i, bad_env in enumerate(bad_envs):
            with self.subTest(idx=i):
                r = DatasetRegistry(self.db_path, self.data_root)
                with self.assertRaises(ValueError):
                    load_startup_training_admission_from_env(r, env=bad_env)
                with self.assertRaisesRegex(ValueError, "not configured at startup"):
                    r.verify_training_admission(PROJECT, vid, credential=cred, projection=proj)

    def test_group_ledger_missing_vs_cross_role_and_safe_backfill(self):
        import sqlite3

        def sql_exec(stmt, args=(), fetch=False):
            db = sqlite3.connect(self.db_path)
            try:
                cur = db.execute(stmt, args)
                out = cur.fetchall() if fetch else None
                db.commit()
                return out
            finally:
                db.close()

        proj = project(read_snapshot(raw(unit("s1", "f1"))))
        asset = legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        pub = publish_corpus_candidate(self.reg, proj, project=PROJECT, namespace=NS, name="ledger-fit")
        vid = pub["version_id"]
        cred = self.mint(vid, asset, proj)
        gkey = asset.rows[0]["group"]
        self.assertTrue(self.reg.verify_training_admission(PROJECT, vid, credential=cred, projection=proj)["training_authorized"])

        # Simulate pre-change DB: marker absent and GROUP rows absent.
        sql_exec("DELETE FROM typed_partitions WHERE project=? AND kind='GROUP'", (PROJECT,))
        sql_exec("DELETE FROM typed_ledger_backfill WHERE project=?", (PROJECT,))
        reg_pre = self.reopen()
        with self.assertRaises(ValueError) as ctx:
            reg_pre.verify_training_admission(PROJECT, vid, credential=cred, projection=proj)
        self.assertIn("missing GROUP", str(ctx.exception))
        self.assertNotIn("cross-role", str(ctx.exception))
        # Verification is read-only on failure (did not silently backfill or grant).
        self.assertEqual(sql_exec("SELECT COUNT(*) FROM typed_partitions WHERE kind='GROUP'", fetch=True)[0][0], 0)

        # Safe migration backfills from verified stored versions; pre-change FIT is then admitted normally.
        rep = self.reopen().backfill_typed_partitions(PROJECT)
        self.assertEqual(rep["status"], "BACKFILLED")
        self.assertFalse(rep["training_authorized"])
        self.assertTrue(self.reopen().verify_training_admission(PROJECT, vid, credential=cred, projection=proj)["training_authorized"])
        self.assertEqual(self.reopen().backfill_typed_partitions(PROJECT)["status"], "ALREADY_CURRENT")

        # Missing single GROUP row (even with marker set) fails closed with missing error, not cross-role.
        sql_exec("DELETE FROM typed_partitions WHERE project=? AND kind='GROUP' AND key=?", (PROJECT, gkey))
        with self.assertRaises(ValueError) as ctx_missing:
            self.reopen().verify_training_admission(PROJECT, vid, credential=cred, projection=proj)
        self.assertIn("missing GROUP", str(ctx_missing.exception))
        self.assertNotIn("cross-role", str(ctx_missing.exception))
        self.assertEqual(self.reopen().backfill_typed_partitions(PROJECT, force=True)["status"], "BACKFILLED")
        self.assertTrue(self.reopen().verify_training_admission(PROJECT, vid, credential=cred, projection=proj)["training_authorized"])

        # Genuine cross-role ledger conflict gives cross-role error, never mislabeled as missing.
        sql_exec("UPDATE typed_partitions SET role='RETENTION' WHERE project=? AND kind='GROUP' AND key=?", (PROJECT, gkey))
        with self.assertRaises(ValueError) as ctx_cross:
            self.reopen().verify_training_admission(PROJECT, vid, credential=cred, projection=proj)
        self.assertIn("cross-role", str(ctx_cross.exception))
        self.assertNotIn("missing GROUP", str(ctx_cross.exception))

    def test_group_backfill_atomic_rollback_and_legacy_v1_blind_spot(self):
        import sqlite3

        root2 = self.root / "ledger2"
        root2.mkdir(parents=True, exist_ok=True)
        reg = DatasetRegistry(root2 / "db.sqlite", root2 / "data")

        def sql_exec(stmt, args=(), fetch=False):
            db = sqlite3.connect(root2 / "db.sqlite")
            try:
                cur = db.execute(stmt, args)
                out = cur.fetchall() if fetch else None
                db.commit()
                return out
            finally:
                db.close()

        ret_old = import_rows("p", NS, "translation", "RETENTION", "1" * 64,
                              [{"id": "old-r", "group": "old-group", "role": "RETENTION", "origin": "fixture",
                                "direction": "zh-my", "source": "held-out-only-source", "target": "held-target"}])
        pub_ret = reg.publish_typed("p", ret_old, name="ret-old", provenance={"kind": "IMPORT"})
        self.assertFalse(pub_ret["training_authorized"])

        # Simulate pre-change ledger where this RETENTION version had no GROUP key.
        sql_exec("DELETE FROM typed_partitions WHERE project='p' AND kind='GROUP'")
        sql_exec("DELETE FROM typed_ledger_backfill WHERE project='p'")

        fit_new = import_rows("p", NS, "translation", "FIT", "2" * 64,
                              [{"id": "new-r", "group": "old-group", "role": "FIT", "origin": "fixture",
                                "direction": "zh-my", "source": "different-fit-source", "target": "fit-target"}])
        # Publishing FIT cannot bypass pre-change RETENTION GROUP: in-transaction backfill catches it,
        # and rolls back the entire publish + partial backfill atomically (DB and Parquet).
        with self.assertRaisesRegex(ValueError, "cross-role"):
            reg.publish_typed("p", fit_new, name="fit-colliding", provenance={"kind": "IMPORT"})
        self.assertEqual(sql_exec("SELECT COUNT(*) FROM typed_versions WHERE project='p'", fetch=True)[0][0], 1)
        self.assertEqual(sql_exec("SELECT COUNT(*) FROM typed_partitions WHERE project='p' AND kind='GROUP'", fetch=True)[0][0], 0)
        self.assertEqual(sql_exec("SELECT COUNT(*) FROM typed_ledger_backfill WHERE project='p'", fetch=True)[0][0], 0)
        self.assertEqual(len(list((root2 / "data" / "p" / "v2").glob("*.parquet"))), 1)

        # Explicit safe backfill populates historical RETENTION role; new FIT is still refused afterwards.
        reg.backfill_typed_partitions("p")
        self.assertEqual(sql_exec("SELECT role FROM typed_partitions WHERE kind='GROUP' AND key='old-group'", fetch=True)[0][0],
                         "RETENTION")
        with self.assertRaisesRegex(ValueError, "cross-role"):
            reg.publish_typed("p", fit_new, name="fit-colliding-2", provenance={"kind": "IMPORT"})

        # Failed backfill on conflicting roles rolls back and never marks ledger ready.
        fit_other = import_rows("p", NS, "translation", "FIT", "4" * 64,
                                [{"id": "fo", "group": "other-group", "role": "FIT", "origin": "fixture",
                                  "direction": "zh-my", "source": "fit-source-other", "target": "fit-target-o"}])
        reg.publish_typed("p", fit_other, name="fit-other", provenance={"kind": "IMPORT"})
        sql_exec("DELETE FROM typed_ledger_backfill WHERE project='p'")
        sql_exec("UPDATE typed_partitions SET role='RETENTION' WHERE project='p' AND kind='GROUP' AND key='other-group'")
        with self.assertRaisesRegex(ValueError, "cross-role"):
            reg.backfill_typed_partitions("p")
        self.assertEqual(sql_exec("SELECT COUNT(*) FROM typed_ledger_backfill WHERE project='p'", fetch=True)[0][0], 0)

        # Legacy v1 GROUP blind spot closed for new writes and pre-change v1 rows via backfill.
        root3 = self.root / "ledger3"
        root3.mkdir(parents=True, exist_ok=True)
        reg3 = DatasetRegistry(root3 / "db.sqlite", root3 / "data")
        v1rows = [{"id": "v1", "group": "v1-family", "role": "FIT", "origin": "fixture",
                   "direction": "zh-my", "source": "legacy-source", "target": "legacy-target"}]
        reg3.register("p", v1rows, name="v1-legacy", schema="translation", source={"kind": "LOCAL_FILE"})
        held_same_group = import_rows("p", NS, "translation", "RETENTION", "5" * 64,
                                      [{"id": "h", "group": "v1-family", "role": "RETENTION", "origin": "fixture",
                                        "direction": "zh-my", "source": "other-ret-source", "target": "ret-t"}])
        with self.assertRaisesRegex(ValueError, "cross-role"):
            reg3.publish_typed("p", held_same_group, name="ret-v1-group", provenance={"kind": "IMPORT"})

        db = sqlite3.connect(root3 / "db.sqlite")
        try:
            db.execute("DELETE FROM typed_partitions WHERE project='p' AND kind='GROUP'")
            db.execute("DELETE FROM typed_ledger_backfill WHERE project='p'")
            db.commit()
        finally:
            db.close()
        with self.assertRaisesRegex(ValueError, "cross-role"):
            reg3.publish_typed("p", held_same_group, name="ret-v1-group-2", provenance={"kind": "IMPORT"})

    def test_historical_source_original_family_collision_across_snapshots(self):
        a = unit("sa", "fa", split="train", original_split="train")
        a["sources"][0]["original_family"] = "shared-original-family"
        b = unit("sb", "fb", split="test", original_split="test", zh="另一句测试", my="M-test")
        b["sources"][0]["original_family"] = "shared-original-family"
        s1 = read_snapshot(raw(a))
        s2 = read_snapshot(raw(b))
        with self.assertRaisesRegex(ContractError, "original_family|original"):
            check_cross_snapshot_history([s1, s2])


if __name__ == "__main__":
    unittest.main()
