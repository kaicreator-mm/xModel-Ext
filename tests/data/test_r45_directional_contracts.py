"""T07A explicit zh/en/X six-direction data contract acceptance tests.

CPU-only synthetic corpus fixtures (explicitly marked synthetic=True) exercise real
Parquet/Arrow serialization and identity logic. They are not six-direction FIT
training assets, not quality evidence, and never grant training admission.
"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from xmodel_ext.contracts import ContractError, DIRECTIONS, canonical, digest, loads
from xmodel_ext.contracts import legacy as legacy_contracts
from xmodel_ext.contracts.directional import DirectionSetContract, six_directions
from xmodel_ext.data.processing import (
    TextAsset, import_rows, write_parquet as legacy_write_parquet,
    read_parquet as legacy_read_parquet,
)
from xmodel_ext.data.processing.directional import (
    DirectionalTextAsset, bind_directional_roles, check_directional_partitions,
    combine_directional, directional_view, import_directional_rows,
    read_directional_arrow, read_directional_parquet,
    reopen_directional_arrow, reopen_directional_parquet,
    write_directional_arrow, write_directional_parquet,
)
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.data.translation_corpus import (
    CandidateProjection, check_cross_snapshot_history, directional_corpus_provenance,
    directional_coverage, directional_typed_candidate, legacy_typed_candidate,
    project_candidates, project_direction_candidates, read_snapshot,
    verify_directional_candidate,
)

NS = "engineering_fixture"
FAMILY_NS = "mt-t07a"
PROJECT = "p-t07a"
X_MY = ("zh", "en", "my")


def expr(eid, text, speakers=()):
    return {"id": eid, "text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "origin": "imported", "producer": "t07a synthetic contract fixture",
            "parents": [], "speakers": list(speakers)}


def make_unit(sid, family, x_lang="my", *, split="train", kind="text", state="candidate",
              flags=(), original_split=None, statuses=None, omit_edges=(),
              zh_text=None, en_text=None, x_text=None):
    zh_text = f"中文句子{sid}付款期限" if zh_text is None else zh_text
    en_text = f"English sentence {sid} payment deadline" if en_text is None else en_text
    x_text = f"X-{x_lang} text {sid} content" if x_text is None else x_text
    speakers = []
    if kind == "dialogue":
        zh_text, en_text, x_text = (t + "\n第二轮" for t in (zh_text, en_text, x_text))
        speakers = ["A", "B"]
    statuses = statuses or {}
    omit = set(omit_edges)
    langs = ("zh", "en", x_lang)
    eids = {"zh": "z", "en": "e", x_lang: "x"}
    alignments = []
    for a in langs:
        for b in langs:
            if a == b or (a, b) in omit:
                continue
            alignments.append({"src": eids[a], "tgt": eids[b],
                               "status": statuses.get((a, b), "checked"),
                               "evidence": f"review {eids[a]}->{eids[b]} {sid}"})
    original_split = split if original_split is None else original_split
    return {
        "schema_version": "1.0.0", "semantic_id": sid, "family_id": family,
        "domain": "business", "kind": kind, "split": split, "state": state,
        "synthetic": True, "training_admitted": False, "external_accepted": False,
        "admission_status": "PENDING_VERIFICATION",
        "sources": [{"dataset": "fixture_mt", "version": "1", "record_id": sid,
                     "path": "fixture.jsonl", "file_sha256": "a" * 64, "row": 1,
                     "direction": "parallel", "original_split": original_split,
                     "original_family": family, "original_status": "candidate"}],
        "expressions": {"zh": [expr("z", zh_text, speakers)],
                        "en": [expr("e", en_text, speakers)],
                        x_lang: [expr("x", x_text, speakers)]},
        "alignments": alignments, "constraints": {"deadline": "7 days"}, "flags": list(flags),
    }


def raw(*units):
    return "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units).encode("utf-8")


def six_snapshot(x_lang="my", count=3):
    return read_snapshot(raw(*[
        make_unit(f"s{i}", f"f{i}", x_lang, zh_text=f"第{i}条中文句子", en_text=f"English number {i}",
                  x_text=f"X {x_lang} sentence {i}")
        for i in range(1, count + 1)
    ]))


class DirectionContractTests(unittest.TestCase):
    def test_versioned_contract_six_edges_and_validation(self):
        c = DirectionSetContract("my")
        expected = {"zh-en", "en-zh", "zh-my", "my-zh", "en-my", "my-en"}
        self.assertEqual(set(c.directions), expected)
        self.assertEqual(set(c.all_directions), expected)
        self.assertEqual(len(c.directions), 6)
        self.assertEqual(c.languages, ("zh", "en", "my"))
        self.assertEqual(c.x_language, "my")
        self.assertEqual(six_directions("my"), c.all_directions)
        self.assertEqual(c.version, "1.0.0")
        self.assertEqual(c.manifest["contract_digest"], c.contract_digest)
        self.assertFalse(c.manifest["training_authorized"])
        self.assertEqual(c.manifest["data_admission"], "UNKNOWN")
        self.assertEqual(DirectionSetContract.from_manifest(c.manifest), c)
        self.assertEqual(c.require_direction("zh-en"), ("zh", "en"))
        self.assertIn("en-my", c)
        self.assertNotIn("zh-vi", c)
        with self.assertRaises(ContractError):
            c.require_direction("zh-vi")
        with self.assertRaises(ContractError):
            c.endpoints("my-my")
        for bad_x in ("zh", "en", "", "EN", "my-en", "my1", 123, None):
            with self.subTest(bad_x=bad_x), self.assertRaises(ContractError):
                DirectionSetContract(bad_x)
        with self.assertRaises(ContractError):
            DirectionSetContract("my", version="")
        with self.assertRaises(ContractError):
            DirectionSetContract("my", directions=("zh-en", "zh-vi"))
        with self.assertRaises(ContractError):
            DirectionSetContract("my", directions=())
        with self.assertRaises(ContractError):
            DirectionSetContract("my", directions=("zh-en", "zh-en"))
        tampered = dict(c.manifest, x_language="vi")
        with self.assertRaises(ContractError):
            DirectionSetContract.from_manifest(tampered)
        tampered2 = dict(c.manifest, training_authorized=True)
        with self.assertRaises(ContractError):
            DirectionSetContract.from_manifest(tampered2)
        # Explicit subset direction set is honored without inventing other edges.
        sub = DirectionSetContract("my", version="1.1.0", directions=["my-zh", "zh-en"])
        self.assertEqual(sub.directions, ("my-zh", "zh-en"))
        self.assertNotEqual(sub.contract_digest, c.contract_digest)
        self.assertEqual(DirectionSetContract.for_languages(("vi", "zh", "en")), DirectionSetContract("vi"))
        self.assertEqual(DirectionSetContract.from_languages(["zh", "en", "my"]), c)
        with self.assertRaises(ContractError):
            DirectionSetContract.for_languages(("zh", "en", "en"))

    def test_legacy_directions_and_apis_unchanged(self):
        self.assertEqual(legacy_contracts.DIRECTIONS, frozenset({"zh-my", "my-zh"}))
        self.assertIs(DIRECTIONS, legacy_contracts.DIRECTIONS)
        self.assertEqual(DIRECTIONS, {"zh-my", "my-zh"})
        snap = six_snapshot("my")
        for d in ("zh-en", "en-zh", "en-my", "my-en"):
            src, tgt = d.split("-")
            proj = project_candidates(snap, family_namespace=FAMILY_NS,
                                      source_language=src, target_language=tgt)
            self.assertTrue(proj.rows)
            with self.assertRaisesRegex(ContractError, "direction unsupported"):
                legacy_typed_candidate(proj, project=PROJECT, namespace=NS)
        with self.assertRaises(ValueError):
            import_rows(PROJECT, NS, "translation", "FIT", "b" * 64,
                        [{"id": "r1", "group": "g1", "role": "FIT", "origin": "x",
                          "direction": "zh-en", "source": "你好", "target": "hello"}])
        # Legacy typed candidate for zh-my still works through legacy registry publication.
        zm = project_candidates(snap, family_namespace=FAMILY_NS,
                                source_language="zh", target_language="my")
        legacy_asset = legacy_typed_candidate(zm, project=PROJECT, namespace=NS)
        self.assertIsInstance(legacy_asset, TextAsset)
        with TemporaryDirectory() as td:
            reg = DatasetRegistry(Path(td) / "db.sqlite", Path(td) / "data")
            pub = reg.publish_typed(PROJECT, legacy_asset, name="legacy-fit",
                                    provenance={"kind": "IMPORT", "operation": "mt_corpus_v1_projection",
                                                "receipt_digests": [zm.manifest["projection_id"]],
                                                "projection_id": zm.manifest["projection_id"],
                                                "snapshot_sha256": zm.snapshot_sha256,
                                                "mapping_digest": digest(zm.manifest["mapping"]),
                                                "family_namespace": FAMILY_NS})
            self.assertFalse(pub["training_authorized"])
            with self.assertRaises(ValueError):
                reg.verify_training_admission(PROJECT, pub["version_id"], projection=zm)

    def test_scoped_typed_candidates_never_enter_legacy_registry_or_admission(self):
        snap = six_snapshot("my")
        c = DirectionSetContract("my")
        bundle = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)
        zm_asset = bundle.typed_candidate("zh-my", project=PROJECT, namespace=NS)
        self.assertIsInstance(zm_asset, DirectionalTextAsset)
        self.assertNotIsInstance(zm_asset, TextAsset)
        self.assertFalse(zm_asset.metadata()["training_authorized"])
        self.assertEqual(zm_asset.metadata()["data_admission"], "UNKNOWN")
        # Same logical rows as legacy candidate for zh-my, but domain-separated identity.
        legacy_zm = legacy_typed_candidate(bundle.projection_for("zh-my"),
                                           project=PROJECT, namespace=NS)
        self.assertEqual(zm_asset.rows, legacy_zm.rows)
        self.assertNotEqual(zm_asset.identity, legacy_zm.identity)
        # Explicit DirectionSetContract instance is mandatory (raw dict manifests rejected).
        with self.assertRaisesRegex(ContractError, "explicit direction set contract"):
            directional_typed_candidate(bundle.projection_for("zh-my"), contract=c.manifest,
                                        project=PROJECT, namespace=NS)
        empty_vi = project_candidates(read_snapshot(raw(make_unit("u1", "uf1", "vi",
                                                                 statuses={("zh", "vi"): "pending"}))),
                                      family_namespace=FAMILY_NS,
                                      source_language="zh", target_language="vi")
        with self.assertRaisesRegex(ContractError, "unchecked|missing"):
            directional_typed_candidate(empty_vi, contract=DirectionSetContract("vi"),
                                        project=PROJECT, namespace=NS)
        with TemporaryDirectory() as td:
            reg = DatasetRegistry(Path(td) / "db.sqlite", Path(td) / "data")
            with self.assertRaises(ValueError):
                reg.publish_typed(PROJECT, zm_asset, name="scoped-bypass",
                                  provenance={"kind": "IMPORT"})
            # Scoped provenance carries contract binding and is not legacy-publishable.
            prov = directional_corpus_provenance(bundle.projection_for("zh-my"), contract=c)
            self.assertFalse(prov["training_authorized"])
            self.assertEqual(prov["contract_digest"], c.contract_digest)


class DirectionalRoundtripAndGapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_all_six_directions_real_arrow_parquet_roundtrip_and_reopen(self):
        for x_lang in ("my", "vi"):
            with self.subTest(x_lang=x_lang):
                c = DirectionSetContract(x_lang)
                snap = six_snapshot(x_lang)
                bundle = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)
                self.assertEqual(len(bundle.projections), 6)
                self.assertEqual(bundle.present_directions, sorted(c.directions))
                self.assertEqual(bundle.missing_directions, [])
                self.assertTrue(bundle.coverage["complete"])
                self.assertEqual(bundle.coverage["present_count"], 6)
                self.assertFalse(bundle.coverage["training_authorized"])
                for d in c.directions:
                    with self.subTest(direction=d):
                        view = bundle.view(d)
                        self.assertTrue(view["available"])
                        self.assertEqual(view["direction"], d)
                        self.assertEqual(view["role"], "FIT")
                        self.assertFalse(view["training_authorized"])
                        self.assertEqual(len(view["rows"]), 3)
                        self.assertEqual(len(view["row_bindings"]), 3)
                        for rb in view["row_bindings"]:
                            self.assertRegex(rb["semantic_id"], r"^s\d+$")
                            self.assertRegex(rb["family_id"], r"^f\d+$")
                        asset = bundle.typed_candidate(d, project=PROJECT, namespace=NS, snapshot=snap)
                        self.assertEqual({r["direction"] for r in asset.rows}, {d})
                        # Real Parquet write/read/reopen (reopen does not receive in-memory asset).
                        pq = self.root / f"{x_lang}-{d}.parquet"
                        pq_receipt = write_directional_parquet(asset, pq, contract=c)
                        self.assertTrue(pq.is_file())
                        self.assertEqual(pq_receipt["file_sha256"],
                                         hashlib.sha256(pq.read_bytes()).hexdigest())
                        self.assertFalse(pq_receipt["training_authorized"])
                        self.assertEqual(list(read_directional_parquet(asset, pq, pq_receipt, contract=c)),
                                         asset.rows)
                        reopened = reopen_directional_parquet(pq, pq_receipt, contract=c)
                        self.assertEqual(reopened, asset)
                        self.assertEqual(reopened.identity, asset.identity)
                        self.assertEqual(reopened.logical_digest, asset.logical_digest)
                        # Legacy duck-typed parquet codec also roundtrips rows identically.
                        pq_legacy = self.root / f"legacy-codec-{x_lang}-{d}.parquet"
                        r_leg = legacy_write_parquet(asset, pq_legacy)
                        self.assertEqual(list(legacy_read_parquet(asset, pq_legacy, r_leg)), asset.rows)

                        # Real HF Arrow directory write/read/reopen.
                        ar = self.root / f"{x_lang}-{d}-arrow"
                        ar_receipt = write_directional_arrow(asset, ar, contract=c)
                        self.assertFalse(ar_receipt["training_authorized"])
                        self.assertEqual(list(read_directional_arrow(asset, ar, ar_receipt, contract=c)),
                                         asset.rows)
                        ar_reopened = reopen_directional_arrow(ar, ar_receipt, contract=c)
                        self.assertEqual(ar_reopened, asset)
                        self.assertEqual(ar_reopened.identity, asset.identity)
                        # Verify mapping check receipt never grants admission.
                        ver = verify_directional_candidate(
                            asset, contract=c,
                            mapping=view["mapping"], snapshot=snap,
                            expected_mapping_digest=view["mapping_digest"])
                        self.assertTrue(ver["verified"])
                        self.assertFalse(ver["admitted"])
                        self.assertFalse(ver["training_authorized"])
                        self.assertEqual(ver["data_admission"], "UNKNOWN")

    def test_reopen_rejects_tamper_and_wrong_contract(self):
        c = DirectionSetContract("vi")
        snap = six_snapshot("vi")
        bundle = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)
        asset = bundle.typed_candidate("zh-vi", project=PROJECT, namespace=NS)
        pq = self.root / "zh-vi.parquet"
        receipt = write_directional_parquet(asset, pq, contract=c)
        original = pq.read_bytes()
        try:
            pq.write_bytes(b"corrupted parquet")
            with self.assertRaises(ValueError):
                reopen_directional_parquet(pq, receipt, contract=c)
        finally:
            pq.write_bytes(original)
        bad_receipt = {**receipt, "rows": receipt["rows"] + 1}
        with self.assertRaises(ValueError):
            reopen_directional_parquet(pq, bad_receipt, contract=c)
        wrong_x_contract = DirectionSetContract("th")
        with self.assertRaisesRegex(ContractError, "direction|contract"):
            reopen_directional_parquet(pq, receipt, contract=wrong_x_contract)
        with self.assertRaisesRegex(ContractError, "direction|contract"):
            write_directional_parquet(asset, self.root / "other.parquet", contract=wrong_x_contract)

        ar = self.root / "zh-vi-arrow"
        ar_receipt = write_directional_arrow(asset, ar, contract=c)
        (ar / "injected-file").write_bytes(b"tamper")
        with self.assertRaises(ValueError):
            reopen_directional_arrow(ar, ar_receipt, contract=c)

    def test_one_missing_edge_only_and_no_fabrication(self):
        # Only en->vi is unchecked (pending); reverse vi->en and pivot paths remain checked.
        units = [make_unit(f"s{i}", f"f{i}", "vi",
                           statuses={("en", "vi"): "pending"},
                           zh_text=f"中文 {i}", en_text=f"English {i}", x_text=f"Viet {i}")
                 for i in range(1, 4)]
        snap = read_snapshot(raw(*units))
        c = DirectionSetContract("vi")
        bundle = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)
        self.assertEqual(bundle.missing_directions, ["en-vi"])
        self.assertEqual(len(bundle.present_directions), 5)
        cov = bundle.coverage
        self.assertFalse(cov["complete"])
        self.assertEqual(cov["missing_count"], 1)
        self.assertEqual(cov["present_count"], 5)
        self.assertEqual(set(cov["by_direction"]), set(c.directions))
        for d in c.directions:
            if d == "en-vi":
                self.assertEqual(cov["by_direction"][d]["rows"], 0)
                self.assertEqual(cov["by_direction"][d]["status"], "MISSING")
                self.assertEqual(cov["by_direction"][d]["gap"]["reason"], "UNCHECKED_ALIGNMENT")
                self.assertEqual(cov["by_direction"][d]["gap"]["status_counts"].get("pending"), 3)
                view = bundle.view("en-vi")
                self.assertFalse(view["available"])
                self.assertEqual(view["rows"], [])
                self.assertEqual(view["mapping"], [])
            else:
                self.assertEqual(cov["by_direction"][d]["rows"], 3)
                self.assertEqual(cov["by_direction"][d]["status"], "AVAILABLE")
                asset = bundle.typed_candidate(d, project=PROJECT, namespace=NS)
                self.assertTrue(asset.rows)
        # Missing edge cannot be materialized into a typed asset or fabricated by pivot/reverse.
        with self.assertRaises(ContractError):
            bundle.typed_candidate("en-vi", project=PROJECT, namespace=NS)
        with self.assertRaisesRegex(ContractError, "missing|en-vi"):
            bundle.require_complete()
        with self.assertRaises(ContractError):
            directional_typed_candidate(bundle.projection_for("en-vi"), contract=c,
                                        project=PROJECT, namespace=NS)
        # Standalone coverage helper agrees with bundle coverage.
        self.assertEqual(directional_coverage(snap, contract=c, family_namespace=FAMILY_NS)["missing_directions"],
                         ["en-vi"])
        # Coverage report contains counts/digests only, never raw corpus sentences.
        self.assertNotIn("English 1", canonical(cov).decode())

    def test_pivot_and_reverse_edges_do_not_substitute_missing_directed_edge(self):
        # zh->vi pending, zh->en and en->vi checked: zh->vi must still be missing.
        statuses = {("zh", "vi"): "pending"}
        snap = read_snapshot(raw(make_unit("s1", "f1", "vi", statuses=statuses)))
        bundle = project_direction_candidates(snap, contract=DirectionSetContract("vi"),
                                              family_namespace=FAMILY_NS)
        self.assertIn("zh-vi", bundle.missing_directions)
        self.assertIn("zh-en", bundle.present_directions)
        self.assertIn("en-vi", bundle.present_directions)
        # Direction with no direct alignment edge at all (reverse only).
        snap2 = read_snapshot(raw(make_unit("s1", "f1", "vi", omit_edges=[("vi", "zh")])))
        b2 = project_direction_candidates(snap2, contract=DirectionSetContract("vi"),
                                          family_namespace=FAMILY_NS)
        self.assertEqual(b2.missing_directions, ["vi-zh"])
        self.assertIn("zh-vi", b2.present_directions)
        self.assertEqual(b2.view("vi-zh")["gap"]["reason"], "MISSING_ALIGNMENT")

    def test_unchecked_forged_mapping_and_tamper_rejected(self):
        u = make_unit("s1", "f1", "vi", statuses={("zh", "vi"): "pending"},
                      zh_text="已核对句", x_text="译文甲")
        # Add a second zh expression aligned to X only via pending edge (checked z->x also present
        # in a parallel unit so a valid zh-vi projection exists separately).
        z2_text = "未核对源句"
        z2 = {"id": "z2", "text": z2_text, "sha256": hashlib.sha256(z2_text.encode()).hexdigest(),
              "origin": "imported", "producer": "t07a synthetic contract fixture",
              "parents": [], "speakers": []}
        u["expressions"]["zh"].append(z2)
        u["alignments"].append({"src": "z2", "tgt": "x", "status": "pending",
                                "evidence": "unreviewed z2->x"})
        snap = read_snapshot(raw(u, make_unit("s2", "f2", "vi", zh_text="已核对句二", x_text="译文乙")))
        c = DirectionSetContract("vi")
        proj = project_candidates(snap, family_namespace=FAMILY_NS,
                                  source_language="zh", target_language="vi")
        # Only the s2 checked edge is projected; pending z2->x is excluded.
        self.assertEqual(len(proj.rows), 1)
        self.assertEqual(loads(proj.mapping_json[0])["src"], "z")

        # Hand-forged self-consistent rows+mapping for the unchecked z2->x edge.
        group = digest([FAMILY_NS, "f1"])
        src_sha = z2["sha256"]
        x_unit_expr = u["expressions"]["vi"][0]
        tgt_sha = x_unit_expr["sha256"]
        row_id = digest([FAMILY_NS, "s1", "z2", "x", src_sha, tgt_sha])
        forged_row = {"id": row_id, "group": group, "role": "FIT",
                      "origin": "mt-corpus-v1:" + snap.file_sha256, "direction": "zh-vi",
                      "source": z2_text, "target": x_unit_expr["text"]}
        forged_map = {"row_id": row_id, "semantic_id": "s1", "family_id": "f1",
                      "src": "z2", "tgt": "x", "kind": "text",
                      "source_speakers": [], "target_speakers": [],
                      "src_sha256": src_sha, "tgt_sha256": tgt_sha,
                      "alignment_evidence": "forged review claim"}
        forged = CandidateProjection(snap.file_sha256, FAMILY_NS, "zh", "vi",
                                     (canonical(forged_row).decode(),),
                                     (canonical(forged_map).decode(),))
        # Bound to snapshot, unchecked alignment is precisely rejected.
        with self.assertRaisesRegex(ContractError, "unchecked|checked"):
            directional_typed_candidate(forged, contract=c, project=PROJECT, namespace=NS,
                                        snapshot=snap)
        # Snapshot mismatch (wrong snapshot_sha256 for binding) also rejected.
        with self.assertRaisesRegex(ContractError, "snapshot"):
            directional_typed_candidate(forged, contract=c, project=PROJECT, namespace=NS,
                                        snapshot=read_snapshot(raw(make_unit("s9", "f9", "vi"))))

        # Tampered hashes, row ids, mapping count and non-contract direction are rejected.
        snap_ok = six_snapshot("my")
        bundle = project_direction_candidates(snap_ok, contract=DirectionSetContract("my"),
                                              family_namespace=FAMILY_NS)
        ok_proj = bundle.projection_for("zh-my")
        m0 = loads(ok_proj.mapping_json[0])
        bad_variants = [
            [dict(m0, src_sha256="0" * 64), *[loads(x) for x in ok_proj.mapping_json[1:]]],
            [dict(m0, row_id="b" * 64), *[loads(x) for x in ok_proj.mapping_json[1:]]],
            [loads(x) for x in ok_proj.mapping_json[:1]],
            [dict(m0, kind="audio"), *[loads(x) for x in ok_proj.mapping_json[1:]]],
            [dict(m0, source_speakers=["S1"]), *[loads(x) for x in ok_proj.mapping_json[1:]]],
        ]
        for bad in bad_variants:
            forged_p = CandidateProjection(ok_proj.snapshot_sha256, ok_proj.family_namespace,
                                           "zh", "my", ok_proj.rows_json,
                                           tuple(canonical(m).decode() for m in bad))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                directional_typed_candidate(forged_p, contract=DirectionSetContract("my"),
                                            project=PROJECT, namespace=NS)
        # Projection for direction outside explicit contract rejected even if non-empty.
        zh_en_proj = bundle.projection_for("zh-en")
        narrow_c = DirectionSetContract("my", directions=("zh-my", "my-zh"))
        with self.assertRaisesRegex(ContractError, "direction"):
            directional_typed_candidate(zh_en_proj, contract=narrow_c,
                                        project=PROJECT, namespace=NS)

    def test_snapshot_bound_candidate_verification_completeness_and_origin(self):
        snap = six_snapshot("my", count=3)
        c = DirectionSetContract("my")
        proj = project_candidates(snap, family_namespace=FAMILY_NS,
                                  source_language="zh", target_language="my")
        # Subset projection dropping one row: still a self-consistent 1:1 mapping bijection.
        drop_id = proj.rows[0]["id"]
        sub_rows = [r for r in proj.rows if r["id"] != drop_id]
        sub_map = [loads(m) for m in proj.mapping_json if loads(m)["row_id"] != drop_id]
        sub_proj = CandidateProjection(proj.snapshot_sha256, proj.family_namespace, "zh", "my",
                                       tuple(canonical(r).decode() for r in sub_rows),
                                       tuple(canonical(m).decode() for m in sub_map))
        # Without snapshot, self-declared subset passes pure bijection/hash checks (legacy trust model).
        sub_asset = directional_typed_candidate(sub_proj, contract=c, project=PROJECT, namespace=NS)
        self.assertEqual(len(sub_asset.rows), len(sub_rows))
        # With snapshot bound, incomplete/dropped-row projection is rejected precisely.
        with self.assertRaisesRegex(ContractError, "complete checked canonical snapshot projection"):
            directional_typed_candidate(sub_proj, contract=c, project=PROJECT, namespace=NS,
                                        snapshot=snap)
        with self.assertRaisesRegex(ContractError, "complete checked canonical snapshot projection"):
            verify_directional_candidate(sub_asset, contract=c, mapping=sub_map, snapshot=snap,
                                         family_namespace=FAMILY_NS)
        # Spoofed origin string on a row also fails snapshot-bound origin verification.
        spoof_rows = [dict(proj.rows[0], origin="mt-corpus-v1:" + "0" * 64)] + proj.rows[1:]
        spoof_proj = CandidateProjection(proj.snapshot_sha256, proj.family_namespace, "zh", "my",
                                         tuple(canonical(r).decode() for r in spoof_rows),
                                         proj.mapping_json)
        with self.assertRaises(ContractError):
            directional_typed_candidate(spoof_proj, contract=c, project=PROJECT, namespace=NS,
                                        snapshot=snap)
        # Legitimate complete canonical projection passes both paths.
        asset = directional_typed_candidate(proj, contract=c, project=PROJECT, namespace=NS, snapshot=snap)
        ver = verify_directional_candidate(asset, contract=c,
                                           mapping=[loads(x) for x in proj.mapping_json],
                                           snapshot=snap, family_namespace=FAMILY_NS)
        self.assertTrue(ver["verified"])
        self.assertFalse(ver["training_authorized"])
        # Wrong source_digest binding to another snapshot is rejected when snapshot supplied.
        with self.assertRaisesRegex(ContractError, "source_digest"):
            verify_directional_candidate(asset, contract=c,
                                         mapping=[loads(x) for x in proj.mapping_json],
                                         snapshot=six_snapshot("my", count=4),
                                         family_namespace=FAMILY_NS)

    def test_dialogue_and_unsupported_kinds_precisely_rejected_or_gapped(self):
        snap = read_snapshot(raw(make_unit("sd", "fd", "vi", kind="dialogue")))
        c = DirectionSetContract("vi")
        bundle = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)
        # Checked dialogue projections exist, but text-only typed candidates refuse them.
        for d in c.directions:
            view = bundle.view(d)
            self.assertFalse(view["text_candidate_supported"])
            self.assertEqual(view["gap"]["reason"], "UNSUPPORTED_DIALOGUE_KIND")
            self.assertIn(d, bundle.missing_directions)
            with self.assertRaisesRegex(ContractError, "dialogue|role-aware|kind"):
                bundle.typed_candidate(d, project=PROJECT, namespace=NS)
        # Dialogue rows cannot be smuggled via speaker fields or non-translation kind.
        rows = [{"id": "x1", "group": "g", "role": "FIT", "origin": "o",
                 "direction": "zh-vi", "source": "a", "target": "b",
                 "source_speakers": ["A"]}]
        # import_directional_rows builds canonical rows without speaker fields.
        asset = import_directional_rows(PROJECT, NS, "translation", "FIT", "c" * 64,
                                        [{k: v for k, v in rows[0].items() if k != "source_speakers"}],
                                        contract=c)
        forged_r = {**asset.rows[0], "source_speakers": ["A"]}
        with self.assertRaises(ValueError):
            DirectionalTextAsset(PROJECT, NS, "translation", "FIT", "c" * 64, (),
                                 asset.operation_digest,
                                 (canonical(forged_r).decode(),))
        with self.assertRaisesRegex(ContractError, "kind|translation"):
            import_directional_rows(PROJECT, NS, "instruction", "FIT", "c" * 64,
                                    [{"id": "i1", "group": "g", "role": "FIT", "origin": "o",
                                      "instruction": "do", "input": "", "output": "ok"}],
                                    contract=c)

    def test_cross_partition_and_cross_snapshot_history_rejected_precisely(self):
        c = DirectionSetContract("vi")
        # Historical held-out original_split on train candidate unit rejected.
        leaked = read_snapshot(raw(make_unit("s7", "f7", "vi", original_split="test")))
        with self.assertRaisesRegex(ContractError, "original_split|historical source"):
            project_direction_candidates(leaked, contract=c, family_namespace=FAMILY_NS)

        # Cross-snapshot family relabeling train -> dev rejected when history supplied.
        s1 = read_snapshot(raw(make_unit("s1", "f1", "vi", zh_text="历史句子", x_text="X1")))
        s2_dev = read_snapshot(raw(make_unit("s2", "f1", "vi", split="dev",
                                             zh_text="另一个不同句子", x_text="X2")))
        with self.assertRaisesRegex(ContractError, "family|partition"):
            project_direction_candidates(s2_dev, contract=c, family_namespace=FAMILY_NS,
                                         history=[s1])
        # Cross-snapshot normalized text moving to test rejected.
        s3_test = read_snapshot(raw(make_unit("s3", "f3", "vi", split="test",
                                              zh_text="  历史句子  ", x_text="X3")))
        with self.assertRaisesRegex(ContractError, "normalized text|partition"):
            project_direction_candidates(s3_test, contract=c, family_namespace=FAMILY_NS,
                                         history=[s1])
        # Within-snapshot partition conflict is rejected at read_snapshot.
        with self.assertRaisesRegex(ContractError, "family crosses partitions"):
            read_snapshot(raw(make_unit("a", "same-f", "vi", split="train", zh_text="句子甲"),
                              make_unit("b", "same-f", "vi", split="dev", zh_text="句子乙")))

        # Only-held-out (non-train) checked alignments produce precise partition gap, not fake FIT.
        dev_only = read_snapshot(raw(make_unit("d1", "df1", "vi", split="dev",
                                               zh_text="开发集独有句", x_text="X dev")))
        b = project_direction_candidates(dev_only, contract=c, family_namespace=FAMILY_NS)
        self.assertEqual(b.missing_directions, sorted(c.directions))
        self.assertEqual(b.view("zh-vi")["gap"]["reason"], "OUTSIDE_FIT_CANDIDATE_PARTITION")

    def test_x_replacement_keeps_zh_en_identical_and_changes_only_x_edges(self):
        # Case 1: one multi-language snapshot containing zh, en, my, vi -> contracts X=my
        # and X=vi produce byte-identical zh-en / en-zh projections and typed assets.
        def multi_unit(sid, family):
            u = make_unit(sid, family, "my", zh_text=f"中文 {sid}", en_text=f"English {sid}",
                          x_text=f"Myanmar {sid}")
            u["expressions"] = {"zh": [expr("z", f"中文 {sid}")],
                                "en": [expr("e", f"English {sid}")],
                                "my": [expr("m", f"Myanmar {sid}")],
                                "vi": [expr("v", f"Vietnamese {sid}")]}
            ids = {"zh": "z", "en": "e", "my": "m", "vi": "v"}
            al = []
            for a in ("zh", "en", "my", "vi"):
                for b in ("zh", "en", "my", "vi"):
                    if a != b:
                        al.append({"src": ids[a], "tgt": ids[b], "status": "checked",
                                   "evidence": f"review {ids[a]}->{ids[b]} {sid}"})
            u["alignments"] = al
            return u

        multi_snap = read_snapshot(raw(multi_unit("s1", "f1"), multi_unit("s2", "f2")))
        c_my, c_vi = DirectionSetContract("my"), DirectionSetContract("vi")
        bm = project_direction_candidates(multi_snap, contract=c_my, family_namespace=FAMILY_NS)
        bv = project_direction_candidates(multi_snap, contract=c_vi, family_namespace=FAMILY_NS)
        for d in ("zh-en", "en-zh"):
            self.assertEqual(bm.projection_for(d).manifest["projection_id"],
                             bv.projection_for(d).manifest["projection_id"])
            self.assertEqual(bm.projection_for(d).rows, bv.projection_for(d).rows)
            self.assertEqual(bm.typed_candidate(d, project=PROJECT, namespace=NS),
                             bv.typed_candidate(d, project=PROJECT, namespace=NS))

        # Case 2: separate per-X snapshots (different file bytes -> snapshot provenance differs),
        # while per-edge identity, group, text and semantic_id/family_id bindings stay identical.
        snap_my, snap_vi = six_snapshot("my", count=2), six_snapshot("vi", count=2)
        b_my = project_direction_candidates(snap_my, contract=c_my, family_namespace=FAMILY_NS)
        b_vi = project_direction_candidates(snap_vi, contract=c_vi, family_namespace=FAMILY_NS)
        for d in ("zh-en", "en-zh"):
            p_my, p_vi = b_my.projection_for(d), b_vi.projection_for(d)
            self.assertNotEqual(p_my.manifest["projection_id"], p_vi.manifest["projection_id"])
            for rm, rv in zip(p_my.rows, p_vi.rows):
                for k in ("id", "group", "direction", "source", "target", "role"):
                    self.assertEqual(rm[k], rv[k])
                self.assertNotEqual(rm["origin"], rv["origin"])  # snapshot provenance only
            mm = [loads(x) for x in p_my.mapping_json]
            mv = [loads(x) for x in p_vi.mapping_json]
            self.assertEqual([(m["row_id"], m["semantic_id"], m["family_id"], m["src"], m["tgt"])
                              for m in mm],
                             [(m["row_id"], m["semantic_id"], m["family_id"], m["src"], m["tgt"])
                              for m in mv])
        # X-specific directions change accordingly; undeclared X edges rejected by contract.
        self.assertIn("zh-my", b_my.present_directions)
        self.assertNotIn("zh-my", c_vi.directions)
        self.assertIn("zh-vi", b_vi.present_directions)
        with self.assertRaises(ContractError):
            b_vi.view("zh-my")
        with self.assertRaises(ContractError):
            b_my.view("zh-vi")
        # Shared scenario family namespace/family_id binds across X sets.
        g_en = b_my.view("zh-en")["row_bindings"][0]["group"]
        g_vi = b_vi.view("zh-vi")["row_bindings"][0]["group"]
        self.assertEqual(g_en, g_vi)
        # with_x_language produces equivalent X replacement.
        self.assertEqual(c_my.with_x_language("vi"), c_vi)

    def test_directional_processing_views_partitions_and_composition(self):
        c = DirectionSetContract("vi")
        th_only = DirectionSetContract("th", directions=("zh-th",))
        snap = six_snapshot("vi", count=3)
        bundle = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)
        assets = [bundle.typed_candidate(d, project=PROJECT, namespace=NS) for d in c.directions]
        for a in assets:
            sup = directional_view(a, "FIT_SUPERVISION", contract=c)
            self.assertIn("target", sup["rows"][0])
            self.assertFalse(sup["training_authorized"])
            pview = directional_view(a, "FIT_PROMPTS_ONLY", contract=c)
            self.assertNotIn("target", pview["rows"][0])
            self.assertIn("direction", pview["rows"][0])
            with self.assertRaises(ContractError):
                directional_view(a, "FIT_SUPERVISION", contract=th_only)
            with self.assertRaises(ValueError):
                directional_view(a, "DEV_SELECTION_EVAL_ONLY", contract=c)
        # Combining all six FIT directions requires explicit contract and keeps all directions.
        combined = combine_directional(assets, contract=c)
        self.assertEqual(len(combined.rows), 18)
        self.assertEqual({r["direction"] for r in combined.rows}, set(c.directions))
        self.assertFalse(combined.metadata()["training_authorized"])
        with self.assertRaises(ContractError):
            combine_directional(assets, contract=th_only)
        # Cross-role partition collision rejected; disjoint held-out accepted.
        dev_rows = [{"id": f"dev-{i}", "group": f"dev-g{i}", "role": "DEV_SELECTION",
                     "origin": "fixture", "direction": d, "source": f"DEV source {d} {i}",
                     "target": f"DEV target {d} {i}"}
                    for i, d in enumerate(c.directions)]
        dev_asset = import_directional_rows(PROJECT, NS, "translation", "DEV_SELECTION",
                                            "e" * 64, dev_rows, contract=c)
        self.assertTrue(check_directional_partitions([combined, dev_asset], contract=c))
        collision_rows = [dict(dev_rows[0], id="dev-collision", group=assets[0].rows[0]["group"],
                               source="unrelated dev source collision")]
        dev_collision = import_directional_rows(PROJECT, NS, "translation", "DEV_SELECTION",
                                                "f" * 64, collision_rows, contract=c)
        with self.assertRaisesRegex(ContractError, "cross-role|partition"):
            check_directional_partitions([combined, dev_collision], contract=c)


class DirectionalRoleBindingTests(unittest.TestCase):
    def test_role_binding_missing_per_role_and_cross_role_isolation(self):
        c = DirectionSetContract("vi")
        fit_bundle = project_direction_candidates(six_snapshot("vi", count=2), contract=c,
                                                  family_namespace=FAMILY_NS)
        fit_assets = fit_bundle.typed_candidates(project=PROJECT, namespace=NS)
        self.assertEqual(len(fit_assets), 6)

        def role_asset(role, dirs, tag, *, group_prefix=None):
            rows = [{"id": f"{tag}-{d}", "group": f"{group_prefix or tag}-{d}",
                     "role": role, "origin": f"{tag} fixture", "direction": d,
                     "source": f"{tag} source {d}", "target": f"{tag} target {d}"}
                    for d in dirs]
            return import_directional_rows(PROJECT, NS, "translation", role,
                                           digest({"tag": tag}), rows, contract=c)

        dev_dirs = [d for d in c.directions if d != "en-vi"]
        dev_asset = role_asset("DEV_SELECTION", dev_dirs, "dev")
        ret_asset = role_asset("RETENTION", c.directions, "ret")
        binding = bind_directional_roles(
            {"FIT": fit_assets, "DEV_SELECTION": dev_asset, "RETENTION": ret_asset}, contract=c)
        m = binding.manifest
        self.assertFalse(m["training_authorized"])
        self.assertEqual(m["data_admission"], "UNKNOWN")
        self.assertFalse(m["includes_reference_text"])
        self.assertEqual(binding.roles["FIT"]["missing_directions"], [])
        self.assertTrue(binding.roles["FIT"]["complete"])
        self.assertEqual(binding.roles["DEV_SELECTION"]["missing_directions"], ["en-vi"])
        self.assertFalse(binding.roles["DEV_SELECTION"]["complete"])
        self.assertEqual(binding.roles["DEV_SELECTION"]["by_direction"]["en-vi"]["rows"], 0)
        self.assertEqual(binding.roles["DEV_SELECTION"]["by_direction"]["en-vi"]["family_count"], 0)
        binding.require_role_complete("FIT")
        with self.assertRaisesRegex(ContractError, "en-vi"):
            binding.require_role_complete("DEV_SELECTION")
        # Manifest exposes no raw row/source/reference strings.
        raw_manifest = canonical(m).decode()
        self.assertNotIn("dev source", raw_manifest)
        self.assertNotIn("ret target", raw_manifest)

        # Cross-role family/group collision rejected precisely.
        clash = role_asset("RETENTION", ["zh-vi"], "clash")
        fit_group = list(fit_assets.values())[0].rows[0]["group"]
        clash2_rows = [{k: v for k, v in r.items() if k != "ancestor_families"} | {"group": fit_group}
                       for r in clash.rows]
        clash2 = import_directional_rows(PROJECT, NS, "translation", "RETENTION",
                                         "9" * 64, clash2_rows, contract=c)
        with self.assertRaisesRegex(ContractError, "cross-role|partition"):
            bind_directional_roles({"FIT": fit_assets, "RETENTION": clash2}, contract=c)

        # Role relabeling / wrong asset role rejected.
        with self.assertRaisesRegex(ContractError, "role"):
            bind_directional_roles({"DEV_SELECTION": fit_assets}, contract=c)
        # Direction outside explicit contract rejected in role binding.
        th_bundle = project_direction_candidates(six_snapshot("th", count=1),
                                                 contract=DirectionSetContract("th"),
                                                 family_namespace=FAMILY_NS)
        th_asset = th_bundle.typed_candidate("zh-th", project=PROJECT, namespace=NS)
        with self.assertRaises(ContractError):
            bind_directional_roles({"FIT": th_asset}, contract=c)

    def test_role_binding_family_count_semantics_explicit_and_backward_compatible(self):
        c = DirectionSetContract("vi")
        rows = [
            {"id": "r1", "group": "shared-group", "role": "FIT", "origin": "o",
             "direction": "zh-vi", "source": "s1", "target": "t1"},
            {"id": "r2", "group": "shared-group", "role": "FIT", "origin": "o",
             "direction": "zh-vi", "source": "s2", "target": "t2"},
        ]
        asset = import_directional_rows(PROJECT, NS, "translation", "FIT", "b" * 64, rows, contract=c)
        binding = bind_directional_roles({"FIT": asset}, contract=c)
        entry = binding.roles["FIT"]["by_direction"]["zh-vi"]
        # Backward-compatible family_count retains scenario-group count value...
        self.assertEqual(entry["family_count"], 1)
        # ...and is now explicitly disambiguated with its basis and scenario_group_count.
        self.assertEqual(entry["scenario_group_count"], 1)
        self.assertEqual(entry["family_count_basis"], "scenario_group")
        # Mapping family_id is not present on typed asset rows -> UNKNOWN (None), never conflated.
        self.assertIn("mapping_family_id_count", entry)
        self.assertIsNone(entry["mapping_family_id_count"])
        missing_entry = binding.roles["FIT"]["by_direction"]["zh-en"]
        self.assertEqual(missing_entry["family_count"], 0)
        self.assertEqual(missing_entry["scenario_group_count"], 0)
        self.assertIsNone(missing_entry["mapping_family_id_count"])
        self.assertEqual(missing_entry["family_count_basis"], "scenario_group")

        # Mapping-bound views/coverage explicitly tag mapping_family_id basis and expose both counts.
        bundle = project_direction_candidates(six_snapshot("vi", count=2),
                                              contract=c, family_namespace=FAMILY_NS)
        view = bundle.view("zh-vi")
        self.assertEqual(view["family_count_basis"], "mapping_family_id")
        self.assertEqual(view["mapping_family_id_count"], view["family_count"])
        self.assertEqual(view["scenario_group_count"], len({r["group"] for r in view["rows"]}))
        cov_d = bundle.coverage["by_direction"]["zh-vi"]
        self.assertEqual(cov_d["family_count_basis"], "mapping_family_id")
        self.assertIn("scenario_group_count", cov_d)
        self.assertIn("mapping_family_id_count", cov_d)


if __name__ == "__main__":
    unittest.main()
