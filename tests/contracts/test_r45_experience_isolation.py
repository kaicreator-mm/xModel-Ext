import hashlib
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from xmodel_ext.api import create_app
from xmodel_ext.contracts import AdapterSupport
from xmodel_ext.contracts.extension_sdk import (
    ExtensionDefinition,
    build_extensions,
    can_bind_evidence,
    check_evidence_support,
    evidence_methods_for_capability,
    evidence_methods_for_method,
    extension_catalog,
    recovery_extension,
)
from xmodel_ext.contracts.experience import (
    LEGACY_ID_MAP,
    LIBRARY,
    query_experiences,
    resolve_experience,
    resolve_experience_id,
    resolve_experiences,
    resolve_legacy_experience_id,
    resolve_witness,
)
from xmodel_ext.contracts.experience_seed import (
    HISTORICAL_EXPERIENCE_IDS,
    SEED_JSON,
    WITNESS_MAP_JSON,
)
from xmodel_ext.contracts.legacy import loads
from xmodel_ext.contracts.method_pool import MethodDefinition
from xmodel_ext.contracts.recipe import CAPABILITIES
from xmodel_ext.workflow.extension_sdk import bind_recovery_fixture
from xmodel_ext.workflow.service import ApplicationService

ROOT = Path(__file__).resolve().parents[2]
FULL_C = "c72a0f1cb111abcdfc05caa9619ba0b9784405d1"
PREFIX_39 = "c72a0f1cb111abcdfc05caa9619ba0b9784405d"
P02_OLD_WITNESS = f"mt-pruning@{PREFIX_39}:P02"
F02_OLD_WITNESS = f"mt-pruning@{PREFIX_39}:F02"
P02_CANONICAL_WITNESS = f"mt-pruning@{FULL_C}:P02"
F02_CANONICAL_WITNESS = f"mt-pruning@{FULL_C}:F02"
V100_DOC = "docs/evidence/v010/specialization/V100_PRACTICE_TRANSFER.md"
V100_SOURCE_COMMIT = "d447ca4dbe52f7e6749430ed04ea715d92a48f79"
RECOVERY_EXPERIENCE_ID = "dbe959a7044124856a995eb91ff76ac9e2451498610ee7c1888610de680b2707"

# Exact historical experience_id values from baseline #87 (independent cross-check).
EXPECTED_HISTORICAL_IDS = (
    "78a7818f3a3b0b0268737a5cee8608c4bea75b4d2838ee6bd987817d8805f758",
    "fbbbdc42cef1a1f9c591b60fc02cb6fbe4c489e1ea91e8f03530bfb1e19e1e14",
    "160e949355597fb5d75d66e574b675544b23267c032551ed2dff90c357c4bdc2",
    "1a936e0e0b214be1ded7b88f208280f99f12f716fed0ea258cd4e8245b4d46a4",
    "ca78b36f5e792fb482c36000658ecbb39f1e874efc9bd562387208773189f1ee",
    "ba3b47a100133971b7a9f73b6707968e6fdfb72b1ffccfbdf0067f7211f1cb43",
    "208678a435481f56d97b930913f38e2b3a30d27414f3eaddf3c8b78e6fe304af",
    "75d5dec1e2ecfebfde7f8b7e9be01d86b631551c32122ac56210fdb5eff42741",
    "dbe959a7044124856a995eb91ff76ac9e2451498610ee7c1888610de680b2707",
    "774c13285e4cbe01bdb1872f158c45555b1bc248061d4ebf6b3c6db6f76d0ae3",
    "5b9954b34fc3bb1847770bf80bba203dbcc6e4848705a636a1f8d76873bd34cf",
    "6fd255aadabe788d81fd4993852c772cd0482a81eebefa624aa682ad6de61914",
    "626222b4ad97004c3fda77dacbf54020c467c5c6468240c5b3ecebb3c54e3fcb",
    "ddd195f9a9fe776b00f6a40792fc81c2155565bee78becd34f74fda6e77ae183",
    "35d5665d9dadf59ae19c318184d241f8519a44bcd12df65c63d4e548ff7e0e3c",
    "581a152d67720af6b795ca3da75ea4fc6d8545f1ba8acd996875f75e9540117d",
)


def local_ext(method_id, record, capability_id="pruning.depth_recovery", **overrides):
    cap = CAPABILITIES[capability_id]
    method = MethodDefinition(
        method_id, cap.owner, "P0", "none", "supervision",
        "isolation fixture backend", (capability_id,),
    )
    kwargs = dict(
        experience_id=record.identity,
        support=AdapterSupport(capability_id, "isolation-fixture-v1", record.source_sha256, "VERIFIED"),
    )
    kwargs.update(overrides)
    return ExtensionDefinition(method, cap, kwargs["support"], kwargs["experience_id"])


class R45ExperienceIdentityTests(unittest.TestCase):
    def test_all_16_historical_experience_ids_preserved(self):
        self.assertEqual(len(LIBRARY), 16)
        self.assertEqual(tuple(LIBRARY.keys()), EXPECTED_HISTORICAL_IDS)
        self.assertEqual(HISTORICAL_EXPERIENCE_IDS, EXPECTED_HISTORICAL_IDS)
        self.assertEqual(tuple(r.identity for r in LIBRARY.values()), EXPECTED_HISTORICAL_IDS)
        self.assertEqual(tuple(r.public()["experience_id"] for r in LIBRARY.values()), EXPECTED_HISTORICAL_IDS)
        self.assertEqual(len(loads(SEED_JSON)), 16)
        self.assertEqual(len(loads(WITNESS_MAP_JSON)), 16)

    def test_p02_f02_39_char_refs_resolve_to_evidence_commit(self):
        self.assertEqual(len(PREFIX_39), 39)
        self.assertEqual(len(FULL_C), 40)
        self.assertTrue(FULL_C.startswith(PREFIX_39))
        page = (ROOT / V100_DOC).read_bytes().decode("utf-8")
        self.assertIn(FULL_C, page)
        self.assertNotIn(PREFIX_39, page.replace(FULL_C, ""))

        p02 = resolve_experience(P02_OLD_WITNESS)
        f02 = resolve_experience(F02_OLD_WITNESS)
        self.assertEqual(p02.identity, EXPECTED_HISTORICAL_IDS[10])
        self.assertEqual(f02.identity, EXPECTED_HISTORICAL_IDS[11])
        self.assertEqual(p02.outcome, "SCOPED_SUCCESS")
        self.assertEqual(f02.outcome, "NEGATIVE")
        for record, canonical in ((p02, P02_CANONICAL_WITNESS), (f02, F02_CANONICAL_WITNESS)):
            self.assertEqual(record.witness_id in (P02_OLD_WITNESS, F02_OLD_WITNESS), True)
            self.assertEqual(record.canonical_witness_id, canonical)
            self.assertEqual(record.witness_commit, FULL_C)
            self.assertEqual(record.source_commit, V100_SOURCE_COMMIT)
            self.assertEqual(record.source_path, V100_DOC)
            self.assertEqual(record.origin, "EXTERNAL")
            self.assertTrue(record.external)
            self.assertFalse(record.locally_bindable)
            self.assertIs(resolve_experience(canonical), record)
            self.assertEqual(resolve_experience_id(canonical), record.identity)
            self.assertIs(resolve_experience(record.identity), record)
            self.assertIn(record, resolve_witness(canonical))
            self.assertIn(record, resolve_witness(record.witness_id))
            self.assertEqual(record.public()["canonical_witness_id"], canonical)
            self.assertEqual(record.public()["witness_commit"], FULL_C)
            self.assertEqual(record.public()["source_commit"], V100_SOURCE_COMMIT)
            self.assertIn(record.witness_url, page)

        # Commit-level and 39-char-prefix refs are traceable to both runs, and
        # single-record resolution refuses ambiguity instead of guessing.
        self.assertEqual(set(resolve_experiences(FULL_C)), {p02, f02})
        self.assertEqual(set(resolve_witness(f"mt-pruning@{PREFIX_39}")), {p02, f02})
        self.assertEqual(set(resolve_experiences(f"mt-pruning@{FULL_C}")), {p02, f02})
        with self.assertRaises(ValueError):
            resolve_experience(FULL_C)
        with self.assertRaises(ValueError):
            resolve_experience_id(f"mt-pruning@{FULL_C}")

    def test_canonical_mapping_and_resolution_for_every_record(self):
        for record in LIBRARY.values():
            meta = record.meta
            self.assertEqual(meta["witness_id"], record.witness_id)
            self.assertIsInstance(meta["canonical_witness_id"], str)
            self.assertIn(record.origin, ("LOCAL", "EXTERNAL"))
            self.assertTrue(record.origin_repo)
            self.assertTrue(meta["witness_commit"] or meta["witness_url"] or record.origin == "LOCAL")
            self.assertIs(resolve_experience(record.identity), record)
            self.assertIs(resolve_experience(record.canonical_reference), record)
            self.assertEqual(resolve_experience_id(record.canonical_reference), record.identity)
            self.assertEqual(resolve_experience_id(record.identity), record.identity)
            self.assertEqual(LEGACY_ID_MAP[record.identity], record.identity)
            self.assertEqual(resolve_legacy_experience_id(record.identity), record.identity)
            self.assertIn(record, resolve_witness(record.canonical_witness_id))
            self.assertIn(record, resolve_witness(record.witness_id))
            self.assertIn(record, resolve_experiences(record.source_url))
            public = record.public()
            self.assertFalse(public["runnable"])
            self.assertFalse(public["training_authorized"])
            self.assertFalse(public["selected_model_qualified"])
            self.assertEqual(public["witness_id"], record.witness_id)

        # Shared native job witnesses resolve as a set; single lookup is fail-closed.
        shared_job = "job_01M9ZJKVY1004MKRJPEVMH06J6"
        shared = resolve_witness(shared_job)
        self.assertEqual(len(shared), 2)
        with self.assertRaises(ValueError):
            resolve_experience(shared_job)
        self.assertEqual(len({r.canonical_reference for r in LIBRARY.values()}), 16)
        for bad in ("", "0" * 64, "mt-pruning@0000000000000000000000000000000000000000:P02", None, 123):
            with self.assertRaises(ValueError):
                resolve_experience(bad)
            with self.assertRaises(ValueError):
                resolve_experience_id(bad)
            with self.assertRaises(ValueError):
                resolve_experiences(bad)
        with self.assertRaises(ValueError):
            resolve_legacy_experience_id("0" * 64)

    def test_source_identity_matches_bytes_blobs_and_gitattributes(self):
        lines = [
            line.strip() for line in (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        rules = [line.split() for line in lines if line.split()[0].startswith("docs/evidence/")]
        self.assertTrue(rules)
        self.assertTrue(
            any("-text" in rule[1:] or ("text" in rule[1:] and "eol=lf" in rule[1:]) for rule in rules)
        )
        use_git = shutil.which("git") is not None and (ROOT / ".git").exists()
        for record in LIBRARY.values():
            raw = (ROOT / record.source_path).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), record.source_sha256)
            self.assertEqual(hashlib.sha256(Path(record.source_path).read_bytes()).hexdigest(), record.source_sha256)
            if use_git:
                blob = subprocess.run(
                    ["git", "show", f"{record.source_commit}:{record.source_path}"],
                    cwd=ROOT, capture_output=True, check=True,
                ).stdout
                self.assertEqual(raw, blob)
                self.assertEqual(hashlib.sha256(blob).hexdigest(), record.source_sha256)


class R45ExperienceIsolationTests(unittest.TestCase):
    def test_origin_counts_and_local_external_query_filter(self):
        externals = [r for r in LIBRARY.values() if r.external]
        locals_ = [r for r in LIBRARY.values() if r.locally_bindable]
        self.assertEqual(len(externals), 5)
        self.assertEqual(len(locals_), 11)
        self.assertEqual(
            {r.witness_id.split(":")[-1] for r in externals},
            {"P02", "F02", "volume320", "7951501099", "7907022631"},
        )
        df13 = LIBRARY[EXPECTED_HISTORICAL_IDS[15]]
        self.assertTrue(df13.locally_bindable)
        self.assertFalse(df13.external)

        self.assertEqual(query_experiences(origin="EXTERNAL")["count"], 5)
        self.assertEqual(query_experiences(origin="LOCAL")["count"], 11)
        self.assertEqual(query_experiences(method="qlora", outcome="SCOPED_SUCCESS")["count"], 1)
        self.assertEqual(
            query_experiences(method="qlora", outcome="SCOPED_SUCCESS", origin="LOCAL")["count"], 0
        )
        external_qlora = query_experiences(method="qlora", outcome="SCOPED_SUCCESS", origin="EXTERNAL")
        self.assertEqual(external_qlora["count"], 1)
        self.assertEqual(external_qlora["records"][0]["origin"], "EXTERNAL")
        self.assertFalse(external_qlora["runnable"])
        self.assertFalse(external_qlora["training_authorized"])
        with self.assertRaises(ValueError):
            query_experiences(origin="BOGUS")

    def test_api_exposes_origin_and_preserves_existing_filters(self):
        with tempfile.TemporaryDirectory() as d:
            svc = ApplicationService(d)
            with TestClient(create_app(svc), base_url="http://localhost") as c:
                pid = c.post("/api/v1/projects", json={"name": "iso", "domain": "translation"}).json()["id"]
                uri = f"/api/v1/projects/{pid}/studio/experience"
                r = c.get(uri)
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertEqual(body["experience"]["count"], 16)
                self.assertFalse(body["experience"]["runnable"])
                self.assertFalse(body["experience"]["training_authorized"])
                rows = body["experience"]["records"]
                self.assertEqual(sum(x["origin"] == "EXTERNAL" for x in rows), 5)
                self.assertEqual(sum(x["origin"] == "LOCAL" for x in rows), 11)
                p02_rows = [x for x in rows if x["witness_id"] == P02_OLD_WITNESS]
                self.assertEqual(len(p02_rows), 1)
                self.assertEqual(p02_rows[0]["canonical_witness_id"], P02_CANONICAL_WITNESS)
                self.assertEqual(p02_rows[0]["witness_commit"], FULL_C)
                self.assertEqual(p02_rows[0]["source_commit"], V100_SOURCE_COMMIT)

                self.assertEqual(body["sdk"]["extensions"][0]["evidence_method"], "prune_recovery")
                self.assertEqual(body["sdk"]["extensions"][0]["evidence_use"], "PATH_VALIDATION")
                self.assertFalse(body["sdk"]["runnable"])

                neg = c.get(uri, params={"outcome": "NEGATIVE"}).json()["experience"]
                self.assertEqual(neg["count"], 8)
                mixed = c.get(uri, params={"method": "lora_sft", "outcome": "SCOPED_SUCCESS"})
                self.assertEqual(mixed.status_code, 200)
                self.assertEqual(mixed.json()["experience"]["count"], 2)
                self.assertEqual(
                    {x["origin"] for x in mixed.json()["experience"]["records"]}, {"LOCAL", "EXTERNAL"}
                )
                self.assertEqual(c.get(uri, params={"method": "unknown"}).status_code, 400)
                self.assertEqual(c.get("/api/v1/projects/not-real/studio/experience").status_code, 404)

    def test_external_success_cannot_prove_local_extension_support(self):
        p02 = resolve_experience(P02_OLD_WITNESS)
        self.assertEqual(p02.outcome, "SCOPED_SUCCESS")
        for ref in (p02.identity, p02.witness_id, p02.canonical_witness_id):
            for method_id in ("lora_sft", "qlora"):
                with self.assertRaises(ValueError):
                    local_ext(method_id, p02, experience_id=ref)
                self.assertFalse(can_bind_evidence(p02, method_id, "pruning.depth_recovery"))
                with self.assertRaises(ValueError):
                    check_evidence_support(p02, method_id, "pruning.depth_recovery")
        # External SCOPED_SUCCESS response_kd/sequence_kd? None external; external
        # method-consistent P02 on a non-recovery capability fails owner/capability too.
        with self.assertRaises(ValueError):
            local_ext("prune_recovery", p02)

    def test_negative_and_blocked_outcomes_cannot_prove_support(self):
        rejected = []
        for record in LIBRARY.values():
            if record.outcome not in ("NEGATIVE", "BLOCKED"):
                continue
            # Method correspondence satisfied on purpose so only outcome/origin blocks.
            for method_id in record.methods:
                cid = "pruning.depth_recovery"
                # Use a non-recovery method_id where possible; recovery-extension
                # path proof is tested separately with native_depth_recovery.
                test_method = method_id if method_id != "prune_recovery" else "prune_recovery"
                with self.assertRaises(ValueError):
                    local_ext(test_method, record, cid)
                rejected.append((test_method, record.identity))
        self.assertEqual(len(rejected), 12)

        # Explicit local negatives (GKD, mixed precision, DF13 lora_sft) and local BLOCKED.
        for method_id, index in (("gkd", 3), ("mixed_precision", 7), ("lora_sft", 15), ("qlora", 5), ("explanation_kd", 1)):
            rec = LIBRARY[EXPECTED_HISTORICAL_IDS[index]]
            self.assertEqual(rec.origin, "LOCAL")
            with self.assertRaises(ValueError):
                local_ext(method_id, rec)
            self.assertFalse(can_bind_evidence(rec, method_id, "pruning.depth_recovery"))

        # prune_recovery NEGATIVE is bound ONLY via the native_depth_recovery path proof.
        rec8 = LIBRARY[RECOVERY_EXPERIENCE_ID]
        self.assertEqual(rec8.outcome, "NEGATIVE")
        with self.assertRaises(ValueError):
            local_ext("prune_recovery", rec8)
        # Plain method_id="prune_recovery" must not reuse the path-proof exception:
        cap = CAPABILITIES["pruning.depth_recovery"]
        m_plain = MethodDefinition("prune_recovery", "ST03.4", "P0", "none", "supervision", "x", (cap.capability_id,))
        with self.assertRaises(ValueError):
            ExtensionDefinition(m_plain, cap, AdapterSupport(cap.capability_id, "v1", rec8.source_sha256, "VERIFIED"), rec8.identity)

    def test_wrong_method_and_capability_correspondence_enforced(self):
        lora_local_success = LIBRARY[EXPECTED_HISTORICAL_IDS[4]]
        qat_local_success = LIBRARY[EXPECTED_HISTORICAL_IDS[9]]
        self.assertEqual(lora_local_success.outcome, "SCOPED_SUCCESS")
        self.assertEqual(qat_local_success.outcome, "SCOPED_SUCCESS")

        # Local SCOPED_SUCCESS and matching source_sha256 still fail when the
        # extension method or capability does not correspond to evidence methods.
        for wrong_method in ("native_depth_recovery", "prune_recovery", "qat", "int8_ptq"):
            with self.assertRaises(ValueError):
                local_ext(wrong_method, lora_local_success)
            self.assertFalse(can_bind_evidence(lora_local_success, wrong_method, "pruning.depth_recovery"))
        with self.assertRaises(ValueError):
            local_ext("native_depth_recovery", qat_local_success)
        with self.assertRaises(ValueError):
            local_ext("qat", qat_local_success)  # method matches, capability pruning.depth_recovery does not
        with self.assertRaises(ValueError):
            local_ext("lora_sft", qat_local_success)  # wrong method
        with self.assertRaises(ValueError):
            local_ext("unmapped_custom_method", lora_local_success)  # fail-closed on unmapped method

        # Unverified support cannot bind experience_id, unknown IDs rejected,
        # evidence_digest must match the bound record's source_sha256.
        e = recovery_extension()
        cap = CAPABILITIES["pruning.depth_recovery"]
        with self.assertRaises(ValueError):
            ExtensionDefinition(e.method, cap, AdapterSupport(cap.capability_id), e.experience_id)
        with self.assertRaises(ValueError):
            replace(e, experience_id="0" * 64)
        with self.assertRaises(ValueError):
            replace(e, support=replace(e.support, evidence_digest=lora_local_success.source_sha256))
        # Same evidence document (same source_sha256) and SCOPED_SUCCESS, but wrong
        # method (qat record 9 vs prune_recovery record 8): still rejected.
        self.assertEqual(qat_local_success.source_sha256, e.support.evidence_digest)
        with self.assertRaises(ValueError):
            replace(e, experience_id=qat_local_success.identity)
        with self.assertRaises(ValueError):
            replace(e, experience_id=lora_local_success.identity,
                    support=replace(e.support, evidence_digest=lora_local_success.source_sha256))
        with self.assertRaises(ValueError):
            replace(e, experience_id=resolve_experience(P02_OLD_WITNESS).identity,
                    support=replace(e.support, evidence_digest=resolve_experience(P02_OLD_WITNESS).source_sha256))

    def test_recovery_extension_native_depth_prune_recovery_regression(self):
        e = recovery_extension()
        self.assertEqual(e.method.method_id, "native_depth_recovery")
        self.assertEqual(e.capability.capability_id, "pruning.depth_recovery")
        self.assertIn("pruning.depth_recovery", e.method.existing_capabilities)
        self.assertEqual(e.experience_id, RECOVERY_EXPERIENCE_ID)
        self.assertEqual(evidence_methods_for_method("native_depth_recovery"), ("prune_recovery",))
        self.assertEqual(evidence_methods_for_capability("pruning.depth_recovery"), ("prune_recovery",))
        exp = LIBRARY[e.experience_id]
        self.assertEqual(exp.methods, ("prune_recovery",))
        self.assertEqual(exp.outcome, "NEGATIVE")
        self.assertEqual(exp.origin, "LOCAL")
        self.assertTrue(e.support.has_evidence)
        self.assertEqual(e.support.evidence_digest, exp.source_sha256)

        pub = e.public()
        self.assertEqual(pub["evidence_method"], "prune_recovery")
        self.assertEqual(pub["evidence_use"], "PATH_VALIDATION")
        self.assertEqual(pub["evidence_origin"], "LOCAL")
        self.assertTrue(pub["path_verified"])
        self.assertFalse(pub["quality_proven"])
        self.assertFalse(pub["selected_model_qualified"])
        self.assertFalse(pub["runnable"])
        self.assertFalse(pub["training_authorized"])
        self.assertEqual(e, recovery_extension())
        self.assertEqual(build_extensions([e])[e.method.method_id], e)
        with self.assertRaises(ValueError):
            build_extensions([e, e])

        catalog = extension_catalog()
        self.assertEqual(len(catalog["extensions"]), 1)
        self.assertFalse(catalog["runnable"])
        self.assertFalse(catalog["training_authorized"])
        with self.assertRaises(ValueError):
            bind_recovery_fixture(e, "application")


if __name__ == "__main__":
    unittest.main()
