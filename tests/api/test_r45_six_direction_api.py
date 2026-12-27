"""T07B six-direction controlled validation API tests (FastAPI TestClient, CPU only).

Covers real service endpoints (/six-direction/* and parameterized T05B
/runs/{id}/comparison direction-set selection), real sacrebleu scoring, startup
HMAC admission + durable role-partition ledger, fail-closed execution BLOCKED
gates, sealed INDEPENDENT_EVAL isolation and legacy regressions. Synthetic
fixtures are contract-only evidence, never real six-direction training quality.
"""
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from xmodel_ext.api import create_app
from xmodel_ext.contracts import DatasetManifest, canonical, digest
from xmodel_ext.contracts.directional import DirectionSetContract
from xmodel_ext.data.processing import EVAL_VIEWS
from xmodel_ext.data.processing.directional import write_directional_parquet
from xmodel_ext.data.translation_corpus import (
    mapping_digest, project_direction_candidates, read_snapshot,
)
from xmodel_ext.evaluation.directional import score_directional, protocol_for
from xmodel_ext.workflow import ApplicationService
from xmodel_ext.workflow.six_direction import (
    DirectionalAdmissionVerifier, configure_directional_admission,
)

NS = "engineering_fixture"
FAMILY_NS = "mt-t07b-api"


def expr(eid, text):
    return {"id": eid, "text": text, "sha256": hash_bytes(text.encode("utf-8")).hexdigest(),
            "origin": "imported", "producer": "t07b api synthetic fixture", "parents": [], "speakers": []}


def unit_row(sid, fam, x="my", *, omit_edges=()):
    eids = {"zh": "z", "en": "e", x: "x"}
    omit = set(omit_edges)
    aligns = [{"src": eids[a], "tgt": eids[b], "status": "checked",
               "evidence": f"alignment review {a}->{b} {sid}"}
              for a in ("zh", "en", x) for b in ("zh", "en", x) if a != b and (a, b) not in omit]
    return {
        "schema_version": "1.0.0", "semantic_id": sid, "family_id": fam,
        "domain": "business", "kind": "text", "split": "train", "state": "candidate",
        "synthetic": True, "training_admitted": False, "external_accepted": False,
        "admission_status": "PENDING_VERIFICATION",
        "sources": [{"dataset": "fixture_mt", "version": "1", "record_id": sid, "path": "f.jsonl",
                     "file_sha256": "a" * 64, "row": 1, "direction": "parallel", "original_split": "train",
                     "original_family": fam, "original_status": "candidate"}],
        "expressions": {"zh": [expr("z", f"中文例句{sid} 付款")],
                        "en": [expr("e", f"English example {sid} payment")],
                        x: [expr("x", f"X{x} sentence {sid} pay") ]},
        "alignments": aligns, "constraints": {}, "flags": [],
    }


def make_tok():
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2}
    for i in range(80):
        vocab[f"w{i}"] = len(vocab)
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")


def eval_rows(directions, role="DEV_SELECTION", per_dir=2):
    rows = []
    i = 0
    for d in directions:
        for k in range(per_dir):
            rows.append({
                "id": f"{role[:3]}-{d}-{k}-{i}", "group": f"{d}-fam-{k}", "role": role,
                "direction": d,
                "source": f"w{d.count(chr(45))+i} source {i} sentence",
                "target": f"w{k+3} target payment {d.replace('-', '')} item{i}",
            })
            i += 1
    return rows


def make_outputs(rows, mode):
    outs = []
    for i, r in enumerate(rows):
        if mode == "wrong":
            text = f"completely unrelated wrong words {i} zebra"
        elif mode == "exact":
            text = r["target"]
        elif mode == "mixed_reg_en_my":
            # Exact reference target everywhere except en-my which is wrong (en-my regresses vs specialist).
            text = r["target"] if r["direction"] != "en-my" else f"garbage output {i} nonsense"
        else:
            text = r["target"]
        outs.append({"id": r["id"], "text": text, "status": "COMPLETE"})
    return outs


def build_full_bundle(root_dir, project_id, *, omit_corpus_dirs=(), omit_manifest_dirs=()):
    root_dir = Path(root_dir)
    root_dir.mkdir(parents=True, exist_ok=True)
    c = DirectionSetContract("my")
    omit = set()
    for d in omit_corpus_dirs:
        src, tgt = d.split("-")
        omit.add((src, tgt))
    raw_units = [unit_row(f"s{i}", f"fam{i}", "my", omit_edges=omit) for i in range(1, 6)]
    raw_snap = "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in raw_units).encode("utf-8")
    (root_dir / "snapshot.jsonl").write_bytes(raw_snap)
    snap = read_snapshot(raw_snap)
    bset = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)

    pq = root_dir / "parquet"
    pq.mkdir(exist_ok=True)
    fit_man = {}
    for d in bset.present_directions:
        if d in omit_manifest_dirs:
            continue
        a = bset.typed_candidate(d, project=project_id, namespace=NS, snapshot=snap)
        rec = write_directional_parquet(a, pq / f"{d}.parquet", contract=c)
        v = bset.view(d)
        fit_man[d] = {"parquet": f"parquet/{d}.parquet", "receipt": rec, "mapping": v["mapping"]}

    tok = make_tok()
    tok_dir = root_dir / "tok"
    tok_dir.mkdir(exist_ok=True)
    tok.save_pretrained(str(tok_dir))

    evals = {}
    for role, role_key in (("DEV_SELECTION", "dev"), ("RETENTION", "ret")):
        # Corpus-missing direction is NOT fabricated into evaluation reference rows.
        ref_dirs = [d for d in c.directions if d not in omit_corpus_dirs]
        rows = eval_rows(ref_dirs, role=role, per_dir=2)
        (root_dir / f"{role_key}_rows.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        models = {}
        arm_modes = {"base": "wrong", "zh_my_specialist": "wrong", "trilingual_candidate": "exact"}
        for arm, mode in arm_modes.items():
            mdig = digest({"arm": arm, "role": role, "fixture": "t07b"})
            outs = make_outputs(rows, mode)
            oname = f"{role_key}_{arm}_outputs.json"
            (root_dir / oname).write_text(json.dumps(outs), encoding="utf-8")
            models[arm] = {"model_digest": mdig, "outputs_file": oname,
                           "severe_labels": {r["id"]: "CLEAR" for r in rows}}
        evals[role] = {
            "rows_file": f"{role_key}_rows.jsonl", "models": models,
            "protocol": {"metric": "chrfpp", "decoding": "greedy", "fixture": "t07b-api"},
            "controls": {"max_new_tokens": 32, "do_sample": False},
            "family_resamples": 10, "family_seed": 0,
        }

    manifest = {
        "schema": "xmodel-ext-six-direction-bundle-v1", "namespace": NS,
        "asset_project": project_id, "family_namespace": FAMILY_NS,
        "snapshot_file": "snapshot.jsonl", "tokenizer_dir": "tok",
        "fit": fit_man, "evaluations": evals,
    }
    (root_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return c, snap, bset, manifest


def add_credentials(service, verifier, bundle_dir, manifest, contract):
    from xmodel_ext.data.processing.directional import reopen_directional_parquet
    bundle_dir = Path(bundle_dir)
    for d, entry in manifest["fit"].items():
        a = reopen_directional_parquet(bundle_dir / entry["parquet"], entry["receipt"], contract=contract)
        entry["credential"] = verifier.issue(
            project=project_id_of(a), namespace=NS, direction=d,
            contract_digest=contract.contract_digest, asset_id=a.identity,
            logical_digest=a.logical_digest, file_sha256=entry["receipt"]["file_sha256"],
            mapping_digest=mapping_digest(entry["mapping"]), snapshot_sha256=a.source_digest,
            authority="external-t07b-authority", credential_id=f"api-cred-{d}")
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def project_id_of(asset):
    return asset.project


class SixDirectionApiTests(unittest.TestCase):
    def setUp(self):
        self._td = TemporaryDirectory()
        self.td = Path(self._td.name)
        self.assets = self.td / "approved"
        self.assets.mkdir()
        self.svc = ApplicationService(self.td / "state", approved_roots=[self.assets])
        r = self.svc.create_project("t07b-api-project", "translation")
        self.pid = r["id"]
        self.client = TestClient(create_app(self.svc), base_url="http://127.0.0.1")
        self.verifier = DirectionalAdmissionVerifier(
            b"api-test-external-hmac-key-32bytes!!", authorities=["external-t07b-authority"])

    def tearDown(self):
        self.client.close()
        # Stop the shared run supervisor before deleting the temp dir: it touches the state
        # store while idle, and on Windows an open handle makes cleanup fail (WinError 32).
        self.svc.close()
        self._td.cleanup()

    def base(self, pid=None):
        return f"/api/v1/projects/{pid or self.pid}/six-direction"

    def contract_body(self, x="my"):
        r = self.client.post(self.base() + "/contract", json={"x_language": x})
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        c = DirectionSetContract.from_manifest(j["contract"])
        self.assertEqual(c.contract_digest, j["direction_contract_digest"])
        return j["contract"]

    def test_complete_synthetic_contract_only_flow_end_to_end_and_never_real_training(self):
        bdir = self.assets / "full-bundle"
        c, snap, bset, manifest = build_full_bundle(bdir, self.pid)
        configure_directional_admission(self.svc, self.verifier)
        add_credentials(self.svc, self.verifier, bdir, manifest, c)
        cm = self.contract_body("my")
        self.assertEqual(cm["contract_digest"], c.contract_digest)

        # 1. Plan (dry-run admission) has verified tokenizer supervised tokens & admission dry-run True,
        #    but execution stays BLOCKED and ledger untouched.
        rp = self.client.post(self.base() + "/plan", json={"direction_contract": cm, "data_ref": str(bdir)})
        self.assertEqual(rp.status_code, 200, rp.text)
        plan = rp.json()
        self.assertEqual(plan["coverage"]["missing_fit_directions"], [])
        self.assertTrue(plan["token_accounting"]["tokens_verified"])
        self.assertEqual(plan["admission"]["admitted"], True)
        self.assertEqual(plan["execution"]["state"], "BLOCKED")
        self.assertTrue(plan["execution"]["execution_blocked"])
        self.assertFalse(plan["training_authorized"])
        self.assertFalse(plan["runnable"])
        self.assertEqual(plan["admission"]["data_admission"], "UNKNOWN")  # dry-run never admits
        self.assertEqual(self.client.get(self.base() + "/admission/receipts").json()["count"], 0)
        self.assertTrue(all(d in plan["coverage"]["by_direction"] for d in c.directions))

        # 2. Explicit admission -> data admitted True, execution still BLOCKED, persisted receipts reload.
        ra1 = self.client.post(self.base() + "/admission/verify",
                               json={"direction_contract": cm, "data_ref": str(bdir)})
        self.assertEqual(ra1.status_code, 200, ra1.text)
        a1 = ra1.json()
        self.assertTrue(a1["admitted"])
        self.assertEqual(a1["data_admission"], "ADMITTED")
        self.assertEqual(a1["admitted_directions"], list(c.directions))
        self.assertFalse(a1["training_authorized"])
        self.assertFalse(a1["runnable"])
        self.assertEqual(a1["execution_state"], "BLOCKED")
        ra2 = self.client.post(self.base() + "/admission/verify",
                               json={"direction_contract": cm, "data_ref": str(bdir)})
        self.assertEqual(ra2.json()["receipt_digest"], a1["receipt_digest"])
        self.assertTrue(ra2.json()["replayed"])
        rl = self.client.get(self.base() + "/admission/receipts")
        self.assertEqual(rl.status_code, 200)
        rlist = rl.json()
        self.assertEqual(rlist["count"], 1)
        rec = rlist["records"][0]
        self.assertEqual(digest({k: v for k, v in rec.items() if k != "receipt_digest"}), rec["receipt_digest"])

        # 3. Real server-side three-arm comparison across all 6 directions + separate RETENTION.
        rc = self.client.post(self.base() + "/compare",
                              json={"direction_contract": cm, "data_ref": str(bdir)})
        self.assertEqual(rc.status_code, 200, rc.text)
        comp = rc.json()
        self.assertEqual(comp["scope"], "SIX_DIRECTION_COMPARISON")
        self.assertEqual(comp["expected_directions"], list(c.directions))
        self.assertEqual(set(comp["directions"]), set(c.directions))
        self.assertTrue(comp["coverage_complete"])
        self.assertEqual(comp["quality_status"], "POSITIVE")  # measured metric comparison vs specialist
        # F1: never-trained comparison actual training_balance must be NOT_ASSESSED; planned balance separately labeled.
        self.assertEqual(comp["training_balance_status"], "NOT_ASSESSED")
        self.assertEqual(comp["training_balance"]["state"], "NOT_ASSESSED")
        self.assertIn("ACTUAL_TRAINING_BALANCE_NOT_ASSESSED", comp["status_flags"])
        self.assertIn("planned_schedule_balance_status", comp)
        self.assertIn(comp["planned_schedule_balance_status"],
                      ("BALANCED", "UNBALANCED", "MISSING_DIRECTION", "UNKNOWN_TOKENS"))
        self.assertEqual(comp["planned_schedule_balance"]["state"], comp["planned_schedule_balance_status"])
        self.assertEqual(comp["authenticity_basis"], "DECLARED_RECEIPT_VERIFICATION_NOT_AUTHENTICATED")
        self.assertFalse(comp["budget_matched"])
        self.assertFalse(comp["pairs"]["candidate_vs_specialist"]["development_gate"]["passed"])
        self.assertTrue(comp["synthetic_contract_only"])
        self.assertEqual(comp["evidence_class"], "SYNTHETIC_CONTRACT_ONLY")
        self.assertFalse(comp["real_training_evidence"])
        self.assertFalse(comp["training_authorized"])
        self.assertFalse(comp["runnable"])
        self.assertEqual(comp["execution"]["state"], "BLOCKED")
        self.assertEqual(comp["adoption"], "NOT_DETERMINED")
        self.assertEqual(comp["scientific_adoption"], "NOT_DETERMINED")
        self.assertEqual(comp["retention"]["state"], "REPORTED_SEPARATELY")
        self.assertFalse(comp["retention"]["merged_into_dev_quality"])
        self.assertEqual(comp["second_x"]["status"], "NOT_TESTED")
        self.assertIn("SECOND_X_QUALITY_TRANSFER", comp["unmeasured"])
        self.assertIn("SYNTHETIC_CONTRACT_ONLY_NOT_REAL_TRAINING", comp["status_flags"])
        for d in c.directions:
            row = comp["directions"][d]
            self.assertEqual(row["state"], "EVALUATED")
            self.assertEqual(row["denominators"], {"base": 2, "zh_my_specialist": 2, "trilingual_candidate": 2})
            self.assertEqual(row["candidate_semantic_status"], "REVIEWED")
            self.assertGreater(row["delta_corpus_chrfpp_vs_specialist"], 0)
            self.assertIn("peak_vram_bytes", row["resources"]["trilingual_candidate"])
            self.assertIsNone(row["resources"]["trilingual_candidate"]["peak_vram_bytes"])  # unmeasured -> null

        # Independent recomputation check on one direction's strict corpus chrF++.
        eval_spec = manifest["evaluations"]["DEV_SELECTION"]
        ref_rows = [json.loads(x) for x in (bdir / "dev_rows.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        src_dig = hash_bytes((bdir / "dev_rows.jsonl").read_bytes()).hexdigest()
        m = DatasetManifest(digest({"namespace": NS, "role": "DEV_SELECTION", "view": "DEV_SELECTION_EVAL_ONLY",
                                    "source": src_dig, "rows": ref_rows}),
                            "DEV_SELECTION", "DEV_SELECTION_EVAL_ONLY", NS)
        outs = json.loads((bdir / "dev_trilingual_candidate_outputs.json").read_text(encoding="utf-8"))
        labels = {r["id"]: "CLEAR" for r in ref_rows}
        sc = score_directional(m, ref_rows, src_dig, protocol_for("DEV_SELECTION", eval_spec["protocol"]),
                               comp["arms"]["trilingual_candidate"]["model_digest"], outs,
                               contract=c, route_digest=digest({"scoped_route": "six-direction-contract-only",
                                                               "arm": "trilingual_candidate", "namespace": NS}),
                               controls=eval_spec["controls"], severe_labels=labels, family_resamples=10)
        self.assertAlmostEqual(comp["directions"]["zh-en"]["chrfpp_strict_corpus"]["trilingual_candidate"],
                               sc.report["directions"]["zh-en"]["strict_chrfpp"], places=9)
        self.assertEqual(sc.report["directions"]["zh-en"]["semantic_status"], "REVIEWED")

    def test_one_direction_regression_and_semantic_honesty_via_api(self):
        bdir = self.assets / "reg-bundle"
        c, snap, bset, manifest = build_full_bundle(bdir, self.pid)
        # Specialist exact on en-my and wrong elsewhere; candidate exact on 5 and wrong on en-my.
        ev = manifest["evaluations"]["DEV_SELECTION"]
        rows = [json.loads(x) for x in (bdir / ev["rows_file"]).read_text(encoding="utf-8").splitlines() if x.strip()]
        spec_out = [{"id": r["id"], "text": (r["target"] if r["direction"] == "en-my" else "wrong words unrelated"),
                     "status": "COMPLETE"} for r in rows]
        (bdir / "spec_reg.json").write_text(json.dumps(spec_out), encoding="utf-8")
        ev["models"]["zh_my_specialist"]["outputs_file"] = "spec_reg.json"
        # Omit adjudication labels on candidate -> semantic_status must honestly be PENDING_REVIEW.
        ev["models"]["trilingual_candidate"].pop("severe_labels", None)
        cand_out = [{"id": r["id"], "text": (r["target"] if r["direction"] != "en-my" else f"garbage candidate {i} wrong nonsense"),
                     "status": "COMPLETE"} for i, r in enumerate(rows)]
        (bdir / "cand_reg.json").write_text(json.dumps(cand_out), encoding="utf-8")
        ev["models"]["trilingual_candidate"]["outputs_file"] = "cand_reg.json"
        (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        cm = self.contract_body("my")
        r = self.client.post(self.base() + "/compare", json={"direction_contract": cm, "data_ref": str(bdir)})
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertEqual(j["regressed_directions"], ["en-my"])
        self.assertTrue(j["pairs"]["candidate_vs_specialist"]["one_direction_regression"])
        self.assertEqual(j["quality_status"], "MIXED")
        self.assertTrue(j["coverage_complete"])
        self.assertEqual(j["training_balance_status"], "NOT_ASSESSED")
        self.assertTrue(j["directions"]["en-my"]["regressed"])
        self.assertFalse(j["directions"]["zh-my"]["regressed"])
        # server used severe_labels=None -> PENDING_REVIEW never fabricated REVIEWED.
        self.assertEqual(j["directions"]["zh-my"]["candidate_semantic_status"], "PENDING_REVIEW")
        self.assertIn("SEMANTIC_PENDING_REVIEW", j["status_flags"])

    def test_missing_direction_via_api_plan_admission_and_compare(self):
        bdir = self.assets / "miss-bundle"
        c, snap, bset, manifest = build_full_bundle(bdir, self.pid, omit_corpus_dirs=("en-my",))
        configure_directional_admission(self.svc, self.verifier)
        add_credentials(self.svc, self.verifier, bdir, manifest, c)
        cm = self.contract_body("my")

        rp = self.client.post(self.base() + "/plan", json={"direction_contract": cm, "data_ref": str(bdir)})
        self.assertEqual(rp.status_code, 200, rp.text)
        plan = rp.json()
        self.assertEqual(plan["coverage"]["missing_fit_directions"], ["en-my"])
        row = plan["coverage"]["by_direction"]["en-my"]
        self.assertEqual(row["rows"], 0)
        self.assertEqual(row["family_count"], 0)
        self.assertEqual(row["gap"]["reason"], "MISSING_ALIGNMENT")
        self.assertEqual(plan["training_balance_status"], "MISSING_DIRECTION")
        self.assertEqual(plan["state"], "HOLD")
        self.assertEqual(plan["execution"]["state"], "BLOCKED")
        self.assertIn("en-my", plan["recovery_entrypoint"]["missing_fit_directions_to_resolve"])
        self.assertFalse(plan["training_authorized"])

        # Admission: only en-my fails (and corpus gap reason present), other 5 individually admitted=True, overall False.
        ra = self.client.post(self.base() + "/admission/verify",
                              json={"direction_contract": cm, "data_ref": str(bdir)})
        self.assertEqual(ra.status_code, 200, ra.text)
        ad = ra.json()
        self.assertFalse(ad["admitted"])
        self.assertFalse(ad["by_direction"]["en-my"]["admitted"])
        self.assertIn("MISSING_ALIGNMENT", ad["by_direction"]["en-my"]["reasons"])
        self.assertTrue(all(ad["by_direction"][d]["admitted"] for d in c.directions if d != "en-my"))
        self.assertEqual(ad["data_admission"], "UNKNOWN")

        # Compare: evaluation rows omitted en-my -> MISSING state, null regressed/deltas, never EVALUATED overall.
        rc = self.client.post(self.base() + "/compare", json={"direction_contract": cm, "data_ref": str(bdir)})
        self.assertEqual(rc.status_code, 200, rc.text)
        comp = rc.json()
        self.assertEqual(comp["directions"]["en-my"]["state"], "MISSING")
        self.assertIsNone(comp["directions"]["en-my"]["regressed"])
        self.assertIsNone(comp["directions"]["en-my"]["delta_corpus_chrfpp_vs_specialist"])
        self.assertIn("en-my", comp["missing_directions"])
        self.assertFalse(comp["coverage_complete"])
        self.assertEqual(comp["evaluation_status"], "PARTIAL")
        self.assertNotEqual(comp["quality_status"], "POSITIVE")
        self.assertIn("MISSING_DIRECTION", comp["status_flags"])
        self.assertEqual(comp["feedback"]["state"], "HOLD")
        # Planned missing direction is separately labeled; actual comparison training balance stays NOT_ASSESSED.
        self.assertEqual(comp["training_balance_status"], "NOT_ASSESSED")
        self.assertEqual(comp["planned_schedule_balance_status"], "MISSING_DIRECTION")

    def test_unbalanced_weights_and_strict_validation_and_sealed_and_cross_project(self):
        bdir = self.assets / "u-bundle"
        c, snap, bset, manifest = build_full_bundle(bdir, self.pid)
        cm = self.contract_body("my")

        w = {d: 1.0 for d in c.directions}
        w["en-my"] = 0.0
        r = self.client.post(self.base() + "/plan", json={"direction_contract": cm, "weights": w, "data_ref": str(bdir)})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["training_balance_status"], "UNBALANCED")
        self.assertEqual(r.json()["execution"]["state"], "BLOCKED")

        # Missing weight key -> HTTP 400.
        r_badw = self.client.post(self.base() + "/plan",
                                  json={"direction_contract": cm, "weights": {"zh-my": 1}})
        self.assertEqual(r_badw.status_code, 400, r_badw.text)

        # Forged flags / extra fields (extra='forbid') -> HTTP 422.
        for extra in ({"runnable": True}, {"training_authorized": True}, {"admission_key_hex": "ab"},
                      {"verifier": {}}, {"command": "python train.py"}, {"execution_authorized": True}):
            self.assertIn(self.client.post(self.base() + "/plan",
                                           json={"direction_contract": cm, **extra}).status_code, (400, 422))
            self.assertIn(self.client.post(self.base() + "/admission/verify",
                                           json={"direction_contract": cm, "data_ref": str(bdir), **extra}).status_code, (400, 422))
            self.assertIn(self.client.post(self.base() + "/compare",
                                           json={"direction_contract": cm, "data_ref": str(bdir), **extra}).status_code, (400, 422))

        # Tampered contract manifest digest -> 400; raw partial contract -> 400.
        tam = json.loads(json.dumps(cm))
        tam["directions"] = ["zh-my"]
        self.assertEqual(self.client.post(self.base() + "/plan",
                                          json={"direction_contract": tam}).status_code, 400)
        self.assertEqual(self.client.post(self.base() + "/plan",
                                          json={"direction_contract": {"x_language": "my"}}).status_code, 400)

        # Unknown project -> 404.
        self.assertEqual(self.client.post(self.base("no-such-proj") + "/plan",
                                          json={"direction_contract": cm}).status_code, 404)

        # Cross-project / outside-approved-root data_ref -> 400.
        outside = self.td / "outside-bundle"
        outside.mkdir()
        (outside / "manifest.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.client.post(self.base() + "/plan",
                                          json={"direction_contract": cm, "data_ref": str(outside)}).status_code, 400)
        # Cross-project bundle (asset_project belongs to another project) -> 400.
        other_proj = self.client.post("/api/v1/projects", json={"name": "other-p", "domain": "translation"}).json()["id"]
        b_other = self.assets / "other-proj-bundle"
        build_full_bundle(b_other, other_proj)
        self.assertEqual(self.client.post(self.base() + "/plan",
                                          json={"direction_contract": cm, "data_ref": str(b_other)}).status_code, 400)

        # Sealed INDEPENDENT_EVAL never opened: evaluations with INDEPENDENT_EVAL rejected 400,
        # and path pointing to independent_eval file rejected 400.
        import copy
        m_seal = copy.deepcopy(manifest)
        m_seal["evaluations"]["INDEPENDENT_EVAL"] = dict(m_seal["evaluations"]["DEV_SELECTION"])
        (bdir / "manifest.json").write_text(json.dumps(m_seal), encoding="utf-8")
        self.assertEqual(self.client.post(self.base() + "/compare",
                                          json={"direction_contract": cm, "data_ref": str(bdir)}).status_code, 400)

        m_seal2 = copy.deepcopy(manifest)
        m_seal2["evaluations"]["DEV_SELECTION"]["rows_file"] = "independent_eval.candidate.jsonl"
        (bdir / "manifest.json").write_text(json.dumps(m_seal2), encoding="utf-8")
        self.assertEqual(self.client.post(self.base() + "/compare",
                                          json={"direction_contract": cm, "data_ref": str(bdir)}).status_code, 400)

    def test_t05b_run_comparison_parameterized_and_legacy_unchanged(self):
        # Real CPU fixture run through T05B /runs/plan-preflight + /runs with confirmed selection.
        proj = self.client.post("/api/v1/projects", json={"name": "t05b-compat", "domain": "translation"}).json()
        pid = proj["id"]
        a = self.client.post(f"/api/v1/projects/{pid}/selection/evaluate", json={"max_new_tokens": 4}).json()
        cand = next(p for p in a["pairs"] if p["state"] == "CANDIDATE")
        sel = self.client.post(f"/api/v1/projects/{pid}/selection/confirm", json={
            "assessment_digest": a["assessment_digest"], "teacher_id": cand["teacher"],
            "student_id": cand["student"], "approved": True}).json()["selection_id"]
        pf_r = self.client.post(f"/api/v1/projects/{pid}/runs/plan-preflight", json={
            "kind": "fixture", "template_id": "teacher-assisted-lora",
            "overrides": {"rank": 4, "max_steps": 2, "learning_rate": 0.0001}, "selection_id": sel})
        self.assertEqual(pf_r.status_code, 200, pf_r.text)
        pf = pf_r.json()
        sub = self.client.post(f"/api/v1/projects/{pid}/runs", json={
            "request_key": "t07b-legacy-compat-run-1", "expected_plan_digest": pf["plan_digest"],
            "expected_preflight_digest": pf["preflight_digest"], "confirmed": True, "background": True})
        self.assertEqual(sub.status_code, 200, sub.text)
        rid = sub.json()["run_id"]
        deadline = time.monotonic() + 150.0
        while time.monotonic() < deadline:
            st = self.client.get(f"/api/v1/projects/{pid}/runs/{rid}").json()
            if st["terminal"]:
                break
            time.sleep(0.25)
        self.assertEqual(st["state"], "COMPLETE", st.get("detail"))

        # Legacy comparison view unchanged.
        lc = self.client.get(f"/api/v1/projects/{pid}/runs/{rid}/comparison")
        self.assertEqual(lc.status_code, 200, lc.text)
        lj = lc.json()
        self.assertIsNone(lj["direction_contract_digest"])
        self.assertEqual(lj["expected_directions"], ["zh-my", "my-zh"])
        self.assertEqual(set(lj["directions"]), {"zh-my", "my-zh"})
        self.assertEqual(lj["evaluation_status"], "EVALUATED")
        self.assertTrue(lj["two_direction_complete"])
        self.assertTrue(lj["direction_coverage_complete"])
        # Status polling /runs/{id} comparison still legacy two-direction.
        self.assertIsNone(st["comparison"]["direction_contract_digest"])
        self.assertEqual(set(st["comparison"]["directions"]), {"zh-my", "my-zh"})

        # Explicit X=my full six directions on the same run: 6 slots, missing 4 listed, never EVALUATED.
        sc = self.client.get(f"/api/v1/projects/{pid}/runs/{rid}/comparison?x_language=my")
        self.assertEqual(sc.status_code, 200, sc.text)
        sj = sc.json()
        self.assertEqual(sj["direction_contract_digest"], DirectionSetContract("my").contract_digest)
        self.assertEqual(len(sj["expected_directions"]), 6)
        self.assertTrue(all(d in sj["directions"] for d in sj["expected_directions"]))
        self.assertEqual(sj["evaluation_status"], "PARTIAL")
        self.assertFalse(sj["direction_coverage_complete"])
        self.assertEqual(len(sj["missing_directions"]), 4)
        self.assertTrue(sj["two_direction_complete"])  # legacy zh-my/my-zh slots still evaluated

        # Explicit X=vi on zh-my run: all 6 vi directions expected and missing (extras listed after).
        vi = self.client.get(f"/api/v1/projects/{pid}/runs/{rid}/comparison?x_language=vi")
        self.assertEqual(vi.status_code, 200, vi.text)
        vj = vi.json()
        self.assertEqual(vj["expected_directions"], list(DirectionSetContract("vi").directions))
        self.assertEqual(len(vj["missing_directions"]), 6)
        self.assertFalse(vj["direction_coverage_complete"])
        self.assertNotEqual(vj["evaluation_status"], "EVALUATED")

        # Explicit subset contract via query directions.
        subc = self.client.get(f"/api/v1/projects/{pid}/runs/{rid}/comparison?x_language=my&directions=zh-my,en-zh")
        self.assertEqual(subc.status_code, 200, subc.text)
        subj = subc.json()
        self.assertEqual(subj["expected_directions"], ["en-zh", "zh-my"])
        self.assertIn("en-zh", subj["directions"])
        self.assertFalse(subj["direction_coverage_complete"])
        # Invalid query contract rejected 400 (unknown x_language or subset direction outside 6).
        self.assertEqual(self.client.get(f"/api/v1/projects/{pid}/runs/{rid}/comparison?x_language=zh").status_code, 400)


if __name__ == "__main__":
    unittest.main()
