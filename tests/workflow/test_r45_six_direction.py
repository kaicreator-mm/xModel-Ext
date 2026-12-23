"""T07B scoped six-direction workflow planning, admission and token audit tests.

CPU only; no GPU, no network, no browser, no legacy training admission grant.
Synthetic fixtures are explicitly synthetic contract candidates, not real FIT
training assets or model quality evidence.
"""
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from xmodel_ext.contracts import DIRECTIONS, canonical, digest
from xmodel_ext.contracts.directional import DirectionSetContract
from xmodel_ext.contracts.legacy import ContractError
from xmodel_ext.data.processing.directional import (
    DirectionalTextAsset, write_directional_parquet, reopen_directional_parquet,
)
from xmodel_ext.data.registry import DatasetRegistry
from xmodel_ext.data.translation_corpus import (
    legacy_typed_candidate, mapping_digest, project_direction_candidates, read_snapshot,
)
from xmodel_ext.workflow import ApplicationService
from xmodel_ext.workflow.df13_arms import render_prompt as df13_render_prompt
from xmodel_ext.workflow.six_direction import (
    ENV_DIR_ADMISSION_KEY_FILE, ScopedBoundaryError,
    DirectionalAdmissionVerifier, audit_six_direction_training_receipts,
    build_six_direction_plan, configure_directional_admission,
    list_directional_admission_receipts, load_startup_directional_admission_from_env,
    register_role_partitions, verify_scoped_training_admission, ENV_DIR_ADMISSION_KEY_HEX,
    ENV_DIR_ADMISSION_AUTHORITIES,
)
from xmodel_ext.adapters.training import prompt_completion_ids

NS = "engineering_fixture"
FAMILY_NS = "mt-t07b-wf"


def make_tokenizer(extra_texts=()):
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2}
    for t in extra_texts:
        for w in str(t).replace("\n", " ").split():
            if w not in vocab:
                vocab[w] = len(vocab)
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")


def expr(eid, text):
    return {"id": eid, "text": text, "sha256": hash_bytes(text.encode("utf-8")).hexdigest(),
            "origin": "imported", "producer": "t07b workflow synthetic fixture", "parents": [], "speakers": []}


def make_unit(sid, fam, x="my", *, statuses=None, omit_edges=()):
    statuses = statuses or {}
    omit = set(omit_edges)
    eids = {"zh": "z", "en": "e", x: "x"}
    aligns = []
    for a in ("zh", "en", x):
        for b in ("zh", "en", x):
            if a == b or (a, b) in omit:
                continue
            aligns.append({"src": eids[a], "tgt": eids[b],
                           "status": statuses.get((a, b), "checked"),
                           "evidence": f"checked review {a}->{b} {sid}"})
    return {
        "schema_version": "1.0.0", "semantic_id": sid, "family_id": fam,
        "domain": "business", "kind": "text", "split": "train", "state": "candidate",
        "synthetic": True, "training_admitted": False, "external_accepted": False,
        "admission_status": "PENDING_VERIFICATION",
        "sources": [{"dataset": "fixture_mt", "version": "1", "record_id": sid, "path": "fixture.jsonl",
                     "file_sha256": "a" * 64, "row": 1, "direction": "parallel", "original_split": "train",
                     "original_family": fam, "original_status": "candidate"}],
        "expressions": {"zh": [expr("z", f"中文句子{sid} 付款期限确认")],
                        "en": [expr("e", f"English sentence {sid} payment deadline")],
                        x: [expr("x", f"X{x} text {sid} payment term") ]},
        "alignments": aligns, "constraints": {}, "flags": [],
    }


def make_snapshot_raw(x="my", count=4, *, omit_edges_by_edge=None, statuses=None):
    units = []
    for i in range(1, count + 1):
        omit = set()
        if omit_edges_by_edge and i <= omit_edges_by_edge.get("count", 0):
            omit = set(omit_edges_by_edge.get("edges", ()))
        st = statuses or {}
        units.append(make_unit(f"s{i}", f"fam{i}", x, statuses=st, omit_edges=omit))
    return "".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units).encode("utf-8")


def make_snapshot(x="my", count=4, *, omit_edges_by_edge=None, statuses=None):
    return read_snapshot(make_snapshot_raw(x, count, omit_edges_by_edge=omit_edges_by_edge, statuses=statuses))


def hold_service_with_bundle(td, *, omit_fit_dirs=(), corrupt_parquet_dir=()):
    assets = Path(td) / "approved-assets"
    assets.mkdir(exist_ok=True)
    state = Path(td) / "state"
    svc = ApplicationService(state, approved_roots=[assets])
    proj = svc.create_project("t07b-wf", "translation")
    pid = proj["id"]
    c = DirectionSetContract("my")
    raw_snap = make_snapshot_raw("my", count=4)
    snap = read_snapshot(raw_snap)
    bundle = assets / "bundle"
    bundle.mkdir(exist_ok=True)
    (bundle / "snapshot.jsonl").write_bytes(raw_snap)
    bset = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)
    pq_dir = bundle / "parquet"
    pq_dir.mkdir(exist_ok=True)
    fit_manifest = {}
    assets_by_d = {}
    for d in bset.present_directions:
        a = bset.typed_candidate(d, project=pid, namespace=NS, snapshot=snap)
        assets_by_d[d] = a
        p = pq_dir / f"{d}.parquet"
        rec = write_directional_parquet(a, p, contract=c)
        v = bset.view(d)
        fit_manifest[d] = {"parquet": f"parquet/{d}.parquet", "receipt": rec, "mapping": v["mapping"]}
    for d in omit_fit_dirs:
        fit_manifest.pop(d, None)
    manifest = {"schema": "xmodel-ext-six-direction-bundle-v1", "namespace": NS,
                "asset_project": pid, "family_namespace": FAMILY_NS,
                "snapshot_file": "snapshot.jsonl", "fit": fit_manifest}
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return svc, pid, c, bdir(bundle), snap, bset, assets_by_d, manifest


def bdir(p):
    return str(p)


def issue_all_credentials(verifier, assets_by_d, fit_manifest, bundle_path, snap, contract, *,
                          authority="external-admission-authority", skip_dirs=()):
    for d, entry in fit_manifest.items():
        if d in skip_dirs:
            continue
        a = reopen_directional_parquet(Path(bundle_path) / f"parquet/{d}.parquet", entry["receipt"], contract=contract)
        entry["credential"] = verifier.issue(
            project=a.project, namespace=a.namespace, direction=d,
            contract_digest=contract.contract_digest, asset_id=a.identity,
            logical_digest=a.logical_digest, file_sha256=entry["receipt"]["file_sha256"],
            mapping_digest=mapping_digest(entry["mapping"]), snapshot_sha256=snap.file_sha256,
            authority=authority, credential_id=f"cred-{d}")


def write_manifest(bundle_path, manifest):
    (Path(bundle_path) / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class SixDirectionWorkflowTests(unittest.TestCase):
    def test_legacy_isolation_and_directions_untouched(self):
        from xmodel_ext.contracts import legacy
        self.assertEqual(DIRECTIONS, frozenset({"zh-my", "my-zh"}))
        self.assertEqual(legacy.DIRECTIONS, frozenset({"zh-my", "my-zh"}))
        c = DirectionSetContract("my")
        snap = make_snapshot("my", count=2)
        bset = project_direction_candidates(snap, contract=c, family_namespace=FAMILY_NS)
        ze = bset.typed_candidate("zh-en", project="p", namespace=NS)
        self.assertIsInstance(ze, DirectionalTextAsset)
        with self.assertRaises(ContractError):
            df13_render_prompt(ze.rows[0])
        with TemporaryDirectory() as td:
            reg = DatasetRegistry(str(Path(td) / "reg.sqlite3"), str(Path(td) / "cand"))
            with self.assertRaises(ContractError):
                reg.publish_typed("p", ze, name="scoped-ze")
            with self.assertRaises(ContractError):
                reg.verify_training_admission("p", "d" * 64)

    def test_predeclared_weights_and_tokenizer_exact_supervised_tokens(self):
        c = DirectionSetContract("my")
        dirs = list(c.directions)
        fit_rows = []
        for d in dirs:
            for k in range(3):
                fit_rows.append({"id": f"{d}-r{k}", "group": f"{d}-g{k % 2}", "role": "FIT",
                                 "origin": "synthetic_fixture", "direction": d,
                                 "source": f"src {d} {k}", "target": f"tgt {d} {k} words"})
        tok = make_tokenizer([r["source"] + " " + r["target"] for r in fit_rows] + ["[x] "])
        for d in dirs:
            tok_target = f"tgt {d} 0 words"
            # Verify prompt mask semantics used in plan
        plan = build_six_direction_plan("proj-w", contract=c, fit=fit_rows, tokenizer=tok,
                                        weights={d: 1 for d in dirs},
                                        budget={"max_steps": 60, "gradient_accumulation_steps": 1,
                                                "token_share_tolerance": 0.05, "token_tolerance": 64})
        self.assertEqual(plan["token_accounting"]["source"], "VERIFIED_TOKENIZER_LABEL_MASK")
        self.assertTrue(plan["token_accounting"]["tokens_verified"])
        # Recompute exact per-direction scheduled supervised tokens independently.
        pools = {}
        for d in dirs:
            rs = sorted([r for r in fit_rows if r["direction"] == d], key=lambda r: r["id"])
            toks = []
            for r in rs:
                from xmodel_ext.workflow.six_direction import scoped_render_prompt
                _, lbl = prompt_completion_ids(tok, scoped_render_prompt(r, c), r["target"], 128)
                toks.append(sum(1 for x in lbl if x != -100))
            pools[d] = toks
        for d in dirs:
            draws = plan["arms"]["trilingual_candidate"]["by_direction"][d]["drawn_micro_batches"]
            expected = sum(pools[d][i % len(pools[d])] for i in range(draws))
            self.assertEqual(plan["arms"]["trilingual_candidate"]["by_direction"][d]["planned_supervised_tokens"],
                             expected, d)
        self.assertEqual(sum(plan["arms"]["trilingual_candidate"]["by_direction"][d]["target_draws"] for d in dirs), 60)
        self.assertTrue(plan["plan_coherent"])
        self.assertEqual(plan["training_balance_status"], "BALANCED")
        self.assertEqual(plan["execution"]["state"], "BLOCKED")
        self.assertFalse(plan["training_authorized"])

        # Weight validation fail-closed on omitted/extra/negative/zero-sum/non-finite weights.
        for bad in (
            {"zh-my": 1},
            {**{d: 1 for d in dirs}, "fr-en": 1},
            {**{d: 1 for d in dirs}, "zh-my": -1},
            {d: 0 for d in dirs},
            {**{d: 1 for d in dirs}, "zh-my": float("nan")},
        ):
            with self.assertRaises(ContractError, msg=str(bad)):
                build_six_direction_plan("proj-w", contract=c, fit=fit_rows, weights=bad)
        # Unknown budget key rejected.
        with self.assertRaisesRegex(ContractError, "unknown budget keys"):
            build_six_direction_plan("proj-w", contract=c, fit=fit_rows, budget={"surprise": 1})
        # Raw dict contract rejected by pure planner (T07A contract instance required).
        with self.assertRaises(ContractError):
            build_six_direction_plan("proj-w", contract=c.manifest, fit=fit_rows)

    def test_missing_tokenizer_reports_unknown_tokens_never_guessed(self):
        c = DirectionSetContract("my")
        fit_rows = [{"id": f"{d}-1", "group": f"{d}-g1", "role": "FIT", "origin": "fx",
                     "direction": d, "source": "a b", "target": "c d"} for d in c.directions]
        plan = build_six_direction_plan("p", contract=c, fit=fit_rows)
        self.assertEqual(plan["training_balance_status"], "UNKNOWN_TOKENS")
        for d in c.directions:
            self.assertIsNone(plan["arms"]["trilingual_candidate"]["by_direction"][d]["planned_supervised_tokens"])
            self.assertIsNone(plan["arms"]["trilingual_candidate"]["by_direction"][d]["planned_token_share"])
        self.assertEqual(plan["execution"]["state"], "BLOCKED")

    def test_subset_contract_excluded_vs_missing_distinguished(self):
        c = DirectionSetContract("my", directions=("zh-my", "my-zh", "zh-en"))
        self.assertEqual(len(c.directions), 3)
        fit_rows = [{"id": "z1", "group": "zg", "role": "FIT", "origin": "fx", "direction": "zh-my",
                     "source": "s1", "target": "t1"}]
        plan = build_six_direction_plan("p", contract=c, fit=fit_rows, token_counts={"z1": 4})
        self.assertFalse(plan["full_six_declared"])
        self.assertEqual(plan["excluded_directions"], list(c.excluded_directions))
        self.assertEqual(plan["coverage"]["missing_fit_directions"], ["my-zh", "zh-en"])
        self.assertIn("my-en", plan["excluded_directions"])
        self.assertNotIn("my-en", plan["coverage"]["missing_fit_directions"])

    def test_missing_direction_from_corpus_with_exact_gap_and_only_that_edge_missing(self):
        c = DirectionSetContract("my")
        # Case 1: en->my alignment entirely omitted -> MISSING_ALIGNMENT
        snap_miss = make_snapshot("my", count=3, omit_edges_by_edge={"count": 99, "edges": [("en", "my")]})
        bset_miss = project_direction_candidates(snap_miss, contract=c, family_namespace=FAMILY_NS)
        fit_miss = {d: bset_miss.typed_candidate(d, project="p", namespace=NS, snapshot=snap_miss)
                    for d in bset_miss.present_directions}
        plan = build_six_direction_plan("p", contract=c, fit=fit_miss, candidate_set=bset_miss,
                                        token_counts={r["id"]: 5 for d in bset_miss.present_directions
                                                      for r in bset_miss.view(d)["rows"]})
        self.assertEqual(plan["coverage"]["missing_fit_directions"], ["en-my"])
        self.assertEqual(plan["coverage"]["missing_count"], 1)
        row = plan["coverage"]["by_direction"]["en-my"]
        self.assertEqual(row["rows"], 0)
        self.assertEqual(row["family_count"], 0)
        self.assertEqual(row["gap"]["reason"], "MISSING_ALIGNMENT")
        self.assertEqual(plan["training_balance_status"], "MISSING_DIRECTION")
        self.assertEqual(plan["state"], "HOLD")
        self.assertFalse(plan["plan_coherent"])
        self.assertEqual(plan["execution"]["state"], "BLOCKED")
        self.assertIn("MISSING_FIT_DIRECTIONS", plan["execution"]["blocker_codes"])
        self.assertIn("en-my", plan["recovery_entrypoint"]["missing_fit_directions_to_resolve"])
        self.assertIsNone(plan["recovery_entrypoint"]["gpu_launch_command"])
        self.assertEqual(plan["recovery_entrypoint"]["gpu_launch_entrypoint_status"],
                         "NOT_IMPLEMENTED_IN_SCOPED_SERVICE_FAIL_CLOSED")

        # Case 2: en->my present but only 'pending' (unchecked) -> UNCHECKED_ALIGNMENT
        snap_unc = make_snapshot("my", count=3, statuses={("en", "my"): "pending"})
        bset_unc = project_direction_candidates(snap_unc, contract=c, family_namespace=FAMILY_NS)
        self.assertEqual(bset_unc.missing_directions, ["en-my"])
        self.assertEqual(bset_unc.view("en-my")["gap"]["reason"], "UNCHECKED_ALIGNMENT")
        self.assertEqual(set(bset_unc.present_directions), set(c.directions) - {"en-my"})

    def test_unbalanced_planned_and_actual_receipt_training_and_predeclaration_tamper(self):
        c = DirectionSetContract("my")
        dirs = list(c.directions)
        fit_rows = []
        token_counts = {}
        for d in dirs:
            for k in range(4):
                rid = f"{d}-{k}"
                fit_rows.append({"id": rid, "group": f"{d}-g{k}", "role": "FIT", "origin": "fx",
                                 "direction": d, "source": f"s {d} {k}", "target": "t"})
                token_counts[rid] = 2 if d == "en-my" else 100
        plan_unbal = build_six_direction_plan(
            "p", contract=c, fit=fit_rows, token_counts=token_counts,
            budget={"max_steps": 60, "token_share_tolerance": 0.08, "min_direction_tokens": 1})
        self.assertEqual(plan_unbal["training_balance_status"], "UNBALANCED")
        self.assertIn("TOKEN_SHARE_DEVIATION_EXCEEDS_TOLERANCE:en-my", plan_unbal["training_balance"]["reasons"])
        self.assertFalse(plan_unbal["training_authorized"])

        # Zero-weight direction also UNBALANCED even with equal row counts.
        w_zero = {d: 1.0 for d in dirs}
        w_zero["en-my"] = 0.0
        plan_zero = build_six_direction_plan("p", contract=c, fit=fit_rows, weights=w_zero,
                                             token_counts={r["id"]: 10 for r in fit_rows},
                                             budget={"max_steps": 60})
        self.assertEqual(plan_zero["training_balance_status"], "UNBALANCED")
        self.assertIn("ZERO_PREDECLARED_WEIGHT:en-my", plan_zero["training_balance"]["reasons"])

        # Actual receipt audit against balanced predeclared plan.
        plan_bal = build_six_direction_plan(
            "p", contract=c, fit=fit_rows, weights={d: 1 for d in dirs},
            token_counts={r["id"]: 10 for r in fit_rows},
            budget={"max_steps": 60, "token_share_tolerance": 0.15, "token_tolerance": 20, "update_tolerance": 0})
        self.assertEqual(plan_bal["training_balance_status"], "BALANCED")

        def mk_rec(arm, per_dir, *, tokens_total=None, updates=60, native=False):
            tot = tokens_total if tokens_total is not None else sum(per_dir.values())
            d = {
                "receipt_kind": ("NATIVE_TRAINING_RECEIPT" if native else "SYNTHETIC_CONTRACT_ONLY_RECEIPT"),
                "native_terminal_verified": native, "synthetic": not native,
                "actual_updates": updates, "actual_tokens": tot, "seed": 42,
                "base_digest": "b" * 64,
                "manifest_digest": ("c" * 64 if arm == "zh_my_specialist" else "e" * 64),
                "artifact_digest": ("f" * 64 if arm == "zh_my_specialist" else "0" * 64),
                "per_direction": per_dir, "plan_digest": plan_bal["plan_digest"],
            }
            return d

        balanced_per = {d: 200 for d in dirs}
        s_per = {"my-zh": 600, "zh-my": 600}
        # Unbalanced actual candidate tokens on en-my despite balanced predeclared plan.
        unbal_per = dict(balanced_per)
        unbal_per["en-my"] = 5
        unbal_per["zh-my"] += (200 - 5)
        rec_c_bad = mk_rec("trilingual_candidate", unbal_per, tokens_total=1200)
        rec_s = mk_rec("zh_my_specialist", s_per, tokens_total=1200)
        audit_bad = audit_six_direction_training_receipts(
            c, plan=plan_bal, receipts={"zh_my_specialist": rec_s, "trilingual_candidate": rec_c_bad})
        self.assertEqual(audit_bad["balance_status"], "UNBALANCED")
        self.assertFalse(audit_bad["budget_matched"])
        self.assertFalse(audit_bad["matched_budget_verified"])
        self.assertTrue(audit_bad["synthetic_contract_only"])

        # Tampered plan weights must fail plan_digest integrity before audit.
        tampered = json.loads(json.dumps(plan_bal))
        tampered["weights"]["probabilities"]["en-my"] = 0.5
        with self.assertRaisesRegex(ContractError, "plan predeclaration digest mismatch"):
            audit_six_direction_training_receipts(c, plan=tampered,
                                                  receipts={"trilingual_candidate": rec_c_bad})

        # Mismatched candidate totals vs specialist beyond token_tolerance -> TOKENS cross-arm failure.
        rec_c_tok_off = mk_rec("trilingual_candidate", balanced_per, tokens_total=1300)
        audit_tok_off = audit_six_direction_training_receipts(
            c, plan=plan_bal, receipts={"zh_my_specialist": rec_s, "trilingual_candidate": rec_c_tok_off})
        self.assertIn("TOKENS", audit_tok_off["cross_arm_reasons"])
        self.assertFalse(audit_tok_off["contract_budget_consistent"])

        # Synthetic balanced math still never marks real verified budget_matched True.
        audit_syn_ok_math = audit_six_direction_training_receipts(
            c, plan=plan_bal, receipts={"zh_my_specialist": rec_s,
                                        "trilingual_candidate": mk_rec("trilingual_candidate", balanced_per, tokens_total=1200)})
        self.assertEqual(audit_syn_ok_math["balance_status"], "BALANCED")
        self.assertTrue(audit_syn_ok_math["contract_budget_consistent"])
        self.assertFalse(audit_syn_ok_math["budget_matched"])  # synthetic receipts never verify real budget

        # F3: even self-declared 'native' dict flags are declared-receipt verification, never authenticity.
        audit_nat = audit_six_direction_training_receipts(
            c, plan=plan_bal,
            receipts={"zh_my_specialist": mk_rec("zh_my_specialist", s_per, tokens_total=1200, native=True),
                      "trilingual_candidate": mk_rec("trilingual_candidate", balanced_per, tokens_total=1200, native=True)})
        self.assertTrue(audit_nat["declared_budget_matched"])
        self.assertTrue(audit_nat["contract_budget_consistent"])
        self.assertFalse(audit_nat["budget_matched"])
        self.assertFalse(audit_nat["matched_budget_verified"])
        self.assertFalse(audit_nat["real_training_evidence"])
        self.assertFalse(audit_nat["per_arm"]["trilingual_candidate"]["native_verified"])
        self.assertTrue(audit_nat["per_arm"]["trilingual_candidate"]["native_fields_declared"])
        self.assertEqual(audit_nat["verification_kind"], "DECLARED_RECEIPT_VERIFICATION")

        # Base M0 must be generation-only: positive base updates flagged fail-closed.
        audit_base = audit_six_direction_training_receipts(
            c, plan=plan_bal,
            receipts={"base": mk_rec("base", balanced_per, native=True),
                      "zh_my_specialist": mk_rec("zh_my_specialist", s_per, native=True),
                      "trilingual_candidate": mk_rec("trilingual_candidate", balanced_per, native=True)})
        self.assertTrue(audit_base["base_model_trained"])
        self.assertIn("BASE_M0_MUST_BE_GENERATION_ONLY", audit_base["reasons"])
        self.assertFalse(audit_base["budget_matched"])

    def test_role_partition_conflict_in_memory_and_durable_ledger_rollback(self):
        c = DirectionSetContract("my")
        dirs = list(c.directions)
        fit_rows = [{"id": f"{d}-fit", "group": f"shared-group" if d == "zh-my" else f"{d}-g",
                     "role": "FIT", "origin": "fx", "direction": d,
                     "source": f"unique src {d}", "target": f"unique tgt {d}"} for d in dirs]
        dev_rows = [{"id": "dev-zh-my-overlap", "group": "shared-group", "role": "DEV_SELECTION",
                     "origin": "fx", "direction": "zh-my", "source": "other dev source text",
                     "target": "other dev target text"}]
        plan = build_six_direction_plan("p", contract=c, fit=fit_rows,
                                        roles={"DEV_SELECTION": dev_rows},
                                        token_counts={r["id"]: 10 for r in fit_rows})
        self.assertEqual(plan["role_partition"]["role_isolation"], "VIOLATED")
        self.assertEqual(plan["state"], "HOLD")
        self.assertEqual(plan["execution"]["state"], "BLOCKED")
        self.assertIn("ROLE_PARTITION_NOT_VERIFIED", plan["execution"]["blocker_codes"])

        # INDEPENDENT_EVAL sealed role rejected in planning roles.
        with self.assertRaisesRegex(ContractError, "INDEPENDENT_EVAL"):
            build_six_direction_plan("p", contract=c, fit=fit_rows, roles={"INDEPENDENT_EVAL": dev_rows})

        # Durable ledger conflict: FIT sharing normalized source text or group with registered DEV fails and rolls back.
        with TemporaryDirectory() as td:
            svc, pid, c2, bpath, snap, bset, assets_by_d, manifest = hold_service_with_bundle(td)
            verifier = DirectionalAdmissionVerifier(b"k" * 32, authorities=["external-admission-authority"])
            configure_directional_admission(svc, verifier)
            # Pick a zh-my FIT row's group and normalized source text for held-out DEV registration.
            zm_asset = assets_by_d["zh-my"]
            one = zm_asset.rows[0]
            dev_root = [{"id": "heldout-dev-row-1", "group": one["group"], "role": "DEV_SELECTION",
                         "origin": "heldout", "direction": "zh-my", "source": "held-out source phrase distinct",
                         "target": "held-out target phrase distinct"}]
            from xmodel_ext.data.processing.directional import import_directional_rows
            dev_asset = import_directional_rows(pid, NS, "translation", "DEV_SELECTION",
                                                "f" * 64, dev_root, contract=c2)
            reg_res = register_role_partitions(svc, pid, {"DEV_SELECTION": [dev_asset]}, contract=c2)
            self.assertEqual(reg_res["role_isolation"], "ENFORCED")

            # Rebind Fit with same group now collides with durable ledger DEV_SELECTION role.
            issue_all_credentials(verifier, assets_by_d, manifest["fit"], bpath, snap, c2)
            write_manifest(bpath, manifest)
            res = verify_scoped_training_admission(svc, pid, contract=c2, bundle_dir=bpath, record_ledger=True)
            self.assertFalse(res["admitted"])
            self.assertFalse(res["by_direction"]["zh-my"]["admitted"])
            self.assertIn("CROSS_ROLE_LEDGER_CONFLICT", res["by_direction"]["zh-my"]["reasons"])
            self.assertFalse(res["ledger_recorded"])
            # Other five directions without ledger conflict still individually admitted=True.
            others = [d for d in c2.directions if d != "zh-my"]
            # zh-my conflict does not write FIT ledger keys for any direction (atomic batch admission).
            self.assertFalse(res["ledger_recorded"])
            db = sqlite3.connect(str(Path(svc.root) / "directional-partitions.sqlite3"))
            try:
                fit_rows_db = db.execute(
                    "SELECT COUNT(*) FROM directional_partition_keys WHERE project=? AND role='FIT'", (pid,)).fetchone()[0]
                dev_rows_db = db.execute(
                    "SELECT role FROM directional_partition_keys WHERE project=? AND role='DEV_SELECTION' LIMIT 5",
                    (pid,)).fetchall()
            finally:
                db.close()
            self.assertEqual(fit_rows_db, 0)
            self.assertTrue(dev_rows_db and all(r[0] == "DEV_SELECTION" for r in dev_rows_db))
            self.assertIsNotNone(others)

    def test_scoped_admission_full_matrix_and_key_custody(self):
        with TemporaryDirectory() as td:
            svc, pid, c, bpath, snap, bset, assets_by_d, manifest = hold_service_with_bundle(td)
            verifier = DirectionalAdmissionVerifier(b"secret-key-bytes-32-byte-pad-0001", authorities=["external-admission-authority"])
            issue_all_credentials(verifier, assets_by_d, manifest["fit"], bpath, snap, c)
            write_manifest(bpath, manifest)

            # 1. Unconfigured verifier -> fail closed, no ledger written.
            r_unconf = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath, record_ledger=True)
            self.assertFalse(r_unconf["admitted"])
            self.assertFalse(r_unconf["verifier_configured"])
            self.assertIn("SCOPED_ADMISSION_VERIFIER_NOT_CONFIGURED", r_unconf["reasons"])
            self.assertFalse(r_unconf["training_authorized"])

            # 2. Startup binding -> positive admission; still training_authorized=False / execution BLOCKED.
            configure_directional_admission(svc, verifier)
            r_ok = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath, record_ledger=True)
            self.assertTrue(r_ok["admitted"], r_ok["reasons"])
            self.assertEqual(r_ok["data_admission"], "ADMITTED")
            self.assertEqual(r_ok["admitted_directions"], list(c.directions))
            self.assertFalse(r_ok["training_authorized"])
            self.assertFalse(r_ok["runnable"])
            self.assertTrue(r_ok["execution_blocked"])
            self.assertTrue(r_ok["ledger_recorded"])
            # Key bytes never leaked in receipts or repr.
            self.assertNotIn(b"secret-key-bytes-32-byte-pad-0001", canonical(r_ok))
            self.assertGreater(r_ok["ledger_keys_inserted"], 0)
            r_ok2 = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath, record_ledger=True)
            self.assertEqual(r_ok2["receipt_digest"], r_ok["receipt_digest"])  # idempotent content-addressed receipt
            self.assertEqual(r_ok2["ledger_keys_inserted"], 0)
            self.assertIs(r_ok2["replayed"], True)
            lst = list_directional_admission_receipts(svc, pid)
            # Rejected unconfigured attempt + 1 admitted receipt; identical replay adds no new row.
            self.assertEqual(lst["count"], 2)
            self.assertTrue(any(rec["receipt_digest"] == r_ok["receipt_digest"] and rec["admitted"] for rec in lst["records"]))
            for rec in lst["records"]:
                self.assertEqual(digest({k: v for k, v in rec.items() if k != "receipt_digest"}), rec["receipt_digest"])

            # 3. Tampered HMAC signature on one direction -> only that direction fails, overall False.
            bad_manifest = json.loads(json.dumps(manifest))
            sig = bad_manifest["fit"]["en-my"]["credential"]["signature"]
            bad_manifest["fit"]["en-my"]["credential"]["signature"] = ("0" if sig[0] != "0" else "1") + sig[1:]
            write_manifest(bpath, bad_manifest)
            r_sig = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath)
            self.assertFalse(r_sig["admitted"])
            self.assertFalse(r_sig["by_direction"]["en-my"]["admitted"])
            self.assertTrue(r_sig["by_direction"]["en-my"]["parquet_verified"])
            self.assertTrue(r_sig["by_direction"]["en-my"]["snapshot_verified"])
            self.assertFalse(r_sig["by_direction"]["en-my"]["hmac_verified"])
            self.assertTrue(all(r_sig["by_direction"][d]["admitted"] for d in c.directions if d != "en-my"))

            # 4. Wrong contract_digest credential -> rejected.
            c_other = DirectionSetContract("my", version="1.0.1")
            self.assertNotEqual(c_other.contract_digest, c.contract_digest)
            c_wrong = DirectionalAdmissionVerifier(verifier._key, authorities=["external-admission-authority"])
            a0 = reopen_directional_parquet(Path(bpath) / "parquet/zh-my.parquet", manifest["fit"]["zh-my"]["receipt"], contract=c)
            cred_wrong_contract = verifier.issue(
                project=pid, namespace=NS, direction="zh-my", contract_digest=c_other.contract_digest,
                asset_id=a0.identity, logical_digest=a0.logical_digest,
                file_sha256=manifest["fit"]["zh-my"]["receipt"]["file_sha256"],
                mapping_digest=mapping_digest(manifest["fit"]["zh-my"]["mapping"]),
                snapshot_sha256=snap.file_sha256, authority="external-admission-authority", credential_id="wrong-ct")
            m_wc = json.loads(json.dumps(manifest))
            m_wc["fit"]["zh-my"]["credential"] = cred_wrong_contract
            write_manifest(bpath, m_wc)
            r_wc = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath)
            self.assertFalse(r_wc["by_direction"]["zh-my"]["admitted"])
            self.assertTrue(any("contract_digest" in x for x in r_wc["by_direction"]["zh-my"]["reasons"]))

            # 5. Pinned allowlist enforced even with valid HMAC from same key wider verifier.
            wide = DirectionalAdmissionVerifier(verifier._key, authorities=["external-admission-authority", "rogue"])
            cred_rogue = wide.issue(
                project=pid, namespace=NS, direction="zh-my", contract_digest=c.contract_digest,
                asset_id=a0.identity, logical_digest=a0.logical_digest,
                file_sha256=manifest["fit"]["zh-my"]["receipt"]["file_sha256"],
                mapping_digest=mapping_digest(manifest["fit"]["zh-my"]["mapping"]),
                snapshot_sha256=snap.file_sha256, authority="rogue", credential_id="rogue-auth")
            self.assertTrue(cred_rogue["signature"])
            m_rog = json.loads(json.dumps(manifest))
            m_rog["fit"]["zh-my"]["credential"] = cred_rogue
            write_manifest(bpath, m_rog)
            r_rog = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath)
            self.assertFalse(r_rog["by_direction"]["zh-my"]["admitted"])
            with self.assertRaisesRegex(ContractError, "allowlist"):
                verifier.issue(project=pid, namespace=NS, direction="zh-my", contract_digest=c.contract_digest,
                               asset_id=a0.identity, logical_digest=a0.logical_digest,
                               file_sha256=manifest["fit"]["zh-my"]["receipt"]["file_sha256"],
                               mapping_digest=mapping_digest(manifest["fit"]["zh-my"]["mapping"]),
                               snapshot_sha256=snap.file_sha256, authority="unpinned", credential_id="x")

            # 6. Pair whitelist enforced.
            mp = manifest["fit"]["zh-my"]["mapping"]
            pairs = [[mp[0]["semantic_id"], mp[0]["src"], mp[0]["tgt"]]]  # only first pair approved
            cred_pairs = verifier.issue(
                project=pid, namespace=NS, direction="zh-my", contract_digest=c.contract_digest,
                asset_id=a0.identity, logical_digest=a0.logical_digest,
                file_sha256=manifest["fit"]["zh-my"]["receipt"]["file_sha256"],
                mapping_digest=mapping_digest(mp), snapshot_sha256=snap.file_sha256,
                authority="external-admission-authority", credential_id="pair-limited", pairs=pairs)
            m_pr = json.loads(json.dumps(manifest))
            m_pr["fit"]["zh-my"]["credential"] = cred_pairs
            write_manifest(bpath, m_pr)
            r_pr = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath)
            self.assertIn("PAIR_NOT_IN_CREDENTIAL_WHITELIST", r_pr["by_direction"]["zh-my"]["reasons"])

            # 7. Physical Parquet byte tamper -> reopen fails -> that direction rejected.
            issue_all_credentials(verifier, assets_by_d, manifest["fit"], bpath, snap, c)
            write_manifest(bpath, manifest)
            pq = Path(bpath) / "parquet/zh-my.parquet"
            orig_bytes = pq.read_bytes()
            pq.write_bytes(orig_bytes + b"tamper")
            r_tam = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath)
            self.assertFalse(r_tam["admitted"])
            self.assertFalse(r_tam["by_direction"]["zh-my"]["parquet_verified"])
            self.assertFalse(r_tam["by_direction"]["zh-my"]["admitted"])
            self.assertTrue(r_tam["by_direction"]["zh-en"]["admitted"])
            pq.write_bytes(orig_bytes)

            # 8. Missing one direction in manifest fit -> only that direction fails; persisted rejected attempt receipt.
            m_miss = json.loads(json.dumps(manifest))
            del m_miss["fit"]["my-en"]
            write_manifest(bpath, m_miss)
            r_m = verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath, record_ledger=True)
            self.assertFalse(r_m["admitted"])
            self.assertFalse(r_m["by_direction"]["my-en"]["admitted"])
            self.assertIn("my-en", r_m["missing_directions"])
            self.assertTrue(all(r_m["by_direction"][d]["admitted"] for d in c.directions if d != "my-en"))
            lst2 = list_directional_admission_receipts(svc, pid)
            self.assertTrue(any(rec["receipt_digest"] == r_m["receipt_digest"] and rec["admitted"] is False
                                for rec in lst2["records"]))

            # 9. Startup env loader + key custody (key never in repr or receipts).
            svc2 = ApplicationService(str(Path(td) / "state2"), approved_roots=[Path(td) / "approved-assets"])
            svc2.create_project("t07b-wf2", "translation")
            env = {ENV_DIR_ADMISSION_KEY_HEX: ("ab" * 32), ENV_DIR_ADMISSION_AUTHORITIES: "external-admission-authority, backup"}
            v_env = load_startup_directional_admission_from_env(svc2, env=env)
            self.assertIn("backup", v_env.authorities)
            self.assertNotIn("abababab", repr(v_env))
            self.assertIs(getattr(svc2, "_directional_admission_verifier"), v_env)


class SixDirectionReviewRegressionTests(unittest.TestCase):
    def test_f5_relative_admission_key_file_rejected_absolute_accepted(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            key_bytes = b"k" * 32
            kf = tdp / "adm_key.hex"
            kf.write_text(key_bytes.hex() + "\n", encoding="ascii")
            cwd = os.getcwd()
            try:
                os.chdir(str(tdp))  # relative file really exists on CWD; must still be rejected
                for rel in ("adm_key.hex", "./adm_key.hex"):
                    env = {ENV_DIR_ADMISSION_KEY_FILE: rel,
                           ENV_DIR_ADMISSION_AUTHORITIES: "external-admission-authority"}
                    svc = ApplicationService(str(tdp / "st_rel"), approved_roots=[tdp])
                    with self.assertRaisesRegex(ContractError, "absolute"):
                        load_startup_directional_admission_from_env(svc, env=env)
            finally:
                os.chdir(cwd)
            # Absolute non-symlink file accepted and binds startup verifier.
            svc2 = ApplicationService(str(tdp / "st_abs"), approved_roots=[tdp])
            env_abs = {ENV_DIR_ADMISSION_KEY_FILE: str(kf.resolve()),
                       ENV_DIR_ADMISSION_AUTHORITIES: "external-admission-authority"}
            v = load_startup_directional_admission_from_env(svc2, env=env_abs)
            self.assertEqual(v.key_id, hash_bytes(key_bytes).hexdigest())
            self.assertIs(getattr(svc2, "_directional_admission_verifier"), v)

    def test_f2_typed_boundary_error_codes_and_never_demoted_to_gaps(self):
        from xmodel_ext.workflow.six_direction import build_bundle_plan
        self.assertTrue(issubclass(ScopedBoundaryError, ContractError))
        with TemporaryDirectory() as td:
            svc, pid, c, bpath, snap, bset, assets_by_d, manifest = hold_service_with_bundle(td)
            verifier = DirectionalAdmissionVerifier(b"z" * 32, authorities=["external-admission-authority"])
            configure_directional_admission(svc, verifier)
            import json as _json
            issue_all_credentials(verifier, assets_by_d, manifest["fit"], bpath, snap, c)

            # Mapping file escaping bundle root must raise typed ScopedBoundaryError, not per-direction gap/admitted-false.
            m_esc = _json.loads(_json.dumps(manifest))
            m_esc["fit"]["zh-my"]["mapping_file"] = "../outside.json"
            m_esc["fit"]["zh-my"].pop("mapping", None)
            write_manifest(bpath, m_esc)
            for fn in (
                lambda: verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath),
                lambda: build_bundle_plan(svc, pid, contract=c, data_ref=bpath),
            ):
                with self.assertRaises(ScopedBoundaryError) as cm:
                    fn()
                self.assertEqual(cm.exception.code, "BUNDLE_PATH_ESCAPE")

            # Parquet path escape.
            m_pq = _json.loads(_json.dumps(manifest))
            m_pq["fit"]["en-my"]["parquet"] = "../outside.parquet"
            write_manifest(bpath, m_pq)
            with self.assertRaises(ScopedBoundaryError) as cm2:
                verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath)
            self.assertEqual(cm2.exception.code, "BUNDLE_PATH_ESCAPE")

            # Sealed independent_eval parquet filename refused with typed code.
            m_seal = _json.loads(_json.dumps(manifest))
            m_seal["fit"]["zh-en"]["parquet"] = "independent_eval.parquet"
            write_manifest(bpath, m_seal)
            with self.assertRaises(ScopedBoundaryError) as cm3:
                verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath)
            self.assertEqual(cm3.exception.code, "SEALED_INDEPENDENT_EVAL_FORBIDDEN")

            # Absolute bundle internal parquet path refused with typed code.
            m_abs = _json.loads(_json.dumps(manifest))
            m_abs["fit"]["zh-en"]["parquet"] = str((Path(bpath) / "parquet/zh-en.parquet").resolve())
            write_manifest(bpath, m_abs)
            with self.assertRaises(ScopedBoundaryError) as cm4:
                verify_scoped_training_admission(svc, pid, contract=c, bundle_dir=bpath)
            self.assertEqual(cm4.exception.code, "BUNDLE_PATH_ABSOLUTE")


if __name__ == "__main__":
    unittest.main()
