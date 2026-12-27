"""Export frozen R6 03A dataset HTTP payloads for the web dataset page tests.

Usage (repository root, offline, CPU only):
  .venv/Scripts/python.exe tests/ui/integration/export_r6_03a_fixtures.py

Output:
  tests/ui/fixtures/r6-03a-dataset-fixtures.json

Every value is a REAL response of ``xmodel_ext.api.create_app`` over an isolated
temporary state root (synthetic JSONL / CSV files; revision 1 deliberately keeps
one broken line, revision 2 is the repaired file). The fixture is consumed by
``tests/ui/integration/r6-datasets.test.tsx`` so ``npm test`` never needs Python
at runtime. Project id, timestamps and the temporary source paths differ per
export; digests are content-bound and are re-verified by the strict TS parsers
in the test. Never hand-edit values.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fastapi.testclient import TestClient  # noqa: E402

from xmodel_ext.api import create_app  # noqa: E402
from xmodel_ext.workflow import ApplicationService  # noqa: E402

FIXTURE_PATH = REPO_ROOT / "tests" / "ui" / "fixtures" / "r6-03a-dataset-fixtures.json"

ROWS = [
    {"source": "你好", "target": "မဂ်လာပါ", "direction": "zh-my", "role": "FIT"},
    {"source": "谢谢", "target": "ကျေးဇူးတင်ပါတယ်", "direction": "zh-my", "role": "FIT"},
    {"source": "医生在哪里", "target": "ဆရာဝန် ဘယ်မှာလဲ", "direction": "zh-my", "role": "FIT"},
    {"source": "我头疼", "target": "ငါခေါင်းကိုက်နေတယ်", "direction": "zh-my", "role": "FIT"},
    {"source": "请坐下", "target": "ထိုင်ပါ", "direction": "zh-my", "role": "FIT"},
]
FIXED_ROW = {"source": "请稍等", "target": "နည်းနည်းစောင့်ပါ", "direction": "zh-my", "role": "FIT"}


def jsonl(rows) -> str:
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        clinic = root / "clinic.jsonl"
        clinic.write_text(jsonl(ROWS) + "not-json\n", encoding="utf-8")
        notes = root / "notes.csv"
        notes.write_text("source,target\nA,B\nC,D\nE,F\n", encoding="utf-8")

        service = ApplicationService(root, approved_roots=[root])
        client = TestClient(create_app(service, allowed_hosts=("testserver",)))
        project = client.post("/api/v1/projects", json={"name": "03A", "domain": "translation"}).json()["id"]
        base = f"/api/v1/projects/{project}"

        def preview(**extra):
            response = client.post(base + "/imports/preview", json={"kind": "dataset", "source": str(clinic), "role": "FIT", **extra})
            assert response.status_code == 200, response.text
            return response.json()

        def commit(preview_digest, key):
            response = client.post(base + "/imports/commit", json={
                "kind": "dataset", "preview_digest": preview_digest, "request_key": key})
            assert response.status_code == 200, response.text
            return response.json()

        common = {"name": "clinic-zh-my", "license": "CC-BY-4.0", "prompt": "翻译以下句子",
                  "metadata": {"generator": "none", "origin": "fixture"}}
        preview_blocked = preview(description="门诊问答（含 1 条坏行）", **common)
        committed = commit(preview_blocked["preview_digest"], "ds-r1")
        dataset_id = committed["id"]
        file_id = committed["files"][0]["file_id"]
        registry = service._dataset_registry(project)

        # Real history rows so the usage / repair sections render non-empty lists.
        registry.record_dataset_usage(
            project, dataset_id, kind="ENGINEERING_RUN", revision=1, run_id="run-fixture-1",
            plan_id="plan-fixture-1", note="CPU engineering journey (fixture)")
        registry.record_dataset_repair(
            project, dataset_id, revision=1, note="修复第 6 行坏数据后重新登记为 r2",
            mapping={"line": "6"})

        # Repaired content at the same path -> explicit revision 2 of the same dataset.
        clinic.write_text(jsonl(ROWS + [FIXED_ROW]), encoding="utf-8")
        preview_clean = preview(description="门诊问答（已修复坏行）", **common)
        committed_r2 = commit(preview_clean["preview_digest"], "ds-r2")
        file_id_r2 = committed_r2["files"][0]["file_id"]

        csv_preview_response = client.post(base + "/imports/preview", json={
            "kind": "dataset", "source": str(notes), "role": "FIT", "name": "notes-csv"})
        assert csv_preview_response.status_code == 200, csv_preview_response.text
        csv_preview = csv_preview_response.json()
        committed_csv = commit(csv_preview["preview_digest"], "ds-notes")

        def get(path: str):
            response = client.get(path)
            return {"status": response.status_code, "body": response.json()}

        def post(path: str, body: dict):
            response = client.post(path, json=body)
            return {"status": response.status_code, "body": response.json()}

        other = client.post("/api/v1/projects", json={"name": "Other", "domain": "other"}).json()["id"]
        fixture = {
            "schema": "r6-03a-web-fixtures-v1",
            "note": "Real create_app responses over a temporary state root; project id, timestamps "
                    "and temp source paths vary per export. Regenerate with the exporter, never edit.",
            "project_id": project,
            "other_project_id": other,
            "dataset_id": dataset_id,
            "file_id": file_id,
            "file_id_r2": file_id_r2,
            "preview_blocked": preview_blocked,
            "commit_blocked": committed,
            "preview_clean": preview_clean,
            "commit_clean_r2": committed_r2,
            "detail_current": get(base + f"/datasets/{dataset_id}"),
            "detail_r1_pinned": get(base + f"/datasets/{dataset_id}?revision=1"),
            "detail_missing_revision": get(base + f"/datasets/{dataset_id}?revision=9"),
            "file_r1_offset0_limit2": get(base + f"/datasets/{dataset_id}/files/{file_id}?revision=1&offset=0&limit=2"),
            "file_r1_offset4_limit2_last": get(base + f"/datasets/{dataset_id}/files/{file_id}?revision=1&offset=4&limit=2"),
            # r1 file without a revision pin resolves against the current (r2) revision -> 404.
            "file_r1_unpinned_after_newer_revision": get(base + f"/datasets/{dataset_id}/files/{file_id}"),
            "file_r2_offset4_limit2_last": get(base + f"/datasets/{dataset_id}/files/{file_id_r2}?revision=2&offset=4&limit=2"),
            "file_r1_wrong_revision_pin": get(base + f"/datasets/{dataset_id}/files/{file_id}?revision=2&offset=0&limit=2"),
            "file_path_query_rejected": get(base + f"/datasets/{dataset_id}/files/{file_id}?path=/etc/passwd"),
            "file_limit_over_max": get(base + f"/datasets/{dataset_id}/files/{file_id}?offset=0&limit=101"),
            "file_cross_project": get(f"/api/v1/projects/{other}/datasets/{dataset_id}/files/{file_id}"),
            "list": get(base + "/datasets?studio=true"),
            "preview_clean_csv": csv_preview,
            "commit_clean_csv": committed_csv,
            "preview_missing_path": post(base + "/imports/preview", {
                "kind": "dataset", "source": str(root / "missing.jsonl"), "role": "FIT"}),
            "commit_forged_digest": post(base + "/imports/commit", {
                "kind": "dataset", "preview_digest": "0" * 64, "request_key": "forged"}),
        }
        assert fixture["detail_current"]["body"]["current_revision"] == 2, fixture["detail_current"]["body"]["current_revision"]
        assert fixture["detail_current"]["body"]["revision"] == 2
        assert fixture["detail_r1_pinned"]["body"]["revision"] == 1
        assert fixture["detail_r1_pinned"]["body"]["data_admission"] == "BLOCKED"
        assert len(fixture["detail_r1_pinned"]["body"]["usage_history"]) == 1
        assert len(fixture["detail_r1_pinned"]["body"]["repair_history"]) == 1
        assert fixture["file_r1_offset4_limit2_last"]["body"]["has_more"] is False
        assert fixture["file_r1_offset4_limit2_last"]["body"]["next_offset"] is None
        assert fixture["file_r1_offset4_limit2_last"]["body"]["items"][-1]["valid"] is False
        assert fixture["file_r2_offset4_limit2_last"]["body"]["total"] == 6
        assert fixture["file_r2_offset4_limit2_last"]["body"]["items"][-1]["valid"] is True
        assert fixture["file_r1_unpinned_after_newer_revision"]["status"] == 404
        assert fixture["detail_missing_revision"]["status"] == 404
        assert fixture["file_r1_wrong_revision_pin"]["status"] == 404
        assert fixture["file_path_query_rejected"]["status"] == 400
        assert fixture["file_limit_over_max"]["status"] == 400
        assert fixture["file_cross_project"]["status"] == 404
        assert fixture["preview_missing_path"]["status"] == 400
        assert fixture["commit_forged_digest"]["status"] == 400
    FIXTURE_PATH.write_text(json.dumps(fixture, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE_PATH} ({FIXTURE_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
