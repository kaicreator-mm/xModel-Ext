import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(HERE))

import handlers_r49 as H49  # noqa: E402
from test_r49_joint import SEEDS, make_dev_rows, make_lock, make_paths, make_run  # noqa: E402


def _zero_new_ids(run):
    rows = []
    for line in Path(run["outputs_path"]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row["new_ids"] = 0
        row["new_token_ids"] = []
        rows.append(row)
    Path(run["outputs_path"]).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_zero_generated_new_tokens_cannot_pass_expansion_shortlist(tmp_path):
    paths = make_paths(tmp_path)
    dev = make_dev_rows(12)
    lock = make_lock(paths, dev_rows=dev)
    ctrl = {s: make_run(tmp_path / "ctrl", "ntp_mean", s, dev, lock) for s in SEEDS}
    cand = {s: make_run(tmp_path / "cand", "td_candidate", s, dev, lock, z_diff=0.05, n_new=1024)
            for s in SEEDS}
    for run in cand.values():
        _zero_new_ids(run)
    result = H49.evaluate_candidate_shortlist(cand, ctrl, dev, lock,
                                              candidate_id="td:zero", kind="td_recipe")
    assert result["status"] == "NEGATIVE"
    assert result["functional_expansion"]["effective"] is False
    assert "new_token_functional_generation" in result["failed_criteria"]
    assert result["seed47_passed"] is False


def test_every_expanded_seed_must_have_real_target_generation():
    runs = {
        47: {"n_new": 256, "outputs": [{"direction": "zh-my", "new_ids": 1}]},
        83: {"n_new": 256, "outputs": [{"direction": "zh-my", "new_ids": 0, "new_token_ids": []}]},
        131: {"n_new": 256, "outputs": [{"direction": "zh-my", "new_ids": 2}]},
    }
    report = H49._output_expansion_functionality(runs)
    assert report["expanded"] is True
    assert report["effective"] is False
    assert report["per_seed"]["83"]["known"] is True
    assert report["per_seed"]["83"]["generated_new_tokens"] == 0
