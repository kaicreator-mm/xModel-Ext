"""Offline validation of planning artifacts only. No network or worker."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    return (root / name).read_text(encoding="utf-8")


def check_graph(nodes, start, end):
    ids = [n["id"] for n in nodes]
    assert len(ids) == len(set(ids))
    edges = {n["id"]: set(n["depends_on"]) for n in nodes}
    assert all(len(n["depends_on"]) == len(edges[n["id"]]) for n in nodes)
    available, waves = set(), []
    while len(available) < len(ids):
        batch = [i for i in ids if i not in available and edges[i] <= available]
        assert batch, "missing dependency or cycle"
        waves.append(batch)
        available.update(batch)
    assert set(waves[0]) == set(start)
    assert available - set().union(*edges.values()) == set(end)
    return waves, sum(map(len, edges.values()))


def main():
    dag = json.loads(read("dag.json"))
    nodes = dag["nodes"]
    assert len(nodes) == 34 and set(range(1, 11)) == {n["group"] for n in nodes}
    waves, count = check_graph(nodes, ["01A"], ["10C"])
    assert waves == dag["waves"] and count == 69 and dag["autostart"] is False
    l3 = read("L3.md")
    assert l3.count("\n## ") == len(nodes)
    for n in nodes:
        assert n["review"] in ("recommended", "required")
        assert n["paths"] and n["resource"] and int(n["id"][:2]) == n["group"]
        card = l3.split("## " + n["id"] + " " + n["title"] + "\n")[1].split("\n## ")[0]
        assert all(n[k] and n[k] in card for k in ("tests", "contract", "implementation", "failure", "evidence"))
        assert all(s in card for s in n["paths"] + n["depends_on"])
    r = json.loads(read("r41.json"))
    assert len(r["nodes"]) == 12 and not r["autostart"] and not r["training_admitted"]
    check_graph(r["nodes"], ["A1", "B1"], ["A2", "E2"])
    by_id = {n["id"]: n for n in r["nodes"]}
    for join, parent in (("C_select", "C50"), ("E1", "D2")):
        assert parent in by_id[join]["depends_on"]
        assert by_id[join]["join"] == "success_or_explicit_policy_skip"
    assert [x["min_per_direction"] for x in r["cases"]] == [799, 800, 1599, 1600]
    for case in r["cases"]:
        k = case["min_per_direction"]
        assert [a["id"] for a in r["arms"] if k >= a["min_mobile_rows_per_direction"]] == case["arms"]
    for arm in r["arms"]:
        draws = arm["mobile_draws_per_direction"]
        assert draws <= 2 * arm["min_mobile_rows_per_direction"]
        assert draws + arm["history_draws_per_direction"] == 6400
        assert draws * 100 == 6400 * arm["mobile_percent"]
    assert r["settings"]["seed"] == 0
    assert r["settings"]["steps"] * r["settings"]["per_direction_per_step"] == 6400
    print("PASS 34 tasks, 69 edges, 10 groups, 34 L3 cards, 12 R41 nodes, 4 boundaries, 2 joins")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
