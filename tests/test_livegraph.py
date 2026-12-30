# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Live node graph (livegraph.py): nodes are the session's stage rows, edges the data between stages, positions
kept in live.json. CPU only, instant."""
import math

import pytest

from celeris import livegraph as G
from celeris import livesession as L
from celeris.project import Project


def _rows(route="classical"):
    stages = L.TEMPLATE_STAGES if route == "template" else L.STAGES
    return [dict(stage=k, name=L.NAMES[k], state="stopped", job=None, done=None) for k in stages]


def test_every_stage_of_a_route_is_a_node_and_the_chain_is_connected():
    for route, stages in (("classical", L.STAGES), ("template", L.TEMPLATE_STAGES)):
        g = G.build(_rows(route), route)
        assert [n["id"] for n in g["nodes"]] == list(stages)
        ids = {n["id"] for n in g["nodes"]}
        assert all(e["source"] in ids and e["target"] in ids for e in g["edges"])
        # one chain: every node but the first has one edge in, every node but the last one out
        assert sorted(e["target"] for e in g["edges"]) == sorted(stages[1:])
        assert sorted(e["source"] for e in g["edges"]) == sorted(stages[:-1])


def test_nodes_do_not_overlap_in_the_default_layout():
    for route in ("classical", "template"):
        n = G.build(_rows(route), route)["nodes"]
        for i, a in enumerate(n):
            for b in n[i + 1:]:
                assert a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"] or a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"], (a["id"], b["id"])


def test_the_stage_row_numbers_are_the_nodes_and_flow_the_edges():
    rows = _rows()
    for r in rows:
        if r["stage"] == "pick":
            r.update(state="running", job="Pick 004", done=812, unit="micrographs", stall="queued for 6 min")
    g = G.build(rows, "classical")
    pick = next(n for n in g["nodes"] if n["id"] == "pick")
    assert (pick["state"], pick["job"], pick["done"], pick["unit"]) == ("running", "Pick 004", 812, "micrographs")
    e = next(e for e in g["edges"] if e["id"] == "pick>extract")
    assert e["flow"] == 812 and e["warn"] is True            # a stalled stage turns its edges to the warning colour
    assert next(e for e in g["edges"] if e["id"] == "import>motion")["flow"] is None


def test_saved_positions_replace_the_defaults_only_for_their_nodes():
    base = {n["id"]: (n["x"], n["y"]) for n in G.build(_rows())["nodes"]}
    moved = {n["id"]: n for n in G.build(_rows(), "classical", {"pick": [5.0, 7.0]})["nodes"]}
    assert (moved["pick"]["x"], moved["pick"]["y"]) == (5.0, 7.0) and moved["pick"]["moved"] is True
    assert (moved["extract"]["x"], moved["extract"]["y"]) == base["extract"] and moved["extract"]["moved"] is False


@pytest.mark.parametrize("bad", [{"nope": [1, 2]}, {"pick": [1]}, {"pick": "ab"}, {"pick": [math.nan, 0]},
                                 {"pick": [0, math.inf]}, {"pick": [1e9, 0]}, {"pick": [None, 0]}])
def test_bad_positions_are_refused(bad):
    with pytest.raises(ValueError):
        G.clean_positions(bad)


def test_positions_are_kept_in_live_json_merged_and_reset(tmp_path):
    p = Project(str(tmp_path / "prj"))
    assert G.set_positions(p, {"pick": [10, 20]}) == {"pick": [10.0, 20.0]}
    assert G.set_positions(p, {"extract": [30.5, 40]}) == {"pick": [10.0, 20.0], "extract": [30.5, 40.0]}
    assert G.positions(L.load(p)) == {"pick": [10.0, 20.0], "extract": [30.5, 40.0]}
    st = L.status(p)
    pick = next(n for n in st["graph"]["nodes"] if n["id"] == "pick")
    assert (pick["x"], pick["y"], pick["moved"]) == (10.0, 20.0, True)
    assert G.set_positions(p, None, reset=True) == {} and G.positions(L.load(p)) == {}


def test_a_move_changes_no_stage(tmp_path):
    """Positions are cosmetic: no stage state, job or option differs after a move."""
    p = Project(str(tmp_path / "prj"))
    before = {k: (s["state"], s["job"], s["options"]) for k, s in L.load(p)["stages"].items()}
    G.set_positions(p, {k: [i * 10, i * 5] for i, k in enumerate(L.STAGES)})
    after = {k: (s["state"], s["job"], s["options"]) for k, s in L.load(p)["stages"].items()}
    assert before == after


def test_the_graph_is_the_status_rows_and_the_route_posts_positions(tmp_path):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p = Project(str(tmp_path / "prj"))
    c = TestClient(create(str(tmp_path / "web"), project_dir=p.root))
    d = c.get("/api/project/session").json()
    assert [n["id"] for n in d["graph"]["nodes"]] == [s["stage"] for s in d["stages"]]
    assert {n["id"]: n["state"] for n in d["graph"]["nodes"]} == {s["stage"]: s["state"] for s in d["stages"]}
    r = c.post("/api/project/session/graph", json={"pos": {"refine": [111, 222]}})
    assert r.status_code == 200
    assert next(n for n in r.json()["graph"]["nodes"] if n["id"] == "refine")["x"] == 111.0
    assert c.post("/api/project/session/graph", json={"pos": {"nope": [1, 2]}}).status_code == 400
    assert c.post("/api/project/session/graph", json={"reset": True}).status_code == 200
    d = c.get("/api/project/session").json()
    assert not any(n["moved"] for n in d["graph"]["nodes"])
