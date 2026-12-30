# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a Structor job writes for its page while it runs (structor_view.py): the preview volumes, the peaks, the links,
the chains, the facts and the stage list, on a small synthetic map and without a GPU."""
import json
import os
import zlib

import numpy as np
import pytest

from celeris import progress
from celeris import structor_view as sv


class FakeJob:
    name = "007_structor_test"

    def __init__(self, root):
        self.root = str(root)

    def file(self, *parts):
        p = os.path.join(self.root, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p


class FakeTiles:
    """What structor_nets.Tiles shows the view: shp and the probability volume (padded, as Tiles pads it)."""

    def __init__(self, shape, prob):
        self.shp = np.array(shape)
        self.prob = np.pad(prob, [(0, 5)] * 3)


def _map(n=40):
    g = np.indices((n, n, n)).astype(np.float32)
    c = n / 2
    r = np.sqrt(((g - c) ** 2).sum(0))
    return np.exp(-(r / 8) ** 2).astype(np.float32)


def _read(job, name):
    with open(os.path.join(job.root, sv.VIEW_DIR, name), "rb") as f:
        return f.read()


def _view(job):
    return json.loads(_read(job, sv.VIEW_FILE))


def _cands(n=300, seed=0, box=40.0):
    rng = np.random.default_rng(seed)
    return dict(ca=rng.uniform(2, box - 2, (n, 3)), score=rng.uniform(0.05, 1.0, n).astype(np.float32))


@pytest.fixture
def view(tmp_path):
    job = FakeJob(tmp_path)
    v = sv.StageView(job, log=lambda *a: None)
    yield job, v
    v.broken = True


def test_preview_shapes_and_grey_levels():
    assert sv.view_shape((300, 300, 300)) == (128, 128, 128)
    assert sv.view_shape((64, 80, 96)) == (64, 80, 96)             # a small map keeps its voxels
    assert sv.view_shape((256, 128, 128)) == (128, 64, 64)
    v = np.linspace(-1, 3, 1000).reshape(10, 10, 10)
    g = sv.grey(v)
    assert g.dtype == np.uint8 and g.min() == 0 and g.max() == 255
    assert sv.grey(np.zeros((4, 4, 4))).max() == 0                  # no range: no division by zero
    a = np.zeros((8, 8, 8), np.float32)
    a[3, 3, 3] = 1.0
    assert sv.pool(a, (4, 4, 4), "max").max() == 1.0 and abs(sv.pool(a, (4, 4, 4), "avg").max() - 1 / 8) < 1e-6


def test_pooling_a_view_of_a_padded_volume_gives_the_volumes_values():
    """The detector's probability is a view of its padded volume (not contiguous): pooled without a copy, with the values
    a copy gives, and a preview of the volume's own shape is an array of its own."""
    rng = np.random.default_rng(1)
    big = rng.random((50, 44, 47), dtype=np.float32)
    p = big[:40, :40, :40]
    assert not p.flags["C_CONTIGUOUS"]
    for mode in ("max", "avg"):
        assert np.array_equal(sv.pool(p, (16, 16, 16), mode), sv.pool(p.copy(), (16, 16, 16), mode))
    same = sv.pool(p, (40, 40, 40), "max")
    assert np.array_equal(same, p) and same.flags["C_CONTIGUOUS"] and not np.shares_memory(same, big)


def test_peaks_are_capped_at_the_highest_scores():
    c = _cands(500)
    xyz, sc, total = sv.cloud_arrays(c["ca"], c["score"], limit=100)
    assert total == 500 and len(sc) == 100 and xyz.shape == (100, 3) and xyz.dtype == np.float32
    assert sc.min() >= np.sort(c["score"])[-100] * 255 - 1          # the 100 highest
    h = sv.histogram(c["score"], 0.05)
    assert sum(h["counts"]) == 500 and h["edges"][0] == 0.05 and h["edges"][-1] == 1.0 and len(h["counts"]) == 20


def test_a_pair_linked_both_ways_is_one_edge_at_the_larger_probability():
    pos = np.array([[0, 0, 0], [3.8, 0, 0], [7.6, 0, 0]], float)
    e = np.array([[0, 1], [1, 0], [1, 2]])
    p = np.array([0.4, 0.9, 0.7])
    pts, pr, total = sv.edge_arrays(pos, e, p)
    assert total == 2 and len(pr) == 2
    by_end = {tuple(np.round((r[:3] + r[3:]).astype(float), 1)): int(q) for r, q in zip(pts, pr)}
    assert by_end[(3.8, 0.0, 0.0)] == round(0.9 * 255) and by_end[(11.4, 0.0, 0.0)] == round(0.7 * 255)
    pts, pr, total = sv.edge_arrays(pos, e, p, limit=1)
    assert total == 2 and len(pr) == 1 and pr[0] == round(0.9 * 255)  # the most probable kept
    assert sv.edge_arrays(pos, np.zeros((0, 2)), np.zeros(0))[2] == 0


def test_stage2_edges_read_the_networks_heads():
    # three nodes in a chain 0 -> 1 -> 2, each edge listed forward and back (sorted by src, dst as stage 2 lists them)
    src = np.array([0, 1, 1, 2])
    dst = np.array([1, 0, 2, 1])
    ls = np.log(np.array([0.9, 0.1, 0.8, 0.1]))
    lp = np.log(np.array([0.1, 0.9, 0.1, 0.8]))
    r = dict(pos=np.arange(9, dtype=float).reshape(3, 3), src=src, dst=dst, ls=ls, lp=lp)
    pos, e, p = sv.stage2_edges(r, np.array([0, 1, 2]))
    assert pos.shape == (3, 3) and len(e) == 4
    i = [tuple(x) for x in e].index((0, 1))
    assert abs(p[i] - 0.9 * 0.9) < 1e-6                              # p_succ(0 -> 1) x p_pred(1 <- 0)
    pos, e, p = sv.stage2_edges(r, np.array([0, 1]))                 # node 2 dropped: its edges go
    assert {tuple(x) for x in e} == {(0, 1), (1, 0)}


def test_covered_share_counts_dense_voxels_near_a_c_alpha():
    v = np.zeros((32, 32, 32), np.float32)
    v[10:22, 10:22, 10:22] = 1.0
    vox = (1.0, 1.0, 1.0)
    near = np.array([[16.0, 16.0, 16.0]])
    assert sv.covered_share(v, near, vox, a=4.0) < 0.2                # one C-alpha in the middle covers a ball of 4 A
    assert sv.covered_share(v, near, vox, a=20.0) == 1.0
    assert sv.covered_share(v, np.zeros((0, 3)), vox) is None and sv.covered_share(np.zeros((8, 8, 8)), near, vox) is None


def test_the_view_of_a_run_stage_by_stage(view):
    job, v = view
    items = [("load", "Map and weights"), ("detect", "Find C-alphas"), ("trace", "Trace and thread")]
    v.declare(items)
    assert [s["state"] for s in _view(job)["stages"]] == ["waiting"] * 3
    off = progress.on_stage(v.stage)
    try:
        progress.begin(os.path.join(job.root, "progress.json"))
        progress.stages(items)
        progress.stage("load")
        vol = _map()
        v.frame(vol, 1.5, (0, 0, 0), 4.0, "sequence-free", "test device")
        d = _view(job)
        assert d["current"] == "load" and d["stages"][0]["state"] == "running" and d["running"] and d["map"]["view"] == [40, 40, 40]
        assert dict(d["facts"]["load"])["Device"] == "test device"
        progress.stage("detect")
        d = _view(job)
        assert d["stages"][0]["state"] == "done" and d["stages"][0]["seconds"] is not None and d["stages"][1]["state"] == "running"
        # the detector starts: the map is there at once, the probability fills in as tiles finish
        v.detect_begin("as given", vol, (1.5, 1.5, 1.5))
        d = _view(job)
        assert d["slices"]["map_rev"] == v._base + 1 and d["slices"]["prob_rev"] == v._base + 1 and d["slices"]["partial"]
        m = np.frombuffer(zlib.decompress(_read(job, "map.u8z")), np.uint8).reshape(40, 40, 40)
        assert m[20, 20, 20] == 255 and m[0, 0, 0] == 0                # the sphere's centre is the brightest
        prob = np.zeros((40, 40, 40), np.float32)
        prob[18:22, 18:22, 18:22] = 0.9
        t = FakeTiles((40, 40, 40), prob)
        v._last_tick = 0.0
        v.detect_tick(t, 3, 10)
        d = _view(job)
        assert d["slices"]["tiles"] == [3, 10] and d["slices"]["prob_rev"] == v._base + 2 and "tile 3 of 10" in d["activity"]
        p = np.frombuffer(zlib.decompress(_read(job, "prob.u8z")), np.uint8).reshape(40, 40, 40)
        assert p[20, 20, 20] >= 229 and p[0, 0, 0] == 0
        v.detect_tick(t, 4, 10)                                        # within TICK_S: the volume is not written again
        assert _view(job)["slices"]["prob_rev"] == v._base + 2
        c = _cands(300)
        v.detected("as given", c, t, 0.05, 0.1, 2.5, dict(tiles=10, tiles_skipped=2))
        d = _view(job)
        assert d["cloud"]["n"] == 300 and d["cloud"]["n_total"] == 300 and d["slices"]["partial"] is False
        assert d["hist"]["counts"] and sum(d["hist"]["counts"]) == 300
        rows = dict(d["facts"]["detect"])
        assert rows["C-alpha candidates"] == "300" and rows["Detector tiles run"] == "8 of 10" and rows["Time"] == "2.5 s"
        assert [a for a, _ in d["counts"]] == ["score >= 0.05", "score >= 0.1", "score >= 0.5", "score >= 0.9"]
        raw = zlib.decompress(_read(job, "cloud.f32z"))
        assert len(raw) == 300 * 12 + 300
        # the linker's graph, then the traced chains
        pos = np.asarray(c["ca"], np.float32)
        e = np.array([[i, i + 1] for i in range(99)])
        v.edges(pos, e, np.linspace(0.1, 1, 99), 100)
        d = _view(job)
        assert d["graph"]["n"] == 99 and len(zlib.decompress(_read(job, "graph.f32z"))) == 99 * 25
        progress.stage("trace")
        pieces = [list(range(0, 40)), list(range(40, 60))]
        chains = np.array(["A"] * 40 + ["B"] * 20 + ["Z"] * 10, dtype=object)
        stats = dict(fragments=3, fragments_kept=2, fragments_pruned=1, residues_pruned=10, residues=60, chains=2,
                     residues_placed=50, residues_guessed=0, copies_found={"x": 2}, seconds=dict(link=1.0, register=0.5))
        v.traced(pieces, pos, chains, [list(range(60, 70))], stats, {"x": "A" * 25})
        d = _view(job)
        assert d["chains"]["pieces"] == 2 and d["chains"]["pruned"] == 1 and d["chains"]["ids"] == ["A", "B", ""]
        assert d["chains"]["residues"] == 60 and d["chains"]["longest"] == 40
        raw = zlib.decompress(_read(job, "chains.f32z"))
        n = int(np.frombuffer(raw[:4], np.uint32)[0])
        starts = np.frombuffer(raw[4:4 + 4 * (n + 1)], np.uint32)
        assert n == 3 and list(starts) == [0, 40, 60, 70]
        assert len(raw) == 4 + 4 * (n + 1) + 70 * 12
        rows = dict(d["facts"]["trace"])
        assert rows["Chains"] == "2" and rows["Residues traced"] == "60" and rows["Longest fragment"] == "40 residues"
        assert "50 residues placed" in rows["Sequence register"] and "x 2" in rows["Sequence register"]
        assert "Candidate links" in rows and "Fragments" in rows
        # a model written: its numbers
        from celeris.structor_trace import ca_model
        m = ca_model([list(range(10))], pos, np.array(["ALA"] * 70, dtype=object), np.array(["A"] * 70, dtype=object), np.arange(70))
        v.model("built", m)
        assert dict(_view(job)["facts"]["backbone"])["Residues"] == "10"
        v.end()
        d = _view(job)
        assert not d["running"] and [s["state"] for s in d["stages"]] == ["done", "done", "done"] and d["stages"][2]["seconds"] is not None
        assert d["map"]["hand"] == "as given"
    finally:
        off()
        progress.end()


def test_the_hand_chosen_shows_its_search(view):
    job, v = view
    v.declare([("detect", "Find C-alphas")])
    vol = _map()
    v.frame(vol, 1.5, (0, 0, 0), 4.0, "m", "")
    t = FakeTiles((40, 40, 40), np.zeros((40, 40, 40), np.float32))
    for tag in ("as given", "mirrored"):
        v.detect_begin(tag, vol if tag == "as given" else vol[::-1].copy(), (1.5,) * 3)
        v.detected(tag, _cands(50, seed=len(tag)), t, 0.05, 0.1, 1.0, {})
    assert _view(job)["slices"]["searched"] == "mirrored"             # the last pass is shown while the search runs
    v.hand(dict(hand="as given", why="right-handed helices"))
    d = _view(job)
    assert d["slices"]["searched"] == "as given" and d["map"]["hand"] == "as given"
    assert dict(d["facts"]["detect"])["Hand"] == "as given (right-handed helices)"
    assert d["cloud"]["n_total"] == 50


def test_a_hand_given_by_the_user_names_the_map_shown(view):
    """With the setting hand = mirrored (or a start model's hand) there is no hand search: the job mirrors the map and
    runs one detector pass without a tag. The view named that pass "as given", so the slices said "Map shown: as given"
    over the mirror image while the 3D view's note said the mirror image."""
    job, v = view
    v.declare([("detect", "Find C-alphas")])
    vol = _map()
    v.frame(vol, 1.5, (0, 0, 0), 4.0, "m", "")
    v.hand(dict(hand="mirrored", why="chosen (setting hand)"))
    v.detect_begin("", vol[::-1].copy(), (1.5,) * 3)
    assert _view(job)["slices"]["searched"] == "mirrored"
    v.detected("", _cands(50), FakeTiles((40, 40, 40), np.zeros((40, 40, 40), np.float32)), 0.05, 0.1, 1.0, {})
    d = _view(job)
    assert d["slices"]["searched"] == "mirrored" and d["map"]["hand"] == "mirrored"
    job2 = FakeJob(os.path.join(job.root, "second"))
    w = sv.StageView(job2, log=lambda *a: None)
    w.frame(vol, 1.5, (0, 0, 0), 4.0, "m", "")
    w.hand(dict(hand="as given", why="chosen (setting hand)"))
    w.detect_begin("", vol, (1.5,) * 3)
    assert _view(job2)["slices"]["searched"] == "as given"
    w.broken = True


def test_a_search_of_the_mirror_image_without_a_hand_test_says_so(view):
    # hand "mirrored" by the setting or from a start model: no hand test ran, the one detector pass (no tag) reads the
    # mirror image, and the page's "Map shown" must say that, not "as given"
    job, v = view
    vol = _map()
    v.frame(vol, 1.0, (0, 0, 0), 3.0, "sequence-free", "CPU")
    v.hand(dict(hand="mirrored", why="chosen (setting hand)"))
    v.detect_begin("", vol[::-1], (1.0, 1.0, 1.0))
    assert _view(job)["slices"]["searched"] == "mirrored"
    v.detected("", _cands(), FakeTiles(vol.shape, np.zeros(vol.shape, np.float32)), 0.05, None, 1.0, {})
    d = _view(job)
    assert d["slices"]["searched"] == "mirrored" and not v.broken
    assert ["Map searched", "mirrored"] in d["facts"]["detect"]
    job2 = FakeJob(os.path.join(job.root, "given"))                 # as given: unchanged
    w = sv.StageView(job2, log=lambda *a: None)
    w.frame(vol, 1.0, (0, 0, 0), 3.0, "sequence-free", "CPU")
    w.hand(dict(hand="as given", why="chosen (setting hand)"))
    w.detect_begin("", vol, (1.0, 1.0, 1.0))
    assert _view(job2)["slices"]["searched"] == "as given"
    w.detected("", _cands(), None, 0.05, None, 1.0, {})
    assert not any(r[0] == "Map searched" for r in _view(job2)["facts"]["detect"]) and not w.broken


def test_a_failure_stops_the_view_not_the_job(view):
    job, v = view
    logged = []
    v.log = logged.append
    v.detect_tick(None, 1, 2, force=True)                              # a bad argument: the view stops once, says so
    assert v.broken and len(logged) == 1 and "live view stopped" in logged[0]
    v.note("more")                                                     # (nothing raises afterwards)
    v.stage("detect")
    assert len(logged) == 1


def test_a_failed_job_marks_its_running_stage(view):
    job, v = view
    v.declare([("load", "Map"), ("detect", "Find")])
    v.stage("load")
    v.stage("detect")
    v.end(failed=True)
    d = _view(job)
    assert d["failed"] and [s["state"] for s in d["stages"]] == ["done", "failed"]
    v2 = sv.StageView(FakeJob(os.path.join(job.root, "second")), log=lambda *a: None)
    v2.declare([("a", "A"), ("b", "B")])
    v2.end()
    assert [s["state"] for s in v2.d["stages"]] == ["not run", "not run"]       # (never started)


def test_progress_listeners_never_raise_into_the_job(tmp_path):
    seen = []
    off = progress.on_stage(lambda k: seen.append(k))
    bad = progress.on_stage(lambda k: 1 / 0)
    try:
        progress.begin(str(tmp_path / "p.json"))
        progress.stage("a")
        progress.stage("b")
    finally:
        off()
        bad()
        progress.end()
    assert seen == ["a", "b"]
    progress.stage("c")                                                # (removed: nothing is called, nothing raises)
    assert seen == ["a", "b"]


def test_the_active_view_is_per_run(tmp_path):
    job = FakeJob(tmp_path)
    assert sv.active() is None
    v = sv.start(job, log=lambda *a: None)
    try:
        assert sv.active() is v
    finally:
        sv.finish()
    assert sv.active() is None and not _view(job)["running"]


def test_file_sizes_of_a_large_map_stay_small(view):
    """A 300 voxel map with 60,000 peaks and 120,000 links: the files the page fetches (the numbers go in the records)."""
    job, v = view
    v.declare([("detect", "Find C-alphas")])
    vol = np.zeros((300, 300, 300), np.float16)
    vol[100:200, 100:200, 100:200] = 1
    v.frame(vol.astype(np.float32), 1.0, (0, 0, 0), 3.0, "m", "")
    v.detect_begin("as given", vol.astype(np.float32), (1.0,) * 3)
    big = _cands(90_000, box=300.0)
    t = FakeTiles((300, 300, 300), np.zeros((300, 300, 300), np.float32))
    v.detected("as given", big, t, 0.05, 0.1, 1.0, {})
    d = _view(job)
    assert d["cloud"]["n"] == sv.MAX_POINTS and d["cloud"]["n_total"] == 90_000 and d["map"]["view"] == [128, 128, 128]
    pos = np.asarray(big["ca"], np.float32)
    e = np.random.default_rng(1).integers(0, 90_000, (200_000, 2))
    v.edges(pos, e, np.random.default_rng(2).uniform(0, 1, 200_000), 90_000)
    assert _view(job)["graph"]["n"] == sv.MAX_EDGES
    sizes = {f: os.path.getsize(os.path.join(job.root, sv.VIEW_DIR, f)) for f in os.listdir(os.path.join(job.root, sv.VIEW_DIR))}
    assert sizes["view.json"] < 6_000 and sizes["cloud.f32z"] < 800_000 and sizes["graph.f32z"] < 3_100_000 and sizes["map.u8z"] < 2_200_000


def test_a_broken_view_still_lets_go_of_the_listener_and_odd_summaries_do_not_raise(tmp_path):
    job = FakeJob(tmp_path)
    v = sv.start(job, log=lambda *a: None)
    v.declare([("refine", "Refine")])
    v.facts_of("refine", "refine", {"final": "not a dict", "residues": "x"})      # a surprise in a summary: the view stops
    assert v.broken
    sv.finish()
    assert v._unlisten is None and sv.active() is None
    progress.stage("anything")                                                 # (no listener left to call)


def test_the_hand_test_graph_is_not_drawn(view):
    job, v = view
    v.mute = True
    v.edges(np.zeros((2, 3), np.float32), np.array([[0, 1]]), np.array([0.9]), 2)
    assert _view(job)["graph"] is None
    v.mute = False
    v.edges(np.zeros((2, 3), np.float32), np.array([[0, 1]]), np.array([0.9]), 2)
    assert _view(job)["graph"]["n"] == 1


def test_stage_facts_count_residues_of_multi_character_chains_apart(view):
    """The view's Residues fact joined chain and number without a separator: chain A residue 11 and chain A1 residue 1
    were one residue."""
    from celeris import modelval as mv
    job, v = view
    m = mv._model([((float(k), 0.0, 0.0), "C", 30.0, 1.0, "CA", "ALA", c, r, False, "")
                   for k, (c, r) in enumerate([("A", "11"), ("A1", "1"), ("A", "12")])])
    v.model("built", m)
    facts = dict(map(tuple, v.d["facts"]["backbone"]))
    assert facts["Residues"] == "3" and facts["Chains"] == "2"
