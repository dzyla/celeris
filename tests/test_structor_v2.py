# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.


import numpy as np
import pytest
import torch

from celeris import modelval as mv


def graph():
    n = 6
    a, b = np.where(~np.eye(n, dtype=bool))
    xyz = np.column_stack((np.arange(n) * 3.8, np.zeros((n, 2))))
    # Only the first three candidates have W2 links. The rest need path evidence.
    return {
        "pos": xyz,
        "n": xyz - [1.2, 0.5, 0],
        "c": xyz + [1.2, 0.5, 0],
        "order": np.arange(n),
        "keep": np.full(n, 0.85),
        "src": a,
        "dst": b,
        "ls": np.where((b == a + 1) & (a < 2), -0.1, -10.0),
        "lp": np.where((b == a - 1) & (b < 2), -0.1, -10.0),
        "lns": np.full(n, -1.0),
        "lnp": np.full(n, -1.0),
        "aa": np.full((n, 21), 1 / 21),
    }


def test_backbone_placeholders_cif_origin_breaks_and_confidence(tmp_path):
    from celeris import structor_v2 as v

    r = graph()
    frags = v.decode(r)
    assert frags == [[0, 1, 2]]
    for name in ("GLY", "ALA"):
        m = v.ca_trace(r, frags, name, [10.0, -7.0, 8.0])
        path = str(tmp_path / "trace.cif")
        mv.write_cif(path, m)
        x = mv.read_cif(path)
        assert list(x.resname) == [name] * 3 and list(x.name) == ["CA"] * 3
        np.testing.assert_allclose(x.xyz, [[10.0, -7.0, 8.0], [13.8, -7.0, 8.0], [17.6, -7.0, 8.0]])
        np.testing.assert_allclose(x.b, 85.0)
    with pytest.raises(ValueError):
        v.ca_trace(r, frags, "TRP")
    r["pos"][1, 2] = 6.0
    assert v.w2_paths(r) == [[0, 1, 2]]
    assert v.decode(r) == v.w2_paths(r)
    assert v.decode(r, strict=True) == []
    assert v.decode({"order": np.zeros(0, int), "keep": np.zeros(0)}) == []


def test_triplets_cover_both_directions_and_respect_breaks():
    from celeris import structor_v2 as v

    r = graph()
    tri = v.triples(r, np.arange(6))
    assert {tuple(sorted(t)) for t in tri} == {(0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5)}
    features = v.features(r, tri)
    net = v.PathNet()
    scores = net(features)
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(net(v.features(r, tri[:, ::-1])), scores[:, [0, 2, 1]])
    scores.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    for key in ("pos", "n", "c"):
        r[key] = r[key][:, [1, 2, 0]] + 12.0
    torch.testing.assert_close(features, v.features(r, tri))
    r["pos"][1, 2] += 6
    assert not np.isin(1, v.triples(r, np.arange(6)))
    assert v.triples(r, np.arange(2)).shape == (0, 3)


def test_recovery_keeps_existing_trace_and_abstains_on_weak_or_conflicting_paths():
    from celeris import structor_v2 as v

    r = graph()
    tri = np.array([[2, 3, 4], [3, 4, 5], [5, 4, 3]])
    scores = np.array([[0.01, 0.98, 0.01], [0.02, 0.01, 0.97], [0.15, 0.85, 0.0]])
    original = [[0, 1, 2]]
    assert v.recover(r["pos"], original, tri, scores, 0.9) == [[0, 1, 2], [5, 4, 3]]
    assert v.recover(r["pos"], original, tri, scores, 0.99) == original
    assert original == [[0, 1, 2]]


def test_backbone_map_preserves_grid_across_odd_edges_and_tile_boundaries():
    from celeris import structor_field as field

    class Sample(torch.nn.Module):
        def forward(self, x):
            return x[:, :, ::2, ::2, ::2]

    vol = np.random.default_rng(42).normal(size=(39, 75, 28)).astype("f")
    result = field.occupancy(vol, Sample(), "cpu")
    np.testing.assert_allclose(result, torch.from_numpy(vol[::2, ::2, ::2]).sigmoid().numpy(), atol=1e-6)


def test_batched_field_preserves_tangents_at_tile_boundaries():
    from celeris import structor_field as field

    class Channels(torch.nn.Module):
        def forward(self, x):
            return x[:, :, ::2, ::2, ::2] + torch.arange(7)[None, :, None, None, None]

    vol = np.random.default_rng(5).normal(size=(65, 39, 11)).astype("f")
    net = Channels()
    y = field.predict(vol, net, "cpu", batch_size=4, tangent=True)
    assert y.shape == (7, 33, 20, 6)
    np.testing.assert_allclose(y[0], field.occupancy(vol, net, "cpu"), atol=1e-6)
    for k in range(1, 7):
        np.testing.assert_allclose(y[k], k + vol[::2, ::2, ::2])
    with pytest.raises(ValueError):
        field.predict(vol, net, "cpu", batch_size=0)


def test_extend_requires_agreement_on_two_bonded_sites_and_preserves_w2():
    from celeris import structor_v2 as v

    r = graph()
    original = [[0, 1, 2]]
    tri = np.array([[1, 2, 3], [4, 3, 2], [5, 4, 3]])
    prob = np.array([[0.01, 0.98, 0.01], [0.02, 0.01, 0.97], [0.03, 0.96, 0.01]])
    out = v.recover(r["pos"], original, tri, prob, 0.9, extend=True)
    assert out == [[0, 1, 2, 3, 4]]
    assert original == [[0, 1, 2]]
    # A candidate already claimed by a different chain cannot join the trace.
    two = [[0, 1, 2], [3, 4, 5]]
    assert v.recover(r["pos"], two, tri, prob, 0.9, extend=True) == two


def test_coarse_gate_leaves_sharper_or_unreported_maps_unchanged():
    from celeris import structor_v2 as v

    r = graph()
    model = v.PathNet()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    for res in (None, 4.2, 8.1):
        assert v.decode(r, model=model, resolution=res, threshold=0.3) == [[0, 1, 2]]
    out = v.decode(r, model=model, resolution=5.0, threshold=0.3)
    assert out[0] == [0, 1, 2] and sorted(out[1]) == [3, 4, 5]


def test_companion_keeps_priority_and_does_not_bridge_clashes():
    from celeris import structor_v2 as v

    primary, secondary = graph(), graph()
    secondary["ls"] = np.where(secondary["dst"] == secondary["src"] + 1, -0.1, -10.0)
    secondary["lp"] = np.where(secondary["dst"] == secondary["src"] - 1, -0.1, -10.0)
    secondary["keep"][:] = 0.6
    for res in (None, 4.99, 8.01):
        r, fs = v.combine(primary, secondary, resolution=res)
        assert r is primary and fs == [[0, 1, 2]]
    combined, fs = v.combine(primary, secondary, resolution=5.0)
    assert fs == [[0, 1, 2], [9, 10, 11]]
    np.testing.assert_allclose(combined["keep"][fs[1]], 0.6)
    assert len(primary["pos"]) == 6
    # A clash in the middle leaves just two sites on one side and three on the other.
    secondary["pos"][:, 0] -= 2 * 3.8
    primary["pos"][:2, 1] += 30
    primary["pos"][2] = [0, 0, 0]
    _, split = v.combine(primary, secondary, resolution=8.0)
    assert split == [[0, 1, 2], [9, 10, 11]]


def test_companion_does_not_score_foreign_nodes_or_require_a_primary_trace():
    from celeris import structor_v2 as v

    empty = {"pos": np.empty((0, 3)), "order": np.array([], int), "keep": np.array([])}
    primary = graph()
    r, fs = v.combine(empty, primary, resolution=6.0, model=v.PathNet())
    assert fs == [[0, 1, 2]]
    assert len(v.ca_trace(r, fs, "GLY")) == 3
    second = graph()
    second["pos"] += [11.4, 0.0, 0.0]
    r, fs = v.combine(primary, second, resolution=6.0, model=v.PathNet(), threshold=1e-6, extend=True)
    assert fs == [[0, 1, 2], [6, 7, 8]]


def test_companion_cli_writes_separate_layers(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from celeris import structor_v2 as v

    base, extra = tmp_path / "base.cif", tmp_path / "extra.cif"
    w2, b2 = graph(), graph()
    b2["pos"][:, 1] += 10
    settings = {"cut": 0.04, "u": 0.75, "thr": 0.1, "halo": 24}
    monkeypatch.setattr(
        v.structor,
        "load_weights",
        lambda path, dev: SimpleNamespace(stage2=b2 if path else w2, detector=None, settings=settings),
    )
    monkeypatch.setattr(v.maputil, "read_mrc", lambda *a, **kw: (np.zeros((3, 3, 3)), 1.0))
    monkeypatch.setattr(v.maputil, "mrc_origin", lambda *a: (1, 2, 3))
    monkeypatch.setattr(v.structor_nets, "prepare", lambda *a: (None, None))
    monkeypatch.setattr(v.structor_nets, "candidates", lambda *a: None)
    monkeypatch.setattr(v.stage, "infer", lambda model, *a, **kw: model)
    opts = [
        "--cpu-graph",
        "in.map",
        str(base),
        "--device",
        "cpu",
        "--residue",
        "GLY",
        "--resolution",
        "6",
        "--companion",
        "b2",
        "--extras",
    ]
    with pytest.raises(SystemExit):
        v.main([*opts, str(base)])
    v.main([*opts, str(extra)])
    p, q = mv.read_cif(str(base)), mv.read_cif(str(extra))
    np.testing.assert_allclose(p.xyz, w2["pos"][:3] + [1, 2, 3])
    np.testing.assert_allclose(q.xyz, b2["pos"][:3] + [1, 2, 3])
    assert not set(p.chain) & set(q.chain)
    assert list(q.resname) == ["GLY"] * 3
    with pytest.raises(SystemExit):
        v.main([*opts, str(extra)])
    base.unlink()
    extra.unlink()
    w2["keep"][:] = 0
    v.main([*opts, str(extra)])
    assert not base.exists() and len(mv.read_cif(str(extra))) == 3
    # When neither graph can link a chain, the points layer still stands on its own.
    extra.unlink()
    points = tmp_path / "points.cif"
    w2["keep"][:] = 0.8
    b2["pos"][:, 1] = 1
    for graph_data in (w2, b2):
        graph_data["ls"][:] = graph_data["lp"][:] = -10
    with pytest.raises(SystemExit):
        v.main([*opts, str(extra), "--points", str(extra)])
    v.main([*opts, str(extra), "--points", str(points)])
    assert not base.exists() and not extra.exists()
    m = mv.read_cif(str(points))
    assert len(m) == len(set(m.chain)) == 6
    np.testing.assert_allclose(m.xyz[:, 1], 2.5)
    assert set(m.resname) == {"GLY"}
    points.unlink()
    v.main([*opts, str(extra), "--points", str(points), "--point-source", "companion"])
    np.testing.assert_allclose(mv.read_cif(str(points)).xyz[:, 1], 3.0)


def test_agreed_sites_do_not_imply_a_bond_or_overlap_trace():
    from celeris import structor_v2 as v

    w, b = graph(), graph()
    b["pos"][:, 1] += 1
    b["keep"][:] = 0.6
    b["pos"][3, 1] = 1.51
    b["keep"][4] = 0.039
    # Only site 5 is supported by both networks outside the existing trace.
    sites = v.agreed_sites(w, b, w["pos"][:3])
    np.testing.assert_allclose(sites["pos"], [[19, 0.5, 0]])
    np.testing.assert_allclose(sites["keep"], [np.sqrt(0.6 * 0.85)])
    sites = v.agreed_sites(w, b, np.empty((0, 3)))
    assert len(sites["pos"]) == 4
    b["keep"][3] = 0.98
    ranked = v.point_sites(w, b, w["pos"][:3], "companion")
    assert len(ranked["pos"]) == 1
    np.testing.assert_allclose(ranked["pos"][0], b["pos"][3])
    b["keep"][:] = 0
    assert v.agreed_sites(w, b, np.empty((0, 3)))["pos"].shape == (0, 3)


def test_ranker_requires_reported_resolution_and_falls_back_to_w2(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from celeris import structor_v2 as v

    calls = []

    def load(path, dev):
        calls.append(path)
        return SimpleNamespace(stage2=object(), settings={"cut": 0.04, "u": 0.75}, info={})

    monkeypatch.setattr(v.structor, "load_weights", load)
    monkeypatch.setattr(v.maputil, "read_mrc", lambda *a, **kw: (np.zeros((3, 3, 3)), 1.0))
    monkeypatch.setattr(v.maputil, "mrc_origin", lambda *a: (0, 0, 0))
    monkeypatch.setattr(v.structor_nets, "prepare", lambda *a: (None, None))
    monkeypatch.setattr(v, "predict_graph", lambda *a: graph())
    dst = tmp_path / "sharp.cif"
    cmd = ["in.map", str(dst), "--device", "cpu", "--weights", "b2", "--ranker", "head"]
    for options in ([], ["--resolution", "6", "--paths", "p"], ["--resolution", "6", "--min-support", "2"]):
        with pytest.raises(SystemExit):
            v.main(cmd + options)
    assert not calls
    v.main(cmd + ["--resolution", "4.4"])
    assert calls == [""]
    assert len(mv.read_cif(str(dst))) == 3


def test_ranked_paths_keep_detector_indices(monkeypatch):
    from celeris import structor_backbone as backbone

    r = {"pos": np.zeros((6, 3))}
    monkeypatch.setattr(backbone, "supported", lambda *args: [[3, 0, 5], [1, 2, 4]])
    monkeypatch.setattr(backbone, "describe", lambda *args: (None, np.repeat([0, 1], 3), np.zeros((6, 427))))
    scores = np.zeros((6, 5))
    scores[:3, 2] = 5
    scores[1, 4] = 5
    monkeypatch.setattr(backbone.ctx, "infer", lambda *args: scores)
    assert backbone.ranked(r, None, None, None, 6, None, 0.75) == [[5, 0, 3]]
    monkeypatch.setattr(backbone, "supported", lambda *args: [])
    assert backbone.ranked(r, None, None, None, 6, None, 0.75) == []


def test_lowres_model_is_self_contained_and_obeys_both_boundaries(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from celeris import structor_backbone as bb
    from celeris import structor_v2 as v

    calls = []
    cuts = []

    def load(path, dev):
        calls.append(path)
        return SimpleNamespace(stage2=object(), settings={"cut": 0.04, "u": 0.75})

    def rank(*args):
        cuts.append(args[-1])
        return [[0, 1, 2]]

    monkeypatch.setattr(v.structor, "load_weights", load)
    monkeypatch.setattr(v.maputil, "read_mrc", lambda *a, **kw: (np.zeros((3, 3, 3)), 1.0))
    monkeypatch.setattr(v.maputil, "mrc_origin", lambda *a: (0, 0, 0))
    monkeypatch.setattr(v.structor_nets, "prepare", lambda *a: (None, None))
    monkeypatch.setattr(v, "predict_graph", lambda *a, **kw: (graph(), {}) if kw else graph())
    monkeypatch.setattr(bb, "load_bundle", lambda *a: (object(), 0.7))
    monkeypatch.setattr(bb, "ranked", rank)
    args = ["--device", "cpu", "--lowres-model", "v2.pt"]
    for extra in ([], ["--weights", "other"], ["--strict"], ["--min-support", "0.9"]):
        with pytest.raises(SystemExit):
            v.main(
                ["map", str(tmp_path / "fail.cif"), *args, *(["--resolution", "6"] if extra else []), *extra]
            )
    assert not calls
    for res in ("4.99", "5", "8", "8.01"):
        dest = tmp_path / (res + ".cif")
        v.main(["map", str(dest), *args, "--resolution", res])
        assert len(mv.read_cif(str(dest))) == 3
    assert calls == ["", "v2.pt", "v2.pt", ""]
    assert cuts == [0.7, 0.7]


def test_bundle_mismatched_graph_or_threshold(tmp_path):
    from types import SimpleNamespace

    from celeris import structor_backbone as bb

    file = tmp_path / "bundle.pt"
    ck = {"format": 1, "sha": bb.TRAINING_GRAPH, "width": 427, "state": bb.Scorer(427).state_dict()}
    w = SimpleNamespace(
        stage2=SimpleNamespace(floor=0.05),
        info={"provenance": {"detector_sha256": bb.B2, "stage2_sha256": "abc"}},
    )
    meta = {"format": 1, "min_support": 0.7, "graph_sha256": "abc", "ranker": ck}
    torch.save({"ca_trace": meta}, file)
    model, cut = bb.load_bundle(file, w)
    assert cut == 0.7 and not model.training
    for diff in [{"graph_sha256": "xyz"}, {"min_support": float("nan")}, {"format": 2}]:
        torch.save({"ca_trace": {**meta, **diff}}, file)
        with pytest.raises(ValueError):
            bb.load_bundle(file, w)


def test_sharp_consensus_only_moves_agreeing_w2_sites(monkeypatch, tmp_path, capsys):
    import json
    from types import SimpleNamespace

    from celeris import structor_backbone as bb
    from celeris import structor_v2 as v

    calls = []
    source = graph()
    other = graph()
    other["pos"][:, 1] += 0.4

    def load(path, dev):
        calls.append(path)
        return SimpleNamespace(path=path, stage2=object(), settings={"cut": 0.04, "u": 0.75})

    monkeypatch.setattr(v.structor, "load_weights", load)
    monkeypatch.setattr(v.maputil, "read_mrc", lambda *a, **kw: (np.zeros((3, 3, 3)), 1.0))
    monkeypatch.setattr(v.maputil, "mrc_origin", lambda *a: (0, 0, 0))
    monkeypatch.setattr(v.structor_nets, "prepare", lambda *a: (None, None))
    monkeypatch.setattr(v, "predict_graph", lambda w, *a, **kw: other if w.path else source)
    monkeypatch.setattr(bb, "load_bundle", lambda *a: (object(), 0.7))
    args = ["--device", "cpu", "--sharp-consensus"]
    with pytest.raises(SystemExit):
        v.main(["map", str(tmp_path / "missing.cif"), *args, "--resolution", "3.0"])
    for res in ("1.99", "2.0", "4.5", "4.51"):
        dest = tmp_path / (res + ".cif")
        v.main(["map", str(dest), *args, "--lowres-model", "v2.pt", "--resolution", res])
        meta = json.loads(capsys.readouterr().out)
        active = res in ("2.0", "4.5")
        assert meta["mode"] == ("sharp-consensus" if active else "default")
        assert meta.get("moved", 0) == (3 if active else 0)
        np.testing.assert_allclose(mv.read_cif(str(dest)).xyz[:, 1], 0.2 if active else 0)
    assert calls == ["", "", "v2.pt", "", "v2.pt", ""]
    np.testing.assert_array_equal(source["pos"], graph()["pos"])


def test_single_file_optional_unconnected_sites(monkeypatch, tmp_path, capsys):
    import json
    from types import SimpleNamespace

    from celeris import structor_backbone as bb
    from celeris import structor_v2 as v

    r = graph()
    r["keep"][3:] = [0.85, 0.84, 0.95]
    r["pos"][5] = r["pos"][2] + [0, 1, 0]
    w = SimpleNamespace(stage2=object(), settings={"cut": 0.04, "u": 0.75})
    monkeypatch.setattr(v.structor, "load_weights", lambda *a, **kw: w)
    monkeypatch.setattr(v.maputil, "read_mrc", lambda *a, **kw: (np.zeros((3, 3, 3)), 1.0))
    monkeypatch.setattr(v.maputil, "mrc_origin", lambda *a: (0, 0, 0))
    monkeypatch.setattr(v.structor_nets, "prepare", lambda *a: (None, None))
    monkeypatch.setattr(v, "predict_graph", lambda *a, **kw: (r, {}))
    monkeypatch.setattr(bb, "load_bundle", lambda *a: (object(), 0.7))
    monkeypatch.setattr(bb, "ranked", lambda *a: [[0, 1, 2]])
    cmd = ["--resolution", "6.0", "--lowres-model", "v2.pt", "--device", "cpu"]
    direct, base, points = [tmp_path / name for name in ("direct.cif", "base.cif", "sites.cif")]
    with pytest.raises(SystemExit):
        v.main(["map", str(base), *cmd, "--points", str(points), "--point-source", "companion"])
    v.main(["map", str(direct), *cmd])
    capsys.readouterr()
    v.main(["map", str(base), *cmd, "--points", str(points)])
    meta = json.loads(capsys.readouterr().out)
    assert meta["points"]["source"] == "keep"
    assert meta["points"]["min_keep"] == 0.85
    assert base.read_bytes() == direct.read_bytes()
    m = mv.read_cif(str(points))
    np.testing.assert_allclose(m.xyz, r["pos"][3:4])
    assert not set(m.chain) & set(mv.read_cif(str(base)).chain)


def test_installed_v2_models(monkeypatch, tmp_path):
    import hashlib
    from pathlib import Path

    from celeris import structor_backbone, structor_context, structor_field
    from celeris import structor_v2 as v
    from celeris.safeload import torch_load

    data = Path(v.__file__).parent / "structor_data"
    checks = (data / "structor-v2.sha256").read_text().splitlines()
    assert len(checks) == 5
    for line in checks:
        digest, name = line.split()
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == digest
    bundle = str(data / "structor-v2-ca.pt")
    w = v.structor.load_weights(bundle, dev="cpu")
    ranker, cut = structor_backbone.load_bundle(bundle, w)
    assert not ranker.training and cut == 0.7
    assert not v.load_paths(data / "structor-v2-paths.pt", "cpu").training
    for task in ("fragment", "sequence"):
        assert not structor_context.load(
            data / f"structor-v2-{task}.pt", task, "cpu"
        ).training
    field = torch_load(str(data / "structor-v2-field.pt"), map_location="cpu")
    structor_field.FieldNet().load_state_dict(field["state"])

    calls = []

    def stop_at_load(path, dev):
        calls.append(path)
        raise RuntimeError("reached model load")

    monkeypatch.setattr(v.structor, "load_weights", stop_at_load)
    cmd = [
        "input.map",
        str(tmp_path / "trace.cif"),
        "--device",
        "cpu",
        "--resolution",
        "6.1",
        "--v2",
    ]
    with pytest.raises(SystemExit):
        v.main([*cmd, "--lowres-model", bundle])
    with pytest.raises(RuntimeError, match="reached model load"):
        v.main(cmd)
    assert calls == [bundle]
