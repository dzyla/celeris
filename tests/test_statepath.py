# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""StatePathway ("Landscape and pathway", statepath.py): the landscape's populations and order on coordinates of known
states, the posterior unshrinking, the direction only from anchors, the structural helpers, and a job made and run on
a Modes3D-like job without images (CPU)."""
import os

import numpy as np
import pytest

from celeris import modelval as mv
from celeris import statepath as sp
from celeris.project import Project

DATA = os.path.join(os.path.dirname(__file__), "data")
POPS = (0.6, 0.3, 0.1)
CENTRES = (0.0, -1.5, 1.5)          # A, B, C: the order along the coordinate is B - A - C


def _states(n, seed=0, noise=0.3, spread=0.15):
    rng = np.random.default_rng(seed)
    k = rng.choice(3, n, p=POPS)
    z = np.asarray(CENTRES)[k] + spread * rng.standard_normal(n)
    zhat = z + noise * rng.standard_normal(n)
    return k, zhat


def test_unshrink():
    ez = np.array([[0.5], [1.0], [0.1]])
    s2 = np.array([[0.2], [0.5], [0.95]])
    zhat, var, keep = sp.unshrink(ez, s2)
    np.testing.assert_allclose(zhat[:, 0], [0.625, 2.0, 2.0])
    np.testing.assert_allclose(var[:, 0], [0.25, 1.0, 19.0])
    assert keep.tolist() == [True, True, False]


def test_half_model_coordinates_unshrink_in_their_own_units():
    """Modes3D's half-model coordinates (modes.half_coordinates) are in the full solve's units, and StatePathway
    unshrinks them like mode_k: the measurement must be f E / (1 - s^2) with noise f^2 s^2 / (1 - s^2) for a half
    model whose sd along the mode is f x the full one's (E, s^2: the half model's posterior under its own unit prior).
    Scaling E and s by f before unshrinking gave f E / (1 - f^2 s^2): 1.47x too far here (f 1.05, s^2 0.8)."""
    import torch
    from celeris import modes as md
    rng = np.random.default_rng(3)
    n, K = 400, 2
    B = torch.eye(K, 50)                                   # the full solve's modes; each half's: the same, mode 2 negated
    H = [B * torch.tensor([1.0, -1.0])[:, None], B.clone()]
    sd_full = np.array([2.0, 1.0])
    kept, want_z, want_v = {}, np.zeros((n, K)), np.zeros((n, K))
    for hh, f in ((0, (1.05, 0.9)), (1, (1.0, 1.2))):
        sel = np.arange(hh, n, 2)
        E, s2 = rng.standard_normal((len(sel), K)) * 0.4, rng.uniform(0.1, 0.8, (len(sel), K))
        kept[hh] = dict(sel=sel, z=E, z_var=s2, sd=sd_full * np.array(f))
        sign = np.array([1.0, -1.0 if hh == 0 else 1.0])
        want_z[sel] = sign * np.array(f) * E / (1 - s2)
        want_v[sel] = np.array(f) ** 2 * s2 / (1 - s2)
    z, sd = md.half_coordinates(B, H, kept, sd_full, n)
    zhat, var, _ = sp.unshrink(z, sd ** 2)
    np.testing.assert_allclose(zhat, want_z, rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(var, want_v, rtol=2e-4)
    # a half model with the full solve's sd (half 2, mode 1): its posterior as it is
    np.testing.assert_allclose(z[1::2, 0], kept[1]["z"][:, 0], rtol=1e-5)
    np.testing.assert_allclose(sd[1::2, 0] ** 2, kept[1]["z_var"][:, 0], rtol=1e-5)


def test_landscape_1d_known_populations():
    n = 12000
    k, zhat = _states(n)
    half = np.arange(n) % 2
    mic = np.arange(n) // 40
    L = sp.landscape(zhat[:, None], np.full((n, 1), 0.09), half, mic, n_boot=8, log=lambda *a, **k: None)
    b = L["basins"]
    assert len(b) == 3
    drawn = np.bincount(k, minlength=3) / n
    by_centre = sorted(b, key=lambda x: x["centre"][0])           # B, A, C
    for got, want in zip(by_centre, drawn[[1, 0, 2]]):
        assert abs(got["population"] - want) < 0.03
        assert got["population_err"] is not None and got["population_err"] < 0.03
    a = max(b, key=lambda x: x["population"])
    assert abs(a["centre"][0]) < 0.2 and a["dG_kT"] == 0
    c = min(b, key=lambda x: x["population"])
    assert abs(c["dG_kT"] - np.log(drawn[0] / drawn[2])) < 0.25
    # the route passes the middle state: B and C are its ends
    route = [L["basins"][i]["centre"][0] for i in L["main_route"]]
    assert abs(route[1]) < 0.2 and len(route) == 3
    assert len(L["saddles"]) == 2


def _three_states_2d(seed, n=20000):
    """Three states in 2D (shares 0.6 / 0.3 / 0.1), each particle measured with its own noise variance (as a latent
    job's posterior): what reproducible_smoothing sees."""
    rng = np.random.default_rng(seed)
    P = np.array([0.6, 0.3, 0.1])
    C = np.array([[0, 0], [-1.6, 0.6], [1.5, 1.0]])
    S = np.array([0.35, 0.3, 0.3])
    lab = rng.choice(3, n, p=P)
    zt = C[lab] + rng.normal(0, 1, (n, 2)) * S[lab, None]
    s2 = rng.uniform(0.05, 0.6, (n, 2))
    v = s2 / (1 - s2)
    zhat = zt + rng.normal(0, 1, (n, 2)) * np.sqrt(v)
    return zhat, v, rng.permutation(n) % 2, rng.integers(0, 400, n)


def test_states_merged_by_the_raised_smoothing_are_warned_of():
    """With seed 2 the 10 % state's minimum in one half set lies 5.1 grid points from the full set's (tolerance 3.84):
    the smoothing is raised until one basin is left. The result is kept, a warning says so; seeds whose halves agree
    at the first smoothing get none (seeds 0-9 checked once: only 2 warns; two of them here, ~10 s per seed)."""
    warned = {}
    for seed in (0, 2, 3):
        zhat, v, half, mic = _three_states_2d(seed)
        L = sp.landscape(zhat, v, half, mic, n_boot=0, seed=seed, log=lambda *a, **k: None, sensitivity_check=False)
        warned[seed] = (L.get("smoothing_note"), len(L["basins"]))
    assert warned[2][0] and warned[2][1] == 1, warned[2]
    assert warned[2][0].startswith("At smoothing 0 the two half sets placed the minima of the 3 states up to 5.1 "
                                   "grid points from the full set's (allowed 3.8), so the smoothing was raised to 1, "
                                   "where 1 state remains"), warned[2][0]
    assert all(warned[s][0] is None and warned[s][1] == 3 for s in (0, 3)), warned
    # the note itself: only a raised smoothing with fewer basins
    rows = [dict(smooth=0.0, basins=[3, 3, 3], agree=False), dict(smooth=0.5, basins=[3, 3, 3], agree=True)]
    assert sp.smoothing_merge_note(rows, 0.5) is None
    assert sp.smoothing_merge_note(rows[:1], 0.0) is None
    rows = [dict(smooth=0.0, basins=[3, 2, 3], agree=False, tol=3.84), dict(smooth=1.0, basins=[2, 2, 2], agree=True)]
    assert sp.smoothing_merge_note(rows, 1.0).startswith(
        "At smoothing 0 all the particles showed 3 states and the two half sets 2 and 3, so the smoothing was raised "
        "to 1, where 2 states remain")


def _two_densities():
    """Three states at fixed centres in 2D (state 1 between 2 and 3, closer to 2) and two landscapes over them that
    disagree on every dip: in the first the ridge between 1 and 2 is high and the one between 1 and 3 low, in the
    second the other way round, and a low valley runs straight from 2 to 3 in the first only."""
    grid = sp.Grid(np.array([-3.0, -2.0]), np.array([0.1, 0.1]), (61, 41))
    P = grid.points()
    centres = np.array([[0.0, 0.0], [-1.0, 0.5], [2.0, -0.5]])

    def landscape(h12, h13, valley23):
        G = np.full(len(P), 6.0)
        for c in centres:
            G = np.minimum(G, 0.5 * ((P - c) ** 2).sum(1))
        G = np.minimum(G + 1.0 * (np.abs(P[:, 0] + 0.5) < 0.15) * h12 + 1.0 * (np.abs(P[:, 0] - 1.0) < 0.15) * h13,
                       6.0)
        if valley23:
            G = np.where(np.abs(P[:, 1] - 1.5) < 0.2, 0.3, G)
        return G.reshape(grid.n)
    return grid, centres, landscape(4.0, 0.5, True), landscape(0.5, 4.0, False)


def test_connections_and_route_do_not_depend_on_the_density():
    """The states' connections and the drawn route come from the states' positions only: with the centres fixed, two
    different free-energy landscapes give the same connections, order, route and frame positions of the states; only
    the free energy read along the route (and where its highest point lies) differs."""
    grid, cen, G1, G2 = _two_densities()
    gmin = [0.0, 0.0, 0.0]
    r1, r2 = sp.connect(grid, G1, cen, gmin), sp.connect(grid, G2, cen, gmin)
    key = lambda r: [(e["a"], e["b"], round(e["distance"], 12)) for e in r["tree"]]          # noqa: E731
    assert key(r1) == key(r2) == [(0, 1, round(float(np.hypot(1.0, 0.5)), 12)),
                                  (0, 2, round(float(np.hypot(2.0, 0.5)), 12))]
    assert r1["order"] == r2["order"] == [1, 0, 2] and r1["main_route"] == r2["main_route"]
    np.testing.assert_array_equal(np.asarray(r1["path"]), np.asarray(r2["path"]))
    assert r1["route_source"] == r2["route_source"] == "distance"
    # the route is the straight lines through the centres, one point per grid step along the longer axis
    P = np.asarray(r1["path"])
    assert len(P) == 11 + 21 - 1
    np.testing.assert_allclose(P[0], cen[1])
    np.testing.assert_allclose(P[10], cen[0])
    np.testing.assert_allclose(P[-1], cen[2])
    seg = P[10:]
    d = seg - cen[0]
    np.testing.assert_allclose(d[:, 0] * -0.5 - d[:, 1] * 2.0, 0.0, atol=1e-12)          # on the line 1 -> 3
    st = lambda r: [(f["kind"], f.get("state")) for f in r["frames"]]                     # noqa: E731
    assert st(r1) == st(r2) == [("state", 1), ("between", None), ("state", 0), ("between", None), ("state", 2)]
    for f1, f2 in zip(r1["frames"], r2["frames"]):
        if f1["kind"] == "state":
            assert f1["point"] == f2["point"]
    # the free energy along the route is read off each landscape: a diagnostic, different here
    b1 = {(e["a"], e["b"]): e["barrier_from_a_kT"] for e in r1["tree"]}
    b2 = {(e["a"], e["b"]): e["barrier_from_a_kT"] for e in r2["tree"]}
    assert b1[(0, 1)] > b2[(0, 1)] + 2 and b2[(0, 2)] > b1[(0, 2)] + 2
    # the user's order replaces the tree, the landscape still does not enter
    o1 = sp.connect(grid, G1, cen, gmin, [2, 3, 1])
    o2 = sp.connect(grid, G2, cen, gmin, [2, 3, 1])
    assert o1["route_source"] == "order" and o1["main_route"] == o2["main_route"] == [1, 2, 0]
    assert [(e["a"], e["b"]) for e in o1["tree"]] == [(1, 2), (0, 2)]
    np.testing.assert_array_equal(np.asarray(o1["path"]), np.asarray(o2["path"]))
    bad = sp.connect(grid, G1, cen, gmin, [1, 4])
    assert bad["route_source"] == "distance" and "4" in bad["route_note"] and key(bad) == key(r1)


def test_distance_tree_and_route_order():
    assert sp.distance_tree(np.zeros((1, 2))) == []
    t = sp.distance_tree(np.array([[0.0], [5.0], [1.0], [2.5]]))
    assert sorted((a, b) for a, b, _ in t) == [(0, 2), (1, 3), (2, 3)]
    assert sp.parse_route_order("") == [] and sp.parse_route_order("2, 1, 3") == [2, 1, 3]
    assert sp.parse_route_order("3 - 1") == [3, 1]
    for bad in ("1", "1, 1", "0, 2", "a, b"):
        with pytest.raises(ValueError, match="route_order"):
            sp.parse_route_order(bad)


def test_direction_needs_an_anchor():
    basins = [dict(number=k + 1) for k in range(3)]
    d = sp.direction([1, 0, 2], basins)
    assert d["directed"] is False and d["route"] == [2, 1, 3] and "arrow of time" in d["reason"]
    d = sp.direction([1, 0, 2], basins, anchor_state=3)
    assert d["directed"] and d["route"] == [3, 1, 2] and d["first"] == 3
    d = sp.direction([1, 0, 2], basins, anchor_state=1)            # inside the route: no direction
    assert not d["directed"]
    pres = {"L": [True, True, False]}                               # chain L present in states 1 and 2, not 3
    d = sp.direction([1, 0, 2], basins, chain_presence=pres, anchor_chain="L", anchor_chain_end="last")
    assert d["directed"] and d["route"][-1] == 2
    d = sp.direction([1, 0, 2], basins, chain_presence={"L": [True, True, True]}, anchor_chain="L")
    assert not d["directed"]
    # an end state without a usable density measurement (None) marks no end - it read as 'absent' before
    d = sp.direction([1, 0, 2], basins, chain_presence={"L": [True, True, None]}, anchor_chain="L")
    assert not d["directed"] and "not measured" in d["reason"], d


def _two_chains():
    from celeris.modelrefine import input_model
    m = input_model(mv.read_model(os.path.join(DATA, "frag_protein.pdb")))
    x = m.xyz - m.xyz.mean(0)
    ev = np.linalg.eigh(np.cov(x.T))[1]
    thin = ev[:, 0]
    w = float(np.ptp(x @ thin))
    m1 = mv.subset(m, np.arange(len(m)))
    m1.xyz = x
    m2 = mv.subset(m, np.arange(len(m)))
    m2.xyz = x + thin * (w + 1.0)
    m2.chain = np.array(["C"] * len(m2))
    both = mv.subset(m1, np.arange(len(m1)))
    for n in mv.atom_fields(both):      # (the model-level ss / links are not per atom)
        setattr(both, n, np.concatenate([getattr(m1, n), getattr(m2, n)]))
    return both, thin, w


def test_structure_helpers():
    m, thin, w = _two_chains()
    chains = sorted(set(m.chain.astype(str)))
    assert len(chains) == 2
    near = sp.chain_contacts(m, 4.0)
    assert sum(len(v) for v in near.values()) > 0
    apart = mv.subset(m, np.arange(len(m)))
    apart.xyz = m.xyz.copy()
    far = apart.chain.astype(str) == "C"
    apart.xyz[far] += thin * 30.0
    assert sum(len(v) for v in sp.chain_contacts(apart, 4.0).values()) == 0
    b_near, b_far = sp.buried_area(m), sp.buried_area(apart)
    assert sum(b_near.values()) > sum(b_far.values()) - 1e-6
    s0 = sp.anm_strain(m.xyz, m.xyz, m.chain, 15.0)
    assert s0["total"] == 0 and s0["springs"] > 0
    s1 = sp.anm_strain(m.xyz, apart.xyz, m.chain, 15.0)
    assert s1["total"] > 0
    assert sp.clashes(apart) <= sp.clashes(m)


def _project(root, n=6000, box=24, one=False):
    """A Modes3D-like job of three states along one mode (no images): mean + z sd mode, the particles' posterior
    means and sds stored as Modes3D writes them. one: a single state (one Gaussian about 0)."""
    prj = Project(str(root))
    k, zhat = _states(n, seed=1)
    if one:
        rng = np.random.default_rng(1)
        k, zhat = np.zeros(n, np.int64), 0.5 * rng.standard_normal(n)
    v = 0.09
    s2 = v / (1 + v)
    uid = np.arange(1, n + 1, dtype=np.int64) * 7919 + 3
    movie = (np.arange(n) // 30).astype(np.int64) + 1
    half = (np.arange(n) % 2).astype(np.uint8)
    ex = prj.new_job("Extract", dict(note="uids only"), [], "test")
    prj.table(ex, "particles").write(dict(uid=uid), movie)
    prj.set_status(ex, "finished", dict(particles=n))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "poses")
    zero = np.zeros(n, np.float32)
    prj.table(ref, "particles").write(dict(uid=uid, rot=zero, tilt=zero, psi=zero, shift_x_a=zero, shift_y_a=zero,
                                           half=half), movie)
    g = np.indices((box,) * 3) - box // 2
    r2 = (g ** 2).sum(0).astype(np.float32)
    mean = np.exp(-r2 / 30.0).astype(np.float32)
    mode = (g[2] * np.exp(-r2 / 30.0)).astype(np.float32)
    mode /= np.linalg.norm(mode)
    prj.write_mrc(ref.out("map.mrc"), mean, 4.0)
    prj.set_status(ref, "finished", dict(particles=n, resolution_a=10.0))
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=1, filter_res_a=10.0, particles=ex.id, poses=ref.id, mask=None),
                     [ex, ref], "test")
    prj.write_mrc(mj.out("mean.mrc"), mean, 4.0)
    prj.write_mrc(mj.out("mode_01.mrc"), mode, 4.0)
    prj.table(mj, "particles").write(dict(uid=uid, mode_1=(zhat * (1 - s2)).astype(np.float32),
                                          mode_1_sd=np.full(n, np.sqrt(s2), np.float32)), movie)
    prj.set_status(mj, "finished", dict(particles=n, n_modes=1, filter_res_a=10.0, map_box=box, map_apix=4.0,
                                        modes=[dict(mode=1, sd=1.0, sd_rel_mean=0.1, half_cc=0.9,
                                                    status="reproducible", display_res_a=10.0)]))
    return prj, mj, k, uid


def test_poses_of_a_state_pathway_lead_to_its_particles(tmp_path):
    """A StatePathway job holds poses (its states as classes) but no particles setting: the jobs taking its poses
    (Reconstruct, Refine3D, Class3D, LocalRefine of a state) find the extraction its shifts are relative to through
    its latent job. Before, Project.aligned_particles raised KeyError 'particles' for every such job."""
    from celeris.jobs import pose_particles
    prj, mj, k, uid = _project(tmp_path / "p", n=600)
    j = sp.state_pathway_job(prj, mj.id, s=sp.StatePathwaySettings(bootstrap=2, reconstruct=False))
    assert "particles" not in j.params
    assert prj.aligned_particles(j).id == pose_particles(prj, j).id == prj.aligned_particles(mj).id


def test_states_hold_the_poses_they_wrote(tmp_path):
    """A StatePathway writes poses only when it loaded the particles (reconstruct on, or a posterior
    pass). Before, every one held poses by its type: one without them (reconstruct off, stored noise) gave a Select that
    held "poses" too, and a Reconstruct was made on poses never written; a state of one with poses was refused as an
    input ("holds no particles": its images are its latent job's)."""
    from celeris import jobinputs as ji
    from celeris import jobs
    prj, mj, k, uid = _project(tmp_path / "p", n=3000)
    ex = prj.job(mj.params["particles"])
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    assert "poses" not in ji.holds(prj, prj.job(j.id))          # (unfinished, reconstruct off: not known to come)
    assert "poses" in ji.holds(prj, sp.state_pathway_job(prj, mj.id, s=sp.StatePathwaySettings(bootstrap=2)))
    summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
    prj.set_status(j, "finished", summ)
    j = prj.job(j.id)
    assert "rot" not in prj.table(j, "particles").read()
    assert "poses" not in ji.holds(prj, j) and ji.poses_of(prj, j) is None
    assert ji.images_of(prj, j).id == ex.id                    # through its latent job
    r = ji.resolve_particles(prj, f"{j.id}:1")
    assert r["images"].id == ex.id and r["poses"] is None
    sel = jobs.select_classes(prj, j.id, [1])
    assert "poses" not in ji.holds(prj, prj.job(sel.id)) and ji.poses_of(prj, prj.job(sel.id)) is None
    with pytest.raises(ValueError):                             # was made, poses = the pathway (no rot column)
        jobs.new_job(prj, "Reconstruct", {"particles": sel.id}, {})
    # the same job with poses written (as a reconstructing run writes them): held, and its states lead to the images
    t = prj.table(j, "particles").read()
    zero = np.zeros(len(t["uid"]), np.float32)
    prj.table(j, "particles").write(dict({c: v for c, v in t.items() if c != "movie"}, rot=zero, tilt=zero, psi=zero,
                                         shift_x_a=zero, shift_y_a=zero,
                                         half=(np.arange(len(zero)) % 2).astype(np.uint8)), np.asarray(t["movie"]))
    j = prj.job(j.id)
    assert "poses" in ji.holds(prj, j) and ji.poses_of(prj, j).id == j.id
    r = ji.resolve_particles(prj, f"{j.id}:1")
    assert r["images"].id == ex.id and r["poses"].id == j.id and r["classes"] == (1,)
    rc = jobs.new_job(prj, "Reconstruct", {"particles": f"{j.id}:1"}, {})
    assert rc.params["particles"] == ex.id and rc.params["poses"] == j.id and rc.params["classes"] == [1]
    sel2 = jobs.select_classes(prj, j.id, [1])
    assert "poses" in ji.holds(prj, prj.job(sel2.id)) and ji.poses_of(prj, prj.job(sel2.id)).id == j.id


def test_job_on_a_modes3d_job(tmp_path):
    prj, mj, k, uid = _project(tmp_path / "p")
    s = sp.StatePathwaySettings(bootstrap=6, reconstruct=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    assert j.type == "StatePathway" and j.params["latent"] == mj.id
    summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
    prj.set_status(j, "finished", summ)
    assert summ["states"] == 3 and summ["dims"] == 1 and not summ["directed"]
    pops = sorted(r["population"] for r in summ["class_table"])
    drawn = sorted(np.bincount(k, minlength=3) / len(k))
    assert np.abs(np.array(pops) - np.array(drawn)).max() < 0.03
    assert summ["noise_source"].startswith("posterior")
    for f in ("route.png", "landscape.png", "states.png", "landscape.json", "report.json", "path.cxc"):
        assert j.find(f), f
    assert j.find("landscape.plot.json") and j.find("route.plot.json")
    # the headline in words, the job's own choices tested, no half-set claim without reconstructions
    assert summ["verdict"]["states"] == 3 and "ratio" in summ["verdict"]["text"]
    assert summ["sensitivity"]["min_barrier"] and summ["uncertainty"]["bootstrap"] == 6
    assert summ["validation_scope"]["status"] == "not_assessed" and "validation" not in summ
    assert all(r["share"] == round(r["particles"] / summ["particles"], 4) for r in summ["class_table"])
    assert len([f for f in os.listdir(os.path.join(j.path, "frames")) if f.startswith("frame_")]) == len(summ["frames"])
    t = prj.table(j, "particles").read()
    assert set(np.unique(np.asarray(t["cls"])).tolist()) <= {-1, 0, 1, 2}
    assert "prob_3" in t
    # the anchor: an end state comes first; the inner one cannot
    route = summ["route"]
    dr = sp.set_anchor(prj, j, route[-1])
    assert dr["directed"] and dr["route"][0] == route[-1]
    j2 = prj.job(j.id)
    assert j2.params["anchor_state"] == route[-1] and prj.summary_of(j2)["directed"]
    dr = sp.set_anchor(prj, j, route[1])
    assert not dr["directed"]
    with pytest.raises(ValueError):
        sp.set_anchor(prj, j, 9)
    dr = sp.set_anchor(prj, j, 0)
    assert not dr["directed"]


def test_one_state_writes_no_empty_figures(tmp_path):
    """One state has nothing to set side by side, no route and nothing that changes: no states / route / changes figure
    is written (the page says so in one line), only the landscape itself."""
    prj, mj, k, uid = _project(tmp_path / "p", n=3000, one=True)
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
    assert summ["states"] == 1
    assert j.find("landscape.png") and j.find("landscape.json")
    for f in ("states.png", "route.png", "changes.png"):
        assert not j.find(f), f
    # the helpers on their own: no panel with nothing in it
    assert sp.changes_panels(None) == [] and sp.changes_panels({}) == []
    assert sp.changes_panels(dict(occupancy_varying=[dict(chain="A", level=None)], changes=dict(steps=[]))) == []
    assert sp.changes_panels(dict(occupancy_varying=[dict(chain="A", level=[1.0, 0.2])], chain_motions=[dict(chain="A")])) \
        == ["density", "chains"]
    p = str(tmp_path / "changes.png")
    assert sp.changes_figure(p, {}, {}, "t") is False and not os.path.exists(p)
    p = str(tmp_path / "states.png")
    assert sp.states_figure(p, dict(basins=[dict(population=1.0)]), [None], 1.0, "t") is False and not os.path.exists(p)


def test_scene_endpoint(tmp_path):
    """/api/project/statepath/scene: each state's map with the model on its grid - the latent map of a state without a
    reconstruction, the reconstruction of one with it (the model docked in the latent frame moved by the difference of
    the box centres), both mirrored when the model fits the other hand; a job without a model says so."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.maputil import read_mrc
    from celeris.statepath_api import router
    from celeris.voltools import flip_hand
    prj = Project(str(tmp_path / "p"))
    rng = np.random.default_rng(5)
    lat = rng.standard_normal((12, 12, 12)).astype(np.float32)
    rec = rng.standard_normal((16, 16, 16)).astype(np.float32)
    m, _, _ = _two_chains()
    m.xyz = m.xyz + 12.0                                     # (inside a 24 A box)

    def job(presence):
        j = prj.new_job("StatePathway", {}, [], "t")
        fd = os.path.join(j.path, "frames")
        os.makedirs(fd)
        for f in ("frame_00.mrc", "state01_latent.mrc", "state02_latent.mrc"):
            prj.write_mrc(os.path.join(fd, f), lat, 2.0)
        prj.write_mrc(j.out("class02_map.mrc"), rec, 2.0)
        summ = dict(class_table=[dict(cls=1, population=0.7), dict(cls=2, population=0.3, resolution_a=4.1)],
                    frames=[dict(file=prj.rel(os.path.join(fd, "frame_00.mrc")))])
        if presence:
            md = os.path.join(j.path, "models")
            os.makedirs(md)
            mv.write_cif(os.path.join(md, "docked.cif"), m, "docked")
            summ["presence"] = dict(file=prj.rel(os.path.join(md, "docked.cif")), frames_mirrored=True)
        prj.set_status(j, "finished", summ)
        return prj.job(j.id)

    app = FastAPI()
    app.include_router(router(lambda: prj))
    c = TestClient(app)
    j = job(True)
    one = c.get("/api/project/statepath/scene", params=dict(job=j.name, state=1)).json()
    assert one["kind"] == "latent" and one["mirrored"] and one["map"].endswith("state01_latent_mirrored.mrc")
    got, _ = read_mrc(os.path.join(prj.root, one["map"]))
    assert np.allclose(got, np.asarray(flip_hand(lat)), atol=1e-2)
    assert one["model"] == one["model_file"] and one["model"].endswith("docked.cif")       # same grid: not moved
    two = c.get("/api/project/statepath/scene", params=dict(job=j.name, state=2)).json()
    assert two["kind"] == "reconstruction" and two["resolution_a"] == 4.1 and two["map"].endswith("class02_map_mirrored.mrc")
    moved = mv.read_model(os.path.join(prj.root, two["model"]))
    assert two["model"].endswith("state02_model.cif")
    assert np.allclose(moved.xyz - m.xyz, (8 - 6) * 2.0, atol=1e-2)                       # box centres 16 // 2 vs 12 // 2
    assert c.get("/api/project/statepath/scene", params=dict(job=j.name, state=2)).json() == two   # made once, reused
    assert c.get("/api/project/statepath/scene", params=dict(job=j.name, state=3)).status_code == 400
    assert c.get("/api/project/statepath/scene", params=dict(job="nope", state=1)).status_code == 404
    bare = c.get("/api/project/statepath/scene", params=dict(job=job(False).name, state=1)).json()
    assert bare["model"] is None and "no model" in bare["note"] and not bare["mirrored"]


def test_anchor_endpoint(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.statepath_api import router
    prj, mj, k, uid = _project(tmp_path / "p", n=3000)
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    prj.set_status(j, "finished", sp.state_pathway(prj, j, s, log=lambda *a, **k: None))
    app = FastAPI()
    app.include_router(router(lambda: prj))
    c = TestClient(app)
    route = prj.summary_of(prj.job(j.id))["route"]
    r = c.post("/api/project/statepath/anchor", json=dict(job=j.name, state=route[0]))
    assert r.status_code == 200 and r.json()["directed"]
    assert c.post("/api/project/statepath/anchor", json=dict(job=j.name, state=99)).status_code == 400
    assert c.post("/api/project/statepath/anchor", json=dict(job="nope", state=1)).status_code == 404


def test_registered():
    from celeris import jobs
    from celeris.project import CLASS_JOBS
    assert "StatePathway" in jobs.registry()
    assert "StatePathway" in CLASS_JOBS


def test_models_shown_in_the_hand_they_fit(tmp_path):
    """Check that /frames returns maps in the hand used for model fitting and reuses mirrored maps when available."""
    import json
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.maputil import read_mrc
    from celeris.statepath_api import router
    from celeris.voltools import flip_hand
    prj = Project(str(tmp_path / "p"))
    rng = np.random.default_rng(3)
    vols = [rng.standard_normal((12, 12, 12)).astype(np.float32) for _ in range(2)]

    def job(summary):
        j = prj.new_job("StatePathway", {}, [], "t")
        fd = os.path.join(j.path, "frames")
        os.makedirs(fd)
        files = []
        for f, v in enumerate(vols):
            p = os.path.join(fd, f"frame_{f:02d}.mrc")
            prj.write_mrc(p, v, 2.0)
            files.append(prj.rel(p))
        with open(j.out("model_trace.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(frame_maps=files), fh)
        prj.set_status(j, "finished", summary)
        return prj.job(j.id), files

    app = FastAPI()
    app.include_router(router(lambda: prj))
    c = TestClient(app)
    # an older job: only its warning says the model sits in the mirrored maps
    old, files = job(dict(warnings=["the model fits the mirrored map better: the states' models sit in the mirrored maps"]))
    r = c.get("/api/project/statepath/frames", params=dict(job=old.name)).json()
    assert r["mirrored"] and len(r["maps"]) == 2 and all(m.endswith("_mirrored.mrc") for m in r["maps"])
    for m, v in zip(r["maps"], vols):
        got, _ = read_mrc(os.path.join(prj.root, m))
        assert np.allclose(got, np.asarray(flip_hand(v)), atol=1e-2)
    assert c.get("/api/project/statepath/frames", params=dict(job=old.name)).json() == r     # made once, reused
    # a model in the maps' own hand: the frames as written
    plain, files2 = job(dict(models=dict(frames_mirrored=False)))
    assert c.get("/api/project/statepath/frames", params=dict(job=plain.name)).json() == dict(maps=files2, mirrored=False)
    # a new job writes the mirrored frames itself and lists them
    route = [dict(file=f) for f in files2]
    shown = sp.model_frame_files(prj, plain, route, [(np.asarray(flip_hand(v)), 2.0, None) for v in vols])
    assert shown == [f.replace(".mrc", "_mirrored.mrc") for f in files2]
    got, _ = read_mrc(os.path.join(prj.root, shown[1]))
    assert np.allclose(got, np.asarray(flip_hand(vols[1])), atol=1e-2)
    assert c.get("/api/project/statepath/frames", params=dict(job="nope")).status_code == 404


def test_entity_names_round_trip(tmp_path):
    """A model written by Celeris keeps its chains' entity names (FitModel / RefineModel / StatePathway outputs), and the
    coordinates read back the same."""
    m, _, _ = _two_chains()
    p = str(tmp_path / "m.cif")
    first = str(m.chain[0])
    names = {first: "Large ribosomal subunit protein uL2m", "C": "16S rRNA 'mt'"}
    mv.write_cif(p, m, "m", names=names)
    assert mv.entity_names(p) == names
    back = mv.read_model(p)
    assert len(back) == len(m) and np.allclose(back.xyz, m.xyz, atol=1e-3)
    mv.write_cif(str(tmp_path / "plain.cif"), m, "m")
    assert mv.entity_names(str(tmp_path / "plain.cif")) == {}


def test_replica_boundaries_and_sensitivity():
    """Two states on a shallow ridge: the populations' errors include where each replica puts the boundary, the
    sensitivity table lists the choices that change the number of states, and the verdict says so in words."""
    rng = np.random.default_rng(4)
    n = 8000
    k = rng.random(n) < 0.4
    z = np.where(k, rng.normal(-1.0, 0.45, n), rng.normal(1.0, 0.45, n))
    v = 0.09
    zh = z + rng.normal(0, np.sqrt(v), n)
    L = sp.landscape(zh[:, None], np.full((n, 1), v), np.arange(n) % 2, np.arange(n) // 25, n_boot=8, seed=1,
                     log=lambda *a, **k: None)
    assert len(L["basins"]) == 2
    b = L["basins"]
    pops = sorted(x["population"] for x in b)
    assert abs(pops[0] - 0.4) < 0.05
    assert all(x["population_err"] is not None and x["population_err"] > 0.002 for x in b)
    assert L["uncertainty"]["method"] == "replica_basins" and len(L["uncertainty"]["halves_found"]) == 2
    sv = L["sensitivity"]
    assert {r["min_barrier_kt"] for r in sv["min_barrier"]} >= {0.25, 0.5, 1.0}
    assert all("populations" in r for r in sv["smoothing"])
    bd = [r for r in sv["boundary"] if r["within_kT"] == 0.5][0]
    assert bd["population_a"][0] <= b[bd["a"]]["population"] <= bd["population_a"][1]
    vd = sp.verdict(L, [None, None], None, axis_label="mode 1")
    assert vd["states"] == 2 and "ratio" in vd["text"] and "dips" in vd["text"] and "kT" in vd["text"]
    # the saddle's own position comes with an error; the route profile marks the frames on the coordinate
    prof = sp.route_profile(L, zh[:, None])
    assert prof["kind"] == "coordinate" and len(prof["x"]) == len(prof["G"]) == len(prof["state"])
    assert [f["kind"] for f in prof["frames"]] == ["state", "between", "state"]
    assert prof["data_range"][0] < -1 and prof["data_range"][1] > 1
    # seeded flooding reproduces the persistence labels' basins from their minima
    lab = sp.seeded_basins(L["G"], [sp.basin_stats(L["w"], L["G"], L["labels"], 2)["argmin"][i] for i in range(2)])
    assert (lab == L["labels"]).all()


def test_linear_density_is_exact():
    """A linear latent model: each chain zone's mean density is linear in the coordinates, so the curves along the route
    need no maps; negative values (extrapolation) are reported as such."""
    rng = np.random.default_rng(2)
    mean = rng.random((10, 10, 10)).astype(np.float32) + 1.0
    b1 = rng.standard_normal((10, 10, 10)).astype(np.float32) * 0.2
    zones = {"A": np.arange(0, 300), "B": np.arange(300, 700), "C": np.arange(700, 1000)}
    coef = sp.density_coefficients(mean, [b1], zones)
    for z in (-2.0, 0.5, 3.0):
        v = mean + z * b1
        direct = {c: float(v.ravel()[zz].mean()) for c, zz in zones.items()}
        med = np.median(list(direct.values()))
        cur = sp.density_curves(coef, np.array([[z]]))
        for c in zones:
            assert abs(cur[c][0] - direct[c] / med) < 1e-5
    coef2 = dict(A=[1.0, -0.6], B=[1.0, 0.0], C=[1.0, 0.1])
    assert sp.density_curves(coef2, np.array([[2.0]]))["A"][0] < 0


def test_presence_old_and_new():
    new = dict(occupancy={"A": dict(level=[1.0, 0.1], relative=[1.0, 0.1], present=[True, False])})
    old = dict(occupancy={"A": dict(states=[1.0, 0.3])})
    assert sp.presence_of(new) == {"A": [True, False]}
    assert sp.presence_of(old, 0.5) == {"A": [True, False]}
    assert sp.presence_of(None) is None


def test_class_comparison_nmi(tmp_path):
    """The normalised mutual information uses the mean of the two entropies: a classification that splits one state in
    two is not 'the same' (the smaller-entropy rule read 1)."""
    prj = Project(str(tmp_path / "p"))
    n = 400
    uid = np.arange(1, n + 1, dtype=np.int64)
    cls = np.repeat([0, 1, 2, 2], n // 4)                 # class 3 = state 2; states 1 split into classes 1 and 2
    core = np.repeat([0, 0, 1, 1], n // 4)
    cj = prj.new_job("Class3D", {}, [], "t")
    prj.table(cj, "particles").write(dict(uid=uid, cls=cls.astype(np.int16)), np.ones(n, np.int64))
    prob = np.eye(2)[core]
    r = sp.compare_classes(prj, cj, uid, prob, core, log=lambda *a, **k: None)
    assert 0.6 < r["nmi"] < 0.9
    assert r["best_class"][1] == dict(state=2, cls=3, share=1.0)


def test_extras_for_an_older_job(tmp_path):
    """A job made before the redesign (no version in its summary) gets what it lacks computed from its own files, into
    its data folder; the page only reads it (GET), a POST starts it in a process of its own."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from celeris.statepath_api import router
    prj, mj, k, uid = _project(tmp_path / "p", n=3000)
    s = sp.StatePathwaySettings(bootstrap=4, reconstruct=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
    app = FastAPI()
    app.include_router(router(lambda: prj))
    c = TestClient(app)
    prj.set_status(j, "finished", summ)
    assert c.get("/api/project/statepath/extras", params=dict(job=j.name)).json()["status"] == "not_needed"
    old = {k_: v for k_, v in summ.items() if k_ not in ("version", "verdict", "sensitivity", "uncertainty")}
    prj.write_summary(prj.job(j.id), old)
    assert c.get("/api/project/statepath/extras", params=dict(job=j.name)).json()["status"] == "none"
    ex = sp.extras(prj, prj.job(j.id), log=lambda *a, **k: None)
    assert ex["states"] == summ["states"] and ex["same_states"]
    assert "ratio" in ex["verdict"]["text"] and ex["route_profile"]["x"]
    assert [r["population"] for r in ex["class_table"]] == [r["population"] for r in summ["class_table"]]
    r = c.get("/api/project/statepath/extras", params=dict(job=j.name)).json()
    assert r["status"] == "ready" and r["data"]["route_figure"].endswith("route.png")
    assert os.path.exists(os.path.join(prj.root, r["data"]["route_figure"][:-4] + ".plot.json"))
    assert c.get("/api/project/statepath/extras", params=dict(job="nope")).status_code == 404


# ---- a landscape over symmetry copies (a Modes3D at a SymExpand job's poses, focused on one subunit)
def _blob(box, centre, r2=12.0):
    g = np.indices((box,) * 3) - box // 2                       # (z, y, x) about the box centre
    c = np.asarray(centre, float)[::-1, None, None, None]        # centre given as (x, y, z) voxels
    return np.exp(-((g - c) ** 2).sum(0) / r2).astype(np.float32)


def _project_copies(root, n=2000, box=24, group="C3", mask="subunit", half_col=True):
    """A Modes3D-like job over the symmetry copies of n particles (SymExpand C3 of a Refine3D): one row per (uid,
    copy), each copy (subunit) in one of three states drawn on its own, the copies of a particle sharing its half set
    and micrograph. mask: "subunit" (a blob on one subunit, off the 3-fold axis) or "whole" (a sphere on the axis)."""
    prj = Project(str(root))
    S = int(group[1:])
    k, zhat = _states(n * S, seed=2)
    v = 0.09
    s2 = v / (1 + v)
    uid = np.arange(1, n + 1, dtype=np.int64) * 7919 + 3
    movie = (np.arange(n) // 20).astype(np.int64) + 1
    half = (np.random.default_rng(5).permutation(n) % 2).astype(np.uint8)
    ex = prj.new_job("Extract", dict(note="uids only"), [], "test")
    prj.table(ex, "particles").write(dict(uid=uid), movie)
    prj.set_status(ex, "finished", dict(particles=n))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym=group), [ex], "poses")
    zero = np.zeros(n, np.float32)
    prj.table(ref, "particles").write(dict(uid=uid, rot=zero, tilt=zero, psi=zero, shift_x_a=zero, shift_y_a=zero,
                                           half=half), movie)
    mean = _blob(box, (0, 0, 0), 40.0)
    mode = _blob(box, (6, 0, 0)) - _blob(box, (5, 2, 0))
    mode /= np.linalg.norm(mode)
    prj.write_mrc(ref.out("map.mrc"), mean, 4.0)
    prj.set_status(ref, "finished", dict(particles=n, resolution_a=10.0))
    se = prj.new_job("SymExpand", dict(particles=ex.id, poses=ref.id, sym=group), [ex, ref], "c3")
    u3, c3, m3, h3 = np.repeat(uid, S), np.tile(np.arange(S), n).astype(np.int16), np.repeat(movie, S), np.repeat(half, S)
    z3 = np.zeros(n * S, np.float32)
    prj.table(se, "particles").write(dict(uid=u3, copy=c3, rot=z3, tilt=z3, psi=z3, shift_x_a=z3, shift_y_a=z3,
                                          half=h3), m3)
    prj.set_status(se, "finished", dict(particles=n, copies=S, rows=n * S))
    mj = prj.new_job("Modes3D", dict(method="covariance", n_modes=1, filter_res_a=10.0, particles=ex.id, poses=se.id, mask=None),
                     [ex, se], "test")
    prj.write_mrc(mj.out("mean.mrc"), mean, 4.0)
    prj.write_mrc(mj.out("mode_01.mrc"), mode, 4.0)
    m = _blob(box, (6, 0, 0), 10.0) if mask == "subunit" else _blob(box, (0, 0, 0), 60.0)
    prj.write_mrc(mj.out("mask.mrc"), np.clip(m * 1.5, 0, 1).astype(np.float32), 4.0)
    cols = dict(uid=u3, copy=c3, mode_1=(zhat * (1 - s2)).astype(np.float32),
                mode_1_sd=np.full(n * S, np.sqrt(s2), np.float32))
    if half_col:
        cols["half"] = h3
    prj.table(mj, "particles").write(cols, m3)
    prj.set_status(mj, "finished", dict(particles=n * S, copies=n * S, images=n, n_modes=1, filter_res_a=10.0,
                                        map_box=box, map_apix=4.0,
                                        modes=[dict(mode=1, sd=1.0, sd_rel_mean=0.1, half_cc=0.9,
                                                    status="reproducible", display_res_a=10.0)]))
    return prj, mj, k, u3, c3


def _spy_landscape(monkeypatch):
    seen = {}
    real = sp.landscape

    def spy(zhat, var, half, mic, **kw):
        seen.update(half=None if half is None else np.asarray(half), mic=None if mic is None else np.asarray(mic),
                    n=len(zhat))
        return real(zhat, var, half, mic, **kw)
    monkeypatch.setattr(sp, "landscape", spy)
    return seen


def _together(key, *vals):
    """Every row of one key (a particle) has the same value of each array."""
    for v in vals:
        o = np.lexsort((v, key))
        first = np.r_[True, key[o][1:] != key[o][:-1]]
        grp = np.cumsum(first) - 1
        lo = np.full(grp.max() + 1, np.iinfo(np.int64).max)
        hi = np.full(grp.max() + 1, np.iinfo(np.int64).min)
        np.minimum.at(lo, grp, v[o].astype(np.int64))
        np.maximum.at(hi, grp, v[o].astype(np.int64))
        if not (lo == hi).all():
            return False
    return True


def test_landscape_over_symmetry_copies(tmp_path, monkeypatch):
    """A Modes3D over the symmetry copies of the particles (SymExpand C3 poses) gives a landscape over the copies: one
    point per (uid, copy), the populations of the copies' states, each particle's copies in one half set and resampled
    together by the micrograph bootstrap; the table holds (uid, copy) rows with a copy column, so a Select of a state
    keeps the copies in it. Refused before ("holds symmetry copies of its particles")."""
    from celeris import jobs
    prj, mj, k, u3, c3 = _project_copies(tmp_path / "p")
    seen = _spy_landscape(monkeypatch)
    s = sp.StatePathwaySettings(bootstrap=4, reconstruct=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
    prj.set_status(j, "finished", summ)
    n_rows = len(u3)
    assert summ["particles"] == n_rows and summ["states"] == 3
    cp = summ["copies"]
    assert cp["rows"] == n_rows and cp["particles"] == n_rows // 3 and cp["group"] == "C3" and cp["shared_image"]
    assert cp["focused"] is True and cp["mask_overlap"] < 0.1, cp
    assert not any("not focused" in w for w in summ["warnings"])
    assert "of the symmetry copies" in summ["verdict"]["text"]
    from celeris import report
    res_ = report.paragraph_parts(prj, prj.job(j.id), 1)["results"]
    assert "symmetry copies (C3)" in res_[0] and "not independent" in res_[0], res_
    pops = sorted(r["population"] for r in summ["class_table"])
    drawn = sorted(np.bincount(k, minlength=3) / len(k))
    assert np.abs(np.array(pops) - np.array(drawn)).max() < 0.03
    # every copy a point; a particle's copies share half set and bootstrap unit
    assert seen["n"] == n_rows
    t = prj.table(j, "particles").read()
    assert len(t["uid"]) == n_rows and "copy" in t and "half" in t
    assert sorted(zip(t["uid"].tolist(), t["copy"].tolist())) == sorted(zip(u3.tolist(), c3.tolist()))
    assert _together(np.asarray(t["uid"], np.int64), np.asarray(t["half"]), np.asarray(t["movie"]))
    assert len(seen["half"]) == len(seen["mic"]) == n_rows
    # a Select of a state: its copies, recorded as such
    sel = jobs.select_classes(prj, j, [1])
    got = jobs.selected_copies(prj, sel)
    want = np.asarray(t["cls"]) == 0
    assert got is not None and sorted(zip(got[0].tolist(), got[1].tolist())) == sorted(
        zip(np.asarray(t["uid"])[want].tolist(), np.asarray(t["copy"])[want].tolist()))
    # the extras (an older job's recomputation) read the copies by (uid, copy)
    ex_ = sp.extras(prj, prj.job(j.id), log=lambda *a, **k: None)
    assert ex_["states"] == 3 and "of the symmetry copies" in ex_["verdict"]["text"]


def test_copies_without_halves_split_by_particle(tmp_path, monkeypatch):
    """No half set known for the copies (Modes3D table and poses without one): the split drawn is per particle, never
    per copy (copies of one image in both halves would make the half-set estimates share noise)."""
    prj, mj, k, u3, c3 = _project_copies(tmp_path / "p", n=900, half_col=False)
    se = prj.job(mj.params["poses"])
    t = prj.table(se, "particles").read()
    prj.table(se, "particles").write({k_: v for k_, v in t.items() if k_ not in ("half", "movie")}, t["movie"])
    seen = _spy_landscape(monkeypatch)
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False)
    summ = sp.state_pathway(prj, sp.state_pathway_job(prj, mj.id, s=s), s, log=lambda *a, **k: None)
    assert summ["copies"]["rows"] == len(u3)
    assert len(seen["half"]) == len(u3) and _together(np.asarray(u3), seen["half"])
    assert set(np.unique(seen["half"]).tolist()) == {0, 1}


def test_whole_particle_mask_on_copies_warns(tmp_path):
    """A Modes3D mask on the whole symmetric particle with expanded copies repeats each particle once per operator:
    the job warns (never refuses) and says how much the mask overlaps its rotated copies."""
    prj, mj, k, u3, c3 = _project_copies(tmp_path / "p", n=600, mask="whole")
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False)
    summ = sp.state_pathway(prj, sp.state_pathway_job(prj, mj.id, s=s), s, log=lambda *a, **k: None)
    cp = summ["copies"]
    assert cp["focused"] is False and cp["mask_overlap"] > 0.9, cp
    assert any("not focused on one subunit" in w for w in summ["warnings"])


def test_mask_symmetry_overlap():
    box = 32
    assert sp.mask_symmetry_overlap(_blob(box, (0, 0, 0), 40.0), "C3") > 0.98
    assert sp.mask_symmetry_overlap(_blob(box, (0, 0, 5), 40.0), "C4") > 0.98      # on the axis, off centre
    assert sp.mask_symmetry_overlap(_blob(box, (8, 0, 0), 8.0), "C3") < 0.02
    assert sp.mask_symmetry_overlap(_blob(box, (8, 0, 0), 8.0), "C2") < 0.02
    assert sp.mask_symmetry_overlap(_blob(box, (6, 5, 4), 8.0), "D2") < 0.02
    # D2's 2-fold about x maps a blob on the x axis onto itself: one of its three other operators
    assert abs(sp.mask_symmetry_overlap(_blob(box, (8, 0, 0), 8.0), "D2") - 1 / 3) < 0.03


def _placed_two_chains(n=40, apix=2.0):
    m, _thin, _w = _two_chains()
    m.xyz = m.xyz - m.xyz.mean(0) + (n // 2) * apix
    return m


class _NoFiles:
    def find(self, name):
        return None


def test_presence_from_one_docked_placement(monkeypatch):
    """A newer job measures presence with the input model docked once and the same placement in every state's map (no
    fit per state): a chain whose density a state lacks reads absent there, its atoms outside the contour, and
    anchor_chain orders the route by it."""
    n, apix = 40, 2.0
    m = _placed_two_chains(n, apix)
    full = mv.model_map(m, n, apix).cpu().numpy()
    only_b = mv.model_map(mv.subset(m, np.flatnonzero(m.chain.astype(str) == "B")), n, apix).cpu().numpy()
    names = {"B": "first", "C": "second"}
    monkeypatch.setattr(sp, "dock_model", lambda *a, **k: dict(
        placed=m, flipped=False, names=names, mean_t=full, warnings=[],
        out=dict(model="two.pdb", atoms=len(m), frames_res_a=6.0, placement=dict(how="test"))))
    C = dict(kind="nonlinear", axes=[dict(key="z1")])
    L = dict(basins=[{}, {}])
    s = sp.StatePathwaySettings(model="two.pdb")
    P = sp.state_presence(None, _NoFiles(), s, C, L, apix, np.zeros(3), full, [full, only_b], [None, None],
                          log=lambda *a, **k: None)
    occ = P["occupancy"]
    assert occ["B"]["present"] == [True, True] and occ["C"]["present"] == [True, False], occ
    assert occ["C"]["inclusion"][0] > 0.5 > occ["C"]["inclusion"][1], occ["C"]
    assert "one placement" in P["occupancy_source"] and P["occupancy_varying"][0]["chain"] == "C"
    pres = sp.presence_of(P)
    d = sp.direction([0, 1], [dict(number=1), dict(number=2)], chain_presence=pres, anchor_chain="C",
                     anchor_chain_end="last")
    assert d["directed"] and d["route"] == [2, 1], d


def test_job_with_a_model_queues_the_models_of_its_states(tmp_path, monkeypatch):
    """A pathway given a model measures presence (one placement) and queues a Model along a motion job on its own
    states - the one model-fitting path; no models of its own, and set_anchor reads the new presence."""
    prj, mj, k, uid = _project(tmp_path / "p", n=3000)
    m = _placed_two_chains(24, 4.0)
    monkeypatch.setattr(sp, "dock_model", lambda project, job, s, C, mapix, morigin, mean_map, log=print: dict(
        placed=m, flipped=False, names={}, mean_t=mean_map, warnings=[],
        out=dict(model="two.pdb", atoms=len(m), chains=2, chain_names={}, frames_res_a=10.0,
                 placement=dict(how="test"))))
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False, model="two.pdb", iters=50)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    lines = []
    summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: lines.append(" ".join(map(str, a))))
    prj.set_status(j, "finished", summ)
    assert not [x for x in lines if "not measured" in x or "not queued" in x], lines
    assert "models" not in summ and set(summ["presence"]["occupancy"]) == {"B", "C"}
    assert summ["presence"]["density_route"]["coefficients"]           # (a linear latent model: exact along the route)
    mm_ = prj.job(summ["models_job"])
    assert mm_.type == "ModelMorph" and mm_.status == "queued" and mm_.params["frames"] == j.id
    assert mm_.params["model"] == "two.pdb" and mm_.params["iters"] == 50
    dr = sp.set_anchor(prj, j, 0, "C", "first")
    assert "chain C" in dr["reason"]
    # no models job could be queued: the summary says why (the page shows models_note), not only the run log
    from celeris import modelmorph as mm

    def refuse(*a, **k):
        raise RuntimeError("the catalog refused it")
    monkeypatch.setattr(mm, "queue_states_job", refuse)
    j2 = sp.state_pathway_job(prj, mj.id, s=s)
    summ2 = sp.state_pathway(prj, j2, s, log=lambda *a, **k: None)
    assert summ2["models_job"] is None and "not queued" in summ2["models_note"], summ2.get("models_note")
    assert "the catalog refused it" in summ2["models_note"] and "Models of the states" in summ2["models_note"]


def test_unreconstructed_state_on_the_reconstructions_grid(tmp_path):
    """A state with too few core particles for a reconstruction, beside reconstructed ones: its latent map is written on
    the reconstructions' box, pixel size and header origin (a region job's), its blob at the same place in A, and the
    warning names the state; without reconstructions the latent map is written as it is."""
    from celeris.maputil import read_mrc
    from celeris.modelval import _origin
    prj = Project(str(tmp_path / "p"))

    class _J:
        def out(self, name):
            return str(tmp_path / name)
    n, mapix, b_, apix_r, origin = 24, 80.0 / 24, 32, 2.5, (10.0, -20.0, 30.0)
    r = (np.arange(n) - n // 2) * mapix
    zz, yy, xx = np.meshgrid(r, r, r, indexing="ij")
    vmap = np.exp(-((xx - 10) ** 2 + yy ** 2 + zz ** 2) / 60.0).astype(np.float32)
    warns, lines = [], []
    p = sp.write_latent_state(prj, _J(), 2, vmap, mapix, (b_, apix_r, origin), warns, lines.append)
    a, ap = read_mrc(p)
    assert a.shape == (b_,) * 3 and abs(ap - apix_r) < 1e-4
    np.testing.assert_allclose(np.asarray(_origin(p, ap)), origin, atol=1e-3)
    pk = np.unravel_index(np.argmax(a), a.shape)                     # the blob 10 A along x from the centre voxel
    assert pk[1:] == (b_ // 2, b_ // 2 + 4) and pk[0] == b_ // 2, pk
    assert len(warns) == 1 and warns[0].startswith("state 3 ") and "cross-validated" in warns[0] and lines
    p2 = sp.write_latent_state(prj, _J(), 0, vmap, mapix, None, warns, lines.append)
    a2, ap2 = read_mrc(p2)
    assert a2.shape == (n,) * 3 and abs(ap2 - mapix) < 1e-4 and len(warns) == 1


def test_states_without_halves_named():
    from celeris import modelmorph as mm
    info = [dict(reconstructed=True), dict(reconstructed=False), dict(reconstructed=True)]
    assert mm._states_without_halves([3, 1, 2], [[0, 0], None, [0, 0]], info).startswith("state 1 has no half maps (no reconstruction")
    assert "states 3, 1" in mm._states_without_halves([3, 1, 2], [None, None, [0, 0]], info)
    assert "no reconstructions" in mm._states_without_halves([1, 2], [None, None], [dict(reconstructed=False)] * 2)


def test_one_sided_state_falls_back_to_its_latent_map_and_says_why(tmp_path, monkeypatch):
    """The job with reconstruct on (the default) where every state's core lies in one half set: reconstruct_groups
    makes no map of such a core, the state's map is the latent model's, and the warning said "too few core particles"
    for states of hundreds. It now gives the reason (modes.group_skip)."""
    from types import SimpleNamespace
    from celeris import abinitio as ab
    from celeris import jobs, modes
    n = 3000
    prj, mj, k, uid = _project(tmp_path / "p", n=n)
    real = sp.landscape                 # (without half sets: the halves set below would change the smoothing, so the cores)
    monkeypatch.setattr(sp, "landscape", lambda z, v, h, *a, **kw: real(z, v, None, *a, **kw))
    s0 = sp.StatePathwaySettings(bootstrap=2, reconstruct=False)       # the cores (the same landscape as below)
    j0 = sp.state_pathway_job(prj, mj.id, s=s0)
    sp.state_pathway(prj, j0, s0, log=lambda *a, **k: None)
    t0 = prj.table(j0, "particles").read()
    cls = dict(zip(np.asarray(t0["uid"]).tolist(), np.asarray(t0["cls"]).tolist()))
    half = np.array([0 if cls[u] == 0 else 1 for u in uid.tolist()], np.uint8)   # state 1's core: half set 1, others 2
    zero, movie = np.zeros(n, np.float32), (np.arange(n) // 30).astype(np.int64) + 1
    prj.table(prj.job(mj.params["poses"]), "particles").write(dict(
        uid=uid, rot=zero, tilt=zero, psi=zero, shift_x_a=zero, shift_y_a=zero, half=half), movie)
    seen = {}

    def groups(clf, idx, A, tt, labels, n_groups, hh, **kw):   # the real rule: no map of a one-sided group
        seen.update(labels=np.asarray(labels), hh=np.asarray(hh))
        out = [None if modes.group_skip(modes.group_halves(labels, hh, g)) else "map" for g in range(n_groups)]
        assert out == [None] * n_groups, out
        return out
    monkeypatch.setattr(modes, "reconstruct_groups", groups)
    monkeypatch.setattr(ab, "working_box", lambda clf, **kw: 24)
    monkeypatch.setattr(jobs, "_write_results", lambda *a, **kw: None)
    src = SimpleNamespace(apix=4.0, parts=None)
    posed = lambda project, job, C, s, log: dict(pj=None, qj=None, src=src, history=None, posed=None, img=None,  # noqa: E731
                                                 poses=dict(rot=zero, tilt=zero, psi=zero), t_start=np.zeros((n, 2)),
                                                 half=None, row=np.arange(n))
    session = lambda project, job, P, s, max_res, log: (None, SimpleNamespace(box_a=96.0, bmax=24), {})  # noqa: E731
    s = sp.StatePathwaySettings(bootstrap=2)
    assert s.reconstruct
    j = sp.state_pathway_job(prj, mj.id, s=s)
    summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: None, session=session, posed=posed)
    assert summ["states"] == 3 and summ["state_maps"] == [None] * 3 and "labels" in seen
    w = [x for x in summ["warnings"] if "no reconstruction of its own" in x]
    assert len(w) == 3 and not any("too few" in x for x in w), summ["warnings"]
    cores = {r["cls"]: r["particles"] for r in summ["class_table"]}
    for x in w:
        st = int(x.split()[1])
        assert f"{cores[st]:,} particles, all in half set {1 if st == 1 else 2}" in x and cores[st] >= modes.MIN_GROUP, (x, cores)
    for st in range(1, 4):
        assert j.find(f"class{st:02d}_map.mrc")
    # the shared rule
    assert modes.group_skip([12, 3]) == "15 particles, fewer than 20" and modes.group_skip([30, 2]) is None
    assert "all in half set 1" in modes.group_skip([40, 0]) and "all in half set 2" in modes.group_skip([0, 40])


def test_state_models_on_a_cluster_node_say_why():
    """A pathway run on a cluster node (its catalog copy makes no jobs) queues no models job and says so."""
    class _Node:
        remote = True
    lines = []
    name, why = sp.queue_state_models(_Node(), None, sp.StatePathwaySettings(model="two.pdb"), log=lines.append)
    assert name is None and "cluster node" in why and "Models of the states" in why
    assert lines and "cluster node" in lines[0]


def _cxc_files(cxc: str) -> list:
    """The files a ChimeraX script's open lines name, as ChimeraX resolves them (from the script's folder)."""
    out = []
    for line in open(cxc, encoding="utf-8"):
        if line.startswith("open "):
            out += [os.path.join(os.path.dirname(cxc), w) for w in line.split()[1:] if "." in w and "=" not in w]
    return out


def test_path_script_opens_the_frames_it_names(tmp_path):
    """path.cxc sits in the job folder and the frames in frames/: the script named them by their bare file names, so
    ChimeraX opened from the job folder found none. Every file the script opens exists where ChimeraX looks."""
    prj, mj, k, uid = _project(tmp_path / "p", n=3000)
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
    files = _cxc_files(j.find("path.cxc"))
    assert files and all(os.path.isfile(f) for f in files), files


def test_frame_files_are_results(tmp_path):
    """The per-frame maps in frames/ were not among the job's results (jobdata.outputs skipped the folder), so the
    Python API's outputs() / read() and MCP job_data could not reach them."""
    from celeris import jobdata
    prj, mj, k, uid = _project(tmp_path / "p", n=3000)
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
    names = {r["name"] for r in jobdata.outputs(prj.job(j.id))}
    assert "frames/frame_00.mrc" in names, sorted(names)
    assert jobdata.result_path(prj.job(j.id), "frames/frame_00.mrc") == os.path.join(j.path, "frames", "frame_00.mrc")


def test_uninformative_rows_are_left_out_with_or_without_deconvolution(tmp_path):
    """Particles whose posterior variance is near the prior's are left out of the landscape and get no state, with
    deconvolve on or off (their unshrunk coordinates would stretch the grid); the warning said "kept in the landscape"
    with deconvolve off. It says what the filter does, and the rows that entered are counted."""
    prj, mj, k, uid = _project(tmp_path / "p", n=3000)
    t = prj.table(mj, "particles").read()
    sd = np.asarray(t["mode_1_sd"], np.float32).copy()
    sd[:40] = 0.99                                      # posterior variance 0.98 of the prior: rejected by unshrink
    prj.table(mj, "particles").write(dict(uid=np.asarray(t["uid"]), mode_1=np.asarray(t["mode_1"], np.float32),
                                          mode_1_sd=sd), (np.arange(len(sd)) // 30).astype(np.int64) + 1)
    for dec in (False, True):
        s = sp.StatePathwaySettings(bootstrap=2, reconstruct=False, deconvolve=dec)
        j = sp.state_pathway_job(prj, mj.id, s=s)
        summ = sp.state_pathway(prj, j, s, log=lambda *a, **k: None)
        w = [x for x in summ["warnings"] if "carry almost no information" in x]
        assert w and w[0].startswith("40 particles") and "left out of the landscape" in w[0] and "kept" not in w[0], w
        assert summ["used"] == summ["particles"] - 40, (dec, summ["used"], summ["particles"])
        r = prj.table(j, "particles").read()
        out = np.isin(np.asarray(r["uid"]), np.asarray(t["uid"])[:40])
        probs = np.stack([np.asarray(r[f"prob_{k + 1}"]) for k in range(summ["states"])], 1)
        assert out.sum() == 40 and (np.asarray(r["cls"])[out] == -1).all() and (probs[out] == 0).all(), dec
        assert (probs[~out].sum(1) > 0).mean() > 0.95, dec


def test_coarse_state_maps_do_not_coarsen_the_recomputed_coordinates(tmp_path):
    """Noise posterior (the Modes3D E-step run again) with state_res_a 20 and reconstructions on loaded
    the particles to 20 A while the E-step used the latent model's 10 A band, so the recomputed coordinates (which
    replace the stored ones) came from spectra zero past 20 A - a map-output setting moved the landscape. The particles
    load to the band the E-step needs (0.9 x the filter); the reconstructions are capped at state_res_a
    (reconstruct_groups res_cap_a). Without the pass, or with state_res_a finer, the load is as before."""
    from types import SimpleNamespace
    prj, mj, k, uid = _project(tmp_path / "p", n=600)
    s = sp.StatePathwaySettings(bootstrap=2, reconstruct=True, noise="posterior", state_res_a=20.0)
    j = sp.state_pathway_job(prj, mj.id, s=s)
    seen = {}

    class Stop(Exception):
        pass

    def posed(project, job, C, s_, log):
        n = len(C["uid"])
        return dict(row=np.arange(n), src=SimpleNamespace(apix=1.0), poses={}, t_start=np.zeros((n, 2)), half=None,
                    posed=None)

    def session(project, job, P, s_, max_res, log):
        seen["max_res"] = max_res
        raise Stop
    for s_, want in ((s, 9.0),                                                # 0.9 x the Modes3D job's 10 A filter
                     (sp.StatePathwaySettings(bootstrap=2, noise="stored", state_res_a=20.0), 20.0),   # no E-step
                     (sp.StatePathwaySettings(bootstrap=2, noise="posterior", state_res_a=5.0), 5.0),  # finer: as asked
                     (sp.StatePathwaySettings(bootstrap=2, noise="posterior"), 2.0)):                  # default: Nyquist
        with pytest.raises(Stop):
            sp.state_pathway(prj, j, s_, log=lambda *a, **k: None, session=session, posed=posed)
        assert seen["max_res"] == pytest.approx(want), (s_, seen)


def _assign_reference(zhat, var, grid, w, labels, nb):
    """assign as it was written first: the whole (particles, points, dimensions) quadratic at once."""
    var = np.maximum(np.maximum(var, 1e-8), (np.asarray(grid.step) ** 2)[None] / 4)
    pts, lw, lab = grid.points(), np.log(np.maximum(w.ravel(), 1e-300)), labels.ravel()
    on = lw > -690
    pts, lw, lab = pts[on], lw[on], lab[on]
    onehot = np.zeros((len(lab), nb + 1))
    onehot[np.arange(len(lab)), np.where(lab >= 0, lab, nb)] = 1.0
    q = -0.5 * (((zhat[:, None, :] - pts[None]) ** 2) / var[:, None, :]).sum(2) + lw[None]
    q -= q.max(1, keepdims=True)
    e = np.exp(q)
    e /= e.sum(1, keepdims=True)
    return (e @ onehot)[:, :nb]


def test_assign_memory_follows_the_grid_not_the_dimensions(monkeypatch):
    """Three coordinates on a 24^3 grid: the basin probabilities are the direct formula's, and the working memory is
    two (chunk, points) arrays with the chunk sized from the point count (it held (particles, points, 3) at once)."""
    import tracemalloc
    rng = np.random.default_rng(3)
    n, m, nb = 400, 24, 4
    grid = sp.Grid(lo=np.full(3, -2.0), step=np.full(3, 4.0 / (m - 1)), n=(m, m, m))
    w = rng.random((m, m, m)) ** 4
    w[rng.random((m, m, m)) < 0.1] = 0.0                       # grid points without density are left out
    labels = rng.integers(-1, nb, (m, m, m))                   # -1: points above the cap, counted to no basin
    zhat = rng.normal(0, 1.2, (n, 3))
    var = rng.uniform(0.0, 0.3, (n, 3)) ** 2
    want = _assign_reference(zhat, var, grid, w, labels, nb)
    monkeypatch.setattr(sp, "ASSIGN_CELLS", 2 ** 21, raising=False)        # 151 particles a chunk: three chunks
    tracemalloc.start()
    got = sp.assign(zhat, var, grid, w, labels, nb)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert got.shape == (n, nb) and np.abs(got - want).max() < 1e-12, np.abs(got - want).max()
    assert peak < 64e6, f"{peak / 1e6:.0f} MB"                 # (2 x 2^21 x 8 = 34 MB + the points; before: > 130 MB)
    np.testing.assert_allclose(sp.assign(zhat, var, grid, w, labels, nb, chunk=37), want, atol=1e-12)


def test_assign_chunk_has_no_floor_and_keeps_wide_inputs(monkeypatch):
    """More grid points than a chunk's cells: one particle at a time (a floor of 64 particles held 64 x the bound),
    and longdouble measurements give the direct formula's longdouble numbers."""
    import tracemalloc
    rng = np.random.default_rng(4)
    n, m, nb = 80, 20, 3
    grid = sp.Grid(lo=np.full(3, -2.0), step=np.full(3, 4.0 / (m - 1)), n=(m, m, m))
    w = rng.random((m, m, m)) ** 4 + 1e-9
    labels = rng.integers(-1, nb, (m, m, m))
    zhat, var = rng.normal(0, 1.2, (n, 3)), rng.uniform(0.05, 0.3, (n, 3)) ** 2
    want = _assign_reference(zhat, var, grid, w, labels, nb)
    monkeypatch.setattr(sp, "ASSIGN_CELLS", m ** 3 // 2)                     # fewer cells than grid points
    tracemalloc.start()
    got = sp.assign(zhat, var, grid, w, labels, nb)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.abs(got - want).max() < 1e-12
    assert peak < 1.5e6, f"{peak / 1e6:.1f} MB"              # (points x (2 + nb + 1) x 8 = 0.4 MB; 64 a chunk: 8 MB)
    if np.finfo(np.longdouble).eps < np.finfo(np.float64).eps:
        zl, vl = zhat.astype(np.longdouble) + np.longdouble(1e-17), var.astype(np.longdouble)
        wl = _assign_reference(zl, vl, grid, w, labels, nb).astype(np.float64)
        assert np.array_equal(sp.assign(zl, vl, grid, w, labels, nb, chunk=n), wl)      # (worked in longdouble, as before)


def test_assign_by_axis_tables_equals_the_sum_in_logarithms():
    """assign's default path (one Gaussian table per grid axis, matrix products) gives the probabilities of the sum
    over every grid point in logarithms (chunk given: that path), in 2D and 3D, with points of no basin, points of
    zero density and particles outside the grid; a particle where the density underflows takes the logarithms."""
    from celeris.statepath_grid import Grid
    rng = np.random.default_rng(1)
    for d, g, n in ((2, 17, 400), (3, 9, 300)):
        grid = Grid(np.full(d, -2.0) + rng.uniform(0, .1, d), np.full(d, 4.0 / (g - 1)) * rng.uniform(.8, 1.2, d), (g,) * d)
        w = rng.random((g,) * d) ** 6
        w[w < 1e-4] = 0
        w /= w.sum()
        labels = rng.integers(-1, 3, (g,) * d)
        zhat, var = rng.uniform(-2.6, 2.6, (n, d)), rng.uniform(1e-4, 0.6, (n, d)) ** 2
        a = sp.assign(zhat, var, grid, w, labels, 3)
        b = sp.assign(zhat, var, grid, w, labels, 3, chunk=50)
        assert a.shape == (n, 3) and np.abs(a - b).max() < 1e-12
    grid = Grid(np.array([-2.0, -2.0]), np.array([4.0 / 31, 4.0 / 31]), (32, 32))
    w = np.full((32, 32), 1e-290)
    w[:3] = 1.0
    w /= w.sum()
    labels = (np.arange(32)[:, None] > 15).astype(int) * np.ones((1, 32), int)
    zhat, var = np.array([[1.9, 0.0], [-1.9, 0.0]]), np.full((2, 2), 1e-6)
    done = sp._assign_separable(zhat, np.maximum(var, (grid.step ** 2)[None] / 4), grid, w, labels, 2, np.zeros((2, 2)))
    assert done.tolist() == [False, True]            # (the first particle's density underflows as a product)
    a = sp.assign(zhat, var, grid, w, labels, 2)
    assert np.allclose(a, sp.assign(zhat, var, grid, w, labels, 2, chunk=1), atol=1e-12)
    assert np.allclose(a, [[0, 1], [1, 0]], atol=1e-9)


def test_persistence_neighbour_table_is_the_point_by_point_rule():
    """persistence_basins reads its neighbours from one table per grid shape: the same neighbours, in the same order,
    as _neighbours gives point by point (the order decides ties between basins of equal depth)."""
    for shape in ((7,), (4, 5), (3, 4, 2), (1, 3)):
        offs = sp._neighbour_offsets(shape)
        table = sp._offset_table(shape)
        assert len(table) == int(np.prod(shape))
        assert all(table[p] == sp._neighbours(p, shape, offs) for p in range(len(table)))


def test_modes_without_the_half_check_are_named_as_untested(tmp_path):
    """A Modes3D job run with half_check off has no half |cc| per mode: StatePathway with the modes left empty must say
    the modes were not tested (name them, or run the half check), not that none reproduces. Before, it raised "has no
    mode that reproduces between the half sets" - a statement about a test that never ran. Named modes run."""
    prj, mj, k, uid = _project(tmp_path / "p", n=600)
    summ = dict(prj.summary_of(mj))
    summ["modes"] = [dict(m, half_cc=None, status="not checked") for m in summ["modes"]]
    prj.set_status(mj, "finished", summ)
    mj = prj.job(mj.id)
    with pytest.raises(ValueError, match="without the half check"):
        sp.coordinates(prj, mj, sp.StatePathwaySettings(bootstrap=2, reconstruct=False), log=lambda *a: None)
    C = sp.coordinates(prj, mj, sp.StatePathwaySettings(bootstrap=2, reconstruct=False, modes="1"),
                       log=lambda *a: None)
    assert C["modes"] == [1]
