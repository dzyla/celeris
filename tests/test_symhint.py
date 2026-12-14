# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Suggest symmetry (symhint.py): synthetic maps of every kind of group, turned to an arbitrary orientation, are
ranked with their own group first and suggested; a map with no symmetry gets no suggestion; a helix is reported as
helical with no point group; the rotation curve from the azimuthal power equals the real-space correlation; the job
end to end (table, figure, summary) and that it holds nothing another job takes. CPU or GPU, ~1 min on a CPU.

    pytest -q tests/test_symhint.py
"""
import numpy as np
import pytest
import torch

from celeris import abinitio as ab
from celeris import jobs, symhint as sh
from celeris.maputil import write_mrc
from celeris.project import Project

B, APIX = 48, 2.5
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log
TURN = ab.euler_to_matrix(torch.tensor([37.0]), torch.tensor([61.0]), torch.tensor([-23.0]))[0].double().numpy()


def _blobs(b, pts, sig=1.6):
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for p, a in pts:
        v += a * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * sig * sig))
    return v


def _map(group, seed=0, n=6):
    """n blobs at random, copied by the group's rotations, the whole turned off the box axes."""
    rng = np.random.default_rng(seed)
    base = [(rng.uniform(-9, 9, 3) + np.array([4.0, 2.0, 0.0]), rng.uniform(0.6, 1.2)) for _ in range(n)]
    ops = ab.symmetry_ops(group).double().numpy()
    return _blobs(B, [(TURN @ (R @ p), a) for R in ops for p, a in base])


def _helix(twist=37.0, rise=2.6, radius=8.0):
    pts = []
    for k in range(-14, 15):
        t = np.radians(twist * k)
        for dr, dt, dz, a in ((0.0, 0.0, 0.0, 1.0), (3.5, 0.25, 2.0, 0.7), (-2.5, -0.2, 1.0, 0.5)):   # a polar subunit
            pts.append((TURN @ np.array([(radius + dr) * np.cos(t + dt), (radius + dr) * np.sin(t + dt), rise * k + dz]),
                        a))
    return _blobs(B, pts)


def _run(v, **kw):
    return sh.suggest(v, APIX, res_a=6.0, n_max=12, n_axes=800, log=Q, dev="cpu", **kw)


@pytest.mark.parametrize("group", ["C2", "C4", "C7", "D2", "D5", "T", "O", "I"])
def test_groups_found(group):
    r = _run(_map(group))
    assert r["suggestion"] == group
    first = r["groups"][0]
    assert first["group"] == group and first["holds"] and first["margin"] > 0.8
    assert not r["helical"]["helical"]
    held = {g["group"] for g in r["groups"] if g["holds"]}
    sub = {"C4": {"C2"}, "D2": {"C2"}, "D5": {"C5", "C2"}, "T": {"C3", "C2", "D2"}, "O": {"C4", "C3", "C2", "D4", "T"},
           "I": {"C5", "C3", "C2", "D5", "T"}}.get(group, set())
    assert sub <= held                                                           # its subgroups hold too
    assert all(sh._order(g) <= sh._order(group) for g in held)                  # nothing larger


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_symmetry_no_suggestion(seed):
    r = _run(_map("C1", seed=seed, n=14))
    assert r["suggestion"] is None and not any(g["holds"] for g in r["groups"])
    assert max(g["margin"] for g in r["groups"]) < sh.HOLD_MARGIN


def test_helix_is_helical():
    r = _run(_helix())
    hx = r["helical"]
    assert hx["helical"] and r["suggestion"] is None
    assert hx["screw_median"] - hx["unshifted_median"] > sh.HELIX_LIFT


@pytest.mark.parametrize("twist", [37.0, -37.0])
def test_screw_reports_the_helix_hand(twist):
    """The reported screw (turn, shift) maps the helix onto itself: a right-handed helix (twist > 0 with rise > 0)
    gives a turn and a shift of the same sign (turn taken in -180 .. 180), a left-handed one opposite signs."""
    hx = _run(_helix(twist=twist))["helical"]
    t = hx["best_turn_deg"] - 360 * (hx["best_turn_deg"] > 180)
    assert hx["helical"] and hx["best_shift_px"] != 0
    assert np.sign(t * hx["best_shift_px"]) == np.sign(twist)
    assert np.sign(hx["best_shift_a"]) == np.sign(hx["best_shift_px"])


def test_rotation_curve_is_the_real_space_correlation():
    from celeris.symalign import _rotmat, _scores
    v, mask, _ = sh.prepare(_map("C1", seed=4, n=10), APIX, 6.0, dev="cpu")
    x = (v - (v * mask).sum() / mask.sum()) * mask
    a = torch.tensor([[0.3, -0.5, 0.81]])
    a = a / a.norm()
    t = torch.tensor([0.4, 1.3, 2.9])
    c_f = sh.rotation_curve(sh.axis_spectra(x, a, n_phi=256), t)[0]
    c_r = _scores(v, mask, torch.stack([_rotmat(a, float(s))[0] for s in t]))
    assert torch.allclose(c_f, c_r, atol=0.03)                                  # (cylinder sampling vs voxels)


def test_group_ops_are_the_group():
    z = TURN[:, 2]
    for g, kw in (("C5", dict(z=z)), ("D3", dict(z=z, x=TURN[:, 0])), ("T", {}), ("O", {}), ("I", {})):
        if g in sh.POLY:
            n, deg = sh.POLY[g]
            ca = sh._canonical_axes(g, n)
            c2 = next(s * c for c in ca[1:] for s in (1, -1)
                      if abs(np.degrees(np.arccos(np.clip(ca[0] @ (s * c), -1, 1))) - deg) < 0.5)
            kw = dict(a1=TURN @ ca[0], a2=TURN @ c2)
        ops = sh.group_ops(g, **kw)
        ref = np.einsum("ij,sjk,lk->sil", TURN, ab.symmetry_ops(g).double().numpy(), TURN)
        assert len(ops) == sh._order(g)
        for R in ref:                                                           # the same set of rotations
            assert min(np.abs(R - S).max() for S in ops) < 1e-6


def test_job_end_to_end(tmp_path):
    import pandas as pd
    from celeris import jobinputs
    p = Project(str(tmp_path / "prj"))
    write_mrc(str(tmp_path / "map.mrc"), _map("D2").numpy(), APIX)
    im = jobs.new_job(p, "ImportMap", {}, dict(path=str(tmp_path / "map.mrc"), sym="C1"))
    jobs.registry()["ImportMap"].run(p, im, log=Q)
    j = jobs.new_job(p, "SymmetryHint", {"map": im.id}, dict(res_a=6.0, n_max=8))
    s = jobs.registry()["SymmetryHint"].run(p, j, log=Q)
    j = p.job(j.id)
    assert s["suggestion"] == "D2" and "D2" in s["holds"] and not s["helical"]
    for f in ("symmetry.png", "symmetry_candidates.csv", "symmetry.json"):
        assert j.find(f), f
    t = pd.read_csv(j.find("symmetry_candidates.csv"))
    assert t["group"].iloc[0] == "D2" and t["rank"].iloc[0] == 1 and bool(t["holds"].iloc[0])
    assert "suggested D2" in jobs.registry()["SymmetryHint"].key(s)
    assert jobinputs.holds(p, j) == set()                                        # nothing downstream takes it
    for bad in (dict(n_max=1), dict(res_a=1.0)):
        with pytest.raises(ValueError):
            sh.symmetry_hint_job(p, im.id, sh.SymmetryHintSettings(**bad))


def test_polyhedral_groups_whatever_n_max():
    r = sh.suggest(_map("O"), APIX, res_a=6.0, n_max=2, n_axes=800, log=Q, dev="cpu")
    assert r["suggestion"] == "O" and not any(g["group"] in ("C3", "C4") for g in r["groups"])


def test_subgroups_of_a_holding_group_are_implied():
    assert set(sh.subgroups("C8")) == {"C2", "C4"} and set(sh.subgroups("D3")) == {"C3", "C2"}
    assert set(sh.subgroups("D4")) == {"C2", "C4", "D2"} and "T" in sh.subgroups("I")
    rows = [dict(group="C24", order=24, holds=True), dict(group="C2", order=2, holds=False, evidence="none")]
    by = {r["group"]: r for r in rows}
    for r in [r for r in rows if r["holds"]]:
        for g in sh.subgroups(r["group"]):
            if g in by and not by[g]["holds"]:
                by[g].update(holds=True, evidence="implied", implied_by=r["group"])
    assert by["C2"]["holds"] and by["C2"]["implied_by"] == "C24"


def test_large_box_is_averaged_before_the_gpu():
    v = _map("C4")
    big = torch.nn.functional.interpolate(v[None, None], scale_factor=3, mode="trilinear")[0, 0]   # 144^3
    x, mask, info = sh.prepare(big, APIX / 3, 6.0, nb=24, dev="cpu")
    assert x.shape[0] == 24 and info["binned_apix"] == pytest.approx(APIX * 2, rel=0.05)
