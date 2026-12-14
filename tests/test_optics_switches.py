# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine's separate aberration switches, higher orders and resets (version 2 of its settings):

  - old jobs' and old callers' fit_beam_tilt / fit_even mean what they meant (settings migrate, coerce's renamed);
  - the odd / even bases of higher order (odd_zernike 5, even_zernike 6) keep the lower order's coefficients as a
    prefix, and RELION's Zernike vectors of those orders round-trip through export and import;
  - compose and inverse at order 5 (exact: homogeneous odd polynomials keep their order under a linear map);
  - fit_odd / fit_even fit only the families asked for and hold the others;
  - reset_* masks the corrections of the jobs above in pending_optics / chain_even / optics_chain, and takes them out
    of images whose stacks carry them (polish._undo).

    CELERIS_DEVICE=cpu pytest -q tests/test_optics_switches.py
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

from celeris import optics as op
from celeris.engine import Optics

sys.path.insert(0, os.path.dirname(__file__))
from test_optics_heldout import _particles, setup  # noqa: E402,F401  (setup: the module fixture)

OPTICS = Optics(300.0, 2.7, 0.1)


class _Job:
    def __init__(self, params):
        self.params = params


def test_old_switches_migrate():
    from celeris import ctfrefine as cr
    from celeris.jobspec import coerce, settings_of
    s = settings_of(_Job(dict(fit_beam_tilt=False, fit_even=True, fit_mag=True)), cr.CtfRefineSettings)
    assert (s.fit_tilt, s.fit_trefoil, s.fit_spherical, s.fit_astig4, s.fit_tetrafoil) == (False, False, True, True, True)
    assert s.odd_families() == [] and s.even_families() == ["spherical", "astig4", "tetrafoil"]
    s = settings_of(_Job({}), cr.CtfRefineSettings)                       # an old job without them: the defaults
    assert s.odd_families() == ["tilt", "trefoil"] and s.even_families() == []
    v = coerce(cr.CtfRefineSettings, dict(fit_beam_tilt="no", fit_trefoil="yes"))     # a new name wins over an old one
    assert v == dict(fit_tilt=False, fit_trefoil=True)
    s = settings_of(_Job(dict(fit_tilt=False, settings_version=2)), cr.CtfRefineSettings)
    assert not s.fit_tilt and s.fit_trefoil


def test_basis_orders_and_families():
    u, th = torch.rand(50), torch.rand(50) * 6.28
    assert (op.n_odd(3), op.n_odd(5), op.n_even(4), op.n_even(6)) == (6, 12, 8, 15)
    assert torch.allclose(op.odd_terms(u, th, 5)[:6], op.odd_terms(u, th, 3))
    assert torch.allclose(op.even_terms(u, th, 6)[:8], op.even_terms(u, th, 4))
    assert list(op.family_mask(6, True, ("tilt",))) == [False, False, True, True, False, False]
    assert op.family_mask(12, True, ("trefoil",)).sum() == 2 + 4                    # (3, 3) and (5, 3), (5, 5)
    assert list(op.family_mask(8, False, ("spherical",))) == [False, False, False, True] + [False] * 4
    assert op.family_mask(15, False, ("tetrafoil",)).sum() == 2 + 4                  # (4, 4) and (6, 4), (6, 6)
    f = op.OpticsFit(mag=[[1.01, 0.0], [0.0, 1.0]], odd=[list(range(1, 13))], even=list(range(1, 16)), s_max=0.3)
    m = op.masked(f, ("tilt", "spherical", "mag"))
    assert m.mag == np.eye(2).tolist() and m.odd[0][2:4] == [0.0, 0.0] and m.odd[0][4:6] == [5.0, 6.0]
    assert m.even[3] == 0.0 and m.even[4] == 5.0 and m.even[8] == 0.0 and m.even[9] == 10.0       # (u^6: index 8)
    assert op.reset_terms(dict(reset_tilt=True, reset_mag=True, fit_tilt=True)) == {"tilt", "mag"}


def test_odd_zernike_order5_round_trip():
    g = np.random.default_rng(1)
    c = g.normal(0, 1, 12)
    c[:2] = 0.0
    z = op.zernike_from_odd(c, 0.35)
    assert len(z) == 12
    assert np.allclose(op.odd_from_zernike(z, 0.35), c, atol=1e-8)
    back = op.odd_from_relion({"rlnOddZernike": z}, OPTICS, 0.35)                 # through the importer
    assert np.allclose(back, c, atol=1e-8)


def test_export_import_order5_and_6():
    """A fit of order 5 / 6 written as RELION optics values (export.relion_odd_zernike, relion_even_values) and read
    back (optics.odd_from_relion, even_from_relion) gives the same phases."""
    from celeris import export as ex
    g = np.random.default_rng(2)
    sm = 1 / 3.0
    odd = [0.0, 0.0] + list(g.normal(0, 0.5, 10))
    fit = op.OpticsFit(mag=np.eye(2).tolist(), odd=[odd], even=[0.0] * 15, s_max=sm)
    tx, ty, z = ex.relion_odd_zernike(fit, 0, OPTICS)
    assert len(z) == 12
    back = op.odd_from_relion({"rlnBeamTiltX": tx, "rlnBeamTiltY": ty, "rlnOddZernike": z}, OPTICS, sm)
    x, y = op._polar(sm)
    ph = lambda c: op.basis_np(x, y, sm, op.odd_order(len(c)), True)[:, 2:] @ np.asarray(c)[2:]   # noqa: E731
    assert np.abs(ph(back) - ph(odd)).max() < 1e-6
    u4 = list(g.normal(0, 0.5, 12))                                                    # 5 u^4, 7 u^6 terms at sm
    z = ex.relion_even_values((u4, sm), None, OPTICS)
    assert len(z) == 16
    u4b, s2, c0 = op.even_from_relion(z)
    assert np.allclose(op.u4_scale(u4b, 1.0, sm), u4, atol=1e-6) and np.allclose(s2, 0, atol=1e-6) and abs(c0) < 1e-6


def test_compose_and_inverse_order5():
    g = np.random.default_rng(3)
    M1 = np.array([[1.004, 0.002], [0.001, 0.997]])
    f1 = op.OpticsFit(mag=M1.tolist(), odd=[[0.0, 0.0] + list(g.normal(0, 0.5, 10))], even=[0.0] * 8, s_max=0.3)
    f2 = op.OpticsFit(mag=np.eye(2).tolist(), odd=[[0.0, 0.0] + list(g.normal(0, 0.5, 4))], even=[0.0] * 8, s_max=0.3)
    tot, grp = op.compose([f1, f2], [np.zeros(3, np.int64), np.zeros(3, np.int64)])
    assert len(tot.odd[0]) == 12 and list(grp) == [0, 0, 0]
    x, y = op._polar(0.3)
    q = M1 @ np.stack([x, y])
    want = (op.basis_np(x, y, 0.3, 5, True)[:, 2:] @ np.asarray(f1.odd[0])[2:]          # phi1(k) + phi2(M1 k)
            + op.basis_np(q[0], q[1], 0.3, 3, True)[:, 2:] @ np.asarray(f2.odd[0])[2:])
    assert np.abs(op.basis_np(x, y, 0.3, 5, True) @ np.asarray(tot.odd[0]) - want).max() < 1e-8
    ident, _ = op.compose([f1, op.inverse(f1)], [np.zeros(1, np.int64)] * 2)
    assert np.allclose(ident.mag, np.eye(2), atol=1e-12) and np.abs(ident.odd[0]).max() < 1e-8


def _truth(s_max):
    lam, cs = OPTICS.wavelength, OPTICS.cs_mm * 1e7
    coma = 2 * math.pi * cs * lam ** 2 * s_max ** 3
    return op.OpticsFit(mag=np.eye(2).tolist(), odd=[[0.0, 0.0, coma * 0.6e-3, coma * -0.4e-3, 0.8, -0.5]],
                        even=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.8], s_max=s_max)


def test_partial_fits_hold_the_rest(setup):
    """A fit of trefoil alone leaves the tilt terms where they started (0) and finds the trefoil; tetrafoil alone holds
    the spherical term at the start given (even0)."""
    tr = _truth(setup["s_max"])
    d = _particles(setup, tr, seed=7)
    f = op.refine_optics(d, ("odd",), log=lambda *a: None, free_odd=["trefoil"])
    assert f.odd[0][2:4] == [0.0, 0.0]
    sc = (d.s_max / tr.s_max) ** 3
    assert abs(f.odd[0][4] - 0.8 * sc) < 0.15 and abs(f.odd[0][5] + 0.5 * sc) < 0.15, f.odd
    f = op.refine_optics(d, ("even",), log=lambda *a: None, even_nuisance=False, free_even=["tetrafoil"],
                         even0=[0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0])
    assert f.even[3] == pytest.approx(0.3) and f.even[4:6] == [0.0, 0.0]
    assert abs(f.even[7] - 0.8 * (d.s_max / tr.s_max) ** 4) < 0.2, f.even
    m = op.measure_all(d, f, nuisance=False, free_even=["tetrafoil"])       # the report measures every family
    assert abs(m.even[3] - 1.0 * (d.s_max / tr.s_max) ** 4) < 0.3, m.even


# ------------------------------------------------------------------------------------------------- resets in chains
class _J:
    def __init__(self, id, type, params, optics=None):
        self.id, self.type, self.params, self.name, self.optics = id, type, params, f"{id:03d}_{type}", optics


class _P:
    def __init__(self, jobs):
        self.jobs = {j.id: j for j in jobs}

    def job(self, ref):
        return self.jobs[int(ref)]

    def summary_of(self, j):
        return {"optics": j.optics} if j.optics is not None else {}

    def table(self, j, name):                   # (no optics_group column: every particle in group 0)
        return type("T", (), {"columns": []})()


def _fit(seed=0):
    g = np.random.default_rng(seed)
    return op.OpticsFit(mag=[[1.003, 0.001], [0.001, 0.998]], odd=[[0.0, 0.0] + list(g.normal(0, 0.3, 4))],
                        even=[0.0, 0.0, 0.0, 0.7, 0.2, -0.1, 0.3, 0.05], s_max=0.3)


def test_reset_masks_the_chain():
    from celeris import polish as po
    f = _fit()
    fly = dict(f.to_json(), corrected=True, images="on_the_fly", even_applied=True)
    stk = dict(f.to_json(), corrected=True, images="stacks", even_applied=False)
    jobs = [_J(1, "Extract", {}), _J(2, "CtfRefine", {"particles": 1}, fly),
            _J(3, "CtfRefine", {"particles": 2, "reset_tilt": True, "reset_spherical": True},
               dict(_fit(1).to_json(), corrected=False, images="none", even_applied=False)),
            _J(4, "CtfRefine", {"particles": 3}, fly),
            _J(5, "CtfRefine", {"particles": 1}, stk),
            _J(6, "CtfRefine", {"particles": 5, "reset_trefoil": True, "reset_mag": True}, fly)]
    p = _P(jobs)
    pend = po.pending_optics(p, p.job(3))
    assert [c.name for c, _ in pend] == ["002_CtfRefine"]
    assert pend[0][1].odd[0][2:4] == [0.0, 0.0] and pend[0][1].odd[0][4:6] == f.odd[0][4:6]   # tilt dropped by 3
    assert pend[0][1].mag == f.mag
    ev = po.chain_even(p, p.job(3))
    assert ev[0][0] == 0.0 and ev[0][1:] == f.even[4:]                              # spherical dropped
    # a reader resetting more (a CtfRefine reading job 2 with its own reset): cut given
    pend = po.pending_optics(p, p.job(2), cut={"mag"})
    assert pend[0][1].mag == np.eye(2).tolist() and pend[0][1].odd[0][2:4] == f.odd[0][2:4]
    # job 4 (on job 3, no resets of its own): job 2 still masked by job 3's resets; its own fit whole
    pend = po.pending_optics(p, p.job(4))
    assert [c.name for c, _ in pend] == ["002_CtfRefine", "004_CtfRefine"]
    assert pend[0][1].odd[0][2:4] == [0.0, 0.0] and pend[1][1].odd[0][2:4] == f.odd[0][2:4]
    assert po.chain_even(p, p.job(4))[0] == f.even[3:]                            # the latest even job's whole phase
    # job 6 on stacks (job 5) that carry trefoil and magnification: they are taken out first
    pend = po.pending_optics(p, p.job(6))
    assert [c.name for c, _ in pend] == ["005_CtfRefine", "005_CtfRefine", "006_CtfRefine"]
    z = np.zeros(1, np.int64)
    tot, _ = op.compose([f] + [x for _, x in pend], [z] * 4)                  # the stacks' correction, then these
    want, _ = op.compose([op.masked(f, {"trefoil", "mag"}), f], [z, z])     # job 5's fit without them, then job 6's
    assert np.allclose(tot.mag, want.mag, atol=1e-10) and np.allclose(tot.odd, want.odd, atol=1e-7)
    assert po.particle_optics(p, p.job(6), z)["ctf_mag"] is not None
    assert [c.name for c, _ in po.optics_chain(p, p.job(6))] == ["005_CtfRefine", "006_CtfRefine"]
    assert po.optics_chain(p, p.job(6))[0][1].mag == np.eye(2).tolist()
