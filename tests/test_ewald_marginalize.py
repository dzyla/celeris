# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ewald sphere correction with pose marginalisation (refine_particles ewald= with marginalize > 1): every support
point of a particle is inserted as its two side bands, as a hard-pose insertion is. A marginalised
insertion that stays flat while the refinement's summary says the sign was applied loses resolution (EMPIAR-10216
Refine3D: marginalize 4, ewald -1, 1.98 A against 1.85 A without marginalize). On test_ewald.py's curved-sphere phantom images: with
marginalize 4 the matching sign recovers the phantom better than flat (band FSC 0.888 vs 0.856; a flat insertion
reads 0.856 with either sign) and the wrong sign worse (0.627), and the summary's
ewald record says what the insertion did. CPU, ~5 s (the module fixture is test_ewald.py's).

    CELERIS_DEVICE=cpu pytest -q tests/test_ewald_marginalize.py
"""
from types import SimpleNamespace

import torch

from celeris import abinitio as ab
from test_ewald import B, N, _fsc_band, data  # noqa: F401  (the module fixture: curved-sphere images of a phantom)


class _Loaded:
    """What refine_particles reads of a loaded Classifier2D, on test_ewald's spectra (n, B, B // 2 + 1)."""

    def __init__(self, d, X):
        self.dev, self.bmax, self.box_a = torch.device("cpu"), B, d.box_a
        self.ctf_p, self.optics = d.cp, d.opt
        self.p = SimpleNamespace(diameter_a=40.0, image_mask_a=-1.0)
        self.radius_a = 20.0
        self.devs = [self.dev]
        self.X = X

    def _fetch(self, idx, dev, b, **_):
        from celeris.engine import ft_resize
        return ft_resize(self.X[torch.as_tensor(idx)].to(dev), b)

    def _fetch_align(self, idx, dev, b, **_):
        return self._fetch(idx, dev, b)


def _refine(d, ewald, marginalize):
    clf = _Loaded(d, d.X)
    out = ab.refine_particles(clf, torch.arange(N), d.A.clone(), torch.zeros(N, 2), [d.truth.clone()], n_iter=2,
                              res_start=2 * d.box_a / B * 1.2, step_start=1.0, step_min=0.5, sym="C1", rescue_frac=0.0,
                              half=torch.arange(N) % 2, ewald=ewald, marginalize=marginalize, pad=2,
                              log=lambda *a: None)
    return out[0][0]


def test_marginalised_insertion_has_the_side_bands(data, monkeypatch):  # noqa: F811
    d = data
    seen = []
    ins0 = ab.Volume.insert

    def ins(self, x, w, A, kmax, ops=None, kz=None, **kw):
        seen.append(kz is not None)
        return ins0(self, x, w, A, kmax, ops=ops, kz=kz, **kw)
    monkeypatch.setattr(ab.Volume, "insert", ins)
    score = {}
    for e in (0.0, 1.0, -1.0):
        seen.clear()
        m = _refine(d, e, 4)
        score[e] = _fsc_band(m, d.truth)
        print("ewald", e, "band FSC to the phantom", round(score[e], 4), "side-band insertions", sum(seen), "of", len(seen))
        if e:
            assert seen and all(seen), "a marginalised insertion went in flat"
            assert getattr(ab.refine_particles, "last_ewald_flat", None) == set()
    assert score[1.0] > score[0.0] + 0.005, score            # the matching sign
    assert score[-1.0] < score[0.0] - 0.02, score            # the wrong sign is worse than none


def test_summary_says_what_was_applied():
    from celeris import jobs
    job = SimpleNamespace(out=lambda name: name)
    ab.refine_particles.last_ewald = None
    ab.refine_particles.last_ewald_flat = set()
    rep = {}
    e = jobs.ewald_summary(job, "-1", -1.0, "-1", 0.0197, 120.0, 300.0, 1.0, "t", 2.0, rep)["ewald"]
    assert e["applied"] == "-1" and "flat_insertions" not in e and not rep.get("warnings")
    ab.refine_particles.last_ewald_flat = {"soft_mass"}
    e = jobs.ewald_summary(job, "-1", -1.0, "-1", 0.0197, 120.0, 300.0, 1.0, "t", 2.0, rep)["ewald"]
    assert e["applied"] == "partly" and e["flat_insertions"] == ["soft_mass"]
    assert any("soft_mass" in w for w in rep["warnings"])
    rep = {}
    e = jobs.ewald_summary(job, "off", 0.0, "off", 0.0197, 120.0, 300.0, 1.0, "t", 2.0, rep)["ewald"]
    assert e["applied"] == "flat" and not rep.get("warnings")       # (ewald off: nothing to report)
    ab.refine_particles.last_ewald_flat = set()
