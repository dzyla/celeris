# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""CtfRefine / Polish: refusals (no GPU, small projects with noise stacks; the runs are refused
before any image is read)."""
import numpy as np
import pytest

from celeris.project import Project

Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


def _stack_project(tmp_path, n=40, box=32, apix=1.5):
    """Import + MotionCtf + Extract with real (noise) particle stacks on 2 micrographs: (project, motion job, extract,
    uids, movie ids per particle)."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    prj = Project(str(tmp_path / "p"))
    movies = []
    for i in range(2):
        f = tmp_path / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, bin=1, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for mid in mids:
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), apix, (4000, 4000),
                           pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=box, out_apix=apix, box_a_used=box * apix, particle_a=30.0,
                                     dark=True), [mc], "ex")
    rng = np.random.default_rng(0)
    uid, mov = [], []
    for i, mid in enumerate(mids):
        k = np.arange(n // 2)
        xy = np.stack([300.0 + 100.0 * (k % 10), 300.0 + 100.0 * (k // 10)], 1)
        uid.append(prj.add_particles(ex, mid, xy, rng.standard_normal((len(k), box, box)).astype(np.float32), apix,
                                     columns=dict(score=np.ones(len(k)))))
        mov.append(np.full(len(k), mid))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=box))
    return prj, prj.job(mc.id), prj.job(ex.id), np.concatenate(uid), np.concatenate(mov)


def _poses(prj, rj, uid, mov, cls=None, half=True, shift=0.0):
    n = len(uid)
    cols = dict(uid=np.asarray(uid, np.int64), rot=np.zeros(n, np.float32), tilt=np.full(n, 90.0, np.float32),
                psi=np.zeros(n, np.float32), shift_x_a=np.full(n, shift, np.float32),
                shift_y_a=np.zeros(n, np.float32), fit=np.ones(n, np.float32), used=np.ones(n, bool))
    if half:
        cols["half"] = (np.arange(n) % 2).astype(np.uint8)
    if cls is not None:
        cols["cls"] = np.asarray(cls, np.int16)
    prj.table(rj, "particles").write(cols, np.asarray(mov, np.int64))


# ------------------------------------------------------------------------------------------------ CtfRefine
def test_empty_class_or_no_matching_particle_is_refused(tmp_path):
    """A class number that is valid but empty (class 2 of a HeteroRefine whose particles are all in class 1), or poses
    that match none of the images: CtfRefine indexed an empty pose array (IndexError) or went on with no particle, and
    Polish polished nothing. Both refuse, naming the refinement and class."""
    from celeris.ctfrefine import run_ctf_refine
    from celeris.polish import _particles
    prj, mc, ex, uid, mov = _stack_project(tmp_path)
    rj = prj.new_job("HeteroRefine", dict(particles=ex.id, sym="C1"), [ex], "two")
    _poses(prj, rj, uid, mov, cls=np.zeros(len(uid)))
    prj.set_status(rj, "finished", dict(resolution_a=3.5, sym="C1"))
    keep = {k: ex.params[k] for k in ("micrographs", "box", "out_apix", "box_a_used", "particle_a", "dark")}
    c = prj.new_job("CtfRefine", dict(refine=rj.id, particles=ex.id, cls=2, **keep), [rj], "empty")
    with pytest.raises(ValueError, match="two class 2 holds no particles"):
        run_ctf_refine(prj, c.id, log=Q)
    p = prj.new_job("Polish", dict(refine=rj.id, particles=ex.id, cls=2, **keep), [rj], "empty")
    with pytest.raises(ValueError, match="two class 2 holds no particles"):
        _particles(prj, prj.job(p.id), Q)
    other = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "other")
    _poses(prj, other, uid + 10 ** 9, mov)                     # poses of other particles only
    prj.set_status(other, "finished", dict(resolution_a=3.5, sym="C1"))
    c = prj.new_job("CtfRefine", dict(refine=other.id, particles=ex.id, **keep), [other], "none")
    with pytest.raises(ValueError, match="none of the particles of .* have a pose in"):
        run_ctf_refine(prj, c.id, log=Q)


def test_polish_frame_fit_shells_stay_within_max_res():
    """The frame-weight fit never uses a shell past the refinement's resolution (the half maps are low-passed there):
    a 64 A box at max_res 40 A has one shell (64 A) within it, so scales only; a box with none is refused."""
    import torch
    from celeris.polish import _frame_bfactors, frame_fit_shells
    box_a = 64.0
    k_a = torch.arange(33, dtype=torch.float32) / box_a
    fit = frame_fit_shells(k_a, 40.0)
    assert torch.nonzero(fit).flatten().tolist() == [1]
    assert float(k_a[fit].max()) <= 1 / 40.0
    for res in (3.0, 8.0, 25.0, 31.0):
        f = frame_fit_shells(k_a, res)
        assert int(f.sum()) >= 2 and float(k_a[f].max()) <= 1 / res + 1e-7 and not bool(f[0])
    assert int(frame_fit_shells(torch.arange(17, dtype=torch.float32) / 32.0, 40.0).sum()) == 0
    y = torch.tensor([[2.0], [4.0], [1.0]])
    s, B, c = _frame_bfactors(y, torch.ones(1), k_a[fit])
    assert torch.allclose(s, torch.tensor([0.5, 1.0, 0.25])) and torch.all(B == 0) and torch.allclose(c, torch.tensor([4.0]))


def test_polish_frame_weights_never_zero_without_positive_signal():
    """A one-shell fit whose frames all correlate negatively with the reference: unit scales and unweighted sums, never
    zero weights (blank particles); a normal fit keeps its matched filter."""
    import torch
    from celeris.polish import _frame_bfactors, frame_weights
    k_a = torch.arange(33, dtype=torch.float32) / 64.0
    sig2 = torch.full((3, 33), 2.0)
    s, B, c = _frame_bfactors(torch.tensor([[-2.0], [-4.0], [-1.0]]), torch.ones(1), k_a[1:2])
    c_all = torch.full((33,), float(c[0]))
    lines = []
    s2, B2, c2, a_mod, w = frame_weights(s, B, c_all, k_a, sig2, lines.append)
    assert torch.all(w == 1) and torch.all(a_mod == 1) and torch.all(s2 == 1) and torch.all(B2 == 0)
    assert lines and "unweighted" in lines[0]
    s3, _, _, a3, w3 = frame_weights(torch.tensor([1.0, 0.5, 0.25]), torch.zeros(3), torch.ones(33), k_a, sig2, lines.append)
    assert len(lines) == 1 and torch.all(w3 > 0) and float(w3[0, 1]) > float(w3[2, 1])


def test_polish_coarse_refinement_warning():
    """No resolution limit by default; a refinement coarser than 4.5 A gets a warning with the evidence, finer none."""
    from celeris.polish import COARSE_NOTE_A, PolishSettings, coarse_note
    assert PolishSettings().min_resolution_a == 0.0
    assert coarse_note(None) is None and coarse_note(3.0) is None and coarse_note(COARSE_NOTE_A) is None
    w = coarse_note(8.0)
    assert w and "8.00 A" in w and "not established" in w and "min_resolution_a" in w
