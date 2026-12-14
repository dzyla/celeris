# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Edge cases of the latent jobs' shared pieces (modes.py, manifold.py, statepath.py, multibody.py) found by review:
group figures, small selections, labels and directions. CPU, a few seconds."""
import os

import numpy as np
import pytest
import torch

from celeris import modes as md


def test_latent_start_from_fewer_particles_than_latent_dimensions():
    """Manifold3D's PPCA start on fewer particles (ppca_particles 4) than latent dimensions (8): the reduced SVD has 4
    columns, the start must still be (n, d) with the missing directions filled (it assigned 4 columns into 8)."""
    from celeris.manifold import _init_latent
    c0 = torch.randn(4, 16, generator=torch.Generator().manual_seed(0))
    z, W, mu = _init_latent(c0, 8)
    assert z.shape == (4, 8) and W.shape == (16, 8) and mu.shape == (16,)
    z, W, mu = _init_latent(c0, 8, gram=torch.eye(16))
    assert z.shape == (4, 8) and W.shape == (16, 8)


def test_group_figure_without_any_map_is_skipped(tmp_path):
    """A ModeMaps run where no bin could be reconstructed (60 particles in 5 bins) has only None maps: the figure
    code built np.zeros_like(None) and failed after the reconstructions. Now there is no figure, and the job warns."""
    out = str(tmp_path / "map_views.png")
    assert md.groups_figure(out, [None] * 5, [f"bin {k}" for k in range(1, 6)], [12] * 5, [float("nan")] * 5, "t") is False
    import os
    assert not os.path.exists(out)


def test_tomo_colours_follow_the_rows_order(monkeypatch):
    """The subtomogram colour cache was keyed by the uid count and sum: a table rewritten with the same uids in another
    order got the old colours against the new rows. Now the key holds the rows in order."""
    from types import SimpleNamespace

    from celeris import latent as lt
    from celeris import tomo_modes
    order = [np.array([1, 2, 3])]
    monkeypatch.setattr(lt, "points", lambda project, job: dict(uid=order[0]))
    monkeypatch.setattr(lt, "_table_sig", lambda *a, **k: "same")
    monkeypatch.setattr(lt, "provider_of", lambda job: SimpleNamespace())

    def cov(project, v, uid, put, skipped):
        put("depth", "the depth", "continuous", np.asarray(uid, np.float64) * 10)
    monkeypatch.setattr(tomo_modes, "covariates", cov)
    prj, job = SimpleNamespace(root="/nowhere"), SimpleNamespace(id=987654)
    assert lt._tomo_values(prj, job)["depth"][1].tolist() == [10, 20, 30]
    order[0] = np.array([3, 1, 2])
    assert lt._tomo_values(prj, job)["depth"][1].tolist() == [30, 10, 20]


def test_half_embedding_uses_the_models_contrast_scale_rule(monkeypatch):
    """embed() placed particles in a half model with a contrast scale refitted per particle even when the model was
    fitted with per_particle_scale off: the half check scored another likelihood than the model's."""
    from types import SimpleNamespace

    from celeris import manifold as mf
    seen = []

    class Stop(Exception):
        pass

    def stats(*a, scale=True, **k):
        seen.append(scale)
        raise Stop
    monkeypatch.setattr(mf, "stats_pass", stats)
    monkeypatch.setattr(mf, "Band", lambda *a, **k: SimpleNamespace(shb=torch.zeros(1, dtype=torch.long)))
    clf = SimpleNamespace(dev=torch.device("cpu"))
    for fitted in (False, True):
        res = dict(maps=torch.zeros(2, 4, 4, 4), decoder=None, b=4, band_a=(40.0, 10.0), sigma2=torch.ones(3),
                   scale_fitted=fitted)
        with pytest.raises(Stop):
            mf.embed(res, clf, torch.arange(3), torch.eye(3).repeat(3, 1, 1), torch.zeros(3, 2))
    assert seen == [False, True]


def test_modes3d_page_does_not_report_an_unchecked_job_as_zero_reproducible():
    """A Modes3D job run with half_check off stores half_check None and no half_cc, but its key numbers said "0 of K
    modes reproduce in both half sets" and every mode row said "noise". Both now say the halves were not checked."""
    from pathlib import Path
    src = (Path(md.__file__).parent / "web" / "dash.js").read_text(encoding="utf-8")
    i = src.index("if (j.type === 'Modes3D' && Array.isArray(s.modes)) {")
    block = src[i:src.index("\n  }\n", i)]
    rep = block.index("modes reproduce in both half sets")
    assert "if (s.half_check)" in block[:rep] and "not checked" in block, block
    row = src[src.index("forEach(m => add('Mode ' + m.mode,"):]
    row = row[:row.index("\n")] + row[row.index("\n") + 1:row.index("\n", row.index("\n") + 1)]
    assert "halves not checked" in row and "m.half_cc == null" in row, row


def _consensus(root, n=40, box=24):
    """An Extract (uids only) and a finished Refine3D over it: enough for the latent jobs' make()."""
    from celeris.project import Project
    prj = Project(str(root))
    uid = np.arange(1, n + 1, dtype=np.int64) * 7919 + 3
    movie = (np.arange(n) // 10).astype(np.int64) + 1
    ex = prj.new_job("Extract", dict(note="uids only"), [], "test")
    prj.table(ex, "particles").write(dict(uid=uid), movie)
    prj.set_status(ex, "finished", dict(particles=n))
    ref = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "poses")
    zero = np.zeros(n, np.float32)
    prj.table(ref, "particles").write(dict(uid=uid, rot=zero, tilt=zero, psi=zero, shift_x_a=zero, shift_y_a=zero,
                                           half=(np.arange(n) % 2).astype(np.uint8)), movie)
    prj.write_mrc(ref.out("map.mrc"), np.zeros((box,) * 3, np.float32), 4.0)
    prj.set_status(ref, "finished", dict(particles=n, resolution_a=10.0, sym="C1"))
    return prj, ex, ref


def test_a_high_pass_finer_than_the_filter_is_refused(tmp_path):
    """highpass_a 6 with filter_res_a 8 leaves no frequency in the band: Modes3D's solve divided its batch size by the
    band's size (ZeroDivisionError) after the particles had loaded. The solve now says which cutoffs left the band
    empty. Settings whose band is not empty only through the filters' cosine edges (filter 8 A, high-pass 7.75 A) are
    still made: the band is judged where it is computed, on the working box."""
    from types import SimpleNamespace

    from celeris import jobs
    prj, ex, ref = _consensus(tmp_path / "p")
    for t in ("Modes3D", "Manifold3D"):
        jobs.new_job(prj, t, {"particles": ex.id, "poses": ref.id}, {"filter_res_a": 8.0, "highpass_a": 7.75})
    clf = SimpleNamespace(dev=torch.device("cpu"), box_a=240.0, bmax=32, p=SimpleNamespace(diameter_a=150.0),
                          envelope_a=0.0)
    with pytest.raises(ValueError, match="no frequency"):
        md.solve(clf, torch.arange(4), torch.eye(3).repeat(4, 1, 1), torch.zeros(4, 2), n_comp=1, filter_res_a=8.0,
                 highpass_a=6.0, log=lambda *a, **k: None)


class _Stop(Exception):
    pass


class _FakePosed:
    """What modes3d / mode_maps read of posed_rows' result before any image is loaded."""

    def __init__(self, uid, half=None):
        self.uid = np.asarray(uid, np.int64)
        self.n = len(self.uid)
        self.img = np.arange(self.n)
        self.half = None if half is None else np.asarray(half)
        self.pj = self.qj = self.src = None
        self.n_dup, self.dist, self.history = 0, 0.0, None
        self.poses = {}

    def like(self, v):
        return self

    def uid_copy(self):
        return self.uid, None

    def subset(self, sel):
        raise AssertionError("not expected here")

    def __getattr__(self, name):           # anything else: the run went past the check under test
        raise _Stop(name)


def _modes3d_job(prj, ex, ref, uid, z, n_modes=1, sym="C1"):
    mj = prj.new_job("Modes3D", dict(n_modes=n_modes, filter_res_a=10.0, particles=ex.id, poses=ref.id, mask=None,
                                     sym=sym), [ex, ref], "test")
    prj.table(mj, "particles").write(dict(uid=uid, **{f"mode_{k + 1}": np.asarray(z[:, k], np.float32)
                                                       for k in range(n_modes)}), np.ones(len(uid), np.int64))
    prj.set_status(mj, "finished", dict(particles=len(uid), n_modes=n_modes, filter_res_a=10.0, sym=sym,
                                        modes=[dict(mode=k + 1, sd=1.0, sd_rel_mean=0.1, half_cc=0.9, status="reproducible",
                                                    display_res_a=10.0) for k in range(n_modes)]))
    return mj


def test_modes3d_half_check_refuses_an_empty_half_before_loading(tmp_path, monkeypatch):
    """max_particles 1 (or any selection inside one half set) with the default half check: the full solve ran, then
    the empty half's normal equations were singular (torch.linalg.solve failed). Refused before the particles load."""
    from celeris import jobs
    prj, ex, ref = _consensus(tmp_path / "p")
    j = jobs.new_job(prj, "Modes3D", {"particles": ex.id, "poses": ref.id}, {"max_particles": 1})
    monkeypatch.setattr(md, "posed_rows", lambda *a, **k: _FakePosed([11], half=[0]))
    with pytest.raises(ValueError, match="both half sets"):
        md.modes3d(prj, prj.job(j.id), md.Modes3DSettings(max_particles=1), log=lambda *a, **k: None)


def test_mode_maps_clusters_of_one_particle_are_refused(tmp_path, monkeypatch):
    """The default kind (clusters) on a Modes3D result of one particle: the mixture's sample covariance of one point
    is NaN and Cholesky raised LinAlgError. Refused with the particle count."""
    prj, ex, ref = _consensus(tmp_path / "p")
    uid = np.array([11], np.int64)
    mj = _modes3d_job(prj, ex, ref, uid, np.array([[0.3, -0.1, 0.2]]), n_modes=3)
    j = md.mode_maps_job(prj, mj.id, md.ModeMapsSettings())
    monkeypatch.setattr(md, "posed_rows", lambda *a, **k: _FakePosed(uid))
    with pytest.raises(ValueError, match="clusters need at least"):
        md.mode_maps(prj, prj.job(j.id), md.ModeMapsSettings(), log=lambda *a, **k: None)
    # the same on tilt stacks (dispatched before the SPA check: the mixture's probabilities came out NaN)
    from types import SimpleNamespace

    from celeris import tomo_modes, tomo_refine
    monkeypatch.setattr(tomo_modes, "is_tomo", lambda *a, **k: True)
    monkeypatch.setattr(tomo_modes, "check_input", lambda *a, **k: SimpleNamespace(params={}))
    monkeypatch.setattr(tomo_refine.TomoSet, "load", classmethod(lambda cls, *a, **k: SimpleNamespace(uid=uid)))
    monkeypatch.setattr(tomo_refine, "scales_ignored", lambda *a, **k: None)
    monkeypatch.setattr(md, "gmm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("mixture reached")))
    with pytest.raises(ValueError, match="clusters need at least"):
        md.mode_maps(prj, prj.job(j.id), md.ModeMapsSettings(), log=lambda *a, **k: None)


def test_mode_maps_bins_of_tied_coordinates_keep_equal_counts():
    """Five bins of 20 particles with one coordinate value: the quantile edges coincide and every particle went into
    bin 5 (four advertised bins empty); a tie at a single edge put all its particles above it. Ties at an edge are
    now cut by rank; distinct coordinates bin exactly as before."""
    lab, _ = md.quantile_bins(np.zeros(20), md.ModeMapsSettings().n_bins)
    assert np.bincount(lab, minlength=5).tolist() == [4, 4, 4, 4, 4]
    # a tie straddling one edge only (edges 0, 1, 3 do not coincide): 1 and 7 before
    lab, _ = md.quantile_bins(np.array([0, 1, 1, 1, 1, 1, 2, 3.0]), 2)
    assert np.bincount(lab, minlength=2).tolist() == [4, 4]
    # four tied rows in the default five bins: all four went into bin 5; now one per bin (one bin must stay empty)
    lab, _ = md.quantile_bins(np.zeros(4), 5)
    assert np.bincount(lab, minlength=5).max() == 1, lab
    v = np.random.default_rng(0).normal(size=1001)
    edges = np.quantile(v, np.linspace(0, 1, 6))
    lab, e2 = md.quantile_bins(v, 5)
    assert np.array_equal(lab, np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, 4)) and np.array_equal(edges, e2)


def test_mode_maps_runner_resolves_an_empty_symmetry(tmp_path, monkeypatch):
    """Change settings stores a cleared Symmetry as "" (make() resolves it to the Modes3D job's, the edit does not); the
    runner passed "" on to the reconstructions (symmetry_ops indexed the empty string). The runner resolves it."""
    from celeris import tomo_modes
    prj, ex, ref = _consensus(tmp_path / "p")
    uid = np.arange(1, 41, dtype=np.int64) * 7919 + 3
    mj = _modes3d_job(prj, ex, ref, uid, np.zeros((40, 1)), sym="D2")
    j = md.mode_maps_job(prj, mj.id, md.ModeMapsSettings(kind="bins"))
    assert j.params["sym"] == "D2"
    prj.update_params(prj.job(j.id), sym="")                       # (as scheduler.change_settings writes the field)
    seen = {}

    def tomo(project, job, s, *a, **k):
        seen["sym"] = s.sym
        raise _Stop
    monkeypatch.setattr(tomo_modes, "is_tomo", lambda *a, **k: True)
    monkeypatch.setattr(tomo_modes, "tomo_mode_maps", tomo)
    from celeris.jobspec import settings_of
    with pytest.raises(_Stop):
        md.mode_maps(prj, prj.job(j.id), settings_of(prj.job(j.id), md.ModeMapsSettings), log=lambda *a, **k: None)
    assert seen["sym"] == "D2"


def test_mode_maps_path_refuses_a_mode_list(tmp_path):
    """kind path with modes [1] on a two-mode Modes3D: the runner checked the list and then moved along both modes'
    coordinates of the path's points ("Modes used" had no effect). Refused when made and when run."""
    prj, ex, ref = _consensus(tmp_path / "p")
    uid = np.arange(1, 41, dtype=np.int64) * 7919 + 3
    mj = _modes3d_job(prj, ex, ref, uid, np.zeros((40, 2)), n_modes=2)
    with pytest.raises(ValueError, match="leave modes empty"):
        md.mode_maps_job(prj, mj.id, md.ModeMapsSettings(kind="path", path="0 0; 1 1", modes=(1,)))
    j = md.mode_maps_job(prj, mj.id, md.ModeMapsSettings(kind="path", path="0 0; 1 1"))
    with pytest.raises(ValueError, match="leave modes empty"):
        md.mode_maps(prj, prj.job(j.id), md.ModeMapsSettings(kind="path", path="0 0; 1 1", modes=(1,)),
                     log=lambda *a, **k: None)


def test_group_reconstruction_needs_both_half_sets():
    """reconstruct_groups (ModeMaps bins / clusters, Manifold3D clusters, StatePathway cores) checked only a group's
    size: 25 particles all in half set 1 got a zero half map 2, an FSC against it and an FSC-weighted map. Such a
    group is not reconstructed (None, as a group under 20 particles), before any image is read."""
    from types import SimpleNamespace

    class Clf(SimpleNamespace):
        def _fetch(self, *a, **k):
            raise AssertionError("an image was read for a group with an empty half set")
    clf = Clf(dev=torch.device("cpu"), box_a=96.0, bmax=16, p=SimpleNamespace(diameter_a=60.0), envelope_a=0.0)
    n = 25
    out = md.reconstruct_groups(clf, torch.arange(n), torch.eye(3).repeat(n, 1, 1), torch.zeros(n, 2),
                                np.zeros(n, np.int64), 1, np.zeros(n, np.int64), log=lambda *a, **k: None)
    assert out == [None]


def test_basis_only_settings_are_refused_for_elastic(tmp_path):
    """The basis model's decoder settings (n_basis, epochs, hidden, layers) did nothing with model elastic but were
    taken, and n_basis went into the label and summary as if used; the elastic-only ones did nothing with basis.
    Each is refused where it does nothing (uimeta.WHEN), and the elastic label names no basis maps."""
    from celeris import jobs
    prj, ex, ref = _consensus(tmp_path / "p")
    ins = {"particles": ex.id, "poses": ref.id}
    for k, v in (("n_basis", 8), ("epochs", 10), ("hidden", 64), ("layers", 2)):
        with pytest.raises(ValueError, match=k):
            jobs.new_job(prj, "Manifold3D", ins, {"model": "elastic", "latent_dim": 3, k: v})
    with pytest.raises(ValueError, match="elastic_bins"):
        jobs.new_job(prj, "Manifold3D", ins, {"elastic_bins": 20})
    j = jobs.new_job(prj, "Manifold3D", ins, {"model": "elastic", "latent_dim": 2})
    assert "elastic" in j.label and "_M" not in j.label


def test_explorer_class_numbers_follow_the_table_format(tmp_path):
    """ModeMaps bins with bin 1 empty: the table's 0-based labels 1, 2 were turned 1-based only when label 0 occurred,
    so the points read bins 1 and 2 while the class cards were 2 and 3; Manifold3D's 0-based labels went to the page
    as they were. Jobs now say cls_base 0 and are converted exactly; older jobs (no marker; early Manifold3D tables were
    1-based) by the base their class table's particle counts fit (read otherwise, unmarked bins show 1, 2 beside
    cards 2, 3), else their earlier reading."""
    import celeris.manifold  # noqa: F401 - registers the Manifold3D provider
    from celeris.latent import PROVIDERS
    prj, ex, ref = _consensus(tmp_path / "p", n=6)
    uid = np.asarray(prj.table(ex, "particles").read()["uid"])
    movie = np.ones(6, np.int64)
    rows = [dict(cls=k, particles=n_) for k, n_ in ((1, 0), (2, 3), (3, 3))]
    for marker, lab, want in ((True, 1, [2, 2, 2, 3, 3, 3]), (False, 1, [2, 2, 2, 3, 3, 3]),
                              (False, 2, [2, 2, 2, 3, 3, 3])):          # (unmarked, 1-based: labels 2, 3)
        mm_ = prj.new_job("ModeMaps", dict(modes3d=ref.id, kind="bins"), [ref], f"bins{int(marker)}")
        prj.table(mm_, "particles").write(dict(uid=uid, cls=np.array([lab] * 3 + [lab + 1] * 3, np.int16),
                                               mode_1=np.linspace(0, 1, 6).astype(np.float32)), movie)
        prj.set_status(mm_, "finished", dict(kind="bins", class_table=rows, **({"cls_base": 0} if marker else {})))
        assert PROVIDERS["ModeMaps"].points(prj, mm_)["cls"].tolist() == want, (marker, lab)
    # unmarked Manifold3D tables with the last class empty: 0-based (class 1 read as "no class" before) and 1-based
    last_empty = [dict(cls=k, particles=n_) for k, n_ in ((1, 3), (2, 3), (3, 0))]
    for lab, want in ((0, [1, 1, 1, 2, 2, 2]), (1, [1, 1, 1, 2, 2, 2])):
        mf_ = prj.new_job("Manifold3D", dict(particles=ex.id, poses=ref.id), [ex, ref], f"mfold{lab}")
        prj.table(mf_, "particles").write(dict(uid=uid, cls=np.array([lab] * 3 + [lab + 1] * 3, np.int16),
                                               z_1=np.linspace(0, 1, 6).astype(np.float32)), movie)
        prj.set_status(mf_, "finished", dict(class_table=last_empty, latent_dim=1))
        assert PROVIDERS["Manifold3D"].points(prj, mf_)["cls"].tolist() == want, lab
    for marker, want in ((True, [1, 1, 1, 3, 3, 3]), (False, [0, 0, 0, 2, 2, 2])):
        mf_ = prj.new_job("Manifold3D", dict(particles=ex.id, poses=ref.id), [ex, ref], f"mf{int(marker)}")
        prj.table(mf_, "particles").write(dict(uid=uid, cls=np.array([0, 0, 0, 2, 2, 2], np.int16),
                                               z_1=np.linspace(0, 1, 6).astype(np.float32)), movie)
        prj.set_status(mf_, "finished", dict(class_table=rows, latent_dim=1, **({"cls_base": 0} if marker else {})))
        assert PROVIDERS["Manifold3D"].points(prj, mf_)["cls"].tolist() == want, marker


def test_tilt_stack_mode_maps_state_their_label_base():
    """The tilt-stack ModeMaps writer stores 0-based labels like the SPA one but did not record cls_base, so its
    points kept the old reading (bin 1 empty: points 1, 2 beside cards 2, 3). Every ModeMaps / Manifold3D writer
    records it (the tilt-stack run needs tilt series to run, so this reads its summary's source)."""
    import inspect

    from celeris import tomo_modes
    assert "cls_base=0" in inspect.getsource(tomo_modes.tomo_mode_maps)


def test_group_maps_stop_at_the_resolution_asked(monkeypatch):
    """The groups' reconstructions of a job whose particles were loaded finer for another step
    (StatePathway's posterior pass, Manifold3D's band) went to the loaded box's Nyquist whatever state_res_a /
    cluster_res_a said - and a box cap could not hold it (working_box rounds up: 20 A on a 240 A box reached 16 A).
    res_cap_a inserts nothing finer and ends the FSC curves there; without it the maps are as before."""
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    b, box_a, n = 32, 96.0, 400
    g = np.indices((b, b)) - b // 2
    img = np.exp(-(g ** 2).sum(0) / (2 * 1.2 ** 2)).astype(np.float32)        # (power up to Nyquist)
    x0 = torch.fft.rfft2(torch.fft.ifftshift(torch.as_tensor(img)), norm="forward")
    rng = np.random.default_rng(0)
    xs = (x0[None] * (1 + 0.05 * torch.as_tensor(rng.standard_normal((n, b, b // 2 + 1)), dtype=torch.float32))
          ).to(torch.complex64)

    class Clf(SimpleNamespace):
        def _fetch(self, idx, dev, b_, kmax=None):
            return xs[idx]
    monkeypatch.setattr(md, "ctf_2d", lambda p, optics, fy, fx, box_a, bfactor=None:
                        torch.ones(p.shape[0], len(fy), len(fx)))
    A = torch.as_tensor(Rotation.random(n, random_state=1).as_matrix(), dtype=torch.float32)
    half = np.arange(n) % 2

    def run(cap):
        clf = Clf(dev=torch.device("cpu"), box_a=box_a, bmax=b, p=SimpleNamespace(diameter_a=60.0), envelope_a=0.0,
                  ctf_p=torch.zeros(n, 6), optics=None)
        return md.reconstruct_groups(clf, torch.arange(n), A, torch.zeros(n, 2), np.zeros(n, np.int64), 1, half,
                                     box=b, log=lambda *a, **k: None, res_cap_a=cap)[0]
    free, capped = run(0.0), run(12.0)                       # 12 A = shell 8 of 16
    assert free["resolution_a"] < 10.0, free["resolution_a"]
    assert capped["resolution_a"] >= 12.0 - 1e-6, capped["resolution_a"]
    for k_ in ("fsc", "fsc_unmasked", "fsc_sphere"):
        assert float(capped[k_][9:].abs().max()) == 0.0 < float(free[k_][9:].abs().max()), k_
    kk = torch.as_tensor(np.sqrt(sum(np.meshgrid(*(np.fft.fftfreq(b, 1 / b),) * 2, np.arange(b // 2 + 1),
                                                 indexing="ij")[i] ** 2 for i in range(3))))

    def power(v, lo):
        return float((torch.fft.rfftn(v).abs() ** 2)[kk > lo].sum() / (torch.fft.rfftn(v).abs() ** 2).sum())
    # (what is left past the cap in the half maps - 0.028 of the power vs 0.042 uncapped here - is the padded volume's
    # crop to the box and gridding correction spreading the inserted band, not data: the FSC above is the test)
    pc, pf = power(capped["h1"], 10.0), power(free["h1"], 10.0)
    print(f"[cap] half-map power past shell 10: capped {pc:.4f}, free {pf:.4f}")
    assert pc < pf, (pc, pf)


def test_manifold_cluster_cap():
    """#8: the basis model's cluster maps stop at cluster_res_a when its band loaded the data finer; where
    cluster_res_a set the load (the default) there is no cap; the elastic model's clusters keep the resolution loaded
    for its motion-compensated map (stated in the setting's help)."""
    from celeris import manifold as mf
    s = mf.Manifold3DSettings()
    load = min(0.9 * s.filter_res_a, s.cluster_res_a)
    assert mf.cluster_cap(s, load) == 0.0                                       # default: clusters 6 A, filter 10 A
    s20 = mf.Manifold3DSettings(cluster_res_a=20.0)
    assert mf.cluster_cap(s20, min(0.9 * s20.filter_res_a, 20.0)) == 20.0
    assert mf.cluster_cap(mf.Manifold3DSettings(cluster_res_a=0.0), 9.0) == 0.0
    assert mf.cluster_cap(mf.Manifold3DSettings(model="elastic", latent_dim=3, cluster_res_a=20.0), 0.0) == 0.0


def test_elastic_with_the_other_defaults_is_made(tmp_path):
    """Manifold3D model elastic with the other defaults was refused - latent_dim 8 (the basis model's
    default) is outside elastic's 1-6. A latent_dim not given is 3 for elastic (uimeta.DEFAULT_BY, under the given
    settings when the job is made); a value given is kept (8 still refused); the form switches the value with the
    model while it is at the old model's default (dash.js formDefaultBy, from the field's default_by)."""
    from celeris import jobs, uimeta
    from celeris.jobspec import describe
    prj, ex, ref = _consensus(tmp_path / "p")
    ins = {"particles": ex.id, "poses": ref.id}
    j = jobs.new_job(prj, "Manifold3D", ins, {"model": "elastic"})
    assert j.params["latent_dim"] == 3 and j.params["model"] == "elastic"
    assert jobs.new_job(prj, "Manifold3D", ins, {"model": "elastic", "latent_dim": 2}).params["latent_dim"] == 2
    assert jobs.new_job(prj, "Manifold3D", ins, {}).params["latent_dim"] == 8
    with pytest.raises(ValueError, match="1-6"):
        jobs.new_job(prj, "Manifold3D", ins, {"model": "elastic", "latent_dim": 8})
    t = uimeta.annotate([describe(jobs.registry()["Manifold3D"])])[0]
    f = next(x for x in t["settings"] if x["name"] == "latent_dim")
    assert f["default_by"] == dict(setting="model", values={"elastic": 3}) and f["default"] == 8
    src = open(os.path.join(os.path.dirname(md.__file__), "web", "dash.js"), encoding="utf-8").read()
    assert "function formDefaultBy(t)" in src and "formDefaultBy(t);" in src
