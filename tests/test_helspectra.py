# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical power spectra (celeris/helspectra.py): the sum of power spectra of filament segments beside the power
spectrum of their sum.

Synthetic side views of a helix of Gaussian subunits (rise 5 A, twist 45 deg: pitch 40 A, radius 25 A; 1.5 A/px,
box 128) at random azimuths, random axial offsets (out of register) and random in-plane angles. The sum of power
spectra, each segment turned by its psi so the axis is vertical, shows the first layer line at 1 / 40 A off the
meridian (where J_1 peaks) and the meridian at 1 / rise; the power spectrum of the segments' own (mis-registered)
average loses the layer line. The rotation convention: turning a power spectrum by an angle equals the power spectrum of the image
turned by that angle (not by minus it). The Class2D route (a classifier's loaded spectra, two classes of two helices)
and the dashboard endpoints on a small project. CPU, a few seconds.

    pytest -q tests/test_helspectra.py
"""
import os

import numpy as np
import pytest
import torch

from celeris import helspectra as hs
from celeris.engine import soft_circle

APIX, BOX = 1.5, 128


def _segment(g, rise, twist, radius=25.0, sigma=1.5, theta=None, noise=0.3):
    """One side view, its axis at image angle theta (deg from +x towards +y = rows); random azimuth, axial offset."""
    phi0, z0 = g.uniform(0, 360), g.uniform(0, rise * 360 / abs(twist))
    j = np.arange(-80, 81)
    z = z0 + j * rise
    x = radius * np.cos(np.radians(phi0 + j * twist))
    keep = np.abs(z) < 0.75 * BOX * APIX
    z, x = z[keep], x[keep]
    t = np.radians(theta)
    d, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    pos = (z[:, None] * d + x[:, None] * n) / APIX + BOX // 2           # (x = column, y = row)
    yy, xx = np.mgrid[:BOX, :BOX]
    s = sigma / APIX
    img = np.zeros((BOX, BOX))
    for px, py in pos:
        img += np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * s * s))
    return img + noise * g.standard_normal(img.shape)


class _Source:
    """A minimal particle source: N, box, apix, chunks()."""

    def __init__(self, imgs):
        self.imgs, self.N, self.box, self.apix = np.asarray(imgs, np.float32), len(imgs), imgs.shape[-1], APIX

    def chunks(self, threads=8, shuffle_seed=None):
        for i in range(0, self.N, 37):
            yield np.arange(i, min(i + 37, self.N)), self.imgs[i:i + 37]


def _psi_prior(theta):
    """RELION's psi prior of an axis at image angle theta: the axis along (-cos psi, sin psi), theta = 180 - psi."""
    return 180.0 - theta


@pytest.fixture(scope="module")
def helix():
    g = np.random.default_rng(1)
    theta = g.uniform(0, 360, 160)
    imgs = np.stack([_segment(g, 5.0, 45.0, theta=t) for t in theta])
    src = _Source(imgs)
    psi = _psi_prior(theta)
    sums, avg, counts, apix = hs.from_source(src, np.arange(src.N), np.zeros(src.N, np.int64), psi - 90.0, 1, BOX,
                                             0.9 * BOX * APIX, coherent=True)
    ps_sum = hs.spectra_of_images(avg, BOX)
    res = hs._result("extract", sums, ps_sum, avg, counts, apix, BOX, hs.PAD, [0], [0.0])
    return res, imgs, theta


def _log(a):
    return np.log10(np.maximum(a, 1e-30))


def test_rotating_a_power_spectrum_is_turning_the_image():
    g = np.random.default_rng(4)
    img = _segment(g, 5.0, 45.0, theta=10.0, noise=0.0)
    img[30:40, 80:100] += 3.0                                          # something off-axis, not symmetric
    for a in (30.0, -55.0, 120.0):
        turned = hs.rotate_images(img[None], [a])
        ps_t = _log(hs.spectra_of_images(turned, BOX)[0])
        ps_r = _log(hs.spectra_of_images(img[None], BOX, ang_deg=[a])[0])
        ps_w = _log(hs.spectra_of_images(img[None], BOX, ang_deg=[-a])[0])
        P = ps_t.shape[-1]
        c = np.arange(P) - P // 2
        m = (np.hypot(c[:, None], c[None, :]) < 0.4 * P) & (np.hypot(c[:, None], c[None, :]) > 3)
        right = np.corrcoef(ps_t[m], ps_r[m])[0, 1]
        wrong = np.corrcoef(ps_t[m], ps_w[m])[0, 1]
        assert right > 0.9 and right > wrong + 0.1, (a, right, wrong)


def test_layer_lines_in_the_sum_of_power_spectra(helix):
    res, _, _ = helix
    m = res["meta"]
    assert m["grid"] == 2 * BOX and abs(m["dk"] - 1 / (2 * BOX * APIX)) < 1e-9
    s, p = _log(res["sum_ps"][0]), _log(res["ps_sum"][0])
    r1 = 1.8412 / (2 * np.pi * 25.0)                                   # J_1's first maximum, 0.0117 1/A
    band = (0.5 * r1, 2.0 * r1)
    c_sum = hs.layer_line_contrast(s, 1 / 40.0, m["dk"], band)
    c_psum = hs.layer_line_contrast(p, 1 / 40.0, m["dk"], band)
    assert c_sum > 0.3 and c_sum > c_psum + 0.25, (c_sum, c_psum)
    # the meridian at 1 / rise (n = 0, m = 1), on the axis (160 segments: what is left of it in the mis-registered
    # average, ~ 1 / sqrt(160) of its amplitude, can still stand over that average's low background - not compared)
    assert hs.layer_line_contrast(s, 1 / 5.0, m["dk"], (0.0, 0.004)) > 0.2
    # the axis is vertical: the line is in rows (Z), not in columns
    assert hs.layer_line_contrast(s.T, 1 / 40.0, m["dk"], band) < 0.5 * c_sum
    # a wrong frame (each segment turned the other way) smears it out
    _, imgs, theta = helix
    src = _Source(imgs)
    wrong, _, _, _ = hs.from_source(src, np.arange(src.N), np.zeros(src.N, np.int64), -(_psi_prior(theta) - 90.0), 1,
                                    BOX, 0.9 * BOX * APIX)
    assert hs.layer_line_contrast(_log(wrong[0]), 1 / 40.0, m["dk"], band) < 0.5 * c_sum


class _Clf:
    """What from_classifier reads of a Classifier2D: loaded spectra (masked, rfft2 norm forward) by global index."""

    def __init__(self, imgs):
        x = torch.as_tensor(np.asarray(imgs, np.float32))
        x = (x - x.mean((1, 2), keepdim=True)) / x.std((1, 2), keepdim=True)
        mask = soft_circle(BOX, 0.42 * BOX, 0.05 * BOX, "cpu")
        self.data = torch.fft.rfft2(x * mask, norm="forward")
        self.N, self.bmax, self.box_a, self.dev = len(imgs), BOX, BOX * APIX, torch.device("cpu")

    def _wait_loaded(self, n):
        pass

    def _fetch(self, idx, dev, b):
        return self.data[idx]


def test_class2d_route_two_helices():
    g = np.random.default_rng(7)
    n = 120
    lab = np.arange(n) % 2
    theta = g.uniform(0, 360, n)
    twists = (45.0, 60.0)                                              # pitches 40 and 30 A
    imgs = np.stack([_segment(g, 5.0, twists[k], theta=t) for k, t in zip(lab, theta)])
    # the class frame: axis along x; a particle is rot_psi(class), so psi = theta
    classes = np.stack([hs.rotate_images(imgs[lab == k], -theta[lab == k]).mean(0) for k in (0, 1)])
    res = hs.from_classifier(_Clf(imgs), np.arange(n), lab, theta, classes, log=lambda *a: None)
    m = res["meta"]
    assert m["counts"] == [n, n // 2, n // 2] and m["kind"] == "class2d"
    r1 = 1.8412 / (2 * np.pi * 25.0)
    band = (0.5 * r1, 2.0 * r1)
    s = [_log(res["sum_ps"][k]) for k in (1, 2)]
    assert hs.layer_line_contrast(s[0], 1 / 40.0, m["dk"], band) > 0.3
    assert hs.layer_line_contrast(s[1], 1 / 30.0, m["dk"], band) > 0.3
    assert hs.layer_line_contrast(s[0], 1 / 30.0, m["dk"], band) < 0.2
    # the averages are turned with the axis vertical: elongated along the rows
    from celeris.orient2d import axis_angle
    for k in (1, 2):
        assert abs(axis_angle(res["avg"][k]) - 90.0) < 10.0


def test_files_and_page_numbers(tmp_path, helix):
    res, _, _ = helix
    p = str(tmp_path / "x.npz")
    hs.save(p, res)
    d = hs.load(p)
    assert d["meta"]["grid"] == 2 * BOX and d["sum_ps"].shape == (1, 2 * BOX, 2 * BOX)
    assert np.nanmax(np.abs(d["sum_ps"] - _log(res["sum_ps"]))) < 0.01
    bgp = hs.plane(d["sum_ps"][0], True)
    assert abs(np.nanmedian(bgp)) < 0.2
    hs.spectra_figure(str(tmp_path / "f.png"), res)
    assert os.path.exists(tmp_path / "f.png") and os.path.exists(tmp_path / "f.plot.json")


def _filament_project(tmp_path, helix):
    """A filament Extract of the helix segments (psi priors) and a Class2D of them in two classes (class averages, no
    stored spectra)."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.jobs import Class2DSettings
    from celeris.jobspec import params_of
    from celeris.project import Project
    _, imgs, theta = helix
    n = len(imgs)
    prj = Project(str(tmp_path / "prj"))
    f = tmp_path / "raw" / "mov_000.tif"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(np.random.default_rng(0).bytes(4096))
    imp = prj.import_movies([str(f)])
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    mid = int(prj.movies()["id"].iloc[0])
    prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (4096, 4096),
                       pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX,
                                     particle_a=60.0, dark=True), [mc], "fil")
    k = np.arange(n)
    xy = np.stack([200.0 + 150.0 * (k % 20), 200.0 + 150.0 * (k // 20)], 1)
    uid = prj.add_particles(ex, mid, xy, imgs.astype(np.float32), APIX,
                            columns=dict(score=np.ones(n), psi_prior_deg=_psi_prior(theta), filament_id=1 + k // 10,
                                         track_len_a=(k % 10) * 20.0))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=BOX, apix=APIX, box_a=BOX * APIX))
    assert hs.is_filament(prj, ex)
    c2 = prj.new_job("Class2D", params_of(Class2DSettings()) | {"particles": ex.id}, [ex], "fil")
    lab = (k % 2).astype(np.int16)
    psi_cls = theta.astype(np.float32)
    prj.table(c2, "particles").write(dict(uid=uid, cls=lab, psi=psi_cls), np.full(n, mid))
    classes = np.stack([hs.rotate_images(imgs[lab == c], -theta[lab == c]).mean(0) for c in (0, 1)])
    prj.write_mrc(c2.out("classes.mrcs"), classes.astype(np.float32), APIX)
    prj.set_status(c2, "finished", dict(particles=n, classes=2, mask_a=0.9 * BOX * APIX))
    return prj, mc, ex, c2, n, uid, lab, theta


def test_dashboard_endpoints(tmp_path, helix):
    """A small project: a filament Extract (psi priors) and a Class2D with stored spectra; state, view, and the
    on-request computation (in this process, as its own process would)."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    prj, mc, ex, c2, n, uid, lab, theta = _filament_project(tmp_path, helix)
    c = TestClient(create(os.path.join(prj.root, "..", "web"), project_dir=prj.root))
    r = c.get("/api/project/helspectra/state", params={"job": c2.name})
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["helical"] and not st["variants"]
    assert c.get("/api/project/helspectra/view", params={"job": c2.name}).status_code == 400
    # the on-request computation, here in-process (the endpoint starts the same function in a process of its own)
    out = hs.compute_job(prj, c2, device="cpu", log=lambda *a: None)
    assert os.path.exists(out)
    st = c.get("/api/project/helspectra/state", params={"job": c2.name}).json()
    assert st["variants"] and [x["cls"] for x in st["groups"]] == [0, 1, 2] and st["groups"][0]["n"] == n
    v = c.get("/api/project/helspectra/view", params={"job": c2.name, "group": 1, "bg": 1}).json()
    assert v["sum"]["src"].startswith("data:image/png") and v["psum"]["src"] and v["avg"]["src"]
    assert v["meta"]["grid"] == 2 * BOX and v["n"] == n // 2
    d = hs.load(out)
    r1 = 1.8412 / (2 * np.pi * 25.0)
    assert hs.layer_line_contrast(d["sum_ps"][1], 1 / 40.0, d["meta"]["dk"], (0.5 * r1, 2 * r1)) > 0.3
    # the Extract: all segments at their psi priors
    out2 = hs.compute_job(prj, ex, device="cpu", log=lambda *a: None)
    d2 = hs.load(out2)
    assert d2["meta"]["kind"] == "extract" and d2["meta"]["counts"] == [n]
    assert hs.layer_line_contrast(d2["sum_ps"][0], 1 / 40.0, d2["meta"]["dk"], (0.5 * r1, 2 * r1)) > 0.3
    st = c.get("/api/project/helspectra/state", params={"job": ex.name}).json()
    assert st["helical"] and st["kind"] == "extract"
    # the index of the layer lines (helindex.py): served, and cached beside the spectra
    ix = c.get("/api/project/helspectra/index", params={"job": c2.name, "rise_min": 5, "rise_max": 60})
    assert ix.status_code == 200, ix.text
    ixd = ix.json()
    assert "lines" in ixd and "families" in ixd and ixd["group"] == "consensus"
    assert any(f.startswith("index_") for f in os.listdir(hs.cache_dir(c2)))
    assert c.get("/api/project/helspectra/index", params={"job": c2.name, "rise_min": 9, "rise_max": 5}).status_code == 400
    # a request's numbers are bounded: a rise window or point groups past what a helix has, a group the spectra do
    # not hold (a 500 before) and values that are no numbers answer 400, and nothing is computed or cached for them
    cached = sorted(os.listdir(hs.cache_dir(c2)))
    for bad in (dict(rise_max=5000), dict(rise_min=0.01), dict(point_group="search"), dict(point_group="C99"),
                dict(group=99), dict(group=-1), dict(radius=-5), dict(res="nan"), dict(rise_max="inf")):
        q = c.get("/api/project/helspectra/index", params=dict({"job": c2.name, "rise_min": 5, "rise_max": 60}, **bad))
        assert q.status_code == 400, (bad, q.status_code, q.text[:200])
    assert sorted(os.listdir(hs.cache_dir(c2))) == cached
    # then_refine's lattice route (a C1 map coarser than 10 A, an index): the index's segments from the lattice, once
    import torch
    from celeris import helsearch as hsr
    rf = prj.new_job("Refine3D", dict(particles=ex.id), [ex], "c1")
    prj.set_status(rf, "finished", dict(resolution_a=15.0))
    sj = prj.new_job("HelicalSearch", dict(map=rf.id, index=c2.id, then_refine="auto"), [rf, c2], "hs")
    r = dict(index_info=dict(top=[dict(rise_a=40.0, twist_deg=60.0, sym="C1")]), warnings=[], n=1,
             landscape=dict(peaks=None), aligned=torch.zeros(4, 4, 4), apix=1.0)
    s = hsr.HelicalSearchSettings(then_refine="auto")
    plan = hsr.queue_then(prj, sj, s, dict(rise_a=2.5, twist_deg=0.0, sym="C1"), r, log=lambda *a: None)
    assert plan["kind"] == "lattice"
    lj = prj.job(plan["refine"])
    assert lj.type == "Refine3D" and lj.params["particles"] == ex.id and lj.params["helical_start"] == "lattice"
    assert lj.params["helical_rise_a"] == 40.0 and lj.params.get("helical_from") == sj.id
    assert hsr.queue_then(prj, sj, s, dict(rise_a=2.5, twist_deg=0.0, sym="C1"), r, log=lambda *a: None)["kind"] == \
        "already"                                 # run again: no second set
    # not a filament job: says so
    assert c.get("/api/project/helspectra/state", params={"job": mc.name}).json()["helical"] is False


def test_helical_index_of_a_select_by_rules_takes_its_own_particles(tmp_path, helix):
    """A HelicalIndex of a Select made by rules (not of classes) indexes its own segments, in the classes they are
    in - not every segment of the Class2D."""
    from celeris import jobs
    prj, mc, ex, c2, n, uid, lab, theta = _filament_project(tmp_path, helix)
    keep = np.asarray(uid)[(lab == 1) & (np.arange(n) < n // 2)]          # some of class 2's segments only
    sel = prj.select(c2, keep, label="rules", note="by values")
    j = jobs.new_job(prj, "HelicalIndex", {"segments": sel.id}, dict(rise_min_a=5.0, rise_max_a=60.0))
    s = jobs.registry()["HelicalIndex"].run(prj, j, log=lambda *a: None)
    assert s["segments"]["segments"] == len(keep) and s["segments"]["classes"] == [2]
    assert s["segments"]["reused"] is None
    d = hs.compute(prj, c2, device="cpu", log=lambda *a: None, uids=keep)
    assert d["meta"]["counts"] == [len(keep), 0, len(keep)]


@pytest.mark.parametrize("b", [14, 15])
def test_power_spectra_without_padding_on_even_and_odd_boxes(b):
    """pad 1 (no padding): the full-plane completion of the half spectrum equals the centred |fft2|^2 for even and odd
    boxes (an odd box raised a shape error: the mirrored slice dropped a column as if it were an even grid's Nyquist)."""
    import torch
    from celeris import helspectra
    img = torch.as_tensor(np.random.default_rng(b).normal(size=(2, b, b)), dtype=torch.float64)
    got = helspectra.power_spectra(torch.fft.rfft2(img, norm="forward"), b, pad=1)
    want = torch.fft.fftshift(torch.fft.fft2(img, norm="forward").abs() ** 2, dim=(-2, -1))
    assert got.shape == want.shape and torch.allclose(got, want, atol=1e-12)


def test_two_start_requests_launch_one_worker(tmp_path, monkeypatch):
    """Two dashboard requests at once for a job's spectra: both saw no running worker before either wrote its pid,
    and two workers shared progress.json (and its fixed temporary name). The second request now sees the first's."""
    import threading
    import time
    from types import SimpleNamespace
    job = SimpleNamespace(name="007_class2d", data_path=str(tmp_path / "data" / "007"))
    prj = SimpleNamespace(root=str(tmp_path), job=lambda j: job)
    launched = []

    class FakePopen:
        def __init__(self, *a, **k):
            time.sleep(0.3)                                  # (the window between the check and the pid)
            launched.append(a)
            self.pid = os.getpid()                           # (alive)
    monkeypatch.setattr(hs.subprocess, "Popen", FakePopen)
    out = []
    ts = [threading.Thread(target=lambda: out.append(hs.start(prj, job, 8.0))) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert len(launched) == 1 and [p["state"] for p in out] == ["running", "running"]


def test_the_worker_owns_its_progress_and_a_dead_worker_can_be_retried(tmp_path, monkeypatch):
    """A worker that wrote "done" before the dashboard resumed after Popen had it replaced by the launcher's "running";
    and a worker that died stayed a zombie child of the dashboard, read as alive, so a retry saw it running."""
    import subprocess
    import sys
    import threading
    import time
    from types import SimpleNamespace
    job = SimpleNamespace(name="007_class2d", data_path=str(tmp_path / "data" / "007"))
    prj = SimpleNamespace(root=str(tmp_path), job=lambda j: job)
    real = subprocess.Popen
    writer = []

    class FastWorker:                                        # its first write lands while start is still in Popen
        def __init__(self, *a, **k):
            t = threading.Thread(target=lambda: hs._write_progress(job, state="done", pid=os.getpid(), res_a=8.0))
            t.start()
            writer.append(t)
            time.sleep(0.3)
            self.pid = os.getpid()
    monkeypatch.setattr(hs.subprocess, "Popen", FastWorker)
    hs.start(prj, job, 8.0)
    writer[0].join(10)
    assert hs.progress_of(job)["state"] == "done"

    def dies(args, **k):                                     # a worker that ends soon, without writing
        return real([sys.executable, "-c", "import time; time.sleep(0.3)"], **k)
    monkeypatch.setattr(hs.subprocess, "Popen", dies)
    os.remove(hs._progress_path(job))
    p = hs.start(prj, job, 8.0)
    for _ in range(200):
        if hs.progress_of(job)["state"] != "running":
            break
        time.sleep(0.05)
    assert hs.progress_of(job)["state"] == "failed", hs.progress_of(job)
    assert p["pid"] != hs.start(prj, job, 8.0)["pid"]        # the retry launches again


def test_a_resolution_coarser_than_the_box_holds_is_refused():
    """res_a 130 A on a 32 px box at 2 A/px (index) or 100 A for class averages (scan): the working grid rounded to 0
    px and the jobs failed later in Fourier resizing or a division by zero. Refused with the grid it would give."""
    from celeris import helscan
    from celeris import helspectra as hs
    assert hs.grid_box(32, 2.0, 8.0) == 16
    with pytest.raises(ValueError, match="res_a"):
        hs.grid_box(32, 2.0, 130.0)
    with pytest.raises(ValueError, match="res_a"):
        helscan.prepare(np.random.default_rng(0).standard_normal((2, 32, 32)), [10, 10], 2.0, res_a=100.0)
    # a small grid that scans (48 px averages at 4 A/px, res_a 64: 6 px) is not refused
    assert helscan.prepare(np.random.default_rng(0).standard_normal((2, 48, 48)), [10, 10], 4.0, res_a=64.0)
