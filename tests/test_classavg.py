# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ClassAverages (classavg.py): 2D classes averaged again at stored alignments (CPU ~1 min; CELERIS_DEVICE=cpu or a GPU).

Three known 2D classes; particles = shift_t(rot_psi(class)) x CTF + noise, made with the engine's own rotation, cut
twice from the same picks: binned (3 A/px, box 48: the classification's) and full size (1.5 A/px, box 96) with each
box centre moved by a known amount (as a re-centred re-extraction). A Class2D-like job holds the true classes, angles
and shifts on the binned particles.

    - from the full-size particles: averages at 1.5 A/px on box 96 matching the true classes; their high-resolution
      content beyond the binned Nyquist is there; shifts auto follows the moved centres (keep, which ignores the move,
      gives blurred averages);
    - a Select of some classes: only those particles, the other classes empty;
    - the templates of a Pick job read it as a Class2D's classes.

    pytest -q tests/test_classavg.py
"""
import numpy as np
import pytest
import torch

from celeris import gpu
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs, rot_grid, upsample2

pytestmark = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")

K, N, NOISE = 3, 1800, 1.5
FINE = (96, 1.5)
BIN = (48, 3.0)
DEFOCUS = (12000.0, 18000.0, 24000.0)
Q = lambda *a, **k: None                                                   # noqa: E731 - a silent log


def _classes(b, apix):
    """K images of blobs (positions in A, so the same classes at any pixel size), centred on pixel b // 2."""
    rng = np.random.default_rng(11)
    c = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    y, x = torch.meshgrid(c, c, indexing="ij")
    out = torch.zeros(K, b, b)
    for k in range(K):
        for _ in range(9):
            p = rng.uniform(-28, 28, 2)
            s, a = rng.uniform(2.0, 4.0), rng.uniform(0.6, 1.2)
            out[k] += a * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2) / (2 * s * s))
        out[k] += 0.8 * torch.exp(-((x - 4.0 * k) ** 2 + (y + 3.0) ** 2) / (2 * 1.6 ** 2))   # fine detail
    return out


def _particles(cls_img, lab, psi, t, b, apix, defocus, g):
    """shift_t(rot_psi(class)) x CTF + noise (white protein), as the engine models a particle."""
    ft = torch.fft.rfft2(cls_img, norm="forward")
    fy, fx = freqs(b, torch.device("cpu"))
    ph = TWO_PI / (b * apix)
    out = []
    for i in range(0, len(lab), 300):
        sl = slice(i, i + 300)
        up = upsample2(ft[lab[sl]], b)[:, None]
        r = torch.nn.functional.grid_sample(up, rot_grid(torch.as_tensor(psi[sl], dtype=torch.float32), b, 2 * b),
                                            align_corners=False)[:, 0]
        f = torch.fft.rfft2(r, norm="forward")
        tt = torch.as_tensor(t[sl], dtype=torch.float32)
        f = f * torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        cp = torch.zeros(len(tt), 6)
        cp[:, 0] = cp[:, 1] = torch.as_tensor(defocus[sl], dtype=torch.float32)
        cp[:, 4], cp[:, 5] = 150.0, 1
        f = f * ctf_2d(cp, Optics(300.0, 2.7, 0.1), fy, fx, b * apix)
        out.append(torch.fft.irfft2(f, s=(b, b), norm="forward"))
    x = torch.cat(out)
    x = x / float(x.std())
    return (x + NOISE * torch.randn(x.shape, generator=g)).numpy()


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from celeris import abinitio as ab  # noqa: F401
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    tmp = tmp_path_factory.mktemp("classavg")
    g = torch.Generator().manual_seed(3)
    rng = np.random.default_rng(4)
    lab = rng.integers(0, K, N)
    psi = rng.uniform(0, 360, N)
    t = rng.uniform(-6, 6, (N, 2))
    move = rng.uniform(-4, 4, (N, 2))                         # the full-size boxes' centres: x_fine = x_bin + move
    mic = np.arange(N) % len(DEFOCUS)
    df = np.asarray(DEFOCUS)[mic]
    fine_truth, bin_truth = _classes(*FINE), _classes(*BIN)
    x_bin = _particles(bin_truth, torch.as_tensor(lab), psi, t, *BIN, df, g)
    x_fine = _particles(fine_truth, torch.as_tensor(lab), psi, t - move, *FINE, df, g)
    prj = Project(str(tmp / "prj"))
    movies = []
    for i in range(len(DEFOCUS)):
        f = tmp / "raw" / f"mov_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(np.random.default_rng(i).bytes(4096))
        movies.append(str(f))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=0.75, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), 1.5, (8192, 8192),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    exs = {}
    uid = np.zeros(N, np.int64)
    for name, (b, ap), x in (("bin", BIN, x_bin), ("fine", FINE, x_fine)):
        ex = prj.new_job("Extract", dict(micrographs=mc.id, box=b, out_apix=ap, box_a_used=b * ap, particle_a=100.0,
                                         dark=True), [mc], name)
        for i, mid in enumerate(mids):
            sel = np.flatnonzero(mic == i)
            k = np.arange(len(sel))
            xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
            if name == "bin":
                uid[sel] = prj.add_particles(ex, mid, xy, x[sel], ap, columns=dict(score=np.ones(len(sel))))
            else:                                            # the same picks, the box centres moved
                prj.add_particles(ex, mid, xy + move[sel], x[sel], ap, columns=dict(score=np.ones(len(sel))),
                                  uid=uid[sel], pick_xy_a=xy)
        prj.consolidate(ex)
        prj.set_status(ex, "finished", dict(particles=N, box=b))
        exs[name] = ex
    cj = prj.new_job("Class2D", dict(particles=exs["bin"].id, n_classes=K), [exs["bin"]], "truth")
    prj.table(cj, "particles").write(dict(uid=uid, cls=lab.astype(np.int16), psi=psi.astype(np.float32),
                                          shift_x_a=t[:, 0].astype(np.float32), shift_y_a=t[:, 1].astype(np.float32),
                                          maxprob=np.ones(N, np.float32)), mic + mids[0])
    prj.write_mrc(cj.out("classes.mrcs"), bin_truth.numpy(), BIN[1])
    prj.set_status(cj, "finished", dict(particles=N, classes=K, inverted=False, mask_a=110.0))
    return dict(prj=prj, cj=cj, ex=exs, fine=fine_truth.numpy(), lab=lab, uid=uid)


def _run(sim, inputs, **settings):
    from celeris import jobs
    from celeris.classavg import run_classavg
    prj = sim["prj"]
    j = jobs.new_job(prj, "ClassAverages", inputs, settings)
    run_classavg(prj, j, log=Q)
    return prj.job(j.id), prj.summary_of(j)


def _cc(a, b, r=30):
    n = a.shape[-1]
    c = np.arange(n) - n // 2
    m = (c[:, None] ** 2 + c[None, :] ** 2) <= r * r
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def _high(a, apix, d_a=6.5):
    """The image's content finer than d_a (A)."""
    n = a.shape[-1]
    f = np.fft.fftfreq(n, d=apix)
    k = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    return np.real(np.fft.ifft2(np.fft.fft2(a) * (k > 1 / d_a)))


def test_full_size_averages_follow_moved_centres(sim):
    from celeris.maputil import read_mrc
    j, s = _run(sim, {"class2d": sim["cj"].id, "particles": sim["ex"]["fine"].id})
    m, ap = read_mrc(j.find("classes.mrcs"))
    m = np.asarray(m).reshape(-1, FINE[0], FINE[0])
    assert ap == pytest.approx(FINE[1]) and m.shape == (K, FINE[0], FINE[0])
    assert s["particles"] == N and "move of the box centres" in s["shifts"]
    cc = [_cc(m[k], sim["fine"][k]) for k in range(K)]
    hi = [_cc(_high(m[k], ap), _high(sim["fine"][k], ap)) for k in range(K)]
    jk, sk = _run(sim, {"class2d": sim["cj"].id, "particles": sim["ex"]["fine"].id}, shifts="keep")
    mk = np.asarray(read_mrc(jk.find("classes.mrcs"))[0]).reshape(-1, FINE[0], FINE[0])
    cck = [_cc(mk[k], sim["fine"][k]) for k in range(K)]
    hik = [_cc(_high(mk[k], ap), _high(sim["fine"][k], ap)) for k in range(K)]
    print("\nauto cc", np.round(cc, 3), "hi", np.round(hi, 3), "\nkeep cc", np.round(cck, 3), "hi", np.round(hik, 3),
          "\ncorr with the binned classes", s["corr_with_classes_median"])
    assert min(cc) > 0.9 and min(hi) > 0.3, (cc, hi)              # detail finer than the binned Nyquist (6 A)
    assert min(cc) > max(cck) and min(hi) > max(hik) + 0.2, (cc, cck, hi, hik)
    assert s["corr_with_classes_median"] > 0.8


def test_invert_is_applied(sim):
    """invert yes / no is the sign the averages are made with (clf.average alone makes no polarity decision, so yes
    would give the same averages as no while the summary said inverted)."""
    from celeris.maputil import read_mrc
    ins = {"class2d": sim["cj"].id}
    jn, sn = _run(sim, ins, invert="no")
    jy, sy = _run(sim, ins, invert="yes")
    mn = np.asarray(read_mrc(jn.find("classes.mrcs"))[0]).reshape(K, BIN[0], BIN[0])
    my = np.asarray(read_mrc(jy.find("classes.mrcs"))[0]).reshape(K, BIN[0], BIN[0])
    assert not sn["inverted"] and sy["inverted"]
    np.testing.assert_allclose(my, -mn, atol=1e-4 * float(np.abs(mn).max()))
    _, sc = _run(sim, ins)                                   # class: as the classification (not inverted here)
    assert not sc["inverted"]


def test_select_subset_and_templates(sim):
    from celeris import pipeline as pl
    prj = sim["prj"]
    keep = sim["uid"][sim["lab"] != 1]
    sel = prj.select(sim["cj"], keep, label="not_class2", note="classes 1, 3")
    j, s = _run(sim, {"class2d": sel.id, "particles": sim["ex"]["fine"].id})
    pops = {r["cls"]: r["particles"] for r in s["table"]}
    assert 2 not in pops and pops[1] + pops[3] == len(keep)
    # Run again / Copy: the same alignments (the Select) and images - the input was looked up as "class2d", which the
    # job stores as select / classes_job, and make got None
    from celeris import jobs
    j2, _ = jobs.rerun(prj, j.id)
    assert (j2.params["select"], j2.params["classes_job"], j2.params["particles"]) == \
        (sel.id, sim["cj"].id, sim["ex"]["fine"].id)
    s0 = pl.PickSettings(templates=j.id, template_classes=(1, 3), diameter_a=100.0)
    imgs, apix = pl.pick_templates(prj, s0)
    assert imgs.shape == (2, FINE[0], FINE[0]) and apix == pytest.approx(FINE[1])


def test_pick_form_templates(sim):
    """The Pick form's templates (picktemplates.py): every job with 2D class averages or a map is offered; a selection's
    classes keep the classification's numbers, and template_classes picks among them as the preview shows."""
    from celeris import jobs
    from celeris import pipeline as pl
    from celeris import picktemplates as ptm
    prj, cj = sim["prj"], sim["cj"]
    sel = jobs.select_classes(prj, cj, [1, 3], label="tmpl13")
    vol = np.zeros((32, 32, 32), np.float32)
    vol[10:22, 12:20, 14:18] = 1.0
    mj = prj.new_job("Refine3D", {}, [], "tmplmap")
    prj.write_mrc(mj.out("map.mrc"), vol, 4.0)
    prj.set_status(mj, "finished", dict(resolution_a=8.0))
    got = {r["id"]: r for r in ptm.template_jobs(prj)}
    assert got[cj.id]["kind"] == "2d" and got[cj.id]["classes"] == K
    assert got[sel.id]["kind"] == "2d" and got[sel.id]["classes"] == 2 and got[sel.id]["selection"] == "selected"
    rej = prj.job(sel.id).params["rejected_job"]
    assert got[rej]["selection"] == "rejected" and got[rej]["classes"] == 1
    assert got[mj.id]["kind"] == "map" and got[mj.id]["resolution_a"] == 8.0
    assert sim["ex"]["bin"].id not in got                        # particles alone: no templates
    pv = ptm.preview(prj, sel.id)
    assert pv["kind"] == "2d" and sorted(x["cls"] for x in pv["items"]) == [1, 3]
    assert sum(x["n"] for x in pv["items"]) == int((sim["lab"] != 1).sum())
    imgs, _ = pl.pick_templates(prj, pl.PickSettings(templates=sel.id, template_classes=(3,), diameter_a=100.0))
    from celeris.maputil import read_mrc
    allc, _ = read_mrc(cj.find("classes.mrcs"))
    assert imgs.shape[0] == 1 and np.allclose(imgs[0], allc[2])
    with pytest.raises(ValueError, match="none is one of"):
        pl.pick_templates(prj, pl.PickSettings(templates=sel.id, template_classes=(2,), diameter_a=100.0))
    pm = ptm.preview(prj, mj.id, n_projections=12, diameter_a=160.0)
    assert pm["kind"] == "map" and len(pm["items"]) == 12 and pm["apix"] == pytest.approx(8.0, rel=0.05)


# ------------------------------------------------------------------ from 3D poses: classes by viewing direction
VIEW_BINS = (40, 250, 0)                                     # 10 deg bins; bin 0 is next to the pole (tilt ~3 deg)


def _volume(b, apix):
    rng = np.random.default_rng(21)
    g = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    z, y, x = torch.meshgrid(g, g, g, indexing="ij")
    m = torch.zeros(b, b, b)
    for _ in range(14):
        c = rng.uniform(-30, 30, 3)
        s = rng.uniform(3.0, 6.0)
        m += float(rng.uniform(0.6, 1.2)) * torch.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) / (2 * s * s))
    return m


def test_view_classes_symmetry_and_pole():
    """Symmetry copies of one pose: one bin and one in-plane angle; a pose Rz(phi) A_bin: angle phi, also at a pole."""
    from celeris import abinitio as ab
    from celeris.classavg import view_classes
    rng = np.random.default_rng(5)
    rot, tilt, psi = rng.uniform(0, 360, 40), np.degrees(np.arccos(rng.uniform(-1, 1, 40))), rng.uniform(-180, 180, 40)
    A = ab.euler_to_matrix(torch.as_tensor(rot), torch.as_tensor(tilt), torch.as_tensor(psi)).double()
    b0, p0, _, _ = view_classes(rot, tilt, psi, 10.0, "C4")
    for S in ab.symmetry_ops("C4").double():
        r, t, p = (v.numpy() for v in ab.matrix_to_euler(A @ S))
        b1, p1, _, _ = view_classes(r, t, p, 10.0, "C4")
        assert (b1 == b0).all() and np.allclose(((p1 - p0 + 180) % 360) - 180, 0, atol=1e-2)
    _, _, rb, tb = view_classes([0.0], [0.0], [0.0], 10.0)
    for k in (0, 3, len(rb) // 2):
        phi = 37.0
        Ak = ab.rotz(torch.tensor([phi])) @ ab.euler_to_matrix(torch.tensor([rb[k]]), torch.tensor([tb[k]]),
                                                               torch.tensor([0.0]))
        r, t, p = (v.numpy() for v in ab.matrix_to_euler(Ak))
        bk, pk, _, _ = view_classes(r, t, p, 10.0)
        assert bk[0] == k and abs(pk[0] - phi) < 1e-2


def test_classes_from_3d_poses(sim):
    """Particles projected at three views (directions jittered by up to 2 deg, any in-plane angle, shifts) of a known
    volume, with a refinement-like job holding their poses: three classes, each the volume's projection at its bin's
    reference pose; a Select of the refinement and a Select made on another job (a latent selection's lineage) work."""
    from celeris import abinitio as ab
    from celeris.maputil import read_mrc
    prj = sim["prj"]
    b, apix = BIN
    n = 900
    rng = np.random.default_rng(8)
    g = torch.Generator().manual_seed(9)
    from celeris.classavg import view_classes
    _, _, rb, tb = view_classes([0.0], [0.0], [0.0], 10.0)
    v = rng.integers(0, len(VIEW_BINS), n)
    d = rng.normal(0, 1, (n, 3))                                # each direction moved by up to 1.5 deg
    d *= np.radians(rng.uniform(0, 1.5, n))[:, None] / np.linalg.norm(d, axis=1)[:, None]
    from celeris.rebalance import directions
    u = directions(rb[list(VIEW_BINS)], tb[list(VIEW_BINS)])[v] + d
    u /= np.linalg.norm(u, axis=1)[:, None]
    rot, tilt = np.degrees(np.arctan2(u[:, 1], u[:, 0])), np.degrees(np.arccos(np.clip(u[:, 2], -1, 1)))
    psi = rng.uniform(-180, 180, n)
    t = rng.uniform(-6, 6, (n, 2))
    V = ab.Volume(b, "cpu")
    V.set_real(_volume(b, apix))
    A = ab.euler_to_matrix(torch.as_tensor(rot), torch.as_tensor(tilt), torch.as_tensor(psi))
    fy, fx = freqs(b, torch.device("cpu"))
    ph = TWO_PI / (b * apix)
    f = V.project(A)
    tt = torch.as_tensor(t, dtype=torch.float32)
    f = f * torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
    mic = np.arange(n) % len(DEFOCUS)
    cp = torch.zeros(n, 6)
    cp[:, 0] = cp[:, 1] = torch.as_tensor(np.asarray(DEFOCUS)[mic], dtype=torch.float32)
    cp[:, 4], cp[:, 5] = 150.0, 1
    f = f * ctf_2d(cp, Optics(300.0, 2.7, 0.1), fy, fx, b * apix)
    x = torch.fft.irfft2(f, s=(b, b), norm="forward")
    x = (x / float(x.std()) + NOISE * torch.randn(x.shape, generator=g)).numpy()
    mc = prj.job(prj.job(sim["ex"]["bin"].id).params["micrographs"])
    mids = list(prj.movies()["id"])
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=b, out_apix=apix, box_a_used=b * apix, particle_a=100.0,
                                     dark=True), [mc], "views")
    uid = np.zeros(n, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], apix, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=n, box=b))
    rj = prj.new_job("Refine3D", dict(particles=ex.id, contrast_inverted=False), [ex], "truth3d")
    prj.table(rj, "particles").write(dict(uid=uid, rot=rot.astype(np.float32), tilt=tilt.astype(np.float32),
                                          psi=psi.astype(np.float32), shift_x_a=t[:, 0].astype(np.float32),
                                          shift_y_a=t[:, 1].astype(np.float32), half=(np.arange(n) % 2).astype(np.uint8),
                                          fit=np.ones(n, np.float32)), mic + mids[0])
    prj.set_status(rj, "finished", dict(particles=n))

    j, s = _run(sim, {"class2d": rj.id}, view_deg=10.0, max_classes=10)
    m, ap = read_mrc(j.find("classes.mrcs"))
    m = np.asarray(m).reshape(-1, b, b)
    assert s["views"] and s["classes"] == 3 and s["particles"] == n, s
    from celeris import jobs                                    # Run again: the same poses (poses_from) and images
    j2, _ = jobs.rerun(prj, j.id)
    assert (j2.params["poses_from"], j2.params["particles"], j2.params["view_deg"]) == (rj.id, rj.id, 10.0)
    assert sorted(r["particles"] for r in s["table"]) == sorted(np.bincount(v).tolist())
    ref = torch.fft.irfft2(V.project(ab.euler_to_matrix(torch.tensor([r["rot"] for r in s["table"]]),
                                                        torch.tensor([r["tilt"] for r in s["table"]]),
                                                        torch.zeros(3))), s=(b, b), norm="forward").numpy()
    cc = [_cc(m[k], ref[k], r=18) for k in range(3)]
    wrong = [_cc(m[k], ref[(k + 1) % 3], r=18) for k in range(3)]
    print("\n3D poses: cc with the bin projections", np.round(cc, 3), "with another view's", np.round(wrong, 3))
    assert min(cc) > 0.85 and max(wrong) < min(cc) - 0.2, (cc, wrong)

    jy, sy = _run(sim, {"class2d": rj.id}, view_deg=10.0, max_classes=10, invert="yes")   # the sign applied
    my = np.asarray(read_mrc(jy.find("classes.mrcs"))[0]).reshape(-1, b, b)
    assert sy["inverted"] and not s["inverted"]
    np.testing.assert_allclose(my, -m, atol=1e-4 * float(np.abs(m).max()))

    sel = prj.select(rj, uid[v != 1], label="two_views")
    _, s2 = _run(sim, {"class2d": sel.id})
    assert s2["classes"] == 2 and s2["particles"] == int((v != 1).sum())
    lat = prj.select(ex, uid[v == 0], label="latent_like", inputs=(rj,))        # source: the images, poses behind it
    _, s3 = _run(sim, {"class2d": lat.id})
    assert s3["classes"] == 1 and s3["particles"] == int((v == 0).sum()) and s3["poses_job"] == rj.name
    # images only of the least populated view, max_classes 1: the cap, not missing uids, leaves none - said so
    least = int(np.argmin(np.bincount(v)))
    few = prj.select(ex, uid[v == least], label="least_view")
    with pytest.raises(ValueError, match="raise max_classes"):
        _run(sim, {"class2d": rj.id, "particles": few.id}, view_deg=10.0, max_classes=1)


def test_particle_size_from_unmasked_averages():
    """particle_extent / particle_size: an elongated particle 240 A long (two lobes and two thin arms) in a 420 A box
    with noise reads 220-275 A (the 20 A low-pass blurs the tips); inside a 200 A mask it is flagged as reaching the limit (its size only a lower bound);
    a few classes spanning the mask (junk, < 10 % of the particles) do not flag a set."""
    from celeris.classavg import particle_extent, particle_size
    apix, b = 3.0, 140
    c = (np.arange(b) - (b - 1) / 2) * apix
    y, x = np.meshgrid(c, c, indexing="ij")
    img = (np.exp(-((x - 30) ** 2 + y ** 2) / (2 * 22 ** 2)) + np.exp(-((x + 30) ** 2 + y ** 2) / (2 * 22 ** 2))
           + 0.5 * np.exp(-(y ** 2) / (2 * 8 ** 2)) * (np.abs(x) < 120) * (1 - np.abs(x) / 160))
    img = img + np.random.default_rng(0).normal(0, 0.03, img.shape)
    e, hit = particle_extent(img, apix)
    assert 220 <= e <= 275 and not hit, e
    masked = img * (np.hypot(x, y) < 100)
    e2, hit2 = particle_extent(masked, apix, limit_a=200)
    assert hit2 and e2 <= 200, (e2, hit2)
    junk = (np.hypot(x, y) < 150) + np.random.default_rng(1).normal(0, 0.03, img.shape)     # fills a 300 A mask
    assert particle_extent(junk, apix, limit_a=300)[1]
    size, reached, ext = particle_size(np.stack([img, img, junk]), np.array([500, 500, 50]), apix, limit_a=300)
    assert 220 <= size <= 275 and not reached and len(ext) == 3, (size, reached)
    size, reached, _ = particle_size(np.stack([img, junk]), np.array([500, 500]), apix, limit_a=300)
    assert reached


def test_select_measures_the_particle_size(sim, monkeypatch):
    """A Select of 2D classes gets the particles' size from its classes averaged again without the particle mask
    (classavg.select_size; inline here, its own CPU process in use): the simulated classes (blobs within ~30 A of the
    centre) read 60-120 A in the 144 A box; a Class2D mask smaller than that warns with the size to use."""
    from celeris import classavg, jobs
    prj, cj = sim["prj"], sim["cj"]
    monkeypatch.setenv("CELERIS_SELECT_SIZE", "inline")
    sel = jobs.select_classes(prj, cj, [1, 3])
    s = prj.summary_of(prj.job(sel.id))
    assert 60 <= s["particle_size_a"] <= 120 and not s["particle_size_reached_limit"], s
    assert not any("larger than" in w for w in s.get("warnings") or [])
    old = dict(prj.summary_of(cj))
    try:
        prj.write_summary(prj.job(cj.id), dict(old, mask_a=40.0), audited=False)
        out = classavg.select_size(prj, sel, log=lambda *a: None)
        w = prj.summary_of(prj.job(sel.id)).get("warnings") or []
        assert out["particle_size_a"] and any("larger than" in x and "40 A mask" in x for x in w), w
    finally:
        prj.write_summary(prj.job(cj.id), old, audited=False)


def test_a_failed_average_stops_the_loader(sim, monkeypatch):
    """ClassAverages dropped its classifier in a finally without stopping the background loader: after an error (or a
    stop) the loader went on reading and kept the classifier, its spectra and its host reservation alive. The
    session's unload stops it first."""
    from celeris.engine import Classifier2D
    seen = []
    real = Classifier2D.stop_loading

    def stop(self, timeout=None):
        seen.append(self)
        return real(self, timeout)

    def boom(self, *a, **k):
        raise RuntimeError("average failed")
    monkeypatch.setattr(Classifier2D, "stop_loading", stop)
    monkeypatch.setattr(Classifier2D, "average", boom)
    with pytest.raises(RuntimeError, match="average failed"):
        _run(sim, {"class2d": sim["cj"].id}, invert="no")
    assert seen and all(c._load_stop.is_set() for c in seen if getattr(c, "_load_stop", None) is not None)


def test_fourier_resizes_keep_an_odd_boxs_frequencies():
    """engine.ft_resize and classavg._resample copied min(b, b_new) // 2 rows each side, which for an odd box drops its
    last positive frequency: a 9 px spectrum padded to 12 and cropped back changed, and _resample(9 -> 9 px, same
    pixel) changed the image (max error ~1). Positive and negative extents are counted apart now; even boxes copy the
    same rows as before."""
    import numpy as np
    import torch
    from celeris.classavg import _resample
    from celeris.engine import ft_resize
    g = torch.Generator().manual_seed(0)
    x9 = torch.fft.rfft2(torch.randn(3, 9, 9, generator=g))
    assert torch.allclose(ft_resize(ft_resize(x9, 12), 9), x9, atol=1e-6)
    img = np.random.default_rng(1).normal(size=(2, 9, 9)).astype(np.float32)
    assert np.allclose(_resample(img, 1.0, 1.0, 9), img, atol=1e-5)
    x8 = torch.fft.rfft2(torch.randn(3, 8, 8, generator=g))           # even boxes: as before
    old = x8.new_zeros(3, 12, 7)
    old[..., :4, :5], old[..., -4:, :5] = x8[..., :4, :5], x8[..., -4:, :5]
    assert torch.equal(ft_resize(x8, 12), old)
    img8 = np.random.default_rng(2).normal(size=(8, 8)).astype(np.float32)
    assert np.allclose(_resample(img8, 1.0, 1.0, 8), img8, atol=1e-5)


def test_view_bins_in_blocks_sized_by_the_bin_count(monkeypatch):
    """view_classes multiplied 65,536 poses at a time by every bin direction: 5.4 GB of float64 at view_deg 2 (10,313
    bins), past any host budget. Blocks are sized by the bin count now; the bins and angles are the same."""
    from celeris import classavg
    rng = np.random.default_rng(3)
    n = 3000
    rot, tilt, psi = rng.uniform(0, 360, n), np.degrees(np.arccos(rng.uniform(-1, 1, n))), rng.uniform(-180, 180, n)
    b0, p0, _, _ = classavg.view_classes(rot, tilt, psi, 5.0, "D2")
    monkeypatch.setattr(classavg, "VIEW_BLOCK_BYTES", 8 * 300 * 1000)            # a few hundred rows per block
    b1, p1, _, _ = classavg.view_classes(rot, tilt, psi, 5.0, "D2")
    assert (b0 == b1).all() and np.allclose(p0, p1)
