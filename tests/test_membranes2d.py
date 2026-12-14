# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Membranes in single-particle micrographs (membranes2d.py): a projected vesicle traced as a closed curve with
outward normals, distances of picks from it, Pick's membrane modes on a project."""
import math

import numpy as np
import pytest
import torch

from celeris import membranes2d as m2


def _shell(n: int, apix: float, cx: float, cy: float, r_a: float, half_t_a: float) -> np.ndarray:
    """Projection of a spherical shell (radii r - t .. r + t, A) through a 3D density of 1: chord lengths."""
    y, x = np.mgrid[0:n, 0:n] * apix
    rho2 = (x - cx) ** 2 + (y - cy) ** 2
    ro, ri = r_a + half_t_a, r_a - half_t_a
    return 2 * (np.sqrt(np.clip(ro * ro - rho2, 0, None)) - np.sqrt(np.clip(ri * ri - rho2, 0, None)))


def vesicle_image(n=1024, apix=2.0, cx=1000.0, cy=1100.0, r_a=500.0, noise=1.0, seed=0, extra=()):
    """A bilayer vesicle (two head-group shells 37 A apart, 6 A thick) seen in projection, dark on a noisy background,
    plus extra dense blobs (x, y, radius A)."""
    d = _shell(n, apix, cx, cy, r_a + 18.5, 3.0) + _shell(n, apix, cx, cy, r_a - 18.5, 3.0)
    y, x = np.mgrid[0:n, 0:n] * apix
    for bx, by, br in extra:
        d += 2 * np.sqrt(np.clip(br * br - (x - bx) ** 2 - (y - by) ** 2, 0, None))
    rng = np.random.default_rng(seed)
    img = -d / d.max() * 3 + noise * rng.standard_normal((n, n))
    return torch.tensor(img, dtype=torch.float32)


def test_vesicle_traced_closed_with_outward_normals():
    img = vesicle_image()
    mm = m2.trace(img, 2.0)
    assert mm.curves, "no membrane traced"
    big = max(mm.curves, key=lambda c: c["length_a"])
    assert big["sides"] == "circle"
    assert abs(big["radius_a"] - 500) < 15, big
    assert math.hypot(big["cx_a"] - 1000, big["cy_a"] - 1100) < 15, big
    assert big["arc_deg"] > 300, big
    s = mm.curve == mm.curves.index(big)
    # outward normal: from the centre to the point
    out = np.degrees(np.arctan2(mm.xy_a[s, 1] - 1100, mm.xy_a[s, 0] - 1000)) % 360
    diff = (mm.normal_deg[s] - out + 180) % 360 - 180
    assert np.median(np.abs(diff)) < 10
    # points sit near the bilayer's middle (sub-pixel), not on one leaflet (37 A apart): a shell's projection has a
    # tail inwards (chords through the cap), which pulls the matched filter ~7 A in at r 500 A
    r = np.hypot(mm.xy_a[s, 0] - 1000, mm.xy_a[s, 1] - 1100)
    assert abs(np.median(r) - 500) < 10 and np.std(r) < 3
    # nothing traced in noise alone
    assert sum(c["length_a"] for c in m2.trace(vesicle_image(r_a=0.0001, seed=3) * 0 +
                                                torch.randn(1024, 1024, generator=torch.Generator().manual_seed(4)),
                                                2.0).curves) < 600


def test_near_and_pick_modes():
    mm = m2.trace(vesicle_image(), 2.0)
    # points 125 A outside, 125 A inside and on the membrane, all at 30 deg about the centre
    a = math.radians(30)
    pts = np.array([[1000 + r * math.cos(a), 1100 + r * math.sin(a)] for r in (625, 375, 500)])
    d, ang, cid = mm.near(pts)
    assert abs(d[0] - 125) < 12 and abs(d[1] + 125) < 12 and abs(d[2]) < 12, d     # (the ~8 A inward pull above)
    assert abs(((ang[0] - 30) + 180) % 360 - 180) < 10
    out = m2.pick_columns(mm, pts, "outside", 150)          # range 18.5 + 75 .. 18.5 + 150
    assert out["membrane_ok"].tolist() == [1, 0, 0]
    assert m2.pick_columns(mm, pts, "inside", 150)["membrane_ok"].tolist() == [0, 1, 0]
    assert m2.pick_columns(mm, pts, "avoid", 150)["membrane_ok"].tolist() == [1, 1, 0]
    # far from any membrane: no distance, kept by avoid, dropped by outside
    far = m2.pick_columns(mm, np.array([[150.0, 150.0]]), "outside", 150)
    assert np.isnan(far["membrane_dist_a"][0]) or far["membrane_dist_a"][0] > 300
    assert m2.pick_columns(mm, np.array([[150.0, 150.0]]), "avoid", 150)["membrane_ok"][0] == 1


def test_along_points_and_compact_round_trip(tmp_path):
    mm = m2.trace(vesicle_image(), 2.0)
    xy, nrm, cur, dec = m2.along_points(mm, 100.0, 75.0)
    assert dec.all()
    big = int(np.argmax([c["length_a"] for c in mm.curves]))
    k = cur == big
    r = np.hypot(xy[k, 0] - 1000, xy[k, 1] - 1100)
    assert np.all(np.abs(r - 600) < 10)
    assert abs(k.sum() - 2 * math.pi * 500 / 75) < 0.25 * 2 * math.pi * 500 / 75
    p = tmp_path / "m.npz"
    np.savez_compressed(p, **mm.compact())
    mm2 = m2.load(str(p))
    pts = np.array([[1000 + 600.0, 1100.0], [1000 + 420.0, 1100.0]])
    np.testing.assert_allclose(mm2.near(pts)[0], mm.near(pts)[0], atol=0.5)


def _project(tmp, n=2):
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    movies = []
    for i in range(n):
        f = tmp / "raw" / f"ves_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(bytes(4096))
        movies.append(str(f))
    prj = Project(str(tmp / "prj"))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=2.0, dose_total=40, patch_ctf="off", figures="none",
                                                   ctf="none"))
    ctf = pp.CTFFit(0.0, 0.0, 0.0, 6.0, 1.0, {})
    # proteins (dense blobs, 40 A radius) standing on the vesicle (centres 60 A out) and one far from it
    blobs = [(1000 + 560 * math.cos(a), 1100 + 560 * math.sin(a), 40.0) for a in np.radians([0, 90, 200])]
    blobs.append((300.0, 300.0, 40.0))
    for k, mid in enumerate(prj.movies()["id"]):
        img = vesicle_image(seed=20 + k, extra=blobs)
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, img.numpy(), 2.0, "float32")
        prj.add_micrograph(mc, mid, path, 2.0, (1024, 1024), ctf)
    pl.finish(prj, mc)
    return prj, prj.job(mc.id), blobs


def test_pick_membrane_modes_and_extract_columns(tmp_path):
    from celeris import pipeline as pl
    prj, mc, blobs = _project(tmp_path)
    base = dict(diameter_a=80.0, figures="none", blob_shape="disk", region_filter=False)
    jobs = {m: pl.pick_job(prj, mc, pl.PickSettings(membrane=m, **base, **({"membrane_offset_a": 58.5} if m == "along"
                                                                           else {})), label=m)
            for m in ("off", "outside", "along")}
    for j in jobs.values():                          # (one Pick job per run: a run takes one chain)
        pl.run(prj, [j], log=lambda *a: None)
    mid = int(prj.movies()["id"][0])
    z = {m: prj.picks(j, mid) for m, j in jobs.items()}
    assert "membrane_dist_a" not in z["off"]
    # outside: every kept pick 18.5 + 40 .. 18.5 + 80 A outside the membrane; the far protein is not kept
    zo = z["outside"]
    d = zo["membrane_dist_a"][zo["keep"]]
    assert len(d) >= 2 and np.all((d >= 58) & (d <= 99)), d
    xy = zo["xy_a"][zo["keep"]]
    assert np.all(np.hypot(xy[:, 0] - 300, xy[:, 1] - 300) > 200)
    # the membranes were kept per micrograph
    assert m2.load(jobs["outside"].per_movie("Membranes", prj.movie(mid), ".npz")).curves
    # along: candidates round the vesicle at 58.5 A outside, 40 - 80 A apart (min_dist_frac 0.5 x 80; greedy). The
    # region network's film / edge veto takes part of a synthetic vesicle (61 on the whole circle, ~33 here)
    za = z["along"]
    r = np.hypot(za["xy_a"][:, 0] - 1000, za["xy_a"][:, 1] - 1100)
    assert len(r) >= 20 and np.median(np.abs(r - 558)) < 12
    assert za["keep"].all()
    # the densest candidates are those on the proteins
    top = za["xy_a"][np.argsort(-za["score"])[:3]]
    near = [min(math.hypot(x - bx, y - by) for bx, by, _ in blobs[:3]) for x, y in top]
    assert max(near) < 60, near
    # a threshold change keeps the membrane rule (pickthreshold.keep_for)
    from celeris import pickthreshold as pt
    k, _ = pt.keep_for(jobs["outside"], dict(jobs["outside"].params, threshold=-1e9), zo, None)
    assert not (k & (zo["membrane_ok"] == 0)).any()
    # Extract carries the columns to the particles
    ex = pl.extract_job(prj, prj.job(jobs["outside"].id), pl.ExtractSettings(raw_box=96, box_px=48))
    pl.run(prj, [ex], log=lambda *a: None)
    df = prj.particles(ex)
    assert {"membrane_dist_a", "membrane_normal_deg", "membrane_curve"} <= set(df.columns)
    assert len(df) == sum(int(prj.picks(jobs["outside"], int(m))["keep"].sum()) for m in prj.movies()["id"])


def test_membrane_model_subtracts_the_bilayer_not_the_proteins():
    blobs = [(1000 + 560 * math.cos(a), 1100 + 560 * math.sin(a), 40.0) for a in np.radians([0, 90, 200])]
    clean_mem = vesicle_image(noise=0.0)
    clean_all = vesicle_image(noise=0.0, extra=blobs)
    img = vesicle_image(noise=1.0, extra=blobs)
    mm = m2.trace(img, 2.0)
    info = {}
    model = m2.membrane_model(img, 2.0, mm, info=info)
    assert info["segments"] >= 5 and info["pixels"] > 0
    band = (model != 0).numpy()
    truth = clean_mem.numpy() - np.median(clean_mem.numpy())
    r = np.corrcoef(model.numpy()[band], truth[band])[0, 1]
    assert r > 0.9, r
    res = (img - model).numpy()
    noise = (img - clean_all).numpy()
    y, x = np.mgrid[0:1024, 0:1024] * 2.0
    near = np.zeros_like(band)
    for bx, by, _ in blobs:
        near |= (x - bx) ** 2 + (y - by) ** 2 < 60 ** 2
    # the membrane's own profile in the band (away from the proteins) is gone: radially, what is left is a smooth ramp
    # from the vesicle's inside level (its projected caps) to the outside - no bilayer, no step
    rr = np.hypot(x - 1000, y - 1100)
    b = band & ~near
    edges = np.arange(rr[b].min(), rr[b].max(), 4.0)
    k = np.digitize(rr[b], edges)
    prof = lambda v: np.array([v[b][k == i].mean() for i in range(1, len(edges)) if (k == i).sum() > 20])
    pres, ptru = prof(res - noise), prof(truth)
    detrend = lambda p: p - np.polyval(np.polyfit(np.arange(len(p)), p, 1), np.arange(len(p)))
    left = np.sqrt(np.mean(detrend(pres) ** 2) / np.mean(detrend(ptru) ** 2))
    assert left < 0.25, left
    assert np.abs(np.diff(pres)).max() < 0.15 * np.ptp(ptru), (np.abs(np.diff(pres)).max(), np.ptp(ptru))
    # the proteins stay: their summed density changes by less than 20 %
    for bx, by, _ in blobs:
        disk = (x - bx) ** 2 + (y - by) ** 2 < 30 ** 2
        prot = (clean_all - clean_mem).numpy()[disk].sum()
        assert abs((res - noise)[disk].sum() - prot) < 0.2 * abs(prot), (bx, by)


def _stack_images(prj, ex):
    """The job's particle images as stored (any format: .mrcs, .npy, .i8z - read through particlestore)."""
    from celeris import particlestore
    df = prj.particles(ex)
    return particlestore.read_rows(df["stack"].to_numpy(), df["slice"].to_numpy(), where=prj.abs), df


def test_extract_membrane_subtract(tmp_path):
    from celeris import pipeline as pl
    prj, mc, blobs = _project(tmp_path, n=1)
    pk = pl.pick_job(prj, mc, pl.PickSettings(membrane="along", membrane_offset_a=60.0, diameter_a=80.0, figures="none",
                                              region_filter=False))
    pl.run(prj, [pk], log=lambda *a: None)
    pk = prj.job(pk.id)
    exs = {sub: pl.extract_job(prj, pk, pl.ExtractSettings(raw_box=96, box_px=96, membrane_subtract=sub),
                               label=f"sub{int(sub)}") for sub in (False, True)}
    for e in exs.values():
        pl.run(prj, [e], log=lambda *a: None)
    a, df = _stack_images(prj, exs[False])
    b, _ = _stack_images(prj, exs[True])
    assert a.shape == b.shape and len(a) >= 20
    # the boxes' correlation with the bilayer alone (the clean vesicle cut at the same centres) falls; both high-passed
    # (16 A Gaussian): the smooth level of the vesicle's projected caps is left under the membrane on purpose
    from scipy.ndimage import gaussian_filter
    hp = lambda im: im - gaussian_filter(im, 8.0)
    mem = hp(vesicle_image(noise=0.0).numpy())
    cc = {"raw": [], "sub": []}
    for i, (x, y) in enumerate(zip(df["x_a"], df["y_a"])):
        cx, cy = int(round(x / 2.0)), int(round(y / 2.0))
        if not (48 <= cx < 1024 - 48 and 48 <= cy < 1024 - 48):
            continue
        m = -mem[cy - 48:cy + 48, cx - 48:cx + 48].ravel()          # (Extract inverts dark particles)
        cc["raw"].append(np.corrcoef(hp(a[i]).ravel(), m)[0, 1])
        cc["sub"].append(np.corrcoef(hp(b[i]).ravel(), m)[0, 1])
    raw, sub = np.median(cc["raw"]), np.median(cc["sub"])
    assert raw > 0.3 and abs(sub) < 0.3 * raw, (raw, sub)


def test_along_offset_sides(tmp_path):
    """membrane_offset_a: picks land offset_a off the membrane on the side away from the vesicle's centre (+) or towards
    it (-), each normal pointing from the membrane to its pick; a straight membrane has no decided side."""
    img = vesicle_image(noise=0.5)
    mm = m2.trace(img, 2.0)
    big = int(np.argmax([c["length_a"] for c in mm.curves]))
    assert mm.curves[big]["sides"] in m2.DECIDED
    for off in (0.0, 40.0, 120.0, -40.0):
        xy, nrm, cur, dec = m2.along_points(mm, off, 50.0)
        k = cur == big
        r = np.hypot(xy[k, 0] - 1000, xy[k, 1] - 1100)
        assert np.median(np.abs(r - (492 + off))) < 4, (off, np.median(r))   # traced radius ~492 (500 true, 8 A bias)
        radial = np.degrees(np.arctan2(xy[k, 1] - 1100, xy[k, 0] - 1000))
        dn = np.abs((nrm[k] - radial + 180) % 360 - 180)
        assert np.median(dn) < 10                                               # outward = away from the centre
        assert dec[k].all()
    # a straight membrane (a flat bilayer across the micrograph): no side; drop / both / keep
    y, x = np.mgrid[0:1024, 0:1024] * 2.0
    d = y - 1000.0
    flat = torch.from_numpy((-np.exp(-0.5 * ((np.abs(d) - 18.5) / 6.0) ** 2)).astype(np.float32))
    flat = flat + 0.5 * torch.randn(flat.shape, generator=torch.Generator().manual_seed(1))
    mf = m2.trace(flat, 2.0)
    assert mf.curves and all(c["sides"] not in m2.DECIDED for c in mf.curves)
    assert len(m2.along_points(mf, 80.0, 50.0, "drop")[0]) == 0
    xy, nrm, _, dec = m2.along_points(mf, 80.0, 50.0, "both")
    assert len(xy) and not dec.any()
    up, down = xy[:, 1] < 1000, xy[:, 1] > 1000
    assert abs(int(up.sum()) - int(down.sum())) <= 2
    assert np.all(np.abs(np.abs(xy[:, 1] - 1000) - 80) < 6)
    # each normal points from the membrane to its pick (+y below the membrane, -y above)
    s = np.sin(np.radians(nrm))
    assert np.all(s[down] > 0.9) and np.all(s[up] < -0.9)
    assert len(m2.along_points(mf, 0.0, 50.0, "drop")[0]) > 0                  # on the bilayer: no side needed
    cols = m2.pick_columns(mf, xy, "along", 80.0)
    assert not cols["membrane_decided"].any()


def test_class2d_membrane_prior_outside_up(tmp_path):
    """Class2D membrane_psi_sigma_deg: every particle picked along a membrane gets the in-plane angle that turns its
    membrane's outward normal straight up (n - psi = -90 deg in the class frame, within 3 sigma), so the classes show
    the bilayer horizontal, below the centre for picks offset outwards."""
    from celeris import pipeline as pl
    from celeris.jobs import new_job, particle_source, run_class2d
    prj, mc, blobs = _project(tmp_path, n=2)
    pk = pl.pick_job(prj, mc, pl.PickSettings(membrane="along", membrane_offset_a=40.0, diameter_a=80.0,
                                              figures="none", region_filter=False))
    pl.run(prj, [pk], log=lambda *a: None)
    ex = pl.extract_job(prj, prj.job(pk.id), pl.ExtractSettings(raw_box=64, box_px=64))
    pl.run(prj, [ex], log=lambda *a: None)
    j = new_job(prj, "Class2D", {"particles": ex.id}, dict(n_classes=2, diameter_a=110, max_res_a=12.0, scratch="off",
                                                            gpus="0", membrane_psi_sigma_deg=10.0))
    run_class2d(prj, j, log=lambda *a, **k: None)
    src = particle_source(prj, ex)
    p = prj.table(prj.job(j.id), "particles").read()
    uid = src.parts["celUid"].to_numpy(np.int64)
    o = np.argsort(uid)
    r = o[np.searchsorted(uid[o], np.asarray(p["uid"], np.int64))]
    n = src.parts["celMembraneNormalDeg"].to_numpy(np.float64)[r]
    d = np.remainder(n - np.asarray(p["psi"], np.float64) + 90.0 + 180.0, 360.0) - 180.0
    assert float((np.abs(d) < 30.1).mean()) > 0.97, np.percentile(np.abs(d), [50, 90, 99])
    # the class images: the bilayer (dark in the micrograph, inverted to white by Extract) horizontal - two rows of
    # head groups ~37 A apart across the middle columns (2D re-centres the boxes on the bilayer, the densest thing)
    import mrcfile
    with mrcfile.open(prj.job(j.id).find("classes.mrcs"), permissive=True) as m:
        C = np.asarray(m.data, np.float32)
    big = int(np.bincount(np.asarray(p["cls"], int), minlength=len(C)).argmax())
    a_px = 64 * 2.0 / C.shape[1]
    img = C[big]
    rows = img[:, C.shape[2] // 2 - 6:C.shape[2] // 2 + 6].mean(1)
    cols = img[C.shape[1] // 2 - 6:C.shape[1] // 2 + 6].mean(0)
    pk_ = [i for i in range(1, len(rows) - 1) if rows[i] >= rows[i - 1] and rows[i] >= rows[i + 1]]
    top2 = sorted(sorted(pk_, key=lambda i: -rows[i])[:2])
    assert len(top2) == 2 and 28 <= (top2[1] - top2[0]) * a_px <= 46, (top2, rows.round(2))
    assert np.ptp(rows) > 2 * np.ptp(cols[3:-3]), (np.ptp(rows), np.ptp(cols))     # lines across, not up and down
    # without membrane normals the setting is refused
    from celeris.jobs import class2d_params
    import types
    with pytest.raises(ValueError, match="no membrane normals"):
        class2d_params(types.SimpleNamespace(membrane_psi_sigma_deg=10.0, helical="off"),
                       types.SimpleNamespace(parts={}))
