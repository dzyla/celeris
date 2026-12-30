# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TemplateMatch picks kept by a false-discovery rate against decoys (tmfdr.py; CPU, ~30 s): the cut and its bound on
known scores, which micrographs get a decoy, the phase-randomised copy, a run with a stand-in search writing the decoys
and keeping by snr at the cut, the threshold page's FDR changed on the same job and undone, a re-thresholded job
carrying the decoys, and jobs made before (version 6, no threshold_by) keeping their z picks.

    CELERIS_DEVICE=cpu pytest -q tests/test_tm_fdr.py
"""
import sys

import numpy as np
import pytest

from celeris import pickthreshold as pt
from celeris import tm2d, tmfdr
from celeris.picking import valid_bounds
from test_tm2d_job_review import _template, _tm_project, COARSE


# ------------------------------------------------------------------------------------------------- the estimate itself
def test_fdr_cut_on_known_scores():
    """10 targets, 4 decoys from 2 of 4 micrographs (pi 2): at a cut the decoys above it x pi over the targets above it
    is the estimate; the cut chosen is the lowest where pi (D + 1) / T stays within the rate."""
    t = np.array([10, 9.5, 9, 8.5, 8, 7, 6.5, 6, 5.5, 5.2])
    d = np.array([7.2, 6.1, 5.3, 5.0])
    r = tmfdr.fdr_cut(t, d, 2.0, 0.5)
    # k targets >= t[k-1]: decoys >= it D(k); bound 2 (D + 1) / k <= 0.5 -> the largest such k
    ks = [k for k in range(1, 11) if 2 * ((d >= t[k - 1]).sum() + 1) / k <= 0.5]
    k = max(ks)
    assert r["cut"] == pytest.approx(t[k - 1]) and r["picks"] == k
    assert r["decoys"] == int((d >= t[k - 1]).sum()) and r["estimate"] == pytest.approx(2 * r["decoys"] / k)
    assert r["bound"] <= 0.5
    none = tmfdr.fdr_cut(t, np.full(50, 20.0), 1.0, 0.05)     # every decoy above every target: nothing holds
    assert none["cut"] is None and none["picks"] == 0
    clean = tmfdr.fdr_cut(t, np.zeros(0), 4.0, 0.5)          # no decoy at all: pi (0 + 1) / T <= rate from T >= 8
    assert clean["picks"] == 10 and clean["estimate"] == 0.0


def test_decoy_micrographs_every_nth_and_at_least_one():
    ids = list(range(1, 13))
    assert tmfdr.decoy_movies(ids, 0.25) == {4, 8, 12}
    assert tmfdr.decoy_movies(ids, 0.0) == set()
    assert len(tmfdr.decoy_movies([5, 6], 0.25)) == 1        # (fewer micrographs than the step: still one)
    assert tmfdr.decoy_movies(ids, 1.0) == set(ids)


def test_null_image_keeps_the_amplitudes_and_is_seeded():
    import torch
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 80, generator=g) + 0.5 * torch.arange(80.0)[None] / 80
    a, b = tmfdr.null_image(x, 7), tmfdr.null_image(x, 7)
    assert torch.equal(a, b) and not torch.allclose(a, tmfdr.null_image(x, 8))
    assert float(a.mean()) == pytest.approx(float(x.mean()), abs=1e-5)
    assert abs(float(torch.corrcoef(torch.stack([a.flatten(), x.flatten()]))[0, 1])) < 0.1


def test_null_image_keeps_every_amplitude_and_the_padded_border():
    """Stripes along y only (all their power on the kx = 0 column) keep every Fourier amplitude - uniform
    phases per rfft bin broke the Hermitian symmetry there and one stripe kept 72 % of its power; a padded border (rows
    / columns repeated, as an aligned micrograph's) stays as it is and only the area inside is randomised."""
    import torch
    g = torch.Generator().manual_seed(1)
    yy = torch.arange(64.0)[:, None].expand(64, 80)
    x = (torch.cos(2 * np.pi * 5 * yy / 64) + 0.7 * torch.sin(2 * np.pi * 11 * yy / 64)
         + 0.05 * torch.randn(64, 80, generator=g)).double()
    a = tmfdr.null_image(x, 3, (0, 80, 0, 64))
    fa, fx = torch.fft.rfft2(a).abs(), torch.fft.rfft2(x).abs()
    assert torch.allclose(fa, fx, rtol=1e-6, atol=1e-6 * float(fx.max()))
    pad = torch.randn(96, 96, generator=g).double()
    pad[:, :16] = pad[:, 16:17]                              # 16 px repeated on each side: the valid area 64 x 64
    pad[:, 80:] = pad[:, 79:80]
    pad[:16] = pad[16:17]
    pad[80:] = pad[79:80]
    from celeris.picking import valid_bounds
    bd = valid_bounds(pad)
    assert bd == (16, 80, 16, 80)
    n = tmfdr.null_image(pad, 5)                             # (bounds: the micrograph's own by default)
    inside = (slice(16, 80), slice(16, 80))
    out = torch.ones(96, 96, dtype=torch.bool)
    out[inside] = False
    assert torch.equal(n[out], pad[out]) and not torch.allclose(n[inside], pad[inside])
    # (bounds found again on the copy may differ by a row: its border no longer continues the randomised edge, so the
    # run passes the micrograph's own bounds to the decoy's search - test_decoys_searched_over_the_same_area_...)
    fi, fp = torch.fft.rfft2(n[inside]).abs(), torch.fft.rfft2(pad[inside]).abs()
    assert torch.allclose(fi, fp, rtol=1e-6, atol=1e-6 * float(fp.max()))


# ------------------------------------------------------------------------------- a job run with a stand-in search
def _res(xy, z, cc):
    n = len(z)
    return dict(xy_a=np.asarray(xy, np.float64), z=np.asarray(z, np.float64), cc=np.asarray(cc, np.float64),
                mean=np.zeros(n), std=np.ones(n), local_std=np.ones(n), rot=np.zeros(n), tilt=np.zeros(n),
                psi=np.zeros(n), dz=np.zeros(n), ctf=(12000.0, 12000.0, 0.0), threshold=8.0, n_pixels=100000,
                n_trials=1000, hist=np.zeros(len(tm2d.Z_BINS) - 1), n_sites=n, seconds=dict(total=0.1), apix=4.0)


def _xy(n, step=60.0):
    return [(40.0 + step * (i % 6), 40.0 + step * (i // 6)) for i in range(n)]


TARGET_CC = [9.0, 8.6, 8.2, 7.8, 7.4, 7.0, 6.6, 6.2, 5.8]   # every micrograph's candidates (snr = cc)
TARGET_Z = [9.0, 8.5, 8.1, 7.9, 7.6, 7.2, 6.8, 6.4, 6.0]    # (z >= 8: the first three)
DECOY_CC = [6.9, 6.0]                                         # every decoy micrograph's


_KWS: list = []                                              # (the last run's search calls: kwargs, decoy or not)


def _run(tmp_path, monkeypatch, params, n_mics=4, decoy_cc=DECOY_CC, decoy_npix=100000, hook=None, before=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    prj, mc, tj, mids = _tm_project(tmp_path, apix=4.0, H=128, W=128, n_mics=n_mics,
                                    params=dict(COARSE, template_file=_template(tmp_path), figures="none", **params))
    calls = []
    kws = _KWS
    kws.clear()

    def run(self, img, *a, **k):
        calls.append(float(img.float().std()))
        dec = run.next_decoy                               # (null_image was just called: the decoy search)
        run.next_decoy = False
        kws.append(dict(k, decoy=dec, bounds_now=valid_bounds(img)))
        if hook is not None:
            hook(len(calls))
        if dec:
            r = _res(_xy(len(decoy_cc)), [6.0, 5.5][:len(decoy_cc)], decoy_cc)
            r["n_pixels"] = decoy_npix
            return r
        return _res(_xy(9), TARGET_Z, TARGET_CC)
    run.next_decoy = False
    decoys = tmfdr.decoy_movies(mids, params.get("decoy_share", 0.0))
    real_null = tmfdr.null_image

    def null(img, seed, bounds=None):
        run.next_decoy = True
        return real_null(img, seed, *(() if bounds is None else (bounds,)))
    monkeypatch.setattr(tm2d.Search, "run", run)
    monkeypatch.setattr(tmfdr, "null_image", null)
    if before is not None:
        before(prj, prj.job(tj.id))
    tm2d.run_templatematch(prj, prj.job(tj.id), log=lambda *a: None)
    return prj, prj.job(tj.id), mids, decoys, calls


def _keep(prj, j):
    z = prj.table(j, "picks").read(["keep", "snr", "score"])
    return np.asarray(z["keep"], bool), np.asarray(z["snr"]), np.asarray(z["score"])


def test_fdr_job_writes_decoys_and_keeps_by_snr(tmp_path, monkeypatch):
    """decoy_share 0.5 on 4 micrographs: 2 decoy searches (2 candidates each), pi 2. Targets 9 per micrograph (36),
    decoys at snr 6.9 / 6.0: at fdr 0.1 the cut is the lowest snr whose 2 (D + 1) / T <= 0.1 - snr 7.0 (24 targets,
    0 decoys above: 2 / 24; at 6.6, 28 targets and 2 decoys: 6 / 28); the picks table keeps exactly snr >= the cut, the
    summary says so."""
    prj, j, mids, decoys, calls = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5))
    assert len(decoys) == 2 and len(calls) == 6
    dz = prj.table(j, "decoys").read()
    assert sorted(set(int(m) for m in dz["movie"])) == sorted(decoys) and len(dz["snr"]) == 4
    keep, snr, _ = _keep(prj, j)
    est = tmfdr.fdr_cut(np.tile(TARGET_CC, 4), np.tile(DECOY_CC, 2), 2.0, 0.1)
    assert est["cut"] == pytest.approx(7.0, abs=1e-4)
    assert np.array_equal(keep, snr >= est["cut"] - 1e-6)
    s = prj.summary_of(j)
    assert s["threshold_by"] == "fdr" and s["fdr_available"] and s["decoy_micrographs"] == 2
    assert "phase-randomised" in s["fdr_scope"] and "not counted" in s["fdr_scope"]    # (a rate on noise, said so)
    assert s["decoy_candidates"] == 4 and s["fdr_snr_cut"] == pytest.approx(7.0, abs=1e-3)
    assert s["picks"] == int(keep.sum()) == 24 and s["fdr_estimate"] == 0.0
    pkt = prj.pick_table(j)
    assert int(pkt["n_kept"].sum()) == 24
    # the poses table (Extract / Reconstruct read it) keeps what the picks table keeps
    pz = prj.table(j, "particles").read(["keep"])
    assert int(np.asarray(pz["keep"], bool).sum()) == 24


def test_no_cut_keeps_nothing_and_says_so(tmp_path, monkeypatch):
    """fdr 0.01 on the same scores: no cut holds (at best 2 (0 + 1) / 24 = 0.083), so nothing is kept, the summary's
    threshold is None (the catalog's thresholds are NULL: its median ended the run before) and a warning says why."""
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.01, decoy_share=0.5))
    assert j.status == "finished"
    s = prj.summary_of(j)
    assert s["picks"] == 0 and not _keep(prj, j)[0].any() and s["threshold"] is None and s["fdr_snr_cut"] is None
    assert any("no cut reaches FDR" in w for w in s.get("warnings") or [])
    pt.set_threshold(prj, j, 8.0)                          # by z from there, on the same job
    keep, _, z = _keep(prj, prj.job(j.id))
    assert np.array_equal(keep, z >= 8.0) and prj.summary_of(prj.job(j.id))["picks"] == int(keep.sum())


def test_fdr_changed_on_the_same_job_and_undone(tmp_path, monkeypatch):
    """fdr 0.1 -> 0.25 on the same job (cut 7.0 -> 6.2: 2 (2 + 1) / 32), a preview at another rate, to z and back by
    Undo, step by step."""
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5))
    k0 = _keep(prj, j)[0].copy()
    out = pt.set_threshold(prj, j, None, fdr=0.25)
    assert out["in_place"] and out["changed"]
    j1 = prj.job(j.id)
    assert j1.params["fdr"] == 0.25 and j1.params["threshold_by"] == "fdr"
    keep, snr, _ = _keep(prj, j1)
    cut = tmfdr.fdr_cut(np.tile(TARGET_CC, 4), np.tile(DECOY_CC, 2), 2.0, 0.25)["cut"]
    assert cut == pytest.approx(6.2, abs=1e-4) and np.array_equal(keep, snr >= cut - 1e-6) and keep.sum() == 32
    assert prj.summary_of(j1)["fdr_target"] == 0.25
    pv = pt.preview(prj, j1, fdr=0.1)
    assert pv["fdr"]["fdr_snr_cut"] == pytest.approx(7.0, abs=1e-4) and pv["fdr"]["fdr_picks"] == 24
    # to z on the same job: the z threshold keeps z >= 8 again
    pt.set_threshold(prj, j1, 8.0, threshold_by="z")
    keep, _, z = _keep(prj, prj.job(j.id))
    assert np.array_equal(keep, z >= 8.0)
    pt.undo(prj, prj.job(j.id))
    keep, snr, _ = _keep(prj, prj.job(j.id))
    assert prj.job(j.id).params["threshold_by"] == "fdr" and np.array_equal(keep, snr >= cut - 1e-6)
    pt.undo(prj, prj.job(j.id))
    assert np.array_equal(_keep(prj, prj.job(j.id))[0], k0) and prj.job(j.id).params["fdr"] == 0.1
    pt.set_threshold(prj, prj.job(j.id), 8.0)              # a z threshold given alone (MCP, older callers): by z
    keep, _, z = _keep(prj, prj.job(j.id))
    assert prj.job(j.id).params["threshold_by"] == "z" and np.array_equal(keep, z >= 8.0)


def test_z_job_with_decoys_reports_the_fdr_of_its_z_picks(tmp_path, monkeypatch):
    """threshold_by z with decoys: picks are z >= 8 as without them; the summary gives the decoys that threshold keeps
    (none here: the decoys' z is 6.0 / 5.5) and the FDR of those picks."""
    prj, j, mids, decoys, calls = _run(tmp_path, monkeypatch, dict(threshold_by="z", decoy_share=0.5))
    keep, _, z = _keep(prj, j)
    assert np.array_equal(keep, z >= 8.0) and len(calls) == 6
    s = prj.summary_of(j)
    assert s["threshold_by"] == "z" and s["z_decoys_kept"] == 0 and s["z_fdr_estimate"] == 0.0
    assert s["fdr_available"] and s["decoy_micrographs"] == 2
    with pytest.raises(ValueError, match="z or fdr"):
        pt.set_threshold(prj, j, None, threshold_by="q")
    pt.set_threshold(prj, j, None, threshold_by="fdr", fdr=0.1)           # decoys searched: fdr may be chosen after
    assert int(_keep(prj, prj.job(j.id))[0].sum()) == 24


def test_rethreshold_job_carries_the_decoys(tmp_path, monkeypatch):
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="z", decoy_share=0.5))
    new = tm2d.rethreshold(prj, j, 8.0, threshold_by="fdr", fdr=0.1)
    assert new.params["threshold_by"] == "fdr" and tmfdr.has_decoys(prj, new)
    keep, snr, _ = _keep(prj, new)
    assert int(keep.sum()) == 24 and np.array_equal(keep, snr >= 7.0 - 1e-6)
    assert prj.summary_of(new)["fdr_snr_cut"] == pytest.approx(7.0, abs=1e-3)


def test_no_decoys_no_fdr(tmp_path, monkeypatch):
    """A job without decoys (decoy_share 0, the default): fdr refused when made and on the threshold page; z
    picks and summary as before (no fdr keys but fdr_available False)."""
    with pytest.raises(ValueError, match="decoy_share"):
        _run(tmp_path / "a", monkeypatch, dict(threshold_by="fdr", decoy_share=0.0))
    prj, j, mids, decoys, calls = _run(tmp_path / "b", monkeypatch, dict(decoy_share=0.0))
    assert not decoys and len(calls) == 4 and not tmfdr.has_decoys(prj, j)
    keep, _, z = _keep(prj, j)
    assert np.array_equal(keep, z >= 8.0)
    assert "fdr_snr_cut" not in prj.summary_of(j)
    with pytest.raises(ValueError, match="no decoys"):
        pt.set_threshold(prj, j, None, threshold_by="fdr", fdr=0.1)


def test_old_job_keeps_its_z_picks(tmp_path, monkeypatch):
    """A job made before (version 6: no threshold_by, decoy_share, fdr in its params) migrates to z without decoys, and
    re-flagging it keeps by z exactly as keep_for did."""
    d = tm2d.TemplateMatchSettings.migrate(dict(mode="fast", min_z=5.0), 6)
    assert d["threshold_by"] == "z" and d["decoy_share"] == 0.0
    new = tm2d.TemplateMatchSettings()                   # (new jobs: by z, no decoys - the FDR is opt-in: against
    assert new.threshold_by == "z" and new.decoy_share == 0.0 and new.fdr == 0.05    # noise only, tmfdr)
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(decoy_share=0.0))
    p = {k: v for k, v in j.params.items() if k not in ("threshold_by", "fdr", "decoy_share")}
    with prj._db() as c:                                 # (the params as a version-6 job has them)
        import json
        c.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(p), j.id))
    j = prj.job(j.id)
    assert tmfdr.by(j.params) == "z"
    pt.set_threshold(prj, j, 7.0)
    keep, _, z = _keep(prj, prj.job(j.id))
    assert np.array_equal(keep, z >= 7.0)
    assert "threshold_by" not in pt.values(prj.job(j.id))


# ------------------------------------------------------------------------------------------------- picks while it runs
def test_kept_by_z_while_it_runs_and_cut_at_the_end(tmp_path, monkeypatch):
    """Every micrograph is written kept by z (z >= 8: 3 of 9) while the job runs - not the cut of the
    micrographs so far applied from the second decoy micrograph on, under any reader of the picks; the end of the
    run applies the whole job's cut (snr >= 7.0: 6 of 9)."""
    got = []
    real = tm2d.write_micrograph

    def spy(project, job, m, r, **kw):
        k = real(project, job, m, r, **kw)
        got.append(int(np.asarray(k, bool).sum()))
        return k
    monkeypatch.setattr(tm2d, "write_micrograph", spy)
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5))
    assert got == [3, 3, 3, 3]
    keep, snr, _ = _keep(prj, j)
    assert int(keep.sum()) == 24 and np.array_equal(keep, snr >= 7.0 - 1e-6)
    assert prj.job(j.id).params["threshold_by"] == "fdr"


def test_picks_taken_as_they_are_made_stay_by_z(tmp_path, monkeypatch):
    """An Extract following the job (param follow) takes each micrograph's picks as it is written and never
    reads them again; the job ends kept by z (threshold_by z, fdr_deferred names the reader), its summary says why and
    still gives the FDR of those z picks; Keep by FDR on the finished job is then the user's choice."""
    def follower(prj, tj):
        prj.new_job("Extract", dict(picks=tj.id, follow=True), [tj], "follows")
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5),
                                   before=follower)
    j = prj.job(j.id)
    keep, _, z = _keep(prj, j)
    assert np.array_equal(keep, z >= 8.0) and int(keep.sum()) == 12
    assert j.params["threshold_by"] == "z" and any("follows" in w for w in j.params["fdr_deferred"])
    s = prj.summary_of(j)
    assert s["threshold_by"] == "z" and s["picks"] == 12 and s["z_fdr_estimate"] == 0.0
    assert any("took them as they were made" in w for w in s.get("warnings") or [])


def test_a_rule_reads_the_decoys_values_too(tmp_path, monkeypatch):
    """A rule on defocus_u (12,000 A for every candidate, decoys too) applied to an FDR job: the decoys pass
    it as the picks do - before, the decoys had no defocus_u, every decoy was dropped by the rule and the estimate fell
    to 0 with the cut lowered to every target."""
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5))
    dz = prj.table(j, "decoys").read()
    for c in ("defocus_u", "defocus_v", "rot", "tilt", "psi", "inside"):
        assert c in dz, c
    pt.set_threshold(prj, j, None, rules=["defocus_u >= 10000"])
    s = prj.summary_of(prj.job(j.id))
    assert s["decoy_candidates"] == 4 and s["fdr_snr_cut"] == pytest.approx(7.0, abs=1e-3) and s["picks"] == 24
    est = tmfdr.job_estimate(prj, prj.job(j.id))
    assert est["decoys"] == 0 and est["decoy_candidates"] == 4
    with pytest.raises(ValueError, match="decoys have no such value"):
        monkeypatch.setattr(tmfdr, "rule_gap", lambda *a, **k: ["something"])
        pt.set_threshold(prj, prj.job(j.id), None, rules=["defocus_u >= 11000"])


def test_decoys_keep_the_poses_of_their_search(tmp_path, monkeypatch):
    """A decoy candidate's rot / tilt / psi are its search's, as a pick's are: the run passed the decoy search on
    without them, every decoy was stored at 0 / 0 / 0, and a rule on a pose angle (tilt 60..120: side views) was
    applied to the picks alone - no decoy passed it, so the estimate fell to 0 decoys whatever the picks were."""
    real = _res

    def posed(xy, z, cc):
        r = real(xy, z, cc)
        n = len(r["z"])
        r.update(rot=np.full(n, 33.0), tilt=np.full(n, 77.0), psi=np.full(n, -120.0))
        return r
    monkeypatch.setattr(sys.modules[__name__], "_res", posed)
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5))
    dz = prj.table(j, "decoys").read()
    assert len(dz["score"]) == 4
    for c, v in (("rot", 33.0), ("tilt", 77.0), ("psi", -120.0)):
        assert np.allclose(dz[c], v), (c, dz[c])
    pt.set_threshold(prj, j, None, rules=["tilt 60..120"])
    est = tmfdr.job_estimate(prj, prj.job(j.id))
    assert est["decoy_candidates"] == 4                 # (the decoys pass the pose rule as the picks do)


def test_decoys_searched_over_the_same_area_and_counted_by_it(tmp_path, monkeypatch):
    """Each decoy search is given its micrograph's valid bounds, and pi is the pixels searched on the
    micrographs over those on the decoy copies: decoy searches of half the area (50,000 vs 100,000 px) make pi 4, not
    the micrograph count's 2."""
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.2, decoy_share=0.5),
                                   decoy_npix=50000)
    dec = [k for k in _KWS if k["decoy"]]
    assert len(dec) == 2 and all(k.get("bounds") is not None and tuple(k["bounds"]) == k["bounds_now"] for k in dec)
    s = prj.summary_of(j)
    assert s["fdr_pi"] == pytest.approx(4.0) and s["decoy_micrographs"] == 2
    est = tmfdr.fdr_cut(np.tile(TARGET_CC, 4), np.tile(DECOY_CC, 2), 4.0, 0.2)
    assert s["fdr_snr_cut"] == pytest.approx(est["cut"], abs=1e-3)


def test_rethreshold_keeps_decoy_searches_without_candidates(tmp_path, monkeypatch):
    """Decoy searches that found nothing are decoy searches (the source counts them, the copy too - it rebuilt
    its decoys from their rows and lost them); the copy's keep is made before it is marked finished; the P(ice) limit
    asked for is the copy's."""
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="z", decoy_share=0.5), decoy_cc=[])
    s = prj.summary_of(j)
    assert tmfdr.has_decoys(prj, j) and s["fdr_available"] and s["decoy_micrographs"] == 2
    assert s["decoy_candidates"] == 0
    seen = []
    real = pt.reflag

    def spy(project, job, *a, **k):
        seen.append(project.job(job.id).status)
        return real(project, job, *a, **k)
    monkeypatch.setattr(pt, "reflag", spy)
    new = tm2d.rethreshold(prj, j, None, threshold_by="fdr", fdr=0.1, min_ice=0.0)
    assert seen and "finished" not in seen
    new = prj.job(new.id)
    assert new.status == "finished" and tmfdr.has_decoys(prj, new) and new.params["region_filter"] is False
    keep, snr, _ = _keep(prj, new)                       # (no decoy: 2 (0 + 1) / T <= 0.1 from 20 picks: all 36)
    s1 = prj.summary_of(new)
    assert int(keep.sum()) == 36 and s1["picks"] == 36 and s1["fdr_available"] and s1["decoy_micrographs"] == 2


def test_finalize_of_a_stopped_fdr_job_applies_the_cut(tmp_path, monkeypatch):
    """A job stopped after 4 of 5 micrographs (2 decoy searches) and finalized keeps the 4 micrographs by the
    whole cut of what it searched - not by the picks its run wrote (by z, or before by a provisional cut)."""
    def stop(n):
        if n == 7:                                       # m1, m2 + decoy, m3, m4 + decoy, then m5: the job ends there
            raise RuntimeError("stopped")
    with pytest.raises(RuntimeError, match="stopped"):
        _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5), n_mics=5, hook=stop)
    from celeris.project import Project
    from celeris.finalize import finalize_job
    prj = Project(str(tmp_path / "prj"))
    j = [prj.job(int(i)) for i in prj.jobs("TemplateMatch")["id"]][0]
    if j.status == "running":
        prj.set_status(j, "failed", dict(error="stopped"))
    j = finalize_job(prj, j.id, chain=False, log=lambda *a: None)
    keep, snr, _ = _keep(prj, j)
    assert len(keep) == 36
    cut = tmfdr.fdr_cut(np.tile(TARGET_CC, 4), np.tile(DECOY_CC, 2), 2.0, 0.1)["cut"]
    assert np.array_equal(keep, snr >= cut - 1e-6) and int(keep.sum()) == 24
    assert prj.summary_of(j)["picks"] == 24 and prj.summary_of(j)["threshold_by"] == "fdr"


def test_a_z_threshold_given_means_z_everywhere(tmp_path, monkeypatch):
    """With threshold= at creation (MCP / api) keeps by z; tm2d.rethreshold with a threshold keeps by z; the
    preview of threshold_by z on an FDR job counts z picks (it kept the job's FDR mode without a cut: 0)."""
    from celeris import jobs
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5))
    mc = prj.job(j.params["micrographs"])
    nj = jobs.new_job(prj, "TemplateMatch", dict(micrographs=mc.id),
                      dict(template_file=_template(tmp_path), threshold=7.4, diameter_a=60.0))
    assert nj.params["threshold_by"] == "z"
    nj2 = jobs.new_job(prj, "TemplateMatch", dict(micrographs=mc.id),
                       dict(template_file=_template(tmp_path), threshold=7.4, threshold_by="fdr", decoy_share=0.25,
                            diameter_a=60.0))
    assert nj2.params["threshold_by"] == "fdr"              # (asked for together: as asked)
    with pytest.raises(ValueError, match="decoy_share"):     # (fdr without decoys - the default share 0 - refused)
        jobs.new_job(prj, "TemplateMatch", dict(micrographs=mc.id),
                     dict(template_file=_template(tmp_path), threshold_by="fdr", diameter_a=60.0))
    rt = tm2d.rethreshold(prj, j, 7.4)
    keep, _, z = _keep(prj, rt)
    assert rt.params["threshold_by"] == "z" and np.array_equal(keep, z >= 7.4) and int(keep.sum()) == 20
    pv = pt.preview(prj, j, threshold=7.4, threshold_by="z")
    assert pv["new"]["picks"] == 20
    assert pt.preview(prj, j, threshold=7.4)["new"]["picks"] == 20        # (a number alone: z, as set_threshold)


def test_automatic_z_and_stale_fdr_numbers(tmp_path, monkeypatch):
    """A new job at the automatic threshold keeps each micrograph by its own auto_th (8.0 here: 12 picks) -
    it was z >= 0 (36); back to z in place drops the no-cut warning; a z edit recomputes the z picks' FDR."""
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.01, decoy_share=0.5))
    assert any(w.startswith(tmfdr.NO_CUT) for w in prj.summary_of(j)["warnings"])
    rt = tm2d.rethreshold(prj, j, 0.0, threshold_by="z")
    keep, _, z = _keep(prj, rt)
    assert int(keep.sum()) == 12 and np.array_equal(keep, z >= 8.0)
    pt.set_threshold(prj, j, None, threshold_by="z")
    s = prj.summary_of(prj.job(j.id))
    assert s["picks"] == 12 and not any(str(w).startswith(tmfdr.NO_CUT) for w in s.get("warnings") or [])
    assert s["z_decoys_kept"] == 0
    pt.set_threshold(prj, prj.job(j.id), 5.0)                # (the decoys' z 6.0 / 5.5 pass 5: 2 on each decoy search)
    s = prj.summary_of(prj.job(j.id))
    assert s["picks"] == 36 and s["z_decoys_kept"] == 4 and s["z_fdr_estimate"] == pytest.approx(2 * 4 / 36, abs=1e-4)


def test_stopped_fdr_job_without_a_decoy_search_ends_kept_by_z(tmp_path, monkeypatch):
    """A threshold_by fdr job stopped before its first decoy search (decoy micrographs 2 and 4; stopped in micrograph 2)
    and finalized: no rate can be measured, so it ends kept by z with threshold_by "z" and a warning saying why - not
    silently by z while its settings say fdr, where a later change of another limit cut the picks by an FDR without
    decoys and kept none."""
    def stop(n):
        if n == 2:                                       # m1, then m2's search: the job ends before m2's decoy search
            raise RuntimeError("stopped")
    with pytest.raises(RuntimeError, match="stopped"):
        _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5), n_mics=5, hook=stop)
    from celeris.project import Project
    from celeris.finalize import finalize_job
    prj = Project(str(tmp_path / "prj"))
    j = [prj.job(int(i)) for i in prj.jobs("TemplateMatch")["id"]][0]
    if j.status == "running":
        prj.set_status(j, "failed", dict(error="stopped"))
    assert not tmfdr.has_decoys(prj, j)
    j = finalize_job(prj, j.id, chain=False, log=lambda *a: None)
    keep, _, z = _keep(prj, j)
    assert len(keep) == 9 and np.array_equal(keep, z >= 8.0)
    assert j.params["threshold_by"] == "z"
    s = prj.summary_of(j)
    assert s["threshold_by"] == "z" and s["picks"] == 3 and s.get("fdr_available") is False
    assert any("no decoy" in str(w) for w in s.get("warnings") or []), s.get("warnings")
    pt.set_threshold(prj, j, None, max_std=100.0)          # a later change of another limit: still by z
    j = prj.job(j.id)
    assert j.params["threshold_by"] == "z" and _keep(prj, j)[0].any()


def test_has_decoys_raises_real_errors(tmp_path, monkeypatch):
    """has_decoys is False for a job without the searched table, and lets any other failure through (before: every
    exception read as "no decoys", which ended an fdr job silently by z)."""
    prj, j, mids, decoys, _ = _run(tmp_path, monkeypatch, dict(threshold_by="fdr", fdr=0.1, decoy_share=0.5))
    assert tmfdr.has_decoys(prj, j)

    def missing(*a, **k):
        raise FileNotFoundError("searched")
    monkeypatch.setattr(tmfdr, "searches", missing)
    assert not tmfdr.has_decoys(prj, j)

    def broken(*a, **k):
        raise RuntimeError("catalog broken")
    monkeypatch.setattr(tmfdr, "searches", broken)
    with pytest.raises(RuntimeError, match="catalog broken"):
        tmfdr.has_decoys(prj, j)
