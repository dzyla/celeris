# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoRefine3D's automatic working box (max_res_a 0; tomo_refine.auto_box, refine(box_auto=True)) on CPU.

A refinement at a coarse resolution uses only the inner part of the stacks' Fourier space: each iteration inserts its
band (1.3 x the resolution + 6 shells), and the Fourier grid's spacing (1 / the box in Å) does not depend on the
working box. The automatic box keeps its Nyquist 1.5 x past that band and grows as the resolution improves; the last
reconstruction (the FSC reported, the maps written, the mask checks) is on the stacks' box.

- auto_box's numbers (a 481 Å field of view at 13.4 Å: 162 px instead of the stacks' 224), never above the stacks' box;
- a low-resolution phantom (particle low-passed to 100 Å, noise 4, stacks 96 px of 6 Å, a 576 Å field of view: ~48 Å),
  two TomoRefine3D jobs from the same start in the same mask: max_res_a 0 stays on a smaller box (70 px), writes its
  maps on the stacks' grid at the full box's scale, and its poses, map and resolution are the full box's (max_res_a
  12 Å);
  measured: 27 of 27 particles within 0.03 deg of the full box's, map cc 0.999997 (with masks resampled in Fourier
  space and fresh noise estimates on growth 5 of 27 ended > 2 deg apart); any left apart must be noise-limited either
  way (far from the truth in the full box's run too);
- at fixed poses (one iteration, no rotation or origin moves) box_mode auto and full give the same FSC (within the
  phase randomisation's spread over two seeds), resolution, mask check and map;
- the particle with its detail (stacks 64 px of 6 Å, ~21 Å) at its true poses, one iteration from a 90 Å start (40 px,
  Nyquist 20 Å): the last reconstruction is on the stacks' box - the resolution is the full box's, not capped;
- a job made before settings version 2 keeps the stacks' box (box_mode full) when run again;
- TomoExtract's pixel note when the picks' map is far coarser than the stacks' Nyquist.

    pytest -q tests/test_tomo_auto_box.py
"""
import numpy as np
import pytest
import torch

import test_tomo_refine as T
from celeris import abinitio as ab
from celeris import tomo_pick as tk
from celeris import tomo_refine as tf

CROPS = dict(low=96, sharp=64)
DEV = torch.device("cpu")


def test_auto_box_numbers():
    assert tf.auto_box(224 * 2.149, 224, 13.4) == 162          # 2.97 Å/px instead of 2.149
    assert tf.auto_box(224 * 2.149, 224, 20.0) == 120
    assert tf.auto_box(224 * 2.149, 224, 5.0) == 224           # never above the stacks' box
    assert tf.auto_box(224 * 2.149, 224, 0.0) == 224
    for res in (8.0, 13.4, 20.0, 40.0):                        # Nyquist 1.5 x past the band, FFT-friendly
        b = tf.auto_box(768.0, 1024, res)
        assert b / 2 - 1 >= 1.5 * (1.3 * 768.0 / res + 6) and b % 2 == 0
        m = b
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        assert m == 1, b


def test_rebox_keeps_values_and_band():
    g = torch.Generator().manual_seed(0)
    v = torch.randn((48, 48, 48), generator=g)
    from celeris.maputil import kgrid3
    k = kgrid3(48, "cpu")
    v = torch.fft.irfftn(torch.fft.rfftn(v) * (k < 15), s=v.shape)       # band-limited inside the smaller box
    up = tf._rebox(v, 64)
    assert up.shape == (64, 64, 64)
    assert torch.allclose(tf._rebox(up, 48), v, atol=1e-5)
    assert abs(float(up.mean()) - float(v.mean())) < 1e-6


def test_masks_resampled_without_ringing():
    """A soft sphere moved between boxes in real space keeps 0 outside and 1 inside its edge; the Fourier crop rang."""
    m64 = ab.sphere_mask(64, 20.0, 3.0, "cpu")
    m48 = tf._regrid_mask(m64, 48)
    r = torch.sqrt(sum(g_ ** 2 for g_ in torch.meshgrid(*(torch.arange(48.0) - 24,) * 3, indexing="ij")))
    r48, e48 = 20.0 * 48 / 64, 3.0 * 48 / 64                          # the sphere in 48-px voxels
    out, inn = r > r48 + e48 + 1.5, r < r48 - 1.5
    assert float(m48.min()) >= 0 and float(m48.max()) <= 1
    assert float(m48[out].max()) < 1e-3 and float(m48[inn].min()) > 0.999
    ring = tf._rebox(m64, 48)
    assert float(ring[out].abs().max()) > 0.005 and float(ring[inn].min()) < 0.995    # (why not _rebox: 0.007, 0.991)
    back = tf._regrid_mask(m48, 64)
    assert float((back - m64).abs().max()) < 0.2 and float((back - m64).abs().mean()) < 0.01


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    """Two simulated sets (36 particles, the particle 168 Å): low - the particle low-passed to 100 Å, noise 4, poses 4°
    off, stacks 96 px at 6 Å; sharp - the particle with its detail, noise 0.3, true poses, stacks 64 px."""
    out = {}
    for name, maps in (("low", [T._lp(T.particle(), 100.0).astype(np.float32)]), ("sharp", None)):
        tmp = tmp_path_factory.mktemp(name)
        rng = np.random.default_rng(5)
        CROP = CROPS[name]
        star, X, sub, part, vmap = T.simulate(tmp, seed=1, noise=4.0 if maps else 0.3, maps=maps)
        vmap = maps[0] if maps else vmap
        n = len(X)
        Mp = tk.matrices(part)
        if maps:
            Mp = T.small_rotations(n, 4.0, rng) @ Mp
        P, reg, j3 = T.project_with_stacks(tmp, X, sub, tk.euler(Mp), np.arange(n) % 2 + 1, box=CROP + 8, crop=CROP)
        mask = tf.sphere_for(tf.TomoSet.load(P, j3.id, DEV, log=lambda *a: None), CROP, 300.0 if maps else 240.0, DEV)
        out[name] = (P, j3.id, vmap, mask, tmp)
        out[name + "_truth"] = tk.matrices(part)
    return out


def _mrc(path, v):
    import mrcfile
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(np.asarray(v, np.float32))
        m.voxel_size = T.APIX
    return str(path)


def _job(P, j3, vmap, mask, tmp, max_res_a, **kw):
    """A TomoRefine3D job, 3 iterations from the particle low-passed to 60 Å, in the given sphere mask: its summary,
    poses and map_nomask.mrc."""
    from celeris import tomojobs
    from celeris.maputil import read_mrc
    ref = _mrc(tmp / "ref.mrc", T._lp(vmap, 60.0))
    setting = kw.pop("mask_setting", None) or _mrc(tmp / "mask.mrc", mask.numpy())
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3), dict(dict(
        sym="C1", n_iter=3, res_start_a=60.0, reference_map=ref, diameter_a=170.0, sharpen=False, local_res=False,
        ref_denmod=False, mask=setting, max_res_a=max_res_a), **kw))
    summ = dict(tomojobs.tomo_registry()["TomoRefine3D"].run(P, j), _id=j.id)
    q = tf.read_poses(P, j.id)
    v, apix = read_mrc(P.job(j.id).find("map_nomask.mrc"))
    return summ, q, np.asarray(v, np.float32), apix


def test_low_resolution_runs_on_a_smaller_box(sets):
    """max_res_a 0 against max_res_a at the stacks' Nyquist (12 Å: the full box, the earlier default), same start and mask:
    the automatic run stays on a smaller box, writes its maps on the stacks' grid at the same scale, and its poses, map
    and resolution are the full box's."""
    P, j3, vmap, mask, tmp = sets["low"]
    CROP = CROPS["low"]
    sf, qf, mf, af = _job(P, j3, vmap, mask, tmp, 2 * T.APIX)
    sa, qa, ma, aa = _job(P, j3, vmap, mask, tmp, 0.0)
    assert "working_box" not in sf and sf["box"] == CROP
    wb = sa["working_box"]
    assert max(wb["boxes"]) < CROP and wb["rec_boxes"][-1] == wb["box"] == wb["written_box"] == CROP, wb
    assert sa["box"] == CROP and abs(sa["apix"] - T.APIX) < 1e-3 and ma.shape == mf.shape and abs(aa - af) < 1e-3
    assert np.array_equal(qf["uid"], qa["uid"])
    d = T.angle_deg(tk.matrices(np.c_[qf["rot"], qf["tilt"], qf["psi"]]),
                    tk.matrices(np.c_[qa["rot"], qa["tilt"], qa["psi"]]))
    do = np.linalg.norm(np.c_[qf["origin_x_a"] - qa["origin_x_a"], qf["origin_y_a"] - qa["origin_y_a"],
                              qf["origin_z_a"] - qa["origin_z_a"]], axis=1)
    rf, ra = float(sf["resolution_a"]), float(sa["resolution_a"])
    lo, hi = T._lp(mf, rf), T._lp(ma, rf)
    scale = float((lo * hi).sum() / (hi * hi).sum())
    cc = T.map_cc(mf, ma, res_a=rf)
    # the particles the two runs leave > 2 deg apart: noise-limited either way? (their errors against the true poses)
    # each kept particle's truth: the true pose nearest its start (the start is 4 deg off it; random poses are far apart)
    z = P.table(P.job(j3), "particles").read()                          # (TomoExtract keeps some of the picks)
    M0, Mall = tk.matrices(np.c_[z["rot"], z["tilt"], z["psi"]]), sets["low_truth"]
    near = np.array([int(np.argmin(T.angle_deg(np.repeat(m[None], len(Mall), 0), Mall))) for m in M0])
    e0 = T.angle_deg(M0, Mall[near])
    assert len(set(near.tolist())) == len(near) and 3.0 < np.median(e0) < 5.0, (np.median(e0), near)
    row = {u: i for i, u in enumerate(np.asarray(z["uid"]).tolist())}
    Mt = Mall[near[[row[u] for u in np.asarray(qf["uid"]).tolist()]]]
    ef = T.angle_deg(tk.matrices(np.c_[qf["rot"], qf["tilt"], qf["psi"]]), Mt)
    ea = T.angle_deg(tk.matrices(np.c_[qa["rot"], qa["tilt"], qa["psi"]]), Mt)
    apart = d > 2.0
    print(dict(apart=int(apart.sum()), err_full_apart=np.round(ef[apart], 1).tolist(),
               err_auto_apart=np.round(ea[apart], 1).tolist(), err_full_median=float(np.median(ef)),
               err_auto_median=float(np.median(ea)), err_full_others=float(np.median(ef[~apart]))))
    print(dict(boxes=wb["boxes"], pose_median=float(np.median(d)), pose_p90=float(np.percentile(d, 90)), within_2deg=float(np.mean(d < 2.0)),
               origin_median=float(np.median(do)), res=(rf, ra), cc=cc, scale=scale,
               seconds=(sf["seconds"], sa["seconds"])))
    # measured: median 0.013 deg, all 27 within 2 deg, origins 0.11 Å, map cc 0.999997
    assert np.median(d) < 0.2 and np.mean(d < 2.0) >= 0.95, (np.median(d), np.mean(d < 2.0))
    assert np.median(do) < 0.5, np.median(do)
    assert cc > 0.99, cc
    assert abs(scale - 1) < 0.05, scale                                 # (written at the full box's scale)
    box_a = CROP * T.APIX
    assert abs(box_a / rf - box_a / ra) <= 1.0 + 1e-6, (rf, ra)         # within one shell
    assert abs(np.median(ef) - np.median(ea)) < 1.0, (np.median(ef), np.median(ea))
    if apart.any():                                                    # (any left apart: noise-limited either way)
        assert np.median(ef[apart]) > 3 * np.median(ef[~apart]), (ef[apart], np.median(ef[~apart]))


def _seed_spread(P, summ, mask):
    """The FSC noise used: the largest difference between two phase-randomisation seeds of the corrected FSC of a job's
    half maps in the given mask."""
    from celeris.maputil import read_mrc
    h1, h2 = (torch.as_tensor(np.asarray(read_mrc(P.job(summ["_id"]).find(f))[0], np.float32))
              for f in ("half1_unfil.mrc", "half2_unfil.mrc"))
    f0, f1 = (ab.corrected_masked_fsc(h1, h2, mask, seed=sd).numpy() for sd in (0, 100))
    return float(np.abs(f0 - f1).max())


@pytest.mark.parametrize("mode", ["given", "static"])
def test_same_poses_same_measurement(sets, mode):
    """At fixed poses (one iteration, n_local 0: one rotation and one origin per particle) box_mode auto and full make
    the same last reconstruction: FSC within the phase randomisation's spread (two seeds of the stacks' box's curve),
    the same resolution, mask check and map - with a given mask, and with a static one (made on the stacks' box from
    the start, resampled to the working box for the iterations)."""
    P, j3, vmap, mask, tmp = sets["low"]
    kw = dict(n_iter=1, n_local=0, max_offset_a=1e-3, **({"mask_setting": "static"} if mode == "static" else {}))
    sf, qf, mf, af = _job(P, j3, vmap, mask, tmp, 0.0, box_mode="full", **kw)
    sa, qa, ma, aa = _job(P, j3, vmap, mask, tmp, 0.0, box_mode="auto", **kw)
    if mode == "static":
        from celeris.maputil import read_mrc
        mk = [np.asarray(read_mrc(P.job(x["_id"]).find("mask.mrc"))[0]) for x in (sf, sa)]
        assert np.abs(mk[0] - mk[1]).max() < 1e-4, np.abs(mk[0] - mk[1]).max()
        mask = torch.as_tensor(mk[0])
    wb = sa["working_box"]
    assert "working_box" not in sf and wb["boxes"][0] < CROPS["low"] == wb["rec_boxes"][-1], wb
    for k in ("rot", "tilt", "psi", "origin_x_a", "origin_y_a", "origin_z_a"):
        assert np.allclose(qf[k], qa[k], atol=2e-3), k
    fa, ff = np.asarray(sa["fsc_solvent"]), np.asarray(sf["fsc_solvent"])
    noise = _seed_spread(P, sf, mask)
    print(dict(res=(sf["resolution_a"], sa["resolution_a"]), max_diff=float(np.abs(fa - ff).max()), seed_spread=noise,
               outside=(sf["solvent_mask"].get("density_outside"), sa["solvent_mask"].get("density_outside"))))
    assert np.abs(fa - ff).max() <= max(noise, 1e-3), (np.abs(fa - ff).max(), noise)
    assert sf["resolution_a"] == sa["resolution_a"] and sf["box"] == sa["box"] == CROPS["low"]
    assert sf["solvent_mask"].get("density_outside") == pytest.approx(sa["solvent_mask"].get("density_outside"), abs=1e-3)
    assert T.map_cc(mf, ma) > 0.999


def test_static_mask_from_half_maps(sets):
    """A static mask from a start of two half maps (half_start; a Live round's start is the same kind) is made from
    those half maps read on the stacks' box, so box_mode auto and full write the same mask."""
    from celeris import tomojobs
    from celeris.maputil import read_mrc
    P, j3, vmap, mask, tmp = sets["sharp"]
    s1 = _job(P, j3, vmap, mask, tmp, 0.0, box_mode="full", n_iter=1, n_local=0, max_offset_a=1e-3)[0]
    mk = {}
    for mode in ("full", "auto"):
        j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=s1["_id"], reference=s1["_id"]), dict(
            sym="C1", n_iter=1, res_start_a=60.0, diameter_a=170.0, sharpen=False, local_res=False, ref_denmod=False,
            mask="static", half_start=True, n_local=0, max_offset_a=1e-3, box_mode=mode))
        summ = tomojobs.tomo_registry()["TomoRefine3D"].run(P, j)
        assert summ["start"] == "own_half_maps"
        assert (mode == "full") == ("working_box" not in summ) and min(summ.get("working_box", {}).get("boxes", [0])) < CROPS["sharp"]
        mk[mode] = np.asarray(read_mrc(P.job(j.id).find("mask.mrc"))[0])
        assert 1e-3 < mk[mode].mean() < 0.8, mk[mode].mean()                    # a mask, not an empty or full box
    assert np.abs(mk["full"] - mk["auto"]).max() < 1e-4, np.abs(mk["full"] - mk["auto"]).max()


def test_signal_to_nyquist_gets_the_full_box(sets):
    """One iteration from 90 Å at the true poses (kept: no rotations, no origin moves), the search on the 90 Å box (40
    px, Nyquist 20 Å): the last reconstruction is on the stacks' box, so a resolution finer than the small box's
    Nyquist is measured as the full box measures it, not capped."""
    P, j3, vmap, mask, tmp = sets["sharp"]
    CROP, R0 = CROPS["sharp"], 90.0
    got = {}
    for auto in (False, True):
        S = tf.TomoSet.load(P, j3, DEV, log=lambda *a: None)
        b0 = S.auto_box(R0) if auto else S.c
        ref = np.zeros((S.c,) * 3, np.float32)
        o = (S.c - vmap.shape[0]) // 2
        ref[o:o + vmap.shape[0], o:o + vmap.shape[0], o:o + vmap.shape[0]] = T._lp(vmap, R0)
        out = tf.refine(S, tf._rebox(torch.as_tensor(ref), b0), sym="C1", n_iter=1, res_start=R0, n_local=0,
                        max_offset_a=1e-3, diameter_a=170.0, solvent_mask=mask, dev=DEV, log=lambda *a: None, box_auto=auto, b=b0)
        got[auto] = (S, out)
    (Sf, of), (Sa, oa) = got[False], got[True]
    b0 = Sa.auto_box(R0)
    assert b0 < CROP
    rf, ra = (ab.resolution_from_fsc(o_["fsc"], Sf.box_a) for o_ in (of, oa))
    print(dict(res=(rf, ra), boxes=oa["box_auto"]["boxes"]))
    assert oa["b"] == CROP and oa["history"][-1]["rec_box"] == CROP and oa["history"][-1]["box"] == b0, oa["box_auto"]
    assert torch.equal(Sf.Mp, Sa.Mp) or float(T.angle_deg(Sf.Mp.numpy(), Sa.Mp.numpy()).max()) < 1e-3
    assert rf == ra and np.abs(np.asarray(of["fsc"]) - np.asarray(oa["fsc"])).max() < 1e-3, (rf, ra)
    assert T.map_cc(of["map"].numpy(), oa["map"].numpy(), res_a=rf) > 0.999
    # the noise per shell: on growth the new shells take the band edge's value, as the stacks' box's run holds there
    assert len(of["sigma2"]) == len(oa["sigma2"]) and torch.allclose(of["sigma2"], oa["sigma2"], rtol=1e-3), \
        (of["sigma2"], oa["sigma2"])


def test_no_iteration_means_the_stacks_box(sets):
    """n_iter 0: the only reconstruction is the last one - on the stacks' box (working_box); refine refuses a smaller
    box then instead of writing its FSC under the stacks' box's summary."""
    from types import SimpleNamespace
    P, j3, vmap, mask, tmp = sets["sharp"]
    S = tf.TomoSet.load(P, j3, DEV, log=lambda *a: None)
    s = SimpleNamespace(max_res_a=0.0, box_mode="auto", n_iter=0, res_start_a=90.0)
    assert tf.working_box(S, s) == S.c and tf.working_box(S, SimpleNamespace(**{**vars(s), "n_iter": 1})) < S.c
    b0 = S.auto_box(90.0)
    with pytest.raises(ValueError, match="n_iter 0"):
        tf.refine(S, torch.zeros((b0,) * 3), n_iter=0, res_start=90.0, b=b0, box_auto=True, dev=DEV,
                  log=lambda *a: None)


def test_local_motion_with_the_auto_box(sets):
    """Local motion (local_radius_a, in Å: its window converted to the working pixel) on the automatic box: the
    per-image shifts are the stacks' box run's."""
    P, j3, vmap, mask, tmp = sets["sharp"]
    R0, got = 90.0, {}
    for auto in (False, True):
        S = tf.TomoSet.load(P, j3, DEV, log=lambda *a: None)
        b0 = S.auto_box(R0) if auto else S.c
        ref = np.zeros((S.c,) * 3, np.float32)
        o = (S.c - vmap.shape[0]) // 2
        ref[o:o + vmap.shape[0], o:o + vmap.shape[0], o:o + vmap.shape[0]] = T._lp(vmap, R0)
        out = tf.refine(S, tf._rebox(torch.as_tensor(ref), b0), sym="C1", n_iter=2, res_start=R0, n_local=0,
                        max_offset_a=1e-3, diameter_a=170.0, solvent_mask=mask, local_radius_a=2000.0, dev=DEV,
                        log=lambda *a: None, box_auto=auto, b=b0)
        got[auto] = (S.ishift.clone(), out)
    (i_f, of), (i_a, oa) = got[False], got[True]
    assert oa["b"] == of["b"] == CROPS["sharp"] and oa["history"][0]["box"] < CROPS["sharp"]
    d = (i_f - i_a).norm(dim=1)
    print(dict(shift_median=float(i_f.norm(dim=1).median()), diff_median=float(d.median()), diff_max=float(d.max())))
    assert float(i_f.abs().max()) > 0 and float(d.median()) < 0.25 * T.APIX, float(d.median())


def test_helical_with_the_auto_box(sets):
    """Helical refinement on the automatic box (its cylinder masks made again for each working box, the screw imposed
    at each box's pixel): it grows to the stacks' box for the last reconstruction, and its map is the stacks' box
    run's. (The particle is not a helix: this checks the box bookkeeping, not helical refinement.)"""
    from celeris import helical as hx
    P, j3, vmap, mask, tmp = sets["sharp"]
    R0, got = 90.0, {}
    for auto in (False, True):
        S = tf.TomoSet.load(P, j3, DEV, log=lambda *a: None)
        b0 = S.auto_box(R0) if auto else S.c
        ref = np.zeros((S.c,) * 3, np.float32)
        o = (S.c - vmap.shape[0]) // 2
        ref[o:o + vmap.shape[0], o:o + vmap.shape[0], o:o + vmap.shape[0]] = T._lp(vmap, R0)
        hel = hx.HelicalRefine(40.0, 30.0, "C1", 0.3, 85.0, 0.0, vote=False)
        out = tf.refine(S, tf._rebox(torch.as_tensor(ref), b0), sym="C1", n_iter=2, res_start=R0, n_local=0,
                        max_offset_a=1e-3, diameter_a=170.0, helical=hel, dev=DEV, log=lambda *a: None,
                        box_auto=auto, b=b0)
        got[auto] = out
    of, oa = got[False], got[True]
    assert oa["helical_run"] and oa["b"] == of["b"] == CROPS["sharp"], (oa["b"], of["b"])
    assert oa["history"][0]["box"] < CROPS["sharp"] == oa["history"][-1]["rec_box"], oa["history"]
    assert oa["ref_mask"].shape[0] == CROPS["sharp"] == oa["mask"].shape[0]
    cc = T.map_cc(np.asarray(of["map"].cpu()), np.asarray(oa["map"].cpu()))
    print(dict(boxes=[h["box"] for h in oa["history"]], cc=cc, res=(of["res"], oa["res"])))
    assert cc > 0.99, cc


def test_old_jobs_keep_the_stacks_box(sets):
    """A TomoRefine3D made before settings version 2 (no box_mode) is read as box_mode full - the stacks' box, as it
    ran then; a new job stores the current version and box_mode auto."""
    from types import SimpleNamespace
    from celeris import jobspec, tomojobs
    P, j3, vmap, mask, tmp = sets["low"]
    S = tf.TomoSet.load(P, j3, DEV, log=lambda *a: None)
    j = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=j3), dict(sym="C1", n_iter=1, res_start_a=60.0))
    params = dict(P.job(j.id).params)
    assert params["settings_version"] == tf.TomoRefine3DSettings.VERSION and params["box_mode"] == "auto"
    s_new = jobspec.settings_of(P.job(j.id), tf.TomoRefine3DSettings)
    assert tf.box_auto_of(s_new) and tf.working_box(S, s_new) < S.c
    old = {k: v for k, v in params.items() if k != "box_mode"}
    old["settings_version"] = 1
    s_old = jobspec.settings_of(SimpleNamespace(params=old), tf.TomoRefine3DSettings)
    assert s_old.box_mode == "full" and not tf.box_auto_of(s_old) and tf.working_box(S, s_old) == S.c
    # keyed on the setting being missing, not on the version number: a job of any older version without box_mode
    assert tf.TomoRefine3DSettings.migrate({k: v for k, v in params.items() if k != "box_mode"}, 1)["box_mode"] == "full"
    assert tf.TomoRefine3DSettings.migrate(dict(params, box_mode="auto"), 1)["box_mode"] == "auto"
    s_res = jobspec.settings_of(SimpleNamespace(params=dict(old, max_res_a=24.0)), tf.TomoRefine3DSettings)
    assert tf.working_box(S, s_res) == S.box_for(24.0)                   # an explicit limit as before
    with pytest.raises(ValueError):
        tf.box_auto_of(dataclasses_replace(s_new, box_mode="small"))


def dataclasses_replace(s, **kw):
    import dataclasses
    return dataclasses.replace(s, **kw)


def test_box_mode_refused_at_make():
    from celeris import jobspec
    with pytest.raises(ValueError, match="box_mode"):
        jobspec.coerce(tf.TomoRefine3DSettings, {"box_mode": "small"})
    assert jobspec.coerce(tf.TomoRefine3DSettings, {"box_mode": " Full"}) == {"box_mode": "full"}


def test_extract_pixel_note():
    """A note, never a warning: none for a picks' map at its own stacks' Nyquist (the built-in workflow's de novo bin-6
    map, 16.2 Å at 8.1 Å/px, before bin-2 stacks at 2.7 Å/px - refine2 reached 5.4 Å there); for a map not limited by
    its pixel, a pixel at a sixth of its resolution (room for a 3 x gain) when that is >= 1.5 x the stacks' pixel."""
    from celeris.tomo_extract import pixel_note

    class _P:
        def __init__(self, res, apix=0.0):
            self.res, self.apix = res, apix

        def summary_of(self, j):
            return {"resolution_a": self.res, "apix": self.apix}

    class _J:
        name = "007_TomoRefine3D"

    assert pixel_note(_P(16.2, 8.1), _J(), 2.7, 128, 256) is None          # at its own Nyquist (TOMO_TAIL)
    assert pixel_note(_P(13.4, 2.149), _J(), 2.149, 224, 448) is None      # a 3 x gain needs 2.23 Å/px: no note
    w = pixel_note(_P(30.0, 3.0), _J(), 1.0, 384, 768)                     # 30 Å from 3 Å/px stacks, new ones at 1 Å/px
    assert w and "warning" not in w and w["suggested_apix"] == pytest.approx(5.0) and w["factor"] == pytest.approx(5.0)
    assert "30.0 Å" in w["note"] and "5.0 Å/px" in w["note"] and "same information" not in w["note"], w["note"]
    assert pixel_note(_P(30.0), _J(), 1.0, 384, 768)                       # (the map's pixel unknown: by resolution)
    assert pixel_note(_P(0.0), _J(), 2.149, 224, 448) is None              # picks without a resolution
