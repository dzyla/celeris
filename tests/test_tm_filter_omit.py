# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TemplateMatch per-pick statistics and rules (pickthreshold rules on snr / log_p / search_mean / search_sd / the
micrograph's values) and Reconstruct's omit composite (tmomit.py) on synthetic micrographs (CPU)."""
import os

import numpy as np
import pytest
import torch

from celeris import tm2d
from celeris.abinitio import euler_to_matrix
from celeris.engine import Optics

from test_tm2d import simulate as _simulate


def simulate(*a, **k):
    """test_tm2d.simulate with each particle's CTF applied in the map's own box (pad 0), as it was when the bounds of
    these tests were set: they are about the picks' filters and the omit reconstruction, and the second picks beside
    strong particles that their numbers depend on change with the simulated tails (3 such picks on the first
    micrograph with pad 0, 6 with the CTF's spread kept; one more passes "snr >= 20" on an RTX 4500 Ada)."""
    return _simulate(*a, pad=0, **k)

APIX, H, W, B = 1.5, 480, 480, 64
GRID = [(x, y) for y in (90, 240, 390) for x in (90, 240, 390)]


def gauss_map(p, b=B, apix=APIX, sig=1.4):
    c = (torch.arange(b, dtype=torch.float32) - b // 2) * apix
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    for q in p:
        v += torch.exp(-((x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2) / (2 * sig ** 2))
    return v.numpy()


def phantom(seed=0):
    """Gaussian 'atoms' in an ellipsoid plus two protrusions of 14 atoms: R (+x) and Q (-y). Returns (atoms, R, Q)."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(1600, 3)) * np.array([13.0, 10.0, 8.0])
    p = p[np.sum((p / [22.0, 17.0, 14.0]) ** 2, 1) < 1][:400] + np.array([3.0, -2.0, 1.0])

    def blob(c, n=14, r=4.0):
        q = rng.normal(size=(20 * n, 3)) * r
        return q[np.linalg.norm(q, axis=1) < r][:n] + np.asarray(c)
    pr, pq = blob((31.0, -2.0, 1.0)), blob((3.0, -25.0, 1.0))
    p = np.concatenate([p, pr, pq])
    R = np.zeros(len(p), bool)
    R[400:400 + len(pr)] = True
    Q = np.zeros(len(p), bool)
    Q[400 + len(pr):] = True
    return p, R, Q


def build(root, n_real=3, n_noise=0, thr=0.0, min_z=5.0, noise=0.6, seed=0):
    """A project: template = every atom (+ model.pdb in its frame: R = chain A, Q = chain B, the rest C); real
    micrographs of 9 particles without R; noise micrographs at the same level. Returns (project, TemplateMatch job,
    info)."""
    import mrcfile
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.modelval import Model, write_pdb
    from celeris.project import Project
    p, R, Q = phantom(seed)
    rng = np.random.default_rng(seed + 1)
    os.makedirs(root, exist_ok=True)
    mp = os.path.join(root, "template.mrc")
    with mrcfile.new(mp, overwrite=True) as f:
        f.set_data(gauss_map(p).astype(np.float32))
        f.voxel_size = APIX
    data = gauss_map(p[~R])
    order = np.concatenate([np.nonzero(R)[0], np.nonzero(Q)[0], np.nonzero(~R & ~Q)[0]])
    ch = np.array(["A"] * int(R.sum()) + ["B"] * int(Q.sum()) + ["C"] * int((~R & ~Q).sum()))
    n = len(p)
    m = Model(xyz=p[order] + (B // 2) * APIX, element=np.array(["C"] * n), b=np.full(n, 20.0), occ=np.ones(n),
              name=np.array(["CA"] * n), resname=np.array(["ALA"] * n), chain=ch,
              resseq=np.array([str(i + 1) for i in range(n)]), het=np.zeros(n, bool))
    pdb = os.path.join(root, "model.pdb")
    write_pdb(pdb, m)
    prj = Project(os.path.join(root, "prj"))
    raws = []
    for i in range(n_real + n_noise):
        f = os.path.join(root, "raw", f"mov_{i:03d}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "wb") as fh:
            fh.write(rng.bytes(4096) + bytes([i]))
        raws.append(f)
    imp = prj.import_movies(raws)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, kv=300.0, cs_mm=2.7, amp_contrast=0.07,
                                                   figures="none"))
    optics, df = Optics(300.0, 2.7, 0.07), 12000.0
    one = simulate(data, APIX, euler_to_matrix(torch.zeros(1), torch.zeros(1), torch.zeros(1)), [(240, 240)],
                   np.zeros(1), H, W, optics, df, noise=0.0).cpu().numpy()
    level = float(np.std(one[240 - 28:240 + 28, 240 - 28:240 + 28]))
    mids = [int(x) for x in prj.movies()["id"]]
    for k, mid in enumerate(mids):
        if k < n_real:
            A = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, 9)),
                                torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, 9)))),
                                torch.tensor(rng.uniform(-180, 180, 9)))
            img = simulate(data, APIX, A, GRID, np.zeros(9), H, W, optics, df, noise=noise, seed=10 + k).cpu().numpy()
        else:
            img = (noise * level * np.random.default_rng(100 + k).normal(size=(H, W))).astype(np.float32)
        path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
        prj.write_mrc(path, img, APIX, "float32")
        prj.add_micrograph(mc, mid, path, APIX, img.shape, pp.CTFFit(df, df, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    s = tm2d.TemplateMatchSettings(template_file=mp, res_a=5.0, angle_step=8.0, psi_step=8.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, sieve_res_a=6.0, sieve_step=10.0, sieve_z=3.0,
                                   diameter_a=90.0, template_box_a=96.0, min_dist_frac=1.2, site_radius=3,
                                   false_positives=0.01, prescreen_z=0.0, figures="none", threshold=thr, min_z=min_z,
                                   unwrapped_score=False, stage_cuts="fixed")
    # (the scores and stage cuts these tests' bounds were set with. With the unwrapped score the search keeps 4 more
    # weak second picks beside the particles of the real micrograph - z 7.0 - 7.5 at a threshold of 6.99, 32 - 55 A
    # from a particle, several at the ends of the defocus range - and they carry the template into the maps: R in the
    # omit composite rises from -0.1 to 0.20 (CPU) / 0.28 (GPU) of the plain map's. With scaled stage cuts and the
    # threshold of 4 the rules test asks for, the cascade stores 1,753 candidates instead of 71 on its three
    # micrographs, and 2 of the 20 picks with snr >= 20 are second picks within 5 A of a particle already picked.)
    tj = tm2d.templatematch_job(prj, mc, None, s)
    return prj, tj, dict(R=p[R], Q=p[Q], pdb=pdb, mids=mids, n_real=n_real)


def noise_picks(prj, tj, movies, per_side=4, seed=5):
    """Picks the template search makes on noise ("Einstein from noise"): on each noise micrograph a grid of random
    poses refined locally against the full template (tm2d.refine_known), written as the job's picks (z 0.5)."""
    from celeris import gpu
    from celeris.abinitio import matrix_to_euler
    from celeris.jobspec import settings_of
    from celeris.pipeline import _load_mic, optics_of
    s = settings_of(tj, tm2d.TemplateMatchSettings)
    vol, vapix, _ = tm2d.load_template(prj, s)
    mic_job = prj.job(tj.params["micrographs"])
    optics = optics_of(prj, mic_job)
    rng = np.random.default_rng(seed)
    S = None
    for m in movies:
        img, apix, ctf = _load_mic(prj, mic_job, int(m))
        if S is None:
            S = tm2d.Search(vol, vapix, s, tuple(img.shape), apix, optics, s.diameter_a, gpu.default())
        wh = tm2d.whiten(img, apix, S.wa, s.dark)
        tm = tm2d.Templates(S.vol, wh.apix, s.res_a, optics, wh, s.bfactor)
        g = (np.arange(per_side) + 0.5) / per_side
        xy = np.array([(x * W, y * H) for y in g for x in g]) * apix + rng.uniform(-6, 6, size=(per_side ** 2, 2))
        n = len(xy)
        A = euler_to_matrix(torch.tensor(rng.uniform(-180, 180, n)),
                            torch.tensor(np.degrees(np.arccos(rng.uniform(-1, 1, n)))),
                            torch.tensor(rng.uniform(-180, 180, n))).float()
        r = tm2d.refine_known(wh, tm, xy, A, np.zeros(n), S.dz, (ctf.defocus_u, ctf.defocus_v, ctf.angle), 12.0, 12.0)
        rot, tilt, psi = (v.numpy() for v in matrix_to_euler(r["A"]))
        tm2d.write_micrograph(prj, tj, int(m), dict(
            xy_a=r["xy_a"], z=np.full(n, 0.5, np.float32), cc=r["cc"].astype(np.float32), mean=np.zeros(n, np.float32),
            std=np.ones(n, np.float32), local_std=np.ones(n, np.float32), rot=rot, tilt=tilt, psi=psi,
            dz=r["dz"].astype(np.float32), threshold=0.0, ctf=(ctf.defocus_u, ctf.defocus_v, ctf.angle), n_trials=1000))


def region_density(path, pts, r=3.0):
    """A map's mean within r A of points (A from the box centre) less its level beyond 0.42 of the box."""
    import mrcfile
    from scipy.spatial import cKDTree
    with mrcfile.open(path, permissive=True) as f:
        v = np.asarray(f.data, np.float64)
        ap = float(f.voxel_size.x)
    b = v.shape[0]
    c = (np.arange(b) - b // 2) * ap
    Z, Y, X = np.meshgrid(c, c, c, indexing="ij")
    d, _ = cKDTree(pts).query(np.stack([X, Y, Z], -1).reshape(-1, 3), distance_upper_bound=r)
    rr = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
    return float(v[np.isfinite(d).reshape(v.shape)].mean() - v[rr > 0.42 * b * ap].mean())


def omit_reconstruct(prj, tj, info, chains="A,B", min_fit=0.0):
    from celeris import pipeline as pl
    from celeris import reconstruct as rc
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=80))
    pl.run(prj, [ex], log=lambda *a: None)
    s = rc.ReconstructSettings(sym="C1", omit_composite=True, omit_model=info["pdb"], omit_chains=chains,
                               omit_segment=1000, sharpen=False, min_fit=min_fit)
    rj = rc.reconstruct_job(prj, ex, None, None, s)
    summ = rc.run_reconstruct(prj, rj, log=lambda *a: None)
    return prj.job(rj.id), summ


# ---------------------------------------------------------------------------------------------- statistics
def test_log_p_and_match_statistics():
    from scipy.stats import norm
    for t in (3.0, 5.0, 7.0):
        for n in (1.0, 100.0, 1e6):
            exact = -np.log10(1 - (1 - norm.sf(t)) ** n)
            assert abs(float(tm2d.log_p_max(t, n)) - exact) < 1e-3 * max(1.0, exact)
    assert float(tm2d.log_p_max(20.0, 1e6)) > 80                 # deep tail: no underflow to inf / nan
    st = tm2d.match_statistics([28.0, 10.0], [7.0, 0.3], [3.3, 1.5], 1e4)
    assert np.allclose(st["snr"], [28.0, 10.0]) and np.allclose(st["search_sd"], [3.3, 1.5])
    # the combined p is the larger one: the pick with a strong z but weak snr is held back by its snr
    lz = tm2d.log_p_max((np.array([28.0, 10.0]) - [7.0, 0.3]) / [3.3, 1.5], 1e4)
    assert np.allclose(st["log_p"], np.minimum(lz, tm2d.log_p_max([28.0, 10.0], 1e4)), atol=1e-4)
    # older tables: made from cc, local_mean and score
    z = dict(score=np.array([6.36, 6.47]), cc=np.array([28.0, 10.0]), local_mean=np.array([7.0, 0.3]),
             local_std=np.array([1.0, 0.5]), movie=np.array([1, 1]))
    add = tm2d.stat_columns(z, 1e4, {1: dict(ctf_fit_res=4.0, ctf_failed=0.0, ice_ring=1.0, ice_share=0.9, ice_a=80.0)})
    assert np.allclose(add["search_sd"], [3.3, 1.5], atol=0.01) and np.allclose(add["ice_a"], 80.0)


def test_rules_mask():
    from celeris.particlesets import parse_rules
    from celeris.pickthreshold import rules_mask
    z = dict(score=np.array([1.0, 2.0, 3.0, 4.0]), snr=np.array([5.0, np.nan, 25.0, 30.0]))
    assert rules_mask(parse_rules(["snr >= 20"]), z).tolist() == [False, False, True, True]
    assert rules_mask(parse_rules(["snr 0..26", "score >= 2"]), z).tolist() == [False, False, True, False]
    assert rules_mask(parse_rules(["ice_a <= 5"]), z).tolist() == [False] * 4          # a value it lacks: out


# ---------------------------------------------------------------------------------------------- filtering
def test_rules_keep_true_picks_over_noise(tmp_path):
    """Candidates down to z 4: around each particle the search also keeps peaks at z 6.6-7.8 (as high as the true
    picks') whose best correlation (snr) is a third of a particle's and whose mean correlation over the orientations is
    near 0 - the rules on those values keep the particles and drop them, on the same job, with Undo."""
    from celeris import pickthreshold as pt
    from celeris.picking import match
    prj, tj, info = build(str(tmp_path), n_real=2, n_noise=1, thr=4.0, min_z=4.0)
    tm2d.run_templatematch(prj, tj, log=lambda *a: None)
    tj = prj.job(tj.id)
    z = prj.table(tj, "picks").read()
    for c in tm2d.PICK_COLUMNS:
        assert c in z, c
    assert np.allclose(z["ctf_fit_res"], 6.0) and np.all(z["ctf_failed"] == 0)
    real = [m for m in info["mids"][:2]]
    truth = np.array(GRID, float) * APIX
    true = np.zeros(len(z["score"]), bool)
    for m in real:
        s_ = np.nonzero(z["movie"] == m)[0]
        g, _ = match(np.stack([z["x_a"][s_], z["y_a"][s_]], 1), truth, 5.0)
        true[s_[g]] = True

    def kept():
        k = np.asarray(prj.table(tj, "picks").read()["keep"], bool)
        return k
    pt.set_threshold(prj, tj, 6.5)
    k = kept()
    prec_z = true[k].mean()
    assert true.sum() >= 16 and prec_z < 0.7, (true.sum(), prec_z)        # the z threshold alone keeps the ring peaks
    d = pt.preview(prj, tj, rules=["snr >= 20"])
    assert d is not None
    pt.set_threshold(prj, tj, 6.5, rules=["snr >= 20"])
    k = kept()
    assert true[k].all() and k[true & (np.asarray(z["score"]) >= 6.5)].all(), (k.sum(), true.sum())
    assert prj.job(tj.id).params["rules"] == [dict(col="snr", min=20.0, max=None)]
    assert pt.values(prj.job(tj.id))["rules"][0]["col"] == "snr"
    # the Zhang et al. rule (mean correlation over the orientations >= 0) alone does not separate here; with an
    # explicit floor it does
    pt.set_threshold(prj, tj, 6.5, rules=["search_mean >= 3"])
    assert true[kept()].all()
    pt.undo(prj, tj)
    assert prj.job(tj.id).params["rules"][0]["col"] == "snr"
    with pytest.raises(ValueError):
        pt.set_threshold(prj, tj, 6.5, rules=["no_such_value >= 1"])
    # Extract carries the search's statistics into its particles
    from celeris import pipeline as pl
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=80))
    pl.run(prj, [ex], log=lambda *a: None)
    parts = prj.particles(ex)
    assert "snr" in parts and (np.asarray(parts["snr"]) >= 20).all()


# ---------------------------------------------------------------------------------------------- omit composite
def test_omit_composite_removes_template_only_region(tmp_path):
    """R is in the template but not in the particles; most picks are the search's fits to noise. The map at the
    template-match poses shows R (the noise picks reproduce the template); the omit composite does not."""
    prj, tj, info = build(str(tmp_path), n_real=1, n_noise=12)
    tm2d.run_templatematch(prj, tj, log=lambda *a: None, movie_ids=info["mids"][:1])
    noise_picks(prj, prj.job(tj.id), info["mids"][1:])
    rj, summ = omit_reconstruct(prj, tj, info)
    om = summ["omit"]
    assert os.path.exists(rj.find("composite_omit.mrc")) and rj.find("composite_omit_half1.mrc")
    assert om["segments"] == 2 and om["table"][0]["segment"].startswith("A:")
    plain = {k: region_density(rj.find("map_nomask.mrc"), info[k]) for k in ("R", "Q")}
    comp = {k: region_density(rj.find("composite_omit.mrc"), info[k]) for k in ("R", "Q")}
    assert plain["R"] > 0.25 * plain["Q"] > 0, plain                       # template bias: R in the plain map
    assert comp["R"] < 0.25 * plain["R"], (comp, plain)                    # not in the composite
    row = om["table"][0]
    assert row["density_ratio"] < 0.35 and row["omega"] > 0.65, row
    assert row["template_leak"] < 0.1, row                                 # the omit template lacks R
    assert om["resolution"]["control_a"] >= om["resolution"]["composite_a"] - 1e-6


def test_omit_composite_keeps_region_in_the_data(tmp_path):
    """Q is in the particles and in the template: refined against a template without it, the particles bring it
    back (Omega near 0), as the map at the template-match poses has it."""
    prj, tj, info = build(str(tmp_path), n_real=3)
    tm2d.run_templatematch(prj, tj, log=lambda *a: None)
    rj, summ = omit_reconstruct(prj, tj, info, chains="B")
    row = summ["omit"]["table"][0]
    assert row["segment"].startswith("B:")
    assert row["density_ratio"] > 0.8 and row["ratio_tm"] > 0.8, row
    assert row["template_leak"] < 0.15, row
    plain = region_density(rj.find("map_nomask.mrc"), info["Q"])
    comp = region_density(rj.find("composite_omit.mrc"), info["Q"])
    assert comp > 0.8 * plain > 0, (comp, plain)
    import json
    with open(rj.find("omit_composite.json"), encoding="utf-8") as fh:
        js = json.load(fh)
    assert len(js["fsc"]) == len(js["fsc_control"]) == len(js["fsc_mask_corrected"])


# ---------------------------------------------------------------------------------------------- fixes
def test_page_rules_match_the_server():
    """web/pickrules.js (the TM page's Filters) keeps the same picks as pickthreshold.rules_mask on the same rows:
    a rule on the z-score reads the scores, a missing / null / NaN value is out."""
    import json
    import shutil
    import subprocess
    from celeris.pickthreshold import rules_mask
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    rng = np.random.default_rng(4)
    n = 71
    z = dict(score=rng.uniform(4, 12, n), snr=rng.uniform(5, 40, n), ice_a=rng.uniform(0, 900, n))
    z["snr"][::7] = np.nan
    z["ice_a"][::5] = np.nan
    rule_sets = [[dict(col="score", min=6.0, max=None)], [dict(col="score", min=None, max=20.0)],
                 [dict(col="snr", min=20.0, max=None), dict(col="score", min=6.0, max=10.0)],
                 [dict(col="ice_a", min=0.0, max=800.0)], [dict(col="search_mean", min=0.0, max=None)], []]
    vals = {k: [None if not np.isfinite(x) else float(x) for x in v] for k, v in z.items()}
    js = os.path.join(os.path.dirname(tm2d.__file__), "web", "pickrules.js")
    src = ("const R = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(D.rules.map(rl => R.mask(rl, D.values))));")
    r = subprocess.run([node, "-e", src, js], input=json.dumps(dict(values=vals, rules=rule_sets)), capture_output=True,
                       text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    for rl, g in zip(rule_sets, got):
        want = rules_mask(rl, z)
        assert np.array_equal(np.asarray(g, bool), want), rl
    assert sum(got[0]) == int((z["score"] >= 6).sum()) > 0                 # (the page once kept 0 of 71 here)


def test_rethreshold_new_pick_job_carries_rules(tmp_path):
    """choice "new" on a Pick job: the new job's rules and its keep agree, and re-flagging it changes nothing."""
    from celeris import pickthreshold as pt
    from test_pick_threshold import _picked
    prj, mc, ids, (pk,) = _picked(tmp_path)
    z = prj.table(pk, "picks").read(["score", "local_std", "keep"])
    cut = float(np.quantile(np.asarray(z["local_std"])[np.asarray(z["keep"], bool)], 0.5))
    r = pt.set_threshold(prj, pk, None, rules=[f"local_std <= {cut}"], choice="new")
    nj = prj.job(r["job"])
    assert nj.id != pk.id and nj.params["rules"] == [dict(col="local_std", min=None, max=cut)]
    k1 = np.asarray(prj.table(nj, "picks").read(["keep", "local_std"])["keep"], bool)
    ls = np.asarray(prj.table(nj, "picks").read(["local_std"])["local_std"])
    assert k1.any() and (ls[k1] <= cut).all()
    pt.reflag(prj, nj)
    assert np.array_equal(np.asarray(prj.table(nj, "picks").read(["keep"])["keep"], bool), k1)
    assert int(prj.pick_table(nj)["n_kept"].sum()) == int(k1.sum())


def test_rule_on_a_value_no_pick_has_is_refused(tmp_path):
    from celeris import pickthreshold as pt
    from test_pick_threshold import _picked
    prj, mc, ids, (pk,) = _picked(tmp_path, n=1)
    t = prj.table(pk, "picks").read()
    mv = t.pop("movie")
    t["junk"] = np.full(len(t["score"]), np.nan, np.float32)
    prj.table(pk, "picks").write(t, mv)
    with pytest.raises(ValueError, match="no pick has a value"):
        pt.set_threshold(prj, pk, None, rules=["junk >= 1"])


def _shifted_pdb(src, dst, d=(25.0, 0.0, 0.0)):
    from celeris.modelval import read_model, write_pdb
    m = read_model(src)
    m.xyz = m.xyz + np.asarray(d)
    write_pdb(dst, m)
    return dst


def test_omit_checks_before_any_reconstruction(tmp_path, monkeypatch):
    """No model, no residues, a model not in the template, another symmetry: refused when the job is made; an omit
    part that fails at run time leaves the map at the template-match poses written and says so."""
    from celeris import pipeline as pl
    from celeris import reconstruct as rc
    from celeris import tmomit
    prj, tj, info = build(str(tmp_path), n_real=1)
    tm2d.run_templatematch(prj, tj, log=lambda *a: None)
    ex = pl.extract_job(prj, prj.job(tj.id), pl.ExtractSettings(raw_box=80))
    pl.run(prj, [ex], log=lambda *a: None)

    def make(**kw):
        return rc.reconstruct_job(prj, ex, None, None, rc.ReconstructSettings(
            **dict(dict(sym="C1", omit_composite=True, omit_model=info["pdb"], omit_segment=1000, sharpen=False), **kw)))
    with pytest.raises(ValueError, match="FitModel"):
        make(omit_model="")                                           # a template file: no model of its own
    with pytest.raises(ValueError, match="no polymer residues"):
        make(omit_residues="A:9000-9100")
    bad = _shifted_pdb(info["pdb"], str(tmp_path / "off.pdb"))
    with pytest.raises(ValueError, match="does not sit in the template"):
        make(omit_model=bad)
    with pytest.raises(ValueError, match="symmetry"):
        make(sym="C2")
    prep = tmomit.prepare(prj, rc.ReconstructSettings(omit_composite=True, omit_model=info["pdb"], omit_segment=1000),
                          prj.job(tj.id), "C1")
    assert prep["fit_cc"] >= tmomit.FIT_MIN_CC and len(prep["segs"]) == 3
    with pytest.raises(ValueError, match="pick refinements"):
        tmomit.prepare(prj, rc.ReconstructSettings(omit_composite=True, omit_model=info["pdb"], omit_segment=1000),
                       prj.job(tj.id), "C1", n_picks=tmomit.MAX_PICK_ARMS)
    rj = make(omit_chains="A")

    def boom(*a, **k):
        raise RuntimeError("out of GPU memory (simulated)")
    monkeypatch.setattr(tmomit, "run_omit", boom)
    summ = rc.run_reconstruct(prj, rj, log=lambda *a: None)
    rj = prj.job(rj.id)
    assert rj.status == "finished" and os.path.exists(rj.find("map.mrc"))
    assert summ["omit"]["failed"].startswith("out of GPU memory")
    assert any("omit composite failed" in w for w in summ["warnings"])
