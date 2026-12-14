# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The mask-edge check (fscset.mask_edge_check): the corrected FSC in the core of the tight mask and in its edge shell.
Synthetic half maps (CPU, seconds): a particle with signal at every resolution inside a soft spherical mask reads the
core as fine as the edge shell and does not warn; half maps that share a high-resolution imprint only in a band around
the mask's half-height surface (as both half sets' noise aligned to the edge of one masked reference), and only
low-resolution signal in the core, read a fine whole-mask FSC that the core does not reach, and warn; a mask too thin
for a core says "not measured" with its reason. abinitio.corrected_masked_fscs equals corrected_masked_fsc per mask.
The page's row (web/fscage.js maskEdge, run with node) reads summaries with and without the check."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

from celeris import fscset, gallery
from celeris.abinitio import corrected_masked_fsc, corrected_masked_fscs

N, APIX = 64, 2.0                       # box 128 A
R_MASK = 40.0                           # the mask's half-height radius (A)


def _radius(n=N, apix=APIX):
    g = (torch.arange(n, dtype=torch.float32) - n // 2) * apix
    return torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)


def _soft_sphere(r_half=R_MASK, edge=6.0):
    """1 to r_half - edge / 2, a cosine edge to 0 at r_half + edge / 2 (0.5 at r_half)."""
    x = ((_radius() - (r_half - edge / 2)) / edge).clamp(0, 1)
    return 0.5 * (1 + torch.cos(np.pi * x))


def _lowpass(v, res_a):
    f = torch.fft.rfftn(v)
    n = v.shape[0]
    k = torch.fft.fftfreq(n)
    kz = torch.fft.rfftfreq(n)
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2) / APIX
    return torch.fft.irfftn(f * (kk <= 1.0 / res_a), s=v.shape)


def _particle(seed=0, rmax=34.0, blobs=400, sigma_px=0.9):
    """A lumpy particle of small Gaussian blobs (detail to ~4 A) filling a sphere of radius rmax (A)."""
    rng = np.random.default_rng(seed)
    g = np.arange(N) - N // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((N, N, N))
    for _ in range(blobs):
        while True:
            c = rng.uniform(-rmax, rmax, 3) / APIX
            if np.linalg.norm(c) * APIX <= rmax:
                break
        vol += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * sigma_px ** 2))
    return torch.as_tensor(vol / vol.std(), dtype=torch.float32)


def _noise(seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(N, N, N, generator=g)


def honest_halves(sig=1.0):
    s = _particle()
    return s + _noise(11, sig), s + _noise(12, sig)


def imprint_halves(sig=1.0):
    """Common to both halves: the particle low-passed to 20 A everywhere, and a high-resolution field (to 4 A) only in
    a 6 A band about the mask's half-height surface; each half its own noise."""
    s = _lowpass(_particle(), 20.0)
    band = (1 - ((_radius() - R_MASK).abs() / 3.0).clamp(0, 1))           # 1 at the surface, 0 from 3 A away
    imprint = _lowpass(_noise(7), 4.0)
    imprint = 2.5 * imprint / imprint.std() * band
    return s + imprint + _noise(21, sig), s + imprint + _noise(22, sig)


def test_corrected_masked_fscs_equals_corrected_masked_fsc(monkeypatch):
    h1, h2 = honest_halves()
    m = _soft_sphere()
    core, shell, _ = fscset.core_shell_masks(m, APIX, 10.0)
    for leak in ("0", "1", "2"):
        monkeypatch.setenv("CELERIS_FSC_LEAKAGE", leak)
        for bridge in (1, False):
            got = corrected_masked_fscs(h1, h2, [m, core, shell], bridge=bridge)
            for mk, g in zip((m, core, shell), got):
                want = corrected_masked_fsc(h1, h2, mk, bridge=bridge)
                assert torch.allclose(g, want, atol=1e-5), (leak, bridge, float((g - want).abs().max()))
        # leakage given explicitly overrides the setting
        off = corrected_masked_fscs(h1, h2, [core], leakage=False)[0]
        monkeypatch.setenv("CELERIS_FSC_LEAKAGE", "0")
        assert torch.allclose(off, corrected_masked_fsc(h1, h2, core, bridge=1), atol=1e-5)
    with pytest.raises(ValueError):
        corrected_masked_fscs(h1, h2, [m], bridge=2)


def test_core_and_shell_masks_add_up():
    m = _soft_sphere()
    core, shell, info = fscset.core_shell_masks(m, APIX, 10.0)
    assert torch.allclose(core + shell, m, atol=1e-6)
    assert bool((core <= m + 1e-6).all()) and bool((shell >= 0).all())
    # the 6 A cosine edge's inner half: 3 A; the core's half-height at 3 + 10 A inside the mask's half-height radius
    assert abs(info["edge_in_a"] - 3.0) < 1.2, info
    prof = core[N // 2, N // 2, N // 2:].numpy()
    r = np.arange(len(prof)) * APIX
    r_half = float(np.interp(0.5, prof[::-1], r[::-1]))
    assert abs(r_half - (R_MASK - info["depth_a"])) < 1.5, (r_half, info)
    assert 0.2 < info["core_share"] < 0.6, info


def test_honest_phantom_does_not_warn():
    h1, h2 = honest_halves()
    m = _soft_sphere()
    out = fscset.mask_edge_check(h1, h2, m, APIX, res_a=5.0)
    rec = out["record"]
    assert rec["measured"] and not rec["warn"], rec
    # the core holds the particle's detail: it reads about as fine as the edge shell (or finer)
    assert rec["resolution_core_a"] <= 1.15 * rec["resolution_edge_a"], rec
    assert fscset.mask_edge_warning(rec) is None


def test_shared_edge_imprint_warns(tmp_path, monkeypatch):
    h1, h2 = imprint_halves()
    m = _soft_sphere()
    whole = fscset.fsc_set(h1, h2, m, APIX, diameter_a=80.0)
    box_a = N * APIX
    res = fscset.resolutions(whole, box_a)["resolution_corrected_a"]
    assert res < 8.0, res                    # the imprint carries the whole mask's corrected FSC far past 20 A
    rec = fscset.mask_edge_check(h1, h2, m, APIX, res_a=res)["record"]
    assert rec["measured"] and rec["warn"], rec
    assert rec["resolution_core_a"] > 14.0 and rec["resolution_edge_a"] < 8.0, rec
    w = fscset.mask_edge_warning(rec)
    assert w and w.startswith("mask-edge check") and "imprint" in w
    # through report_halves: curves in fsc.json, summary keys, the warning, the class-table digest
    rep = fscset.report_halves(str(tmp_path), "", h1, h2, m, APIX, title="imprint", directional=False,
                               regularised=False, band_edge=False, log=lambda *a: None)
    assert rep["mask_edge"]["warn"] and any(x.startswith("mask-edge check") for x in rep["warnings"])
    assert rep["resolution_mask_core_a"] == rep["mask_edge"]["resolution_core_a"]
    assert rep["resolution_mask_edge_a"] == rep["mask_edge"]["resolution_edge_a"]
    assert "resolution_mask_core_interp_a" in rep and rep["fsc_set"]["mask_edge"]["warn"]
    with open(tmp_path / "fsc.json", encoding="utf-8") as f:
        d = json.load(f)
    assert {"core", "edge_shell"} <= set(d["curves"]) and {"core", "edge_shell"} <= set(d["masks"])
    cn = fscset.class_numbers(rep)
    assert cn["resolution_mask_core_a"] == rep["resolution_mask_core_a"] and cn["mask_edge"]["warn"]
    assert cn["mask_edge"]["band_z"] == rep["mask_edge"]["band_z"]           # (class / body rows' tooltip)
    # off by the environment: no curves, no keys
    monkeypatch.setenv(fscset.MASK_EDGE_ENV, "0")
    os.makedirs(tmp_path / "off")
    rep0 = fscset.report_halves(str(tmp_path / "off"), "", h1, h2, m, APIX, directional=False, regularised=False,
                                band_edge=False, log=lambda *a: None)
    assert "mask_edge" not in rep0 and "resolution_mask_core_a" not in rep0
    with open(tmp_path / "off" / "fsc.json", encoding="utf-8") as f:
        assert "core" not in json.load(f)["curves"]


def _flip(x, d):
    """i -> n - i on axis d: a 180 deg turn's part about the box centre n // 2 (exact on the grid)."""
    return torch.roll(torch.flip(x, (d,)), 1, d)


def symmetrise(x, group):
    """The average over C4 about z or D2 (z, y, x 2-folds), each operator exact on the grid about voxel n // 2."""
    if group == "C4":
        r = [x]
        for _ in range(3):
            r.append(_flip(r[-1].transpose(1, 2), 1))
        return sum(r) / 4
    return (x + _flip(_flip(x, 1), 2) + _flip(_flip(x, 0), 2) + _flip(_flip(x, 0), 1)) / 4


@pytest.mark.parametrize("group", ["C4", "D2"])
def test_symmetric_maps_have_their_own_null(group, monkeypatch):
    """Symmetrised half maps hold each Fourier coefficient |G| times, so the FSC of pure noise in a mask spreads
    ~sqrt(|G|) wider than white noise's. The null comes from the data (the halves' difference against their sum): about
    2 x the white one for C4 / D2. Honest symmetric particles with a small core do not warn - one of them (D2, seed 3)
    warned with the white-noise null; a shared edge imprint still warns."""
    from celeris.maputil import resolution_from_fsc
    m = _soft_sphere()
    core, shell, _ = fscset.core_shell_masks(m, APIX, 10.0)
    h1, h2 = (symmetrise(_noise(s_), group) for s_ in (31, 32))
    nulls = []
    corrected_masked_fscs(h1, h2, [core], nulls=nulls, leakage=False)
    white = fscset.masked_noise_rms([core], N, torch.device("cpu"))[0]
    data = np.sqrt(np.convolve(nulls[0]["fsc"].numpy() ** 2, np.ones(7) / 7, "same"))
    assert np.median((data / white)[8:28]) > 1.5, group
    seeds = [(22.0, 28.0, 2.0, 0), (22.0, 28.0, 2.0, 1), (16.0, 22.0, 1.5, 3)]
    for rp, rm, sig, seed in seeds:
        s_ = _particle(seed=seed, rmax=rp)
        a, b = symmetrise(s_ + _noise(100 + seed, sig), group), symmetrise(s_ + _noise(200 + seed, sig), group)
        mk = _soft_sphere(rm)
        res = resolution_from_fsc(corrected_masked_fsc(a, b, mk), N * APIX)
        rec = fscset.mask_edge_check(a, b, mk, APIX, res_a=res)["record"]
        assert not rec["warn"], (group, rp, rm, seed, rec)
    if group == "D2":                       # the case the white-noise null (no gain) flagged
        monkeypatch.setattr(fscset, "null_rms", lambda null, white=None, halfwidth=3, gain=True, coupling=None:
                            np.zeros(len(null["fsc"])) if white is None else np.asarray(white, np.float64))
        assert fscset.mask_edge_check(a, b, mk, APIX, res_a=res)["record"]["warn"]
        monkeypatch.undo()
    i1, i2 = (symmetrise(x, group) for x in imprint_halves())
    rec = fscset.mask_edge_check(i1, i2, m, APIX, res_a=4.5)["record"]
    assert rec["measured"] and rec["warn"], (group, rec)


@pytest.mark.parametrize("group", ["C1", "C4"])
def test_null_with_unequal_half_noise(group):
    """With unequal noise power in the halves (sd 1.0 / 1.5) the difference and the sum correlate: the null's
    FSC has a mean of about (P1 - P2) / (P1 + P2) = -0.38 with no signal. Its rms about 0 read several times the spread
    the FSC of two such halves really has; null_rms (the spread about its own smoothed mean, / (1 - mean^2)) reads
    0.84 - 1.11 of it."""
    m = _soft_sphere()
    core, _, _ = fscset.core_shell_masks(m, APIX, 10.0)
    band = slice(8, 28)
    obs, est, about0 = [], [], []
    for seed in range(4):
        sy = (lambda x: x) if group == "C1" else (lambda x: symmetrise(x, "C4"))
        h1, h2 = sy(_noise(300 + seed, 1.0)), sy(_noise(400 + seed, 1.5))       # no common signal
        nulls = []
        corrected_masked_fscs(h1, h2, [core], nulls=nulls, leakage=False)
        g = nulls[0]["fsc"].numpy()
        assert np.mean(g[band]) < -0.25, group                                # the bias this test guards against
        obs.append(_masked_fsc(h1, h2, core)[band])
        est.append(fscset.null_rms(nulls[0], gain=False)[band])
        about0.append(np.sqrt(np.convolve(g ** 2, np.ones(7) / 7, "same"))[band])
    o = np.sqrt(np.mean(np.square(obs), 0))                                   # the observed spread per shell
    r = np.median(np.mean(est, 0) / o)
    assert 0.75 < r < 1.3, (group, r)
    assert np.median(np.mean(about0, 0) / o) > 2.5, group                    # the rms about 0 did not


def test_null_keeps_the_noise_the_mask_couples_across_shells():
    """A small core (26 A mask, core 17 % of its weight) in a C4 map with signal. The FSC's spread over 20
    draws per shell near the core's crossing (divided by 1 - mean^2), against the null estimated from each draw. The
    spread about a +-3-shell local mean alone dropped the noise that the mask correlates across neighbouring shells
    (0.49 x at shell 24 before; white noise in this mask reads 0.4 - 0.7 x, so its floor did not cover it); with the
    mask's coupling measured on white noise (white_null) it reads 0.7 - 2 x at each shell."""
    from celeris.abinitio import _fsc_shells, _fsc_spectra
    sh, mm, _ = _fsc_shells(N, "cpu")
    core, _, info = fscset.core_shell_masks(_soft_sphere(r_half=26.0), APIX, 8.0)
    assert 0.1 < info["core_share"] < 0.25, info
    w = fscset.white_null([core], N, "cpu")[0]
    s0 = _particle()
    curves, est, plain = [], [], []
    for r in range(20):
        a, b = (symmetrise(s0 + _noise(3000 + 2 * r + j, 2.0), "C4") for j in (0, 1))
        curves.append(_fsc_spectra(torch.fft.rfftn(a * core), torch.fft.rfftn(b * core), sh, mm).numpy())
        nl = []
        corrected_masked_fscs(a, b, [core], nulls=nl, n_rand=1)
        est.append(fscset.null_rms(nl[0], None, gain=False, coupling=w["coupling"]))
        plain.append(fscset.null_rms(nl[0], None, gain=False))
    curves = np.array(curves)
    fm = curves.mean(0)
    obs = curves.std(0, ddof=1) / (1 - fm ** 2)
    near = [k for k in range(10, 30) if 0.1 <= fm[k] <= 0.6]               # about the crossing
    assert len(near) >= 3, fm[10:30]
    r_new = np.median(np.array(est), 0)[near] / obs[near]
    r_old = np.median(np.array(plain), 0)[near] / obs[near]
    assert np.all((r_new > 0.7) & (r_new < 2.0)), (near, r_new)
    assert r_old.min() < 0.7, (near, r_old)                                   # what the earlier null read
    # single draws, with the white floor as the check uses it: the 10th percentile per shell (the earlier 30
    # draws: 0.53 - 0.72) and of the band's inverse-variance mean (0.67)
    one = np.maximum(np.array(est), w["rms"][None, :np.array(est).shape[1]])[:, near] / obs[near]
    assert np.all(np.percentile(one, 10, 0) > 0.4), np.percentile(one, 10, 0)
    assert np.percentile(np.sqrt(1 / np.mean(1 / one ** 2, 1)), 10) > 0.55
    assert np.all(w["rms"][near] < 0.8 * obs[near]), (w["rms"][near], obs[near])   # the white floor alone: below


def test_honest_symmetric_small_core_rarely_reaches_z3():
    """The false-positive rate on an honest C4 particle in a small core (26 A mask, core 17 % of its weight,
    signal throughout, no imprint): over 30 single draws the band z stays below 3 in at least 95 % of them, and none
    warns."""
    m = _soft_sphere(r_half=26.0)
    s0 = _particle()
    zs, warned = [], 0
    for r in range(30):
        a, b = (symmetrise(s0 + _noise(7000 + 2 * r + j, 2.0), "C4") for j in (0, 1))
        rec = fscset.mask_edge_check(a, b, m, APIX)["record"]
        assert 0.1 < rec["core_share"] < 0.25, rec
        zs.append(rec.get("band_z") or 0.0)                 # (no band: the edge shell not the finer one)
        warned += bool(rec["warn"])
    assert np.mean(np.array(zs) < fscset.MASK_EDGE_Z) >= 0.95, sorted(zs)
    assert warned == 0, sorted(zs)


def _masked_fsc(a, b, mk):
    from celeris.abinitio import fsc_maps
    return fsc_maps(a * mk, b * mk).numpy()


def test_too_thin_mask_is_not_measured():
    h1, h2 = honest_halves()
    # a hollow shell 8 A thick (half-height radii 30 and 38 A): its deepest point is 4 A inside
    thin = (_soft_sphere(38.0, 4.0) - _soft_sphere(30.0, 4.0)).clamp(0, 1)
    rec = fscset.mask_edge_check(h1, h2, thin, APIX, res_a=5.0)["record"]
    assert not rec["measured"] and not rec["warn"]
    assert "too thin" in rec["reason"] and "resolution_core_a" not in rec
    assert fscset.mask_edge_warning(rec) is None


NODE = shutil.which("node")
JS = os.path.join(os.path.dirname(gallery.__file__), "web", "fscage.js")


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_page_row_reads_old_and_new_summaries():
    cases = [{}, {"resolution_a": 3.1},
             {"mask_edge": {"measured": False, "warn": False, "reason": "the mask is too thin for a core"}},
             {"mask_edge": {"measured": True, "warn": True, "resolution_core_a": 13.2, "resolution_edge_a": 6.88,
                            "depth_a": 14.1, "band_z": 3.41, "band_floor": 0.8}},
             {"mask_edge": {"measured": True, "warn": False, "depth_a": 13.6}, "resolution_mask_core_a": 2.8,
              "resolution_mask_edge_a": 3.75}]
    src = ("const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(D.map(s => G.maskEdge(s))));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got[0] is None and got[1] is None                       # jobs from before the check: no row
    assert got[2]["value"] == "not measured" and "too thin" in got[2]["title"] and not got[2]["warn"]
    assert got[3]["value"] == "core 13.20 Å · edge 6.88 Å" and got[3]["warn"]
    assert "Band z 3.4:" in got[3]["title"] and got[3]["z"] == 3.41 and "Band z" not in got[4]["title"]
    assert "(floor: white-noise null)" in got[3]["title"]
    assert got[4]["value"] == "core 2.80 Å · edge 3.75 Å" and not got[4]["warn"]


def test_validation_note():
    from celeris.validation import mask_edge_notes
    assert mask_edge_notes({}) == [] and mask_edge_notes({"mask_edge": {"measured": True, "warn": False}}) == []
    n = mask_edge_notes({"mask_edge": {"measured": True, "warn": True, "resolution_core_a": 13.2,
                                       "resolution_edge_a": 6.88}})
    assert len(n) == 1 and n[0]["status"] == "note" and n[0]["code"] == "mask_edge_imprint"
    assert "6.88 Å in the edge shell, 13.20 Å in the core" in n[0]["text"]
    rows = {"class_fsc": [{"cls": 1, "mask_edge": {"warn": False}},
                          {"cls": 2, "resolution_mask_core_a": 9.0, "resolution_mask_edge_a": 4.0,
                           "mask_edge": {"measured": True, "warn": True}}]}
    n = mask_edge_notes(rows)
    assert len(n) == 1 and n[0]["text"].startswith("Class 2: ") and "4.00 Å in the edge shell" in n[0]["text"]


def _class_rows(tmp_path):
    """class_numbers rows from real report_halves runs: class 1 the shared edge imprint (warns), class 2 honest."""
    rows = []
    for k, (a, b) in enumerate((imprint_halves(), honest_halves())):
        d = tmp_path / f"c{k}"
        os.makedirs(d)
        rep = fscset.report_halves(str(d), f"class{k + 1:02d}_", a, b, _soft_sphere(), APIX, directional=False,
                                   regularised=False, band_edge=False, log=lambda *x: None)
        rows.append(dict(cls=k + 1, **fscset.class_numbers(rep)))
    assert rows[0]["mask_edge"]["warn"] and not rows[1]["mask_edge"]["warn"]
    return rows


def test_per_class_validation_note(tmp_path):
    """Each multi-class job keeps its classes' FSC set in its own place - Class3D / ModeMaps / InitialModel in
    class_table rows, MultiBody in body_fsc, refinement_report in class_fsc, HeteroRefine in its table after popping
    class_fsc - and the note names the class (or body) whose own check warned; in HeteroRefine's per-class records
    only that class carries it."""
    from celeris import validation as vl
    from celeris.project import Project
    rows = _class_rows(tmp_path)
    for key in ("class_table", "class_fsc"):
        n = vl.mask_edge_notes({key: [dict(r, particles=100) for r in rows]})
        assert len(n) == 1 and n[0]["text"].startswith("Class 1: ") and n[0]["code"] == "mask_edge_imprint"
    bodies = [dict(body=r["cls"], **{k: v for k, v in r.items() if k != "cls"}) for r in rows]
    n = vl.mask_edge_notes({"body_fsc": bodies})
    assert len(n) == 1 and n[0]["text"].startswith("Body 1: ")
    two = [dict(r, mask_edge=dict(r["mask_edge"], warn=True)) for r in rows]
    n = vl.mask_edge_notes({"class_table": two, "class_fsc": two})          # the same rows twice: one note
    assert len(n) == 1 and n[0]["text"].startswith("Class 1, Class 2: ")
    # HeteroRefine (jobs.py): class_fsc popped into the table rows, attach_classes per class
    p = Project(str(tmp_path / "prj"))
    j = p.new_job("HeteroRefine", dict(sym="C1"), [], "x")
    table = [dict(cls=1, particles=500, resolution_solvent_mask_a=4.0), dict(cls=2, particles=400,
                                                                             resolution_solvent_mask_a=4.4)]
    cf = {r["cls"]: r for r in rows}
    for row in table:
        row.update({k: v for k, v in cf[row["cls"]].items() if k != "cls"})
    summ = dict(class_table=table)
    vl.attach_classes(p, j, summ, table, box_a=N * APIX, fresh=True, shared=[(20.0, "one map")],
                      log=lambda *a, **k: None)
    codes = [{r["code"] for r in row["validation"]["reasons"]} for row in table]
    assert "mask_edge_imprint" in codes[0] and "mask_edge_imprint" not in codes[1], codes
    # the class's entry in a per-class list counts (refinement_report keeps class_fsc), a sibling's does not
    table = [dict(cls=1, particles=500, resolution_solvent_mask_a=4.0), dict(cls=2, particles=400,
                                                                             resolution_solvent_mask_a=4.4)]
    summ = dict(class_table=table, class_fsc=rows)
    vl.attach_classes(p, j, summ, table, box_a=N * APIX, fresh=True, shared=[(20.0, "one map")],
                      log=lambda *a, **k: None)
    codes = [{r["code"] for r in row["validation"]["reasons"]} for row in table]
    assert "mask_edge_imprint" in codes[0] and "mask_edge_imprint" not in codes[1], codes


def test_tomography_classes_carry_the_check(tmp_path):
    """TomoClass3D / TomoModes write their classes through jobs.write_class_fsc (no report_halves): with
    mask_edge it adds the curves to classNN_fsc.json and gives the class row's entries and the warning."""
    from types import SimpleNamespace
    from celeris.jobs import write_class_fsc
    job = SimpleNamespace(out=lambda nm: str(tmp_path / nm))
    h1, h2 = imprint_halves()
    me = {}
    f_c, r_c = write_class_fsc(job, 2, h1, h2, _soft_sphere(), N * APIX, "t", mask_edge=me, log=lambda *a: None)
    assert me["numbers"]["mask_edge"]["warn"] and me["numbers"]["resolution_mask_core_a"] > 14.0
    assert me["warning"].startswith("mask-edge check")
    with open(tmp_path / "class02_fsc.json", encoding="utf-8") as f:
        assert {"core", "edge_shell", "corrected"} <= set(json.load(f)["curves"])
    write_class_fsc(job, 3, h1, h2, _soft_sphere(), N * APIX, "t")        # without: as before
    with open(tmp_path / "class03_fsc.json", encoding="utf-8") as f:
        assert "core" not in json.load(f)["curves"]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_page_shows_a_class_curves_when_that_class_warns():
    """The FSC card shows the core / edge curves of a classNN_ / bodyNN_ file when that class / body warned."""
    rows = [{"cls": 1, "mask_edge": {"warn": False}}, {"cls": 2, "mask_edge": {"warn": True}}]
    s = {"class_table": rows, "body_fsc": [{"body": 1, "mask_edge": {"warn": True}}]}
    cases = [[s, "jobs/012_x/data/j012_class01_fsc.json"], [s, "jobs/012_x/data/j012_class02_fsc.json"],
             [s, "jobs/012_x/data/j012_body01_fsc.json"], [s, "jobs/012_x/data/j012_fsc.json"],
             [{"mask_edge": {"warn": True}}, "j1_fsc.json"], [{}, "j1_class02_fsc.json"], [None, "x"]]
    src = ("const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(D.map(([s, n]) => G.maskEdgeWarns(s, n))));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [False, True, True, False, True, False, False]


def test_refinement_report_carries_the_check(tmp_path):
    """jobs.refinement_report (Refine3D, LocalRefine, Reconstruct and the tomography refinements - TomoRefine3D /
    TomoReconstructParticle pass their own corrected curve and resolution): the check's keys and warning reach the
    summary, per class too."""
    from celeris.abinitio import euler_to_matrix
    from celeris.jobs import refinement_report
    h1, h2 = imprint_halves()
    m = _soft_sphere()
    box_a = N * APIX
    fc = corrected_masked_fsc(h1, h2, m)
    res = fscset._res(fc.numpy(), box_a)
    n_p = 200
    g = torch.Generator().manual_seed(0)
    A = euler_to_matrix(torch.rand(n_p, generator=g) * 360, torch.rand(n_p, generator=g) * 180,
                        torch.rand(n_p, generator=g) * 360)
    common = dict(fit=np.random.rand(n_p), used=np.ones(n_p, bool), history=[], directional=False,
                  log=lambda *a: None)
    out = refinement_report(str(tmp_path), "t", "C1", box_a, APIX, A, A, torch.zeros(n_p, 2),
                            fsc=dict(corrected=fc, unmasked=fc), resolution_a=res, maps=[(0.5 * (h1 + h2)).numpy()],
                            masks=[m.numpy()], halves=[(h1, h2)], corrected=fc, diameter_a=80.0, **common)
    assert out["mask_edge"]["warn"] and out["resolution_mask_core_a"] > 14.0
    assert any(w.startswith("mask-edge check") for w in out["warnings"])
    os.makedirs(tmp_path / "k")
    cls = np.zeros(n_p, int)
    out = refinement_report(str(tmp_path / "k"), "t", "C1", box_a, APIX, A, A, torch.zeros(n_p, 2),
                            fsc={"class1": fc}, resolution_a=res, maps=[(0.5 * (h1 + h2)).numpy()], masks=[m.numpy()],
                            cls=cls, class_labels=["class 1"], class_res=[res], halves=[(h1, h2)], **common)
    row = out["class_fsc"][0]
    assert row["mask_edge"]["warn"] and row["resolution_mask_core_a"] > 14.0
    assert any(w.startswith("class 1: mask-edge check") for w in out["warnings"])
