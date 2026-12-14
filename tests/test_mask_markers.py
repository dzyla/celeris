# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Markers and brush strokes of a Create mask job (masking.apply_edits; maskedit.py) on a two-domain phantom joined by a
neck, Fab-like: a remove mark takes out its domain, keep marks leave only theirs, marks on either side divide at the
neck, spheres and strokes act where they are, the preview at full size is the saved job's mask.mrc, and a job without
these settings makes the mask it always made. CPU, seconds.

    pytest -q tests/test_mask_markers.py -s      # prints the IoUs
"""
import numpy as np
import pytest
import torch

from celeris import jobs, jobspec, maskedit, masking as mk
from celeris.maputil import read_mrc
from celeris.project import Project

N, APIX = 96, 2.0
BODY = (70.0, 96.0, 96.0)      # A from the corner (x, y, z): a large body (radius 34) ...
FAB = (138.0, 96.0, 96.0)       # ... and a smaller domain (radius 20) ...
NECK_X = (104.0, 118.0)         # ... on a narrow neck between them


def _vol(body=1.0, fab=1.0, gap=False):
    c = np.arange(N) * APIX
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    ball = lambda p, r: np.clip((r - np.sqrt((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2)) / 4 + 0.5, 0, 1)
    v = body * ball(BODY, 34) + fab * ball(FAB, 20)
    if not gap:
        r = np.sqrt((y - 96) ** 2 + (z - 96) ** 2)
        v = np.maximum(v, 0.8 * min(body, fab) * np.clip((6 - r) / 3 + 0.5, 0, 1) * ((x > 90) & (x < 126)))
    return v.astype(np.float32)


@pytest.fixture(scope="module")
def phantom():
    lp_a = 8.0
    v = torch.as_tensor(_vol())
    nb, vox = mk._grid(N, APIX, lp_a)
    lp = mk._lowpass(mk._resize(v, nb), vox, lp_a)
    thr = 0.3
    core, _ = mk.mask_core(lp, vox, thr)
    c = np.arange(nb) * vox
    x = c[None, None, :]
    truth_fab = core & (x > 0.5 * (NECK_X[0] + NECK_X[1]))
    return dict(lp=lp, vox=vox, thr=thr, core=core, fab=truth_fab, body=core & ~truth_fab)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def mark(action, xyz, r=5.0, mode="domain"):
    return f"{action} {mode} {xyz[0]} {xyz[1]} {xyz[2]} {r}"


FAB_TIP = (158.0, 96.0, 96.0)       # the surface of the small domain, far from the neck
BODY_TOP = (70.0, 130.0, 96.0)      # a surface point of the body


def test_one_remove_mark_takes_the_domain(phantom):
    P = phantom
    info = {}
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("remove", FAB_TIP)], (), info)
    i = iou(P["core"] & ~got, P["fab"])
    print(f"\nremove-only: IoU {i:.3f} with the domain, {info['auto_seeds']}")
    assert i > 0.9 and iou(got, P["body"]) > 0.9 and info["auto_seeds"][0]["action"] == "keep"


def test_keep_marks_alone_leave_only_theirs(phantom):
    P = phantom
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("keep", FAB_TIP)], ())
    i = iou(got, P["fab"])
    print(f"\nkeep-only on the small domain: IoU {i:.3f}")
    assert i > 0.9
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("keep", BODY_TOP)], ())
    i = iou(got, P["body"])
    print(f"keep-only on the body: IoU {i:.3f}")
    assert i > 0.9


def test_marks_on_either_side_divide_at_the_neck(phantom):
    P = phantom
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("remove", FAB_TIP), mark("keep", BODY_TOP)], ())
    gone = P["core"] & ~got
    i = iou(gone, P["fab"])
    x = np.argwhere(gone)[:, 2] * P["vox"]
    print(f"\nkeep + remove: IoU {i:.3f}, the cut at x = {x.min():.0f} A (neck {NECK_X})")
    assert i > 0.9 and NECK_X[0] - 8 <= x.min() <= NECK_X[1] + 8


def test_a_remove_mark_on_the_body_does_not_take_the_map(phantom):
    """A lone click on the main body is ignored and says so; with a keep mark on the small domain the body may go."""
    P = phantom
    info = {}
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("remove", BODY_TOP)], (), info)
    assert (got == P["core"]).all() and "ignored" in info["edit_notes"][0]
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("remove", BODY_TOP), mark("keep", FAB_TIP)], ())
    assert iou(got, P["fab"]) > 0.9


def test_no_neck_is_one_domain_and_says_so():
    c = np.arange(64) * 3.0
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    lp = torch.as_tensor(np.exp(-((x - 96) ** 2 + (y - 96) ** 2 + (z - 96) ** 2) / (2 * 22 ** 2)).astype(np.float32))
    core = (lp > 0.2).numpy()
    info = {}
    got = mk.apply_edits(core, lp, 3.0, 0.2, ["remove domain 96 96 130 5"], (), info)     # never the whole map
    assert (got == core).all() and "no neck" in info["edit_notes"][0]


def test_a_mark_off_the_density_and_a_detached_piece():
    v = torch.as_tensor(_vol(gap=True))
    lp = v
    core = (lp > 0.3).numpy()
    info = {}
    far_off = mk.apply_edits(core, lp, APIX, 0.3, ["remove domain 5 5 5 2"], (), info)
    assert (far_off == core).all() and "ignored" in info["edit_notes"][0]
    got = mk.apply_edits(core, lp, APIX, 0.3, [mark("remove", FAB)], ())    # a domain on its own goes whole
    c = np.arange(N) * APIX
    assert not got[:, :, c > 112].any() and got[:, :, c < 104].sum() == core[:, :, c < 104].sum()


def test_sphere_and_strokes_are_balls_in_order(phantom):
    P = phantom
    a = P["lp"].numpy()
    x = (np.arange(a.shape[0]) * P["vox"])
    near = lambda p, r: ((x[:, None, None] - p[2]) ** 2 + (x[None, :, None] - p[1]) ** 2 +
                         (x[None, None, :] - p[0]) ** 2) <= r * r
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("remove", BODY, 12, "sphere")], ())
    assert (got == (P["core"] & ~near(BODY, 12))).all()
    # a stroke clears its balls; a later keep stroke brings back density only (not the solvent around it)
    st = [f"remove {BODY[0]} {BODY[1]} {BODY[2]} 12 {BODY[0] + 8} {BODY[1]} {BODY[2]} 12",
          f"keep {BODY[0]} {BODY[1]} {BODY[2]} 60"]
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], (), st[:1])
    assert (got == (P["core"] & ~near(BODY, 12) & ~near((BODY[0] + 8, BODY[1], BODY[2]), 12))).all()
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], (), st)
    assert (got == (P["core"] | ((a > P["thr"]) & near(BODY, 60)))).all()
    # what was painted last wins over a domain: the Fab removed, a ball of it brought back
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("remove", FAB_TIP)], (f"keep {FAB[0]} {FAB[1]} {FAB[2]} 10",))
    assert got[near(FAB, 10) & P["core"]].all() and not got[P["fab"] & ~near(FAB, 12)].any()
    # a painted cut across the neck and one click: the domain ends at the cut
    cut = f"remove {0.5 * sum(NECK_X)} 96 96 12"
    got = mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], [mark("remove", FAB_TIP)], (cut,))
    assert iou(P["core"] & ~got, P["fab"]) > 0.85


def test_parsers_refuse_nonsense():
    for bad in ("remove domain 1 2 3", "drop domain 1 2 3 4", "remove blob 1 2 3 4", "remove domain 1 2 3 -1"):
        with pytest.raises(ValueError):
            mk.parse_marker(bad)
    for bad in ("remove 1 2 3", "erase 1 2 3 4", "keep"):
        with pytest.raises(ValueError):
            mk.parse_stroke(bad)
    assert mk.parse_marker("keep sphere 1, 2, 3, 4")["xyz"] == [1, 2, 3]
    assert mk.parse_stroke("remove 1 2 3 4 5 6 7 8")["pts"].shape == (2, 4)


def _refinement(p, seed=0):
    rng = np.random.default_rng(seed)
    v = _vol()
    j = p.new_job("Refine3D", dict(sym="C1"), [], "phantom")
    h1, h2 = (v + 0.03 * rng.standard_normal(v.shape).astype(np.float32) for _ in range(2))
    for name, m in (("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2), ("map.mrc", 0.5 * (h1 + h2))):
        p.write_mrc(j.out(name), m, APIX)
    p.set_status(j, "finished", dict(resolution_a=6.0, sym="C1"))
    return j


@pytest.fixture
def prj(tmp_path):
    maskedit._editors.clear()
    p = Project(str(tmp_path / "prj"))
    return p, _refinement(p)


def test_preview_is_the_saved_job_from_its_settings_alone(prj):
    p, j = prj
    ed = maskedit.editor(p, j.id)
    s = dict(ed.suggest()["settings"], markers=[mark("remove", FAB_TIP), mark("keep", BODY_TOP), mark("remove", BODY, 6, "sphere")],
             strokes=[f"remove 70 60 96 8 74 60 96 8", "keep 70 60 96 4"])
    out = ed.preview(s, level=0.3)
    assert out["removed_a3"] > 1000 and out["density_cut"] > 0.05
    assert not any("cuts the density" in w for w in out["warnings"])
    job = maskedit.save(p, j.id, s, label="t")
    jobs.registry()["MaskCreate"].run(p, job, log=lambda *a: None)
    saved, _ = read_mrc(p.job(job.id).find("mask.mrc"))
    full = ed.full(s).numpy()
    print(f"\npreview vs the saved mask: max diff {np.abs(saved - full).max():.2e}")
    assert np.abs(saved - full).max() < 1e-4
    shown = np.frombuffer(out["mask"], np.uint8).reshape(N, N, N).astype(int)
    assert np.abs(shown - (saved * 255).astype(int)).max() <= 1
    # the job's settings back in the editor (or typed in a form) make the same mask
    back = maskedit.settings_of_params(p.job(job.id).params)
    assert back["markers"] == s["markers"] and back["strokes"] == s["strokes"]
    assert np.abs(ed.full(back).numpy() - saved).max() < 1e-5
    typed = maskedit.settings_of_params(dict(p.job(job.id).params, markers="; ".join(s["markers"])))
    assert typed["markers"] == s["markers"]
    summ = p.summary_of(p.job(job.id))
    assert summ["markers"] == s["markers"] and summ["strokes"] == 2 and summ["removed_a3"] > 1000


def test_form_values_and_refusals(prj):
    p, j = prj
    spec = jobs.registry()["MaskCreate"]
    v = jobspec.coerce(spec.settings, dict(markers="remove domain 1 2 3 4; keep sphere 5 6 7 8", strokes="remove 1 2 3 4"))
    assert v["markers"] == ("remove domain 1 2 3 4", "keep sphere 5 6 7 8") and v["strokes"] == ("remove 1 2 3 4",)
    with pytest.raises(ValueError):
        mk.mask_job(p, j.id, mk.MaskCreateSettings(markers=("cut 1 2",)))
    ed = maskedit.editor(p, j.id)
    with pytest.raises(ValueError):
        ed.preview(dict(ed.suggest()["settings"], strokes=["erase 1 2 3 4"]))


def test_old_jobs_are_unchanged(prj):
    """A job stored without these settings: settings at their defaults, the same core as before them, and mask_core's
    positional calls as they were."""
    p, j = prj
    old = p.new_job("MaskCreate", dict(map=j.id, lowpass_a=8.0, threshold=0.3, extend_a=3.0, soft_a=6.0, keep_frac=0.05,
                                       n_segments=12, segments=[], include=[], exclude=[], invert=False), [p.job(j.id)], "old")
    s = jobspec.settings_of(old, mk.MaskCreateSettings)
    assert s.markers == () and s.strokes == ()
    assert maskedit.settings_of_params(old.params)["markers"] == []
    jobs.registry()["MaskCreate"].run(p, old, log=lambda *a: None)
    m, _ = read_mrc(p.job(old.id).find("mask.mrc"))
    h1, _ = read_mrc(p.job(j.id).find("half1_unfil.mrc"))
    h2, _ = read_mrc(p.job(j.id).find("half2_unfil.mrc"))
    ref, _, _ = mk.make_mask(torch.as_tensor(0.5 * (h1 + h2)), APIX, lowpass_a=8.0, threshold=0.3, extend_a=3.0, soft_a=6.0,
                             keep_frac=0.05, n_segments=12)
    assert np.abs(m - ref.numpy()).max() < 1e-6
    lp = torch.as_tensor(_vol())
    core, _ = mk.mask_core(lp, APIX, 0.3, 0.05, 0, False, (), 0, (), (), (), {})
    assert (core == mk._components((lp > 0.3).numpy(), 0.05)).all()


def test_weak_domain_has_no_segment_a_marker_finds_it():
    """Why segments alone fail on a weak Fab: segments are around the strongest peaks only, every one of them in the body,
    so no chip holds the weak domain. A marker takes it."""
    c = np.arange(N) * APIX
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    rng = np.random.default_rng(1)
    body_peaks = rng.uniform(-22, 22, (40, 3)) + np.asarray(BODY)
    v = _vol(body=1.0, fab=0.35)
    for q in body_peaks:
        v += 1.5 * np.exp(-((x - q[0]) ** 2 + (y - q[1]) ** 2 + (z - q[2]) ** 2) / (2 * 4.0 ** 2)).astype(np.float32)
    lp_a, thr = 8.0, 0.15
    nb, vox = mk._grid(N, APIX, lp_a)
    lp = mk._lowpass(mk._resize(torch.as_tensor(v), nb), vox, lp_a)
    core, _ = mk.mask_core(lp, vox, thr)
    fab = core & ((np.arange(nb) * vox)[None, None, :] > 111)
    lab = mk.segment_map(None, vox, core, vox, lp, n_max=12)
    best = max(((lab == k) & fab).sum() / max(((lab == k) | fab).sum(), 1) for k in range(1, lab.max() + 1))
    got = mk.apply_edits(core, lp, vox, thr, [mark("remove", FAB_TIP)], ())
    i = iou(core & ~got, fab)
    print(f"\nweak domain: best segment IoU {best:.2f}, a remove marker {i:.2f}")
    assert best < 0.6 and i > 0.85


def test_mask_core_segments_without_a_count_label_the_map():
    """mask_core(segments=...) with its default n_segments 0 labelled nothing (segment_map sliced its seeds to [:0]):
    every segment asked for came back empty. Without a count it takes make_mask's 12."""
    v = torch.as_tensor(_vol())
    lp = v.float()
    core_all, lab = mk.mask_core(lp, APIX, 0.3, n_segments=12)
    seg = int(np.bincount(lab[core_all].ravel()).argmax())      # the largest labelled segment
    core, lab0 = mk.mask_core(lp, APIX, 0.3, segments=[seg])
    assert core.any() and (lab0 > 0).any()
    core12, _ = mk.mask_core(lp, APIX, 0.3, segments=[seg], n_segments=12)
    assert np.array_equal(core, core12)


def test_domain_cut_cache_is_keyed_by_the_density_too(phantom):
    """domain_split's cache of solved cuts was keyed by the binary core and the threshold only: the density (whose
    values set the cut's conductances) and the grid's voxel size could change with the core unchanged and the old cut
    came back. The key now holds both: a different density solves again."""
    P = phantom
    cache = {}
    marks = [mark("remove", FAB_TIP)]
    mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], marks, (), {}, cache)
    n0 = len(cache)
    mk.apply_edits(P["core"], P["lp"], P["vox"], P["thr"], marks, (), {}, cache)
    assert len(cache) == n0 and n0 > 0                   # the same inputs: solved once
    lp2 = P["lp"] * (1.0 + 0.5 * torch.rand(P["lp"].shape, generator=torch.Generator().manual_seed(0)))
    mk.apply_edits(P["core"], lp2, P["vox"], P["thr"], marks, (), {}, cache)
    assert len(cache) > n0                                # another density: solved again, not the old cut
    n1 = len(cache)                 # the density outside the core changed only (the coarse net averages it in)
    core = torch.as_tensor(np.asarray(P["core"]))
    lp3 = torch.where(core, P["lp"], P["lp"] * 0.25)
    mk.apply_edits(P["core"], lp3, P["vox"], P["thr"], marks, (), {}, cache)
    assert len(cache) > n1
