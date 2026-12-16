# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A refinement's own sharpening (sharpen.sharpen_in_job, Refine3D `sharpen`) and a Sharpen job of the same refinement
with default settings give the same B-factor, FSC and resolution: both use the mask file of the job holding the half
maps, the one its resolution is reported in. Before settings version 4 the Sharpen job's mask "auto" was made from the
half maps, and the beta-galactosidase tutorial's Refine3D read B -53.5 in the job and -52.4 in a Sharpen job of it, the
whole difference from the mask (CB1 0.3, T20S 2.2 A^2). Also: "halves" always makes the mask from the half maps, the
fallbacks warn (a helical refinement refuses), the job keeps its own linked copy of the mask, imported masks are used,
classes, old jobs and presets keep their meaning, DensityModify's own mask rule is unchanged (CPU or GPU, seconds).

    pytest -q tests/test_sharpen_consistency.py
"""
from collections.abc import Iterator
import os

import numpy as np
import pytest

from celeris.jobspec import params_of, settings_of
from celeris.maputil import read_mrc, write_mrc
from celeris.project import Project
from celeris.sharpen import SharpenSettings, resolved_mask, run_sharpen, sharpen_in_job, sharpen_job

N, APIX, B = 64, 1.2, 120.0
q = lambda *a, **k: None


def _halves(seed=0, noise=0.5, n=N):
    """Two half maps of a random-phase particle with a B-factor decay in a soft 22 A sphere, independent noise."""
    rng = np.random.default_rng(seed)
    s2 = (np.fft.fftfreq(n)[:, None, None] ** 2 + np.fft.fftfreq(n)[None, :, None] ** 2
          + np.fft.rfftfreq(n)[None, None, :] ** 2) / APIX ** 2
    blob = np.fft.irfftn(np.exp(2j * np.pi * rng.random(s2.shape)) * np.exp(-B * s2 / 4), s=(n,) * 3, axes=(0, 1, 2))
    r = np.sqrt(((np.mgrid[:n, :n, :n] - n // 2) ** 2).sum(0)) * APIX
    v = blob * np.clip((22 - r) / 4 + 0.5, 0, 1)
    v /= v.std()
    hs = [(v + noise * v.std() * rng.standard_normal(v.shape)).astype(np.float32) for _ in range(2)]
    return hs, r


def _sphere(r, radius=27.0):
    """A soft sphere: deliberately not the mask masks.auto_mask makes from the half maps."""
    return np.clip((radius - r) / 6 + 0.5, 0, 1).astype(np.float32)


def _job_with_maps(p, type_, params, label, pre="", mask=True, mask_box=N, seed=0):
    job = p.new_job(type_, params, [], label)
    (h1, h2), _ = _halves(seed)
    for i, h in enumerate((h1, h2), 1):
        write_mrc(job.out(f"{pre}half{i}_unfil.mrc"), h, APIX)
    write_mrc(job.out(f"{pre}map.mrc"), 0.5 * (h1 + h2), APIX)
    if mask:
        rm = np.sqrt(((np.mgrid[:mask_box, :mask_box, :mask_box] - mask_box // 2) ** 2).sum(0)) * APIX
        write_mrc(job.out(f"{pre}mask.mrc"), _sphere(rm), APIX)
    return job


@pytest.fixture
def prj(tmp_path):
    return Project(str(tmp_path / "project"))


@pytest.fixture
def refinement(prj):
    job = _job_with_maps(prj, "Refine3D", {}, "source")
    prj.set_status(job, "finished", {"resolution_a": 3.0})
    return prj, prj.job(job.id)


def _sharpen_job(p, rj, **kw):
    sj = sharpen_job(p, rj.id, SharpenSettings(local_res=False, **kw))
    return p.job(sj.id), run_sharpen(p, sj, log=q)


@pytest.fixture
def fixed_reductions() -> Iterator[None]:
    # Independent GPU atomics can round one FSC bin differently. Isolate map
    # ownership and mask selection by making both reductions repeatable.
    import torch
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(mode)


def test_in_job_and_sharpen_job_agree(refinement, fixed_reductions):
    p, rj = refinement
    in_job = sharpen_in_job(p, rj, local_res=False, log=q)
    sj, job = _sharpen_job(p, rj)                       # default settings: mask "auto"
    # the same half maps, mask, FSC and fit range: the same numbers, not merely close ones
    for k in ("b_factor", "b_factor_auto", "fsc_resolution_a", "resolution_a", "resolution_fsc05_a", "fit_to_a"):
        assert job[k] == in_job[k], (k, job[k], in_job[k])
    assert job["fsc_corrected"] == in_job["fsc_corrected"]
    assert in_job["mask"] == p.rel(rj.find("mask.mrc"))
    # the Sharpen job's summary names its own copy of the mask (it outlives the input job), the same bytes
    assert job["mask"] == p.rel(sj.find("mask.mrc")) != in_job["mask"]
    assert np.array_equal(read_mrc(sj.find("mask.mrc"))[0], read_mrc(rj.find("mask.mrc"))[0])
    assert job["mask_source"] == "input" and not job["mask_auto"]
    assert not any(w.startswith("mask auto") for w in job["warnings"])
    assert abs(-job["b_factor"] - B) < 0.3 * B, job["b_factor"]
    # the mask is what separated the two paths: one made from the half maps (the old "auto") moves B
    _, halves = _sharpen_job(p, rj, mask="halves")
    assert halves["mask_auto"] and halves["mask_source"] == "halves"
    assert abs(halves["b_factor"] - job["b_factor"]) > 0.1, (halves["b_factor"], job["b_factor"])


def test_mask_copy_is_a_link_or_a_copy(refinement, monkeypatch):
    p, rj = refinement
    sj, s1 = _sharpen_job(p, rj)
    assert os.path.samefile(sj.find("mask.mrc"), rj.find("mask.mrc"))       # a hard link on one file system
    assert run_sharpen(p, sj, log=q)["b_factor"] == s1["b_factor"]         # a rerun over the existing file
    assert os.path.samefile(sj.find("mask.mrc"), rj.find("mask.mrc"))

    def no_link(*a):
        raise OSError(18, "Invalid cross-device link")
    monkeypatch.setattr(os, "link", no_link)                               # another file system: a copy
    sj2, s2 = _sharpen_job(p, rj)
    own = sj2.find("mask.mrc")
    assert not os.path.samefile(own, rj.find("mask.mrc"))
    assert np.array_equal(read_mrc(own)[0], read_mrc(rj.find("mask.mrc"))[0])
    assert not [f for f in os.listdir(os.path.dirname(own)) if ".tmp" in f]
    assert s2["b_factor"] == s1["b_factor"]


def test_class_default_uses_the_class_mask(prj):
    """A Class3D / HeteroRefine class: its classNN_mask.mrc in both paths."""
    job = prj.new_job("Class3D", {}, [], "classes")
    for k in (1, 2):
        (h1, h2), r = _halves(seed=k)
        for i, h in enumerate((h1, h2), 1):
            write_mrc(job.out(f"class{k:02d}_half{i}_unfil.mrc"), h, APIX)
        write_mrc(job.out(f"class{k:02d}_map.mrc"), 0.5 * (h1 + h2), APIX)
        write_mrc(job.out(f"class{k:02d}_mask.mrc"), _sphere(r, 25.0 + 3 * k), APIX)
    prj.set_status(job, "finished", {"classes": 2, "class_table": [dict(cls=1, particles=10), dict(cls=2, particles=5)]})
    rj = prj.job(job.id)
    in_job = sharpen_in_job(prj, rj, cls=2, local_res=False, log=q)
    sj, s = _sharpen_job(prj, rj, cls=2)
    assert s["b_factor"] == in_job["b_factor"] and s["fsc_corrected"] == in_job["fsc_corrected"]
    assert in_job["mask"].endswith("class02_mask.mrc") and s["mask_source"] == "input"
    assert np.array_equal(read_mrc(sj.find("mask.mrc"))[0], read_mrc(rj.find("class02_mask.mrc"))[0])


def test_imported_halves_with_their_mask(prj):
    """An ImportMap's (or VolumeTools') mask file is the mask imported with the half maps: "auto" uses it."""
    imp = _job_with_maps(prj, "ImportMap", {"half1": "h1.mrc", "mask": "m.mrc"}, "imported")
    prj.set_status(imp, "finished", {})
    imp = prj.job(imp.id)
    _, s = _sharpen_job(prj, imp)
    assert s["mask_source"] == "input"
    _, given = _sharpen_job(prj, imp, mask=imp.find("mask.mrc"))
    assert s["b_factor"] == given["b_factor"]
    vt = _job_with_maps(prj, "VolumeTools", {}, "nomask", mask=False)
    prj.set_status(vt, "finished", {})
    _, s2 = _sharpen_job(prj, prj.job(vt.id))
    assert s2["mask_source"] == "halves"                           # an import without a mask: a note, no warning
    assert "has no mask file of its own" in s2["mask_note"]
    assert not any("has no mask file" in w for w in s2["warnings"]), s2["warnings"]


def test_symlinked_import_mask_is_copied(prj):
    """A linked ImportMap's mask.mrc is a symlink: the Sharpen job copies its target (a hard link to a relative
    symlink would point nowhere from the Sharpen job's folder)."""
    imp = _job_with_maps(prj, "ImportMap", {"half1": "h1.mrc", "mask": "m.mrc"}, "linked", mask=False)
    src = os.path.join(prj.root, "outside_mask.mrc")
    write_mrc(src, _sphere(np.sqrt(((np.mgrid[:N, :N, :N] - N // 2) ** 2).sum(0)) * APIX), APIX)
    dst = imp.out("mask.mrc")
    os.symlink(os.path.relpath(src, os.path.dirname(dst)), dst)
    prj.set_status(imp, "finished", {})
    sj, s = _sharpen_job(prj, prj.job(imp.id))
    own = sj.find("mask.mrc")
    assert s["mask_source"] == "input" and not os.path.islink(own) and not os.path.samefile(own, src)
    assert np.array_equal(read_mrc(own)[0], read_mrc(src)[0])


def test_fallbacks_warn_and_helical_refuses(prj):
    # a refinement whose mask is on another grid: made from the half maps, said in the warnings
    rj = _job_with_maps(prj, "Refine3D", {}, "othergrid", mask_box=N + 8)
    prj.set_status(rj, "finished", {})
    _, s = _sharpen_job(prj, prj.job(rj.id))
    assert s["mask_source"] == "halves"
    assert any(w.startswith("mask auto") and "72 px" in w and "64 px" in w for w in s["warnings"]), s["warnings"]
    # without a mask file: the same, naming why
    rn = _job_with_maps(prj, "Refine3D", {}, "nomask", mask=False)
    prj.set_status(rn, "finished", {})
    _, s = _sharpen_job(prj, prj.job(rn.id))
    assert s["mask_source"] == "halves" and any("has no mask file" in w for w in s["warnings"])
    with pytest.raises(ValueError, match="mask halves"):           # explicit "refine" without one
        _sharpen_job(prj, prj.job(rn.id), mask="refine")
    # a helical refinement with its mask on another grid: refused, not a half-map mask in silence
    rh = _job_with_maps(prj, "Refine3D", {"helical_rise_a": 4.75, "helical_twist_deg": -1.2}, "helical",
                        mask_box=N + 8)
    prj.set_status(rh, "finished", {})
    with pytest.raises(ValueError, match="helical"):
        _sharpen_job(prj, prj.job(rh.id))
    _, s = _sharpen_job(prj, prj.job(rh.id), mask="halves")       # "halves" means what it says, helical too
    assert s["mask_source"] == "halves"


def test_resolved_mask():
    from celeris.project import Job
    rj = Job(1, "Refine3D", "001_refine3d", "", {}, [], "finished", "/nowhere")
    hx = Job(2, "Refine3D", "002_refine3d", "", {"helical_rise_a": 4.75}, [], "finished", "/nowhere")
    assert resolved_mask(rj, "auto", "/its/mask.mrc") == "refine"
    assert resolved_mask(rj, "", "/its/mask.mrc") == "refine"
    assert resolved_mask(rj, "auto", None) == "halves"
    assert resolved_mask(rj, "halves", "/its/mask.mrc") == "halves"
    assert resolved_mask(hx, "halves", "/its/mask.mrc") == "halves"
    assert resolved_mask(rj, "7", "/its/mask.mrc") == "7"


def test_older_sharpen_jobs_keep_their_mask(refinement):
    p, rj = refinement
    params = params_of(SharpenSettings())
    assert params["mask"] == "auto" and params["settings_version"] == 4
    for v, given, want in ((3, "auto", "halves"), (2, "", "halves"), (1, "", "refine"), (3, "refine", "refine"),
                           (4, "auto", "auto"), (4, "halves", "halves")):
        old = p.new_job("Sharpen", dict(params, settings_version=v, mask=given, refine=rj.id), [rj], f"v{v}{given}")
        assert settings_of(old, SharpenSettings).mask == want, (v, given)
    # an old "auto" on a helical refinement's half maps used its own mask then, and still does: today's "auto"
    hx = _job_with_maps(p, "Refine3D", {"helical_rise_a": 4.75}, "helical")
    p.set_status(hx, "finished", {})
    old = p.new_job("Sharpen", dict(params, settings_version=3, mask="auto", refine=hx.id, local_res=False), [hx],
                    "v3helical")
    assert settings_of(old, SharpenSettings).mask == "auto"
    assert run_sharpen(p, old, log=q)["mask_source"] == "input"
    # ... and one whose source has no mask file: made from the half maps with a warning, as then - not an error
    hn = _job_with_maps(p, "Refine3D", {"helical_rise_a": 4.75}, "helical_nomask", mask=False)
    p.set_status(hn, "finished", {})
    old = p.new_job("Sharpen", dict(params, settings_version=3, mask="auto", refine=hn.id, local_res=False), [hn],
                    "v3helical_nomask")
    s = run_sharpen(p, old, log=q)
    assert s["mask_source"] == "halves" and any("has no mask file" in w for w in s["warnings"]), s["warnings"]


def test_source_helical_with_glob_characters_in_the_root(tmp_path):
    """_source_helical finds the source's job.json under a project root with glob characters ([, *, ?)."""
    from celeris.sharpen import _source_helical
    p = Project(str(tmp_path / ("proj[1]*?" if os.name != "nt" else "proj[1]")))
    hx = _job_with_maps(p, "Refine3D", {"helical_rise_a": 4.75}, "helical")
    plain = _job_with_maps(p, "Refine3D", {}, "plain")
    sj = p.new_job("Sharpen", dict(params_of(SharpenSettings()), refine=hx.id), [hx], "s")
    assert _source_helical(sj, {"refine": hx.id}) is True
    assert _source_helical(sj, {"refine": plain.id}) is False


def test_v3_preset_migrates():
    from celeris import jobpresets as jp
    out = jp.check(dict(type="Sharpen", name="old", values=dict(mask="auto", b_factor=-50.0), version=3))
    assert out["version"] == 4 and out["values"]["mask"] == "halves" and out["values"]["b_factor"] == -50.0, out
    out = jp.check(dict(type="Sharpen", name="old2", values=dict(b_factor=-50.0), version=3))
    assert "mask" not in out["values"], out                         # never named: today's default
    out = jp.check(dict(type="Sharpen", name="new", values=dict(mask="auto"), version=4))
    assert out["values"]["mask"] == "auto", out


@pytest.mark.parametrize("helical", [False, True])
def test_densitymodify_mask_rule_unchanged(prj, helical):
    """DensityModify's mask auto: from the half maps, or a helical refinement's own mask - as before."""
    from celeris.denmod import DensityModifySettings, _mask_for
    params = {"helical_rise_a": 4.75, "helical_twist_deg": -1.2} if helical else {}
    rj = _job_with_maps(prj, "Refine3D", params, "dm")
    prj.set_status(rj, "finished", {})
    rj = prj.job(rj.id)
    h1, apix = read_mrc(rj.find("half1_unfil.mrc"))
    h2, _ = read_mrc(rj.find("half2_unfil.mrc"))
    m, how, info = _mask_for(prj, rj, DensityModifySettings(), h1, h2, apix, log=q)
    if helical:
        assert how == prj.rel(rj.find("mask.mrc")) and np.array_equal(m, read_mrc(rj.find("mask.mrc"))[0])
    else:
        from celeris.masks import auto_mask
        assert how == "auto" and info and np.array_equal(m, auto_mask(h1, h2, apix)[0])
