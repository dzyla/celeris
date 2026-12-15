# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""refreshdiag: an older job's views figure and directional FSC drawn again from its own files."""
import json
import os

import numpy as np
import pytest


def test_refresh_redraws_views_and_corrects_directional(tmp_path):
    from celeris import diagnostics as dg
    from celeris.maputil import write_mrc
    from celeris.project import Project
    from celeris import refreshdiag
    P = Project(str(tmp_path / "p"))
    job = P.new_job("Class2D", {}, label="t")
    rng = np.random.default_rng(0)
    rot, tilt = rng.uniform(-180, 180, 4000), np.degrees(np.arccos(rng.uniform(0.7, 1, 4000)))     # top views
    dg.write_views(job.out("views.json"), rot, tilt, dict(scf=0.5, occupied=0.2, top10_share=0.9, warnings=[]))
    open(job.out("views.png"), "wb").write(b"old")
    n, apix = 48, 2.0
    k = np.sqrt(sum(f ** 2 for f in np.meshgrid(*(np.fft.fftfreq(n),) * 2, np.fft.rfftfreq(n), indexing="ij")))
    r = np.arange(n) - n // 2
    rr = np.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    sig = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n,) * 3) * (rr < 8)) * (k < 0.15), s=(n,) * 3)
    for i in (1, 2):
        write_mrc(job.out(f"half{i}_unfil.mrc"), (sig + 0.3 * sig.std() * rng.standard_normal((n,) * 3)).astype(np.float32), apix)
    write_mrc(job.out("mask.mrc"), (rr < 7).astype(np.float32), apix)
    json.dump({"cfar": 0.9}, open(job.out("fsc_directional.json"), "w", encoding="utf-8"))
    P.set_status(job, "finished", dict(directional_fsc={"cfar": 0.9}, warnings=["anisotropic resolution (old)", "keep me"]))
    done = refreshdiag.refresh(P, job.id, log=lambda *_: None)
    assert done["views"] and open(job.find("views.png"), "rb").read(8).startswith(b"\x89PNG")
    s = P.summary_of(job.id)
    assert s["directional_fsc"]["corrected"] and s["directional_refreshed"]["cfar_before"] == 0.9
    assert "keep me" in s["warnings"] and "anisotropic resolution (old)" not in s["warnings"]
    assert s["directional_fsc"]["median_res_a"] > 2 * 2 * apix          # off Nyquist (4 A): the mask's own term removed
    assert json.load(open(job.find("fsc_directional.json"), encoding="utf-8"))["corrected"]


def test_refresh_sharpens_again_with_the_job_settings(tmp_path):
    """A refinement that sharpened its own maps gets its sharpening and local resolution again from the current code
    (summary `sharpened` replaced, localres.mrc rewritten); --no-sharpen leaves them."""
    from celeris.maputil import read_mrc, write_mrc
    from celeris.project import Project
    from celeris import refreshdiag
    P = Project(str(tmp_path / "p"))
    job = P.new_job("Refine3D", dict(sharpen=True, local_res=True, mtf="", mtf_apix=0.0), label="t")
    rng = np.random.default_rng(1)
    n, apix = 64, 1.5
    k = np.sqrt(sum(f ** 2 for f in np.meshgrid(*(np.fft.fftfreq(n),) * 2, np.fft.rfftfreq(n), indexing="ij")))
    r = np.arange(n) - n // 2
    rr = np.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    sig = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n,) * 3) * (rr < 14)) * np.exp(-200 * (k / apix) ** 2 / 4),
                        s=(n,) * 3)
    for i in (1, 2):
        write_mrc(job.out(f"half{i}_unfil.mrc"), (sig + 1.0 * sig.std() * rng.standard_normal((n,) * 3)).astype(np.float32), apix)
    m = (0.5 + 0.5 * np.cos(np.pi * np.clip((rr - 16) / 4, 0, 1))).astype(np.float32)
    write_mrc(job.out("mask.mrc"), m, apix)
    write_mrc(job.out("map.mrc"), sig.astype(np.float32), apix)
    write_mrc(job.out("localres.mrc"), np.full((n,) * 3, 30.0, np.float32), apix)
    old = dict(resolution_a=4.0, resolution_fsc05_a=24.1, b_factor=-50.0, local_resolution=dict(median_a=30.0))
    P.set_status(job, "finished", dict(sharpened=old, warnings=[]))
    done = refreshdiag.refresh(P, job.id, log=lambda *_: None, sharpen=False)
    assert "sharpened" not in done and P.summary_of(job.id)["sharpened"] == old
    done = refreshdiag.refresh(P, job.id, log=lambda *_: None)
    after = done["sharpened"]["after"]
    assert done["sharpened"]["before"]["local_median_a"] == 30.0 and after["local_median_a"] < 15, done
    s = P.summary_of(job.id)["sharpened"]
    assert s["local_resolution"]["median_a"] == after["local_median_a"] and s["resolution_fsc05_a"] < 15
    lr, _ = read_mrc(job.find("localres.mrc"))
    assert abs(float(np.median(lr[m > 0.5])) - after["local_median_a"]) < 0.5
    assert os.path.exists(job.find("sharpened.mrc")) and os.path.exists(job.find("localres_filtered.mrc"))


def _fsc_job(tmp_path, k_end=None, headline=None, band=None, P=None, job_type="Refine3D", summary=None, embed=None):
    """A finished Refine3D (job_type) folder as an older job left it: unfiltered half maps (signal + noise to Nyquist,
    crossing 0.143 near shell 15 of 24; band: both low-passed to that shell, a band-limited reconstruction), its mask,
    the FSC set written with every curve cut after k_end (as fsc_set did in earlier versions) and the summary keys
    refinement_report gave (+ summary). embed: half maps and mask written again inside a box of that size, the set
    staying on the 48 box (LocalRefine's layout). P: an existing project."""
    import torch

    from celeris import abinitio as ab
    from celeris import fscset
    from celeris.maputil import resolution_info, write_mrc
    from celeris.project import Project
    P = P or Project(str(tmp_path / "p"))
    job = P.new_job(job_type, {}, label="t")
    rng = np.random.default_rng(3)
    n, apix = 48, 2.0
    k = np.sqrt(sum(f ** 2 for f in np.meshgrid(*(np.fft.fftfreq(n),) * 2, np.fft.rfftfreq(n), indexing="ij")))
    r = np.arange(n) - n // 2
    rr = np.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    sig = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((n,) * 3) * (rr < 12)) * np.exp(-60 * k ** 2), s=(n,) * 3,
                        axes=(0, 1, 2))
    h = []
    for i in (1, 2):
        v = sig + 0.1 * sig.std() * rng.standard_normal((n,) * 3)
        if band:
            v = np.fft.irfftn(np.fft.rfftn(v) * (k * n <= band), s=(n,) * 3, axes=(0, 1, 2))
        write_mrc(job.out(f"half{i}_unfil.mrc"), v.astype(np.float32), apix)
        h.append(torch.as_tensor(v.astype(np.float32)))
    m = (0.5 + 0.5 * np.cos(np.pi * np.clip((rr - 15) / 6, 0, 1))).astype(np.float32)
    write_mrc(job.out("mask.mrc"), m, apix)
    full = fscset._res(fscset.rise_guard(ab.corrected_masked_fsc(h[0], h[1], torch.as_tensor(m)))[0], n * apix)
    headline = full if headline is None else headline
    rep = fscset.report_halves(job.out, "", h[0], h[1], torch.as_tensor(m), apix, "t", 48.0, resolution_a=headline,
                               directional=False, device="cpu", k_end=k_end, regularised=False, band_edge=False,
                               mask_edge=False, log=lambda *_: None)
    cv = json.load(open(job.find("fsc.json"), encoding="utf-8"))["curves"]
    cut = np.array([np.nan if x is None else x for x in cv["corrected"]], float)
    s = dict(resolution_a=round(headline, 2), resolution_solvent_mask_a=round(headline, 2),
             warnings=["keep me"] + rep.pop("warnings"),
             **{k_: v for k_, v in rep.items() if k_ not in ("resolution_unmasked_a", "resolution_corrected_a")},
             **resolution_info(cut, n * apix))
    s.update(summary or {})
    if embed:                       # the files on a larger grid than the set (LocalRefine: the region's crop box)
        o_ = (embed - n) // 2
        for i, x in ((1, h[0]), (2, h[1]), (0, m)):
            big = np.zeros((embed,) * 3, np.float32)
            big[o_:o_ + n, o_:o_ + n, o_:o_ + n] = np.asarray(x)
            write_mrc(job.out(f"half{i}_unfil.mrc" if i else "mask.mrc"), big, apix)
    P.set_status(job, "finished", s)
    open(job.out("fsc.png"), "wb").write(b"old")
    return P, job, full


def test_refresh_fsc_redraws_curves_cut_short_and_keeps_the_headline(tmp_path):
    """An FSC set cut at shell 10 (13 A; content_end of earlier versions) while the half maps hold data to Nyquist: --fsc
    measures it again from the job's half maps and mask - every curve to Nyquist, the cut secondary numbers replaced,
    the headline as stored, the redraw recorded."""
    from celeris import refreshdiag
    P, job, full = _fsc_job(tmp_path, k_end=10)
    s0 = P.summary_of(job.id)
    assert s0["resolution_tight_a"] == round(96.0 / 10, 3) and s0["resolution_interp_a"] > 9    # the cut's reading
    done = refreshdiag.refresh(P, job.id, log=lambda *_: None, only_fsc=True)
    rec = done["fsc"]
    assert rec["shells_before"] == 11 and rec["shells_after"] == 25 and "resolution_recomputed_a" not in rec
    d = json.load(open(job.find("fsc.json"), encoding="utf-8"))
    for k in ("corrected", "tight", "loose", "spherical", "unmasked"):
        assert d["curves"][k][24] is not None, k                      # to Nyquist (shell 24 of a 48 box)
    assert d["resolution_a"] == round(full, 3)
    s = P.summary_of(job.id)
    assert s["resolution_a"] == s0["resolution_a"] and s["resolution_solvent_mask_a"] == s0["resolution_solvent_mask_a"]
    assert s["resolution_tight_a"] < 8 and abs(s["resolution_interp_a"] - full) < 0.6
    assert s["fsc_refreshed"]["before"]["resolution_tight_a"] == s0["resolution_tight_a"]
    assert s["fsc_refreshed"]["date"] and "keep me" in s["warnings"]
    assert max(rec["max_difference_on_stored_shells"].values()) < 1e-3   # the same files the stored curves came from
    assert open(job.find("fsc.png"), "rb").read(8).startswith(b"\x89PNG")


def test_refresh_fsc_keeps_a_stored_headline_that_the_curve_does_not_read(tmp_path):
    """A stored headline the redrawn corrected curve does not give (the job's own curve, another calculation) stays
    the headline; the curve's reading is recorded beside it, not put in its place."""
    from celeris import refreshdiag
    P, job, full = _fsc_job(tmp_path, k_end=10, headline=7.5)
    rec = refreshdiag.refresh(P, job.id, log=lambda *_: None, only_fsc=True)["fsc"]
    assert rec["resolution_a"] == 7.5 and rec["resolution_recomputed_a"] == round(full, 3) != 7.5
    s = P.summary_of(job.id)
    assert s["resolution_a"] == 7.5 and s["resolution_solvent_mask_a"] == 7.5
    assert json.load(open(job.find("fsc.json"), encoding="utf-8"))["resolution_a"] == 7.5


def test_refresh_fsc_leaves_complete_curves_and_other_files_alone(tmp_path):
    """Curves to Nyquist (from the file alone), curves that end where band-limited half maps end (content_shell on the
    files), and a mask that does not remake the stored curves: nothing rewritten, the reason returned."""
    from celeris import refreshdiag
    from celeris.maputil import write_mrc
    for kw, why in ((dict(), "complete: the curves reach Nyquist"), (dict(band=12), "complete: the half maps hold")):
        P, job, _ = _fsc_job(tmp_path / str(len(kw)), **kw)
        before = open(job.find("fsc.json"), "rb").read()
        done = refreshdiag.refresh(P, job.id, log=lambda *_: None, only_fsc=True)
        assert done["fsc"]["skipped"].startswith(why), done
        assert open(job.find("fsc.json"), "rb").read() == before and "fsc_refreshed" not in P.summary_of(job.id)
    P, job, _ = _fsc_job(tmp_path / "other", k_end=10)
    r = np.arange(48) - 24
    rr = np.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    write_mrc(job.out("mask.mrc"), (rr > 19).astype(np.float32), 2.0)         # (solvent only: another mask)
    before = open(job.find("fsc.json"), "rb").read()
    done = refreshdiag.refresh(P, job.id, log=lambda *_: None, only_fsc=True)
    assert done["fsc"]["skipped"].startswith("the files do not remake") and open(job.find("fsc.json"), "rb").read() == before


def _q(*_):
    return None


def test_refresh_fsc_refuses_files_on_another_grid(tmp_path):
    """Half maps and mask on a larger grid than the stored set (LocalRefine writes its region's crop box set
    beside consensus-box files) are not measured again: shells would be compared at different frequencies."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10, embed=72)
    before = open(job.find("fsc.json"), "rb").read()
    done = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    assert done["fsc"]["skipped"].startswith("the files' shells are other frequencies"), done
    assert open(job.find("fsc.json"), "rb").read() == before
    sk = json.load(open(os.path.join(os.path.dirname(job.find("fsc.json")), refreshdiag.SKIPPED), encoding="utf-8"))
    assert sk["reason"] == done["fsc"]["skipped"] and "fsc_refresh_skipped" not in P.summary_of(job.id)


def test_refresh_fsc_reads_the_curve_the_summary_names(tmp_path):
    """A summary whose readings are of the loose curve (SubtomoRefine's mask-leak guard:
    resolution_info_curve) gets resolution_shell / interp_a from the redrawn loose curve, not the corrected one."""
    from celeris import refreshdiag
    from celeris.maputil import resolution_info
    P, job, _ = _fsc_job(tmp_path, k_end=10, summary=dict(resolution_info_curve="loose"))
    refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    d = json.load(open(job.find("fsc.json"), encoding="utf-8"))
    cv = {k: np.array([np.nan if x is None else x for x in v], float) for k, v in d["curves"].items()}
    s = P.summary_of(job.id)
    want, other = resolution_info(cv["loose"], 96.0), resolution_info(cv["corrected"], 96.0)
    assert want["resolution_interp_a"] != other["resolution_interp_a"]
    assert s["resolution_interp_a"] == want["resolution_interp_a"] and s["resolution_shell_a"] == want["resolution_shell_a"]


def test_refresh_fsc_backs_up_registers_and_audits(tmp_path):
    """The replaced files' originals are kept (data/fsc_before_refresh/<name>.before, named in the
    record), only the files the refresh wrote or made change in the integrity record - a hand edit caught before it
    (mask.mrc) stays a mismatch, nothing turns up missing (the marker is not a file of record) - and the refresh is
    in the audit trail."""
    from celeris import audit, integrity, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    orig = open(job.find("fsc.json"), "rb").read()
    integrity.hash_pending(P)
    assert integrity.check(P, job.id)["mismatch"] == 0
    open(job.find("mask.mrc"), "ab").write(b"x")                 # a hand edit, caught by a check
    assert integrity.check(P, job.id)["mismatch"] == 1
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    copy = os.path.join(job.path, (rec.get("originals") or rec["backup"])[os.path.relpath(job.find("fsc.json"), job.path)])
    assert copy.endswith(".before") and open(copy, "rb").read() == orig
    integrity.hash_pending(P)
    r = integrity.check(P, job.id)
    assert r["missing"] == 0 and r["mismatch"] == 1, r["problems"]
    assert [p["path"].endswith("mask.mrc") for p in r["problems"]] == [True]
    with P._db() as c:
        st = dict(c.execute("SELECT path, status FROM files WHERE job_id=?", (job.id,)).fetchall())
    assert any(k.endswith("fsc.json.before") and v == "done" for k, v in st.items())
    assert not any("pending" in k or "fsc_refresh" in os.path.basename(k) for k in st)
    e = audit.entries(P, action="job.fsc_refreshed")
    assert len(e) == 1 and e[0]["details"]["shells_before"] == 11
    assert not os.path.exists(os.path.join(os.path.dirname(job.find("fsc.json")), refreshdiag.PENDING))


def _files(job):
    out = {}
    for d, dirs, fs in os.walk(job.path):
        for f in fs:
            p = os.path.join(d, f)
            if "fsc_before_refresh" not in p and not f.startswith(".") and f != "summary.json":
                out[os.path.relpath(p, job.path)] = open(p, "rb").read()
    return out


def test_refresh_fsc_failing_after_the_files_puts_the_job_back(tmp_path, monkeypatch):
    """A step after the files were replaced that fails (here the summary write) puts the originals back,
    removes what it made and the marker: the job's files and summary are as before, and the error is reported."""
    from celeris import refreshdiag
    from celeris.project import Project
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    files, s0 = _files(job), P.summary_of(job.id)
    real = Project.write_summary

    def boom(self, j, s):
        if "fsc_refreshed" in s:
            raise OSError("disk full")
        return real(self, j, s)
    monkeypatch.setattr(Project, "write_summary", boom)
    done = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    assert "disk full" in done["fsc"]["error"] and done["fsc"]["restored"]
    assert _files(job) == files and P.summary_of(job.id) == s0
    assert not os.path.exists(os.path.join(os.path.dirname(job.find("fsc.json")), refreshdiag.PENDING))
    bdir = os.path.join(os.path.dirname(job.find("fsc.json")), refreshdiag.BACKUP_DIR)
    assert not os.path.isdir(bdir) or os.listdir(bdir) == []         # (its copies removed)


def test_refresh_fsc_killed_part_way_is_finished_as_planned(tmp_path, monkeypatch):
    """A run killed after the files went in leaves its marker; the next run - even with sharpen
    off - does what the first planned (the sharpening again), from the originals and the summary as they were, and
    files the first run made (fsc.plot.json) are not backed up as originals."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    P.update_params(job, sharpen=True, local_res=False)
    s = P.summary_of(job.id)
    s["sharpened"] = dict(resolution_fsc05_a=19.0, b_factor=0.0)
    P.write_summary(job, s)
    cut_tight = s["resolution_tight_a"]
    plot = os.path.join(os.path.dirname(job.find("fsc.png")), job.prefix + "fsc.plot.json")
    assert not os.path.exists(plot)
    real = refreshdiag._finish
    calls = []

    def killed(*a, **k):
        if not calls:
            calls.append(1)
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(refreshdiag, "_finish", killed)
    with pytest.raises(KeyboardInterrupt):
        refreshdiag.refresh_fsc(P, P.job(job.id), P.summary_of(job.id), log=_q)
    pend = os.path.join(os.path.dirname(job.find("fsc.json")), refreshdiag.PENDING)
    assert os.path.exists(pend) and os.path.exists(plot)
    rec = refreshdiag.refresh_fsc(P, P.job(job.id), P.summary_of(job.id), log=_q, sharpen=False)
    assert rec["before"]["resolution_tight_a"] == cut_tight and not os.path.exists(pend)
    assert rec["sharpened"]["before"]["resolution_fsc05_a"] == 19.0
    assert os.path.relpath(plot, job.path) in rec["created"]
    assert not any(k.endswith("fsc.plot.json") for k in rec["originals"])
    assert not os.path.exists(os.path.join(os.path.dirname(job.find("fsc.json")), "fsc_before_refresh",
                                           os.path.basename(plot) + ".before"))


def test_refresh_fsc_refusal_writes_nothing_of_record(tmp_path):
    """A job left alone (here band-limited: the curves end where its data do) gets no summary write, no
    audit entry and no skip file - its page shows no note; a refused job whose page would show one gets only the
    unregistered skip file (tested with the other grid above)."""
    from celeris import audit, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=None, band=12)
    n0 = len(audit.entries(P, job=job.id))
    s0 = open(os.path.join(job.path, "summary.json"), "rb").read()
    f0 = open(job.find("fsc.json"), "rb").read()
    done = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    assert done["fsc"]["skipped"].startswith("complete"), done
    assert len(audit.entries(P, job=job.id)) == n0 and open(os.path.join(job.path, "summary.json"), "rb").read() == s0
    assert open(job.find("fsc.json"), "rb").read() == f0          # the job's own curves, untouched by the refusal
    # the skip file only where the page would show the note: whether this band-limited curve ends early enough for it
    # sits at the note's threshold and moved with the machine's floating-point sums (a 2-core runner: note shown)
    # (the page's rule worked out here, not by refreshdiag.cut_note: the corrected curve's last measured shell at least
    # 2 shells before the shell of the reported resolution)
    d = json.load(open(job.find("fsc.json"), encoding="utf-8"))
    y = d["curves"]["corrected"]
    last = max(i for i, v in enumerate(y) if v is not None and v == v)      # (None / NaN: no data)
    note = d.get("main_curve", "corrected") == "corrected" and bool(d["curves"].get("loose")) \
        and 1 <= last < len(y) - 1 and round(d["box_a"] / d["resolution_a"]) - last >= 2
    assert os.path.exists(os.path.join(os.path.dirname(job.find("fsc.json")), refreshdiag.SKIPPED)) == note, \
        (last, d["box_a"], d["resolution_a"])


def test_refresh_fsc_one_at_a_time_and_files_replaced_in_their_own_folder(tmp_path, monkeypatch):
    """A job whose refresh lock is held is left alone; every file goes in by an os.replace inside its own
    folder (a job's data / figures folders may be links to other disks)."""
    from celeris import flocks as fcntl
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    lock = os.path.join(os.path.dirname(job.find("fsc.json")), ".fsc_refresh.lock")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        assert refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["skipped"].startswith("another refresh")
    finally:
        os.close(fd)
    real, moves = os.replace, []

    def replace(a, b):
        moves.append((os.path.dirname(os.path.abspath(a)), os.path.dirname(os.path.abspath(b))))
        return real(a, b)
    monkeypatch.setattr(os, "replace", replace)
    assert "skipped" not in refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    assert moves and all(a == b for a, b in moves), [m for m in moves if m[0] != m[1]]


def test_refresh_fsc_files_on_a_finer_grid_of_the_same_box(tmp_path):
    """Half maps and mask written on a finer grid of the same box in A (TomoRefine3D's automatic working
    box: Fourier-padded) have the stored shells as their leading shells: the set is measured on the files' grid."""
    from celeris import refreshdiag
    from celeris.maputil import read_mrc, write_mrc
    P, job, _ = _fsc_job(tmp_path, k_end=10)

    def pad(v, n):                                      # exact Fourier padding to an n box
        F = np.fft.fftshift(np.fft.fftn(v))
        o = (n - v.shape[0]) // 2
        G = np.zeros((n,) * 3, complex)
        G[o:o + v.shape[0], o:o + v.shape[0], o:o + v.shape[0]] = F
        return (np.fft.ifftn(np.fft.ifftshift(G)).real * (n / v.shape[0]) ** 3).astype(np.float32)
    for nm in ("half1_unfil.mrc", "half2_unfil.mrc", "mask.mrc"):
        v, _ = read_mrc(job.find(nm))
        write_mrc(job.find(nm), np.clip(pad(v, 72), 0, 1) if nm == "mask.mrc" else pad(v, 72), 96.0 / 72)
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    assert "skipped" not in rec, rec
    d = json.load(open(job.find("fsc.json"), encoding="utf-8"))
    assert len(d["curves"]["corrected"]) == 37 and abs(d["box_a"] - 96.0) < 1e-3 and rec["shells_after"] >= 24


def test_refresh_fsc_handles_the_types_the_page_note_names():
    """The page's note (fscage.js handled) and refresh_fsc (refreshdiag.handled) agree on every registered
    job type and the parameters that make a class job."""
    import subprocess
    from types import SimpleNamespace

    from celeris import jobs, refreshdiag
    from tests.test_fscage import JS, NODE
    if not NODE:
        pytest.skip("no node")
    types = sorted(set(jobs.registry()) | {"TomoClass3D"})
    cases = [dict(type=t, params=p) for t in types for p in ({}, {"nref": 2}, {"n_models": 3})]
    src = ("const G = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
           "process.stdout.write(JSON.stringify(D.map(j => G.handled(j))));")
    r = subprocess.run([NODE, "-e", src, JS], input=json.dumps(cases), capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    py = [refreshdiag.handled(SimpleNamespace(status="finished", find=lambda n: "x", **c)) for c in cases]
    assert json.loads(r.stdout) == py, [c for c, a, b in zip(cases, json.loads(r.stdout), py) if a != b]


def test_refresh_fsc_undo_puts_the_job_back(tmp_path):
    """refreshdiag --undo puts the files as they were before the refresh back, removes what it made, the
    summary keys it changed as they were and fsc_refreshed gone; the integrity record agrees (no mismatch, nothing
    missing) and the audit has the undo."""
    from celeris import audit, integrity, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    files, s0 = _files(job), P.summary_of(job.id)
    refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    assert _files(job) != files
    assert refreshdiag.main(["--undo", P.root, str(job.id)]) == 0
    assert _files(job) == files
    s = P.summary_of(job.id)
    assert "fsc_refreshed" not in s and {k: s.get(k) for k in s0} == s0
    integrity.hash_pending(P)
    r = integrity.check(P, job.id)
    assert r["mismatch"] == 0 and r["missing"] == 0, r["problems"]
    assert len(audit.entries(P, action="job.fsc_refresh_undone")) == 1
    assert refreshdiag.undo_fsc(P, job.id, log=_q)["skipped"].startswith("no FSC refresh")


def test_refresh_fsc_says_when_the_headline_itself_came_from_the_cut(tmp_path):
    """A job whose headline was read from the cut curve (LocalRefine; here 9.6 A = the cut) keeps it, and
    the record, a summary warning and the page say so with the full curve's number."""
    from celeris import refreshdiag
    P, job, full = _fsc_job(tmp_path, k_end=10, headline=9.6, job_type="LocalRefine")
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    s = P.summary_of(job.id)
    assert s["resolution_a"] == 9.6 and rec["headline_from_cut_curve"] and rec["resolution_recomputed_a"] == round(full, 3)
    w = [x for x in s["warnings"] if x.startswith(refreshdiag.CUT_HEADLINE_WARN)]
    assert len(w) == 1 and "9.60" in w[0] and f"{full:.2f}" in w[0]


def test_refresh_fsc_moves_old_set_keys_out_and_records_no_unmasked(tmp_path):
    """Keys of the old set the new one does not give (a dip note, resolution_from) leave the summary
    for fsc_refreshed.before; resolution_unmasked_a (the job's own key) is neither before nor after."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10, summary=dict(fsc_dip={"old": 1}, resolution_from="old"))
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    s = P.summary_of(job.id)
    assert "fsc_dip" not in s and "resolution_from" not in s
    assert rec["before"]["fsc_dip"] == {"old": 1} and rec["before"]["resolution_from"] == "old"
    assert "resolution_unmasked_a" not in rec["before"] and "resolution_unmasked_a" not in rec["after"]


def test_refresh_fsc_one_shell_short_is_complete(tmp_path):
    """Curves ending one shell before the half maps' content (a GPU / CPU difference) are left alone."""
    from celeris import fscset, refreshdiag
    from celeris.maputil import read_mrc
    import torch
    P, job, _ = _fsc_job(tmp_path, k_end=23)
    k = fscset.content_shell(*(torch.as_tensor(read_mrc(job.find(f"half{i}_unfil.mrc"))[0]) for i in (1, 2)))
    assert k == 24
    assert refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]["skipped"].startswith("complete")


def test_refresh_fsc_keeps_the_stored_rule(tmp_path):
    """A set read with the first shell below 0.143 (fsc_rule first_below, earlier versions) keeps that rule
    in fsc.json and the summary, its readings taken with it; the current code's rules are recorded beside."""
    from celeris import refreshdiag
    from celeris.maputil import resolution_from_fsc
    P, job, _ = _fsc_job(tmp_path, k_end=10, summary=dict(resolution_rule="first_below", fsc_bridge_rule=1))
    p = job.find("fsc.json")
    d = json.load(open(p, encoding="utf-8"))
    d["fsc_rule"] = "first_below"
    json.dump(d, open(p, "w", encoding="utf-8"))
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    d2 = json.load(open(p, encoding="utf-8"))
    s = P.summary_of(job.id)
    c = np.array([np.nan if x is None else x for x in d2["curves"]["corrected"]], float)
    assert d2["fsc_rule"] == "first_below" and s["resolution_rule"] == "first_below" and s["fsc_bridge_rule"] == 1
    assert s["resolution_shell_a"] == round(resolution_from_fsc(c, 96.0, rule="first_below"), 3)
    assert rec["rules"]["fsc_rule"] == "first_below" and rec["current_rules"]["fsc_rule"] == "relion"


def test_refresh_fsc_writes_the_kept_headline_into_the_file(tmp_path, monkeypatch):
    """When report_halves reads the corrected number differently (a curve that rises again past its
    crossing), fsc.json still carries the kept headline; the other reading is recorded."""
    from celeris import fscset, refreshdiag
    P, job, full = _fsc_job(tmp_path, k_end=10)
    real = fscset.resolutions
    monkeypatch.setattr(fscset, "resolutions", lambda c, b, r=None: dict(real(c, b, r), resolution_corrected_a=5.0))
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    d = json.load(open(job.find("fsc.json"), encoding="utf-8"))
    assert d["resolution_a"] == rec["resolution_a"] == round(full, 2) and rec["corrected_reading_a"] == 5.0
    assert "_rlnFinalResolution %.4f" % round(full, 2) in open(job.find("fsc.star"), encoding="utf-8").read()


def test_refresh_fsc_sphere_from_the_job_when_the_file_does_not_say(tmp_path):
    """A set whose mask definitions do not give the sphere's diameter takes the job's diameter_a."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    p = job.find("fsc.json")
    d = json.load(open(p, encoding="utf-8"))
    d["masks"]["spherical"] = "soft sphere of the particle"
    json.dump(d, open(p, "w", encoding="utf-8"))
    P.update_params(job, diameter_a=48.0)
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    assert rec["sphere_diameter_a"] == 48.0 and rec["sphere_from"] == "the job's diameter_a"


def test_refresh_leaves_unfinished_jobs_and_survives_a_failing_fsc_step(tmp_path, monkeypatch):
    """A job that is not finished is not touched; an FSC step that raises does not stop the other redraws."""
    from celeris import diagnostics as dg
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    P.set_status(job, "running")
    before = open(job.find("fsc.json"), "rb").read()
    assert refreshdiag.refresh(P, job.id, log=_q)["skipped"].startswith("not finished")
    assert open(job.find("fsc.json"), "rb").read() == before
    P.set_status(job, "finished", P.summary_of(job.id))
    rng = np.random.default_rng(0)
    dg.write_views(job.out("views.json"), rng.uniform(-180, 180, 500), rng.uniform(0, 90, 500),
                   dict(scf=0.5, occupied=0.2, top10_share=0.9, warnings=[]))
    open(job.out("views.png"), "wb").write(b"old")

    def boom(*a, **k):
        raise RuntimeError("broken")
    monkeypatch.setattr(refreshdiag, "refresh_fsc", boom)
    done = refreshdiag.refresh(P, job.id, log=_q)
    assert "error" in done["fsc"] and done["views"]


def test_refresh_directional_uses_the_headline_mask(tmp_path, monkeypatch):
    """With fsc_mask.mrc (TomoRefine3D's headline mask; mask.mrc its last iteration's) the directional FSC
    is measured again in fsc_mask.mrc, as the job measured it."""
    from celeris import diagnostics as dg
    from celeris import refreshdiag
    from celeris.maputil import write_mrc
    P, job, _ = _fsc_job(tmp_path)
    write_mrc(job.out("fsc_mask.mrc"), np.full((48,) * 3, 0.5, np.float32), 2.0)
    json.dump({"cfar": 0.9}, open(job.out("fsc_directional.json"), "w", encoding="utf-8"))
    seen = []
    monkeypatch.setattr(dg, "write_directional_fsc", lambda out, h1, h2, apix, m, **k: seen.append(float(m.mean())) or {})
    refreshdiag.refresh(P, job.id, log=_q, fsc=False, sharpen=False)
    assert seen == [0.5]


def _sharpened_job(tmp_path):
    P, job, full = _fsc_job(tmp_path, k_end=10)
    P.update_params(job, sharpen=True, local_res=False)
    s = P.summary_of(job.id)
    s["sharpened"] = dict(resolution_fsc05_a=19.0, b_factor=0.0)
    P.write_summary(job, s)
    return P, P.job(job.id), full


def _kill_once(monkeypatch, refreshdiag):
    real, calls = refreshdiag._finish, []

    def killed(*a, **k):
        if not calls:
            calls.append(1)
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(refreshdiag, "_finish", killed)


def test_refresh_holds_the_lock_from_the_summary_read_to_the_last_write(tmp_path, monkeypatch):
    """While another process holds a job's refresh lock, refresh() reads and writes nothing -
    no summary read, no sharpening, no summary write - and says so."""
    from celeris import flocks as fcntl
    from celeris import refreshdiag
    from celeris.project import Project
    P, job, _ = _sharpened_job(tmp_path)
    lock = os.path.join(os.path.dirname(job.find("fsc.json")), ".fsc_refresh.lock")
    seen = []
    for nm in ("summary_of", "write_summary"):
        real = getattr(Project, nm)
        monkeypatch.setattr(Project, nm, lambda self, *a, _r=real, _n=nm, **k: seen.append(_n) or _r(self, *a, **k))
    monkeypatch.setattr(refreshdiag, "resharpen", lambda *a, **k: seen.append("resharpen"))
    fd = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        for kw in (dict(only_fsc=True), {}):
            assert refreshdiag.refresh(P, job.id, log=_q, **kw) == dict(skipped=refreshdiag.LOCK_SKIP)
        assert refreshdiag.undo_fsc(P, job.id, log=_q) == dict(skipped=refreshdiag.LOCK_SKIP)
    finally:
        os.close(fd)
    assert seen == [], seen


def test_refresh_after_an_undo_copies_the_files_as_they_are_then(tmp_path, monkeypatch):
    """--undo moves the copies it used aside (fsc_before_refresh/undone_<time>/); a refresh
    killed after that is finished from the summary as it was then, keeping what changed after the undo."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    u = refreshdiag.undo_fsc(P, job.id, log=_q)
    assert os.path.isdir(os.path.join(job.path, u["archived"])) and os.listdir(os.path.join(job.path, u["archived"]))
    s = P.summary_of(job.id)
    s["note_after_undo"] = 1
    P.write_summary(job, s)
    _kill_once(monkeypatch, refreshdiag)
    with pytest.raises(KeyboardInterrupt):
        refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    assert "fsc_refreshed" in P.summary_of(job.id) and P.summary_of(job.id)["note_after_undo"] == 1, rec


def test_refresh_created_lists_only_files_it_made(tmp_path):
    """created holds the files the refresh made (checked), not every name it might have made: a
    job sharpened without local resolution has no localres files listed, and one made later survives an --undo."""
    from celeris import refreshdiag
    P, job, _ = _sharpened_job(tmp_path)
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    assert rec["created"] and all(os.path.exists(os.path.join(job.path, r)) for r in rec["created"])
    assert not any("localres" in r for r in rec["created"]), rec["created"]
    later = job.out("localres.mrc")
    open(later, "wb").write(b"made later")
    refreshdiag.undo_fsc(P, job.id, log=_q)
    assert open(later, "rb").read() == b"made later"


def test_refresh_staging_never_stays_behind(tmp_path, monkeypatch):
    """A failure while the new files are made (here the figure) leaves no staging folder; a copy
    cut short (no space) leaves no temporary file."""
    import shutil

    from celeris import plots3d, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)

    def no_figure(*a, **k):
        raise RuntimeError("figure")
    monkeypatch.setattr(plots3d, "fsc_figure", no_figure)
    assert "figure" in refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]["error"]
    assert not os.path.exists(os.path.join(job.path, ".fsc_refresh_tmp"))
    monkeypatch.undo()
    real = shutil.copy2

    def full_disk(a, b, **k):
        open(b, "wb").write(b"half")
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(shutil, "copy2", full_disk)
    assert "No space" in refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]["error"]
    monkeypatch.setattr(shutil, "copy2", real)
    left = [f for d, _, fs in os.walk(job.path) for f in fs if ".tmp" in f]
    assert left == [] and not os.path.exists(os.path.join(job.path, ".fsc_refresh_tmp"))


def test_refresh_interrupted_with_its_copies_gone_is_reported_and_undo_waits(tmp_path, monkeypatch):
    """A marker whose copies were removed is an error naming them, and the marker stays;
    --undo of a job with a marker says to run the refresh again first."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    _kill_once(monkeypatch, refreshdiag)
    with pytest.raises(KeyboardInterrupt):
        refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    ddir = os.path.dirname(job.find("fsc.json"))
    assert "interrupted" in refreshdiag.undo_fsc(P, job.id, log=_q)["skipped"]
    os.remove(os.path.join(ddir, refreshdiag.BACKUP_DIR, os.path.basename(job.find("fsc.json")) + ".before"))
    err = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]["error"]
    assert "cannot be finished" in err and "fsc.json.before" in err
    assert os.path.exists(os.path.join(ddir, refreshdiag.PENDING))


def _all_bytes(job):
    out = {}
    for d, dirs, fs in os.walk(job.path):
        for f in fs:
            if not f.endswith(".lock"):
                p = os.path.join(d, f)
                out[os.path.relpath(p, job.path)] = open(p, "rb").read()
    return out


def test_refresh_refuses_a_catalog_it_may_not_write(tmp_path, monkeypatch):
    """A project whose catalog this process may not write (served by a dashboard on another machine over a network
    file system) is refused as a whole before any job is touched: nothing written, the reason given."""
    from celeris import catalogdb, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    before = _all_bytes(job)
    why = "the project is served by the Celeris dashboard on another-host"
    monkeypatch.setattr(catalogdb, "write_refusal", lambda root: why)
    assert refreshdiag.main(["--fsc", P.root, str(job.id)]) == 3
    assert refreshdiag.main([P.root, "all"]) == 3
    assert refreshdiag.refresh(P, job.id, log=_q) == dict(skipped=why)
    assert refreshdiag.undo_fsc(P, job.id, log=_q) == dict(skipped=why)
    assert _all_bytes(job) == before


@pytest.mark.parametrize("step", ["rows", "audit"])
def test_refresh_rolls_back_when_the_catalog_refuses_its_step(tmp_path, monkeypatch, step):
    """A catalog that refuses the refresh's own rows or audit entry part way (a dashboard started meanwhile) fails
    the job like any other step: its files and summary are put back."""
    from celeris import audit, catalogdb, integrity, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    files, s0 = _files(job), P.summary_of(job.id)

    def refused(*a, **k):
        raise catalogdb.CatalogRefused("served by a dashboard on another machine")
    if step == "rows":
        monkeypatch.setattr(integrity, "register", refused)
    else:
        real = audit.append
        monkeypatch.setattr(audit, "append", lambda c, action, *a, **k: refused() if action == "job.fsc_refreshed"
                            else real(c, action, *a, **k))
    done = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    assert "CatalogRefused" in done["fsc"]["error"] and done["fsc"]["restored"], done
    assert _files(job) == files and P.summary_of(job.id) == s0


def _written(job):
    return os.path.join(os.path.dirname(job.find("fsc.json")), "fsc_before_refresh", ".written.json")


def _end(p):
    """The last shell with a non-zero FSC in a .star (any column) or .xml."""
    import re
    txt = open(p, encoding="utf-8").read()
    if p.endswith(".xml"):
        ys = [abs(float(y)) for y in re.findall(r"<y>([^<]*)</y>", txt)]
    else:
        ys = [max(abs(float(x)) for x in ln.split()[3:]) for ln in txt.split("data_fsc", 1)[1].splitlines()
              if len(ln.split()) > 3 and ln.split()[0].isdigit()]
    return max(i for i, y in enumerate(ys) if y > 0)


def _old_refused_run(P, job, monkeypatch, legacy=True, star_xml=False):
    """A cluster run of an earlier version: the catalog refused throughout (a dashboard on another machine), the run went on - files
    and summary replaced, integrity rows and audit entry not written (write_summary's own row refresh refused too).
    legacy: no .written.json (refreshes before it existed)."""
    from celeris import catalogdb, refreshdiag
    with monkeypatch.context() as m:
        m.setattr(refreshdiag, "catalog_refusal", lambda prj: "")
        m.setattr(refreshdiag, "_registered", lambda *a, **k: None)
        m.setattr(refreshdiag, "_audit", lambda *a, **k: None)
        m.setattr(catalogdb, "write_refusal", lambda root: "served by the dashboard on another-host")
        assert "error" not in refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
        if legacy:                                   # (its record had none of the keys added since)
            if os.path.exists(_written(job)):
                os.remove(_written(job))
            s = P.summary_of(job.id)
            for k in ("project", "started", "written"):
                s["fsc_refreshed"].pop(k, None)
            for p, (b, st) in (star_xml or {}).items():  # (and it left the .star / .xml as they were: P-1)
                open(p, "wb").write(b)
                os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
                os.remove(os.path.join(job.path, s["fsc_refreshed"]["originals"].pop(os.path.relpath(p, job.path))))
            P.write_summary(job, s)


def _check(P, job, first=False):
    from celeris import integrity
    if first:                                        # (the fixture writes fsc.png after the job finished)
        integrity.register(P, [job.find("fsc.png")], job, "output", "result")
    integrity.hash_pending(P)
    return integrity.check(P, job.id)


def test_catalog_repair_never_blesses_an_edit_after_a_good_refresh(tmp_path):
    """A refresh whose catalog step was done, then a hand edit of a file it wrote: a later --fsc run and
    --repair-catalog leave the edit's row as it was (reported as changed since the refresh) - a check still finds it."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    _check(P, job, first=True)
    refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    _check(P, job)
    fj = job.find("fsc.json")
    open(fj, "a", encoding="utf-8").write(" ")
    done = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    assert "catalog_repair" not in done, done                    # (no evidence of a missing step: not run)
    c = refreshdiag.repair_catalog(P, job.id, log=_q)
    rel = os.path.relpath(fj, job.path)
    assert c["changed_since"] == [rel] and rel not in c["rows_set"], c
    r = _check(P, job)
    assert r["mismatch"] == 1 and r["problems"][0]["path"].endswith("fsc.json"), r["problems"]


def test_catalog_repair_in_a_project_sharing_the_job_folder(tmp_path):
    """A refresh run in project A whose job folder project B links (B's jobs/NNN -> A's): B's rows are
    stale and B has no entry; B's next --fsc run brings them to the recorded state - summary.json included - from
    .written.json, names A as the catalog the refresh ran under, and writes no file."""
    from celeris import audit, refreshdiag
    P, job, _ = _fsc_job(tmp_path / "a", k_end=10)
    _check(P, job, first=True)
    PB = _linked(tmp_path, P, job)
    refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    before = _all_bytes(job)
    done = refreshdiag.refresh(PB, job.id, log=_q, only_fsc=True)
    c = done["catalog_repair"]
    assert "summary.json" in c["rows_set"] and c["audit_entry"] and not c.get("changed_since"), c
    assert _all_bytes(job) == before
    e = audit.entries(PB, job=job.id, action="job.fsc_refreshed")
    assert len(e) == 1 and e[0]["details"]["ran_under"] == os.path.abspath(P.root)
    assert e[0]["details"]["job_folder"] == os.path.realpath(job.path)
    r = _check(PB, job)
    assert r["mismatch"] == 0 and r["missing"] == 0, r["problems"]


def test_refresh_writes_the_star_and_xml_to_nyquist(tmp_path):
    """fsc.star and fsc.xml are written with the redrawn curves (past the old cut, non-zero), and their
    copies are kept for --undo."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    star0, xml0 = open(job.find("fsc.star"), encoding="utf-8").read(), open(job.find("fsc.xml"), encoding="utf-8").read()
    assert _end(job.find("fsc.star")) <= 10 and _end(job.find("fsc.xml")) <= 10
    rec = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["fsc"]
    assert _end(job.find("fsc.star")) == 24 and _end(job.find("fsc.xml")) == 24
    assert any(k.endswith("fsc.star") for k in rec["originals"]) and any(k.endswith("fsc.xml") for k in rec["originals"])
    refreshdiag.undo_fsc(P, job.id, log=_q)
    assert open(job.find("fsc.star"), encoding="utf-8").read() == star0 and open(job.find("fsc.xml"), encoding="utf-8").read() == xml0


def _linked(tmp_path, P, job):
    """Project B: a copy of P whose job folder is a link to P's (one set of files under two catalogs)."""
    import shutil
    from celeris.project import Project
    rootb = str(tmp_path / "b")
    shutil.copytree(P.root, rootb)
    jb = os.path.join(rootb, os.path.relpath(job.path, P.root))
    shutil.rmtree(jb)
    os.symlink(job.path, jb)
    return Project(rootb)


def test_legacy_refresh_is_reported_then_undone_and_refreshed(tmp_path, monkeypatch):
    """The cluster sequence: a refresh by earlier code under a refused catalog (no record, .star /
    .xml left cut) is not repaired - --repair-catalog and --fsc report it, change nothing. --undo all where the catalog
    may be written restores the original bytes (the old rows match again: check clean); --fsc then gives the full
    curves, .star / .xml included, and the record; check clean."""
    from celeris import audit, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    star, xml, fj = job.find("fsc.star"), job.find("fsc.xml"), job.find("fsc.json")
    cut = {p: (open(p, "rb").read(), os.stat(p)) for p in (star, xml)}
    orig = open(fj, "rb").read()
    _check(P, job, first=True)
    _old_refused_run(P, job, monkeypatch, star_xml=cut)
    before = _all_bytes(job)
    assert refreshdiag.repair_catalog(P, job.id, log=_q) == dict(legacy=refreshdiag.LEGACY)
    assert refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)["catalog_repair"] == dict(legacy=refreshdiag.LEGACY)
    assert _all_bytes(job) == before and audit.entries(P, job=job.id, action="job.fsc_refreshed") == []
    assert refreshdiag.main(["--undo", P.root, "all"]) == 0
    assert open(fj, "rb").read() == orig and all(open(p, "rb").read() == b for p, (b, _) in cut.items())
    assert "fsc_refreshed" not in P.summary_of(job.id)
    r = _check(P, job)
    assert r["mismatch"] == 0 and r["missing"] == 0, r["problems"]
    assert refreshdiag.main(["--fsc", P.root, "all"]) == 0
    assert _end(star) == 24 and _end(xml) == 24 and os.path.exists(_written(job))
    r = _check(P, job)
    assert r["mismatch"] == 0 and r["missing"] == 0, r["problems"]
    assert refreshdiag.main(["--undo", P.root, "all"]) == 0                  # (all: legacy refreshes only)
    assert "fsc_refreshed" in P.summary_of(job.id)


def test_legacy_refresh_in_a_linked_folder_undone_refreshed_and_repaired(tmp_path, monkeypatch):
    """The same with the folder linked into a second catalog B: undo in A, refresh in A,
    --repair-catalog in B - B's check is clean (its rows from the record)."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path / "a", k_end=10)
    _check(P, job, first=True)
    PB = _linked(tmp_path, P, job)
    _old_refused_run(P, job, monkeypatch)
    assert refreshdiag.main(["--undo", P.root, "all"]) == 0
    assert refreshdiag.main(["--fsc", P.root, "all"]) == 0
    assert refreshdiag.main(["--repair-catalog", PB.root, "all"]) == 0
    for X in (P, PB):
        r = _check(X, job)
        assert r["mismatch"] == 0 and r["missing"] == 0, (X.root, r["problems"])


def test_record_taken_after_the_plain_runs_last_summary_write(tmp_path):
    """A plain refresh (directional FSC after the FSC set writes the summary again) records summary.json as
    it ends, so a linked catalog's repair sets its row instead of reporting it changed."""
    from celeris import refreshdiag
    P, job, _ = _fsc_job(tmp_path / "a", k_end=10)
    json.dump({}, open(job.out("fsc_directional.json"), "w", encoding="utf-8"))
    _check(P, job, first=True)
    PB = _linked(tmp_path, P, job)
    refreshdiag.refresh(P, job.id, log=_q, sharpen=False)
    assert "directional_refreshed" in P.summary_of(job.id)
    c = refreshdiag.repair_catalog(PB, job.id, log=_q)
    assert "summary.json" in c["rows_set"] and not c.get("changed_since"), c


def test_ordinary_fsc_writes_no_repaired_entry_without_rows(tmp_path, monkeypatch):
    """An ordinary --fsc run that finds no entry for the refresh but no row to set writes no repaired
    entry."""
    from celeris import audit, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    n = len(audit.entries(P, job=job.id))
    real = audit.entries
    monkeypatch.setattr(audit, "entries", lambda prj, job=None, action=None, **k: [] if action else
                        real(prj, job=job, action=action, **k))
    assert "catalog_repair" not in refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    monkeypatch.setattr(audit, "entries", real)
    assert len(audit.entries(P, job=job.id)) == n


def test_forget_and_repair_failures_do_not_escape(tmp_path, monkeypatch):
    """A refused catalog under _forget is logged, not raised; a catalog_repair that raises inside a
    refresh is reported as that job's FSC step failing and the run goes on."""
    from celeris import catalogdb, refreshdiag
    P, job, _ = _fsc_job(tmp_path, k_end=10)
    refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)

    def refused(*a, **k):
        raise catalogdb.CatalogRefused("served elsewhere")
    with monkeypatch.context() as m:
        m.setattr(P, "_db", refused)
        refreshdiag._forget(P, job, [job.find("fsc.json")], "x")
    monkeypatch.setattr(refreshdiag, "catalog_repair", refused)
    done = refreshdiag.refresh(P, job.id, log=_q, only_fsc=True)
    assert "CatalogRefused" in done["fsc"]["error"], done


def test_undo_all_says_it_undoes_complete_refreshes_too(tmp_path, capsys):
    """--undo all undoes every refresh made before the write record, also one whose catalog step was complete;
    the usage and the run say so, and that --fsc refreshes them again after it."""
    from celeris import refreshdiag
    from celeris.project import Project
    assert refreshdiag.main([]) == 2
    usage = " ".join(capsys.readouterr().out.split())
    assert "also one whose catalog step was complete" in usage and "--fsc PROJECT_ROOT all then refreshes each again" in usage
    P = Project(str(tmp_path / "p"))
    assert refreshdiag.main(["--undo", P.root, "all"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(refreshdiag.UNDO_ALL_NOTE) and "run --fsc PROJECT_ROOT all after it" in out
    assert refreshdiag.main(["--fsc", P.root, "all"]) == 0 and "--undo all" not in capsys.readouterr().out
